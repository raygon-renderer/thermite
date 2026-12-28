//! Oberheim-style filters: a state-variable filter with diode-pair damping and a
//! four-pole ladder whose output mixes its pole taps.

use thermite::const_splat;
use thermite::math::policy::Policy;
use thermite::math::{TranscendentalMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use thermite_dsp::math::flush_n;
use thermite_dsp::node::Node;

/// Two-pole state-variable filter (Oberheim SEM style) whose damping includes a
/// diode pair's resistance, as in the OB-Xd synthesizer (V. Filatov): the damping is `$2
/// (R + R_d(0.0876\, s_1) - 1)$`, `R = 1 - res`, with `$R_d(u) = 1 + 0.05 u + 0.185 u^2 +
/// 0.00920833 u^3 + 0.0103592 u^4$` evaluated at the band state, so the resonance swells
/// and saturates with level. The zero-delay loop is solved in closed form with the
/// nonlinearity frozen at the previous state (one linearized step).
///
/// Outputs per sample: lowpass `y2`, bandpass `y1`, highpass `v`. The node returns
/// `$(1 - m) y_2 + m v$` for mode `m` (0 lowpass, 1/2 notch, 1 highpass), and
/// [`tick_all`](Self::tick_all) returns all three. At small levels it is the linear SVF
/// `$H_{lp} = 1 / (s^2 + 2 R s + 1)$`.
#[derive(Debug, Clone, Copy)]
pub struct DiodePairSvf<V> {
    g: V,
    /// `R = 1 - res`: 1 = no resonance, 0 = the linear self-oscillation point.
    pub damping: V,
    /// Lowpass-to-highpass mode `m`.
    pub mode: V,
    s1: V,
    s2: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> DiodePairSvf<V> {
    /// A filter at `cutoff` Hz with resonance `res` (0...1) and mode `mode`.
    #[inline(always)]
    pub fn new(sample_rate: V, cutoff: V, res: V, mode: V) -> Self {
        Self {
            g: (V::PI * cutoff / sample_rate).tan(),
            damping: V::ONE - res,
            mode,
            s1: V::ZERO,
            s2: V::ZERO,
        }
    }

    /// Retunes, keeping the state.
    #[inline(always)]
    pub fn set_cutoff(&mut self, sample_rate: V, cutoff: V) {
        self.g = (V::PI * cutoff / sample_rate).tan();
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> DiodePairSvf<V> {
    /// One sample: `(lowpass, bandpass, highpass)`.
    #[inline(always)]
    pub fn tick_all<P: Policy>(&mut self, x: V) -> (V, V, V) {
        let (g, s1, s2) = (self.g, self.s1, self.s2);
        let u = s1 * const_splat!(ratio <V::Element>: 876 / 10000);
        let rd = u
            .mul_adde(const_splat!(ratio <V::Element>: 103592 / 10000000), const_splat!(ratio <V::Element>: 920833 / 100000000))
            .mul_adde(u, const_splat!(ratio <V::Element>: 185 / 1000))
            .mul_adde(u, const_splat!(ratio <V::Element>: 5 / 100))
            * u;
        // R_d - 1 + R.
        let d = rd + self.damping;
        let two_d = d + d;
        let v = (x - two_d * s1 - g * s1 - s2) / g.mul_adde(two_d + g, V::ONE);
        let y1 = v.mul_adde(g, s1);
        let y2 = y1.mul_adde(g, s2);
        [self.s1, self.s2] = flush_n::<V, P, 2>([v.mul_adde(g, y1), y1.mul_adde(g, y2)]);
        (y2, y1, v)
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        (self.s1, self.s2) = (V::ZERO, V::ZERO);
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> Node<V> for DiodePairSvf<V> {
    const LATENCY: usize = 30;
    const FMA_OPS: usize = 14;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let (lp, _, hp) = self.tick_all::<P>(x);
        self.mode.mul_adde(hp - lp, lp)
    }

    #[inline(always)]
    fn reset(&mut self) {
        DiodePairSvf::reset(self);
    }
}

/// Output responses of a [`PoleMixLadder`]: weights of the input-stage signal `y0` and
/// the four pole outputs `y1...y4` (the Oberheim Xpander's mixing scheme).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoleMode {
    /// 24 dB lowpass, `y4`.
    Lp4,
    /// 18 dB lowpass, `y3`.
    Lp3,
    /// 12 dB lowpass, `y2`.
    Lp2,
    /// 6 dB lowpass, `y1`.
    Lp1,
    /// 18 dB highpass, `y0 - 3 y1 + 3 y2 - y3`.
    Hp3,
    /// 12 dB highpass, `y0 - 2 y1 + y2`.
    Hp2,
    /// 6 dB highpass, `y0 - y1`.
    Hp1,
    /// 12 dB bandpass, `2 y2 - 4 y3 + 2 y4`.
    Bp4,
    /// 6 dB bandpass, `-2 y1 + 2 y2`.
    Bp2,
    /// Notch, `y0 - 2 y1 + 2 y2`.
    Notch,
    /// Three-pole allpass-like phase shifter, `y0 - 3 y1 + 6 y2 - 4 y3`.
    Phase3,
    /// Highpass 12 dB plus lowpass 6 dB, `-y1 + 2 y2 - y3`.
    Hp2Lp1,
    /// Highpass 18 dB plus lowpass 6 dB, `-y1 + 3 y2 - 3 y3 + y4`.
    Hp3Lp1,
    /// Notch plus lowpass 6 dB, `-y1 + 2 y2 - 2 y3`.
    NotchLp1,
    /// Phase shifter plus lowpass 6 dB, `-y1 + 3 y2 - 6 y3 + 4 y4`.
    Phase3Lp1,
}

#[thermite::no_panic_all]
impl PoleMode {
    /// The weights of `[y0, y1, y2, y3, y4]`.
    #[inline(always)]
    pub fn weights(self) -> [i8; 5] {
        match self {
            PoleMode::Lp4 => [0, 0, 0, 0, 1],
            PoleMode::Lp3 => [0, 0, 0, 1, 0],
            PoleMode::Lp2 => [0, 0, 1, 0, 0],
            PoleMode::Lp1 => [0, 1, 0, 0, 0],
            PoleMode::Hp3 => [1, -3, 3, -1, 0],
            PoleMode::Hp2 => [1, -2, 1, 0, 0],
            PoleMode::Hp1 => [1, -1, 0, 0, 0],
            PoleMode::Bp4 => [0, 0, 2, -4, 2],
            PoleMode::Bp2 => [0, -2, 2, 0, 0],
            PoleMode::Notch => [1, -2, 2, 0, 0],
            PoleMode::Phase3 => [1, -3, 6, -4, 0],
            PoleMode::Hp2Lp1 => [0, -1, 2, -1, 0],
            PoleMode::Hp3Lp1 => [0, -1, 3, -3, 1],
            PoleMode::NotchLp1 => [0, -1, 2, -2, 0],
            PoleMode::Phase3Lp1 => [0, -1, 3, -6, 4],
        }
    }
}

/// Four-pole transistor ladder with the zero-delay feedback solved in closed form and
/// an output that mixes the input stage and the four pole taps ([`PoleMode`]), as in the
/// OB-Xd synthesizer (V. Filatov). Each pole is a topology-preserving one-pole at `$G =
/// g / (1 + g)$`; the first one's state is bent by `$\arctan(c\, s) / c$` (`$c = 0.022
/// \sqrt{44000 / f_s}$`), which softly limits the resonance. Feedback `k` (0 to just
/// under 4).
///
/// Linear response of the lowpass taps: `$y_4 = x / (k + (1 + s)^4)$`, bilinear-exact at
/// the prewarped cutoff.
#[derive(Debug, Clone, Copy)]
pub struct PoleMixLadder<V> {
    big_g: V,
    inv_one_g: V,
    /// Feedback `k`.
    pub k: V,
    /// Output weights of `[y0, y1, y2, y3, y4]`.
    pub mix: [V; 5],
    rc: V,
    s: [V; 4],
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> PoleMixLadder<V> {
    /// A ladder at `cutoff` Hz, feedback `k`, mixing `mode`.
    #[inline(always)]
    pub fn new(sample_rate: V, cutoff: V, k: V, mode: PoleMode) -> Self {
        let rate_ref: V = const_splat!(int <V::Element>: 44000);
        let mut f = Self {
            big_g: V::ZERO,
            inv_one_g: V::ZERO,
            k,
            mix: [V::ZERO; 5],
            rc: (rate_ref / sample_rate).sqrt() * const_splat!(ratio <V::Element>: 970 / 44000),
            s: [V::ZERO; 4],
        };
        f.set_mode(mode);
        f.set_cutoff(sample_rate, cutoff);
        f
    }

    /// Retunes, keeping the state.
    #[inline(always)]
    pub fn set_cutoff(&mut self, sample_rate: V, cutoff: V) {
        let g = (V::PI * cutoff / sample_rate).tan();
        self.inv_one_g = V::ONE / (V::ONE + g);
        self.big_g = g * self.inv_one_g;
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> PoleMixLadder<V> {
    /// Sets the output weights from `mode`.
    #[inline(always)]
    pub fn set_mode(&mut self, mode: PoleMode) {
        let w = mode.weights();
        let mut i = 0;
        while i < 5 {
            self.mix[i] = V::splat(<V::Element as FloatElement>::from_int(w[i] as thermite::LargeInt));
            i += 1;
        }
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.s = [V::ZERO; 4];
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> Node<V> for PoleMixLadder<V> {
    const LATENCY: usize = 60;
    const FMA_OPS: usize = 40;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        let (gg, s) = (self.big_g, self.s);
        // Output of the ladder from its states alone, then the loop solved for y0.
        let tail = gg.mul_adde(gg.mul_adde(gg.mul_adde(s[0], s[1]), s[2]), s[3]) * self.inv_one_g;
        let g4 = (gg * gg) * (gg * gg);
        let y0 = self.k.nmul_adde(tail, x) / self.k.mul_adde(g4, V::ONE);
        let mut y = [y0, V::ZERO, V::ZERO, V::ZERO, V::ZERO];
        let mut next = s;
        let mut i = 0;
        while i < 4 {
            let v = (y[i] - s[i]) * gg;
            y[i + 1] = v + s[i];
            next[i] = y[i + 1] + v;
            i += 1;
        }
        // Soft limit on the first pole's state.
        next[0] = (next[0] * self.rc).atan_p::<P>() / self.rc;
        self.s = flush_n::<V, P, 4>(next);
        let m = &self.mix;
        m[0].mul_adde(y[0], m[1].mul_adde(y[1], m[2].mul_adde(y[2], m[3].mul_adde(y[3], m[4] * y[4]))))
    }

    #[inline(always)]
    fn reset(&mut self) {
        PoleMixLadder::reset(self);
    }
}
