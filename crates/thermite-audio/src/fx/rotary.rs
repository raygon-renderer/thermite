//! Rotating-speaker cabinet.

use num_traits::{NumCast, ToPrimitive};
use thermite::const_splat;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::delay::LaneRing;
use thermite_dsp::filter::Svf;
use thermite_dsp::math::{flush, seconds_to_samples_ceil};
use thermite_dsp::node::Node;

/// A rotor's speed in Hz, gliding toward a target with separate time constants for
/// speeding up and slowing down: `$\omega \mathrel{+}= (\omega_t - \omega)(1 -
/// e^{-1 / (\tau f_s)})$`, `tau` the rising or falling constant.
#[derive(Debug, Clone, Copy)]
pub struct RotorSpeed<V> {
    /// Current speed, Hz.
    pub hz: V,
    /// Target speed, Hz.
    pub target: V,
    up: V,
    down: V,
}

#[thermite::no_panic_all]
impl<V: TranscendentalMathWithPolicy> RotorSpeed<V> {
    /// A rotor at `hz` with time constants `tau_up` and `tau_down` seconds.
    #[inline(always)]
    pub fn new(sample_rate: V, hz: V, tau_up: V, tau_down: V) -> Self {
        Self {
            hz,
            target: hz,
            up: -(-(V::ONE / (tau_up * sample_rate))).exp_m1(),
            down: -(-(V::ONE / (tau_down * sample_rate))).exp_m1(),
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector> RotorSpeed<V> {
    /// One sample of glide. Returns the new speed.
    #[inline(always)]
    pub fn step(&mut self) -> V {
        let d = self.target - self.hz;
        self.hz = d.mul_adde(d.cmp_gt(V::ZERO).select(self.up, self.down), self.hz);
        self.hz
    }
}

/// Rotating-speaker cabinet (Leslie type): a crossover splits the input. The treble horn
/// rotates, so each microphone hears it through a delay that swings with the horn's
/// distance (Doppler) and a gain that swings with its direction. The bass drum only
/// throbs in level. After J. O. Smith, S. Serafin, J. Abel and D. Berners, "Doppler
/// simulation and the Leslie" (DAFx 2002): a rotating source of radius `r` at angle
/// `theta` reaches a distant listener with delay `$D_0 - \frac{r}{c} \cos\theta$`.
///
/// Two microphones `mic_angle` cycles apart give the stereo pair. The crossover is
/// Linkwitz-Riley fourth order (two Butterworth sections per band). The horn path is
/// delayed (about 1 ms plus the swing) and the bass is not, so the bands do not sum flat:
/// around the crossover they interfere, and the pattern moves with the horn. Defaults follow commonly quoted cabinet figures: 800 Hz crossover, horn
/// 0.8 / 6.7 Hz and drum 0.67 / 5.7 Hz (chorale / tremolo), and a horn radius of 15 cm.
/// The acceleration time constants (horn 0.7 / 0.9 s, drum 3.5 / 4.5 s up / down) are
/// illustrative, not measured.
///
/// Lanes are independent cabinets.
#[derive(Debug, Clone, Copy)]
pub struct Rotary<V> {
    ring: LaneRing,
    lo: [Svf<V>; 2],
    hi: [Svf<V>; 2],
    /// Horn speed.
    pub horn: RotorSpeed<V>,
    /// Drum speed.
    pub drum: RotorSpeed<V>,
    horn_angle: V,
    drum_angle: V,
    /// Delay swing of the horn, samples (`r / c` times the sample rate).
    pub horn_depth: V,
    /// Amplitude swing of the horn toward / away from a microphone (0...1).
    pub horn_am: V,
    /// Amplitude swing of the drum (0...1).
    pub drum_am: V,
    /// Angle between the two microphones, cycles.
    pub mic_angle: V,
    center: V,
    sample_duration: V,
    sample_rate: V,
}

#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMathWithPolicy> Rotary<V> {
    /// A cabinet at sample rate `sample_rate` (one rate for every lane), rotors at the
    /// slow (chorale) speed, microphones half a turn apart.
    #[inline(always)]
    #[may_panic]
    pub fn new(sample_rate: V::Element) -> Self
    where
        V::Element: ToPrimitive,
    {
        let fs = V::splat(sample_rate);
        let q = V::FRAC_1_SQRT_2;
        let xover: V = const_splat!(int <V::Element>: 800);
        // r / c = 0.15 m / 343 m/s.
        let depth = fs * const_splat!(ratio <V::Element>: 15 / 34300);
        let max = seconds_to_samples_ceil(
            const { <V::Element as FloatElement>::ConstRatio::<2, 1000>::VALUE },
            sample_rate,
        );
        let mut r = Self {
            ring: LaneRing::new(max.saturating_add(4)),
            lo: [Svf::lowpass_v(fs, xover, q), Svf::lowpass_v(fs, xover, q)],
            hi: [Svf::highpass_v(fs, xover, q), Svf::highpass_v(fs, xover, q)],
            horn: RotorSpeed::new(
                fs,
                const_splat!(ratio <V::Element>: 8 / 10),
                const_splat!(ratio <V::Element>: 7 / 10),
                const_splat!(ratio <V::Element>: 9 / 10),
            ),
            drum: RotorSpeed::new(
                fs,
                const_splat!(ratio <V::Element>: 67 / 100),
                const_splat!(ratio <V::Element>: 35 / 10),
                const_splat!(ratio <V::Element>: 45 / 10),
            ),
            horn_angle: V::ZERO,
            drum_angle: V::ZERO,
            horn_depth: depth,
            horn_am: const_splat!(ratio <V::Element>: 1 / 2),
            drum_am: const_splat!(ratio <V::Element>: 1 / 4),
            mic_angle: V::HALF,
            center: V::ZERO,
            sample_duration: V::ONE / fs,
            sample_rate: fs,
        };
        // Center the swing inside the ring: 1 ms nominal.
        r.center = fs * const_splat!(ratio <V::Element>: 1 / 1000);
        r
    }

    /// Switches the rotors' targets between chorale (`fast = false`) and tremolo.
    #[inline(always)]
    pub fn set_fast(&mut self, fast: bool) {
        if fast {
            self.horn.target = const_splat!(ratio <V::Element>: 67 / 10);
            self.drum.target = const_splat!(ratio <V::Element>: 57 / 10);
        } else {
            self.horn.target = const_splat!(ratio <V::Element>: 8 / 10);
            self.drum.target = const_splat!(ratio <V::Element>: 67 / 100);
        }
    }

    /// The sample rate the cabinet was built for, per lane.
    #[inline(always)]
    pub fn sample_rate(&self) -> V {
        self.sample_rate
    }

    /// Elements of buffer the horn's delay line needs.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        self.ring.len::<V>()
    }

    /// One sample in, `(left, right)` out, the horn's delay line in `buf` (at least
    /// [`buffer_len`](Self::buffer_len) elements).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`tick_unchecked_p`](Self::tick_unchecked_p) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> (V, V)
    where
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        assert!(buf.len() >= self.ring.len::<V>(), "buffer shorter than the ring");
        // SAFETY: just checked.
        unsafe { self.tick_unchecked_p::<P>(buf, x) }
    }

    /// [`tick_p`](Self::tick_p) with no bounds checks on `buf`: nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> (V, V)
    where
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        let low = self.lo[0].tick_p::<P>(x);
        let low = self.lo[1].tick_p::<P>(low);
        let high = self.hi[0].tick_p::<P>(x);
        let high = self.hi[1].tick_p::<P>(high);
        // SAFETY: `buf` holds the ring, per this function's contract.
        unsafe { self.ring.push_unchecked::<V>(buf, high) };

        let (h, d) = (self.horn_angle, self.drum_angle);
        let (hl, hr) = (h + h, (h + self.mic_angle) * V::TWO);
        let (dl, dr) = (d + d, (d + self.mic_angle) * V::TWO);
        let (chl, chr) = (hl.cos_pi_p::<P>(), hr.cos_pi_p::<P>());
        let (cdl, cdr) = (dl.cos_pi_p::<P>(), dr.cos_pi_p::<P>());

        // SAFETY: `buf` holds the ring, as above.
        let (tap_l, tap_r) = unsafe {
            (
                self.read(buf, self.horn_depth.nmul_adde(chl, self.center)),
                self.read(buf, self.horn_depth.nmul_adde(chr, self.center)),
            )
        };
        let horn_l = tap_l * self.horn_am.mul_adde(chl, V::ONE);
        let horn_r = tap_r * self.horn_am.mul_adde(chr, V::ONE);
        let drum_l = low * self.drum_am.mul_adde(cdl, V::ONE);
        let drum_r = low * self.drum_am.mul_adde(cdr, V::ONE);

        self.horn_angle = wrap(self.horn.step().mul_adde(self.sample_duration, h));
        self.drum_angle = wrap(self.drum.step().mul_adde(self.sample_duration, d));
        (flush::<V, P>(horn_l + drum_l), flush::<V, P>(horn_r + drum_r))
    }

    /// Cubic read `delay` samples back from the newest sample.
    ///
    /// # Safety
    ///
    /// `buf` holds the ring (`ring.len()` elements).
    #[inline(always)]
    unsafe fn read(&self, buf: &[V::Element], delay: V) -> V
    where
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        let tap = delay.max(V::ONE);
        let floor = tap.floor();
        // SAFETY: per this function's contract.
        unsafe { self.ring.cubic::<V>(buf, floor.cast::<V::Bits>(), tap - floor) }
    }

    /// Clears the delay line and filters. The rotors keep their speeds and angles.
    #[inline(always)]
    #[may_panic]
    pub fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.ring.len::<V>()].fill(V::Element::ZERO);
        self.ring.reset();
        Node::reset(&mut self.lo[0]);
        Node::reset(&mut self.lo[1]);
        Node::reset(&mut self.hi[0]);
        Node::reset(&mut self.hi[1]);
    }
}

/// [`Rotary`] with its delay line allocated.
#[cfg(feature = "alloc")]
pub struct OwnedRotary<V: GenericVector> {
    /// The cabinet, free to change speed between samples.
    pub rotary: Rotary<V>,
    buf: alloc::vec::Vec<V::Element>,
}

#[cfg(feature = "alloc")]
#[thermite::no_panic_all]
impl<V: FloatVectorWithBits + TranscendentalMathWithPolicy> OwnedRotary<V> {
    /// Allocates the line for `rotary`.
    #[inline(always)]
    #[may_panic]
    pub fn new(rotary: Rotary<V>) -> Self {
        let buf = alloc::vec![V::Element::ZERO; rotary.buffer_len()];
        Self { rotary, buf }
    }

    /// One sample in, `(left, right)` out.
    // Runs the checked tick: `rotary` is public, so the buffer may no longer fit it.
    #[inline(always)]
    #[may_panic]
    pub fn tick_p<P: Policy>(&mut self, x: V) -> (V, V)
    where
        <V::Bits as GenericVector>::Element: NumCast,
        V::Bits: VectorIndices<V>,
    {
        self.rotary.tick_p::<P>(&mut self.buf, x)
    }

    /// Clears the line and filters.
    #[inline(always)]
    #[may_panic]
    pub fn reset(&mut self) {
        self.rotary.reset(&mut self.buf);
    }
}

#[inline(always)]
#[thermite::no_panic]
fn wrap<V:FloatVector>(a: V) -> V {
    a - a.floor()
}
