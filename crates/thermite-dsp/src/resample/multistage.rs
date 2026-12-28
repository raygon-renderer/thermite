//! Multi-stage sample-rate conversion by a rational ratio, lanes = channels: a planner
//! that splits the ratio `up / down` into a cascade of polyphase FIR stages (FIR
//! halfbands where a stage is a factor of two with a wide enough transition) at the least
//! multiplies per output sample, and [`MultiStageResampler`], which runs the cascade.
//!
//! The method is R. E. Crochiere and L. R. Rabiner, "Multirate Digital Signal
//! Processing" (Prentice-Hall, 1983), chapter 5 ("Multistage implementations of sampling
//! rate conversion", and also R. E. Crochiere and L. R. Rabiner, "Optimum FIR digital
//! filter implementations for decimation, interpolation, and narrow-band filtering", IEEE
//! Trans. ASSP 23(5), 1975). Only the stage next to the lowest sample rate needs the sharp
//! transition from the passband edge `$f_p$` to the stopband edge `$f_s$`. Every other
//! stage, between rates `$F_a$` and `$F_b$`, only has to reject what would fold onto
//! `$[0, f_s]$`, so its stopband starts at `$\min(F_a, F_b) - f_s$` and its transition is
//! wide. The passband ripple is shared between the `K` stages (each gets
//! `$(1 + \delta_p)^{1/K} - 1$`), and each stage meets the stopband on its own.
//!
//! The whole cascade is one rational resampler: with every up factor dividing `up` and
//! every down factor dividing `down` (coprime), the noble identities move every
//! upsampler to the front and every downsampler to the back, so the cascade is `$\uparrow
//! L$`, one linear-phase filter `G` at `L` times the input rate, `$\downarrow M$`. The
//! plan's specification is on `G`: within `ripple` dB of `L` on `$[0, f_p]$` and
//! `attenuation` dB below `L` from `$f_s$` up.
//!
//! Stage filters are Kaiser-window designs ([`firwin`]) and equiripple halfbands
//! ([`halfband`]). Their lengths are planned with Kaiser's formula (J. F. Kaiser,
//! "Nonrecursive digital filter design using the I0-sinh window function", Proc. IEEE
//! ISCAS, 1974) and then grown until the measured response meets the stage's share.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::policy::Policy;
use thermite::math::{ScalarMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use crate::fir::{DesignWindow, RemezError, firwin, halfband, kaiser_beta};
use crate::resample::ArbitraryResampler;

/// The specification of a sample-rate converter. Band edges are fractions of the lower
/// of the two Nyquist rates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResampleSpec<E> {
    /// Passband edge, in (0, 1).
    pub passband: E,
    /// Stopband edge, in (`passband`, 1]: everything above it is rejected before it can
    /// fold onto the output (no aliasing at all when it is 1).
    pub stopband: E,
    /// Largest passband deviation, dB (positive).
    pub ripple: E,
    /// Stopband attenuation, dB (positive).
    pub attenuation: E,
}

/// Quality presets for [`ResampleSpec`], all with the stopband at the lower Nyquist rate
/// (no aliasing).
///
/// | preset | passband | ripple | attenuation | compare |
/// |---|---|---|---|---|
/// | `Fast` | 0.80 | 0.1 dB | 97 dB | libsamplerate `SRC_SINC_FASTEST`: 97 dB, 80 % bandwidth |
/// | `Medium` | 0.90 | 0.05 dB | 97 dB | libsamplerate `SRC_SINC_MEDIUM_QUALITY`: 97 dB, 90 % |
/// | `High` | 0.913 | 0.01 dB | 120 dB | soxr `SOXR_HQ`: 20-bit precision, passband end 0.913 |
/// | `VeryHigh` | 0.97 | 0.001 dB | 169 dB | soxr `SOXR_VHQ` (28-bit); libsamplerate `SRC_SINC_BEST_QUALITY` keeps 97 % |
///
/// Sources: E. de Castro Lopo, libsamplerate API documentation ("Miscellaneous API
/// documentation", the converter descriptions); R. Bakker, soxr `soxr.h` (quality
/// recipes, `passband_end` default 0.913, `stopband_begin` 1). For reference, A.
/// Vaneev's r8brain-free-src accepts 49 to 218 dB and a 0.5 % to 45 % transition band
/// (its README). Attenuations above about 130 dB need `f64` lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quality {
    /// 80 % passband, 0.1 dB ripple, 97 dB.
    Fast,
    /// 90 % passband, 0.05 dB ripple, 97 dB.
    Medium,
    /// 91.3 % passband, 0.01 dB ripple, 120 dB.
    High,
    /// 97 % passband, 0.001 dB ripple, 169 dB.
    VeryHigh,
}

#[thermite::no_panic_all]
impl Quality {
    /// The preset's specification.
    pub fn spec<E: FloatElement>(self) -> ResampleSpec<E> {
        let (pass, ripple, atten) = match self {
            Quality::Fast => (E::from_ratio(80, 100), E::from_ratio(1, 10), E::from_int(97)),
            Quality::Medium => (E::from_ratio(90, 100), E::from_ratio(5, 100), E::from_int(97)),
            Quality::High => (E::from_ratio(913, 1000), E::from_ratio(1, 100), E::from_int(120)),
            Quality::VeryHigh => (E::from_ratio(97, 100), E::from_ratio(1, 1000), E::from_int(169)),
        };
        ResampleSpec {
            passband: pass,
            stopband: E::ONE,
            ripple,
            attenuation: atten,
        }
    }
}

/// How a stage's filter is built and run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageKind {
    /// A Kaiser-window lowpass run as a rational polyphase filter.
    Polyphase,
    /// An equiripple FIR halfband (every other tap zero, centre 1/2) by two.
    Halfband,
}

/// One planned stage. Frequencies and rates are in units of the converter's input rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StagePlan<E> {
    /// Upsampling factor.
    pub up: usize,
    /// Downsampling factor.
    pub down: usize,
    /// Filter type.
    pub kind: StageKind,
    /// The rate the filter runs at (`up` times the stage's input rate).
    pub filter_rate: E,
    /// Passband edge.
    pub passband: E,
    /// Stopband edge (for a halfband: where its stopband starts, `filter_rate / 2 -`
    /// its passband edge).
    pub stopband: E,
    /// The stage's allowed deviation (linear, both bands).
    pub deviation: E,
    /// Planned taps (Kaiser's or the equiripple length estimate).
    pub taps: usize,
    /// Planned multiplies per output sample of the whole converter.
    pub cost: E,
}

/// A planned cascade for the rational ratio `up / down` (output rate over input rate).
#[derive(Debug, Clone, PartialEq)]
pub struct ResamplePlan<E> {
    /// Overall upsampling factor (reduced).
    pub up: usize,
    /// Overall downsampling factor (reduced).
    pub down: usize,
    /// The specification.
    pub spec: ResampleSpec<E>,
    /// The stages in signal order.
    pub stages: Vec<StagePlan<E>>,
    /// Planned multiplies per output sample (the stages' sum).
    pub cost: E,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `done * f` if it divides `total` (`done, f > 0`), else `None`.
const fn next_factor(total: usize, done: usize, f: usize) -> Option<usize> {
    match done.checked_mul(f) {
        Some(p) if total.is_multiple_of(p) => Some(p),
        _ => None,
    }
}

fn divisors(n: usize) -> Vec<usize> {
    (1..=n).filter(|d| n.is_multiple_of(*d)).collect()
}

#[inline(always)]
#[thermite::no_panic]
fn int<E: FloatElement>(n: usize) -> E {
    E::from_int(n as thermite::LargeInt)
}

/// `ceil(x)` for `0 <= x < 2^24` by a binary ladder (no float-to-int casts).
#[thermite::no_panic]
fn ceil_count<E: FloatElement>(x: E) -> usize {
    if x <= E::ZERO {
        return 0;
    }
    // Largest n with n < x, plus one.
    let mut n = 0usize;
    let mut bit = 1usize << 23;
    while bit > 0 {
        if int::<E>(n + bit) < x {
            n += bit;
        }
        bit >>= 1;
    }
    n + 1
}

/// Multiplies per `u` outputs of a polyphase stage with `n` symmetric taps: branch `p`
/// holds taps `p, p + u, ...` (`ceil((n - p) / u)` of them) and is its own mirror image
/// when `2p = n - 1 (mod u)`, so its symmetric pairs share one multiply (folding).
#[thermite::no_panic]
fn folded_multiplies(n: usize, u: usize) -> usize {
    (0..u.min(n))
        .map(|p| {
            let len = (n - p).div_ceil(u);
            if (2 * p) % u == (n - 1) % u { len.div_ceil(2) } else { len }
        })
        .sum()
}

/// The per-plan constants: band edges (units of the input rate) and the reduced ratio.
struct Ctx<E> {
    up: usize,
    down: usize,
    fp: E,
    fs: E,
    /// Linear stopband deviation over the passband peak.
    ds: E,
    /// Linear passband deviation.
    dp: E,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> Ctx<E> {
    #[may_panic]
    fn new(up: usize, down: usize, spec: ResampleSpec<E>) -> Self {
        let one = E::ONE;
        assert!(up > 0 && down > 0, "factors must be nonzero");
        assert!(
            spec.passband > E::ZERO && spec.passband < spec.stopband && spec.stopband <= one,
            "need 0 < passband < stopband <= 1"
        );
        assert!(spec.ripple > E::ZERO && spec.attenuation > E::from_int(20), "need positive ripple and over 20 dB");
        let g = gcd(up, down);
        let (up, down) = (up / g, down / g);
        // Half the lower rate, in units of the input rate.
        let half_low = if up < down { int::<E>(up) / int::<E>(down) } else { one } * E::FRAC_1_2;
        let ten = E::from_int(10);
        let twenty = E::from_int(20);
        let dp = ten.scalar_powf(spec.ripple / twenty) - one;
        let ds = ten.scalar_powf(-spec.attenuation / twenty) / (one + dp);
        Self {
            up,
            down,
            fp: spec.passband * half_low,
            fs: spec.stopband * half_low,
            ds,
            dp,
        }
    }

    /// Rate of state `(a, b)` (ups and downs so far) in units of the input rate.
    fn rate(&self, a: usize, b: usize) -> E {
        int::<E>(a) / int::<E>(b)
    }

    /// Every boundary rate must be at least the lower of input and output rate.
    fn rate_ok(&self, a: usize, b: usize) -> bool {
        // a / b >= min(1, up / down)
        if self.up < self.down { (a as u128) * (self.down as u128) >= (b as u128) * (self.up as u128) } else { a >= b }
    }

    /// The stage `(a, b) -> (a u, b d)` with `K` stages in all, sharp or relaxed.
    fn stage(&self, a: usize, b: usize, u: usize, d: usize, k: usize, sharp: bool) -> Option<StagePlan<E>> {
        let one = E::ONE;
        let (fa, fb) = (self.rate(a, b), self.rate(a * u, b * d));
        let r = fa * int::<E>(u);
        let s = if sharp {
            self.fs
        } else {
            (if fa < fb { fa } else { fb }) - self.fs
        };
        let half_r = r * E::FRAC_1_2;
        let s = if s > half_r { half_r } else { s };
        if s <= self.fp {
            return None;
        }
        // Each stage's share: (1 + dp)^(1/K) - 1 in the passband, ds in the stopband.
        let share = (one + self.dp).scalar_powf(one / int::<E>(k)) - one;
        let dev = if share < self.ds { share } else { self.ds };
        let atten = -E::from_int(20) * dev.scalar_ln() / E::LN_10;
        // Factor by factor: the integer products pass what a float (or `usize`) holds exactly.
        let out_per_final = (int::<E>(a) * int::<E>(u) * int::<E>(self.down)) / (int::<E>(b) * int::<E>(d) * int::<E>(self.up));
        // Kaiser window: N - 1 >= (A - 7.95) / (2.285 2 pi (s - fp) / r), odd N.
        let x = (atten - E::from_ratio(795, 100)) / (E::from_ratio(2285, 1000) * (E::PI + E::PI) * (s - self.fp) / r);
        let n = 2 * ceil_count(x * E::FRAC_1_2) + 1;
        let n = n.max(3);
        let poly = StagePlan {
            up: u,
            down: d,
            kind: StageKind::Polyphase,
            filter_rate: r,
            passband: self.fp,
            stopband: s,
            deviation: dev,
            taps: n,
            cost: out_per_final * int::<E>(folded_multiplies(n, u)) / int::<E>(u),
        };
        let quarter = r * E::FRAC_1_2 * E::FRAC_1_2;
        if (u, d) == (2, 1) || (u, d) == (1, 2) {
            // Halfband: passband edge r/2 - s must cover fp, transition 2s - r/2 > 0.
            let ph = half_r - s;
            if s > quarter && ph >= self.fp {
                // Equiripple estimate (Kaiser): N - 1 = (A - 13) / (14.6 (s - ph) / r).
                let y = (atten - E::from_int(13)) / (E::from_ratio(146, 10) * (s - ph) / r);
                let m = ceil_count((y + E::ONE + E::ONE) / E::from_int(4)).max(1);
                let taps = 4 * m - 1;
                let hb = StagePlan {
                    kind: StageKind::Halfband,
                    passband: ph,
                    taps,
                    // The 2m even taps fold to m (symmetric), plus the centre.
                    cost: out_per_final * int::<E>(m + 1) / int::<E>(u),
                    ..poly
                };
                if hb.cost < poly.cost {
                    return Some(hb);
                }
            }
        }
        Some(poly)
    }
}

impl<E: FloatElement + ScalarMath> ResamplePlan<E> {
    /// The cheapest cascade of at most `max_stages` stages for the ratio `up / down`
    /// meeting `spec`. Every stage factor pair `(u, d)` has `u | up`, `d | down`, every
    /// intermediate rate is at least the lower of the input and output rates, and the
    /// sharp stage is the last one when downsampling and the first when upsampling. The
    /// search is a dynamic program over the intermediate rates (one per pair of
    /// divisors), for each stage count, so it is exact over that space.
    ///
    /// # Panics
    ///
    /// If a factor or `max_stages` is zero, or the spec is invalid (see
    /// [`ResampleSpec`]).
    pub fn new(up: usize, down: usize, spec: ResampleSpec<E>, max_stages: usize) -> Self {
        assert!(max_stages > 0, "need at least one stage");
        let ctx = Ctx::new(up, down, spec);
        let (l, m) = (ctx.up, ctx.down);
        let mut best = Self {
            up: l,
            down: m,
            spec,
            stages: Vec::new(),
            cost: E::ZERO,
        };
        if l == 1 && m == 1 {
            return best;
        }
        let (dl, dm) = (divisors(l), divisors(m));
        let states = dl.len() * dm.len();
        let idx = |a: usize, b: usize| dl.iter().position(|&x| x == a).unwrap() * dm.len() + dm.iter().position(|&x| x == b).unwrap();
        let sharp_first = l > m;
        type Best<E> = Option<(E, Vec<(usize, usize)>)>;
        let mut found: Best<E> = None;
        for k in 1..=max_stages {
            // layer[s] = (cost, chain) of the cheapest way to state s.
            let mut layer: Vec<Best<E>> = vec![None; states];
            layer[idx(1, 1)] = Some((E::ZERO, Vec::new()));
            for step in 0..k {
                let sharp = if sharp_first { step == 0 } else { step == k - 1 };
                let last = step == k - 1;
                let mut next: Vec<Best<E>> = vec![None; states];
                for &a in &dl {
                    for &b in &dm {
                        let Some((c0, chain)) = &layer[idx(a, b)] else { continue };
                        for &a2 in &dl {
                            for &b2 in &dm {
                                if !a2.is_multiple_of(a) || !b2.is_multiple_of(b) || (a2 == a && b2 == b) {
                                    continue;
                                }
                                if last && (a2 != l || b2 != m) {
                                    continue;
                                }
                                if !ctx.rate_ok(a2, b2) {
                                    continue;
                                }
                                let Some(st) = ctx.stage(a, b, a2 / a, b2 / b, k, sharp) else { continue };
                                let c = *c0 + st.cost;
                                let slot = &mut next[idx(a2, b2)];
                                if slot.as_ref().is_none_or(|(old, _)| c < *old) {
                                    let mut ch = chain.clone();
                                    ch.push((a2 / a, b2 / b));
                                    *slot = Some((c, ch));
                                }
                            }
                        }
                    }
                }
                layer = next;
            }
            if let Some((c, chain)) = layer[idx(l, m)].take()
                && found.as_ref().is_none_or(|(old, _)| c < *old)
            {
                found = Some((c, chain));
            }
        }
        let (_, chain) = found.expect("a single stage is always feasible");
        best = Self::with_factors(l, m, spec, &chain).expect("planned chain is feasible");
        best
    }

    /// The plan for a given chain of stage factors `(u, d)` (in signal order), with the
    /// stage roles and costs of [`new`](Self::new), or `None` if the factors do not
    /// multiply to the reduced ratio, a stage is `(1, 1)`, an intermediate rate drops
    /// below the lower of the input and output rates, or a stage has no room for a
    /// transition band.
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new).
    pub fn with_factors(up: usize, down: usize, spec: ResampleSpec<E>, chain: &[(usize, usize)]) -> Option<Self> {
        let ctx = Ctx::new(up, down, spec);
        let (l, m) = (ctx.up, ctx.down);
        let k = chain.len();
        let (mut a, mut b) = (1usize, 1usize);
        let mut stages = Vec::with_capacity(k);
        let mut cost = E::ZERO;
        for (i, &(u, d)) in chain.iter().enumerate() {
            if u == 0 || d == 0 || (u == 1 && d == 1) {
                return None;
            }
            let sharp = if l > m { i == 0 } else { i == k - 1 };
            let (na, nb) = (next_factor(l, a, u)?, next_factor(m, b, d)?);
            let st = ctx.stage(a, b, u, d, k, sharp)?;
            (a, b) = (na, nb);
            if !ctx.rate_ok(a, b) {
                return None;
            }
            cost = cost + st.cost;
            stages.push(st);
        }
        if a != l || b != m {
            return None;
        }
        Some(Self {
            up: l,
            down: m,
            spec,
            stages,
            cost,
        })
    }
}

/// A designed stage: unit-gain taps (sum 1 at the filter rate) and the measured worst
/// deviation over the stage's bands.
#[derive(Debug, Clone, PartialEq)]
pub struct StageFilter<E> {
    /// Upsampling factor.
    pub up: usize,
    /// Downsampling factor.
    pub down: usize,
    /// Filter type.
    pub kind: StageKind,
    /// Taps, linear phase, odd length, unit DC gain.
    pub taps: Vec<E>,
    /// Worst deviation measured on the stage's passband and stopband.
    pub deviation: E,
}

/// The zero-phase amplitude `$\sum_n h_n \cos(2 \pi f (n - c) / r)$` of a symmetric odd
/// filter at `f` for rate `r`.
fn amplitude<E: FloatElement + ScalarMath>(h: &[E], f: E, r: E) -> E {
    let c = (h.len() - 1) / 2;
    let w = (f + f) / r;
    let mut acc = h[c];
    for k in 1..=c {
        acc = acc + (h[c - k] + h[c + k]) * (w * int::<E>(k)).scalar_cos_pi();
    }
    acc
}

/// Worst deviation on `[0, fp]` (from 1) and `[fs, r / 2]` (from 0): a grid of 8
/// points per `r / N` over the 32 ripples next to each edge (where the window method's
/// error peaks) and 256 points across each band, the four largest local maxima of each
/// grid then refined by golden-section search between their neighbours.
fn measure<E: FloatElement + ScalarMath>(h: &[E], fp: E, fs: E, r: E) -> E {
    let n = int::<E>(h.len());
    let half = r * E::FRAC_1_2;
    let reach = int::<E>(32) * r / n;
    let mut worst = E::ZERO;
    let mut probe = |lo: E, hi: E, target: E, count: usize| {
        let err = |f: E| (amplitude(h, f, r) - target).abs();
        let at = |i: usize| lo + (hi - lo) * int::<E>(i) / int::<E>(count);
        let e: Vec<E> = (0..=count).map(|i| err(at(i))).collect();
        // The four largest local maxima of the grid get refined.
        let mut peaks: Vec<usize> = (0..=count)
            .filter(|&i| (i == 0 || e[i - 1] <= e[i]) && (i == count || e[i + 1] <= e[i]))
            .collect();
        peaks.sort_unstable_by(|&a, &b| e[b].partial_cmp(&e[a]).unwrap_or(core::cmp::Ordering::Equal));
        peaks.truncate(4);
        for &v in &e {
            if v > worst {
                worst = v;
            }
        }
        for i in peaks {
            // Golden-section search for the peak in [at(i - 1), at(i + 1)].
            let (mut a, mut b) = (at(i.saturating_sub(1)), at((i + 1).min(count)));
            let g = E::from_ratio(618_034, 1_000_000);
            for _ in 0..24 {
                let (c, d) = (b - g * (b - a), a + g * (b - a));
                if err(c) > err(d) {
                    b = d;
                } else {
                    a = c;
                }
            }
            let peak = err((a + b) * E::FRAC_1_2);
            if peak > worst {
                worst = peak;
            }
        }
    };
    let plo = if fp > reach { fp - reach } else { E::ZERO };
    probe(plo, fp, E::ONE, 256);
    probe(E::ZERO, fp, E::ONE, 256);
    let shi = if fs + reach < half { fs + reach } else { half };
    probe(fs, shi, E::ZERO, 256);
    probe(fs, half, E::ZERO, 256);
    worst
}

impl<E: FloatElement + ScalarMath> ResamplePlan<E> {
    /// Designs every stage: Kaiser-window lowpasses cut off midway through the
    /// transition, and equiripple halfbands, each grown from its planned length until
    /// the measured deviation meets the stage's share (or eight growths fail: then the
    /// precision of `E` is the limit, and the measured deviation says so).
    // RULE ZERO: maps the dispatched `design_stage` over the stages, no `V` arithmetic.
    pub fn design<V>(&self) -> Vec<StageFilter<E>>
    where
        V: TranscendentalMathWithPolicy<Element = E>,
    {
        self.stages.iter().map(|st| design_stage::<V>(st)).collect()
    }
}

#[thermite::dispatch(V, outline)]
fn design_stage<V>(st: &StagePlan<V::Element>) -> StageFilter<V::Element>
where
    V: TranscendentalMathWithPolicy,
    V::Element: ScalarMath,
{
    let r = st.filter_rate;
    let atten = -<V::Element as FloatElement>::from_int(20) * st.deviation.scalar_ln() / <V::Element as FloatConsts>::LN_10;
    match st.kind {
        StageKind::Polyphase => {
            let mut n = st.taps;
            let mut best: Option<(Vec<V::Element>, V::Element)> = None;
            for _ in 0..8 {
                let mut t = vec![V::ZERO; n];
                let cut = V::splat((st.passband + st.stopband) * V::Element::FRAC_1_2);
                let beta = V::splat(kaiser_beta(atten));
                firwin(&mut t, &[cut], true, DesignWindow::Kaiser(beta), true, V::splat(r));
                let h: Vec<V::Element> = t.iter().map(|v| v.extractv(0)).collect();
                let dev = measure(&h, st.passband, st.stopband, r);
                let better = best.as_ref().is_none_or(|(_, d)| dev < *d);
                if better {
                    best = Some((h, dev));
                }
                if dev <= st.deviation {
                    break;
                }
                n += 2 * (n / 64).max(1);
            }
            let (taps, deviation) = best.unwrap();
            StageFilter {
                up: st.up,
                down: st.down,
                kind: st.kind,
                taps,
                deviation,
            }
        }
        StageKind::Halfband => {
            let mut n = st.taps;
            let mut best: Option<(Vec<V::Element>, V::Element)> = None;
            for _ in 0..8 {
                let d = match halfband::<V>(n, st.passband, r) {
                    Ok(d) | Err(RemezError::NotConverged(d)) => Some(d),
                    Err(_) => None,
                };
                if let Some(d) = d {
                    let dev = measure(&d.taps, st.passband, st.stopband, r);
                    if best.as_ref().is_none_or(|(_, b)| dev < *b) {
                        best = Some((d.taps, dev));
                    }
                    if dev <= st.deviation {
                        break;
                    }
                }
                n += 4;
            }
            if best.as_ref().is_none_or(|(_, b)| *b > st.deviation) {
                // Remez did not get there. Measured: in f32, `halfband(19..47, 1/24, 1)`
                // stalls near 2.9e-6 where a 1e-6 stage needs it (f64: 3.9e-10 at 19
                // taps). Fallback: a Kaiser-window halfband, cut off at r / 4, whose
                // odd offsets from the centre are sinc zeros, from Kaiser's length for
                // the transition s - ph.
                let x = (atten - V::Element::from_ratio(795, 100))
                    / (V::Element::from_ratio(2285, 1000) * (V::Element::PI + V::Element::PI) * (st.stopband - st.passband) / r);
                let mut n = 4 * ceil_count((x + V::Element::ONE + V::Element::ONE) / int::<V::Element>(4)).max(1) - 1;
                for _ in 0..8 {
                    let mut t = vec![V::ZERO; n];
                    let cut = V::splat(r * V::Element::FRAC_1_2 * V::Element::FRAC_1_2);
                    firwin(&mut t, &[cut], true, DesignWindow::Kaiser(V::splat(kaiser_beta(atten))), true, V::splat(r));
                    let mut h: Vec<V::Element> = t.iter().map(|v| v.extractv(0)).collect();
                    // Exact zeros where the sinc is zero, so skipping them changes nothing.
                    let c = n / 2;
                    for (i, v) in h.iter_mut().enumerate() {
                        if i != c && (i + c) % 2 == 0 {
                            *v = V::Element::ZERO;
                        }
                    }
                    let dev = measure(&h, st.passband, st.stopband, r);
                    if best.as_ref().is_none_or(|(_, b)| dev < *b) {
                        best = Some((h, dev));
                    }
                    if dev <= st.deviation {
                        break;
                    }
                    n += 4 * (n / 128).max(1);
                }
            }
            let (taps, deviation) = best.expect("a halfband design");
            StageFilter {
                up: st.up,
                down: st.down,
                kind: st.kind,
                taps,
                deviation,
            }
        }
    }
}

/// One streaming rational polyphase stage: output `j` is `$\sum_m h_m \hat x_{jd + \phi -
/// m}$` for the input `$\hat x$` upsampled by `u` (zero stuffing), `$\phi$` the centre
/// tap's offset modulo `d`, so output `j` is centred on stage-input time `$(j - D) d / u$`
/// with `$D = \lfloor c / d \rfloor$`, `c` the centre tap.
#[derive(Debug, Clone)]
struct RationalStage<V> {
    up: usize,
    down: usize,
    /// `up` branches of `len` taps (scaled by `up`), each reversed (oldest input first).
    branches: Vec<V>,
    /// Per branch, the nonzero run `[start, end)` within it.
    runs: Vec<(usize, usize)>,
    /// Per branch, whether its run is symmetric (then each mirror pair of inputs is added
    /// first and multiplied once).
    sym: Vec<bool>,
    len: usize,
    hist: Vec<V>,
    pos: usize,
    /// Upsampled index of the next output minus `up` times the current input's index.
    t: usize,
    phi: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> RationalStage<V> {
    // RULE ZERO: construction only (scalar tap analysis, splats into a Vec).
    #[may_panic]
    fn new(h: &[V::Element], up: usize, down: usize) -> Self {
        let len = h.len().div_ceil(up);
        let gain = int::<V::Element>(up);
        let mut branches = vec![V::ZERO; up * len];
        let mut runs = vec![(0, 0); up];
        let mut sym = vec![false; up];
        let mut row = vec![V::Element::ZERO; len];
        for p in 0..up {
            let (mut lo, mut hi) = (len, 0);
            row.fill(V::Element::ZERO);
            for j in 0..len {
                if let Some(&t) = h.get(p + j * up)
                    && t != V::Element::ZERO
                {
                    let at = len - 1 - j;
                    branches[p * len + at] = V::splat(t * gain);
                    row[at] = t;
                    lo = lo.min(at);
                    hi = hi.max(at + 1);
                }
            }
            runs[p] = if lo < hi { (lo, hi) } else { (0, 0) };
            let r = &row[runs[p].0..runs[p].1];
            sym[p] = r.iter().zip(r.iter().rev()).all(|(a, b)| a == b);
        }
        let phi = ((h.len() - 1) / 2) % down;
        Self {
            up,
            down,
            branches,
            runs,
            sym,
            len,
            hist: vec![V::ZERO; 2 * len],
            pos: 0,
            t: phi,
            phi,
        }
    }

    #[inline(always)]
    fn max_outputs(&self, inputs: usize) -> usize {
        // Stages are built with `down > 0`.
        (inputs * self.up).div_ceil(self.down.max(1)) + 1
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.hist.fill(V::ZERO);
        self.pos = 0;
        self.t = self.phi;
    }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn rational_block<V: FloatVector, P: Policy>(s: &mut RationalStage<V>, x: &[V], y: &mut [V]) -> usize {
    let len = s.len;
    let mut out = 0;
    // Invariants: `hist` holds `2 len` with `pos < len`, `t < up` indexes `runs`, `sym`
    // and the `len`-tap rows of `branches`, each run is within `0..=len`, and `y` holds
    // `max_outputs`.
    for &v in x {
        if let Some(h) = s.hist.get_mut(s.pos) {
            *h = v;
        }
        if let Some(h) = s.hist.get_mut(s.pos + len) {
            *h = v;
        }
        s.pos = if s.pos + 1 == len { 0 } else { s.pos + 1 };
        let window = s.hist.get(s.pos..s.pos + len).unwrap_or_default();
        while s.t < s.up {
            let p = s.t;
            let (lo, hi) = s.runs.get(p).copied().unwrap_or((0, 0));
            let sym = s.sym.get(p).copied().unwrap_or(false);
            let taps = s.branches.get(p * len..(p + 1) * len).unwrap_or_default();
            let (t, w) = (taps.get(lo..hi).unwrap_or_default(), window.get(lo..hi).unwrap_or_default());
            let r = if const { crate::policy::accurate::<P>() } {
                if sym { dot2_folded(t, w) } else { crate::policy::dot2(t, w) }
            } else if sym {
                dot_folded(t, w)
            } else {
                dot(t, w)
            };
            if let Some(o) = y.get_mut(out) {
                *o = r;
            }
            out += 1;
            s.t += s.down;
        }
        s.t -= s.up;
    }
    out
}

/// A streaming halfband decimator by two: of the `4m - 1` taps only the even ones and the
/// centre are nonzero, so the input is split by parity and each output is a `2m`-tap dot
/// product on one parity plus the centre tap on the other.
#[derive(Debug, Clone)]
struct HalfbandDown<V> {
    /// The even taps, reversed (oldest input first).
    even: Vec<V>,
    /// Whether the even taps are symmetric (folded: `m` multiplies, not `2m`).
    sym: bool,
    centre: V,
    /// Doubled ring of the inputs with the outputs' parity.
    a: Vec<V>,
    apos: usize,
    /// Ring of the other parity, `m` long.
    b: Vec<V>,
    bpos: usize,
    /// Parity of the next input (true: an output follows it).
    odd: bool,
}

#[thermite::no_panic_all]
impl<V: FloatVector> HalfbandDown<V> {
    // RULE ZERO: construction only. Splats the taps into a Vec once.
    #[may_panic]
    fn new(h: &[V::Element]) -> Self {
        let n = h.len();
        debug_assert!(n % 4 == 3);
        let m = n.div_ceil(4);
        let even: Vec<V> = (0..2 * m).rev().map(|k| V::splat(h[2 * k])).collect();
        let sym = (0..m).all(|k| h[2 * k] == h[n - 1 - 2 * k]);
        Self {
            even,
            sym,
            centre: V::splat(h[n / 2]),
            a: vec![V::ZERO; 4 * m],
            apos: 0,
            b: vec![V::ZERO; m],
            bpos: 0,
            odd: false,
        }
    }

    #[inline(always)]
    fn max_outputs(&self, inputs: usize) -> usize {
        inputs / 2 + 1
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.a.fill(V::ZERO);
        self.b.fill(V::ZERO);
        (self.apos, self.bpos, self.odd) = (0, 0, false);
    }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn halfband_down_block<V: FloatVector, P: Policy>(s: &mut HalfbandDown<V>, x: &[V], y: &mut [V]) -> usize {
    let k = s.even.len();
    let m = s.b.len();
    let mut out = 0;
    // Invariants: `a` holds `2k` with `apos < k`, `bpos < m`, and `y` holds `max_outputs`.
    for &v in x {
        if s.odd {
            // Output at upsampled index t = this input's index (odd: the centre 2m - 1 is
            // odd, so phi = 1). Even taps reach x[t - 2i], the centre x[t - (2m - 1)],
            // which is the oldest of the other parity's last m samples.
            if let Some(a) = s.a.get_mut(s.apos) {
                *a = v;
            }
            if let Some(a) = s.a.get_mut(s.apos + k) {
                *a = v;
            }
            s.apos = if s.apos + 1 == k { 0 } else { s.apos + 1 };
            let w = s.a.get(s.apos..s.apos + k).unwrap_or_default();
            let acc = if const { crate::policy::accurate::<P>() } {
                if s.sym { dot2_folded(&s.even, w) } else { crate::policy::dot2(&s.even, w) }
            } else if s.sym {
                dot_folded(&s.even, w)
            } else {
                dot(&s.even, w)
            };
            let oldest = s.b.get(s.bpos).copied().unwrap_or(V::ZERO);
            if let Some(o) = y.get_mut(out) {
                *o = s.centre.mul_adde(oldest, acc);
            }
            out += 1;
        } else {
            if let Some(b) = s.b.get_mut(s.bpos) {
                *b = v;
            }
            s.bpos = if s.bpos + 1 == m { 0 } else { s.bpos + 1 };
        }
        s.odd = !s.odd;
    }
    out
}

/// `sum_i t[i] w[i]` for symmetric taps `t` (`t[i] = t[n - 1 - i]`), folded: `sum_{i <
/// n/2} t[i] (w[i] + w[n - 1 - i])` plus the middle term for odd `n`, in four chains.
/// Half the multiplies of [`dot`]. The sums are grouped differently, so results differ
/// from it by rounding.
#[inline(always)]
#[thermite::no_panic]
fn dot_folded<V: FloatVector>(t: &[V], w: &[V]) -> V {
    // Callers pass equal lengths.
    let n = w.len().min(t.len());
    let (t, w) = (&t[..n], &w[..n]);
    let h = n / 2;
    let (tf, tr) = t[..h].as_chunks::<4>();
    let (wf, wr) = w[..h].as_chunks::<4>();
    // The back half from the middle out: chunk c of the front pairs with the c-th chunk
    // counted from the end, reversed within.
    let (br, bc) = w[n - h..].as_rchunks::<4>();
    let mut acc = [V::ZERO; 4];
    for ((t, f), b) in tf.iter().zip(wf).zip(bc.iter().rev()) {
        acc[0] = t[0].mul_adde(f[0] + b[3], acc[0]);
        acc[1] = t[1].mul_adde(f[1] + b[2], acc[1]);
        acc[2] = t[2].mul_adde(f[2] + b[1], acc[2]);
        acc[3] = t[3].mul_adde(f[3] + b[0], acc[3]);
    }
    for ((t, f), b) in tr.iter().zip(wr).zip(br.iter().rev()) {
        acc[0] = t.mul_adde(*f + *b, acc[0]);
    }
    if n % 2 == 1
        && let (Some(&th), Some(&wh)) = (t.get(h), w.get(h))
    {
        acc[1] = th.mul_adde(wh, acc[1]);
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

/// [`dot_folded`] as a compensated sum: each pair sum `w[i] + w[n - 1 - i]` is split by 2Sum
/// and both parts multiplied exactly (2Product), so every term is carried to twice the
/// working precision.
#[inline(always)]
#[thermite::no_panic]
fn dot2_folded<V: FloatVector>(t: &[V], w: &[V]) -> V {
    use crate::policy::{two_prod, two_sum};
    // Callers pass equal lengths.
    let n = w.len().min(t.len());
    let (t, w) = (&t[..n], &w[..n]);
    let h = n / 2;
    let (mut s, mut c) = (V::ZERO, V::ZERO);
    // Pairs `(w[i], w[n - 1 - i])` for `i < h`.
    for ((&ti, &wf), &wb) in t[..h].iter().zip(&w[..h]).zip(w[n - h..].iter().rev()) {
        let (ps, pe) = two_sum(wf, wb);
        let (p, e1) = two_prod(ti, ps);
        let (s2, e2) = two_sum(s, p);
        s = s2;
        c += e1 + e2 + ti * pe;
    }
    if n % 2 == 1
        && let (Some(&th), Some(&wh)) = (t.get(h), w.get(h))
    {
        let (p, e1) = two_prod(th, wh);
        let (s2, e2) = two_sum(s, p);
        s = s2;
        c += e1 + e2;
    }
    s + c
}

/// `sum_i a[i] b[i]` in four chains.
#[inline(always)]
#[thermite::no_panic]
fn dot<V: FloatVector>(a: &[V], b: &[V]) -> V {
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    let mut acc = [V::ZERO; 4];
    for (a, b) in ca.iter().zip(cb) {
        acc[0] = a[0].mul_adde(b[0], acc[0]);
        acc[1] = a[1].mul_adde(b[1], acc[1]);
        acc[2] = a[2].mul_adde(b[2], acc[2]);
        acc[3] = a[3].mul_adde(b[3], acc[3]);
    }
    for (a, b) in ra.iter().zip(rb) {
        acc[0] = a.mul_adde(*b, acc[0]);
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

#[derive(Debug, Clone)]
enum Stage<V: FloatVector> {
    Rational(RationalStage<V>),
    HalfDown(HalfbandDown<V>),
    Arbitrary(ArbitraryResampler<V>),
}

#[thermite::no_panic_all]
impl<V: FloatVector> Stage<V> {
    #[inline(always)]
    fn max_outputs(&self, inputs: usize) -> usize {
        match self {
            Stage::Rational(s) => s.max_outputs(inputs),
            Stage::HalfDown(s) => s.max_outputs(inputs),
            Stage::Arbitrary(s) => s.max_outputs(inputs),
        }
    }

    #[inline(always)]
    #[may_panic]
    fn process<P: Policy>(&mut self, x: &[V], y: &mut [V]) -> usize {
        match self {
            Stage::Rational(s) => rational_block::<V, P>(s, x, y),
            Stage::HalfDown(s) => halfband_down_block::<V, P>(s, x, y),
            Stage::Arbitrary(s) => s.process(x, y),
        }
    }

    #[inline(always)]
    fn reset(&mut self) {
        match self {
            Stage::Rational(s) => s.reset(),
            Stage::HalfDown(s) => s.reset(),
            Stage::Arbitrary(s) => s.reset(),
        }
    }
}

/// A plan for an arbitrary (for example irrational, or drifting-clock) ratio: an integer
/// [`ResamplePlan`] by a power of two and one [`ArbitraryResampler`] stage. Upsampling,
/// the integer stages come first (the sharp one at the input rate) and the arbitrary
/// stage works between oversampled rates, where its transition is wide. Downsampling, the
/// order is mirrored. Of the passband ripple in dB, half goes to the integer stages and
/// half to the arbitrary stage, whose Kaiser kernel has the deviation of its stopband in
/// its passband too. Frequencies are in units of the input rate.
#[derive(Debug, Clone, PartialEq)]
pub struct ArbitraryPlan<E> {
    /// Output rate over input rate.
    pub ratio: E,
    /// The integer stages: `up = 2^k, down = 1` upsampling, `1 / 2^k` downsampling
    /// (no stages for `k = 0`).
    pub integer: ResamplePlan<E>,
    /// Whether the arbitrary stage runs first (downsampling).
    pub arbitrary_first: bool,
    /// The arbitrary stage's ratio.
    pub arbitrary_ratio: E,
    /// Its kernel's cutoff (the -6 dB point), cycles per input sample of that stage.
    pub cutoff: E,
    /// Its kernel length in input samples (even).
    pub taps: usize,
    /// Its kernel offsets per input sample (Smith's `$2^{b/2}$` rule).
    pub phases: usize,
    /// Its Kaiser `beta`.
    pub beta: E,
    /// Planned multiplies per output sample, both parts.
    pub cost: E,
}

impl<E: FloatElement + ScalarMath> ArbitraryPlan<E> {
    /// The cheapest of the plans with integer factor `2^k`, `k = 0 ..= max_log2`, each
    /// integer part planned by [`ResamplePlan::new`] with `max_stages`. Costs are the
    /// planned multiplies: `K / u` per output for the polyphase stages and `2 K + 1` for
    /// the arbitrary stage (two table rows and the blend).
    ///
    /// # Panics
    ///
    /// If `ratio` is not positive, `max_stages` is zero, or the spec is invalid.
    pub fn new(ratio: E, spec: ResampleSpec<E>, max_log2: usize, max_stages: usize) -> Self {
        let one = E::ONE;
        assert!(ratio > E::ZERO, "ratio must be positive");
        let half_spec = ResampleSpec {
            ripple: spec.ripple * E::FRAC_1_2,
            ..spec
        };
        // Validates the spec.
        let ctx = Ctx::new(1, 1, half_spec);
        let low = if ratio < one { ratio } else { one } * E::FRAC_1_2;
        let (fp, fs) = (spec.passband * low, spec.stopband * low);
        let dev = if ctx.dp < ctx.ds { ctx.dp } else { ctx.ds };
        let atten = -E::from_int(20) * dev.scalar_ln() / E::LN_10;
        let up = ratio >= one;
        let mut best: Option<Self> = None;
        for k in 0..=max_log2 {
            let f = 1usize << k;
            let ff = int::<E>(f);
            let integer = if up { ResamplePlan::new(f, 1, half_spec, max_stages) } else { ResamplePlan::new(1, f, half_spec, max_stages) };
            // The arbitrary stage runs from rate fa to rate fb.
            let (fa, fb) = if up { (ff, ratio) } else { (one, ratio * ff) };
            let s = if k == 0 { fs } else { (if fa < fb { fa } else { fb }) - fs };
            if s <= fp {
                continue;
            }
            let width = (s - fp) / fa;
            let cutoff = (fp + s) * E::FRAC_1_2 / fa;
            let x = (atten - E::from_ratio(795, 100)) / (E::from_ratio(2285, 1000) * (E::PI + E::PI) * width) + one;
            let taps = 2 * ceil_count(x * E::FRAC_1_2).max(1);
            let bits = atten / E::from_ratio(602, 100);
            let mut phases = 16usize;
            while int::<E>(phases) < E::from_int(2).scalar_powf(bits * E::FRAC_1_2) && phases < 1 << 22 {
                phases *= 2;
            }
            // Per final output: the arbitrary stage's outputs per final output are 1
            // upsampling and f downsampling. The integer plan's cost is per its own
            // output, at rate f (upsampling) or the final rate.
            let arb = int::<E>(2 * taps + 1) * if up { one } else { ff };
            let int_cost = if up { integer.cost * ff / ratio } else { integer.cost };
            let cost = arb + int_cost;
            if best.as_ref().is_none_or(|b| cost < b.cost) {
                best = Some(Self {
                    ratio,
                    integer,
                    arbitrary_first: !up,
                    arbitrary_ratio: fb / fa,
                    cutoff,
                    taps,
                    phases,
                    beta: kaiser_beta(atten),
                    cost,
                });
            }
        }
        best.expect("k = 0 is always feasible")
    }
}

/// A streaming multi-stage resampler, lanes = channels: the designed stages of a
/// [`ResamplePlan`] run in turn on each block.
///
/// Each stage centres its outputs (see [`delay`](Self::delay)): with every stage linear
/// phase the cascade is `$\uparrow L$`, a linear-phase filter, `$\downarrow M$`, delayed by
/// a constant.
#[derive(Debug, Clone)]
pub struct MultiStageResampler<V: FloatVector> {
    stages: Vec<Stage<V>>,
    bufs: Vec<Vec<V>>,
    /// Delay in output samples, as a fraction `num / den`.
    delay: (usize, usize),
    /// The same in `E` (the only form for an arbitrary-ratio cascade).
    delay_samples: V::Element,
}

#[thermite::no_panic_all]
impl<V: FloatVector> MultiStageResampler<V> {
    /// A resampler running `filters` (from [`ResamplePlan::design`]) in order, at rest.
    ///
    /// # Panics
    ///
    /// If a stage has no taps, an even tap count, or a zero factor.
    // RULE ZERO: construction only (scalar delay bookkeeping, stage constructors).
    #[may_panic]
    pub fn new(filters: &[StageFilter<V::Element>]) -> Self {
        let mut stages = Vec::with_capacity(filters.len());
        // Delay: stage i delays floor(c / d) of its own outputs. In final outputs that is
        // times (final rate / stage output rate). Accumulate as a fraction over the
        // product of the ups and downs.
        let (mut a, mut b) = (1usize, 1usize);
        let mut per_stage = Vec::new();
        for f in filters {
            assert!(!f.taps.is_empty() && f.taps.len() % 2 == 1 && f.up > 0 && f.down > 0, "need odd taps and factors");
            let c = (f.taps.len() - 1) / 2;
            a *= f.up;
            b *= f.down;
            per_stage.push((c / f.down, a, b));
            let half = f.kind == StageKind::Halfband && (f.up, f.down) == (1, 2);
            stages.push(if half {
                Stage::HalfDown(HalfbandDown::new(&f.taps))
            } else {
                Stage::Rational(RationalStage::new(&f.taps, f.up, f.down))
            });
        }
        // D_i (F_K / F_i) = D_i (a_K / a_i) b_i / b_K, a_i | a_K.
        let (ak, bk) = (a, b);
        let num: usize = per_stage.iter().map(|&(d, ai, bi)| d * (ak / ai) * bi).sum();
        let g = gcd(num, bk).max(1);
        Self {
            bufs: vec![Vec::new(); stages.len().saturating_sub(1)],
            stages,
            delay: (num / g, bk / g),
            delay_samples: int::<V::Element>(num / g) / int::<V::Element>(bk / g),
        }
    }

    /// The cascade of an [`ArbitraryPlan`]: its integer stages designed (see
    /// [`ResamplePlan::design`]) and its [`ArbitraryResampler`], in plan order.
    // RULE ZERO: construction only (scalar delay bookkeeping, stage constructors).
    #[may_panic]
    pub fn from_arbitrary_plan(plan: &ArbitraryPlan<V::Element>) -> Self
    where
        V: TranscendentalMathWithPolicy,
        V::Element: ScalarMath,
    {
        let mut r = Self::from_plan(&plan.integer);
        let arb = ArbitraryResampler::with_design(plan.arbitrary_ratio, plan.cutoff, plan.taps, plan.phases, plan.beta);
        let ir = int::<V::Element>(plan.integer.up) / int::<V::Element>(plan.integer.down);
        if plan.arbitrary_first {
            // The arbitrary stage adds no delay, so the integer delay is in final outputs.
            r.stages.insert(0, Stage::Arbitrary(arb));
        } else {
            // Integer delay in samples at rate `ir` is delay / ir input samples, which is
            // that times `ratio` final outputs.
            r.delay_samples = r.delay_samples * plan.ratio / ir;
            r.stages.push(Stage::Arbitrary(arb));
        }
        r.delay = (0, 0);
        r.bufs = vec![Vec::new(); r.stages.len().saturating_sub(1)];
        r
    }

    /// The cascade's delay in output samples (also for arbitrary ratios): output `k` is
    /// centred on input time `$(k - \text{delay}) / \text{ratio}$`.
    #[inline(always)]
    pub fn delay_samples(&self) -> V::Element {
        self.delay_samples
    }

    /// Designs `plan`'s stages (see [`ResamplePlan::design`]) and runs
    /// them.
    // RULE ZERO: construction only. Forwards to the plan's design and `new`.
    #[may_panic]
    pub fn from_plan(plan: &ResamplePlan<V::Element>) -> Self
    where
        V: TranscendentalMathWithPolicy,
        V::Element: ScalarMath,
    {
        Self::new(&plan.design::<V>())
    }

    /// The cascade's delay in output samples as `(numerator, denominator)`: output `k`
    /// is centred on input time `$(k - \text{delay}) M / L$`. `(0, 0)` for an
    /// arbitrary-ratio cascade (see [`delay_samples`](Self::delay_samples)).
    #[inline(always)]
    pub fn delay(&self) -> (usize, usize) {
        self.delay
    }

    /// The most outputs `inputs` more inputs can produce.
    #[inline(always)]
    pub fn max_outputs(&self, inputs: usize) -> usize {
        self.stages.iter().fold(inputs, |n, s| s.max_outputs(n))
    }

    /// Sizes the intermediate buffers for blocks of up to `max_block` inputs, so that
    /// [`process`](Self::process) never allocates for such blocks.
    // RULE ZERO: buffer sizing only, no `V` arithmetic.
    #[may_panic]
    pub fn reserve(&mut self, max_block: usize) {
        let mut n = max_block;
        let k = self.stages.len();
        for i in 0..k.saturating_sub(1) {
            n = self.stages[i].max_outputs(n);
            if self.bufs[i].len() < n {
                self.bufs[i].resize(n, V::ZERO);
            }
        }
    }

    /// [`reserve`](Self::reserve)`(max_block)` on `self`, for construction chains.
    // RULE ZERO: construction only. Forwards to `reserve`.
    #[may_panic]
    pub fn with_max_block(mut self, max_block: usize) -> Self {
        self.reserve(max_block);
        self
    }

    /// Feeds `x` and writes the outputs it completes to the front of `y`, returning how
    /// many. Allocation-free for blocks within [`reserve`](Self::reserve). A larger
    /// block grows the intermediate buffers once.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than [`max_outputs`](Self::max_outputs)`(x.len())`.
    #[inline(always)]
    #[may_panic]
    pub fn process(&mut self, x: &[V], y: &mut [V]) -> usize {
        self.process_p::<crate::policy::DefaultDspPolicy>(x, y)
    }

    /// [`process`](Self::process) under policy `P`: at `Best` and `Reference` precision
    /// the rational and halfband stages use compensated dot products (Ogita, Rump and
    /// Oishi, "Accurate sum and dot product", SIAM J. Sci. Comput. 26(6), 2005). An
    /// arbitrary-ratio stage is unchanged.
    ///
    /// # Panics
    ///
    /// As [`process`](Self::process).
    // RULE ZERO: drives the stages' dispatched block kernels through scratch buffers,
    // with no `V` arithmetic of its own.
    #[may_panic]
    pub fn process_p<P: Policy>(&mut self, x: &[V], y: &mut [V]) -> usize {
        assert!(y.len() >= self.max_outputs(x.len()), "output too short");
        let k = self.stages.len();
        if k == 0 {
            y[..x.len()].copy_from_slice(x);
            return x.len();
        }
        let mut n = x.len();
        for i in 0..k {
            let need = self.stages[i].max_outputs(n);
            if i + 1 == k {
                n = if i == 0 {
                    self.stages[i].process::<P>(x, y)
                } else {
                    let (src, _) = self.bufs.split_at_mut(i);
                    self.stages[i].process::<P>(&src[i - 1][..n], y)
                };
            } else {
                if self.bufs[i].len() < need {
                    self.bufs[i].resize(need, V::ZERO);
                }
                n = if i == 0 {
                    self.stages[i].process::<P>(x, &mut self.bufs[0])
                } else {
                    let (src, dst) = self.bufs.split_at_mut(i);
                    self.stages[i].process::<P>(&src[i - 1][..n], &mut dst[0])
                };
            }
        }
        n
    }

    /// Clears every stage's history.
    #[inline(always)]
    pub fn reset(&mut self) {
        for s in &mut self.stages {
            s.reset();
        }
    }
}
