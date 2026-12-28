//! Cascaded integrator-comb (CIC) decimators and interpolators, and their register
//! planning, after E. B. Hogenauer, "An economical class of digital filters for
//! decimation and interpolation" (IEEE Trans. ASSP 29(2), 1981).
//!
//! `N` integrators at the high rate and `N` combs `$1 - z^{-M}$` at the low rate make
//!
//! ```math
//! H(z) = \left(\frac{1 - z^{-RM}}{1 - z^{-1}}\right)^N = \Bigl(\sum_{k=0}^{RM-1} z^{-k}\Bigr)^N,
//! ```
//!
//! `N` boxcars of `RM` samples, with no multiplies. The integrators overflow by design:
//! the lanes must be integers with wrapping adds (two's complement), and the result is
//! exact as long as the lanes are wide enough for the output, [`cic_register_bits`]
//! (Hogenauer's `$B_{max} + 1$`). In floating point the integrators would drift without
//! bound, so there is no float CIC here. The DC gain is `$(RM)^N$`, and the passband droops as
//! `$(\sin \pi M f / \sin(\pi M f / R))^N$`.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::ScalarMath;

use crate::fir::{Remez, RemezError, RemezOptions, Symmetry, remez_with};
use thermite::prelude::*;

/// CIC decimation by `R`, `N` stages, differential delay `M`, lanes = channels, on
/// wrapping integer lanes. Outputs are `$y_k = (h * x)_{kR}$` for the boxcar cascade `h`,
/// counting inputs from 0 since the last [`reset`](Self::reset): the first input
/// produces the first output, then every `R`-th (as [`FirDecimator`](super::FirDecimator)).
#[derive(Debug, Clone)]
pub struct CicDecimator<V, const N: usize> {
    integ: [V; N],
    /// `N` comb delay lines of `M` low-rate samples each.
    comb: Vec<V>,
    delay: usize,
    pos: usize,
    factor: usize,
    wait: usize,
}

#[thermite::no_panic_all]
impl<V: NumericVector, const N: usize> CicDecimator<V, N> {
    /// A decimator by `factor` with differential delay `delay` (usually 1 or 2), at rest.
    ///
    /// # Panics
    ///
    /// If `N`, `factor` or `delay` is zero, or `N * delay` overflows `usize`.
    #[inline(always)]
    #[may_panic]
    pub fn new(factor: usize, delay: usize) -> Self {
        assert!(N > 0 && factor > 0 && delay > 0, "need stages, a factor and a delay");
        Self {
            integ: [V::ZERO; N],
            comb: vec![V::ZERO; super::checked_len(N, delay)],
            delay,
            pos: 0,
            factor,
            wait: 0,
        }
    }

    /// How many outputs the next `inputs` inputs produce.
    #[inline(always)]
    pub fn outputs_for(&self, inputs: usize) -> usize {
        // `new` rejects a zero factor.
        if inputs > self.wait { (inputs - self.wait - 1) / self.factor.max(1) + 1 } else { 0 }
    }

    /// Feeds `x` and writes the outputs it completes to the front of `y`, returning how
    /// many.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than [`outputs_for`](Self::outputs_for)`(x.len())`.
    #[inline(always)]
    #[may_panic]
    pub fn process(&mut self, x: &[V], y: &mut [V]) -> usize {
        assert!(y.len() >= self.outputs_for(x.len()), "output too short");
        cic_decimate_block(self, x, y)
    }

    /// Clears the state, so the next input produces an output.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.integ = [V::ZERO; N];
        self.comb.fill(V::ZERO);
        (self.pos, self.wait) = (0, 0);
    }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn cic_decimate_block<V: NumericVector, const N: usize>(d: &mut CicDecimator<V, N>, x: &[V], y: &mut [V]) -> usize {
    let mut out = 0;
    for &v in x {
        let mut acc = v;
        for s in &mut d.integ {
            *s += acc;
            acc = *s;
        }
        if d.wait == 0 {
            // `process` checked `y` against `outputs_for`.
            let c = combs(&mut d.comb, d.delay, d.pos, acc);
            if let Some(o) = y.get_mut(out) {
                *o = c;
            }
            d.pos = if d.pos + 1 == d.delay { 0 } else { d.pos + 1 };
            out += 1;
            d.wait = d.factor;
        }
        d.wait -= 1;
    }
    out
}

/// Runs `v` through the comb cascade (`N` lines of `delay` samples, slot `pos` holding
/// the oldest of each).
#[inline(always)]
#[thermite::no_panic]
pub(super) fn combs<V: NumericVector>(lines: &mut [V], delay: usize, pos: usize, v: V) -> V {
    let mut acc = v;
    // Every line is a whole `delay` (> 0) samples and `pos < delay`.
    for line in lines.chunks_mut(delay.max(1)) {
        if let Some(slot) = line.get_mut(pos) {
            let old = core::mem::replace(slot, acc);
            acc -= old;
        }
    }
    acc
}

/// CIC interpolation by `R`, `N` stages, differential delay `M`, lanes = channels, on
/// wrapping integer lanes: combs at the input rate, zero stuffing, `N` integrators at
/// the output rate. Each input produces `R` outputs, `upfirdn(h, x, R, 1)` for the
/// boxcar cascade `h` (DC gain `$(RM)^N / R$` per output).
#[derive(Debug, Clone)]
pub struct CicInterpolator<V, const N: usize> {
    integ: [V; N],
    comb: Vec<V>,
    delay: usize,
    pos: usize,
    factor: usize,
}

#[thermite::no_panic_all]
impl<V: NumericVector, const N: usize> CicInterpolator<V, N> {
    /// An interpolator by `factor` with differential delay `delay`, at rest.
    ///
    /// # Panics
    ///
    /// If `N`, `factor` or `delay` is zero, or `N * delay` overflows `usize`.
    #[inline(always)]
    #[may_panic]
    pub fn new(factor: usize, delay: usize) -> Self {
        assert!(N > 0 && factor > 0 && delay > 0, "need stages, a factor and a delay");
        Self {
            integ: [V::ZERO; N],
            comb: vec![V::ZERO; super::checked_len(N, delay)],
            delay,
            pos: 0,
            factor,
        }
    }

    /// Feeds `x` and writes its `x.len() * factor` outputs to the front of `y`.
    ///
    /// # Panics
    ///
    /// If `y` is shorter than `x.len() * factor`.
    #[inline(always)]
    #[may_panic]
    pub fn process(&mut self, x: &[V], y: &mut [V]) {
        assert!(super::holds_product(y.len(), x.len(), self.factor), "output too short");
        cic_interpolate_block(self, x, y);
    }

    /// Clears the state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.integ = [V::ZERO; N];
        self.comb.fill(V::ZERO);
        self.pos = 0;
    }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn cic_interpolate_block<V: NumericVector, const N: usize>(d: &mut CicInterpolator<V, N>, x: &[V], y: &mut [V]) {
    // `process` checked `y` holds `x.len() * factor` (factor > 0).
    for (&v, out) in x.iter().zip(y.chunks_mut(d.factor.max(1))) {
        let c = combs(&mut d.comb, d.delay, d.pos, v);
        d.pos = if d.pos + 1 == d.delay { 0 } else { d.pos + 1 };
        for (p, o) in out.iter_mut().enumerate() {
            // The comb output enters at the first of the R high-rate samples, zeros after.
            let mut acc = if p == 0 { c } else { V::ZERO };
            for s in &mut d.integ {
                *s += acc;
                acc = *s;
            }
            *o = acc;
        }
    }
}

/// The bits a CIC's registers need so the wrapped arithmetic gives the exact output:
/// `$\lceil N \log_2 RM \rceil + B_{in}$` (Hogenauer's `$B_{max} + 1$`, eq. 11), computed
/// exactly in integers. For a gain `$(RM)^N$` of `$2^{128}$` or more it is the upper bound `$N
/// \lceil \log_2 RM \rceil + B_{in}$`. The same width serves every stage of a decimator. An
/// interpolator's last integrator needs it, earlier stages less
/// ([`cic_interpolator_bits`]).
#[thermite::no_panic]
pub fn cic_register_bits(stages: u32, factor: u64, delay: u64, input_bits: u32) -> u32 {
    let rm = factor as u128 * delay as u128;
    gain_bits(0, rm, stages, 1).saturating_add(input_bits)
}

/// The smallest `w` with `2^w den >= num` (`den > 0`).
#[thermite::no_panic]
fn ceil_log2_ratio(num: u128, den: u128) -> u32 {
    let mut w = 0;
    // Past the leading zeros `2^w den` is at least `2^128`, above any `num`.
    while w <= den.leading_zeros() && w < 128 && (den << w) < num {
        w += 1;
    }
    w
}

/// The smallest `w` with `2^w den >= 2^shift rm^k` (`den > 0`), or an upper bound on it when the
/// right side is `2^128` or more.
#[thermite::no_panic]
fn gain_bits(shift: u32, rm: u128, k: u32, den: u128) -> u32 {
    if shift < 128
        && let Some(gain) = rm.checked_pow(k)
        && let Some(num) = gain.checked_mul(1 << shift)
    {
        return ceil_log2_ratio(num, den);
    }
    let up = k.saturating_mul(ceil_log2_ratio(rm, 1)).saturating_add(shift);
    up.saturating_sub(127u32.saturating_sub(den.leading_zeros()))
}

/// The register width of each stage of a CIC interpolator (combs first, then
/// integrators), Hogenauer eq. 22-24: `$\lceil B_{in} + \log_2 G_j \rceil$` with `$G_j =
/// 2^j$` through the combs and `$G_j = 2^{2N - j} (RM)^{j - N} / R$` through the
/// integrators (`$W_N = B_{in} + N - 1$` when `M = 1`). No stage of an interpolator may
/// drop bits.
pub fn cic_interpolator_bits(stages: u32, factor: u64, delay: u64, input_bits: u32) -> Vec<u32> {
    let n = stages;
    let rm = factor as u128 * delay as u128;
    (1..=2 * n)
        .map(|j| {
            let g = if j <= n { j } else { gain_bits(2 * n - j, rm, j - n, factor.max(1) as u128) };
            let w = input_bits.saturating_add(g);
            if j == n && delay == 1 { input_bits + n - 1 } else { w }
        })
        .collect()
}

/// Hogenauer's register pruning for a CIC decimator (eq. 12-21): how many low bits each of
/// the `2N` stages may drop (integrators then combs) and, last, how many the output
/// drops for an output of `output_bits`, so that the dropped bits together add no more
/// noise than the output rounding. Stage `j` drops `$\lfloor -\log_2 F_j + \log_2
/// \sigma_T + \tfrac12 \log_2 (6 / N) \rfloor$` bits (at least 0), `$F_j^2$` the noise gain
/// from stage `j` to the output.
pub fn cic_pruning<E: FloatElement + ScalarMath>(
    stages: usize,
    factor: usize,
    delay: usize,
    input_bits: u32,
    output_bits: u32,
) -> Vec<u32> {
    let n = stages;
    let rm = factor * delay;
    let bmax = cic_register_bits(n as u32, factor as u64, delay as u64, input_bits) - 1;
    let out_drop = (bmax + 1).saturating_sub(output_bits);
    let two = E::ONE + E::ONE;
    // log2 of the output rounding's standard deviation: 2^B / sqrt(12).
    let log2_sigma = E::from_int(out_drop as thermite::LargeInt) - E::from_int(12).scalar_log2() / two;
    let share = (E::from_int(6) / E::from_int(n as thermite::LargeInt)).scalar_log2() / two;
    let mut bits = Vec::with_capacity(2 * n + 1);
    for j in 1..=2 * n {
        let f2 = if j <= n {
            // (sum_{k<RM} z^-k)^(N-j+1) (1 - z^-RM)^(j-1), coefficients in E.
            let mut h = vec![E::ONE];
            for _ in 0..n - j + 1 {
                let mut next = vec![E::ZERO; h.len() + rm - 1];
                for (i, &c) in h.iter().enumerate() {
                    for k in 0..rm {
                        next[i + k] = next[i + k] + c;
                    }
                }
                h = next;
            }
            for _ in 0..j - 1 {
                let mut next = vec![E::ZERO; h.len() + rm];
                for (i, &c) in h.iter().enumerate() {
                    next[i] = next[i] + c;
                    next[i + rm] = next[i + rm] - c;
                }
                h = next;
            }
            h.iter().fold(E::ZERO, |s, &c| s + c * c)
        } else {
            // Only combs remain: sum_l C(c, l)^2 = C(2c, c), c = 2N + 1 - j.
            let c = 2 * n + 1 - j;
            let mut b = E::ONE;
            for i in 0..c {
                b = b * E::from_int((2 * c - i) as thermite::LargeInt) / E::from_int((i + 1) as thermite::LargeInt);
            }
            b
        };
        let v = -(f2.scalar_log2() / two) + log2_sigma + share;
        let mut drop = 0u32;
        while E::from_int((drop + 1) as thermite::LargeInt) <= v {
            drop += 1;
        }
        bits.push(drop);
    }
    bits.push(out_drop);
    bits
}

/// An equiripple FIR at the low rate that flattens a CIC's passband droop: the
/// minimax design ([`remez_with`]) of `taps` taps approximating the inverse of the CIC's
/// normalized response, `$\bigl(RM \sin(\pi M f / R) / \sin(\pi M f)\bigr)^N$` (the exact
/// inverse Dirichlet kernel, not the large-`R` sinc approximation), up to `passband`, and
/// zero from `stopband` (both in cycles per low-rate sample, below 1/2 and below the first
/// CIC null at `1 / M`). The cascade's passband error is then the design's `deviation`.
/// `V` is the vector type the design runs on, as for [`remez`](crate::fir::remez).
///
/// # Errors
///
/// As [`remez_with`].
// RULE ZERO: scalar design. `V` only picks the width of the Remez error kernel.
pub fn cic_compensator<V: FloatVector>(
    stages: usize,
    factor: usize,
    delay: usize,
    taps: usize,
    passband: V::Element,
    stopband: V::Element,
) -> Result<Remez<V::Element>, RemezError<V::Element>>
where
    V::Element: ScalarMath,
{
    compensator_in::<V::Element, V>(stages, factor, delay, taps, passband, stopband)
}

// RULE ZERO: scalar design. `V` only picks the width of the Remez error kernel.
fn compensator_in<E: FloatElement + ScalarMath, V: FloatVector<Element = E>>(
    stages: usize,
    factor: usize,
    delay: usize,
    taps: usize,
    passband: E,
    stopband: E,
) -> Result<Remez<E>, RemezError<E>> {
    let int = |n: usize| E::from_int(n as thermite::LargeInt);
    let (r, m) = (int(factor), int(delay));
    let inverse = move |f: E| {
        if f == E::ZERO {
            return E::ONE;
        }
        let ratio = r * m * (m * f / r).scalar_sin_pi() / (m * f).scalar_sin_pi();
        let mut d = E::ONE;
        for _ in 0..stages {
            d = d * ratio;
        }
        d
    };
    remez_with::<V>(
        taps,
        &[[E::ZERO, passband], [stopband, E::FRAC_1_2]],
        Symmetry::Even,
        E::ONE,
        RemezOptions::default(),
        |b, f| if b == 0 { (inverse(f), E::ONE) } else { (E::ZERO, E::ONE) },
    )
}
