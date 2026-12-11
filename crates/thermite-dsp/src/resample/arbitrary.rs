//! Streaming resampling by any ratio, lanes = channels: band-limited interpolation from a
//! table of a Kaiser-windowed sinc at many fractional offsets (J. O. Smith, "Digital
//! Audio Resampling Home Page"), the method libsamplerate and speexdsp also use.
//!
//! Output `m` is the input interpolated at input time `$t_m = m \cdot$` `step` (`step` =
//! input rate / output rate): `$y_m = \sum_n x_n h(t_m - n)$`, `h` the lowpass kernel of
//! `K` input samples. The kernel is tabulated at `P` offsets per input sample and read
//! with linear interpolation between neighbouring offsets. For `b`-bit accuracy Smith's
//! rule is `$P \approx 2^{b/2}$`, which [`ArbitraryResampler::new`] follows from the
//! attenuation. Downsampling stretches the kernel (its cutoff follows the output rate),
//! so `K` grows as the ratio shrinks.

use alloc::vec;
use alloc::vec::Vec;

use thermite::math::{ScalarMath, TranscendentalMathWithPolicy};
use thermite::prelude::*;

use crate::fir::kaiser;
use crate::fir::kaiser_beta;

/// Resampling by an arbitrary ratio (output rate / input rate), lanes = channels.
///
/// Output `m` is produced once the input `K / 2` samples past `$t_m$` has arrived (the
/// latency), and is the signal at exactly `$t_m$`: there is no extra delay to remove.
#[derive(Debug, Clone)]
pub struct ArbitraryResampler<V: FloatVector> {
    /// `(phases + 1) x taps`, row `p` the taps at offset `p / phases`, oldest input first.
    table: Vec<V::Element>,
    phases: usize,
    taps: usize,
    hist: Vec<V>,
    pos: usize,
    /// Inputs received.
    received: u64,
    /// Whole and fractional input time of the next output.
    next_whole: u64,
    next_frac: V::Element,
    step_whole: u64,
    step_frac: V::Element,
}

impl<V: TranscendentalMathWithPolicy> ArbitraryResampler<V>
where
    V::Element: ScalarMath,
{
    /// A resampler from one rate to another (`ratio` = output rate / input rate) that
    /// keeps `passband` (a fraction, e.g. 0.9) of the lower of the two Nyquist rates and
    /// rejects everything above that Nyquist rate by `attenuation` dB (images when
    /// upsampling, aliases when downsampling).
    ///
    /// # Panics
    ///
    /// If `ratio` is below `$2^{-20}$` (not positive, or a decimation by more than about a
    /// million), `passband` is not inside (0, 1), or `attenuation` is below 20 dB.
    // RULE ZERO: construction only (scalar sizing, then `with_design`).
    pub fn new(ratio: V::Element, attenuation: V::Element, passband: V::Element) -> Self {
        let one = V::Element::ONE;
        let two = one + one;
        assert!(ratio >= min_ratio::<V::Element>(), "ratio must be at least 2^-20");
        assert!(passband > V::Element::ZERO && passband < one, "passband must be inside (0, 1)");
        assert!(attenuation >= V::Element::from_int(20), "attenuation below 20 dB");
        // Band edges in cycles per input sample.
        let low = if ratio < one { ratio } else { one } / two;
        let width = (one - passband) * low;
        let cutoff = (one + passband) / two * low;
        // Kaiser's length for the attenuation and width, rounded up to an even count.
        let n = (attenuation - V::Element::from_ratio(795, 100))
            / (V::Element::from_ratio(2285, 1000) * two * V::Element::PI * width)
            + one;
        let mut taps = 2;
        while V::Element::from_int(taps as thermite::LargeInt) < n {
            taps += 2;
        }
        // Smith's rule: 2^(b/2) offsets for b-bit accuracy, b = attenuation / 6.02.
        let bits = attenuation / V::Element::from_ratio(602, 100);
        let mut phases = 16;
        while V::Element::from_int((phases * phases) as thermite::LargeInt) < two.scalar_powf(bits) {
            phases *= 2;
        }
        Self::with_design(ratio, cutoff, taps, phases, kaiser_beta(attenuation))
    }

    /// A resampler with an explicit kernel: `cutoff` (cycles per input sample, the
    /// -6 dB point), `taps` input samples (even), `phases` offsets per input sample, Kaiser
    /// `beta`.
    ///
    /// # Panics
    ///
    /// If `ratio` is below `$2^{-20}$`, `taps` is odd or zero, or `phases` is zero or above
    /// `2^23`.
    // RULE ZERO: construction only. The kernel table is the dispatched `kernel_table`.
    pub fn with_design(ratio: V::Element, cutoff: V::Element, taps: usize, phases: usize, beta: V::Element) -> Self {
        assert!(ratio >= min_ratio::<V::Element>(), "ratio must be at least 2^-20");
        assert!(taps > 0 && taps.is_multiple_of(2), "need an even tap count");
        assert!(phases > 0 && phases <= 1 << 23, "phases out of range");
        let table = kernel_table::<V>(cutoff, taps, phases, beta);
        let step = V::Element::ONE / ratio;
        let whole = <V::Element as FloatElement>::floor(step);
        // `whole <= 2^20` (the ratio bound): a power-of-two ladder, exact in f32.
        let mut step_whole = 0u64;
        for bit in (0..=20).rev() {
            let next = step_whole | (1 << bit);
            if <V::Element as FloatElement>::from_int(next as thermite::LargeInt) <= whole {
                step_whole = next;
            }
        }
        Self {
            table,
            phases,
            taps,
            hist: vec![V::ZERO; 2 * taps],
            pos: 0,
            received: 0,
            next_whole: 0,
            next_frac: V::Element::ZERO,
            step_whole,
            step_frac: step - whole,
        }
    }
}

/// The windowed-sinc kernel at `phases + 1` offsets, `taps` values each.
#[thermite::dispatch(V, outline)]
fn kernel_table<V: TranscendentalMathWithPolicy>(
    cutoff: V::Element,
    taps: usize,
    phases: usize,
    beta: V::Element,
) -> Vec<V::Element> {
    let int = |n: usize| V::splat(<V::Element as FloatElement>::from_int(n as thermite::LargeInt));
    let (fc2, beta) = (V::splat(cutoff + cutoff), V::splat(beta));
    let (half, k, p) = (int(taps / 2), int(taps), int(phases));
    let mut table = Vec::with_capacity((phases + 1) * taps);
    for row in 0..=phases {
        let mu = int(row) / p;
        for i in 0..taps {
            // tau = mu + K/2 - 1 - i: the kernel at the distance from input i of the
            // window to the output time.
            let tau = mu + half - V::ONE - int(i);
            let w = kaiser(beta, (tau + half) / k);
            table.push((fc2 * (fc2 * tau).sinc_pi() * w).extractv(0));
        }
    }
    table
}

impl<V: FloatVector> ArbitraryResampler<V> {
    /// Kernel length in input samples.
    #[inline(always)]
    pub fn taps(&self) -> usize {
        self.taps
    }

    /// Kernel offsets tabulated per input sample.
    #[inline(always)]
    pub fn phases(&self) -> usize {
        self.phases
    }

    /// The most outputs `inputs` more inputs can produce.
    // RULE ZERO: scalar counting only, no `V` arithmetic.
    pub fn max_outputs(&self, inputs: usize) -> usize {
        // Input time advances at least step_whole per output, plus the fraction.
        let per = self.step_whole as usize;
        if let Some(q) = inputs.checked_div(per) {
            return q + 1;
        }
        // Several outputs per input: at most ceil(1 / step) of them.
        let inv = V::Element::ONE / self.step_frac;
        let mut k = 1usize;
        while <V::Element as FloatElement>::from_int(k as thermite::LargeInt) < inv {
            k += 1;
        }
        (inputs + 1) * k
    }

    /// Feeds `x` and writes the outputs it completes to the front of `y`, returning how
    /// many.
    ///
    /// # Panics
    ///
    /// If `y` runs out ([`max_outputs`](Self::max_outputs) is always enough).
    #[inline(always)]
    pub fn process(&mut self, x: &[V], y: &mut [V]) -> usize {
        arbitrary_block(self, x, y)
    }

    /// Clears the history and restarts the output clock.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.hist.fill(V::ZERO);
        (self.pos, self.received, self.next_whole) = (0, 0, 0);
        self.next_frac = V::Element::ZERO;
    }
}

#[thermite::dispatch(V, outline)]
fn arbitrary_block<V: FloatVector>(r: &mut ArbitraryResampler<V>, x: &[V], y: &mut [V]) -> usize {
    let k = r.taps;
    let half = (k / 2) as u64;
    let phases = <V::Element as FloatElement>::from_int(r.phases as thermite::LargeInt);
    // Highest power of two not above the phase count: the floor ladder's first probe.
    let top = 1usize << (usize::BITS - 1 - r.phases.leading_zeros());
    let one = V::Element::ONE;
    let mut out = 0;
    for &v in x {
        r.hist[r.pos] = v;
        r.hist[r.pos + k] = v;
        r.pos = if r.pos + 1 == k { 0 } else { r.pos + 1 };
        let newest = r.received;
        r.received += 1;
        // Every output whose window ends at this input.
        while r.next_whole + half == newest {
            let window = &r.hist[r.pos..r.pos + k];
            // Offset row and the fraction between it and the next.
            let scaled = r.next_frac * phases;
            let row = floor_index(scaled, top);
            let frac = V::splat(scaled - <V::Element as FloatElement>::from_int(row as thermite::LargeInt));
            let (a, b) = (&r.table[row * k..][..k], &r.table[(row + 1) * k..][..k]);
            // y = A + frac (B - A) for the dot products A, B of the two rows: four
            // independent chains (K is even).
            let mut acc = [V::ZERO; 4];
            for ((a, b), w) in a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0).zip(window.as_chunks::<2>().0) {
                acc[0] = V::splat(a[0]).mul_adde(w[0], acc[0]);
                acc[1] = V::splat(a[1]).mul_adde(w[1], acc[1]);
                acc[2] = V::splat(b[0]).mul_adde(w[0], acc[2]);
                acc[3] = V::splat(b[1]).mul_adde(w[1], acc[3]);
            }
            let lo = acc[0] + acc[1];
            y[out] = frac.mul_adde((acc[2] + acc[3]) - lo, lo);
            out += 1;
            r.next_whole += r.step_whole;
            r.next_frac = r.next_frac + r.step_frac;
            if r.next_frac >= one {
                r.next_frac = r.next_frac - one;
                r.next_whole += 1;
            }
        }
    }
    out
}

/// `floor(x)` for `x` in `[0, 2 top)`, `top` a power of two, by a binary ladder (no
/// float-to-int casts in generic code). Every probe is at most `2 top - 1`, so `top` up to
/// `2^23` stays exact in `f32`.
#[inline(always)]
fn floor_index<E: FloatElement>(x: E, top: usize) -> usize {
    let mut idx = 0usize;
    let mut bit = top;
    while bit > 0 {
        if E::from_int((idx + bit) as thermite::LargeInt) <= x {
            idx += bit;
        }
        bit >>= 1;
    }
    idx
}

/// The smallest supported ratio, `$2^{-20}$`: keeps the input step per output below `$2^{20}$`
/// (exact integers in `f32`) and the kernel length bounded.
fn min_ratio<E: FloatElement>() -> E {
    E::ONE / E::from_int(1 << 20)
}
