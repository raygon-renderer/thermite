//! 2x oversampling around a node.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::node::Node;

/// Taps of a 43-tap minimum-phase halfband lowpass, in units of `1e-14`. It is the
/// homomorphic minimum-phase form of an 85-tap Kaiser-windowed linear-phase design
/// (cutoff 0.22, transition 0.06, 80 dB). The values equal fundsp's `HALFBAND_MIN`
/// decimal literals digit for digit.
pub const HALFBAND_MIN_E14: [i64; 43] = [
    4735523390000,
    18198804000000,
    34914843400000,
    39274813500000,
    21823086700000,
    -5318428430000,
    -17918656600000,
    -7344880070000,
    8945241030000,
    10086855600000,
    -2086814510000,
    -8825109890000,
    -2076407770000,
    6225875550000,
    4077762550000,
    -3522580900000,
    -4574078700000,
    1270334440000,
    4143761360000,
    330799834000,
    -3246082060000,
    -1278563550000,
    2216590330000,
    1678037110000,
    -1274069740000,
    -1681773670000,
    535518220000,
    1447615810000,
    -37065178100,
    -1111401830000,
    -240622311000,
    771596027000,
    348227062000,
    -486763558000,
    -345536353000,
    279880054000,
    286736431000,
    -148746153000,
    -211827989000,
    77268411300,
    144384114000,
    -44980704800,
    -94194526500,
];

/// Number of halfband taps.
pub const HALFBAND_LEN: usize = 43;

/// Input history ring (power of two, at least the 22 even-phase taps).
const IN_RING: usize = 32;
/// Inner output history ring (power of two, at least the 43 taps).
const OUT_RING: usize = 64;

/// Runs an inner node at twice the sample rate. Each input
/// sample is upsampled by zero stuffing and the halfband lowpass `h` (polyphase: the
/// even taps make the first inner sample, the odd taps the second, both times 2 for
/// the stuffed zeros), the inner node ticks twice, and the two outputs are decimated
/// through `h` again.
///
/// [`new`](Self::new) applies `h` as the causal minimum-phase filter it was designed
/// as, about 3 samples of delay at the outer rate. [`max_phase`](Self::max_phase) meets
/// each tap with the sample `42 - k` steps back instead of `k`, filtering with `h`
/// reversed: the maximum-phase filter (same magnitude response, about 39 samples of
/// delay). fundsp's `Oversampler` tick computes this one.
///
/// The inner node must be set up for twice the outer sample rate. Both histories live
/// in the node (fixed sizes, no buffer).
#[derive(Debug, Clone, Copy)]
pub struct Oversampler<V, X> {
    /// The node run at twice the outer rate.
    pub inner: X,
    /// The filter as applied: `taps[k]` weights the sample `k` steps back (inner rate).
    taps: [V; HALFBAND_LEN],
    /// Inputs, written twice (`i` and `i + IN_RING`) so the newest 22 are contiguous.
    xs: [V; 2 * IN_RING],
    /// Inner outputs, written twice like `xs`.
    zs: [V; 2 * OUT_RING],
    i: usize,
    j: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector, X> Oversampler<V, X> {
    /// Oversampling with the minimum-phase halfband (low delay).
    #[inline(always)]
    pub fn new(inner: X) -> Self {
        let mut taps = [V::ZERO; HALFBAND_LEN];
        for k in 0..HALFBAND_LEN {
            taps[k] = tap::<V>(k);
        }
        Self::with_taps(inner, taps)
    }

    /// Oversampling with the halfband applied reversed. This makes the filter
    /// maximum-phase (the impulse peaks about 41 samples late instead of about 3).
    #[inline(always)]
    pub fn max_phase(inner: X) -> Self {
        let mut taps = [V::ZERO; HALFBAND_LEN];
        for k in 0..HALFBAND_LEN {
            taps[k] = tap::<V>(HALFBAND_LEN - 1 - k);
        }
        Self::with_taps(inner, taps)
    }

    #[inline(always)]
    fn with_taps(inner: X, taps: [V; HALFBAND_LEN]) -> Self {
        Self {
            inner,
            taps,
            xs: [V::ZERO; 2 * IN_RING],
            zs: [V::ZERO; 2 * OUT_RING],
            i: 0,
            j: 0,
        }
    }

    /// The filter taps as applied, `taps[k]` on the sample `k` inner-rate steps back.
    #[inline(always)]
    pub fn taps(&self) -> &[V; HALFBAND_LEN] {
        &self.taps
    }

    /// Pushes one inner output.
    #[inline(always)]
    fn push_out(&mut self, z: V) {
        self.j = (self.j + 1) & (OUT_RING - 1);
        self.zs[self.j] = z;
        self.zs[self.j + OUT_RING] = z;
    }
}

/// `HALFBAND_MIN[k]` as a lane value.
#[inline(always)]
#[thermite::no_panic]
fn tap<V: FloatVector>(k: usize) -> V {
    V::splat(V::Element::from_ratio(HALFBAND_MIN_E14[k], 100_000_000_000_000))
}

impl<V: FloatVector, X: Node<V>> Node<V> for Oversampler<V, X> {
    const LATENCY: usize = 2 * X::LATENCY + 4;
    const FMA_OPS: usize = 2 * X::FMA_OPS + 2 * HALFBAND_LEN + 2;

    #[inline(always)]
    fn tick_p<P: Policy>(&mut self, x: V) -> V {
        self.i = (self.i + 1) & (IN_RING - 1);
        self.xs[self.i] = x;
        self.xs[self.i + IN_RING] = x;
        // x[n - m] = recent[21 - m].
        let recent: &[V; 22] = self.xs[self.i + IN_RING - 21..][..22].try_into().expect("22 inputs");

        // Inner sample 2n: taps 2m on x[n - m]. Inner sample 2n + 1: taps 2m + 1 on x[n - m].
        let (mut even, mut odd) = (V::ZERO, V::ZERO);
        for m in 0..22 {
            even = self.taps[2 * m].mul_adde(recent[21 - m], even);
        }
        for m in 0..21 {
            odd = self.taps[2 * m + 1].mul_adde(recent[21 - m], odd);
        }

        let z0 = self.inner.tick_p::<P>(even * V::TWO);
        self.push_out(z0);
        let z1 = self.inner.tick_p::<P>(odd * V::TWO);
        self.push_out(z1);

        // out[n] = sum_k taps[k] z[2n + 1 - k], z[2n + 1 - k] = window[42 - k].
        let window: &[V; HALFBAND_LEN] = self.zs[self.j + OUT_RING - 42..][..HALFBAND_LEN]
            .try_into()
            .expect("43 outputs");
        let mut out = V::ZERO;
        for k in 0..HALFBAND_LEN {
            out = self.taps[k].mul_adde(window[42 - k], out);
        }
        out
    }

    /// Clears both histories and resets the inner node.
    #[inline(always)]
    fn reset(&mut self) {
        self.xs = [V::ZERO; 2 * IN_RING];
        self.zs = [V::ZERO; 2 * OUT_RING];
        self.i = 0;
        self.j = 0;
        self.inner.reset();
    }
}
