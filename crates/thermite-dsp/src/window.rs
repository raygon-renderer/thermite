//! Window functions per lane, and tables of them.
//!
//! Each window is evaluated at a position `t` in 0...1 across it (0 and 1 are the two
//! ends), so lanes can sit anywhere in a window of any length: grains and
//! windowed-sinc taps evaluate it directly, and [`fill`] writes a table. The cosine-sum
//! windows are
//!
//! ```math
//! w(t) = \sum_{k=0}^{K} (-1)^k a_k \cos(2 \pi k t),
//! ```
//!
//! evaluated with one cosine and the Chebyshev recurrence `$\cos(2 \pi (k + 1) t) = 2
//! \cos(2 \pi t) \cos(2 \pi k t) - \cos(2 \pi (k - 1) t)$`. Coefficients from F. J.
//! Harris, "On the use of windows for harmonic analysis with the discrete Fourier
//! transform" (Proc. IEEE 66(1), 1978) and A. H. Nuttall, "Some windows with very good
//! sidelobe behavior" (IEEE Trans. ASSP 29(1), 1981). The Kaiser window is in
//! [`resample`](crate::resample). Windows defined only through their length, such as
//! [`chebwin`] (Dolph-Chebyshev, feature `alloc`), are tables. Pointwise windows with
//! parameters (Taylor, Tukey, generalized Gaussian, ...) are in `thermite_curves::window`.

#[cfg(feature = "alloc")]
mod chebwin;
#[cfg(feature = "alloc")]
pub use chebwin::chebwin;

use thermite::const_splat;
use thermite::element::FloatElement;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::math::policy::{DefaultPolicy, Policy};

/// A window shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Window {
    /// 1 everywhere.
    Rectangular,
    /// `(1 - cos(2 pi t)) / 2`: sidelobes -31 dB, falling 18 dB per octave.
    Hann,
    /// `0.54 - 0.46 cos(2 pi t)`: first sidelobe -43 dB.
    Hamming,
    /// Classic Blackman, `0.42 - 0.5 cos(2 pi t) + 0.08 cos(4 pi t)`: -58 dB.
    Blackman,
    /// Four-term Blackman-Harris (Harris 1978): -92 dB.
    BlackmanHarris,
    /// Nuttall's four-term window with continuous first derivative: -93 dB.
    Nuttall,
    /// Five-term flat top: amplitude error under 0.01 dB for a sine between bins.
    FlatTop,
    /// Triangle, `1 - |2 t - 1|`.
    Triangle,
}

/// The cosine series `sum_k (-1)^k a_k cos(2 pi k t)`.
#[inline(always)]
#[thermite::no_panic]
fn cosine_sum<V: TranscendentalMathWithPolicy, P: Policy, const K: usize>(a: [V; K], t: V) -> V {
    let c1 = (t + t).cos_pi_p::<P>();
    let two_c1 = c1 + c1;
    let (mut prev, mut cur) = (V::ONE, c1);
    let mut sum = a[0];
    let mut k = 1;
    while k < K {
        // (-1)^k a_k cos(2 pi k t).
        sum = if k % 2 == 1 { a[k].nmul_adde(cur, sum) } else { a[k].mul_adde(cur, sum) };
        let next = two_c1.mul_sube(cur, prev);
        (prev, cur) = (cur, next);
        k += 1;
    }
    sum
}

/// `window` at position `t` (0...1) per lane.
#[inline(always)]
#[thermite::no_panic]
pub fn window_p<V: TranscendentalMathWithPolicy, P: Policy>(window: Window, t: V) -> V {
    match window {
        Window::Rectangular => V::ONE,
        Window::Hann => cosine_sum::<V, P, 2>([V::HALF, V::HALF], t),
        Window::Hamming => cosine_sum::<V, P, 2>(
            [
                const_splat!(ratio <V::Element>: 27 / 50),
                const_splat!(ratio <V::Element>: 23 / 50),
            ],
            t,
        ),
        Window::Blackman => cosine_sum::<V, P, 3>(
            [
                const_splat!(ratio <V::Element>: 21 / 50),
                V::HALF,
                const_splat!(ratio <V::Element>: 2 / 25),
            ],
            t,
        ),
        Window::BlackmanHarris => cosine_sum::<V, P, 4>(
            [
                const_splat!(ratio <V::Element>: 35875 / 100000),
                const_splat!(ratio <V::Element>: 48829 / 100000),
                const_splat!(ratio <V::Element>: 14128 / 100000),
                const_splat!(ratio <V::Element>: 1168 / 100000),
            ],
            t,
        ),
        Window::Nuttall => cosine_sum::<V, P, 4>(
            [
                const_splat!(ratio <V::Element>: 355768 / 1000000),
                const_splat!(ratio <V::Element>: 487396 / 1000000),
                const_splat!(ratio <V::Element>: 144232 / 1000000),
                const_splat!(ratio <V::Element>: 12604 / 1000000),
            ],
            t,
        ),
        Window::FlatTop => cosine_sum::<V, P, 5>(
            [
                const_splat!(ratio <V::Element>: 215578950 / 1000000000),
                const_splat!(ratio <V::Element>: 416631580 / 1000000000),
                const_splat!(ratio <V::Element>: 277263158 / 1000000000),
                const_splat!(ratio <V::Element>: 83578947 / 1000000000),
                const_splat!(ratio <V::Element>: 6947368 / 1000000000),
            ],
            t,
        ),
        Window::Triangle => V::ONE - t.mul_adde(V::TWO, -V::ONE).abs(),
    }
}

/// [`window_p`] under the default policy.
#[inline(always)]
#[thermite::no_panic]
pub fn window<V: TranscendentalMathWithPolicy>(window: Window, t: V) -> V {
    window_p::<V, DefaultPolicy>(window, t)
}

/// Fills `out` with `window`. Symmetric (`periodic = false`): `out[n] = w(n / (N - 1))`,
/// both ends included, for filter design. Periodic: `out[n] = w(n / N)`, the first `N`
/// points of an `N + 1` symmetric window, for spectral analysis and overlap-add.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
pub fn fill<V: TranscendentalMathWithPolicy>(window: Window, out: &mut [V::Element], periodic: bool) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        // A one-point window is 1 (as in scipy), whatever its shape.
        out[0] = V::ONE.extractv(0);
        return;
    }
    let denom = if periodic { n } else { n - 1 };
    let inv = V::ONE / V::splat(<V::Element as FloatElement>::from_int(denom as thermite::LargeInt));
    let mut i = 0;
    while i < n {
        let base = V::splat(<V::Element as FloatElement>::from_int(i as thermite::LargeInt));
        let idx = base + V::indexed();
        let w = window_p::<V, DefaultPolicy>(window, idx * inv);
        let m = if n - i < V::LANES { n - i } else { V::LANES };
        let mut k = 0;
        while k < m {
            out[i + k] = w.extractv(k);
            k += 1;
        }
        i += V::LANES;
    }
}
