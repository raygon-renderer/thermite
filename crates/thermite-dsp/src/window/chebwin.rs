//! The Dolph-Chebyshev window as a sampled table.

use alloc::vec::Vec;

use thermite::element::FloatElement;
use thermite::math::ScalarMath;

/// Fills `out` with the Dolph-Chebyshev window of `out.len()` points whose sidelobes all
/// lie exactly `attenuation` dB (its magnitude is used) below the main lobe, normalized to
/// a peak of 1. As `scipy.signal.windows.chebwin(N, attenuation, sym = !periodic)`.
///
/// The window of length `M` is the one whose spectrum is a Chebyshev polynomial,
///
/// ```math
/// W(f) \propto T_{M-1}(\beta \cos \pi f), \qquad
/// \beta = \cosh\left(\frac{\operatorname{arccosh} 10^{A/20}}{M - 1}\right),
/// ```
///
/// so `$|W|$` equioscillates between 0 and `$10^{-A/20} W(0)$` outside the main lobe
/// (C. L. Dolph, "A current distribution for broadside arrays which optimizes the
/// relationship between beam width and side-lobe level", Proc. IRE 34(6), 1946): the
/// narrowest main lobe for that sidelobe level. The samples are the inverse DFT of
/// `$T_{M-1}(\beta \cos(\pi k / M))$`, summed directly (`$O(M^2)$` multiply-adds from a
/// table of `2M` cosines, using the spectrum's and the window's symmetry). Symmetric
/// (`periodic = false`): `M = N`, for filter design. Periodic: the first `N` points of the
/// `M = N + 1` window, for spectral analysis.
///
/// Unlike the shapes of [`Window`](super::Window), which are functions of the position
/// alone, this window is defined only through its length. Pointwise windows with
/// parameters (Taylor, Tukey, generalized Gaussian, Kaiser, ...) are in
/// `thermite_curves::window`.
pub fn chebwin<E: FloatElement + ScalarMath>(out: &mut [E], attenuation: E, periodic: bool) {
    let n = out.len();
    if n <= 1 {
        out.fill(E::ONE);
        return;
    }
    let m = if periodic { n + 1 } else { n };
    let int = |k: usize| E::from_int(k as thermite::LargeInt);
    let order = int(m - 1);
    let at = if attenuation < E::ZERO { -attenuation } else { attenuation };
    let r = (at * E::LN_10 / E::from_int(20)).scalar_exp();
    let beta = (r.scalar_acosh() / order).scalar_cosh();
    // T_{m-1}(x) for x >= 0.
    let cheb = |x: E| {
        if x > E::ONE {
            (order * x.scalar_acosh()).scalar_cosh()
        } else {
            (order * x.scalar_acos()).scalar_cos()
        }
    };
    // The spectrum p_k = T(beta cos(pi k / m)) satisfies p_{m-k} = (-1)^{m-1} p_k, and in
    // the sum the cosine of bin m - k carries the same sign again, so the pairs are equal
    // (for even m the middle bin is T(0) cos(odd pi / 2) = 0). w_i = p_0 + 2 sum over
    // k = 1..(m-1)/2 of p_k cos(pi k (2i - m + 1) / m).
    let half = (m - 1) / 2;
    let p: Vec<E> = (0..=half).map(|k| cheb(beta * (int(k) / int(m)).scalar_cos_pi())).collect();
    // cos(pi j / m) for j in 0..2m, indexed by the exactly reduced argument.
    let cos: Vec<E> = (0..2 * m).map(|j| (int(j) / int(m)).scalar_cos_pi()).collect();
    // w is symmetric: compute i = 0..=(m-1)/2.
    let w: Vec<E> = (0..=half)
        .map(|i| {
            let mi = m - 1 - 2 * i;
            let (mut s, mut j) = (E::ZERO, 0);
            for &pk in &p[1..] {
                j += mi;
                if j >= 2 * m {
                    j -= 2 * m;
                }
                s = pk.mul_add(cos[j], s);
            }
            p[0] + s + s
        })
        .collect();
    let peak = w.iter().fold(E::ZERO, |a, &b| if b > a { b } else { a });
    for (i, o) in out.iter_mut().enumerate() {
        let k = if i <= half { i } else { m - 1 - i };
        *o = w[k] / peak;
    }
}
