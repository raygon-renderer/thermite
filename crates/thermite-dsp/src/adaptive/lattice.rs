//! The recursive least squares lattice (a priori form with error feedback), one filter
//! per lane.

use thermite::math::policy::Policy;
use thermite::prelude::*;

use crate::policy::DefaultDspPolicy;

/// Vectors per stage: forward and backward reflection coefficients, forward and
/// backward prediction error energies, the previous a priori backward error, the
/// previous conversion factor and the joint-process (ladder) coefficient.
const STAGE: usize = 8;
const GF: usize = 0;
const GB: usize = 1;
const FE: usize = 2;
const BE: usize = 3;
const BP: usize = 4;
const CP: usize = 5;
const KAPPA: usize = 6;
const IBE: usize = 7;

/// Exponentially weighted least squares lattice (LSL) adaptive filter of `M` stages per
/// lane, lanes = independent channels: the a priori LSL with error feedback (F. Ling, D.
/// Manolakis, J. G. Proakis, "Numerically robust least-squares lattice-ladder
/// algorithms with direct updating of the reflection coefficients", IEEE Trans. ASSP
/// 34(4), 1986; S. Haykin, "Adaptive Filter Theory", 4th ed., 2002, ch. 12) with
/// joint-process estimation.
///
/// After `n` samples, order `m` (`1 <= m <= M`) of the ladder holds the solution of the
/// regularized, exponentially weighted least squares problem over the last `m` inputs
///
/// ```math
/// w_m(n) = \arg\min_w \sum_{i=1}^{n} \lambda^{n-i} \left(d(i) - w^T x_m(i)\right)^2
///   + \delta \lambda^n \sum_{k=0}^{m-1} \lambda^{-k} w_k^2
/// ```
///
/// for every `m` at once, with forgetting factor `lambda` (`0 < lambda <= 1`),
/// regularization `delta > 0` and the prewindowed regressor `x_m(i) = (x(i), ...,
/// x(i - m + 1))`. The regularization weights tap `k` by `lambda^{-k}`, the one weighting
/// consistent with the time shift between orders that the lattice relies on (the
/// initial correlation `delta diag(lambda^{-k})` gives every forward prediction energy
/// the initial value `delta` and backward energy `m` the value `delta lambda^{-m}`).
/// With `lambda = 1` it is the `delta I` of [`Rls`](super::Rls), and otherwise the two
/// differ by a term that decays as `lambda^n`.
///
/// The taps are never formed: each sample runs the input through `M` lattice stages
/// (forward and backward prediction errors, orthogonal across orders) and the desired
/// signal down the ladder, and returns the a priori error `d(n) - w_m(n-1)^T x_m(n)` of
/// every order ([`adapt_orders`](Self::adapt_orders)). The error feedback form updates
/// the reflection and ladder coefficients directly from the a priori errors instead of
/// as ratios of running correlations, which keeps them consistent in finite precision.
///
/// Memory, in the caller's buffer ([`buffer_len`](Self::buffer_len)): seven vectors of
/// lanes per stage. Cost per sample: about `13 M` multiply-adds and `3 M` divisions,
/// against the `O(M^2)` of [`Rls`](super::Rls), with the same convergence. Energies are
/// floored at `MIN_POSITIVE / epsilon` so that silent input (which shrinks them as
/// `lambda^n`) never divides by zero.
#[derive(Debug, Clone, Copy)]
pub struct Lsl<V> {
    len: usize,
    lambda: V,
    delta: V,
    /// The stages still need their initial values.
    fresh: bool,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Lsl<V> {
    /// A lattice of `len` stages per lane with forgetting factor `lambda` and
    /// regularization `delta` on every lane.
    ///
    /// # Panics
    ///
    /// If `len` is zero, `lambda` is not in `(0, 1]`, `delta` is not positive or
    /// [`buffer_len`](Self::buffer_len) would overflow `usize`.
    #[inline(always)]
    #[may_panic]
    pub fn new(len: usize, lambda: V::Element, delta: V::Element) -> Self {
        assert!(len > 0, "at least one stage");
        assert!(len.checked_mul(STAGE * V::LANES).is_some(), "buffer length overflows usize");
        assert!(lambda > V::Element::ZERO && lambda <= V::Element::ONE, "lambda must be in (0, 1]");
        assert!(delta > V::Element::ZERO, "delta must be positive");
        Self {
            len,
            lambda: V::splat(lambda),
            delta: V::splat(delta),
            fresh: true,
        }
    }

    /// Stages (the highest order) per lane.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false`: [`new`](Self::new) rejects zero stages.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Length of the buffer this filter needs, in elements.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        STAGE * self.len * V::LANES
    }

    /// Takes input `x` and desired `d` per lane and updates the lattice to the least
    /// squares solution including this sample. Returns the order-`M` a priori estimate
    /// `y` and error `e = d - y` (from the solution before the update).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`adapt_unchecked`](Self::adapt_unchecked) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn adapt(&mut self, buf: &mut [V::Element], x: V, d: V) -> (V, V) {
        self.adapt_p::<DefaultDspPolicy>(buf, x, d)
    }

    /// [`adapt`](Self::adapt) with no bounds checks on `buf`: nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn adapt_unchecked(&mut self, buf: &mut [V::Element], x: V, d: V) -> (V, V) {
        // SAFETY: this function's contract.
        unsafe { self.step_unchecked::<DefaultDspPolicy>(buf, x, d, None) }
    }

    /// [`adapt`](Self::adapt) under policy `P`: below `Best` precision the forward
    /// reflection update multiplies by the stage's stored `1 / B` instead of dividing
    /// (relative error of the update term about two roundings). `Best` divides.
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`adapt_unchecked_p`](Self::adapt_unchecked_p) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn adapt_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V, d: V) -> (V, V) {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than buffer_len()");
        // SAFETY: just checked.
        unsafe { self.step_unchecked::<P>(buf, x, d, None) }
    }

    /// [`adapt_p`](Self::adapt_p) with no bounds checks on `buf`: nothing in it can
    /// panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn adapt_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V, d: V) -> (V, V) {
        // SAFETY: this function's contract.
        unsafe { self.step_unchecked::<P>(buf, x, d, None) }
    }

    /// [`adapt`](Self::adapt), also writing the a priori error of every order: row `m`
    /// of `errors` (`V::LANES` elements) is the error of order `m + 1`, so
    /// `d - errors[m]` is the estimate of the best `m + 1`-tap filter.
    ///
    /// # Panics
    ///
    /// If `errors.len() != len() * V::LANES` or `buf` is shorter than
    /// [`buffer_len`](Self::buffer_len).
    #[inline(always)]
    #[may_panic]
    pub fn adapt_orders(&mut self, buf: &mut [V::Element], x: V, d: V, errors: &mut [V::Element]) -> (V, V) {
        assert_eq!(errors.len(), self.len * V::LANES, "one row of errors per order");
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than buffer_len()");
        // SAFETY: just checked.
        unsafe { self.step_unchecked::<DefaultDspPolicy>(buf, x, d, Some(errors)) }
    }

    /// One sample through every stage; `errors`, when given, takes one row per order.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    unsafe fn step_unchecked<P: Policy>(&mut self, buf: &mut [V::Element], x: V, d: V, errors: Option<&mut [V::Element]>) -> (V, V) {
        let l = V::LANES;
        // SAFETY: this function's contract (`new` rules out overflow).
        let buf = unsafe { buf.get_unchecked_mut(..STAGE * self.len * l) };
        if self.fresh {
            init_stages::<V>(buf, self.delta, self.lambda);
            self.fresh = false;
        }
        let (lambda, lo) = (self.lambda, super::lms::floor::<V>());
        // Order-0 errors are the input itself (forward and backward) and `d`, and the
        // conversion factor of the empty regressor is 1.
        let mut c = (x, x, V::ONE, d);
        // One row per stage (`adapt_orders` checks the length).
        let mut rows = errors.map(|e| e.chunks_exact_mut(l));
        for st in buf.chunks_exact_mut(STAGE * l) {
            c = stage::<V, P>(st, lambda, lo, c);
            if let Some(row) = rows.as_mut().and_then(Iterator::next) {
                c.3.copy_to_slice(row);
            }
        }
        (d - c.3, c.3)
    }

    /// [`adapt`](Self::adapt) over time-major rows of `V::LANES` samples: `x` and `d`
    /// in, the order-`M` a priori errors out in `e` (all the same length, a whole number
    /// of rows).
    ///
    /// # Panics
    ///
    /// If the lengths differ or are not whole rows.
    #[inline(always)]
    #[may_panic]
    pub fn run(&mut self, buf: &mut [V::Element], x: &[V::Element], d: &[V::Element], e: &mut [V::Element]) {
        run_lsl::<V, DefaultDspPolicy>(self, buf, x, d, e);
    }

    /// [`run`](Self::run) under policy `P` (see [`adapt_p`](Self::adapt_p)).
    #[inline(always)]
    #[may_panic]
    pub fn run_p<P: Policy>(&mut self, buf: &mut [V::Element], x: &[V::Element], d: &[V::Element], e: &mut [V::Element]) {
        run_lsl::<V, P>(self, buf, x, d, e);
    }

    /// Restarts the least squares problem: every stage returns to its initial state
    /// (the solution of every order back to zero, the history cleared).
    #[inline(always)]
    pub fn reset(&mut self, _buf: &mut [V::Element]) {
        self.fresh = true;
    }
}

/// One stage's time update: the order-`m` errors and conversion factor `(eta, beta, gamma,
/// alpha)` in, stage state `st` updated, the order-`m + 1` ones out.
#[inline(always)]
#[thermite::no_panic]
fn stage<V: FloatVector, P: Policy>(st: &mut [V::Element], lambda: V, lo: V, (eta, beta, gamma, alpha): (V, V, V, V)) -> (V, V, V, V) {
    let l = V::LANES;
    // Callers pass whole `STAGE * l` chunks; the guard lets the offsets below be proven.
    let Some(st) = st.get_mut(..STAGE * l) else {
        return (eta, beta, gamma, alpha);
    };
    let (gf, gb, fe, be) = (load::<V>(st, GF), load::<V>(st, GB), load::<V>(st, FE), load::<V>(st, BE));
    let (bp, cp, kappa) = (load::<V>(st, BP), load::<V>(st, CP), load::<V>(st, KAPPA));
    let fe_new = (cp * eta).mul_adde(eta, lambda * fe).max(lo);
    let eta_next = gf.mul_adde(bp, eta);
    let beta_next = gb.mul_adde(eta, bp);
    // Below Best precision the forward update multiplies by the stored `1 / B` (one
    // divide less per stage). Best divides.
    let gf_new = if crate::policy::accurate::<P>() {
        gf - (cp * bp) * eta_next / be
    } else {
        ((cp * bp) * eta_next).nmul_adde(load::<V>(st, IBE), gf)
    };
    let gb_new = gb - (cp * eta) * beta_next / fe_new;
    let gb2 = gamma * beta;
    let be_new = gb2.mul_adde(beta, lambda * be).max(lo);
    let inv_be = V::ONE / be_new;
    let alpha_next = kappa.nmul_adde(beta, alpha);
    let kappa_new = (gb2 * alpha_next).mul_adde(inv_be, kappa);
    // `gamma_{m+1} = gamma_m - gamma_m^2 beta_m^2 / B_m(n)`, in the form that stays
    // positive in finite precision.
    let gamma_next = gamma * (lambda * be) * inv_be;

    gf_new.copy_to_slice(&mut st[GF * l..][..l]);
    gb_new.copy_to_slice(&mut st[GB * l..][..l]);
    fe_new.copy_to_slice(&mut st[FE * l..][..l]);
    be_new.copy_to_slice(&mut st[BE * l..][..l]);
    inv_be.copy_to_slice(&mut st[IBE * l..][..l]);
    beta.copy_to_slice(&mut st[BP * l..][..l]);
    gamma.copy_to_slice(&mut st[CP * l..][..l]);
    kappa_new.copy_to_slice(&mut st[KAPPA * l..][..l]);
    (eta_next, beta_next, gamma_next, alpha_next)
}

/// Quantity `q` of one stage.
#[inline(always)]
#[thermite::no_panic]
fn load<V: FloatVector>(st: &[V::Element], q: usize) -> V {
    let l = V::LANES;
    V::from_slice(&st[q * l..][..l])
}

/// Initial stage state: zero coefficients and errors, conversion factors 1, forward
/// energies `delta` and backward energy `m` equal to `delta lambda^{-m}`, held at
/// `1 / MIN_POSITIVE` so that it and its reciprocal stay finite and nonzero.
#[inline(always)]
#[thermite::no_panic]
fn init_stages<V: FloatVector>(buf: &mut [V::Element], delta: V, lambda: V) {
    let l = V::LANES;
    buf.fill(V::Element::ZERO);
    let inv_lambda = V::ONE / lambda;
    let cap = V::ONE / V::MIN_POSITIVE;
    let mut b0 = delta;
    for st in buf.chunks_exact_mut(STAGE * l) {
        delta.copy_to_slice(&mut st[FE * l..][..l]);
        b0.copy_to_slice(&mut st[BE * l..][..l]);
        (V::ONE / b0).copy_to_slice(&mut st[IBE * l..][..l]);
        V::ONE.copy_to_slice(&mut st[CP * l..][..l]);
        b0 = (b0 * inv_lambda).min(cap);
    }
}

#[thermite::dispatch(V, outline)]
fn run_lsl<V: FloatVector, P: Policy>(lsl: &mut Lsl<V>, buf: &mut [V::Element], x: &[V::Element], d: &[V::Element], e: &mut [V::Element]) {
    let l = V::LANES;
    assert!(
        x.len() == d.len() && x.len() == e.len() && x.len().is_multiple_of(l),
        "x, d and e must be the same whole number of rows"
    );
    let rows = x.len() / l;
    let pairs = rows / 2;
    if pairs > 0 {
        let st_buf = &mut buf[..STAGE * lsl.len * l];
        if lsl.fresh {
            init_stages::<V>(st_buf, lsl.delta, lsl.lambda);
            lsl.fresh = false;
        }
        let (lambda, lo) = (lsl.lambda, super::lms::floor::<V>());
        // Two samples as a wavefront: stage m of sample n beside stage m - 1 of sample
        // n + 1, which needs only that stage's state after sample n. The two chains are
        // independent, and each stage still sees the same operations in the same order.
        for p in 0..pairs {
            let (ta, tb) = (2 * p * l, (2 * p + 1) * l);
            let (xa, da) = (V::from_slice(&x[ta..][..l]), V::from_slice(&d[ta..][..l]));
            let (xb, db) = (V::from_slice(&x[tb..][..l]), V::from_slice(&d[tb..][..l]));
            let (mut a, mut b) = ((xa, xa, V::ONE, da), (xb, xb, V::ONE, db));
            let mut prev: Option<&mut [V::Element]> = None;
            for st in st_buf.chunks_exact_mut(STAGE * l) {
                a = stage::<V, P>(&mut *st, lambda, lo, a);
                if let Some(q) = prev.take() {
                    b = stage::<V, P>(q, lambda, lo, b);
                }
                prev = Some(st);
            }
            if let Some(q) = prev {
                b = stage::<V, P>(q, lambda, lo, b);
            }
            a.3.copy_to_slice(&mut e[ta..][..l]);
            b.3.copy_to_slice(&mut e[tb..][..l]);
        }
    }
    if rows % 2 == 1 {
        let t = (rows - 1) * l;
        let (_, err) = lsl.adapt_p::<P>(buf, V::from_slice(&x[t..][..l]), V::from_slice(&d[t..][..l]));
        err.copy_to_slice(&mut e[t..][..l]);
    }
}
