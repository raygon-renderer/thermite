//! Real-input transforms: r2c and c2r, lane-batched.
//!
//! Each lane is an independent real signal of even length `N`. The forward
//! transform packs the signal as `N/2` complex values `$z_n = x_{2n} + i x_{2n+1}$`,
//! runs the `N/2` complex FFT, and untangles the result with one post-pass over the
//! bin pairs `(k, N/2 - k)`:
//!
//! ```math
//! X_k = \tfrac{1}{2}\left(Z_k + \overline{Z_{N/2-k}}\right)
//!     - \tfrac{i}{2} W^k \left(Z_k - \overline{Z_{N/2-k}}\right),
//! \qquad W = e^{-2 \pi i / N}
//! ```
//!
//! The inverse runs the same algebra backwards (a pre-pass, then the inverse `N/2`
//! complex FFT). Every step is a vertical vector op, so the lane count never shows.
//!
//! # Layout
//!
//! Both sides are `[C]` blocks, `C = Complex<V>`:
//!
//! * **Signal**: `N/2` blocks. Block `n` holds sample `2n` of every lane in `re` and
//!   sample `2n + 1` in `im`, so viewed as scalars it is plain `[sample][lane]`. The
//!   packing into `z` is therefore free.
//! * **Spectrum**: `N/2 + 1` blocks, block `k` = bin `k` of every lane. DC and
//!   Nyquist are written with an imaginary part of exactly zero. The inverse ignores
//!   whatever imaginary part they carry.
//!
//! # Normalization
//!
//! The same convention as the complex plans: [`Normalization::None`] by default in
//! both directions, so `inverse(forward(x)) == N * x`. The scale is folded into the
//! post-/pre-pass, so it costs nothing.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thermite::prelude::*;
use thermite::simd::{NativeSimd, Simd};
use thermite::swizzle::Swizzle;
use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use crate::algorithm::stockham::RealElement;
use crate::buffers::{AlignedComplex, LaneMajor};
use crate::plan::{Plan, PlanCore, Planner, SinglePlan, execute_core};
use crate::policy::{DefaultFft, FftPolicy, codegen_switch, denormal_guard, flush_switch};
use crate::{Direction, FftReal, Normalization};
use core::marker::PhantomData;

/// A planned lane-batched real transform of length `N` (forward r2c or inverse c2r).
///
/// Built by [`Planner::plan_real`]. Executed through [`RealPlan::execute_batched`]
/// (dispatched) or [`execute_real_generic`] (from inside a caller's dispatch context).
#[derive(Debug)]
pub struct RealPlan<E: FftReal, P: FftPolicy = DefaultFft> {
    core: RealPlanCore<E>,
    policy: PhantomData<fn() -> P>,
}

/// A [`RealPlan`]'s data, without its policy type (see [`PlanCore`](crate::plan::PlanCore)).
#[derive(Debug)]
pub(crate) struct RealPlanCore<E: FftReal> {
    /// Real signal length `N`.
    len: usize,
    /// The `N/2` complex plan, unnormalized. Scaling happens in the split pass.
    inner: PlanCore<E>,
    /// `$W^k = e^{-2 \pi i k / N}$` for `k` in `0..=N/4`.
    twiddles: Box<[Complex<E>]>,
    direction: Direction,
    normalization: Normalization,
    /// The straight-line real body's table ([`crate::small_real`]) for lengths it covers.
    small: Option<Box<[E]>>,
}

impl<E: FftReal, P: FftPolicy> RealPlan<E, P> {
    /// Benchmark/test hook: attach (`true`, where one exists) or drop the straight-line body.
    #[doc(hidden)]
    #[must_use]
    pub fn __with_small_body(mut self, on: bool) -> Self {
        let c = &mut self.core;
        let fwd = matches!(c.direction, Direction::Forward);
        c.small = (on && crate::small_real::real_planar_covers(c.len, fwd))
            .then(|| crate::small_real::build_real_planar_table::<E>(c.len, c.direction));
        self
    }

    /// Whether this plan runs the straight-line real body.
    #[doc(hidden)]
    #[must_use]
    pub fn __uses_small_body(&self) -> bool {
        self.core.small.is_some()
    }

    /// The real signal length `N`.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.core.len
    }

    /// Whether this plans a zero-length transform. (Never: `N >= 2`.)
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.core.len == 0
    }

    /// Spectrum bins per lane: `N/2 + 1`.
    #[inline(always)]
    #[must_use]
    pub const fn bins(&self) -> usize {
        self.core.len / 2 + 1
    }

    /// Forward or inverse.
    #[inline(always)]
    #[must_use]
    pub const fn direction(&self) -> Direction {
        self.core.direction
    }

    /// Choose the normalization applied by the transform.
    #[must_use]
    pub fn with_normalization(mut self, normalization: Normalization) -> Self {
        self.core.normalization = normalization;
        self
    }

    /// Blocks of `C` the vector API ([`execute_real_generic`]) needs as scratch, at any block
    /// width: `N/2`, or more when the `N/2` complex plan needs extra working space (Bluestein).
    #[inline(always)]
    #[must_use]
    pub fn scratch_blocks(&self) -> usize {
        self.core.inner.scratch_blocks().max(self.core.len / 2)
    }
}

impl<E: FftReal> RealPlanCore<E> {
    /// The scale the split pass applies.
    fn scale(&self) -> E {
        crate::plan::element_scale(self.normalization, self.len)
    }
}

impl<E: FftReal, P: FftPolicy> Planner<E, P> {
    /// Plan a lane-batched forward real transform (r2c) of `len` samples.
    ///
    /// # Panics
    ///
    /// As [`Self::plan_real`].
    #[must_use]
    pub fn plan_real_forward(&self, len: usize) -> RealPlan<E, P> {
        self.plan_real(len, Direction::Forward)
    }

    /// Plan a lane-batched inverse real transform (c2r) of `len` samples.
    /// Unnormalized by default.
    ///
    /// # Panics
    ///
    /// As [`Self::plan_real`].
    #[must_use]
    pub fn plan_real_inverse(&self, len: usize) -> RealPlan<E, P> {
        self.plan_real(len, Direction::Inverse)
    }

    /// Plan a lane-batched real transform of `len` samples in either direction.
    ///
    /// # Panics
    ///
    /// Panics unless `len >= 2` is even.
    #[must_use]
    pub fn plan_real(&self, len: usize, direction: Direction) -> RealPlan<E, P> {
        assert!(
            len >= 2 && len.is_multiple_of(2),
            "real FFT length must be even and at least 2, got {len}"
        );

        let half = len / 2;
        let inner = self.plan_preserving(half, direction).into_core();
        let g = Self::plan_gen();

        let mut twiddles = Vec::with_capacity(half / 2 + 1);
        let mut k = 0;
        while k <= half / 2 {
            twiddles.push(g.twiddle(k, len, Direction::Forward));
            k += 1;
        }

        let core = RealPlanCore {
            len,
            inner,
            twiddles: twiddles.into_boxed_slice(),
            direction,
            normalization: Normalization::None,
            small: (g.unroll && crate::small_real::real_planar_covers(len, matches!(direction, Direction::Forward)))
                .then(|| crate::small_real::build_real_planar_table::<E>(len, direction)),
        };
        RealPlan { core, policy: PhantomData }
    }
}

/// Run a real plan over `[C]` blocks, generic over any complex vector type.
///
/// Forward: `src` is the signal (`N/2` blocks), `dst` the spectrum (`N/2 + 1`).
/// Inverse: the reverse. `scratch` is [`RealPlan::scratch_blocks`] blocks (`N/2`, or more
/// for a Bluestein inner plan). See the module docs for the layouts.
///
/// `#[inline(always)]`: call it from inside a `#[dispatch]` function.
///
/// # Panics
///
/// Panics if any buffer has the wrong length.
#[inline(always)]
pub fn execute_real_generic<C: ComplexVector>(plan: &RealPlan<RealElement<C>>, src: &[C], dst: &mut [C], scratch: &mut [C])
where
    RealElement<C>: FftReal,
{
    execute_real_core::<C, true, false>(&plan.core, src, dst, scratch);
}

/// [`execute_real_generic`] for a plan of any policy `P`: runs `P`'s executor. Denormals are
/// the caller's, as in [`execute_generic_p`](crate::execute_generic_p).
///
/// # Panics
///
/// As [`execute_real_generic`].
#[inline(always)]
pub fn execute_real_generic_p<C: ComplexVector, P: FftPolicy>(
    plan: &RealPlan<RealElement<C>, P>,
    src: &[C],
    dst: &mut [C],
    scratch: &mut [C],
) where
    RealElement<C>: FftReal,
{
    let core = &plan.core;
    thermite::const_match! { (crate::policy::unrolled::<P>(), crate::policy::compact::<P>());
        (true, true) => execute_real_core::<C, true, true>(core, src, dst, scratch),
        (true, false) => execute_real_core::<C, true, false>(core, src, dst, scratch),
        (false, true) => execute_real_core::<C, false, true>(core, src, dst, scratch),
        _ => execute_real_core::<C, false, false>(core, src, dst, scratch),
    }
}

/// The buffer lengths (in blocks) `execute_real_generic` accepts, as an error.
#[inline(always)]
fn check_real_generic<C: ComplexVector>(
    core: &RealPlanCore<RealElement<C>>,
    src: usize,
    dst: usize,
    scratch: usize,
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    use crate::ExecuteError;

    let h = core.len / 2;
    let (src_want, dst_want) = match core.direction {
        Direction::Forward => (h, h + 1),
        Direction::Inverse => (h + 1, h),
    };
    if src != src_want {
        return Err(ExecuteError::Input { expected: src_want, found: src });
    }
    if dst != dst_want {
        return Err(ExecuteError::Output { expected: dst_want, found: dst });
    }
    let needed = core.inner.scratch_blocks().max(h);
    if scratch < needed {
        return Err(ExecuteError::Scratch { needed, found: scratch });
    }
    Ok(())
}

/// [`execute_real_generic`], reporting a wrong buffer instead of panicking. Lengths are in
/// blocks.
///
/// # Errors
///
/// If `src` or `dst` is not the plan's signal or spectrum length (`N/2` or `N/2 + 1` blocks,
/// by direction), or `scratch` is shorter than [`RealPlan::scratch_blocks`]. Nothing is
/// written in that case.
#[inline(always)]
pub fn try_execute_real_generic<C: ComplexVector>(
    plan: &RealPlan<RealElement<C>>,
    src: &[C],
    dst: &mut [C],
    scratch: &mut [C],
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    check_real_generic::<C>(&plan.core, src.len(), dst.len(), scratch.len())?;

    execute_real_generic::<C>(plan, src, dst, scratch);
    Ok(())
}

/// [`execute_real_generic_p`], reporting a wrong buffer instead of panicking.
///
/// # Errors
///
/// As [`try_execute_real_generic`].
#[inline(always)]
pub fn try_execute_real_generic_p<C: ComplexVector, P: FftPolicy>(
    plan: &RealPlan<RealElement<C>, P>,
    src: &[C],
    dst: &mut [C],
    scratch: &mut [C],
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    check_real_generic::<C>(&plan.core, src.len(), dst.len(), scratch.len())?;

    execute_real_generic_p::<C, P>(plan, src, dst, scratch);
    Ok(())
}

/// [`execute_real_generic`] with the codegen choices as parameters (see
/// [`crate::plan::execute_core`]).
#[inline(always)]
pub(crate) fn execute_real_core<C: ComplexVector, const U: bool, const T: bool>(
    plan: &RealPlanCore<RealElement<C>>,
    src: &[C],
    dst: &mut [C],
    scratch: &mut [C],
) where
    RealElement<C>: FftReal,
{
    match plan.direction {
        Direction::Forward => r2c::<C, U, T>(plan, src, dst, scratch),
        Direction::Inverse => c2r::<C, U, T>(plan, src, dst, scratch),
    }
}

#[inline(always)]
fn splat_twiddle<C: ComplexVector>(w: Complex<RealElement<C>>) -> C {
    C::from_parts(C::Real::splat(w.re), C::Real::splat(w.im))
}

/// Forward split of one bin pair: `(X_k, X_{N/2-k})` from `(Z_k, Z_{N/2-k})`.
/// `half` is `scale / 2`.
#[inline(always)]
fn split_pair<C: ComplexVector>(a: C, b: C, w: C, half: C::Real) -> (C, C) {
    let (ar, ai, br, bi) = (a.re(), a.im(), b.re(), b.im());

    // Fe = (a + conj b) / 2, Fo = -i (a - conj b) / 2.
    let er = (ar + br) * half;
    let ei = (ai - bi) * half;
    let fo = C::from_parts((ai + bi) * half, (br - ar) * half);

    let t = fo * w;
    let (tr, ti) = (t.re(), t.im());

    (C::from_parts(er + tr, ei + ti), C::from_parts(er - tr, ti - ei))
}

/// The whole transform through the straight-line real body, if the plan has one. `true` if it
/// ran. Plain `Complex<V>` blocks only: composite elements keep the complex plan and split pass
/// (lib build time), as in [`execute_generic`].
#[inline(always)]
fn run_small<C: ComplexVector, const U: bool>(plan: &RealPlanCore<RealElement<C>>, src: &[C], dst: &mut [C]) -> bool
where
    RealElement<C>: FftReal,
{
    if const { U && size_of::<C>() == 2 * C::LANES * size_of::<RealElement<C>>() }
        && let Some(k) = &plan.small
    {
        let scale = match plan.normalization {
            Normalization::None => None,
            _ => Some(C::Real::splat(plan.scale())),
        };
        let fwd = matches!(plan.direction, Direction::Forward);
        crate::small_real::run_real_planar::<C>(plan.len, fwd, src, dst, k, scale);
        return true;
    }
    false
}

#[inline(always)]
fn r2c<C: ComplexVector, const U: bool, const T: bool>(plan: &RealPlanCore<RealElement<C>>, src: &[C], dst: &mut [C], scratch: &mut [C])
where
    RealElement<C>: FftReal,
{
    let h = plan.len / 2;

    assert_eq!(src.len(), h, "r2c signal must be N/2 = {h} blocks");
    assert_eq!(dst.len(), h + 1, "r2c spectrum must be N/2 + 1 = {} blocks", h + 1);
    let need = plan.inner.scratch_blocks().max(h);
    assert!(scratch.len() >= need, "r2c scratch must be at least {need} blocks");

    if run_small::<C, U>(plan, src, dst) {
        return;
    }

    let (data, _) = dst.split_at_mut(h);
    data.copy_from_slice(src);

    execute_core::<C, U, T>(&plan.inner, data, scratch);

    let s = plan.scale();
    let half = C::Real::splat(s * RealElement::<C>::from_f64(0.5));
    let full = C::Real::splat(s);
    let zero = <C::Real as NumericVector>::ZERO;

    let z0 = dst[0];
    dst[0] = C::from_parts((z0.re() + z0.im()) * full, zero);
    dst[h] = C::from_parts((z0.re() - z0.im()) * full, zero);

    // Write `h - k` before `k`, so at `k == h/2` the `X_k` form wins.
    let mut k = 1;
    while k <= h / 2 {
        let (x, y) = split_pair(dst[k], dst[h - k], splat_twiddle::<C>(plan.twiddles[k]), half);
        dst[h - k] = y;
        dst[k] = x;
        k += 1;
    }
}

#[inline(always)]
fn c2r<C: ComplexVector, const U: bool, const T: bool>(plan: &RealPlanCore<RealElement<C>>, src: &[C], dst: &mut [C], scratch: &mut [C])
where
    RealElement<C>: FftReal,
{
    let h = plan.len / 2;

    assert_eq!(src.len(), h + 1, "c2r spectrum must be N/2 + 1 = {} blocks", h + 1);
    assert_eq!(dst.len(), h, "c2r signal must be N/2 = {h} blocks");
    let need = plan.inner.scratch_blocks().max(h);
    assert!(scratch.len() >= need, "c2r scratch must be at least {need} blocks");

    if run_small::<C, U>(plan, src, dst) {
        return;
    }

    let (z, other) = (dst, scratch);

    let s = C::Real::splat(plan.scale());

    // Fe = X_k + conj X_{h-k}, Fo = (X_k - conj X_{h-k}) conj(W^k); Z_k = Fe + i Fo.
    // The 1/2s are dropped so the inverse h-point FFT yields N x (unnormalized).
    let (x0, xh) = (src[0].re(), src[h].re());
    z[0] = C::from_parts((x0 + xh) * s, (x0 - xh) * s);

    let mut k = 1;
    while k <= h / 2 {
        let (zk, zh) = merge_pair(src[k], src[h - k], splat_twiddle::<C>(plan.twiddles[k]), s);
        z[h - k] = zh;
        z[k] = zk;
        k += 1;
    }

    execute_core::<C, U, T>(&plan.inner, z, other);
}

/// Inverse merge of one bin pair: `(Z_k, Z_{N/2-k})` from `(X_k, X_{N/2-k})`, scaled by `s`.
/// `w` is `W^k` (conjugated here).
///
/// `Fe = X_k + conj X_{h-k}`, `Fo = (X_k - conj X_{h-k}) conj(W^k)`, `Z_k = Fe + i Fo`. The
/// 1/2s are dropped so the inverse `h`-point FFT yields `N x` (unnormalized).
#[inline(always)]
fn merge_pair<C: ComplexVector>(a: C, b: C, w: C, s: C::Real) -> (C, C) {
    let (ar, ai, br, bi) = (a.re(), a.im(), b.re(), b.im());

    let er = (ar + br) * s;
    let ei = (ai - bi) * s;

    let wc = C::from_parts(w.re(), -w.im());
    let fo = C::from_parts((ar - br) * s, (ai + bi) * s) * wc;
    let (or, oi) = (fo.re(), fo.im());

    (C::from_parts(er - oi, ei + or), C::from_parts(er + oi, or - ei))
}

/// A scalar complex value (`Complex::new` wants a vector-capable component).
#[inline(always)]
fn cx<E>(re: E, im: E) -> Complex<E> {
    Complex { re, im }
}

/// [`split_pair`] on scalars, for the pairs a vector pass leaves over.
#[inline(always)]
fn split_scalar<E: FftReal>(a: Complex<E>, b: Complex<E>, w: Complex<E>, half: E) -> (Complex<E>, Complex<E>) {
    let er = (a.re + b.re) * half;
    let ei = (a.im - b.im) * half;
    let (fr, fi) = ((a.im + b.im) * half, (b.re - a.re) * half);
    let tr = fr * w.re - fi * w.im;
    let ti = fr * w.im + fi * w.re;

    (cx(er + tr, ei + ti), cx(er - tr, ti - ei))
}

/// [`merge_pair`] on scalars.
#[inline(always)]
fn merge_scalar<E: FftReal>(a: Complex<E>, b: Complex<E>, w: Complex<E>, s: E) -> (Complex<E>, Complex<E>) {
    let er = (a.re + b.re) * s;
    let ei = (a.im - b.im) * s;
    let (fr, fi) = ((a.re - b.re) * s, (a.im + b.im) * s);
    // (fr + i fi) * (w.re - i w.im)
    let or = fr * w.re + fi * w.im;
    let oi = fi * w.re - fr * w.im;

    (cx(er - oi, ei + or), cx(er + oi, or - ei))
}

/// The forward split of a single AoS spectrum, in place. `x[..h]` holds `Z`, `x[h]` is the
/// Nyquist slot. `tw_re`/`tw_im` hold `W^k` for `k` in `0..=h/2`, each value duplicated
/// (`[w0, w0, w1, w1, ..]`) to line up with interleaved complex lanes.
///
/// Runs on the caller's interleaved bytes, `LANES / 2` bin pairs per register: bins
/// `k..k+P` against the complex-reversed register ending at `h - k`. With
/// `E = (Z_k + conj Z_{h-k}) / 2` and `F = -i (Z_k - conj Z_{h-k}) / 2`:
/// `X_k = E + W^k F`, `X_{h-k} = conj(E - W^k F)`. The pairs left in the middle run on
/// scalars.
#[inline(always)]
pub(crate) fn split_single<V>(x: &mut [Complex<V::Element>], tw_re: &[V::Element], tw_im: &[V::Element], scale: V::Element)
where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let p = V::LANES / 2;
    let h = x.len() - 1;

    assert!(tw_re.len() > 2 * (h / 2) + 1 && tw_im.len() > 2 * (h / 2) + 1, "split twiddles are short");

    let half_e = scale * <V::Element as FftReal>::from_f64(0.5);
    let half = V::splat(half_e);
    // Negates the odd (imaginary) lanes: the conjugate, and after a re/im swap, `-i`.
    let odd = crate::interleaved::rotation_mask::<V>(Direction::Forward);

    let z0 = x[0];
    let zero = <V::Element as FftReal>::from_f64(0.0);
    x[0] = cx((z0.re + z0.im) * scale, zero);
    x[h] = cx((z0.re - z0.im) * scale, zero);

    let s = x.as_mut_ptr().cast::<V::Element>();

    let mut k = 1;
    // Lower bins k..k+P and upper bins h-k-P+1..=h-k are disjoint while 2k + 2P - 2 < h.
    while p > 0 && 2 * k + 2 * p - 2 < h {
        // SAFETY: both blocks lie in bins 1..h, and 2(k + P) - 1 <= h + 1 < table length.
        unsafe {
            let up = h - k - p + 1;
            let a = V::load_unaligned(s.add(2 * k));
            let cb = V::load_unaligned(s.add(2 * up)).permutev_const::<crate::interleaved::ReverseComplex<V::Lanes>>() ^ odd;
            let wr = V::load_unaligned(tw_re.as_ptr().add(2 * k));
            let wi = V::load_unaligned(tw_im.as_ptr().add(2 * k));

            let e = (a + cb) * half;
            let f = crate::interleaved::rotate((a - cb) * half, odd);
            let t = crate::interleaved::cmul(f, wr, wi);

            let xh = ((e - t) ^ odd).permutev_const::<crate::interleaved::ReverseComplex<V::Lanes>>();
            xh.store_unaligned(s.add(2 * up));
            (e + t).store_unaligned(s.add(2 * k));
        }
        k += p;
    }

    while k <= h / 2 {
        let (xk, xh) = split_scalar(x[k], x[h - k], cx(tw_re[2 * k], tw_im[2 * k]), half_e);
        x[h - k] = xh;
        x[k] = xk;
        k += 1;
    }
}

/// The inverse merge of a single AoS spectrum `src` (`h + 1` bins) into `z` (`h` values), on
/// interleaved registers as [`split_single`]. With `E = (X_k + conj X_{h-k}) s` and
/// `O = (X_k - conj X_{h-k}) s conj(W^k)`: `Z_k = E + i O`, `Z_{h-k} = conj(E - i O)`.
#[inline(always)]
pub(crate) fn merge_single<V>(
    src: &[Complex<V::Element>],
    z: &mut [Complex<V::Element>],
    tw_re: &[V::Element],
    tw_im: &[V::Element],
    scale: V::Element,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let p = V::LANES / 2;
    let h = z.len();

    assert!(src.len() == h + 1, "c2r spectrum must be N/2 + 1 bins");
    assert!(tw_re.len() > 2 * (h / 2) + 1 && tw_im.len() > 2 * (h / 2) + 1, "merge twiddles are short");

    let sv = V::splat(scale);
    let odd = crate::interleaved::rotation_mask::<V>(Direction::Forward);
    // After a re/im swap, negating the even lanes multiplies by `+i`.
    let even = crate::interleaved::rotation_mask::<V>(Direction::Inverse);

    let (x0, xh) = (src[0].re, src[h].re);
    z[0] = cx((x0 + xh) * scale, (x0 - xh) * scale);

    let (sp, zp) = (src.as_ptr().cast::<V::Element>(), z.as_mut_ptr().cast::<V::Element>());

    let mut k = 1;
    while p > 0 && 2 * k + 2 * p - 2 < h {
        // SAFETY: as in `split_single`, and `src` and `z` are distinct buffers.
        unsafe {
            let up = h - k - p + 1;
            let a = V::load_unaligned(sp.add(2 * k));
            let cb = V::load_unaligned(sp.add(2 * up)).permutev_const::<crate::interleaved::ReverseComplex<V::Lanes>>() ^ odd;
            let wr = V::load_unaligned(tw_re.as_ptr().add(2 * k));
            // conj(W^k): negate the imaginary parts.
            let wi = -V::load_unaligned(tw_im.as_ptr().add(2 * k));

            let e = (a + cb) * sv;
            let o = crate::interleaved::cmul((a - cb) * sv, wr, wi);
            let io = crate::interleaved::rotate(o, even);

            let zh = ((e - io) ^ odd).permutev_const::<crate::interleaved::ReverseComplex<V::Lanes>>();
            zh.store_unaligned(zp.add(2 * up));
            (e + io).store_unaligned(zp.add(2 * k));
        }
        k += p;
    }

    while k <= h / 2 {
        let (zk, zh) = merge_scalar(src[k], src[h - k], cx(tw_re[2 * k], tw_im[2 * k]), scale);
        z[h - k] = zh;
        z[k] = zk;
        k += 1;
    }
}

/// A planned real transform of **one** signal: r2c (`[E]` of `N` samples -> `N/2 + 1` bins)
/// or c2r (the reverse). Built by `Planner::plan_real_single`.
///
/// Runs the `N/2` complex single transform on the packed signal plus one vectorized
/// split (forward) or merge (inverse) pass. Normalization folds into that pass.
#[derive(Debug)]
pub struct RealSinglePlan<E: FftReal, P: FftPolicy = DefaultFft> {
    len: usize,
    /// The `N/2` complex single plan.
    inner: SinglePlan<E, P>,
    /// `W^k = e^{-2 pi i k / N}` for `k` in `0..=N/4`, real parts, each duplicated to line up with
    /// interleaved complex lanes.
    tw_re: Box<[E]>,
    /// Imaginary parts, paired with `tw_re`.
    tw_im: Box<[E]>,
    direction: Direction,
    normalization: Normalization,
    /// The split (forward) or merge (inverse) pass for this machine's backend, resolved once at
    /// plan time so a call pays no ISA match.
    pass: RealPass<E>,
    /// The normalization factor, folded into `pass`.
    scale: E,
    /// The straight-line real body ([`crate::small_real`]) that replaces the inner transform and
    /// `pass` for lengths it covers.
    small: Option<SmallReal<E>>,
    /// The policy, a type only.
    policy: PhantomData<fn() -> P>,
}

/// A whole single real transform through one straight-line body: the dispatched entry for this
/// length and backend, resolved at plan time, and its packed table.
#[derive(Debug)]
struct SmallReal<E> {
    run: SmallRealFn<E>,
    table: Box<[E]>,
}

/// Signals (or spectra) back to back in, spectra (or signals) out: `(input, output, table, scale)`.
#[derive(Debug, Clone, Copy)]
enum SmallRealFn<E> {
    R2c(fn(&[E], &mut [Complex<E>], &[E], E)),
    C2r(fn(&[Complex<E>], &mut [E], &[E], E)),
}

/// The dispatched split or merge entry, resolved at plan time.
#[derive(Debug, Clone, Copy)]
enum RealPass<E> {
    Split(fn(&mut [Complex<E>], usize, &[E], &[E], E)),
    Merge(fn(&[Complex<E>], &mut [Complex<E>], usize, &[E], &[E], E)),
}

impl<E: FftReal, P: FftPolicy> RealSinglePlan<E, P> {
    /// The real signal length `N`.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this plans a zero-length transform. (Never: `N >= 2`.)
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Spectrum bins: `N/2 + 1`.
    #[must_use]
    pub const fn bins(&self) -> usize {
        self.len / 2 + 1
    }

    /// Forward (r2c) or inverse (c2r).
    #[must_use]
    pub const fn direction(&self) -> Direction {
        self.direction
    }

    /// Choose the normalization, folded into the split/merge pass.
    #[must_use]
    pub fn with_normalization(mut self, normalization: Normalization) -> Self {
        self.normalization = normalization;
        self.scale = E::from_f64(crate::plan::normalization_scale(normalization, self.len));
        self
    }
}

/// Stamps the dispatched entry point for one real element type.
macro_rules! impl_real_execute {
    (
        $E:ty,
        $width:ident,
        $run:ident,
        $run_split:ident,
        $run_merge:ident,
        $pair:ident,
        $r2c_small:ident,
        $c2r_small:ident
    ) => {
        // Each entry in a module of its own: rustc puts every instance of a generic into its
        // module's codegen unit, so one module would optimize all the bodies on one thread.
        mod $r2c_small {
            use super::*;

            /// Single r2c through the length-`N` straight-line body, one complex per `$pair`
            /// register (the low half when it has four lanes), signals back to back.
            #[thermite::dispatch(S)]
            pub(super) fn $r2c_small<S: Simd, const N: usize, const D: bool>(input: &[$E], output: &mut [Complex<$E>], k: &[$E], scale: $E) {
                type P<S> = Vector<<S as Simd>::$pair>;
                let _guard = denormal_guard!(S, D);

                // Never planned on a 1-lane backend (`small_entry`), so its emulated copy is not built.
                if const { <Vector<<S as NativeSimd>::$width> as GenericVector>::LANES < 2 } {
                    unreachable!("no small real body on a 1-lane backend");
                } else {
                    let count = input.len() / N;
                    assert!(
                        count > 0 && input.len() == count * N && output.len() == count * (N / 2 + 1),
                        "r2c buffers do not match N={N}"
                    );
                    let sc = if scale == 1.0 { None } else { Some(P::<S>::splat(scale)) };
                    let (x, o) = (input.as_ptr(), output.as_mut_ptr().cast::<$E>());

                    let mut t = 0;
                    while t < count {
                        // SAFETY: `t < count` whole signals and spectra (checked above), and `k` is
                        // this length's forward table (`SmallReal`).
                        unsafe {
                            if const { <P<S> as GenericVector>::LANES == 2 } {
                                crate::small_real::r2c_single::<P<S>, false, N>(x.add(t * N), o.add(t * (N + 2)), k.as_ptr(), sc, 0.0);
                            } else {
                                crate::small_real::r2c_single::<P<S>, true, N>(x.add(t * N), o.add(t * (N + 2)), k.as_ptr(), sc, 0.0);
                            }
                        }
                        t += 1;
                    }
                }
            }
        }
        use $r2c_small::$r2c_small;

        mod $c2r_small {
            use super::*;

            /// Single c2r through the length-`N` straight-line body, spectra back to back.
            #[thermite::dispatch(S)]
            pub(super) fn $c2r_small<S: Simd, const N: usize, const D: bool>(input: &[Complex<$E>], output: &mut [$E], k: &[$E], scale: $E) {
                type P<S> = Vector<<S as Simd>::$pair>;
                let _guard = denormal_guard!(S, D);

                if const { <Vector<<S as NativeSimd>::$width> as GenericVector>::LANES < 2 } {
                    unreachable!("no small real body on a 1-lane backend");
                } else {
                    let count = output.len() / N;
                    assert!(
                        count > 0 && output.len() == count * N && input.len() == count * (N / 2 + 1),
                        "c2r buffers do not match N={N}"
                    );
                    let sc = if scale == 1.0 { None } else { Some(P::<S>::splat(scale)) };
                    let (x, o) = (input.as_ptr().cast::<$E>(), output.as_mut_ptr());

                    let mut t = 0;
                    while t < count {
                        // SAFETY: as in the r2c entry, with this length's inverse table.
                        unsafe {
                            if const { <P<S> as GenericVector>::LANES == 2 } {
                                crate::small_real::c2r_single::<P<S>, false, N>(x.add(t * (N + 2)), o.add(t * N), k.as_ptr(), sc, 0.0);
                            } else {
                                crate::small_real::c2r_single::<P<S>, true, N>(x.add(t * (N + 2)), o.add(t * N), k.as_ptr(), sc, 0.0);
                            }
                        }
                        t += 1;
                    }
                }
            }
        }
        use $c2r_small::$c2r_small;

        // Plan-time entry resolution: `*_default` non-generic (compiled here once), `*_any::<D>`
        // for policies that flush denormals.
        impl RealSinglePlan<$E> {
            fn small_entry_default(len: usize, direction: Direction) -> Option<SmallReal<$E>> {
                Self::small_entry_any::<false>(len, direction)
            }

            /// The straight-line body for `len` in `direction`, where one exists (never on a
            /// 1-lane backend, whose 2-lane registers are emulated). `D` flushes denormals.
            #[inline(always)]
            fn small_entry_any<const D: bool>(len: usize, direction: Direction) -> Option<SmallReal<$E>> {
                if Plan::<$E>::lanes() < 2 || !crate::small_real::real_covers(len) {
                    return None;
                }

                type R2cFn = fn(&[$E], &mut [Complex<$E>], &[$E], $E);
                type C2rFn = fn(&[Complex<$E>], &mut [$E], &[$E], $E);
                use Direction::{Forward as F, Inverse as I};
                use SmallRealFn::{C2r, R2c};

                macro_rules! r2c {
                    ($n:literal) => {
                        R2c(thermite::dispatch_dyn!(for<S> <const D: bool> || -> R2cFn { $r2c_small::<S, $n, D> }))
                    };
                }
                macro_rules! c2r {
                    ($n:literal) => {
                        C2r(thermite::dispatch_dyn!(for<S> <const D: bool> || -> C2rFn { $c2r_small::<S, $n, D> }))
                    };
                }

                let run = match (len, direction) {
                    (4, F) => r2c!(4),
                    (6, F) => r2c!(6),
                    (8, F) => r2c!(8),
                    (10, F) => r2c!(10),
                    (12, F) => r2c!(12),
                    (14, F) => r2c!(14),
                    (16, F) => r2c!(16),
                    (18, F) => r2c!(18),
                    (20, F) => r2c!(20),
                    (22, F) => r2c!(22),
                    (24, F) => r2c!(24),
                    (4, I) => c2r!(4),
                    (6, I) => c2r!(6),
                    (8, I) => c2r!(8),
                    (10, I) => c2r!(10),
                    (12, I) => c2r!(12),
                    (14, I) => c2r!(14),
                    (16, I) => c2r!(16),
                    (18, I) => c2r!(18),
                    (20, I) => c2r!(20),
                    (22, I) => c2r!(22),
                    (24, I) => c2r!(24),
                    _ => return None,
                };

                Some(SmallReal {
                    run,
                    table: crate::small_real::build_real_packed_table::<$E>(len, direction),
                })
            }

            fn pass_default(direction: Direction) -> RealPass<$E> {
                Self::pass_any::<false>(direction)
            }

            /// The split (forward) or merge (inverse) entry. `D` flushes denormals.
            #[inline(always)]
            fn pass_any<const D: bool>(direction: Direction) -> RealPass<$E> {
                type SplitFn = fn(&mut [Complex<$E>], usize, &[$E], &[$E], $E);
                type MergeFn = fn(&[Complex<$E>], &mut [Complex<$E>], usize, &[$E], &[$E], $E);

                match direction {
                    Direction::Forward => {
                        RealPass::Split(thermite::dispatch_dyn!(for<S> <const D: bool> || -> SplitFn { $run_split::<S, D> }))
                    }
                    Direction::Inverse => {
                        RealPass::Merge(thermite::dispatch_dyn!(for<S> <const D: bool> || -> MergeFn { $run_merge::<S, D> }))
                    }
                }
            }
        }

        impl<P: FftPolicy> RealSinglePlan<$E, P> {
            /// Benchmark/test hook: attach (`true`, where one exists) or drop the straight-line body.
            #[doc(hidden)]
            #[must_use]
            pub fn __with_small_body(mut self, on: bool) -> Self {
                self.small = if on { RealSinglePlan::<$E>::small_entry_default(self.len, self.direction) } else { None };
                self
            }

            /// Whether this plan runs the straight-line real body.
            #[doc(hidden)]
            #[must_use]
            pub fn __uses_small_body(&self) -> bool {
                self.small.is_some()
            }
        }

        #[thermite::dispatch(S, outline)]
        fn $run_split<S: Simd, const D: bool>(x: &mut [Complex<$E>], h: usize, tw_re: &[$E], tw_im: &[$E], scale: $E) {
            let _guard = denormal_guard!(S, D);
            // One spectrum of `h + 1` bins, or several back to back.
            for spectrum in x.chunks_exact_mut(h + 1) {
                split_single::<Vector<<S as NativeSimd>::$width>>(spectrum, tw_re, tw_im, scale);
            }
        }

        #[thermite::dispatch(S, outline)]
        fn $run_merge<S: Simd, const D: bool>(src: &[Complex<$E>], z: &mut [Complex<$E>], h: usize, tw_re: &[$E], tw_im: &[$E], scale: $E) {
            let _guard = denormal_guard!(S, D);
            // One spectrum (`h + 1` bins in, `h` values out), or several back to back.
            for (s, out) in src.chunks_exact(h + 1).zip(z.chunks_exact_mut(h)) {
                merge_single::<Vector<<S as NativeSimd>::$width>>(s, out, tw_re, tw_im, scale);
            }
        }

        impl<P: FftPolicy> Planner<$E, P> {
            /// Plan a real transform of **one** signal of `len` samples (even, `>= 2`):
            /// forward r2c or inverse c2r. Unnormalized by default.
            ///
            /// # Panics
            ///
            /// Panics unless `len >= 2` is even.
            #[must_use]
            pub fn plan_real_single(&self, len: usize, direction: Direction) -> RealSinglePlan<$E, P> {
                assert!(
                    len >= 2 && len.is_multiple_of(2),
                    "real FFT length must be even and at least 2, got {len}"
                );

                let h = len / 2;
                let inner = self.plan_single_preserving(h, direction);
                let g = Self::plan_gen();

                let mut tw_re = Vec::with_capacity(2 * (h / 2 + 1));
                let mut tw_im = Vec::with_capacity(2 * (h / 2 + 1));
                let mut k = 0;
                while k <= h / 2 {
                    let w = g.twiddle(k, len, Direction::Forward);
                    tw_re.push(w.re);
                    tw_re.push(w.re);
                    tw_im.push(w.im);
                    tw_im.push(w.im);
                    k += 1;
                }

                type Q = RealSinglePlan<$E>;
                let pass = flush_switch!(P, Q::pass_default(direction), [Q::pass_any], (direction));
                // A policy that does not unroll never instantiates the straight-line entries.
                let small = if const { crate::policy::unrolled::<P>() } {
                    flush_switch!(P, Q::small_entry_default(len, direction), [Q::small_entry_any], (len, direction))
                } else {
                    None
                };

                RealSinglePlan {
                    len,
                    inner,
                    tw_re: tw_re.into_boxed_slice(),
                    tw_im: tw_im.into_boxed_slice(),
                    direction,
                    normalization: Normalization::None,
                    pass,
                    scale: 1.0,
                    small,
                    policy: PhantomData,
                }
            }
        }

        impl<P: FftPolicy> RealSinglePlan<$E, P> {
            /// The inner transform's two working buffers `(work, scratch)`: enough for one single
            /// transform and for the AoS batch of the `_many` forms.
            #[inline(always)]
            fn halves(&self) -> (usize, usize) {
                let sl = self.inner.work_half();
                let (a, b) = self.inner.aos_halves();
                (sl.max(a), sl.max(b))
            }

            /// Complex values of scratch every entry point needs.
            #[must_use]
            pub fn scratch_len(&self) -> usize {
                let (a, b) = self.halves();
                crate::buffers::pair_len::<$E>(a, b)
            }

            /// Zeroed scratch of [`Self::scratch_len`].
            #[must_use]
            pub fn make_scratch(&self) -> AlignedComplex<$E> {
                AlignedComplex::zeroed(self.scratch_len())
            }

            /// Complex values of scratch the c2r entries read: none for a straight-line small size.
            pub(crate) fn c2r_scratch_needed(&self) -> usize {
                match &self.small {
                    Some(SmallReal { run: SmallRealFn::C2r(_), .. }) => 0,
                    _ => self.scratch_len(),
                }
            }

            /// The `N/2` complex transform from `src` to `dst` (equal for in place, else
            /// disjoint, `len` values each, one `N/2` signal or several back to back).
            ///
            /// # Safety
            ///
            /// `src` and `dst` each hold `len` values and are equal or disjoint.
            #[inline(always)]
            unsafe fn run_inner_raw(&self, src: *const Complex<$E>, dst: *mut Complex<$E>, len: usize, scratch: &mut AlignedComplex<$E>) {
                let need = self.scratch_len();
                assert!(scratch.len() >= need, "scratch must hold at least {need} complex values");

                // SAFETY: per this function's contract, and the scratch was just checked.
                unsafe { self.run_inner_raw_unchecked(src, dst, len, scratch) }
            }

            /// [`Self::run_inner_raw`] without the scratch length test.
            ///
            /// # Safety
            ///
            /// As [`Self::run_inner_raw`], and `scratch` holds at least [`Self::scratch_len`]
            /// values.
            #[inline(always)]
            unsafe fn run_inner_raw_unchecked(&self, src: *const Complex<$E>, dst: *mut Complex<$E>, len: usize, scratch: &mut AlignedComplex<$E>) {
                let p = &self.inner;
                if len == p.len() {
                    // SAFETY: one signal, per this function's contract, and `scratch` holds the
                    // single path's pair (`halves` covers it) and is aligned.
                    unsafe { p.run_to(src, dst, scratch, false) }
                } else {
                    let (a, b) = self.halves();
                    let (work, scratch) = crate::buffers::split_pair(scratch, a, b);
                    // SAFETY: per this function's contract.
                    unsafe { p.run_many_to(src, dst, len, work, scratch) }
                }
            }

            /// The `N/2` complex transform on `z`, in place.
            #[inline(always)]
            fn run_inner(&self, z: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                let p = z.as_mut_ptr();
                // SAFETY: in place over `z`.
                unsafe { self.run_inner_raw(p.cast_const(), p, z.len(), scratch) }
            }

            /// [`Self::run_inner`] from `z` into `out` (same length), out of place.
            #[inline(always)]
            fn run_inner_to(&self, z: &[Complex<$E>], out: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                assert_eq!(z.len(), out.len(), "output must match the input length");
                // SAFETY: two distinct borrows of equal length.
                unsafe { self.run_inner_raw(z.as_ptr(), out.as_mut_ptr(), z.len(), scratch) }
            }

            /// Forward real transform of one signal: `input` (`N` samples) to `output`
            /// (`N/2 + 1` bins, DC and Nyquist have exactly zero imaginary part). `input` is
            /// not modified. `scratch` holds at least [`Self::scratch_len`] values
            /// ([`Self::make_scratch`]).
            ///
            /// # Panics
            ///
            /// Panics if this is an inverse plan or a buffer has the wrong length.
            pub fn execute_r2c(&self, input: &[$E], output: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                if let Err(e) = self.try_execute_r2c(input, output, scratch) {
                    crate::common::execute_error(e)
                }
            }

            /// [`Self::execute_r2c`], reporting a wrong plan or buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If this is an inverse plan, `input` is not `N` samples, `output` is not
            /// `N/2 + 1` bins, or `scratch` is shorter than [`Self::scratch_len`]. Nothing
            /// is written in that case.
            pub fn try_execute_r2c(
                &self,
                input: &[$E],
                output: &mut [Complex<$E>],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let h = self.len / 2;
                if !matches!(self.pass, RealPass::Split(_)) {
                    return Err(ExecuteError::Direction);
                }
                if input.len() != self.len {
                    return Err(ExecuteError::Input { expected: self.len, found: input.len() });
                }
                if output.len() != h + 1 {
                    return Err(ExecuteError::Output { expected: h + 1, found: output.len() });
                }
                // The straight-line small sizes never touch the scratch.
                let needed = self.scratch_len();
                if !matches!(&self.small, Some(SmallReal { run: SmallRealFn::R2c(_), .. })) && scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }

                // SAFETY: the direction, both lengths and the scratch were checked above.
                unsafe { self.execute_r2c_unchecked(input, output, scratch) };
                Ok(())
            }

            /// [`Self::execute_r2c`] with nothing checked.
            ///
            /// # Safety
            ///
            /// This is a forward plan, `input` holds `N` samples, `output` holds `N/2 + 1`
            /// bins, and `scratch` holds at least [`Self::scratch_len`] values.
            pub unsafe fn execute_r2c_unchecked(&self, input: &[$E], output: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                let h = self.len / 2;

                let RealPass::Split(split) = self.pass else {
                    // SAFETY: a forward plan, per this function's contract.
                    unsafe { core::hint::unreachable_unchecked() }
                };

                if let Some(SmallReal { run: SmallRealFn::R2c(f), table }) = &self.small {
                    f(input, output, table, self.scale);
                    return;
                }

                // SAFETY: `Complex<E>` is `#[repr(C)] { re: E, im: E }` with `E`'s alignment, so
                // `2h` reals are `h` complex values `x_{2n} + i x_{2n+1}`. `output` holds
                // `h + 1` values and does not overlap `input`, and the scratch is long enough,
                // per this function's contract.
                unsafe { self.run_inner_raw_unchecked(input.as_ptr().cast::<Complex<$E>>(), output.as_mut_ptr(), h, scratch) };

                split(output, h, &self.tw_re, &self.tw_im, self.scale);
            }

            /// Bench hook: [`Self::execute_r2c`] through a copy and the in-place inner transform
            /// (no straight-line body), for same-run comparison with the out-of-place form.
            #[doc(hidden)]
            pub fn __execute_r2c_copying(&self, input: &[$E], output: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                let h = self.len / 2;
                let RealPass::Split(split) = self.pass else {
                    panic!("execute_r2c needs a forward plan");
                };
                assert!(input.len() == self.len && output.len() == h + 1, "r2c buffer lengths");

                // SAFETY: as in `execute_r2c`.
                let z = unsafe { core::slice::from_raw_parts(input.as_ptr().cast::<Complex<$E>>(), h) };
                output[..h].copy_from_slice(z);
                self.run_inner(&mut output[..h], scratch);
                split(output, h, &self.tw_re, &self.tw_im, self.scale);
            }

            /// Inverse real transform of one spectrum: `input` (`N/2 + 1` bins, the DC and
            /// Nyquist imaginary parts are ignored) to `output` (`N` samples). `input` is not
            /// modified. Unnormalized by default: `c2r(r2c(x)) == N x`.
            ///
            /// # Panics
            ///
            /// Panics if this is a forward plan or a buffer has the wrong length.
            pub fn execute_c2r(&self, input: &[Complex<$E>], output: &mut [$E], scratch: &mut AlignedComplex<$E>) {
                if let Err(e) = self.try_execute_c2r(input, output, scratch) {
                    crate::common::execute_error(e)
                }
            }

            /// [`Self::execute_c2r`], reporting a wrong plan or buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If this is a forward plan, `input` is not `N/2 + 1` bins, `output` is not `N`
            /// samples, or `scratch` is shorter than [`Self::scratch_len`]. Nothing is
            /// written in that case.
            pub fn try_execute_c2r(
                &self,
                input: &[Complex<$E>],
                output: &mut [$E],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let h = self.len / 2;
                if !matches!(self.pass, RealPass::Merge(_)) {
                    return Err(ExecuteError::Direction);
                }
                if input.len() != h + 1 {
                    return Err(ExecuteError::Input { expected: h + 1, found: input.len() });
                }
                if output.len() != self.len {
                    return Err(ExecuteError::Output { expected: self.len, found: output.len() });
                }
                // The straight-line small sizes never touch the scratch.
                let needed = self.scratch_len();
                if !matches!(&self.small, Some(SmallReal { run: SmallRealFn::C2r(_), .. })) && scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }

                // SAFETY: the direction, both lengths and the scratch were checked above.
                unsafe { self.execute_c2r_unchecked(input, output, scratch) };
                Ok(())
            }

            /// [`Self::execute_c2r`] with nothing checked.
            ///
            /// # Safety
            ///
            /// This is an inverse plan, `input` holds `N/2 + 1` bins, `output` holds `N`
            /// samples, and `scratch` holds at least [`Self::scratch_len`] values.
            pub unsafe fn execute_c2r_unchecked(&self, input: &[Complex<$E>], output: &mut [$E], scratch: &mut AlignedComplex<$E>) {
                let h = self.len / 2;

                let RealPass::Merge(merge) = self.pass else {
                    // SAFETY: an inverse plan, per this function's contract.
                    unsafe { core::hint::unreachable_unchecked() }
                };

                if let Some(SmallReal { run: SmallRealFn::C2r(f), table }) = &self.small {
                    f(input, output, table, self.scale);
                    return;
                }

                // SAFETY: as in `execute_r2c_unchecked`, mutably.
                let z = unsafe { core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<$E>>(), h) };

                merge(input, z, h, &self.tw_re, &self.tw_im, self.scale);

                let p = z.as_mut_ptr();
                // SAFETY: in place over `z`, with the scratch long enough per this function's
                // contract.
                unsafe { self.run_inner_raw_unchecked(p.cast_const(), p, h, scratch) };
            }

            /// [`Self::execute_r2c`] on `k` signals back to back: `input` is `k * N` samples,
            /// `output` `k * (N/2 + 1)` bins. One batched `N/2` complex transform and one split
            /// call for the whole batch. `input` is not modified.
            ///
            /// # Panics
            ///
            /// Panics if this is an inverse plan, or the lengths are not `k` whole signals and
            /// spectra for the same non-zero `k`.
            pub fn execute_r2c_many(&self, input: &[$E], output: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                let (n, h) = (self.len, self.len / 2);

                let RealPass::Split(split) = self.pass else {
                    panic!("execute_r2c_many needs a forward plan");
                };
                let k = input.len() / n;
                assert!(
                    k > 0 && input.len() == k * n && output.len() == k * (h + 1),
                    "r2c batch needs k * {n} samples in and k * {} bins out, got {} and {}",
                    h + 1,
                    input.len(),
                    output.len()
                );

                if let Some(SmallReal { run: SmallRealFn::R2c(f), table }) = &self.small {
                    f(input, output, table, self.scale);
                    return;
                }

                // SAFETY: as in `execute_r2c`: `k * h` complex values.
                let z = unsafe { core::slice::from_raw_parts(input.as_ptr().cast::<Complex<$E>>(), k * h) };

                // L2-sized blocks of rows: each block is transformed in one batch into the front
                // of its output span, its rows moved to their `h + 1` slots (last first, so no
                // unmoved row is overwritten) and split, all while cache-resident.
                let rows = self.many_block_rows();
                let mut t0 = 0;
                while t0 < k {
                    let b = if k - t0 < rows { k - t0 } else { rows };
                    let out = &mut output[t0 * (h + 1)..(t0 + b) * (h + 1)];
                    self.run_inner_to(&z[t0 * h..(t0 + b) * h], &mut out[..b * h], scratch);

                    let mut t = b;
                    while t > 1 {
                        t -= 1;
                        out.copy_within(t * h..(t + 1) * h, t * (h + 1));
                    }

                    split(out, h, &self.tw_re, &self.tw_im, self.scale);
                    t0 += b;
                }
            }

            /// [`Self::execute_r2c_many`], reporting a wrong plan or buffer instead of
            /// panicking.
            ///
            /// # Errors
            ///
            /// If this is an inverse plan, `input` is empty or not a whole number of `N`-sample
            /// signals, `output` is not that many `N/2 + 1`-bin spectra, or `scratch` is
            /// shorter than [`Self::scratch_len`]. Nothing is written in that case.
            pub fn try_execute_r2c_many(
                &self,
                input: &[$E],
                output: &mut [Complex<$E>],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let (n, h) = (self.len, self.len / 2);
                if !matches!(self.pass, RealPass::Split(_)) {
                    return Err(ExecuteError::Direction);
                }
                let k = input.len() / n;
                if k == 0 || input.len() != k * n {
                    return Err(ExecuteError::Count { unit: n, found: input.len() });
                }
                if output.len() != k * (h + 1) {
                    return Err(ExecuteError::Count { unit: h + 1, found: output.len() });
                }
                // The straight-line small sizes never touch the scratch.
                let needed = self.scratch_len();
                if !matches!(&self.small, Some(SmallReal { run: SmallRealFn::R2c(_), .. })) && scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }

                self.execute_r2c_many(input, output, scratch);
                Ok(())
            }

            /// Rows per block of the `_many` transforms: about
            /// [`REAL_MANY_BLOCK_BYTES`](crate::tuning::REAL_MANY_BLOCK_BYTES) of complex
            /// values, a whole number of lane groups (the batched inner path runs `lanes()`
            /// rows at once).
            fn many_block_rows(&self) -> usize {
                let lanes = Plan::<$E>::lanes();
                let row_bytes = self.len / 2 * size_of::<Complex<$E>>();
                let rows = crate::tuning::REAL_MANY_BLOCK_BYTES / row_bytes;

                rows.div_ceil(lanes).max(1) * lanes
            }

            /// [`Self::execute_c2r`] on `k` spectra back to back: `input` is `k * (N/2 + 1)`
            /// bins, `output` `k * N` samples. One merge call and one batched `N/2` complex
            /// transform for the whole batch. `input` is not modified.
            ///
            /// # Panics
            ///
            /// Panics if this is a forward plan, or the lengths are not `k` whole spectra and
            /// signals for the same non-zero `k`.
            pub fn execute_c2r_many(&self, input: &[Complex<$E>], output: &mut [$E], scratch: &mut AlignedComplex<$E>) {
                let (n, h) = (self.len, self.len / 2);

                let RealPass::Merge(merge) = self.pass else {
                    panic!("execute_c2r_many needs an inverse plan");
                };
                let k = output.len() / n;
                assert!(
                    k > 0 && output.len() == k * n && input.len() == k * (h + 1),
                    "c2r batch needs k * {} bins in and k * {n} samples out, got {} and {}",
                    h + 1,
                    input.len(),
                    output.len()
                );

                if let Some(SmallReal { run: SmallRealFn::C2r(f), table }) = &self.small {
                    f(input, output, table, self.scale);
                    return;
                }

                // SAFETY: as in `execute_c2r`: `k * h` complex values.
                let z = unsafe { core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<Complex<$E>>(), k * h) };

                // Merge and transform L2-sized blocks of rows, as in `execute_r2c_many`.
                let rows = self.many_block_rows();
                let mut t0 = 0;
                while t0 < k {
                    let b = if k - t0 < rows { k - t0 } else { rows };
                    let zb = &mut z[t0 * h..(t0 + b) * h];
                    merge(&input[t0 * (h + 1)..(t0 + b) * (h + 1)], zb, h, &self.tw_re, &self.tw_im, self.scale);
                    self.run_inner(zb, scratch);
                    t0 += b;
                }
            }

            /// [`Self::execute_c2r_many`], reporting a wrong plan or buffer instead of
            /// panicking.
            ///
            /// # Errors
            ///
            /// If this is a forward plan, `output` is empty or not a whole number of
            /// `N`-sample signals, `input` is not that many `N/2 + 1`-bin spectra, or
            /// `scratch` is shorter than [`Self::scratch_len`]. Nothing is written in that
            /// case.
            pub fn try_execute_c2r_many(
                &self,
                input: &[Complex<$E>],
                output: &mut [$E],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let (n, h) = (self.len, self.len / 2);
                if !matches!(self.pass, RealPass::Merge(_)) {
                    return Err(ExecuteError::Direction);
                }
                let k = output.len() / n;
                if k == 0 || output.len() != k * n {
                    return Err(ExecuteError::Count { unit: n, found: output.len() });
                }
                if input.len() != k * (h + 1) {
                    return Err(ExecuteError::Count { unit: h + 1, found: input.len() });
                }
                // The straight-line small sizes never touch the scratch.
                let needed = self.scratch_len();
                if !matches!(&self.small, Some(SmallReal { run: SmallRealFn::C2r(_), .. })) && scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }

                self.execute_c2r_many(input, output, scratch);
                Ok(())
            }
        }

        /// One group of real transforms. The caller validated the buffers against the plan
        /// (`src`/`dst` [`LaneMajor`] for this machine's lanes, `scratch` exactly
        /// [`RealPlan::scratch_len`]). All are `ALIGN`-aligned by construction.
        #[thermite::dispatch(S, outline)]
        fn $run<S: Simd, const U: bool, const T: bool, const D: bool>(
            plan: &RealPlanCore<$E>,
            src: &LaneMajor<$E>,
            dst: &mut LaneMajor<$E>,
            scratch: &mut [Complex<$E>],
        ) {
            type C<S> = Complex<Vector<<S as NativeSimd>::$width>>;
            let _guard = denormal_guard!(S, D);

            execute_real_core::<C<S>, U, T>(
                plan,
                src.as_blocks::<C<S>>(),
                dst.as_blocks_mut::<C<S>>(),
                crate::buffers::aligned_blocks_mut::<C<S>, $E>(scratch),
            );
        }

        impl RealPlanCore<$E> {
            /// `DefaultFft`'s dispatch crossing, compiled here once.
            fn run_default(&self, src: &LaneMajor<$E>, dst: &mut LaneMajor<$E>, scratch: &mut [Complex<$E>]) {
                thermite::dispatch_dyn!(for<S> $run::<S, true, false, false>(self, src, dst, scratch))
            }

            /// Every other policy's crossing.
            #[inline(always)]
            fn run_any<const U: bool, const T: bool, const D: bool>(
                &self,
                src: &LaneMajor<$E>,
                dst: &mut LaneMajor<$E>,
                scratch: &mut [Complex<$E>],
            ) {
                thermite::dispatch_dyn!(for<S> $run::<S, U, T, D>(self, src, dst, scratch))
            }
        }

        impl<P: FftPolicy> RealPlan<$E, P> {
            /// A zeroed signal buffer for [`Planner::lanes`] real signals of `N` samples
            /// (`N/2` bins, filled with [`LaneMajor::pack_real`]).
            #[must_use]
            pub fn make_signal_buffer(&self) -> LaneMajor<$E> {
                LaneMajor::zeroed(self.len() / 2, Plan::<$E>::lanes(), 1)
            }

            /// A zeroed spectrum buffer for [`Planner::lanes`] spectra of [`Self::bins`] bins
            /// (fill and read it with [`LaneMajor::pack`] / [`LaneMajor::unpack`]).
            #[must_use]
            pub fn make_spectrum_buffer(&self) -> LaneMajor<$E> {
                LaneMajor::zeroed(self.bins(), Plan::<$E>::lanes(), 1)
            }

            /// Complex values of scratch [`Self::execute_batched`] needs: [`Self::scratch_blocks`]
            /// per lane.
            #[must_use]
            pub fn scratch_len(&self) -> usize {
                self.scratch_blocks() * Plan::<$E>::lanes()
            }

            /// Zeroed scratch of [`Self::scratch_len`].
            #[must_use]
            pub fn make_scratch(&self) -> AlignedComplex<$E> {
                AlignedComplex::zeroed(self.scratch_len())
            }

            /// Run [`Planner::lanes`] independent real transforms.
            ///
            /// Forward: `src` is the signal buffer ([`Self::make_signal_buffer`]), `dst` the
            /// spectrum buffer ([`Self::make_spectrum_buffer`]). Inverse: the reverse. `scratch`
            /// holds at least [`Self::scratch_len`] values. `src` is not modified.
            ///
            /// # Panics
            ///
            /// Panics if a buffer is not laid out for this plan and machine, or `scratch` is
            /// short.
            pub fn execute_batched(&self, src: &LaneMajor<$E>, dst: &mut LaneMajor<$E>, scratch: &mut AlignedComplex<$E>) {
                let (sig, spec) = (self.len() / 2, self.bins());
                let (src_bins, dst_bins) = match self.direction() {
                    Direction::Forward => (sig, spec),
                    Direction::Inverse => (spec, sig),
                };
                let lanes = Plan::<$E>::lanes();

                assert!(
                    src.bins() == src_bins && src.lanes() == lanes && src.groups() == 1,
                    "source buffer must be one group of {src_bins} bins at {lanes} lanes"
                );
                assert!(
                    dst.bins() == dst_bins && dst.lanes() == lanes && dst.groups() == 1,
                    "destination buffer must be one group of {dst_bins} bins at {lanes} lanes"
                );
                let need = self.scratch_len();
                assert!(scratch.len() >= need, "scratch buffer must hold at least {need} complex values");
                let scratch = &mut scratch[..need];

                let core = &self.core;
                codegen_switch!(P, core.run_default(src, dst, scratch), [core.run_any], (src, dst, scratch));
            }

            /// [`Self::execute_batched`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `src` or `dst` is not laid out for this plan and machine
            /// ([`ExecuteError::Layout`](crate::ExecuteError::Layout)) or is not exactly one
            /// group ([`ExecuteError::Count`](crate::ExecuteError::Count)), `src` first, or
            /// `scratch` is shorter than [`Self::scratch_len`]. Nothing is written in that
            /// case.
            pub fn try_execute_batched(
                &self,
                src: &LaneMajor<$E>,
                dst: &mut LaneMajor<$E>,
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let (sig, spec) = (self.len() / 2, self.bins());
                let (src_bins, dst_bins) = match self.direction() {
                    Direction::Forward => (sig, spec),
                    Direction::Inverse => (spec, sig),
                };
                let lanes = Plan::<$E>::lanes();

                for (buf, bins) in [(src, src_bins), (&*dst, dst_bins)] {
                    if buf.bins() != bins || buf.lanes() != lanes {
                        return Err(ExecuteError::Layout { bins, lanes, found_bins: buf.bins(), found_lanes: buf.lanes() });
                    }
                    if buf.groups() != 1 {
                        return Err(ExecuteError::Count { unit: bins * lanes, found: buf.len() });
                    }
                }
                let needed = self.scratch_len();
                if scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }

                self.execute_batched(src, dst, scratch);
                Ok(())
            }
        }
    };
}

impl_real_execute!(f32, f32xN, run_real_f32, run_split_f32, run_merge_f32, f32x4, r2c_small_f32, c2r_small_f32);
impl_real_execute!(f64, f64xN, run_real_f64, run_split_f64, run_merge_f64, f64x2, r2c_small_f64, c2r_small_f64);
