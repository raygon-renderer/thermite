//! Multi-dimensional complex transforms over a row-major array.
//!
//! An N-D DFT is a 1-D DFT along every axis in turn. For a row-major array of shape
//! `[d_0, .., d_{k-1}]`, axis `a` is `d_a`-long transforms at element stride
//! `stride_a = d_{a+1} * .. * d_{k-1}`, and there are `prod(d) / d_a` of them.
//!
//! * The **last axis** is contiguous rows: one [`SinglePlan`] per row (the AoS single
//!   path) at in-register codelet lengths or with fewer rows than lanes, otherwise `LANES`
//!   rows at once through `Plan::execute_batched_aos`.
//! * Every **other axis** has `stride_a >= LANES` columns sitting side by side, so
//!   `LANES` adjacent columns at one row are exactly one lane-major block of the batched
//!   mode: transform `c + l` lives in lane `l`. A strip of `LANES` columns is loaded with
//!   one deinterleaving AoS load per row into a contiguous block buffer, run through the
//!   batched Stockham driver, and stored back strided by the last stage's sink. There is
//!   no transpose pass anywhere.
//! * When `stride_a` is not a whole number of lanes, the leftover `stride_a % LANES`
//!   columns of each slab are gathered `LANES` at a time, element by element, into a
//!   `[len][LANES]` AoS staging buffer and run through the same strip kernel at stride
//!   `LANES`, and the rest of the slab still runs in place.
//!
//! The normalization scale is fused into the last stage of the final axis pass.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thermite::prelude::*;
use thermite::simd::{NativeSimd, Simd};
use thermite_complex::Complex;

use crate::algorithm::single::AosComplex;
use crate::algorithm::stockham::{RealElement, StageSink, stockham_into};
use crate::buffers::AlignedComplex;
use crate::algorithm::real::RealSinglePlan;
use crate::plan::{Node, Plan, PlanCore, Planner, SinglePlan};
use crate::policy::{DefaultFft, FftPolicy, codegen_switch, denormal_guard};
use crate::{Direction, FftReal, Normalization};

/// `prod(dims)`, or `None` if it overflows `usize`.
const fn checked_element_count(dims: &[usize]) -> Option<usize> {
    let mut total = 1usize;
    let mut i = 0;
    while i < dims.len() {
        total = match total.checked_mul(dims[i]) {
            Some(t) => t,
            None => return None,
        };
        i += 1;
    }
    Some(total)
}

/// `prod(dims)`.
///
/// # Panics
///
/// Panics if it overflows `usize`.
fn element_count(dims: &[usize]) -> usize {
    checked_element_count(dims).expect("the element count of the N-D array overflows usize")
}

/// A planned N-D complex transform of a row-major array.
///
/// Built by `Planner::plan_nd`. Any positive dimensions: each axis gets whatever plan
/// `Planner::plan` builds for its length (mixed-radix Stockham, Rader or Bluestein).
#[derive(Debug)]
pub struct PlanNd<E: FftReal, P: FftPolicy = DefaultFft> {
    core: PlanNdCore<E>,
    /// The single-transform plan for the last axis (unset for `plan_nd_generic`, which runs
    /// rows through the gather pass).
    rows: Option<SinglePlan<E, P>>,
    /// The lane count the scratch sizes were computed for.
    lanes: usize,
    /// Run the last axis as lane-batched AoS rows (`Plan::execute_batched_aos`) instead of
    /// one single-path transform per row.
    batched_rows: bool,
    /// Complex values each single-path row buffer holds (`SinglePlan::batched_aos_scratch_len`).
    row_scratch_len: usize,
}

/// What the axis executor reads of a [`PlanNd`], without its policy type (see
/// [`PlanCore`](crate::plan::PlanCore)).
#[derive(Debug)]
pub(crate) struct PlanNdCore<E: FftReal> {
    dims: Box<[usize]>,
    direction: Direction,
    normalization: Normalization,
    /// One plan per axis, `None` for a length-1 axis (the identity).
    axes: Box<[Option<PlanCore<E>>]>,
    /// Prefetch the next column strip's row while gathering each row of the current one.
    prefetch_next: bool,
    /// The element count the normalization divides by: `prod(dims)`, or the real array's
    /// count when this is the complex part of a real N-D plan.
    norm_len: usize,
}

impl<E: FftReal> PlanNdCore<E> {
    /// Total complex values in the array.
    fn len(&self) -> usize {
        self.dims.iter().product()
    }

    /// The factor the normalization multiplies by, or `None` for no scaling.
    fn scale(&self) -> Option<f64> {
        match self.normalization {
            Normalization::None => None,
            norm => Some(crate::plan::normalization_scale(norm, self.norm_len)),
        }
    }

    /// The `(work, scratch, temp)` lengths, in complex values, the axis passes need at
    /// `lanes` lanes.
    fn axis_needs(&self, with_rows: bool, lanes: usize) -> (usize, usize, usize) {
        let rank = self.dims.len();
        let end = if with_rows { rank } else { rank - 1 };

        let (mut work, mut scratch, mut temp) = (0, 0, 0);
        let mut stride = 1usize;
        let mut a = rank;
        while a > 0 {
            a -= 1;

            if a < end
                && let Some(axis) = &self.axes[a]
            {
                let len = axis.len();
                work = work.max(len);
                scratch = scratch.max(match &axis.root {
                    Node::Stockham { .. } => len,
                    _ => len.max(axis.scratch_blocks()),
                });
                if !stride.is_multiple_of(lanes) {
                    temp = temp.max(len * lanes);
                }
            }

            stride *= self.dims[a];
        }

        (work * lanes, scratch * lanes, temp)
    }

    /// The buffer lengths the axis passes accept, as an error. `work` and `scratch` hold
    /// `per` complex values per element (`lanes` for block slices, 1 for plain values).
    #[inline(always)]
    fn check_axes(&self, with_rows: bool, lanes: usize, per: usize, work: usize, scratch: usize, temp: usize) -> Result<(), crate::ExecuteError> {
        use crate::ExecuteError;

        let (w, s, t) = self.axis_needs(with_rows, lanes);
        if work < w / per {
            return Err(ExecuteError::Buffer { name: "work", needed: w / per, found: work });
        }
        if scratch < s / per {
            return Err(ExecuteError::Buffer { name: "scratch", needed: s / per, found: scratch });
        }
        if temp < t {
            return Err(ExecuteError::Buffer { name: "temp", needed: t, found: temp });
        }
        Ok(())
    }
}

/// Caller-owned scratch for [`PlanNd`]. Build it with `PlanNd::make_scratch`.
#[derive(Debug)]
pub struct NdScratch<E: FftReal> {
    /// Block buffers for one strip: `max_len` blocks each.
    pub work: AlignedComplex<E>,
    /// The Stockham ping-pong partner of `work`.
    pub scratch: AlignedComplex<E>,
    /// The `[len][LANES]` gather staging buffer.
    pub temp: AlignedComplex<E>,
    /// The single row plan's scratch (empty without one).
    pub rows: AlignedComplex<E>,
}

impl<E: FftReal, P: FftPolicy> PlanNd<E, P> {
    /// The array shape, outermost first.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.core.dims
    }

    /// Total complex values in the array.
    #[must_use]
    pub fn len(&self) -> usize {
        self.core.len()
    }

    /// Whether the array is empty (it never is, since every dimension is at least 1).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The transform direction.
    #[must_use]
    pub fn direction(&self) -> Direction {
        self.core.direction
    }

    /// Choose the normalization, which scales by the total element count.
    #[must_use]
    pub fn with_normalization(mut self, normalization: Normalization) -> Self {
        self.core.normalization = normalization;
        self
    }

    /// The factor the normalization multiplies by, or `None` for no scaling.
    #[must_use]
    pub fn scale(&self) -> Option<f64> {
        self.core.scale()
    }

    /// Choose the last-axis strategy: lane-batched AoS rows (`true`) or one single-path
    /// transform per row (`false`). Exposed for benchmarking the two.
    #[doc(hidden)]
    #[must_use]
    pub fn with_batched_rows(mut self, on: bool) -> Self {
        self.batched_rows = on;
        self
    }

    /// Prefetch the next column strip while gathering the current one. Exposed for
    /// benchmarking.
    #[doc(hidden)]
    #[must_use]
    pub fn with_prefetch(mut self, on: bool) -> Self {
        self.core.prefetch_next = on;
        self
    }

    /// Scratch sized for this plan.
    #[must_use]
    pub fn make_scratch(&self) -> NdScratch<E> {
        let max_len = self.core.dims.iter().copied().max().unwrap_or(1);
        let blocks = max_len * self.lanes;
        let max_scratch = self.core.axes.iter().flatten().map(PlanCore::scratch_blocks).max().unwrap_or(1).max(max_len);

        NdScratch {
            work: AlignedComplex::zeroed(blocks),
            scratch: AlignedComplex::zeroed(max_scratch * self.lanes),
            temp: AlignedComplex::zeroed(blocks),
            rows: AlignedComplex::zeroed(self.row_scratch_len),
        }
    }
}

/// A planned real-input N-D transform (r2c or c2r) of a row-major array. Built by
/// `Planner::plan_real_nd`.
///
/// The last axis runs as real rows ([`RealSinglePlan`], `d_{k-1}/2 + 1` bins each). Every
/// other axis runs as complex strided strips over the half spectrum, exactly as in
/// [`PlanNd`]. Forward: rows, then columns. Inverse: columns, then rows.
#[derive(Debug)]
pub struct RealPlanNd<E: FftReal, P: FftPolicy = DefaultFft> {
    dims: Box<[usize]>,
    rows: RealSinglePlan<E, P>,
    /// The complex axes over the half-spectrum shape. Its last axis is left unplanned.
    cplx: PlanNd<E, P>,
}

/// Caller-owned scratch for [`RealPlanNd`]. Build it with `RealPlanNd::make_scratch`.
#[derive(Debug)]
pub struct RealNdScratch<E: FftReal> {
    /// The complex axes' buffers.
    pub nd: NdScratch<E>,
    /// The real row transform's scratch.
    pub rows: AlignedComplex<E>,
}

impl<E: FftReal, P: FftPolicy> RealPlanNd<E, P> {
    /// The real array shape, outermost first.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// The half-spectrum shape: `dims` with the last replaced by `d_{k-1}/2 + 1`.
    #[must_use]
    pub fn spectrum_dims(&self) -> &[usize] {
        self.cplx.dims()
    }

    /// Real values in the array.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dims.iter().product()
    }

    /// Whether the array is empty (it never is).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Complex values in the half spectrum.
    #[must_use]
    pub fn spectrum_len(&self) -> usize {
        self.cplx.len()
    }

    /// Forward (r2c) or inverse (c2r).
    #[must_use]
    pub fn direction(&self) -> Direction {
        self.cplx.direction()
    }

    /// Choose the normalization, which scales by the real element count `prod(dims)`.
    #[must_use]
    pub fn with_normalization(mut self, normalization: Normalization) -> Self {
        self.cplx.core.normalization = normalization;
        self
    }
}

impl<E: FftReal, P: FftPolicy> Planner<E, P> {
    /// The shared constructor. `skip_last` leaves the last axis unplanned (the real N-D plan
    /// runs it as real rows itself).
    fn build_nd(&self, dims: &[usize], dir: Direction, lanes: usize, rows: Option<SinglePlan<E, P>>, skip_last: bool) -> PlanNd<E, P> {
        assert!(!dims.is_empty(), "an N-D plan needs at least one dimension");
        assert!(dims.iter().all(|&d| d > 0), "every dimension must be at least 1, got {dims:?}");
        let total = element_count(dims);

        let last = dims.len() - 1;
        let axes: Vec<Option<PlanCore<E>>> = dims
            .iter()
            .enumerate()
            .map(|(a, &d)| (d > 1 && !(skip_last && a == last)).then(|| self.plan_preserving(d, dir).into_core()))
            .collect();

        PlanNd {
            core: PlanNdCore {
                dims: dims.into(),
                direction: dir,
                normalization: Normalization::None,
                axes: axes.into_boxed_slice(),
                prefetch_next: true,
                norm_len: total,
            },
            rows,
            lanes,
            batched_rows: false,
            row_scratch_len: 0,
        }
    }

    /// Plan an N-D transform for [`execute_nd_generic`] at a block type of `lanes` lanes,
    /// for any [`FftReal`], including the `Dual` and `Compensated` scalars. Every axis,
    /// rows included, runs through the generic executor (pass `with_rows = true`).
    /// [`PlanNd::make_scratch`] sizes the buffers for `lanes`.
    ///
    /// # Panics
    ///
    /// Panics if `dims` is empty, any dimension is zero, or the element count overflows `usize`.
    #[must_use]
    pub fn plan_nd_generic(&self, dims: &[usize], dir: Direction, lanes: usize) -> PlanNd<E, P> {
        self.build_nd(dims, dir, lanes, None, false)
    }
}

/// Stores result block `idx` interleaved at `ptr + idx * stride` complex values, times the
/// normalization scale when there is one.
///
/// One sink type (a predictable branch, not two types) so each strip stamps one Stockham
/// chain: every extra chain copy multiplies compile time across backends.
struct StridedSink<E, R> {
    ptr: *mut Complex<E>,
    stride: usize,
    scale: Option<R>,
}

impl<C: AosComplex> StageSink<C> for StridedSink<RealElement<C>, C::Real> {
    #[inline(always)]
    unsafe fn put(&mut self, idx: usize, value: C) {
        let value = match self.scale {
            Some(s) => value * s,
            None => value,
        };

        // SAFETY: the strip kernel built this sink over `len` rows of `LANES` values each.
        unsafe { value.store(self.ptr.add(idx * self.stride)) }
    }
}

/// One strip: `LANES` adjacent length-`len` transforms whose element `k` starts at
/// `ptr + k * stride`, transformed in place.
///
/// # Safety
///
/// `ptr + k * stride .. + LANES` is valid for reads and writes for every `k < len`, and
/// `work`/`scratch` hold at least `len` blocks.
#[inline(always)]
unsafe fn strip<C: AosComplex, const U: bool, const T: bool>(
    plan: &PlanCore<RealElement<C>>,
    ptr: *mut Complex<RealElement<C>>,
    stride: usize,
    work: &mut [C],
    scratch: &mut [C],
    scale: Option<C::Real>,
    prefetch_next: bool,
) where
    RealElement<C>: FftReal,
{
    let len = plan.len();

    let wp = work.as_mut_ptr();
    assert!(work.len() >= len, "strip work buffer is short");

    let mut k = 0;
    while k < len {
        if prefetch_next {
            // The next strip's row `k`: the adjacent `LANES` values. A hint, so a pointer
            // past the array is harmless.
            thermite::backend::prefetch::prefetch::<3, false>(ptr.wrapping_add(k * stride + C::LANES).cast());
        }

        // SAFETY: k < len, within both `work` and the caller's rows.
        unsafe { wp.add(k).write(C::load(ptr.add(k * stride))) };
        k += 1;
    }

    #[allow(irrefutable_let_patterns)]
    let Node::Stockham {
        schedule,
        twiddles,
        two_level: None,
        ..
    } = &plan.root
    else {
        // Plans without a sink-aware Stockham chain: transform in `work`, then store.
        crate::plan::execute_core::<C, U, T>(plan, &mut work[..len], scratch);

        let mut k = 0;
        while k < len {
            // SAFETY: as for the load.
            unsafe {
                let v = *wp.add(k);
                match scale {
                    None => v.store(ptr.add(k * stride)),
                    Some(s) => (v * s).store(ptr.add(k * stride)),
                }
            }
            k += 1;
        }
        return;
    };

    let (work, scratch) = (&mut work[..len], &mut scratch[..len]);
    let mut sink = StridedSink { ptr, stride, scale };

    stockham_into::<C, _, U>(work, scratch, schedule, twiddles, plan.direction, &mut sink);
}

/// Transform one axis of `data`: `plan.len()`-long transforms at element stride `stride`,
/// `data.len() / (len * stride)` outer repetitions of `stride` transforms each.
///
/// `work` and `scratch` hold at least `len` blocks, `temp` at least `len * LANES` values.
///
/// # Panics
///
/// Panics if `data` is not a whole number of `len * stride` slabs or the buffers are short.
///
/// Outlined per vector type (with that type's own target features): it loops over the
/// whole array, so the call is noise, and one copy per type keeps compile time down.
#[thermite::dispatch(C, outline)]
pub(crate) fn axis_pass<C: AosComplex, const U: bool, const T: bool>(
    plan: &PlanCore<RealElement<C>>,
    data: &mut [Complex<RealElement<C>>],
    stride: usize,
    work: &mut [C],
    scratch: &mut [C],
    temp: &mut [Complex<RealElement<C>>],
    scale: Option<C::Real>,
    prefetch_next: bool,
) where
    RealElement<C>: FftReal,
{
    let lanes = C::LANES;
    let len = plan.len();
    // An overflowing slab fails the `slab > 0` check below.
    let slab = match len.checked_mul(stride) {
        Some(slab) => slab,
        None => 0,
    };

    assert!(
        slab > 0 && data.len().is_multiple_of(slab) && work.len() >= len && scratch.len() >= len,
        "axis pass buffers do not match len {len}, stride {stride}"
    );

    let outer = data.len() / slab;
    let base = data.as_mut_ptr();

    // Each slab holds `stride` columns. The first `whole` of them (a multiple of LANES) run
    // as in-place strips of `LANES` adjacent columns. The `rem` left over in every slab are
    // gathered `LANES` at a time into the `[len][LANES]` staging buffer `temp`. Leftover
    // transform `u` starts at `(u / rem) * slab + whole + u % rem`. One `strip` call site
    // for both, so the chain is stamped once.
    let rem = stride % lanes;
    let whole = stride - rem;
    let per = whole / lanes;
    assert!(rem == 0 || temp.len() >= len * lanes, "gather staging buffer is short");

    let direct_strips = outer * per;
    let gathered = outer * rem;
    let strips = direct_strips + gathered.div_ceil(lanes);

    let tp = temp.as_mut_ptr();
    let zero = Complex::new(RealElement::<C>::from_f64(0.0), RealElement::<C>::from_f64(0.0));

    let mut i = 0;
    while i < strips {
        let direct = i < direct_strips;
        let g = (i - if direct { 0 } else { direct_strips }) * lanes;

        let (ptr, step) = if direct {
            // SAFETY: `per > 0` here, and columns `(i % per) * LANES .. + LANES` lie within
            // the `whole` columns of slab `i / per`.
            (unsafe { base.add((i / per) * slab + (i % per) * lanes) }, stride)
        } else {
            let mut l = 0;
            while l < lanes {
                let u = g + l;
                let mut k = 0;

                if u < gathered {
                    let start = (u / rem) * slab + whole + u % rem;
                    while k < len {
                        // SAFETY: start + k * stride < (u / rem + 1) * slab <= data.len(),
                        // and k * lanes + l < len * lanes <= temp.len().
                        unsafe { tp.add(k * lanes + l).write(*base.add(start + k * stride)) };
                        k += 1;
                    }
                } else {
                    while k < len {
                        // SAFETY: as above.
                        unsafe { tp.add(k * lanes + l).write(zero) };
                        k += 1;
                    }
                }
                l += 1;
            }
            (tp, lanes)
        };

        // SAFETY: `ptr` addresses `len` rows of `LANES` values at `step` (see above).
        unsafe { strip::<C, U, T>(plan, ptr, step, work, scratch, scale, prefetch_next && direct) };

        let mut l = 0;
        while !direct && l < lanes && g + l < gathered {
            let u = g + l;
            let start = (u / rem) * slab + whole + u % rem;
            let mut k = 0;
            while k < len {
                // SAFETY: as for the gather.
                unsafe { base.add(start + k * stride).write(*tp.add(k * lanes + l)) };
                k += 1;
            }
            l += 1;
        }

        i += 1;
    }
}

/// Run every axis of `plan` over `data`, generic over the block type (so it also runs at
/// `Complex<Dual<..>>`). When `with_rows` is false the last axis is assumed done already.
///
/// `data` is the row-major array itself, AoS, by design: each axis pass loads `C::LANES`
/// adjacent columns as one lane-major strip straight out of it (no transpose), so only the
/// working buffers are blocks. `work`, `scratch` and `temp` are [`NdScratch`]'s, from
/// [`PlanNd::make_scratch`] on a [`Planner::plan_nd_generic`] plan for `C::LANES` lanes.
///
/// The scale goes into the last axis pass executed. If no pass runs, a plain loop applies it.
///
/// `#[inline(always)]`: called from inside a `#[dispatch]` function.
///
/// # Panics
///
/// Panics if `data` is not exactly the planned size or the buffers are short.
/// [`try_execute_nd_generic`] returns that as an error instead.
#[inline(always)]
pub fn execute_nd_generic<C: AosComplex>(
    plan: &PlanNd<RealElement<C>>,
    data: &mut [Complex<RealElement<C>>],
    with_rows: bool,
    work: &mut [C],
    scratch: &mut [C],
    temp: &mut [Complex<RealElement<C>>],
) where
    RealElement<C>: FftReal,
{
    execute_nd_core::<C, true, false>(&plan.core, data, with_rows, work, scratch, temp);
}

/// [`execute_nd_generic`] for a plan of any policy `P`: runs `P`'s executor. Denormals are the
/// caller's, as in [`execute_generic_p`](crate::execute_generic_p).
///
/// # Panics
///
/// As [`execute_nd_generic`]; [`try_execute_nd_generic_p`] returns it as an error instead.
#[inline(always)]
pub fn execute_nd_generic_p<C: AosComplex, P: FftPolicy>(
    plan: &PlanNd<RealElement<C>, P>,
    data: &mut [Complex<RealElement<C>>],
    with_rows: bool,
    work: &mut [C],
    scratch: &mut [C],
    temp: &mut [Complex<RealElement<C>>],
) where
    RealElement<C>: FftReal,
{
    let core = &plan.core;
    thermite::const_match! { (crate::policy::unrolled::<P>(), crate::policy::compact::<P>());
        (true, true) => execute_nd_core::<C, true, true>(core, data, with_rows, work, scratch, temp),
        (true, false) => execute_nd_core::<C, true, false>(core, data, with_rows, work, scratch, temp),
        (false, true) => execute_nd_core::<C, false, true>(core, data, with_rows, work, scratch, temp),
        _ => execute_nd_core::<C, false, false>(core, data, with_rows, work, scratch, temp),
    }
}

/// The calls [`execute_nd_generic`] accepts, as an error.
#[inline(always)]
fn check_nd_generic<C: AosComplex>(
    core: &PlanNdCore<RealElement<C>>,
    data: usize,
    with_rows: bool,
    work: usize,
    scratch: usize,
    temp: usize,
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    if data != core.len() {
        return Err(crate::ExecuteError::Input { expected: core.len(), found: data });
    }
    core.check_axes(with_rows, C::LANES, C::LANES, work, scratch, temp)
}

/// [`execute_nd_generic`], reporting a wrong buffer instead of panicking.
///
/// # Errors
///
/// If `data` is not the planned size, or `work` or `scratch` (in blocks) or `temp` (in
/// complex values) is shorter than the axis passes need, tested in that order. A buffer
/// is not needed when no pass of its kind runs. Nothing is written in that case.
#[inline(always)]
pub fn try_execute_nd_generic<C: AosComplex>(
    plan: &PlanNd<RealElement<C>>,
    data: &mut [Complex<RealElement<C>>],
    with_rows: bool,
    work: &mut [C],
    scratch: &mut [C],
    temp: &mut [Complex<RealElement<C>>],
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    check_nd_generic::<C>(&plan.core, data.len(), with_rows, work.len(), scratch.len(), temp.len())?;

    execute_nd_generic::<C>(plan, data, with_rows, work, scratch, temp);
    Ok(())
}

/// [`execute_nd_generic_p`], reporting a wrong buffer instead of panicking.
///
/// # Errors
///
/// As [`try_execute_nd_generic`].
#[inline(always)]
pub fn try_execute_nd_generic_p<C: AosComplex, P: FftPolicy>(
    plan: &PlanNd<RealElement<C>, P>,
    data: &mut [Complex<RealElement<C>>],
    with_rows: bool,
    work: &mut [C],
    scratch: &mut [C],
    temp: &mut [Complex<RealElement<C>>],
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    check_nd_generic::<C>(&plan.core, data.len(), with_rows, work.len(), scratch.len(), temp.len())?;

    execute_nd_generic_p::<C, P>(plan, data, with_rows, work, scratch, temp);
    Ok(())
}

/// [`execute_nd_generic`] with the codegen choices as parameters (see
/// [`crate::plan::execute_core`]).
#[inline(always)]
pub(crate) fn execute_nd_core<C: AosComplex, const U: bool, const T: bool>(
    plan: &PlanNdCore<RealElement<C>>,
    data: &mut [Complex<RealElement<C>>],
    with_rows: bool,
    work: &mut [C],
    scratch: &mut [C],
    temp: &mut [Complex<RealElement<C>>],
) where
    RealElement<C>: FftReal,
{
    assert_eq!(data.len(), plan.len(), "data must hold exactly the planned array");

    let rank = plan.dims.len();
    let factor = match plan.normalization {
        Normalization::None => None,
        norm => Some(crate::plan::element_scale::<RealElement<C>>(norm, plan.norm_len)),
    };
    let scale = match factor {
        Some(s) => Some(C::Real::splat(s)),
        None => None,
    };

    // Axes run last-to-first, and the lowest-index non-trivial one carries the scale.
    let end = if with_rows { rank } else { rank - 1 };
    let mut final_axis = None;
    let mut a = 0;
    while a < end {
        if plan.axes[a].is_some() {
            final_axis = Some(a);
            break;
        }
        a += 1;
    }

    let mut stride = 1;
    let mut a = rank;
    while a > 0 {
        a -= 1;

        if a < end
            && let Some(axis) = &plan.axes[a]
        {
            let s = if final_axis == Some(a) { scale } else { None };
            axis_pass::<C, U, T>(axis, data, stride, work, scratch, temp, s, plan.prefetch_next);
        }

        stride *= plan.dims[a];
    }

    if final_axis.is_none()
        && let Some(s) = factor
    {
        for z in data.iter_mut() {
            *z = Complex::new(z.re * s, z.im * s);
        }
    }
}

macro_rules! impl_nd {
    ($E:ty, $width:ident, $run:ident) => {
        #[thermite::dispatch(S, outline)]
        fn $run<S: Simd, const U: bool, const T: bool, const D: bool>(
            plan: &PlanNdCore<$E>,
            data: &mut [Complex<$E>],
            with_rows: bool,
            work: &mut AlignedComplex<$E>,
            scratch: &mut AlignedComplex<$E>,
            temp: &mut AlignedComplex<$E>,
        ) {
            type C<S> = Complex<Vector<<S as NativeSimd>::$width>>;
            let _guard = denormal_guard!(S, D);

            execute_nd_core::<C<S>, U, T>(
                plan,
                data,
                with_rows,
                work.as_blocks_mut::<C<S>>(),
                scratch.as_blocks_mut::<C<S>>(),
                temp,
            );
        }

        impl PlanNdCore<$E> {
            /// `DefaultFft`'s dispatch crossing, compiled here once.
            fn run_default(
                &self,
                data: &mut [Complex<$E>],
                with_rows: bool,
                work: &mut AlignedComplex<$E>,
                scratch: &mut AlignedComplex<$E>,
                temp: &mut AlignedComplex<$E>,
            ) {
                thermite::dispatch_dyn!(for<S> $run::<S, true, false, false>(self, data, with_rows, work, scratch, temp))
            }

            /// Every other policy's crossing.
            #[inline(always)]
            fn run_any<const U: bool, const T: bool, const D: bool>(
                &self,
                data: &mut [Complex<$E>],
                with_rows: bool,
                work: &mut AlignedComplex<$E>,
                scratch: &mut AlignedComplex<$E>,
                temp: &mut AlignedComplex<$E>,
            ) {
                thermite::dispatch_dyn!(for<S> $run::<S, U, T, D>(self, data, with_rows, work, scratch, temp))
            }
        }

        impl<P: FftPolicy> PlanNd<$E, P> {
            /// The complex axes through `P`'s executor.
            #[inline(always)]
            fn run_axes(
                &self,
                data: &mut [Complex<$E>],
                with_rows: bool,
                work: &mut AlignedComplex<$E>,
                scratch: &mut AlignedComplex<$E>,
                temp: &mut AlignedComplex<$E>,
            ) {
                let core = &self.core;
                codegen_switch!(
                    P,
                    core.run_default(data, with_rows, work, scratch, temp),
                    [core.run_any],
                    (data, with_rows, work, scratch, temp)
                )
            }

            /// The scratch lengths [`Self::run_axes`] accepts, as an error: long enough for the
            /// axis passes, and `work` and `scratch` whole blocks of the backend's lanes.
            fn check_scratch(&self, with_rows: bool, nd: &NdScratch<$E>) -> Result<(), crate::ExecuteError> {
                let lanes = Plan::<$E>::lanes();
                self.core.check_axes(with_rows, lanes, 1, nd.work.len(), nd.scratch.len(), nd.temp.len())?;

                for found in [nd.work.len(), nd.scratch.len()] {
                    if !found.is_multiple_of(lanes) {
                        return Err(crate::ExecuteError::Count { unit: lanes, found });
                    }
                }
                Ok(())
            }
        }

        impl<P: FftPolicy> Planner<$E, P> {
            /// Plan an N-D transform of a row-major array of shape `dims` (outermost first).
            ///
            /// # Panics
            ///
            /// Panics if `dims` is empty, any dimension is zero, or the element count overflows
            /// `usize`.
            #[must_use]
            pub fn plan_nd(&self, dims: &[usize], dir: Direction) -> PlanNd<$E, P> {
                assert!(!dims.is_empty(), "an N-D plan needs at least one dimension");

                let last = dims[dims.len() - 1];
                // Rows run as one single transform each only at in-register codelet lengths, or
                // with fewer rows than lanes, otherwise `LANES` rows at once through the
                // lane-major AoS batch.
                let lanes = Plan::<$E>::lanes();
                let row_count = dims[..dims.len() - 1].iter().product::<usize>();
                let codelet = crate::policy::unrolled::<P>() && crate::algorithm::single::codelet_supported(last, lanes);
                let batched = row_count >= lanes && !codelet;
                let rows = (last > 1).then(|| self.plan_single_preserving(last, dir));

                let row_scratch_len = rows.as_ref().map_or(0, SinglePlan::<$E, P>::batched_aos_scratch_len);
                let mut plan = self.build_nd(dims, dir, lanes, rows, false);
                plan.row_scratch_len = row_scratch_len;
                plan.batched_rows = batched;
                plan
            }

            /// Plan a real-input N-D transform of a row-major array of shape `dims`: forward
            /// r2c (`prod(dims)` reals to the half spectrum of shape
            /// `[d_0, .., d_{k-2}, d_{k-1}/2 + 1]`) or inverse c2r. The last dimension must be
            /// even.
            ///
            /// # Panics
            ///
            /// Panics if `dims` is empty, any dimension is zero, the last is odd, or the element
            /// count overflows `usize`.
            #[must_use]
            pub fn plan_real_nd(&self, dims: &[usize], dir: Direction) -> RealPlanNd<$E, P> {
                assert!(!dims.is_empty(), "an N-D plan needs at least one dimension");

                let k = dims.len() - 1;
                let n = dims[k];
                assert!(n >= 2 && n.is_multiple_of(2), "the last dimension must be even, got {n}");

                let mut cdims: Vec<usize> = dims.to_vec();
                cdims[k] = n / 2 + 1;

                let mut cplx = self.build_nd(&cdims, dir, Plan::<$E>::lanes(), None, true);
                cplx.core.norm_len = element_count(dims);

                RealPlanNd {
                    dims: dims.into(),
                    rows: self.plan_real_single(n, dir),
                    cplx,
                }
            }
        }

        impl<P: FftPolicy> RealPlanNd<$E, P> {
            /// Scratch sized for this plan.
            #[must_use]
            pub fn make_scratch(&self) -> RealNdScratch<$E> {
                RealNdScratch {
                    nd: self.cplx.make_scratch(),
                    rows: self.rows.make_scratch(),
                }
            }

            /// Forward real N-D transform: `input` (`prod(dims)` reals, row-major) to
            /// `output` (the half spectrum, [`Self::spectrum_len`] values, row-major over
            /// [`Self::spectrum_dims`]). `input` is not modified.
            ///
            /// # Panics
            ///
            /// Panics if this is an inverse plan or a buffer has the wrong length.
            /// [`Self::try_execute_r2c`] returns that as an error instead.
            pub fn execute_r2c(&self, input: &[$E], output: &mut [Complex<$E>], scratch: &mut RealNdScratch<$E>) {
                assert_eq!(self.direction(), Direction::Forward, "execute_r2c needs a forward plan");
                assert_eq!(input.len(), self.len(), "input must hold exactly the planned array");
                assert_eq!(output.len(), self.spectrum_len(), "output must hold the half spectrum");

                self.rows.execute_r2c_many(input, output, &mut scratch.rows);

                let nd = &mut scratch.nd;
                self.cplx.run_axes(output, false, &mut nd.work, &mut nd.scratch, &mut nd.temp);
            }

            /// [`Self::execute_r2c`], reporting a wrong plan or buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If this is an inverse plan, `input` is not [`Self::len`] values, `output` is
            /// not [`Self::spectrum_len`] values, a buffer of `scratch.nd` is too short or
            /// not a whole number of lane blocks, or `scratch.rows` is shorter than the row
            /// plan needs. Nothing is written in that case.
            pub fn try_execute_r2c(
                &self,
                input: &[$E],
                output: &mut [Complex<$E>],
                scratch: &mut RealNdScratch<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                if self.direction() != Direction::Forward {
                    return Err(ExecuteError::Direction);
                }
                if input.len() != self.len() {
                    return Err(ExecuteError::Input { expected: self.len(), found: input.len() });
                }
                if output.len() != self.spectrum_len() {
                    return Err(ExecuteError::Output { expected: self.spectrum_len(), found: output.len() });
                }
                self.cplx.check_scratch(false, &scratch.nd)?;

                // Validates `scratch.rows` before writing anything.
                self.rows.try_execute_r2c_many(input, output, &mut scratch.rows)?;

                let nd = &mut scratch.nd;
                self.cplx.run_axes(output, false, &mut nd.work, &mut nd.scratch, &mut nd.temp);
                Ok(())
            }

            /// Inverse real N-D transform: `input` (the half spectrum) to `output`
            /// (`prod(dims)` reals). **`input` is clobbered** (the complex axes run in place
            /// on it). Unnormalized by default.
            ///
            /// # Panics
            ///
            /// Panics if this is a forward plan or a buffer has the wrong length.
            /// [`Self::try_execute_c2r`] returns that as an error instead.
            pub fn execute_c2r(&self, input: &mut [Complex<$E>], output: &mut [$E], scratch: &mut RealNdScratch<$E>) {
                assert_eq!(self.direction(), Direction::Inverse, "execute_c2r needs an inverse plan");
                assert_eq!(input.len(), self.spectrum_len(), "input must hold the half spectrum");
                assert_eq!(output.len(), self.len(), "output must hold exactly the planned array");

                let nd = &mut scratch.nd;
                self.cplx.run_axes(input, false, &mut nd.work, &mut nd.scratch, &mut nd.temp);

                self.rows.execute_c2r_many(input, output, &mut scratch.rows);
            }

            /// [`Self::execute_c2r`], reporting a wrong plan or buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If this is a forward plan, `input` is not [`Self::spectrum_len`] values,
            /// `output` is not [`Self::len`] values, a buffer of `scratch.nd` is too short or
            /// not a whole number of lane blocks, or `scratch.rows` is shorter than the row
            /// plan needs. Nothing is written in that case (`input` is only clobbered once
            /// every check has passed).
            pub fn try_execute_c2r(
                &self,
                input: &mut [Complex<$E>],
                output: &mut [$E],
                scratch: &mut RealNdScratch<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                if self.direction() != Direction::Inverse {
                    return Err(ExecuteError::Direction);
                }
                if input.len() != self.spectrum_len() {
                    return Err(ExecuteError::Input { expected: self.spectrum_len(), found: input.len() });
                }
                if output.len() != self.len() {
                    return Err(ExecuteError::Output { expected: self.len(), found: output.len() });
                }
                self.cplx.check_scratch(false, &scratch.nd)?;

                // The row pass runs after the axes, so its scratch is tested before either.
                let needed = self.rows.c2r_scratch_needed();
                if scratch.rows.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.rows.len() });
                }

                let nd = &mut scratch.nd;
                self.cplx.run_axes(input, false, &mut nd.work, &mut nd.scratch, &mut nd.temp);

                self.rows.execute_c2r_many(input, output, &mut scratch.rows);
                Ok(())
            }
        }

        impl<P: FftPolicy> PlanNd<$E, P> {
            /// Transform the row-major array `data` in place.
            ///
            /// # Panics
            ///
            /// Panics if `data` is not exactly [`Self::len`] values or `scratch` was not
            /// built by [`Self::make_scratch`] for this plan. [`Self::try_execute`] returns
            /// that as an error instead.
            pub fn execute(&self, data: &mut [Complex<$E>], scratch: &mut NdScratch<$E>) {
                assert_eq!(data.len(), self.len(), "data must hold exactly the planned array");

                let last = &self.core.axes[self.core.dims.len() - 1];
                let mut rows_done = last.is_none();

                if !rows_done {
                    if let (true, Some(row_plan)) = (self.batched_rows, last) {
                        row_plan.batched_aos::<P>(data, &mut scratch.work, &mut scratch.scratch);
                        rows_done = true;
                    } else if let Some(rows) = &self.rows {
                        // Every row in one call: the per-row checks and dispatch are hoisted.
                        rows.execute_batched_aos(data, &mut scratch.rows);
                        rows_done = true;
                    }
                }

                self.run_axes(
                    data,
                    !rows_done,
                    &mut scratch.work,
                    &mut scratch.scratch,
                    &mut scratch.temp,
                );
            }

            /// [`Self::execute`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `data` is not [`Self::len`] values, or a buffer of `scratch` is shorter than
            /// the row and axis passes need, or `scratch.work` or `scratch.scratch` is not a
            /// whole number of lane blocks. Nothing is written in that case.
            pub fn try_execute(&self, data: &mut [Complex<$E>], scratch: &mut NdScratch<$E>) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                if data.len() != self.len() {
                    return Err(ExecuteError::Input { expected: self.len(), found: data.len() });
                }

                // Mirror `execute`: which pass handles the last axis, and what it reads.
                let rows_done = match &self.core.axes[self.core.dims.len() - 1] {
                    None => true,
                    Some(row_plan) if self.batched_rows => {
                        let (work, rest) = row_plan.aos_halves();
                        if scratch.work.len() < work {
                            return Err(ExecuteError::Buffer { name: "work", needed: work, found: scratch.work.len() });
                        }
                        if scratch.scratch.len() < rest {
                            return Err(ExecuteError::Buffer { name: "scratch", needed: rest, found: scratch.scratch.len() });
                        }
                        true
                    }
                    Some(_) => match &self.rows {
                        Some(rows) => {
                            let needed = rows.batched_aos_scratch_len();
                            if scratch.rows.len() < needed {
                                return Err(ExecuteError::Scratch { needed, found: scratch.rows.len() });
                            }
                            true
                        }
                        None => false,
                    },
                };
                self.check_scratch(!rows_done, scratch)?;

                self.execute(data, scratch);
                Ok(())
            }
        }
    };
}

impl_nd!(f32, f32xN, run_nd_f32);
impl_nd!(f64, f64xN, run_nd_f64);
