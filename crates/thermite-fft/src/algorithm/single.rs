//! The single-transform path: one FFT of one signal, straight out of the caller's
//! AoS buffer.
//!
//! **This is the "fast, period" mode.** The batched kernel wants lane-major data, and a
//! caller with one ordinary `[Complex<f32>]` would have to transpose into that layout
//! first, at a cost above the transform's own. The fix is not a faster transpose. It is to
//! not have one.
//!
//! # The decomposition
//!
//! Stockham's first stage (`s = 1`, radix `r`) reads `src[p + j*m]` for `j in 0..r`.
//! Vectorize over `p`: those `r` inputs land in `r` **separate registers**, each holding
//! `LANES` consecutive columns. An `r`-point DFT there is vertical complex arithmetic
//! between registers, with no shuffles and no horizontal ops. The only structural work is the
//! write, `dst[r*p + j]`, which is an `r`-way lane interleave (a transpose).
//!
//! Choose **`r = LANES`**. Then `s` jumps from 1 straight to `LANES` in one stage, and the
//! state afterwards is:
//!
//! ```text
//! bin (q + LANES*i)  lives at  block i, lane q      (q in 0..LANES, i in 0..N/LANES)
//! ```
//!
//! which says: the remaining work is `LANES` independent transforms of length `N/LANES`,
//! one per lane, in lane-major layout. **That is exactly the batched kernel** - the same
//! [`crate::algorithm::stockham`] driver, unchanged, with no shuffles at any stage.
//!
//! So the "hard SIMD problem" of a single transform reduces to: one vertical DFT-`LANES`,
//! one transpose, then the batched code.
//!
//! # Layouts
//!
//! * The caller's buffer is **AoS** `[Complex<E>]`, which is what everyone has.
//!   `Complex<V>::load` deinterleaves it into a register through the tuned interleave
//!   engine (a NEON `LD2`), so the boundary conversion is free at the load, not a pass.
//! * Everything after the prologue is **block layout** (`[Complex<V>]`), so the interior
//!   butterflies are pure vertical ops.
//! * The result goes back to AoS through the interior's last stage, which stores each
//!   block interleaved ([`AosSink`]), so there is no epilogue pass either.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thermite::prelude::{BitwiseVector, FloatVector, GenericVector};
use thermite::swizzle::Swizzle;
use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use crate::algorithm::codelets::{dft2, dft4, dft8, dft16};
use crate::algorithm::stockham::{
    LastStage, NoTrace, RealElement, StageSink, TwoLevelRef, delta_corr, splat_twiddle, stockham, stockham_body,
    stockham_body_tl,
};
use crate::common::Radix;
use crate::policy::PlanGen;
use crate::vector_utils::rotation_signs;
use crate::{Direction, FftReal};

/// The prologue and epilogue move between the caller's AoS `[Complex<E>]` and the block
/// type `C`, which needs `C::Element == Complex<E>`. That holds for every `Complex<V>`
/// but `ComplexVector` does not state it, so the functions that touch AoS memory carry it
/// as a bound. This alias keeps the `where` clauses readable.
pub trait AosComplex: ComplexVector<Element = Complex<RealElement<Self>>> {}
impl<C: ComplexVector<Element = Complex<RealElement<C>>>> AosComplex for C {}

/// The plan-time data a single transform needs on top of the batched machinery.
#[derive(Debug)]
pub struct SingleParts<E: FftReal> {
    /// Transform length.
    pub len: usize,
    /// The prologue's radix, which is the lane count of the backend that will run it.
    ///
    /// Baked in at plan time because the twiddle table's _layout_ depends on it. An
    /// execute on a different lane count would read the table wrong, so it is checked.
    pub lanes: usize,
    /// Prologue twiddle real parts, **planar and lane-major**: for column group `g` and row
    /// `j in 1..LANES`, `LANES` consecutive entries holding `re(w((g*LANES + l) * j, N))` for
    /// `l in 0..LANES`. A plain vector load therefore yields "the twiddle for each lane's own
    /// column", which is the one place in the crate that wants a lane-varying table (plan, 2.6).
    ///
    /// **Planar** (separate re/im arrays, like the codelets' `tw_r`/`tw_i`) because the table
    /// is plan-time data we control: an interleaved `[Complex<E>]` table forces a
    /// _deinterleaving_ AoS load per twiddle at execute time, shuffle traffic comparable to
    /// the prologue's transpose itself. Two plain loads cost zero shuffles.
    pub prologue_tw_re: Box<[E]>,
    /// Prologue twiddle imaginary parts, paired index-for-index with [`Self::prologue_tw_re`].
    pub prologue_tw_im: Box<[E]>,
    /// `[cos(pi/8), sin(pi/8)]` at this element's precision: the only constants [`dft16`]
    /// cannot form from `sqrt(1/2)` and a rotation. Read only at 16 lanes.
    pub pi8: [E; 2],
    /// Schedule for the inner length-`N/LANES` transforms.
    pub inner_schedule: Box<[Radix]>,
    /// Twiddles for the inner transforms: scalar, splatted, exactly as in the batched
    /// mode, because all `LANES` sub-transforms have the same length.
    pub inner_twiddles: Box<[Complex<E>]>,
    /// When set, the interleaved mixed-radix codelet handles this transform (faster, and it
    /// covers the sub-`LANES^2` sizes the planar prologue cannot). Present when
    /// [`codelet_supported`]. The executor prefers it and ignores the planar fields above.
    pub codelet: Option<CodeletData<E>>,
    /// Six-step decomposition of the **interior** length-`m` transform, present when
    /// `m = N / LANES` reaches [`crate::tuning::min_blocks`]. When set, the
    /// executor runs it in place of the flat `inner_schedule` Stockham chain (which is then
    /// left empty), keeping the large-N interior cache-resident.
    pub interior_sixstep: Option<SixStepParts<E>>,
    /// The low-memory tables ([`crate::twiddles::TwiddleStorage::Compact`]). When set, the
    /// planar prologue reads these instead of [`Self::prologue_tw_re`] (left empty), and the
    /// interior's two-level stages read [`CompactSingle::inner`].
    pub compact: Option<Box<CompactSingle<E>>>,
    /// Which executor runs this plan when [`Self::codelet`] is unset.
    pub kind: SingleKind<E>,
    /// Complex values each of the `work` and `scratch` buffers must hold (a whole number of
    /// vectors).
    pub scratch_len: usize,
}

/// How a single transform without an interleaved codelet runs.
#[derive(Debug)]
pub enum SingleKind<E: FftReal> {
    /// The planar prologue plus the batched interior: `N = LANES * m`, `m >= LANES`, `m`
    /// free of primes above `Radix::MAX_PRIME`.
    Planar,
    /// The batched executor on lane 0 of each block: every other `N`, at scalar speed. For
    /// small lengths and lengths the planar prologue cannot split.
    Lane0(crate::plan::PlanCore<E>),
    /// Bluestein over a planar single transform of the convolution length.
    Bluestein(Box<SingleBluestein<E>>),
    /// Rader over a planar single transform of length `N - 1`, for a prime `N`.
    Rader(Box<SingleRader<E>>),
    /// Two lane-batched passes over `N = N1 * N2`, `N1, N2 >= LANES` (see
    /// [`crate::algorithm::twopass`]): smooth lengths the planar prologue cannot split.
    TwoPass(Box<crate::algorithm::twopass::TwoPass<E>>),
    /// Two passes of straight-line bodies on interleaved registers ([`crate::small::TwoPassSmall`]),
    /// run by `SinglePlan` through plan-time entry points rather than [`execute`].
    SmallTwoPass(Box<crate::small::TwoPassSmall<E>>),
}

/// Plan-time data for a Rader single transform. See [`crate::algorithm::rader`].
#[derive(Debug)]
pub struct SingleRader<E: FftReal> {
    /// Transform length `N` (prime).
    pub len: usize,
    /// Convolution length `L = N - 1`, which the planar path supports with `L / LANES > LANES`.
    pub conv: usize,
    /// The forward planar plan of length `L`.
    pub inner: SingleParts<E>,
    /// `g^m mod N`, the gather order.
    pub gather: Box<[u32]>,
    /// `g^{-q} mod N`, the scatter order.
    pub scatter: Box<[u32]>,
    /// Filter real parts (length `L`, planar).
    pub filter_re: Box<[E]>,
    /// Filter imaginary parts.
    pub filter_im: Box<[E]>,
    /// The same transform as a lane-major batched plan, for running many signals at once.
    pub batch: crate::plan::PlanCore<E>,
}

/// Plan-time data for a Bluestein single transform. See [`crate::algorithm::bluestein`].
#[derive(Debug)]
pub struct SingleBluestein<E: FftReal> {
    /// Transform length `N`.
    pub len: usize,
    /// Convolution length `M`, which the planar path supports with `M / LANES > LANES`.
    pub m: usize,
    /// The forward planar plan of length `M`.
    pub inner: SingleParts<E>,
    /// Chirp real parts, planar, zero-padded to a whole number of vectors.
    pub chirp_re: Box<[E]>,
    /// Chirp imaginary parts, paired with [`Self::chirp_re`].
    pub chirp_im: Box<[E]>,
    /// Filter real parts (length `M`, planar).
    pub filter_re: Box<[E]>,
    /// Filter imaginary parts.
    pub filter_im: Box<[E]>,
    /// The same transform as a lane-major batched plan (its Bluestein node shares this
    /// convolution length), for running many signals at once.
    pub batch: crate::plan::PlanCore<E>,
}

/// Plan-time data for the interleaved codelet path (see `crate::interleaved`).
#[derive(Debug)]
pub struct CodeletData<E: FftReal> {
    /// Transform length (16, 32, or 64).
    pub n: usize,
    /// Pre-packed real twiddle parts (slot-major, duplicated per complex), loaded by the
    /// executor with `from_slice`.
    pub tw_r: Box<[E]>,
    /// Pre-packed imaginary twiddle parts, paired with [`Self::tw_r`].
    pub tw_i: Box<[E]>,
    /// Whether this size runs in two phases and needs the `work` buffer as scratch.
    pub needs_scratch: bool,
    /// Whether this is a [`crate::small`] body (its constant table in `tw_r`) rather than an
    /// interleaved codelet.
    pub small: bool,
    /// The multi-complex body's table ([`crate::small::build_pair_table`]) when a single
    /// transform of this length runs one ([`crate::small::pair_complexes`] above 1), else empty.
    pub tw_pair: Box<[E]>,
}

/// Whether the size-`len` codelet at `lanes` lanes needs a scratch buffer.
#[must_use]
pub fn codelet_needs_scratch(len: usize, lanes: usize) -> bool {
    match lanes {
        4 => crate::interleaved_c2::needs_scratch(len),
        _ => crate::interleaved::codelet_needs_scratch(len),
    }
}

/// Run the two-phase interleaved codelet of size `N` (`cp.n`) on `scalars` (the AoS buffer as
/// `2 N` reals) with `scratch` (`2 N` reals), choosing the family by `V::LANES`.
///
/// # Panics
///
/// Panics on a lane count or size with no codelet, or buffers that do not match the plan.
#[inline(always)]
pub fn run_mixed_n<V, const N: usize>(
    cp: &CodeletData<V::Element>,
    scalars: &mut [V::Element],
    scratch: &mut [V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    assert!(scalars.len() >= 2 * N, "mixed-radix codelet buffers do not match N={N}");
    let x = scalars.as_mut_ptr();
    // SAFETY: in place over the checked buffer.
    unsafe { run_mixed_n_to::<V, N>(cp, x, x, scratch, dir) }
}

/// [`run_mixed_n`] from the AoS signal at `x` to `y`.
///
/// # Safety
///
/// `x` and `y` are each valid for `2 N` scalars and equal or disjoint, and distinct from
/// `scratch`.
///
/// # Panics
///
/// As [`run_mixed_n`].
#[inline(always)]
pub unsafe fn run_mixed_n_to<V, const N: usize>(
    cp: &CodeletData<V::Element>,
    x: *const V::Element,
    y: *mut V::Element,
    scratch: &mut [V::Element],
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    debug_assert_eq!(cp.n, N);

    // SAFETY (both): per the contract.
    unsafe {
        if const { V::LANES == 8 } {
            crate::interleaved::run_mixed_n_to::<V, N>(x, y, scratch, &cp.tw_r, &cp.tw_i, dir);
        } else if const { V::LANES == 4 } {
            crate::interleaved_c2::run_mixed_n_to::<V, N>(x, y, scratch, &cp.tw_r, &cp.tw_i, dir);
        } else {
            panic!("no interleaved codelet family at {} lanes", V::LANES);
        }
    }
}

/// Plan-time tables for the interior six-step (`crate::algorithm::sixstep`). The interior
/// length `m = l1 * l2`. `sched_l1`/`tw_l1` plan the length-`l1` sub-transform, `sched_l2`/
/// `tw_l2` the length-`l2` one, and `cross_tw[n2*l1 + k1] == W_m^{n2*k1}` is the cross twiddle.
#[derive(Debug)]
pub struct SixStepParts<E: FftReal> {
    /// The first factor of `m`.
    pub l1: usize,
    /// The second factor of `m`.
    pub l2: usize,
    /// The length-`l1` sub-transform's schedule.
    pub sched_l1: Box<[Radix]>,
    /// The length-`l1` sub-transform's twiddles.
    pub tw_l1: Box<[Complex<E>]>,
    /// The length-`l2` sub-transform's schedule.
    pub sched_l2: Box<[Radix]>,
    /// The length-`l2` sub-transform's twiddles.
    pub tw_l2: Box<[Complex<E>]>,
    /// The cross twiddles.
    pub cross_tw: Box<[Complex<E>]>,
}

/// Build [`SixStepParts`] for a length-`m` interior transform (`m` a power of two).
fn build_sixstep_parts<E: FftReal>(m: usize, dir: Direction, g: &PlanGen<E>) -> SixStepParts<E> {
    let (l1, l2) = crate::algorithm::sixstep::factor(m);
    let sched_l1 = crate::algorithm::stockham::schedule_pow2(l1);
    let tw_l1 = crate::twiddles::build_stockham_with::<E>(l1, &sched_l1, dir, g);
    let sched_l2 = crate::algorithm::stockham::schedule_pow2(l2);
    let tw_l2 = crate::twiddles::build_stockham_with::<E>(l2, &sched_l2, dir, g);

    // Cross twiddle W_m^{n2*k1}, laid out [n2*l1 + k1] to match `sixstep::run`.
    let mut cross_tw = Vec::with_capacity(m);
    for n2 in 0..l2 {
        for k1 in 0..l1 {
            cross_tw.push(g.twiddle(n2 * k1, m, dir));
        }
    }

    SixStepParts {
        l1,
        l2,
        sched_l1: sched_l1.into_boxed_slice(),
        tw_l1,
        sched_l2: sched_l2.into_boxed_slice(),
        tw_l2,
        cross_tw: cross_tw.into_boxed_slice(),
    }
}

impl<E: FftReal> SingleParts<E> {
    /// Force the planar interior to the six-step or the flat Stockham chain (same prologue), so
    /// a bench can time both at one length. A two-pass plan is first replanned as planar. Only for flat-table planar plans with `N > LANES^2`
    /// and a power-of-two interior when `six_step`.
    #[doc(hidden)]
    pub fn __set_interior(&mut self, six_step: bool, dir: Direction) {
        if matches!(self.kind, SingleKind::TwoPass(_)) && planar_supported(self.len, self.lanes) {
            *self = plan::<E>(self.len, self.lanes, dir);
        }
        let m = self.len / self.lanes;
        assert!(
            matches!(self.kind, SingleKind::Planar) && self.codelet.is_none() && self.compact.is_none() && m > self.lanes,
            "not a flat-table planar plan"
        );
        if six_step {
            assert!(m.is_power_of_two(), "the six-step needs a power-of-two interior");
            self.interior_sixstep = Some(build_sixstep_parts::<E>(m, dir, &PlanGen::default()));
            self.inner_schedule = Box::new([]);
            self.inner_twiddles = Box::new([]);
        } else if self.interior_sixstep.take().is_some() {
            let sched = crate::algorithm::stockham::schedule_mixed(m).expect("planar interiors are smooth");
            self.inner_twiddles = crate::twiddles::build_stockham::<E>(m, &sched, dir);
            self.inner_schedule = sched.into_boxed_slice();
        }
    }

    /// Replace this plan with the [`SingleKind::TwoPass`] path at the same lane count, so a
    /// bench can time it against the planar interiors at one length. Panics if the length has
    /// no two-pass split or needs more scratch than [`Self::scratch_len`].
    #[doc(hidden)]
    pub fn __set_two_pass(&mut self, dir: Direction) {
        let tp = crate::algorithm::twopass::TwoPass::<E>::new(self.len, self.lanes, dir).expect("no two-pass split");
        assert!(self.lanes * tp.blocks() <= self.scratch_len, "two-pass needs more scratch");
        let scratch_len = self.scratch_len;
        *self = plan_kind(self.len, self.lanes, SingleKind::TwoPass(Box::new(tp)), scratch_len);
    }
}

/// A plan of `kind` with every planar field empty.
fn plan_kind<E: FftReal>(len: usize, lanes: usize, kind: SingleKind<E>, scratch_len: usize) -> SingleParts<E> {
    // W_16^1 in the inverse direction is cos(pi/8) + i*sin(pi/8).
    let w16 = E::twiddle(1, 16, Direction::Inverse);

    SingleParts {
        len,
        lanes,
        prologue_tw_re: Box::new([]),
        prologue_tw_im: Box::new([]),
        pi8: [w16.re, w16.im],
        inner_schedule: Box::new([]),
        inner_twiddles: Box::new([]),
        codelet: None,
        interior_sixstep: None,
        compact: None,
        kind,
        scratch_len,
    }
}

/// Whether the interleaved codelet path covers this length at this lane count: `N` in
/// 8..=256 at 8 lanes (`C == 4`, [`crate::interleaved`]) or 4 lanes (`C == 2`,
/// [`crate::interleaved_c2`]). It is preferred over the planar path (faster, and it reaches
/// the sub-`LANES^2` sizes the prologue rejects).
#[must_use]
pub fn codelet_supported(len: usize, lanes: usize) -> bool {
    match lanes {
        8 => crate::interleaved::codelet_covers(len),
        4 => crate::interleaved_c2::covers(len),
        _ => false,
    }
}

/// Whether the straight-line one-complex-per-register body ([`crate::small`]) runs this length:
/// the lengths it covers that neither an interleaved codelet nor the planar path takes.
#[must_use]
pub fn small_supported(len: usize, lanes: usize) -> bool {
    // Not on a 1-lane (scalar) backend, whose 2-lane registers are emulated.
    lanes >= 2
        && !matches!(len, 8 | 16)
        && crate::small::covers(len)
        && !codelet_supported(len, lanes)
        && !planar_supported(len, lanes)
}

/// Whether a batch of [`crate::small`] plans of this length runs `lanes / 2` signals at once
/// ([`crate::small::run_many`]): on 256-bit registers, the only width its entries are built for,
/// and up to `N = 20` (the larger bodies run one signal at a time).
#[must_use]
pub fn small_many_supported<E: FftReal>(len: usize, lanes: usize) -> bool {
    let wide = (lanes == 8 && size_of::<E>() == 4) || (lanes == 4 && size_of::<E>() == 8);
    wide && len >= lanes / 2 && matches!(len, 2..=16 | 18 | 20) && small_supported(len, lanes)
}

/// Lengths up to this run as [`SingleKind::SmallTwoPass`] when they split into two radices.
const SMALL_TWO_PASS_MAX: usize = 400;

/// Whether [`SingleKind::SmallTwoPass`] runs this length: on 256-bit registers (8 f32 or 4 f64
/// lanes, the only widths its entry points are built for), at lengths up to
/// `SMALL_TWO_PASS_MAX` that no codelet covers and that split into two radices.
#[must_use]
pub fn small_two_pass_supported<E: FftReal>(len: usize, lanes: usize) -> bool {
    let wide = (lanes == 8 && size_of::<E>() == 4) || (lanes == 4 && size_of::<E>() == 8);

    wide && len <= SMALL_TWO_PASS_MAX
        && !small_supported(len, lanes)
        && !codelet_supported(len, lanes)
        && crate::small::TwoPassSmall::<E>::factors(len, lanes).is_some()
}

/// Whether the single-transform path can run at this length and lane count: every `N >= 1`.
#[must_use]
pub fn supported(len: usize, _lanes: usize) -> bool {
    len > 0
}

/// Whether the planar prologue plus batched interior ([`SingleKind::Planar`]) covers this
/// length: `N = LANES * m` with `m >= LANES` and `m` free of primes above `Radix::MAX_PRIME`.
#[must_use]
pub fn planar_supported(len: usize, lanes: usize) -> bool {
    planar_supported_max(len, lanes, Radix::MAX_PRIME)
}

/// [`planar_supported`] with generic prime stages only up to `max_prime`.
#[must_use]
pub fn planar_supported_max(len: usize, lanes: usize, max_prime: usize) -> bool {
    matches!(lanes, 2 | 4 | 8 | 16)
        && len.is_multiple_of(lanes)
        && len / lanes >= lanes
        && crate::algorithm::stockham::is_smooth_max(len / lanes, max_prime)
}

/// Whether a length the planar path covers runs as [`SingleKind::TwoPass`] instead: from
/// [`crate::tuning::stream_bytes`] of signal.
#[must_use]
pub fn two_pass_large<E: FftReal>(len: usize) -> bool {
    len * size_of::<Complex<E>>() >= crate::tuning::stream_bytes()
}

/// Lengths below this that the planar path cannot take run on lane 0 when smooth. At and
/// above it, Bluestein over the planar path wins.
const LANE0_MAX_SMOOTH: usize = 1024;

/// Lengths below this with a large prime factor run Bluestein on lane 0 rather than over the
/// planar path.
const LANE0_MAX_PRIME: usize = 64;

/// Build the plan-time data for a single transform of `len` at `lanes` lanes.
///
/// # Panics
///
/// Panics unless [`supported`].
#[must_use]
pub fn plan<E: FftReal>(len: usize, lanes: usize, dir: Direction) -> SingleParts<E> {
    plan_impl::<E>(len, lanes, lanes, dir, false, &PlanGen::default())
}

/// [`plan`] in the low-memory twiddle mode ([`crate::twiddles::TwiddleStorage::Compact`]):
/// the planar prologue and interior read two-level tables. Other kinds plan as [`plan`] does.
///
/// # Panics
///
/// Panics unless [`supported`].
#[must_use]
pub fn plan_compact<E: FftReal>(len: usize, lanes: usize, dir: Direction) -> SingleParts<E> {
    plan_impl::<E>(len, lanes, lanes, dir, false, &PlanGen::of::<crate::CompactFft>())
}

/// [`plan`] for `Planner::plan_single`: also tries the straight-line [`crate::small`] paths
/// (which run through `SinglePlan`'s plan-time entry points, not [`execute`]), and the planar
/// path at `narrow` lanes (a narrower block type the executor can run, e.g. 4 f32 lanes on an
/// 8-lane backend) when neither the codelet nor the full-width planar path covers `len`. The
/// result's [`SingleParts::lanes`] says which width it is for.
///
/// # Panics
///
/// Panics unless [`supported`].
#[must_use]
pub fn plan_with_narrow<E: FftReal>(len: usize, lanes: usize, narrow: usize, dir: Direction) -> SingleParts<E> {
    plan_impl::<E>(len, lanes, narrow, dir, true, &PlanGen::default())
}

/// [`plan_with_narrow`] with a choice of twiddle storage.
///
/// # Panics
///
/// As [`plan_with_narrow`].
#[must_use]
pub fn plan_with_storage<E: FftReal>(
    len: usize,
    lanes: usize,
    narrow: usize,
    dir: Direction,
    storage: crate::twiddles::TwiddleStorage,
) -> SingleParts<E> {
    let g = match storage {
        crate::twiddles::TwiddleStorage::Flat => PlanGen::default(),
        crate::twiddles::TwiddleStorage::Compact => PlanGen::of::<crate::CompactFft>(),
    };
    plan_impl::<E>(len, lanes, narrow, dir, true, &g)
}

/// [`plan_with_narrow`] under `g`'s policy: its twiddles, storage, prime cap and unrolling.
pub(crate) fn plan_with_gen<E: FftReal>(len: usize, lanes: usize, narrow: usize, dir: Direction, g: &PlanGen<E>) -> SingleParts<E> {
    plan_impl::<E>(len, lanes, narrow, dir, true, g)
}

/// The planner behind [`plan`] and [`plan_with_narrow`]. `small_paths` allows the
/// [`crate::small`] kinds and the large-N [`SingleKind::TwoPass`]. `g.compact` builds the
/// planar path's [`CompactSingle`] tables. Without `g.unroll` no codelet or straight-line kind
/// is planned.
fn plan_impl<E: FftReal>(
    len: usize,
    lanes: usize,
    narrow: usize,
    dir: Direction,
    small_paths: bool,
    g: &PlanGen<E>,
) -> SingleParts<E> {
    // Order: small bodies, full-width codelet or planar, narrow planar, full-width two-pass,
    // narrow two-pass, then Rader / Bluestein / lane 0 at full width.
    use crate::algorithm::twopass::TwoPass;

    let compact = g.compact;
    let mp = g.max_prime;
    let codelet_ok = |len: usize, lanes: usize| g.unroll && codelet_supported(len, lanes);
    let planar_ok = |len: usize, lanes: usize| planar_supported_max(len, lanes, mp);
    // Inner plans of other kinds keep flat tables.
    let flat = g.flat();

    // A straight-line body, one complex per register, wins over every blocked path at the
    // lengths it covers.
    let small = small_paths && g.unroll && small_supported(len, lanes);
    let small_two = small_paths && g.unroll && small_two_pass_supported::<E>(len, lanes);

    if !small
        && !small_two
        && narrow < lanes
        && !codelet_ok(len, lanes)
        && !planar_ok(len, lanes)
        && (planar_ok(len, narrow)
            || (TwoPass::<E>::factors_max(len, lanes, mp).is_none() && TwoPass::<E>::factors_max(len, narrow, mp).is_some()))
    {
        return plan_impl::<E>(len, narrow, narrow, dir, small_paths, g);
    }

    assert!(
        supported(len, lanes),
        "the single-transform path does not support N={len} at {lanes} lanes"
    );

    let empty = |kind: SingleKind<E>, scratch_len: usize| plan_kind(len, lanes, kind, scratch_len);

    if small {
        let mut parts = empty(SingleKind::Planar, len);
        // `tw_i` holds the full-width table for running many signals at once (`run_many`).
        let wide = small_many_supported::<E>(len, lanes);
        parts.codelet = Some(CodeletData {
            n: len,
            tw_r: crate::small::build_table::<E>(len, dir, 2),
            tw_i: if wide {
                crate::small::build_table::<E>(len, dir, lanes)
            } else {
                Box::new([])
            },
            needs_scratch: false,
            small: true,
            tw_pair: match crate::small::pair_complexes(len, lanes) {
                1 => Box::new([]),
                c => crate::small::build_pair_table::<E>(len, dir, c),
            },
        });
        return parts;
    }

    if small_two && let Some(tp) = crate::small::TwoPassSmall::<E>::new(len, lanes, dir) {
        return empty(SingleKind::SmallTwoPass(Box::new(tp)), len);
    }

    if !codelet_ok(len, lanes) && !planar_ok(len, lanes) {
        let smooth = crate::algorithm::stockham::is_smooth_max(len, mp);

        if let Some(tp) = crate::algorithm::twopass::TwoPass::<E>::new_with(len, lanes, dir, g) {
            let scratch_len = lanes * tp.blocks();
            return empty(SingleKind::TwoPass(Box::new(tp)), scratch_len);
        }

        if !smooth
            && crate::algorithm::rader::applies_max(len, mp)
            && planar_ok(len - 1, lanes)
            && (len - 1) / lanes > lanes
        {
            let rp = crate::algorithm::rader::Rader::<E>::new_with(len, dir, g);
            let rs = SingleRader {
                len,
                conv: rp.conv,
                inner: plan_impl::<E>(rp.conv, lanes, lanes, Direction::Forward, false, &flat),
                gather: rp.gather.clone(),
                scatter: rp.scatter.clone(),
                filter_re: rp.filter.iter().map(|z| z.re).collect(),
                filter_im: rp.filter.iter().map(|z| z.im).collect(),
                batch: crate::plan::PlanCore::from_root(crate::plan::Node::Rader(Box::new(rp)), dir),
            };
            let scratch_len = 2 * rs.conv;
            return empty(SingleKind::Rader(Box::new(rs)), scratch_len);
        }

        let limit = if smooth { LANE0_MAX_SMOOTH } else { LANE0_MAX_PRIME };

        if len >= limit
            && let Some(bs) = plan_bluestein::<E>(len, lanes, dir, &flat)
        {
            let scratch_len = 2 * bs.m;
            return empty(SingleKind::Bluestein(Box::new(bs)), scratch_len);
        }

        let plan = crate::plan::PlanCore::from_root(crate::plan::node_with(len, dir, None, &flat), dir);
        let scratch_len = plan.scratch_blocks().div_ceil(lanes) * lanes;
        return empty(SingleKind::Lane0(plan), scratch_len);
    }

    // Large N: two full read+write passes instead of one per stage. Compact plans keep the
    // flat path (the two-pass coarse table is N / LANES entries). Not for Rader / Bluestein
    // inner plans, whose executors need the planar kind.
    if small_paths
        && !compact
        && two_pass_large::<E>(len)
        && let Some(tp) = TwoPass::<E>::new_with(len, lanes, dir, g)
    {
        let scratch_len = lanes * tp.blocks();
        return empty(SingleKind::TwoPass(Box::new(tp)), scratch_len);
    }

    let codelet = codelet_ok(len, lanes).then(|| {
        let (tw_r, tw_i) = if lanes == 4 {
            crate::interleaved_c2::build_twiddles_flat::<E>(len, dir)
        } else {
            crate::interleaved::build_codelet_twiddles_flat::<E>(len, dir)
        };

        CodeletData {
            n: len,
            tw_r,
            tw_i,
            needs_scratch: codelet_needs_scratch(len, lanes),
            small: false,
            tw_pair: Box::new([]),
        }
    });

    // The planar prologue only exists for N >= LANES^2. For the codelet-only sizes (N=16/32 at
    // 8 lanes) the planar fields stay empty. The executor never reads them, since `codelet` is set.
    if !planar_ok(len, lanes) {
        let mut parts = empty(SingleKind::Planar, len);
        parts.codelet = codelet;
        return parts;
    }

    let m = len / lanes;

    // Lane-major planar prologue table: group-major, then row, then lane. Re and im split
    // into parallel arrays so the execute-time load is two plain vector loads (no deinterleave).
    // A ragged last group starts at `m - LANES` (`prologue_group_start`).
    //
    // The compact mode covers the prologue + flat-interior path. `N = LANES^2` (the fused
    // square) keeps its flat tables. Compact plans never take the six-step: its cross twiddle
    // and prologue tables are ~2N flat entries, which is what the compact mode exists to avoid.
    let six_step = !compact && crate::algorithm::sixstep::applies(m);
    let use_compact = compact && m > lanes;
    let groups = if use_compact { 0 } else { m.div_ceil(lanes) };
    let cap = groups * (lanes - 1) * lanes;
    let mut prologue_re = Vec::with_capacity(cap);
    let mut prologue_im = Vec::with_capacity(cap);

    for grp in 0..groups {
        let p0 = prologue_group_start(grp, lanes, m);

        for j in 1..lanes {
            for l in 0..lanes {
                let p = p0 + l;

                let w = g.twiddle(p * j, len, dir);
                prologue_re.push(w.re);
                prologue_im.push(w.im);
            }
        }
    }

    // Large interior -> six-step (cache-blocked). The flat interior tables are then unused
    // and, at these sizes, large (an m-length twiddle box), so skip building them.
    let interior_sixstep = six_step.then(|| build_sixstep_parts::<E>(m, dir, g));

    let mut compact_tables = None;

    let (inner_schedule, inner_twiddles): (Box<[Radix]>, Box<[Complex<E>]>) = if interior_sixstep.is_some() {
        (Box::new([]), Box::new([]))
    } else {
        let sched = crate::algorithm::stockham::schedule_mixed_max(m, mp).expect("planar interiors are smooth");
        let tw = if use_compact {
            let (cs, flat) = CompactSingle::<E>::new(len, lanes, &sched, dir, g);
            compact_tables = Some(Box::new(cs));
            flat
        } else {
            crate::twiddles::build_stockham_with::<E>(m, &sched, dir, g)
        };
        (sched.into_boxed_slice(), tw)
    };

    SingleParts {
        compact: compact_tables,
        prologue_tw_re: prologue_re.into_boxed_slice(),
        prologue_tw_im: prologue_im.into_boxed_slice(),
        inner_schedule,
        inner_twiddles,
        codelet,
        interior_sixstep,
        ..plan_kind(len, lanes, SingleKind::Planar, len)
    }
}

/// A Bluestein single transform over the planar path, if the planar path takes some smooth
/// convolution length `M >= 2N - 1` with `M / LANES > LANES`.
fn plan_bluestein<E: FftReal>(len: usize, lanes: usize, dir: Direction, g: &PlanGen<E>) -> Option<SingleBluestein<E>> {
    let mut m = crate::algorithm::bluestein::conv_len(len);
    while !(planar_supported_max(m, lanes, g.max_prime) && m / lanes > lanes) {
        if m.div_ceil(8) > len + lanes * lanes {
            return None;
        }
        m = m.checked_mul(2)?;
    }

    let bp = crate::algorithm::bluestein::Bluestein::<E>::with_conv_len_with(len, m, dir, g);
    let inner = plan_impl::<E>(m, lanes, lanes, Direction::Forward, false, g);

    let padded = len.div_ceil(lanes) * lanes;
    let mut chirp_re = alloc::vec![E::ZERO; padded];
    let mut chirp_im = alloc::vec![E::ZERO; padded];
    for (j, c) in bp.chirp.iter().enumerate() {
        chirp_re[j] = c.re;
        chirp_im[j] = c.im;
    }

    let filter_re = bp.filter.iter().map(|z| z.re).collect();
    let filter_im = bp.filter.iter().map(|z| z.im).collect();

    Some(SingleBluestein {
        len,
        m,
        inner,
        chirp_re: chirp_re.into_boxed_slice(),
        chirp_im: chirp_im.into_boxed_slice(),
        filter_re,
        filter_im,
        batch: crate::plan::PlanCore::from_root(crate::plan::Node::Bluestein(Box::new(bp)), dir),
    })
}

/// The first column of prologue group `g`: `g * LANES`, except that the last group of a
/// ragged `m` is pulled back to end exactly at `m`. Requires `m >= LANES`.
#[inline(always)]
pub(crate) fn prologue_group_start(g: usize, lanes: usize, m: usize) -> usize {
    let p0 = g * lanes;
    if p0 + lanes > m { m - lanes } else { p0 }
}

/// Stamps the prologue for one radix, which is one lane count.
///
/// The radix has to be a literal (it sizes the register arrays and picks the DFT and the
/// transpose), so the lane count is resolved by a small ladder in [`execute`]. The dead
/// arms fold away at monomorphization, where `LANES` is a constant.
///
/// The per-row code is stamped from literal index lists (`$j` = `0..R`, `$t` = `1..R`)
/// rather than `while` loops over an array: LLVM leaves a loop over `[C; R]` rolled, with
/// the rows in a zero-initialized stack array.
macro_rules! prologue {
    ($name:ident, $with:ident, $r:literal, $dft:ident, [$($j:literal),*], [$($t:literal),*]) => {
        /// One radix-`R` Stockham stage at `s = 1`, reading the caller's AoS buffer and
        /// writing block layout. `tw_re`/`tw_im` are the planar lane-major twiddle tables
        /// ([`SingleParts::prologue_tw_re`]).
        #[inline(always)]
        pub(crate) fn $name<C: AosComplex>(
            src: &[Complex<RealElement<C>>],
            dst: &mut [C],
            tw_re: &[RealElement<C>],
            tw_im: &[RealElement<C>],
            pi8: [C::Real; 2],
            dir: Direction,
        ) {
            let rows = FlatRows { re: tw_re.as_ptr(), im: tw_im.as_ptr(), stride: ($r - 1) * C::LANES };
            $with::<C, _>(src, dst, rows, pi8, dir)
        }

        /// The prologue with its row twiddles from any [`PrologueRows`] source.
        #[inline(always)]
        fn $with<C: AosComplex, T: PrologueRows<C>>(
            src: &[Complex<RealElement<C>>],
            dst: &mut [C],
            rows: T,
            pi8: [C::Real; 2],
            dir: Direction,
        ) {
            let lanes = C::LANES;
            let len = src.len();
            let m = len / $r;

            let (sign, neg_sign) = rotation_signs::<C>(dir);

            // When `m` is not a whole number of vectors, the last group starts at `m - LANES`
            // and overlaps the one before it: the overlapped columns are recomputed from the
            // same inputs and stored again unchanged.
            let groups = m.div_ceil(lanes);

            let mut g = 0;
            while g < groups {
                let p0 = prologue_group_start(g, lanes, m);

                // Load the `R` rows. Each is `LANES` consecutive complex values from AoS,
                // deinterleaved into a register by the engine: lane `l` is column `p0 + l`.
                // SAFETY: j < R and p0 + LANES <= m, so j*m + p0 + LANES <= R*m = len.
                let a = [$(unsafe { C::load(src.as_ptr().add($j * m + p0)) }),*];

                // The DFT runs BETWEEN registers: vertical arithmetic, no shuffles.
                let mut b = $dft::<C>(a, sign, neg_sign, pi8);

                // Twiddle rows 1..R: each lane wants its own column's twiddle (`PrologueRows`).
                // SAFETY: the plan built the source for this length and lane count.
                $(
                    b[$t] *= unsafe { rows.row(g, p0, $t) };
                )*

                // `b[j]` has lane = column, and the destination wants lane = bin. With R = LANES
                // that relabelling is exactly the square transpose:
                //
                //   dst bin R*p + j   =   block (p0 + b), lane l   where  b = lane_of(p), j = l
                //
                // `deinterleave_radix_by::<R, 1>` is that transpose (out[j].lane(l) == in[l].lane(j)),
                // and on f32x8/AVX2 it has a native 8x8 path (8 cross-lane permutes,
                // vs the hand-rolled interleave-network's ~24), so it beats `$transpose` here.
                let out = C::deinterleave_radix_by::<$r, 1>(b);

                // SAFETY: p0 + LANES <= m = dst.len() (`prologue_group_start`), so p0 + j < m.
                // Unchecked: a bounds check here is a scheduling barrier.
                $(unsafe { *dst.get_unchecked_mut(p0 + $j) = out[$j] };)*

                g += 1;
            }
        }
    };
}

/// Where a prologue's row twiddles come from: the vector for row `t` of group `g`, whose
/// lane `l` is `w_N^((p0 + l) * t)`.
pub(crate) trait PrologueRows<C: AosComplex>: Copy {
    /// # Safety
    ///
    /// `g`, `p0` and `t` are a group, its first column and a row of the plan the source was
    /// built for.
    unsafe fn row(self, g: usize, p0: usize, t: usize) -> C;
}

/// The flat lane-major planar tables ([`SingleParts::prologue_tw_re`]). `stride` is
/// `(R - 1) * LANES`, one group's entries.
#[derive(Clone, Copy)]
pub(crate) struct FlatRows<E> {
    re: *const E,
    im: *const E,
    stride: usize,
}

impl<C: AosComplex> PrologueRows<C> for FlatRows<RealElement<C>> {
    #[inline(always)]
    unsafe fn row(self, g: usize, _p0: usize, t: usize) -> C {
        // Unaligned loads: the tables are plain `Box<[E]>` allocations, which only guarantee
        // element alignment. An aligned vector load faults whenever the allocator returns a
        // non-32B-aligned box (it did, nondeterministically).
        let i = g * self.stride + (t - 1) * C::LANES;
        // SAFETY: per the trait contract, `i + LANES` is within the tables.
        unsafe {
            C::from_parts(
                <C::Real as GenericVector>::load_unaligned(self.re.add(i)),
                <C::Real as GenericVector>::load_unaligned(self.im.add(i)),
            )
        }
    }
}

/// The compact source ([`CompactSingle`]): `w_N^(p0 * t)`, splatted from the two-level
/// tables, times the per-row vector `w_N^(l * t)` (both via their stored deltas).
#[derive(Clone, Copy)]
pub(crate) struct CompactRows<E> {
    re: *const E,
    im: *const E,
    coarse: *const Complex<E>,
    coarse_lo: *const Complex<E>,
    fine: *const Complex<E>,
    bits: u32,
    mask: usize,
}

impl<C: AosComplex> PrologueRows<C> for CompactRows<RealElement<C>> {
    #[inline(always)]
    unsafe fn row(self, _g: usize, p0: usize, t: usize) -> C {
        let j = p0 * t;
        let i = (t - 1) * C::LANES;
        // SAFETY: `j < N`, which the tables cover (checked in `planar_body`), and row `t`'s
        // `LANES` entries are in the row table.
        unsafe {
            let c = *self.coarse.add(j >> self.bits);
            let f = *self.fine.add(j & self.mask);
            let h = splat_twiddle::<C>(c);
            let l = delta_corr(h, splat_twiddle::<C>(*self.coarse_lo.add(j >> self.bits)), splat_twiddle::<C>(f));
            let dv = C::from_parts(
                <C::Real as GenericVector>::load_unaligned(self.re.add(i)),
                <C::Real as GenericVector>::load_unaligned(self.im.add(i)),
            );
            // `(h + l) * (1 + dv)`: the large `h` added last.
            h + delta_corr(h, l + l * dv, dv)
        }
    }
}

/// The low-memory single-path tables ([`crate::twiddles::TwiddleStorage::Compact`]).
#[derive(Debug)]
pub struct CompactSingle<E> {
    /// `re(w_N^(l * t) - 1)` for row `t in 1..LANES`, lane `l`: `(LANES - 1) * LANES` entries,
    /// stored as deltas like [`crate::twiddles::TwoLevel::fine`].
    pub rows_re: Box<[E]>,
    /// The imaginary parts, paired with [`Self::rows_re`].
    pub rows_im: Box<[E]>,
    /// Two-level tables over `N`, for the prologue's `w_N^(p0 * t)`.
    pub outer: crate::twiddles::TwoLevel<E>,
    /// Two-level tables for the interior chain (length `N / LANES`), if any of its stages take
    /// them. [`SingleParts::inner_twiddles`] then holds only the rest.
    pub inner: Option<crate::twiddles::TwoLevel<E>>,
}

impl<E: FftReal> CompactSingle<E> {
    /// Build the tables for a planar plan of `len` at `lanes`, with interior `schedule`.
    fn new(len: usize, lanes: usize, schedule: &[Radix], dir: Direction, g: &PlanGen<E>) -> (Self, Box<[Complex<E>]>) {
        let m = len / lanes;
        let mut rows_re = Vec::with_capacity((lanes - 1) * lanes);
        let mut rows_im = Vec::with_capacity((lanes - 1) * lanes);

        for t in 1..lanes {
            for l in 0..lanes {
                let w = g.twiddle_delta(l * t, len, dir);
                rows_re.push(w.re);
                rows_im.push(w.im);
            }
        }

        let outer = crate::twiddles::TwoLevel::new_with(len, dir, 0, g);

        let (inner_flat, inner) =
            crate::twiddles::build_two_level_with::<E>(m, schedule, dir, crate::twiddles::TwoLevelPolicy::All, g);

        (
            Self {
                rows_re: rows_re.into_boxed_slice(),
                rows_im: rows_im.into_boxed_slice(),
                outer,
                inner,
            },
            inner_flat,
        )
    }

    /// Complex values held, every table.
    #[must_use]
    pub fn entries(&self) -> usize {
        self.rows_re.len() + self.outer.entries() + self.inner.as_ref().map_or(0, crate::twiddles::TwoLevel::entries)
    }
}

prologue!(prologue2, prologue2_with, 2, dft2_k, [0, 1], [1]);
prologue!(prologue4, prologue4_with, 4, dft4_k, [0, 1, 2, 3], [1, 2, 3]);
prologue!(
    prologue8,
    prologue8_with,
    8,
    dft8_k,
    [0, 1, 2, 3, 4, 5, 6, 7],
    [1, 2, 3, 4, 5, 6, 7]
);
prologue!(
    prologue16,
    prologue16_with,
    16,
    dft16_k,
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
);

/// Stamps the fully-fused six-step codelet for `N = LANES^2`.
///
/// This is the small-N clawback. At `N = R^2` (`R = LANES`) the whole transform is a
/// six-step `R x R`: column DFT-R, twiddle, transpose, row DFT-R. Every intermediate is
/// one of `R` registers, so **nothing touches scratch memory** - the non-fused path writes
/// the prologue output to scratch and reads it back for the interior, a full round-trip
/// this avoids. The row/column DFTs are the straight-line [`dft8`]-family codelets, whose
/// internal `W_R` twiddles are compile-time. The only table load is the `R x R` cross
/// twiddle. Two DFT-R rounds, one transpose, `R` loads, `R` stores, and no loop.
macro_rules! fused_square {
    ($name:ident, $r:literal, $dft:ident, [$($j:literal),*], [$($t:literal),*]) => {
        /// See [`fused_square`](self). The length-`R^2` signal at `src` is transformed into
        /// `dst`. All `R` loads happen before any store, so they may be equal.
        /// `tw_re`/`tw_im` are the planar prologue tables ([`SingleParts::prologue_tw_re`]).
        ///
        /// # Safety
        ///
        /// `src` and `dst` each hold `R^2` values and are equal or disjoint.
        #[inline(always)]
        pub(crate) unsafe fn $name<C: AosComplex>(
            src: *const Complex<RealElement<C>>,
            dst: *mut Complex<RealElement<C>>,
            tw_re: &[RealElement<C>],
            tw_im: &[RealElement<C>],
            pi8: [C::Real; 2],
            dir: Direction,
        ) {
            let r = $r; // == LANES

            let (sign, neg_sign) = rotation_signs::<C>(dir);

            // Column DFTs: row j is R consecutive complex values at src[j*R..].
            // SAFETY: j < R, so j*R + R <= R*R values.
            let a = [$(unsafe { C::load(src.add($j * r)) }),*];

            let mut b = $dft::<C>(a, sign, neg_sign, pi8);

            // Cross twiddles (group 0, so the table offset for row t is (t-1)*R). Planar
            // tables: two plain loads, no deinterleave.
            // SAFETY: the tables have (R-1)*R entries, built by `plan` for this layout.
            $(
                b[$t] *= unsafe {
                    C::from_parts(
                        <C::Real as GenericVector>::load_unaligned(tw_re.as_ptr().add(($t - 1) * r)),
                        <C::Real as GenericVector>::load_unaligned(tw_im.as_ptr().add(($t - 1) * r)),
                    )
                };
            )*

            // Transpose (lane = column -> lane = bin), then the row DFTs across blocks.
            // `deinterleave_radix_by::<R, 1>` is the square transpose, with native backend
            // paths (f32x8 `transpose_8x8`, f64x4 `transpose_4x4_f64`) the hand-rolled
            // interleave network lacked.
            let out = C::deinterleave_radix_by::<$r, 1>(b);
            let res = $dft::<C>(out, sign, neg_sign, pi8);

            // Epilogue: bin R*j + lane == block j, lane, so each block stores contiguously.
            // SAFETY: j < R, so R*j + R <= R*R values.
            $(unsafe { res[$j].store(dst.add(r * $j)) };)*
        }
    };
}

fused_square!(fused_square2, 2, dft2_k, [0, 1], [1]);
fused_square!(fused_square4, 4, dft4_k, [0, 1, 2, 3], [1, 2, 3]);
fused_square!(
    fused_square8,
    8,
    dft8_k,
    [0, 1, 2, 3, 4, 5, 6, 7],
    [1, 2, 3, 4, 5, 6, 7]
);
fused_square!(
    fused_square16,
    16,
    dft16_k,
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
);

/// Monomorphic asm probe: the fused N=64 f32 codelet on the AVX2 backend, isolated so
/// `cargo asm` shows only its instructions (spills, shuffles, FMAs) rather than the whole
/// dispatched `run_single`. Not part of the public API. It exists to make the asm gate legible.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[inline(never)]
pub fn __asm_probe_fused64(aos: &mut [Complex<f32>], tw_re: &[f32], tw_im: &[f32]) {
    #[target_feature(enable = "avx2,fma")]
    fn inner(aos: &mut [Complex<f32>], tw_re: &[f32], tw_im: &[f32]) {
        type C = thermite_complex::Complex<
            thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>,
        >;
        let unused = <<C as ComplexVector>::Real as GenericVector>::EMPTY;
        assert_eq!(aos.len(), 64);
        let p = aos.as_mut_ptr();
        // SAFETY: in place over 64 values.
        unsafe { fused_square8::<C>(p, p, tw_re, tw_im, [unused; 2], Direction::Forward) };
    }

    // SAFETY: the probe is only meaningful on a machine with AVX2+FMA, and callers are tests.
    unsafe { inner(aos, tw_re, tw_im) }
}

/// Isolated asm probe for the 8x8 complex transpose alone, to weigh it against the loads
/// and stores in [`__asm_probe_fused64`].
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[inline(never)]
pub fn __asm_probe_transpose8(aos: &mut [Complex<f32>]) {
    #[target_feature(enable = "avx2,fma")]
    fn inner(aos: &mut [Complex<f32>]) {
        use thermite::prelude::GenericVector;
        type C = thermite_complex::Complex<
            thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>,
        >;

        let mut a = [<C as GenericVector>::EMPTY; 8];
        let mut j = 0;
        while j < 8 {
            a[j] = unsafe { C::load(aos.as_ptr().add(j * 8)) };
            j += 1;
        }

        let t = crate::vector_utils::transpose8(a);

        let mut j = 0;
        while j < 8 {
            unsafe { t[j].store(aos.as_mut_ptr().add(j * 8)) };
            j += 1;
        }
    }

    // SAFETY: AVX2+FMA only, and callers are tests/asm probes.
    unsafe { inner(aos) }
}

/// Phase-isolation probes for the mid-N planar single path (prologue / epilogue), so a bench
/// can time each phase separately and localize the gap to RustFFT. The interior is public
/// [`stockham`] already. Concrete f32x8/AVX2, mirroring the `__asm_probe_*` pattern.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[inline(never)]
pub fn __probe_prologue8_f32(
    aos: &[Complex<f32>],
    work: &mut [Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
    tw_re: &[f32],
    tw_im: &[f32],
    dir: Direction,
) {
    #[target_feature(enable = "avx2,fma")]
    fn inner(
        aos: &[Complex<f32>],
        work: &mut [Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
        tw_re: &[f32],
        tw_im: &[f32],
        dir: Direction,
    ) {
        type C = Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>;
        let unused = <<C as ComplexVector>::Real as GenericVector>::EMPTY;
        prologue8::<C>(aos, work, tw_re, tw_im, [unused; 2], dir);
    }
    // SAFETY: AVX2+FMA host, probe only.
    unsafe { inner(aos, work, tw_re, tw_im, dir) }
}

/// See [`__probe_prologue8_f32`]. The interior length-`m` Stockham chain, run **under a
/// `target_feature` context** - calling [`stockham`] directly from a bench monomorphizes it at
/// baseline (scalar) and mismeasures it by ~40x.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[inline(never)]
pub fn __probe_interior8_f32(
    work: &mut [Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
    scratch: &mut [Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
    schedule: &[Radix],
    twiddles: &[Complex<f32>],
    dir: Direction,
) {
    #[target_feature(enable = "avx2,fma")]
    fn inner(
        work: &mut [Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
        scratch: &mut [Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
        schedule: &[Radix],
        twiddles: &[Complex<f32>],
        dir: Direction,
    ) {
        type C = Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>;
        stockham::<C>(work, scratch, schedule, twiddles, dir)
    }
    // SAFETY: AVX2+FMA host, probe only.
    unsafe { inner(work, scratch, schedule, twiddles, dir) }
}

/// See [`__probe_prologue8_f32`]. The epilogue: contiguous `store_interleaved` of each result
/// block back to the AoS buffer.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[inline(never)]
pub fn __probe_epilogue8_f32(
    result: &[Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
    aos: &mut [Complex<f32>],
) {
    #[target_feature(enable = "avx2,fma")]
    fn inner(
        result: &[Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
        aos: &mut [Complex<f32>],
    ) {
        use thermite::prelude::GenericVector;
        let m = result.len();
        let mut p = 0;
        while p < m {
            // SAFETY: p < m and aos.len() == 8*m, so 8*p + 8 <= aos.len().
            unsafe { result[p].store(aos.as_mut_ptr().add(8 * p)) };
            p += 1;
        }
    }
    // SAFETY: AVX2+FMA host, probe only.
    unsafe { inner(result, aos) }
}

// The codelets under the uniform `(a, sign, neg_sign, pi8)` signature the macros call.
// Only `dft16` reads `pi8`, and a 2-point DFT has no rotation to sign.

#[inline(always)]
fn dft2_k<C: ComplexVector>(a: [C; 2], _sign: C::Real, _neg_sign: C::Real, _pi8: [C::Real; 2]) -> [C; 2] {
    dft2(a)
}

#[inline(always)]
fn dft4_k<C: ComplexVector>(a: [C; 4], sign: C::Real, neg_sign: C::Real, _pi8: [C::Real; 2]) -> [C; 4] {
    dft4(a, sign, neg_sign)
}

#[inline(always)]
fn dft8_k<C: ComplexVector>(a: [C; 8], sign: C::Real, neg_sign: C::Real, _pi8: [C::Real; 2]) -> [C; 8] {
    dft8(a, sign, neg_sign)
}

#[inline(always)]
fn dft16_k<C: ComplexVector>(a: [C; 16], sign: C::Real, neg_sign: C::Real, pi8: [C::Real; 2]) -> [C; 16] {
    dft16(a, sign, neg_sign, pi8[0], pi8[1])
}

/// The plan's `[cos(pi/8), sin(pi/8)]`, broadcast.
#[inline(always)]
pub(crate) fn splat_pi8<C: ComplexVector>(pi8: &[RealElement<C>; 2]) -> [C::Real; 2] {
    [
        <C::Real as GenericVector>::splat(pi8[0]),
        <C::Real as GenericVector>::splat(pi8[1]),
    ]
}

/// A [`StageSink`] that stores each result block straight back to the caller's AoS buffer.
///
/// After a natural-order Stockham, block `p` lane `j` is output bin `LANES*p + j`, so lane
/// order _is_ bin order and block `p` lands, interleaved, at `aos[LANES*p ..]`. Fusing this
/// into the interior's last stage is what removes the separate epilogue pass.
pub struct AosSink<'a, C: AosComplex> {
    ptr: *mut Complex<RealElement<C>>,
    _aos: core::marker::PhantomData<&'a mut [Complex<RealElement<C>>]>,
}

impl<'a, C: AosComplex> AosSink<'a, C> {
    /// A sink over `aos`, which must hold `LANES` complex values per block written.
    #[inline(always)]
    pub fn new(aos: &'a mut [Complex<RealElement<C>>]) -> Self {
        Self {
            ptr: aos.as_mut_ptr(),
            _aos: core::marker::PhantomData,
        }
    }

    /// A sink over raw AoS memory.
    ///
    /// # Safety
    ///
    /// `ptr` is valid for writes of `LANES` complex values per block written, for `'a`.
    #[inline(always)]
    pub unsafe fn from_raw(ptr: *mut Complex<RealElement<C>>) -> Self {
        Self {
            ptr,
            _aos: core::marker::PhantomData,
        }
    }
}

impl<C: AosComplex> StageSink<C> for AosSink<'_, C> {
    #[inline(always)]
    unsafe fn put(&mut self, idx: usize, value: C) {
        // SAFETY: the caller keeps `idx` below the block count, and the sink was built over
        // `LANES` complex values per block.
        unsafe { value.store(self.ptr.add(C::LANES * idx)) }
    }
}

pub(crate) use execute_outlined::execute_outlined;

mod execute_outlined {
    use super::*;

    /// [`execute`] out of line, in a module (and so a codegen unit) of its own: one copy per
    /// block type, so a dispatched entry's native and narrow arms compile as two functions.
    /// `count` signals from `src` to `dst` (equal for in place, see [`execute_raw`]). Callers
    /// guarantee `src` and `dst` each hold `count * parts.len` values and are equal or
    /// disjoint, and with `destroy` that `src` is writable (crate-private, like the other
    /// raw-pointer entries).
    #[thermite::dispatch(C, outline)]
    pub(crate) fn execute_outlined<C: AosComplex, const U: bool, const T: bool>(
        parts: &SingleParts<RealElement<C>>,
        src: *const Complex<RealElement<C>>,
        dst: *mut Complex<RealElement<C>>,
        count: usize,
        work: &mut [C],
        scratch: &mut [C],
        dir: Direction,
        destroy: bool,
    ) where
        RealElement<C>: FftReal,
    {
        let mut t = 0;
        while t < count {
            let o = t * parts.len;
            // SAFETY: per the callers' contract, signal `t` is inside both buffers.
            unsafe { execute_raw_ut::<C, U, T>(parts, src.add(o), dst.add(o), &mut *work, &mut *scratch, dir, destroy) };
            t += 1;
        }
    }
}

/// Run one transform of the length-`N` AoS signal in `aos`, in place, by whichever
/// [`SingleKind`] the plan chose.
///
/// `work` and `scratch` each hold [`SingleParts::scratch_len`] complex values (as blocks).
///
/// `#[inline(always)]`: called from a `#[dispatch]` function.
///
/// # Panics
///
/// Panics if the lane count or lengths do not match the plan, or the plan cannot run here.
/// [`try_execute`] returns that as an error instead.
#[inline(always)]
pub fn execute<C: AosComplex>(
    parts: &SingleParts<RealElement<C>>,
    aos: &mut [Complex<RealElement<C>>],
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
) where
    RealElement<C>: FftReal,
{
    assert_eq!(aos.len(), parts.len, "input must be exactly the planned length");
    let p = aos.as_mut_ptr();

    // SAFETY: `aos` holds the planned length, and in place, so `src == dst`.
    unsafe { execute_raw::<C>(parts, p.cast_const(), p, work, scratch, dir, false) }
}

/// [`execute`] through the policy `P`'s executor (its unrolling and twiddle storage), for
/// parts planned under `P` (e.g. [`plan_compact`] with [`crate::CompactFft`]).
///
/// # Panics
///
/// As [`execute`]; [`try_execute_p`] returns it as an error instead.
#[inline(always)]
pub fn execute_p<C: AosComplex, P: crate::FftPolicy>(
    parts: &SingleParts<RealElement<C>>,
    aos: &mut [Complex<RealElement<C>>],
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
) where
    RealElement<C>: FftReal,
{
    use crate::policy::{compact, unrolled};

    assert_eq!(aos.len(), parts.len, "input must be exactly the planned length");
    let p = aos.as_mut_ptr();

    // SAFETY (every arm): `aos` holds the planned length, and in place, so `src == dst`.
    unsafe {
        thermite::const_match! { (unrolled::<P>(), compact::<P>());
            (true, true) => execute_raw_ut::<C, true, true>(parts, p.cast_const(), p, work, scratch, dir, false),
            (true, false) => execute_raw_ut::<C, true, false>(parts, p.cast_const(), p, work, scratch, dir, false),
            (false, true) => execute_raw_ut::<C, false, true>(parts, p.cast_const(), p, work, scratch, dir, false),
            _ => execute_raw_ut::<C, false, false>(parts, p.cast_const(), p, work, scratch, dir, false),
        }
    }
}

/// The calls [`execute`] accepts (`work` and `scratch` in blocks), as an error.
#[inline(always)]
fn check_execute<C: AosComplex>(
    parts: &SingleParts<RealElement<C>>,
    len: usize,
    work: usize,
    scratch: usize,
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    use crate::ExecuteError;

    if len != parts.len {
        return Err(ExecuteError::Input { expected: parts.len, found: len });
    }
    if parts.lanes != C::LANES {
        return Err(ExecuteError::Lanes { plan: parts.lanes, found: C::LANES });
    }

    let needed = parts.scratch_len / C::LANES;
    if work < needed {
        return Err(ExecuteError::Buffer { name: "work", needed, found: work });
    }
    if scratch < needed {
        return Err(ExecuteError::Scratch { needed, found: scratch });
    }

    // A small two-pass plan runs through `SinglePlan`, a codelet-only plan has no planar
    // tables for the executor to read, and the lane-0 path exists for `f32` and `f64` only.
    use core::any::TypeId;

    let codelet_only = matches!(parts.kind, SingleKind::Planar)
        && parts.codelet.is_some()
        && parts.prologue_tw_re.is_empty()
        && parts.compact.is_none();
    let lane0_element = TypeId::of::<RealElement<C>>() == TypeId::of::<f32>() || TypeId::of::<RealElement<C>>() == TypeId::of::<f64>();
    if codelet_only || matches!(parts.kind, SingleKind::SmallTwoPass(_)) || (matches!(parts.kind, SingleKind::Lane0(_)) && !lane0_element) {
        return Err(ExecuteError::Unsupported);
    }
    Ok(())
}

/// [`execute`], reporting a wrong plan or buffer instead of panicking.
///
/// # Errors
///
/// If `aos` is not the planned length, the plan was built for another lane count than `C`'s,
/// `work` or `scratch` holds fewer than `parts.scratch_len / C::LANES` blocks, or the plan
/// cannot run through this entry (a small two-pass plan, one only an interleaved codelet
/// covers, or a lane-0 plan of an element other than `f32` or `f64`). Nothing is written in
/// that case.
#[inline(always)]
pub fn try_execute<C: AosComplex>(
    parts: &SingleParts<RealElement<C>>,
    aos: &mut [Complex<RealElement<C>>],
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    check_execute::<C>(parts, aos.len(), work.len(), scratch.len())?;

    execute::<C>(parts, aos, work, scratch, dir);
    Ok(())
}

/// [`execute_p`], reporting a wrong plan or buffer instead of panicking.
///
/// # Errors
///
/// As [`try_execute`].
#[inline(always)]
pub fn try_execute_p<C: AosComplex, P: crate::FftPolicy>(
    parts: &SingleParts<RealElement<C>>,
    aos: &mut [Complex<RealElement<C>>],
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    check_execute::<C>(parts, aos.len(), work.len(), scratch.len())?;

    execute_p::<C, P>(parts, aos, work, scratch, dir);
    Ok(())
}

/// [`execute`] from `src` to `dst`. Every kind reads `src` and writes `dst` directly except
/// [`SingleKind::Lane0`], which copies `src` to `dst` first and runs in place. With
/// `destroy`, a two-pass plan that [`TwoPass::destroys`](crate::algorithm::twopass::TwoPass)
/// keeps its intermediate in `src`, and `work`/`scratch` need only its
/// [`destroy_blocks`](crate::algorithm::twopass::TwoPass::destroy_blocks). Other kinds ignore it.
///
/// # Safety
///
/// `src` and `dst` each hold `parts.len` values and are equal or disjoint. With `destroy`,
/// `src` is writable.
///
/// # Panics
///
/// Panics if the lane count or scratch lengths do not match the plan.
#[inline(always)]
pub unsafe fn execute_raw<C: AosComplex>(
    parts: &SingleParts<RealElement<C>>,
    src: *const Complex<RealElement<C>>,
    aos_ptr: *mut Complex<RealElement<C>>,
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
    destroy: bool,
) where
    RealElement<C>: FftReal,
{
    // SAFETY: forwarded.
    unsafe { execute_raw_ut::<C, true, false>(parts, src, aos_ptr, work, scratch, dir, destroy) }
}

/// [`execute_raw`] with the codegen choices as parameters (see
/// [`crate::plan::execute_core`]).
///
/// # Safety
///
/// As [`execute_raw`].
#[inline(always)]
pub(crate) unsafe fn execute_raw_ut<C: AosComplex, const U: bool, const T: bool>(
    parts: &SingleParts<RealElement<C>>,
    src: *const Complex<RealElement<C>>,
    aos_ptr: *mut Complex<RealElement<C>>,
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
    destroy: bool,
) where
    RealElement<C>: FftReal,
{
    assert_eq!(
        parts.lanes,
        C::LANES,
        "this plan was built for {} lanes but is running on {}",
        parts.lanes,
        C::LANES
    );

    let lanes = C::LANES;
    let n = parts.len;
    let destroy = destroy
        && !core::ptr::eq(src, aos_ptr)
        && matches!(&parts.kind, SingleKind::TwoPass(tp) if tp.destroys());
    let blocks = if destroy { work.len().min(scratch.len()) } else { parts.scratch_len / lanes };
    let (work, scratch) = (&mut work[..blocks], &mut scratch[..blocks]);

    // The in-place-only kinds: copy, then run on `dst`.
    let in_place_only = matches!(&parts.kind, SingleKind::Lane0(_) | SingleKind::SmallTwoPass(_));
    if in_place_only && !core::ptr::eq(src, aos_ptr) {
        // SAFETY: both hold `n` values and are disjoint.
        unsafe { core::ptr::copy_nonoverlapping(src, aos_ptr, n) };
    }

    match &parts.kind {
        // SAFETY: `dst` holds `n` values and no other reference to it is live.
        SingleKind::Lane0(plan) => return execute_lane0::<C, U, T>(plan, unsafe { &mut *core::ptr::slice_from_raw_parts_mut(aos_ptr, n) }, scratch),
        // SAFETY: per this function's contract.
        SingleKind::TwoPass(tp) => {
            return unsafe { crate::algorithm::twopass::execute::<C, U>(tp, src, aos_ptr, work, scratch, dir, destroy) };
        }
        SingleKind::SmallTwoPass(_) => panic!("a small two-pass plan runs through SinglePlan, not single::execute"),
        SingleKind::Planar if n == lanes * lanes => {
            // SAFETY: per this function's contract.
            return unsafe { fused_square::<C>(parts, src, aos_ptr, dir) };
        }
        _ => {}
    }

    // SAFETY: `src` holds `n` values, and nothing writes it before the last read below (`dst` is
    // written only by the sinks, after the prologue has read all of `src`).
    let aos = unsafe { &*core::ptr::slice_from_raw_parts(src, n) };

    // The planar path runs once (Planar) or twice (Bluestein's convolution pair) over `buf`,
    // in one loop so the prologue and interior are stamped once for every kind. Only the
    // sinks differ. The opaque trip count keeps LLVM from unrolling the two passes apart.
    let (pp, buf, iwork, iscratch, idir, passes) = match &parts.kind {
        SingleKind::Bluestein(bs) => {
            let mb = bs.m / lanes;
            assert!(
                work.len() >= 2 * mb && scratch.len() >= mb,
                "Bluestein single scratch is short"
            );

            let (abuf, iwork) = work.split_at_mut(mb);
            let ab = bluestein_chirp_in::<C>(bs, aos, abuf);

            (
                &bs.inner,
                ab,
                &mut iwork[..mb],
                &mut scratch[..mb],
                Direction::Forward,
                core::hint::black_box(2usize),
            )
        }
        SingleKind::Rader(rs) => {
            let lb = rs.conv / lanes;
            assert!(
                work.len() >= 2 * lb && scratch.len() >= lb,
                "Rader single scratch is short"
            );

            let (abuf, iwork) = work.split_at_mut(lb);
            let ab = rader_gather_in::<C>(rs, aos, abuf);

            (
                &rs.inner,
                ab,
                &mut iwork[..lb],
                &mut scratch[..lb],
                Direction::Forward,
                core::hint::black_box(2usize),
            )
        }
        // The prologue only reads `buf`.
        _ => (parts, src.cast_mut(), work, scratch, dir, 1),
    };

    // Rader's `x_0` and `X_0 = sum x`, taken before the output pass overwrites `dst`.
    let rader_ends = match &parts.kind {
        SingleKind::Rader(_) => (aos[0], rader_sum::<C>(aos)),
        _ => {
            let zero = <RealElement<C> as thermite::element::Element>::ZERO;
            (Complex { re: zero, im: zero }, Complex { re: zero, im: zero })
        }
    };

    let mut pass = 0;
    while pass < passes {
        // SAFETY: `buf` holds `pp.len` values, and the prologue reads all of them before any
        // sink store (`planar_body`).
        let src = unsafe { core::slice::from_raw_parts(buf.cast_const(), pp.len) };
        let last = planar_body::<C, U, T>(pp, src, &mut *iwork, &mut *iscratch, idir);

        // SAFETY: the sinks write `buf` (filter pass) or `aos`, neither of which the planar
        // interior reads after its prologue.
        unsafe {
            match (&parts.kind, pass) {
                (SingleKind::Bluestein(bs), 0) => last.into_sink(&mut FilterConjAos::<C> {
                    out: buf,
                    re: bs.filter_re.as_ptr(),
                    im: bs.filter_im.as_ptr(),
                }),
                (SingleKind::Bluestein(bs), _) => last.into_sink(&mut ChirpOutAos::<C> {
                    out: aos_ptr,
                    re: bs.chirp_re.as_ptr(),
                    im: bs.chirp_im.as_ptr(),
                    len: bs.len,
                }),
                (SingleKind::Rader(rs), 0) => last.into_sink(&mut FilterConjAos::<C> {
                    out: buf,
                    re: rs.filter_re.as_ptr(),
                    im: rs.filter_im.as_ptr(),
                }),
                (SingleKind::Rader(rs), _) => last.into_sink(&mut RaderOutAos::<C> {
                    out: aos_ptr,
                    scatter: rs.scatter.as_ptr(),
                    x0: rader_ends.0,
                }),
                _ => last.into_sink(&mut AosSink::<C>::from_raw(aos_ptr)),
            }
        }

        pass += 1;
    }

    if let SingleKind::Rader(_) = &parts.kind {
        // SAFETY: `aos` holds `N >= 1` values.
        unsafe { aos_ptr.write(rader_ends.1) };
    }
}

/// [`SingleKind::Rader`] step 1: `a_m = x_{g^m}`, as `L` AoS values in `abuf` (`L / LANES`
/// blocks of plain storage). Returns the AoS view's pointer.
#[inline(always)]
fn rader_gather_in<C: AosComplex>(
    rs: &SingleRader<RealElement<C>>,
    aos: &[Complex<RealElement<C>>],
    abuf: &mut [C],
) -> *mut Complex<RealElement<C>>
where
    RealElement<C>: FftReal,
{
    assert!(abuf.len() * C::LANES == rs.conv && aos.len() == rs.len && rs.gather.len() == rs.conv);

    let ab = abuf.as_mut_ptr().cast::<Complex<RealElement<C>>>();

    let mut m = 0;
    while m < rs.conv {
        // SAFETY: m < L, the AoS view's length, and gather entries are below N = aos.len().
        unsafe {
            ab.add(m)
                .write(*aos.get_unchecked(*rs.gather.get_unchecked(m) as usize))
        };
        m += 1;
    }

    ab
}

/// `sum x` over an AoS signal, vectorized with a scalar tail.
#[inline(always)]
fn rader_sum<C: AosComplex>(aos: &[Complex<RealElement<C>>]) -> Complex<RealElement<C>>
where
    RealElement<C>: FftReal,
{
    let lanes = C::LANES;
    let zero = <RealElement<C> as thermite::element::Element>::ZERO;
    let mut acc = C::splat(Complex { re: zero, im: zero });

    let mut j = 0;
    while j + lanes <= aos.len() {
        // SAFETY: j + LANES <= aos.len().
        acc += unsafe { C::load(aos.as_ptr().add(j)) };
        j += lanes;
    }

    // Lanes summed through one AoS store.
    let mut tmp = core::mem::MaybeUninit::<[Complex<RealElement<C>>; 16]>::uninit();
    let t = tmp.as_mut_ptr().cast::<Complex<RealElement<C>>>();
    const { assert!(C::LANES <= 16) };

    let mut out = Complex { re: zero, im: zero };
    // SAFETY: `tmp` holds 16 >= LANES values, all written by the store before they are read.
    unsafe {
        acc.store(t);
        let mut l = 0;
        while l < lanes {
            let v = *t.add(l);
            out = Complex {
                re: out.re + v.re,
                im: out.im + v.im,
            };
            l += 1;
        }
    }

    while j < aos.len() {
        out = Complex {
            re: out.re + aos[j].re,
            im: out.im + aos[j].im,
        };
        j += 1;
    }

    out
}

/// Rader's output sink on the planar path: `aos[scatter[q]] = x_0 + conj(v_q)`.
struct RaderOutAos<C: AosComplex> {
    out: *mut Complex<RealElement<C>>,
    scatter: *const u32,
    x0: Complex<RealElement<C>>,
}

impl<C: AosComplex> StageSink<C> for RaderOutAos<C> {
    #[inline(always)]
    unsafe fn put(&mut self, idx: usize, value: C) {
        let y = value.conj();
        let o = C::LANES * idx;

        // One AoS store into a stack block, then a scalar scatter.
        let mut tmp = core::mem::MaybeUninit::<[Complex<RealElement<C>>; 16]>::uninit();
        let t = tmp.as_mut_ptr().cast::<Complex<RealElement<C>>>();
        const { assert!(C::LANES <= 16) };

        // SAFETY: block `idx` covers convolution outputs `o..o + LANES`, all below L, the
        // scatter table's length, and its entries are below N, the output's length. `tmp` holds
        // 16 >= LANES values, all written by the store before they are read.
        unsafe {
            y.store(t);

            let mut j = 0;
            while j < C::LANES {
                let v = *t.add(j);
                let k = *self.scatter.add(o + j) as usize;
                self.out.add(k).write(Complex {
                    re: self.x0.re + v.re,
                    im: self.x0.im + v.im,
                });
                j += 1;
            }
        }
    }
}

/// `N = LANES^2`: the whole transform in registers (see `fused_square`), from `src` to `dst`.
///
/// # Safety
///
/// `src` and `dst` each hold `LANES^2` values and are equal or disjoint.
#[inline(always)]
unsafe fn fused_square<C: AosComplex>(
    parts: &SingleParts<RealElement<C>>,
    src: *const Complex<RealElement<C>>,
    dst: *mut Complex<RealElement<C>>,
    dir: Direction,
) where
    RealElement<C>: FftReal,
{
    assert_eq!(parts.len, C::LANES * C::LANES, "not a fused-square plan");
    let (tw_re, tw_im) = (&*parts.prologue_tw_re, &*parts.prologue_tw_im);
    let pi8 = splat_pi8::<C>(&parts.pi8);

    // SAFETY (each arm): per the contract.
    unsafe {
        thermite::const_match! { C::LANES;
            2 => fused_square2::<C>(src, dst, tw_re, tw_im, pi8, dir),
            4 => fused_square4::<C>(src, dst, tw_re, tw_im, pi8, dir),
            8 => fused_square8::<C>(src, dst, tw_re, tw_im, pi8, dir),
            16 => fused_square16::<C>(src, dst, tw_re, tw_im, pi8, dir),
            _ => unimplemented!("no fused codelet for {} lanes", C::LANES),
        }
    }
}

/// [`SingleKind::Lane0`]: the batched executor at one lane, in place on the caller's AoS
/// buffer, with `scratch`'s memory as the 1-lane scratch.
///
/// The 1-lane executor is one out-of-line function per element type ([`lane0_f32`],
/// [`lane0_f64`]), not one inlined copy per block type `C`: it is scalar code, which needs
/// no `target_feature` context, and stamping the whole executor into every `C` again is
/// what blows up compile time. The element is matched by `TypeId`, and the single path exists
/// for `f32` and `f64` only.
#[inline(always)]
fn execute_lane0<C: AosComplex, const U: bool, const T: bool>(
    plan: &crate::plan::PlanCore<RealElement<C>>,
    aos: &mut [Complex<RealElement<C>>],
    scratch: &mut [C],
) where
    RealElement<C>: FftReal,
{
    use core::any::TypeId;

    let n = aos.len();
    let room = scratch.len() * C::LANES;
    assert!(room >= plan.scratch_blocks(), "lane-0 scratch is short");

    let (plan_ptr, aos_ptr, scratch_ptr) = (
        core::ptr::from_ref(plan).cast::<()>(),
        aos.as_mut_ptr().cast::<()>(),
        scratch.as_mut_ptr().cast::<()>(),
    );

    // SAFETY: the `TypeId` match proves `RealElement<C>` is the named type, so every cast is
    // to the same type, and `scratch` holds `room` complex values of plain storage.
    unsafe {
        if TypeId::of::<RealElement<C>>() == TypeId::of::<f32>() {
            lane0_f32::<U, T, false>(
                &*plan_ptr.cast(),
                core::slice::from_raw_parts_mut(aos_ptr.cast(), n),
                core::slice::from_raw_parts_mut(scratch_ptr.cast(), room),
            );
        } else if TypeId::of::<RealElement<C>>() == TypeId::of::<f64>() {
            lane0_f64::<U, T, false>(
                &*plan_ptr.cast(),
                core::slice::from_raw_parts_mut(aos_ptr.cast(), n),
                core::slice::from_raw_parts_mut(scratch_ptr.cast(), room),
            );
        } else {
            panic!("the lane-0 single path exists for f32 and f64 only");
        }
    }
}

macro_rules! lane0 {
    ($name:ident, $E:ty) => {
        /// The 1-lane executor for one element type. Scalar code with no dispatch, for a
        /// [`SingleKind::Lane0`] plan, with `scratch` of at least `plan.scratch_blocks()`
        /// values. `U`, `T`: the codegen choices (generated bodies, two-level twiddles). `D`:
        /// flush denormals for the call (on the scalar backend this runs on).
        ///
        /// # Panics
        ///
        /// Panics if `aos` is not `plan.len()` values or `scratch` is short.
        #[inline(never)]
        pub(crate) fn $name<const U: bool, const T: bool, const D: bool>(
            plan: &crate::plan::PlanCore<$E>,
            aos: &mut [Complex<$E>],
            scratch: &mut [Complex<$E>],
        ) {
            type C1 = Complex<thermite::Vector<$E>>;
            let _guard = crate::policy::denormal_guard!(thermite::backend::scalar::Scalar, D);

            const {
                assert!(
                    core::mem::size_of::<C1>() == core::mem::size_of::<Complex<$E>>()
                        && core::mem::align_of::<C1>() == core::mem::align_of::<Complex<$E>>()
                );
            }

            let (n, sl) = (aos.len(), plan.scratch_blocks());
            assert!(
                n == plan.len() && scratch.len() >= sl,
                "lane-0 buffers do not match the plan"
            );

            // SAFETY: `C1` is `#[repr(C)] { re, im }` over `#[repr(transparent)]` 1-lane vectors
            // of `$E` (size and alignment checked above), so it views the same memory.
            let (data, scratch) = unsafe {
                (
                    core::slice::from_raw_parts_mut(aos.as_mut_ptr().cast::<C1>(), n),
                    core::slice::from_raw_parts_mut(scratch.as_mut_ptr().cast::<C1>(), sl),
                )
            };

            crate::plan::execute_core::<C1, U, T>(plan, data, scratch);
        }
    };
}

lane0!(lane0_f32, f32);
lane0!(lane0_f64, f64);

/// Bluestein's step-2 hook on the planar path: multiply by the filter, conjugate, store AoS.
struct FilterConjAos<C: AosComplex> {
    out: *mut Complex<RealElement<C>>,
    re: *const RealElement<C>,
    im: *const RealElement<C>,
}

impl<C: AosComplex> StageSink<C> for FilterConjAos<C> {
    #[inline(always)]
    unsafe fn put(&mut self, idx: usize, value: C) {
        // SAFETY: `idx` is below `M / LANES`, and the filter and `out` hold `M` values.
        unsafe {
            let o = C::LANES * idx;
            let f = C::from_parts(
                <C::Real as GenericVector>::load_unaligned(self.re.add(o)),
                <C::Real as GenericVector>::load_unaligned(self.im.add(o)),
            );
            (value * f).conj().store(self.out.add(o));
        }
    }
}

/// Bluestein's step-3 sink on the planar path: conjugate, multiply by the chirp, keep `N`.
struct ChirpOutAos<C: AosComplex> {
    out: *mut Complex<RealElement<C>>,
    re: *const RealElement<C>,
    im: *const RealElement<C>,
    len: usize,
}

impl<C: AosComplex> StageSink<C> for ChirpOutAos<C> {
    #[inline(always)]
    unsafe fn put(&mut self, idx: usize, value: C) {
        let o = C::LANES * idx;
        if o >= self.len {
            return;
        }

        // SAFETY: the chirp tables are padded to whole vectors past `len > o`. `out` holds
        // `len` values, and a partial last block goes through a stack copy.
        unsafe {
            let c = C::from_parts(
                <C::Real as GenericVector>::load_unaligned(self.re.add(o)),
                <C::Real as GenericVector>::load_unaligned(self.im.add(o)),
            );
            let y = value.conj() * c;

            if o + C::LANES <= self.len {
                y.store(self.out.add(o));
            } else {
                let mut j = 0;
                while o + j < self.len {
                    *self.out.add(o + j) = y.extractv(j);
                    j += 1;
                }
            }
        }
    }
}

/// [`SingleKind::Bluestein`] step 1: the chirped, zero-padded input, as `M` AoS values in
/// `abuf` (`M / LANES` blocks of plain storage). Returns the AoS view's pointer.
#[inline(always)]
fn bluestein_chirp_in<C: AosComplex>(
    bs: &SingleBluestein<RealElement<C>>,
    aos: &[Complex<RealElement<C>>],
    abuf: &mut [C],
) -> *mut Complex<RealElement<C>>
where
    RealElement<C>: FftReal,
{
    let lanes = C::LANES;
    let (n, m) = (bs.len, bs.m);

    assert!(
        abuf.len() * lanes == m
            && aos.len() == n
            && bs.chirp_re.len() >= n.div_ceil(lanes) * lanes
            && bs.filter_re.len() == m
    );

    let ab = abuf.as_mut_ptr().cast::<Complex<RealElement<C>>>();

    // 1. Chirp and zero-pad.
    // SAFETY: every index below is under `n <= M` (input, chirp) or `M` (the AoS buffer).
    unsafe {
        let mut j = 0;
        while j + lanes <= n {
            let c = C::from_parts(
                <C::Real as GenericVector>::load_unaligned(bs.chirp_re.as_ptr().add(j)),
                <C::Real as GenericVector>::load_unaligned(bs.chirp_im.as_ptr().add(j)),
            );
            (C::load(aos.as_ptr().add(j)) * c).store(ab.add(j));
            j += lanes;
        }
        while j < n {
            let (x, cr, ci) = (aos[j], bs.chirp_re[j], bs.chirp_im[j]);
            ab.add(j).write(Complex {
                re: x.re * cr - x.im * ci,
                im: x.re * ci + x.im * cr,
            });
            j += 1;
        }
        let zero = <RealElement<C> as thermite::element::Element>::ZERO;
        while j < m {
            ab.add(j).write(Complex { re: zero, im: zero });
            j += 1;
        }
    }

    ab
}

/// The planar prologue at this lane count, with row twiddles from `rows`.
#[inline(always)]
fn run_prologue<C: AosComplex, T: PrologueRows<C>>(
    src: &[Complex<RealElement<C>>],
    work: &mut [C],
    rows: T,
    pi8: [C::Real; 2],
    dir: Direction,
) {
    // `const_match!`, not `match`: a plain match on `LANES` still instantiates every arm.
    thermite::const_match! { C::LANES;
        2 => prologue2_with::<C, T>(src, work, rows, pi8, dir),
        4 => prologue4_with::<C, T>(src, work, rows, pi8, dir),
        8 => prologue8_with::<C, T>(src, work, rows, pi8, dir),
        16 => prologue16_with::<C, T>(src, work, rows, pi8, dir),
        _ => unimplemented!("no prologue for {} lanes", C::LANES),
    }
}

/// The planar prologue and batched interior from `src` (AoS, length `N`), up to the last
/// stage, for `N / LANES > LANES`. `src` is fully read by the prologue, so the returned
/// [`LastStage`] may store over it.
#[inline(always)]
fn planar_body<'p, C: AosComplex, const U: bool, const T: bool>(
    parts: &'p SingleParts<RealElement<C>>,
    src: &[Complex<RealElement<C>>],
    work: &mut [C],
    scratch: &mut [C],
    dir: Direction,
) -> LastStage<'p, C, U>
where
    RealElement<C>: FftReal,
{
    let lanes = C::LANES;
    let m = parts.len / lanes;

    assert!(m > lanes && src.len() == parts.len && work.len() == m && scratch.len() == m);

    let pi8 = splat_pi8::<C>(&parts.pi8);

    // `if const`: a policy without compact twiddles never instantiates the compact prologue.
    if const { T }
        && let Some(cs) = parts.compact.as_deref()
    {
        let o = &cs.outer;
        assert!(
            o.fine.len() == 1 << o.bits
                && o.coarse_lo.len() == o.coarse.len()
                && (o.coarse.len() << o.bits) >= parts.len
                && cs.rows_re.len() == (lanes - 1) * lanes
                && cs.rows_im.len() == cs.rows_re.len(),
            "compact prologue tables do not match the plan"
        );
        let rows = CompactRows {
            re: cs.rows_re.as_ptr(),
            im: cs.rows_im.as_ptr(),
            coarse: o.coarse.as_ptr(),
            coarse_lo: o.coarse_lo.as_ptr(),
            fine: o.fine.as_ptr(),
            bits: o.bits,
            mask: (1 << o.bits) - 1,
        };
        run_prologue::<C, _>(src, work, rows, pi8, dir);
    } else {
        let (tw_re, tw_im) = (&*parts.prologue_tw_re, &*parts.prologue_tw_im);
        let rows = FlatRows {
            re: tw_re.as_ptr(),
            im: tw_im.as_ptr(),
            stride: (lanes - 1) * lanes,
        };
        run_prologue::<C, _>(src, work, rows, pi8, dir);
    }

    // Interior: exactly the batched kernel. Every lane is an independent sub-transform of
    // length N/LANES, so no shuffle remains in the whole thing.
    let Some(fs) = &parts.interior_sixstep else {
        if const { T }
            && let Some(CompactSingle { inner: Some(tl), .. }) = parts.compact.as_deref()
        {
            return stockham_body_tl::<C, U>(
                work,
                scratch,
                &parts.inner_schedule,
                &parts.inner_twiddles,
                TwoLevelRef::new(tl),
                dir,
            );
        }
        return stockham_body::<C, U>(
            work,
            scratch,
            &parts.inner_schedule,
            &parts.inner_twiddles,
            dir,
            &mut NoTrace,
        );
    };

    // Large interiors take the cache-blocked six-step, which ends in `scratch` and is not
    // sink-aware, so its result is copied out through the sink as is.
    crate::algorithm::sixstep::run::<C, U>(
        work,
        scratch,
        fs.l1,
        fs.l2,
        &fs.sched_l1,
        &fs.tw_l1,
        &fs.sched_l2,
        &fs.tw_l2,
        &fs.cross_tw,
        dir,
    );

    LastStage::finished(scratch.as_ptr(), m)
}
