//! The Stockham autosort stage driver, generic over any complex vector type.
//!
//! This is the vector transcription of [`crate::scalar_ref::stockham`]: the same
//! index algebra, with each scalar complex op replaced by a `ComplexVector` op.
//! Because `Complex<V>` implements `FloatVector` with true complex `Mul` (in
//! `mul_sube`/`mul_adde` form), the butterfly is literally
//! `a + b`, `a - b`, `(a - b) * w` on the type. There's no hand-written complex
//! multiply anywhere in this crate.
//!
//! # The stage
//!
//! A radix-`r` stage splits a sub-transform of length `n` into `r` pieces of
//! `m = n / r`, reading with stride `s` and writing with stride `r * s`:
//!
//! ```text
//! read   a_j = src[q + s*(p + j*m)]        for j in 0..r
//! DFT-r  b   = DFT_r(a)
//! write  dst[q + s*(r*p + j)] = b_j * w(p*j, n)
//! ```
//!
//! for `p in 0..m` and `q in 0..s`. Row 0 is untwiddled (`w(0, n) == 1`), which is
//! why the table holds `r - 1` factors per column, and incidentally why the scale
//! in a normalization cannot simply be folded into the twiddle table (see
//! [`crate::plan::execute_generic`]).
//!
//! # What a lane is
//!
//! This driver does not care. It processes `len` _bins_, and whatever a lane means
//! is decided by how the caller packed the buffer:
//!
//! * lane = a distinct dataset -> this is `Plan::execute_batched`, and every stage is a
//!   pure vertical vector op.
//! * lane = an adjacent datapoint of one transform -> this is `SinglePlan::execute`, which runs
//!   this same driver _plus_ a fused prologue for the `log2(LANES)` stages whose
//!   butterfly partners fall inside one register.
//!
//! The driver is identical either way.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use thermite::prelude::*;
use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use crate::Direction;
use crate::algorithm::codelets::{ODD_ROOTS, OddRoots, dft_prime, dft2, dft3, dft4, dft5, dft7, dft8};
use crate::common::Radix;
use crate::stage_bodies as sb;

/// The real scalar behind a complex vector: `Complex<Vector<f32>>` -> `f32`.
pub type RealElement<C> = <<C as ComplexVector>::Real as GenericVector>::Element;

/// Whether `C` is a plain `Complex<V>` block (not a `Dual` / `Compensated` composite). The
/// generated stage bodies ([`crate::stage_bodies`]) serve plain blocks only, and composites keep
/// the codelets (lib build time).
#[inline(always)]
const fn plain<C: ComplexVector>() -> bool {
    size_of::<C>() == 2 * C::LANES * size_of::<RealElement<C>>()
}

/// Whether a stage runs a generated body: plain blocks, under a policy that unrolls (`U`,
/// [`crate::FftPolicyParameters::unroll_loops`]).
#[inline(always)]
const fn generated<C: ComplexVector, const U: bool>() -> bool {
    U && plain::<C>()
}

/// The primes whose body stages run a generated body, and the rest run [`dft_prime`]. Larger
/// straight-line prime bodies measured slower than its loop (frontend-bound).
#[inline(always)]
const fn gen_prime_body(p: usize) -> bool {
    matches!(p, 11 | 13)
}

/// The primes whose last stage runs a generated body ([`gen_prime_butterfly`]).
#[inline(always)]
const fn gen_prime_last(p: usize) -> bool {
    p == 11
}

/// Broadcast a scalar twiddle into every lane.
///
/// Both entry points want this. In `execute` the twiddle depends on the
/// column `p` while the kernel vectorizes over `q`, and in `execute_batched` every lane
/// is the same transform size and so wants the same twiddle. The table therefore
/// stays scalar and this is the only thing that touches it.
#[inline(always)]
pub(crate) fn splat_twiddle<C: ComplexVector>(w: Complex<RealElement<C>>) -> C {
    C::from_parts(C::Real::splat(w.re), C::Real::splat(w.im))
}

/// The small part of `(h + l) * (1 + d)` beyond `h`: `l + h * d`, fused, with `l` and `d`
/// small (a coarse residual or carried correction, and a compact fine delta). The caller adds
/// the large `h` last, so the twiddle rounds once around a nearly exact value.
#[inline(always)]
pub(crate) fn delta_corr<C: ComplexVector>(h: C, l: C, d: C) -> C {
    let (hr, hi, dr, di) = (h.re(), h.im(), d.re(), d.im());

    C::from_parts(
        hi.nmul_adde(di, hr.mul_adde(dr, l.re())),
        hr.mul_adde(di, hi.mul_adde(dr, l.im())),
    )
}

/// `(h + l) * (vh + vl)` for two unrounded hi/corr pairs, rounded: the small cross terms
/// accumulate first, the large `h * vh` products last.
#[inline(always)]
pub(crate) fn pair_mul<C: ComplexVector>(h: C, l: C, vh: C, vl: C) -> C {
    let (hr, hi, vr, vi) = (h.re(), h.im(), vh.re(), vh.im());
    // `l` and `vl` are O(|d|), so `l * vl` is kept.
    let small = delta_corr(h, l * (vh + vl), vl);

    C::from_parts(
        hr.mul_adde(vr, hi.nmul_adde(vi, small.re())),
        hr.mul_adde(vi, hi.mul_adde(vr, small.im())),
    )
}

/// Watches the live buffer after each stage.
///
/// This exists for the per-stage differential harness: end-to-end tests can tell you
/// a kernel is wrong, but only a per-stage comparison against
/// [`crate::scalar_ref::stockham_traced`] tells you _which_ stride is wrong, and a
/// stride bug produces plausible-looking garbage that still passes an energy test.
///
/// [`NoTrace`] is the production observer: an empty `#[inline(always)]` body, so the
/// generic parameter vanishes at monomorphization.
pub trait StageObserver<C> {
    /// Called with the buffer holding the result of stage `stage`.
    fn on_stage(&mut self, stage: usize, data: &[C]);
}

/// The do-nothing [`StageObserver`]. Costs exactly zero.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoTrace;

impl<C> StageObserver<C> for NoTrace {
    #[inline(always)]
    fn on_stage(&mut self, _stage: usize, _data: &[C]) {}
}

/// Where the last stage of a Stockham chain writes its output.
///
/// The last stage (sub-length `n == radix`, so `m == 1`) is twiddle-free and reads and
/// writes the _same_ block indices `q + s*j`. That makes it the one stage that can run
/// in place, and the one place an output conversion (AoS interleave, a normalization
/// scale) can fuse in without a pass of its own.
pub trait StageSink<C> {
    /// Store result block `idx`.
    ///
    /// # Safety
    ///
    /// `idx` is below the transform length the sink was built for, and the caller does
    /// not read block `idx` through any other pointer after writing it.
    unsafe fn put(&mut self, idx: usize, value: C);
}

impl<C, K: StageSink<C>> StageSink<C> for &mut K {
    #[inline(always)]
    unsafe fn put(&mut self, idx: usize, value: C) {
        unsafe { (**self).put(idx, value) }
    }
}

/// A per-block transform applied on the way into a sink.
pub(crate) trait Post<C>: Copy {
    /// `idx` is the block index being stored.
    fn apply(self, idx: usize, value: C) -> C;
}

#[derive(Clone, Copy)]
pub(crate) struct NoPost;

impl<C> Post<C> for NoPost {
    #[inline(always)]
    fn apply(self, _idx: usize, value: C) -> C {
        value
    }
}

/// Multiply by a real scale: the normalization.
#[derive(Clone, Copy)]
pub(crate) struct ScalePost<R>(pub(crate) R);

impl<C: ComplexVector> Post<C> for ScalePost<C::Real> {
    #[inline(always)]
    fn apply(self, _idx: usize, value: C) -> C {
        value * self.0
    }
}

/// Plain block stores through a raw pointer, optionally aliasing the buffer the last
/// stage reads from (the in-place case).
struct RawBlocks<C, P>(*mut C, P);

impl<C, P: Post<C>> StageSink<C> for RawBlocks<C, P> {
    #[inline(always)]
    unsafe fn put(&mut self, idx: usize, value: C) {
        unsafe { self.0.add(idx).write(self.1.apply(idx, value)) }
    }
}

/// Where a chain's result goes. The sink for `data` can only be built once the stages
/// before the last are done with `data` (building it earlier would hold a pointer across
/// later `&mut` uses), so the chain takes this and builds the sink late.
trait Target<C> {
    type Sink: StageSink<C>;

    /// # Safety
    ///
    /// `data` is the chain's `data` buffer, valid for its whole length.
    unsafe fn sink(self, data: *mut C) -> Self::Sink;
}

/// Into `data` itself, through a [`Post`].
struct IntoData<P>(P);

impl<C, P: Post<C>> Target<C> for IntoData<P> {
    type Sink = RawBlocks<C, P>;

    #[inline(always)]
    unsafe fn sink(self, data: *mut C) -> Self::Sink {
        RawBlocks(data, self.0)
    }
}

/// Into a caller's sink, which owns memory distinct from `data` and `scratch`.
struct IntoSink<K>(K);

impl<C, K: StageSink<C>> Target<C> for IntoSink<K> {
    type Sink = K;

    #[inline(always)]
    unsafe fn sink(self, _data: *mut C) -> K {
        self.0
    }
}

/// Run a Stockham chain over `len` bins, following `schedule`. **The result is always in
/// `data`**, and `scratch` (same length) is clobbered.
///
/// Every stage but the last ping-pongs `data <-> scratch`. The last stage then reads
/// whichever buffer is live and writes `data`: in place when `data` is live, out of place
/// when `scratch` is. Either costs exactly one pass, so stage-count parity is free.
///
/// `twiddles` is the packed consumption-order table from
/// [`crate::twiddles::build_stockham`], built from the _same_ schedule. The stage loop
/// advances a sliding window through it.
///
/// `#[inline(always)]` is critical: this is called from a `#[dispatch]` function,
/// and a non-inlined generic callee would lose the caller's `target_feature` context
/// and quietly compile to scalar code.
///
/// # Panics
///
/// Panics if `data` and `scratch` differ in length, or if `schedule` is not a divisor
/// chain of the length.
#[inline(always)]
pub fn stockham<C: ComplexVector>(
    data: &mut [C],
    scratch: &mut [C],
    schedule: &[Radix],
    twiddles: &[Complex<RealElement<C>>],
    dir: Direction,
) {
    stockham_observed(data, scratch, schedule, twiddles, dir, &mut NoTrace);
}

/// [`stockham`], with `U` choosing whether the generated stage bodies run where they apply
/// ([`crate::FftPolicyParameters::unroll_loops`]).
#[inline(always)]
pub(crate) fn stockham_u<C: ComplexVector, const U: bool>(
    data: &mut [C],
    scratch: &mut [C],
    schedule: &[Radix],
    twiddles: &[Complex<RealElement<C>>],
    dir: Direction,
) {
    chain::<C, _, U>(data, scratch, schedule, twiddles, dir, &mut NoTrace, IntoData(NoPost));
}

/// [`stockham`], multiplying the result by the real `scale` inside the last stage.
///
/// # Panics
///
/// As [`stockham`].
#[inline(always)]
pub fn stockham_scaled<C: ComplexVector>(
    data: &mut [C],
    scratch: &mut [C],
    schedule: &[Radix],
    twiddles: &[Complex<RealElement<C>>],
    dir: Direction,
    scale: C::Real,
) {
    chain::<C, _, true>(data, scratch, schedule, twiddles, dir, &mut NoTrace, IntoData(ScalePost(scale)));
}

/// [`stockham`], reporting the live buffer to `observer` after every stage.
///
/// # Panics
///
/// As [`stockham`].
#[inline(always)]
pub fn stockham_observed<C: ComplexVector>(
    data: &mut [C],
    scratch: &mut [C],
    schedule: &[Radix],
    twiddles: &[Complex<RealElement<C>>],
    dir: Direction,
    observer: &mut impl StageObserver<C>,
) {
    chain::<C, _, true>(data, scratch, schedule, twiddles, dir, observer, IntoData(NoPost));

    if data.len() > 1 {
        observer.on_stage(schedule.len() - 1, data);
    }
}

/// [`stockham`], with the last stage writing into `sink` instead of `data`. Both `data`
/// and `scratch` are clobbered, and the result exists only in the sink. `U`: run the generated
/// stage bodies where they apply ([`crate::FftPolicyParameters::unroll_loops`]).
///
/// # Panics
///
/// As [`stockham`].
#[inline(always)]
pub fn stockham_into<C: ComplexVector, K: StageSink<C>, const U: bool>(
    data: &mut [C],
    scratch: &mut [C],
    schedule: &[Radix],
    twiddles: &[Complex<RealElement<C>>],
    dir: Direction,
    sink: &mut K,
) {
    chain::<C, _, U>(data, scratch, schedule, twiddles, dir, &mut NoTrace, IntoSink(sink));
}

/// A chain whose body stages have run: everything its last stage needs, so one body can
/// feed several last-stage variants (see [`crate::plan::execute_generic`]).
/// `U`: the last stage runs the generated bodies where they apply.
pub(crate) struct LastStage<'t, C: ComplexVector, const U: bool> {
    /// The live buffer the last stage reads.
    src: *const C,
    /// The chain's `data` buffer.
    dst: *mut C,
    len: usize,
    /// `(radix, stride)` of the last stage, or `None` for the identity (`len <= 1`, or a
    /// result already complete in `src`).
    stage: Option<(Radix, usize)>,
    dir: Direction,
    twiddles: &'t [Complex<RealElement<C>>],
}

impl<'t, C: ComplexVector, const U: bool> LastStage<'t, C, U> {
    /// The identity "last stage": copy `len` finished blocks from `src` into the sink.
    #[inline(always)]
    pub(crate) const fn finished(src: *const C, len: usize) -> Self {
        Self {
            src,
            dst: core::ptr::null_mut(),
            len,
            stage: None,
            dir: Direction::Forward,
            twiddles: &[],
        }
    }

    /// Run the last stage into `sink`.
    ///
    /// # Safety
    ///
    /// The buffers the chain ran over are untouched since, and `sink` owns memory distinct
    /// from them or writes only the indices just read (see [`StageSink`]).
    #[inline(always)]
    pub(crate) unsafe fn into_sink<K: StageSink<C>>(self, sink: &mut K) {
        match self.stage {
            // SAFETY: every index is below `len`, and each is read before it is written.
            None => unsafe {
                let mut i = 0;
                while i < self.len {
                    sink.put(i, *self.src.add(i));
                    i += 1;
                }
            },
            // SAFETY: per the contract, `src` spans `radix * s == len` blocks.
            Some((radix, s)) => unsafe { last_stage::<C, _, U>(radix, self.src, s, sink, self.dir, self.twiddles) },
        }
    }

    /// Run the last stage into the chain's own `data`, through `post`.
    ///
    /// # Safety
    ///
    /// As [`Self::into_sink`], built by [`stockham_body`] (which sets `dst`).
    #[inline(always)]
    pub(crate) unsafe fn into_data<P: Post<C>>(self, post: P) {
        let mut sink = RawBlocks(self.dst, post);
        // SAFETY: forwarded, and the last stage writes `data` only at indices it has read.
        unsafe { self.into_sink(&mut sink) }
    }
}

/// Every stage but the last, returning the [`LastStage`] to finish the chain with.
///
/// # Panics
///
/// As [`stockham`].
#[inline(always)]
pub(crate) fn stockham_body<'t, C: ComplexVector, const U: bool>(
    data: &mut [C],
    scratch: &mut [C],
    schedule: &[Radix],
    twiddles: &'t [Complex<RealElement<C>>],
    dir: Direction,
    observer: &mut impl StageObserver<C>,
) -> LastStage<'t, C, U> {
    let len = data.len();
    let body = body_stages::<C, U>(data, scratch, schedule, twiddles, dir, observer);

    let dst = data.as_mut_ptr();

    match body {
        None => LastStage {
            src: dst.cast_const(),
            dst,
            len,
            stage: None,
            dir,
            twiddles,
        },
        Some((in_scratch, radix, s, twiddles)) => LastStage {
            src: if in_scratch { scratch.as_ptr() } else { dst.cast_const() },
            dst,
            len,
            stage: Some((radix, s)),
            dir,
            twiddles,
        },
    }
}

/// A whole chain into `target`. See [`stockham`].
#[inline(always)]
fn chain<C: ComplexVector, T: Target<C>, const U: bool>(
    data: &mut [C],
    scratch: &mut [C],
    schedule: &[Radix],
    twiddles: &[Complex<RealElement<C>>],
    dir: Direction,
    observer: &mut impl StageObserver<C>,
    target: T,
) {
    let last = stockham_body::<C, U>(data, scratch, schedule, twiddles, dir, observer);

    // SAFETY: the sink is built from `dst` after the last `&mut` use of `data`, and the last
    // stage writes only indices it has already read (see `StageSink`).
    unsafe {
        let mut sink = target.sink(last.dst);
        last.into_sink(&mut sink);
    }
}

/// The odd-radix roots at the tail of a twiddle window, splatted.
#[inline(always)]
fn odd_roots<C: ComplexVector>(tw: &[Complex<RealElement<C>>]) -> OddRoots<C::Real> {
    OddRoots::splat(&tw[tw.len() - ODD_ROOTS..])
}

/// Every stage but the last, ping-ponging `data <-> scratch`.
///
/// Returns `None` when there is no stage to run (`len <= 1`), else
/// `(live buffer is scratch, last radix, last stride, the last stage's twiddle window)`.
#[inline(always)]
fn body_stages<'t, C: ComplexVector, const U: bool>(
    data: &mut [C],
    scratch: &mut [C],
    schedule: &[Radix],
    twiddles: &'t [Complex<RealElement<C>>],
    dir: Direction,
    observer: &mut impl StageObserver<C>,
) -> Option<(bool, Radix, usize, &'t [Complex<RealElement<C>>])> {
    assert_eq!(
        data.len(),
        scratch.len(),
        "Stockham needs a ping-pong buffer of equal length"
    );

    if data.len() <= 1 {
        return None;
    }

    let (&last, body) = schedule.split_last().expect("a transform longer than one bin needs a schedule");

    let len = data.len();
    let (in_scratch, n, s, rest) = stages_observed::<C, U>(data, scratch, body, twiddles, len, 1, dir, observer);

    assert_eq!(n, last.get(), "the schedule does not multiply out to the length");

    Some((in_scratch, last, s, rest))
}

/// Runs `stages` starting at sub-length `n` and stride `s`, with `twiddles` the window for the
/// first of them (its tail still holding the odd-radix roots, if any stage is odd), reporting
/// each stage. `a` is live, and it ping-pongs `a <-> b`. Returns `(result in b, final n, final s,
/// remaining twiddle window)`.
///
/// # Panics
///
/// Panics if a radix does not divide the sub-length it splits.
#[inline(always)]fn stages_observed<'t, C: ComplexVector, const U: bool>(
    a: &mut [C],
    b: &mut [C],
    stages: &[Radix],
    twiddles: &'t [Complex<RealElement<C>>],
    n: usize,
    s: usize,
    dir: Direction,
    observer: &mut impl StageObserver<C>,
) -> (bool, usize, usize, &'t [Complex<RealElement<C>>]) {
    let (sign, neg_sign) = crate::vector_utils::rotation_signs::<C>(dir);

    let (mut a, mut b) = (a, b);
    let (mut n, mut s, mut tw) = (n, s, twiddles);
    let mut in_b = false;

    // `n` is the length of the sub-transform being split. `s` is the stride between
    // consecutive elements of one sub-transform, and grows by the radix every stage.
    for (stage, &radix) in stages.iter().enumerate() {
        let r = radix.get();

        assert!(n.is_multiple_of(r), "radix {r} does not divide sub-length {n}");

        let m = n / r;
        let consumed = radix.stage_table_len(m);

        debug_assert!(tw.len() >= consumed, "twiddle table is short for the stage at n={n}");

        body_stage::<C, U>(radix, a, b, tw, m, s, sign, neg_sign);

        // Advance the sliding window past this stage's block.
        tw = &tw[consumed..];

        core::mem::swap(&mut a, &mut b);
        in_b = !in_b;

        observer.on_stage(stage, a);

        n = m;
        s *= r;
    }

    (in_b, n, s, tw)
}

/// One body stage of any radix, out of line: compiled once per `C` with `C`'s target
/// features, rather than inlined into every chain that reaches it.
#[thermite::dispatch(C, outline)]fn body_stage<C: ComplexVector, const U: bool>(
    radix: Radix,
    a: &[C],
    b: &mut [C],
    tw: &[Complex<RealElement<C>>],
    m: usize,
    s: usize,
    sign: C::Real,
    neg_sign: C::Real,
) {
    match radix {
        Radix::Radix2 => stage_radix2::<C>(a, b, tw, m, s),
        Radix::Radix3 => stage_radix3::<C>(a, b, tw, m, s, sign, neg_sign),
        Radix::Radix4 => stage_radix4::<C>(a, b, tw, m, s, sign, neg_sign),
        Radix::Radix5 => {
            if const { generated::<C, U>() } {
                // SAFETY: the schedule has an odd radix, so the table ends with the odd-radix tail.
                unsafe { gen_stage5::<C>(a, b, tw, tw.as_ptr().add(tw.len() - ODD_ROOTS), m, s, sign) }
            } else {
                stage_radix5::<C>(a, b, tw, m, s, sign, neg_sign)
            }
        }
        Radix::Radix7 => {
            if const { generated::<C, U>() } {
                // SAFETY: as for radix 5.
                unsafe { gen_stage7::<C>(a, b, tw, tw.as_ptr().add(tw.len() - ODD_ROOTS), m, s, sign) }
            } else {
                stage_radix7::<C>(a, b, tw, m, s, sign, neg_sign)
            }
        }
        Radix::Radix8 => stage_radix8::<C>(a, b, tw, m, s, sign, neg_sign),
        Radix::Prime(p) => {
            if const { !PRIME_STAGES } {
                unreachable!("prime stages are disabled")
            } else if const { generated::<C, U>() } {
                gen_prime_stage::<C>(a, b, tw, p as usize, m, s, sign, neg_sign)
            } else {
                stage_prime::<C>(a, b, tw, p as usize, m, s, sign, neg_sign)
            }
        }
    }
}

/// A prime body stage on the generated bodies where one exists, else [`stage_prime`].
#[inline(always)]fn gen_prime_stage<C: ComplexVector>(
    a: &[C],
    b: &mut [C],
    tw: &[Complex<RealElement<C>>],
    p: usize,
    m: usize,
    s: usize,
    sign: C::Real,
    neg_sign: C::Real,
) {
    if !gen_prime_body(p) {
        return stage_prime::<C>(a, b, tw, p, m, s, sign, neg_sign);
    }
    assert!(tw.len() >= m * (p - 1) + (p - 1) / 2, "prime stage table is short");

    // SAFETY: the stage's roots follow its `m * (p - 1)` twiddles (asserted above).
    unsafe {
        let roots = tw.as_ptr().add(m * (p - 1));
        match p {
            11 => gen_stage11::<C>(a, b, tw, roots, m, s, sign),
            13 => gen_stage13::<C>(a, b, tw, roots, m, s, sign),
            _ => unreachable!(),
        }
    }
}

/// A chain's two-level twiddle tables, borrowed. See [`crate::twiddles::TwoLevel`].
#[derive(Clone, Copy)]
pub(crate) struct TwoLevelRef<'t, E> {
    coarse: &'t [Complex<E>],
    coarse_lo: &'t [Complex<E>],
    fine: &'t [Complex<E>],
    bits: u32,
    stages: u64,
}

impl<'t, E> TwoLevelRef<'t, E> {
    #[inline(always)]
    pub(crate) fn new(tl: &'t crate::twiddles::TwoLevel<E>) -> Self {
        Self {
            coarse: &tl.coarse,
            coarse_lo: &tl.coarse_lo,
            fine: &tl.fine,
            bits: tl.bits,
            stages: tl.stages,
        }
    }

    /// Whether stage `stage` reads these tables.
    #[inline(always)]
    fn takes(self, stage: usize) -> bool {
        stage < 64 && (self.stages >> stage) & 1 != 0
    }
}

/// [`stockham_body`] for a plan with two-level twiddles: the stages marked in `tl` read
/// `tl`, the rest slide through the flat `twiddles` as usual.
///
/// # Panics
///
/// As [`stockham`].
#[inline(always)]
pub(crate) fn stockham_body_tl<'t, C: ComplexVector, const U: bool>(
    data: &mut [C],
    scratch: &mut [C],
    schedule: &[Radix],
    twiddles: &'t [Complex<RealElement<C>>],
    tl: TwoLevelRef<'_, RealElement<C>>,
    dir: Direction,
) -> LastStage<'t, C, U> {
    assert_eq!(
        data.len(),
        scratch.len(),
        "Stockham needs a ping-pong buffer of equal length"
    );

    let len = data.len();

    if len <= 1 {
        let dst = data.as_mut_ptr();
        return LastStage {
            src: dst.cast_const(),
            dst,
            len,
            stage: None,
            dir,
            twiddles,
        };
    }

    let (&last, body) = schedule.split_last().expect("a transform longer than one bin needs a schedule");
    let (sign, neg_sign) = crate::vector_utils::rotation_signs::<C>(dir);

    let (in_scratch, n, s, rest) = {
        let (mut a, mut b) = (&mut *data, &mut *scratch);
        let (mut n, mut s, mut tw) = (len, 1usize, twiddles);
        let mut in_b = false;

        for (stage, &radix) in body.iter().enumerate() {
            let r = radix.get();

            assert!(n.is_multiple_of(r), "radix {r} does not divide sub-length {n}");

            let m = n / r;

            if tl.takes(stage) {
                body_stage_tl::<C>(
                    radix,
                    a,
                    b,
                    tl.coarse,
                    tl.coarse_lo,
                    tl.fine,
                    tl.bits,
                    len / n,
                    m,
                    s,
                    sign,
                    neg_sign,
                );
            } else {
                body_stage::<C, U>(radix, a, b, tw, m, s, sign, neg_sign);
                tw = &tw[radix.stage_table_len(m)..];
            }

            core::mem::swap(&mut a, &mut b);
            in_b = !in_b;

            n = m;
            s *= r;
        }

        (in_b, n, s, tw)
    };

    assert_eq!(n, last.get(), "the schedule does not multiply out to the length");

    let dst = data.as_mut_ptr();

    LastStage {
        src: if in_scratch { scratch.as_ptr() } else { dst.cast_const() },
        dst,
        len,
        stage: Some((last, s)),
        dir,
        twiddles: rest,
    }
}

/// One two-level body stage (radix 2, 4 or 8), out of line like [`body_stage`]. `stride` is
/// `N / n`: the stage's `w_n^j` is `w_N^(j * stride)`.
#[thermite::dispatch(C, outline)]fn body_stage_tl<C: ComplexVector>(
    radix: Radix,
    a: &[C],
    b: &mut [C],
    coarse: &[Complex<RealElement<C>>],
    coarse_lo: &[Complex<RealElement<C>>],
    fine: &[Complex<RealElement<C>>],
    bits: u32,
    stride: usize,
    m: usize,
    s: usize,
    sign: C::Real,
    neg_sign: C::Real,
) {
    let r = radix.get();

    // Every exponent is `p * k * stride < m * r * stride`, so this bounds every table read.
    assert!(
        a.len() == r * m * s
            && b.len() == a.len()
            && fine.len() == 1 << bits
            && coarse_lo.len() == coarse.len()
            && (coarse.len() << bits) >= m * r * stride,
        "two-level stage tables do not cover radix {r}, m = {m}, stride = {stride}"
    );

    let t = Tl {
        cp: coarse.as_ptr(),
        lp: coarse_lo.as_ptr(),
        fp: fine.as_ptr(),
        bits,
        mask: (1 << bits) - 1,
    };

    let len = m * r * stride;

    match radix {
        Radix::Radix2 => stage_radix2_tl::<C>(a, b, TileTw::<C>::new(t, stride, len, 1), m, s),
        Radix::Radix4 => stage_radix4_tl::<C>(a, b, TileTw::<C>::new(t, stride, len, 3), m, s, sign, neg_sign),
        Radix::Radix8 => stage_radix8_tl::<C>(a, b, TileTw::<C>::new(t, stride, len, 7), m, s, sign, neg_sign),
        _ => unreachable!("two-level twiddles serve radix 2, 4 and 8 only"),
    }
}

/// Column `p`'s row-`k` twiddle `w_N^(p * k * stride)`, `LANES` columns at a time.
///
/// Row `k`'s twiddles for columns `p0 .. p0 + LANES` are `w_N^(p0 * k * stride) * V_k`, with
/// `V_k[l] = w_N^(l * k * stride)` built once per stage, so a tile costs one splat product
/// and one vector product per row rather than one `coarse * fine` product per twiddle (which
/// is most of the cost at small `s`, where a twiddle serves few butterflies). Columns then
/// read their lane of the tile, splatted.
struct TileTw<C: ComplexVector> {
    t: Tl<RealElement<C>>,
    stride: usize,
    rows: usize,
    /// `V_k` as an unrounded pair: coarse `hi` lanes, and `lo + hi * d`.
    steps_h: [C; 7],
    steps_l: [C; 7],
    /// Row `k`'s tile as elements, not as a vector: `LANES` real parts from the first slot, then
    /// `LANES` imaginary parts from the second.
    tile: [MaybeUninit<[C::Real; 2]>; 7],
}

impl<C: ComplexVector> TileTw<C> {
    /// Tables for a stage of `rows + 1` rows at `stride`, transform length `len`.
    #[inline(always)]
    fn new(t: Tl<RealElement<C>>, stride: usize, len: usize, rows: usize) -> Self {
        let zero = <C::Real as NumericVector>::ZERO;
        let z = C::from_parts(zero, zero);
        let (mut steps_h, mut steps_l) = ([z; 7], [z; 7]);

        let mut k = 1;
        while k <= rows {
            // Element arrays in vector-sized storage: a composite vector (`Dual`, `Compensated`)
            // is not `LANES` contiguous elements, so its own load does the layout.
            let mut parts = [MaybeUninit::<C::Real>::uninit(); 6];
            let e = parts.as_mut_ptr();
            let mut l = 0;
            while l < C::LANES {
                // Reduced: with fewer than `LANES` columns, the lanes past `m` are never read but
                // must still index the tables.
                let j = (l * k * stride) % len;
                // SAFETY: `j < N`, and a real vector's storage holds at least `LANES` elements.
                unsafe {
                    let c = *t.cp.add(j >> t.bits);
                    let c_lo = *t.lp.add(j >> t.bits);
                    let f = *t.fp.add(j & t.mask);
                    e.cast::<RealElement<C>>().add(l).write(c.re);
                    e.add(1).cast::<RealElement<C>>().add(l).write(c.im);
                    e.add(2).cast::<RealElement<C>>().add(l).write(c_lo.re);
                    e.add(3).cast::<RealElement<C>>().add(l).write(c_lo.im);
                    e.add(4).cast::<RealElement<C>>().add(l).write(f.re);
                    e.add(5).cast::<RealElement<C>>().add(l).write(f.im);
                }
                l += 1;
            }
            // SAFETY: each pair of slots holds `LANES` written elements per slot.
            let (h, lo, fine) = unsafe {
                (
                    load_parts::<C>(e.cast_const()),
                    load_parts::<C>(e.add(2).cast_const()),
                    load_parts::<C>(e.add(4).cast_const()),
                )
            };
            steps_h[k - 1] = h;
            steps_l[k - 1] = delta_corr(h, lo, fine);
            k += 1;
        }

        Self {
            t,
            stride,
            rows,
            steps_h,
            steps_l,
            tile: [MaybeUninit::uninit(); 7],
        }
    }
}

/// Two slots of `LANES` elements each, real then imaginary, as one block.
///
/// # Safety
///
/// `slots` and `slots + 1` each start with `LANES` initialized elements.
#[inline(always)]
unsafe fn load_parts<C: ComplexVector>(slots: *const MaybeUninit<C::Real>) -> C {
    // SAFETY: per the contract.
    unsafe {
        C::from_parts(
            C::Real::load_unaligned(slots.cast()),
            C::Real::load_unaligned(slots.add(1).cast()),
        )
    }
}

impl<C: ComplexVector> TileTw<C> {
    /// Called once per column, in increasing `p`, before any [`Self::w`] for it.
    ///
    /// # Safety
    ///
    /// `p` is a column of the stage the source was built for.
    #[inline(always)]
    unsafe fn begin(&mut self, p: usize) {
        if p.is_multiple_of(C::LANES) {
            let mut k = 1;
            while k <= self.rows {
                // SAFETY: `p * k < n`.
                let (h, l) = unsafe { self.t.at_pair::<C>(p * k * self.stride) };
                let w = pair_mul(h, l, self.steps_h[k - 1], self.steps_l[k - 1]);
                let slot = self.tile[k - 1].as_mut_ptr().cast::<C::Real>();
                // SAFETY: each half of the slot is one real vector, room for `LANES` elements.
                unsafe {
                    w.re().store_unaligned(slot.cast());
                    w.im().store_unaligned(slot.add(1).cast());
                }
                k += 1;
            }
        }
    }

    /// # Safety
    ///
    /// `p` is the column last passed to [`Self::begin`], `k` a row of the stage.
    #[inline(always)]
    unsafe fn w(&self, p: usize, k: usize) -> C {
        let l = p % C::LANES;
        // SAFETY: `begin` stored `LANES` elements at the start of each half of the slot.
        unsafe {
            let slot = self.tile[k - 1].as_ptr().cast::<C::Real>();
            let re = *slot.cast::<RealElement<C>>().add(l);
            let im = *slot.add(1).cast::<RealElement<C>>().add(l);
            C::from_parts(C::Real::splat(re), C::Real::splat(im))
        }
    }
}

/// Raw two-level table pointers, bounds-checked once in [`body_stage_tl`].
#[derive(Clone, Copy)]
struct Tl<E> {
    cp: *const Complex<E>,
    lp: *const Complex<E>,
    fp: *const Complex<E>,
    bits: u32,
    mask: usize,
}

impl<E: Copy> Tl<E> {
    /// `w_N^j`, splatted, as an unrounded pair `(c_hi, c_lo + c_hi * d)`.
    ///
    /// # Safety
    ///
    /// `j` is below the length the tables were checked for.
    #[inline(always)]
    unsafe fn at_pair<C: ComplexVector<Real: GenericVector<Element = E>>>(self, j: usize) -> (C, C) {
        unsafe {
            let h = splat_twiddle::<C>(*self.cp.add(j >> self.bits));
            let l = splat_twiddle::<C>(*self.lp.add(j >> self.bits));
            let d = splat_twiddle::<C>(*self.fp.add(j & self.mask));
            (h, delta_corr(h, l, d))
        }
    }
}

/// [`stage_radix2`] with two-level twiddles.
#[inline(always)]
fn stage_radix2_tl<C: ComplexVector>(src: &[C], dst: &mut [C], mut tw: TileTw<C>, m: usize, s: usize) {
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let ms = m * s;

    let mut p = 0;
    while p < m {
        // SAFETY (whole body): buffer indices as in `stage_radix2`, and table exponents are below
        // `2 * m * stride`, checked in `body_stage_tl`.
        unsafe {
            tw.begin(p);
            let w1 = tw.w(p, 1);

            let a = sp.add(s * p);
            let o = dp.add(2 * s * p);

            let mut q = 0;
            while q < s {
                let x = *a.add(q);
                let y = *a.add(q + ms);

                *o.add(q) = x + y;
                *o.add(q + s) = (x - y) * w1;

                q += 1;
            }
        }

        p += 1;
    }
}

/// [`stage_radix4`] with two-level twiddles.
#[inline(always)]fn stage_radix4_tl<C: ComplexVector>(
    src: &[C],
    dst: &mut [C],
    mut tw: TileTw<C>,
    m: usize,
    s: usize,
    sign: C::Real,
    neg_sign: C::Real,
) {
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let ms = m * s;

    let mut p = 0;
    while p < m {
        // SAFETY (whole body): as in `stage_radix2_tl`, for radix 4.
        unsafe {
            tw.begin(p);
            let w1 = tw.w(p, 1);
            let w2 = tw.w(p, 2);
            let w3 = tw.w(p, 3);

            let a = sp.add(s * p);
            let o = dp.add(4 * s * p);

            let mut q = 0;
            while q < s {
                let b = dft4::<C>(
                    [*a.add(q), *a.add(q + ms), *a.add(q + 2 * ms), *a.add(q + 3 * ms)],
                    sign,
                    neg_sign,
                );

                *o.add(q) = b[0];
                *o.add(q + s) = b[1] * w1;
                *o.add(q + 2 * s) = b[2] * w2;
                *o.add(q + 3 * s) = b[3] * w3;

                q += 1;
            }
        }

        p += 1;
    }
}

/// [`stage_radix8`] with two-level twiddles.
#[inline(always)]fn stage_radix8_tl<C: ComplexVector>(
    src: &[C],
    dst: &mut [C],
    mut tw: TileTw<C>,
    m: usize,
    s: usize,
    sign: C::Real,
    neg_sign: C::Real,
) {
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let ms = m * s;

    let mut p = 0;
    while p < m {
        // SAFETY (whole body): as in `stage_radix2_tl`, for radix 8.
        unsafe {
            tw.begin(p);
            let w = [
                tw.w(p, 1),
                tw.w(p, 2),
                tw.w(p, 3),
                tw.w(p, 4),
                tw.w(p, 5),
                tw.w(p, 6),
                tw.w(p, 7),
            ];

            let a = sp.add(s * p);
            let o = dp.add(8 * s * p);

            let mut q = 0;
            while q < s {
                let b = dft8::<C>(
                    [
                        *a.add(q),
                        *a.add(q + ms),
                        *a.add(q + 2 * ms),
                        *a.add(q + 3 * ms),
                        *a.add(q + 4 * ms),
                        *a.add(q + 5 * ms),
                        *a.add(q + 6 * ms),
                        *a.add(q + 7 * ms),
                    ],
                    sign,
                    neg_sign,
                );

                *o.add(q) = b[0];

                let mut j = 1;
                while j < 8 {
                    *o.add(q + j * s) = b[j] * w[j - 1];
                    j += 1;
                }

                q += 1;
            }
        }

        p += 1;
    }
}

/// The last stage: sub-length `n == radix`, so a single untwiddled column per `q`. Reads
/// `src[q + s*j]` and writes the DFT of those `radix` values to the same indices in `sink`.
///
/// # Safety
///
/// `src` points to `radix * s` readable blocks. `sink` accepts indices below `radix * s`.
/// If `sink` writes the memory behind `src`, it may only do so at the indices just read,
/// which is what makes the in-place case sound: each `q` reads its `radix` blocks before
/// writing them, and distinct `q` touch disjoint indices.
///
/// Each radix runs an outlined kernel in a module of its own: rustc puts every instance of a
/// generic into its module's codegen unit, and one `(C, sink)` instance per radix spreads the
/// sinks' many copies over several units instead of compiling them all on one thread.
#[inline(always)]
unsafe fn last_stage<C: ComplexVector, K: StageSink<C>, const U: bool>(
    radix: Radix,
    src: *const C,
    s: usize,
    sink: &mut K,
    dir: Direction,
    twiddles: &[Complex<RealElement<C>>],
) {
    let (sign, neg_sign) = crate::vector_utils::rotation_signs::<C>(dir);

    // SAFETY (all arms): forwarded.
    unsafe {
        match radix {
            Radix::Prime(p) => last_p::last_p::<C, K, U>(p as usize, src, s, sink, twiddles, sign, neg_sign),
            Radix::Radix2 => last_r2::last_r2::<C, K>(src, s, sink),
            Radix::Radix3 => last_r3::last_r3::<C, K>(src, s, sink, twiddles, sign, neg_sign),
            Radix::Radix4 => last_r4::last_r4::<C, K>(src, s, sink, sign, neg_sign),
            Radix::Radix5 => last_r5::last_r5::<C, K, U>(src, s, sink, twiddles, sign, neg_sign),
            Radix::Radix7 => last_r7::last_r7::<C, K, U>(src, s, sink, twiddles, sign, neg_sign),
            Radix::Radix8 => last_r8::last_r8::<C, K>(src, s, sink, sign, neg_sign),
        }
    }
}

mod last_p {
    use super::*;

    /// The last stage for a [`Radix::Prime`]. See `last_stage`.
    ///
    /// # Safety
    ///
    /// As `last_stage`.
    #[thermite::dispatch(C, outline)]    pub(super) unsafe fn last_p<C: ComplexVector, K: StageSink<C>, const U: bool>(
        p: usize,
        src: *const C,
        s: usize,
        sink: &mut K,
        twiddles: &[Complex<RealElement<C>>],
        sign: C::Real,
        neg_sign: C::Real,
    ) {
        if const { !PRIME_STAGES } {
            unreachable!("prime stages are disabled")
        } else if const { generated::<C, U>() } {
            if gen_prime_last(p) {
                // SAFETY: forwarded.
                unsafe { last_gen_prime::<C, K>(p, src, s, sink, twiddles, sign) }
            } else {
                // SAFETY: forwarded.
                unsafe { last_prime::<C, K>(p, src, s, sink, twiddles, sign, neg_sign) }
            }
        } else {
            // SAFETY: forwarded.
            unsafe { last_prime::<C, K>(p, src, s, sink, twiddles, sign, neg_sign) }
        }
    }
}

mod last_r3 {
    use super::*;

    /// The radix-3 last stage. See `last_stage`.
    ///
    /// # Safety
    ///
    /// As `last_stage`.
    #[thermite::dispatch(C, outline)]
pub(super) unsafe fn last_r3<C: ComplexVector, K: StageSink<C>>(
        src: *const C,
        s: usize,
        sink: &mut K,
        twiddles: &[Complex<RealElement<C>>],
        sign: C::Real,
        neg_sign: C::Real,
    ) {
        let mut q = 0;

        // SAFETY: q < s and j < 3, so every index is below 3 * s.
        unsafe {
            let k = odd_roots::<C>(twiddles);
            while q < s {
                let b = dft3::<C>([*src.add(q), *src.add(q + s), *src.add(q + 2 * s)], sign, neg_sign, &k);

                sink.put(q, b[0]);
                sink.put(q + s, b[1]);
                sink.put(q + 2 * s, b[2]);

                q += 1;
            }
        }
    }
}

mod last_r5 {
    use super::*;

    /// The radix-5 last stage. See `last_stage`.
    ///
    /// # Safety
    ///
    /// As `last_stage`.
    #[thermite::dispatch(C, outline)]
pub(super) unsafe fn last_r5<C: ComplexVector, K: StageSink<C>, const U: bool>(
        src: *const C,
        s: usize,
        sink: &mut K,
        twiddles: &[Complex<RealElement<C>>],
        sign: C::Real,
        neg_sign: C::Real,
    ) {
        let mut q = 0;

        // SAFETY: q < s and j < 5, so every index is below 5 * s.
        unsafe {
            let k = odd_roots::<C>(twiddles);
            // Plain blocks run the generated body, and its constants come from the same tail.
            let kg = if const { generated::<C, U>() } {
                sb::sk5::<C>(twiddles.as_ptr().add(twiddles.len() - ODD_ROOTS), sign)
            } else {
                [<C::Real as NumericVector>::ZERO; 4]
            };
            while q < s {
                let a = [*src.add(q), *src.add(q + s), *src.add(q + 2 * s), *src.add(q + 3 * s), *src.add(q + 4 * s)];
                let b = if const { generated::<C, U>() } { sb::sdft5::<C>(a, &kg) } else { dft5::<C>(a, sign, neg_sign, &k) };

                sink.put(q, b[0]);
                sink.put(q + s, b[1]);
                sink.put(q + 2 * s, b[2]);
                sink.put(q + 3 * s, b[3]);
                sink.put(q + 4 * s, b[4]);

                q += 1;
            }
        }
    }
}

mod last_r7 {
    use super::*;

    /// The radix-7 last stage. See `last_stage`.
    ///
    /// # Safety
    ///
    /// As `last_stage`.
    #[thermite::dispatch(C, outline)]
pub(super) unsafe fn last_r7<C: ComplexVector, K: StageSink<C>, const U: bool>(
        src: *const C,
        s: usize,
        sink: &mut K,
        twiddles: &[Complex<RealElement<C>>],
        sign: C::Real,
        neg_sign: C::Real,
    ) {
        let mut q = 0;

        // SAFETY: q < s and j < 7, so every index is below 7 * s.
        unsafe {
            let k = odd_roots::<C>(twiddles);
            let kg = if const { generated::<C, U>() } {
                sb::sk7::<C>(twiddles.as_ptr().add(twiddles.len() - ODD_ROOTS), sign)
            } else {
                [<C::Real as NumericVector>::ZERO; 6]
            };
            while q < s {
                let a = [
                    *src.add(q),
                    *src.add(q + s),
                    *src.add(q + 2 * s),
                    *src.add(q + 3 * s),
                    *src.add(q + 4 * s),
                    *src.add(q + 5 * s),
                    *src.add(q + 6 * s),
                ];
                let b = if const { generated::<C, U>() } { sb::sdft7::<C>(a, &kg) } else { dft7::<C>(a, sign, neg_sign, &k) };

                sink.put(q, b[0]);
                sink.put(q + s, b[1]);
                sink.put(q + 2 * s, b[2]);
                sink.put(q + 3 * s, b[3]);
                sink.put(q + 4 * s, b[4]);
                sink.put(q + 5 * s, b[5]);
                sink.put(q + 6 * s, b[6]);

                q += 1;
            }
        }
    }
}

mod last_r2 {
    use super::*;

    /// The radix-2 last stage. See `last_stage`.
    ///
    /// # Safety
    ///
    /// As `last_stage`.
    #[thermite::dispatch(C, outline)]
pub(super) unsafe fn last_r2<C: ComplexVector, K: StageSink<C>>(src: *const C, s: usize, sink: &mut K) {
        let mut q = 0;

        // SAFETY: q < s and j < 2, so every index is below 2 * s.
        unsafe {
            while q < s {
                let b = dft2::<C>([*src.add(q), *src.add(q + s)]);

                sink.put(q, b[0]);
                sink.put(q + s, b[1]);

                q += 1;
            }
        }
    }
}

mod last_r4 {
    use super::*;

    /// The radix-4 last stage. See `last_stage`.
    ///
    /// # Safety
    ///
    /// As `last_stage`.
    #[thermite::dispatch(C, outline)]
pub(super) unsafe fn last_r4<C: ComplexVector, K: StageSink<C>>(
        src: *const C,
        s: usize,
        sink: &mut K,
        sign: C::Real,
        neg_sign: C::Real,
    ) {
        let mut q = 0;

        // SAFETY: q < s and j < 4, so every index is below 4 * s.
        unsafe {
            while q < s {
                let b = dft4::<C>(
                    [*src.add(q), *src.add(q + s), *src.add(q + 2 * s), *src.add(q + 3 * s)],
                    sign,
                    neg_sign,
                );

                sink.put(q, b[0]);
                sink.put(q + s, b[1]);
                sink.put(q + 2 * s, b[2]);
                sink.put(q + 3 * s, b[3]);

                q += 1;
            }
        }
    }
}

mod last_r8 {
    use super::*;

    /// The radix-8 last stage. See `last_stage`.
    ///
    /// # Safety
    ///
    /// As `last_stage`.
    #[thermite::dispatch(C, outline)]
pub(super) unsafe fn last_r8<C: ComplexVector, K: StageSink<C>>(
        src: *const C,
        s: usize,
        sink: &mut K,
        sign: C::Real,
        neg_sign: C::Real,
    ) {
        let mut q = 0;

        // SAFETY: q < s and j < 8, so every index is below 8 * s.
        unsafe {
            while q < s {
                let b = dft8::<C>(
                    [
                        *src.add(q),
                        *src.add(q + s),
                        *src.add(q + 2 * s),
                        *src.add(q + 3 * s),
                        *src.add(q + 4 * s),
                        *src.add(q + 5 * s),
                        *src.add(q + 6 * s),
                        *src.add(q + 7 * s),
                    ],
                    sign,
                    neg_sign,
                );

                let mut j = 0;
                while j < 8 {
                    sink.put(q + j * s, b[j]);
                    j += 1;
                }

                q += 1;
            }
        }
    }
}

/// Checks a stage's buffers once, so its loops can index through raw pointers.
///
/// Bounds checks inside the loops are scheduling barriers, and per-column sub-slicing
/// still costs a dozen compare-and-branches per column, which is per _butterfly_ at `s = 1`.
#[inline(always)]
fn check_stage<C: ComplexVector>(src: &[C], dst: &[C], tw: &[Complex<RealElement<C>>], radix: usize, m: usize, s: usize) {
    assert!(
        src.len() == radix * m * s && dst.len() == src.len() && tw.len() >= (radix - 1) * m,
        "stage buffers do not match radix {radix}, m = {m}, s = {s}"
    );
}

/// One radix-2 stage. The parity fixup when `log2(N)` is odd.
#[inline(always)]
fn stage_radix2<C: ComplexVector>(src: &[C], dst: &mut [C], tw: &[Complex<RealElement<C>>], m: usize, s: usize) {
    check_stage(src, dst, tw, 2, m, s);

    let (sp, dp, tp) = (src.as_ptr(), dst.as_mut_ptr(), tw.as_ptr());
    let ms = m * s;

    let mut p = 0;
    while p < m {
        // SAFETY (whole body): p < m and q < s, so every source index `q + s*p + j*m*s` is
        // below 2*m*s, every destination index `q + 2*s*p + j*s` is below 2*m*s, and the
        // twiddle index is below m, all checked once in `check_stage`.
        unsafe {
            let w1 = splat_twiddle::<C>(*tp.add(p));

            let a = sp.add(s * p);
            let o = dp.add(2 * s * p);

            let mut q = 0;
            while q < s {
                let x = *a.add(q);
                let y = *a.add(q + ms);

                *o.add(q) = x + y;
                *o.add(q + s) = (x - y) * w1;

                q += 1;
            }
        }

        p += 1;
    }
}

/// One radix-4 stage. The workhorse.
///
/// 25% fewer multiplies than two radix-2 stages, one memory pass instead of two, and
/// four independent butterfly chains for the scheduler to interleave.
///
/// The DFT-4 matrix, with `W = e^{-2*pi*i/4} = -i` (forward):
///
/// ```text
/// t0 = a0 + a2      b0 = t0 + t2
/// t1 = a0 - a2      b1 = t1 + rot(t3)
/// t2 = a1 + a3      b2 = t0 - t2
/// t3 = a1 - a3      b3 = t1 - rot(t3)
/// ```
///
/// where `rot` is [`rotate`] - `-i*t3` forward, `+i*t3` inverse. Folding the direction
/// into `rot` is what lets the same four lines serve both directions with no branch.
#[inline(always)]pub(crate) fn stage_radix4<C: ComplexVector>(
    src: &[C],
    dst: &mut [C],
    tw: &[Complex<RealElement<C>>],
    m: usize,
    s: usize,
    sign: C::Real,
    neg_sign: C::Real,
) {
    check_stage(src, dst, tw, 4, m, s);

    let (sp, dp, tp) = (src.as_ptr(), dst.as_mut_ptr(), tw.as_ptr());
    let ms = m * s;

    let mut p = 0;
    while p < m {
        // SAFETY (whole body): as in `stage_radix2`, for radix 4.
        unsafe {
            // Row 0 is untwiddled, so a column holds 3 factors: w^p, w^2p, w^3p.
            let w1 = splat_twiddle::<C>(*tp.add(3 * p));
            let w2 = splat_twiddle::<C>(*tp.add(3 * p + 1));
            let w3 = splat_twiddle::<C>(*tp.add(3 * p + 2));

            let a = sp.add(s * p);
            let o = dp.add(4 * s * p);

            let mut q = 0;
            while q < s {
                let b = dft4::<C>(
                    [*a.add(q), *a.add(q + ms), *a.add(q + 2 * ms), *a.add(q + 3 * ms)],
                    sign,
                    neg_sign,
                );

                *o.add(q) = b[0];
                *o.add(q + s) = b[1] * w1;
                *o.add(q + 2 * s) = b[2] * w2;
                *o.add(q + 3 * s) = b[3] * w3;

                q += 1;
            }
        }

        p += 1;
    }
}

/// One radix-8 stage: the straight-line DFT-8 codelet ([`dft8`]) used as a stage.
///
/// This is the memory-pass win. A radix-8 stage does the work of three radix-2 stages in
/// a **single** read+write of the buffer, so it cuts the pass count from `log2(N)` to
/// `log2(N)/3`. At large N, where the buffer does not fit in cache and each pass is a
/// DRAM round-trip, that is close to a 3x reduction in the dominant cost. The codelet's
/// internal `W_8` twiddles are the free ones (`+/-i` rotations and a single `1/sqrt(2)`
/// scale, see [`dft8`]), so it needs no twiddle loads of its own. Only the `radix - 1`
/// per-column stage twiddles come from the table.
#[inline(always)]fn stage_radix8<C: ComplexVector>(
    src: &[C],
    dst: &mut [C],
    tw: &[Complex<RealElement<C>>],
    m: usize,
    s: usize,
    sign: C::Real,
    neg_sign: C::Real,
) {
    check_stage(src, dst, tw, 8, m, s);

    let (sp, dp, tp) = (src.as_ptr(), dst.as_mut_ptr(), tw.as_ptr());
    let ms = m * s;

    let mut p = 0;
    while p < m {
        // SAFETY (whole body): as in `stage_radix2`, for radix 8.
        unsafe {
            // Row 0 is untwiddled, and a column holds 7 factors w^p .. w^7p.
            let t = tp.add(7 * p);
            let w = [
                splat_twiddle::<C>(*t),
                splat_twiddle::<C>(*t.add(1)),
                splat_twiddle::<C>(*t.add(2)),
                splat_twiddle::<C>(*t.add(3)),
                splat_twiddle::<C>(*t.add(4)),
                splat_twiddle::<C>(*t.add(5)),
                splat_twiddle::<C>(*t.add(6)),
            ];

            let a = sp.add(s * p);
            let o = dp.add(8 * s * p);

            let mut q = 0;
            while q < s {
                let b = dft8::<C>(
                    [
                        *a.add(q),
                        *a.add(q + ms),
                        *a.add(q + 2 * ms),
                        *a.add(q + 3 * ms),
                        *a.add(q + 4 * ms),
                        *a.add(q + 5 * ms),
                        *a.add(q + 6 * ms),
                        *a.add(q + 7 * ms),
                    ],
                    sign,
                    neg_sign,
                );

                *o.add(q) = b[0];

                let mut j = 1;
                while j < 8 {
                    *o.add(q + j * s) = b[j] * w[j - 1];
                    j += 1;
                }

                q += 1;
            }
        }

        p += 1;
    }
}

/// Stamps one odd-radix body stage. Rows are literal index lists (`$j` = `1..R`) so the
/// loads and twiddled stores are straight-line rather than a rolled loop over `[C; R]`.
macro_rules! odd_stage {
    ($name:ident, $dft:ident, $r:literal, [$($j:literal),*]) => {
        /// One odd-radix body stage. See [`stage_radix4`] for the index algebra.
        #[inline(always)]        fn $name<C: ComplexVector>(
            src: &[C],
            dst: &mut [C],
            tw: &[Complex<RealElement<C>>],
            m: usize,
            s: usize,
            sign: C::Real,
            neg_sign: C::Real,
        ) {
            check_stage(src, dst, tw, $r, m, s);

            let k = odd_roots::<C>(tw);

            let (sp, dp, tp) = (src.as_ptr(), dst.as_mut_ptr(), tw.as_ptr());
            let ms = m * s;

            let mut p = 0;
            while p < m {
                // SAFETY (whole body): as in `stage_radix2`, for this radix.
                unsafe {
                    let t = tp.add(($r - 1) * p);
                    let w = [$(splat_twiddle::<C>(*t.add($j - 1))),*];

                    let a = sp.add(s * p);
                    let o = dp.add($r * s * p);

                    let mut q = 0;
                    while q < s {
                        let b = $dft::<C>([*a.add(q), $(*a.add(q + $j * ms)),*], sign, neg_sign, &k);

                        *o.add(q) = b[0];
                        $(*o.add(q + $j * s) = b[$j] * w[$j - 1];)*

                        q += 1;
                    }
                }

                p += 1;
            }
        }
    };
}

/// One generic prime butterfly ([`dft_prime`]), out of line: one copy per `C`, shared by the
/// body stage and every last-stage sink variant. The call is noise next to its `O(p^2)` work.
///
/// # Safety
///
/// As [`dft_prime`].
#[thermite::dispatch(C, outline)]unsafe fn prime_butterfly<C: ComplexVector>(
    x: *const C,
    y: *mut C,
    sd: *mut C,
    p: usize,
    roots: *const Complex<RealElement<C>>,
    sign: C::Real,
    neg_sign: C::Real,
) {
    // SAFETY: forwarded.
    unsafe { dft_prime::<C>(x, y, sd, p, roots, sign, neg_sign) }
}

/// The last stage for a prime with a generated body ([`gen_prime_last`]): as [`last_prime`],
/// on [`gen_prime_butterfly`].
///
/// # Safety
///
/// As `last_stage`.
#[inline(always)]
unsafe fn last_gen_prime<C: ComplexVector, K: StageSink<C>>(
    p: usize,
    src: *const C,
    s: usize,
    sink: &mut K,
    twiddles: &[Complex<RealElement<C>>],
    sign: C::Real,
) {
    // This stage's window is its `p - 1` unit twiddles, then its roots.
    assert!(
        gen_prime_last(p) && twiddles.len() >= (p - 1) + (p - 1) / 2,
        "prime stage table is short"
    );

    let mut bufs = PrimeBufs::<C>::new();
    let (xb, yb) = (bufs.x.as_mut_ptr(), bufs.y.as_mut_ptr());

    // SAFETY: q < s and j < p, so every index is below p * s, and the buffers hold p registers.
    unsafe {
        let roots = twiddles.as_ptr().add(p - 1);

        let mut q = 0;
        while q < s {
            let mut j = 0;
            while j < p {
                *xb.add(j) = *src.add(q + j * s);
                j += 1;
            }

            gen_prime_butterfly::<C>(p, xb, yb, roots, sign);

            let mut j = 0;
            while j < p {
                sink.put(q + j * s, *yb.add(j));
                j += 1;
            }

            q += 1;
        }
    }
}

/// One plain prime butterfly of a [`gen_prime_butterfly`] arm: `x[0..p]` to `y[0..p]`.
macro_rules! gen_prime_arm {
    ($x:ident, $y:ident, $roots:ident, $sign:ident, $sdft:ident, $sk:ident, [$($j:literal),*]) => {{
        let k = sb::$sk::<C>($roots, $sign);
        let b = sb::$sdft::<C>([$(*$x.add($j)),*], &k);
        $(*$y.add($j) = b[$j];)*
    }};
}

/// One plain prime butterfly on the generated body ([`crate::stage_bodies`]), out of line: one
/// copy per `C`, shared by every last-stage sink variant, as [`prime_butterfly`].
///
/// # Safety
///
/// [`gen_prime_last`]`(p)`. `x` and `y` hold `p` registers and do not overlap, and `roots`
/// holds the
/// stage's `(p - 1) / 2` roots.
#[thermite::dispatch(C, outline)]
unsafe fn gen_prime_butterfly<C: ComplexVector>(p: usize, x: *const C, y: *mut C, roots: *const Complex<RealElement<C>>, sign: C::Real) {
    // SAFETY: forwarded.
    unsafe {
        match p {
            11 => gen_prime_arm!(x, y, roots, sign, sdft11, sk11, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
            _ => unreachable!("no generated body for prime {p}"),
        }
    }
}

/// Whether [`Radix::Prime`] stages are planned and compiled. When off, primes from 11 to
/// [`Radix::MAX_PRIME`] fall back to Bluestein.
pub const PRIME_STAGES: bool = true;

/// The last stage for a [`Radix::Prime`]. See `last_stage`.
///
/// # Safety
///
/// As `last_stage`.
#[inline(always)]unsafe fn last_prime<C: ComplexVector, K: StageSink<C>>(
    p: usize,
    src: *const C,
    s: usize,
    sink: &mut K,
    twiddles: &[Complex<RealElement<C>>],
    sign: C::Real,
    neg_sign: C::Real,
) {
    // This stage's window is its `p - 1` unit twiddles, then its roots.
    assert!(
        p <= Radix::MAX_PRIME && twiddles.len() >= (p - 1) + (p - 1) / 2,
        "prime stage table is short"
    );

    let mut bufs = PrimeBufs::<C>::new();
    let (xb, yb, sd) = (bufs.x.as_mut_ptr(), bufs.y.as_mut_ptr(), bufs.sd.as_mut_ptr());

    // SAFETY: q < s and j < p, so every index is below p * s, and the buffers hold p registers.
    unsafe {
        let roots = twiddles.as_ptr().add(p - 1);

        let mut q = 0;
        while q < s {
            let mut j = 0;
            while j < p {
                *xb.add(j) = *src.add(q + j * s);
                j += 1;
            }

            prime_butterfly::<C>(xb, yb, sd, p, roots, sign, neg_sign);

            let mut j = 0;
            while j < p {
                sink.put(q + j * s, *yb.add(j));
                j += 1;
            }

            q += 1;
        }
    }
}

/// Register buffers for one generic prime butterfly: input, output, and the pair sums and
/// differences. Sized for the largest prime the planner emits.
struct PrimeBufs<C> {
    x: [C; Radix::MAX_PRIME],
    y: [C; Radix::MAX_PRIME],
    sd: [C; Radix::MAX_PRIME],
}

impl<C: ComplexVector> PrimeBufs<C> {
    #[inline(always)]
    fn new() -> Self {
        let zero = <C::Real as NumericVector>::ZERO;
        let z = C::from_parts(zero, zero);
        Self {
            x: [z; Radix::MAX_PRIME],
            y: [z; Radix::MAX_PRIME],
            sd: [z; Radix::MAX_PRIME],
        }
    }
}

/// One generic prime body stage ([`Radix::Prime`]). See [`stage_radix4`] for the index
/// algebra. The stage's `(p - 1) / 2` internal roots follow its `m * (p - 1)` twiddles.
#[inline(always)]fn stage_prime<C: ComplexVector>(
    src: &[C],
    dst: &mut [C],
    tw: &[Complex<RealElement<C>>],
    p: usize,
    m: usize,
    s: usize,
    sign: C::Real,
    neg_sign: C::Real,
) {
    check_stage(src, dst, tw, p, m, s);
    assert!(
        p <= Radix::MAX_PRIME && tw.len() >= m * (p - 1) + (p - 1) / 2,
        "prime stage table is short"
    );

    let mut bufs = PrimeBufs::<C>::new();
    let (xb, yb, sd) = (bufs.x.as_mut_ptr(), bufs.y.as_mut_ptr(), bufs.sd.as_mut_ptr());

    let (sp, dp, tp) = (src.as_ptr(), dst.as_mut_ptr(), tw.as_ptr());
    let ms = m * s;

    // SAFETY (whole body): as in `stage_radix2`, for radix `p`. The buffers hold
    // `MAX_PRIME >= p` registers and the roots sit at `m * (p - 1)` (asserted above).
    unsafe {
        let roots = tp.add(m * (p - 1));

        let mut col = 0;
        while col < m {
            let t = tp.add((p - 1) * col);
            let a = sp.add(s * col);
            let o = dp.add(p * s * col);

            let mut q = 0;
            while q < s {
                let mut j = 0;
                while j < p {
                    *xb.add(j) = *a.add(q + j * ms);
                    j += 1;
                }

                prime_butterfly::<C>(xb, yb, sd, p, roots, sign, neg_sign);

                *o.add(q) = *yb;

                let mut j = 1;
                while j < p {
                    *o.add(q + j * s) = *yb.add(j) * splat_twiddle::<C>(*t.add(j - 1));
                    j += 1;
                }

                q += 1;
            }

            col += 1;
        }
    }
}

odd_stage!(stage_radix3, dft3, 3, [1, 2]);
odd_stage!(stage_radix5, dft5, 5, [1, 2, 3, 4]);
odd_stage!(stage_radix7, dft7, 7, [1, 2, 3, 4, 5, 6]);

/// Stamps one body stage on a generated twiddled body ([`crate::stage_bodies`]): the stage
/// twiddles are fused into the butterfly, its constants built once per stage from `roots`.
macro_rules! gen_stage {
    ($name:ident, $tdft:ident, $tk:ident, $r:literal, [$($j:literal),*]) => {
        /// One body stage on [`crate::stage_bodies`]. See [`stage_radix4`] for the index algebra.
        /// Out of line: one function per radix keeps `body_stage` small for the backend.
        ///
        /// # Safety
        ///
        /// `roots` is what the body's constant builder reads.
        #[thermite::dispatch(C, outline)]        unsafe fn $name<C: ComplexVector>(
            src: &[C],
            dst: &mut [C],
            tw: &[Complex<RealElement<C>>],
            roots: *const Complex<RealElement<C>>,
            m: usize,
            s: usize,
            sign: C::Real,
        ) {
            check_stage(src, dst, tw, $r, m, s);

            // SAFETY: forwarded.
            let k = unsafe { sb::$tk::<C>(roots, sign) };

            let (sp, dp, tp) = (src.as_ptr(), dst.as_mut_ptr(), tw.as_ptr());
            let ms = m * s;

            let mut p = 0;
            while p < m {
                // SAFETY (whole body): as in `stage_radix2`, for this radix.
                unsafe {
                    let t = tp.add(($r - 1) * p);
                    let w = [$(splat_twiddle::<C>(*t.add($j - 1))),*];

                    let a = sp.add(s * p);
                    let o = dp.add($r * s * p);

                    let mut q = 0;
                    while q < s {
                        let b = sb::$tdft::<C>([*a.add(q), $(*a.add(q + $j * ms)),*], &w, &k);

                        *o.add(q) = b[0];
                        $(*o.add(q + $j * s) = b[$j];)*

                        q += 1;
                    }
                }

                p += 1;
            }
        }
    };
}

gen_stage!(gen_stage5, tdft5, tk5, 5, [1, 2, 3, 4]);
gen_stage!(gen_stage7, tdft7, tk7, 7, [1, 2, 3, 4, 5, 6]);
gen_stage!(gen_stage11, tdft11, tk11, 11, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
gen_stage!(gen_stage13, tdft13, tk13, 13, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);

/// Asm probe: one radix-4 body stage at AVX2 f32x8, for `cargo asm` / llvm-mca.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
#[inline(never)]
pub fn __asm_probe_stage4(
    src: &[Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
    dst: &mut [Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
    tw: &[Complex<f32>],
    m: usize,
    s: usize,
) {
    #[target_feature(enable = "avx2,fma")]
    fn inner(
        src: &[Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
        dst: &mut [Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>],
        tw: &[Complex<f32>],
        m: usize,
        s: usize,
    ) {
        type C = Complex<thermite::Vector<<thermite::backend::x86_v3::X86V3 as thermite::simd::Simd>::f32x8>>;
        let (sign, neg_sign) = crate::vector_utils::rotation_signs::<C>(Direction::Forward);
        stage_radix4::<C>(src, dst, tw, m, s, sign, neg_sign);
    }

    // SAFETY: AVX2+FMA host, probe only.
    unsafe { inner(src, dst, tw, m, s) }
}

/// Above this transform length the planner switches from radix-4 to radix-8 stages.
///
/// Measured on AVX2 f32 only. A radix-8 stage cuts the memory-pass count from `log4` to
/// `log8` but spills registers (an 8-point complex butterfly is 16 vectors, over AVX2's 16
/// ymm), so it loses while the buffer is cache-resident and wins once each pass is a DRAM
/// round-trip. The threshold sits at the measured crossover. AVX-512 (32 registers, no
/// spill) would want a lower one.
pub const RADIX8_THRESHOLD: usize = 1 << 18;

/// The planner's radix schedule for a power-of-two length.
///
/// Radix-4 is the workhorse ([`schedule_radix4`]); above [`RADIX8_THRESHOLD`] it switches
/// to radix-8 stages, which trade register spills for fewer memory passes and only pay off
/// once the transform is DRAM-bound.
#[must_use]
pub fn schedule_pow2(len: usize) -> Vec<Radix> {
    if len >= RADIX8_THRESHOLD {
        schedule_radix8(len)
    } else {
        schedule_radix4(len)
    }
}

/// A radix-8-dominant schedule: `q` radix-8 stages for `k = 3*q + r` bits, with an
/// `r in {0, 1, 2}` fixup (none / radix-2 / radix-4) placed **first** so the radix-8
/// workhorse stages run at the larger strides.
#[must_use]
pub fn schedule_radix8(len: usize) -> Vec<Radix> {
    assert!(
        len.is_power_of_two(),
        "power-of-two schedules require a power-of-two length, got {len}"
    );

    let k = len.trailing_zeros() as usize;

    let mut schedule = Vec::with_capacity(k.div_ceil(3) + 1);

    match k % 3 {
        1 => schedule.push(Radix::Radix2),
        2 => schedule.push(Radix::Radix4),
        _ => {}
    }

    for _ in 0..k / 3 {
        schedule.push(Radix::Radix8);
    }

    schedule
}

/// The radix-4-dominant schedule, used below [`RADIX8_THRESHOLD`].
///
/// An odd `log2` is absorbed by making the **last** stage radix-8 instead of adding a
/// radix-2 stage: the last stage is twiddle-free (see [`StageSink`]), so a radix-8 there
/// needs only its 16 data registers, and the transform makes one memory pass fewer.
/// `N = 2` is the one length that keeps a radix-2 stage.
#[must_use]
pub fn schedule_radix4(len: usize) -> Vec<Radix> {
    assert!(
        len.is_power_of_two(),
        "power-of-two schedules require a power-of-two length, got {len}"
    );

    let k = len.trailing_zeros() as usize;

    if k == 1 {
        return alloc::vec![Radix::Radix2];
    }

    let fours = if k.is_multiple_of(2) { k / 2 } else { (k - 3) / 2 };

    let mut schedule = alloc::vec![Radix::Radix4; fours];

    if !k.is_multiple_of(2) {
        schedule.push(Radix::Radix8);
    }

    schedule
}

/// Split `len` into `(2^a, odd stages)`: 3s, 5s, 7s, then primes up to [`Radix::MAX_PRIME`], or
/// `None` if it has a prime factor above that.
#[must_use]
pub fn odd_factors(len: usize) -> Option<(usize, Vec<Radix>)> {
    odd_factors_max(len, Radix::MAX_PRIME)
}

/// [`odd_factors`] with generic prime stages only up to `max_prime` (at most
/// [`Radix::MAX_PRIME`], see [`crate::FftPolicyParameters::max_generic_prime`]).
#[must_use]
pub fn odd_factors_max(len: usize, max_prime: usize) -> Option<(usize, Vec<Radix>)> {
    if len == 0 {
        return None;
    }

    let pow2 = 1usize << len.trailing_zeros();
    let mut rest = len / pow2;
    let mut odd = Vec::new();

    for (p, radix) in [(3, Radix::Radix3), (5, Radix::Radix5), (7, Radix::Radix7)] {
        while rest.is_multiple_of(p) {
            odd.push(radix);
            rest /= p;
        }
    }

    // Larger primes, up to `MAX_PRIME`, as generic prime stages (ascending, so the largest
    // lands on the twiddle-free last stage).
    let mut p = 11;
    while PRIME_STAGES && rest > 1 && p <= max_prime.min(Radix::MAX_PRIME) {
        while rest.is_multiple_of(p) {
            odd.push(Radix::Prime(p as u8));
            rest /= p;
        }
        p += 2;
    }

    (rest == 1).then_some((pow2, odd))
}

/// Whether [`schedule_mixed`] can plan `len` (no prime factor above [`Radix::MAX_PRIME`]).
#[must_use]
pub fn is_smooth(len: usize) -> bool {
    odd_factors(len).is_some()
}

/// [`is_smooth`] with generic prime stages only up to `max_prime`.
#[must_use]
pub fn is_smooth_max(len: usize, max_prime: usize) -> bool {
    odd_factors_max(len, max_prime).is_some()
}

/// The planner's radix schedule for `len` with no prime factor above [`Radix::MAX_PRIME`], or `None`.
///
/// The power-of-two part follows [`schedule_pow2`]. The odd stages go after it in ascending
/// radix, so the widest odd codelet lands on the last stage, which is twiddle-free. Below
/// [`RADIX8_THRESHOLD`] an odd `log2` puts a radix-8 stage last (see [`schedule_radix4`]).
/// That stage stays last, after the odd ones.
#[must_use]
pub fn schedule_mixed(len: usize) -> Option<Vec<Radix>> {
    schedule_mixed_max(len, Radix::MAX_PRIME)
}

/// [`schedule_mixed`] with generic prime stages only up to `max_prime`.
#[must_use]
pub fn schedule_mixed_max(len: usize, max_prime: usize) -> Option<Vec<Radix>> {
    let (pow2, odd) = odd_factors_max(len, max_prime)?;

    if odd.is_empty() {
        return Some(if pow2 == 1 { Vec::new() } else { schedule_pow2(pow2) });
    }

    let mut schedule = if pow2 == 1 { Vec::new() } else { schedule_pow2(pow2) };

    let tail = (pow2 < RADIX8_THRESHOLD && schedule.last() == Some(&Radix::Radix8)).then(|| schedule.pop());

    schedule.extend(odd);

    if let Some(Some(r8)) = tail {
        schedule.push(r8);
    }

    Some(schedule)
}

/// An all-radix-2 schedule. Kept for the differential tests, which check the radix-4
/// driver against it (two radix-2 stages must equal one radix-4 stage, bit-for-bit
/// modulo FMA rounding).
#[must_use]
pub fn schedule_radix2(len: usize) -> Vec<Radix> {
    assert!(
        len.is_power_of_two(),
        "radix-2 schedules require a power-of-two length, got {len}"
    );

    alloc::vec![Radix::Radix2; len.trailing_zeros() as usize]
}
