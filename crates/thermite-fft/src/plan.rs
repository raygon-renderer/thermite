//! The plan (size -> schedule + twiddles), and the executor (the one dispatch
//! crossing).
//!
//! # A plan is inert data
//!
//! A planner that composes algorithms as trait objects (`Arc<dyn Fft<T>>`) has to bake
//! the ISA into the concrete types at plan time: without an ISA-generic source there is
//! nowhere else to put the backend choice.
//!
//! This crate does the opposite, and it is the reason to write it at all:
//!
//! * A [`Plan`] is a [`Node`] tree plus twiddle tables. No trait objects, no
//!   vtables, no backend baked in.
//! * `execute` crosses the dispatch boundary **once**, at the top. Everything below
//!   it (including a Bluestein plan calling into its inner Stockham plan) is
//!   ordinary generic recursion inside one `target_feature` context, so leaf
//!   codelets inline into stage loops and the backend match folds away at
//!   monomorphization.
//! * Because nothing below the boundary names a `Simd` associated type, the same
//!   tree also executes at `Complex<Dual<..>>` and `Complex<Compensated<..>>`
//!   through a plain-generic entry point, which a `dyn Fft` design cannot express
//!   at all.
//!
//! # Policies
//!
//! A [`Plan`] is a [`PlanCore`] (the data) plus its [`FftPolicy`] as a type. The executors
//! read the core and take the policy's codegen choices as const parameters (`U`: generated
//! bodies, `T`: two-level twiddles, `D`: denormal flushing). Each public entry picks them with
//! `codegen_switch!`: [`DefaultFft`] through a non-generic `*_default` function, so its
//! executors compile once in this crate, any other policy through `*_any::<U, T, D>`,
//! instantiated where that policy is used.

use alloc::boxed::Box;
use core::marker::PhantomData;
use core::ops::Deref;

use thermite::prelude::*;
use thermite::simd::{NativeSimd, Simd};
use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use crate::algorithm::stockham::{
    NoPost, NoTrace, RealElement, ScalePost, TwoLevelRef, schedule_mixed_max, stockham_body, stockham_body_tl,
};
use crate::algorithm::single::{lane0_f32, lane0_f64};
use crate::buffers::{AlignedComplex, LaneMajor};
use crate::common::{Radix, fft_error, validate};
use crate::policy::{DefaultFft, FftPolicy, PlanGen, codegen_switch, denormal_guard, flush_switch};
use crate::{Direction, FftReal, InputPolicy, Normalization, twiddles};

/// One node of a plan tree.
///
/// Sub-plans are owned `Box<Node>`, not trait objects: a Rader plan holds the plan
/// for its length-`N - 1` convolution, a Bluestein plan holds the plan for its
/// padded power-of-two convolution, and both are walked by the same generic
/// executor without leaving the caller's dispatch context.
#[derive(Debug)]
pub enum Node<E: FftReal> {
    /// A Stockham autosort chain: `schedule` stages down to length 1.
    ///
    /// `twiddles` holds every stage's factors in consumption order, one contiguous
    /// block per stage. The driver walks it with a sliding window (see
    /// `twiddles::build_stockham`).
    Stockham {
        /// Transform length.
        len: usize,
        /// Radix per stage, outermost first.
        schedule: Box<[Radix]>,
        /// All stages' twiddles, packed. With `two_level`, only the stages it does not cover.
        twiddles: Box<[Complex<E>]>,
        /// The low-memory tables ([`crate::twiddles::TwiddleStorage::Compact`]), or `None`.
        two_level: Option<Box<crate::twiddles::TwoLevel<E>>>,
        /// The large-`N` two-pass form [`Plan::execute_batched`] takes from
        /// `LaneMajorTwoPass::min_bytes` per group, or `None`.
        /// Only for flat twiddles.
        two_pass: Option<Box<crate::algorithm::twopass::LaneMajorTwoPass<E>>>,
        /// The straight-line planar body's constants (`small_planar`) for lengths it
        /// covers: a batched execute then runs one whole-transform body instead of the stages.
        /// Only for flat twiddles.
        small: Option<Box<[E]>>,
    },
    /// Bluestein's chirp-z: any length, as a cyclic convolution of a smooth length `M`.
    /// Planned for lengths with a prime factor above `Radix::MAX_PRIME`.
    Bluestein(Box<crate::algorithm::bluestein::Bluestein<E>>),
    /// Rader's algorithm: a prime length as a cyclic convolution of length `N - 1`. Planned
    /// for primes above `Radix::MAX_PRIME` whose `N - 1` is smooth.
    Rader(Box<crate::algorithm::rader::Rader<E>>),
}

impl<E: FftReal> Node<E> {
    /// The transform length this node computes.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Node::Stockham { len, .. } => *len,
            Node::Bluestein(bp) => bp.len,
            Node::Rader(rp) => rp.len,
        }
    }

    /// Whether this node computes a zero-length transform.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Blocks of scratch this node needs (see [`PlanCore::scratch_blocks`]).
    #[inline(always)]
    #[must_use]
    pub fn scratch_blocks(&self) -> usize {
        match self {
            Node::Stockham { len, two_pass: None, .. } => *len,
            Node::Stockham { len, two_pass: Some(tp), .. } => *len + tp.extra_blocks(),
            Node::Bluestein(bp) => bp.scratch_len(),
            Node::Rader(rp) => rp.scratch_len(),
        }
    }
}

/// A planned transform: what to do, in what order, with which twiddles.
///
/// Built once, executed many times. Plan-time work is amortized away, so it is done
/// at reference precision without apology. `P` is the [`FftPolicy`] it was planned and
/// runs under. The data lives in a [`PlanCore`], which the plan derefs to.
#[derive(Debug)]
pub struct Plan<E: FftReal, P: FftPolicy = DefaultFft> {
    core: PlanCore<E>,
    policy: PhantomData<fn() -> P>,
}

/// A [`Plan`]'s data, without its policy type.
///
/// The executors read this, so their [`DefaultFft`] copies compile once whatever the policy.
/// The policy's codegen choices are their const parameters instead. Inner plans (of single,
/// real and N-D plans) are stored as cores and run under their owner's policy.
#[derive(Debug)]
pub struct PlanCore<E: FftReal> {
    /// The algorithm tree. Private to the crate: the executors index without bounds checks by
    /// its lengths and tables.
    pub(crate) root: Node<E>,
    /// Forward or inverse. Baked into the twiddles' sign.
    pub(crate) direction: Direction,
    /// Scaling applied after the transform.
    pub(crate) normalization: Normalization,
    /// What [`Plan::execute_batched_to_destroying`] may do with its input. Sets
    /// [`PlanCore::destroying_scratch_blocks`].
    pub(crate) input: InputPolicy,
}

/// `plan`'s algorithm tree, for this crate's tests and benches.
pub const fn root_of<E: FftReal>(plan: &PlanCore<E>) -> &Node<E> {
    &plan.root
}

/// The mutable form of [`root_of`].
///
/// # Safety
///
/// The tree must stay one the planner could have built: every length and table is trusted.
pub unsafe fn root_of_mut<E: FftReal, P: FftPolicy>(plan: &mut Plan<E, P>) -> &mut Node<E> {
    &mut plan.core.root
}

/// A preserving, unnormalized plan of a hand-built `root`, for this crate's tests and benches.
///
/// # Safety
///
/// As [`root_of_mut`].
#[must_use]
pub const unsafe fn plan_of<E: FftReal, P: FftPolicy>(root: Node<E>, direction: Direction) -> Plan<E, P> {
    Plan::from_root(root, direction)
}

impl<E: FftReal, P: FftPolicy> Deref for Plan<E, P> {
    type Target = PlanCore<E>;

    #[inline(always)]
    fn deref(&self) -> &PlanCore<E> {
        &self.core
    }
}

impl<E: FftReal, P: FftPolicy> Plan<E, P> {
    /// A preserving, unnormalized plan of `root`.
    pub(crate) const fn from_root(root: Node<E>, direction: Direction) -> Self {
        Self::from_core(PlanCore::from_root(root, direction))
    }

    /// `core` as a plan under `P`.
    pub(crate) const fn from_core(core: PlanCore<E>) -> Self {
        Self { core, policy: PhantomData }
    }

    /// This plan's data, for an inner plan held by a plan of another kind.
    pub(crate) fn into_core(self) -> PlanCore<E> {
        self.core
    }

    /// Choose the normalization applied after the transform.
    #[must_use]
    pub fn with_normalization(mut self, normalization: Normalization) -> Self {
        self.core.normalization = normalization;
        self
    }

    /// The transform length, in bins.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.core.len()
    }

    /// Whether this plan computes a zero-length transform. (It never does.)
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.core.is_empty()
    }

    /// Forward or inverse.
    #[inline(always)]
    #[must_use]
    pub const fn direction(&self) -> Direction {
        self.core.direction
    }

    /// The normalization applied after the transform.
    #[inline(always)]
    #[must_use]
    pub const fn normalization(&self) -> Normalization {
        self.core.normalization
    }

    /// What [`Self::execute_batched_to_destroying`] may do with its input.
    #[inline(always)]
    #[must_use]
    pub const fn input(&self) -> InputPolicy {
        self.core.input
    }

    /// The factor the normalization multiplies by, or `None` for no scaling.
    #[inline(always)]
    #[must_use]
    pub fn scale(&self) -> Option<f64> {
        self.core.scale()
    }

    /// Blocks of `C` the vector API ([`execute_generic`]) needs as scratch, at any block width.
    #[inline(always)]
    #[must_use]
    pub fn scratch_blocks(&self) -> usize {
        self.core.scratch_blocks()
    }
}

impl<E: FftReal> PlanCore<E> {
    /// A preserving, unnormalized plan of `root`.
    pub(crate) const fn from_root(root: Node<E>, direction: Direction) -> Self {
        Self {
            root,
            direction,
            normalization: Normalization::None,
            input: InputPolicy::Preserve,
        }
    }

    /// The transform length, in bins.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.root.len()
    }

    /// Whether this plan computes a zero-length transform.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Blocks of scratch one group of transforms needs in the in-place and preserving entry
    /// points: [`execute_generic`] takes a `scratch` of at least this many. The transform length
    /// for a Stockham plan. More for a Bluestein plan, which runs a longer convolution, and for
    /// a large plan with a two-pass form.
    #[inline(always)]
    #[must_use]
    pub fn scratch_blocks(&self) -> usize {
        self.root.scratch_blocks()
    }

    /// Blocks of scratch one group needs in [`Plan::execute_batched_to_destroying`]: for a
    /// [`InputPolicy::Destroy`] Stockham plan, which keeps its intermediates in the input, only
    /// a large plan's two-pass strips (none without a two-pass form). Otherwise
    /// [`Self::scratch_blocks`].
    #[inline(always)]
    #[must_use]
    pub fn destroying_scratch_blocks(&self) -> usize {
        match (&self.root, self.input) {
            (Node::Stockham { two_pass, .. }, InputPolicy::Destroy) => two_pass.as_ref().map_or(0, |tp| tp.extra_blocks()),
            _ => self.root.scratch_blocks(),
        }
    }

    /// The two-pass form a batched execute takes at `block_bytes` per block, if any.
    #[inline(always)]
    pub(crate) fn lane_major_at(&self, block_bytes: usize) -> Option<&crate::algorithm::twopass::LaneMajorTwoPass<E>> {
        match &self.root {
            Node::Stockham { len, two_pass: Some(tp), .. } if len * block_bytes >= tp.min_bytes => Some(tp),
            _ => None,
        }
    }

    /// Whether a batched execute of this plan at `lanes` lanes runs the in-place two-pass form.
    #[doc(hidden)]
    #[must_use]
    pub fn __uses_batched_in_place(&self, lanes: usize) -> bool {
        let bytes = lanes * 2 * size_of::<E>();
        self.lane_major_at(bytes).is_some_and(|tp| tp.in_place_at(self.len() * bytes))
    }

    /// Whether a batched execute of this plan runs a straight-line planar body.
    #[doc(hidden)]
    #[must_use]
    pub fn __uses_small_body(&self) -> bool {
        matches!(&self.root, Node::Stockham { small: Some(_), .. })
    }

    /// Whether a batched execute of this plan at `lanes` lanes runs the two-pass form.
    #[doc(hidden)]
    #[must_use]
    pub fn __uses_batched_two_pass(&self, lanes: usize) -> bool {
        self.lane_major_at(lanes * 2 * size_of::<E>()).is_some()
    }

    /// The factor the normalization multiplies by, or `None` for no scaling.
    ///
    /// For a power-of-two `N`, `1/N` is exact, so `Unitary` only adjusts exponents.
    /// `Symmetric` is exact only when `log2(N)` is even, otherwise it rounds once.
    #[must_use]
    pub fn scale(&self) -> Option<f64> {
        match self.normalization {
            Normalization::None => None,
            norm => Some(normalization_scale(norm, self.len())),
        }
    }
}

impl<E: FftReal, P: FftPolicy> Plan<E, P> {
    /// This plan with its batched two-pass form forced on at every size (`true`) or removed
    /// (`false`), for benches and tests. A plan without a flat Stockham root is unchanged.
    #[doc(hidden)]
    #[must_use]
    pub fn __with_batched_two_pass(mut self, on: bool) -> Self {
        if let Node::Stockham {
            len,
            two_level: None,
            two_pass,
            ..
        } = &mut self.core.root
        {
            *two_pass = if on {
                crate::algorithm::twopass::LaneMajorTwoPass::new(*len, self.core.direction).map(|mut tp| {
                    tp.min_bytes = 0;
                    Box::new(tp)
                })
            } else {
                None
            };
        }
        self
    }

    /// This plan with its batched two-pass form (if any) forced in place at every size
    /// (`true`, where the split allows it) or out of place (`false`), for benches and tests.
    #[doc(hidden)]
    #[must_use]
    pub fn __with_batched_in_place(mut self, on: bool) -> Self {
        if let Node::Stockham { two_pass: Some(tp), .. } = &mut self.core.root {
            tp.in_place_below = if on { usize::MAX } else { 0 };
        }
        self
    }

    /// This plan with its straight-line planar body removed (`false`) or restored (`true`, where
    /// one exists), for benches and tests. A plan without a flat Stockham root is unchanged.
    #[doc(hidden)]
    #[must_use]
    pub fn __with_small_body(mut self, on: bool) -> Self {
        if let Node::Stockham {
            len,
            two_level: None,
            small,
            ..
        } = &mut self.core.root
        {
            *small = (on && crate::small_planar::planar_covers(*len))
                .then(|| crate::small_planar::build_planar_table::<E>(*len, self.core.direction));
        }
        self
    }
}

/// A planned single transform of one signal.
///
/// Specialized to this machine's lane count (the prologue twiddle layout depends on it),
/// so it is produced by [`Planner::plan_single`] rather than constructed directly.
#[derive(Debug)]
pub struct SinglePlan<E: FftReal, P: FftPolicy = DefaultFft> {
    parts: crate::algorithm::single::SingleParts<E>,
    direction: Direction,
    /// The in-register codelet entry for this size and backend, resolved once at plan time,
    /// so a small transform pays neither a match on its size nor the ISA match on each call.
    small: Option<SmallCodeletFn<E>>,
    /// The two-phase mixed-radix codelet entry, resolved the same way.
    mixed: Option<MixedCodeletFn<E>>,
    /// The two pass entries of a small two-pass plan, resolved the same way.
    two: Option<(TwoPassFn<E>, TwoPassFn<E>)>,
    /// The many-signal entry of a small plan (`crate::small::run_many`), when this width has one.
    small_many: Option<SmallCodeletFn<E>>,
    /// Scaling applied after the transform.
    normalization: Normalization,
    /// What [`SinglePlan::execute_to_destroying`] may do with its input.
    input: InputPolicy,
    /// Each of the two working buffers [`SinglePlan::execute_to_destroying`] needs:
    /// `parts.scratch_len`, or less for a destroying two-pass.
    destroy_half: usize,
    policy: PhantomData<fn() -> P>,
}

/// A [`SinglePlan`]'s plan-time entry points ([`SmallCodeletFn`] and friends).
struct SingleEntries<E: FftReal> {
    small: Option<SmallCodeletFn<E>>,
    mixed: Option<MixedCodeletFn<E>>,
    two: Option<(TwoPassFn<E>, TwoPassFn<E>)>,
    small_many: Option<SmallCodeletFn<E>>,
}

impl<E: FftReal> SingleEntries<E> {
    const NONE: Self = Self {
        small: None,
        mixed: None,
        two: None,
        small_many: None,
    };
}

/// The [`SinglePlan::execute`] length panic, out of line so the hot path holds no formatting setup.
#[cold]
#[inline(never)]
#[track_caller]
fn single_len_mismatch(n: usize, scratch_len: usize, input: usize, output: usize, scratch: usize) -> ! {
    panic!(
        "single transform input and output must hold {n} complex values and scratch at least {scratch_len}, got input {input}, output {output}, scratch {scratch}"
    );
}

/// A scratch buffer shorter than the `need` an entry point takes.
#[cold]
#[inline(never)]
#[track_caller]
fn scratch_short(need: usize, got: usize) -> ! {
    panic!("scratch must hold at least {need} complex values, got {got}");
}

/// A [`LaneMajor`] buffer laid out for another plan or machine.
#[cold]
#[inline(never)]
#[track_caller]
fn lane_major_mismatch(bins: usize, lanes: usize, got_bins: usize, got_lanes: usize) -> ! {
    panic!(
        "lane-major buffer must be laid out for {bins} bins at {lanes} lanes (the plan's `make_buffer`), got {got_bins} bins at {got_lanes} lanes"
    );
}

/// Entry point of one in-register codelet: the plan data, the source and destination AoS
/// signals (`len` values, whole signals, equal or disjoint), the direction. Crate-private, like
/// the other raw-pointer entries: callers guarantee both hold `len` values.
type SmallCodeletFn<E> =
    fn(&crate::algorithm::single::CodeletData<E>, *const Complex<E>, *mut Complex<E>, usize, Direction);

/// Entry point of one pass of a small two-pass plan: the plan, the source, the destination.
type TwoPassFn<E> = fn(&crate::small::TwoPassSmall<E>, &[Complex<E>], &mut [Complex<E>]);

/// The plan-time entry point `$f::<S, $n, D>` (of type `$T`) for this machine's backend `S`,
/// where `D` (denormal flushing) is the calling function's const parameter.
macro_rules! entry {
    ($T:ty, [$($f:tt)*], $n:literal) => {
        thermite::dispatch_dyn!(for<S> <const D: bool> || -> $T { $($f)*::<S, $n, D> })
    };
}

/// The plan-time entry point of a two-pass pass function `$f` for radix `$r`.
macro_rules! two_pass_entry {
    ($E:ty, $f:ident, $r:expr) => {
        match $r {
            4 => entry!(TwoPassFn<$E>, [$f], 4),
            5 => entry!(TwoPassFn<$E>, [$f], 5),
            6 => entry!(TwoPassFn<$E>, [$f], 6),
            7 => entry!(TwoPassFn<$E>, [$f], 7),
            8 => entry!(TwoPassFn<$E>, [$f], 8),
            9 => entry!(TwoPassFn<$E>, [$f], 9),
            10 => entry!(TwoPassFn<$E>, [$f], 10),
            11 => entry!(TwoPassFn<$E>, [$f], 11),
            12 => entry!(TwoPassFn<$E>, [$f], 12),
            13 => entry!(TwoPassFn<$E>, [$f], 13),
            15 => entry!(TwoPassFn<$E>, [$f], 15),
            16 => entry!(TwoPassFn<$E>, [$f], 16),
            18 => entry!(TwoPassFn<$E>, [$f], 18),
            20 => entry!(TwoPassFn<$E>, [$f], 20),
            r => unreachable!("no two-pass radix {r}"),
        }
    };
}

/// Entry point of one two-phase codelet: as [`SmallCodeletFn`], with `work` as scratch.
type MixedCodeletFn<E> = fn(
    &crate::algorithm::single::CodeletData<E>,
    *const Complex<E>,
    *mut Complex<E>,
    usize,
    &mut [Complex<E>],
    Direction,
);

/// Builds [`Plan`]s.
///
/// The `plan_*` constructors build a fresh plan per call. The `cached_*` forms (such as
/// [`Planner::cached_plan`]) memoize `Arc`-shared plans in the planner, so code that keeps one
/// planner around pays plan construction once per key.
///
/// `P` is the [`FftPolicy`] every plan it builds is planned and runs under. Each policy has
/// its own planner type, so its cache never mixes policies. `Planner::<E>::new()` is the
/// [`DefaultFft`] planner. For another, [`Planner::<E>::with_policy::<P>()`](Planner::with_policy).
#[derive(Debug, Clone)]
pub struct Planner<E: FftReal, P: FftPolicy = DefaultFft> {
    pub(crate) cache: crate::cache::PlanCache<E, P>,
    /// The input policy of the [`Plan`]s and [`SinglePlan`]s this planner builds. Part of the
    /// cache key.
    pub(crate) input: InputPolicy,
}

impl<E: FftReal, P: FftPolicy> Default for Planner<E, P> {
    fn default() -> Self {
        Self::for_policy()
    }
}

impl<E: FftReal> Planner<E> {
    /// A new [`DefaultFft`] planner with an empty cache. Allocates nothing.
    #[must_use]
    pub const fn new() -> Self {
        Self::for_policy()
    }

    /// A new planner for the policy `P`, with an empty cache and `P`'s default
    /// [`InputPolicy`]. Allocates nothing.
    #[must_use]
    pub const fn with_policy<P: FftPolicy>() -> Planner<E, P> {
        Planner::for_policy()
    }
}

impl<E: FftReal, P: FftPolicy> Planner<E, P> {
    /// [`Planner::with_policy`] for `P` itself.
    pub(crate) const fn for_policy() -> Self {
        Self {
            cache: crate::cache::PlanCache::new(),
            input: P::PARAMS.input,
        }
    }

    /// The plan-time view of `P`.
    #[inline(always)]
    pub(crate) const fn plan_gen() -> PlanGen<E> {
        PlanGen::of::<P>()
    }

    /// Choose the [`InputPolicy`] of the [`Plan`]s and [`SinglePlan`]s this planner builds
    /// (default: `P`'s, [`InputPolicy::Preserve`] for the built-in policies). Real and N-D
    /// plans are unaffected: their inner plans gain nothing from it.
    #[must_use]
    pub fn with_input(mut self, input: InputPolicy) -> Self {
        self.input = input;
        self
    }

    /// The input policy of the plans this planner builds.
    #[must_use]
    pub fn input(&self) -> InputPolicy {
        self.input
    }

    /// Plan a forward transform of `len` bins.
    ///
    /// # Panics
    ///
    /// Panics if `len` is zero.
    #[must_use]
    pub fn plan_forward(&self, len: usize) -> Plan<E, P> {
        self.plan(len, Direction::Forward)
    }

    /// Plan an inverse transform of `len` bins. Unnormalized by default.
    ///
    /// # Panics
    ///
    /// Panics if `len` is zero.
    #[must_use]
    pub fn plan_inverse(&self, len: usize) -> Plan<E, P> {
        self.plan(len, Direction::Inverse)
    }

    /// Plan a transform of `len` bins in either direction.
    ///
    /// `N` with no prime factor above [`FftPolicyParameters::max_generic_prime`](crate::FftPolicyParameters)
    /// becomes one mixed-radix Stockham chain, any other `N` a Rader or Bluestein convolution
    /// over a smooth length.
    ///
    /// # Panics
    ///
    /// Panics if `len` is zero.
    #[must_use]
    pub fn plan(&self, len: usize, direction: Direction) -> Plan<E, P> {
        let mut p = self.plan_preserving(len, direction);
        p.core.input = self.input;

        // The cross-twiddle table is `N` entries, so compact plans stay flat.
        let g = Self::plan_gen();
        if !g.compact
            && let Node::Stockham { two_pass, .. } = &mut p.core.root
        {
            *two_pass = crate::algorithm::twopass::LaneMajorTwoPass::for_plan_with(len, direction, &g).map(Box::new);
        }
        p
    }

    /// [`Self::plan`] with [`InputPolicy::Preserve`] and no batched two-pass form, for the inner
    /// plans of other kinds.
    pub(crate) fn plan_preserving(&self, len: usize, direction: Direction) -> Plan<E, P> {
        let g = Self::plan_gen();
        let policy = g.compact.then_some(twiddles::TwoLevelPolicy::All);

        Plan::from_root(node_with(len, direction, policy, &g), direction)
    }

    /// How plans from this planner store their twiddles: `P`'s
    /// [`FftPolicyParameters::twiddles`](crate::FftPolicyParameters).
    #[must_use]
    pub fn twiddle_storage(&self) -> twiddles::TwiddleStorage {
        P::PARAMS.twiddles
    }

    /// [`Self::plan`] with the stages `policy` selects reading two-level twiddle tables.
    /// The experiment's entry point. [`TwiddleStorage::Compact`](crate::twiddles::TwiddleStorage)
    /// is `TwoLevelPolicy::All`.
    ///
    /// # Panics
    ///
    /// Panics if `len` is zero, or unless `P` stores [`TwiddleStorage::Compact`](crate::twiddles::TwiddleStorage)
    /// twiddles (only its executors read two-level tables).
    #[doc(hidden)]
    #[must_use]
    pub fn plan_two_level(&self, len: usize, direction: Direction, policy: twiddles::TwoLevelPolicy) -> Plan<E, P> {
        assert!(
            crate::policy::compact::<P>(),
            "two-level plans run under a policy with compact twiddles (e.g. CompactFft)"
        );
        let mut p = Plan::from_root(node_with(len, direction, Some(policy), &Self::plan_gen()), direction);
        p.core.input = self.input;
        p
    }
}

/// A plan tree for `len` under `g`'s policy, with two-level twiddles for the stages `policy`
/// selects. Not generic over the policy, so it compiles once per element type. It carries no
/// batched two-pass form: only [`Plan::execute_batched`] runs one, so [`Planner::plan`] adds it.
pub(crate) fn node_with<E: FftReal>(
    len: usize,
    direction: Direction,
    policy: Option<twiddles::TwoLevelPolicy>,
    g: &PlanGen<E>,
) -> Node<E> {
    assert!(len > 0, "cannot plan a zero-length transform");

    match schedule_mixed_max(len, g.max_prime) {
        Some(schedule) => {
            let (twiddles, two_level) = match policy {
                None => (twiddles::build_stockham_with::<E>(len, &schedule, direction, g), None),
                Some(policy) => twiddles::build_two_level_with::<E>(len, &schedule, direction, policy, g),
            };

            let small = (g.unroll && policy.is_none() && crate::small_planar::planar_covers(len))
                .then(|| crate::small_planar::build_planar_table::<E>(len, direction));

            Node::Stockham {
                len,
                schedule: schedule.into_boxed_slice(),
                twiddles,
                two_level: two_level.map(Box::new),
                two_pass: None,
                small,
            }
        }
        None if crate::algorithm::rader::applies_max(len, g.max_prime) => {
            Node::Rader(Box::new(crate::algorithm::rader::Rader::new_with(len, direction, g)))
        }
        None => Node::Bluestein(Box::new(crate::algorithm::bluestein::Bluestein::new_with(len, direction, g))),
    }
}

/// Execute a plan over `[C]` blocks, generic over any complex vector type.
///
/// This is the plain-generic entry point: it names no `Simd` associated type, so it
/// instantiates at `Complex<Vector<..>>` (as [`Plan::execute_batched`] does)
/// _and_ at `Complex<Dual<..>>` / `Complex<Compensated<..>>`, which is
/// exactly the thing a `dyn Fft` design cannot do.
///
/// The result is always in `data` (`plan.len()` blocks), and `scratch` (at least
/// [`Plan::scratch_blocks`] blocks) is clobbered. Any normalization is applied inside the last
/// stage, not as a pass of its own.
///
/// `#[inline(always)]`: called from inside a `#[dispatch]` function, so it must
/// inherit the caller's `target_feature` context.
///
/// # Panics
///
/// Panics if `data` is not `plan.len()` blocks or `scratch` is short.
#[inline(always)]
pub fn execute_generic<C: ComplexVector>(plan: &Plan<RealElement<C>>, data: &mut [C], scratch: &mut [C])
where
    RealElement<C>: FftReal,
{
    execute_core::<C, true, false>(plan, data, scratch);
}

/// [`execute_generic`] for a plan of any policy `P`: runs `P`'s executor (its unrolling and
/// twiddle storage). Denormals are the caller's: this runs inside the caller's dispatch.
///
/// # Panics
///
/// As [`execute_generic`].
#[inline(always)]
pub fn execute_generic_p<C: ComplexVector, P: FftPolicy>(plan: &Plan<RealElement<C>, P>, data: &mut [C], scratch: &mut [C])
where
    RealElement<C>: FftReal,
{
    thermite::const_match! { (crate::policy::unrolled::<P>(), crate::policy::compact::<P>());
        (true, true) => execute_core::<C, true, true>(plan, data, scratch),
        (true, false) => execute_core::<C, true, false>(plan, data, scratch),
        (false, true) => execute_core::<C, false, true>(plan, data, scratch),
        _ => execute_core::<C, false, false>(plan, data, scratch),
    }
}

/// The buffer lengths (in blocks) `execute_core` accepts, as an error. `unrolled` is the `U` the
/// call runs with.
#[inline(always)]
fn check_generic<C: ComplexVector>(
    plan: &PlanCore<RealElement<C>>,
    data: usize,
    scratch: usize,
    unrolled: bool,
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    use crate::ExecuteError;

    let len = plan.len();
    // The straight-line body never touches the scratch.
    let small = unrolled
        && size_of::<C>() == 2 * C::LANES * size_of::<RealElement<C>>()
        && matches!(&plan.root, Node::Stockham { small: Some(_), .. });

    if data != len {
        return Err(ExecuteError::Input { expected: len, found: data });
    }

    let needed = match &plan.root {
        _ if small => 0,
        Node::Stockham { .. } => len,
        _ => plan.scratch_blocks(),
    };
    if scratch < needed {
        return Err(ExecuteError::Scratch { needed, found: scratch });
    }
    Ok(())
}

/// [`execute_generic`], reporting a wrong buffer instead of panicking.
///
/// # Errors
///
/// If `data` is not `plan.len()` blocks, or `scratch` is shorter than the plan needs
/// ([`Plan::scratch_blocks`], or `plan.len()` for a Stockham plan; none for a small
/// straight-line plan). Nothing is written in that case.
#[inline(always)]
pub fn try_execute_generic<C: ComplexVector>(
    plan: &Plan<RealElement<C>>,
    data: &mut [C],
    scratch: &mut [C],
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    check_generic::<C>(plan, data.len(), scratch.len(), true)?;

    execute_generic::<C>(plan, data, scratch);
    Ok(())
}

/// [`execute_generic_p`], reporting a wrong buffer instead of panicking.
///
/// # Errors
///
/// As [`try_execute_generic`].
#[inline(always)]
pub fn try_execute_generic_p<C: ComplexVector, P: FftPolicy>(
    plan: &Plan<RealElement<C>, P>,
    data: &mut [C],
    scratch: &mut [C],
) -> Result<(), crate::ExecuteError>
where
    RealElement<C>: FftReal,
{
    check_generic::<C>(plan, data.len(), scratch.len(), crate::policy::unrolled::<P>())?;

    execute_generic_p::<C, P>(plan, data, scratch);
    Ok(())
}

/// [`execute_generic`] with the codegen choices as parameters: `U` runs the generated
/// straight-line bodies where they apply, `T` the two-level twiddle chains.
#[inline(always)]
pub(crate) fn execute_core<C: ComplexVector, const U: bool, const T: bool>(
    plan: &PlanCore<RealElement<C>>,
    data: &mut [C],
    scratch: &mut [C],
) where
    RealElement<C>: FftReal,
{
    // A _real_ scale, through `Mul<Self::Real>`: two multiplies per value, not the four of a
    // complex multiply.
    let scale = match plan.normalization {
        Normalization::None => None,
        norm => Some(C::Real::splat(element_scale::<RealElement<C>>(norm, plan.len()))),
    };

    // Small lengths: one straight-line body, no stage driver. Plain `Complex<V>` blocks only:
    // composite elements (`Dual`, `Compensated`) keep the stages rather than a second copy of
    // every body (lib build time).
    if const { U && size_of::<C>() == 2 * C::LANES * size_of::<RealElement<C>>() }
        && let Node::Stockham { len, small: Some(k), .. } = &plan.root
    {
        assert!(data.len() == *len, "FFT data must be exactly the plan's length in blocks");
        crate::small_planar::run_planar::<C>(*len, data, k, scale);
        return;
    }

    let out = data.as_mut_ptr();

    // A Stockham plan is one chain over `(data, scratch)`, a Bluestein plan is two chains over
    // the halves of `scratch` (see `bluestein`). Both run through this one loop, so the
    // stage kernels are stamped once per instantiation and only the last-stage variants
    // differ. The Bluestein trip count is opaque so LLVM does not unroll the passes apart.
    let zero = <C::Real as NumericVector>::ZERO;
    let (mut x0, mut sum) = (C::from_parts(zero, zero), C::from_parts(zero, zero));

    let (a, b, schedule, twiddles, dir, passes, two_level) = match &plan.root {
        Node::Stockham {
            schedule,
            twiddles,
            len,
            two_level,
            ..
        } => {
            let scratch = &mut scratch[..*len];
            (data, scratch, &**schedule, &**twiddles, plan.direction, 1, two_level.as_deref())
        }
        Node::Bluestein(bp) => {
            let (a, b) = crate::algorithm::bluestein::chirp_in::<C>(bp, data, scratch);
            (a, b, &*bp.schedule, &*bp.twiddles, Direction::Forward, core::hint::black_box(2usize), None)
        }
        Node::Rader(rp) => {
            let (a, b, first, total) = crate::algorithm::rader::gather_in::<C>(rp, data, scratch);
            (x0, sum) = (first, total);
            (a, b, &*rp.schedule, &*rp.twiddles, Direction::Forward, core::hint::black_box(2usize), None)
        }
    };

    let one = <C::Real as NumericVector>::ONE;

    let mut pass = 0;
    while pass < passes {
        // `if const`: a policy without compact twiddles never instantiates the two-level chain
        // (and none of its plans carries `two_level`).
        let last = if const { T }
            && let Some(tl) = two_level
        {
            stockham_body_tl::<C, U>(&mut *a, &mut *b, schedule, twiddles, TwoLevelRef::new(tl), dir)
        } else {
            stockham_body::<C, U>(&mut *a, &mut *b, schedule, twiddles, dir, &mut NoTrace)
        };

        // SAFETY: `a`/`b` are untouched since the body ran. The posts write the chain's own
        // `data` only at indices the last stage has read, and the Bluestein output sink writes
        // the caller's `data`, distinct from `scratch`.
        unsafe {
            match (&plan.root, pass, scale) {
                (Node::Bluestein(bp), 0, _) => last.into_data(bp.filter_post()),
                (Node::Bluestein(bp), _, scale) => {
                    let scale = match scale {
                        Some(s) => s,
                        None => one,
                    };
                    last.into_sink(&mut crate::algorithm::bluestein::chirp_out::<C>(bp, out, scale));
                }
                (Node::Rader(rp), 0, _) => {
                    last.into_data(crate::algorithm::bluestein::FilterConj(rp.filter.as_ptr()));
                }
                (Node::Rader(rp), _, scale) => {
                    let scale = match scale {
                        Some(s) => s,
                        None => one,
                    };
                    last.into_sink(&mut crate::algorithm::rader::RaderOut::<C> {
                        out,
                        scatter: rp.scatter.as_ptr(),
                        x0,
                        scale,
                    });
                    // X_0, the one bin the convolution does not produce.
                    out.write(sum * scale);
                }
                (_, _, None) => last.into_data(NoPost),
                (_, _, Some(s)) => last.into_data(ScalePost(s)),
            }
        }

        pass += 1;
    }
}

/// The dispatched entry of one straight-line small DFT of size `N` ([`crate::small`]), a
/// function of its own per size: the multi-complex body where [`crate::small::pair_complexes`]
/// picks one (`$x4` / `$x8` / `$x16` registers), else one complex per `$pair` register.
/// `impl_execute!` stamps it into several modules and resolves each size to one of them at plan
/// time: rustc puts every instance of a generic into its module's codegen unit, so one module
/// would compile all the large bodies on one thread.
macro_rules! small_entry {
    ($name:ident, $E:ty, $width:ident, $pair:ident, $x4:ident, $x8:ident, $x16:ident) => {
        #[thermite::dispatch(S)]
        pub(crate) fn $name<S: Simd, const N: usize, const D: bool>(
            cp: &crate::algorithm::single::CodeletData<$E>,
            src: *const Complex<$E>,
            dst: *mut Complex<$E>,
            len: usize,
            _dir: Direction,
        ) {
            let _guard = denormal_guard!(S, D);
            type P<S> = Vector<<S as Simd>::$pair>;
            type V4<S> = Vector<<S as Simd>::$x4>;
            type V8<S> = Vector<<S as Simd>::$x8>;
            type V16<S> = Vector<<S as Simd>::$x16>;

            // One signal, or several back to back. `Complex<E>` is two contiguous `E`.
            let (x, y) = (src.cast::<$E>(), dst.cast::<$E>());
            let count = len / N;

            // Bumped pointers, not `x + 2 N s`: an integer induction variable feeding every
            // address of the straight-line body makes IndVarSimplify walk all of them (build time).
            let (mut p, mut q) = (x, y);
            let mut s = 0;
            while s < count {
                // SAFETY (every arm): signal `s < count` is inside both buffers (per
                // `SmallCodeletFn`).

                // Never planned on a 1-lane backend (`small_supported`), so its emulated copy is
                // not built.
                thermite::const_match! {
                    crate::small::pair_complexes(N, <Vector<<S as NativeSimd>::$width> as GenericVector>::LANES);
                    _ if <Vector<<S as NativeSimd>::$width> as GenericVector>::LANES < 2 => {
                        unreachable!("no small DFT path on a 1-lane backend");
                    },
                    8 => {
                        unsafe { crate::small::run_pair8::<V16<S>, N>(p, q, &cp.tw_pair) };
                    },
                    4 => {
                        unsafe { crate::small::run_pair4::<V8<S>, N>(p, q, &cp.tw_pair) };
                    },
                    2 => {
                        unsafe { crate::small::run_pair2::<V4<S>, N>(p, q, &cp.tw_pair) };
                    },
                    _ => {
                        unsafe { crate::small::run_to::<P<S>, N>(p, q, &cp.tw_r) };
                    },
                }
                (p, q) = (p.wrapping_add(2 * N), q.wrapping_add(2 * N));
                s += 1;
            }
        }
    };
}

/// One two-phase mixed-radix codelet of size `N` (64..512, by family), separate from the
/// small ones so its spill-heavy frame does not land on their entry, and one dispatched fn per
/// size like `$run_codelet`. Stamped into two modules, like [`small_entry!`], so the largest
/// size compiles in a codegen unit of its own.
macro_rules! mixed_entry {
    ($name:ident, $E:ty, $width:ident, $narrow:ident) => {
        #[thermite::dispatch(S)]
        pub(crate) fn $name<S: Simd, const N: usize, const D: bool>(
            cp: &crate::algorithm::single::CodeletData<$E>,
            src: *const Complex<$E>,
            dst: *mut Complex<$E>,
            len: usize,
            work: &mut [Complex<$E>],
            dir: Direction,
        ) {
            let _guard = denormal_guard!(S, D);
            type FV<S> = Vector<<S as NativeSimd>::$width>;
            type NV<S> = Vector<<S as Simd>::$narrow>;

            let (x, y) = (src.cast::<$E>(), dst.cast::<$E>());
            let work = crate::buffers::scalars_mut(work);

            // One signal, or several back to back. Above 8 lanes the plan is at the narrow width
            // (as in `$run_codelet`). Bumped pointers, as in `small_entry!`.
            let (mut p, mut q) = (x, y);
            let mut s = 0;
            while s < len / N {
                // SAFETY: signal `s` is inside both buffers (per `MixedCodeletFn`), and `work` is a
                // distinct borrow.
                unsafe {
                    if const { <FV<S> as GenericVector>::LANES > 8 } {
                        crate::algorithm::single::run_mixed_n_to::<NV<S>, N>(cp, p, q, work, dir);
                    } else {
                        crate::algorithm::single::run_mixed_n_to::<FV<S>, N>(cp, p, q, work, dir);
                    }
                }
                (p, q) = (p.wrapping_add(2 * N), q.wrapping_add(2 * N));
                s += 1;
            }
        }
    };
}

/// Stamps the dispatched entry points for one real element type.
///
/// One `#[dispatch]` function and one `dispatch_dyn!` crossing per execute. The
/// block view (`as_blocks_mut`) happens _inside_ the dispatched function, because
/// the block type depends on the backend the dispatcher just chose.
macro_rules! impl_execute {
    (
        $E:ty,
        $width:ident,
        $run:ident,
        $run_single:ident,
        $run_codelet:ident,
        $run_mixed:ident,
        $run_aos:ident,
        $run_scale:ident,
        $lane0:ident,
        $narrow:ident,
        $narrow_lanes:literal,
        $run_small:ident,
        $pair:ident,
        $x4:ident,
        $x8:ident,
        $x16:ident,
        $run_two1:ident,
        $run_two2:ident,
        $run_small_many:ident
    ) => {
        // Each straight-line entry family sits in a module of its own (named like the fn, since the
        // namespaces differ): rustc assigns a generic's instances to its module's codegen unit,
        // and in `plan`'s they would all compile on one thread.
        use $run_small_many::$run_small_many;
        use $run_two1::$run_two1;
        use $run_two2::$run_two2;
        use $run_small::$run_small;
        use $run_single::$run_single;
        use $run_codelet::$run_codelet;
        use $run_mixed::$run_mixed;

        mod $run_small_many {
        use super::*;

        /// Many signals of one small DFT of size `N`, `LANES / 2` at a time
        /// ([`crate::small::run_many`]), on 256-bit registers.
        #[thermite::dispatch(S)]
        pub(super) fn $run_small_many<S: Simd, const N: usize, const D: bool>(
            cp: &crate::algorithm::single::CodeletData<$E>,
            src: *const Complex<$E>,
            dst: *mut Complex<$E>,
            len: usize,
            _dir: Direction,
        ) {
            let _guard = denormal_guard!(S, D);
            type V<S> = Vector<<S as NativeSimd>::$width>;
            type P<S> = Vector<<S as Simd>::$pair>;

            // Planned only at 256 bits (`small_many_supported`), so other widths build nothing.
            if const { <V<S> as GenericVector>::LANES * size_of::<$E>() != 32 } {
                unreachable!("the small batch path runs on 256-bit registers only")
            } else {
                // SAFETY: both hold `len` values, whole signals (per `SmallCodeletFn`).
                unsafe {
                    crate::small::run_many_to::<V<S>, P<S>, N>(src.cast(), dst.cast(), len / N, &cp.tw_i, &cp.tw_r)
                }
            }
        }
        }

        mod $run_two1 {
        use super::*;

        /// Pass 1 of a [`crate::small::TwoPassSmall`] plan with radix `R`, on 256-bit registers.
        #[thermite::dispatch(S)]
        pub(super) fn $run_two1<S: Simd, const R: usize, const D: bool>(
            tp: &crate::small::TwoPassSmall<$E>,
            src: &[Complex<$E>],
            dst: &mut [Complex<$E>],
        ) {
            let _guard = denormal_guard!(S, D);
            type V<S> = Vector<<S as NativeSimd>::$width>;

            // Planned only at 256 bits (`small_two_pass_supported`), so other widths build nothing.
            if const { <V<S> as GenericVector>::LANES * size_of::<$E>() != 32 } {
                unreachable!("the small two-pass path runs on 256-bit registers only")
            } else {
                crate::small::pass1::<V<S>, R>(tp, src, dst)
            }
        }
        }

        mod $run_two2 {
        use super::*;

        /// Pass 2 of a [`crate::small::TwoPassSmall`] plan with radix `R`.
        #[thermite::dispatch(S)]
        pub(super) fn $run_two2<S: Simd, const R: usize, const D: bool>(
            tp: &crate::small::TwoPassSmall<$E>,
            src: &[Complex<$E>],
            dst: &mut [Complex<$E>],
        ) {
            let _guard = denormal_guard!(S, D);
            type V<S> = Vector<<S as NativeSimd>::$width>;

            if const { <V<S> as GenericVector>::LANES * size_of::<$E>() != 32 } {
                unreachable!("the small two-pass path runs on 256-bit registers only")
            } else {
                crate::small::pass2::<V<S>, R>(tp, src, dst)
            }
        }
        }

        // Sizes up to 20 here, the larger bodies sharded over `a`, `b`, `c` (see `small_entry!`).
        mod $run_small {
            use super::*;
            small_entry!($run_small, $E, $width, $pair, $x4, $x8, $x16);

            pub(super) mod a {
                use super::*;
                small_entry!($run_small, $E, $width, $pair, $x4, $x8, $x16);
            }

            pub(super) mod b {
                use super::*;
                small_entry!($run_small, $E, $width, $pair, $x4, $x8, $x16);
            }

            pub(super) mod c {
                use super::*;
                small_entry!($run_small, $E, $width, $pair, $x4, $x8, $x16);
            }
        }

        /// The lane-major batch: `len` values (whole groups) from `src` to `dst` (equal for in
        /// place). The caller validated the lengths and `scratch` (`destroy`:
        /// [`PlanCore::destroying_scratch_blocks`] per lane, else [`PlanCore::scratch_blocks`]),
        /// that all three are `ALIGN`-aligned by construction ([`LaneMajor`](crate::LaneMajor),
        /// [`AlignedComplex`](crate::AlignedComplex)), and that `src` and `dst` are the same
        /// buffer or two distinct borrows, `src` writable with `destroy`.
        ///
        /// A small in-place plan goes straight to its body, everything else to the out-of-line
        /// chain, so the small call pays neither its frame nor its register saves.
        #[thermite::dispatch(S, outline)]
        fn $run<S: Simd, const U: bool, const T: bool, const D: bool>(
            plan: &PlanCore<$E>,
            src: *const Complex<$E>,
            dst: *mut Complex<$E>,
            len: usize,
            scratch: &mut [Complex<$E>],
            destroy: bool,
        ) {
            type C<S> = Complex<Vector<<S as NativeSimd>::$width>>;
            let _guard = denormal_guard!(S, D);

            if const { U }
                && let Node::Stockham { len: n, small: Some(k), .. } = &plan.root
                && core::ptr::eq(src, dst)
                && plan.lane_major_at(size_of::<C<S>>()).is_none()
            {
                let lanes = <C<S> as GenericVector>::LANES;
                assert!(
                    size_of::<C<S>>() == lanes * size_of::<Complex<$E>>() && len.is_multiple_of(lanes),
                    "batched buffers do not match the backend's blocks"
                );
                let scale = match plan.scale() {
                    None => None,
                    Some(f) => Some(<C<S> as ComplexVector>::Real::splat(<$E as FftReal>::from_f64(f))),
                };
                // SAFETY: `dst` holds `len / lanes` aligned blocks, and no other view of it is live.
                let data = unsafe { core::slice::from_raw_parts_mut(dst.cast::<C<S>>(), len / lanes) };
                crate::small_planar::run_planar::<C<S>>(*n, data, k, scale);
                return;
            }

            $run::chain::<S, U, T>(plan, src, dst, len, scratch, destroy)
        }

        mod $run {
        use super::*;

        /// [`$run`] for every plan but a small in-place one.
        #[thermite::dispatch(S, outline)]
        pub(super) fn chain<S: Simd, const U: bool, const T: bool>(
            plan: &PlanCore<$E>,
            src: *const Complex<$E>,
            dst: *mut Complex<$E>,
            len: usize,
            scratch: &mut [Complex<$E>],
            destroy: bool,
        ) {
            type C<S> = Complex<Vector<<S as NativeSimd>::$width>>;

            let lanes = <C<S> as GenericVector>::LANES;
            let blocks = len / lanes;
            assert!(
                size_of::<C<S>>() == lanes * size_of::<Complex<$E>>() && len.is_multiple_of(lanes),
                "batched buffers do not match the backend's blocks"
            );
            let (s, d) = (src.cast::<C<S>>(), dst.cast::<C<S>>());
            let out_of_place = !core::ptr::eq(src, dst);
            let destroy = destroy && out_of_place;

            // One group of LANES transforms per `len` blocks. Every group reuses the same
            // scratch, all inside this one dispatch.
            let n = plan.len();
            let scale = match plan.scale() {
                None => None,
                Some(f) => Some(<C<S> as ComplexVector>::Real::splat(<$E as FftReal>::from_f64(f))),
            };

            if let Some(tp) = plan.lane_major_at(size_of::<C<S>>()) {
                let scratch = crate::buffers::aligned_blocks_mut::<C<S>, $E>(scratch);
                let mut lo = 0;
                while lo < blocks {
                    // SAFETY: group `lo..lo + n` is inside both buffers (per the caller).
                    let (gs, gd) = unsafe { (s.add(lo), d.add(lo)) };
                    crate::algorithm::twopass::execute_lane_major_raw::<C<S>, U>(tp, gs, gd, &mut *scratch, destroy, scale);
                    lo += n;
                }
                return;
            }

            // Every other form runs in place on `dst`.
            if out_of_place {
                // SAFETY: both hold `len` values and are disjoint.
                unsafe { core::ptr::copy_nonoverlapping(src, dst, len) };
            }
            // SAFETY: `dst` holds `blocks` aligned blocks, and no other view of it is live.
            let data = unsafe { core::slice::from_raw_parts_mut(d, blocks) };

            // Small lengths: every group through one straight-line body call.
            if const { U }
                && let Node::Stockham { small: Some(k), .. } = &plan.root
            {
                crate::small_planar::run_planar::<C<S>>(n, data, k, scale);
                return;
            }

            // Destroying, a Stockham chain ping-pongs with its own input group instead of `scratch`.
            let own = destroy && matches!(plan.root, Node::Stockham { .. });
            let scratch = if own {
                &mut []
            } else {
                let sl = plan.scratch_blocks();
                &mut crate::buffers::aligned_blocks_mut::<C<S>, $E>(scratch)[..sl]
            };
            let mut lo = 0;
            while lo < blocks {
                let group = &mut data[lo..lo + n];
                // One `execute_generic` call site (it inlines).
                let tmp: &mut [C<S>] = if own {
                    // SAFETY: the input group is `n` writable blocks, distinct from `dst`.
                    unsafe { core::slice::from_raw_parts_mut(s.cast_mut().add(lo), n) }
                } else {
                    &mut *scratch
                };
                execute_core::<C<S>, U, T>(plan, group, tmp);
                lo += n;
            }
        }
        }

        /// The AoS batch: `count` back-to-back signals from `src` to `dst` (equal pointers for
        /// in place). The caller validated the lengths and alignment: `work` is one group,
        /// `scratch` [`PlanCore::scratch_blocks`] per lane.
        #[thermite::dispatch(S, outline)]
        fn $run_aos<S: Simd, const U: bool, const T: bool, const D: bool>(
            plan: &PlanCore<$E>,
            src: *const Complex<$E>,
            dst: *mut Complex<$E>,
            count: usize,
            work: &mut [Complex<$E>],
            scratch: &mut [Complex<$E>],
        ) {
            type C<S> = Complex<Vector<<S as NativeSimd>::$width>>;
            let _guard = denormal_guard!(S, D);

            let n = plan.len();
            let lanes = <C<S> as GenericVector>::LANES;
            let w = crate::buffers::slice_blocks_mut::<C<S>, $E>(&mut work[..n * lanes]);
            let s = crate::buffers::slice_blocks_mut::<C<S>, $E>(&mut scratch[..plan.scratch_blocks() * lanes]);

            // SAFETY: the public entry checked `count * n` values on both sides, and they are
            // the same buffer or two distinct borrows.
            unsafe { crate::algorithm::batch_aos::execute::<C<S>, U, T>(plan, src, dst, count, &mut w[..n], s) }
        }

        /// Multiply every value of an AoS buffer by a real `f`: the single path's normalization.
        #[thermite::dispatch(S, outline)]
        fn $run_scale<S: Simd, const D: bool>(aos: &mut [Complex<$E>], f: $E) {
            type V<S> = Vector<<S as NativeSimd>::$width>;
            let _guard = denormal_guard!(S, D);

            let lanes = <V<S> as GenericVector>::LANES;
            let len = 2 * aos.len();
            let p = aos.as_mut_ptr().cast::<$E>();
            let fv = V::<S>::splat(f);

            let mut i = 0;
            while i + lanes <= len {
                // SAFETY: i + LANES <= 2 * aos.len() scalars.
                unsafe { (<V<S> as GenericVector>::load_unaligned(p.add(i)) * fv).store_unaligned(p.add(i)) };
                i += lanes;
            }
            while i < len {
                // SAFETY: i < len.
                unsafe { *p.add(i) *= f };
                i += 1;
            }
        }

        mod $run_single {
        use super::*;

        /// `count` signals from `src` to `dst` (equal pointers for in place). The caller
        /// checked `count * len` values on both sides, the same buffer or two distinct borrows.
        #[thermite::dispatch(S, outline)]
        pub(super) fn $run_single<S: Simd, const U: bool, const T: bool, const D: bool>(
            parts: &crate::algorithm::single::SingleParts<$E>,
            src: *const Complex<$E>,
            dst: *mut Complex<$E>,
            count: usize,
            work: &mut [Complex<$E>],
            scratch: &mut [Complex<$E>],
            dir: Direction,
            destroy: bool,
        ) {
            type C<S> = Complex<Vector<<S as NativeSimd>::$width>>;
            type Nw<S> = Complex<Vector<<S as Simd>::$narrow>>;
            let _guard = denormal_guard!(S, D);

            // The signals stay AoS, separate from `work`/`scratch`, so nothing aliases. One
            // signal, or several back to back (one dispatch for all).
            //
            // A plan built at the narrow width (`parts.lanes`, see `plan_with_narrow`) runs at
            // that block type. On backends whose native width is the narrow one, both arms are
            // the same instantiation.
            // The narrow arm exists only where the narrow width is below the native one (it is
            // never planned otherwise, e.g. on the 1-lane scalar backend).
            if parts.lanes == <C<S> as GenericVector>::LANES {
                let w = crate::buffers::slice_blocks_mut::<C<S>, $E>(work);
                let s = crate::buffers::slice_blocks_mut::<C<S>, $E>(scratch);

                crate::algorithm::single::execute_outlined::<C<S>, U, T>(parts, src, dst, count, w, s, dir, destroy);
            } else if const { <Nw<S> as GenericVector>::LANES >= <C<S> as GenericVector>::LANES } {
                unreachable!("no narrower single path below {} lanes", <C<S> as GenericVector>::LANES);
            } else {
                let w = crate::buffers::slice_blocks_mut::<Nw<S>, $E>(work);
                let s = crate::buffers::slice_blocks_mut::<Nw<S>, $E>(scratch);

                crate::algorithm::single::execute_outlined::<Nw<S>, U, T>(parts, src, dst, count, w, s, dir, destroy);
            }
        }
        }

        mod $run_codelet {
        use super::*;

        /// One in-register interleaved codelet of size `N`, in a dispatched function of its own
        /// per size: each entry reserves only its own codelet's stack frame and register saves,
        /// and there is no runtime match on the size.
        #[thermite::dispatch(S)]
        pub(super) fn $run_codelet<S: Simd, const N: usize, const D: bool>(
            cp: &crate::algorithm::single::CodeletData<$E>,
            src: *const Complex<$E>,
            dst: *mut Complex<$E>,
            len: usize,
            dir: Direction,
        ) {
            let _guard = denormal_guard!(S, D);
            type FV<S> = Vector<<S as NativeSimd>::$width>;
            type NV<S> = Vector<<S as Simd>::$narrow>;

            // `Complex<E>` is `#[repr(C)] { re: E, im: E }`, so `n` of them are exactly `2 * n`
            // contiguous `E`. One signal, or several back to back (a batch pays one call for all).
            // Bumped pointers, as in `small_entry!`.
            let (mut p, mut q) = (src.cast::<$E>(), dst.cast::<$E>());
            let mut s = 0;
            while s < len / N {
                // `if const` so each backend instantiates only its own family. No family exists
                // at 16 lanes: `plan_with_narrow` plans codelet lengths there at the narrow width.
                // SAFETY: signal `s` is inside both buffers (per `SmallCodeletFn`).
                unsafe {
                    thermite::const_match! { <FV<S> as GenericVector>::LANES;
                        8 => crate::interleaved::run_codelet_n_to::<FV<S>, N>(p, q, &cp.tw_r, &cp.tw_i, dir),
                        4 => crate::interleaved_c2::run_codelet_n_to::<FV<S>, N>(p, q, &cp.tw_r, &cp.tw_i, dir),
                        _ if <FV<S> as GenericVector>::LANES > 8 && <NV<S> as GenericVector>::LANES == 4 => {
                            crate::interleaved_c2::run_codelet_n_to::<NV<S>, N>(p, q, &cp.tw_r, &cp.tw_i, dir)
                        },
                        _ => panic!("no interleaved codelet family at {} lanes", <FV<S> as GenericVector>::LANES),
                    }
                }
                (p, q) = (p.wrapping_add(2 * N), q.wrapping_add(2 * N));
                s += 1;
            }
        }
        }

        // N = 512 is sharded into a module of its own (see `mixed_entry!`).
        mod $run_mixed {
            use super::*;
            mixed_entry!($run_mixed, $E, $width, $narrow);

            pub(super) mod hi {
                use super::*;
                mixed_entry!($run_mixed, $E, $width, $narrow);
            }
        }

        // The single path's dispatch crossings, in `*_default` / `*_any` pairs (module docs,
        // "Policies").
        impl SinglePlan<$E> {            fn single_default(parts: &crate::algorithm::single::SingleParts<$E>, src: *const Complex<$E>, dst: *mut Complex<$E>, count: usize, work: &mut [Complex<$E>], scratch: &mut [Complex<$E>], dir: Direction, destroy: bool) {
                thermite::dispatch_dyn!(for<S> $run_single::<S, true, false, false>(parts, src, dst, count, work, scratch, dir, destroy))
            }

            #[inline(always)]            fn single_any<const U: bool, const T: bool, const D: bool>(parts: &crate::algorithm::single::SingleParts<$E>, src: *const Complex<$E>, dst: *mut Complex<$E>, count: usize, work: &mut [Complex<$E>], scratch: &mut [Complex<$E>], dir: Direction, destroy: bool) {
                thermite::dispatch_dyn!(for<S> $run_single::<S, U, T, D>(parts, src, dst, count, work, scratch, dir, destroy))
            }

            fn lane0_default(plan: &PlanCore<$E>, aos: &mut [Complex<$E>], scratch: &mut [Complex<$E>]) {
                $lane0::<true, false, false>(plan, aos, scratch)
            }

            fn scale_default(aos: &mut [Complex<$E>], f: $E) {
                thermite::dispatch_dyn!(for<S> $run_scale::<S, false>(aos, f))
            }

            #[inline(always)]
            fn scale_any<const D: bool>(aos: &mut [Complex<$E>], f: $E) {
                thermite::dispatch_dyn!(for<S> $run_scale::<S, D>(aos, f))
            }

            /// The plan-time entries for `parts`, with denormal flushing `D` in `entries_any`.
            fn entries_default(parts: &crate::algorithm::single::SingleParts<$E>) -> SingleEntries<$E> {
                Self::entries_any::<false>(parts)
            }

            #[inline(always)]
            fn entries_any<const D: bool>(parts: &crate::algorithm::single::SingleParts<$E>) -> SingleEntries<$E> {
                let small = match &parts.codelet {
                    Some(cp) if cp.small => Some(match cp.n {
                        2 => entry!(SmallCodeletFn<$E>, [$run_small], 2),
                        3 => entry!(SmallCodeletFn<$E>, [$run_small], 3),
                        4 => entry!(SmallCodeletFn<$E>, [$run_small], 4),
                        5 => entry!(SmallCodeletFn<$E>, [$run_small], 5),
                        6 => entry!(SmallCodeletFn<$E>, [$run_small], 6),
                        7 => entry!(SmallCodeletFn<$E>, [$run_small], 7),
                        9 => entry!(SmallCodeletFn<$E>, [$run_small], 9),
                        10 => entry!(SmallCodeletFn<$E>, [$run_small], 10),
                        11 => entry!(SmallCodeletFn<$E>, [$run_small], 11),
                        12 => entry!(SmallCodeletFn<$E>, [$run_small], 12),
                        13 => entry!(SmallCodeletFn<$E>, [$run_small], 13),
                        14 => entry!(SmallCodeletFn<$E>, [$run_small], 14),
                        15 => entry!(SmallCodeletFn<$E>, [$run_small], 15),
                        17 => entry!(SmallCodeletFn<$E>, [$run_small], 17),
                        18 => entry!(SmallCodeletFn<$E>, [$run_small], 18),
                        19 => entry!(SmallCodeletFn<$E>, [$run_small], 19),
                        20 => entry!(SmallCodeletFn<$E>, [$run_small], 20),
                        21 => entry!(SmallCodeletFn<$E>, [$run_small::a::$run_small], 21),
                        22 => entry!(SmallCodeletFn<$E>, [$run_small::a::$run_small], 22),
                        23 => entry!(SmallCodeletFn<$E>, [$run_small::a::$run_small], 23),
                        26 => entry!(SmallCodeletFn<$E>, [$run_small::a::$run_small], 26),
                        27 => entry!(SmallCodeletFn<$E>, [$run_small::a::$run_small], 27),
                        29 => entry!(SmallCodeletFn<$E>, [$run_small::b::$run_small], 29),
                        31 => entry!(SmallCodeletFn<$E>, [$run_small::b::$run_small], 31),
                        33 => entry!(SmallCodeletFn<$E>, [$run_small::b::$run_small], 33),
                        34 => entry!(SmallCodeletFn<$E>, [$run_small::c::$run_small], 34),
                        38 => entry!(SmallCodeletFn<$E>, [$run_small::c::$run_small], 38),
                        46 => entry!(SmallCodeletFn<$E>, [$run_small::c::$run_small], 46),
                        n => unreachable!("no small DFT for N={n}"),
                    }),
                    Some(cp) if !cp.needs_scratch => Some(match cp.n {
                        8 => entry!(SmallCodeletFn<$E>, [$run_codelet], 8),
                        16 => entry!(SmallCodeletFn<$E>, [$run_codelet], 16),
                        32 => entry!(SmallCodeletFn<$E>, [$run_codelet], 32),
                        64 => entry!(SmallCodeletFn<$E>, [$run_codelet], 64),
                        n => unreachable!("no in-register codelet for N={n}"),
                    }),
                    _ => None,
                };

                let mixed = match &parts.codelet {
                    Some(cp) if cp.needs_scratch => Some(match cp.n {
                        64 => entry!(MixedCodeletFn<$E>, [$run_mixed], 64),
                        128 => entry!(MixedCodeletFn<$E>, [$run_mixed], 128),
                        256 => entry!(MixedCodeletFn<$E>, [$run_mixed], 256),
                        512 => entry!(MixedCodeletFn<$E>, [$run_mixed::hi::$run_mixed], 512),
                        n => unreachable!("no mixed-radix codelet for N={n}"),
                    }),
                    _ => None,
                };

                let two = match &parts.kind {
                    crate::algorithm::single::SingleKind::SmallTwoPass(tp) => {
                        Some((two_pass_entry!($E, $run_two1, tp.n1), two_pass_entry!($E, $run_two2, tp.n2)))
                    }
                    _ => None,
                };

                let small_many = match &parts.codelet {
                    Some(cp) if cp.small && !cp.tw_i.is_empty() => Some(match cp.n {
                        2 => entry!(SmallCodeletFn<$E>, [$run_small_many], 2),
                        3 => entry!(SmallCodeletFn<$E>, [$run_small_many], 3),
                        4 => entry!(SmallCodeletFn<$E>, [$run_small_many], 4),
                        5 => entry!(SmallCodeletFn<$E>, [$run_small_many], 5),
                        6 => entry!(SmallCodeletFn<$E>, [$run_small_many], 6),
                        7 => entry!(SmallCodeletFn<$E>, [$run_small_many], 7),
                        9 => entry!(SmallCodeletFn<$E>, [$run_small_many], 9),
                        10 => entry!(SmallCodeletFn<$E>, [$run_small_many], 10),
                        11 => entry!(SmallCodeletFn<$E>, [$run_small_many], 11),
                        12 => entry!(SmallCodeletFn<$E>, [$run_small_many], 12),
                        13 => entry!(SmallCodeletFn<$E>, [$run_small_many], 13),
                        14 => entry!(SmallCodeletFn<$E>, [$run_small_many], 14),
                        15 => entry!(SmallCodeletFn<$E>, [$run_small_many], 15),
                        18 => entry!(SmallCodeletFn<$E>, [$run_small_many], 18),
                        20 => entry!(SmallCodeletFn<$E>, [$run_small_many], 20),
                        n => unreachable!("no small DFT for N={n}"),
                    }),
                    _ => None,
                };

                SingleEntries { small, mixed, two, small_many }
            }
        }

        impl Plan<$E> {
            /// [`Planner::lanes`], without a planner.
            #[must_use]
            #[inline(always)]
            pub(crate) fn lanes() -> usize {
                thermite::dispatch_dyn!(for<S> || -> usize { <Complex<Vector<S::$width>> as GenericVector>::LANES })
            }
        }

        impl<P: FftPolicy> Planner<$E, P> {
            /// The number of independent transforms a lane-major batched execute runs at once:
            /// the lane count of the backend the dispatcher selects on this machine.
            ///
            /// Runtime-determined, so buffer sizing has to ask rather than assume (or take the
            /// buffers from the plan, which does).
            #[must_use]
            #[inline(always)]
            pub fn lanes(&self) -> usize {
                Plan::<$E>::lanes()
            }
        }

        // The batched entries' whole bodies (checks and dispatch), in `*_default` / `*_any` pairs:
        // a `DefaultFft` call reaches the executor through `*_default` alone.
        impl PlanCore<$E> {
            /// [`Plan::execute_batched_aos`] under `P`, for this plan and the inner plans of other
            /// kinds.
            #[inline(always)]
            pub(crate) fn batched_aos<P: FftPolicy>(&self, data: &mut [Complex<$E>], work: &mut [Complex<$E>], scratch: &mut [Complex<$E>]) {
                codegen_switch!(P, self.aos_default(data, work, scratch), [self.aos_any], (data, work, scratch))
            }

            /// [`Plan::execute_batched_aos_to`] under `P`.
            #[inline(always)]
            pub(crate) fn batched_aos_to<P: FftPolicy>(
                &self,
                input: &[Complex<$E>],
                output: &mut [Complex<$E>],
                work: &mut [Complex<$E>],
                scratch: &mut [Complex<$E>],
            ) {
                codegen_switch!(P, self.aos_to_default(input, output, work, scratch), [self.aos_to_any], (input, output, work, scratch))
            }

            fn batched_default(&self, data: &mut LaneMajor<$E>, scratch: &mut AlignedComplex<$E>) {
                self.batched_any::<true, false, false>(data, scratch)
            }

            #[inline(always)]
            fn batched_any<const U: bool, const T: bool, const D: bool>(&self, data: &mut LaneMajor<$E>, scratch: &mut AlignedComplex<$E>) {
                let need = self.check_batched(data, scratch, false);
                let data = data.raw_mut();
                let p = data.as_mut_ptr();

                thermite::dispatch_dyn!(for<S> $run::<S, U, T, D>(self, p.cast_const(), p, data.len(), &mut scratch[..need], false))
            }

            fn batched_to_default(&self, input: &LaneMajor<$E>, output: &mut LaneMajor<$E>, scratch: &mut AlignedComplex<$E>) {
                self.batched_to_any::<true, false, false>(input, output, scratch)
            }

            #[inline(always)]
            fn batched_to_any<const U: bool, const T: bool, const D: bool>(
                &self,
                input: &LaneMajor<$E>,
                output: &mut LaneMajor<$E>,
                scratch: &mut AlignedComplex<$E>,
            ) {
                assert_same_layout(input, output);
                let need = self.check_batched(input, scratch, false);
                let (input, output) = (input.raw(), output.raw_mut());

                thermite::dispatch_dyn!(for<S> $run::<S, U, T, D>(self, input.as_ptr(), output.as_mut_ptr(), input.len(), &mut scratch[..need], false))
            }

            fn batched_destroying_default(&self, input: &mut LaneMajor<$E>, output: &mut LaneMajor<$E>, scratch: &mut AlignedComplex<$E>) {
                self.batched_destroying_any::<true, false, false>(input, output, scratch)
            }

            #[inline(always)]
            fn batched_destroying_any<const U: bool, const T: bool, const D: bool>(
                &self,
                input: &mut LaneMajor<$E>,
                output: &mut LaneMajor<$E>,
                scratch: &mut AlignedComplex<$E>,
            ) {
                let destroy = self.input == InputPolicy::Destroy;
                assert_same_layout(input, output);
                let need = self.check_batched(input, scratch, destroy);
                let (input, output) = (input.raw_mut(), output.raw_mut());
                let (src, len) = (input.as_mut_ptr().cast_const(), input.len());

                thermite::dispatch_dyn!(for<S> $run::<S, U, T, D>(self, src, output.as_mut_ptr(), len, &mut scratch[..need], destroy))
            }

            fn aos_default(&self, data: &mut [Complex<$E>], work: &mut [Complex<$E>], scratch: &mut [Complex<$E>]) {
                self.aos_any::<true, false, false>(data, work, scratch)
            }

            #[inline(always)]
            fn aos_any<const U: bool, const T: bool, const D: bool>(
                &self,
                data: &mut [Complex<$E>],
                work: &mut [Complex<$E>],
                scratch: &mut [Complex<$E>],
            ) {
                let count = self.aos_count(data.len(), work, scratch);
                let ptr = data.as_mut_ptr();

                thermite::dispatch_dyn!(for<S> $run_aos::<S, U, T, D>(self, ptr.cast_const(), ptr, count, work, scratch))
            }

            fn aos_to_default(&self, input: &[Complex<$E>], output: &mut [Complex<$E>], work: &mut [Complex<$E>], scratch: &mut [Complex<$E>]) {
                self.aos_to_any::<true, false, false>(input, output, work, scratch)
            }

            #[inline(always)]
            fn aos_to_any<const U: bool, const T: bool, const D: bool>(
                &self,
                input: &[Complex<$E>],
                output: &mut [Complex<$E>],
                work: &mut [Complex<$E>],
                scratch: &mut [Complex<$E>],
            ) {
                assert_eq!(output.len(), input.len(), "output must match the input length");
                let count = self.aos_count(input.len(), work, scratch);

                thermite::dispatch_dyn!(for<S> $run_aos::<S, U, T, D>(self, input.as_ptr(), output.as_mut_ptr(), count, work, scratch))
            }

            /// Validates a lane-major buffer against the plan, and `scratch` against
            /// [`Self::destroying_scratch_blocks`] per lane when `destroy`, else
            /// [`Self::scratch_blocks`]. Returns that scratch figure in complex values.
            #[inline(always)]
            fn check_batched(&self, data: &LaneMajor<$E>, scratch: &[Complex<$E>], destroy: bool) -> usize {
                let lanes = Plan::<$E>::lanes();
                let required = self.len() * lanes;
                let need = lanes * if destroy { self.destroying_scratch_blocks() } else { self.scratch_blocks() };

                if data.lanes() != lanes || data.bins() != self.len() {
                    lane_major_mismatch(self.len(), lanes, data.bins(), data.lanes());
                }
                if validate(required, data.len(), scratch.len(), need).is_err() {
                    fft_error(required, data.len(), need, scratch.len());
                }
                need
            }

            /// [`Self::check_batched`] as an error: the same tests in the same order.
            pub(crate) fn try_check_batched(&self, data: &LaneMajor<$E>, scratch_len: usize, destroy: bool) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let lanes = Plan::<$E>::lanes();
                let required = self.len() * lanes;
                let needed = lanes * if destroy { self.destroying_scratch_blocks() } else { self.scratch_blocks() };

                self.try_check_layout(data)?;
                if data.len() < required || !data.len().is_multiple_of(required) {
                    return Err(ExecuteError::Count { unit: required, found: data.len() });
                }
                if scratch_len < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch_len });
                }
                Ok(())
            }

            /// An error unless `data` is laid out for this plan and machine.
            fn try_check_layout(&self, data: &LaneMajor<$E>) -> Result<(), crate::ExecuteError> {
                let lanes = Plan::<$E>::lanes();
                if data.lanes() != lanes || data.bins() != self.len() {
                    return Err(crate::ExecuteError::Layout {
                        bins: self.len(),
                        lanes,
                        found_bins: data.bins(),
                        found_lanes: data.lanes(),
                    });
                }
                Ok(())
            }

            /// The AoS batch's two working buffers, `(one group, scratch_blocks per lane)`.
            #[inline(always)]
            pub(crate) fn aos_halves(&self) -> (usize, usize) {
                let lanes = Plan::<$E>::lanes();
                (self.len() * lanes, self.scratch_blocks() * lanes)
            }

            /// Validates an AoS batch and returns its signal count.
            fn aos_count(&self, data_len: usize, work: &[Complex<$E>], scratch: &[Complex<$E>]) -> usize {
                let (n, (required, need)) = (self.len(), self.aos_halves());

                if n == 0 || data_len == 0 || !data_len.is_multiple_of(n) || work.len() < required || scratch.len() < need {
                    aos_len_mismatch(n, required, data_len, work.len(), scratch.len());
                }
                assert_aligned(work, scratch);

                data_len / n
            }

        }

        impl<P: FftPolicy> Plan<$E, P> {
            /// A zeroed lane-major buffer of `groups` groups of [`Planner::lanes`] transforms,
            /// laid out for this plan and machine: what [`Self::execute_batched`] runs on.
            #[must_use]
            pub fn make_buffer(&self, groups: usize) -> LaneMajor<$E> {
                LaneMajor::zeroed(self.len(), Plan::<$E>::lanes(), groups)
            }

            /// Complex values of scratch [`Self::execute_batched`] and
            /// [`Self::execute_batched_to`] need: [`Self::scratch_blocks`] per lane. One group
            /// (`len()` per lane) except for plans that need more working space than their length
            /// (Bluestein, the large two-pass form).
            #[must_use]
            pub fn scratch_len(&self) -> usize {
                self.core.scratch_blocks() * Plan::<$E>::lanes()
            }

            /// Complex values of scratch [`Self::execute_batched_to_destroying`] needs: less than
            /// [`Self::scratch_len`] for an [`InputPolicy::Destroy`] plan (none for a Stockham plan
            /// below the two-pass sizes), else equal.
            #[must_use]
            pub fn destroying_scratch_len(&self) -> usize {
                self.core.destroying_scratch_blocks() * Plan::<$E>::lanes()
            }

            /// Complex values of scratch [`Self::execute_batched_aos`] and
            /// [`Self::execute_batched_aos_to`] need: one group of working space plus
            /// [`Self::scratch_len`].
            #[must_use]
            pub fn batched_aos_scratch_len(&self) -> usize {
                let (a, b) = self.core.aos_halves();
                crate::buffers::pair_len::<$E>(a, b)
            }

            /// Zeroed scratch of [`Self::scratch_len`].
            #[must_use]
            pub fn make_scratch(&self) -> AlignedComplex<$E> {
                AlignedComplex::zeroed(self.scratch_len())
            }

            /// Zeroed scratch of [`Self::destroying_scratch_len`].
            #[must_use]
            pub fn make_destroying_scratch(&self) -> AlignedComplex<$E> {
                AlignedComplex::zeroed(self.destroying_scratch_len())
            }

            /// Zeroed scratch of [`Self::batched_aos_scratch_len`].
            #[must_use]
            pub fn make_batched_aos_scratch(&self) -> AlignedComplex<$E> {
                AlignedComplex::zeroed(self.batched_aos_scratch_len())
            }

            /// Run every transform in `data`, in place: [`LaneMajor::groups`] groups of
            /// [`Planner::lanes`] independent transforms each, every lane a distinct dataset, so
            /// every stage is a pure vertical vector op. Take `data` from [`Self::make_buffer`]
            /// and fill it with [`LaneMajor::pack`]. `scratch` ([`Self::make_scratch`]) is
            /// clobbered. For ordinary back-to-back signals use [`Plan::execute_batched_aos`].
            ///
            /// # Panics
            ///
            /// Panics unless `data` is laid out for this plan (its length and this machine's
            /// lanes) with at least one group, and `scratch` holds [`Self::scratch_len`].
            #[inline(always)]
            pub fn execute_batched(&self, data: &mut LaneMajor<$E>, scratch: &mut AlignedComplex<$E>) {
                let core = &self.core;
                codegen_switch!(P, core.batched_default(data, scratch), [core.batched_any], (data, scratch))
            }

            /// [`Self::execute_batched`] out of place: `input` is left untouched and `output`
            /// (laid out the same) receives the spectra. The large two-pass form reads `input`
            /// and writes `output` directly. The other forms copy first.
            ///
            /// # Panics
            ///
            /// As [`Self::execute_batched`], and unless `output` is laid out like `input`.
            #[inline(always)]
            pub fn execute_batched_to(&self, input: &LaneMajor<$E>, output: &mut LaneMajor<$E>, scratch: &mut AlignedComplex<$E>) {
                let core = &self.core;
                codegen_switch!(P, core.batched_to_default(input, output, scratch), [core.batched_to_any], (input, output, scratch))
            }

            /// [`Self::execute_batched_to`] that may use `input` as scratch, leaving it holding
            /// anything, when this plan is [`InputPolicy::Destroy`]: `scratch` then needs only
            /// [`Self::destroying_scratch_len`], and the large two-pass form keeps its
            /// intermediate in `input`. The output is bit-identical to
            /// [`Self::execute_batched_to`]'s. A [`InputPolicy::Preserve`] plan runs
            /// [`Self::execute_batched_to`].
            ///
            /// # Panics
            ///
            /// As [`Self::execute_batched_to`].
            #[inline(always)]
            pub fn execute_batched_to_destroying(
                &self,
                input: &mut LaneMajor<$E>,
                output: &mut LaneMajor<$E>,
                scratch: &mut AlignedComplex<$E>,
            ) {
                let core = &self.core;
                codegen_switch!(
                    P,
                    core.batched_destroying_default(input, output, scratch),
                    [core.batched_destroying_any],
                    (input, output, scratch)
                )
            }

            /// [`Self::execute_batched`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `data` is not laid out for this plan and machine, holds no whole group,
            /// or `scratch` is shorter than [`Self::scratch_len`]. Nothing is written in
            /// that case.
            pub fn try_execute_batched(&self, data: &mut LaneMajor<$E>, scratch: &mut AlignedComplex<$E>) -> Result<(), crate::ExecuteError> {
                self.core.try_check_batched(data, scratch.len(), false)?;
                self.execute_batched(data, scratch);
                Ok(())
            }

            /// [`Self::execute_batched_to`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `output.len() != input.len()`, or `output` is not laid out for this plan and
            /// machine, or as [`Self::try_execute_batched`] for `input`. Nothing is written in
            /// that case.
            pub fn try_execute_batched_to(
                &self,
                input: &LaneMajor<$E>,
                output: &mut LaneMajor<$E>,
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                if output.len() != input.len() {
                    return Err(crate::ExecuteError::Output { expected: input.len(), found: output.len() });
                }
                self.core.try_check_batched(input, scratch.len(), false)?;
                self.core.try_check_layout(output)?;
                self.execute_batched_to(input, output, scratch);
                Ok(())
            }

            /// [`Self::execute_batched_to_destroying`], reporting a wrong buffer instead of
            /// panicking.
            ///
            /// # Errors
            ///
            /// As [`Self::try_execute_batched_to`], with `scratch` measured against
            /// [`Self::destroying_scratch_len`] on an [`InputPolicy::Destroy`] plan. Nothing
            /// is written in that case.
            pub fn try_execute_batched_to_destroying(
                &self,
                input: &mut LaneMajor<$E>,
                output: &mut LaneMajor<$E>,
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                if output.len() != input.len() {
                    return Err(crate::ExecuteError::Output { expected: input.len(), found: output.len() });
                }
                self.core.try_check_batched(input, scratch.len(), self.core.input == InputPolicy::Destroy)?;
                self.core.try_check_layout(output)?;
                self.execute_batched_to_destroying(input, output, scratch);
                Ok(())
            }

            /// Run `data.len() / len()` transforms of ordinary back-to-back AoS signals, in
            /// place: signal `t` is `data[t * len() .. (t + 1) * len()]`. Any count works.
            /// [`Planner::lanes`] run at once, the layout change fused into the first and
            /// last stages. `scratch` holds [`Self::batched_aos_scratch_len`]
            /// ([`Self::make_batched_aos_scratch`]) and is clobbered.
            ///
            /// # Panics
            ///
            /// Panics unless `data` is a non-zero multiple of `len()` and `scratch` is long
            /// enough.
            #[inline(always)]
            pub fn execute_batched_aos(&self, data: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                let (work, scratch) = self.aos_split(scratch);
                self.core.batched_aos::<P>(data, work, scratch)
            }

            /// [`Self::execute_batched_aos`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `scratch` is shorter than [`Self::batched_aos_scratch_len`], or `data` is
            /// empty or not a whole number of `len()`-value signals. Nothing is written in
            /// that case.
            pub fn try_execute_batched_aos(
                &self,
                data: &mut [Complex<$E>],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let needed = self.batched_aos_scratch_len();
                if scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }
                let unit = self.core.len();
                if data.is_empty() || !data.len().is_multiple_of(unit) {
                    return Err(ExecuteError::Count { unit, found: data.len() });
                }

                self.execute_batched_aos(data, scratch);
                Ok(())
            }

            /// [`Self::execute_batched_aos`] out of place: `input` is left untouched and
            /// `output` (same length) receives the spectra.
            ///
            /// # Panics
            ///
            /// As [`Self::execute_batched_aos`], and if `output.len() != input.len()`.
            #[inline(always)]
            pub fn execute_batched_aos_to(&self, input: &[Complex<$E>], output: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                let (work, scratch) = self.aos_split(scratch);
                self.core.batched_aos_to::<P>(input, output, work, scratch)
            }

            /// [`Self::execute_batched_aos_to`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `output` is not as long as `input`, `scratch` is shorter than
            /// [`Self::batched_aos_scratch_len`], or `input` is empty or not a whole number of
            /// `len()`-value signals. Nothing is written in that case.
            pub fn try_execute_batched_aos_to(
                &self,
                input: &[Complex<$E>],
                output: &mut [Complex<$E>],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                if output.len() != input.len() {
                    return Err(ExecuteError::Output { expected: input.len(), found: output.len() });
                }
                let needed = self.batched_aos_scratch_len();
                if scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }
                let unit = self.core.len();
                if input.is_empty() || !input.len().is_multiple_of(unit) {
                    return Err(ExecuteError::Count { unit, found: input.len() });
                }

                self.execute_batched_aos_to(input, output, scratch);
                Ok(())
            }

            /// The AoS batch's `(work, scratch)` out of one scratch buffer.
            #[inline(always)]
            fn aos_split<'s>(&self, scratch: &'s mut AlignedComplex<$E>) -> (&'s mut [Complex<$E>], &'s mut [Complex<$E>]) {
                let (a, b) = self.core.aos_halves();
                let need = crate::buffers::pair_len::<$E>(a, b);
                if scratch.len() < need {
                    scratch_short(need, scratch.len());
                }
                crate::buffers::split_pair(scratch, a, b)
            }
        }

        impl<P: FftPolicy> Planner<$E, P> {
            /// Plan **one** transform of one signal, the "fast, period" path.
            ///
            /// Unlike [`Plan::execute_batched`], the caller's data stays AoS the whole
            /// way: the prologue reads it directly (a deinterleaving load), so there is
            /// no pack/unpack transpose, the cost that makes the batched mode a poor fit for
            /// one ordinary signal.
            ///
            /// Every length is planned: in-register codelets and straight-line bodies for small
            /// `N`, the planar prologue plus the batched interior for `N >= LANES^2`, and
            /// two-pass, Rader, Bluestein or lane-0 forms for the rest. Because the twiddle
            /// layouts depend on the lane count, the returned plan is specialized to *this
            /// machine's* backend, which is queried once here.
            ///
            /// # Panics
            ///
            /// Panics if `len` is zero.
            #[must_use]
            pub fn plan_single(&self, len: usize, dir: Direction) -> SinglePlan<$E, P> {
                let lanes = Plan::<$E>::lanes();

                assert!(crate::algorithm::single::supported(len, lanes), "cannot plan a zero-length transform");

                let parts = crate::algorithm::single::plan_with_gen::<$E>(len, lanes, $narrow_lanes, dir, &Self::plan_gen());

                // A policy that does not unroll plans no codelet kind, and never instantiates
                // their entries.
                let SingleEntries { small, mixed, two, small_many } = if const { crate::policy::unrolled::<P>() } {
                    flush_switch!(P, SinglePlan::<$E>::entries_default(&parts), [SinglePlan::<$E>::entries_any], (&parts))
                } else {
                    SingleEntries::NONE
                };

                let destroy_half = single_destroy_half(&parts, self.input);

                SinglePlan {
                    parts,
                    direction: dir,
                    small,
                    mixed,
                    two,
                    small_many,
                    normalization: Normalization::None,
                    input: self.input,
                    destroy_half,
                    policy: PhantomData,
                }
            }

            /// [`Self::plan_single`] with [`InputPolicy::Preserve`], for the inner plans of other
            /// kinds.
            pub(crate) fn plan_single_preserving(&self, len: usize, dir: Direction) -> SinglePlan<$E, P> {
                let mut p = self.plan_single(len, dir);
                p.input = InputPolicy::Preserve;
                p.destroy_half = p.parts.scratch_len;
                p
            }
        }

        impl<P: FftPolicy> SinglePlan<$E, P> {
            /// This plan with its planar interior forced to the six-step or the flat chain, for
            /// benches that time both at one length.
            #[doc(hidden)]
            #[must_use]
            pub fn __with_interior(mut self, six_step: bool) -> Self {
                self.parts.__set_interior(six_step, self.direction);
                self.destroy_half = single_destroy_half(&self.parts, self.input);
                self
            }

            /// This plan replaced by the two-pass path at the same lane count, for benches.
            #[doc(hidden)]
            #[must_use]
            pub fn __with_two_pass(mut self) -> Self {
                self.parts.__set_two_pass(self.direction);
                self.destroy_half = single_destroy_half(&self.parts, self.input);
                self
            }

            /// Whether this plan runs the two-pass path.
            #[doc(hidden)]
            #[must_use]
            pub fn __uses_two_pass(&self) -> bool {
                matches!(self.parts.kind, crate::algorithm::single::SingleKind::TwoPass(_))
            }

            /// Whether this plan runs the six-step interior.
            #[doc(hidden)]
            #[must_use]
            pub fn __uses_six_step(&self) -> bool {
                self.parts.interior_sixstep.is_some()
            }

            /// Transform `aos` in place. It is an ordinary `[Complex<E>]` with no alignment
            /// requirement. `scratch` holds at least [`Self::scratch_len`] complex values
            /// ([`Self::make_scratch`]) and is clobbered.
            ///
            /// # Panics
            ///
            /// Panics unless `aos` holds exactly `len()` complex values and `scratch` is long
            /// enough.
            pub fn execute(&self, aos: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                let n = self.parts.len;

                // Non-short-circuit `&`: one branch instead of two.
                let need = self.scratch_len();
                if !((aos.len() == n) & (scratch.len() >= need)) {
                    single_len_mismatch(n, need, aos.len(), aos.len(), scratch.len());
                }

                let p = aos.as_mut_ptr();
                // SAFETY: `aos` holds `len()` values, in place.
                unsafe { self.run_to(p.cast_const(), p, scratch, false) };
            }

            /// [`Self::execute`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `aos` does not hold exactly `len()` values, or `scratch` is shorter than
            /// [`Self::scratch_len`]. Nothing is written in that case.
            pub fn try_execute(
                &self,
                aos: &mut [Complex<$E>],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let n = self.parts.len;
                if aos.len() != n {
                    return Err(ExecuteError::Input { expected: n, found: aos.len() });
                }
                let needed = self.scratch_len();
                if scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }

                self.execute(aos, scratch);
                Ok(())
            }

            /// One transform from `src` to `dst`, normalized. Every kind reads `src` and writes
            /// `dst` directly except the lane-0 path, which copies first and runs in place.
            /// `destroy`: a destroying two-pass keeps its intermediate in `src`.
            ///
            /// # Safety
            ///
            /// `src` and `dst` each hold `len()` values and are equal or disjoint, and with
            /// `destroy` disjoint and `src` writable. `scratch` is `ALIGN`-aligned and holds the
            /// working-buffer pair ([`crate::buffers::pair_len`]) of `parts.scratch_len` values
            /// each, or of `destroy_half` with `destroy`.
            #[inline(always)]
            pub(crate) unsafe fn run_to(
                &self,
                src: *const Complex<$E>,
                dst: *mut Complex<$E>,
                scratch: &mut [Complex<$E>],
                destroy: bool,
            ) {
                let n = self.parts.len;
                let dir = self.direction;

                // The codelets are plan-time fn pointers reading `src` and writing `dst`. Every
                // other kind is out of line, so a codelet call pays only its own frame.
                match (&self.parts.codelet, self.small, self.mixed) {
                    (Some(cp), Some(small), _) => small(cp, src, dst, n, dir),
                    (Some(cp), None, Some(mixed)) => mixed(cp, src, dst, n, &mut scratch[..self.parts.scratch_len], dir),
                    (Some(_), None, None) => unreachable!("a codelet plan without an entry point"),
                    (None, _, _) => {
                        let half = if destroy { self.destroy_half } else { self.parts.scratch_len };
                        let (work, scratch) = crate::buffers::split_pair(scratch, half, half);
                        // SAFETY: per this function's contract.
                        unsafe { self.run_kind(src, dst, work, scratch, destroy) }
                    }
                }

                if self.normalization != Normalization::None {
                    // SAFETY: per this function's contract, the only live view of `dst`.
                    self.normalize(unsafe { &mut *core::ptr::slice_from_raw_parts_mut(dst, n) });
                }
            }

            /// [`Self::run_to`] for the kinds without a codelet, unnormalized.
            ///
            /// # Safety
            ///
            /// As [`Self::run_to`].
            #[inline(never)]
            unsafe fn run_kind(
                &self,
                src: *const Complex<$E>,
                dst: *mut Complex<$E>,
                work: &mut [Complex<$E>],
                scratch: &mut [Complex<$E>],
                destroy: bool,
            ) {
                use crate::algorithm::single::SingleKind;

                let n = self.parts.len;
                // SAFETY: per this function's contract, the only live view of `dst`.
                let out = || unsafe { &mut *core::ptr::slice_from_raw_parts_mut(dst, n) };

                match &self.parts.kind {
                    // The lane-0 path is plain scalar code: no dispatch crossing.
                    SingleKind::Lane0(p) => {
                        if !core::ptr::eq(src, dst) {
                            // SAFETY: both hold `n` values and are disjoint.
                            unsafe { core::ptr::copy_nonoverlapping(src, dst, n) };
                        }
                        self.run_lane0(p, out(), scratch);
                    }
                    SingleKind::SmallTwoPass(tp) => {
                        let (p1, p2) = self.two.expect("a small two-pass plan has its entries");
                        // SAFETY: `src` holds `n` values, and pass 1 reads it all before
                        // pass 2 writes `dst`.
                        p1(tp, unsafe { &*core::ptr::slice_from_raw_parts(src, n) }, work);
                        p2(tp, work, out());
                    }
                    _ => self.run_single(src, dst, 1, work, scratch, destroy),
                }
            }

            /// `count` signals through `P`'s single-path executor.
            #[inline(always)]
            fn run_single(&self, src: *const Complex<$E>, dst: *mut Complex<$E>, count: usize, work: &mut [Complex<$E>], scratch: &mut [Complex<$E>], destroy: bool) {
                let (parts, dir) = (&self.parts, self.direction);
                codegen_switch!(
                    P,
                    SinglePlan::<$E>::single_default(parts, src, dst, count, work, scratch, dir, destroy),
                    [SinglePlan::<$E>::single_any],
                    (parts, src, dst, count, work, scratch, dir, destroy)
                )
            }

            /// The lane-0 executor for `P` on one signal in place.
            #[inline(always)]
            fn run_lane0(&self, p: &PlanCore<$E>, aos: &mut [Complex<$E>], scratch: &mut [Complex<$E>]) {
                codegen_switch!(P, SinglePlan::<$E>::lane0_default(p, aos, scratch), [$lane0], (p, aos, scratch))
            }

            /// The lane-major plan a batch of signals runs through instead of one single transform
            /// per signal: where the single path is scalar code (lane 0 of each block) or a
            /// Bluestein convolution, running `lanes()` signals per block wins outright. Elsewhere
            /// the single path is faster than the batched kernel plus its two layout passes.
            fn batch_route(&self) -> Option<&PlanCore<$E>> {
                use crate::algorithm::single::SingleKind;

                if Plan::<$E>::lanes() == 1 {
                    return None;
                }

                match &self.parts.kind {
                    SingleKind::Lane0(p) => Some(p),
                    SingleKind::Bluestein(b) => Some(&b.batch),
                    SingleKind::Rader(r) => Some(&r.batch),
                    _ => None,
                }
            }

            /// The AoS batch's two working buffers `(work, scratch)`: the lane-major route's, or
            /// one single transform's.
            #[inline(always)]
            pub(crate) fn aos_halves(&self) -> (usize, usize) {
                match self.batch_route() {
                    Some(p) => p.aos_halves(),
                    None => (self.parts.scratch_len, self.parts.scratch_len),
                }
            }

            /// Complex values of scratch [`Self::execute_batched_aos`] and
            /// [`Self::execute_batched_aos_to`] need.
            #[must_use]
            pub fn batched_aos_scratch_len(&self) -> usize {
                let (a, b) = self.aos_halves();
                crate::buffers::pair_len::<$E>(a, b)
            }

            /// Zeroed scratch of [`Self::batched_aos_scratch_len`].
            #[must_use]
            pub fn make_batched_aos_scratch(&self) -> AlignedComplex<$E> {
                AlignedComplex::zeroed(self.batched_aos_scratch_len())
            }

            /// Transform `data.len() / len()` back-to-back AoS signals in place (signal `t` is
            /// `data[t * len() .. (t + 1) * len()]`), choosing per plan the faster of one single
            /// transform per signal and [`Plan::execute_batched_aos`]. `scratch` holds at least
            /// [`Self::batched_aos_scratch_len`] values ([`Self::make_batched_aos_scratch`]).
            ///
            /// # Panics
            ///
            /// Panics unless `data` is a non-zero multiple of `len()` and `scratch` is long
            /// enough.
            pub fn execute_batched_aos(&self, data: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                let (work, scratch) = self.aos_split(scratch);
                let p = data.as_mut_ptr();
                // SAFETY: in place over `data`.
                unsafe { self.run_many_to(p.cast_const(), p, data.len(), work, scratch) };
            }

            /// [`Self::execute_batched_aos`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `scratch` is shorter than [`Self::batched_aos_scratch_len`], or `data` is
            /// empty or not a whole number of `len()`-value signals. Nothing is written in
            /// that case.
            pub fn try_execute_batched_aos(
                &self,
                data: &mut [Complex<$E>],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let needed = self.batched_aos_scratch_len();
                if scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }
                let unit = self.parts.len;
                if data.is_empty() || !data.len().is_multiple_of(unit) {
                    return Err(ExecuteError::Count { unit, found: data.len() });
                }

                self.execute_batched_aos(data, scratch);
                Ok(())
            }

            /// [`Self::execute_batched_aos`] out of place: `input` is left untouched and
            /// `output` (same length) receives the spectra. Every path reads `input` directly
            /// except the lane-0 one, which copies first.
            ///
            /// # Panics
            ///
            /// As [`Self::execute_batched_aos`], and if `output.len() != input.len()`.
            pub fn execute_batched_aos_to(&self, input: &[Complex<$E>], output: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                assert_eq!(output.len(), input.len(), "output must match the input length");
                let (work, scratch) = self.aos_split(scratch);
                // SAFETY: two distinct borrows of equal length.
                unsafe { self.run_many_to(input.as_ptr(), output.as_mut_ptr(), input.len(), work, scratch) };
            }

            /// [`Self::execute_batched_aos_to`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `output` is not as long as `input`, `scratch` is shorter than
            /// [`Self::batched_aos_scratch_len`], or `input` is empty or not a whole number of
            /// `len()`-value signals. Nothing is written in that case.
            pub fn try_execute_batched_aos_to(
                &self,
                input: &[Complex<$E>],
                output: &mut [Complex<$E>],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                if output.len() != input.len() {
                    return Err(ExecuteError::Output { expected: input.len(), found: output.len() });
                }
                let needed = self.batched_aos_scratch_len();
                if scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }
                let unit = self.parts.len;
                if input.is_empty() || !input.len().is_multiple_of(unit) {
                    return Err(ExecuteError::Count { unit, found: input.len() });
                }

                self.execute_batched_aos_to(input, output, scratch);
                Ok(())
            }

            /// The AoS batch's `(work, scratch)` out of one scratch buffer.
            #[inline(always)]
            fn aos_split<'s>(&self, scratch: &'s mut AlignedComplex<$E>) -> (&'s mut [Complex<$E>], &'s mut [Complex<$E>]) {
                let (a, b) = self.aos_halves();
                let need = crate::buffers::pair_len::<$E>(a, b);
                if scratch.len() < need {
                    scratch_short(need, scratch.len());
                }
                crate::buffers::split_pair(scratch, a, b)
            }

            /// The AoS batch body: `len` values (whole signals) from `src` to `dst`, with the
            /// two working buffers of [`Self::aos_halves`] (at least).
            ///
            /// # Safety
            ///
            /// `src` and `dst` each hold `len` values and are equal or disjoint.
            pub(crate) unsafe fn run_many_to(
                &self,
                src: *const Complex<$E>,
                dst: *mut Complex<$E>,
                len: usize,
                work: &mut [Complex<$E>],
                scratch: &mut [Complex<$E>],
            ) {
                use crate::algorithm::single::SingleKind;

                let n = self.parts.len;
                let dir = self.direction;

                assert!(
                    n > 0 && len > 0 && len.is_multiple_of(n),
                    "AoS batch needs a non-zero multiple of {n} values, got {len}"
                );
                let count = len / n;
                // SAFETY (all three): per this function's contract, each view is the only live one.
                let copy_in = || unsafe {
                    if !core::ptr::eq(src, dst) {
                        core::ptr::copy_nonoverlapping(src, dst, len);
                    }
                };
                let out = || unsafe { &mut *core::ptr::slice_from_raw_parts_mut(dst, len) };
                let input = || unsafe { &*core::ptr::slice_from_raw_parts(src, len) };

                if let Some(p) = self.batch_route() {
                    if core::ptr::eq(src, dst) {
                        p.batched_aos::<P>(out(), work, scratch);
                    } else {
                        p.batched_aos_to::<P>(input(), out(), work, scratch);
                    }

                    if self.normalization != Normalization::None {
                        self.normalize(out());
                    }
                    return;
                }

                let sl = self.parts.scratch_len;
                assert!(
                    work.len() >= sl && scratch.len() >= sl,
                    "work and scratch must hold at least {sl} complex values"
                );
                let (work, scratch) = (&mut work[..sl], &mut scratch[..sl]);

                // Every entry loops over back-to-back signals itself: one call (and at most one
                // dispatch crossing) for the whole batch.
                match (&self.parts.codelet, self.small, self.mixed) {
                    (Some(cp), Some(small), _) => self.small_many.unwrap_or(small)(cp, src, dst, len, dir),
                    (Some(cp), None, Some(mixed)) => mixed(cp, src, dst, len, work, dir),
                    (Some(_), None, None) => unreachable!("a codelet plan without an entry point"),
                    (None, _, _) => match &self.parts.kind {
                        SingleKind::Lane0(p) => {
                            copy_in();
                            for x in out().chunks_exact_mut(n) {
                                self.run_lane0(p, x, scratch);
                            }
                        }
                        SingleKind::Planar => self.run_single(src, dst, count, work, scratch, false),
                        SingleKind::SmallTwoPass(tp) => {
                            let (p1, p2) = self.two.expect("a small two-pass plan has its entries");
                            let mut t = 0;
                            while t < count {
                                // SAFETY: signal `t` is inside both buffers. The two may be the same
                                // memory, so the shared view ends before the mutable one starts.
                                unsafe {
                                    p1(tp, &*core::ptr::slice_from_raw_parts(src.add(t * n), n), work);
                                    p2(tp, work, &mut *core::ptr::slice_from_raw_parts_mut(dst.add(t * n), n));
                                }
                                t += 1;
                            }
                        }
                        _ => {
                            let mut t = 0;
                            while t < count {
                                // SAFETY: signal `t` is inside both buffers.
                                unsafe { self.run_kind(src.add(t * n), dst.add(t * n), work, scratch, false) };
                                t += 1;
                            }
                        }
                    },
                }

                if self.normalization != Normalization::None {
                    self.normalize(out());
                }
            }

            /// [`Self::execute`] out of place: `input` is left untouched, `output` receives
            /// the spectrum. Every path reads `input` and writes `output` directly except the
            /// lane-0 one (scalar code for lengths no vector path covers), which copies first.
            ///
            /// # Panics
            ///
            /// As [`Self::execute`], with `input` and `output` both `len()` long.
            pub fn execute_to(&self, input: &[Complex<$E>], output: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                let n = self.parts.len;
                let need = self.scratch_len();
                if !((input.len() == n) & (output.len() == n) & (scratch.len() >= need)) {
                    single_len_mismatch(n, need, input.len(), output.len(), scratch.len());
                }

                // SAFETY: two distinct borrows of `len()` values.
                unsafe { self.run_to(input.as_ptr(), output.as_mut_ptr(), scratch, false) };
            }

            /// [`Self::execute_to`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `input` or `output` does not hold exactly `len()` values, or `scratch` is
            /// shorter than [`Self::scratch_len`]. Nothing is written in that case.
            pub fn try_execute_to(
                &self,
                input: &[Complex<$E>],
                output: &mut [Complex<$E>],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let n = self.parts.len;
                if input.len() != n {
                    return Err(ExecuteError::Input { expected: n, found: input.len() });
                }
                if output.len() != n {
                    return Err(ExecuteError::Output { expected: n, found: output.len() });
                }
                let needed = self.scratch_len();
                if scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }

                self.execute_to(input, output, scratch);
                Ok(())
            }

            /// [`Self::execute_to`] that may use `input` as scratch, leaving it holding anything,
            /// when this plan is [`InputPolicy::Destroy`]: `scratch` then needs only
            /// [`Self::destroying_scratch_len`], which for the large two-pass kind is only its
            /// strip buffers (the intermediate lives in `input`). The output is bit-identical to
            /// [`Self::execute_to`]'s. A [`InputPolicy::Preserve`] plan runs [`Self::execute_to`].
            ///
            /// # Panics
            ///
            /// As [`Self::execute_to`], with `scratch` [`Self::destroying_scratch_len`] long.
            pub fn execute_to_destroying(&self, input: &mut [Complex<$E>], output: &mut [Complex<$E>], scratch: &mut AlignedComplex<$E>) {
                let destroy = self.input == InputPolicy::Destroy;
                let n = self.parts.len;
                let need = if destroy { self.destroying_scratch_len() } else { self.scratch_len() };
                if !((input.len() == n) & (output.len() == n) & (scratch.len() >= need)) {
                    single_len_mismatch(n, need, input.len(), output.len(), scratch.len());
                }

                // SAFETY: two distinct borrows of `len()` values, and `input` is writable.
                unsafe { self.run_to(input.as_mut_ptr().cast_const(), output.as_mut_ptr(), scratch, destroy) };
            }

            /// [`Self::execute_to_destroying`], reporting a wrong buffer instead of panicking.
            ///
            /// # Errors
            ///
            /// If `input` or `output` does not hold exactly `len()` values, or `scratch` is
            /// shorter than [`Self::destroying_scratch_len`] (for an [`InputPolicy::Destroy`]
            /// plan, else [`Self::scratch_len`]). Nothing is written in that case.
            pub fn try_execute_to_destroying(
                &self,
                input: &mut [Complex<$E>],
                output: &mut [Complex<$E>],
                scratch: &mut AlignedComplex<$E>,
            ) -> Result<(), crate::ExecuteError> {
                use crate::ExecuteError;

                let n = self.parts.len;
                if input.len() != n {
                    return Err(ExecuteError::Input { expected: n, found: input.len() });
                }
                if output.len() != n {
                    return Err(ExecuteError::Output { expected: n, found: output.len() });
                }
                let needed = if self.input == InputPolicy::Destroy { self.destroying_scratch_len() } else { self.scratch_len() };
                if scratch.len() < needed {
                    return Err(ExecuteError::Scratch { needed, found: scratch.len() });
                }

                self.execute_to_destroying(input, output, scratch);
                Ok(())
            }

            /// The normalization pass, out of line so the unnormalized path stays lean.
            #[inline(never)]
            fn normalize(&self, aos: &mut [Complex<$E>]) {
                let f = <$E as FftReal>::from_f64(normalization_scale(self.normalization, self.parts.len));
                flush_switch!(P, SinglePlan::<$E>::scale_default(aos, f), [SinglePlan::<$E>::scale_any], (aos, f));
            }
        }
    };
}

impl_execute!(
    f32,
    f32xN,
    run_batched_f32,
    run_single_f32,
    run_codelet_f32,
    run_mixed_f32,
    run_aos_f32,
    run_scale_f32,
    lane0_f32,
    f32x4,
    4,
    run_small_f32,
    f32x4,
    f32x4,
    f32x8,
    f32x16,
    run_two1_f32,
    run_two2_f32,
    run_small_many_f32
);
impl_execute!(
    f64,
    f64xN,
    run_batched_f64,
    run_single_f64,
    run_codelet_f64,
    run_mixed_f64,
    run_aos_f64,
    run_scale_f64,
    lane0_f64,
    f64x2,
    2,
    run_small_f64,
    f64x2,
    f64x4,
    f64x8,
    f64x16,
    run_two1_f64,
    run_two2_f64,
    run_small_many_f64
);

impl<E: FftReal, P: FftPolicy> SinglePlan<E, P> {
    /// The transform length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.parts.len
    }

    /// Whether this plans a zero-length transform. (It never does, but clippy wants the pair.)
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.parts.len == 0
    }

    /// Complex values of scratch [`SinglePlan::execute`] and [`SinglePlan::execute_to`] need
    /// (two working buffers, the second [`ALIGN`](crate::ALIGN)-aligned).
    #[inline(always)]
    #[must_use]
    pub fn scratch_len(&self) -> usize {
        crate::buffers::pair_len::<E>(self.parts.scratch_len, self.parts.scratch_len)
    }

    /// Complex values of scratch [`SinglePlan::execute_to_destroying`] needs: for a
    /// [`InputPolicy::Destroy`] plan of the large two-pass kind only the strip buffers (the
    /// input holds the intermediate). Otherwise [`Self::scratch_len`].
    #[inline(always)]
    #[must_use]
    pub fn destroying_scratch_len(&self) -> usize {
        crate::buffers::pair_len::<E>(self.destroy_half, self.destroy_half)
    }

    /// Zeroed scratch of [`Self::scratch_len`].
    #[must_use]
    pub fn make_scratch(&self) -> AlignedComplex<E> {
        AlignedComplex::zeroed(self.scratch_len())
    }

    /// Zeroed scratch of [`Self::destroying_scratch_len`].
    #[must_use]
    pub fn make_destroying_scratch(&self) -> AlignedComplex<E> {
        AlignedComplex::zeroed(self.destroying_scratch_len())
    }

    /// Each of the two working buffers one in-place or preserving transform needs.
    #[inline(always)]
    pub(crate) fn work_half(&self) -> usize {
        self.parts.scratch_len
    }

    /// The block width the plan runs at: the native lane count, or the narrow one when only
    /// the half-width planar path covers the length.
    #[doc(hidden)]
    #[must_use]
    pub fn block_lanes(&self) -> usize {
        self.parts.lanes
    }

    /// The direction this plan transforms in.
    #[must_use]
    pub fn direction(&self) -> Direction {
        self.direction
    }

    /// What [`SinglePlan::execute_to_destroying`] may do with its input.
    #[must_use]
    pub fn input(&self) -> InputPolicy {
        self.input
    }

    /// Choose the normalization applied after the transform (a separate scaling pass).
    #[must_use]
    pub fn with_normalization(mut self, normalization: Normalization) -> Self {
        self.normalization = normalization;
        self
    }

    /// The normalization applied after the transform.
    #[must_use]
    pub fn normalization(&self) -> Normalization {
        self.normalization
    }
}

/// Each working buffer of [`SinglePlan::destroying_scratch_len`] for `parts` under `input`: a
/// destroying two-pass keeps its intermediate in the input.
fn single_destroy_half<E: FftReal>(parts: &crate::algorithm::single::SingleParts<E>, input: InputPolicy) -> usize {
    match (&parts.kind, input) {
        (crate::algorithm::single::SingleKind::TwoPass(tp), InputPolicy::Destroy) if tp.destroys() => {
            (parts.lanes * tp.destroy_blocks()).min(parts.scratch_len)
        }
        _ => parts.scratch_len,
    }
}

/// The factor `norm` multiplies a length-`n` transform by.
pub(crate) fn normalization_scale(norm: Normalization, n: usize) -> f64 {
    match norm {
        Normalization::None => 1.0,
        Normalization::Unitary => 1.0 / (n as f64),
        // `f64::sqrt` is std-only. A 1-lane Vector is the no_std way to reach it.
        Normalization::Symmetric => 1.0 / Vector::<f64>::splat(n as f64).sqrt().extract::<0>(),
    }
}

/// [`normalization_scale`] at `E`'s own precision: an element wider than `f64` gets every word of
/// `1/n` or `1/sqrt(n)`, not a widened `f64`.
#[inline(always)]
pub(crate) fn element_scale<E: FftReal>(norm: Normalization, n: usize) -> E {
    let s = E::from_f64(normalization_scale(norm, n));

    if const { <E as FftReal>::EPSILON >= f64::EPSILON } {
        return s;
    }

    let n = E::from_f64(n as f64);
    match norm {
        Normalization::None => E::ONE,
        Normalization::Unitary => E::ONE / n,
        // One Newton step on the `f64` root doubles its correct digits.
        Normalization::Symmetric => s + s * (E::ONE - n * s * s) * E::from_f64(0.5),
    }
}

/// Panics unless both buffers start on an [`ALIGN`](crate::buffers::ALIGN) boundary.
#[track_caller]
fn assert_aligned<E>(a: &[Complex<E>], b: &[Complex<E>]) {
    assert!(
        crate::buffers::is_aligned(a) && crate::buffers::is_aligned(b),
        "FFT buffers must be {}-byte aligned; allocate them with AlignedComplex",
        crate::buffers::ALIGN
    );
}

/// Panics unless `output` has `input`'s length, bins and lanes.
#[track_caller]
fn assert_same_layout<E: FftReal>(input: &LaneMajor<E>, output: &LaneMajor<E>) {
    assert_eq!(output.len(), input.len(), "output must match the input length");
    assert!(
        output.bins() == input.bins() && output.lanes() == input.lanes(),
        "output must be laid out like the input: {} bins x {} lanes, got {} x {}",
        input.bins(),
        input.lanes(),
        output.bins(),
        output.lanes()
    );
}

/// The AoS batch length panic, out of line.
#[cold]
#[inline(never)]
#[track_caller]
fn aos_len_mismatch(n: usize, required: usize, data: usize, work: usize, scratch: usize) -> ! {
    panic!(
        "AoS batch needs a non-zero multiple of {n} values and work/scratch of at least {required}, got data {data}, work {work}, scratch {scratch}"
    );
}
