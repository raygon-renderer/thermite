//! Plan memoization on [`Planner`].
//!
//! Building a plan costs `O(N)` reference-precision twiddles plus table packing, which is
//! far more than one transform at small and mid `N`. The `cached_*` methods return a
//! borrowed [`Arc`] to a plan built once per key: a hit is one small map search and no
//! atomic. Clone the `Arc` to keep the plan past the next planner call. Every plan is
//! immutable after construction and `Send + Sync`, so it can cross threads.
//!
//! The cache lives in the planner, so it lives exactly as long as the planner does, and
//! nothing is pinned process-wide (a 2^24 plan holds a twiddle table of about `N` complex
//! values). It is unbounded. Drop the planner, or use [`Planner::clear_cache`] and
//! [`Planner::retain_cached`], to release plans. A plan is freed once the cache and every
//! caller have dropped their `Arc`.
//!
//! The key is the shape (`len`, or `dims` for N-D), the direction, the normalization, the
//! planner's input policy, and, for the plans whose tables are laid out for this machine's
//! lane count (single, real single, N-D), that lane count. The uncached `plan_*`
//! constructors build a new plan on every call.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::sync::Arc;

use crate::algorithm::real::{RealPlan, RealSinglePlan};
use crate::multidim::{PlanNd, RealPlanNd};
use crate::plan::{Plan, Planner, SinglePlan};
use crate::policy::FftPolicy;
use crate::{Direction, FftReal, InputPolicy, Normalization};

/// Everything besides the shape that selects a plan: direction, normalization, lane count
/// (0 for the lane-independent kinds), input policy. The FFT policy is the planner's type, so
/// every cache holds one policy's plans only.
type Opts = (u8, u8, usize, u8);

/// One 1-D kind's plans, by length and options: a hit is one search.
type Shelf1<V> = BTreeMap<(usize, Opts), Arc<V>>;

/// One N-D kind's plans, by options then shape. Shape is the inner key so a lookup borrows the
/// caller's `&[usize]` and allocates nothing.
type Shelf<V> = BTreeMap<Opts, BTreeMap<Box<[usize]>, Arc<V>>>;

/// A cold planner building with `planner`'s options, for a cache miss.
fn fresh<E: FftReal, P: FftPolicy>(planner: &Planner<E, P>) -> Planner<E, P> {
    let mut p = Planner::for_policy();
    p.input = planner.input;
    p
}

const fn opts(dir: Direction, norm: Normalization, lanes: usize, input: InputPolicy) -> Opts {
    let i = match input {
        InputPolicy::Preserve => 0,
        InputPolicy::Destroy => 1,
    };
    let d = match dir {
        Direction::Forward => 0,
        Direction::Inverse => 1,
    };
    let n = match norm {
        Normalization::None => 0,
        Normalization::Unitary => 1,
        Normalization::Symmetric => 2,
    };
    (d, n, lanes, i)
}

/// The cached plan for `(o, shape)`, built by `build` on a miss.
fn get_or_build<'a, V>(shelf: &'a mut Shelf<V>, o: Opts, shape: &[usize], build: impl FnOnce() -> V) -> &'a Arc<V> {
    let m = shelf.entry(o).or_default();
    if !m.contains_key(shape) {
        m.insert(shape.into(), Arc::new(build()));
    }
    &m[shape]
}

/// The cached 1-D plan for `(len, o)`, built by `build` on a miss.
fn get_or_build1<V>(shelf: &mut Shelf1<V>, len: usize, o: Opts, build: impl FnOnce() -> V) -> &Arc<V> {
    shelf.entry((len, o)).or_insert_with(|| Arc::new(build()))
}

fn shelf_len<V>(shelf: &Shelf<V>) -> usize {
    shelf.values().map(BTreeMap::len).sum()
}

fn shelf_retain<V>(shelf: &mut Shelf<V>, keep: &mut impl FnMut(&[usize]) -> bool) {
    for m in shelf.values_mut() {
        m.retain(|shape, _| keep(shape));
    }
    shelf.retain(|_, m| !m.is_empty());
}

/// A [`Planner`]'s memoized plans, one shelf per plan kind.
pub(crate) struct PlanCache<E: FftReal, P: FftPolicy> {
    plan: Shelf1<Plan<E, P>>,
    real: Shelf1<RealPlan<E, P>>,
    single: Shelf1<SinglePlan<E, P>>,
    real_single: Shelf1<RealSinglePlan<E, P>>,
    nd: Shelf<PlanNd<E, P>>,
    real_nd: Shelf<RealPlanNd<E, P>>,
    /// This machine's lane count, queried on first use (0 until then).
    lanes: usize,
}

impl<E: FftReal, P: FftPolicy> PlanCache<E, P> {
    pub(crate) const fn new() -> Self {
        Self {
            plan: BTreeMap::new(),
            real: BTreeMap::new(),
            single: BTreeMap::new(),
            real_single: BTreeMap::new(),
            nd: BTreeMap::new(),
            real_nd: BTreeMap::new(),
            lanes: 0,
        }
    }

    fn len(&self) -> usize {
        self.plan.len()
            + self.real.len()
            + self.single.len()
            + self.real_single.len()
            + shelf_len(&self.nd)
            + shelf_len(&self.real_nd)
    }

    /// The cached lane count, or `query()` on first use.
    #[inline(always)]
    fn lanes(&mut self, query: fn() -> usize) -> usize {
        if self.lanes == 0 {
            self.lanes = query();
        }
        self.lanes
    }
}

impl<E: FftReal, P: FftPolicy> Clone for PlanCache<E, P> {
    fn clone(&self) -> Self {
        Self {
            plan: self.plan.clone(),
            real: self.real.clone(),
            single: self.single.clone(),
            real_single: self.real_single.clone(),
            nd: self.nd.clone(),
            real_nd: self.real_nd.clone(),
            lanes: self.lanes,
        }
    }
}

impl<E: FftReal, P: FftPolicy> core::fmt::Debug for PlanCache<E, P> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PlanCache").field("plans", &self.len()).finish()
    }
}

impl<E: FftReal, P: FftPolicy> Planner<E, P> {
    /// The cached [`Planner::plan`] for `len`, with `norm` applied.
    ///
    /// # Panics
    ///
    /// As [`Planner::plan`].
    pub fn cached_plan(&mut self, len: usize, dir: Direction, norm: Normalization) -> &Arc<Plan<E, P>> {
        let cold = fresh(self);
        let o = opts(dir, norm, 0, self.input);
        get_or_build1(&mut self.cache.plan, len, o, || cold.plan(len, dir).with_normalization(norm))
    }

    /// The cached [`Planner::plan_real`] for `len`, with `norm` applied.
    ///
    /// # Panics
    ///
    /// As [`Planner::plan_real`].
    pub fn cached_real(&mut self, len: usize, dir: Direction, norm: Normalization) -> &Arc<RealPlan<E, P>> {
        let cold = fresh(self);
        let o = opts(dir, norm, 0, self.input);
        get_or_build1(&mut self.cache.real, len, o, || cold.plan_real(len, dir).with_normalization(norm))
    }

    /// Plans this planner holds, over every kind.
    #[must_use]
    pub fn cached_count(&self) -> usize {
        self.cache.len()
    }

    /// Drop every cached plan. Plans still held by callers stay alive until they drop them.
    pub fn clear_cache(&mut self) {
        self.cache = PlanCache::new();
    }

    /// Keep only the cached plans whose shape passes `keep`: `&[len]` for a 1-D plan, the
    /// dimensions for an N-D one. For example `retain_cached(|s| s.iter().product::<usize>() <= 1 << 16)`
    /// evicts the large plans.
    pub fn retain_cached(&mut self, mut keep: impl FnMut(&[usize]) -> bool) {
        let c = &mut self.cache;
        c.plan.retain(|k, _| keep(&[k.0]));
        c.real.retain(|k, _| keep(&[k.0]));
        c.single.retain(|k, _| keep(&[k.0]));
        c.real_single.retain(|k, _| keep(&[k.0]));
        shelf_retain(&mut c.nd, &mut keep);
        shelf_retain(&mut c.real_nd, &mut keep);
    }
}

/// Stamps the cached forms of the per-element-type constructors.
macro_rules! impl_cached {
    ($E:ty) => {
        impl<P: FftPolicy> Planner<$E, P> {
            /// The cached [`Planner::plan_single`] for `len`, with `norm` applied.
            ///
            /// # Panics
            ///
            /// Panics if `len` is zero.
            pub fn cached_single(&mut self, len: usize, dir: Direction, norm: Normalization) -> &Arc<SinglePlan<$E, P>> {
                let cold = fresh(self);
                let o = opts(dir, norm, self.cache.lanes(Plan::<$E>::lanes), self.input);
                get_or_build1(&mut self.cache.single, len, o, || cold.plan_single(len, dir).with_normalization(norm))
            }

            /// The cached [`Planner::plan_real_single`] for `len`, with `norm` applied.
            ///
            /// # Panics
            ///
            /// As [`Planner::plan_real_single`].
            pub fn cached_real_single(
                &mut self,
                len: usize,
                dir: Direction,
                norm: Normalization,
            ) -> &Arc<RealSinglePlan<$E, P>> {
                let cold = fresh(self);
                let o = opts(dir, norm, self.cache.lanes(Plan::<$E>::lanes), self.input);
                get_or_build1(&mut self.cache.real_single, len, o, || {
                    cold.plan_real_single(len, dir).with_normalization(norm)
                })
            }

            /// The cached [`Planner::plan_nd`] for `dims`, with `norm` applied.
            ///
            /// # Panics
            ///
            /// As [`Planner::plan_nd`].
            pub fn cached_nd(&mut self, dims: &[usize], dir: Direction, norm: Normalization) -> &Arc<PlanNd<$E, P>> {
                let cold = fresh(self);
                let o = opts(dir, norm, self.cache.lanes(Plan::<$E>::lanes), self.input);
                get_or_build(&mut self.cache.nd, o, dims, || cold.plan_nd(dims, dir).with_normalization(norm))
            }

            /// The cached [`Planner::plan_real_nd`] for `dims`, with `norm` applied.
            ///
            /// # Panics
            ///
            /// As [`Planner::plan_real_nd`].
            pub fn cached_real_nd(&mut self, dims: &[usize], dir: Direction, norm: Normalization) -> &Arc<RealPlanNd<$E, P>> {
                let cold = fresh(self);
                let o = opts(dir, norm, self.cache.lanes(Plan::<$E>::lanes), self.input);
                get_or_build(&mut self.cache.real_nd, o, dims, || {
                    cold.plan_real_nd(dims, dir).with_normalization(norm)
                })
            }
        }
    };
}

impl_cached!(f32);
impl_cached!(f64);

/// Shared plans cross threads.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<Plan<f32>>();
    send_sync::<RealPlan<f32>>();
    send_sync::<SinglePlan<f32>>();
    send_sync::<RealSinglePlan<f32>>();
    send_sync::<PlanNd<f32>>();
    send_sync::<RealPlanNd<f32>>();
    send_sync::<SinglePlan<f64>>();
    send_sync::<RealSinglePlan<f64>>();
};
