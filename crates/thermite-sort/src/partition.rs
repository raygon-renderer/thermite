//! In-place branchless partition, the core of a quicksort.
//!
//! # The scheme
//!
//! Bidirectional and in place, as in BlockQuicksort and vqsort's `Partition`.
//! A prologue lifts one block from each end into registers to open a write
//! hole; the loop then reads from whichever end has more slack and writes both
//! ways into the hole.
//!
//! Two regions cannot use the overlapping-store trick and ride a small fixed
//! stack buffer instead. Both are important for correctness, not just for
//! order. Getting either wrong duplicates and drops keys:
//!
//! - **The ragged tail.** The main loop consumes a whole block per iteration,
//!   so it only terminates when the region it walks is an exact multiple of
//!   one. The trailing `num % block` keys are lifted into the buffer up front,
//!   which also frees their slots for the loop to write into.
//! - **The last two vectors.** Each step needs at least two vectors of slack
//!   between the write cursors, or its two stores overwrite each other's
//!   useful halves. The final stores buffer their keys instead.
//!
//! At the end the buffered left keys fill the hole at the left cursor and the
//! buffered right keys sit directly above them, which is exactly where the two
//! cursors meet.
//!
//! # One kernel, one or two streams
//!
//! The kernel is generic over [`Streams`]: the bundle of data that moves as a
//! unit per lane. For the plain sort that is the key vector alone, and for the
//! key-value sort it is the key vector plus a payload vector riding the same
//! masks. There is deliberately **one** copy of the partition. A second
//! kernel would drift from this one silently, and the test suite could not
//! catch it because both would be correct partitions (the `examples/counts`
//! lesson). The key-only instantiation is verified to compile to the same
//! machine code as the pre-`Streams` version.
//!
//! The payload never enters a comparison: every mask is computed from keys,
//! and the payload is compressed and stored with those masks. A payload
//! narrower in memory than in registers (the K64V32 shape) widens on load and
//! narrows on store (one `vpmovzxdq` / `vshufps` per vector on AVX2), so the
//! in-register payload is literally a key vector: same type, same mask, and no
//! cross-width mask cast exists anywhere. Sharing the type is also what lets
//! the hot compress move both streams under one shared compaction plan
//! (`compress_n::<2>`).
//!
//! # Why this needs no hardware compress
//!
//! Partitioning looks like it wants `vpcompressd`, which does not exist below
//! AVX-512. It turns out the table-based path is the better one per vector
//! anyway.
//!
//! Thermite's [`compress`](thermite::vector::GenericVector::compress) resolves
//! its permutation from a table whose rows **stably partition** the lanes:
//! selected lanes first in order, then unselected lanes, also in order. Both
//! sides survive. So one `compress` plus two full-vector stores partitions a
//! whole vector. The selected prefix lands at the left cursor, the unselected
//! suffix at the right cursor, and the overlap between them is slack that
//! later iterations overwrite.
//!
//! `vpcompressd` keeps only the selected side, so a native-compress target has
//! to issue _two_ compress-stores per vector. vqsort carries both paths and
//! picks the table one wherever compress-is-partition holds, including on
//! AVX-512 for 64-bit lanes.
//!
//! That property is important and invisible to most tests, so
//! `tests/compress_is_partition.rs` pins it across every mask value on every
//! x86 tier: a `compress` that merely left-packed would pass every
//! stream-compaction test in the tree while silently destroying half of each
//! partition step.

use core::mem::MaybeUninit;

use thermite::element::{Element, IntegerElement};
use thermite::prelude::*;
use thermite::sort::SortOrder;
use thermite::vector::CastVector;

/// Vectors consumed per loop iteration. Two is enough to saturate memory
/// bandwidth, but four sorts measurably faster; vqsort uses four as well.
pub const UNROLL: usize = 4;

// Software prefetch, as vqsort does it (3 blocks ahead on whichever side was
// just read), was tried here and did not pay: no gain on a Zen 3, which
// already tracks both streams, and it costs an instruction per block plus
// prefetch-queue pressure. It may still be worth it on a machine with weaker
// hardware prefetchers. The loop waits on memory rather than on compute, and
// the right-hand cursor walks downwards, which prefetchers chase less eagerly.
// `thermite::backend::prefetch::prefetch::<3, false>` is the call, and it is
// safe for out-of-bounds addresses, which is what makes naming one three
// blocks past the end legal.

/// Stack scratch, in elements. Must hold the ragged tail (`< UNROLL * LANES`)
/// plus the final two vectors' keys, i.e. `(UNROLL + 2) * LANES`. Sized for
/// 32-lane registers with room to spare, and checked in debug rather than
/// trusted.
const BUF: usize = 256;

/// Partition `keys` around `pivot`, returning the index where the right side
/// begins: everything below it sorts before the pivot under `O`, everything
/// from it does not.
///
/// O(1) additional storage. The scratch is a fixed stack array, never
/// proportional to the input.
#[thermite::dispatch(V)]
pub fn partition<V: NumericVector, O: SortOrder>(keys: &mut [V::Element], pivot: V) -> usize
where
    V::Element: PartialOrd,
{
    partition_by::<V, V, PivotLeft<O, false>, NoHarvest>(keys.as_mut_ptr(), keys.len(), pivot).0
}

/// Partition with keys _equal_ to the pivot sent left instead of right.
///
/// Used when the pivot is known to be the minimum of the range, which makes
/// this consume an entire run of duplicates in one pass, so a k-distinct input
/// costs `O(n * k)` rather than degrading. It is the same kernel and the same
/// machine code as [`partition`], with `cmp_le` in place of `cmp_lt`.
#[thermite::dispatch(V)]
pub fn partition_equal<V: NumericVector, O: SortOrder>(keys: &mut [V::Element], pivot: V) -> usize
where
    V::Element: PartialOrd,
{
    partition_by::<V, V, PivotLeft<O, true>, NoHarvest>(keys.as_mut_ptr(), keys.len(), pivot).0
}

/// [`partition_equal`] that also reports whether every key sent RIGHT is one
/// value (see [`Harvest`]). When it is, the remainder is a single run, already
/// sorted in place, and the caller can stop instead of spending a
/// no-op `partition` plus another `partition_equal` discovering that.
#[thermite::dispatch(V)]
pub fn partition_equal_uniform<V: NumericVector, O: SortOrder>(keys: &mut [V::Element], pivot: V) -> (usize, bool)
where
    V::Element: PartialOrd,
{
    partition_by::<V, V, PivotLeft<O, true>, UniformRight<V, O>>(keys.as_mut_ptr(), keys.len(), pivot)
}

/// [`partition_equal_kv`] with the right-side-uniform report (see
/// [`partition_equal_uniform`]).
#[thermite::dispatch(VK)]
pub fn partition_equal_kv_uniform<VK, PM, O: SortOrder>(
    keys: &mut [VK::Element],
    vals: &mut [PM::Element],
    pivot: VK,
) -> (usize, bool)
where
    VK: NumericVector + CastVector<PM>,
    VK::Element: IntegerElement,
    PM: GenericVector<Lanes = VK::Lanes>,
    PM::Element: IntegerElement,
{
    assert_eq!(keys.len(), vals.len());
    partition_by::<VK, Kv<VK, PM>, PivotLeft<O, true>, UniformRight<VK, O>>(
        (keys.as_mut_ptr(), vals.as_mut_ptr()),
        keys.len(),
        pivot,
    )
}

/// Sweep _unordered_ keys (float NaN) to the back of the slice, returning
/// the length of the ordered prefix.
///
/// Same kernel as [`partition`], with the predicate "is ordered" instead of a
/// pivot comparison: a value is unordered iff it does not equal itself, so
/// `v.cmp_eq(v)` masks the keepers with no per-type code, including for
/// composite vectors, whose comparisons delegate to their value part. Order
/// direction plays no role: NaNs go last for both.
///
/// Key bit patterns are preserved (everything moves through whole-lane
/// permutes and stores), so the result is a permutation of the input.
#[thermite::dispatch(V)]
pub fn partition_unordered_last<V: NumericVector>(keys: &mut [V::Element]) -> usize {
    partition_by::<V, V, OrderedLeft, NoHarvest>(keys.as_mut_ptr(), keys.len(), V::ZERO).0
}

/// [`partition`] over a key slice and a payload slice moving together.
///
/// The payload never enters a comparison. It is compressed and stored under
/// the key-derived masks. `PM` is the payload's memory vector type: same
/// element width as the key for a full-width payload (the casts are
/// identities), or narrower (K64V32), in which case the in-register payload
/// stays key-width and only the loads/stores convert.
///
/// **Integer elements only**, as a bound. The load/store conversion is a
/// numeric cast, and integer zero/sign-extend + truncate round-trips exactly
/// where a float conversion would rewrite the payload's bits. Float keys are
/// served by the cached-key layer's order-preserving bit transforms instead,
/// which also keeps NaN handling out of the key-value path entirely.
#[thermite::dispatch(VK)]
pub fn partition_kv<VK, PM, O: SortOrder>(keys: &mut [VK::Element], vals: &mut [PM::Element], pivot: VK) -> usize
where
    VK: NumericVector + CastVector<PM>,
    VK::Element: IntegerElement,
    PM: GenericVector<Lanes = VK::Lanes>,
    PM::Element: IntegerElement,
{
    assert_eq!(keys.len(), vals.len());
    partition_by::<VK, Kv<VK, PM>, PivotLeft<O, false>, NoHarvest>(
        (keys.as_mut_ptr(), vals.as_mut_ptr()),
        keys.len(),
        pivot,
    )
    .0
}

/// [`partition_equal`] with a payload stream. See [`partition_kv`].
#[thermite::dispatch(VK)]
pub fn partition_equal_kv<VK, PM, O: SortOrder>(keys: &mut [VK::Element], vals: &mut [PM::Element], pivot: VK) -> usize
where
    VK: NumericVector + CastVector<PM>,
    VK::Element: IntegerElement,
    PM: GenericVector<Lanes = VK::Lanes>,
    PM::Element: IntegerElement,
{
    assert_eq!(keys.len(), vals.len());
    partition_by::<VK, Kv<VK, PM>, PivotLeft<O, true>, NoHarvest>(
        (keys.as_mut_ptr(), vals.as_mut_ptr()),
        keys.len(),
        pivot,
    )
    .0
}

/// How [`partition_by`] decides which side a key belongs on. The vector and
/// scalar answers must agree lane-for-lane; the scalar form serves the short
/// fallback path.
pub(crate) trait PartitionPredicate<V: NumericVector> {
    /// Mask of lanes that belong on the LEFT.
    fn left(v: V, pivot: V) -> V::Mask;
    /// Scalar twin of [`left`](Self::left).
    fn left_one(k: &V::Element, pivot: V) -> bool;
}

/// The quicksort predicate: lanes that sort before the pivot under `O` go
/// left. `INCLUSIVE` decides whether keys equal to the pivot do too. The
/// order picks the comparison, so descending needs no special case.
pub(crate) struct PivotLeft<O, const INCLUSIVE: bool>(core::marker::PhantomData<O>);

impl<V: NumericVector, O: SortOrder, const INCLUSIVE: bool> PartitionPredicate<V> for PivotLeft<O, INCLUSIVE>
where
    V::Element: PartialOrd,
{
    #[inline(always)]
    fn left(v: V, pivot: V) -> V::Mask {
        thermite::const_match! { (O::IS_ASCENDING, INCLUSIVE);
            (true, false) => v.cmp_lt(pivot),
            (true, true) => v.cmp_le(pivot),
            (false, false) => v.cmp_gt(pivot),
            _ => v.cmp_ge(pivot),
        }
    }

    #[inline(always)]
    fn left_one(k: &V::Element, pivot: V) -> bool {
        let p = pivot.extractv(0);
        thermite::const_match! { (O::IS_ASCENDING, INCLUSIVE);
            (true, false) => *k < p,
            (true, true) => *k <= p,
            (false, false) => *k > p,
            _ => *k >= p,
        }
    }
}

/// The NaN-sweep predicate: ordered lanes go left, unordered (NaN) right.
/// The pivot is ignored. On integer vectors `left` is always all-true.
pub(crate) struct OrderedLeft;

impl<V: NumericVector> PartitionPredicate<V> for OrderedLeft {
    #[inline(always)]
    fn left(v: V, _pivot: V) -> V::Mask {
        v.cmp_eq(v)
    }

    #[inline(always)]
    fn left_one(k: &V::Element, _pivot: V) -> bool {
        // `partial_cmp` with itself is `None` exactly for unordered values.
        k.partial_cmp(k).is_some()
    }
}

/// Facts harvested from a partition pass that is being paid for anyway.
///
/// On few-unique input the cost is pass _count_, not pass speed. Without
/// this report, one extra pass over a 16-value input is spent _discovering_
/// that a sub-range is uniform: a `partition` that moves nothing, then a
/// `partition_equal` that rewrites everything. Speculative scanning for that
/// fact is slower, since partitioning clusters equal keys and a scan fails
/// late exactly on the input it targets. The harvest gets the same fact from inside the equal-run
/// partition instead: two running extremes ride the loop's spare FP slots,
/// and at the end the pass reports whether every key it sent RIGHT is one
/// value, in which case the caller's remainder is already sorted and both
/// discovery passes die.
///
/// [`NoHarvest`] keeps the plain partitions' machine code untouched: uniform
/// input never executes an accumulating monomorphization at all, which is
/// what makes this free for every other distribution _by construction_.
pub(crate) trait Harvest<VK: NumericVector> {
    fn new() -> Self;

    /// A full vector, `left` naming the lanes sent left.
    fn feed(&mut self, v: VK, left: VK::Mask);

    /// A partial vector: lanes outside `valid` belong to another feed (the
    /// ragged tail's overlap) and must not contaminate the accumulators.
    fn feed_partial(&mut self, v: VK, left: VK::Mask, valid: VK::Mask);

    /// One key, for the scalar short-run path.
    fn feed_one(&mut self, k: VK::Element, left: bool);

    /// Whether every key sent right was the same value. Meaningless when the
    /// right side is empty. Callers see that as a full-range split and never
    /// consult the flag.
    fn right_uniform(self) -> bool;
}

/// The inert harvest: every method a no-op, everything folds away. The plain
/// partition's instantiation.
pub(crate) struct NoHarvest;

impl<VK: NumericVector> Harvest<VK> for NoHarvest {
    #[inline(always)]
    fn new() -> Self {
        NoHarvest
    }

    #[inline(always)]
    fn feed(&mut self, _v: VK, _left: VK::Mask) {}

    #[inline(always)]
    fn feed_partial(&mut self, _v: VK, _left: VK::Mask, _valid: VK::Mask) {}

    #[inline(always)]
    fn feed_one(&mut self, _k: VK::Element, _left: bool) {}

    #[inline(always)]
    fn right_uniform(self) -> bool {
        false
    }
}

/// Track whether the right side is a single value: `far` accumulates the
/// range's extreme _away_ from the pivot over every lane (valid unmasked,
/// because under the equal-run precondition all left keys equal the pivot,
/// which cannot be the far extreme of a nonempty right side), `near` the right
/// side's extreme _toward_ the pivot, with left lanes fed the neutral
/// sentinel. Right uniform iff the two reduce to the same element.
///
/// Three vector ops per fed vector (`last`, `select`, `first`). The loop
/// runs well above its compute floor, so they ride slack.
pub(crate) struct UniformRight<VK, O> {
    far: VK,
    near: VK,
    _o: core::marker::PhantomData<O>,
}

impl<VK: NumericVector, O: SortOrder> Harvest<VK> for UniformRight<VK, O> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            far: O::first_value::<VK>(),
            near: O::last_value::<VK>(),
            _o: core::marker::PhantomData,
        }
    }

    #[inline(always)]
    fn feed(&mut self, v: VK, left: VK::Mask) {
        self.far = O::vector_last(self.far, v);
        self.near = O::vector_first(self.near, left.select(O::last_value::<VK>(), v));
    }

    #[inline(always)]
    fn feed_partial(&mut self, v: VK, left: VK::Mask, valid: VK::Mask) {
        self.far = O::vector_last(self.far, valid.select(v, O::first_value::<VK>()));
        self.near = O::vector_first(self.near, (left | !valid).select(O::last_value::<VK>(), v));
    }

    #[inline(always)]
    fn feed_one(&mut self, k: VK::Element, left: bool) {
        let m = <VK::Mask as GenericMask>::from_native_bitmask(if left { u64::MAX } else { 0 });
        self.feed(VK::splat(k), m);
    }

    #[inline(always)]
    fn right_uniform(self) -> bool {
        let (far, near) = if const { O::IS_ASCENDING } {
            (self.far.max_element(), self.near.min_element())
        } else {
            (self.far.min_element(), self.near.max_element())
        };
        far == near
    }
}

/// The data that moves as one unit through the partition: the key vector,
/// plus whatever rides along under the key-derived masks.
///
/// Two implementors: a bare key vector (the plain sort, where every method is
/// exactly the operation a key-only kernel would spell inline), and [`Kv`],
/// a key+payload pair. The kernel itself never mentions the payload. It
/// computes masks from [`key`](Self::key) and moves `Self` values around, so
/// there is a single copy of the partition for both shapes.
///
/// All methods are `#[inline(always)]` leaf operations. The trait exists to
/// be monomorphized away.
pub(crate) trait Streams<VK: NumericVector>: Copy {
    /// Pointer bundle to the underlying slice(s).
    type Ptr: Copy;
    /// Stack scratch for both cold-path sides.
    type Bufs;

    /// Uninitialized scratch. Deliberately not zeroed: only the counted
    /// prefixes are ever read, and zeroing is a per-call `memset` tax
    /// (section 8m of the handoff).
    fn make_bufs() -> Self::Bufs;

    /// A zero bundle, for initializing the prologue arrays.
    fn zero() -> Self;

    /// Load the bundle starting at element `i`.
    ///
    /// # Safety
    /// `[i, i + LANES)` must be in bounds for every stream.
    unsafe fn load(ptr: Self::Ptr, i: usize) -> Self;

    /// The key vector, the only stream that ever enters a comparison.
    fn key(self) -> VK;

    /// Compress every stream by the same key-derived mask.
    fn compress(self, m: VK::Mask) -> Self;

    /// The two overlapping full stores of the hot path: the same bundle at
    /// element offsets `a` and `b`.
    ///
    /// # Safety
    /// `[a, a + LANES)` and `[b, b + LANES)` must be in bounds for every
    /// stream.
    unsafe fn store2(self, ptr: Self::Ptr, a: usize, b: usize);

    /// Append this bundle's lanes under `left` to the left scratch at
    /// element `n_l`, and under `right` to the right scratch at `n_r`, as
    /// full-vector stores whose tails are junk.
    ///
    /// # Safety
    /// `n_l + LANES <= BUF` and `n_r + LANES <= BUF`.
    unsafe fn append(self, left: VK::Mask, right: VK::Mask, bufs: &mut Self::Bufs, n_l: usize, n_r: usize);

    /// Copy the counted scratch prefixes back: left keys at element `at`,
    /// right keys directly above them.
    ///
    /// # Safety
    /// `[at, at + n_l + n_r)` must be in bounds for every stream, and the
    /// prefixes must have been written by [`append`](Self::append).
    unsafe fn drain(bufs: &Self::Bufs, n_l: usize, n_r: usize, ptr: Self::Ptr, at: usize);

    /// Read the key at element `i`, for the scalar short-run path.
    ///
    /// # Safety
    /// `i` must be in bounds.
    unsafe fn key_one(ptr: Self::Ptr, i: usize) -> VK::Element;

    /// Swap elements `i` and `j` in every stream.
    ///
    /// # Safety
    /// Both must be in bounds.
    unsafe fn swap_one(ptr: Self::Ptr, i: usize, j: usize);
}

/// The plain sort: the bundle is the key vector itself.
impl<V: NumericVector> Streams<V> for V {
    type Ptr = *mut V::Element;
    type Bufs = ([MaybeUninit<V::Element>; BUF], [MaybeUninit<V::Element>; BUF]);

    #[inline(always)]
    fn make_bufs() -> Self::Bufs {
        (
            [MaybeUninit::<V::Element>::uninit(); BUF],
            [MaybeUninit::<V::Element>::uninit(); BUF],
        )
    }

    #[inline(always)]
    fn zero() -> Self {
        V::ZERO
    }

    #[inline(always)]
    unsafe fn load(ptr: Self::Ptr, i: usize) -> Self {
        unsafe { V::load_unaligned(ptr.add(i)) }
    }

    #[inline(always)]
    fn key(self) -> V {
        self
    }

    #[inline(always)]
    fn compress(self, m: V::Mask) -> Self {
        GenericVector::compress(self, m)
    }

    #[inline(always)]
    unsafe fn store2(self, ptr: Self::Ptr, a: usize, b: usize) {
        unsafe {
            self.store_unaligned(ptr.add(a));
            self.store_unaligned(ptr.add(b));
        }
    }

    #[inline(always)]
    unsafe fn append(self, left: V::Mask, right: V::Mask, bufs: &mut Self::Bufs, n_l: usize, n_r: usize) {
        // Selected lanes pack to the front of a `compress`, in order.
        //
        // _n: NOT a candidate. `_n` shares one MASK across N data vectors,
        // and here it is one data vector under two masks. Two of the three callers
        // pass exact complements (`left, !left`), which a future
        // "compress_parts" (front and tail of a single plan) would serve. The
        // ragged-tail caller passes `left & valid` and `valid & !left`, which
        // are complementary only within `valid`.
        let l = GenericVector::compress(self, left);
        let r = GenericVector::compress(self, right);
        unsafe {
            l.store_unaligned(bufs.0.as_mut_ptr().add(n_l).cast::<V::Element>());
            r.store_unaligned(bufs.1.as_mut_ptr().add(n_r).cast::<V::Element>());
        }
    }

    #[inline(always)]
    unsafe fn drain(bufs: &Self::Bufs, n_l: usize, n_r: usize, ptr: Self::Ptr, at: usize) {
        unsafe {
            core::ptr::copy_nonoverlapping(bufs.0.as_ptr().cast::<V::Element>(), ptr.add(at), n_l);
            core::ptr::copy_nonoverlapping(bufs.1.as_ptr().cast::<V::Element>(), ptr.add(at + n_l), n_r);
        }
    }

    #[inline(always)]
    unsafe fn key_one(ptr: Self::Ptr, i: usize) -> V::Element {
        unsafe { *ptr.add(i) }
    }

    #[inline(always)]
    unsafe fn swap_one(ptr: Self::Ptr, i: usize, j: usize) {
        unsafe { core::ptr::swap(ptr.add(i), ptr.add(j)) }
    }
}

/// The key-value bundle: a key vector `VK` and a payload riding **in the key's
/// own vector type**, with the payload stored in memory as `PM`.
///
/// The in-register payload is a `VK`, not a separate type: it carries the
/// key's lane width so its mask is literally the key's mask (no cross-width
/// mask machinery exists or is needed), and sharing the type is what lets the
/// hot compress move both streams through one shared compaction plan (see
/// [`compress`](Streams::compress)). `PM` is the payload's _memory_ type:
/// equal to `VK` for a full-width payload (K64V64, where the casts are
/// identities and fold away), or the narrow type for K64V32, where loads widen
/// (`vpmovzxdq`) and stores narrow (`vshufps`) at one instruction per vector.
/// Memory traffic stays at the narrow width, which is the point.
#[derive(Clone, Copy)]
pub(crate) struct Kv<VK, PM> {
    k: VK,
    p: VK,
    _pm: core::marker::PhantomData<PM>,
}

impl<VK, PM> Streams<VK> for Kv<VK, PM>
where
    VK: NumericVector + CastVector<PM>,
    PM: GenericVector<Lanes = VK::Lanes>,
{
    type Ptr = (*mut VK::Element, *mut PM::Element);
    #[allow(clippy::type_complexity)]
    type Bufs = (
        [MaybeUninit<VK::Element>; BUF],
        [MaybeUninit<VK::Element>; BUF],
        [MaybeUninit<PM::Element>; BUF],
        [MaybeUninit<PM::Element>; BUF],
    );

    #[inline(always)]
    fn make_bufs() -> Self::Bufs {
        (
            [MaybeUninit::<VK::Element>::uninit(); BUF],
            [MaybeUninit::<VK::Element>::uninit(); BUF],
            [MaybeUninit::<PM::Element>::uninit(); BUF],
            [MaybeUninit::<PM::Element>::uninit(); BUF],
        )
    }

    #[inline(always)]
    fn zero() -> Self {
        Self {
            k: VK::ZERO,
            p: VK::ZERO,
            _pm: core::marker::PhantomData,
        }
    }

    #[inline(always)]
    unsafe fn load(ptr: Self::Ptr, i: usize) -> Self {
        unsafe {
            Self {
                k: VK::load_unaligned(ptr.0.add(i)),
                p: VK::cast_from(PM::load_unaligned(ptr.1.add(i))),
                _pm: core::marker::PhantomData,
            }
        }
    }

    #[inline(always)]
    fn key(self) -> VK {
        self.k
    }

    #[inline(always)]
    fn compress(self, m: VK::Mask) -> Self {
        // _n: N=2, one mask across key and payload. Both streams ride the key
        // vector type, so a single compaction plan (movemask + index plan)
        // serves both applies instead of being recomputed per stream. This is
        // the hot path, since `place_stores` calls it once per vector.
        let [k, p] = GenericVector::compress_n::<2>([self.k, self.p], m);
        Self {
            k,
            p,
            _pm: core::marker::PhantomData,
        }
    }

    #[inline(always)]
    unsafe fn store2(self, ptr: Self::Ptr, a: usize, b: usize) {
        let pm: PM = self.p.cast_into();
        unsafe {
            self.k.store_unaligned(ptr.0.add(a));
            self.k.store_unaligned(ptr.0.add(b));
            pm.store_unaligned(ptr.1.add(a));
            pm.store_unaligned(ptr.1.add(b));
        }
    }

    #[inline(always)]
    unsafe fn append(self, left: VK::Mask, right: VK::Mask, bufs: &mut Self::Bufs, n_l: usize, n_r: usize) {
        // _n: N=2 twice, one plan per side, shared across key and payload.
        // `left` and `right` are two different masks over the same data, which
        // `_n` does not cover, so the two sides stay separate calls.
        let [kl, pl] = GenericVector::compress_n::<2>([self.k, self.p], left);
        let [kr, pr] = GenericVector::compress_n::<2>([self.k, self.p], right);
        let vl: PM = pl.cast_into();
        let vr: PM = pr.cast_into();
        unsafe {
            kl.store_unaligned(bufs.0.as_mut_ptr().add(n_l).cast::<VK::Element>());
            kr.store_unaligned(bufs.1.as_mut_ptr().add(n_r).cast::<VK::Element>());
            vl.store_unaligned(bufs.2.as_mut_ptr().add(n_l).cast::<PM::Element>());
            vr.store_unaligned(bufs.3.as_mut_ptr().add(n_r).cast::<PM::Element>());
        }
    }

    #[inline(always)]
    unsafe fn drain(bufs: &Self::Bufs, n_l: usize, n_r: usize, ptr: Self::Ptr, at: usize) {
        unsafe {
            core::ptr::copy_nonoverlapping(bufs.0.as_ptr().cast::<VK::Element>(), ptr.0.add(at), n_l);
            core::ptr::copy_nonoverlapping(bufs.1.as_ptr().cast::<VK::Element>(), ptr.0.add(at + n_l), n_r);
            core::ptr::copy_nonoverlapping(bufs.2.as_ptr().cast::<PM::Element>(), ptr.1.add(at), n_l);
            core::ptr::copy_nonoverlapping(bufs.3.as_ptr().cast::<PM::Element>(), ptr.1.add(at + n_l), n_r);
        }
    }

    #[inline(always)]
    unsafe fn key_one(ptr: Self::Ptr, i: usize) -> VK::Element {
        unsafe { *ptr.0.add(i) }
    }

    #[inline(always)]
    unsafe fn swap_one(ptr: Self::Ptr, i: usize, j: usize) {
        unsafe {
            core::ptr::swap(ptr.0.add(i), ptr.0.add(j));
            core::ptr::swap(ptr.1.add(i), ptr.1.add(j));
        }
    }
}

/// The shared kernel. `S` is the data bundle, `P` decides sides, `H` is what
/// else the pass reports (see [`Harvest`]).
#[inline(always)]
fn partition_by<VK: NumericVector, S: Streams<VK>, P: PartitionPredicate<VK>, H: Harvest<VK>>(
    ptr: S::Ptr,
    num: usize,
    pivot: VK,
) -> (usize, bool) {
    let n = VK::LANES;
    let block = UNROLL * n;

    // Below two blocks there is no room for the prologue, let alone slack.
    if num < 2 * block {
        return scalar_partition::<VK, S, P, H>(ptr, num, pivot);
    }

    let mut h = H::new();

    debug_assert!(block + 2 * n <= BUF, "scratch too small for {n}-lane registers");

    // Buffered keys that cannot be placed until both cursors are final.
    //
    // Uninitialized on purpose: only the counted prefixes are ever written
    // or read, and zeroed scratch here is unconditional `memset` calls at
    // every entry. The recursion calls this once per ~80 keys, so per-call
    // overhead is a fixed tax on the whole sort.
    let mut bufs = S::make_bufs();
    let mut n_l = 0usize;
    let mut n_r = 0usize;

    let mut write_l = 0usize;
    let mut remaining = num;

    // --- ragged tail -------------------------------------------------------
    // Lift `num % block` keys out so the main region is an exact multiple of a
    // block, and so their slots become writable. Vectorized rather than a
    // scalar walk: a per-key branch here is up to `block - 1` coin flips per
    // call on random input, which is the same per-call tax as the memsets.
    let main = (num / block) * block;
    {
        let mut i = main;
        while i + n <= num {
            // SAFETY: `[i, i + n)` is in bounds since `i + n <= num`; buffer
            // slack per the scratch check (see `append`'s contract).
            unsafe {
                let s = S::load(ptr, i);
                let left = P::left(s.key(), pivot);
                h.feed(s.key(), left);
                s.append(left, !left, &mut bufs, n_l, n_r);
                n_l += left.count_set();
                n_r += (!left).count_set();
            }
            i += n;
        }
        if i < num {
            // The last `n` keys of the slice cover the remainder; the leading
            // lanes belong to vectors already processed (or to the main
            // region) and are masked out of both sides. In bounds because
            // `num >= 2 * block >= n`, and this runs before anything stores.
            unsafe {
                let s = S::load(ptr, num - n);
                let lead = n - (num - i);
                let valid = VK::indexed().cmp_ge(VK::splat(<VK::Element as Element>::from_u8(lead as u8)));
                let left = P::left(s.key(), pivot);
                h.feed_partial(s.key(), left, valid);
                let (m_l, m_r) = (left & valid, valid.bitandnot(left));
                s.append(m_l, m_r, &mut bufs, n_l, n_r);
                n_l += m_l.count_set();
                n_r += m_r.count_set();
            }
        }
    }

    // --- prologue ----------------------------------------------------------
    // Lift a block from each end into registers, opening the write hole.
    let mut head = [S::zero(); UNROLL];
    let mut tail = [S::zero(); UNROLL];
    unsafe {
        let mut i = 0;
        while i < UNROLL {
            head[i] = S::load(ptr, i * n);
            tail[i] = S::load(ptr, main - block + i * n);
            i += 1;
        }
    }

    let mut read_l = block;
    let mut read_r = main - block;

    // --- main loop ---------------------------------------------------------
    while read_l != read_r {
        let capacity_l = read_l - write_l;

        let mut blk = [S::zero(); UNROLL];
        unsafe {
            if capacity_l > block {
                read_r -= block;
                let mut i = 0;
                while i < UNROLL {
                    blk[i] = S::load(ptr, read_r + i * n);
                    i += 1;
                }
            } else {
                let mut i = 0;
                while i < UNROLL {
                    blk[i] = S::load(ptr, read_l + i * n);
                    i += 1;
                }
                read_l += block;
            }
        }

        let mut i = 0;
        while i < UNROLL {
            // SAFETY: slack is guaranteed here. See the reservation argument
            // below the epilogue.
            unsafe { place_stores::<VK, S, P, H>(blk[i], pivot, ptr, &mut write_l, &mut remaining, &mut h) };
            i += 1;
        }
    }

    // --- epilogue: drain the register-held blocks --------------------------
    //
    // Slack shrinks by one vector per store, so only the very last stores can
    // run short of it. Reserving the final two for the buffered path keeps the
    // branch out of the loop entirely: at the third-from-last store the gap is
    // still `ragged + 3n >= 2n`, so every fast-path call is safe by
    // construction rather than by a runtime test.
    const RESERVED: usize = 2;

    let mut i = 0;
    while i < UNROLL {
        // SAFETY: at least `RESERVED + 1` stores remain after this one.
        unsafe { place_stores::<VK, S, P, H>(head[i], pivot, ptr, &mut write_l, &mut remaining, &mut h) };
        i += 1;
    }
    let mut i = 0;
    while i < UNROLL - RESERVED {
        // SAFETY: as above.
        unsafe { place_stores::<VK, S, P, H>(tail[i], pivot, ptr, &mut write_l, &mut remaining, &mut h) };
        i += 1;
    }
    let mut i = UNROLL - RESERVED;
    while i < UNROLL {
        let left = P::left(tail[i].key(), pivot);
        h.feed(tail[i].key(), left);
        // SAFETY: buffer slack per the scratch check (see `append`'s contract).
        unsafe { tail[i].append(left, !left, &mut bufs, n_l, n_r) };
        n_l += left.count_set();
        n_r += (!left).count_set();
        i += 1;
    }

    // Everything not yet in the array is in the buffers, and the gap between the
    // cursors is exactly their size.
    debug_assert_eq!(remaining, n_l + n_r, "buffered keys must account for the gap");

    // SAFETY: every slot below `n_l` / `n_r` was written exactly once, by the
    // ragged tail or by the epilogue's `append`s, and
    // `write_l + n_l + n_r == num`.
    unsafe { S::drain(&bufs, n_l, n_r, ptr, write_l) };

    (write_l + n_l, h.right_uniform())
}

/// The hot path: one shuffle and two overlapping full-vector stores per
/// stream.
///
/// No branch, on purpose. The caller guarantees at least two vectors of slack
/// between the cursors, which is what makes both stores safe. Testing that
/// here instead is far more expensive than the compare suggests: the other arm
/// (a stack spill, a per-lane scalar copy loop and its bounds checks) inlines
/// into the loop body at every unroll position, so a five-instruction fast
/// path ends up sharing a loop with several hundred instructions it never
/// executes.
#[inline(always)]
unsafe fn place_stores<VK: NumericVector, S: Streams<VK>, P: PartitionPredicate<VK>, H: Harvest<VK>>(
    s: S,
    pivot: VK,
    ptr: S::Ptr,
    write_l: &mut usize,
    remaining: &mut usize,
    h: &mut H,
) {
    let n = VK::LANES;
    debug_assert!(*remaining >= 2 * n, "caller must guarantee two vectors of slack");

    let goes_left = P::left(s.key(), pivot);
    h.feed(s.key(), goes_left);
    let lr = s.compress(goes_left);
    let num_left = goes_left.count_set();
    *remaining -= n;
    unsafe {
        // Left keys land at the left cursor, and the tail of that store is
        // slack. The same bundle is placed again so its right keys land just
        // under the right cursor, with the head of that store as slack.
        lr.store2(ptr, *write_l, *remaining + *write_l);
    }
    *write_l += num_left;
}

/// Scalar Hoare partition, for runs too short for the vector path.
#[inline(always)]
fn scalar_partition<VK: NumericVector, S: Streams<VK>, P: PartitionPredicate<VK>, H: Harvest<VK>>(
    ptr: S::Ptr,
    num: usize,
    pivot: VK,
) -> (usize, bool) {
    let mut h = H::new();
    let mut w = 0;
    let mut i = 0;
    while i < num {
        // SAFETY: `i < num` and `w <= i`.
        unsafe {
            let k = S::key_one(ptr, i);
            let left = P::left_one(&k, pivot);
            h.feed_one(k, left);
            if left {
                S::swap_one(ptr, i, w);
                w += 1;
            }
        }
        i += 1;
    }
    (w, h.right_uniform())
}
