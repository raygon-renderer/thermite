//! Key-value base case: sort a short pair of slices entirely in registers.
//!
//! The two-stream analogue of [`crate::base`] + [`crate::merge`]: the same
//! columnar-network-then-widening-merge construction, with every
//! compare-exchange routing **two** vectors (key and payload) by masks
//! computed from the keys alone.
//!
//! # What a comparator costs here
//!
//! The key-only block sort's columnar comparator is a `min` + `max`. Routing
//! a payload needs the _decision_ as a mask, so a columnar comparator becomes
//! one compare + four selects, and an in-vector layer becomes two permutes +
//! two strict compares + two selects (see below for why two compares). Times
//! two on live registers. That is the inherent price of carrying a payload.
//! Highway pays the same shape for its 128-bit keys, and it is why the
//! key-only path keeps its own leaner code rather than sharing this.
//!
//! The comparator _tables_ are shared knowledge, not shared code: the
//! networks and merge stage lists here are copied verbatim from
//! [`crate::columns`] / [`crate::merge`], where their provenance and cost
//! model are documented. They are pure data, and the oracle tests cover both
//! copies.
//!
//! # Ties must keep themselves
//!
//! An in-vector compare-exchange faces a vector against a _permutation of
//! itself_, and with one mask plus its negation a key **tie** routes the same
//! (key, payload) to both lanes: one record duplicated, its partner dropped,
//! invisibly to any key-only test. Two strict tests (`partner < self` for
//! keep-first lanes, `self < partner` for keep-last) make every tied pair
//! keep itself on both sides. This is the same trap core's
//! `thermite::sort::key_stage` documents and solves for composite vectors.
//! The construction here mirrors it over two streams.
//!
//! Between two _different_ rows (columnar comparators) one mask is safe: the
//! two selects hand each lane one row or the other, a permutation for every
//! mask value.
//!
//! # Payload lanes ride at key width
//!
//! As in [`crate::partition`]: the payload vector in registers is the key's
//! shape (`VK`), so key masks drive it directly. Memory conversion happens
//! only at the block's load/store boundary via [`CastVector`], an identity
//! when the widths match.
//!
//! # The padding sentinel is ambiguous, and here that is a bug
//!
//! Both block sorts pad the unused lanes with `O::last_value` so the padding
//! sorts past the data. For the key-only sort a real key equal to the sentinel
//! is harmless: the padding and the datum are the same value, so whichever one
//! is written back is right. **With a payload they are not interchangeable.**
//! The padding rows carry a zero payload, and the network has no way to tell
//! them from a real record whose key happens to be `ORDER_MAX` (ascending) or
//! `ORDER_MIN` (descending). The real record's payload then falls into the
//! discarded tail and the padding's zero is stored in its place.
//!
//! This applies at every key width, but at 64 bits a random key is never
//! `u64::MAX`, and only narrow keys (8 and 16 bits) make the extreme value
//! ordinary. [`peel_sentinel_keys`] removes the
//! ambiguity instead of trying to resolve it: the extreme-valued records are
//! already in their final order relative to everything else (they are the
//! maximum under `O`), so moving them to the back of the range leaves a block
//! with no key equal to the sentinel, where the padding is _strictly_ greater
//! than every datum and the network's answer is unambiguous.

use core::mem::MaybeUninit;

use thermite::element::{Element, IntegerElement};
use thermite::mask::GenericMask;
use thermite::prelude::*;
use thermite::sort::{Distance, PairStage, RevIdx, RevPairs, SortOrder};
use thermite::vector::CastVector;

use crate::merge::MergeVector;

/// Chunks in the widest block. Each chunk is TWO live vectors (key +
/// payload), so 16 chunks means 32 live registers on a 16-register ISA and
/// the block spills hard, and it still wins. Against an 8-chunk block, 16
/// measured faster on uniform input at every size tried. The spills ride
/// load/store slack while halving the block width costs a whole partition pass over `n`, the same trade
/// the key-only block and core's `ArrayRegister` sort both measured the same
/// way.
pub const KV_MAX_CHUNKS: usize = 16;

/// Largest slice pair [`base_case_kv`] can sort, in elements.
#[inline(always)]
pub fn kv_max_len<V: NumericVector>() -> usize {
    KV_MAX_CHUNKS * V::LANES
}

/// Widest register the block sorts cover, in lanes. There is no bitonic fallback
/// here, unlike the key-only sort.
const MAX_LANES: usize = crate::merge::MAX_LANES;

/// One row of the block: a key vector and its payload, at key width.
#[derive(Clone, Copy)]
struct Row<VK> {
    k: VK,
    p: VK,
}

// ---------------------------------------------------------------------------
// The two compare-exchange primitives.
// ---------------------------------------------------------------------------

/// Columnar compare-exchange between two rows: lane-wise, the first-in-order
/// record of each pair lands in the returned lower row. One key compare, four
/// selects, zero shuffles.
///
/// `cmp_le` (not `lt`) so a tied lane keeps `a` in the lower row. Either
/// choice is a permutation between distinct rows, this one moves nothing on
/// all-equal data.
#[inline(always)]
fn ce_rows<VK: NumericVector, O: SortOrder>(a: Row<VK>, b: Row<VK>) -> (Row<VK>, Row<VK>) {
    let a_first = if const { O::IS_ASCENDING } {
        a.k.cmp_le(b.k)
    } else {
        a.k.cmp_ge(b.k)
    };
    (
        Row {
            k: a_first.select(a.k, b.k),
            p: a_first.select(a.p, b.p),
        },
        Row {
            k: a_first.select(b.k, a.k),
            p: a_first.select(b.p, a.p),
        },
    )
}

/// One in-vector compare-exchange layer on a row: both streams permute to
/// face their partners, the keys vote twice (strictly, once per side, see
/// the module docs on ties), and one routing mask moves both streams.
#[inline(always)]
fn pair_kv<VK: MergeVector, O: SortOrder, S: PairStage<VK::Lanes>>(v: Row<VK>) -> Row<VK> {
    let pk = v.k.permutev_const::<S::Indices>();
    let pp = v.p.permutev_const::<S::Indices>();

    let (m_first, m_last) = if const { O::IS_ASCENDING } {
        (pk.cmp_lt(v.k), v.k.cmp_lt(pk))
    } else {
        (v.k.cmp_lt(pk), pk.cmp_lt(v.k))
    };

    // A constant bitmask, so this folds to a materialized mask constant.
    let keep_last = <VK::Mask as GenericMask>::from_native_bitmask(S::KEEP_LAST);
    let take_partner = (m_first & !keep_last) | (m_last & keep_last);

    Row {
        k: take_partner.select(pk, v.k),
        p: take_partner.select(pp, v.p),
    }
}

/// Reverse the lanes of each contiguous group of `K`, both streams.
#[inline(always)]
fn rev_group_kv<VK: MergeVector, const K: usize>(v: Row<VK>) -> Row<VK> {
    Row {
        k: v.k.permutev_const::<RevIdx<K, VK::Lanes>>(),
        p: v.p.permutev_const::<RevIdx<K, VK::Lanes>>(),
    }
}

// ---------------------------------------------------------------------------
// Columnar networks. Tables copied from `crate::columns` (size-minimal
// networks, documented there with their provenance and the cost model).
// ---------------------------------------------------------------------------

macro_rules! columnar_kv {
    (
        $(#[$attr:meta])*
        fn $name:ident, inputs = $n:literal;
        $([$(($a:literal, $b:literal)),* $(,)?])*
    ) => {
        $(#[$attr])*
        #[inline(always)]
        fn $name<VK: MergeVector, O: SortOrder>(mut v: [Row<VK>; $n]) -> [Row<VK>; $n] {
            $($(
                {
                    const _: () = assert!($a < $b && $b < $n, "bad comparator");
                    let (x, y) = ce_rows::<VK, O>(v[$a], v[$b]);
                    v[$a] = x;
                    v[$b] = y;
                }
            )*)*
            v
        }
    };
}

columnar_kv! {
    /// 2 rows columnwise. 1 comparator.
    fn columns_2_kv, inputs = 2;
    [(0,1)]
}

columnar_kv! {
    /// 4 rows columnwise. 5 comparators.
    fn columns_4_kv, inputs = 4;
    [(0,2),(1,3)]
    [(0,1),(2,3)]
    [(1,2)]
}

columnar_kv! {
    /// 8 rows columnwise. 19 comparators.
    fn columns_8_kv, inputs = 8;
    [(0,2),(1,3),(4,6),(5,7)]
    [(0,4),(1,5),(2,6),(3,7)]
    [(0,1),(2,3),(4,5),(6,7)]
    [(2,4),(3,5)]
    [(1,4),(3,6)]
    [(1,2),(3,4),(5,6)]
}

columnar_kv! {
    /// 16 rows columnwise. 60 comparators.
    fn columns_16_kv, inputs = 16;
    [(0,13),(1,12),(2,15),(3,14),(4,8),(5,6),(7,11),(9,10)]
    [(0,5),(1,7),(2,9),(3,4),(6,13),(8,14),(10,15),(11,12)]
    [(0,1),(2,3),(4,5),(6,8),(7,9),(10,11),(12,13),(14,15)]
    [(0,2),(1,3),(4,10),(5,11),(6,7),(8,9),(12,14),(13,15)]
    [(1,2),(3,12),(4,6),(5,7),(8,10),(9,11),(13,14)]
    [(1,4),(2,6),(5,8),(7,10),(9,13),(11,14)]
    [(2,4),(3,6),(9,12),(11,13)]
    [(3,5),(6,8),(7,9),(10,12)]
    [(3,4),(5,6),(7,8),(9,10),(11,12)]
    [(6,7),(8,9)]
}

// ---------------------------------------------------------------------------
// Per-row tails and row stages. Stage lists copied from `crate::merge`.
// ---------------------------------------------------------------------------

macro_rules! tail_kv {
    ($name:ident, $c:literal, [$($d:literal),*]) => {
        #[inline(always)]
        fn $name<VK: MergeVector, O: SortOrder>(v: Row<VK>) -> Row<VK> {
            let v = pair_kv::<VK, O, RevPairs<$c>>(v);
            $( let v = pair_kv::<VK, O, Distance<$d>>(v); )*
            v
        }
    };
}

tail_kv!(tail_2_kv, 2, []);
tail_kv!(tail_4_kv, 4, [1]);
tail_kv!(tail_8_kv, 8, [2, 1]);
tail_kv!(tail_16_kv, 16, [4, 2, 1]);

macro_rules! merge_kv_fn {
    (
        $name:ident, $rows:literal, $c:literal, $tail:ident,
        [ $( [ $( ($lo:tt, $hi:tt) )+ ] )+ ],
        [ $($row:tt)+ ]
    ) => {
        #[inline(always)]
        fn $name<VK: MergeVector, O: SortOrder>(c: &mut [Row<VK>; $rows]) {
            $(
                $( c[$hi] = rev_group_kv::<VK, $c>(c[$hi]); )+
                $(
                    {
                        let (a, b) = ce_rows::<VK, O>(c[$lo], c[$hi]);
                        c[$lo] = a;
                        c[$hi] = b;
                    }
                )+
            )+

            $( c[$row] = $tail::<VK, O>(c[$row]); )+
        }
    };
}

macro_rules! merge_kv_group {
    (
        $rows:literal, [ $($row:tt)+ ], $f2:ident, $f4:ident, $f8:ident, $f16:ident,
        $($stage:tt)+
    ) => {
        merge_kv_fn!($f2,  $rows, 2,  tail_2_kv,  [$($stage)+], [$($row)+]);
        merge_kv_fn!($f4,  $rows, 4,  tail_4_kv,  [$($stage)+], [$($row)+]);
        merge_kv_fn!($f8,  $rows, 8,  tail_8_kv,  [$($stage)+], [$($row)+]);
        merge_kv_fn!($f16, $rows, 16, tail_16_kv, [$($stage)+], [$($row)+]);
    };
}

merge_kv_group! {
    2, [0 1], merge_2_c2_kv, merge_2_c4_kv, merge_2_c8_kv, merge_2_c16_kv,
    [(0,1)]
}

merge_kv_group! {
    4, [0 1 2 3], merge_4_c2_kv, merge_4_c4_kv, merge_4_c8_kv, merge_4_c16_kv,
    [(0,3)(1,2)]
    [(0,1)(2,3)]
}

merge_kv_group! {
    8, [0 1 2 3 4 5 6 7], merge_8_c2_kv, merge_8_c4_kv, merge_8_c8_kv, merge_8_c16_kv,
    [(0,7)(1,6)(2,5)(3,4)]
    [(0,3)(1,2)(4,7)(5,6)]
    [(0,1)(2,3)(4,5)(6,7)]
}

merge_kv_group! {
    16, [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15],
    merge_16_c2_kv, merge_16_c4_kv, merge_16_c8_kv, merge_16_c16_kv,
    [(0,15)(1,14)(2,13)(3,12)(4,11)(5,10)(6,9)(7,8)]
    [(0,7)(1,6)(2,5)(3,4)(8,15)(9,14)(10,13)(11,12)]
    [(0,3)(1,2)(4,7)(5,6)(8,11)(9,10)(12,15)(13,14)]
    [(0,1)(2,3)(4,5)(6,7)(8,9)(10,11)(12,13)(14,15)]
}

// ---------------------------------------------------------------------------
// Block sorts: columns then widening merges, same ladder as `crate::merge`.
// ---------------------------------------------------------------------------

macro_rules! sort_block_kv_fn {
    ($name:ident, $rows:literal, $cols:ident, $f2:ident, $f4:ident, $f8:ident, $f16:ident) => {
        #[inline(always)]
        fn $name<VK: MergeVector, O: SortOrder>(c: [Row<VK>; $rows]) -> [Row<VK>; $rows] {

            let mut c = $cols::<VK, O>(c);

            if const { VK::LANES >= 2 } {
                $f2::<VK, O>(&mut c);
                if const { VK::LANES >= 4 } {
                    $f4::<VK, O>(&mut c);
                    if const { VK::LANES >= 8 } {
                        $f8::<VK, O>(&mut c);
                        if const { VK::LANES >= 16 } {
                            $f16::<VK, O>(&mut c);
                        }
                    }
                }
            }

            c
        }
    };
}

sort_block_kv_fn!(
    sort_block_2_kv,
    2,
    columns_2_kv,
    merge_2_c2_kv,
    merge_2_c4_kv,
    merge_2_c8_kv,
    merge_2_c16_kv
);
sort_block_kv_fn!(
    sort_block_4_kv,
    4,
    columns_4_kv,
    merge_4_c2_kv,
    merge_4_c4_kv,
    merge_4_c8_kv,
    merge_4_c16_kv
);
sort_block_kv_fn!(
    sort_block_8_kv,
    8,
    columns_8_kv,
    merge_8_c2_kv,
    merge_8_c4_kv,
    merge_8_c8_kv,
    merge_8_c16_kv
);
sort_block_kv_fn!(
    sort_block_16_kv,
    16,
    columns_16_kv,
    merge_16_c2_kv,
    merge_16_c4_kv,
    merge_16_c8_kv,
    merge_16_c16_kv
);

#[inline(always)]
fn sort_block_1_kv<VK: MergeVector, O: SortOrder>(c: [Row<VK>; 1]) -> [Row<VK>; 1] {
    // One row: the tails alone are a full lane sort (the same widening
    // construction as `sort_lanes` at one chunk).
    let mut v = c[0];
    if const { VK::LANES >= 2 } {
        v = pair_kv::<VK, O, RevPairs<2>>(v);
    }
    if const { VK::LANES >= 4 } {
        v = pair_kv::<VK, O, RevPairs<4>>(v);
        v = pair_kv::<VK, O, Distance<1>>(v);
    }
    if const { VK::LANES >= 8 } {
        v = pair_kv::<VK, O, RevPairs<8>>(v);
        v = pair_kv::<VK, O, Distance<2>>(v);
        v = pair_kv::<VK, O, Distance<1>>(v);
    }
    if const { VK::LANES >= 16 } {
        v = pair_kv::<VK, O, RevPairs<16>>(v);
        v = pair_kv::<VK, O, Distance<4>>(v);
        v = pair_kv::<VK, O, Distance<2>>(v);
        v = pair_kv::<VK, O, Distance<1>>(v);
    }
    [v]
}

// ---------------------------------------------------------------------------
// Padding-sentinel disambiguation. See the module docs.
// ---------------------------------------------------------------------------

/// Is any key in `keys` equal to (every lane of) `value`?
///
/// A read-only scan, whole vectors then a scalar remainder. It runs on every
/// base case, so it is the price of the fix in the common case: a compare and
/// a mask test per vector over a range the partition just touched.
#[inline(always)]
fn any_key_is<VK: NumericVector>(keys: &[VK::Element], value: VK) -> bool {
    let n = VK::LANES;
    let mut i = 0;
    while i + n <= keys.len() {
        // SAFETY: `i + n <= len`.
        let v = unsafe { VK::load_unaligned(keys.as_ptr().add(i)) };
        if v.cmp_eq(value).any() {
            return true;
        }
        i += n;
    }
    let scalar = value.extractv(0);
    while i < keys.len() {
        if keys[i] == scalar {
            return true;
        }
        i += 1;
    }
    false
}

/// Move every record whose key equals `value` to the back of the range,
/// returning the number of records left in front of them.
///
/// `value` is the order's extreme (`O::last_value`), so those records are
/// already in their final position relative to everything else and relative to
/// each other (the sort is unstable), so any order among equal keys is
/// correct. What matters is that the block handed back to the network no
/// longer contains a key equal to the padding sentinel.
///
/// `#[inline(never)]`: it sits behind [`any_key_is`] in the base case's hot
/// path and never runs for key widths where the extreme value is not an
/// ordinary datum. Inlining its scalar swap loop there would cost the common
/// case for work it does not do.
#[inline(never)]
fn peel_sentinel_keys<VK, PM>(keys: &mut [VK::Element], vals: &mut [PM::Element], value: VK::Element) -> usize
where
    VK: NumericVector,
    PM: GenericVector,
{
    let len = keys.len();
    debug_assert_eq!(len, vals.len());
    let mut w = 0;
    for i in 0..len {
        if keys[i] != value {
            keys.swap(i, w);
            vals.swap(i, w);
            w += 1;
        }
    }
    w
}

// ---------------------------------------------------------------------------
// The base case: load, pad, sort, store.
// ---------------------------------------------------------------------------

/// Sort `keys` in `O` order with `vals` riding along. Requires
/// `keys.len() <= kv_max_len::<VK>()` and equal slice lengths.
///
/// The memory choreography mirrors [`crate::base::base_case`]: whole vectors
/// move directly, only the ragged tail stages through scratch, and chunks
/// past the data are sentinel splats (key side) that never touch memory. The
/// payload's pad lanes are zeros, which sort to wherever the sentinels go and
/// are never stored back.
///
/// Records whose key _equals_ the sentinel are peeled to the back first. See
/// [`peel_sentinel_keys`] and the module docs for why the payload makes that
/// necessary here and not in the key-only sort.
#[thermite::dispatch(VK)]
pub fn base_case_kv<VK, PM, O: SortOrder>(keys: &mut [VK::Element], vals: &mut [PM::Element])
where
    VK: MergeVector + CastVector<PM>,
    VK::Element: IntegerElement,
    PM: GenericVector<Lanes = VK::Lanes>,
    PM::Element: IntegerElement,
{
    let n = VK::LANES;
    let len = keys.len();
    // The unchecked loads and stores below index `vals` by `keys`' length.
    // Not `assert_eq!`: its formatting keeps this body from inlining into the
    // dispatch trampoline, and the whole network then compiles at the baseline ISA.
    assert!(len == vals.len(), "keys and values differ in length");
    debug_assert!(len <= kv_max_len::<VK>(), "kv base case overflow");
    const { assert!(VK::LANES <= MAX_LANES, "key-value sorts take registers of at most 16 lanes") };

    if len < 2 {
        return;
    }

    let sentinel = O::last_value::<VK>();

    // Disambiguate the padding before anything is loaded. `any_key_is` is a
    // read-only scan of data that the partition just left in L1. The peel
    // itself only runs when the extreme key value is actually present, and
    // leaves a strictly-smaller-than-the-sentinel block behind, so the
    // recursive call takes this branch at most once.
    if any_key_is::<VK>(keys, sentinel) {
        let kept = peel_sentinel_keys::<VK, PM>(keys, vals, sentinel.extractv(0));
        if kept >= 2 {
            base_case_kv::<VK, PM, O>(&mut keys[..kept], &mut vals[..kept]);
        }
        return;
    }

    let full = len / n;
    let rem = len % n;
    let chunks = len.div_ceil(n).next_power_of_two();
    let kp = keys.as_mut_ptr();
    let vp = vals.as_mut_ptr();

    // The one row that needs staging: real keys then sentinel, real payloads
    // then zeros.
    let tail_in = if rem != 0 {
        let mut kt = [MaybeUninit::<VK::Element>::uninit(); MAX_LANES];
        let mut vt = [MaybeUninit::<PM::Element>::uninit(); MAX_LANES];
        // SAFETY: `rem < n <= MAX_LANES`, and `full * n + rem == len`.
        unsafe {
            core::ptr::copy_nonoverlapping(kp.add(full * n), kt.as_mut_ptr() as *mut VK::Element, rem);
            core::ptr::copy_nonoverlapping(vp.add(full * n), vt.as_mut_ptr() as *mut PM::Element, rem);
            let kpad = sentinel.extractv(0);
            for slot in kt.iter_mut().take(n).skip(rem) {
                slot.write(kpad);
            }
            for slot in vt.iter_mut().take(n).skip(rem) {
                slot.write(<PM::Element as Element>::ZERO);
            }
            Row {
                k: VK::load_unaligned(kt.as_ptr() as *const VK::Element),
                p: VK::cast_from(PM::load_unaligned(vt.as_ptr() as *const PM::Element)),
            }
        }
    } else {
        Row {
            k: sentinel,
            p: VK::ZERO,
        }
    };

    macro_rules! run {
        ($count:literal, $f:ident) => {
            if chunks <= $count {
                let pad = Row {
                    k: sentinel,
                    p: VK::ZERO,
                };
                let mut c = [pad; $count];
                let mut i = 0;
                while i < $count {
                    if i < full {
                        // SAFETY: `i < full` means the whole vector is inside
                        // both slices.
                        c[i] = unsafe {
                            Row {
                                k: VK::load_unaligned(kp.add(i * n)),
                                p: VK::cast_from(PM::load_unaligned(vp.add(i * n))),
                            }
                        };
                    } else if i == full {
                        c[i] = tail_in;
                    }
                    i += 1;
                }

                let c = $f::<VK, O>(c);

                let mut i = 0;
                while i < $count {
                    if i < full {
                        // SAFETY: as above.
                        unsafe {
                            c[i].k.store_unaligned(kp.add(i * n));
                            let pm: PM = c[i].p.cast_into();
                            pm.store_unaligned(vp.add(i * n));
                        }
                    } else if i == full && rem != 0 {
                        // Only the first `rem` lanes are real.
                        let mut kt = [MaybeUninit::<VK::Element>::uninit(); MAX_LANES];
                        let mut vt = [MaybeUninit::<PM::Element>::uninit(); MAX_LANES];
                        // SAFETY: `n <= MAX_LANES`; `rem < n`; `full * n + rem == len`.
                        unsafe {
                            c[i].k.store_unaligned(kt.as_mut_ptr() as *mut VK::Element);
                            let pm: PM = c[i].p.cast_into();
                            pm.store_unaligned(vt.as_mut_ptr() as *mut PM::Element);
                            core::ptr::copy_nonoverlapping(kt.as_ptr() as *const VK::Element, kp.add(full * n), rem);
                            core::ptr::copy_nonoverlapping(vt.as_ptr() as *const PM::Element, vp.add(full * n), rem);
                        }
                    }
                    i += 1;
                }
                return;
            }
        };
    }

    run!(1, sort_block_1_kv);
    run!(2, sort_block_2_kv);
    run!(4, sort_block_4_kv);
    run!(8, sort_block_8_kv);
    run!(16, sort_block_16_kv);

    unreachable!("chunks > KV_MAX_CHUNKS despite the length check");
}
