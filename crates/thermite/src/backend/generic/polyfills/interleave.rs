//! Portable N-way interleave / de-interleave of a register array, the register
//! half of [`crate::register::Register::load_deinterleaved`]
//! and [`store_interleaved`](crate::register::Register::store_interleaved).
//!
//! The contract, over the flat span of `N * LANES` elements that `N` contiguous
//! registers cover (`flat[i * LANES + l]` is lane `l` of register `i`):
//!
//! ```text
//! deinterleave: out[j][lane] == flat[lane * N + j]     (AoS -> SoA)
//! interleave:   flat[lane * N + j] == values[j][lane]  (SoA -> AoS)
//! ```
//!
//! `N` is decomposed stage by stage like an FFT. Each stage of radix `p` splits
//! every block of `size` registers (an AoS of `size` streams) into `p`
//! sub-blocks by residue class mod `p`. Groups of `p` consecutive registers
//! start at a flat position divisible by `p`, so one `p`-way split per group
//! sorts each element into its class. De-interleaving runs the stages top-down:
//!
//! - **the leftover gather stage**, at most once and first, for the
//!   non-{2,3}-smooth factor of `N` (radix `leftover(N)`): a permute+blend
//!   gather per output stream. Only `min(p, LANES)` sources can contribute lanes
//!   to a given stream, and non-contributors are skipped, so it costs
//!   `p * min(p, LANES)` permutes (one fewer blend each), not `p^2`.
//! - **radix-3 stages** via [`Register::deinterleave_radix`]. That is a register
//!   primitive, so a backend can give it a native sequence (NEON: three
//!   `TBL3`s).
//! - **radix-2 butterfly stages** over [`InterleaveRegister`]'s native 2-way
//!   ops, the same "treat the pair as one contiguous `2 * LANES` span" trick
//!   [`ArrayRegister`](crate::register::array::ArrayRegister) uses to chain
//!   chunks, lifted to any register count. `interleave`/`deinterleave` are
//!   single instructions nearly everywhere (`unpck` / `zip`+`uzp` /
//!   `i32x4_shuffle`), so these are the cheapest stages.
//!
//! For a prime `N >= 5` the leftover stage is the entire decomposition (one
//! group at radix `N`), so it reduces to [`deinterleave_any`]. The full-width
//! gather needs no special case.
//!
//! Staging the leftover factor instead of gathering at full width matters
//! because a full-width gather needs all `N` sources live at once, and past
//! ~`LANES` registers it spills heavily. For `N` with a large prime factor
//! (15, 20) staging cuts the instruction count several-fold. Every 3-smooth `N`
//! compiles to the same instructions either way.
//!
//! The stages leave the streams in mixed-radix *digit-reversed* register order
//! (the classic transpose artifact; pure bit-reversal when `N = 2^k`). The
//! final un-permutation costs nothing, since it only decides which slot each
//! already-computed register lands in. Interleaving is the exact mirror:
//! digit-reversed scatter first, then the same stages bottom-up with the
//! inverse primitives.
//!
//! Stage order (3s, then 2s) is taste, not necessity, as each radix's op count is
//! order-independent. But the digit-reversal permutation must be derived from
//! the same factor sequence the stages use, so both come from `choose_radix`.
//!
//! ## Grouped streams: spelling a const-generic product on stable
//!
//! Composite element types are AoS records over a scalar: a dual number is
//! `1 + N` floats, a compensated float is `2`. De-interleaving `M` such streams
//! is *exactly* a radix-`M * C` de-interleave of the scalar (`C` components per
//! record), but `V::load_deinterleaved::<{M * C}>` is not expressible on
//! stable, because a const-generic **argument** computed from other generic
//! parameters needs `generic_const_exprs`.
//!
//! The engine does not need the product in a _type_. It needs constant **trip
//! counts**, and `M * (TAIL + 1)` as a _value_ is a compile-time constant after
//! monomorphization (a const generic used in a function body is an inlined
//! constant, and so is a product of two). The only places the count appears in
//! a type are the register buffers and the digit-reversal table, and
//! [`StreamGroup`] fixes those with a layout identity:
//!
//! ```text
//! [StreamGroup<T, TAIL>; M]  ==layout==  [T; M * (TAIL + 1)]
//! ```
//!
//! so [`deinterleave_grouped`] / [`interleave_grouped`] take group arrays,
//! flat-view them, and run the same engine with the count as a value. Stream
//! `j * C + c` of the flat problem lands at group `j`, component `c`, which is
//! the grouped output's own layout, so the re-typing is free.
//!
//! **Everything here is written to const-fold.** Each radix gets its own loop
//! (a single loop with a `match` over the radices is too large a body for LLVM
//! to unroll, and then nothing folds), and every count and radix is a
//! compile-time constant: a const generic or a product of them, threaded
//! through `#[inline(always)]` value parameters, never a runtime slice length.
//! The digit-reversal is a const table rather than a call to `stream_pos`
//! (recursive and `/`-and-`%`-heavy, so with a runtime argument it does not fold and
//! alone outweighs the butterflies). Skipping any of those turns a branch-free
//! straight-line sequence into a spilling loop nest over an order of magnitude
//! larger.
//!
//! [`InterleaveRegister`]: crate::register::InterleaveRegister
//!
//! A backend with true structural loads (ARM `LD2`/`LD3`/`LD4`) overrides the
//! memory ops outright for the widths it supports and falls back here otherwise.

use generic_array::{GenericArray, sequence::GenericSequence, typenum::Unsigned};

use crate::register::{CoreRegister, MaskRegister, Register, Storage};

/// One de-interleaved stream group: a `head` component plus `TAIL` trailing
/// components, `1 + TAIL` components in all.
///
/// `#[repr(C)]` with no padding possible (the array's alignment is `T`'s, and
/// `T`'s alignment divides its size), so `[StreamGroup<T, TAIL>; M]` is
/// layout-identical to `[T; M * (TAIL + 1)]`. The type exists for that
/// identity: it spells a **product** of const generics in a type position on
/// stable Rust (see the module docs). Composite element types such as `Dual`
/// (`TAIL = N`) and `Compensated` (`TAIL = 1`) use it to route their AoS <-> SoA
/// memory ops through the tuned engine for any stream count `M`, with no
/// dispatch ladder and no scalar fallback.
///
/// The field names are chosen to mirror the composite types it exists to serve:
/// `head`/`tail` map field-for-field onto `Dual { re, dual }` and
/// `Compensated { value, error: tail[0] }`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct StreamGroup<T, const TAIL: usize> {
    pub head: T,
    pub tail: [T; TAIL],
}

/// The flat view behind the [`StreamGroup`] layout identity:
/// `[StreamGroup<T, TAIL>; M]` as `[T; M * (TAIL + 1)]`.
#[inline(always)]
pub fn flat_groups<T, const TAIL: usize, const M: usize>(groups: &[StreamGroup<T, TAIL>; M]) -> &[T] {
    const {
        assert!(
            size_of::<StreamGroup<T, TAIL>>() == (TAIL + 1) * size_of::<T>(),
            "StreamGroup must have no padding for the flat view to be sound"
        );
    }

    // SAFETY: repr(C) with the size identity const-asserted above.
    unsafe { core::slice::from_raw_parts(groups.as_ptr() as *const T, M * (TAIL + 1)) }
}

/// Mutable [`flat_groups`].
#[inline(always)]
pub fn flat_groups_mut<T, const TAIL: usize, const M: usize>(groups: &mut [StreamGroup<T, TAIL>; M]) -> &mut [T] {
    const {
        assert!(
            size_of::<StreamGroup<T, TAIL>>() == (TAIL + 1) * size_of::<T>(),
            "StreamGroup must have no padding for the flat view to be sound"
        );
    }

    // SAFETY: as in `flat_groups`.
    unsafe { core::slice::from_raw_parts_mut(groups.as_mut_ptr() as *mut T, M * (TAIL + 1)) }
}

/// Radix of the top stage over a block of `size` registers (`size >= 2`):
/// the whole non-{2,3}-smooth leftover first, then 3s, then 2s.
#[inline(always)]
const fn choose_radix(size: usize) -> usize {
    let mut m = size;
    while m % 2 == 0 {
        m /= 2;
    }
    while m % 3 == 0 {
        m /= 3;
    }

    if m > 1 {
        m
    } else if size % 3 == 0 {
        3
    } else {
        2
    }
}

/// Buffer position stream `j` occupies after all de-interleave stages: the
/// mixed-radix digit reversal of `j` under the [`choose_radix`] factor
/// sequence (plain bit reversal when `n = 2^k`).
///
/// Stage 1 sends streams congruent to `r` mod `p` into sub-block `r`, where
/// the stream's index within its class is `j / p`; recursing gives the rest.
#[inline(always)]
const fn stream_pos(j: usize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }

    let p = choose_radix(n);
    let sub = n / p;

    (j % p) * sub + stream_pos(j / p, sub)
}

/// One de-interleaved stream of a `p`-register AoS group: lane `l` of stream
/// `j` is group-flat position `l * p + j`, i.e. lane `(l * p + j) % LANES` of
/// group register `(l * p + j) / lanes`.
///
/// Gathers with one permute per _contributing_ source register (the sources
/// hit are a subrange of `[j / LANES, ((LANES-1) * p + j) / LANES]`, at most
/// `min(p, LANES)` of them) and folds them with blends. The first contributor
/// is taken whole (no blend into `EMPTY`): every lane it does not own is
/// overwritten by exactly one later blend, because lane sources are
/// non-decreasing in `l`.
///
/// `p` must be a **compile-time constant at every call site**: a const generic
/// or a product of const generics, never a slice length. With a runtime radix,
/// `first`/`last`/the skip test never fold, the `k` loop stays a real loop, and
/// the gather keeps its divisions and branches, several times the code of the
/// constant case. (It is a value
/// parameter rather than a const generic so the grouped entry points can pass
/// `M * (TAIL + 1)`, which cannot be spelled as a const-generic argument on
/// stable. Post-inlining the two are identical.)
#[inline(always)]
fn gather_deinterleaved<R: Register>(group: &[Storage<R>], off: usize, j: usize, p: usize) -> Storage<R> {
    let lanes = R::lanes();

    let local: GenericArray<u32, R::Lanes> = GenericArray::generate(|l| ((l * p + j) % lanes) as u32);
    // `p` (and post-unroll `j`) are compile-time constants at every call site,
    // so the index register folds to a literal, exactly like the array did.
    let local = crate::register::index_register::<R>(&local);

    let first = j / lanes;
    let last = ((lanes - 1) * p + j) / lanes;

    // SAFETY: the caller's window covers `off .. off + p`, and
    // `first <= last < p` (lane `LANES-1` reads the highest source).
    let mut acc = R::permutev(unsafe { *group.get_unchecked(off + first) }, local);

    let mut k = first + 1;
    while k <= last {
        // Skip sources no lane reads from (possible only when `p > LANES`,
        // where consecutive lanes stride past whole registers): the lowest
        // lane at or beyond this register must land inside it.
        let l0 = (k * lanes - j).div_ceil(p);
        if l0 * p + j < (k + 1) * lanes {
            let selected: GenericArray<bool, <R::Mask as CoreRegister>::Lanes> =
                GenericArray::generate(|l| (l * p + j) / lanes == k);

            let mask = <R::Mask as MaskRegister>::new_mask(selected);
            acc = R::blendv(mask, acc, R::permutev(unsafe { *group.get_unchecked(off + k) }, local));
        }
        k += 1;
    }

    acc
}

/// One register of a re-interleaved `p`-register group. The group's classes
/// live strided in `block`: class `r` is `block[r * sub + i]`. Lane `l` of
/// group register `t` is group-flat position `g = t * LANES + l`, i.e. lane
/// `g / p` of class `g % p`.
///
/// The `LANES` consecutive flat positions of register `t` cycle through
/// residues `(t * LANES) % p, +1, ...` mod `p`, so exactly `min(p, LANES)`
/// classes contribute; iterating cyclically from the first lets it be taken
/// whole, with one blend per remaining contributor.
///
/// `p` must be a compile-time constant at every call site, exactly as in
/// [`gather_deinterleaved`].
#[inline(always)]
fn gather_interleaved<R: Register>(
    block: &[Storage<R>],
    base: usize,
    sub: usize,
    i: usize,
    t: usize,
    p: usize,
) -> Storage<R> {
    let lanes = R::lanes();

    let local: GenericArray<u32, R::Lanes> = GenericArray::generate(|l| ((t * lanes + l) / p) as u32);
    // Compile-time-constant at every call site (see `gather_deinterleaved`).
    let local = crate::register::index_register::<R>(&local);

    let r0 = (t * lanes) % p;

    // SAFETY: `r * sub + i < p * sub == size`, within the caller's block.
    let mut acc = R::permutev(unsafe { *block.get_unchecked(base + r0 * sub + i) }, local);

    let mut dr = 1;
    while dr < p && dr < lanes {
        let r = (r0 + dr) % p;

        let selected: GenericArray<bool, <R::Mask as CoreRegister>::Lanes> =
            GenericArray::generate(|l| (t * lanes + l) % p == r);

        let mask = <R::Mask as MaskRegister>::new_mask(selected);
        acc = R::blendv(
            mask,
            acc,
            R::permutev(unsafe { *block.get_unchecked(base + r * sub + i) }, local),
        );

        dr += 1;
    }

    acc
}

/// The non-{2,3}-smooth leftover of `n`, which is the radix of the single
/// gather stage (1 when `n` is 3-smooth, i.e. no gather stage at all).
#[inline(always)]
const fn leftover(n: usize) -> usize {
    let mut m = n;
    while m % 2 == 0 {
        m /= 2;
    }
    while m % 3 == 0 {
        m /= 3;
    }
    m
}

// The literal-indexed `__unroll_small!` used throughout this file lives in
// `internal_macros.rs`. Driving the leftover STAGE from a runtime `while` variable
// instead raised the instruction count two to three times of `ld5` and `ld10`, which is why the
// stage flattens its `(group, stream)` nest into one literal-indexed loop over the `n`
// outputs, recovering both indices by `/` and `%` against compile-time constants.

/// Run the de-interleave stages over `buf` top-down, leaving the streams in
/// digit-reversed register order. `n` (the register count, `== buf.len()`) must
/// be a compile-time constant; the wrappers guarantee it.
///
/// The stage sequence is fixed by [`choose_radix`]: the non-{2,3}-smooth
/// leftover (at most once, first), then every 3, then every 2. Each radix gets
/// its OWN loop, with only that radix's code in the body.
///
/// The split affects codegen. With one loop carrying a `match p` over all
/// radices, the body is large enough that LLVM's unroller gives up, `size`
/// never const-folds, and even a pure power-of-two `n` pulls the whole gather
/// path (permutes, blends, mask materialization) into the output and spills,
/// many times the size of a butterfly-only body.
///
/// Copy the first `n` registers of `src` into `dst`, as literal-indexed moves.
///
/// The stage engines ping-pong between two staging arrays. `copy_from_slice` lowers
/// to a `memcpy` between them, and a plain copy loop is turned back into one by
/// LLVM's idiom recognizer. When the stage loops only unroll in LLVM's late pipeline
/// (after its last SROA pass, which happens once the engine is inlined into a large
/// caller such as an `ArrayRegister` chunk loop), that `memcpy` survives as a store,
/// copy and reload through the stack per stage. Individual moves are forwarded by the
/// late cleanup passes instead.
#[inline(always)]
fn copy_regs<R: CoreRegister>(dst: &mut [Storage<R>], src: &[Storage<R>], n: usize) {
    __unroll_small!(for j < n {
        // SAFETY: callers pass `n <= dst.len()` and `n <= src.len()`.
        unsafe { *dst.get_unchecked_mut(j) = *src.get_unchecked(j) };
    });
}

/// The leftover stage is why the gathers take their radix as a *value* rather
/// than a const generic. Its radix is `leftover(n)`, and
/// `gather::<{ leftover(N) }>` cannot be spelled as a const-generic argument on
/// stable. Without this stage, every `n` with a prime factor >= 5 would take a
/// single full-width gather. That gather needs all `n` sources live at once, so
/// past ~8 registers it spills heavily. Staged, the gather only sees
/// `leftover(n)` registers at a time and the rest is butterflies. A value radix folds the
/// same way as a const generic once inlined, so other shapes see no cost.
#[inline(always)]
fn stages_deinterleave_flat<R: Register>(buf: &mut [Storage<R>], tmp: &mut [Storage<R>], n: usize, lo: usize) {
    let mut size = n;

    // --- the leftover gather stage, at most once, over the single top block ---
    //
    // The STREAM loop is force-unrolled (see `__unroll_small!`) but the GROUP loop is
    // deliberately not. Everything the gather derives from its radix (the lane
    // index array, the source range, the blend masks) depends on the stream `r`
    // and on `lo`, so a literal `r` folds all of it. The group `i` only shifts
    // the source offset. Driving BOTH from runtime variables leaves the masks
    // unfolded, while unrolling both emits `n` whole gathers and raises register
    // pressure at wide `n`. Unrolling only the inner loop avoids both costs.
    //
    // `lo` is passed in from a `const { leftover(N) }` at the call site rather
    // than recomputed here. From a plain value argument the guard is a real
    // branch that LLVM keeps, and a 3-smooth `n` still pays for it even though
    // it never enters this stage (an 18-stream `Compensated` load measured 288
    // instructions that way versus 239).
    if lo > 1 {
        let sub = size / lo;

        let mut i = 0;
        while i < sub {
            __unroll_small!(for r < lo {
                // SAFETY: the group spans `lo * i .. lo * i + lo <= n`, and
                // `r * sub + i < lo * sub == size == n`.
                unsafe { *tmp.get_unchecked_mut(r * sub + i) = gather_deinterleaved::<R>(buf, lo * i, r, lo) };
            });
            i += 1;
        }

        copy_regs::<R>(buf, tmp, n);
        size = sub;
    }

    // --- radix-3 stages ---
    while size % 3 == 0 {
        let sub = size / 3;

        let mut base = 0;
        while base < n {
            let mut i = 0;
            while i < sub {
                let g = base + 3 * i;
                // SAFETY: `g + 2 < base + size <= n` and the three writes land in
                // the same block. Bounds checks here are not merely redundant:
                // their panic paths keep LLVM from promoting `buf`/`tmp` out of
                // memory, which turns the whole stage into stack traffic.
                unsafe {
                    let [p0, p1, p2] = R::deinterleave_radix::<3>([
                        *buf.get_unchecked(g),
                        *buf.get_unchecked(g + 1),
                        *buf.get_unchecked(g + 2),
                    ]);
                    *tmp.get_unchecked_mut(base + i) = p0;
                    *tmp.get_unchecked_mut(base + sub + i) = p1;
                    *tmp.get_unchecked_mut(base + 2 * sub + i) = p2;
                }
                i += 1;
            }
            base += size;
        }

        copy_regs::<R>(buf, tmp, n);
        size = sub;
    }

    // --- radix-2 butterfly stages ---
    while size > 1 {
        let sub = size / 2;

        let mut base = 0;
        while base < n {
            let mut i = 0;
            while i < sub {
                let g = base + 2 * i;
                // SAFETY: as above, `g + 1 < base + size <= n`.
                unsafe {
                    let (evens, odds) = R::deinterleave(*buf.get_unchecked(g), *buf.get_unchecked(g + 1));
                    *tmp.get_unchecked_mut(base + i) = evens;
                    *tmp.get_unchecked_mut(base + sub + i) = odds;
                }
                i += 1;
            }
            base += size;
        }

        copy_regs::<R>(buf, tmp, n);
        size = sub;
    }
}

/// Run the interleave stages bottom-up, as the exact inverse of
/// [`stages_deinterleave_flat`], expecting the streams already digit-reversed.
/// `n` must be a compile-time constant, as there.
///
/// Same one-loop-per-radix split, replayed in reverse (2s, then 3s, then the
/// leftover gather), for the same const-folding reason.
#[inline(always)]
fn stages_interleave_flat<R: Register>(buf: &mut [Storage<R>], tmp: &mut [Storage<R>], n: usize, lo: usize) {
    // The de-interleave ran `leftover`, then 3s, then 2s over blocks that shrank
    // from `n` to 1. Replay it backwards: the 2s and 3s rebuild blocks up to the
    // 3-smooth part, and the leftover gather closes at full width. The 2/3 stages
    // are therefore bounded by `smooth`, NOT by `n`. With a leftover factor the
    // two differ, and bounding by `n` would run a bogus extra stage.
    //
    // `lo` comes from a `const { leftover(N) }` at the call site; see
    // `stages_deinterleave_flat` for why it is not recomputed here.
    let smooth = n / lo; // 3^b * 2^a
    let pow2 = 1usize << smooth.trailing_zeros(); // 2^a

    // --- radix-2 stages: block sizes 2, 4, ..., 2^a ---
    let mut size = 2;
    while size <= pow2 {
        let sub = size / 2;

        let mut base = 0;
        while base < n {
            let mut i = 0;
            while i < sub {
                let g = base + 2 * i;
                // SAFETY: as in the de-interleave stages, `g + 1 < base + size <= n`.
                unsafe {
                    let (lo, hi) = R::interleave(*buf.get_unchecked(base + i), *buf.get_unchecked(base + sub + i));
                    *tmp.get_unchecked_mut(g) = lo;
                    *tmp.get_unchecked_mut(g + 1) = hi;
                }
                i += 1;
            }
            base += size;
        }

        copy_regs::<R>(buf, tmp, n);
        size *= 2;
    }

    // --- radix-3 stages: block sizes 3 * 2^a, 9 * 2^a, ..., 3^b * 2^a ---
    let mut size = pow2 * 3;
    while size <= smooth {
        let sub = size / 3;

        let mut base = 0;
        while base < n {
            let mut i = 0;
            while i < sub {
                let g = base + 3 * i;
                // SAFETY: as above, `g + 2 < base + size <= n`.
                unsafe {
                    let [r0, r1, r2] = R::interleave_radix::<3>([
                        *buf.get_unchecked(base + i),
                        *buf.get_unchecked(base + sub + i),
                        *buf.get_unchecked(base + 2 * sub + i),
                    ]);
                    *tmp.get_unchecked_mut(g) = r0;
                    *tmp.get_unchecked_mut(g + 1) = r1;
                    *tmp.get_unchecked_mut(g + 2) = r2;
                }
                i += 1;
            }
            base += size;
        }

        copy_regs::<R>(buf, tmp, n);
        size *= 3;
    }

    // --- the leftover gather stage, last, over the single full-width block ---
    //
    // Same split as the de-interleave side: unroll the register-within-group
    // loop (whose index the gather's masks derive from), not the group loop.
    if lo > 1 {
        let sub = smooth;

        let mut i = 0;
        while i < sub {
            __unroll_small!(for t < lo {
                // SAFETY: `lo * i + t < lo * sub == n`, and the gather reads
                // `r * sub + i < lo * sub == n`.
                unsafe { *tmp.get_unchecked_mut(lo * i + t) = gather_interleaved::<R>(buf, 0, sub, i, t, lo) };
            });
            i += 1;
        }

        copy_regs::<R>(buf, tmp, n);
    }
}

/// [`deinterleave_any`] over flat slices: `p` streams from `p` contiguous
/// registers, one gather each. `p` must be a compile-time constant
/// (`== src.len() == out.len()`); the wrappers guarantee it.
#[inline(always)]
fn deinterleave_any_flat<R: Register>(src: &[Storage<R>], out: &mut [Storage<R>], p: usize) {
    __unroll_small!(for j < p {
        // SAFETY: `j < p == out.len()`.
        unsafe { *out.get_unchecked_mut(j) = gather_deinterleaved::<R>(src, 0, j, p) };
    });
}

/// [`interleave_any`] over flat slices. The exact inverse of
/// [`deinterleave_any_flat`], with the same constant-`p` requirement.
#[inline(always)]
fn interleave_any_flat<R: Register>(values: &[Storage<R>], out: &mut [Storage<R>], p: usize) {
    __unroll_small!(for t < p {
        // SAFETY: `t < p == out.len()`.
        unsafe { *out.get_unchecked_mut(t) = gather_interleaved::<R>(values, 0, 1, 0, t, p) };
    });
}

/// De-interleave `N` contiguous registers into `N` streams with a single
/// permute+blend gather round and no stage decomposition. This is the leftover
/// path of [`deinterleave_n`] applied at full width, and the default body of
/// [`Register::deinterleave_radix`]. It needs only `GenericArray<_, LANES>`
/// index arrays, so `N` is unbounded.
#[inline(always)]
pub fn deinterleave_any<R: Register, const N: usize>(src: [Storage<R>; N]) -> [Storage<R>; N] {
    let mut out = [R::EMPTY; N];
    deinterleave_any_flat::<R>(&src, &mut out, N);
    out
}

/// Interleave `N` streams into `N` contiguous registers with a single gather
/// round. The exact inverse of [`deinterleave_any`].
#[inline(always)]
pub fn interleave_any<R: Register, const N: usize>(values: [Storage<R>; N]) -> [Storage<R>; N] {
    let mut out = [R::EMPTY; N];
    interleave_any_flat::<R>(&values, &mut out, N);
    out
}

/// The non-native body of [`Register::deinterleave_radix`]: forward `N == 2` to
/// the required [`InterleaveRegister::deinterleave`](crate::register::InterleaveRegister::deinterleave)
/// primitive, `N >= 4` to the register's own
/// [`deinterleave_radix_by::<N, 1>`](Register::deinterleave_radix_by), and `N == 3`
/// (plus the trivial `N == 1`) to the single-round [`deinterleave_any`] gather.
///
/// Backends that add a native radix (e.g. radix-3) call this for the arms they
/// do not handle, so the forwards and the gather fallback live in one
/// place. `N` is a compile-time constant at every call site, so the `if` folds.
#[inline(always)]
pub fn deinterleave_radix_default<R: Register, const N: usize>(inputs: [Storage<R>; N]) -> [Storage<R>; N] {
    if const { N == 2 } {
        // SAFETY: `N == 2` on this arm.
        let (a, b) = unsafe { (*inputs.get_unchecked(0), *inputs.get_unchecked(1)) };
        let (r0, r1) = R::deinterleave(a, b);
        let mut out = [R::EMPTY; N];
        // SAFETY: as above.
        unsafe {
            *out.get_unchecked_mut(0) = r0;
            *out.get_unchecked_mut(1) = r1;
        }
        out
    } else if const { N >= 4 } {
        // The register's `(N, 1)` op: its native square transposes, the strided-square
        // split, or the staged engine, never worse than the one-round gather (far fewer
        // shuffles on AVX2 `f32x8` at radix 8 and 16). Radix 3 stays below: the stage engine's radix-3 rounds
        // call this method, so routing it to the engine would recurse.
        R::deinterleave_radix_by::<N, 1>(inputs)
    } else {
        deinterleave_any::<R, N>(inputs)
    }
}

/// The non-native body of [`Register::interleave_radix`], and the exact inverse
/// of [`deinterleave_radix_default`]: `N == 2` forwards to
/// [`InterleaveRegister::interleave`](crate::register::InterleaveRegister::interleave),
/// `N >= 4` to [`interleave_radix_by::<N, 1>`](Register::interleave_radix_by), and
/// `N == 3` uses [`interleave_any`].
#[inline(always)]
pub fn interleave_radix_default<R: Register, const N: usize>(inputs: [Storage<R>; N]) -> [Storage<R>; N] {
    if const { N == 2 } {
        // SAFETY: `N == 2` on this arm.
        let (a, b) = unsafe { (*inputs.get_unchecked(0), *inputs.get_unchecked(1)) };
        let (r0, r1) = R::interleave(a, b);
        let mut out = [R::EMPTY; N];
        // SAFETY: as above.
        unsafe {
            *out.get_unchecked_mut(0) = r0;
            *out.get_unchecked_mut(1) = r1;
        }
        out
    } else if const { N >= 4 } {
        // The register's `(N, 1)` op, as in `deinterleave_radix_default`.
        R::interleave_radix_by::<N, 1>(inputs)
    } else {
        interleave_any::<R, N>(inputs)
    }
}

/// Run `$body` for every lane index `$e` of `$R`, as two literal-unrolled batches of
/// up to 32 lanes (see [`interleave_by`]).
macro_rules! unroll_lanes_64 {
    ($R:ty, $e:ident, $body:block) => {
        __unroll_small!(const for lane < ({
            let l = <<$R as CoreRegister>::Lanes as Unsigned>::USIZE;
            if l < 32 { l } else { 32 }
        }) {
            let $e = lane;
            $body
        });
        __unroll_small!(const for lane < (<<$R as CoreRegister>::Lanes as Unsigned>::USIZE.saturating_sub(32)) {
            let $e = lane + 32;
            $body
        });
    };
}

/// Group-granularity 2-way interleave, the default body of
/// [`crate::register::Register::interleave_by`].
///
/// Blocks of `GROUP` consecutive elements move as a unit, never split: it is the
/// element-granularity [`InterleaveRegister::interleave`](crate::register::InterleaveRegister::interleave)
/// on the register
/// reinterpreted as `LANES / GROUP` elements of `GROUP *` the width. `GROUP == 1`
/// is exactly `interleave`; `GROUP == 2` is pair (complex) interleave, so
/// `lo == [a.G0, b.G0, a.G1, b.G1, ...]` over the low half of the groups and `hi`
/// over the high half. `GROUP` must divide `LANES`.
///
/// The lane loop is literal-unrolled (`__unroll_small!`), so every index is a
/// constant and the lane moves fold into the backend's own shuffles (`unpck` /
/// `shufps`, `zip`/`uzp`, one `i8x16.shuffle`) with no per-backend arm. A runtime
/// lane loop is not unrolled at 16 lanes and moves one element at a time through
/// the stack. The indexing stays checked: with constant indices the checks fold.
///
/// Lanes are unrolled in two literal batches of 32 (`__unroll_small!` stops at 32), so
/// 64-lane byte registers fold too. Past 64 the remainder is a runtime loop.
#[inline(always)]
pub fn interleave_by<R: Register, const GROUP: usize>(a: Storage<R>, b: Storage<R>) -> (Storage<R>, Storage<R>) {
    let groups = <R::Lanes as Unsigned>::USIZE / GROUP;
    let mut lo = R::EMPTY;
    let mut hi = R::EMPTY;
    {
        let sa = R::as_slice(&a);
        let sb = R::as_slice(&b);
        let dlo = R::as_mut_slice(&mut lo);
        let dhi = R::as_mut_slice(&mut hi);
        // The interleaved group sequence is `[a.G0, b.G0, a.G1, b.G1, ...]` (`2*groups` groups);
        // `lo` is its first `groups`, `hi` the rest. Output group `k` (element `e = k*GROUP + sub`)
        // is source group `k/2` of `a` (k even) or `b` (k odd); `hi`'s group `k` is `groups + k`.
        unroll_lanes_64!(R, e, {
            let k = e / GROUP;
            let sub = e % GROUP;
            let kh = groups + k;
            let s0 = if k % 2 == 0 { sa } else { sb };
            let s1 = if kh % 2 == 0 { sa } else { sb };
            dlo[e] = s0[(k / 2) * GROUP + sub];
            dhi[e] = s1[(kh / 2) * GROUP + sub];
        });
    }
    (lo, hi)
}

/// Group-granularity de-interleave, the exact inverse of [`interleave_by`].
/// Default body of [`crate::register::Register::deinterleave_by`].
#[inline(always)]
pub fn deinterleave_by<R: Register, const GROUP: usize>(a: Storage<R>, b: Storage<R>) -> (Storage<R>, Storage<R>) {
    let groups = <R::Lanes as Unsigned>::USIZE / GROUP;
    let mut o0 = R::EMPTY;
    let mut o1 = R::EMPTY;
    {
        let sa = R::as_slice(&a);
        let sb = R::as_slice(&b);
        let d0 = R::as_mut_slice(&mut o0);
        let d1 = R::as_mut_slice(&mut o1);
        // Invert `interleave_by`: `a.Gm` was placed at sequence group `2m`, `b.Gm` at `2m + 1`; the
        // first `groups` of the sequence live in `a` (the lo input), the rest in `b` (hi).
        unroll_lanes_64!(R, e, {
            let m = e / GROUP;
            let sub = e % GROUP;
            let (s0, p0) = if 2 * m < groups {
                (sa, 2 * m)
            } else {
                (sb, 2 * m - groups)
            };
            let (s1, p1) = if 2 * m + 1 < groups {
                (sa, 2 * m + 1)
            } else {
                (sb, 2 * m + 1 - groups)
            };
            d0[e] = s0[p0 * GROUP + sub];
            d1[e] = s1[p1 * GROUP + sub];
        });
    }
    (o0, o1)
}

/// The non-native body of [`Register::interleave_by`]: forward `GROUP == 1` to the
/// required [`InterleaveRegister::interleave`](crate::register::InterleaveRegister::interleave)
/// primitive and send every other
/// `GROUP` to the lane-wise [`interleave_by`] fallback. Backends that add a native
/// group size (e.g. `GROUP == 2`) call this for the sizes they do not handle.
#[inline(always)]
pub fn interleave_by_default<R: Register, const GROUP: usize>(
    a: Storage<R>,
    b: Storage<R>,
) -> (Storage<R>, Storage<R>) {
    if const { GROUP == 1 } {
        R::interleave(a, b)
    } else {
        interleave_by::<R, GROUP>(a, b)
    }
}

/// The non-native body of [`Register::deinterleave_by`], and the exact inverse
/// of [`interleave_by_default`].
#[inline(always)]
pub fn deinterleave_by_default<R: Register, const GROUP: usize>(
    a: Storage<R>,
    b: Storage<R>,
) -> (Storage<R>, Storage<R>) {
    if const { GROUP == 1 } {
        R::deinterleave(a, b)
    } else {
        deinterleave_by::<R, GROUP>(a, b)
    }
}

/// Group-granularity radix-`N` de-interleave via radix-2 staging over the native
/// [`Register::deinterleave_by`](crate::register::Register::deinterleave_by)`::<GROUP>`
/// primitive, for a power-of-two `N`. The exact `GROUP`-granular analogue of the
/// radix-2 stages in [`stages_deinterleave_flat`]: `log2(N)` butterfly rounds over
/// blocks that halve, then the free bit-reversal register re-slot (`digit_reversal`
/// is pure bit reversal when every stage is radix 2).
///
/// This is the intended lowering for a group-radix case (`N > 2`, `GROUP > 1`)
/// with no native arm. It composes the backend's own `deinterleave_by::<GROUP>`
/// (a single `unpck`/`zip`/pair-transpose on the backends that have it) instead of
/// the lane-wise scalar copy in [`deinterleave_radix_by_lanewise`], which stores
/// both registers to the stack and shuffles elements one at a time.
///
/// Note this does NOT beat a hand-written native *square* transpose (e.g.
/// `transpose_8x8` for `(8, 1)`): each radix-2 stage still uses the full-register
/// `deinterleave_by`, which crosses the 128-bit lane boundary every round, whereas a
/// native sequence defers all lane crossings to one round. The generic vocabulary has
/// no within-128 sublane op to express that, so the hot square cases keep their native
/// arms; this raises the floor for every *other* `(N, GROUP)`.
///
/// The stage loops stay runtime loops on purpose. Literal-unrolled, LLVM merges the
/// shuffles across stages into general byte shuffles that lower worse than the
/// per-stage ones (AVX2 `u8x32` at `(4, 2)`, SSE2 `u8x16` at `(8, 2)`).
#[inline(always)]
fn deinterleave_radix_by_pow2<R: Register, const N: usize, const GROUP: usize>(
    inputs: [Storage<R>; N],
) -> [Storage<R>; N] {
    let mut buf = inputs;
    let mut tmp = [R::EMPTY; N];

    // Radix-2 butterfly stages at GROUP granularity, blocks shrinking N -> 1.
    let mut size = N;
    while size > 1 {
        let sub = size / 2;
        let mut base = 0;
        while base < N {
            let mut i = 0;
            while i < sub {
                let g = base + 2 * i;
                // SAFETY: g + 1 < base + size <= N, and the two writes land in the same block.
                unsafe {
                    let (evens, odds) = R::deinterleave_by::<GROUP>(*buf.get_unchecked(g), *buf.get_unchecked(g + 1));
                    *tmp.get_unchecked_mut(base + i) = evens;
                    *tmp.get_unchecked_mut(base + sub + i) = odds;
                }
                i += 1;
            }
            base += size;
        }
        copy_regs::<R>(&mut buf, &tmp, N);
        size = sub;
    }

    // Undo the bit-reversal the stages leave behind (free register re-slotting).
    let perm = const { digit_reversal::<N>() };
    let mut out = [R::EMPTY; N];
    let mut j = 0;
    while j < N {
        // SAFETY: perm[j] = stream_pos(j, N) < N by construction; j < N.
        unsafe { *out.get_unchecked_mut(j) = *buf.get_unchecked(*perm.get_unchecked(j)) };
        j += 1;
    }
    out
}

/// Lane-wise group-granularity radix-`N` de-interleave, the correctness-floor
/// fallback when `N` is not a power of two (the staged [`deinterleave_radix_by_pow2`]
/// needs radix-2 stages). Stores each register to a stack slice and shuffles elements
/// one group at a time.
///
/// Viewing each register as `groups = LANES / GROUP` groups of `GROUP` consecutive
/// elements, output register `r` group `q` is the `(q * N + r)`-th group of the
/// concatenated input sequence (input register `c / groups`, its group `c % groups`
/// for `c = q * N + r`).
#[inline(always)]
fn deinterleave_radix_by_lanewise<R: Register, const N: usize, const GROUP: usize>(
    inputs: [Storage<R>; N],
) -> [Storage<R>; N] {
    let lanes = R::lanes();
    let groups = lanes / GROUP;
    let mut out = [R::EMPTY; N];
    for (r, slot) in out.iter_mut().enumerate() {
        let d = R::as_mut_slice(slot);
        for q in 0..groups {
            let c = q * N + r;
            let src_reg = c / groups;
            let src_grp = c % groups;
            let s = R::as_slice(&inputs[src_reg]);
            for sub in 0..GROUP {
                d[q * GROUP + sub] = s[src_grp * GROUP + sub];
            }
        }
    }
    out
}

/// The group-radix (`GROUP >= 2`, `N > 2`) fallback dispatcher: staged radix-2 over the
/// native `deinterleave_by::<GROUP>` (`deinterleave_radix_by_pow2`) when that is the
/// cheaper choice, else the lane-wise floor (`deinterleave_radix_by_lanewise`).
///
/// Staged costs `(N/2)*log2(N)` `deinterleave_by::<GROUP>` calls, each `O(1)` cross-lane
/// permutes; lane-wise costs `O(N)` block moves that LLVM vectorizes for `GROUP >= 2`.
/// So staged wins while its stage count stays low (small `N`) **or** the group spans at
/// least a 128-bit sublane (`GROUP >= LANES/2`), where each `deinterleave_by` is a single
/// permute. Past that its `O(N log N)` permutes lose. On AVX2 `f32x8`, `(16, 2)` favors
/// lane-wise while `(8, 4)` and `(16, 4)` favor staged.
/// `GROUP == 1` never reaches here, because [`deinterleave_radix_by_default`] sends it to
/// the [`deinterleave_n`] staged engine. Native square transposes ((4,2)/(8,1)) intercept
/// in the register impls before the default.
#[inline(always)]
pub fn deinterleave_radix_by<R: Register, const N: usize, const GROUP: usize>(
    inputs: [Storage<R>; N],
) -> [Storage<R>; N] {
    if const { N.is_power_of_two() && (N <= 8 || 2 * GROUP >= <R::Lanes as Unsigned>::USIZE) } {
        deinterleave_radix_by_pow2::<R, N, GROUP>(inputs)
    } else {
        deinterleave_radix_by_lanewise::<R, N, GROUP>(inputs)
    }
}

/// The exact inverse of [`deinterleave_radix_by_pow2`]: scatter the streams into
/// bit-reversed register order, then replay the radix-2 stages bottom-up over the
/// native [`Register::interleave_by`](crate::register::Register::interleave_by)`::<GROUP>`.
/// Power-of-two `N` only, exactly as its inverse.
#[inline(always)]
fn interleave_radix_by_pow2<R: Register, const N: usize, const GROUP: usize>(
    inputs: [Storage<R>; N],
) -> [Storage<R>; N] {
    // Scatter into the bit-reversed order the stages expect.
    let perm = const { digit_reversal::<N>() };
    let mut buf = [R::EMPTY; N];
    let mut j = 0;
    while j < N {
        // SAFETY: perm[j] < N by construction; j < N.
        unsafe { *buf.get_unchecked_mut(*perm.get_unchecked(j)) = *inputs.get_unchecked(j) };
        j += 1;
    }

    // Radix-2 interleave stages at GROUP granularity, blocks growing 2 -> N.
    let mut tmp = [R::EMPTY; N];
    let mut size = 2;
    while size <= N {
        let sub = size / 2;
        let mut base = 0;
        while base < N {
            let mut i = 0;
            while i < sub {
                let g = base + 2 * i;
                // SAFETY: g + 1 < base + size <= N.
                unsafe {
                    let (lo, hi) =
                        R::interleave_by::<GROUP>(*buf.get_unchecked(base + i), *buf.get_unchecked(base + sub + i));
                    *tmp.get_unchecked_mut(g) = lo;
                    *tmp.get_unchecked_mut(g + 1) = hi;
                }
                i += 1;
            }
            base += size;
        }
        copy_regs::<R>(&mut buf, &tmp, N);
        size *= 2;
    }
    buf
}

/// Lane-wise group-granularity radix-`N` interleave, the non-power-of-two
/// correctness floor (inverse of [`deinterleave_radix_by_lanewise`]). The
/// concatenated output group `c = out_reg * groups + lg` is group `c / N` of input
/// register `c % N`.
#[inline(always)]
fn interleave_radix_by_lanewise<R: Register, const N: usize, const GROUP: usize>(
    inputs: [Storage<R>; N],
) -> [Storage<R>; N] {
    let lanes = R::lanes();
    let groups = lanes / GROUP;
    let mut out = [R::EMPTY; N];
    for (out_reg, slot) in out.iter_mut().enumerate() {
        let d = R::as_mut_slice(slot);
        for lg in 0..groups {
            let c = out_reg * groups + lg;
            let src_reg = c % N;
            let src_grp = c / N;
            let s = R::as_slice(&inputs[src_reg]);
            for sub in 0..GROUP {
                d[lg * GROUP + sub] = s[src_grp * GROUP + sub];
            }
        }
    }
    out
}

/// The group-radix interleave fallback dispatcher. The exact inverse of
/// [`deinterleave_radix_by`], with the same staged-vs-lane-wise choice.
#[inline(always)]
pub fn interleave_radix_by<R: Register, const N: usize, const GROUP: usize>(
    inputs: [Storage<R>; N],
) -> [Storage<R>; N] {
    if const { N.is_power_of_two() && (N <= 8 || 2 * GROUP >= <R::Lanes as Unsigned>::USIZE) } {
        interleave_radix_by_pow2::<R, N, GROUP>(inputs)
    } else {
        interleave_radix_by_lanewise::<R, N, GROUP>(inputs)
    }
}

/// Whether `R` holds one lane. Every (de)interleave of one-lane registers is the
/// identity (stream `j` is input `j`), so the engine entry points return early: the
/// scalar backend's emulated widths otherwise instantiate whole stage engines for
/// nothing, which dominated test build times once the chunk loops were unrolled.
#[inline(always)]
const fn single_lane<R: CoreRegister>() -> bool {
    <R::Lanes as Unsigned>::USIZE == 1
}

/// Whether radix `(N, GROUP)` on `R` splits into [`strided_squares`]: `K = LANES /
/// GROUP` groups per register is a power of two `<= 64` and `N` a multiple of it
/// above it. (`N == K` is the square itself, which a register handles directly.)
#[inline(always)]
const fn is_strided_squares<R: CoreRegister, const N: usize, const GROUP: usize>() -> bool {
    let l = <R::Lanes as Unsigned>::USIZE;
    if GROUP == 0 || GROUP > l || l % GROUP != 0 {
        return false;
    }
    let k = l / GROUP;
    k.is_power_of_two() && k <= 64 && N > k && N % k == 0
}

/// Radix `(N, GROUP)` with `N = q * K` (`K = LANES / GROUP`) as `q` independent
/// `K x K` square transposes over registers spaced `q` apart.
///
/// De-interleave: `out[r].group[s]` is flat group `s*N + r`, which lives in register
/// `(s*N + r) / K = s*q + r / K` at group `r % K`. With `r = b*K + j` that reads
/// `out[b*K + j].group[s] == inputs[s*q + b].group[j]`: the square transpose of
/// `{inputs[s*q + b]}_s`, landing in `out[b*K .. b*K + K]`. Interleave is the inverse,
/// the same squares read from `inputs[b*K ..]` and written back strided. Each square
/// is `R`'s own `(K, GROUP)` op, so a native transpose arm runs where one exists.
///
/// Staged rounds pass over every register `log2(N)` times. This costs one square
/// (`log2(K)` rounds, or one native transpose) per `K` registers, which saves shuffles
/// on SSE `f32x4` radix 8. `K` takes a literal ladder because `LANES / GROUP` is
/// not a const argument on stable, and only the matching arm is codegenned.
#[inline(always)]
fn strided_squares<R: Register, const N: usize, const GROUP: usize, const INTERLEAVE: bool>(
    inputs: [Storage<R>; N],
) -> [Storage<R>; N] {
    macro_rules! ladder {
        ($($k:literal)*) => {$(
            if const { <R::Lanes as Unsigned>::USIZE / GROUP == $k } {
                return strided_squares_k::<R, N, GROUP, INTERLEAVE, $k>(&inputs);
            }
        )*};
    }
    ladder!(1 2 4 8 16 32 64);
    unreachable!("is_strided_squares admits only power-of-two K <= 64")
}

/// One [`strided_squares`] at a literal `K`. The square loop is literal-unrolled so
/// every register index folds, and the `K`-long gather and scatter are plain moves.
#[inline(always)]
fn strided_squares_k<R: Register, const N: usize, const GROUP: usize, const INTERLEAVE: bool, const K: usize>(
    inputs: &[Storage<R>; N],
) -> [Storage<R>; N] {
    let q = N / K;
    let mut out = [R::EMPTY; N];
    __unroll_small!(const for b < (N / K) {
        let mut block = [R::EMPTY; K];
        let mut i = 0;
        while i < K {
            // SAFETY: `b < q` and `i < K`, so both `b*K + i` and `i*q + b` are `< q*K <= N`.
            block[i] = unsafe { *inputs.get_unchecked(if INTERLEAVE { b * K + i } else { i * q + b }) };
            i += 1;
        }
        let t = R::deinterleave_radix_by::<K, GROUP>(block);
        let mut j = 0;
        while j < K {
            // SAFETY: as above, with `j < K`.
            unsafe { *out.get_unchecked_mut(if INTERLEAVE { j * q + b } else { b * K + j }) = t[j] };
            j += 1;
        }
    });
    out
}

/// The non-native body of [`Register::deinterleave_radix_by`]: route each axis to its
/// best generic path. `GROUP == 1` is an `N`-way de-interleave, so it goes to the
/// mixed-radix [`deinterleave_n`] stage engine, NOT [`Register::deinterleave_radix`],
/// whose default is a single full-width gather that spills heavily past `~LANES`
/// registers (on AVX2 `f32x8`, an order of magnitude slower than staged at `(16, 1)`
/// and `(32, 1)`). `N == 2` is the [`Register::deinterleave_by`]
/// primitive. The group-radix case (`N > 2`, `GROUP >= 2`) goes to
/// [`deinterleave_radix_by`]'s staged-vs-lane-wise dispatch. Native square transposes
/// (the `(4, 2)` / `(8, 1)` AVX2 arms) intercept in the register impls before this.
/// Every `N`/`GROUP` is a compile-time constant, so the `if`s fold.
#[inline(always)]
pub fn deinterleave_radix_by_default<R: Register, const N: usize, const GROUP: usize>(
    inputs: [Storage<R>; N],
) -> [Storage<R>; N] {
    if const { single_lane::<R>() && GROUP == 1 } {
        return inputs;
    }
    if const { is_strided_squares::<R, N, GROUP>() } {
        return strided_squares::<R, N, GROUP, false>(inputs);
    }

    if const { GROUP == 1 } {
        deinterleave_n::<R, N>(inputs)
    } else if const { N == 2 } {
        // SAFETY: `N == 2` on this arm.
        let (a, b) = unsafe { (*inputs.get_unchecked(0), *inputs.get_unchecked(1)) };
        let (o0, o1) = R::deinterleave_by::<GROUP>(a, b);
        let mut out = [R::EMPTY; N];
        // SAFETY: as above.
        unsafe {
            *out.get_unchecked_mut(0) = o0;
            *out.get_unchecked_mut(1) = o1;
        }
        out
    } else {
        deinterleave_radix_by::<R, N, GROUP>(inputs)
    }
}

/// The non-native body of [`Register::interleave_radix_by`], and the exact inverse of
/// [`deinterleave_radix_by_default`]: `GROUP == 1` to the [`interleave_n`] stage engine
/// (not the single-gather `Register::interleave_radix`), `N == 2` to `interleave_by`, the
/// group-radix case to [`interleave_radix_by`].
#[inline(always)]
pub fn interleave_radix_by_default<R: Register, const N: usize, const GROUP: usize>(
    inputs: [Storage<R>; N],
) -> [Storage<R>; N] {
    if const { single_lane::<R>() && GROUP == 1 } {
        return inputs;
    }
    if const { is_strided_squares::<R, N, GROUP>() } {
        return strided_squares::<R, N, GROUP, true>(inputs);
    }

    if const { GROUP == 1 } {
        interleave_n::<R, N>(inputs)
    } else if const { N == 2 } {
        // SAFETY: `N == 2` on this arm.
        let (a, b) = unsafe { (*inputs.get_unchecked(0), *inputs.get_unchecked(1)) };
        let (o0, o1) = R::interleave_by::<GROUP>(a, b);
        let mut out = [R::EMPTY; N];
        // SAFETY: as above.
        unsafe {
            *out.get_unchecked_mut(0) = o0;
            *out.get_unchecked_mut(1) = o1;
        }
        out
    } else {
        interleave_radix_by::<R, N, GROUP>(inputs)
    }
}

/// The digit-reversal permutation, materialized at compile time:
/// `DIGIT_REVERSAL[j]` is the buffer slot stream `j` ends up in.
///
/// This MUST be a const table rather than a call to [`stream_pos`] in the loop.
/// `stream_pos` is recursive and full of `/` and `%`. With a runtime `j` it does
/// not fold, and the loop keeps its divisions, its branches, and a
/// `panic_bounds_check` (the compiler cannot prove `stream_pos(j, N) < N`). That
/// alone is more code than the butterfly whose output it permutes.
#[inline(always)]
const fn digit_reversal<const N: usize>() -> [usize; N] {
    let mut t = [0usize; N];

    let mut j = 0;
    while j < N {
        t[j] = stream_pos(j, N);
        j += 1;
    }

    t
}

/// [`digit_reversal`] for a grouped problem of `M * (TAIL + 1)` streams, stored
/// as a group array purely so the length is spellable; consumed through
/// [`flat_groups`].
#[inline(always)]
const fn digit_reversal_grouped<const M: usize, const TAIL: usize>() -> [StreamGroup<usize, TAIL>; M] {
    let mut t = [StreamGroup {
        head: 0usize,
        tail: [0usize; TAIL],
    }; M];

    let c = TAIL + 1;
    let n = M * c;

    let mut j = 0;
    while j < n {
        let pos = stream_pos(j, n);
        if j % c == 0 {
            t[j / c].head = pos;
        } else {
            t[j / c].tail[j % c - 1] = pos;
        }
        j += 1;
    }

    t
}

/// De-interleave `N` contiguous registers into `N` streams, for *any* `N >= 1`,
/// via the mixed-radix stage engine (see the module docs): a leftover gather
/// stage for the non-{2,3}-smooth factor, radix-3 rounds, a radix-2 butterfly,
/// then the free digit-reversal un-permutation.
///
/// For a prime `N >= 5` the leftover stage IS the whole decomposition (radix
/// `N`, one group), so this reduces to [`deinterleave_any`] with no special
/// case.
#[inline(always)]
pub fn deinterleave_n<R: Register, const N: usize>(src: [Storage<R>; N]) -> [Storage<R>; N] {
    if const { single_lane::<R>() } {
        return src;
    }
    let mut buf = src;
    let mut tmp = [R::EMPTY; N];
    stages_deinterleave_flat::<R>(&mut buf, &mut tmp, N, const { leftover(N) });

    // Undo the digit reversal the stages leave behind. This only re-slots
    // registers, which costs nothing once the table is a constant.
    let perm = const { digit_reversal::<N>() };

    let mut j = 0;
    while j < N {
        // SAFETY: `stream_pos(_, N) < N` by construction.
        unsafe { *tmp.get_unchecked_mut(j) = *buf.get_unchecked(perm[j]) };
        j += 1;
    }

    tmp
}

/// Interleave `N` streams into `N` contiguous registers, for *any* `N >= 1`.
/// The exact inverse of [`deinterleave_n`].
#[inline(always)]
pub fn interleave_n<R: Register, const N: usize>(values: [Storage<R>; N]) -> [Storage<R>; N] {
    if const { single_lane::<R>() } {
        return values;
    }
    // Scatter into digit-reversed order, then replay the stages backwards.
    let perm = const { digit_reversal::<N>() };

    let mut buf = [R::EMPTY; N];
    let mut j = 0;
    while j < N {
        // SAFETY: `stream_pos(_, N) < N` by construction.
        unsafe { *buf.get_unchecked_mut(perm[j]) = *values.get_unchecked(j) };
        j += 1;
    }

    let mut tmp = [R::EMPTY; N];
    stages_interleave_flat::<R>(&mut buf, &mut tmp, N, const { leftover(N) });
    buf
}

/// The flat view of `[[T; C]; M]` as `[T; M * C]`. This is the array form of
/// [`flat_groups`], and needs no wrapper type because nested arrays are already
/// contiguous.
#[inline(always)]
pub fn flat_arrays<T, const C: usize, const M: usize>(records: &[[T; C]; M]) -> &[T] {
    // SAFETY: `[[T; C]; M]` is `M * C` contiguous `T` by array layout.
    unsafe { core::slice::from_raw_parts(records.as_ptr() as *const T, M * C) }
}

/// Mutable [`flat_arrays`].
#[inline(always)]
pub fn flat_arrays_mut<T, const C: usize, const M: usize>(records: &mut [[T; C]; M]) -> &mut [T] {
    // SAFETY: as in `flat_arrays`.
    unsafe { core::slice::from_raw_parts_mut(records.as_mut_ptr() as *mut T, M * C) }
}

/// [`digit_reversal`] for `M` records of `C` components, shaped so the length is
/// spellable from `M` and `C` alone.
#[inline(always)]
const fn digit_reversal_arrays<const M: usize, const C: usize>() -> [[usize; C]; M] {
    let mut t = [[0usize; C]; M];

    let n = M * C;

    let mut j = 0;
    while j < n {
        t[j / C][j % C] = stream_pos(j, n);
        j += 1;
    }

    t
}

/// [`deinterleave_n`] for `M` records of `C` components each (`M * C` streams).
///
/// The sibling of [`deinterleave_grouped`], keyed on the component COUNT rather
/// than on the count minus one. The two exist because stable Rust can compute
/// neither `C = TAIL + 1` nor `TAIL = C - 1` as a const-generic argument, so a
/// caller can only use whichever one its own const generic already spells:
/// `Dual<V, N>` has `N` derivative parts and reaches for `TAIL = N`, while a
/// geometric `Vector<V, N>` has `N` components and reaches for `C = N`. Both run
/// the same engine at the same cost.
#[inline(always)]
pub fn deinterleave_arrays<R: Register, const M: usize, const C: usize>(
    src: [[Storage<R>; C]; M],
) -> [[Storage<R>; C]; M] {
    const { assert!(M >= 1 && C >= 1) };
    if const { single_lane::<R>() } {
        return src;
    }

    let n = M * C;

    let mut buf = src;
    let mut tmp = [[R::EMPTY; C]; M];
    stages_deinterleave_flat::<R>(
        flat_arrays_mut(&mut buf),
        flat_arrays_mut(&mut tmp),
        n,
        const { leftover(M * C) },
    );

    let perm = const { digit_reversal_arrays::<M, C>() };
    let perm = flat_arrays(&perm);

    let src_flat = flat_arrays(&buf);
    let out_flat = flat_arrays_mut(&mut tmp);

    let mut j = 0;
    while j < n {
        // SAFETY: `stream_pos(_, n) < n` by construction, `j < n`.
        unsafe { *out_flat.get_unchecked_mut(j) = *src_flat.get_unchecked(*perm.get_unchecked(j)) };
        j += 1;
    }

    tmp
}

/// [`interleave_n`] for `M` records of `C` components. The exact inverse of
/// [`deinterleave_arrays`].
#[inline(always)]
pub fn interleave_arrays<R: Register, const M: usize, const C: usize>(
    values: [[Storage<R>; C]; M],
) -> [[Storage<R>; C]; M] {
    const { assert!(M >= 1 && C >= 1) };
    if const { single_lane::<R>() } {
        return values;
    }

    let n = M * C;

    let perm = const { digit_reversal_arrays::<M, C>() };
    let perm = flat_arrays(&perm);

    let mut buf = [[R::EMPTY; C]; M];
    {
        let src_flat = flat_arrays(&values);
        let buf_flat = flat_arrays_mut(&mut buf);

        let mut j = 0;
        while j < n {
            // SAFETY: `stream_pos(_, n) < n` by construction, `j < n`.
            unsafe { *buf_flat.get_unchecked_mut(*perm.get_unchecked(j)) = *src_flat.get_unchecked(j) };
            j += 1;
        }
    }

    let mut tmp = [[R::EMPTY; C]; M];
    stages_interleave_flat::<R>(
        flat_arrays_mut(&mut buf),
        flat_arrays_mut(&mut tmp),
        n,
        const { leftover(M * C) },
    );
    buf
}

/// [`deinterleave_n`] for `M * (TAIL + 1)` streams, the grouped form for a
/// composite element type that cannot spell its stream count as a plain
/// const-generic argument (see the module docs). `src` is the flat AoS span typed as groups. The output's
/// group `j`, component `c` is stream `j * (TAIL + 1) + c`, i.e. group `j` IS
/// composite stream `j`, de-interleaved, with its components split out.
#[inline(always)]
pub fn deinterleave_grouped<R: Register, const M: usize, const TAIL: usize>(
    src: [StreamGroup<Storage<R>, TAIL>; M],
) -> [StreamGroup<Storage<R>, TAIL>; M] {
    const { assert!(M >= 1) };
    if const { single_lane::<R>() } {
        return src;
    }

    let n = M * (TAIL + 1);

    let empty = StreamGroup {
        head: R::EMPTY,
        tail: [R::EMPTY; TAIL],
    };

    let mut buf = src;
    let mut tmp = [empty; M];
    stages_deinterleave_flat::<R>(
        flat_groups_mut(&mut buf),
        flat_groups_mut(&mut tmp),
        n,
        const { leftover(M * (TAIL + 1)) },
    );

    let perm = const { digit_reversal_grouped::<M, TAIL>() };
    let perm = flat_groups(&perm);

    let src_flat = flat_groups(&buf);
    let out_flat = flat_groups_mut(&mut tmp);

    let mut j = 0;
    while j < n {
        // SAFETY: `stream_pos(_, n) < n` by construction, `j < n`.
        unsafe { *out_flat.get_unchecked_mut(j) = *src_flat.get_unchecked(*perm.get_unchecked(j)) };
        j += 1;
    }

    tmp
}

/// [`interleave_n`] for `M * (TAIL + 1)` streams. The exact inverse of
/// [`deinterleave_grouped`]: group `j`'s components become composite stream `j`
/// of the flat AoS output.
#[inline(always)]
pub fn interleave_grouped<R: Register, const M: usize, const TAIL: usize>(
    values: [StreamGroup<Storage<R>, TAIL>; M],
) -> [StreamGroup<Storage<R>, TAIL>; M] {
    const { assert!(M >= 1) };
    if const { single_lane::<R>() } {
        return values;
    }

    let n = M * (TAIL + 1);

    let empty = StreamGroup {
        head: R::EMPTY,
        tail: [R::EMPTY; TAIL],
    };

    let perm = const { digit_reversal_grouped::<M, TAIL>() };
    let perm = flat_groups(&perm);

    let mut buf = [empty; M];
    {
        let src_flat = flat_groups(&values);
        let buf_flat = flat_groups_mut(&mut buf);

        let mut j = 0;
        while j < n {
            // SAFETY: `stream_pos(_, n) < n` by construction, `j < n`.
            unsafe { *buf_flat.get_unchecked_mut(*perm.get_unchecked(j)) = *src_flat.get_unchecked(j) };
            j += 1;
        }
    }

    let mut tmp = [empty; M];
    stages_interleave_flat::<R>(
        flat_groups_mut(&mut buf),
        flat_groups_mut(&mut tmp),
        n,
        const { leftover(M * (TAIL + 1)) },
    );
    buf
}
