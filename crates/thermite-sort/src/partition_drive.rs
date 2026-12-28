//! The partition's control flow: which keys are read when, and where each vector is
//! stored. Every offset the SIMD side uses unchecked comes from [`drive`], proved in
//! bounds together with the slack argument that keeps unread and placed keys intact.
//! The file is integer-only so a Creusot harness can include it; the contracts are
//! `cfg_attr(thermite_creusot, ..)` and vanish from every other build.
//!
//! What the proof takes on trust is [`Kernel`]'s `ensures`: a mask never selects more
//! lanes than were offered.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// Vectors consumed per loop iteration. Two is enough to saturate memory
/// bandwidth, but four sorts measurably faster; vqsort uses four as well.
pub const UNROLL: usize = 4;

/// Vectors left for the buffered path at the end.
///
/// Slack shrinks by one vector per store, so only the very last stores can run short
/// of it. Reserving the final two keeps the branch out of the loop entirely.
const RESERVED: usize = 2;

/// The SIMD side of one partition call: `len` keys, `lanes` per vector, and
/// `UNROLL + 2` vectors of scratch per side.
///
/// The driver holds the loaded vectors as locals. Held in the kernel they would be
/// written to memory on every iteration.
pub(crate) trait Kernel {
    /// One vector of every stream.
    type Vector: Copy;

    #[cfg(thermite_creusot)]
    #[logic]
    fn len(self) -> Int;

    #[cfg(thermite_creusot)]
    #[logic]
    fn lanes(self) -> Int;

    /// A placeholder to initialize arrays with.
    fn zero() -> Self::Vector;

    /// Load the vector at `at`.
    ///
    /// # Safety
    /// `at + lanes <= len`.
    #[cfg_attr(thermite_creusot, requires(at@ + self.lanes() <= self.len()))]
    unsafe fn load(&self, at: usize) -> Self::Vector;

    /// Append `v` to the scratch, left keys at `n_l` and right keys at `n_r`. Returns
    /// how many went each way.
    ///
    /// # Safety
    /// `n_l` and `n_r` at most `(UNROLL + 1) * lanes`.
    #[cfg_attr(thermite_creusot,
        requires(n_l@ <= 5 * self.lanes() && n_r@ <= 5 * self.lanes()),
        ensures((^self).len() == self.len() && (^self).lanes() == self.lanes()),
        ensures(result.0@ + result.1@ == self.lanes()),
    )]
    unsafe fn buffer(&mut self, v: Self::Vector, n_l: usize, n_r: usize) -> (usize, usize);

    /// [`buffer`](Self::buffer) for the lanes of `v` from `skip` up.
    ///
    /// # Safety
    /// `skip < lanes`, `n_l` and `n_r` at most `(UNROLL + 1) * lanes`.
    #[cfg_attr(thermite_creusot,
        requires(skip@ < self.lanes() && n_l@ <= 5 * self.lanes() && n_r@ <= 5 * self.lanes()),
        ensures((^self).len() == self.len() && (^self).lanes() == self.lanes()),
        ensures(result.0@ + result.1@ == self.lanes() - skip@),
    )]
    unsafe fn buffer_from(&mut self, v: Self::Vector, skip: usize, n_l: usize, n_r: usize) -> (usize, usize);

    /// Store `v`, compacted, at both `a` (left keys first) and `b` (right keys last).
    /// Returns how many keys went left.
    ///
    /// # Safety
    /// `a + lanes <= b` and `b + lanes <= len`.
    #[cfg_attr(thermite_creusot,
        requires(a@ + self.lanes() <= b@ && b@ + self.lanes() <= self.len()),
        ensures((^self).len() == self.len() && (^self).lanes() == self.lanes()),
        ensures(result@ <= self.lanes()),
    )]
    unsafe fn place(&mut self, v: Self::Vector, a: usize, b: usize) -> usize;

    /// Copy the scratch back: `n_l` left keys at `at`, then `n_r` right keys.
    ///
    /// # Safety
    /// `at + n_l + n_r <= len`, both counts buffered before.
    #[cfg_attr(thermite_creusot,
        requires(at@ + n_l@ + n_r@ <= self.len()),
        requires(n_l@ <= 6 * self.lanes() && n_r@ <= 6 * self.lanes()),
        ensures((^self).len() == self.len() && (^self).lanes() == self.lanes()),
    )]
    unsafe fn drain(&mut self, n_l: usize, n_r: usize, at: usize);
}

/// Partition `num` keys, `n` per vector. Returns the split point, at most `num`.
///
/// # Safety
/// `k` works on `num` keys with `n >= 1` lanes, `num >= 2 * UNROLL * n`, and `num` is a
/// slice length (at most `isize::MAX`).
#[cfg_attr(thermite_creusot,
    requires(k.len() == num@ && k.lanes() == n@ && n@ >= 1),
    requires(8 * n@ <= num@ && 2 * num@ <= usize::MAX@),
    ensures(result@ <= num@),
)]
#[inline(always)]
pub(crate) unsafe fn drive<K: Kernel>(k: &mut K, num: usize, n: usize) -> usize {
    #[cfg(thermite_creusot)]
    let (len, lanes) = (snapshot!(num@), snapshot!(n@));

    let block = UNROLL * n;
    let blocks = num / block;
    #[cfg(thermite_creusot)]
    proof_assert!(blocks@ * block@ <= num@ && num@ < blocks@ * block@ + block@);
    #[cfg(thermite_creusot)]
    proof_assert!(blocks@ >= 2);
    let main = blocks * block;

    let mut n_l = 0usize;
    let mut n_r = 0usize;

    // --- ragged tail -------------------------------------------------------
    // Lift `num % block` keys out so the main region is an exact multiple of a
    // block, and so their slots become writable. Vectorized rather than a
    // scalar walk: a per-key branch here is up to `block - 1` coin flips per
    // call on random input.
    let mut i = main;
    #[cfg_attr(thermite_creusot, invariant(k.len() == *len && k.lanes() == *lanes))]
    #[cfg_attr(thermite_creusot, invariant(main@ <= i@ && i@ <= num@ && n_l@ + n_r@ == i@ - main@))]
    while i + n <= num {
        let (l, r) = unsafe {
            let v = k.load(i);
            k.buffer(v, n_l, n_r)
        };
        n_l += l;
        n_r += r;
        i += n;
    }
    if i < num {
        // The last `n` keys of the slice cover the remainder; the leading lanes
        // belong to vectors already buffered (or to the main region) and are
        // skipped. This runs before anything stores.
        let (l, r) = unsafe {
            let v = k.load(num - n);
            k.buffer_from(v, n - (num - i), n_l, n_r)
        };
        n_l += l;
        n_r += r;
    }
    #[cfg(thermite_creusot)]
    let ragged = snapshot!(num@ - main@);
    #[cfg(thermite_creusot)]
    proof_assert!(n_l@ + n_r@ == *ragged && *ragged < 4 * n@);

    // --- prologue ----------------------------------------------------------
    // Lift a block from each end into registers, opening the write hole.
    let mut read_l = block;
    let mut read_r = main - block;
    let mut head = [K::zero(); UNROLL];
    let mut tail = [K::zero(); UNROLL];
    let mut i = 0;
    #[cfg_attr(thermite_creusot, invariant(k.len() == *len && k.lanes() == *lanes))]
    #[cfg_attr(thermite_creusot, invariant(i@ <= 4))]
    while i < UNROLL {
        unsafe {
            head[i] = k.load(i * n);
            tail[i] = k.load(read_r + i * n);
        }
        i += 1;
    }

    // The write hole is `[write_l, write_l + remaining)` minus the unread keys
    // `[read_l, read_r)`.
    let mut write_l = 0usize;
    let mut remaining = num;

    // --- main loop ---------------------------------------------------------
    // Whole blocks still unread.
    #[cfg(thermite_creusot)]
    let mut unread = snapshot!(blocks@ - 2);
    #[cfg_attr(thermite_creusot, invariant(k.len() == *len && k.lanes() == *lanes))]
    #[cfg_attr(thermite_creusot, invariant(*unread >= 0 && read_r@ - read_l@ == *unread * block@))]
    #[cfg_attr(thermite_creusot, invariant(write_l@ <= read_l@ && read_r@ <= write_l@ + remaining@))]
    #[cfg_attr(thermite_creusot, invariant(write_l@ + remaining@ <= num@))]
    #[cfg_attr(thermite_creusot, invariant(remaining@ == read_r@ - read_l@ + 8 * n@ + *ragged))]
    while read_l != read_r {
        #[cfg(thermite_creusot)]
        proof_assert!(*unread >= 1 && read_r@ - read_l@ >= block@);

        // Read from the side with less room, so both have a block of it.
        // Each arm does its own loads: one shared offset compiles to a select, which
        // makes every load wait on the previous vector's count.
        let mut held = [K::zero(); UNROLL];
        if read_l - write_l > block {
            read_r -= block;
            let mut i = 0;
            #[cfg_attr(thermite_creusot, invariant(k.len() == *len && k.lanes() == *lanes))]
            #[cfg_attr(thermite_creusot, invariant(i@ <= 4))]
            while i < UNROLL {
                held[i] = unsafe { k.load(read_r + i * n) };
                i += 1;
            }
        } else {
            let mut i = 0;
            #[cfg_attr(thermite_creusot, invariant(k.len() == *len && k.lanes() == *lanes))]
            #[cfg_attr(thermite_creusot, invariant(i@ <= 4))]
            while i < UNROLL {
                held[i] = unsafe { k.load(read_l + i * n) };
                i += 1;
            }
            read_l += block;
        }
        #[cfg(thermite_creusot)]
        {
            unread = snapshot!(*unread - 1);
        }

        let mut i = 0;
        #[cfg_attr(thermite_creusot, invariant(k.len() == *len && k.lanes() == *lanes))]
        #[cfg_attr(thermite_creusot, invariant(i@ <= 4))]
        #[cfg_attr(thermite_creusot, invariant(write_l@ + (4 - i@) * n@ <= read_l@))]
        #[cfg_attr(thermite_creusot, invariant(read_r@ + (4 - i@) * n@ <= write_l@ + remaining@))]
        #[cfg_attr(thermite_creusot, invariant(write_l@ + remaining@ <= num@))]
        #[cfg_attr(thermite_creusot, invariant(remaining@ == read_r@ - read_l@ + (12 - i@) * n@ + *ragged))]
        while i < UNROLL {
            remaining -= n;
            // Neither store touches an unread key.
            #[cfg(thermite_creusot)]
            proof_assert!(write_l@ + n@ <= read_l@ && read_r@ <= write_l@ + remaining@);
            write_l += unsafe { k.place(held[i], write_l, write_l + remaining) };
            i += 1;
        }
    }

    // --- epilogue: drain the register-held blocks --------------------------
    let mut i = 0;
    #[cfg_attr(thermite_creusot, invariant(k.len() == *len && k.lanes() == *lanes))]
    #[cfg_attr(thermite_creusot, invariant(i@ <= 4 && write_l@ + remaining@ <= num@))]
    #[cfg_attr(thermite_creusot, invariant(remaining@ == (8 - i@) * n@ + *ragged))]
    while i < UNROLL {
        remaining -= n;
        write_l += unsafe { k.place(head[i], write_l, write_l + remaining) };
        i += 1;
    }
    let mut i = 0;
    #[cfg_attr(thermite_creusot, invariant(k.len() == *len && k.lanes() == *lanes))]
    #[cfg_attr(thermite_creusot, invariant(i@ <= 2 && write_l@ + remaining@ <= num@))]
    #[cfg_attr(thermite_creusot, invariant(remaining@ == (4 - i@) * n@ + *ragged))]
    while i < UNROLL - RESERVED {
        remaining -= n;
        write_l += unsafe { k.place(tail[i], write_l, write_l + remaining) };
        i += 1;
    }
    let mut i = UNROLL - RESERVED;
    #[cfg_attr(thermite_creusot, invariant(k.len() == *len && k.lanes() == *lanes))]
    #[cfg_attr(thermite_creusot, invariant(2 <= i@ && i@ <= 4))]
    #[cfg_attr(thermite_creusot, invariant(n_l@ + n_r@ == (i@ - 2) * n@ + *ragged))]
    while i < UNROLL {
        let (l, r) = unsafe { k.buffer(tail[i], n_l, n_r) };
        n_l += l;
        n_r += r;
        i += 1;
    }

    // Everything not yet in the array is in the scratch, and the gap between
    // the cursors is exactly its size.
    debug_assert!(remaining == n_l + n_r, "buffered keys must account for the gap");
    unsafe { k.drain(n_l, n_r, write_l) };

    write_l + n_l
}
