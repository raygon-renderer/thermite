//! Staging for one stream with time in lanes: a block of `n <= W::LANES` consecutive
//! samples moves between a slice and a vector, whole vectors directly and a ragged tail
//! through a lane array, so a tail runs the same vector arithmetic as the body.

use thermite::generic_array::GenericArray;
use thermite::prelude::*;

/// Lanes `0..n` from `p[0..n]`, zeros above.
///
/// # Safety
///
/// `p` points at `n` readable elements, `n <= W::LANES`.
#[inline(always)]
pub(crate) unsafe fn load_n<W: GenericVector>(p: *const W::Element, n: usize) -> W {
    if n == W::LANES {
        unsafe { W::load(p) }
    } else {
        let mut a: GenericArray<W::Element, W::Lanes> = GenericArray::default();
        for j in 0..n {
            a[j] = unsafe { *p.add(j) };
        }
        W::from_slice(&a)
    }
}

/// Lanes `0..n` of `v` into `p[0..n]`.
///
/// # Safety
///
/// `p` points at `n` writable elements, `n <= W::LANES`.
#[inline(always)]
pub(crate) unsafe fn store_n<W: GenericVector>(v: W, p: *mut W::Element, n: usize) {
    if n == W::LANES {
        unsafe { v.store(p) }
    } else {
        let mut a: GenericArray<W::Element, W::Lanes> = GenericArray::default();
        v.copy_to_slice(&mut a);
        for j in 0..n {
            unsafe { *p.add(j) = a[j] };
        }
    }
}

/// `W` consecutive samples of a power-of-two ring of `rows` elements at `p`, from
/// position `s` (below `rows`), wrapping past the end.
///
/// # Safety
///
/// `p` points at `rows` readable elements, and `rows` is a power of two.
#[inline(always)]
pub(crate) unsafe fn ring_load<W: GenericVector>(p: *const W::Element, rows: usize, s: usize) -> W {
    if s + W::LANES <= rows {
        unsafe { W::load(p.add(s)) }
    } else {
        let mut a: GenericArray<W::Element, W::Lanes> = GenericArray::default();
        for j in 0..W::LANES {
            a[j] = unsafe { *p.add((s + j) & (rows - 1)) };
        }
        W::from_slice(&a)
    }
}

/// Lanes `0..n` of `v` into a power-of-two ring of `rows` elements at `p`, from position
/// `s` (below `rows`), wrapping past the end.
///
/// # Safety
///
/// `p` points at `rows` writable elements, `rows` is a power of two, `n <= W::LANES`.
#[inline(always)]
pub(crate) unsafe fn ring_store<W: GenericVector>(v: W, p: *mut W::Element, rows: usize, s: usize, n: usize) {
    if n == W::LANES && s + W::LANES <= rows {
        unsafe { v.store(p.add(s)) }
    } else {
        let mut a: GenericArray<W::Element, W::Lanes> = GenericArray::default();
        v.copy_to_slice(&mut a);
        for j in 0..n {
            unsafe { *p.add((s + j) & (rows - 1)) = a[j] };
        }
    }
}

/// Lane `n - 1` of `v` (`1 <= n <= W::LANES`), the carry out of a block of `n` samples.
/// The clamp lets the compiler drop the lane index check.
#[inline(always)]
pub(crate) fn last_lane<W: GenericVector>(v: W, n: usize) -> W::Element {
    v.extractv((n - 1).min(W::LANES - 1))
}

/// Lane `j` of the result is lane `j - 1` of `v`, and lane 0 is `fill`.
#[inline(always)]
pub(crate) fn shift_in<W: GenericVector>(fill: W::Element, v: W) -> W {
    let mut a: GenericArray<W::Element, W::Lanes> = GenericArray::default();
    let mut b: GenericArray<W::Element, W::Lanes> = GenericArray::default();
    v.copy_to_slice(&mut a);
    b[0] = fill;
    for j in 1..W::LANES {
        b[j] = a[j - 1];
    }
    W::from_slice(&b)
}
