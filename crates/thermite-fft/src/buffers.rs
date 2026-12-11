//! The owned buffer types, and the two ways a buffer is _viewed_.
//!
//! There are two distinct layouts in this crate and confusing them is the fastest
//! way to produce plausible garbage, so they get names and types:
//!
//! * **AoS** - `[Complex<E>]`, the caller's layout: `re, im, re, im, ...`. This is
//!   what [`AlignedComplex`] stores and derefs to.
//! * **Block** - `[Complex<V>]`, the kernel's layout: `LANES` reals then `LANES`
//!   imaginaries, per value. This is what [`LaneMajor`] holds (no `Deref` to
//!   `[Complex<E>]`: its bytes are not AoS), and what kernel scratch holds.
//!
//! **These are not the same bytes.** Reinterpreting AoS memory as blocks does not
//! convert it, it _relabels_ it. The conversion is `Complex<V>::load` /
//! `store_interleaved`, which route through the tuned interleave engine (a NEON
//! `LD2`, a shuffle network on x86), fused into the first and last stage rather than
//! run as a separate pass. For [`LaneMajor`] it is the scalar `pack` / `unpack`.
//!
//! Scratch is an [`AlignedComplex`] whose bytes only kernels read and write, which is why
//! [`AlignedComplex::as_blocks_mut`] is safe to hand out.

use core::alloc::Layout;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;
use core::slice;

use thermite::prelude::*;
use thermite_complex::Complex;

use crate::FftReal;

/// Alignment of an [`AlignedComplex`] allocation, in bytes.
///
/// 64 covers every register width the crate can dispatch to (16 B SSE/NEON/WASM, 32 B
/// AVX2, 64 B AVX-512) and lines the buffer up on a cache line, so a block view never has
/// a misaligned head.
pub const ALIGN: usize = 64;

/// An owned, aligned, zero-initialized buffer of `n` complex values, stored AoS.
///
/// Aligned to [`ALIGN`] so that it can be viewed as `[Complex<V>]` blocks for any
/// backend the dispatcher might select, without a misaligned prologue.
pub struct AlignedComplex<E: FftReal> {
    /// Base of the allocation, or dangling when `n == 0`.
    ptr: NonNull<Complex<E>>,
    /// Number of complex values.
    n: usize,
}

// The buffer owns its allocation and hands out nothing but slices tied to `&self`.
unsafe impl<E: FftReal + Send> Send for AlignedComplex<E> {}
unsafe impl<E: FftReal + Sync> Sync for AlignedComplex<E> {}

impl<E: FftReal> AlignedComplex<E> {
    /// Allocate a zeroed buffer of `n` complex values.
    ///
    /// # Panics
    ///
    /// Panics if the allocation size overflows, or if the allocator fails.
    #[must_use]
    pub fn zeroed(n: usize) -> Self {
        if n == 0 {
            return Self {
                ptr: NonNull::dangling(),
                n: 0,
            };
        }

        let layout = Self::layout(n);

        // SAFETY: `layout` has non-zero size (n != 0), and all-zero bits is a valid
        // `Complex<E>` (E is a float, and zero bits are +0.0).
        let ptr = unsafe { alloc::alloc::alloc_zeroed(layout) }.cast::<Complex<E>>();

        let Some(ptr) = NonNull::new(ptr) else {
            alloc::alloc::handle_alloc_error(layout);
        };

        Self { ptr, n }
    }

    /// Number of complex values.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Whether the buffer holds no complex values.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// View the buffer as `[C]` blocks, for a complex vector type `C`.
    ///
    /// This is a **relabel, not a conversion** (see the module docs): the caller is
    /// asserting that these bytes are block-layout, which is true exactly when the
    /// buffer is kernel scratch. Do not call it on caller-supplied AoS data.
    ///
    /// # Panics
    ///
    /// Panics if `C` is not `LANES` complex values of `E` or the length is not a whole number
    /// of blocks. Alignment holds by construction ([`ALIGN`] covers every block type, checked
    /// at compile time).
    #[inline(always)]
    #[must_use]
    pub fn as_blocks_mut<C: GenericVector>(&mut self) -> &mut [C] {
        let blocks = block_count::<C, E>(self.n);

        // SAFETY: `n` complex values are exactly `blocks` blocks of `C` (checked above), the
        // allocation is `ALIGN`-aligned, and `&mut self` gives exclusivity.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<C>(), blocks) }
    }

    /// Shared view of the buffer as `[C]` blocks. See [`Self::as_blocks_mut`].
    ///
    /// # Panics
    ///
    /// As [`Self::as_blocks_mut`].
    #[inline(always)]
    #[must_use]
    pub fn as_blocks<C: GenericVector>(&self) -> &[C] {
        let blocks = block_count::<C, E>(self.n);

        // SAFETY: as `as_blocks_mut`, read-only.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr().cast::<C>(), blocks) }
    }

    /// View the buffer as a flat `[E]`.
    ///
    /// `Complex<E>` is `#[repr(C)]` over two `E`, so this is exactly `2 * len()`
    /// scalars. Which scalar means what depends on the buffer's layout (see the
    /// module docs). This is the primitive the batch pack/unpack helpers use.
    #[must_use]
    pub fn as_scalars(&self) -> &[E] {
        // SAFETY: Complex<E> is #[repr(C)] { re: E, im: E }, so `n` of them is
        // exactly `2 * n` contiguous, initialized `E`s with compatible alignment.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr().cast::<E>(), 2 * self.n) }
    }

    /// View the buffer as a flat `[E]`. See [`Self::as_scalars`].
    #[must_use]
    pub fn as_scalars_mut(&mut self) -> &mut [E] {
        // SAFETY: as `as_scalars`, plus `&mut self` for exclusivity.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<E>(), 2 * self.n) }
    }

    fn layout(n: usize) -> Layout {
        let bytes = n.checked_mul(size_of::<Complex<E>>()).expect("buffer size overflows");

        Layout::from_size_align(bytes, ALIGN).expect("invalid buffer layout")
    }
}

/// Blocks of `C` in `n` complex values of `E` held in an [`ALIGN`]-aligned allocation.
///
/// # Panics
///
/// Panics unless `C` is `LANES` complex values of `E` and `n` a whole number of blocks.
#[inline(always)]
fn block_count<C: GenericVector, E>(n: usize) -> usize {
    const { assert!(align_of::<C>() <= ALIGN, "a block type is more aligned than ALIGN") };
    let lanes = C::LANES;

    assert_eq!(size_of::<C>(), lanes * size_of::<Complex<E>>(), "block type does not match the element");
    assert!(
        n.is_multiple_of(lanes),
        "buffer of {n} complex values is not a whole number of {lanes}-lane blocks"
    );
    n / lanes
}

/// Complex values of an `E` slot that starts the next [`ALIGN`] boundary at or after `n` values.
#[inline(always)]
pub(crate) const fn align_up<E>(n: usize) -> usize {
    let per = ALIGN / size_of::<Complex<E>>();
    if per <= 1 { n } else { n.div_ceil(per) * per }
}

/// Complex values one scratch buffer needs to hold two working buffers of `a` and `b` values,
/// the second on an [`ALIGN`] boundary (see [`split_pair`]).
#[inline(always)]
pub(crate) const fn pair_len<E>(a: usize, b: usize) -> usize {
    if b == 0 { a } else { align_up::<E>(a) + b }
}

/// The two working buffers of [`pair_len`]`(a, b)` in `buf`: `a` values, then `b` values on the
/// next [`ALIGN`] boundary. Both stay aligned when `buf` is.
///
/// # Panics
///
/// Panics if `buf` holds fewer than `pair_len(a, b)` values.
#[inline(always)]
pub(crate) fn split_pair<E>(buf: &mut [Complex<E>], a: usize, b: usize) -> (&mut [Complex<E>], &mut [Complex<E>]) {
    let (lo, hi) = buf.split_at_mut(if b == 0 { a } else { align_up::<E>(a) });
    (&mut lo[..a], &mut hi[..b])
}

/// An owned buffer of lane-major batched data: groups of `lanes` transforms of `bins` bins,
/// stored as blocks (bin `k` of a group is `lanes` reals then `lanes` imaginaries), aligned
/// for every backend.
///
/// The data layout of [`Plan::execute_batched`](crate::Plan::execute_batched) and
/// [`RealPlan::execute_batched`](crate::RealPlan::execute_batched). Build one with
/// [`Plan::make_buffer`](crate::Plan::make_buffer) or the real plan's `make_*_buffer`. It does
/// not deref to `[Complex<E>]`: its bytes are not AoS. Fill and read it with [`Self::pack`] /
/// [`Self::unpack`] (complex signals) or [`Self::pack_real`] / [`Self::unpack_real`] (a real
/// signal buffer: sample `s` of a transform sits in bin `s / 2`, real part for even `s`), or
/// view it as blocks with [`Self::as_blocks`] for the vector API.
///
/// Transform `t` lives in group `t / lanes`, lane `t % lanes`.
#[derive(Clone, PartialEq)]
pub struct LaneMajor<E: FftReal> {
    data: AlignedComplex<E>,
    bins: usize,
    lanes: usize,
}

impl<E: FftReal> LaneMajor<E> {
    /// A zeroed buffer of `groups` groups of `lanes` transforms of `bins` bins each.
    ///
    /// # Panics
    ///
    /// Panics if `lanes` is zero or the size overflows.
    #[must_use]
    pub fn zeroed(bins: usize, lanes: usize, groups: usize) -> Self {
        assert!(lanes > 0, "a lane-major buffer needs at least one lane");
        let n = bins.checked_mul(lanes).and_then(|g| g.checked_mul(groups)).expect("buffer size overflows");

        Self {
            data: AlignedComplex::zeroed(n),
            bins,
            lanes,
        }
    }

    /// Complex values held: `bins * lanes * groups`.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the buffer holds no values.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Bins per transform.
    #[inline(always)]
    #[must_use]
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Transforms per group: the lane count the buffer was laid out for.
    #[inline(always)]
    #[must_use]
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Groups of [`Self::lanes`] transforms.
    #[inline(always)]
    #[must_use]
    pub fn groups(&self) -> usize {
        if self.bins == 0 { 0 } else { self.len() / (self.bins * self.lanes) }
    }

    /// Transforms held: `lanes * groups`.
    #[inline(always)]
    #[must_use]
    pub fn transforms(&self) -> usize {
        self.lanes * self.groups()
    }

    /// The scalar offset of transform `t`'s bin 0, real part.
    fn base(&self, t: usize) -> usize {
        assert!(t < self.transforms(), "transform {t} is out of range for {}", self.transforms());
        let (group, lane) = (t / self.lanes, t % self.lanes);

        group * self.bins * 2 * self.lanes + lane
    }

    /// Write every transform: `signals[t]` (each [`Self::bins`] values) into transform `t`.
    ///
    /// # Panics
    ///
    /// Panics unless there are exactly [`Self::transforms`] signals of [`Self::bins`] values.
    pub fn pack(&mut self, signals: &[&[Complex<E>]]) {
        assert_eq!(
            signals.len(),
            self.transforms(),
            "expected one signal per transform ({} groups of {} lanes)",
            self.groups(),
            self.lanes
        );
        for (t, s) in signals.iter().enumerate() {
            self.pack_signal(t, s);
        }
    }

    /// Write `signal` ([`Self::bins`] values) into transform `t`.
    ///
    /// # Panics
    ///
    /// Panics if `t` is out of range or `signal` is not [`Self::bins`] long.
    pub fn pack_signal(&mut self, t: usize, signal: &[Complex<E>]) {
        assert_eq!(signal.len(), self.bins, "every signal must be {} complex values", self.bins);
        let (base, lanes) = (self.base(t), self.lanes);
        let s = self.data.as_scalars_mut();

        for (bin, z) in signal.iter().enumerate() {
            // Bin `bin` of the group is [re_0 .. re_{L-1}, im_0 .. im_{L-1}].
            s[base + bin * 2 * lanes] = z.re;
            s[base + bin * 2 * lanes + lanes] = z.im;
        }
    }

    /// Read transform `t` into `out` ([`Self::bins`] values).
    ///
    /// # Panics
    ///
    /// Panics if `t` is out of range or `out` is not [`Self::bins`] long.
    pub fn unpack(&self, t: usize, out: &mut [Complex<E>]) {
        assert_eq!(out.len(), self.bins, "output must be {} complex values", self.bins);
        let (base, lanes) = (self.base(t), self.lanes);
        let s = self.data.as_scalars();

        for (bin, z) in out.iter_mut().enumerate() {
            z.re = s[base + bin * 2 * lanes];
            z.im = s[base + bin * 2 * lanes + lanes];
        }
    }

    /// Write the real signal `x` (`2 * bins` samples) into transform `t` of a real signal
    /// buffer: samples `2k` and `2k + 1` are bin `k`'s real and imaginary parts.
    ///
    /// # Panics
    ///
    /// Panics if `t` is out of range or `x` is not `2 * bins` long.
    pub fn pack_real(&mut self, t: usize, x: &[E]) {
        assert_eq!(x.len(), 2 * self.bins, "a real signal must be {} samples", 2 * self.bins);
        let (base, lanes) = (self.base(t), self.lanes);
        let s = self.data.as_scalars_mut();

        for (i, &v) in x.iter().enumerate() {
            s[base + i * lanes] = v;
        }
    }

    /// Read transform `t` of a real signal buffer into `out` (`2 * bins` samples), the inverse
    /// of [`Self::pack_real`].
    ///
    /// # Panics
    ///
    /// Panics if `t` is out of range or `out` is not `2 * bins` long.
    pub fn unpack_real(&self, t: usize, out: &mut [E]) {
        assert_eq!(out.len(), 2 * self.bins, "output must be {} samples", 2 * self.bins);
        let (base, lanes) = (self.base(t), self.lanes);
        let s = self.data.as_scalars();

        for (i, v) in out.iter_mut().enumerate() {
            *v = s[base + i * lanes];
        }
    }

    /// View the buffer as `[C]` blocks for the vector API: `bins * groups` blocks, group after
    /// group.
    ///
    /// # Panics
    ///
    /// Panics unless `C` is [`Self::lanes`] complex values of `E`.
    #[inline(always)]
    #[must_use]
    pub fn as_blocks<C: GenericVector>(&self) -> &[C] {
        assert_eq!(C::LANES, self.lanes, "block type is not {} lanes wide", self.lanes);
        self.data.as_blocks::<C>()
    }

    /// Mutable view of the buffer as `[C]` blocks. See [`Self::as_blocks`].
    ///
    /// # Panics
    ///
    /// As [`Self::as_blocks`].
    #[inline(always)]
    #[must_use]
    pub fn as_blocks_mut<C: GenericVector>(&mut self) -> &mut [C] {
        assert_eq!(C::LANES, self.lanes, "block type is not {} lanes wide", self.lanes);
        self.data.as_blocks_mut::<C>()
    }

    /// The storage, for the executors (block layout, `ALIGN`-aligned).
    #[inline(always)]
    pub(crate) fn raw(&self) -> &[Complex<E>] {
        &self.data
    }

    /// The storage, mutably. See [`Self::raw`].
    #[inline(always)]
    pub(crate) fn raw_mut(&mut self) -> &mut [Complex<E>] {
        &mut self.data
    }
}

impl<E: FftReal> core::fmt::Debug for LaneMajor<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LaneMajor")
            .field("bins", &self.bins)
            .field("lanes", &self.lanes)
            .field("groups", &self.groups())
            .finish_non_exhaustive()
    }
}

/// Whether `buf` starts on an [`ALIGN`] boundary, so any backend's block view of it is
/// aligned. An [`AlignedComplex`] always does, and a plain slice may.
#[inline(always)]
#[must_use]
pub fn is_aligned<E>(buf: &[Complex<E>]) -> bool {
    buf.as_ptr().cast::<u8>().align_offset(ALIGN) == 0
}

/// An AoS slice as its `2 * len` scalars.
#[must_use]
pub fn scalars<E>(buf: &[Complex<E>]) -> &[E] {
    // SAFETY: Complex<E> is #[repr(C)] { re: E, im: E }.
    unsafe { slice::from_raw_parts(buf.as_ptr().cast::<E>(), 2 * buf.len()) }
}

/// An AoS slice as its `2 * len` scalars, mutably.
#[must_use]
pub fn scalars_mut<E>(buf: &mut [Complex<E>]) -> &mut [E] {
    // SAFETY: as `scalars`, with exclusivity from the borrow.
    unsafe { slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<E>(), 2 * buf.len()) }
}

/// View a caller's scratch slice as `[C]` blocks: a relabel, as
/// [`AlignedComplex::as_blocks_mut`]. Only for kernel-owned bytes.
///
/// # Panics
///
/// Panics if `C` is not `LANES` complex values wide, the length is not a whole number of
/// blocks, or the slice is not aligned for `C`.
#[inline(always)]
#[must_use]
pub(crate) fn slice_blocks_mut<C: GenericVector, E>(buf: &mut [Complex<E>]) -> &mut [C] {
    let lanes = C::LANES;

    assert_eq!(size_of::<C>(), lanes * size_of::<Complex<E>>(), "block type does not match the element");
    assert!(
        buf.len().is_multiple_of(lanes),
        "buffer of {} complex values is not a whole number of {lanes}-lane blocks",
        buf.len()
    );
    assert!(
        buf.as_ptr().cast::<u8>().align_offset(align_of::<C>()) == 0,
        "buffer is not aligned for the selected backend ({} bytes); allocate it with AlignedComplex",
        align_of::<C>()
    );

    // SAFETY: same size per block (asserted), whole blocks, aligned, exclusive borrow.
    unsafe { slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<C>(), buf.len() / lanes) }
}

/// [`slice_blocks_mut`] for a slice aligned by construction (a prefix of an [`AlignedComplex`]
/// or a [`LaneMajor`]): the alignment is only debug-checked.
///
/// # Panics
///
/// Panics if `C` is not `LANES` complex values wide or the length is not whole blocks.
#[inline(always)]
#[must_use]
pub(crate) fn aligned_blocks_mut<C: GenericVector, E>(buf: &mut [Complex<E>]) -> &mut [C] {
    const { assert!(align_of::<C>() <= ALIGN, "a block type is more aligned than ALIGN") };
    let lanes = C::LANES;

    assert_eq!(size_of::<C>(), lanes * size_of::<Complex<E>>(), "block type does not match the element");
    assert!(buf.len().is_multiple_of(lanes), "buffer is not a whole number of {lanes}-lane blocks");
    debug_assert!(is_aligned(buf), "buffer is not ALIGN-aligned");

    // SAFETY: same size per block (asserted), whole blocks, aligned by the caller's
    // construction, exclusive borrow.
    unsafe { slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<C>(), buf.len() / lanes) }
}

impl<E: FftReal> PartialEq for AlignedComplex<E> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<E: FftReal> Deref for AlignedComplex<E> {
    type Target = [Complex<E>];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        // SAFETY: `n` initialized values live at `ptr` (zeroed at construction).
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.n) }
    }
}

impl<E: FftReal> DerefMut for AlignedComplex<E> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: as `deref`, plus `&mut self` for exclusivity.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.n) }
    }
}

impl<E: FftReal> Drop for AlignedComplex<E> {
    fn drop(&mut self) {
        if self.n == 0 {
            return;
        }

        // SAFETY: `ptr` came from `alloc_zeroed` with exactly this layout, and
        // `n != 0` means it is a real allocation rather than the dangling sentinel.
        unsafe { alloc::alloc::dealloc(self.ptr.as_ptr().cast(), Self::layout(self.n)) }
    }
}

impl<E: FftReal> Clone for AlignedComplex<E> {
    fn clone(&self) -> Self {
        let mut new = Self::zeroed(self.n);
        new.copy_from_slice(self);
        new
    }
}

impl<E: FftReal> core::fmt::Debug for AlignedComplex<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.iter().map(|z| (z.re, z.im))).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeroed_is_aligned_and_zero() {
        for n in [1usize, 3, 8, 1024] {
            let buf = AlignedComplex::<f32>::zeroed(n);

            assert_eq!(buf.len(), n);
            assert_eq!(buf.as_ptr() as usize % ALIGN, 0);
            assert!(buf.iter().all(|z| z.re == 0.0 && z.im == 0.0));
        }
    }

    #[test]
    fn zero_length_does_not_allocate() {
        let buf = AlignedComplex::<f64>::zeroed(0);

        assert!(buf.is_empty());
        assert!(buf.deref().is_empty());
    }

    #[test]
    fn derefs_as_aos_and_blocks() {
        let mut buf = AlignedComplex::<f32>::zeroed(8);

        buf[3] = Complex::new(1.0, 2.0);

        // AoS view: element 3 is (1, 2).
        assert_eq!((buf[3].re, buf[3].im), (1.0, 2.0));

        // Block view at LANES = 1 is the same thing, one value per block.
        let blocks = buf.as_blocks_mut::<Complex<Vector<f32>>>();

        assert_eq!(blocks.len(), 8);
        assert_eq!(blocks[3].re.extract::<0>(), 1.0);
        assert_eq!(blocks[3].im.extract::<0>(), 2.0);
    }

    #[test]
    #[should_panic(expected = "whole number")]
    fn block_view_rejects_a_ragged_length() {
        use thermite::backend::x86_v2::X86V2;
        use thermite::simd::Simd;

        // 6 complex values is not a whole number of 4-lane blocks.
        let mut buf = AlignedComplex::<f32>::zeroed(6);

        let _ = buf.as_blocks_mut::<Complex<Vector<<X86V2 as Simd>::f32x4>>>();
    }
}
