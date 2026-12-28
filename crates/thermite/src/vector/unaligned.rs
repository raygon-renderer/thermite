//! Unaligned vector loads and stores, directly and via iterators.

use core::iter::{DoubleEndedIterator, ExactSizeIterator, Iterator};

use generic_array::typenum::Unsigned;

use super::GenericVector;

/// A view over a slice of elements that allows unaligned vector loads.
///
/// This can be constructed via [`GenericVector::iter_unaligned`].
#[repr(transparent)]
pub struct Unaligned<'a, V: GenericVector>(pub(crate) &'a [V::Element]);

#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> Clone for Unaligned<'a, V> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, V: GenericVector> Copy for Unaligned<'a, V> {}

#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> Unaligned<'a, V> {
    /// Read a vector at the given index. Returns `None` if the index is out of bounds.
    #[inline(always)]
    pub fn read(&self, idx: usize) -> Option<V> {
        if crate::unlikely(idx >= self.len()) {
            return None;
        }

        // SAFETY: `idx` is below the number of whole vectors, so this neither overflows nor
        // leaves the slice.
        unsafe { Some(V::load_unaligned(self.0.as_ptr().add(idx * <V::Lanes as Unsigned>::USIZE))) }
    }

    /// Get the underlying slice.
    #[inline(always)]
    pub const fn as_slice(&self) -> &'a [V::Element] {
        self.0
    }

    /// Attempt to get an aligned slice of vectors.
    ///
    /// Returns `None` if the underlying slice is not properly aligned, or if `V`
    /// is padded (its size is not `LANES` elements, e.g. a 3-lane vector) or a composite
    /// (its layout in memory differs from that of its elements).
    ///
    /// This is provided for cases where `Unaligned` was constructed from
    /// a slice that is actually aligned, allowing for more efficient processing.
    #[inline(always)]
    pub fn try_aligned(&self) -> Option<&'a [V]> {
        if const { !super::has_slice_layout::<V>() } {
            return None;
        }

        if self.0.as_ptr().align_offset(core::mem::align_of::<V>()) == 0 {
            let len = self.0.len() / <V::Lanes as Unsigned>::USIZE;
            // SAFETY: Alignment was checked.
            Some(unsafe { core::slice::from_raw_parts(self.0.as_ptr() as *const V, len) })
        } else {
            None
        }
    }
}

/// A mutable view over a slice of elements that allows unaligned vector loads and stores.
///
/// This can be constructed via [`GenericVector::iter_mut_unaligned`].
#[repr(transparent)]
pub struct UnalignedMut<'a, V: GenericVector>(pub(crate) &'a mut [V::Element]);

#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> UnalignedMut<'a, V> {
    /// Write a vector at the given index. Returns `false` if the index is out of bounds.
    #[inline(always)]
    pub fn write(&mut self, idx: usize, value: V) -> bool {
        if crate::unlikely(idx >= self.len()) {
            return false;
        }

        // SAFETY: `idx` is below the number of whole vectors, so this neither overflows nor
        // leaves the slice.
        unsafe { value.store_unaligned(self.0.as_mut_ptr().add(idx * <V::Lanes as Unsigned>::USIZE)) };

        true
    }

    /// Get the underlying mutable slice.
    #[inline(always)]
    pub const fn as_mut_slice<'b>(&'a mut self) -> &'b mut [V::Element]
    where
        'a: 'b,
    {
        self.0
    }

    /// Attempt to get an aligned mutable slice of vectors.
    ///
    /// Returns `Err(self)` if the underlying slice is not properly aligned, or if
    /// `V` is padded (its size is not `LANES` elements, e.g. a 3-lane vector) or a
    /// composite (its layout in memory differs from that of its elements).
    ///
    /// This is provided for cases where `UnalignedMut` was constructed from
    /// a slice that is actually aligned, allowing for more efficient processing.
    #[inline(always)]
    pub fn try_aligned_mut(self) -> Result<&'a mut [V], Self> {
        if const { !super::has_slice_layout::<V>() } {
            return Err(self);
        }

        if self.0.as_ptr().align_offset(core::mem::align_of::<V>()) == 0 {
            let len = self.0.len() / <V::Lanes as Unsigned>::USIZE;
            // SAFETY: Alignment was checked.
            Ok(unsafe { core::slice::from_raw_parts_mut(self.0.as_mut_ptr() as *mut V, len) })
        } else {
            Err(self)
        }
    }
}

// No `Deref` to `Unaligned`: that is `Copy` with the full `'a`, so it would let
// a shared view of the data outlive a later `write` (aliasing UB). The shared
// accessors below borrow `self` instead.
#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> UnalignedMut<'a, V> {
    /// Number of whole vectors in the view.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.0.len() / <V::Lanes as Unsigned>::USIZE
    }

    /// Whether the view holds no whole vector.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Read a vector at the given index. Returns `None` if the index is out of bounds.
    #[inline(always)]
    pub fn read(&self, idx: usize) -> Option<V> {
        self.as_unaligned().read(idx)
    }

    /// A shared view, borrowed from this one.
    #[inline(always)]
    pub fn as_unaligned(&self) -> Unaligned<'_, V> {
        Unaligned(self.0)
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> IntoIterator for UnalignedMut<'a, V> {
    type Item = UnalignedVectorMut<'a, V>;
    type IntoIter = UnalignedIterMut<'a, V>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        UnalignedIterMut(self.0)
    }
}

/// One vector-sized, unaligned piece of a mutable slice, yielded by iterating an
/// [`UnalignedMut`]. Each piece owns its own `LANES` elements, so loading and
/// storing through it while iterating is sound.
#[repr(transparent)]
pub struct UnalignedVectorMut<'a, V: GenericVector>(&'a mut [V::Element]);

#[thermite_macros::no_panic_all(crate)]
impl<V: GenericVector> UnalignedVectorMut<'_, V> {
    /// Load the vector with an unaligned load.
    #[inline(always)]
    pub fn load(&self) -> V {
        // SAFETY: The piece is exactly `LANES` elements long.
        unsafe { V::load_unaligned(self.0.as_ptr()) }
    }

    /// Store a vector with an unaligned store.
    #[inline(always)]
    pub fn store(&mut self, value: V) {
        // SAFETY: The piece is exactly `LANES` elements long.
        unsafe { value.store_unaligned(self.0.as_mut_ptr()) }
    }
}

/// Iterator over the disjoint vector-sized pieces of an [`UnalignedMut`].
pub struct UnalignedIterMut<'a, V: GenericVector>(&'a mut [V::Element]);

#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> Iterator for UnalignedIterMut<'a, V> {
    type Item = UnalignedVectorMut<'a, V>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if crate::unlikely(self.0.is_empty()) {
            return None;
        }

        let rest = core::mem::take(&mut self.0);
        // SAFETY: Length was assured to be a multiple of vector lanes at construction.
        let (head, tail) = unsafe { rest.split_at_mut_unchecked(<V::Lanes as Unsigned>::USIZE) };
        self.0 = tail;

        Some(UnalignedVectorMut(head))
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> DoubleEndedIterator for UnalignedIterMut<'a, V> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<Self::Item> {
        if crate::unlikely(self.0.is_empty()) {
            return None;
        }

        let rest = core::mem::take(&mut self.0);
        let mid = rest.len() - <V::Lanes as Unsigned>::USIZE;
        // SAFETY: Length was assured to be a multiple of vector lanes at construction.
        let (head, tail) = unsafe { rest.split_at_mut_unchecked(mid) };
        self.0 = head;

        Some(UnalignedVectorMut(tail))
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> ExactSizeIterator for UnalignedIterMut<'a, V> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len() / <V::Lanes as Unsigned>::USIZE
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> Iterator for Unaligned<'a, V> {
    type Item = V;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if crate::unlikely(self.0.is_empty()) {
            return None;
        }

        // SAFETY: Length was assured to be a multiple of vector lanes at construction.
        unsafe {
            let v = V::load_unaligned(self.0.as_ptr());

            self.0 = self.0.get_unchecked(<V::Lanes as Unsigned>::USIZE..); // offset slice

            Some(v)
        }
    }

    #[inline]
    #[may_panic]
    fn fold<B, F>(self, mut init: B, mut f: F) -> B
    where
        Self: Sized,
        F: FnMut(B, Self::Item) -> B,
    {
        let mut i = 0;
        let chunk_size = <V::Lanes as Unsigned>::USIZE;

        while i + chunk_size <= self.0.len() {
            // SAFETY: Caller ensured sufficient length.
            let v = unsafe { V::load_unaligned(self.0.as_ptr().add(i)) };
            init = f(init, v);
            i += chunk_size;
        }

        init
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.len();
        (len, Some(len))
    }

    #[inline(always)]
    fn count(self) -> usize
    where
        Self: Sized,
    {
        self.len()
    }

    #[inline(always)]
    fn last(mut self) -> Option<Self::Item>
    where
        Self: Sized,
    {
        self.next_back()
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> DoubleEndedIterator for Unaligned<'a, V> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<Self::Item> {
        if crate::unlikely(self.0.is_empty()) {
            return None;
        }

        // SAFETY: Length was assured to be a multiple of vector lanes at construction.
        unsafe {
            let offset = self.0.len() - <V::Lanes as Unsigned>::USIZE;

            let v = V::load_unaligned(self.0.as_ptr().add(offset));

            self.0 = self.0.get_unchecked(..self.0.len() - <V::Lanes as Unsigned>::USIZE); // offset slice

            Some(v)
        }
    }

    #[may_panic]
    fn rfold<B, F>(self, mut init: B, mut f: F) -> B
    where
        Self: Sized,
        F: FnMut(B, Self::Item) -> B,
    {
        let mut i = self.0.len();
        let chunk_size = <V::Lanes as Unsigned>::USIZE;

        while i >= chunk_size {
            i -= chunk_size;
            // SAFETY: Caller ensured sufficient length.
            let v = unsafe { V::load_unaligned(self.0.as_ptr().add(i)) };
            init = f(init, v);
        }

        init
    }
}

#[thermite_macros::no_panic_all(crate)]
impl<'a, V: GenericVector> ExactSizeIterator for Unaligned<'a, V> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len() / <V::Lanes as Unsigned>::USIZE
    }
}
