//! Slot formulas of the spherical-harmonic kernels: the flat output order `l (l + 1) +
//! m` (`m` in `-l..=l`) and the triangular table order `tri(l) + m` (`0 <= m <= l`), for
//! degrees up to `L` with `N == (L + 1)^2` slots. Each is proved below `N` for every
//! valid `(l, m)`, which is what the kernels' unchecked table reads and writes trust. The
//! file is integer-only so a Creusot harness can include it; the contracts are
//! `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// Slot of `(l, m)` in the flat order (`m <= l <= L`): below `N`.
#[cfg_attr(thermite_creusot,
    requires(m@ <= l@ && l@ <= L@ && N@ == (L@ + 1) * (L@ + 1)),
    ensures(result@ == l@ * (l@ + 1) + m@ && result@ < N@),
)]
#[inline(always)]
pub(super) const fn flat_pos<const L: usize, const N: usize>(l: usize, m: usize) -> usize {
    // Hint: degree `l`'s slots end by degree `L`'s, the last of `N`.
    #[cfg(thermite_creusot)]
    proof_assert!(l@ * (l@ + 1) + l@ <= L@ * (L@ + 1) + L@);
    l * (l + 1) + m
}

/// Slot of `(l, -m)` in the flat order (`m <= l <= L`): below `N`.
#[cfg_attr(thermite_creusot,
    requires(m@ <= l@ && l@ <= L@ && N@ == (L@ + 1) * (L@ + 1)),
    ensures(result@ == l@ * (l@ + 1) - m@ && result@ < N@),
)]
#[inline(always)]
pub(super) const fn flat_neg<const L: usize, const N: usize>(l: usize, m: usize) -> usize {
    #[cfg(thermite_creusot)]
    proof_assert!(l@ * (l@ + 1) + l@ <= L@ * (L@ + 1) + L@);
    l * (l + 1) - m
}

/// Slot of `(l, m)` in the triangular order (`m <= l <= L`): below `N`.
#[cfg_attr(thermite_creusot,
    requires(m@ <= l@ && l@ <= L@ && N@ == (L@ + 1) * (L@ + 1)),
    ensures(result@ == l@ * (l@ + 1) / 2 + m@ && result@ < N@),
)]
#[inline(always)]
pub(super) const fn tri_slot<const L: usize, const N: usize>(l: usize, m: usize) -> usize {
    // Hints: half a product is at most the product, and degree `l`'s slots end by `L`'s.
    #[cfg(thermite_creusot)]
    proof_assert!(l@ * (l@ + 1) / 2 <= l@ * (l@ + 1));
    #[cfg(thermite_creusot)]
    proof_assert!(l@ * (l@ + 1) + l@ <= L@ * (L@ + 1) + L@);
    l * (l + 1) / 2 + m
}
