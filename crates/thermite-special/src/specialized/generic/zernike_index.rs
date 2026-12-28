//! Slot formulas of the Zernike kernels: the ANSI Z80.28 / OSA order `(n (n + 2) + m) /
//! 2` for `|m| <= n`, proved below `N` whenever degree `n`'s last slot is, which is what
//! the kernels' unchecked writes trust. The file is integer-only so a Creusot harness
//! can include it; the contracts are `cfg_attr(thermite_creusot, ..)` and vanish from
//! every other build.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// Slot of `(n, m)` (`m <= n`), given that degree `n` fits (`n (n + 3) / 2 < N`, which
/// `n <= L` with `N == (L + 1)(L + 2) / 2` gives) and `N` is below half the address
/// space (true of any `[V; N]` that exists, `V` being at least 4 bytes): below `N`.
#[cfg_attr(thermite_creusot,
    requires(m@ <= n@ && n@ * (n@ + 3) / 2 < N@ && 2 * N@ <= usize::MAX@),
    ensures(result@ == (n@ * (n@ + 2) + m@) / 2 && result@ < N@),
)]
#[inline(always)]
pub(super) const fn slot_pos<const N: usize>(n: usize, m: usize) -> usize {
    // Hint: the slot is at most degree `n`'s last, `n (n + 3) / 2`.
    #[cfg(thermite_creusot)]
    proof_assert!((n@ * (n@ + 2) + m@) / 2 <= n@ * (n@ + 3) / 2);
    (n * (n + 2) + m) / 2
}

/// Slot of `(n, -m)` (`m <= n`), under [`slot_pos`]'s terms: below `N`.
#[cfg_attr(thermite_creusot,
    requires(m@ <= n@ && n@ * (n@ + 3) / 2 < N@ && 2 * N@ <= usize::MAX@),
    ensures(result@ == (n@ * (n@ + 2) - m@) / 2 && result@ < N@),
)]
#[inline(always)]
pub(super) const fn slot_neg<const N: usize>(n: usize, m: usize) -> usize {
    #[cfg(thermite_creusot)]
    proof_assert!((n@ * (n@ + 2) - m@) / 2 <= n@ * (n@ + 3) / 2);
    (n * (n + 2) - m) / 2
}
