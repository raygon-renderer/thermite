//! Factorial table index validation for `polygamma_impl`: verifies `n >= 1`
//! before subtracting 1 so both `FACTORIALS[n - 1]` and `FACTORIALS[n]` stay in
//! bounds without underflow.
//!
//! This file is integer-only so a Creusot harness can include it; the contracts sit
//! behind `cfg_attr(thermite_creusot, ..)` and vanish from every other build.

#[cfg(thermite_creusot)]
use creusot_std::prelude::*;

/// Validates polygamma order `n >= 1` against `fact_len` (`FACTORIALS.len()`) before
/// subtracting 1, returning `(sign_neg, n - 1, n)`.
#[cfg_attr(thermite_creusot,
    ensures(match result {
        Some((_, nm1, ni)) => n@ >= 1 && nm1@ == n@ - 1 && ni@ == n@ && nm1@ < fact_len@ && ni@ < fact_len@,
        None => n@ == 0 || n@ >= fact_len@,
    }),
)]
#[inline(always)]
#[cfg_attr(not(thermite_creusot), thermite::no_panic)]
pub(crate) const fn polygamma_order(n: u32, fact_len: usize) -> Option<(bool, usize, usize)> {
    if n == 0 || (n as usize) >= fact_len {
        return None;
    }
    let nm1 = (n - 1) as usize;
    let ni = n as usize;
    Some((nm1 % 2 == 1, nm1, ni))
}
