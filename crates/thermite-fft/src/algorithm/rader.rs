//! Rader's algorithm: a prime `N` as a cyclic convolution of length `L = N - 1`.
//!
//! With `g` a primitive root mod `N`, every nonzero index is a power of `g`. Writing
//! `a_m = x_{g^m}` and `b_j = w^{g^{-j}}` (`w = e^{sigma 2 pi i / N}`), the nonzero bins are
//!
//! ```text
//! X_{g^{-q}} = x_0 + (a (*) b)_q        for q in 0..L,         X_0 = sum_n x_n
//! ```
//!
//! a length-`L` cyclic convolution with no padding. It is computed exactly as Bluestein's is
//! ([`crate::algorithm::bluestein`]): a forward Stockham chain whose last stage multiplies by
//! the precomputed spectrum of `b` (scaled by `1/L`) and conjugates, then a second forward
//! chain whose last stage conjugates back and scatters into the output. Only the gather is a
//! pass of its own.
//!
//! Planned when `N` is prime and `N - 1` has no prime factor above
//! [`crate::common::Radix::MAX_PRIME`]. Otherwise Bluestein, which pads to about `2N` and so
//! costs roughly twice as much.

use alloc::boxed::Box;
use alloc::vec::Vec;

use thermite_complex::Complex;
use thermite_complex::prelude::ComplexVector;

use crate::algorithm::stockham::{RealElement, StageSink, schedule_mixed_max};
use crate::common::Radix;
use crate::policy::PlanGen;
use crate::{Direction, FftReal, twiddles};

/// `b^e mod m`.
fn pow_mod(mut b: u64, mut e: u64, m: u64) -> u64 {
    let mut r = 1u64;
    b %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = ((u128::from(r) * u128::from(b)) % u128::from(m)) as u64;
        }
        b = ((u128::from(b) * u128::from(b)) % u128::from(m)) as u64;
        e >>= 1;
    }
    r
}

/// `a * b mod m` for `a, b <= m <= u32::MAX`, in `u64`: the product can pass a 32-bit `usize`.
#[inline(always)]
const fn mul_mod(a: usize, b: usize, m: usize) -> usize {
    (a as u64 * b as u64 % m as u64) as usize
}

/// Whether `n` is prime (trial division, plan time only).
#[must_use]
pub fn is_prime(n: usize) -> bool {
    if n < 2 {
        return false;
    }
    let mut d = 2;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 1;
    }
    true
}

/// The smallest primitive root of the prime `p`.
///
/// # Panics
///
/// Panics if `p` is not an odd prime.
#[must_use]
pub fn primitive_root(p: usize) -> usize {
    assert!(p > 2 && is_prime(p), "{p} is not an odd prime");

    // The distinct prime factors of p - 1.
    let mut factors = Vec::new();
    let mut rest = p - 1;
    let mut d = 2;
    while d * d <= rest {
        if rest.is_multiple_of(d) {
            factors.push(d);
            while rest.is_multiple_of(d) {
                rest /= d;
            }
        }
        d += 1;
    }
    if rest > 1 {
        factors.push(rest);
    }

    (2..p)
        .find(|&g| factors.iter().all(|&q| pow_mod(g as u64, ((p - 1) / q) as u64, p as u64) != 1))
        .expect("every prime has a primitive root")
}

/// Whether the planner should use Rader for `len`: an odd prime whose `len - 1` is smooth.
#[must_use]
pub fn applies(len: usize) -> bool {
    applies_max(len, Radix::MAX_PRIME)
}

/// [`applies`] with generic prime stages only up to `max_prime`.
#[must_use]
pub fn applies_max(len: usize, max_prime: usize) -> bool {
    len > 2 && is_prime(len) && crate::algorithm::stockham::is_smooth_max(len - 1, max_prime)
}

/// Plan-time data for one Rader transform.
#[derive(Debug)]
pub struct Rader<E: FftReal> {
    /// Transform length `N` (prime).
    pub len: usize,
    /// Convolution length `L = N - 1`.
    pub conv: usize,
    /// Forward Stockham schedule for length `L`.
    pub schedule: Box<[Radix]>,
    /// Forward Stockham twiddles for length `L`.
    pub twiddles: Box<[Complex<E>]>,
    /// `gather[m] = g^m mod N`: where `a_m` is read from.
    pub gather: Box<[u32]>,
    /// `scatter[q] = g^{-q} mod N`: where convolution output `q` lands.
    pub scatter: Box<[u32]>,
    /// The forward spectrum of `b`, times `1/L`. Length `L`.
    pub filter: Box<[Complex<E>]>,
}

impl<E: FftReal> Rader<E> {
    /// Plan a length-`len` transform in direction `dir`.
    ///
    /// # Panics
    ///
    /// Panics unless [`applies`].
    #[must_use]
    pub fn new(len: usize, dir: Direction) -> Self {
        Self::new_with(len, dir, &PlanGen::default())
    }

    /// [`Rader::new`] with the twiddles generated under `pg`'s policy.
    pub(crate) fn new_with(len: usize, dir: Direction, pg: &PlanGen<E>) -> Self {
        assert!(
            applies_max(len, pg.max_prime),
            "Rader needs an odd prime N with a smooth N - 1, got {len}"
        );
        assert!(u32::try_from(len).is_ok(), "Rader index tables are u32");

        let conv = len - 1;
        let g = primitive_root(len);
        let g_inv = pow_mod(g as u64, (len - 2) as u64, len as u64) as usize;

        let mut gather = Vec::with_capacity(conv);
        let mut scatter = Vec::with_capacity(conv);
        let (mut gm, mut gi) = (1usize, 1usize);
        for _ in 0..conv {
            gather.push(gm as u32);
            scatter.push(gi as u32);
            gm = mul_mod(gm, g, len);
            gi = mul_mod(gi, g_inv, len);
        }

        // b_j = w^{g^{-j}}: the twiddle at the scatter index.
        let b: Vec<Complex<E>> = scatter.iter().map(|&k| pg.twiddle(k as usize, len, dir)).collect();

        let inv_l = E::ONE / E::from_f64(conv as f64);
        let filter: Vec<Complex<E>> = crate::algorithm::bluestein::scalar_dft(&b, pg)
            .into_iter()
            .map(|z| Complex {
                re: z.re * inv_l,
                im: z.im * inv_l,
            })
            .collect();

        let schedule = schedule_mixed_max(conv, pg.max_prime).expect("Rader convolution lengths are smooth");
        let twiddles = twiddles::build_stockham_with::<E>(conv, &schedule, Direction::Forward, pg);

        Self {
            len,
            conv,
            schedule: schedule.into_boxed_slice(),
            twiddles,
            gather: gather.into_boxed_slice(),
            scatter: scatter.into_boxed_slice(),
            filter: filter.into_boxed_slice(),
        }
    }

    /// Blocks of scratch the batched executor needs: two length-`L` buffers.
    #[inline(always)]
    #[must_use]
    pub const fn scratch_len(&self) -> usize {
        2 * self.conv
    }
}

/// Step 1: `a_m = x_{g^m}` into the front of `scratch`, and `X_0 = sum x` (returned with
/// `x_0`). Returns `(a, b, x_0, X_0)`, where `a`/`b` are the two length-`L` halves of `scratch`.
///
/// # Panics
///
/// Panics if `data` is not `N` blocks or `scratch` is short.
#[inline(always)]
pub fn gather_in<'s, C: ComplexVector>(
    rp: &Rader<RealElement<C>>,
    data: &[C],
    scratch: &'s mut [C],
) -> (&'s mut [C], &'s mut [C], C, C)
where
    RealElement<C>: FftReal,
{
    let l = rp.conv;
    assert!(
        data.len() == rp.len && scratch.len() >= 2 * l && rp.gather.len() == l,
        "Rader buffers do not match the plan"
    );

    let (a, b) = scratch[..2 * l].split_at_mut(l);

    let x0 = data[0];
    let mut sum = x0;

    let mut m = 0;
    while m < l {
        // SAFETY: m < l = a.len() = gather.len(), and every gather index is below N.
        unsafe {
            let v = *data.get_unchecked(*rp.gather.get_unchecked(m) as usize);
            *a.get_unchecked_mut(m) = v;
            sum += v;
        }
        m += 1;
    }

    (a, b, x0, sum)
}

/// Step 3's sink: `out[scatter[q]] = (x_0 + conj(v)) * scale`.
pub(crate) struct RaderOut<C: ComplexVector> {
    pub(crate) out: *mut C,
    pub(crate) scatter: *const u32,
    pub(crate) x0: C,
    pub(crate) scale: C::Real,
}

impl<C: ComplexVector> StageSink<C> for RaderOut<C> {
    #[inline(always)]
    unsafe fn put(&mut self, idx: usize, value: C) {
        // SAFETY: `idx < L`, the scatter table's length, and its entries are below N.
        unsafe {
            let k = *self.scatter.add(idx) as usize;
            self.out.add(k).write((self.x0 + value.conj()) * self.scale);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitive_roots_generate_every_residue() {
        for p in [3usize, 5, 7, 11, 13, 37, 101, 1009, 10007] {
            let g = primitive_root(p);
            let mut seen = alloc::vec![false; p];
            let mut x = 1;
            for _ in 0..p - 1 {
                assert!(!seen[x], "p={p} g={g} repeats");
                seen[x] = true;
                x = x * g % p;
            }
        }
    }
}
