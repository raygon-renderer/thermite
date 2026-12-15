//! Fixed-size, allocation-free complex transforms: the length is a const generic, the
//! twiddles live inline in the plan value, and nothing here allocates except the `new_boxed`
//! constructors.
//!
//! ```
//! use thermite_complex::Complex;
//! use thermite_fft::{Direction, FixedFft};
//!
//! let fft = FixedFft::<f32, 256>::new(Direction::Forward);
//! let mut x = [Complex::new(0.0f32, 0.0); 256];
//! x[0] = Complex::new(1.0, 0.0);
//! fft.process(&mut x);
//! assert!(x.iter().all(|z| (z.re - 1.0).abs() < 1e-6 && z.im.abs() < 1e-6));
//! ```
//!
//! # Paths
//!
//! `process` crosses one runtime dispatch. Inside, the length and the backend's lane count
//! are both compile-time constants, so the path is chosen by an `if const` chain and each
//! `N` instantiates only its own kernels. The order mirrors the heap single path
//! ([`crate::Planner::plan_single`]), reusing its kernels:
//!
//! 1. A straight-line `small` body, one complex per register.
//! 2. An interleaved in-register or two-phase codelet (`interleaved` at 8 lanes,
//!    `interleaved_c2` at 4).
//! 3. The planar prologue plus the batched Stockham interior, at the native width or the
//!    narrow one (4 `f32` / 2 `f64` lanes), fused into registers when `N = LANES^2`.
//! 4. Otherwise the Stockham chain on one lane (scalar code).
//!
//! Lengths whose largest prime factor exceeds [`crate::Radix::MAX_PRIME`] are a compile-time
//! error. The heap path's two-pass, Rader and Bluestein kinds are not reproduced here, so a
//! few smooth lengths those cover run on path 4 instead.
//!
//! # Tables
//!
//! The twiddle layout depends on the lane count of the backend that runs the transform. By
//! default [`FixedFft::new`] builds it at run time for this machine's native width, from
//! [`FftReal::twiddle`] exactly as the heap plans do. With the `const-twiddles` feature the
//! tables are associated constants evaluated at compile time, one per lane count a backend
//! of this build can have. `new` is then a `const fn` and the free `fft`/`ifft` need no plan.
//! The compile-time sine/cosine ([`const_sincos_pi`]) is a port of Thermite's own `f64`
//! kernel and reproduces [`FftReal::twiddle`] bit for bit.
//!
//! [`FixedRfft`] adds the real r2c/c2r pair over the `N/2` complex transform.
//!
//! Storage is `2 N + TAIL` scalars of `E` (see [`TAIL`]). The planar and Stockham layouts
//! need about `2 N`, and the mid-size codelets' pre-duplicated tables up to `2 N + 1280`.

use alloc::boxed::Box;
use core::marker::PhantomData;
#[cfg(not(feature = "const-twiddles"))]
use core::mem::MaybeUninit;

use thermite::prelude::*;
use thermite::simd::{NativeSimd, Simd};
use thermite::swizzle::Swizzle;
use thermite_complex::Complex;

use crate::algorithm::codelets::ODD_ROOTS;
use crate::algorithm::single::{
    AosComplex, AosSink, fused_square2, fused_square4, fused_square8, fused_square16, prologue2, prologue4, prologue8,
    prologue16, splat_pi8,
};
use crate::algorithm::stockham::{NoTrace, PRIME_STAGES, RADIX8_THRESHOLD, RealElement, stockham, stockham_body};
use crate::common::Radix;
use crate::{Direction, FftReal};

// ---------------------------------------------------------------------------------------
// Compile-time planning
// ---------------------------------------------------------------------------------------

/// Table scalars past `2 N`. The largest overshoot is the `C = 2` 512-point codelet
/// (`2304` scalars against `2 N = 1024`). Every other layout needs at most ~650.
pub const TAIL: usize = 1280;

/// Which kernel family runs a length at a lane count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub enum Kind {
    /// [`crate::small`], one complex per register.
    Small,
    /// [`crate::interleaved`] codelets, 8 lanes.
    Codelet8,
    /// [`crate::interleaved_c2`] codelets, 4 lanes.
    Codelet4,
    /// The planar prologue and Stockham interior at `lanes` lanes.
    Planar { lanes: usize },
    /// The Stockham chain on one lane.
    Lane0,
}

/// A radix schedule held inline.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct Schedule {
    radix: [Radix; 64],
    len: usize,
}

impl Schedule {
    const EMPTY: Self = Self {
        radix: [Radix::Radix2; 64],
        len: 0,
    };

    const fn push(&mut self, r: Radix) {
        self.radix[self.len] = r;
        self.len += 1;
    }

    /// The stages, in order.
    #[must_use]
    pub fn as_slice(&self) -> &[Radix] {
        &self.radix[..self.len]
    }

    /// Whether any stage reads the odd-radix roots.
    const fn has_odd(&self) -> bool {
        let mut i = 0;
        while i < self.len {
            if self.radix[i].is_odd() {
                return true;
            }
            i += 1;
        }
        false
    }
}

/// `(2^a, rest)`: the odd stages of `len` (3s, 5s, 7s, then primes up to `MAX_PRIME`)
/// pushed onto `odd`, and the cofactor they leave (`1` when smooth). Mirrors
/// [`crate::algorithm::stockham::odd_factors`].
const fn odd_factors(len: usize, odd: &mut Schedule) -> (usize, usize) {
    let pow2 = 1usize << len.trailing_zeros();
    let mut rest = len / pow2;

    let small = [(3, Radix::Radix3), (5, Radix::Radix5), (7, Radix::Radix7)];
    let mut i = 0;
    while i < 3 {
        let (p, radix) = small[i];
        while rest.is_multiple_of(p) {
            odd.push(radix);
            rest /= p;
        }
        i += 1;
    }

    let mut p = 11;
    while PRIME_STAGES && rest > 1 && p <= Radix::MAX_PRIME {
        while rest.is_multiple_of(p) {
            odd.push(Radix::Prime(p as u8));
            rest /= p;
        }
        p += 2;
    }

    (pow2, rest)
}

/// Whether `len` plans as one mixed-radix Stockham chain.
#[must_use]
pub const fn is_smooth(len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let mut odd = Schedule::EMPTY;
    odd_factors(len, &mut odd).1 == 1
}

/// The radix schedule for a smooth `len`, identical to
/// [`crate::algorithm::stockham::schedule_mixed`], and empty for any other `len` (never
/// planned, but this is also evaluated in pruned `if const` arms, so it must not panic).
#[must_use]
#[doc(hidden)]
pub const fn schedule(len: usize) -> Schedule {
    let mut s = Schedule::EMPTY;
    if len == 0 {
        return s;
    }

    let mut odd = Schedule::EMPTY;
    let (pow2, rest) = odd_factors(len, &mut odd);
    if rest != 1 {
        return s;
    }

    if pow2 > 1 {
        let k = pow2.trailing_zeros() as usize;
        if pow2 >= RADIX8_THRESHOLD {
            match k % 3 {
                1 => s.push(Radix::Radix2),
                2 => s.push(Radix::Radix4),
                _ => {}
            }
            let mut i = 0;
            while i < k / 3 {
                s.push(Radix::Radix8);
                i += 1;
            }
        } else if k == 1 {
            s.push(Radix::Radix2);
        } else {
            let fours = if k.is_multiple_of(2) { k / 2 } else { (k - 3) / 2 };
            let mut i = 0;
            while i < fours {
                s.push(Radix::Radix4);
                i += 1;
            }
            if !k.is_multiple_of(2) {
                s.push(Radix::Radix8);
            }
        }
    }

    if odd.len == 0 {
        return s;
    }

    // Below the threshold a trailing radix-8 stays last, after the odd stages.
    let tail = pow2 < RADIX8_THRESHOLD && s.len > 0 && matches!(s.radix[s.len - 1], Radix::Radix8);
    if tail {
        s.len -= 1;
    }
    let mut i = 0;
    while i < odd.len {
        s.push(odd.radix[i]);
        i += 1;
    }
    if tail {
        s.push(Radix::Radix8);
    }

    s
}

/// Complex entries [`crate::twiddles::build_stockham`] produces for `len`.
const fn stockham_len(len: usize) -> usize {
    if len <= 1 || !is_smooth(len) {
        return 0;
    }
    let s = schedule(len);
    let mut n = len;
    let mut total = 0;
    let mut i = 0;
    while i < s.len {
        let columns = n / s.radix[i].get();
        total += s.radix[i].stage_table_len(columns);
        n = columns;
        i += 1;
    }
    if s.has_odd() { total + ODD_ROOTS } else { total }
}

/// [`crate::interleaved::codelet_covers`], less 512: its table outgrows the inline storage, so
/// that size runs the planar path here.
const fn covers8(n: usize) -> bool {
    matches!(n, 8 | 16 | 32 | 64 | 128 | 256)
}

/// [`crate::interleaved_c2::covers`].
const fn covers4(n: usize) -> bool {
    matches!(n, 8 | 16 | 32 | 64 | 128 | 256 | 512)
}

/// [`crate::algorithm::single::codelet_supported`].
const fn codelet(n: usize, lanes: usize) -> bool {
    match lanes {
        8 => covers8(n),
        4 => covers4(n),
        _ => false,
    }
}

/// [`crate::algorithm::single::planar_supported`].
const fn planar(n: usize, lanes: usize) -> bool {
    matches!(lanes, 2 | 4 | 8 | 16) && n.is_multiple_of(lanes) && n / lanes >= lanes && is_smooth(n / lanes)
}

/// [`crate::algorithm::single::small_supported`].
const fn small(n: usize, lanes: usize) -> bool {
    lanes >= 2 && !matches!(n, 8 | 16) && crate::small::covers(n) && !codelet(n, lanes) && !planar(n, lanes)
}

/// The path for `n` on a backend whose native width is `lanes`, with `narrow` the narrow
/// planar width. Same order as the heap single planner, minus its two-pass kinds.
#[must_use]
#[doc(hidden)]
pub const fn kind(n: usize, lanes: usize, narrow: usize) -> Kind {
    if small(n, lanes) {
        Kind::Small
    } else if narrow < lanes && !codelet(n, lanes) && !planar(n, lanes) && planar(n, narrow) {
        Kind::Planar { lanes: narrow }
    } else if codelet(n, lanes) {
        if lanes == 8 { Kind::Codelet8 } else { Kind::Codelet4 }
    } else if planar(n, lanes) {
        Kind::Planar { lanes }
    } else {
        Kind::Lane0
    }
}

/// Whether a path needs [`FixedScratch`].
#[must_use]
#[doc(hidden)]
pub const fn needs_scratch(k: Kind, n: usize) -> bool {
    match k {
        Kind::Small => false,
        Kind::Codelet8 => n >= 128,
        Kind::Codelet4 => n >= 64,
        Kind::Planar { lanes } => n != lanes * lanes,
        Kind::Lane0 => n > 1,
    }
}

/// Prologue table entries (per re/im array) at `p` lanes: `groups * (p - 1) * p`.
const fn prologue_len(n: usize, p: usize) -> usize {
    (n / p).div_ceil(p) * (p - 1) * p
}

/// Scalars a codelet table holds per re/im array.
const fn codelet_len(k: Kind, n: usize) -> usize {
    match k {
        Kind::Codelet8 if covers8(n) => crate::interleaved::codelet_slots(n) * crate::interleaved::CODELET_LANES,
        Kind::Codelet4 if covers4(n) => crate::interleaved_c2::slots(n) * crate::interleaved_c2::C2_LANES,
        _ => 0,
    }
}

/// Scalars the whole table holds for `n` on path `k`.
#[must_use]
#[doc(hidden)]
pub const fn table_len(k: Kind, n: usize) -> usize {
    match k {
        Kind::Small => 2 * crate::small::table(n).len(),
        Kind::Codelet8 | Kind::Codelet4 => 2 * codelet_len(k, n),
        Kind::Planar { lanes } => {
            let pro = 2 * prologue_len(n, lanes) + 2;
            if n == lanes * lanes { pro } else { pro + 2 * stockham_len(n / lanes) }
        }
        Kind::Lane0 => 2 * stockham_len(n),
    }
}

/// Whether [`FixedFft`] covers `n`: any `n >= 1` with no prime factor above
/// [`crate::Radix::MAX_PRIME`].
#[must_use]
pub const fn supported(n: usize) -> bool {
    is_smooth(n)
}

/// The compile-time size check behind every entry point.
const fn check_len(n: usize) {
    assert!(
        supported(n),
        "FixedFft supports lengths >= 1 whose prime factors are all <= 31"
    );
}

/// The table fits its storage on every lane count this build can dispatch to.
const fn check_storage(n: usize, narrow: usize) {
    let lanes = [1, 2, 4, 8, 16];
    let mut i = 0;
    while i < 5 {
        assert!(
            table_len(kind(n, lanes[i], narrow), n) <= 2 * n + TAIL,
            "fixed twiddle table overflows its storage"
        );
        i += 1;
    }
}

// ---------------------------------------------------------------------------------------
// Storage
// ---------------------------------------------------------------------------------------

/// Inline twiddle storage: `2 N + TAIL` contiguous scalars.
#[repr(C)]
#[derive(Clone, Copy)]
#[doc(hidden)]
pub struct Tables<E, const N: usize> {
    main: [[E; N]; 2],
    tail: [E; TAIL],
}

impl<E: Copy, const N: usize> Tables<E, N> {
    /// Total scalars.
    pub const LEN: usize = 2 * N + TAIL;

    /// Every scalar, in index order, to write (the table builders take this, so one builder
    /// serves every length).
    #[inline(always)]
    const fn flat_mut(&mut self) -> &mut [E] {
        // SAFETY: as in `flat`.
        unsafe { core::slice::from_raw_parts_mut(core::ptr::from_mut(self).cast::<E>(), Self::LEN) }
    }

    /// Every scalar, in index order.
    #[inline(always)]
    #[must_use]
    pub fn flat(&self) -> &[E] {
        // SAFETY: `#[repr(C)]` over arrays of one `E` places `main` and `tail` back to back
        // with no padding, so the struct is `LEN` contiguous `E`.
        unsafe { core::slice::from_raw_parts(core::ptr::from_ref(self).cast::<E>(), Self::LEN) }
    }
}

/// Caller-provided working memory: two aligned `N`-value buffers. Large lengths should keep
/// one off the stack ([`Self::new_boxed`], or a `static`) and use
/// [`FixedFft::process_with_scratch`]: [`FixedFft::process`] puts one on the stack.
#[repr(C, align(64))]
pub struct FixedScratch<E, const N: usize> {
    a: [Complex<E>; N],
    b: [Complex<E>; N],
}

impl<E: FixedElement, const N: usize> FixedScratch<E, N> {
    /// Zeroed scratch.
    #[must_use]
    pub const fn new() -> Self {
        let z = Complex {
            re: <E as thermite::element::Element>::ZERO,
            im: <E as thermite::element::Element>::ZERO,
        };
        Self { a: [z; N], b: [z; N] }
    }

    /// Zeroed scratch on the heap, never passing through the stack.
    #[must_use]
    pub fn new_boxed() -> Box<Self> {
        // SAFETY: all-zero bytes are valid floats.
        unsafe { Box::new_zeroed().assume_init() }
    }
}

impl<E: FixedElement, const N: usize> Default for FixedScratch<E, N> {
    fn default() -> Self {
        Self::new()
    }
}

/// A complex slice of the flat table, from scalar `at`.
#[inline(always)]
fn complex_at<E>(tw: &[E], at: usize, len: usize) -> &[Complex<E>] {
    assert!(at.is_multiple_of(2) && at + 2 * len <= tw.len());
    // SAFETY: `Complex<E>` is `#[repr(C)] { re: E, im: E }`, the range is in bounds and the
    // pointer is `E`-aligned.
    unsafe { core::slice::from_raw_parts(tw.as_ptr().add(at).cast::<Complex<E>>(), len) }
}

// ---------------------------------------------------------------------------------------
// Table builders, one layout source for the run-time and compile-time tables
// ---------------------------------------------------------------------------------------

/// Stamps a table builder for one element type: `$($k)*` is `const` or nothing, `$tw` the
/// twiddle source `(index, modulus, dir) -> (re, im)`. Each layout mirrors its heap
/// builder (named per arm), and `tests/fixed.rs` checks them bit for bit. The length is a
/// run-time argument and the table a flat slice ([`Tables::flat_mut`]), so one copy of the
/// builder serves every length.
macro_rules! builder {
    ($name:ident, $E:ty, [$($k:tt)*], $tw:path) => {
        #[allow(clippy::too_many_lines)]
        $($k)* fn $name(t: &mut [$E], n: usize, lanes: usize, narrow: usize, dir: Direction) {
            let zero: $E = 0.0;
            match kind(n, lanes, narrow) {
                // `small::build_table` at two lanes.
                Kind::Small => {
                    let fwd = matches!(dir, Direction::Forward);
                    let table = crate::small::table(n);
                    let mut j = 0;
                    while j < table.len() {
                        let (a, b) = match table[j] {
                            crate::small::K::Cos(p, q) => {
                                let c = $tw(p, q, Direction::Forward).0;
                                (c, c)
                            }
                            crate::small::K::Sin(p, q) => {
                                let w = $tw(p, q, dir).1;
                                (zero - w, w)
                            }
                            crate::small::K::Rot => if fwd { (zero, -zero) } else { (-zero, zero) },
                            crate::small::K::NegRot => if fwd { (-zero, zero) } else { (zero, -zero) },
                        };
                        t[2 * j] = a;
                        t[2 * j + 1] = b;
                        j += 1;
                    }
                }
                // `interleaved::build_codelet_twiddles_flat`.
                k @ Kind::Codelet8 => {
                    const W: usize = crate::interleaved::CODELET_LANES;
                    let im = codelet_len(k, n);
                    match n {
                        8 => $name::slot8(t, im, 0, n, 0, 1, dir),
                        16 => {
                            let mut k1 = 1;
                            while k1 < 4 {
                                $name::slot8(t, im, k1, n, 0, k1, dir);
                                k1 += 1;
                            }
                        }
                        32 => {
                            let mut k1 = 1;
                            while k1 < 4 {
                                $name::slot8(t, im, 2 * k1 - 2, n, 0, k1, dir);
                                $name::slot8(t, im, 2 * k1 - 1, n, 4, k1, dir);
                                k1 += 1;
                            }
                        }
                        64 => {
                            let mut k1 = 1;
                            while k1 < 8 {
                                $name::slot8(t, im, k1 - 1, n, 0, k1, dir);
                                $name::slot8(t, im, k1 - 1 + 7, n, 4, k1, dir);
                                k1 += 1;
                            }
                        }
                        _ => {
                            let m = n / 8;
                            let mut cs = 0;
                            while cs < m / 4 {
                                let mut row = 1;
                                while row < 8 {
                                    $name::slot8(t, im, 7 * cs + row - 1, n, 4 * cs, row, dir);
                                    row += 1;
                                }
                                cs += 1;
                            }
                            let base = 7 * (m / 4);
                            let mut e = 0;
                            while e < m {
                                let w = $tw(e, m, dir);
                                let mut l = 0;
                                while l < W {
                                    t[(base + e) * W + l] = w.0;
                                    t[im + (base + e) * W + l] = w.1;
                                    l += 1;
                                }
                                e += 1;
                            }
                        }
                    }
                }
                // `interleaved_c2::build_twiddles_flat`.
                k @ Kind::Codelet4 => {
                    const W: usize = crate::interleaved_c2::C2_LANES;
                    let im = codelet_len(k, n);
                    let (r1, r2) = crate::interleaved_c2::factors(n);
                    let mut cs = 0;
                    while cs < r2 / 2 {
                        let mut k1 = 1;
                        while k1 < r1 {
                            let slot = cs * (r1 - 1) + (k1 - 1);
                            let mut l = 0;
                            while l < W {
                                let w = $tw(k1 * (2 * cs + l / 2), n, dir);
                                t[slot * W + l] = w.0;
                                t[im + slot * W + l] = w.1;
                                l += 1;
                            }
                            k1 += 1;
                        }
                        cs += 1;
                    }
                    let mut base = crate::interleaved_c2::column_slots(n);
                    let ms = [r2, r1];
                    let mut i = 0;
                    while i < 2 {
                        let m = ms[i];
                        if m >= 16 {
                            let mut e = 0;
                            while e < m {
                                let w = $tw(e, m, dir);
                                let mut l = 0;
                                while l < W {
                                    t[(base + e) * W + l] = w.0;
                                    t[im + (base + e) * W + l] = w.1;
                                    l += 1;
                                }
                                e += 1;
                            }
                            base += m;
                        }
                        i += 1;
                    }
                }
                // `single::plan_impl`'s planar prologue table, `pi8`, then the interior's
                // `twiddles::build_stockham`.
                Kind::Planar { lanes: p } => {
                    let m = n / p;
                    let g = prologue_len(n, p);
                    let groups = m.div_ceil(p);
                    let mut at = 0;
                    let mut gi = 0;
                    while gi < groups {
                        let p0 = if gi * p + p > m { m - p } else { gi * p };
                        let mut j = 1;
                        while j < p {
                            let mut l = 0;
                            while l < p {
                                let w = $tw((p0 + l) * j, n, dir);
                                t[at] = w.0;
                                t[g + at] = w.1;
                                at += 1;
                                l += 1;
                            }
                            j += 1;
                        }
                        gi += 1;
                    }
                    let w16 = $tw(1, 16, Direction::Inverse);
                    t[2 * g] = w16.0;
                    t[2 * g + 1] = w16.1;
                    if n != p * p {
                        $name::stockham(t, 2 * g + 2, m, dir);
                    }
                }
                Kind::Lane0 => $name::stockham(t, 0, n, dir),
            }
        }

        mod $name {
            use super::*;

            /// One codelet slot (8 lanes): lane `l` holds `W_n^{row * (col0 + l / 2)}`.
            #[inline(always)]
            pub(super) $($k)* fn slot8(
                t: &mut [$E],
                im: usize,
                slot: usize,
                n: usize,
                col0: usize,
                row: usize,
                dir: Direction,
            ) {
                const W: usize = crate::interleaved::CODELET_LANES;
                let mut l = 0;
                while l < W {
                    let w = $tw(row * (col0 + l / 2), n, dir);
                    t[slot * W + l] = w.0;
                    t[im + slot * W + l] = w.1;
                    l += 1;
                }
            }

            /// `twiddles::build_stockham` for `len`, as complex pairs from scalar `at`.
            pub(super) $($k)* fn stockham(t: &mut [$E], mut at: usize, len: usize, dir: Direction) {
                if len <= 1 {
                    return;
                }
                let s = schedule(len);
                let mut n = len;
                let mut i = 0;
                while i < s.len {
                    let r = s.radix[i];
                    let columns = n / r.get();
                    let mut p = 0;
                    while p < columns {
                        let mut k = 1;
                        while k < r.get() {
                            let w = $tw(p * k, n, dir);
                            t[at] = w.0;
                            t[at + 1] = w.1;
                            at += 2;
                            k += 1;
                        }
                        p += 1;
                    }
                    let mut k = 1;
                    while k <= r.stage_roots() {
                        let w = $tw(k, r.get(), Direction::Inverse);
                        t[at] = w.0;
                        t[at + 1] = w.1;
                        at += 2;
                        k += 1;
                    }
                    n = columns;
                    i += 1;
                }
                if s.has_odd() {
                    let roots = [(3, 1), (5, 1), (5, 2), (7, 1), (7, 2), (7, 3)];
                    let mut j = 0;
                    while j < roots.len() {
                        let w = $tw(roots[j].1, roots[j].0, Direction::Inverse);
                        t[at] = w.0;
                        t[at + 1] = w.1;
                        at += 2;
                        j += 1;
                    }
                }
            }
        }
    };
}

#[cfg(not(feature = "const-twiddles"))]
fn rt_twiddle_f32(k: usize, n: usize, dir: Direction) -> (f32, f32) {
    let w = <f32 as FftReal>::twiddle(k, n, dir);
    (w.re, w.im)
}

#[cfg(not(feature = "const-twiddles"))]
fn rt_twiddle_f64(k: usize, n: usize, dir: Direction) -> (f64, f64) {
    let w = <f64 as FftReal>::twiddle(k, n, dir);
    (w.re, w.im)
}

#[cfg(not(feature = "const-twiddles"))]
builder!(build_rt_f32, f32, [], rt_twiddle_f32);
#[cfg(not(feature = "const-twiddles"))]
builder!(build_rt_f64, f64, [], rt_twiddle_f64);

#[cfg(feature = "const-twiddles")]
builder!(build_ct_f32, f32, [const], const_twiddle_f32);
#[cfg(feature = "const-twiddles")]
builder!(build_ct_f64, f64, [const], const_twiddle_f64);

// ---------------------------------------------------------------------------------------
// Compile-time twiddles
// ---------------------------------------------------------------------------------------

/// `x` rounded toward zero, for `|x| < 2^52`.
const fn ctrunc(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    if e < 0 {
        f64::from_bits(bits & (1 << 63))
    } else if e >= 52 {
        x
    } else {
        f64::from_bits(bits & !((1u64 << (52 - e)) - 1))
    }
}

/// `x >= 0` rounded to nearest, ties to even.
const fn cround_even(x: f64) -> f64 {
    let f = ctrunc(x);
    let d = x - f;
    if d > 0.5 || (d == 0.5 && (f as u64) & 1 == 1) { f + 1.0 } else { f }
}

/// `(sin(pi t), cos(pi t))`: a `const` port of Thermite's `f64` `sincos_pi` at the `Precision`
/// policy (`math/specialized/pd.rs`, `sincos_d_internal` with `PI = true`), with
/// unfused multiply-adds as the scalar backend evaluates them. A twiddle's `t = 2k/n` is
/// exact in `[-2, 2]`, so the reduction needs no extended-precision split.
#[must_use]
#[allow(clippy::excessive_precision)] // coefficients spelled as in the source kernel
pub const fn const_sincos_pi(xx: f64) -> (f64, f64) {
    const SIGN: u64 = 1 << 63;
    let mut xa = f64::from_bits(xx.to_bits() & !SIGN);

    xa -= ctrunc(xa * 0.5) * 2.0;
    let y = cround_even(xa + xa);
    let q = y as u64;

    let x = (xa - y * 0.5) * core::f64::consts::PI;
    let x2 = x * x;
    let x4 = x2 * x2;

    let mut s = 1.58962301576546568060E-10;
    s = s * x2 + -2.50507477628578072866E-8;
    s = s * x2 + 2.75573136213857245213E-6;
    s = s * x2 + -1.98412698295895385996E-4;
    s = s * x2 + 8.33333333332211858878E-3;
    s = s * x2 + -1.66666666666666307295E-1;

    let mut c = -1.13585365213876817300E-11;
    c = c * x2 + 2.08757008419747316778E-9;
    c = c * x2 + -2.75573141792967388112E-7;
    c = c * x2 + 2.48015872888517045348E-5;
    c = c * x2 + -1.38888888888730564116E-3;
    c = c * x2 + 4.16666666666665929218E-2;

    let x0 = x + 0.0;
    s = s * (x2 * x) + x0;
    c = c * x4 + (1.0 - x2 * 0.5);
    c -= x * 0.0;

    let (sin1, cos1) = if q & 1 != 0 { (c, s) } else { (s, c) };

    // Quadrant and input signs as plain bit flips (Best does not normalize `-0`).
    let sin = f64::from_bits(sin1.to_bits() ^ (((q << 62) ^ xx.to_bits()) & SIGN));
    let cos = f64::from_bits(cos1.to_bits() ^ (((q + 1) & 2) << 62));

    (sin, cos)
}

/// [`FftReal::twiddle`] for `f64`, evaluated at compile time.
#[must_use]
pub const fn const_twiddle_f64(index: usize, modulus: usize, dir: Direction) -> (f64, f64) {
    let t = dir.sign() * ((2 * (index % modulus)) as f64) / (modulus as f64);
    let (s, c) = const_sincos_pi(t);
    (c, s)
}

/// [`FftReal::twiddle`] for `f32`: the `f64` value rounded once.
#[must_use]
pub const fn const_twiddle_f32(index: usize, modulus: usize, dir: Direction) -> (f32, f32) {
    let (c, s) = const_twiddle_f64(index, modulus, dir);
    (c as f32, s as f32)
}

/// Compile-time tables for one native block type `C`, length and direction.
#[cfg(feature = "const-twiddles")]
struct ConstTables<C, const N: usize, const FWD: bool>(PhantomData<C>);

#[cfg(feature = "const-twiddles")]
impl<C: GenericVector, const N: usize, const FWD: bool> ConstTables<C, N, FWD> {
    const DIR: Direction = if FWD { Direction::Forward } else { Direction::Inverse };

    #[allow(long_running_const_eval)]
    const F32: Tables<f32, N> = {
        let mut t = Tables { main: [[0.0; N]; 2], tail: [0.0; TAIL] };
        build_ct_f32(t.flat_mut(), N, C::LANES, 4, Self::DIR);
        t
    };

    #[allow(long_running_const_eval)]
    const F64: Tables<f64, N> = {
        let mut t = Tables { main: [[0.0; N]; 2], tail: [0.0; TAIL] };
        build_ct_f64(t.flat_mut(), N, C::LANES, 2, Self::DIR);
        t
    };
}

// ---------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------

/// The planar path at block type `C`. `tw` is the flat table, `s` the scratch (unused when
/// `N = LANES^2`).
#[inline(always)]
fn exec_planar<C: AosComplex, const N: usize>(
    x: &mut [Complex<RealElement<C>>; N],
    tw: &[RealElement<C>],
    s: Option<&mut FixedScratch<RealElement<C>, N>>,
    dir: Direction,
) where
    RealElement<C>: FftReal,
{
    let g = const { prologue_len(N, C::LANES) };
    let (re, im) = (&tw[..g], &tw[g..2 * g]);
    let pi8 = splat_pi8::<C>(&[tw[2 * g], tw[2 * g + 1]]);

    if const { N == C::LANES * C::LANES } {
        let p = x.as_mut_ptr();
        // SAFETY (each arm): in place over the `N = LANES^2` values of `x`.
        unsafe {
            thermite::const_match! { C::LANES;
                2 => fused_square2::<C>(p, p, re, im, pi8, dir),
                4 => fused_square4::<C>(p, p, re, im, pi8, dir),
                8 => fused_square8::<C>(p, p, re, im, pi8, dir),
                16 => fused_square16::<C>(p, p, re, im, pi8, dir),
                _ => unreachable!(),
            }
        }
        return;
    }

    let m = N / C::LANES;
    let s = s.expect("the planar path needs scratch");
    let work = &mut crate::buffers::slice_blocks_mut::<C, RealElement<C>>(&mut s.a)[..m];
    let scratch = &mut crate::buffers::slice_blocks_mut::<C, RealElement<C>>(&mut s.b)[..m];

    thermite::const_match! { C::LANES;
        2 => prologue2::<C>(x, work, re, im, pi8, dir),
        4 => prologue4::<C>(x, work, re, im, pi8, dir),
        8 => prologue8::<C>(x, work, re, im, pi8, dir),
        16 => prologue16::<C>(x, work, re, im, pi8, dir),
        _ => unreachable!(),
    }

    let sched = const { schedule(N / C::LANES) };
    let inner = complex_at(tw, 2 * g + 2, const { stockham_len(N / C::LANES) });
    let last = stockham_body::<C, true>(work, scratch, sched.as_slice(), inner, dir, &mut NoTrace);

    // SAFETY: the prologue has read all of `x`, and the sink writes only `x`, which the interior
    // never reads.
    unsafe { last.into_sink(&mut AosSink::<C>::from_raw(x.as_mut_ptr())) }
}

/// The interleaved codelet path on native register `V` (8 or 4 lanes).
#[inline(always)]
fn exec_codelet<V, const N: usize>(
    x: &mut [Complex<V::Element>; N],
    tw: &[V::Element],
    s: Option<&mut FixedScratch<V::Element, N>>,
    dir: Direction,
) where
    V: FloatVector + BitwiseVector + Swizzle<<V as GenericVector>::Lanes>,
    V::Element: FftReal,
{
    let scalars = crate::buffers::scalars_mut(x);

    // Literal sizes only: rustc evaluates the consts of every item a function mentions, even in
    // a pruned `if const` arm, and the codelets' slot counts panic for sizes they lack.
    macro_rules! ladder {
        ($fam:ident, $k:expr, [$($a:literal),*], [$($b:literal),*]) => {{
            let len = const { codelet_len($k, N) };
            let (r, i) = (&tw[..len], &tw[len..2 * len]);
            $(if const { N == $a } {
                return crate::$fam::run_codelet_n::<V, $a>(scalars, r, i, dir);
            })*
            $(if const { N == $b } {
                let s = s.expect("the two-phase codelet needs scratch");
                return crate::$fam::run_mixed_n::<V, $b>(scalars, crate::buffers::scalars_mut(&mut s.a), r, i, dir);
            })*
            unreachable!()
        }};
    }

    thermite::const_match! { V::LANES;
        8 => ladder!(interleaved, Kind::Codelet8, [8, 16, 32, 64], [128, 256]),
        4 => ladder!(interleaved_c2, Kind::Codelet4, [8, 16, 32], [64, 128, 256, 512]),
        _ => unreachable!(),
    }
}

/// Stamps the dispatched entry for one element type.
macro_rules! impl_fixed {
    ($E:ty, $width:ident, $narrow:ident, $nl:literal, $pair:ident, $run:ident, $build:ident, $ct:ident) => {
        /// One transform of `x` in place on backend `S`, by the path `kind(N, LANES)`.
        #[thermite::dispatch(S, outline)]
        fn $run<S: Simd, const N: usize>(
            tw: &[$E],
            lanes: usize,
            dir: Direction,
            x: &mut [Complex<$E>; N],
            s: Option<&mut FixedScratch<$E, N>>,
        ) {
            type V<S> = Vector<<S as NativeSimd>::$width>;
            type C<S> = Complex<V<S>>;
            type Nw<S> = Complex<Vector<<S as Simd>::$narrow>>;
            type P<S> = Vector<<S as Simd>::$pair>;

            const { check_len(N) };
            const { check_storage(N, $nl) };

            #[cfg(feature = "const-twiddles")]
            let tw: &[$E] = {
                let _ = (tw, lanes);
                if matches!(dir, Direction::Forward) {
                    (&ConstTables::<V<S>, N, true>::$ct).flat()
                } else {
                    (&ConstTables::<V<S>, N, false>::$ct).flat()
                }
            };

            #[cfg(not(feature = "const-twiddles"))]
            assert_eq!(
                lanes,
                <V<S> as GenericVector>::LANES,
                "this FixedFft was built for another backend's lane count"
            );

            if const { matches!(kind(N, <V<S> as GenericVector>::LANES, $nl), Kind::Small) } {
                crate::small::run::<P<S>, N>(crate::buffers::scalars_mut(x), tw);
            } else if const { matches!(kind(N, <V<S> as GenericVector>::LANES, $nl), Kind::Codelet8 | Kind::Codelet4) } {
                exec_codelet::<V<S>, N>(x, tw, s, dir);
            } else if const {
                matches!(kind(N, <V<S> as GenericVector>::LANES, $nl), Kind::Planar { lanes } if lanes == <V<S> as GenericVector>::LANES)
            } {
                exec_planar::<C<S>, N>(x, tw, s, dir);
            } else if const { matches!(kind(N, <V<S> as GenericVector>::LANES, $nl), Kind::Planar { .. }) } {
                exec_planar::<Nw<S>, N>(x, tw, s, dir);
            } else {
                // One lane: `Complex<Vector<E>>` has `Complex<E>`'s layout.
                type C1 = Complex<Vector<$E>>;
                if const { N <= 1 } {
                    return;
                }
                let s = s.expect("the one-lane path needs scratch");
                // SAFETY: same size and alignment (checked), exclusive borrows of `N` values.
                let (data, scr) = unsafe {
                    const {
                        assert!(
                            core::mem::size_of::<C1>() == core::mem::size_of::<Complex<$E>>()
                                && core::mem::align_of::<C1>() == core::mem::align_of::<Complex<$E>>()
                        )
                    };
                    (
                        core::slice::from_raw_parts_mut(x.as_mut_ptr().cast::<C1>(), N),
                        core::slice::from_raw_parts_mut(s.a.as_mut_ptr().cast::<C1>(), N),
                    )
                };
                let sched = const { schedule(N) };
                stockham::<C1>(data, scr, sched.as_slice(), complex_at(tw, 0, const { stockham_len(N) }), dir);
            }
        }

        impl sealed::Sealed for $E {}

        impl FixedElement for $E {
            const NARROW: usize = $nl;

            fn native_lanes() -> usize {
                thermite::dispatch_dyn!(for<S> || -> usize { <Vector<S::$width> as GenericVector>::LANES })
            }

            #[inline(always)]
            fn lanes_of<S: Simd>() -> usize {
                <Vector<<S as NativeSimd>::$width> as GenericVector>::LANES
            }

            #[cfg(not(feature = "const-twiddles"))]
            fn build<const N: usize>(t: &mut Tables<Self, N>, lanes: usize, dir: Direction) {
                $build(t.flat_mut(), N, lanes, $nl, dir);
            }

            fn run<const N: usize>(
                tw: &[Self],
                lanes: usize,
                dir: Direction,
                x: &mut [Complex<Self>; N],
                s: Option<&mut FixedScratch<Self, N>>,
            ) {
                thermite::dispatch_dyn!(for<S> $run::<S, N>(tw, lanes, dir, x, s));
            }

            #[inline(always)]
            fn run_on<S: Simd, const N: usize>(
                tw: &[Self],
                lanes: usize,
                dir: Direction,
                x: &mut [Complex<Self>; N],
                s: Option<&mut FixedScratch<Self, N>>,
            ) {
                $run::<S, N>(tw, lanes, dir, x, s);
            }
        }
    };
}

#[cfg(not(feature = "const-twiddles"))]
impl_fixed!(f32, f32xN, f32x4, 4, f32x4, run_fixed_f32, build_rt_f32, F32);
#[cfg(not(feature = "const-twiddles"))]
impl_fixed!(f64, f64xN, f64x2, 2, f64x2, run_fixed_f64, build_rt_f64, F64);
#[cfg(feature = "const-twiddles")]
impl_fixed!(f32, f32xN, f32x4, 4, f32x4, run_fixed_f32, build_ct_f32, F32);
#[cfg(feature = "const-twiddles")]
impl_fixed!(f64, f64xN, f64x2, 2, f64x2, run_fixed_f64, build_ct_f64, F64);

mod sealed {
    pub trait Sealed {}
}

/// The element types [`FixedFft`] runs at: `f32` and `f64`.
pub trait FixedElement: FftReal + sealed::Sealed {
    #[doc(hidden)]
    const NARROW: usize;
    #[doc(hidden)]
    fn native_lanes() -> usize;
    #[doc(hidden)]
    fn lanes_of<S: Simd>() -> usize;
    #[cfg(not(feature = "const-twiddles"))]
    #[doc(hidden)]
    fn build<const N: usize>(t: &mut Tables<Self, N>, lanes: usize, dir: Direction);
    #[doc(hidden)]
    fn run<const N: usize>(tw: &[Self], lanes: usize, dir: Direction, x: &mut [Complex<Self>; N], s: Option<&mut FixedScratch<Self, N>>);
    #[doc(hidden)]
    fn run_on<S: Simd, const N: usize>(
        tw: &[Self],
        lanes: usize,
        dir: Direction,
        x: &mut [Complex<Self>; N],
        s: Option<&mut FixedScratch<Self, N>>,
    );
}

// ---------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------

/// A complex FFT of compile-time length `N`, in place on a `[Complex<E>; N]`, with no
/// allocation. Unnormalized in both directions, as the heap plans.
///
/// Built for one lane count: [`Self::new`] uses this machine's native width (what
/// [`Self::process`] dispatches to), and [`Self::new_for`] a fixed backend's, for
/// [`Self::process_with`]. With `const-twiddles` the tables are compile-time constants
/// and any backend works.
///
/// Without `const-twiddles` the plan holds `2 N + TAIL` scalars inline. For large `N`
/// build it in place with [`Self::new_in`], or on the heap with [`Self::new_boxed`].
#[derive(Clone)]
pub struct FixedFft<E: FixedElement, const N: usize> {
    #[cfg(not(feature = "const-twiddles"))]
    tables: Tables<E, N>,
    #[cfg(not(feature = "const-twiddles"))]
    lanes: usize,
    dir: Direction,
    _e: PhantomData<E>,
}

#[cfg(not(feature = "const-twiddles"))]
impl<E: FixedElement, const N: usize> FixedFft<E, N> {
    /// A plan for this machine's native backend.
    #[must_use]
    pub fn new(dir: Direction) -> Self {
        Self::with_lanes(E::native_lanes(), dir)
    }

    /// A plan for backend `S` (for [`Self::process_with`]).
    #[must_use]
    pub fn new_for<S: Simd>(dir: Direction) -> Self {
        Self::with_lanes(E::lanes_of::<S>(), dir)
    }

    fn with_lanes(lanes: usize, dir: Direction) -> Self {
        let mut slot = MaybeUninit::<Self>::uninit();
        Self::init_lanes(&mut slot, lanes, dir);
        // SAFETY: `init_lanes` wrote every field.
        unsafe { slot.assume_init() }
    }

    /// [`Self::new`] built in place, so a large plan never passes through the stack.
    pub fn new_in(slot: &mut MaybeUninit<Self>, dir: Direction) -> &mut Self {
        Self::init_lanes(slot, E::native_lanes(), dir)
    }

    /// [`Self::new`] on the heap, never passing through the stack.
    #[must_use]
    pub fn new_boxed(dir: Direction) -> Box<Self> {
        let mut plan = Box::<Self>::new_uninit();
        Self::new_in(&mut plan, dir);
        // SAFETY: `new_in` wrote every field.
        unsafe { plan.assume_init() }
    }

    fn init_lanes(slot: &mut MaybeUninit<Self>, lanes: usize, dir: Direction) -> &mut Self {
        // SAFETY: all-zero bytes are a valid `Self` (floats, a `usize`, and `Forward`, the
        // first variant of a fieldless enum).
        let this = unsafe {
            core::ptr::write_bytes(slot.as_mut_ptr(), 0, 1);
            slot.assume_init_mut()
        };
        this.fill(lanes, dir);
        this
    }

    /// Makes an all-zero plan a plan for `lanes` lanes in direction `dir`.
    fn fill(&mut self, lanes: usize, dir: Direction) {
        const { check_len(N) };

        self.lanes = lanes;
        self.dir = dir;
        E::build::<N>(&mut self.tables, lanes, dir);
    }

    /// A plan for an arbitrary lane count, for the layout tests.
    #[doc(hidden)]
    #[must_use]
    pub fn __with_lanes(lanes: usize, dir: Direction) -> Self {
        Self::with_lanes(lanes, dir)
    }

    /// The flat table, for the layout tests.
    #[doc(hidden)]
    #[must_use]
    pub fn __table(&self) -> &[E] {
        self.tables.flat()
    }

    #[inline(always)]
    fn tw(&self) -> &[E] {
        self.tables.flat()
    }

    #[inline(always)]
    fn lanes(&self) -> usize {
        self.lanes
    }
}

#[cfg(feature = "const-twiddles")]
impl<E: FixedElement, const N: usize> FixedFft<E, N> {
    /// A plan. The tables are compile-time constants, so this holds only the direction.
    #[must_use]
    pub const fn new(dir: Direction) -> Self {
        const { check_len(N) };
        Self { dir, _e: PhantomData }
    }

    /// Same as [`Self::new`]: compile-time tables exist for every backend.
    #[must_use]
    pub const fn new_for<S: Simd>(dir: Direction) -> Self {
        Self::new(dir)
    }

    /// [`Self::new`] in a `Box` (the plan holds only its direction).
    #[must_use]
    pub fn new_boxed(dir: Direction) -> Box<Self> {
        Box::new(Self::new(dir))
    }

    #[inline(always)]
    fn tw(&self) -> &[E] {
        &[]
    }

    #[inline(always)]
    fn lanes(&self) -> usize {
        0
    }
}

impl<E: FixedElement, const N: usize> FixedFft<E, N> {
    /// The transform length.
    #[must_use]
    pub const fn len(&self) -> usize {
        N
    }

    /// Whether the length is zero (never: zero is a compile-time error).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        N == 0
    }

    /// The direction.
    #[must_use]
    pub const fn direction(&self) -> Direction {
        self.dir
    }

    /// Whether this plan's path uses scratch (else [`Self::process`] needs none).
    #[must_use]
    pub fn needs_scratch(&self) -> bool {
        #[cfg(feature = "const-twiddles")]
        let lanes = E::native_lanes();
        #[cfg(not(feature = "const-twiddles"))]
        let lanes = self.lanes;
        needs_scratch(kind(N, lanes, E::NARROW), N)
    }

    /// Transform `x` in place. Paths that need working memory take a [`FixedScratch`] from
    /// the stack (`4 N` scalars of `E`). See [`Self::process_with_scratch`].
    #[inline(always)]
    pub fn process(&self, x: &mut [Complex<E>; N]) {
        if self.needs_scratch() {
            let mut s = FixedScratch::<E, N>::new();
            E::run::<N>(self.tw(), self.lanes(), self.dir, x, Some(&mut s));
        } else {
            E::run::<N>(self.tw(), self.lanes(), self.dir, x, None);
        }
    }

    /// Transform `x` in place with caller-provided working memory (clobbered).
    #[inline(always)]
    pub fn process_with_scratch(&self, x: &mut [Complex<E>; N], scratch: &mut FixedScratch<E, N>) {
        E::run::<N>(self.tw(), self.lanes(), self.dir, x, Some(scratch));
    }

    /// Transform `x` in place on backend `S`, with no runtime detection. The caller must
    /// know the CPU supports `S`. Without `const-twiddles` the plan must come from
    /// [`Self::new_for::<S>`](Self::new_for) (or [`Self::new`] on a machine whose native
    /// backend is `S`). With `scratch` `None`, a path that needs it takes one from the stack.
    ///
    /// # Panics
    ///
    /// Panics if the plan was built for another lane count.
    #[inline(always)]
    pub fn process_with<S: Simd>(&self, x: &mut [Complex<E>; N], scratch: Option<&mut FixedScratch<E, N>>) {
        match scratch {
            Some(s) => E::run_on::<S, N>(self.tw(), self.lanes(), self.dir, x, Some(s)),
            None if needs_scratch(kind(N, E::lanes_of::<S>(), E::NARROW), N) => {
                let mut s = FixedScratch::<E, N>::new();
                E::run_on::<S, N>(self.tw(), self.lanes(), self.dir, x, Some(&mut s));
            }
            None => E::run_on::<S, N>(self.tw(), self.lanes(), self.dir, x, None),
        }
    }
}

impl<E: FixedElement, const N: usize> core::fmt::Debug for FixedFft<E, N> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FixedFft").field("len", &N).field("dir", &self.dir).finish_non_exhaustive()
    }
}

/// Forward transform of `x` in place, with compile-time tables and no plan object.
#[cfg(feature = "const-twiddles")]
#[inline(always)]
pub fn fft<E: FixedElement, const N: usize>(x: &mut [Complex<E>; N]) {
    FixedFft::<E, N>::new(Direction::Forward).process(x);
}

/// Inverse (unnormalized) transform of `x` in place, with compile-time tables.
#[cfg(feature = "const-twiddles")]
#[inline(always)]
pub fn ifft<E: FixedElement, const N: usize>(x: &mut [Complex<E>; N]) {
    FixedFft::<E, N>::new(Direction::Inverse).process(x);
}

// ---------------------------------------------------------------------------------------
// Real transforms
// ---------------------------------------------------------------------------------------

/// Scalars per re/im array of the split/merge table for half length `h`: `W_{2h}^k` for
/// `k` in `0..=h/2`, each duplicated to line up with interleaved complex lanes.
const fn split_len(h: usize) -> usize {
    2 * (h / 2 + 1)
}

/// Stamps the split/merge table builder (`RealSinglePlan`'s `tw_re`/`tw_im`, re then im).
macro_rules! split_builder {
    ($name:ident, $E:ty, [$($k:tt)*], $tw:path) => {
        $($k)* fn $name(t: &mut [$E], h: usize) {
            let r = split_len(h);
            let mut k = 0;
            while k <= h / 2 {
                let w = $tw(k, 2 * h, Direction::Forward);
                t[2 * k] = w.0;
                t[2 * k + 1] = w.0;
                t[r + 2 * k] = w.1;
                t[r + 2 * k + 1] = w.1;
                k += 1;
            }
        }
    };
}

#[cfg(not(feature = "const-twiddles"))]
split_builder!(split_rt_f32, f32, [], rt_twiddle_f32);
#[cfg(not(feature = "const-twiddles"))]
split_builder!(split_rt_f64, f64, [], rt_twiddle_f64);
#[cfg(feature = "const-twiddles")]
split_builder!(split_ct_f32, f32, [const], const_twiddle_f32);
#[cfg(feature = "const-twiddles")]
split_builder!(split_ct_f64, f64, [const], const_twiddle_f64);

/// Compile-time split/merge tables for half length `H`.
#[cfg(feature = "const-twiddles")]
struct ConstSplit<const H: usize>;

#[cfg(feature = "const-twiddles")]
impl<const H: usize> ConstSplit<H> {
    const F32: Tables<f32, H> = {
        let mut t = Tables { main: [[0.0; H]; 2], tail: [0.0; TAIL] };
        split_ct_f32(t.flat_mut(), H);
        t
    };

    const F64: Tables<f64, H> = {
        let mut t = Tables { main: [[0.0; H]; 2], tail: [0.0; TAIL] };
        split_ct_f64(t.flat_mut(), H);
        t
    };
}

/// Stamps the dispatched split (r2c) and merge (c2r) passes for one element type.
macro_rules! impl_real {
    ($E:ty, $width:ident, $split:ident, $merge:ident, $build:ident, $ct:ident) => {
        #[thermite::dispatch(S, outline)]
        fn $split<S: Simd>(x: &mut [Complex<$E>], tw: &[$E]) {
            let r = split_len(x.len() - 1);
            crate::algorithm::real::split_single::<Vector<<S as NativeSimd>::$width>>(x, &tw[..r], &tw[r..2 * r], 1.0);
        }

        #[thermite::dispatch(S, outline)]
        fn $merge<S: Simd>(src: &[Complex<$E>], z: &mut [Complex<$E>], tw: &[$E]) {
            let r = split_len(z.len());
            crate::algorithm::real::merge_single::<Vector<<S as NativeSimd>::$width>>(src, z, &tw[..r], &tw[r..2 * r], 1.0);
        }

        impl FixedRealElement for $E {
            #[cfg(not(feature = "const-twiddles"))]
            fn build_split<const H: usize>(t: &mut Tables<Self, H>) {
                $build(t.flat_mut(), H);
            }

            #[cfg(feature = "const-twiddles")]
            fn split_table<const H: usize>() -> &'static [Self] {
                (&ConstSplit::<H>::$ct).flat()
            }

            fn split(x: &mut [Complex<Self>], tw: &[Self]) {
                thermite::dispatch_dyn!($split(x, tw));
            }

            fn merge(src: &[Complex<Self>], z: &mut [Complex<Self>], tw: &[Self]) {
                thermite::dispatch_dyn!($merge(src, z, tw));
            }
        }
    };
}

impl_real!(f32, f32xN, run_split_f32, run_merge_f32, split_rt_f32, F32);
impl_real!(f64, f64xN, run_split_f64, run_merge_f64, split_rt_f64, F64);

/// The element types [`FixedRfft`] runs at: the split/merge hooks on top of [`FixedElement`].
pub trait FixedRealElement: FixedElement {
    #[cfg(not(feature = "const-twiddles"))]
    #[doc(hidden)]
    fn build_split<const H: usize>(t: &mut Tables<Self, H>);
    #[cfg(feature = "const-twiddles")]
    #[doc(hidden)]
    fn split_table<const H: usize>() -> &'static [Self];
    #[doc(hidden)]
    fn split(x: &mut [Complex<Self>], tw: &[Self]);
    #[doc(hidden)]
    fn merge(src: &[Complex<Self>], z: &mut [Complex<Self>], tw: &[Self]);
}

/// A real FFT of `N = 2 H` samples, allocation-free: forward r2c (`2 H` reals to `H + 1`
/// bins) or inverse c2r. The `H`-point complex [`FixedFft`] on the packed signal
/// (`z_n = x_{2n} + i x_{2n+1}`), then the heap real plan's vectorized split (forward) or
/// merge (inverse) pass. Unnormalized: `c2r(r2c(x)) == N x`.
///
/// Generic over the half length `H`, since `[T; N / 2 + 1]` cannot be named on stable. The
/// real-side buffers are slices with checked lengths.
///
/// Without `const-twiddles` the plan holds `4 H + 2 TAIL` scalars inline. For large `H`
/// build it in place with [`Self::new_in`], or on the heap with [`Self::new_boxed`].
#[derive(Clone)]
pub struct FixedRfft<E: FixedRealElement, const H: usize> {
    inner: FixedFft<E, H>,
    #[cfg(not(feature = "const-twiddles"))]
    split: Tables<E, H>,
}

impl<E: FixedRealElement, const H: usize> core::fmt::Debug for FixedRfft<E, H> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FixedRfft").field("len", &(2 * H)).field("dir", &self.inner.direction()).finish_non_exhaustive()
    }
}

#[cfg(not(feature = "const-twiddles"))]
impl<E: FixedRealElement, const H: usize> FixedRfft<E, H> {
    /// A plan for this machine's native backend: `Forward` is r2c, `Inverse` c2r.
    #[must_use]
    pub fn new(dir: Direction) -> Self {
        let mut slot = MaybeUninit::<Self>::uninit();
        Self::new_in(&mut slot, dir);
        // SAFETY: `new_in` wrote every field.
        unsafe { slot.assume_init() }
    }

    /// [`Self::new`] built in place, so a large plan never passes through the stack.
    pub fn new_in(slot: &mut MaybeUninit<Self>, dir: Direction) -> &mut Self {
        // SAFETY: all-zero bytes are a valid `Self` (a zeroed `FixedFft`, see its `init_lanes`,
        // and floats).
        let this = unsafe {
            core::ptr::write_bytes(slot.as_mut_ptr(), 0, 1);
            slot.assume_init_mut()
        };
        this.inner.fill(E::native_lanes(), dir);
        E::build_split::<H>(&mut this.split);
        this
    }

    /// [`Self::new`] on the heap, never passing through the stack.
    #[must_use]
    pub fn new_boxed(dir: Direction) -> Box<Self> {
        let mut plan = Box::<Self>::new_uninit();
        Self::new_in(&mut plan, dir);
        // SAFETY: `new_in` wrote every field.
        unsafe { plan.assume_init() }
    }

    #[inline(always)]
    fn split_tw(&self) -> &[E] {
        self.split.flat()
    }
}

#[cfg(feature = "const-twiddles")]
impl<E: FixedRealElement, const H: usize> FixedRfft<E, H> {
    /// A plan: `Forward` is r2c, `Inverse` c2r. Compile-time tables.
    #[must_use]
    pub const fn new(dir: Direction) -> Self {
        Self { inner: FixedFft::new(dir) }
    }

    /// [`Self::new`] in a `Box` (the plan holds only its direction).
    #[must_use]
    pub fn new_boxed(dir: Direction) -> Box<Self> {
        Box::new(Self::new(dir))
    }

    #[inline(always)]
    fn split_tw(&self) -> &[E] {
        E::split_table::<H>()
    }
}

impl<E: FixedRealElement, const H: usize> FixedRfft<E, H> {
    /// The real length `N = 2 H`.
    #[must_use]
    pub const fn len(&self) -> usize {
        2 * H
    }

    /// Never true.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        H == 0
    }

    /// Forward transform: `input` (`2 H` samples) to `output` (`H + 1` bins, DC and Nyquist
    /// carry an imaginary part of exactly zero). `scratch` as [`FixedFft::process_with`]:
    /// `None` takes one from the stack where the path needs it.
    ///
    /// # Panics
    ///
    /// Panics if this is an inverse plan or a buffer has the wrong length.
    pub fn process_r2c(&self, input: &[E], output: &mut [Complex<E>], scratch: Option<&mut FixedScratch<E, H>>) {
        assert!(matches!(self.inner.direction(), Direction::Forward), "r2c needs a forward plan");
        assert!(input.len() == 2 * H && output.len() == H + 1, "r2c buffers must be 2H samples and H + 1 bins");

        // SAFETY: `Complex<E>` is `#[repr(C)] { re, im }` with `E`'s alignment, so `2 H` reals
        // are `H` complex values.
        let z = unsafe { &*input.as_ptr().cast::<[Complex<E>; H]>() };
        let head: &mut [Complex<E>; H] = (&mut output[..H]).try_into().unwrap();
        *head = *z;
        self.run_inner(head, scratch);
        E::split(output, self.split_tw());
    }

    /// Inverse transform: `input` (`H + 1` bins, DC and Nyquist imaginary parts ignored, not
    /// modified) to `output` (`2 H` samples).
    ///
    /// # Panics
    ///
    /// Panics if this is a forward plan or a buffer has the wrong length.
    pub fn process_c2r(&self, input: &[Complex<E>], output: &mut [E], scratch: Option<&mut FixedScratch<E, H>>) {
        assert!(matches!(self.inner.direction(), Direction::Inverse), "c2r needs an inverse plan");
        assert!(input.len() == H + 1 && output.len() == 2 * H, "c2r buffers must be H + 1 bins and 2H samples");

        // SAFETY: as in `process_r2c`, mutably.
        let z = unsafe { &mut *output.as_mut_ptr().cast::<[Complex<E>; H]>() };
        E::merge(input, z, self.split_tw());
        self.run_inner(z, scratch);
    }

    #[inline(always)]
    fn run_inner(&self, z: &mut [Complex<E>; H], scratch: Option<&mut FixedScratch<E, H>>) {
        match scratch {
            Some(s) => self.inner.process_with_scratch(z, s),
            None => self.inner.process(z),
        }
    }
}
