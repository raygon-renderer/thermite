//! AVX-512 reduction for [`FloatRegister::rem_quot`]: the same passes as the portable
//! [`rem_reduce`](crate::backend::generic::polyfills::rem::rem_reduce), with the
//! exponent bookkeeping kept in the float domain.
//!
//! - `vgetexp` reads `floor(log2|x|)` directly, subnormals included, so a subnormal `y`
//!   needs no rescaling and there is no exponent-field arithmetic.
//! - `vscalef` forms `y * 2^k` in one instruction for any `k`, where the portable form
//!   builds two powers of two and multiplies twice.
//! - The quotient's low bits come from a truncating convert instead of a float-domain
//!   modulo.
//!
//! Setup, the exact pass itself and the rounding-mode fix-up are the portable ones.
//! `vgetexp` treats subnormals as zero only under DAZ, which the `Ignore` denormal policy
//! assumes anyway.

use crate::backend::generic::polyfills::rem::{rem_finish, rem_nbits, rem_setup, rem_step};
use crate::element::{Element, FloatElementWithBits};
use crate::register::*;
use crate::rem::{RemMode, rem_passes};

type SB<R> = <R as FloatRegister>::SignedBits;

/// The per-width AVX-512 instructions [`rem_quot_v4`] needs. Implemented for every v4
/// float register by a table in `x86_v4/registers/mod.rs`.
pub trait RemOpsV4: FloatRegister {
    /// `floor(log2|x|)` as a float (`vgetexp`), subnormals included; `-inf` for zero.
    fn getexp(x: Storage<Self>) -> Storage<Self>;

    /// `x * 2^floor(k)` (`vscalef`), exact whenever the result is representable.
    fn scalef(x: Storage<Self>, k: Storage<Self>) -> Storage<Self>;

    /// Truncating conversion to same-width signed integers (`vcvtt*`).
    fn cvtt(x: Storage<Self>) -> Storage<SB<Self>>;
}

/// [`FloatRegister::rem_quot`] for AVX-512. Same contract as the portable
/// [`rem_quot`](crate::backend::generic::polyfills::rem::rem_quot).
#[inline(always)]
pub fn rem_quot_v4<R: RemOpsV4, M: RemMode, const QBITS: u32, const QRANGE: u32>(
    x: Storage<R>,
    y: Storage<R>,
) -> (Storage<R>, Storage<SB<R>>) {
    let m = <R::Element as FloatElementWithBits>::MANTISSA_BITS;

    let passes = const {
        rem_passes(
            <R::Element as FloatElementWithBits>::MANTISSA_BITS,
            <R::Element as FloatElementWithBits>::EXP_BITS,
            QRANGE,
        )
    };
    let nbits = const { rem_nbits::<R, M, QBITS>() };

    let s = rem_setup::<R>(x, y);
    let y_w = s.ay;
    let mut r = s.ax;
    let mut qn = SB::<R>::ZERO;

    // Only read by `rem_step`'s non-FMA arm, which AVX-512 never takes.
    let top = R::ZERO;

    if passes == 1 {
        let (r1, q1) = rem_step::<R, true, false>(r, y_w, top);

        if nbits > 0 {
            // `q1 < 2^p` converts exactly; `rem_finish` masks to the low bits
            qn = R::cvtt(q1);
        }

        r = r1;
    } else {
        // `k_0 = e(r) - e(y) - p + 2`, then `p - 2` less each pass, clamped at zero: the
        // portable kernel's scale schedule, so no pass waits on the previous one's
        // `vgetexp`. A zero `r` reads `-inf`, which clamps too.
        let chunk = R::splat(Element::from_u16((m - 1) as u16));
        let k_offset = R::add(R::getexp(y_w), chunk);
        let n = R::splat(Element::from_u16(nbits as u16));

        let mut k = R::max(R::sub(R::getexp(r), k_offset), R::ZERO);

        let mut i = 0;
        while i < passes {
            // The first pass almost always has work. After it, skip once every lane is done.
            if i > 0 && !R::Mask::any(R::ge(r, y_w)) {
                break;
            }

            let ys = R::scalef(y_w, k);

            let (r1, q1) = rem_step::<R, true, false>(r, ys, top);
            r = r1;

            if nbits > 0 {
                // `(q << k) mod 2^n` needs only `k <= n`: a larger shift contributes
                // nothing, and bits wrapped out past the lane width are above `n` anyway.
                let shift = R::cvtt(R::min(k, n));
                let shifted = SB::<R>::shlv(
                    R::cvtt(q1),
                    <<SB<R> as Register>::Unsigned as BitCastRegister<SB<R>>>::from_bits(shift),
                );
                qn = SB::<R>::add(qn, shifted);
            }

            k = R::max(R::sub(k, chunk), R::ZERO);
            i += 1;
        }
    }

    rem_finish::<R, M, QBITS>(x, y, &s, r, qn)
}
