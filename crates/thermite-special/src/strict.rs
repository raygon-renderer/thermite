//! Expressions whose bracketing is critical, kept that way on every backend.
//!
//! Under `thermite/algebraic-scalar` the scalar backend's arithmetic may be re-bracketed.
//! That is harmless for most code and wrong for the few expressions that exist _for_ their
//! bracketing. Each helper here spells its expression with the error-free transformations'
//! high words (`two_*(..).0`), which compile to the plain instruction without fast-math
//! flags, and reaches them through `with_bits!`. Composites get `None` there and keep the
//! plain expression: a composite type does its own arithmetic.
//!
//! Only the _outer_ operation of each pair needs to be strict. LLVM rewrites a tree from a
//! root that carries `reassoc`, so a flagless root cannot be re-bracketed however its
//! operands were formed. The reverse is not safe: a strict value consumed by an algebraic
//! add or subtract can still be pulled apart (`(X - Y) - Z -> X - (Y + Z)` reads only the
//! root's flags).

use thermite::prelude::*;

/// `(a * h) * h`, never `a * (h * h)`.
///
/// For a halved exponential, `h = e^{x/2}`: the halving exists so that `h * h` is never
/// formed, since it overflows (or underflows) where the product with `a` does not
/// (`I_0(713)` is 6.7e307, and `e^713` is past the format).
#[inline(always)]
#[thermite::no_panic]
pub fn times_twice<V: FloatVector>(a: V, h: V) -> V {
    let ah = a * h;

    let strict: Option<[V; 1]> = thermite::with_bits!([ah, h]: [V; 2] as fn(v: [W; _]) -> [V; 1] {
        let [ah, h] = v;
        [W::cast_into(ah.two_prod(h).0)]
    });

    if let Some([r]) = strict {
        return r;
    }

    ah * h
}

/// `((x - a) - lo) - lo2`, never `x - (a + lo + lo2)`.
///
/// For a root split into three words, `root = a + lo + lo2` with `a` exact: near the root
/// `x - a` is exact and small, `lo` then cancels it exactly (Sterbenz), and `lo2` is
/// subtracted at full precision. Any other bracketing rounds the split back toward one word
/// and loses the digits at the zero. Both outer subtractions are strict, since each consumes
/// the previous one's strict result.
#[inline(always)]
#[thermite::no_panic]
pub fn sub_thrice<V: FloatVector>(x: V, a: V, lo: V, lo2: V) -> V {
    let xa = x - a;

    let strict: Option<[V; 1]> = thermite::with_bits!([xa, lo, lo2]: [V; 3] as fn(v: [W; _]) -> [V; 1] {
        let [xa, lo, lo2] = v;
        [W::cast_into(xa.two_diff(lo).0.two_diff(lo2).0)]
    });

    if let Some([r]) = strict {
        return r;
    }

    (xa - lo) - lo2
}
