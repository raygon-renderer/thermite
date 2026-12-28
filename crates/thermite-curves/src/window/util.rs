//! Double-word helpers for the `Best` paths of the windows.

use thermite::{
    math::{
        RealMath,
        policy::{Policy, PrecisionPolicy},
    },
    prelude::*,
};

/// Whether `P` asks for the double-word paths.
#[inline(always)]
pub(super) const fn best<P: Policy>() -> bool {
    P::POLICY.precision.ge(PrecisionPolicy::Best)
}

/// `(a2_lo, rr_lo)` on the 1D path: the errors of `a * a` and `d * (R + a)`, with `d = R - a`.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn lows_1d<P: Policy, V: RealMath>(a: V, half: V) -> (V, V) {
    if const { best::<P>() } {
        let lows = thermite::with_bits!([a, half]: [V; 2] as fn(v: [W; _]) -> [V; 2] {
            let [a, half] = v;
            let (_, a2_lo) = a.two_square();
            let (d, d_lo) = half.two_diff(a);
            let (s, s_lo) = half.two_sum(a);
            let (_, p_lo) = d.two_prod(s);
            [W::cast_into(a2_lo), W::cast_into(d.mul_adde(s_lo, d_lo * s) + p_lo)]
        });
        if let Some([a2_lo, rr_lo]) = lows {
            return (a2_lo, rr_lo);
        }
    }
    (V::ZERO, V::ZERO)
}

/// `(a2_lo, rr_lo)` for `a = half - d` formed from an exact edge distance `d`: the errors of
/// `a * a` and `d * (R + a)`, accounting for `a`'s own rounding.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn lows_from_edge<P: Policy, V: RealMath>(d: V, half: V) -> (V, V) {
    if const { best::<P>() } {
        let lows = thermite::with_bits!([d, half]: [V; 2] as fn(v: [W; _]) -> [V; 2] {
            let [d, half] = v;
            let (a, a_lo) = half.two_diff(d);
            let (_, a2e) = a.two_square();
            let (s, s_lo) = half.two_sum(a);
            let (_, pe) = d.two_prod(s);
            [W::cast_into((a + a).mul_adde(a_lo, a2e)), W::cast_into(d.mul_adde(s_lo + a_lo, pe))]
        });
        if let Some([a2_lo, rr_lo]) = lows {
            return (a2_lo, rr_lo);
        }
    }
    (V::ZERO, V::ZERO)
}

/// `rr_lo` on the radial path: the error of `$R^2 - r^2$`.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn lows_radial<P: Policy, V: RealMath>(half_sq: V, r2: V) -> V {
    if const { best::<P>() } {
        let lows = thermite::with_bits!([half_sq, r2]: [V; 2] as fn(v: [W; _]) -> [V; 1] {
            let [half_sq, r2] = v;
            [W::cast_into(half_sq.two_diff(r2).1)]
        });
        if let Some([rr_lo]) = lows {
            return rr_lo;
        }
    }
    V::ZERO
}

/// `$e^{h + l}$` for a double-word exponent, as `$e^h (1 + l)$`. Not `$e^h + l e^h$`: past an
/// overflow `$e^h$` is infinite and that form is `inf - inf` for negative `l`.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn exp_dw<P: Policy, V: RealMath>(h: V, l: V) -> V {
    let e = h.exp_p::<P>();
    if const { best::<P>() } { e * (V::ONE + l) } else { e }
}

/// `$(x_h + x_l) y$` as a double word under `Best`, `(x_h y, 0)` otherwise.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn prod_dw<P: Policy, V: RealMath>(xh: V, xl: V, y: V) -> (V, V) {
    if const { best::<P>() } {
        let p = thermite::with_bits!([xh, xl, y]: [V; 3] as fn(v: [W; _]) -> [V; 2] {
            let [xh, xl, y] = v;
            let (p, p_lo) = xh.two_prod(y);
            [W::cast_into(p), W::cast_into(xl.mul_adde(y, p_lo))]
        });
        if let Some([p, p_lo]) = p {
            return (p, p_lo);
        }
    }
    (xh * y, V::ZERO)
}

/// `$(n/d, \epsilon)$` with `$n/d + \epsilon$` the quotient to a second word, for a
/// construction-time ratio the `Best` paths read. `$\epsilon = 0$` without bit access.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn ratio_dw<V: RealMath>(n: V, d: V) -> (V, V) {
    let q = thermite::with_bits!([n, d]: [V; 2] as fn(v: [W; _]) -> [V; 2] {
        let [n, d] = v;
        let (q, r) = n.two_quot(d);
        [W::cast_into(q), W::cast_into(r / d)]
    });
    match q {
        Some([q, q_lo]) => (q, q_lo),
        None => (n / d, V::ZERO),
    }
}

/// `$(a_h + a_l) + (b_h + b_l)$` as a normalized double word, or the word-wise sum without bit
/// access. Not policy-gated: callers decide when to pay for it.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn add_dw<V: RealMath>(ah: V, al: V, bh: V, bl: V) -> (V, V) {
    let s = thermite::with_bits!([ah, al, bh, bl]: [V; 4] as fn(v: [W; _]) -> [V; 2] {
        let [ah, al, bh, bl] = v;
        let (s, e) = ah.two_sum(bh);
        let (h, l) = s.fast_two_sum(e + al + bl);
        [W::cast_into(h), W::cast_into(l)]
    });
    match s {
        Some([h, l]) => (h, l),
        None => (ah + bh, al + bl),
    }
}

/// `$e (x_h + x_l) + (y_h + y_l)$` as a normalized double word, `e` one word. As [`add_dw`].
#[inline(always)]
#[thermite::no_panic]
pub(super) fn fma_dw<V: RealMath>(e: V, xh: V, xl: V, yh: V, yl: V) -> (V, V) {
    let p = thermite::with_bits!([e, xh, xl]: [V; 3] as fn(v: [W; _]) -> [V; 2] {
        let [e, xh, xl] = v;
        let (p, pe) = e.two_prod(xh);
        [W::cast_into(p), W::cast_into(e.mul_adde(xl, pe))]
    });
    match p {
        Some([p, pl]) => add_dw(p, pl, yh, yl),
        None => (e.mul_adde(xh, yh), e.mul_adde(xl, yl)),
    }
}

/// `x - y` as a double word under `Best`, `(x - y, 0)` otherwise.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn diff_dw<P: Policy, V: RealMath>(x: V, y: V) -> (V, V) {
    if const { best::<P>() } {
        let d = thermite::with_bits!([x, y]: [V; 2] as fn(v: [W; _]) -> [V; 2] {
            let [x, y] = v;
            let (d, d_lo) = x.two_diff(y);
            [W::cast_into(d), W::cast_into(d_lo)]
        });
        if let Some([d, d_lo]) = d {
            return (d, d_lo);
        }
    }
    (x - y, V::ZERO)
}

/// `$\sqrt{x_h + x_l}$` as a double word under `Best` (one Newton correction), `(sqrt(x_h), 0)`
/// otherwise.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn sqrt_dw<P: Policy, V: RealMath>(xh: V, xl: V) -> (V, V) {
    let s = xh.sqrt();
    if const { best::<P>() } {
        let r = thermite::with_bits!([s, xh, xl]: [V; 3] as fn(v: [W; _]) -> [V; 1] {
            let [s, xh, xl] = v;
            let (s2, s2_lo) = s.two_square();
            let lo = ((xh - s2) - s2_lo + xl) / (s + s);
            [W::cast_into(s.cmp_eq(W::ZERO).select(W::ZERO, lo))]
        });
        if let Some([s_lo]) = r {
            return (s, s_lo);
        }
    }
    (s, V::ZERO)
}

/// `$(n_h + n_l)/(d_h + d_l)$` as a double word under `Best`, `(n_h / d_h, 0)` otherwise.
#[inline(always)]
#[thermite::no_panic]
pub(super) fn quot_dw<P: Policy, V: RealMath>(nh: V, nl: V, dh: V, dl: V) -> (V, V) {
    if const { best::<P>() } {
        let q = thermite::with_bits!([nh, nl, dh, dl]: [V; 4] as fn(v: [W; _]) -> [V; 2] {
            let [nh, nl, dh, dl] = v;
            let (q, r) = nh.two_quot(dh);
            [W::cast_into(q), W::cast_into((r + (-q).mul_adde(dl, nl)) / dh)]
        });
        if let Some([q, q_lo]) = q {
            return (q, q_lo);
        }
    }
    (nh.approx_div_p::<P>(dh), V::ZERO)
}
