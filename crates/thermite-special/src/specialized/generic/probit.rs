use thermite::{
    element::{FloatElement, FloatElementWithBits},
    math::{
        CoreMathWithPolicy as _, TranscendentalMathWithPolicy as _,
        policy::{Policy, PrecisionPolicy},
    },
    prelude::*,
};

use crate::specialized::SpecializedSpecialMath;

/// Shared Acklam normal-quantile (probit) core for all real element types.
///
/// `probit(p) = Phi^-1(p)`, via Peter John Acklam's rational approximation
/// (a central region plus a `q = sqrt(-2 ln p)` tail branch):
/// <https://web.archive.org/web/20151030215612/http://home.online.no/~pjacklam/notes/invnorm/>
///
/// `REFINE` enables a single Halley step that polishes the seed up to full double
/// precision (used by f64). The step only runs when the policy precision is `Best`
/// or higher.
///
/// The four table lengths are const parameters because the two precisions do not
/// want the same degrees. f64 carries Acklam's published 5/5 and 5/4, which he
/// chose as a seed for the refinement `REFINE` performs. f32 has no refinement
/// step, so its tables _are_ the answer and were fitted for that, at 4/3 and 4/3,
/// which is both shorter and far more accurate here. Raising f32's degree makes it
/// worse rather than better. See the note in `ps.rs` before changing these numbers.
#[inline(always)]
pub fn probit_acklam<P, E, V, const REFINE: bool, const NA: usize, const NB: usize, const NC: usize, const ND: usize>(
    p_in: V,
    a: &[E; NA],
    b: &[E; NB],
    c: &[E; NC],
    d: &[E; ND],
) -> V
where
    P: Policy,
    E: FloatElementWithBits,
    V: FloatVectorWithBits<Element = E> + SpecializedSpecialMath<E>,
{
    let p = p_in.min(V::ONE - p_in); // reflect to (0, 0.5]
    // lower tail if p < 0.02425 (= 97/4000), upper tail if p > 0.97575
    let is_tail = p.cmp_lt(V::splat(<E as FloatElement>::ConstRatio::<97, 4000>::VALUE));

    let q = p - V::HALF;
    let q2 = q * q;
    let mut y = q * (q2.poly_p::<P, _>(a) / q2.poly_p::<P, _>(b));

    if const { P::POLICY.avoid_branching } || is_tail.any() {
        let q = (-V::TWO * p.ln_p::<P>()).sqrt();
        let t = q.poly_rational_n_p::<P, _, _>(c, d);

        y = is_tail.select(t, y);
    }

    let mut x = y.copysign(p_in - V::HALF);

    // Acklam's rational fit is only good to ~1.15e-9, which is ~30 of 53 bits and
    // not what an Average-or-better tier should be handing back. One Halley step on
    // the DEFINING equation refines it to full precision, so above `Medium` the
    // returned value is a root of `Phi(x) = p` rather than a fit to one. With
    // f(x) = Phi(x) - p, u = f/f' = (Phi(x) - p)/phi(x):
    //   Phi(x) = 0.5*erfc(-x/sqrt2),  1/phi(x) = sqrt(2pi)*exp(x^2/2)
    //   x <- x - u / (1 + x*u/2)
    //
    // The closed form `sqrt(2) * erfinv(2p - 1)` is the other exact route, and it is
    // measurably worse: `2p - 1` rounds to exactly -1 once p < 2^-54, so it returns
    // -inf below p = 1e-17 and is already 4.4e-07 relative at p = 1e-12, where this
    // path is machine-precision. Acklam's `sqrt(-2 ln p)` tail branch is what keeps the
    // far tail accurate, so it stays as the seed.
    if const { REFINE && P::POLICY.precision.ge(PrecisionPolicy::Average) } {
        // Halley is cubic, so one step takes Acklam's ~1e-9 past full precision and
        // a second has nothing left to converge on. `Reference` runs three anyway,
        // since cost is not a concern at that tier, and the extra steps guard against a
        // future seed change that leaves one step short.
        //
        // They do NOT add accuracy here. The step converges to the root of the
        // COMPUTED Phi(x) - p, so once the residual is dominated by `erfc`'s own
        // error rather than by the seed, iterating cannot move it. At p ~ 0.45 and
        // one step, 44 ulp at `Precision` against 6 ulp at `Reference` on the same
        // iteration count, and the whole gap is `erfc`/`exp` being libm-backed at
        // `Reference`. The remedy for that region is a better erfc, not more Halley.
        let steps = const {
            if P::POLICY.precision.ge(PrecisionPolicy::Reference) {
                3
            } else {
                1
            }
        };

        let mut i = 0;
        while i < steps {
            // The residual Phi(x) - p. As `0.5 erfc(-x/sqrt2) - p` both terms are ~0.5
            // near the median, so it carries an absolute error of an ulp of 0.5, which swamps
            // the answer once `p - 0.5` is small: 1.2e10 ulp at p = 0.5 - 1e-10
            // (`tests/audit_ulps.rs`), the same problem as forming `1 - |y|` in `erfinv`. There
            // Phi(x) - p = 0.5 erf(x/sqrt2) - (p - 0.5), with `p - 0.5` exact by Sterbenz
            // and erf's small-argument arm exact at zero, so at `Best` and above lanes
            // inside that arm's cutover (|x/sqrt2| < 0.84375) form it that way.
            let t = x * V::FRAC_1_SQRT_2;
            let e = if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
                let small = t
                    .abs()
                    .cmp_lt(V::splat(<E as FloatElement>::ConstRatio::<27, 32>::VALUE));
                if const { !P::POLICY.avoid_branching } && small.all() {
                    <V as SpecializedSpecialMath<E>>::erf::<P>(t).mul_sube(V::HALF, p_in.two_diff(V::HALF).0)
                } else if const { !P::POLICY.avoid_branching } && small.none() {
                    <V as SpecializedSpecialMath<E>>::erfc::<P>(-t).mul_sube(V::HALF, p_in)
                } else {
                    small.select(
                        <V as SpecializedSpecialMath<E>>::erf::<P>(t).mul_sube(V::HALF, p_in.two_diff(V::HALF).0),
                        <V as SpecializedSpecialMath<E>>::erfc::<P>(-t).mul_sube(V::HALF, p_in),
                    )
                }
            } else {
                <V as SpecializedSpecialMath<E>>::erfc::<P>(-t).mul_sube(V::HALF, p_in)
            };
            let h = (x * x * V::FRAC_1_4).exp_p::<P>();
            let u = crate::strict::times_twice(e * V::SQRT_TAU, h);
            x -= u / x.mul_adde(u * V::HALF, V::ONE);
            i += 1;
        }
    }

    if const { P::POLICY.check_overflow } {
        // The seed is already infinite at the ends, where the step is `0 * inf`.
        x = p_in.cmp_eq(V::ZERO).select(V::NEG_INFINITY, x);
        x = p_in.cmp_eq(V::ONE).select(V::INFINITY, x);
    }

    x
}
