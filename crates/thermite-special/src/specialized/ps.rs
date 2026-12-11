use thermite::{
    math::{
        TranscendentalMathWithPolicy,
        policy::{
            DenormalBehavior, PrecisionPolicy,
            policies::{CheckOverflow, ExtraPrecision, MediumPrecision, WorstPrecision},
        },
        specialized::SpecializedTranscendentalMath,
        specialized::reference::{is_reference, map1, map1x2, map2},
    },
    prelude::*,
    register::NativeCapability,
};

use crate::RealSpecialMathWithPolicy as _;

use super::*;

/// Minimax fit of `L(x)/x` as a polynomial in `x^2` on `[0, 2]`, relative error
/// `4.1e-8` after rounding to f32 (`crates/thermite-special/scripts/langevin_coeffs.py`).
const LANGEVIN_SMALL_F32: [f32; 8] = [
    0.3333333432674408,
    -0.022222189232707024,
    0.0021162214688956738,
    -0.0002112639049300924,
    2.098539516737219e-05,
    -1.934508873091545e-06,
    1.394919024733099e-07,
    -5.404849012791146e-09,
];

/// Minimax fit of `L^-1(y) (1 - y^2) / y` as a polynomial in `y^2` on `[0, 0.85^2]`,
/// relative error `7.6e-5`. The inverse's Newton seed below the `1/(1-y)` tail.
const LANGEVIN_SEED_F32: [f32; 5] = [
    2.9997715950012207,
    -1.1931958198547363,
    -0.12431719899177551,
    -0.007050277199596167,
    0.39067453145980835,
];

/// The `Worst`/`Medium` forward table: same fit as [`LANGEVIN_SMALL_F32`] at degree 4,
/// relative error `5.1e-6` (below the Worst tier's ~3e-4 hardware reciprocal, and inside
/// Medium's 1e4 eps), three FMAs cheaper. The inverse keeps the full table.
const LANGEVIN_SMALL_F32_LO: [f32; 5] = [
    0.3333316445350647,
    -0.02220052480697632,
    0.0020704844500869513,
    -0.00017605189350433648,
    8.862235517881345e-06,
];

impl<V: FloatVectorWithBits<Element = f32>> SpecializedSpecialMath<f32> for V
where
    V: TranscendentalMathWithPolicy<Element = f32>,
    V: SpecializedTranscendentalMath<f32>,
    // Pins the projection so `V`'s real-special methods (whose impl requires
    // `Primal = V`) resolve. A type parameter's `Primal` will not normalize
    // through the blanket impl on its own.
    V: thermite::math::PrimalProjection<Primal = V>,
    V: thermite::math::RealMathWithPolicy<Element = f32>,
{
    /// Through the strict `FloatVectorWithBits::two_sum`, so it survives `algebraic-scalar`.
    #[inline(always)]
    fn exp_two_sum(a: Self, b: Self) -> (Self, Self) {
        a.two_sum(b)
    }

    // `EXACT_FMA = true`: a real vector's multiply-add is a single rounding, so the seed's
    // `x*x` residual is real. See `generic::hermite::seed`.
    #[inline(always)]
    fn hermite_function_n<P: Policy, const N: usize>(mut x: Self) -> Self {
        #[cfg(not(target_arch = "spirv"))]
        if let Some(new_x) = thermite::math::specialized::FlushDenormals::<P>::flush_denormals([x]) {
            x = new_x[0];
        }

        generic::hermite::hermite_function_n::<P, _, _, N, false>(x)
    }

    #[inline(always)]
    fn hermite_function<P: Policy>(mut x: Self, n: u32) -> Self {
        #[cfg(not(target_arch = "spirv"))]
        if let Some(new_x) = thermite::math::specialized::FlushDenormals::<P>::flush_denormals([x]) {
            x = new_x[0];
        }

        generic::hermite::hermite_function::<P, _, _, false>(x, n)
    }

    #[inline(always)]
    fn hermite_function_series_n<P: Policy, const N: usize>(self, coeffs: &[Self::Element; N]) -> Self {
        generic::hermite::hermite_function_series::<P, _, _, N, false>(self, coeffs)
    }

    #[inline(always)]
    fn hermite_function_series<P: Policy>(self, coeffs: &[Self::Element]) -> Self {
        generic::hermite::hermite_function_series_slice::<P, _, _, false>(self, coeffs)
    }

    #[inline(always)]
    fn zetac<P: Policy>(self) -> Self {
        generic::zeta::zeta_impl::<P, _, _, true>(self)
    }

    #[inline(always)]
    fn polylog<P: Policy>(self, order: crate::PolylogOrder<f32, i32>) -> Self {
        generic::polylog::polylog_impl::<P, f32, Self>(self, order)
    }

    #[inline(always)]
    fn zeta<P: Policy>(self) -> Self {
        generic::zeta::zeta_impl::<P, _, _, false>(self)
    }

    #[inline(always)]
    fn zeta_with_deriv<P: Policy, const ZETAC: bool>(self) -> (Self, Self) {
        generic::zeta::zeta_core::<P, _, _, ZETAC, true>(self)
    }

    #[inline(always)]
    fn bessel_i<P: Policy, const N: i32>(self) -> Self {
        bessel_i_dispatch::<P, Self, N, false>(self)
    }

    #[inline(always)]
    fn bessel_i_scaled<P: Policy, const N: i32>(self) -> Self {
        bessel_i_dispatch::<P, Self, N, true>(self)
    }

    #[inline(always)]
    fn bessel_k<P: Policy, const N: i32>(self) -> Self {
        bessel_k_dispatch::<P, Self, N, false>(self)
    }

    #[inline(always)]
    fn bessel_k_scaled<P: Policy, const N: i32>(self) -> Self {
        bessel_k_dispatch::<P, Self, N, true>(self)
    }

    #[inline(always)]
    fn bessel_j<P: Policy, const N: i32>(self) -> Self {
        use crate::tables::bessel::jy::{BESSEL_J0_F32, BESSEL_J1_F32};
        // `Reference` is contractually bit-identical to libm, lane by lane. Unlike most of
        // this crate, libm actually has these (the C/POSIX XSI set) at every order, so the
        // arm exists. `I`/`K` have no libm counterpart and therefore no reference arm.
        if const { is_reference::<P>() } {
            let v = thermite::const_match! { N.unsigned_abs();
                0 => map1(self, libm::j0f),
                1 => map1(self, libm::j1f),
                _ => map1(self, |v| libm::jnf(N.abs(), v)),
            };
            // A sign flip is exact, so reflecting libm's own value keeps the tier's
            // bit-identity promise rather than trading it for a second algorithm.
            return if const { bessel_reflect_negates(N) } { -v } else { v };
        }
        let v = thermite::const_match! { N.unsigned_abs();
            0 => generic::bessel::jy::bessel_j0_impl::<P, f32, _, _, _, _>(self, &BESSEL_J0_F32),
            1 => generic::bessel::jy::bessel_j1_impl::<P, f32, _, _, _, _>(self, &BESSEL_J1_F32),
            _ => generic::bessel::jy::bessel_jn_pair_impl::<P, f32, _, _, _, _, _, _, _, N>(
                self,
                &BESSEL_J0_F32,
                &BESSEL_J1_F32,
            )
            .1,
        };
        // `J_{-n} = (-1)^n J_n`. Every arm above evaluated at `|N|`.
        if const { bessel_reflect_negates(N) } { -v } else { v }
    }

    #[inline(always)]
    fn bessel_y<P: Policy, const N: i32>(self) -> Self {
        use crate::tables::bessel::jy::{BESSEL_J0_F32, BESSEL_J1_F32, BESSEL_Y0_F32, BESSEL_Y1_F32};
        if const { is_reference::<P>() } {
            let v = thermite::const_match! { N.unsigned_abs();
                0 => map1(self, libm::y0f),
                1 => map1(self, libm::y1f),
                _ => map1(self, |v| libm::ynf(N.abs(), v)),
            };
            return if const { bessel_reflect_negates(N) } { -v } else { v };
        }
        let v = thermite::const_match! { N.unsigned_abs();
            0 => generic::bessel::jy::bessel_y_impl::<P, f32, _, _, _, _, _, _, _, _, false>(
                self,
                &BESSEL_Y0_F32,
                &BESSEL_J0_F32,
            ),
            1 => generic::bessel::jy::bessel_y_impl::<P, f32, _, _, _, _, _, _, _, _, true>(
                self,
                &BESSEL_Y1_F32,
                &BESSEL_J1_F32,
            ),
            _ => {
                // Y is the dominant solution, so upward recurrence is stable and costs exactly
                // |N|-1 steps (no trip count question at all, unlike J).
                let y0 = generic::bessel::jy::bessel_y_impl::<P, f32, _, _, _, _, _, _, _, _, false>(
                    self,
                    &BESSEL_Y0_F32,
                    &BESSEL_J0_F32,
                );
                let y1 = generic::bessel::jy::bessel_y_impl::<P, f32, _, _, _, _, _, _, _, _, true>(
                    self,
                    &BESSEL_Y1_F32,
                    &BESSEL_J1_F32,
                );
                generic::bessel::jy::bessel_yn_recur::<f32, _, N>(self, y0, y1).1
            },
        };
        // `Y_{-n} = (-1)^n Y_n`, the same reflection `J` gets.
        if const { bessel_reflect_negates(N) } { -v } else { v }
    }

    #[inline(always)]
    fn bessel_i_with_deriv<P: Policy, const N: i32, const SCALED: bool>(self) -> (Self, Self) {
        bessel_i_deriv_dispatch::<P, Self, N, SCALED>(self)
    }

    #[inline(always)]
    fn bessel_k_with_deriv<P: Policy, const N: i32, const SCALED: bool>(self) -> (Self, Self) {
        bessel_k_deriv_dispatch::<P, Self, N, SCALED>(self)
    }

    #[inline(always)]
    fn bessel_iv<P: Policy, const SCALED: bool>(self, order: crate::BesselOrder<Self, Self::Signed>) -> Self {
        // Half-integer order is elementary: hyperbolic seeds and the same two recurrence
        // directions the integer kernel uses. See `generic::bessel_half`.
        let order = order.simplify();
        if let crate::BesselOrder::HalfInteger(k) = order {
            return generic::bessel::half::bessel_ik_half::<P, f32, _, SCALED>(
                Self::from_signed_integer(k) * Self::HALF,
                self,
                crate::tables::bessel::BESSEL_I0_F32.far_threshold,
            )
            .0;
        }
        // `Thirds` and `Real` take the table-free arms in `generic::bessel_ik_nu`.
        let Some(n) = order.as_integer() else {
            return generic::bessel::ik_real::bessel_ik_real::<P, f32, _, _, 11, 11, SCALED, true>(
                order.to_real(),
                self,
                &crate::tables::lgamma1p::LGAMMA1P_F32,
                crate::tables::bessel::BESSEL_I0_F32.far_threshold,
            )
            .0;
        };
        // `I_{-n} = I_n` for integer `n`, so only the magnitude matters and no sign is owed
        // afterwards. `J`/`Y` below are the ones that reflect.
        let nf = Self::from_signed_integer(n).abs();
        let v = generic::bessel::ik::bessel_iv_impl::<P, f32, _, _, _, _, SCALED>(
            self,
            nf,
            &crate::tables::bessel::BESSEL_I0_F32,
        );
        // Orders 0 and 1 have closed forms, and the ratio ladder is measurably worse at them:
        // it reaches order 1 as `I_0 * r_1`, paying the continued fraction for a value the
        // table gives directly. Measured 3.04 ULP with this select, 5.49 through the ladder.
        let i1 =
            generic::bessel::ik::bessel_i1_impl::<P, _, _, _, _, SCALED>(self, &crate::tables::bessel::BESSEL_I1_F32);
        nf.cmp_le(Self::ONE).select(
            nf.cmp_le(Self::ZERO).select(
                generic::bessel::ik::bessel_i0_impl::<P, _, _, _, _, SCALED>(
                    self,
                    &crate::tables::bessel::BESSEL_I0_F32,
                ),
                i1,
            ),
            v,
        )
    }

    #[inline(always)]
    fn bessel_kv<P: Policy, const SCALED: bool>(self, order: crate::BesselOrder<Self, Self::Signed>) -> Self {
        // Half-integer order is elementary. See `generic::bessel_half`.
        let order = order.simplify();
        if let crate::BesselOrder::HalfInteger(k) = order {
            return generic::bessel::half::bessel_ik_half::<P, f32, _, SCALED>(
                Self::from_signed_integer(k) * Self::HALF,
                self,
                crate::tables::bessel::BESSEL_I0_F32.far_threshold,
            )
            .1;
        }
        // `Thirds` and `Real` take the table-free arms in `generic::bessel_ik_nu`.
        let Some(n) = order.as_integer() else {
            // `NEED_I = false`: this entry wants only `K`, which is the cheap half. Skipping
            // `I` skips the continued fraction and the asymptotic series both.
            return generic::bessel::ik_real::bessel_ik_real::<P, f32, _, _, 11, 11, SCALED, false>(
                order.to_real(),
                self,
                &crate::tables::lgamma1p::LGAMMA1P_F32,
                crate::tables::bessel::BESSEL_I0_F32.far_threshold,
            )
            .1;
        };
        // `K_{-n} = K_n`, as with `I`.
        let nf = Self::from_signed_integer(n).abs();
        generic::bessel::ik::bessel_kv_impl::<P, f32, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, SCALED>(
            self,
            nf,
            &crate::tables::bessel::BESSEL_K0_F32,
            &crate::tables::bessel::BESSEL_K1_F32,
            &crate::tables::bessel::BESSEL_I0_F32,
            &crate::tables::bessel::BESSEL_I1_F32,
        )
    }

    #[inline(always)]
    fn bessel_jv<P: Policy>(self, order: crate::BesselOrder<Self, Self::Signed>) -> Self {
        // Half-integer order is elementary. See `generic::bessel_half`. `simplify` has
        // already turned an even numerator into `Integer`, so anything still tagged
        // `HalfInteger` here is a half-odd order.
        let order = order.simplify();
        if let crate::BesselOrder::HalfInteger(k) = order {
            return generic::bessel::half::bessel_jy_half::<P, f32, _>(Self::from_signed_integer(k) * Self::HALF, self)
                .0;
        }
        // `Thirds` and `Real` take the table-free arms in `generic::bessel_nu`, which cover
        // the whole axis at any real order. Thirds are not specialised beyond that, and
        // deliberately: see the module docs there.
        let Some(n) = order.as_integer() else {
            let nu = order.to_real();
            return generic::bessel::jy_real::bessel_jy_real::<P, f32, _, 5, 11, 11, 13, 2>(
                nu,
                self,
                Self::ZERO,
                &crate::tables::lgamma1p::LGAMMA1P_F32,
            )
            .0;
        };
        // The const form routes `Reference` to libm, and so must this one, or the tier silently
        // stops meaning "bit-identical to libm" as soon as the order moves into a register.
        if const { is_reference::<P>() } {
            let mut out = self;
            let mut i = 0;
            while i < Self::LANES {
                // Reflected here rather than handed to libm signed, so the tier means the
                // same thing at negative order as the const form does.
                let k = n.extractv(i);
                let r = libm::jnf(k.unsigned_abs() as i32, self.extractv(i));
                out = out.insertv(i, if k < 0 && k % 2 != 0 { -r } else { r });
                i += 1;
            }
            return out;
        }
        let (nf, flip) = bessel_reflect_v(Self::from_signed_integer(n));
        generic::bessel::jy::bessel_jv_impl::<P, f32, _, _, _, _, _, _, _>(
            self,
            nf,
            &crate::tables::bessel::jy::BESSEL_J0_F32,
            &crate::tables::bessel::jy::BESSEL_J1_F32,
        )
        .neg_c(flip)
    }

    #[inline(always)]
    fn bessel_yv<P: Policy>(self, order: crate::BesselOrder<Self, Self::Signed>) -> Self {
        // Half-integer order is elementary. See `generic::bessel_half`.
        let order = order.simplify();
        if let crate::BesselOrder::HalfInteger(k) = order {
            return generic::bessel::half::bessel_jy_half::<P, f32, _>(Self::from_signed_integer(k) * Self::HALF, self)
                .1;
        }
        let Some(n) = order.as_integer() else {
            let nu = order.to_real();
            return generic::bessel::jy_real::bessel_jy_real::<P, f32, _, 5, 11, 11, 13, 2>(
                nu,
                self,
                Self::ZERO,
                &crate::tables::lgamma1p::LGAMMA1P_F32,
            )
            .1;
        };
        if const { is_reference::<P>() } {
            let mut out = self;
            let mut i = 0;
            while i < Self::LANES {
                let k = n.extractv(i);
                let r = libm::ynf(k.unsigned_abs() as i32, self.extractv(i));
                out = out.insertv(i, if k < 0 && k % 2 != 0 { -r } else { r });
                i += 1;
            }
            return out;
        }
        let (nf, flip) = bessel_reflect_v(Self::from_signed_integer(n));
        generic::bessel::jy::bessel_yv_impl::<P, f32, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _>(
            self,
            nf,
            &crate::tables::bessel::jy::BESSEL_Y0_F32,
            &crate::tables::bessel::jy::BESSEL_Y1_F32,
            &crate::tables::bessel::jy::BESSEL_J0_F32,
            &crate::tables::bessel::jy::BESSEL_J1_F32,
        )
        .neg_c(flip)
    }

    impl_sph_bessel_entries!(f32, crate::tables::bessel::BESSEL_I0_F32);

    impl_airy_entries!(
        f32,
        5,
        11,
        11,
        13,
        2,
        &crate::tables::lgamma1p::LGAMMA1P_F32,
        &crate::tables::bessel::airy::AIRY_ZERO_F32,
        crate::tables::bessel::BESSEL_I0_F32
    );

    #[inline(always)]
    fn bessel_j_with_deriv<P: Policy, const N: i32>(self) -> (Self, Self) {
        // Order N-1 comes from the recurrence, which walks through it either way: forward
        // passes it on the last step, downward keeps the shorter product.
        let (prev, v) = thermite::const_match! { N.unsigned_abs();
            // J_{-1} = -J_1, so the identity still holds and the N/x term vanishes.
            0 => (-Self::bessel_j::<P, 1>(self), Self::bessel_j::<P, 0>(self)),
            1 => (Self::bessel_j::<P, 0>(self), Self::bessel_j::<P, 1>(self)),
            _ => generic::bessel::jy::bessel_jn_pair_impl::<P, f32, _, _, _, _, _, _, _, N>(
                self,
                &crate::tables::bessel::jy::BESSEL_J0_F32,
                &crate::tables::bessel::jy::BESSEL_J1_F32,
            ),
        };
        let d = if const { N == 0 } {
            prev
        } else {
            prev - v * (Self::splat(N.unsigned_abs() as f32) / self)
        };
        // The pair above is at `|N|`. Reflecting a negative order scales the function by a
        // constant `(-1)^n`, so differentiating both sides carries the identical sign.
        if const { bessel_reflect_negates(N) } {
            (-v, -d)
        } else {
            (v, d)
        }
    }

    #[inline(always)]
    fn bessel_y_with_deriv<P: Policy, const N: i32>(self) -> (Self, Self) {
        let (prev, v) = thermite::const_match! { N.unsigned_abs();
            0 => (-Self::bessel_y::<P, 1>(self), Self::bessel_y::<P, 0>(self)),
            1 => (Self::bessel_y::<P, 0>(self), Self::bessel_y::<P, 1>(self)),
            _ => {
                let y0 = generic::bessel::jy::bessel_y_impl::<P, f32, _, _, _, _, _, _, _, _, false>(
                    self,
                    &crate::tables::bessel::jy::BESSEL_Y0_F32,
                    &crate::tables::bessel::jy::BESSEL_J0_F32,
                );
                let y1 = generic::bessel::jy::bessel_y_impl::<P, f32, _, _, _, _, _, _, _, _, true>(
                    self,
                    &crate::tables::bessel::jy::BESSEL_Y1_F32,
                    &crate::tables::bessel::jy::BESSEL_J1_F32,
                );
                generic::bessel::jy::bessel_yn_recur::<f32, _, N>(self, y0, y1)
            },
        };
        let d = if const { N == 0 } {
            prev
        } else {
            prev - v * (Self::splat(N.unsigned_abs() as f32) / self)
        };
        // The pair above is at `|N|`. Reflecting a negative order scales the function by a
        // constant `(-1)^n`, so differentiating both sides carries the identical sign.
        if const { bessel_reflect_negates(N) } {
            (-v, -d)
        } else {
            (v, d)
        }
    }

    type ExpIntDetails = Self;
    const LAGUERRE_PRODUCT_SEED_CAP: i32 = 29;

    #[inline(always)]
    fn chebyshev_n<P: Policy, const K: usize, const N: usize>(self, coeffs: &[f32; N]) -> Self {
        // See the trait default: the kernel reads `N = 0` as "runtime length", so the
        // empty-series rejection belongs to the entry point.
        const {
            assert!(N >= 1, "chebyshev_n: N must be at least 1");
        }

        // Real vectors have copysign and a real nearest endpoint, so the Reinsch form is
        // available, but the kernel still gates it on the policy asking for `Best` or better.
        generic::chebyshev::chebyshev_series::<P, _, _, K, N, true>(self, coeffs)
    }

    #[inline(always)]
    fn chebyshev<P: Policy, const K: usize>(self, coeffs: &[f32]) -> Self {
        // Reinsch available here too, on the same terms. See `chebyshev_n`.
        generic::chebyshev::chebyshev_series::<P, _, _, K, 0, true>(self, coeffs)
    }

    #[inline(always)]
    fn lambert_w<P: Policy>(self) -> (Self, Self) {
        // Computes both W_0(x) and W_{-1}(x) simultaneously.
        //
        // Lambert W_0(x): principal branch, defined for x >= -1/e, returns values >= -1.
        // Lambert W_{-1}(x): secondary real branch, defined for -1/e <= x < 0, returns values <= -1.
        // Both satisfy w*e^w = x.
        //
        // Uses Halley's method with piecewise initial approximations, interleaving
        // iterations for both branches to maximize instruction-level parallelism.
        //
        // Halley's iteration for w*exp(w) = x:
        //   ew = exp(w), f = w*ew - x, wp1 = w + 1
        //   Denominator rewritten to avoid an extra division:
        //     d = 2*wp1^2*ew - (w+2)*f
        //   w' = w - 2*wp1*f / d

        // For initial guess and first Halley iterations, use fast and loose precision
        type Approx<P> = WorstPrecision<CheckOverflow<P, false>>;

        let x = self;

        // --- Initial approximation (piecewise) ---
        //
        // Branch-point region (x near -1/e): damped Puiseux series.
        //
        // W has a square-root singularity at x = -1/e (double root of w*e^w - x at w = -1),
        // so Halley degenerates to linear convergence without a sqrt-based initial guess.
        //
        // The raw Puiseux series is W ≈ -1 ± (p - p^2/3 + 11p^3/72) where p = sqrt(2(ex+1)),
        // with + for W_0 and - for W_{-1}. This converges well near -1/e but diverges further
        // out. We damp it with a denominator that grows with distance from -1/e:
        //
        //   w_branch = -1 ± p*(1 + p*(-1/3 + p*11/72)) / (1 + K*p_0*p)
        //
        // where p_0 = ex+1, and K = 1/(C * e^(3/2) * sqrt(2)) with C ≈ 1.2144578338 found by
        // minimizing the integrated backward error |w*e^w - x| over [-1/e, 0] in Desmos.
        // The denominator arises from (x + 1/e)^1.5 / C = (p_0/e)^1.5 / C = p_0*p / (C*e^(3/2)*sqrt(2)).

        let p0 = x.mul_adde(Self::E, Self::ONE); // ex + 1
        let p = (p0 + p0).sqrt(); // sqrt(2(ex+1))

        // p*(1 + p*(-1/3 + p*11/72))
        let puiseux_numer = p * p.mul_adde(
            p.mul_adde(
                thermite::const_splat!(f32: 11.0 / 72.0),
                thermite::const_splat!(f32: -1.0 / 3.0),
            ),
            Self::ONE,
        );

        // 1 + K*p_0*p
        let puiseux_denom = p0.mul_adde(p * thermite::const_splat!(f32: 0.12991546098765432), Self::ONE);

        let puiseux = puiseux_numer / puiseux_denom;

        // W_0 branch: -1 + series, W_{-1} branch: -1 - series
        let w0_branch = puiseux + Self::NEG_ONE;
        let wm1_branch = Self::NEG_ONE - puiseux;

        // W_0 middle region: ex/(2+ex)
        let ex = x * Self::E;
        let w0_mid = ex / (Self::TWO + ex);

        // Shared ln for asymptotic regions
        let lnx = x.abs().ln_p::<Approx<P>>();

        // W_0 asymptotic (x > e): L_1 - L_2 + L_2/L_1 where L_1 = ln(x), L_2 = ln(L_1).
        // The L_2/L_1 correction is 0 at x = e (since L_2 = ln(1) = 0), so it doesn't
        // overshoot near the transition, but closes the gap at large x.
        let l2 = lnx.ln_p::<Approx<P>>();

        let w0_asymptotic = if const { P::POLICY.precision.le(PrecisionPolicy::Average) && V::HAS_APPROX_RCP } {
            l2.mul_adde(lnx.approx_reciprocal_p::<Approx<P>>(), lnx - l2)
        } else {
            (lnx - l2) + (l2 / lnx)
        };

        // W_{-1} asymptotic (x near 0^-): L_1 - L_2 where L_1 = ln(-x), L_2 = ln(-L_1)
        // lnx = ln(|x|) = ln(-x) since x < 0, which is negative for small |x|.
        // -lnx is positive, so (-lnx).ln() = ln(-ln(-x)) = L_2.
        let wm1_asymptotic = lnx - (-lnx).ln_p::<Approx<P>>();

        // Select initial guesses
        let near_branch = x.cmp_lt(thermite::const_splat!(f32: -0.1));
        let large = x.cmp_gt(Self::E);

        let mut w0 = near_branch.select(w0_branch, large.select(w0_asymptotic, w0_mid));

        let near_branch_m1 = x.cmp_lt(thermite::const_splat!(f32: -0.25));
        let mut wm1 = near_branch_m1.select(wm1_branch, wm1_asymptotic);

        // --- Interleaved Halley iterations ---
        #[inline(always)]
        fn halley_step<P: Policy, W>(w: W, x: W) -> W
        where
            W: FloatVectorWithBits<Element = f32> + SpecializedTranscendentalMath<f32>,
        {
            // Use exp(-w) to avoid overflow/underflow in e^w for extreme w.
            // g = w - x*e^{-w} = f*e^{-w}, d = (w^2+2w+2) + (w+2)*x*e^{-w}
            // g and d are both single FMAs off enw, independent of each other.
            let enw = (-w).exp_p::<P>();

            let wp1 = w + W::ONE;
            let q = wp1.mul_adde(wp1, W::ONE); // (w+1)^2 + 1 = w^2 + 2w + 2
            // `x * e^{-w}` first, never `(w+2) * x`: the latter overflows for x above
            // MAX/(w+2) (about 4e36 in f32), and an infinite `d` turns every step into a
            // no-op, so the function returns its `Worst`-precision seed (7500 ulp at
            // x = 3.4e38, see `tests/audit_ulps.rs`). `x e^{-w}` is about `w`, so nothing
            // here can overflow.
            let xe = x * enw;
            let g = x.nmul_adde(enw, w); // w - x*e^{-w}, one rounding, and not a bare `-`
            let d = wp1.mul_adde(xe, xe) + q; // (w+2)*x*e^{-w} + (w^2+2w+2)
            (wp1 + wp1).nmul_adde(g / d, w)
        }

        #[rustfmt::skip]
        let num_iters = if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } { 2 } else { 1 };

        // warmup iteration with the looser precision to get close enough
        // for the main iterations to converge in the target precision
        w0 = halley_step::<Approx<P>, Self>(w0, x);
        wm1 = halley_step::<Approx<P>, Self>(wm1, x);

        let mut _iter = 0usize;
        while _iter < num_iters {
            _iter += 1;
            // don't need to check overflow within these since it should be well-defined for
            // all intermediate values, and the final check will catch any issues.
            w0 = halley_step::<CheckOverflow<P, false>, Self>(w0, x);
            wm1 = halley_step::<CheckOverflow<P, false>, Self>(wm1, x);
        }

        // --- Edge cases ---
        if const { P::POLICY.precision.ge(PrecisionPolicy::Average) } {
            let x_is_zero = x.is_zero();

            // At x = -1/e, both W_0 and W_{-1} = -1
            w0 = x.cmp_eq(Self::FRAC_NEG_1_E).select(Self::NEG_ONE, w0);
            // The approximation already handles W_0(0) = 0 well,
            // but set it explicitly to be safe.
            w0 = w0.nz(x_is_zero); // W_0(0) = 0

            wm1 = x.cmp_eq(Self::FRAC_NEG_1_E).select(Self::NEG_ONE, wm1);
            wm1 = x_is_zero.select(Self::NEG_INFINITY, wm1); // W_{-1}(0) = -inf
        }

        if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve) } {
            // for subnormal inputs, W_0(x) ≈ x
            w0 = x.is_subnormal().select(x, w0);

            // NOTE: Somehow wm1 handles denormals fine on its own,
            // at least to the accuracy of the reference crate,
            // so we don't actually need this.
            //
            // wm1 = is_subnormal.select(wm1_asymptotic, wm1);
        }

        if const { P::POLICY.check_overflow } {
            let in_domain = x.cmp_ge(Self::FRAC_NEG_1_E);

            // W_0 is undefined for x < -1/e, +inf -> +inf
            w0 = in_domain.select(w0, Self::NAN);
            w0 = x.cmp_eq(Self::INFINITY).select(Self::INFINITY, w0);

            // W_{-1} is only defined for -1/e <= x < 0
            wm1 = in_domain.select(wm1, Self::NAN);
            wm1 = x.cmp_gt(Self::ZERO).select(Self::NAN, wm1);
        }

        (w0, wm1)
    }

    #[inline(always)]
    #[allow(const_item_mutation)]
    fn erf<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::erff);
        }

        erf_f_internal::<Self, P, false, false>(self, &mut V::EMPTY)
    }

    #[inline(always)]
    #[allow(const_item_mutation)]
    fn erfc<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::erfcf);
        }

        erf_f_internal::<Self, P, true, false>(self, &mut V::EMPTY)
    }

    #[inline(always)]
    fn erfcx<P: Policy>(self) -> Self {
        // No libm counterpart at any tier. `erfcx` is not in the C library, and
        // `exp(x*x) * erfcf(x)` is exactly the form that overflows.
        super::generic::erfcx::erfcx_internal::<Self, f32, P>(self)
    }

    #[inline(always)]
    fn logistic_sigmoid<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, |x| (1.0 / (1.0 + libm::exp(-(x as f64)))) as f32);
        }

        if const { P::POLICY.precision.gt(PrecisionPolicy::Average) } {
            let is_pos = self.is_positive();
            let x = self.neg_c(is_pos); // conditionally negate if positive
            let e = x.exp_p::<P>();

            let n = is_pos.select(Self::ONE, e);
            let d = Self::ONE + e;

            return n / d;
        }

        (Self::ONE + (-self).exp_p::<P>()).approx_reciprocal_p::<ExtraPrecision<P>>()
    }

    // This ended up being a bust, but I'll keep it around anyway.
    // #[inline(always)]
    // fn sigmoid<P: Policy>(self) -> Self {
    //     if const { P::POLICY.precision.ge(PrecisionPolicy::Average) } {
    //         Self::ONE / (Self::ONE + (-self).exp_p::<P>())
    //     } else {
    //         let (r, d) = const {
    //             match P::POLICY.precision {
    //                 PrecisionPolicy::Worst => (8, -1.0 / (1 << 8) as f32),
    //                 PrecisionPolicy::Medium => (12, -1.0 / (1 << 12) as f32),
    //                 _ => (0, 0.0), // not used since Average and above use the other method
    //             }
    //         };

    //         let mut base = self.mul_adde(Self::splat(d), Self::ONE);

    //         for _ in 0..(r - 1) {
    //             base *= base;
    //         }

    //         base.mul_adde(base, Self::ONE).approx_reciprocal_p::<P>()
    //     }
    // }

    #[inline(always)]
    fn lgamma<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::lgammaf);
        }

        Self::lgamma_r::<P>(self).0
    }

    #[inline(always)]
    fn tgamma<P: Policy>(self) -> Self {
        if const { is_reference::<P>() } {
            return map1(self, libm::tgammaf);
        }

        let z = self;

        if const { P::POLICY.precision.lt(PrecisionPolicy::Average) } {
            // We have a good lgamma approximation, so use it for tgamma on lower precisions.
            let (lgamma, sign) = z.lgamma_r_p::<P>();

            // use min(P + 1, Average) precision here. We want decent precision,
            // but not more than average.
            return lgamma.exp_p::<ExtraPrecision<P>>() * sign;
        }

        // 36 is the largest integer whose factorial is finite in f32.
        generic::gamma::tgamma_impl::<P, _, _, _>(
            z,
            &crate::tables::gamma::LANCZOS_F32,
            36.0,
            crate::tables::gamma::LN_MAX_F32,
        )
    }

    #[inline(always)]
    fn trigamma<P: Policy>(self) -> Self {
        generic::trigamma::trigamma_impl::<P, _, _>(self, &crate::tables::gamma::TRIGAMMA_F32)
    }

    #[inline(always)]
    fn polygamma<P: Policy>(self, n: u32) -> Self {
        generic::polygamma::polygamma_impl::<P, _, _>(self, n)
    }

    #[inline(always)]
    fn digamma<P: Policy>(self) -> Self {
        generic::digamma::digamma_impl::<P, _, _, _, _, _, _>(self, &crate::tables::gamma::DIGAMMA_F32)
    }

    #[inline(always)]
    fn beta<P: Policy>(a: Self, b: Self) -> Self {
        if const { is_reference::<P>() } {
            return map2(a, b, |a, b| {
                let (a, b) = (a as f64, b as f64);
                let (la, sa) = libm::lgamma_r(a);
                let (lb, sb) = libm::lgamma_r(b);
                let (lab, sab) = libm::lgamma_r(a + b);
                (libm::exp(la + lb - lab) * ((sa * sb * sab) as f64)) as f32
            });
        }

        generic::gamma::beta_impl::<P, _, _, _>(a, b, &crate::tables::gamma::LANCZOS_F32)
    }

    #[inline(always)]
    fn expint_n<P: Policy, const N: usize>(self) -> Self {
        generic::expint::expint_double_n::<P, f32, Self, N>(self)
    }

    #[inline(always)]
    fn expint_primal_n<P: Policy, const N: usize>(self) -> (Self, Self) {
        generic::expint::expint_double_primal_n::<P, f32, Self, N>(self)
    }

    #[inline(always)]
    fn phi_n<P: Policy, const N: usize>(self) -> Self {
        // Fixed series length for f32: truncation gets at most 1/32 of the tier's ulp
        // budget, which at `Best` and above is under one ulp.
        let terms = const {
            let needed = super::generic::phi::phi_series_terms(
                N,
                f32::EPSILON as f64 * P::POLICY.precision.tolerance() as f64 / 32.0,
            );
            if needed < P::POLICY.max_iterations {
                needed
            } else {
                P::POLICY.max_iterations
            }
        };
        super::generic::phi::phi_internal_n::<Self, f32, P, N, false>(self, terms)
    }

    #[inline(always)]
    fn expint<P: Policy>(self, n: u32) -> Self {
        generic::expint::expint_double::<P, f32, Self>(self, n)
    }

    #[inline(always)]
    fn expint_primal<P: Policy>(self, n: u32) -> (Self, Self) {
        generic::expint::expint_double_primal::<P, f32, Self>(self, n)
    }

    #[inline(always)]
    fn phi<P: Policy>(self, n: u32) -> Self {
        // Precomputed per policy, as for f64.
        const EPS_SCALE: f64 = 1.0 / 32.0;
        let table = const {
            super::generic::phi::phi_terms_table(
                f32::EPSILON as f64 * P::POLICY.precision.tolerance() as f64 * EPS_SCALE,
                P::POLICY.max_iterations,
            )
        };
        let terms = match table.get(n as usize) {
            Some(&t) => t,
            None => {
                let needed = super::generic::phi::phi_series_terms(
                    n as usize,
                    f32::EPSILON as f64 * P::POLICY.precision.tolerance() as f64 * EPS_SCALE,
                );
                if needed < P::POLICY.max_iterations {
                    needed
                } else {
                    P::POLICY.max_iterations
                }
            }
        };
        super::generic::phi::phi_internal::<Self, f32, P, false>(self, n, terms)
    }
}

impl<V: FloatVectorWithBits<Element = f32>> SpecializedRealSpecialMath<f32> for V
where
    V: TranscendentalMathWithPolicy<Element = f32>,
    V: SpecializedTranscendentalMath<f32>,
    // Pins the projection: a type parameter's `Primal` will not normalize through
    // the blanket impl on its own, and the table signatures need `Primal = Self`.
    V: thermite::math::PrimalProjection<Primal = V>,
{
    #[inline(always)]
    fn fresnel<P: Policy>(self) -> (Self, Self) {
        use crate::tables::fresnel as t;
        generic::fresnel::fresnel_with::<P, _, _, _, _, _, _>(
            self,
            t::X0_F32,
            t::MAP_F32,
            t::CUTOFF_F32,
            &t::CHEB_C_F32,
            &t::CHEB_S_F32,
            &t::AUX_P_F32,
            &t::AUX_Q_F32,
        )
    }

    #[inline(always)]
    fn sici<P: Policy>(self) -> (Self, Self) {
        use crate::tables::sici as t;
        generic::sici::sici_with::<P, _, _, _, _, _, _>(
            self,
            t::X0_F32,
            t::MAP_F32,
            t::CUTOFF_F32,
            &t::CHEB_SI_F32,
            &t::CHEB_CIN_F32,
            &t::AUX_P_F32,
            &t::AUX_Q_F32,
        )
    }

    // --- Spherical harmonics: the compile-time-table fast paths ---
    //
    // A concrete `f32`/`f64` element has a `ShConsts` table, which the generic
    // defaults cannot assume. Both overrides are guarded by `L <= MAX_SH_DEGREE`,
    // the extent of the stamped ladder, and fall back to the generic body above it.
    // A statically-false `if const` arm is dropped before monomorphization, so the
    // out-of-range table is never built.

    #[inline(always)]
    fn spherical_harmonics<P: Policy, const L: usize, const N: usize, const CS: bool>(
        x: Self,
        y: Self,
        z: Self,
        out: &mut [Self; N],
    ) {
        // Fully unrolled, constants folded into the instruction stream: no table is
        // materialized at all, so there is nothing to hoist out of a loop. Above
        // MAX_SH_DEGREE the kernel routes itself to the general path.
        sh_impl::<P, f32, Self, L, N, CS>(x, y, z, out);
    }

    #[inline(always)]
    fn spherical_harmonics_table<P: Policy, const L: usize, const N: usize, const CS: bool>(
        table: &mut ShTable<Self, N>,
    ) {
        if const { L <= MAX_SH_DEGREE } {
            // Every coefficient is already a compile-time constant of the right
            // phase, so building the runtime table is a splat per entry, with none of
            // the sqrt/divide work the generic default does.
            let src = &<f32 as ShConsts<L, N, CS>>::TABLE;

            let mut i = 0;
            while i < N {
                table.qmm[i] = Self::splat(src.qmm[i]);
                table.em[i] = Self::splat(src.em[i]);
                table.a[i] = Self::splat(src.a[i]);
                table.nb[i] = Self::splat(src.nb[i]);
                table.f[i] = Self::splat(src.f[i]);
                table.mf[i] = Self::splat(src.mf[i]);
                i += 1;
            }
        } else {
            sh_table_impl::<Self, L, N, CS>(table);
        }
    }

    #[inline(always)]
    fn bessel_i_ratio<P: Policy>(self, nu: Self) -> Self {
        generic::bessel::ratio::bessel_i_ratio_impl::<P, f32, Self>(self, nu)
    }

    #[inline(always)]
    fn inv_bessel_i_ratio<P: Policy>(self, nu: Self) -> Self {
        generic::bessel::ratio::inv_bessel_i_ratio_impl::<P, f32, Self>(self, nu)
    }

    #[inline(always)]
    fn bessel_i_ratio_1m<P: Policy>(self, nu: Self) -> Self {
        generic::bessel::ratio::bessel_i_ratio_1m_impl::<P, f32, Self>(self, nu)
    }

    #[inline(always)]
    fn inv_bessel_i_ratio_1m<P: Policy>(self, nu: Self) -> Self {
        generic::bessel::ratio::inv_bessel_i_ratio_1m_impl::<P, f32, Self>(self, nu)
    }

    #[inline(always)]
    fn erfinv<P: Policy>(self) -> Self {
        let x = self.flush_denormals_p::<P>();

        // 1 - x^2 factored: `1 - |x|` is exact near 1, where a rounded x^2 is not. The tail
        // polynomial covers w up to -ln(1 - nextbelow(1)^2) ~ 15.9, the whole f32 range.
        let w = -((V::ONE - x) * (V::ONE + x)).ln_p::<P>();

        let ge5 = w.cmp_ge(thermite::const_splat!(f32: 5.0));

        let w0 = w - thermite::const_splat!(f32: 2.5);
        let mut p0 = w0.poly_rev_p::<P, _>(&[
            2.81022636e-08,
            3.43273939e-07,
            -3.5233877e-06,
            -4.39150654e-06,
            0.00021858087,
            -0.00125372503,
            -0.00417768164,
            0.246640727,
            1.50140941,
        ]);

        if const { P::POLICY.avoid_branching } || thermite::unlikely(ge5.any()) {
            let w1 = w.sqrt() - thermite::const_splat!(f32: 3.0);
            let p1 = w1.poly_rev_p::<P, _>(&[
                -0.000200214257,
                0.000100950558,
                0.00134934322,
                -0.00367342844,
                0.00573950773,
                -0.0076224613,
                0.00943887047,
                1.00167406,
                2.83297682,
            ]);

            p0 = ge5.select(p1, p0);
        }

        if const { P::POLICY.check_overflow } {
            // |x| = 1 is w = inf, where the polynomial is inf - inf. |x| > 1 is already NaN.
            x.abs().cmp_eq(V::ONE).select(V::INFINITY.copysign(x), p0 * x)
        } else {
            p0 * x
        }
    }

    /// Acklam's two-branch _shape_, with coefficients fitted for f32 rather than his.
    ///
    /// The branch structure and breakpoint are Peter John Acklam's:
    /// <https://web.archive.org/web/20151030215612/http://home.online.no/~pjacklam/notes/invnorm/>
    ///
    /// The numbers are not. Acklam published his as a _seed_ for a double-precision
    /// refinement step, but this path performs no refinement (`REFINE = false`), so
    /// they would be the final answer here. Both sets measured on one grid, in f32
    /// Horner arithmetic:
    ///
    /// | branch | Acklam | this fit |
    /// |---|---|---|
    /// | central | 845 ulp | **119 ulp** |
    /// | tail | 3.8 ulp | 3.6 ulp |
    ///
    /// The improvement is in the central branch, about 7x. **Acklam's tail was already
    /// accurate**, and this fit matches it rather than beating it. Both tables are still
    /// shorter than his, since the tail reaches equal accuracy with fewer coefficients.
    ///
    /// `tests/special_vs_libm.rs::probit_f32_matches_the_refined_f64_path` grades
    /// this against the refined f64 path at both precision levels.
    ///
    /// | | central | tail | reflected (`p > 0.5`) |
    /// |---|---|---|---|
    /// | Average | 78 ulp | 2.8 ulp | 95 ulp |
    /// | Best | 70 ulp | 2.6 ulp | 64 ulp |
    ///
    /// Average is worse because the two levels do not evaluate the polynomial the
    /// same way, and one table has to serve both.
    ///
    /// The reflected column is a _separate_ bucket on purpose. The kernel folds
    /// with `p.min(1 - p)`, a subtraction that throws away information before any
    /// polynomial runs: at `p = 0.974` the f32 `1 - p` is already off by 2.3e-6
    /// relative, and probit's slope multiplies it. No choice of coefficients changes
    /// that number, so grading the folded half together with the direct half would
    /// attribute the fold's error to the table.
    ///
    /// Regenerate with `python/recipes/probit_f32.py`.
    ///
    /// # Do not raise these degrees
    ///
    /// It makes the result worse, which is not the usual direction. Modelled on the
    /// central branch, error after rounding to f32: 4/3 gives 25 ulp, 4/4 gives 67,
    /// 5/4 gives 176. (Those figures are from the fitting tool and are optimistic. It
    /// models the Horner passes but not the `q*q` and the outer `*q` around them,
    /// which is most of the gap to the 119 ulp measured above. The _trend_ is what
    /// matters.) The _real-valued_ fits improve monotonically over that range
    /// (4.6e-7 -> 5.5e-8 -> 9.3e-9). What degrades is the evaluation. Each added
    /// degree pushes the denominator closer to a root inside the interval (its
    /// minimum falls to 1.8%, then 0.9%, then 0.5% of its peak), and `f32` Horner
    /// rounding near that minimum is amplified by roughly the reciprocal of it. No
    /// choice of coefficients recovers it, because the loss is in the arithmetic and
    /// not in the numbers. There is no pole and nothing reports an error. The fit
    /// equioscillates, but f32 arithmetic cannot evaluate it to its own accuracy.
    ///
    /// If this branch ever needs to be better than 25 ulp, the lever is the
    /// _breakpoint_, not the degree: raising it to 0.05 shrinks the central interval
    /// and reaches ~6 ulp, at the cost of sending more lanes down the `ln`/`sqrt`
    /// tail branch. That is a measurable performance change and has not been made.
    fn probit<P: Policy>(self) -> Self {
        /// Central branch numerator, `probit(0.5 + q) / q` as a rational in `q^2`
        /// on `[0, 0.47575^2]`. Leading term is `sqrt(2*pi)`, the exact value of
        /// `probit'(0.5)`, which the fit tends to as `q -> 0`.
        const A: [f32; 5] = [2.5066268, -20.010782, 47.403667, -27.073889, -7.1220427];

        const B: [f32; 4] = [1.0, -9.030452, 26.069506, -23.623402];

        /// Tail branch, `-probit(exp(-q^2/2))` as a rational in
        /// `q = sqrt(-2 ln p)` on `[2.7291, 13]`. The upper limit is set by f32's
        /// smallest normal: `sqrt(-2 ln 1.175e-38) = 13.3`, so no representable
        /// input reaches past it.
        ///
        /// Unlike Acklam's, this fit is positive. It approximates the magnitude,
        /// and the caller's `copysign` supplies the sign either way.
        const C: [f32; 5] = [-2.8087683, -2.6107552, 2.4131496, 1.4275756, 0.10907997];

        const D: [f32; 4] = [1.0, 2.9155219, 1.4304243, 0.10905798];

        // No refinement: these tables are the answer, which is why they are fitted
        // for f32 rather than borrowed from a f64 seed.
        generic::probit::probit_acklam::<P, _, _, false, 5, 4, 5, 4>(self, &A, &B, &C, &D)
    }

    #[inline(always)]
    fn langevin<P: Policy>(self) -> Self {
        // The Worst/Medium tiers take the short table (see it for its error).
        if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
            generic::langevin::langevin_primal::<P, _, _, 5, false>(self, &LANGEVIN_SMALL_F32_LO).0
        } else {
            generic::langevin::langevin_primal::<P, _, _, 8, false>(self, &LANGEVIN_SMALL_F32).0
        }
    }

    #[inline(always)]
    fn langevin_1m<P: Policy>(self) -> Self {
        // The Worst/Medium tiers take the short table (see it for its error).
        if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
            generic::langevin::langevin_primal::<P, _, _, 5, true>(self, &LANGEVIN_SMALL_F32_LO).0
        } else {
            generic::langevin::langevin_primal::<P, _, _, 8, true>(self, &LANGEVIN_SMALL_F32).0
        }
    }

    // f32 refines with Newton (see the kernel docs).
    #[inline(always)]
    fn inv_langevin<P: Policy>(self) -> Self {
        generic::langevin::inv_langevin::<P, _, _, 8, 5, false, false>(self, &LANGEVIN_SMALL_F32, &LANGEVIN_SEED_F32)
    }

    #[inline(always)]
    fn inv_langevin_1m<P: Policy>(self) -> Self {
        generic::langevin::inv_langevin::<P, _, _, 8, 5, false, true>(self, &LANGEVIN_SMALL_F32, &LANGEVIN_SEED_F32)
    }

    #[inline(always)]
    fn lgamma_r<P: Policy>(self) -> (Self, Self) {
        if const { is_reference::<P>() } {
            return map1x2(self, |x| {
                let (v, s) = libm::lgammaf_r(x);
                (v, s as f32)
            });
        }

        let z = self.flush_denormals_p::<P>();
        let mut signum = Self::ONE;

        let reflect = z.is_negative();

        // `Average` and above take the Lanczos path below. This arm is the cheap tier: two
        // approximations of lgamma(x+1), split at the point where their error curves cross.
        if const { P::POLICY.precision.le(PrecisionPolicy::Medium) } {
            let x = reflect.select(Self::ONE - z, z);
            let w = Self::ONE / x; // try to get this dispatched early since division is so slow

            // Below the crossover, a degree-12 minimax polynomial (mpmath `chebyfit` of
            // lgamma(x+1) over [0, 4]).
            //
            // Plain polynomial rather than a rational: on a bounded interval with no poles,
            // lgamma(x+1) is analytic and a rational buys nothing, while the divide sits on the
            // critical path and does not pipeline. This is 13 coefficients against a [7/9]
            // rational's 18 plus that divide.
            //
            // Evaluated in t = 2x/C - 1 rather than in x directly. The monomial basis over a wide
            // interval is badly conditioned, and fails silently: fitting in x gives
            // reasonable-looking coefficients whose exact-arithmetic error is fine, but rounding
            // them to f32 cost four orders of magnitude (1.9e-8 -> 2.0e-4 at degree 16) because
            // x^k amplifies each rounding error, and x^16 reaches 4.3e9 over this interval. Mapping
            // to [-1, 1] bounds every power by one and the loss disappears.
            //
            // C = 4 puts the scale at exactly 0.5, so the mapping is a single exact FMA. The
            // error-balanced crossover is nearer 3.83, but the difference is one f32 ulp against
            // this tier's 10000-ulp budget and not worth an inexact constant.
            let t = x.mul_adde(Self::HALF, Self::NEG_ONE);

            let mut y = t.poly_p::<P, _>(&[
                6.931471825e-01,
                1.845574498e+00,
                7.898645401e-01,
                -2.056447715e-01,
                7.939288765e-02,
                -3.510471061e-02,
                1.755452715e-02,
                -1.377308462e-02,
                7.950476371e-03,
                2.705342602e-03,
                -1.809931011e-03,
                -4.729579668e-03,
                2.926796675e-03,
            ]);

            // Above the crossover, Stirling's series, written for lgamma(x+1) so it drops into
            // the same slot:
            //
            //   lgamma(x+1) = (x + 1/2) ln(x) - x + ln(2pi)/2 + 1/(12x) - 1/(360x^3) + ...
            //
            // Its coefficients are the Bernoulli terms B_2n/(2n(2n-1)), exact rationals rather
            // than a fit. No polynomial can take its place out here: lgamma(x) ~ x ln(x) is not
            // rational, so a Pade approximant decays away from its expansion point and
            // eventually changes sign, returning -17690 at x = 300 where the answer is 1409.
            //
            // Nor can Stirling take over the small end. Its series is asymptotic, not convergent:
            // at x = 0.5 it is 1.6% off, at x = 0.1 it returns the wrong sign, and adding terms
            // there makes it worse rather than better. Reaching small arguments would need the
            // recurrence shift lgamma(x) = lgamma(x+N) - ln(x(x+1)...(x+N-1)), whose second
            // logarithm on the common path is the cost this whole arm exists to avoid.
            //
            // Cost here is one reciprocal and three FMAs: the ln(x) is the one this path already
            // computes below for the lgamma(x+1) -> lgamma(x) offset.
            // The crossover sits near where the two error curves meet, located by bisection
            // against an mpmath reference: the polynomial holds 1.22e-6 over [0, 4] and Stirling
            // 7.4e-7 from there up, so neither arm is stretched. That is 5 and 3 f32 ulp
            // respectively, against this tier's 10000-ulp budget.
            let big = x.cmp_ge(thermite::const_splat!(f32: 4.0));

            // Both arms approximate lgamma(x+1), so the result carries an offset of ln(x). When
            // reflected the offset is ln(|sin(pi z)| / x) instead. Folding that division into the
            // logarithm's argument rather than taking two logarithms and subtracting is what
            // keeps this path to a single `ln` in every ordinary case.
            let mut e = x;

            // reflection for negative values
            if const { P::POLICY.avoid_branching } || thermite::unlikely(reflect.any()) {
                let pix = (z * Self::PI).sin_p::<P>();

                signum |= reflect.select(pix.signed_zero(), signum);

                e = reflect.select(pix.abs() / x, x);
            }

            let ln_e = e.ln_p::<P>();

            // Stirling wants ln(x) on its own. Away from the reflection that *is* `ln_e`, so it
            // costs nothing. Only a lane that is both reflected and above the crossover needs a
            // second logarithm, because there the two arguments differ and no
            // rearrangement merges them: the reflection needs ln|sin(pi z)| and Stirling needs
            // ln(x), which are independent transcendentals. Those lanes are large negative
            // arguments, so the extra `ln` sits behind a doubly-unlikely guard.
            let mut lnx = ln_e;

            if const { P::POLICY.avoid_branching } || thermite::unlikely((reflect & big).any()) {
                lnx = reflect.select(x.ln_p::<P>(), ln_e);
            }

            let c = (w * w).mul_adde(
                thermite::const_splat!(f32: -1.0 / 360.0),
                thermite::const_splat!(f32: 1.0 / 12.0),
            );
            let stirling = (x + Self::HALF).mul_adde(lnx, w.mul_adde(c, Self::FRAC_LN_TAU_2 - x));

            y = big.select(stirling, y);
            y = reflect.select(Self::LN_PI - y, y);
            y -= ln_e;

            if const { P::POLICY.check_overflow } {
                // Stirling's `(x + 1/2) ln(x) - x` is inf - inf at an infinite argument, and
                // the arm is selected there since inf >= the crossover. lgamma diverges at
                // both ends (the negative side reaches this through the reflection, whose
                // `x = 1 - z` is likewise infinite), so both map to +inf.
                y = z.is_infinite().select(Self::INFINITY, y);
            }

            return (y, signum);
        }

        generic::gamma::lgamma_r_impl::<P, _, _, _>(z, &crate::tables::gamma::LANCZOS_F32)
    }

    #[inline(always)]
    fn gelu<P: Policy>(self, alpha: Self) -> Self {
        if const { is_reference::<P>() } {
            return map2(self, alpha, |x, a| {
                let (x, a) = (x as f64, a as f64);
                (0.5 * x * libm::erfc(-a * x * core::f64::consts::FRAC_1_SQRT_2)) as f32
            });
        }

        let x = self;

        // GELU(x) = 0.5 * x * (1 + erf(ax / sqrt(2))) = 0.5 * x * erfc(-ax / sqrt(2))
        if const { P::POLICY.precision.ge(PrecisionPolicy::Best) } {
            // The argument `u = -a x / sqrt2` rounds three times (the product, the
            // constant, the scale), and `erfc'/erfc = -2u`, so on the left each of those
            // is `2u` ulps of the result: 18 measured at u = 3.9 (`tests/audit_ulps.rs`).
            // The kernel hands back `e^{-u^2}` anyway, so the residual `du` of the
            // argument is folded in through the derivative:
            //   erfc(u + du) = erfc(u) - (2/sqrt pi) e^{-u^2} du.
            const C_LO: f32 = 1.21016175e-08; // 1/sqrt2 minus its f32 rounding
            let (ax, ax_lo) = alpha.two_prod(x);
            let (u, u_lo) = ax.two_prod(-Self::FRAC_1_SQRT_2);
            let du = ax.mul_adde(-Self::splat(C_LO), ax_lo.mul_adde(-Self::FRAC_1_SQRT_2, u_lo));

            let mut exp_neg_u2 = Self::EMPTY;
            let c = erf_f_internal::<V, P, true, true>(u, &mut exp_neg_u2);
            let c = (exp_neg_u2 * du).nmul_adde(Self::FRAC_2_SQRT_PI, c);

            return (x * Self::HALF) * c;
        }

        let alpha_x = alpha * x;

        // O = false: skip the exp(-ax^2) byproduct that only the derivative needs.
        let mut unused = Self::EMPTY;
        let c = erf_f_internal::<V, P, true, false>(alpha_x * -Self::FRAC_1_SQRT_2, &mut unused);

        (x * Self::HALF) * c
    }
}

impl<V: FloatVectorWithBits<Element = f32>> SpecializedRealPrimalMath<f32> for V
where
    V: thermite::math::PrimalProjection<Primal = V>,
{
    #[inline(always)]
    fn langevin_d<P: Policy>(self) -> (Self, Self) {
        generic::langevin::langevin_primal::<P, _, _, 8, false>(self, &LANGEVIN_SMALL_F32)
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn spherical_harmonics_d<P: Policy, const L: usize, const N: usize, const CS: bool>(
        x: Self,
        y: Self,
        z: Self,
        out: &mut [Self; N],
        ddx: &mut [Self; N],
        ddy: &mut [Self; N],
        ddz: &mut [Self; N],
    ) {
        sh_d_impl::<P, f32, Self, L, N, CS>(x, y, z, out, ddx, ddy, ddz);
    }

    #[inline(always)]
    fn gelu_d<P: Policy>(self, alpha: Self) -> (Self, Self) {
        let x = self;

        let alpha_x = alpha * x;

        // 0.5 * x * erfc(-ax / sqrt(2))
        let mut exp_neg_ax2 = Self::EMPTY;
        let c = erf_f_internal::<V, P, true, true>(alpha_x * -Self::FRAC_1_SQRT_2, &mut exp_neg_ax2);

        let half_c = c * Self::HALF; // 0.5 * (1 + erf(ax/sqrt(2)))
        let alpha_x_scaled = x.scale(FloatConsts::FRAC_1_SQRT_TAU);

        let y = x * half_c;
        let dy = if const { matches!(V::HAS_NATIVE_FMA, thermite::tribool::True) } {
            alpha_x_scaled.mul_add(exp_neg_ax2, half_c)
        } else {
            half_c + alpha_x_scaled * exp_neg_ax2
        };

        (y, dy)
    }
}

/// Every default applies: `expint` on the real line is what they were written for.
impl<V: FloatVectorWithBits<Element = f32>> super::ExpIntDetails<f32, V> for V {}

#[allow(clippy::approx_constant)]
#[inline(always)]
fn erf_f_internal<V: FloatVectorWithBits<Element = f32>, P: Policy, const C: bool, const O: bool>(
    x0: V,
    out_exp_neg_x2: &mut V,
) -> V {
    // Extract the sign bit once. abs(x0) = x0 ^ sign, and sign is reused
    // for the final operation in every branch, avoiding a redundant bitand.
    let sign = x0.signed_zero();
    let x = (x0 ^ sign).flush_denormals_p::<P>();

    // NOTE: For GPUs, exp is usually free, so these approximations are actually more expensive
    // than just using exp, but for CPUs they can be much faster, and the precision is still decent for many use cases.
    if const {
        matches!(P::POLICY.precision, PrecisionPolicy::Worst | PrecisionPolicy::Medium if !V::NATIVE_CAP.has(NativeCapability::EXP))
    } {
        // The polynomials below are sensitive to large inputs, so `x` is clamped to keep `t^n`
        // finite: `t` overflows float32 past x = 90 for the Worst arm's `t^4` and past x = 13.4
        // for Medium's `t^16`, and an infinite `tn` then meets `y = 1/tn` as `inf * 0 = NaN`
        // inside the Newton step below.
        //
        // **The clamp is at 11.2 rather than 4.5 because of `erfc`, not `erf`.** `erf`
        // saturates to 1.0 by x = 3.81, so for `erf` alone any clamp past that changes no
        // result. `erfc` is the opposite: it keeps falling, and a clamp at 4.5 would make it a
        // **constant** from there outward (4.31e-7 at Worst, 2.86e-10 at Medium) for a true
        // value of 2.09e-45 at x = 10. 11.2 is where `erfc` underflows float32, so the whole
        // representable range is covered, and `t^n` is still finite there (2.5e12 for Worst,
        // 1.9e31 for Medium).
        //
        // This removes the saturation. It does not make the tail _accurate_, nor can it.
        // Both arms are A&S rational forms with an **absolute** error bound (5e-4 and 3e-7 on
        // `erf`), which is already larger than `erfc` itself past x ~ 2 and x ~ 3.5
        // respectively. What changes is that the answer now decays monotonically instead of
        // sitting flat: at x = 7 the Medium arm goes from 2.9e-10 to 2.4e-20 against a true
        // 4.2e-23. An accurate tail needs `exp(-x^2)/(x sqrt(pi))`, which means an `exp`,
        // and avoiding `exp` is the purpose of this branch.
        let x = x.min(thermite::const_splat!(f32: 11.2));

        // Both use erf(x) ≈ 1 - 1/t^n for a polynomial t, and only the poly and
        // exponent differ. Worst: A&S degree-4, t^4.  Medium: A&S 7.1.27 degree-6, t^16 (3e-7).
        let tn = if const { matches!(P::POLICY.precision, PrecisionPolicy::Worst) } {
            let t = x.poly_rev_p::<P, _>(&[0.078108, 0.000972, 0.230389, 0.278393, 1.0]);

            t.powi_p::<P>(4)
        } else {
            let t = x.poly_rev_p::<P, _>(&[
                0.0000430638,
                0.0002765672,
                0.0001520143,
                0.0092705272,
                0.0422820123,
                0.0705230784,
                1.0,
            ]);

            t.powi_p::<P>(16)
        };

        if const { O } {
            // We need a relatively accurate exp(-x^2) for GELU derivative, so opt for medium precision even in worst case,
            // which is still much cheaper than a full exp.
            *out_exp_neg_x2 = (-x * x).exp_p::<MediumPrecision<CheckOverflow<P, false>>>();
        }

        // The second flag is "may we use the RAW `rcp()` estimate here". The `true` arms
        // below call it with a hand-rolled Newton step, so they inherit its
        // denormal-as-zero behaviour and `Preserve` forbids them. The `false` arms go
        // through `approx_reciprocal_p`, which is exact there.
        thermite::const_match! {
            (C, V::HAS_APPROX_RCP && !matches!(P::POLICY.denormal_behavior, DenormalBehavior::Preserve));
            (false, true) => {
                let y = tn.rcp();
                y.nmul_adde(tn.nmul_adde(y, V::TWO), V::ONE) ^ sign
            },
            (false, false) => (V::ONE - tn.approx_reciprocal_p::<ExtraPrecision<P>>()) ^ sign,
            (true, true) => {
                let y = tn.rcp();
                let k = tn.nmul_adde(y, V::TWO);

                if const { matches!(V::HAS_NATIVE_FMA, thermite::tribool::True) } {
                    sign.select_negative(y.nmul_add(k, V::TWO), y * k)
                } else {
                    let erfc_pos = y * k;
                    sign.select_negative(V::TWO - erfc_pos, erfc_pos)
                }
            },
            _ => {
                // (true, false)
                let y = tn.approx_reciprocal_p::<ExtraPrecision<P>>();
                sign.select_negative(V::TWO - y, y)
            }
        }
    }
    // higher precision policies or GPU with native exp support.
    else {
        // Past |x| = 1.8e19 (and at infinity) x^2 overflows and `exp_neg_x2 * t` is `0 * 0`
        // at best and NaN through the reciprocal at worst. erfc has underflowed by 10.1
        // and erf(4) is exactly 1, so clamping at 16 changes no finite result.
        // Compare-and-select rather than `min` so a NaN input stays NaN on every backend.
        let x = if const { P::POLICY.check_overflow } {
            let cap: V = thermite::const_splat!(f32: 16.0);
            x.cmp_gt(cap).select(cap, x)
        } else {
            x
        };

        // if ignoring denormals (and not clamping), just multiply x0 by itself to save like
        // one cycle, instead of waiting on abs(), otherwise use the denormal-flushed x value.
        // `x * x` rounds once and the exp amplifies that into `x^2` ulps of the tail (54
        // measured at x = 8.4, 87 by the f32 underflow, `tests/audit_ulps.rs`). The f64
        // kernel does the same: the exact square is `x2 + lo`, and
        // `e^{-(x2 + lo)} = e^{-x2} (1 - lo)` to first order. One fma with a hardware
        // FMA, Dekker's split at `Best` without one.
        let (x2, lo) = if const {
            matches!(V::HAS_NATIVE_FMA, thermite::tribool::True) || P::POLICY.precision.ge(PrecisionPolicy::Best)
        } {
            x.two_square()
        } else if const { matches!(P::POLICY.denormal_behavior, DenormalBehavior::Ignore) && !P::POLICY.check_overflow }
        {
            (x0 * x0, V::ZERO)
        } else {
            (x * x, V::ZERO)
        };

        let exp_neg_x2 = (-x2).exp_p::<P>();
        let exp_neg_x2 = lo.nmul_adde(exp_neg_x2, exp_neg_x2);

        // Improved A&S method from Wikipedia, max error ~2e-9
        let p1: V = thermite::const_splat!(f32: 0.406742016006509);
        let p2: V = thermite::const_splat!(f32: 0.0072279182302319);

        let t = x.mul_adde(x.mul_adde(p2, p1), V::ONE).approx_reciprocal_p::<P>();

        let m = t.poly_rev_p::<P, _>(&[
            0.0382613542530727,
            -0.393127715207728,
            1.20644903073232,
            -1.11694155120396,
            1.08680830347054,
            -0.138329314150635,
            0.316879890481381, // A1
        ]);

        if const { O } {
            *out_exp_neg_x2 = exp_neg_x2;
        }

        // NOTE: We multiply e by t here, instead of
        // t * t.poly, as this noticeably
        // improves precision at zero cost.
        let e = exp_neg_x2 * t;

        if const { C } {
            if const {
                matches!(V::HAS_NATIVE_FMA, thermite::tribool::True) && P::POLICY.precision.lt(PrecisionPolicy::Average)
            } {
                return sign.select_negative(e.nmul_add(m, V::TWO), e * m);
            }

            let mut y = e * m;

            let is_big = x.cmp_gt(V::ONE);

            if const { P::POLICY.precision.ge(PrecisionPolicy::Average) }
                && (const { P::POLICY.avoid_branching } || is_big.any())
            {
                let s = x.approx_reciprocal_p::<P>();

                let big_y = if const { P::POLICY.precision.ge(PrecisionPolicy::Reference) } {
                    // slow reference code from libm, matches nearly exactly to libm itself.
                    let r = s.poly_rev_p::<P, _>(&[
                        -4.8351919556e+02,
                        -1.0250950928e+03,
                        -6.3756646729e+02,
                        -1.6063638306e+02,
                        -1.7757955551e+01,
                        -7.9928326607e-01,
                        -9.8649431020e-03,
                    ]);

                    let b = s.poly_rev_p::<P, _>(&[
                        -2.2440952301e+01,
                        4.7452853394e+02,
                        2.5530502930e+03,
                        3.1998581543e+03,
                        1.5367296143e+03,
                        3.2579251099e+02,
                        3.0338060379e+01,
                        1.0,
                    ]);

                    let z: V = {
                        // Bit-split: zero low 13 mantissa bits so z*z is exact in f32.
                        let mut ix: V::Bits = x.into_bits();
                        ix &= thermite::const_splat!(u32: 0xffffe000);
                        ix.into_bits()
                    };

                    let a = (-z * z - thermite::const_splat!(f32: 0.5625)).exp_p::<CheckOverflow<P, false>>();
                    let b = ((z - x) * (z + x) + r / b).exp_p::<CheckOverflow<P, false>>() / x;

                    a * b
                } else {
                    // erfcx(x) = e^{x^2} erfc(x) as a degree-10 polynomial in
                    // u = 9/(4x) - 5/4, which maps x in [1, 9.3] onto [1, -1.01]. Minimax
                    // fit from `python/remez`, relative error 4.0e-8 exact. Through f32
                    // Horner against exact erfcx it measures 3.35 ulp. Probe with f32
                    // inputs: f64 probes cast to f32 read ~68 ulp, an artifact of the cast.
                    exp_neg_x2
                        * s.mul_adde(
                            thermite::const_splat!(f32: 9.0 / 4.0),
                            thermite::const_splat!(f32: -5.0 / 4.0),
                        )
                        .poly_rev_p::<P, _>(&[
                            -1.5618054e-5,
                            4.0458093e-5,
                            -2.2515735e-5,
                            -9.0049005e-5,
                            4.2946378e-4,
                            -1.1696436e-3,
                            1.6810875e-3,
                            3.0466681e-3,
                            -3.5686865e-2,
                            0.1808105,
                            0.2785601,
                        ])
                };

                y = is_big.select(big_y, y);
            }

            sign.select_negative(V::TWO - y, y)
        } else {
            let mut y = e.nmul_adde(m, V::ONE);

            if const { P::POLICY.precision.ge(PrecisionPolicy::Average) } {
                let small = if const { P::POLICY.precision.le(PrecisionPolicy::Average) } {
                    // Taylor series for erf(x)/x, faster but slightly less accurate at points
                    x * x2.poly_rev_p::<P, _>(&[
                        0.00012055332981789664251,
                        -0.00085483270234508528325,
                        0.0052239776254421878421,
                        -0.026866170645131251759,
                        0.11283791670955125739,
                        -0.37612638903183752463,
                        1.1283791670955125739,
                    ])
                } else {
                    // Pade approximate for (Erf(x)-x)/x
                    let n = x2.poly_rev_p::<P, _>(&[
                        -2.3763017452e-05,
                        -5.7702702470e-03,
                        -2.8481749818e-02,
                        -3.2504209876e-01,
                        1.2837916613e-01,
                    ]);

                    let d = x2.poly_rev_p::<P, _>(&[
                        -3.9602282413e-06,
                        1.3249473704e-04,
                        5.0813062117e-03,
                        6.5022252500e-02,
                        3.9791721106e-01,
                        1.0,
                    ]);

                    x.mul_adde(n / d, x)
                };

                y = x.cmp_lt(V::ONE).select(small, y);
            }

            y | sign
        }
    }
}

/// Order dispatch for the modified Bessel entry points. `N` is a const parameter, so the
/// `if const` collapses to one arm and the unused table is never built.
///
/// Orders 0 and 1 are closed forms. Everything above seeds from the order-0 form and walks
/// the ratio recurrence down. All three arms are selected at compile time, so a call site
/// pays for exactly one.
#[inline(always)]
fn bessel_i_dispatch<P: Policy, V, const N: i32, const SCALED: bool>(x: V) -> V
where
    V: thermite::vector::FloatVector<Element = f32> + thermite::math::TranscendentalMathWithPolicy,
{
    thermite::const_match! { N.unsigned_abs();
        0 => generic::bessel::ik::bessel_i0_impl::<P, _, _, _, _, SCALED>(x, &crate::tables::bessel::BESSEL_I0_F32),
        1 => generic::bessel::ik::bessel_i1_impl::<P, _, _, _, _, SCALED>(x, &crate::tables::bessel::BESSEL_I1_F32),
        // Orders past 1 seed from the order-0 closed form and walk the ratio recurrence down.
        _ => generic::bessel::ik::bessel_in_impl::<P, f32, _, _, _, _, N, SCALED>(x, &crate::tables::bessel::BESSEL_I0_F32),
    }
}

/// Order dispatch for the modified Bessel functions of the second kind.
///
/// Orders 0 and 1 are closed forms. Above that the recurrence runs **upward**, the opposite
/// of the `I` family and stable for exactly that reason: `K` is the dominant solution.
/// Both `K` kernels also need the `I` tables, because their small arms are
/// `P(x^2) - ln(x) I_0(x)` and `R(x^2) x + 1/x + ln(x) I_1(x)`.
#[inline(always)]
fn bessel_k_dispatch<P: Policy, V, const N: i32, const SCALED: bool>(x: V) -> V
where
    V: thermite::vector::FloatVector<Element = f32> + thermite::math::TranscendentalMathWithPolicy,
{
    use crate::tables::bessel::{BESSEL_I0_F32, BESSEL_I1_F32, BESSEL_K0_F32, BESSEL_K1_F32};
    thermite::const_match! { N.unsigned_abs();
        0 => generic::bessel::ik::bessel_k0_impl::<P, f32, _, _, _, _, _, _, _, _, SCALED>(x, &BESSEL_K0_F32, &BESSEL_I0_F32),
        1 => generic::bessel::ik::bessel_k1_impl::<P, f32, _, _, _, _, _, _, _, _, SCALED>(x, &BESSEL_K1_F32, &BESSEL_I1_F32),
        _ => {
            // The recurrence takes the two seeds, not the tables. Each closed form infers its
            // own array lengths here, at the one place that already names them concretely.
            let k0 = generic::bessel::ik::bessel_k0_impl::<P, f32, _, _, _, _, _, _, _, _, SCALED>(
                x,
                &BESSEL_K0_F32,
                &BESSEL_I0_F32,
            );
            let k1 = generic::bessel::ik::bessel_k1_impl::<P, f32, _, _, _, _, _, _, _, _, SCALED>(
                x,
                &BESSEL_K1_F32,
                &BESSEL_I1_F32,
            );
            generic::bessel::ik::bessel_kn_recur::<f32, _, N>(x, k0, k1).1
        },
    }
}

/// `(I_N, I_N prime)`, sharing the order-`N-1` value the recurrence already produces.
///
/// `I_N' = I_{N-1} - (N/x) I_N`, and at `N = 0` the second term vanishes because
/// `I_{-1} = I_1`. One formula covers every order, with the `N = 0` case written out to
/// keep `0/x` from becoming `0/0` at the origin.
///
/// Scaled adds one term: `d/dx e^{-|x|}f = e^{-|x|}(f' - sgn(x) f)`.
#[inline(always)]
fn bessel_i_deriv_dispatch<P: Policy, V, const N: i32, const SCALED: bool>(x: V) -> (V, V)
where
    V: thermite::vector::FloatVector<Element = f32> + thermite::math::TranscendentalMathWithPolicy,
{
    let (prev, v) = thermite::const_match! { N.unsigned_abs();
        0 => (
            bessel_i_dispatch::<P, V, 1, SCALED>(x),
            bessel_i_dispatch::<P, V, 0, SCALED>(x),
        ),
        1 => (
            bessel_i_dispatch::<P, V, 0, SCALED>(x),
            bessel_i_dispatch::<P, V, 1, SCALED>(x),
        ),
        _ => generic::bessel::ik::bessel_in_pair_impl::<P, f32, _, _, _, _, N, SCALED>(
            x,
            &crate::tables::bessel::BESSEL_I0_F32,
        ),
    };

    let mut d = if const { N == 0 } {
        prev
    } else {
        prev - v * (V::splat(N.unsigned_abs() as f32) / x)
    };
    if const { SCALED } {
        d -= v.copysign(x);
        let n = V::splat(N.unsigned_abs() as f32);
        d = generic::bessel::ik::scaled_i_deriv_far::<f32, V>(x, v, d, n, n);
    }
    (v, d)
}

/// `(K_N, K_N prime)`. `K_N' = -K_{N-1} - (N/x) K_N`, and `K_{-1} = K_1`.
///
/// Scaled subtracts rather than adds, since the scaling runs the other way:
/// `d/dx e^{x}f = e^{x}(f' + f)`.
#[inline(always)]
fn bessel_k_deriv_dispatch<P: Policy, V, const N: i32, const SCALED: bool>(x: V) -> (V, V)
where
    V: thermite::vector::FloatVector<Element = f32> + thermite::math::TranscendentalMathWithPolicy,
{
    let (prev, v) = thermite::const_match! { N.unsigned_abs();
        0 => (
            bessel_k_dispatch::<P, V, 1, SCALED>(x),
            bessel_k_dispatch::<P, V, 0, SCALED>(x),
        ),
        1 => (
            bessel_k_dispatch::<P, V, 0, SCALED>(x),
            bessel_k_dispatch::<P, V, 1, SCALED>(x),
        ),
        _ => {
            // The upward recurrence walks THROUGH order N-1 on its way to N, so the pair costs
            // nothing beyond returning it.
            let k0 = generic::bessel::ik::bessel_k0_impl::<P, f32, _, _, _, _, _, _, _, _, SCALED>(
                x,
                &crate::tables::bessel::BESSEL_K0_F32,
                &crate::tables::bessel::BESSEL_I0_F32,
            );
            let k1 = generic::bessel::ik::bessel_k1_impl::<P, f32, _, _, _, _, _, _, _, _, SCALED>(
                x,
                &crate::tables::bessel::BESSEL_K1_F32,
                &crate::tables::bessel::BESSEL_I1_F32,
            );
            generic::bessel::ik::bessel_kn_recur::<f32, _, N>(x, k0, k1)
        },
    };

    let mut d = if const { N == 0 } {
        -prev
    } else {
        -prev - v * (V::splat(N.unsigned_abs() as f32) / x)
    };
    if const { SCALED } {
        d += v;
        let n = V::splat(N.unsigned_abs() as f32);
        d = generic::bessel::ik::scaled_k_deriv_far::<f32, V>(x, v, d, n, n);
    }
    (v, d)
}
