//! `erfcx` and `log_ndtr` past the range of the direct `exp(x^2) * erfc(x)`.
//!
//! That product overflows times underflows near `|x| = 26.6`, and `log_ndtr`'s left tail
//! is built on `erfcx(|x|/sqrt 2)`, so it went NaN past `x ~ -37`.
//!
//! References are mpmath at 60 digits, as `(hi, lo)` pairs.

use thermite::prelude::*;
use thermite_compensated::Compensated;
use thermite_special::{RealSpecialMath, SpecialMath};

type V = Vector<f64>;
type C = Compensated<V>;

fn c(x: f64) -> C {
    C::new(V::splat(x))
}

fn dd_err(got: C, hi: f64, lo: f64) -> f64 {
    let value = got.value.extract::<0>();
    let error = got.error.extract::<0>();

    (((value - hi) + (error - lo)) / hi.abs()).abs()
}

const ERFCX: &[(f64, f64, f64)] = &[
    (0.5, 0.6156903441929259, -2.312175868623341e-17),
    (1.9, 0.26650937366167265, 4.987639529064167e-18),
    (3.0, 0.17900115118138996, -5.4272175920200274e-18),
    (5.0, 0.11070463773306863, -1.832347493639739e-18),
    (26.0, 0.021683584850562907, -4.875152121597207e-19),
    (30.0, 0.01879588886141675, 8.878686195683187e-19),
    (100.0, 0.005641613782989433, -1.186182619499244e-19),
    (1e6, 5.641895835474742e-07, 1.0958100640939896e-23),
    (-0.5, 1.952360489182557, 9.147891185959225e-17),
    (-3.0, 16205.988853999586, 2.7157618229604436e-13),
    (-5.0, 144009798674.66104, -8.491759906941179e-07),
    (-20.0, 1.0442939379528289e+174, -6.082308365650666e+157),
];

const LOG_NDTR: &[(f64, f64, f64)] = &[
    (-5.0, -15.064998393988725, -4.245961627340212e-16),
    (-10.0, -53.23128515051247, -7.946124680398057e-16),
    (-37.0, -689.0305855768906, 5.040532605069693e-14),
    (-38.5, -745.695270290411, -5.027405503710927e-14),
    (-40.0, -804.6084420137538, 1.3635915669920955e-14),
    (-100.0, -5005.524208694205, 2.106263417239215e-13),
    (-1e4, -50000010.12927891, -2.0405582918171515e-09),
    (-1e10, -5e+19, -23.94478946314513),
];

#[test]
fn erfcx_is_finite_and_accurate() {
    for &(x, hi, lo) in ERFCX {
        let got = c(x).erfcx();
        assert!(got.value.extract::<0>().is_finite(), "erfcx({x}) is not finite");

        let err = dd_err(got, hi, lo);
        assert!(err <= 1e-28, "erfcx({x}): rel err {err:e}");
    }
}

#[test]
fn erfcx_overflows_to_infinity_on_the_left() {
    // erfcx(x) ~ 2 exp(x^2) for x << 0, past f64::MAX from x ~ -26.6.
    assert_eq!(c(-30.0).erfcx().value.extract::<0>(), f64::INFINITY);
}

#[test]
fn log_ndtr_left_tail_is_finite_and_accurate() {
    for &(x, hi, lo) in LOG_NDTR {
        let got = c(x).log_ndtr();
        assert!(got.value.extract::<0>().is_finite(), "log_ndtr({x}) is not finite");

        let err = dd_err(got, hi, lo);
        assert!(err <= 1e-28, "log_ndtr({x}): rel err {err:e}");
    }
}
