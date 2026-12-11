//! Dumps window cell integrals as CSV (`name,R,a,b,default,precision`) for
//! `scripts/window_integral_check.py`. Integrates in a 4-lane vector with scalar ends, so
//! the nodes are spread across the lanes. Pass `lanes` for the per-lane path (vector ends).

use std::sync::atomic::{AtomicBool, Ordering};

use thermite::backend::scalar::Scalar;
use thermite::math::policy::{DefaultPolicy, Policy, policies::Precision};
use thermite::prelude::*;
use thermite_curves::window::*;

type W4 = thermite::simd::f64x4<Scalar>;

static LANES: AtomicBool = AtomicBool::new(false);

fn integral<P: Policy, S: IntoVector<W4>, W: Profile<W4, S>>(w: &W, a: f64, b: f64) -> f64 {
    if LANES.load(Ordering::Relaxed) {
        w.integral::<P, W4, W4>(W4::splat(a), W4::splat(b)).extract::<0>()
    } else {
        w.integral::<P, f64, f64>(a, b).extract::<0>()
    }
}

fn dump<S: IntoVector<W4>, W: Profile<W4, S>>(name: &str, r: f64, w: W) {
    let mut cells = vec![(-r, r)];
    for frac in [0.5, 0.125, 1.0 / 32.0] {
        for i in -16..=16 {
            let c = i as f64 / 16.0 * r;
            cells.push((c - frac * r / 2.0, c + frac * r / 2.0));
        }
    }
    for (a, b) in cells {
        let d = integral::<DefaultPolicy, S, W>(&w, a, b);
        let p = integral::<Precision, S, W>(&w, a, b);
        println!("{name},{r:e},{a:e},{b:e},{d:e},{p:e}");
    }
}

fn main() {
    LANES.store(std::env::args().any(|a| a == "lanes"), Ordering::Relaxed);
    println!("name,R,a,b,default,precision");
    let c = Span::<f64>::continuous(1.0);
    let c8 = Span::<f64>::continuous(8.0);
    dump("rect", 1.0, Rectangular::new(c));
    dump("bartlett", 1.0, Bartlett::new(c));
    dump("welch", 1.0, Welch::new(c));
    dump("parzen", 1.0, Parzen::new(c));
    dump("bohman", 1.0, Bohman::new(c));
    dump("hann", 1.0, Hann::new(c));
    dump("blackmanharris", 1.0, CosineSum::from_table(c, &f64::BLACKMAN_HARRIS));
    dump("flattop", 1.0, CosineSum::from_table(c, &f64::FLATTOP));
    dump("hft248d", 1.0, CosineSum::from_table(c, &f64::HFT248D));
    dump("taylor", 1.0, CosineSum::<f64, 4>::taylor::<Scalar>(c, 30.0));
    dump("tukey05", 1.0, Tukey::new(c, 0.5));
    dump("vorbis", 1.0, Vorbis::new(c));
    dump("lanczos", 1.0, Lanczos::new(c));
    dump("gaussian3", 8.0, Gaussian::new(c8, 3.0));
    dump("exponential3", 8.0, Exponential::new(c8, 3.0));
    dump("planck02", 1.0, PlanckTaper::new(c, 0.2));
    dump("acg01", 1.0, ConfinedGaussian::new::<Scalar>(c, 0.1));
    dump("avci3", 1.0, AvciNacaroglu::new::<Scalar>(c, 3.0));
    dump("kaiser86", 1.0, Kaiser::new::<Scalar>(c, 8.6));
    dump("knab2", 1.0, Knab::new::<Scalar>(c, 2.0));
    dump(
        "mitchell",
        2.0,
        MitchellNetravali::new::<Scalar>(Span::<f64>::continuous(2.0), 1.0 / 3.0, 1.0 / 3.0),
    );
    dump("lanczos3k", 3.0, LanczosKernel::new(Span::<f64>::continuous(3.0), 3.0));
}
