//! Dumps every window on a few grids as CSV (`name,len,sampling,t,value`) for
//! `scripts/window_crosscheck.py`. Pass `precision` to evaluate under the `Precision` policy
//! instead of the default.

use std::sync::atomic::{AtomicBool, Ordering};

use thermite::math::policy::{DefaultPolicy, policies::Precision};
use thermite::backend::scalar::Scalar;
use thermite::prelude::*;
use thermite_curves::window::*;

static PRECISION: AtomicBool = AtomicBool::new(false);

type D = Vector<f64>;

macro_rules! dump {
    ($name:expr, $len:expr, $samp:expr, $ts:expr, |$span:ident| $w:expr) => {{
        let $span = $samp;
        let w = $w;
        for &t in $ts {
            let v: D = if PRECISION.load(Ordering::Relaxed) {
                w.eval::<Precision, D>(D::splat(t))
            } else {
                w.eval::<DefaultPolicy, D>(D::splat(t))
            };
            let v = v.extract::<0>();
            println!("{},{},{},{:e},{:e}", $name, $len, stringify!($samp), t, v);
        }
    }};
}

fn main() {
    PRECISION.store(std::env::args().any(|a| a == "precision"), Ordering::Relaxed);
    println!("name,len,sampling,t,value");
    for len in [16u32, 17] {
        let idx: Vec<f64> = (0..len).map(|n| n as f64).collect();
        let ts = idx.as_slice();
        let sym = Span::<f64>::discrete(len, Sampling::Symmetric);
        let cen = Span::<f64>::discrete(len, Sampling::Centered);
        let per = Span::<f64>::discrete(len, Sampling::Periodic);
        let _ = per;

        dump!("rect", len, sym, ts, |sp| Rectangular::new(sp));
        dump!("bartlett", len, sym, ts, |sp| Bartlett::new(sp));
        dump!("welch", len, sym, ts, |sp| Welch::new(sp));
        dump!("parzen", len, cen, ts, |sp| Parzen::new(sp));
        dump!("bohman", len, sym, ts, |sp| Bohman::new(sp));
        dump!("cauchy3", len, sym, ts, |sp| Cauchy::new(sp, 3.0));
        dump!("hann", len, sym, ts, |sp| Hann::new(sp));
        dump!("hann_periodic", len, per, ts, |sp| Hann::new(sp));
        dump!("hamming", len, sym, ts, |sp| CosineSum::from_table(sp, &f64::HAMMING));
        dump!("blackman", len, sym, ts, |sp| CosineSum::from_table(sp, &f64::BLACKMAN)
            .zero_edge());
        dump!("blackmanharris", len, sym, ts, |sp| CosineSum::from_table(
            sp,
            &f64::BLACKMAN_HARRIS
        ));
        dump!("nuttall", len, sym, ts, |sp| CosineSum::from_table(sp, &f64::NUTTALL4C));
        dump!("flattop", len, sym, ts, |sp| CosineSum::from_table(sp, &f64::FLATTOP));
        dump!("hft248d", len, sym, ts, |sp| CosineSum::from_table(sp, &f64::HFT248D)
            .zero_edge());
        dump!("taylor", len, cen, ts, |sp| CosineSum::<f64, 4>::taylor::<Scalar>(sp, 30.0));
        dump!("powercos3", len, sym, ts, |sp| PowerCosine::new(sp, 3.0));
        dump!("barthann", len, sym, ts, |sp| BartlettHann::new(sp));
        dump!("tukey05", len, sym, ts, |sp| Tukey::new(sp, 0.5));
        dump!("vorbis", len, cen, ts, |sp| Vorbis::new(sp));
        dump!("lanczos", len, sym, ts, |sp| Lanczos::new(sp));
        dump!("gaussian3", len, sym, ts, |sp| Gaussian::new(sp, 3.0));
        dump!("gengauss", len, sym, ts, |sp| GeneralizedGaussian::new(
            sp,
            4.0,
            1.5
        ));
        dump!("exponential3", len, sym, ts, |sp| Exponential::new(sp, 3.0));
        dump!("hannpoisson2", len, sym, ts, |sp| HannPoisson::new(sp, 2.0));
        dump!("planck02", len, sym, ts, |sp| PlanckTaper::new(sp, 0.2));
        dump!("acg01", len, cen, ts, |sp| ConfinedGaussian::new::<Scalar>(sp, 0.1));
        dump!("avci3", len, sym, ts, |sp| AvciNacaroglu::new::<Scalar>(sp, 3.0));
        dump!("kaiser86", len, sym, ts, |sp| Kaiser::new::<Scalar>(sp, 8.6));
        dump!("cosh2", len, sym, ts, |sp| Cosh::new::<Scalar>(sp, 2.0));
        dump!("knab2", len, sym, ts, |sp| Knab::new::<Scalar>(sp, 2.0));
        dump!("i1cosh2", len, sym, ts, |sp| I1Cosh::new::<Scalar>(sp, 2.0));
    }

    // Continuous, R = 1: a grid plus points closing on the edge.
    let mut ts: Vec<f64> = (0..=40).map(|i| -1.0 + i as f64 / 20.0).collect();
    for k in 1..=15 {
        ts.push(1.0 - 10f64.powi(-k));
    }
    let ts = ts.as_slice();
    let c = Span::<f64>::continuous(1.0);
    dump!("bartlett", 0, c, ts, |sp| Bartlett::new(sp));
    dump!("welch", 0, c, ts, |sp| Welch::new(sp));
    dump!("parzen", 0, c, ts, |sp| Parzen::new(sp));
    dump!("bohman", 0, c, ts, |sp| Bohman::new(sp));
    dump!("hann", 0, c, ts, |sp| Hann::new(sp));
    dump!("blackman", 0, c, ts, |sp| CosineSum::from_table(sp, &f64::BLACKMAN)
        .zero_edge());
    dump!("nuttall4b", 0, c, ts, |sp| CosineSum::from_table(sp, &f64::NUTTALL4B)
        .zero_edge());
    dump!("hft248d", 0, c, ts, |sp| CosineSum::from_table(sp, &f64::HFT248D)
        .zero_edge());
    // The runtime path: one-word coefficients, edge coefficients by deflation at construction.
    dump!("hft248d_rt", 0, c, ts, |sp| CosineSum::new::<Scalar>(
        sp,
        &f64::HFT248D.coeffs
    )
    .zero_edge());
    dump!("sft5f", 0, c, ts, |sp| CosineSum::from_table(sp, &f64::SFT5F));
    dump!("powercos3", 0, c, ts, |sp| PowerCosine::new(sp, 3.0));
    dump!("barthann", 0, c, ts, |sp| BartlettHann::new(sp));
    dump!("tukey05", 0, c, ts, |sp| Tukey::new(sp, 0.5));
    dump!("vorbis", 0, c, ts, |sp| Vorbis::new(sp));
    dump!("lanczos", 0, c, ts, |sp| Lanczos::new(sp));
    dump!("hannpoisson2", 0, c, ts, |sp| HannPoisson::new(sp, 2.0));
    dump!("planck02", 0, c, ts, |sp| PlanckTaper::new(sp, 0.2));
    dump!("acg01", 0, c, ts, |sp| ConfinedGaussian::new::<Scalar>(sp, 0.1));
    dump!("avci3", 0, c, ts, |sp| AvciNacaroglu::new::<Scalar>(sp, 3.0));
    dump!("kaiser86", 0, c, ts, |sp| Kaiser::new::<Scalar>(sp, 8.6));
    dump!("cosh2", 0, c, ts, |sp| Cosh::new::<Scalar>(sp, 2.0));
    dump!("knab2", 0, c, ts, |sp| Knab::new::<Scalar>(sp, 2.0));
    dump!("i1cosh2", 0, c, ts, |sp| I1Cosh::new::<Scalar>(sp, 2.0));

    // Kernels: Mitchell on R = 2 (pbrt radius 2), Lanczos-3 on R = 3.
    let ks: Vec<f64> = (0..=80).map(|i| -2.0 + i as f64 / 20.0).collect();
    let m = Span::<f64>::continuous(2.0);
    dump!("mitchell", 0, m, ks.as_slice(), |sp| MitchellNetravali::new::<Scalar>(
        sp,
        1.0 / 3.0,
        1.0 / 3.0
    ));
    dump!("catmullrom", 0, m, ks.as_slice(), |sp| MitchellNetravali::new::<Scalar>(
        sp,
        0.0,
        0.5
    ));
    let ls: Vec<f64> = (0..=120).map(|i| -3.0 + i as f64 / 20.0).collect();
    let l = Span::<f64>::continuous(3.0);
    dump!("lanczos3k", 0, l, ls.as_slice(), |sp| LanczosKernel::new(sp, 3.0));
}
