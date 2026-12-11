use rand::{Rng, SeedableRng, rngs::Xoshiro256PlusPlus};
use thermite::{element::float::FloatElementWithBits, math::TranscendentalMathWithPolicy, prelude::*};
use thermite_rng::distr::{self, RandomVector};

trait Elem: Copy + Into<f64> + num_like::FromF64 {}
impl<T: Copy + Into<f64> + num_like::FromF64> Elem for T {}

fn lanes<V: GenericVector<Element: Elem>>(v: V) -> Vec<f64> {
    let mut out = vec![V::Element::default(); V::LANES];
    v.copy_to_slice(&mut out);
    out.into_iter().map(Into::into).collect()
}

/// Mantissa bits `M` and word bits `W` of `V`.
fn mw<V: RandomVector>() -> (u32, u32) {
    (<V::Element as FloatElementWithBits>::MANTISSA_BITS, 8 * size_of::<V::Element>() as u32)
}

/// One random word per lane, as `V::Bits` and as `u64`s.
fn draw<V: RandomVector>(rng: &mut Xoshiro256PlusPlus) -> (V::Bits, Vec<u64>)
where
    <V::Bits as GenericVector>::Element: TryFrom<u64>,
{
    let (_, w) = mw::<V>();
    let mask = if w == 64 { u64::MAX } else { (1 << w) - 1 };
    let raw: Vec<u64> = (0..V::LANES).map(|_| rng.next_u64() & mask).collect();
    let elems: Vec<_> = raw.iter().map(|&x| <V::Bits as GenericVector>::Element::try_from(x).ok().unwrap()).collect();
    (V::Bits::from_slice(&elems), raw)
}

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!((got - want).abs() <= tol, "{what}: got {got:e}, want {want:e}, diff {:e}", (got - want).abs());
}

fn check<V: RandomVector + TranscendentalMathWithPolicy>()
where
    V::Element: Elem,
    <V::Bits as GenericVector>::Element: TryFrom<u64>,
{
    let (m, w) = mw::<V>();
    let eps = (2.0f64).powi(-(m as i32));
    let grid = |b: u64| (b >> (w - m)) as f64 * eps; // k * 2^-M, exact in f64
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    // Endpoints of the uniforms, from their definitions.
    let all = |x: u64| {
        let e = <V::Bits as GenericVector>::Element::try_from(x).ok().unwrap();
        V::Bits::splat(e)
    };
    let max = if w == 64 { u64::MAX } else { (1 << w) - 1 };
    assert!(lanes(distr::uniform::<V>(all(0))).iter().all(|&x| x == 0.0));
    assert!(lanes(distr::uniform::<V>(all(max))).iter().all(|&x| x == 1.0 - eps));
    assert!(lanes(distr::uniform_open0::<V>(all(0))).iter().all(|&x| x == 1.0));
    assert!(lanes(distr::uniform_open0::<V>(all(max))).iter().all(|&x| x == eps));
    assert!(lanes(distr::uniform_pm1::<V>(all(0))).iter().all(|&x| x == -1.0));
    assert!(lanes(distr::uniform_pm1::<V>(all(max))).iter().all(|&x| x == 1.0 - 2.0 * eps));

    let q = if w == 64 { 16 } else { 8 };
    let qm = (1u64 << q) - 1;
    let ih_k = (3.0 / (((qm + 1) * (qm + 1) - 1) as f64)).sqrt();

    for _ in 0..2000 {
        let (b1, r1) = draw::<V>(&mut rng);
        let (b2, r2) = draw::<V>(&mut rng);

        let u = lanes(distr::uniform::<V>(b1));
        let uo = lanes(distr::uniform_open0::<V>(b1));
        let pm = lanes(distr::uniform_pm1::<V>(b2));
        let ex = lanes(distr::exponential::<V>(b1));
        let (n0, n1) = distr::normal_pair::<V>(b1, b2);
        let (n0, n1) = (lanes(n0), lanes(n1));
        let n = lanes(distr::normal::<V>(b1, b2));
        let nf = lanes(distr::normal_fast::<V>(b1));

        for i in 0..V::LANES {
            let (k1, k2) = (grid(r1[i]), grid(r2[i]));
            assert_eq!(u[i], k1);
            assert_eq!(uo[i], 1.0 - k1);
            assert_eq!(pm[i], 2.0 * k2 - 1.0);

            let e = -(1.0 - k1).ln();
            close(ex[i], e, 4.0 * eps * e.max(eps), "exponential");

            let r = (2.0 * e).sqrt();
            let v = 2.0 * k2 - 1.0;
            let tol = 16.0 * eps * r.max(1.0);
            close(n0[i], r * (std::f64::consts::PI * v).cos(), tol, "normal_pair.0");
            close(n1[i], r * (std::f64::consts::PI * v).sin(), tol, "normal_pair.1");
            assert_eq!(n[i], n0[i]);

            let s: u64 = (0..4).map(|j| (r1[i] >> (j * q)) & qm).sum();
            close(nf[i], (s as f64 - 2.0 * qm as f64) * ih_k, 8.0 * eps * 4.0, "normal_fast");
        }
    }

    // Moments against theory, with tolerances of are 6 standard errors.
    let n = 200_000 / V::LANES;
    let mut acc = [[0.0f64; 4]; 4]; // per distribution: sum x, x^2, x^3, x^4
    let mut hits = 0usize;
    let p = V::splat(<V::Element as num_like::FromF64>::from_f64(0.3));
    for _ in 0..n {
        let (b1, _) = draw::<V>(&mut rng);
        let (b2, _) = draw::<V>(&mut rng);
        let cols = [
            lanes(distr::exponential::<V>(b1)),
            lanes(distr::normal::<V>(b1, b2)),
            lanes(distr::normal_fast::<V>(b2)),
            lanes(distr::uniform_pm1::<V>(b2)),
        ];
        for (a, c) in acc.iter_mut().zip(&cols) {
            for &x in c {
                a[0] += x;
                a[1] += x * x;
                a[2] += x * x * x;
                a[3] += x * x * x * x;
            }
        }
        hits += distr::bernoulli::<V>(b1, p).count_set();
    }
    let total = (n * V::LANES) as f64;
    let mean = |a: &[f64; 4]| a[0] / total;
    let var = |a: &[f64; 4]| a[1] / total - mean(a).powi(2);
    let se = 6.0 / total.sqrt();

    close(mean(&acc[0]), 1.0, se, "exponential mean");
    close(var(&acc[0]), 1.0, se * 8f64.sqrt(), "exponential variance");
    close(mean(&acc[1]), 0.0, se, "normal mean");
    close(var(&acc[1]), 1.0, se * 2f64.sqrt(), "normal variance");
    close(acc[1][3] / total, 3.0, se * 96f64.sqrt(), "normal fourth moment");
    close(mean(&acc[2]), 0.0, se, "normal_fast mean");
    close(var(&acc[2]), 1.0, se * 2f64.sqrt(), "normal_fast variance");
    close(mean(&acc[3]), 0.0, se, "uniform_pm1 mean");
    close(var(&acc[3]), 1.0 / 3.0, se, "uniform_pm1 variance");
    close(hits as f64 / total, 0.3, se * 0.21f64.sqrt(), "bernoulli rate");
}

/// Lognormal and Pareto against their definitions on the same bits.
fn check_derived<V: RandomVector + TranscendentalMathWithPolicy>()
where
    V::Element: Elem,
    <V::Bits as GenericVector>::Element: TryFrom<u64>,
{
    let (m, w) = mw::<V>();
    let eps = (2.0f64).powi(-(m as i32));
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let f = |x: f64| V::splat(<V::Element as num_like::FromF64>::from_f64(x));
    let (mu, sigma, scale, alpha) = (0.25, 0.5, 2.0, 3.0);
    for _ in 0..2000 {
        let (b1, r1) = draw::<V>(&mut rng);
        let (b2, _) = draw::<V>(&mut rng);
        let n = lanes(distr::normal::<V>(b1, b2));
        let ln = lanes(distr::lognormal::<V>(b1, b2, f(mu), f(sigma)));
        let pa = lanes(distr::pareto::<V>(b1, f(scale), f(alpha)));
        for i in 0..V::LANES {
            let want = (mu + sigma * n[i]).exp();
            close(ln[i], want, 16.0 * eps * want, "lognormal");
            let u = 1.0 - (r1[i] >> (w - m)) as f64 * eps;
            let want = scale * u.powf(-1.0 / alpha);
            close(pa[i], want, 16.0 * eps * want, "pareto");
        }
    }
}

/// Test-only exact f64 -> element for the parameters above (all exact in f32).
mod num_like {
    pub trait FromF64 {
        fn from_f64(x: f64) -> Self;
    }
    impl FromF64 for f32 {
        fn from_f64(x: f64) -> f32 {
            x as f32
        }
    }
    impl FromF64 for f64 {
        fn from_f64(x: f64) -> f64 {
            x
        }
    }
}

#[test]
fn scalar_backend() {
    check::<Vector<f32>>();
    check::<Vector<f64>>();
    check_derived::<Vector<f32>>();
    check_derived::<Vector<f64>>();
}

#[test]
fn native_backend() {
    thermite::dispatch_dyn!(for<S> || {
        check::<f32xN>();
        check::<f64xN>();
        check_derived::<f32xN>();
        check_derived::<f64xN>();
    });
}
