//! The lowest order that meets a specification, and the band edges to design with:
//! `scipy.signal`'s `buttord`, `cheb1ord` and `cheb2ord` for digital filters.
//!
//! With the band edges prewarped (`$t = \tan(\pi f / f_s)$`), every band type reduces to the
//! lowpass prototype through its frequency transform, and the prototype's stopband edge
//! `$\Omega_s$` ("nat") follows from the passband and stopband edges. With
//! `$G_p = 10^{r_p / 10} - 1$` and `$G_s = 10^{r_s / 10} - 1$` (both computed with `exp_m1`, so
//! small ripples keep their precision), the order is
//!
//! ```math
//! N_{\text{Butterworth}} = \left\lceil \frac{\ln(G_s / G_p)}{2 \ln \Omega_s} \right\rceil,
//! \qquad
//! N_{\text{Chebyshev}} = \left\lceil \frac{\cosh^{-1}\sqrt{G_s / G_p}}{\cosh^{-1} \Omega_s}
//! \right\rceil.
//! ```
//!
//! For a bandstop, scipy moves each passband edge toward the stopband to the point that
//! minimizes the order (a 1-D search per edge). This does the same with a golden-section
//! search on `$\Omega_s$`, which the order decreases with.

use thermite::math::ScalarMath;
use thermite::prelude::*;

use super::Band;

/// Passband and stopband edges in Hz (below half the sample rate).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Edges<E> {
    /// Passes below `pass`, stops above `stop` (`pass < stop`).
    Lowpass {
        /// Passband edge.
        pass: E,
        /// Stopband edge.
        stop: E,
    },
    /// Stops below `stop`, passes above `pass` (`stop < pass`).
    Highpass {
        /// Passband edge.
        pass: E,
        /// Stopband edge.
        stop: E,
    },
    /// Passes between the `pass` edges, stops outside the `stop` edges
    /// (`stop[0] < pass[0] < pass[1] < stop[1]`).
    Bandpass {
        /// Passband edges.
        pass: [E; 2],
        /// Stopband edges.
        stop: [E; 2],
    },
    /// Stops between the `stop` edges, passes outside the `pass` edges
    /// (`pass[0] < stop[0] < stop[1] < pass[1]`).
    Bandstop {
        /// Passband edges.
        pass: [E; 2],
        /// Stopband edges.
        stop: [E; 2],
    },
}

/// A minimum order and the band to design it at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Order<E> {
    /// The lowest order that meets the specification.
    pub order: usize,
    /// The edges to pass to the design function, in Hz.
    pub band: Band<E>,
}

/// The Butterworth order for at most `pass_db` loss in the passband and at least `stop_db`
/// attenuation in the stopband, and its natural (-3 dB) band: the passband edge loses
/// exactly `pass_db`. As `scipy.signal.buttord`.
///
/// # Panics
///
/// If the edges are out of order, `pass_db <= 0`, or `stop_db <= pass_db`.
pub fn butterworth_order<E: FloatElement + ScalarMath>(edges: Edges<E>, pass_db: E, stop_db: E, sample_rate: E) -> Order<E> {
    let spec = Spec::new(edges, pass_db, stop_db, sample_rate);
    let n = ceil_order(spec.gs_over_gp().scalar_ln() / (two::<E>() * spec.nat.scalar_ln()));
    // The prototype frequency where |H|^2 = 1 / (1 + G_p): the passband edge lands there.
    let w0 = (-(spec.gp.scalar_ln() / (two::<E>() * int::<E>(n)))).scalar_exp();
    let [p0, p1] = spec.pass;
    let band = match spec.edges {
        Edges::Lowpass { .. } => Band::Lowpass(spec.unwarp(w0 * p0)),
        Edges::Highpass { .. } => Band::Highpass(spec.unwarp(p0 / w0)),
        Edges::Bandpass { .. } => {
            // s^2 -+ w0 bw s - p0 p1 = 0 for the two -3 dB edges.
            let (lo, hi) = edge_pair(w0 * (p1 - p0), p0 * p1);
            Band::Bandpass(spec.unwarp(lo), spec.unwarp(hi))
        }
        Edges::Bandstop { .. } => {
            let (lo, hi) = edge_pair((p1 - p0) / w0, p0 * p1);
            Band::Bandstop(spec.unwarp(lo), spec.unwarp(hi))
        }
    };
    Order { order: n, band }
}

/// The Chebyshev type I order for at most `pass_db` ripple in the passband and at least
/// `stop_db` attenuation in the stopband. The band is the passband edges (the design's
/// ripple edge). As `scipy.signal.cheb1ord`.
///
/// # Panics
///
/// As [`butterworth_order`].
pub fn chebyshev1_order<E: FloatElement + ScalarMath>(edges: Edges<E>, pass_db: E, stop_db: E, sample_rate: E) -> Order<E> {
    let spec = Spec::new(edges, pass_db, stop_db, sample_rate);
    let n = ceil_order(spec.gs_over_gp().scalar_sqrt().scalar_acosh() / spec.nat.scalar_acosh());
    let [p0, p1] = spec.pass;
    let band = match spec.edges {
        Edges::Lowpass { .. } => Band::Lowpass(spec.unwarp(p0)),
        Edges::Highpass { .. } => Band::Highpass(spec.unwarp(p0)),
        Edges::Bandpass { .. } => Band::Bandpass(spec.unwarp(p0), spec.unwarp(p1)),
        Edges::Bandstop { .. } => Band::Bandstop(spec.unwarp(p0), spec.unwarp(p1)),
    };
    Order { order: n, band }
}

/// The Chebyshev type II order for at most `pass_db` loss in the passband and at least
/// `stop_db` attenuation in the stopband, and its stopband edges (where the design's
/// equiripple stopband starts), placed so the passband edge loses exactly `pass_db`. As
/// `scipy.signal.cheb2ord`.
///
/// # Panics
///
/// As [`butterworth_order`].
pub fn chebyshev2_order<E: FloatElement + ScalarMath>(edges: Edges<E>, pass_db: E, stop_db: E, sample_rate: E) -> Order<E> {
    let spec = Spec::new(edges, pass_db, stop_db, sample_rate);
    let v = spec.gs_over_gp().scalar_sqrt().scalar_acosh();
    let n = ceil_order(v / spec.nat.scalar_acosh());
    // The prototype stopband edge, relative to the passband edge at 1.
    let r = E::ONE / (v / int::<E>(n)).scalar_cosh();
    let [p0, p1] = spec.pass;
    let band = match spec.edges {
        Edges::Lowpass { .. } => Band::Lowpass(spec.unwarp(p0 / r)),
        Edges::Highpass { .. } => Band::Highpass(spec.unwarp(p0 * r)),
        Edges::Bandpass { .. } => {
            let (lo, hi) = edge_pair((p1 - p0) / r, p0 * p1);
            Band::Bandpass(spec.unwarp(lo), spec.unwarp(hi))
        }
        Edges::Bandstop { .. } => {
            let (lo, hi) = edge_pair(r * (p1 - p0), p0 * p1);
            Band::Bandstop(spec.unwarp(lo), spec.unwarp(hi))
        }
    };
    Order { order: n, band }
}

/// A specification with its edges prewarped and the prototype stopband edge found.
struct Spec<E> {
    edges: Edges<E>,
    /// Prewarped passband edges (`[p, p]` for lowpass and highpass), after the bandstop
    /// search.
    pass: [E; 2],
    /// The prototype's stopband edge (> 1).
    nat: E,
    /// `$10^{r_p / 10} - 1$`.
    gp: E,
    /// `$10^{r_s / 10} - 1$`.
    gs: E,
    sample_rate: E,
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> Spec<E> {
    #[may_panic]
    fn new(edges: Edges<E>, pass_db: E, stop_db: E, sample_rate: E) -> Self {
        assert!(pass_db > E::ZERO && stop_db > pass_db, "need 0 < pass_db < stop_db");
        let warp = |f: E| (E::PI * f / sample_rate).scalar_tan();
        let (pass, nat) = match edges {
            Edges::Lowpass { pass, stop } => {
                assert!(pass < stop, "lowpass needs pass < stop");
                let p = warp(pass);
                ([p, p], warp(stop) / p)
            }
            Edges::Highpass { pass, stop } => {
                assert!(stop < pass, "highpass needs stop < pass");
                let p = warp(pass);
                ([p, p], p / warp(stop))
            }
            Edges::Bandpass { pass, stop } => {
                assert!(stop[0] < pass[0] && pass[0] < pass[1] && pass[1] < stop[1], "bandpass edges out of order");
                let (p, s) = ([warp(pass[0]), warp(pass[1])], [warp(stop[0]), warp(stop[1])]);
                (p, bandpass_nat(p, s))
            }
            Edges::Bandstop { pass, stop } => {
                assert!(pass[0] < stop[0] && stop[0] < stop[1] && stop[1] < pass[1], "bandstop edges out of order");
                let (p, s) = ([warp(pass[0]), warp(pass[1])], [warp(stop[0]), warp(stop[1])]);
                // Move each passband edge toward the stopband where that raises nat most,
                // the lower edge first and each against the original other edge, as scipy.
                let p0 = golden_max(p[0], s[0], |x| bandstop_nat([x, p[1]], s));
                let p1 = golden_max(s[1], p[1], |x| bandstop_nat([p[0], x], s));
                let p = [p0, p1];
                (p, bandstop_nat(p, s))
            }
        };
        let tenth_ln10 = E::LN_10 / int::<E>(10);
        Self {
            edges,
            pass,
            nat,
            gp: (pass_db * tenth_ln10).scalar_exp_m1(),
            gs: (stop_db * tenth_ln10).scalar_exp_m1(),
            sample_rate,
        }
    }

    fn gs_over_gp(&self) -> E {
        self.gs / self.gp
    }

    /// Prewarped frequency back to Hz.
    fn unwarp(&self, t: E) -> E {
        t.scalar_atan() * self.sample_rate / E::PI
    }
}

/// `$\min_i |(s_i^2 - p_0 p_1) / (s_i (p_0 - p_1))|$`.
#[thermite::no_panic]
fn bandpass_nat<E: FloatElement + ScalarMath>(p: [E; 2], s: [E; 2]) -> E {
    let f = |si: E| abs((si * si - p[0] * p[1]) / (si * (p[0] - p[1])));
    let (a, b) = (f(s[0]), f(s[1]));
    if a < b { a } else { b }
}

/// `$\min_i |s_i (p_0 - p_1) / (s_i^2 - p_0 p_1)|$`.
#[thermite::no_panic]
fn bandstop_nat<E: FloatElement + ScalarMath>(p: [E; 2], s: [E; 2]) -> E {
    let f = |si: E| abs(si * (p[0] - p[1]) / (si * si - p[0] * p[1]));
    let (a, b) = (f(s[0]), f(s[1]));
    if a < b { a } else { b }
}

/// The two positive roots `$x$` of `$x^2 \mp b x - c = 0$` (`b, c > 0`), the band edges
/// symmetric in `$\log$` about `$\sqrt c$`: `$x = \sqrt{b^2 / 4 + c} \mp b / 2$`, the smaller
/// one from `$c / x_{\text{large}}$` so it does not cancel.
#[thermite::no_panic]
fn edge_pair<E: FloatElement + ScalarMath>(b: E, c: E) -> (E, E) {
    let half = b / two::<E>();
    let hi = (half * half + c).scalar_sqrt() + half;
    (c / hi, hi)
}

/// The maximum of `f` on `[lo, hi]` (unimodal there) by golden-section search, to the
/// element precision.
fn golden_max<E: FloatElement + ScalarMath>(lo: E, hi: E, f: impl Fn(E) -> E) -> E {
    // (sqrt(5) - 1) / 2.
    let g = ((int::<E>(5)).scalar_sqrt() - E::ONE) / two::<E>();
    let (mut a, mut b) = (lo, hi);
    let (mut x1, mut x2) = (b - g * (b - a), a + g * (b - a));
    let (mut f1, mut f2) = (f(x1), f(x2));
    for _ in 0..200 {
        if f1 < f2 {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = a + g * (b - a);
            f2 = f(x2);
        } else {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = b - g * (b - a);
            f1 = f(x1);
        }
    }
    (a + b) / two::<E>()
}

/// The smallest order `>= 1` not below `x`, found by counting (no float-to-int cast).
#[thermite::no_panic]
fn ceil_order<E: FloatElement>(x: E) -> usize {
    let mut n = 1;
    while int::<E>(n) < x && n < 10_000 {
        n += 1;
    }
    n
}

#[thermite::no_panic]
fn int<E: FloatElement>(n: usize) -> E {
    E::from_int(n as thermite::LargeInt)
}

#[thermite::no_panic]
fn two<E: FloatElement>() -> E {
    E::ONE + E::ONE
}

#[thermite::no_panic]
fn abs<E: FloatElement>(x: E) -> E {
    if x < E::ZERO { -x } else { x }
}
