//! Whole-signal rational resampling with the semantics of `scipy.signal`'s `upfirdn`,
//! `resample_poly` and `decimate`: lanes = channels, frames in a slice.

use alloc::vec;
use alloc::vec::Vec;

use thermite::const_splat;
use thermite::math::TranscendentalMathWithPolicy;
use thermite::prelude::*;
use thermite_complex::RealValue;

use crate::filter::filtfilt;
use crate::fir::{DesignWindow, firwin};
use crate::iir::{Band, chebyshev1};
use crate::node::Node;
use crate::window::Window;

/// How a signal continues past its ends, for the filter's reach (scipy's `upfirdn`
/// modes, with nothing materialized). Modes that need two samples (`Reflect`,
/// `Antireflect`, `Smooth`, `Line`) fall back to `Edge` for a one-sample signal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Extend<V> {
    /// A constant (zero: plain convolution).
    Constant(V),
    /// The end sample repeated.
    Edge,
    /// Periodic.
    Wrap,
    /// Mirrored about the half-sample past the end (the end sample repeats): `d c b a | a
    /// b c d | d c b a`.
    Symmetric,
    /// Mirrored about the end sample: `d c b | a b c d | c b a`.
    Reflect,
    /// [`Symmetric`](Self::Symmetric) with the sign flipped on each mirror.
    Antisymmetric,
    /// Point-reflected about the end sample (odd extension, keeping the trend): `2a - b`
    /// before `a`.
    Antireflect,
    /// The line through the two end samples.
    Smooth,
    /// The line through the first and last samples, continued from the end.
    Line,
    /// The mean of the whole signal (per lane), as `numpy.pad(mode='mean')`. In
    /// [`resample_poly`] this is scipy's background removal instead: the mean is
    /// subtracted, the rest is zero-padded and filtered, and the mean is added back.
    Mean,
    /// The median of the whole signal (per lane, the mean of the middle two for an even
    /// length, NaN if the lane holds a NaN), as [`Mean`](Self::Mean) otherwise.
    Median,
    /// The largest sample (per lane), as [`Mean`](Self::Mean) otherwise.
    Maximum,
    /// The smallest sample (per lane), as [`Mean`](Self::Mean) otherwise.
    Minimum,
}

impl<V: FloatVector> Extend<V> {
    /// The per-lane statistic of `x` a [`Mean`](Self::Mean), [`Median`](Self::Median),
    /// [`Maximum`](Self::Maximum) or [`Minimum`](Self::Minimum) mode stands for, or `None`
    /// for the other modes. NaN propagates (as in numpy).
    ///
    /// # Panics
    ///
    /// If `x` is empty and the mode is a statistic.
    #[inline(always)]
    pub fn background(self, x: &[V]) -> Option<V> {
        let first = || *x.first().expect("a statistic of an empty signal");
        match self {
            Extend::Mean => {
                let mut s = V::ZERO;
                for &v in x {
                    s += v;
                }
                Some(s / V::splat(<V::Element as FloatElement>::from_int(x.len() as thermite::LargeInt)))
            }
            Extend::Maximum | Extend::Minimum => {
                let max = matches!(self, Extend::Maximum);
                let mut m = first();
                let mut nan = m.cmp_ne(m);
                for &v in x {
                    m = if max { v.cmp_gt(m) } else { v.cmp_lt(m) }.select(v, m);
                    nan |= v.cmp_ne(v);
                }
                Some(nan.select(V::ZERO / V::ZERO, m))
            }
            Extend::Median => {
                let _ = first();
                let mut out = V::ZERO;
                let mut lane = vec![V::Element::ZERO; x.len()];
                for l in 0..V::LANES {
                    for (d, v) in lane.iter_mut().zip(x) {
                        *d = v.extractv(l);
                    }
                    let med = if lane.iter().any(|&e| e != e) {
                        V::Element::ZERO / V::Element::ZERO
                    } else {
                        lane.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
                        let n = lane.len();
                        if n % 2 == 1 { lane[n / 2] } else { (lane[n / 2 - 1] + lane[n / 2]) * V::Element::FRAC_1_2 }
                    };
                    out = out.insertv(l, med);
                }
                Some(out)
            }
            _ => None,
        }
    }
}

/// Sample `idx` of `x` (any integer) under extension `mode`, as scipy's `_extend_left`
/// and `_extend_right`.
#[inline(always)]
fn extended<V: FloatVector>(x: &[V], idx: isize, mode: Extend<V>) -> V {
    let n = x.len() as isize;
    if (0..n).contains(&idx) {
        return x[idx as usize];
    }
    let at = |i: isize| x[i as usize];
    let int = |i: isize| V::splat(<V::Element as FloatElement>::from_int(i as thermite::LargeInt));
    let mode = match mode {
        Extend::Reflect | Extend::Antireflect | Extend::Smooth | Extend::Line if n < 2 => Extend::Edge,
        m => m,
    };
    if idx < 0 {
        match mode {
            Extend::Constant(c) => c,
            Extend::Edge => at(0),
            Extend::Wrap => at(n - 1 - (-idx - 1) % n),
            Extend::Symmetric | Extend::Antisymmetric => {
                let anti = matches!(mode, Extend::Antisymmetric);
                let i = (-idx - 1) % (2 * n);
                if i < n { if anti { -at(i) } else { at(i) } } else { at(n - 1 - (i - n)) }
            }
            Extend::Reflect => {
                let i = (-idx - 1) % (2 * (n - 1));
                if i < n - 1 { at(i + 1) } else { at(n - 2 - (i - (n - 1))) }
            }
            Extend::Antireflect => {
                let x0 = at(0);
                if -idx < n {
                    x0 - (at(-idx) - x0)
                } else {
                    let le = (x0 - at(n - 1)).mul_adde(int((-idx - 1) / (n - 1)), x0);
                    let i = (-idx - 1) % (2 * (n - 1));
                    if i < n - 1 { le - (at(i + 1) - x0) } else { le - (at(n - 1) - at(n - 2 - (i - (n - 1)))) }
                }
            }
            Extend::Smooth => (at(1) - at(0)).mul_adde(int(idx), at(0)),
            Extend::Line => ((at(n - 1) - at(0)) / int(n - 1)).mul_adde(int(idx), at(0)),
            // Resolved to a constant by `upfirdn` before the loop.
            Extend::Mean | Extend::Median | Extend::Maximum | Extend::Minimum => V::ZERO,
        }
    } else {
        match mode {
            Extend::Constant(c) => c,
            Extend::Edge => at(n - 1),
            Extend::Wrap => at(idx % n),
            Extend::Symmetric | Extend::Antisymmetric => {
                let anti = matches!(mode, Extend::Antisymmetric);
                // Within the first mirror the sign flips once. scipy's longer reach keeps
                // the pattern's period 2n.
                if idx < 2 * n {
                    let v = at(n - 1 - (idx - n));
                    if anti { -v } else { v }
                } else {
                    let i = idx % (2 * n);
                    if i < n {
                        at(i)
                    } else {
                        let v = at(n - 1 - (i - n));
                        if anti { -v } else { v }
                    }
                }
            }
            Extend::Reflect => {
                if idx < 2 * n - 1 {
                    at(n - 2 - (idx - n))
                } else {
                    let i = idx % (2 * (n - 1));
                    if i < n - 1 { at(i) } else { at(n - 1 - (i - (n - 1))) }
                }
            }
            Extend::Antireflect => {
                let xl = at(n - 1);
                if idx < 2 * n - 1 {
                    xl - (at(n - 2 - (idx - n)) - xl)
                } else {
                    let re = (xl - at(0)).mul_adde(int(idx / (n - 1) - 1), xl);
                    let i = idx % (2 * (n - 1));
                    if i < n - 1 { re + (at(i) - at(0)) } else { re + (xl - at(n - 1 - (i - (n - 1)))) }
                }
            }
            Extend::Smooth => (at(n - 1) - at(n - 2)).mul_adde(int(idx - n + 1), at(n - 1)),
            Extend::Line => ((at(n - 1) - at(0)) / int(n - 1)).mul_adde(int(idx - n + 1), at(n - 1)),
            Extend::Mean | Extend::Median | Extend::Maximum | Extend::Minimum => V::ZERO,
        }
    }
}

/// The length of [`upfirdn`]'s output: `((n - 1) up + taps - 1) / down + 1`.
///
/// # Panics
///
/// If `n`, `taps` or `down` is zero, or the undecimated length overflows `usize`.
pub fn upfirdn_len(n: usize, taps: usize, up: usize, down: usize) -> usize {
    assert!(n > 0 && taps > 0 && down > 0, "need taps, a signal and a nonzero factor");
    let last = super::checked_len(n - 1, up).checked_add(taps - 1).expect("output length overflows usize");
    last / down + 1
}

/// Upsamples `x` by `up` (zero stuffing), filters it with `h`, and keeps every `down`-th
/// sample, as `scipy.signal.upfirdn`: the full convolution, [`upfirdn_len`] frames, with
/// `x` continued past its ends by `mode` where the filter reaches beyond them. Computed in
/// polyphase form (the stuffed zeros are never multiplied).
///
/// # Panics
///
/// If `h` or `x` is empty, or `up` or `down` is zero.
#[thermite::dispatch(V, outline)]
pub fn upfirdn<V: FloatVector>(h: &[V::Element], x: &[V], up: usize, down: usize, mode: Extend<V>) -> Vec<V> {
    assert!(!h.is_empty() && !x.is_empty() && up > 0 && down > 0, "need taps, a signal and nonzero factors");
    let len = upfirdn_len(x.len(), h.len(), up, down);
    let mode = mode.background(x).map_or(mode, Extend::Constant);
    let mut y = vec![V::ZERO; len];
    for (k, out) in y.iter_mut().enumerate() {
        let t = k * down;
        let (xi, phase) = ((t / up) as isize, t % up);
        let mut acc = V::ZERO;
        let mut j = 0;
        while phase + j * up < h.len() {
            acc = V::splat(h[phase + j * up]).mul_adde(extended(x, xi - j as isize, mode), acc);
            j += 1;
        }
        *out = acc;
    }
    y
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Resamples `x` by `up / down` with a polyphase FIR and no delay, as
/// `scipy.signal.resample_poly`: `ceil(n up / down)` frames, output frame `k` centred on
/// input position `k down / up`. The filter is `taps` (centre tap at `(len - 1) / 2`, so
/// use an odd length), or by default scipy's: a Kaiser (`beta = 5`) window design of
/// `20 max(up, down) + 1` taps with its cutoff at the lower Nyquist rate. Either is
/// scaled by `up` for unit passband gain. `mode` continues `x` past its ends. The
/// statistic modes ([`Extend::Mean`], `Median`, `Maximum`, `Minimum`) are scipy's
/// `padtype` background removal: `$y = \mathrm{resample}(x - b) + b$` with zero padding.
///
/// # Panics
///
/// If `x` or `taps` is empty, a factor is zero, or `x.len() * up` overflows `usize`.
#[thermite::dispatch(V, outline)]
pub fn resample_poly<V: TranscendentalMathWithPolicy>(
    x: &[V],
    up: usize,
    down: usize,
    taps: Option<&[V::Element]>,
    mode: Extend<V>,
) -> Vec<V> {
    assert!(!x.is_empty() && up > 0 && down > 0, "need a signal and nonzero factors");
    assert!(!matches!(taps, Some([])), "need taps");
    let g = gcd(up, down);
    let (up, down) = (up / g, down / g);
    if up == 1 && down == 1 {
        return x.to_vec();
    }
    let n_out = super::checked_len(x.len(), up).div_ceil(down);
    let mut h: Vec<V::Element> = match taps {
        Some(t) => t.to_vec(),
        None => {
            let max_rate = up.max(down);
            let len = 20 * max_rate + 1;
            let cutoff = V::ONE / V::splat(<V::Element as FloatElement>::from_int(max_rate as thermite::LargeInt));
            let mut t = vec![V::ZERO; len];
            let beta = V::splat(<V::Element as FloatElement>::from_int(5));
            firwin(&mut t, &[cutoff], true, DesignWindow::Kaiser(beta), true, V::TWO);
            t.iter().map(|v| v.extractv(0)).collect()
        }
    };
    let half = (h.len() - 1) / 2;
    let gain = <V::Element as FloatElement>::from_int(up as thermite::LargeInt);
    for t in &mut h {
        *t = *t * gain;
    }
    // Align the centre tap with output 0, and pad the end so the kept outputs exist.
    let pre = down - half % down;
    let mut padded = vec![V::Element::ZERO; pre];
    padded.extend_from_slice(&h);
    let skip = (half + pre) / down;
    while upfirdn_len(x.len(), padded.len(), up, down) < n_out + skip {
        padded.push(V::Element::ZERO);
    }
    // scipy's statistic padtypes: remove the background, zero-pad, add it back.
    if let Some(b) = mode.background(x) {
        let centred: Vec<V> = x.iter().map(|&v| v - b).collect();
        let y = upfirdn(&padded, &centred, up, down, Extend::Constant(V::ZERO));
        return y[skip..skip + n_out].iter().map(|&v| v + b).collect();
    }
    let y = upfirdn(&padded, x, up, down, mode);
    y[skip..skip + n_out].to_vec()
}

/// The anti-aliasing filter of [`decimate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecimateFilter {
    /// Chebyshev type I lowpass of this order, 0.05 dB ripple, cutoff 0.8 of the new
    /// Nyquist rate (scipy's default: order 8).
    Iir(usize),
    /// Hamming-window FIR of this order (taps minus one, even so the delay is whole,
    /// scipy's default `20 q`), cutoff at the new Nyquist rate.
    Fir(usize),
}

/// Downsamples `x` by `q` after an anti-aliasing filter, as `scipy.signal.decimate`,
/// giving `ceil(n / q)` frames. `zero_phase` filters forwards and backwards (IIR,
/// starting from steady states on odd extensions of `3 (2 sections + 1)` frames) or uses
/// the zero-delay polyphase path (FIR, [`resample_poly`]). Otherwise the filter runs forward
/// once and the output carries its delay.
///
/// # Panics
///
/// If `x` is empty, `q` is zero, or the IIR's extension is not shorter than `x`.
#[thermite::dispatch(V, outline)]
pub fn decimate<V: TranscendentalMathWithPolicy + RealValue>(x: &[V], q: usize, filter: DecimateFilter, zero_phase: bool) -> Vec<V> {
    assert!(!x.is_empty() && q > 0, "need a signal and a nonzero factor");
    let n_out = x.len().div_ceil(q);
    let qv = V::splat(<V::Element as FloatElement>::from_int(q as thermite::LargeInt));
    match filter {
        DecimateFilter::Fir(order) => {
            let mut t = vec![V::ZERO; order + 1];
            firwin(&mut t, &[V::ONE / qv], true, DesignWindow::Shape(Window::Hamming), true, V::TWO);
            let taps: Vec<V::Element> = t.iter().map(|v| v.extractv(0)).collect();
            if zero_phase {
                resample_poly(x, 1, q, Some(&taps), Extend::Constant(V::ZERO))
            } else {
                let mut y = upfirdn(&taps, x, 1, q, Extend::Constant(V::ZERO));
                y.truncate(n_out);
                y
            }
        }
        DecimateFilter::Iir(order) => {
            let four_fifths: V = const_splat!(ratio <V::Element>: 4 / 5);
            let cutoff = four_fifths / qv;
            let ripple = const_splat!(ratio <V::Element>: 1 / 20);
            let cascade = chebyshev1(order, ripple, Band::Lowpass(cutoff), V::TWO);
            let mut f = cascade.filter();
            let mut y = x.to_vec();
            if zero_phase {
                // scipy's sosfiltfilt default: a first-order section counts once.
                let sections = order.div_ceil(2);
                filtfilt(&f, &mut y, 3 * (2 * sections + 1 - order % 2));
            } else {
                for v in &mut y {
                    *v = f.tick(*v);
                }
            }
            y.into_iter().step_by(q).collect()
        }
    }
}
