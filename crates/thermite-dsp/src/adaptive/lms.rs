//! LMS-family adaptive FIR filters, one filter per lane.

use thermite::prelude::*;

/// The update rule of an [`Lms`] filter. With taps `w`, regressor `x(n)` (the last `M`
/// inputs, newest first), step `mu`, leakage `gamma` and regularization `delta`, every
/// rule is
///
/// ```math
/// w(n+1) = (1 - \mu\gamma)\, w(n) + \mu\, g(e(n))\, s(x(n))
/// ```
///
/// with `e = d - w^T x` the a priori error and `g`, `s` below. `sign` is `-1`, `0` or
/// `+1` (zero maps to zero).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmsKind {
    /// LMS (B. Widrow, M. E. Hoff, "Adaptive switching circuits", IRE WESCON Convention
    /// Record, 1960): `g = e`, `s = x`. Stable for `0 < mu < 2 / (M sigma_x^2)` roughly,
    /// so the step must be scaled to the input power.
    Lms,
    /// Normalized LMS (J. Nagumo, A. Noda, "A learning method for system identification",
    /// IEEE Trans. Automatic Control 12(3), 1967): `g = e / (delta + ||x||^2)`, `s = x`.
    /// Scale invariant, stable for `0 < mu < 2`. `mu = 1` solves for the newest sample
    /// exactly (projection). The power `||x||^2` is summed afresh every sample (no
    /// running-sum drift).
    Nlms,
    /// Sign-error LMS: `g = sign(e)`, `s = x`.
    SignError,
    /// Sign-data LMS: `g = e`, `s = sign(x)` per tap.
    SignData,
    /// Sign-sign LMS: `g = sign(e)`, `s = sign(x)` per tap.
    SignSign,
}

/// An adaptive FIR of `M` taps per lane, lanes = independent channels, updated every
/// sample by an [`LmsKind`] rule.
///
/// Memory, in the caller's buffer ([`buffer_len`](Self::buffer_len)): the taps (stored
/// oldest-input first, as in [`LaneFir`](crate::filter::LaneFir)) and a doubled history
/// so the regressor is one contiguous window. [`set_taps`](Self::set_taps) and
/// [`taps`](Self::taps) load and read one lane's taps in the usual order (tap `k`
/// multiplies `x(n - k)`). [`reset`](Self::reset) clears the history and keeps the taps.
///
/// Parameters are per lane: step `mu`, leakage `gamma` (`0` = none, and leaky LMS pulls the
/// taps toward zero, which bounds them when the input does not excite every mode, at the
/// cost of a bias) and the NLMS regularization `delta`. The default `delta` is `M` times
/// the element's machine epsilon: negligible next to the power of a unit-scale signal.
/// The denominator has a floor of `MIN_POSITIVE / EPSILON` and an all-zero regressor
/// takes no step, so silent input never makes a NaN or infinity (even with `delta =
/// 0`). Signals far from unit scale should set their own
/// `delta` (a small fraction of the expected `M sigma_x^2`).
///
/// Cost per sample: `2 M` multiply-adds for the output and the power, `M` for the update.
#[derive(Debug, Clone, Copy)]
pub struct Lms<V> {
    len: usize,
    pos: usize,
    kind: LmsKind,
    mu: V,
    gamma: V,
    delta: V,
}

impl<V: FloatVector> Lms<V> {
    /// A filter of `len` taps per lane (all zero until set) with rule `kind` and step
    /// `mu` on every lane, no leakage, and the default regularization.
    ///
    /// # Panics
    ///
    /// If `len` is zero.
    #[inline(always)]
    pub fn new(len: usize, kind: LmsKind, mu: V::Element) -> Self {
        assert!(len > 0, "at least one tap");
        let delta = V::splat(V::Element::EPSILON * V::Element::from_int(len as thermite::LargeInt));
        Self {
            len,
            pos: 0,
            kind,
            mu: V::splat(mu),
            gamma: V::ZERO,
            delta,
        }
    }

    /// Taps per lane.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always `false`: [`new`](Self::new) rejects zero taps.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The update rule.
    #[inline(always)]
    pub fn kind(&self) -> LmsKind {
        self.kind
    }

    /// Sets the step size per lane.
    #[inline(always)]
    pub fn set_step(&mut self, mu: V) {
        self.mu = mu;
    }

    /// Sets the leakage `gamma` per lane: every update first scales the taps by
    /// `1 - mu gamma`.
    #[inline(always)]
    pub fn set_leakage(&mut self, gamma: V) {
        self.gamma = gamma;
    }

    /// Sets the NLMS regularization `delta` per lane, added to `||x||^2` (ignored by the
    /// other rules).
    #[inline(always)]
    pub fn set_regularization(&mut self, delta: V) {
        self.delta = delta;
    }

    /// Length of the buffer this filter needs, in elements.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        3 * self.len * V::LANES
    }

    /// Loads `taps` (`len` or fewer, the rest zero) as lane `lane`'s filter. Tap `k`
    /// multiplies `x(n - k)`.
    ///
    /// # Panics
    ///
    /// If `taps` is longer than `len` or `lane` is out of range.
    #[inline(always)]
    pub fn set_taps(&self, buf: &mut [V::Element], lane: usize, taps: &[V::Element]) {
        let l = V::LANES;
        assert!(taps.len() <= self.len && lane < l, "too many taps or lane out of range");
        for k in 0..self.len {
            buf[(self.len - 1 - k) * l + lane] = if k < taps.len() { taps[k] } else { V::Element::ZERO };
        }
    }

    /// Lane `lane`'s current taps into `out` (`len` elements). Tap `k` multiplies
    /// `x(n - k)`.
    ///
    /// # Panics
    ///
    /// If `out.len() != len` or `lane` is out of range.
    #[inline(always)]
    pub fn taps(&self, buf: &[V::Element], lane: usize, out: &mut [V::Element]) {
        let l = V::LANES;
        assert!(out.len() == self.len && lane < l, "wrong tap count or lane out of range");
        for (k, o) in out.iter_mut().enumerate() {
            *o = buf[(self.len - 1 - k) * l + lane];
        }
    }

    /// Pushes `x` into the history and returns the window of the last `len` inputs,
    /// oldest first, with the taps.
    #[inline(always)]
    fn push<'a>(&mut self, buf: &'a mut [V::Element], x: V) -> (&'a mut [V::Element], &'a [V::Element]) {
        let (l, len) = (V::LANES, self.len);
        let (taps, hist) = buf.split_at_mut(len * l);
        let hist = &mut hist[..2 * len * l];
        x.copy_to_slice(&mut hist[self.pos * l..][..l]);
        x.copy_to_slice(&mut hist[(self.pos + len) * l..][..l]);
        let window = &hist[(self.pos + 1) * l..][..len * l];
        self.pos = if self.pos + 1 == len { 0 } else { self.pos + 1 };
        (&mut taps[..len * l], window)
    }

    /// Takes input `x` and desired `d` per lane and adapts the taps once. Returns the
    /// a priori output `y = w^T x` and error `e = d - y` (both from the taps before the
    /// update).
    #[inline(always)]
    pub fn adapt(&mut self, buf: &mut [V::Element], x: V, d: V) -> (V, V) {
        let (l, len) = (V::LANES, self.len);
        let kind = self.kind;
        let (taps, window) = self.push(buf, x);
        let (y, p) = dot_power::<V>(taps, window, len, l, kind == LmsKind::Nlms);
        let e = d - y;
        let g = match kind {
            LmsKind::Lms | LmsKind::SignData => self.mu * e,
            // Silent regressor: no step (x = 0 anyway), so no 0 * inf.
            LmsKind::Nlms => p
                .cmp_gt(V::ZERO)
                .select(self.mu * e / (p + self.delta).max(floor::<V>()), V::ZERO),
            LmsKind::SignError | LmsKind::SignSign => self.mu * sign(e),
        };
        let keep = self.mu.nmul_adde(self.gamma, V::ONE);
        let signed = matches!(kind, LmsKind::SignData | LmsKind::SignSign);
        // Two loops rather than a per-tap branch on the rule.
        if signed {
            for (wk, xk) in taps.chunks_exact_mut(l).zip(window.chunks_exact(l)) {
                sign(V::from_slice(xk)).mul_adde(g, V::from_slice(wk) * keep).copy_to_slice(wk);
            }
        } else {
            for (wk, xk) in taps.chunks_exact_mut(l).zip(window.chunks_exact(l)) {
                V::from_slice(xk).mul_adde(g, V::from_slice(wk) * keep).copy_to_slice(wk);
            }
        }
        (y, e)
    }

    /// Takes input `x` per lane without adapting and returns the output `w^T x`.
    #[inline(always)]
    pub fn filter(&mut self, buf: &mut [V::Element], x: V) -> V {
        let (l, len) = (V::LANES, self.len);
        let (taps, window) = self.push(buf, x);
        dot_power::<V>(taps, window, len, l, false).0
    }

    /// [`adapt`](Self::adapt) over time-major rows of `V::LANES` samples: `x` and `d`
    /// in, the errors out in `e` (all the same length, a whole number of rows).
    ///
    /// # Panics
    ///
    /// If the lengths differ or are not whole rows.
    #[inline(always)]
    pub fn run(&mut self, buf: &mut [V::Element], x: &[V::Element], d: &[V::Element], e: &mut [V::Element]) {
        run_lms::<V>(self, buf, x, d, e);
    }

    /// Clears the history, keeping the taps and parameters.
    #[inline(always)]
    pub fn reset(&mut self, buf: &mut [V::Element]) {
        let l = V::LANES;
        buf[self.len * l..3 * self.len * l].fill(V::Element::ZERO);
        self.pos = 0;
    }
}

#[thermite::dispatch(V, outline)]
fn run_lms<V: FloatVector>(
    lms: &mut Lms<V>,
    buf: &mut [V::Element],
    x: &[V::Element],
    d: &[V::Element],
    e: &mut [V::Element],
) {
    let l = V::LANES;
    assert!(
        x.len() == d.len() && x.len() == e.len() && x.len().is_multiple_of(l),
        "x, d and e must be the same whole number of rows"
    );
    for ((xr, dr), er) in x.chunks_exact(l).zip(d.chunks_exact(l)).zip(e.chunks_exact_mut(l)) {
        let (_, err) = lms.adapt(buf, V::from_slice(xr), V::from_slice(dr));
        err.copy_to_slice(er);
    }
}

/// Least normalization denominator, `MIN_POSITIVE / EPSILON`: a step `mu e / den` stays
/// finite for any `|mu e|` below `MAX * MIN_POSITIVE / EPSILON` (about `3.4e7` in f32).
#[inline(always)]
pub(super) fn floor<V: FloatVector>() -> V {
    V::MIN_POSITIVE / V::splat(V::Element::EPSILON)
}

/// `-1`, `0` or `+1` per lane (zero and NaN map to zero).
#[inline(always)]
fn sign<V: FloatVector>(v: V) -> V {
    let neg = v.cmp_lt(V::ZERO).select(-V::ONE, V::ZERO);
    v.cmp_gt(V::ZERO).select(V::ONE, neg)
}

/// `taps . window` and, when `power`, `window . window`, in four chains each.
#[inline(always)]
fn dot_power<V: FloatVector>(taps: &[V::Element], window: &[V::Element], len: usize, l: usize, power: bool) -> (V, V) {
    let mut acc = [V::ZERO; 4];
    let mut pw = [V::ZERO; 4];
    // Whole-chunk iteration: the per-tap loads carry no bounds checks.
    let (taps, window) = (&taps[..len * l], &window[..len * l]);
    let mut tq = taps.chunks_exact(4 * l);
    let mut wq = window.chunks_exact(4 * l);
    for (t4, w4) in (&mut tq).zip(&mut wq) {
        for j in 0..4 {
            let xk = V::from_slice(&w4[j * l..][..l]);
            acc[j] = V::from_slice(&t4[j * l..][..l]).mul_adde(xk, acc[j]);
            if power {
                pw[j] = xk.mul_adde(xk, pw[j]);
            }
        }
    }
    for (tk, xk) in tq.remainder().chunks_exact(l).zip(wq.remainder().chunks_exact(l)) {
        let xk = V::from_slice(xk);
        acc[0] = V::from_slice(tk).mul_adde(xk, acc[0]);
        if power {
            pw[0] = xk.mul_adde(xk, pw[0]);
        }
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3]), (pw[0] + pw[1]) + (pw[2] + pw[3]))
}
