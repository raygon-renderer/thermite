//! Frequency-dependent interaural coherence for two decorrelated reverb outputs (Menzer
//! and Faller, "Binaural reverberation using a modified Jot reverberator with
//! frequency-dependent interaural coherence matching", AES 126th Convention, 2009).
//!
//! Two uncorrelated, equal-power signals `r1`, `r2` mixed as `L = A r1 + B r2`, `R = A r1 -
//! B r2` have cross-spectrum `|A|^2 - |B|^2` and power `|A|^2 + |B|^2` per frequency, so
//! with `|A|^2 + |B|^2 = 1` the coherence is `c = |A|^2 - |B|^2` and the power is kept.
//! Here `A = (P + Q) / 2` and `B = (P - Q) / 2` for two allpass chains `P`, `Q`: then
//! `|A|^2 + |B|^2 = 1` exactly at every frequency for any chains, and
//!
//! ```math
//! c(\omega) = \cos\left(\theta_P(\omega) - \theta_Q(\omega)\right)
//! ```
//!
//! so the coherence target becomes a phase-difference target, fitted at design time
//! ([`CoherenceDesign::fit`]). With `u = r1 + r2`, `w = r1 - r2` the outputs are `L = (P
//! u + Q w) / 2` and `R = (P w + Q u) / 2`: four allpass chains, one per lane
//! ([`CoherenceMix`]).
//!
//! Each chain is first-order sections `(a + z^-1) / (1 + a z^-1)`, whose phase is
//! `-2 atan(p tan(w / 2))` with `p = (1 - a) / (1 + a)` (the bilinear image of an analog
//! first-order allpass with its -90 degree point at `tan(w / 2) = 1 / p`).

use thermite::math::ScalarMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;

use thermite_dsp::math::flush;
use crate::policy::DefaultAudioPolicy;

/// Most first-order sections per chain.
pub const MAX_SECTIONS: usize = 8;

/// Fit grid points (log-spaced, 20 Hz to `min(20 kHz, 0.45 fs)`).
const GRID: usize = 64;

/// Diffuse-field coherence of two omnidirectional points `distance` metres apart in a
/// spherically isotropic field, `sin(k d) / (k d)` with `k = 2 pi f / c` (the average of
/// `cos(k d cos(angle))` over the sphere, measured by Cook et al., "Measurement of
/// correlation coefficients in reverberant sound fields", JASA 27(6), 1955). A free-field
/// model: a head between the ears lowers the coherence faster than this at the true ear
/// spacing.
#[thermite::no_panic]
pub fn diffuse_coherence<E: FloatElement + ScalarMath>(frequency: E, distance: E, speed_of_sound: E) -> E {
    let kd = const { E::ConstInt::<2>::VALUE } * E::PI * frequency * distance / speed_of_sound;
    if kd == E::ZERO { E::ONE } else { kd.scalar_sin() / kd }
}

/// Coefficients of the two allpass chains of a [`CoherenceMix`].
#[derive(Debug, Clone, Copy)]
pub struct CoherenceDesign<E> {
    /// Section coefficients `a` of chain `P` (the first `sections` used).
    pub p: [E; MAX_SECTIONS],
    /// Section coefficients `a` of chain `Q`.
    pub q: [E; MAX_SECTIONS],
    /// Sections per chain.
    pub sections: usize,
    /// Largest `|c - target|` on the fit grid.
    pub max_error: E,
}

/// `tan(pi f / fs)`.
#[inline(always)]
#[thermite::no_panic]
fn warp<E: FloatElement + ScalarMath>(f: E, fs: E) -> E {
    (E::PI * f / fs).scalar_tan()
}

/// `target` (pairs of Hz and coherence, ascending in Hz) at `f`: linear in log frequency
/// between points (linear in frequency from a point at 0 Hz), held beyond the ends.
#[inline(always)]
fn interpolate<E: FloatElement + ScalarMath>(target: &[(E, E)], f: E) -> E {
    let last = target.len() - 1;
    if f <= target[0].0 {
        return target[0].1;
    }
    if f >= target[last].0 {
        return target[last].1;
    }
    let j = target.iter().position(|&(g, _)| g > f).expect("inside the table") - 1;
    let (f0, c0) = target[j];
    let (f1, c1) = target[j + 1];
    let t = if f0 > E::ZERO {
        (f / f0).scalar_ln() / (f1 / f0).scalar_ln()
    } else {
        (f - f0) / (f1 - f0)
    };
    c0 + (c1 - c0) * t
}

#[thermite::no_panic_all]
impl<E: FloatElement + ScalarMath> CoherenceDesign<E> {
    /// Zero coefficients (every section a one-sample delay), no error recorded.
    #[inline(always)]
    fn empty(sections: usize) -> Self {
        Self {
            p: [E::ZERO; MAX_SECTIONS],
            q: [E::ZERO; MAX_SECTIONS],
            sections,
            max_error: E::ZERO,
        }
    }

    /// Phase difference `theta_P - theta_Q` at warped frequency `t = tan(w / 2)`, from the
    /// chains' `ln p` parameters (`P` first, then `Q`), and its derivative per parameter.
    #[inline(always)]
    #[may_panic]
    fn phase(u: &[E], n: usize, t: E, grad: &mut [E]) -> E {
        let two = const { E::ConstInt::<2>::VALUE };
        let mut d = E::ZERO;
        for i in 0..2 * n {
            let pt = u[i].scalar_exp() * t;
            let sign = if i < n { -E::ONE } else { E::ONE };
            d = d + sign * two * pt.scalar_atan();
            grad[i] = sign * two * pt / (E::ONE + pt * pt);
        }
        d
    }

    /// Fits `sections` first-order sections per chain (1 to [`MAX_SECTIONS`]) so the
    /// coherence `cos(theta_P - theta_Q)` follows `target` (pairs of Hz and coherence in
    /// -1...1, ascending in Hz, interpolated linearly in log frequency, or in frequency
    /// from a point at 0 Hz), by
    /// Levenberg-Marquardt on the coherence error at 64 log-spaced frequencies from 20 Hz
    /// to `min(20 kHz, 0.45 fs)`, from eight starts (section corners interleaved between
    /// chains, spread geometrically over ranges around where the target first falls below
    /// 1/2), and keeps the fit with the smallest worst-case error.
    ///
    /// # Panics
    ///
    /// If `target` is empty or `sections` is out of range.
    #[may_panic]
    pub fn fit(sample_rate: u32, target: &[(E, E)], sections: usize) -> Self {
        assert!(!target.is_empty(), "at least one target point");
        assert!(
            (1..=MAX_SECTIONS).contains(&sections),
            "1 to MAX_SECTIONS sections per chain"
        );
        let n = sections;
        let np = 2 * n;
        let fs = E::from_int(sample_rate as thermite::LargeInt);
        let lo = const { E::ConstInt::<20>::VALUE };
        let hi = {
            let a = const { E::ConstInt::<20_000>::VALUE };
            let b = fs * const { E::ConstRatio::<45, 100>::VALUE };
            if a < b { a } else { b }
        };
        let mut t = [E::ZERO; GRID];
        let mut want = [E::ZERO; GRID];
        let span = (hi / lo).scalar_ln();
        for j in 0..GRID {
            let f = lo
                * (span * E::from_int(j as thermite::LargeInt) / E::from_int((GRID - 1) as thermite::LargeInt))
                    .scalar_exp();
            t[j] = warp(f, fs);
            want[j] = interpolate(target, f);
        }

        // Starts: corners from near where the target falls below 1/2 (or the grid start)
        // to the grid end or three quarters of it, Q below P in each pair so the phase
        // difference opens up. Keeps the start with the smallest worst-case error.
        let half = const { E::ConstRatio::<1, 2>::VALUE };
        let cross = want.iter().position(|&c| c < half).unwrap_or(0);
        let mut best = ([E::ZERO; 2 * MAX_SECTIONS], E::ZERO);
        let mut first = true;
        for first_corner in [
            cross.saturating_sub(GRID / 8),
            cross.saturating_sub(GRID / 16),
            cross,
            0,
        ] {
            for last_corner in [GRID - 1, GRID * 3 / 4] {
                let (t0, t1) = (t[first_corner.min(last_corner - 1)], t[last_corner]);
                let mut u = [E::ZERO; 2 * MAX_SECTIONS];
                for k in 0..np {
                    let corner = t0
                        * ((t1 / t0).scalar_ln() * E::from_int(k as thermite::LargeInt)
                            / E::from_int(np as thermite::LargeInt))
                        .scalar_exp();
                    // Corner k: Q takes the even ones (lower), P the odd ones.
                    let slot = if k % 2 == 0 { n + k / 2 } else { k / 2 };
                    u[slot] = -corner.scalar_ln();
                }
                let u = Self::refine(u, n, &t, &want);
                let mut grad = [E::ZERO; 2 * MAX_SECTIONS];
                let mut worst = E::ZERO;
                for j in 0..GRID {
                    let e = (Self::phase(&u, n, t[j], &mut grad).scalar_cos() - want[j]).abs();
                    if e > worst {
                        worst = e;
                    }
                }
                if first || worst < best.1 {
                    (best, first) = ((u, worst), false);
                }
            }
        }

        let (u, max_error) = best;
        let mut design = Self::empty(n);
        design.max_error = max_error;
        for i in 0..n {
            let (pp, pq) = (u[i].scalar_exp(), u[n + i].scalar_exp());
            design.p[i] = (E::ONE - pp) / (E::ONE + pp);
            design.q[i] = (E::ONE - pq) / (E::ONE + pq);
        }
        design
    }

    /// Levenberg-Marquardt from `u` (the `ln p` of `P` then `Q`) on the summed squared
    /// coherence error at warped frequencies `t`.
    #[may_panic]
    fn refine(mut u: [E; 2 * MAX_SECTIONS], n: usize, t: &[E; GRID], want: &[E; GRID]) -> [E; 2 * MAX_SECTIONS] {
        let np = 2 * n;
        let cost = |u: &[E]| -> E {
            let mut grad = [E::ZERO; 2 * MAX_SECTIONS];
            let mut s = E::ZERO;
            for j in 0..GRID {
                let r = Self::phase(u, n, t[j], &mut grad).scalar_cos() - want[j];
                s = s + r * r;
            }
            s
        };
        let mut current = cost(&u);
        let mut lambda = const { E::ConstRatio::<1, 1000>::VALUE };
        for _ in 0..400 {
            let mut jtj = [[E::ZERO; 2 * MAX_SECTIONS]; 2 * MAX_SECTIONS];
            let mut jtr = [E::ZERO; 2 * MAX_SECTIONS];
            let mut grad = [E::ZERO; 2 * MAX_SECTIONS];
            for j in 0..GRID {
                let d = Self::phase(&u, n, t[j], &mut grad);
                let (s, c) = d.scalar_sin_cos();
                let r = c - want[j];
                for a in 0..np {
                    let ja = -s * grad[a];
                    jtr[a] = jtr[a] + ja * r;
                    for b in 0..np {
                        jtj[a][b] = jtj[a][b] + ja * (-s * grad[b]);
                    }
                }
            }
            let mut improved = false;
            for _ in 0..12 {
                let mut m = jtj;
                let mut rhs = [E::ZERO; 2 * MAX_SECTIONS];
                for a in 0..np {
                    m[a][a] = m[a][a] + lambda * (jtj[a][a] + const { E::ConstRatio::<1, 1_000_000>::VALUE });
                    rhs[a] = -jtr[a];
                }
                solve(&mut m, &mut rhs, np);
                let mut trial = u;
                for a in 0..np {
                    trial[a] = trial[a] + rhs[a];
                }
                let c = cost(&trial);
                if c < current {
                    let gain = current - c;
                    (u, current) = (trial, c);
                    lambda = lambda * const { E::ConstRatio::<1, 3>::VALUE };
                    improved = gain > current * const { E::ConstRatio::<1, 1_000_000_000>::VALUE };
                    break;
                }
                lambda = lambda * const { E::ConstInt::<4>::VALUE };
            }
            if !improved {
                break;
            }
        }
        u
    }

    /// The realized coherence `cos(theta_P - theta_Q)` at `frequency` Hz.
    #[may_panic]
    pub fn coherence(&self, sample_rate: u32, frequency: E) -> E {
        let fs = E::from_int(sample_rate as thermite::LargeInt);
        let t = warp(frequency, fs);
        let mut u = [E::ZERO; 2 * MAX_SECTIONS];
        for i in 0..self.sections {
            u[i] = ((E::ONE - self.p[i]) / (E::ONE + self.p[i])).scalar_ln();
            u[self.sections + i] = ((E::ONE - self.q[i]) / (E::ONE + self.q[i])).scalar_ln();
        }
        let mut grad = [E::ZERO; 2 * MAX_SECTIONS];
        Self::phase(&u, self.sections, t, &mut grad).scalar_cos()
    }
}

/// Solves `m x = rhs` in place (`rhs <- x`) for the leading `n x n` block, Gaussian
/// elimination with partial pivoting.
fn solve<E: FloatElement, const M: usize>(m: &mut [[E; M]; M], rhs: &mut [E; M], n: usize) {
    for c in 0..n {
        let mut p = c;
        for r in c + 1..n {
            if m[r][c].abs() > m[p][c].abs() {
                p = r;
            }
        }
        m.swap(c, p);
        rhs.swap(c, p);
        let d = m[c][c];
        if d == E::ZERO {
            continue;
        }
        for r in c + 1..n {
            let f = m[r][c] / d;
            for k in c..n {
                let v = m[c][k];
                m[r][k] = m[r][k] - f * v;
            }
            let v = rhs[c];
            rhs[r] = rhs[r] - f * v;
        }
    }
    for c in (0..n).rev() {
        let mut s = rhs[c];
        for k in c + 1..n {
            s = s - m[c][k] * rhs[k];
        }
        rhs[c] = if m[c][c] == E::ZERO { E::ZERO } else { s / m[c][c] };
    }
}

/// The coherence mix: two uncorrelated equal-power signals in, a stereo pair out with the
/// coherence of a [`CoherenceDesign`] and the same total power. See the module docs.
///
/// The four branch chains (`P u`, `Q w`, `P w`, `Q u`) run one per lane, branch `b` in
/// lane `b % LANES` of vector `b / LANES` (one vector from four lanes up).
#[derive(Debug, Clone, Copy)]
pub struct CoherenceMix<V: FloatVector> {
    coef: [[V; 4]; MAX_SECTIONS],
    state: [[V; 4]; MAX_SECTIONS],
    /// Per-lane selectors of `u` and `w`.
    mu: [V; 4],
    mw: [V; 4],
    sections: usize,
}

#[thermite::no_panic_all]
impl<V: FloatVector> CoherenceMix<V> {
    /// Vectors holding the four branches.
    const GROUPS: usize = 4_usize.div_ceil(V::LANES);

    /// A mix running `design`.
    #[inline(always)]
    #[may_panic]
    pub fn new(design: &CoherenceDesign<V::Element>) -> Self {
        let mut coef = [[V::ZERO; 4]; MAX_SECTIONS];
        let (mut mu, mut mw) = ([V::ZERO; 4], [V::ZERO; 4]);
        for g in 0..Self::GROUPS {
            for j in 0..V::LANES {
                // Branches 0..3 are P u, Q w, P w, Q u, and lanes past the fourth repeat them.
                let b = (g * V::LANES + j) % 4;
                let on_u = b == 0 || b == 3;
                mu[g] = mu[g].insertv(j, if on_u { V::Element::ONE } else { V::Element::ZERO });
                mw[g] = mw[g].insertv(j, if on_u { V::Element::ZERO } else { V::Element::ONE });
                for s in 0..design.sections {
                    coef[s][g] = coef[s][g].insertv(j, if b % 2 == 0 { design.p[s] } else { design.q[s] });
                }
            }
        }
        Self {
            coef,
            state: [[V::ZERO; 4]; MAX_SECTIONS],
            mu,
            mw,
            sections: design.sections,
        }
    }

    /// Clears the filter state.
    #[inline(always)]
    pub fn reset(&mut self) {
        self.state = [[V::ZERO; 4]; MAX_SECTIONS];
    }

    /// One sample: uncorrelated `r1`, `r2` in, `(L, R)` out, under policy `P` (its
    /// denormal behavior).
    #[inline(always)]
    pub fn tick_p<P: Policy>(&mut self, r1: V::Element, r2: V::Element) -> (V::Element, V::Element) {
        let (u, w) = (V::splat(r1 + r2), V::splat(r1 - r2));
        let mut x = [V::ZERO; 4];
        for g in 0..Self::GROUPS {
            x[g] = self.mu[g].mul_adde(u, self.mw[g] * w);
        }
        // `new` bounds `sections` by MAX_SECTIONS.
        for (coef, state) in self.coef.iter().zip(self.state.iter_mut()).take(self.sections) {
            for g in 0..Self::GROUPS {
                let a = coef[g];
                let y = a.mul_adde(x[g], state[g]);
                state[g] = flush::<V, P>(a.nmul_adde(y, x[g]));
                x[g] = y;
            }
        }
        let l = V::LANES;
        let (b0, b1) = (x[0].extractv(0), x[1 / l].extractv(1 % l));
        let (b2, b3) = (x[2 / l].extractv(2 % l), x[3 / l].extractv(3 % l));
        let half = const { <V::Element as FloatElement>::ConstRatio::<1, 2>::VALUE };
        ((b0 + b1) * half, (b2 + b3) * half)
    }

    /// [`tick_p`](Self::tick_p) under [`DefaultAudioPolicy`].
    #[inline(always)]
    pub fn tick(&mut self, r1: V::Element, r2: V::Element) -> (V::Element, V::Element) {
        self.tick_p::<DefaultAudioPolicy>(r1, r2)
    }

    /// Mixes stereo frames `[T][2]` of uncorrelated signals in place.
    #[inline(always)]
    pub fn process_p<P: Policy>(&mut self, frames: &mut [V::Element]) {
        mix_frames::<V, P>(self, frames);
    }

    /// [`process_p`](Self::process_p) under [`DefaultAudioPolicy`].
    #[inline(always)]
    pub fn process(&mut self, frames: &mut [V::Element]) {
        self.process_p::<DefaultAudioPolicy>(frames);
    }
}

/// [`CoherenceMix::process_p`]'s body.
#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn mix_frames<V: FloatVector, P: Policy>(mix: &mut CoherenceMix<V>, frames: &mut [V::Element]) {
    for f in frames.as_chunks_mut::<2>().0 {
        (f[0], f[1]) = mix.tick_p::<P>(f[0], f[1]);
    }
}
