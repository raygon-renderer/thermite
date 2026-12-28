//! Recursive least squares in the inverse QR form, one filter per lane.

use thermite::prelude::*;

/// Exponentially weighted recursive least squares (RLS) adaptive FIR of `M` taps per
/// lane, lanes = independent channels, in the inverse QR form (S. T. Alexander, A. L.
/// Ghirnikar, "A method for recursive least squares filtering based upon an inverse QR
/// decomposition", IEEE Trans. Signal Processing 41(1), 1993; S. Haykin, "Adaptive
/// Filter Theory", 4th ed., 2002, ch. 14).
///
/// After `n` samples the taps solve the regularized, exponentially weighted least
/// squares problem
///
/// ```math
/// w(n) = \arg\min_w \sum_{i=1}^{n} \lambda^{n-i} \left(d(i) - w^T x(i)\right)^2
///   + \delta \lambda^n \lVert w - w(0) \rVert^2
/// ```
///
/// with forgetting factor `lambda` (`0 < lambda <= 1`, with a memory of about
/// `1 / (1 - lambda)` samples), regularization `delta > 0`, regressor `x(i)` (the last
/// `M` inputs, zeros before the first) and initial taps `w(0)`.
///
/// The conventional RLS recursion updates the inverse correlation matrix `P` directly
/// and loses its symmetry and positive definiteness in finite precision. This form
/// propagates a lower-triangular square root `S` (`P = S S^T`) by `M` Givens rotations
/// per sample, starting from `S = delta^{-1/2} I`: any `S` gives a positive
/// semidefinite `P`, and the gain vector and conversion factor fall out of the rotated
/// array with no back-substitution. Without excitation `P` grows as `lambda^{-n}`, so the
/// entries of `S` are clamped to `delta^{-1/2} / sqrt(epsilon)` (`epsilon` the
/// element's machine epsilon), far above anything an excited run reaches, so silent
/// input cannot overflow it.
///
/// Memory, in the caller's buffer ([`buffer_len`](Self::buffer_len)): taps, a doubled
/// input history, the packed factor `S` (`M (M + 1) / 2` entries) and an `M`-entry gain
/// vector, each entry one vector of lanes. Cost per sample: about `5 M^2 / 2` multiply-
/// adds, `M` square roots and `M` divisions.
#[derive(Debug, Clone, Copy)]
pub struct Rls<V> {
    len: usize,
    pos: usize,
    inv_sqrt_lambda: V,
    s0: V,
    cap: V,
    /// `S` still needs its initial value.
    fresh: bool,
}

#[thermite::no_panic_all]
impl<V: FloatVector> Rls<V> {
    /// A filter of `len` taps per lane (all zero until set) with forgetting factor
    /// `lambda` and regularization `delta` on every lane.
    ///
    /// # Panics
    ///
    /// If `len` is zero, `lambda` is not in `(0, 1]`, `delta` is not positive or
    /// [`buffer_len`](Self::buffer_len) would overflow `usize`.
    #[inline(always)]
    #[may_panic]
    pub fn new(len: usize, lambda: V::Element, delta: V::Element) -> Self {
        assert!(len > 0, "at least one tap");
        // `buffer_len` is at most `5 len^2 V::LANES`.
        assert!(
            len.checked_mul(len).and_then(|n| n.checked_mul(5 * V::LANES)).is_some(),
            "buffer length overflows usize"
        );
        assert!(lambda > V::Element::ZERO && lambda <= V::Element::ONE, "lambda must be in (0, 1]");
        assert!(delta > V::Element::ZERO, "delta must be positive");
        let s0 = V::ONE / V::splat(delta).sqrt();
        Self {
            len,
            pos: 0,
            inv_sqrt_lambda: V::ONE / V::splat(lambda).sqrt(),
            s0,
            cap: s0 / V::splat(V::Element::SQRT_EPSILON),
            fresh: true,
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

    /// Entries of `S`.
    #[inline(always)]
    fn tri(&self) -> usize {
        self.len * (self.len + 1) / 2
    }

    /// Length of the buffer this filter needs, in elements.
    #[inline(always)]
    pub fn buffer_len(&self) -> usize {
        (4 * self.len + self.tri()) * V::LANES
    }

    /// Loads `taps` (`len` or fewer, the rest zero) as lane `lane`'s initial taps
    /// `w(0)`. Tap `k` multiplies `x(n - k)`.
    ///
    /// # Panics
    ///
    /// If `taps` is longer than `len` or `lane` is out of range.
    #[inline(always)]
    #[may_panic]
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
    #[may_panic]
    pub fn taps(&self, buf: &[V::Element], lane: usize, out: &mut [V::Element]) {
        let l = V::LANES;
        assert!(out.len() == self.len && lane < l, "wrong tap count or lane out of range");
        for (k, o) in out.iter_mut().enumerate() {
            *o = buf[(self.len - 1 - k) * l + lane];
        }
    }

    /// Takes input `x` and desired `d` per lane and updates the taps to the least
    /// squares solution including this sample. Returns the a priori output `y` and
    /// error `e = d - y` (from the taps before the update).
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    /// [`adapt_unchecked`](Self::adapt_unchecked) is the form with no panic.
    #[inline(always)]
    #[may_panic]
    pub fn adapt(&mut self, buf: &mut [V::Element], x: V, d: V) -> (V, V) {
        assert!(buf.len() >= self.buffer_len(), "buffer shorter than buffer_len()");
        // SAFETY: just checked.
        unsafe { self.adapt_unchecked(buf, x, d) }
    }

    /// [`adapt`](Self::adapt) with no bounds checks on `buf`: nothing in it can panic.
    ///
    /// # Safety
    ///
    /// `buf` holds at least [`buffer_len`](Self::buffer_len) elements.
    #[inline(always)]
    pub unsafe fn adapt_unchecked(&mut self, buf: &mut [V::Element], x: V, d: V) -> (V, V) {
        let (l, m, pos) = (V::LANES, self.len, self.pos);
        let tri = self.tri();
        // SAFETY: `buf` holds `(4 m + tri) l` elements (contract; `new` rules out
        // overflow): taps `m l`, history `2 m l`, `S` `tri l`, gain `m l`, in order.
        let (w, hist, s, kg) = unsafe {
            let (w, rest) = buf.split_at_mut_unchecked(m * l);
            let (hist, rest) = rest.split_at_mut_unchecked(2 * m * l);
            let (s, rest) = rest.split_at_mut_unchecked(tri * l);
            (w, hist, s, rest.get_unchecked_mut(..m * l))
        };
        if self.fresh {
            init_factor::<V>(s, m, self.s0);
            self.fresh = false;
        }

        let h = hist.as_mut_ptr();
        // SAFETY: `hist` holds `2 m l` elements and `pos < m` (0 in `new` and `reset`,
        // wrapped at `m` on every advance), so both rows end by `2 m l`.
        unsafe {
            x.store_unaligned(h.add(pos * l));
            x.store_unaligned(h.add((pos + m) * l));
        }
        // SAFETY: as above, the regressor ends at `(pos + 1 + m) l <= 2 m l`.
        let u = unsafe { hist.get_unchecked((pos + 1) * l..(pos + 1 + m) * l) };
        self.pos = if pos + 1 == m { 0 } else { pos + 1 };

        let mut y = V::ZERO;
        for (wk, uk) in w.chunks_exact(l).zip(u.chunks_exact(l)) {
            y = V::from_slice(wk).mul_adde(V::from_slice(uk), y);
        }
        let e = d - y;

        // Column `j` of `S` is entries `col..col + m - j` (`col` the sum of the earlier
        // columns' `m - j'`), all below `tri`; `u` and `kg` hold `m` entries.
        let (sp, up, kp) = (s.as_mut_ptr(), u.as_ptr(), kg.as_mut_ptr());

        // `a^T = lambda^{-1/2} u^T S` goes into `kg`, which the rotations then rebuild
        // from the bottom up: rotation `j` reads `a_j` and leaves rows `j..` of the gain.
        let mut col = 0;
        for j in 0..m {
            let mut a = V::ZERO;
            for i in j..m {
                // SAFETY: entry `col + i - j` is in column `j` of `S`, and `i < m`.
                let (si, ui) = unsafe { (V::load_unaligned(sp.add((col + i - j) * l)), V::load_unaligned(up.add(i * l))) };
                a = si.mul_adde(ui, a);
            }
            // SAFETY: `j < m`.
            unsafe { (a * self.inv_sqrt_lambda).store_unaligned(kp.add(j * l)) };
            col += m - j;
        }

        let (isl, cap) = (self.inv_sqrt_lambda, self.cap);
        let mut x0 = V::ONE;
        for j in (0..m).rev() {
            col -= m - j;
            // SAFETY: `j < m`.
            let aj = unsafe { V::load_unaligned(kp.add(j * l)) };
            let r = x0.mul_adde(x0, aj * aj).sqrt();
            let inv = V::ONE / r;
            let (c, sn) = (x0 * inv, aj * inv);
            x0 = r;
            // Row `j` of the gain starts at zero (its slot held `a_j`).
            // SAFETY: entry `col` heads column `j` of `S`, and `j < m`.
            unsafe {
                let sij = V::load_unaligned(sp.add(col * l)) * isl;
                (c * sij).max(-cap).min(cap).store_unaligned(sp.add(col * l));
                (sn * sij).store_unaligned(kp.add(j * l));
            }
            for i in j + 1..m {
                let at = (col + i - j) * l;
                // SAFETY: entry `col + i - j` is in column `j` of `S`, and `i < m`.
                unsafe {
                    let sij = V::load_unaligned(sp.add(at)) * isl;
                    let gi = V::load_unaligned(kp.add(i * l));
                    c.mul_sube(sij, sn * gi).max(-cap).min(cap).store_unaligned(sp.add(at));
                    c.mul_adde(gi, sn * sij).store_unaligned(kp.add(i * l));
                }
            }
        }

        let step = e / x0;
        for (wk, gk) in w.chunks_exact_mut(l).zip(kg.chunks_exact(l)) {
            V::from_slice(gk).mul_adde(step, V::from_slice(wk)).copy_to_slice(wk);
        }
        (y, e)
    }

    /// [`adapt`](Self::adapt) over time-major rows of `V::LANES` samples: `x` and `d`
    /// in, the a priori errors out in `e` (all the same length, a whole number of rows).
    ///
    /// # Panics
    ///
    /// If the lengths differ or are not whole rows.
    #[inline(always)]
    #[may_panic]
    pub fn run(&mut self, buf: &mut [V::Element], x: &[V::Element], d: &[V::Element], e: &mut [V::Element]) {
        run_rls::<V>(self, buf, x, d, e);
    }

    /// Clears the history and returns `S` to `delta^{-1/2} I` (the least squares problem
    /// restarts), keeping the taps as the new `w(0)`.
    ///
    /// # Panics
    ///
    /// If `buf` is shorter than [`buffer_len`](Self::buffer_len).
    #[inline(always)]
    #[may_panic]
    pub fn reset(&mut self, buf: &mut [V::Element]) {
        let l = V::LANES;
        buf[self.len * l..3 * self.len * l].fill(V::Element::ZERO);
        self.pos = 0;
        self.fresh = true;
    }
}

/// `S = s0 I`, packed lower triangle by columns.
#[inline(always)]
#[thermite::no_panic]
fn init_factor<V: FloatVector>(s: &mut [V::Element], m: usize, s0: V) {
    let l = V::LANES;
    s.fill(V::Element::ZERO);
    // Column `j` holds `m - j` entries, the diagonal first. `s` holds the whole
    // triangle, so the early return is unreachable.
    let mut rest = s;
    for j in 0..m {
        let Some((col, tail)) = core::mem::take(&mut rest).split_at_mut_checked((m - j) * l) else {
            return;
        };
        if let Some(diag) = col.get_mut(..l) {
            s0.copy_to_slice(diag);
        }
        rest = tail;
    }
}

#[thermite::dispatch(V, outline)]
fn run_rls<V: FloatVector>(
    rls: &mut Rls<V>,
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
    for t in (0..x.len()).step_by(l) {
        let (_, err) = rls.adapt(buf, V::from_slice(&x[t..][..l]), V::from_slice(&d[t..][..l]));
        err.copy_to_slice(&mut e[t..][..l]);
    }
}
