//! Many splines over one shared knot set, evaluated with lanes as splines.

use core::marker::PhantomData;

use thermite::prelude::*;

use crate::{Basis, Knots, SplineVector, coeff_count, segment_start};
use thermite_curves::util::index_splat;

/// `splines` splines sharing one knot set, coefficients stored row-major:
/// `coeffs[j * stride + s]` is coefficient `j` of spline `s`.
///
/// Row `j` holds coefficient `j` of every spline, so all splines at one `x`
/// read `WIDTH` contiguous rows, and the basis weights are computed once per
/// point and shared by every spline. `stride >= splines`, and the padding lanes
/// are evaluated like any other and their outputs are unspecified. Kernels
/// that load whole vectors need `stride` to be a multiple of `V::LANES`.
/// Padding it to a multiple of 16 covers every backend.
#[derive(Debug)]
pub struct SplineBank<'a, E, K, B> {
    knots: K,
    coeffs: &'a [E],
    splines: usize,
    stride: usize,
    _basis: PhantomData<B>,
}

#[thermite::no_panic_all]
impl<E, K: Clone, B> Clone for SplineBank<'_, E, K, B> {
    fn clone(&self) -> Self {
        Self {
            knots: self.knots.clone(),
            coeffs: self.coeffs,
            splines: self.splines,
            stride: self.stride,
            _basis: PhantomData,
        }
    }
}

#[thermite::no_panic_all]
impl<'a, E: FloatElement, K: Knots<E>, B: Basis> SplineBank<'a, E, K, B> {
    /// # Panics
    ///
    /// If `splines` is zero, `stride < splines`, `coeffs.len() != ((segments - 1) * STRIDE + WIDTH) * stride`,
    /// or `coeffs` is longer than `i32::MAX`.
    #[may_panic]
    pub fn new(knots: K, coeffs: &'a [E], splines: usize, stride: usize) -> Self {
        assert!(splines > 0, "at least one spline");
        assert!(stride >= splines, "stride must cover every spline");
        let rows = coeff_count::<B>(knots.segments());
        assert_eq!(
            Some(coeffs.len()),
            rows.checked_mul(stride),
            "coefficients must be rows * stride"
        );
        assert!(coeffs.len() <= i32::MAX as usize, "too many coefficients");
        Self {
            knots,
            coeffs,
            splines,
            stride,
            _basis: PhantomData,
        }
    }

    pub fn knots(&self) -> &K {
        &self.knots
    }

    pub fn splines(&self) -> usize {
        self.splines
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Every spline at one point: `out[s] = spline_s(x)` for `s < stride`.
    ///
    /// # Panics
    ///
    /// If `out.len() != stride`, or `stride` is not a multiple of `V::LANES`.
    #[inline(always)]
    #[may_panic]
    pub fn eval_at<V: SplineVector<Element = E>>(&self, x: E, out: &mut [E]) {
        self.check_rows::<V>(out.len(), 1);
        eval_at::<V, K, B>(self, x, out);
    }

    /// Every spline at every point: `out[p * stride + s] = spline_s(xs[p])`.
    ///
    /// Each point is located once and its weights are reused across all
    /// `stride / LANES` spline vectors, so the inner loop is `WIDTH` loads and
    /// `WIDTH` FMAs per output vector.
    ///
    /// # Panics
    ///
    /// If `out.len() != xs.len() * stride`, or `stride` is not a multiple of
    /// `V::LANES`.
    #[inline(always)]
    #[may_panic]
    pub fn eval_grid<V: SplineVector<Element = E>>(&self, xs: &[E], out: &mut [E]) {
        self.check_rows::<V>(out.len(), xs.len());
        eval_grid::<V, K, B>(self, xs, out);
    }

    /// [`eval_grid`](Self::eval_grid) that evaluates consecutive points in the
    /// same segment two at a time, loading each row vector once for both.
    ///
    /// **Prototype.** It halves row loads only where neighbouring points share
    /// a segment (sorted or dense `xs`). On random points it matches
    /// `eval_grid`. Same panics as `eval_grid`.
    #[inline(always)]
    #[may_panic]
    pub fn eval_grid_tiled<V: SplineVector<Element = E>>(&self, xs: &[E], out: &mut [E]) {
        self.check_rows::<V>(out.len(), xs.len());
        eval_grid_tiled::<V, K, B>(self, xs, out);
    }

    /// Splines `first .. first + LANES`, lane `l` at its own `x[l]`.
    ///
    /// Each lane has its own segment, so the reads are strided gathers.
    ///
    /// # Panics
    ///
    /// If `first + V::LANES > stride`.
    #[inline(always)]
    #[may_panic]
    pub fn eval_lanes<V: SplineVector<Element = E>>(&self, first: usize, x: V) -> V {
        assert!(
            crate::layout::lanes_fit(first, V::LANES, self.stride),
            "lanes run past the stride"
        );
        let (i, t) = self.knots.locate(x);
        let w = B::weights(t);
        let w = w.as_ref();
        let stride = index_splat::<V>(self.stride);
        let mut idx = segment_start::<V, B>(i) * stride + index_splat::<V>(first) + V::Unsigned::indexed();
        let ptr = self.coeffs.as_ptr();
        // SAFETY: row i * STRIDE + k < rows and column first + l < stride, so every
        // index is below rows * stride = coeffs.len().
        if const { B::WIDTH == 4 } {
            let (i1, i2) = (idx + stride, idx + stride + stride);
            let i3 = i2 + stride;
            let c = unsafe {
                [
                    <V::Unsigned as VectorIndices<V>>::gather_ptr(ptr, idx),
                    <V::Unsigned as VectorIndices<V>>::gather_ptr(ptr, i1),
                    <V::Unsigned as VectorIndices<V>>::gather_ptr(ptr, i2),
                    <V::Unsigned as VectorIndices<V>>::gather_ptr(ptr, i3),
                ]
            };
            return w[3].mul_adde(c[3], w[2].mul_adde(c[2], w[1].mul_adde(c[1], w[0] * c[0])));
        }
        let mut acc = w[0] * unsafe { <V::Unsigned as VectorIndices<V>>::gather_ptr(ptr, idx) };
        for wk in &w[1..] {
            idx = idx + stride;
            acc = wk.mul_adde(unsafe { <V::Unsigned as VectorIndices<V>>::gather_ptr(ptr, idx) }, acc);
        }
        acc
    }

    #[inline(always)]
    #[may_panic]
    fn check_rows<V: GenericVector>(&self, out_len: usize, points: usize) {
        assert_eq!(
            Some(out_len),
            points.checked_mul(self.stride),
            "out must be points * stride"
        );
        assert!(self.stride % V::LANES == 0, "stride must be a multiple of V::LANES");
    }

    /// One point, every spline. `out.len() == stride`, `stride % LANES == 0`.
    #[inline(always)]
    fn eval_row<V: SplineVector<Element = E>>(&self, x: E, out: &mut [E]) {
        let (seg, w) = self.point::<V>(x);
        self.eval_row_at(seg, w.as_ref(), out);
    }

    /// [`eval_row`](Self::eval_row) with the point already located.
    #[inline(always)]
    fn eval_row_at<V: SplineVector<Element = E>>(&self, seg: usize, w: &[V], out: &mut [E]) {
        let stride = self.stride;
        let row0 = seg * B::STRIDE;
        // `locate` keeps seg < segments and `new` checked the table, so the
        // rows exist. Same range check as indexing, without the panic.
        let Some(rows) = self.coeffs.get(row0 * stride..(row0 + B::WIDTH) * stride) else {
            return;
        };
        let (src, dst) = (rows.as_ptr(), out.as_mut_ptr());
        let mut c = 0;
        if const { B::WIDTH == 4 } {
            // Literal indices: LLVM leaves the generic tap loop below rolled,
            // with the weights spilled to the stack. `w` is B::weights, WIDTH long.
            let &[w0, w1, w2, w3, ..] = w else {
                return;
            };
            // SAFETY: `rows` is exactly 4 * stride long.
            let (r0, r1, r2, r3) = unsafe { (src, src.add(stride), src.add(2 * stride), src.add(3 * stride)) };
            while c < stride {
                // SAFETY: c + LANES <= stride, so each load stays in its row and
                // the store inside `out`.
                unsafe {
                    let acc = w0 * V::load_unaligned(r0.add(c));
                    let acc = w1.mul_adde(V::load_unaligned(r1.add(c)), acc);
                    let acc = w2.mul_adde(V::load_unaligned(r2.add(c)), acc);
                    w3.mul_adde(V::load_unaligned(r3.add(c)), acc)
                        .store_unaligned(dst.add(c));
                }
                c += V::LANES;
            }
            return;
        }
        self.combine_rows(src, w, dst);
    }

    /// Segment and weights of one point. Every lane of `locate`'s index is the
    /// same, and `locate` keeps it below `segments`.
    #[inline(always)]
    fn point<V: SplineVector<Element = E>>(&self, x: E) -> (usize, B::Taps<V>) {
        let (i, t) = self.knots.locate(V::splat(x));
        (i.extract::<0>().try_into().unwrap_or(0), B::weights(t))
    }

    /// [`point`](Self::point) of an optional `x`, hand-written so no closure sits
    /// in dispatched code.
    #[inline(always)]
    fn point_opt<V: SplineVector<Element = E>>(&self, x: Option<&E>) -> Option<(usize, B::Taps<V>)> {
        match x {
            Some(&x) => Some(self.point::<V>(x)),
            None => None,
        }
    }

    /// Two points in the same segment, every spline: each row vector is loaded
    /// once and feeds both points. Width-4 bases only.
    #[inline(always)]
    fn eval_row_pair<V: SplineVector<Element = E>>(
        &self,
        seg: usize,
        wa: &[V],
        wb: &[V],
        out_a: &mut [E],
        out_b: &mut [E],
    ) {
        let stride = self.stride;
        let row0 = seg * B::STRIDE;
        // As in `eval_row_at`: the rows exist and both weight sets are 4 long.
        let Some(rows) = self.coeffs.get(row0 * stride..(row0 + 4) * stride) else {
            return;
        };
        let src = rows.as_ptr();
        let (da, db) = (out_a.as_mut_ptr(), out_b.as_mut_ptr());
        let (&[a0, a1, a2, a3, ..], &[b0, b1, b2, b3, ..]) = (wa, wb) else {
            return;
        };
        // SAFETY: `rows` is exactly 4 * stride long.
        let (r0, r1, r2, r3) = unsafe { (src, src.add(stride), src.add(2 * stride), src.add(3 * stride)) };
        let mut c = 0;
        while c < stride {
            // SAFETY: c + LANES <= stride, so each load stays in its row and both
            // stores inside their outputs.
            unsafe {
                let (c0, c1) = (V::load_unaligned(r0.add(c)), V::load_unaligned(r1.add(c)));
                let (c2, c3) = (V::load_unaligned(r2.add(c)), V::load_unaligned(r3.add(c)));
                a3.mul_adde(c3, a2.mul_adde(c2, a1.mul_adde(c1, a0 * c0)))
                    .store_unaligned(da.add(c));
                b3.mul_adde(c3, b2.mul_adde(c2, b1.mul_adde(c1, b0 * c0)))
                    .store_unaligned(db.add(c));
            }
            c += V::LANES;
        }
    }

    #[inline(always)]
    fn combine_rows<V: SplineVector<Element = E>>(&self, src: *const E, w: &[V], dst: *mut E) {
        let stride = self.stride;
        let mut c = 0;
        while c < stride {
            // SAFETY: c + LANES <= stride and k < WIDTH, so every load is inside
            // the segment's rows and every store inside `out`.
            unsafe {
                let mut acc = w[0] * V::load_unaligned(src.add(c));
                for (k, wk) in w.iter().enumerate().skip(1) {
                    acc = wk.mul_adde(V::load_unaligned(src.add(k * stride + c)), acc);
                }
                acc.store_unaligned(dst.add(c));
            }
            c += V::LANES;
        }
    }
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn eval_at<V: SplineVector, K: Knots<V::Element>, B: Basis>(
    bank: &SplineBank<'_, V::Element, K, B>,
    x: V::Element,
    out: &mut [V::Element],
) {
    bank.eval_row::<V>(x, out);
}

#[thermite::dispatch(V, outline)]
#[thermite::no_panic]
fn eval_grid<V: SplineVector, K: Knots<V::Element>, B: Basis>(
    bank: &SplineBank<'_, V::Element, K, B>,
    xs: &[V::Element],
    out: &mut [V::Element],
) {
    // `new` guarantees stride >= 1: the clamp never binds and removes the
    // zero-size panic.
    for (&x, o) in xs.iter().zip(out.chunks_exact_mut(bank.stride.max(1))) {
        bank.eval_row::<V>(x, o);
    }
}

#[thermite::dispatch(V, outline)]
fn eval_grid_tiled<V: SplineVector, K: Knots<V::Element>, B: Basis>(
    bank: &SplineBank<'_, V::Element, K, B>,
    xs: &[V::Element],
    out: &mut [V::Element],
) {
    let stride = bank.stride;
    let mut rows = out.chunks_exact_mut(stride);
    let mut xs = xs.iter();
    // The located point not yet written, carried when the next one is in
    // another segment.
    let mut held = bank.point_opt::<V>(xs.next());
    while let Some((seg, w)) = held {
        let a = rows.next().unwrap();
        held = bank.point_opt::<V>(xs.next());
        match held {
            Some((seg_b, w_b)) if seg_b == seg && const { B::WIDTH == 4 } => {
                bank.eval_row_pair::<V>(seg, w.as_ref(), w_b.as_ref(), a, rows.next().unwrap());
                held = bank.point_opt::<V>(xs.next());
            }
            _ => bank.eval_row_at::<V>(seg, w.as_ref(), a),
        }
    }
}
