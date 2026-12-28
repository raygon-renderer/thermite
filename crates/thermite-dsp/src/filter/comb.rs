//! IIR comb filters: notches or peaks at every multiple of a fundamental.

use core::marker::PhantomData;

use thermite::math::TranscendentalMath;
use thermite::math::policy::Policy;
use thermite::prelude::*;
use thermite::register::well_formed::WellFormedFloatElement;

use super::Fx1;

use crate::delay::RowCursor;
use crate::math::flush;
use crate::node::SliceNode;

/// Coefficients of a [`Comb`]: `$H(z) = (b_0 + b_N z^{-N}) / (1 + a_N z^{-N})$`. Storage `S`
/// is a scalar (one design for every lane) or a vector (one per lane). See the
/// [module docs](crate::filter#coefficient-storage).
#[derive(Debug, Clone, Copy, thermite::Promote)]
pub struct CombCoefs<S> {
    /// Gain of the current input.
    pub b0: S,
    /// Gain of the input `N` samples ago.
    pub bn: S,
    /// Feedback of the state `N` samples ago (the denominator's `$z^{-N}$` coefficient).
    pub an: S,
}

coefs_storage!(CombCoefs { b0, bn, an });

#[thermite::no_panic_all]
impl<F: WellFormedFloatElement> CombCoefs<F> {
    /// Notches of quality `q` at every multiple of the fundamental (`pass_zero` false:
    /// DC is notched too) or halfway between them (true).
    ///
    /// Computed in the 1-lane register of ISA `S` ([`Fx1`]). [`notch_v`](Self::notch_v)
    /// takes per-lane or composite values.
    #[inline(always)]
    pub fn notch<S: FloatSimd<F>>(q: F, pass_zero: bool) -> Self
    where
        Fx1<S, F>: TranscendentalMath + GenericVector<Element = F>,
    {
        CombCoefs::<Fx1<S, F>>::iircomb(<Fx1<S, F>>::splat(q), false, pass_zero).lane0()
    }

    /// Unit peaks of quality `q` at every multiple of the fundamental (`pass_zero` false,
    /// DC included) or halfway between them (true).
    ///
    /// Computed in the 1-lane register of ISA `S` ([`Fx1`]). [`peak_v`](Self::peak_v)
    /// takes per-lane or composite values.
    #[inline(always)]
    pub fn peak<S: FloatSimd<F>>(q: F, pass_zero: bool) -> Self
    where
        Fx1<S, F>: TranscendentalMath + GenericVector<Element = F>,
    {
        CombCoefs::<Fx1<S, F>>::iircomb(<Fx1<S, F>>::splat(q), true, pass_zero).lane0()
    }
}

#[thermite::no_panic_all]
impl<V: TranscendentalMath> CombCoefs<V> {
    /// `scipy.signal.iircomb` (MATLAB's `iircomb`), for a period of `N` samples and quality
    /// `q`, as fraction of the fundamental: each notch or peak is `1 / q` of the fundamental
    /// wide at -3 dB. With `$\beta = \tan(\pi / (2 q))$` (which does not depend on `N`),
    /// `$a = (1 - \beta) / (1 + \beta)$`. Notches put zeros at every multiple of the
    /// fundamental (`pass_zero` false) or between them (true), peaks the reverse.
    #[inline(always)]
    fn iircomb(q: V, peak: bool, pass_zero: bool) -> Self {
        let beta = (V::PI / (q + q)).tan();
        let d = V::ONE / (V::ONE + beta);
        let a = (V::ONE - beta) * d;
        let (b, c) = if peak { (beta * d, -(beta * d)) } else { (d, d) };
        let negative = peak == pass_zero;
        let sgn = if negative { -V::ONE } else { V::ONE };
        Self {
            b0: b,
            bn: sgn * c,
            an: sgn * a,
        }
    }

    /// As [`notch`](CombCoefs::notch), from a `q` that converts into `V`: per lane, or a
    /// composite whose derivatives carry through the design.
    #[inline(always)]
    pub fn notch_v<A: IntoVector<V>>(q: A, pass_zero: bool) -> Self {
        Self::iircomb(q.into_vector(), false, pass_zero)
    }

    /// As [`peak`](CombCoefs::peak), from a `q` that converts into `V`: per lane, or a
    /// composite whose derivatives carry through the design.
    #[inline(always)]
    pub fn peak_v<A: IntoVector<V>>(q: A, pass_zero: bool) -> Self {
        Self::iircomb(q.into_vector(), true, pass_zero)
    }
}

/// An IIR comb with a period of `N` samples shared by every lane, in the canonical form
/// `$w_n = x_n - a_N w_{n-N}$`, `$y_n = b_0 w_n + b_N w_{n-N}$`: one ring of `N` rows
/// (`[row][lane]`) in the caller's slice. Runs in `V` with coefficients stored as `S`
/// (scalar or per lane).
#[derive(Debug, Clone, Copy)]
pub struct Comb<V, S = V> {
    /// Coefficients, replaceable between samples.
    pub coefs: CombCoefs<S>,
    /// `period` rows.
    cursor: RowCursor,
    _v: PhantomData<fn() -> V>,
}

#[thermite::no_panic_all]
impl<V, S> Comb<V, S> {
    /// A comb with a period of `period` samples (`sample_rate / fundamental`).
    ///
    /// # Panics
    ///
    /// If `period` is zero.
    #[inline(always)]
    #[may_panic]
    pub fn new(coefs: CombCoefs<S>, period: usize) -> Self {
        assert!(period > 0, "period must be nonzero");
        Self {
            coefs,
            cursor: RowCursor::new(period),
            _v: PhantomData,
        }
    }
}

#[thermite::no_panic_all]
impl<V: FloatVector, S: IntoVector<V>> SliceNode<V> for Comb<V, S> {
    const LATENCY: usize = 4;
    const FMA_OPS: usize = 2;

    #[inline(always)]
    fn buffer_len(&self) -> usize {
        self.cursor.buffer_len_for(V::LANES)
    }

    // Indexes the caller's buffer, checked. `tick_unchecked_p` is the form with no panic.
    #[inline(always)]
    #[may_panic]
    fn tick_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let l = V::LANES;
        let row = &mut buf[self.cursor.row() * l..][..l];
        let old = V::from_slice(row);
        let c: CombCoefs<V> = self.coefs.into_vector();
        let w = flush::<V, P>(c.an.nmul_adde(old, x));
        w.copy_to_slice(row);
        self.cursor.step();
        c.b0.mul_adde(w, c.bn * old)
    }

    #[inline(always)]
    unsafe fn tick_unchecked_p<P: Policy>(&mut self, buf: &mut [V::Element], x: V) -> V {
        let l = V::LANES;
        // SAFETY: `buf` holds `buffer_len` elements, which therefore did not saturate (no
        // buffer holds `usize::MAX` of them), so `offset`'s row is inside it (proved in
        // `delay::rings`).
        let row = unsafe { buf.as_mut_ptr().add(self.cursor.offset(l)) };
        // SAFETY: `row` is a whole row of `buf`, as above.
        let old = unsafe { V::load_unaligned(row) };
        let c: CombCoefs<V> = self.coefs.into_vector();
        let w = flush::<V, P>(c.an.nmul_adde(old, x));
        // SAFETY: as above.
        unsafe { w.store_unaligned(row) };
        self.cursor.step();
        c.b0.mul_adde(w, c.bn * old)
    }

    #[inline(always)]
    #[may_panic]
    fn reset(&mut self, buf: &mut [V::Element]) {
        buf[..self.cursor.buffer_len_for(V::LANES)].fill(V::Element::ZERO);
        self.cursor.rewind();
    }
}
