use thermite::element::FloatElementWithBits;
use thermite::vector::{FloatVectorWithBits, NumericVector};

use crate::map_reduce::MapReduceKernel;

pub struct ScalarDotProductKernel;
pub struct ScalarDotProductKahanKernel;
pub struct ComplexDotProductKernel<const CONJ: bool>;
pub struct ComplexDotProductKahanKernel<const CONJ: bool>;

impl<T: FloatElementWithBits> MapReduceKernel<T, 2, 1> for ScalarDotProductKernel {
    #[inline(always)]
    fn map<V: FloatVectorWithBits<Element = T>>(&self, v: [V; 2]) -> [V; 1] {
        [v[0] * v[1]]
    }

    #[inline(always)]
    fn reduce<V: FloatVectorWithBits<Element = T>>(&self, acc: [V; 1], v: [V; 1]) -> [V; 1] {
        [acc[0] + v[0]]
    }

    #[inline(always)]
    fn reduce_scalar<V: FloatVectorWithBits<Element = T>>(&self, v: [V; 1]) -> [T; 1] {
        [v[0].sum_elements()]
    }

    const INTERMEDIATES: usize = 0;

    #[inline(always)]
    fn map_reduce<V: FloatVectorWithBits<Element = T>>(&self, acc: [V; 1], v: [V; 2]) -> [V; 1] {
        [v[0].mul_adde(v[1], acc[0])]
    }
}

impl<T: FloatElementWithBits> MapReduceKernel<T, 2, 2> for ScalarDotProductKahanKernel {
    #[inline(always)]
    fn filter<V: FloatVectorWithBits<Element = T>>(&self, v: [V; 2]) -> [V; 2] {
        // combine compensation into sum before further processing
        [v[0] + v[1], <V as NumericVector>::ZERO]
    }

    #[inline(always)]
    fn map<V: FloatVectorWithBits<Element = T>>(&self, v: [V; 2]) -> [V; 2] {
        // Return product and zero compensation
        [v[0] * v[1], <V as NumericVector>::ZERO]
    }

    #[inline(always)]
    fn reduce<V: FloatVectorWithBits<Element = T>>(&self, a: [V; 2], b: [V; 2]) -> [V; 2] {
        // Knuth's TwoSum, through core, for two reasons.
        //
        // Correctness of the residual: Dekker's two-operation form `(sum - a[0]) - b[0]`
        // is only exact when `|a[0]| >= |b[0]|`. Here the two operands are _partial
        // accumulators_ meeting at a tree join, with no ordering between them, so that
        // precondition does not hold. Knuth's form is unconditional.
        //
        // And survival: an error-free transformation spelled with `+` and `-` is folded to
        // zero by `algebraic-scalar` on the scalar backend, which would silently turn this
        // kernel back into the uncompensated one. `FloatVectorWithBits::two_sum` is
        // overridden strict per backend and is immune.
        let (sum, err) = a[0].two_sum(b[0]);
        let comp = a[1] + b[1] + err;

        [sum, comp]
    }

    const INTERMEDIATES: usize = 2;

    #[inline(always)]
    fn reduce_scalar<V: FloatVectorWithBits<Element = T>>(&self, v: [V; 2]) -> [T; 2] {
        [v[0].sum_elements(), v[1].sum_elements()]
    }

    #[inline(always)]
    fn map_reduce<V: FloatVectorWithBits<Element = T>>(&self, acc: [V; 2], v: [V; 2]) -> [V; 2] {
        let prod = v[0] * v[1];

        // Kahan summation:  y = prod - c;  t = sum + y;  c = (t - sum) - y;  sum = t
        //
        // The last step is a TwoSum residual and goes through core rather than being
        // spelled out (see `reduce` for why). `two_sum` returns `(t, e)` with
        // `t + e == sum + y` exactly, and Kahan's `c` is `(t - sum) - y`, which is `-e`.
        let y = prod - acc[1];
        let (t, e) = acc[0].two_sum(y);

        [t, -e]
    }
}

impl<T: FloatElementWithBits, const CONJ: bool> MapReduceKernel<T, 4, 2> for ComplexDotProductKernel<CONJ> {
    #[inline(always)]
    fn map<V: FloatVectorWithBits<Element = T>>(&self, v: [V; 4]) -> [V; 2] {
        if const { CONJ } {
            // conjugate: (a_re + i*a_im) * (b_re - i*b_im) = a_re*b_re + a_im*b_im + i*(a_re*b_im - a_im*b_re)
            [v[0].mul_adde(v[2], v[1] * v[3]), v[0].mul_sube(v[3], v[1] * v[2])]
        } else {
            // no conjugate: (a_re + i*a_im) * (b_re + i*b_im) = a_re*b_re - a_im*b_im + i*(a_re*b_im + a_im*b_re)
            [v[0].mul_sube(v[2], v[1] * v[3]), v[0].mul_adde(v[3], v[1] * v[2])]
        }
    }

    #[inline(always)]
    fn reduce<V: FloatVectorWithBits<Element = T>>(&self, a: [V; 2], b: [V; 2]) -> [V; 2] {
        [a[0] + b[0], a[1] + b[1]]
    }

    #[inline(always)]
    fn reduce_scalar<V: FloatVectorWithBits<Element = T>>(&self, v: [V; 2]) -> [T; 2] {
        [v[0].sum_elements(), v[1].sum_elements()]
    }

    const INTERMEDIATES: usize = 0;

    #[inline(always)]
    fn map_reduce<V: FloatVectorWithBits<Element = T>>(&self, acc: [V; 2], v: [V; 4]) -> [V; 2] {
        let re = if const { CONJ } {
            // conjugate: re += a_re * b_re + a_im * b_im
            v[0].mul_adde(v[2], v[1].mul_adde(v[3], acc[0]))
        } else {
            // no conjugate: re += a_re * b_re - a_im * b_im
            v[0].mul_adde(v[2], v[1].nmul_adde(v[3], acc[0]))
        };

        let im = if const { CONJ } {
            // conjugate: im += a_re * b_im - a_im * b_re
            v[0].mul_adde(v[3], v[1].nmul_adde(v[2], acc[1]))
        } else {
            // no conjugate: im += a_re * b_im + a_im * b_re
            v[0].mul_adde(v[3], v[1].mul_adde(v[2], acc[1]))
        };

        [re, im]
    }
}

impl<T: FloatElementWithBits, const CONJ: bool> MapReduceKernel<T, 4, 4> for ComplexDotProductKahanKernel<CONJ> {
    #[inline(always)]
    fn filter<V: FloatVectorWithBits<Element = T>>(&self, v: [V; 4]) -> [V; 4] {
        // combine compensation into sum before further processing
        let sum_re = v[0] + v[2];
        let sum_im = v[1] + v[3];

        [sum_re, sum_im, <V as NumericVector>::ZERO, <V as NumericVector>::ZERO]
    }

    #[inline(always)]
    fn map<V: FloatVectorWithBits<Element = T>>(&self, v: [V; 4]) -> [V; 4] {
        let (prod_re, prod_im) = if const { CONJ } {
            (v[0].mul_adde(v[2], v[1] * v[3]), v[0].mul_sube(v[3], v[1] * v[2]))
        } else {
            (v[0].mul_sube(v[2], v[1] * v[3]), v[0].mul_adde(v[3], v[1] * v[2]))
        };

        // Return product and zero-initialized compensation vectors
        [prod_re, prod_im, <V as NumericVector>::ZERO, <V as NumericVector>::ZERO]
    }

    #[inline(always)]
    fn reduce<V: FloatVectorWithBits<Element = T>>(&self, a: [V; 4], b: [V; 4]) -> [V; 4] {
        // Both halves through core's TwoSum, for the reasons in
        // `ScalarDotProductKahanKernel::reduce`: the operands are partial accumulators with
        // no ordering, so Dekker's form was not licensed, and a hand-spelled residual does
        // not survive `algebraic-scalar`.
        let (sum_re, err_re) = a[0].two_sum(b[0]);
        let comp_re = a[2] + b[2] + err_re;

        let (sum_im, err_im) = a[1].two_sum(b[1]);
        let comp_im = a[3] + b[3] + err_im;

        [sum_re, sum_im, comp_re, comp_im]
    }

    #[inline(always)]
    fn reduce_scalar<V: FloatVectorWithBits<Element = T>>(&self, v: [V; 4]) -> [T; 4] {
        // We sum the elements of the vectors.
        // The result is [TotalSumRe, TotalSumIm, TotalCompRe, TotalCompIm]
        // The caller is responsible for the final application of Comp to Sum if desired.
        [
            v[0].sum_elements(),
            v[1].sum_elements(),
            v[2].sum_elements(),
            v[3].sum_elements(),
        ]
    }

    const INTERMEDIATES: usize = 1;

    #[inline(always)]
    fn map_reduce<V: FloatVectorWithBits<Element = T>>(&self, acc: [V; 4], v: [V; 4]) -> [V; 4] {
        // 1. Calculate Product
        let (prod_re, prod_im) = if const { CONJ } {
            (v[0].mul_adde(v[2], v[1] * v[3]), v[0].mul_sube(v[3], v[1] * v[2]))
        } else {
            (v[0].mul_sube(v[2], v[1] * v[3]), v[0].mul_adde(v[3], v[1] * v[2]))
        };

        // 2. Kahan summation, both halves. `two_sum` gives `(t, e)` with `t + e` the exact
        //    sum, and Kahan's `c = (t - sum) - y` is `-e`. Through core so the residual
        //    survives `algebraic-scalar`. See `ScalarDotProductKahanKernel::reduce`.
        let y_re = prod_re - acc[2];
        let (sum_re, e_re) = acc[0].two_sum(y_re);

        let y_im = prod_im - acc[3];
        let (sum_im, e_im) = acc[1].two_sum(y_im);

        [sum_re, sum_im, -e_re, -e_im]
    }
}
