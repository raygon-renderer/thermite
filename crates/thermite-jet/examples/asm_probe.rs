//! Codegen probe for the truncated-convolution multiply and division
//! recurrence.
//!
//! The question: do these loops unroll and const-fold
//! their indices, or fall off LLVM's unroll ladder into a rolled loop with
//! runtime index lookups?
//!
//! Inspect with:
//!
//! ```text
//! RUSTFLAGS="-C target-cpu=x86-64-v3" \
//!   cargo rustc -p thermite-jet --example asm_probe --release -- --emit=asm
//! ```
//!
//! Good output: a flat run of `vfmadd`/`vfnmadd` with no `jmp` back-edge.

// The wide probes return SIMD-typed structs from extern "C" fns. Nothing
// foreign ever calls them, and extern is only here to pin the symbol names.
#![allow(improper_ctypes_definitions)]

use thermite_jet::{DiagonalJet, TaylorJet};

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_c5(a: &[f64; 5], b: &[f64; 5], out: &mut [f64; 5]) {
    *out = (TaylorJet::from_coeffs(*a) * TaylorJet::from_coeffs(*b)).c;
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_c9(a: &[f64; 9], b: &[f64; 9], out: &mut [f64; 9]) {
    *out = (TaylorJet::from_coeffs(*a) * TaylorJet::from_coeffs(*b)).c;
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_c13(a: &[f64; 13], b: &[f64; 13], out: &mut [f64; 13]) {
    *out = (TaylorJet::from_coeffs(*a) * TaylorJet::from_coeffs(*b)).c;
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_c21(a: &[f64; 21], b: &[f64; 21], out: &mut [f64; 21]) {
    *out = (TaylorJet::from_coeffs(*a) * TaylorJet::from_coeffs(*b)).c;
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_div_c9(a: &[f64; 9], b: &[f64; 9], out: &mut [f64; 9]) {
    *out = (TaylorJet::from_coeffs(*a) / TaylorJet::from_coeffs(*b)).c;
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_div_c13(a: &[f64; 13], b: &[f64; 13], out: &mut [f64; 13]) {
    *out = (TaylorJet::from_coeffs(*a) / TaylorJet::from_coeffs(*b)).c;
}

#[unsafe(no_mangle)]
pub extern "C" fn diag_mul_k3n4(a: &DiagonalJet<f64, 3, 4>, b: &DiagonalJet<f64, 3, 4>) -> DiagonalJet<f64, 3, 4> {
    *a * *b
}

#[unsafe(no_mangle)]
pub extern "C" fn diag_mul_k4n8(a: &DiagonalJet<f64, 4, 8>, b: &DiagonalJet<f64, 4, 8>) -> DiagonalJet<f64, 4, 8> {
    *a * *b
}

fn main() {
    let a = [1.0, 2.0, 3.0, 4.0, 5.0];
    let b = [5.0, 4.0, 3.0, 2.0, 1.0];
    let mut out = [0.0; 5];
    jet_mul_c5(&a, &b, &mut out);
    println!("{out:?}");
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_add_c5(a: &[f64; 5], b: &[f64; 5], c: &[f64; 5], out: &mut [f64; 5]) {
    use thermite::vector::ops::MulAddExt;
    let (x, y, z) = (
        TaylorJet::from_coeffs(*a),
        TaylorJet::from_coeffs(*b),
        TaylorJet::from_coeffs(*c),
    );
    *out = x.mul_add(y, z).c;
}

// Three shapes of the same convolution, same calling convention, so the only
// difference is what the accumulator is seeded with:
//
//   jet_mul_v5              seeds all zero          (no addend)
//   jet_mul_add_v5          seeds from a FULL jet   (C live values)
//   jet_mul_add_primal_v5   seeds [a, 0, ..., 0]    (ONE live value)
//
// `Self::Primal` for `TaylorJet<Vector<f64>, C>` is `Vector<f64>` (a single
// vector, not a jet), so the primal form should be strictly cheaper than the
// full form: C-1 fewer live inputs, and C-1 output chains that can start from
// zero instead of from a loaded value.
type JV5 = TaylorJet<thermite::prelude::Vector<f64>, 5>;
type PV5 = thermite::prelude::Vector<f64>;

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_v5(a: &JV5, b: &JV5) -> JV5 {
    *a * *b
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_add_v5(a: &JV5, b: &JV5, c: &JV5) -> JV5 {
    use thermite::vector::ops::MulAddExt;
    a.mul_add(*b, *c)
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_add_primal_v5(a: &JV5, b: &JV5, c: &PV5) -> JV5 {
    use thermite::math::policy::DefaultPolicy;
    use thermite::math::specialized::SpecializedCoreMath;
    a.mul_add_primal::<DefaultPolicy>(*b, *c)
}

// Same three shapes at C = 13, where a lifted primal jet would be 12 zeros.
type JV13 = TaylorJet<thermite::prelude::Vector<f64>, 13>;

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_v13(a: &JV13, b: &JV13) -> JV13 {
    *a * *b
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_add_v13(a: &JV13, b: &JV13, c: &JV13) -> JV13 {
    use thermite::vector::ops::MulAddExt;
    a.mul_add(*b, *c)
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_mul_add_primal_v13(a: &JV13, b: &JV13, c: &PV5) -> JV13 {
    use thermite::math::policy::DefaultPolicy;
    use thermite::math::specialized::SpecializedCoreMath;
    a.mul_add_primal::<DefaultPolicy>(*b, *c)
}

// THE MEASUREMENTS THAT MATTER. Thermite is SIMD-first: the real element type
// is a wide vector, every coefficient is a full register, and SLP plays no
// part. Decisions about loop order and the primal-FMA spellings are made from
// these probes, not the scalar ones below.
mod wide {
    use thermite::backend::x86_v3::f64x4 as W;
    use thermite::math::policy::DefaultPolicy;
    use thermite::math::specialized::SpecializedCoreMath;
    use thermite::vector::ops::MulAddExt;
    use thermite_jet::TaylorJet;

    const C: usize = 13;
    type J = TaylorJet<W, C>;

    #[unsafe(no_mangle)]
    pub extern "C" fn w_mul(a: &J, b: &J) -> J {
        *a * *b
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn w_mul_add(a: &J, b: &J, c: &J) -> J {
        a.mul_add(*b, *c)
    }

    // The shipped override: uniform multiply, then redo c[0] fused.
    #[unsafe(no_mangle)]
    pub extern "C" fn w_mul_add_primal(a: &J, b: &J, c: &W) -> J {
        a.mul_add_primal::<DefaultPolicy>(*b, *c)
    }

    // What the default trait impl does: lift the addend to a constant jet and
    // run the general FMA. The C - 1 zero seeds should cost nothing here.
    #[unsafe(no_mangle)]
    pub extern "C" fn w_mul_add_lifted(a: &J, b: &J, c: &W) -> J {
        a.mul_add(*b, J::constant(*c))
    }

    // The shipped negated override: -(self * m), then redo c[0].
    #[unsafe(no_mangle)]
    pub extern "C" fn w_nmul_add_primal(a: &J, b: &J, c: &W) -> J {
        a.nmul_add_primal::<DefaultPolicy>(*b, *c)
    }

    // Negated-convolution spelling: nmul_adde sweeps from a lifted seed, no
    // whole-jet negation anywhere. -(fma chain) == fnma chain exactly.
    #[unsafe(no_mangle)]
    pub extern "C" fn w_nmul_add_conv(a: &J, b: &J, c: &W) -> J {
        a.nmul_add(*b, J::constant(*c))
    }

    // Candidate override: zero-seeded fnma convolution (bit-equal to
    // -(self * m) because negation distributes exactly), then redo c[0].
    #[unsafe(no_mangle)]
    pub extern "C" fn w_nmul_add_primal_v2(a: &J, b: &J, c: &W) -> J {
        let mut out = a.nmul_add(*b, J::ZERO);
        out.c[0] = a.c[0].nmul_adde(b.c[0], *c);
        out
    }

    // Candidate nmul_add_primal: outer-product fnma convolution from zero
    // seeds (bit-equal to -(self * m)), then redo c[0] against the addend.
    #[unsafe(no_mangle)]
    pub extern "C" fn w_nmul_add_primal_v3(a: &J, b: &J, c: &W) -> J {
        let (a, b) = (*a, *b);
        let mut out = J::ZERO;
        let mut i = 0;
        while i < C {
            let s = a.c[i];
            let mut j = 0;
            while j < C - i {
                out.c[i + j] = s.nmul_adde(b.c[j], out.c[i + j]);
                j += 1;
            }
            i += 1;
        }
        out.c[0] = a.c[0].nmul_adde(b.c[0], *c);
        out
    }

    // Chain-order seeded FMA: one register accumulator per output, 13 stores
    // total, against the outer-product form's store-per-update.
    #[unsafe(no_mangle)]
    pub extern "C" fn w_mul_add_chain(a: &J, b: &J, c: &J) -> J {
        let (a, b, c) = (*a, *b, *c);
        let mut out = J::ZERO;
        let mut k = 0;
        while k < C {
            let mut acc = c.c[k];
            let mut j = 0;
            while j <= k {
                acc = a.c[j].mul_adde(b.c[k - j], acc);
                j += 1;
            }
            out.c[k] = acc;
            k += 1;
        }
        out
    }

    // The typical size: C = 5 (order 4). Three jets are 15 ymm here, near the
    // register budget, so the C = 13 spill behaviour may not apply at all.
    type J5 = TaylorJet<W, 5>;

    #[unsafe(no_mangle)]
    pub extern "C" fn w5_mul(a: &J5, b: &J5) -> J5 {
        *a * *b
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn w5_mul_add(a: &J5, b: &J5, c: &J5) -> J5 {
        a.mul_add(*b, *c)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn w5_mul_add_primal(a: &J5, b: &J5, c: &W) -> J5 {
        a.mul_add_primal::<DefaultPolicy>(*b, *c)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn w5_nmul_add_primal(a: &J5, b: &J5, c: &W) -> J5 {
        a.nmul_add_primal::<DefaultPolicy>(*b, *c)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn w5_mul_add_chain(a: &J5, b: &J5, c: &J5) -> J5 {
        let (a, b, c) = (*a, *b, *c);
        let mut out = J5::ZERO;
        let mut k = 0;
        while k < 5 {
            let mut acc = c.c[k];
            let mut j = 0;
            while j <= k {
                acc = a.c[j].mul_adde(b.c[k - j], acc);
                j += 1;
            }
            out.c[k] = acc;
            k += 1;
        }
        out
    }
}

// The upper end of useful C at a WIDE element type, which PLAN.md lists as an
// open question ("register pressure not yet measured at vector element types").
//
// Three jets of C coefficients are 3C ymm registers against the machine's 16,
// so everything past C = 5 must stream through spill slots no matter how it is
// written. The question is whether the convolution degrades GRACEFULLY (stays
// on the FMA-port floor, spilling only what it must) or falls off a cliff.
mod width_sweep {
    use thermite::backend::x86_v3::f64x4 as W;
    use thermite_jet::TaylorJet;

    macro_rules! sweep {
        ($($fn_name:ident => $c:literal),* $(,)?) => {$(
            #[unsafe(no_mangle)]
            pub extern "C" fn $fn_name(a: &TaylorJet<W, $c>, b: &TaylorJet<W, $c>) -> TaylorJet<W, $c> {
                *a * *b
            }
        )*};
    }

    sweep! {
        wsweep_c03 => 3,
        wsweep_c05 => 5,
        wsweep_c07 => 7,
        wsweep_c09 => 9,
        wsweep_c11 => 11,
        wsweep_c13 => 13,
        wsweep_c17 => 17,
        wsweep_c21 => 21,
        wsweep_c25 => 25,
        wsweep_c33 => 33,
    }
}

// Does DiagonalJet have the same ceiling as TaylorJet, and is it on K or on
// K*N? Its multiply walks ONE COLUMN at a time, so the working set should be
// about K regardless of how many axes there are, predicting a ceiling on the
// column length (K+1 coefficients, so K ~ 12) and near-indifference to N.
// If that holds, DiagonalJet streams where TaylorJet cannot.
mod diag_sweep {
    use thermite::backend::x86_v3::f64x4 as W;
    use thermite_jet::DiagonalJet;

    macro_rules! sweep {
        ($($fn_name:ident => $k:literal, $n:literal),* $(,)?) => {$(
            #[unsafe(no_mangle)]
            pub extern "C" fn $fn_name(
                a: &DiagonalJet<W, $k, $n>,
                b: &DiagonalJet<W, $k, $n>,
            ) -> DiagonalJet<W, $k, $n> {
                *a * *b
            }
        )*};
    }

    // Hold N fixed, grow K: tests the column-length hypothesis.
    sweep! {
        dsweep_k04n2 => 4, 2,
        dsweep_k08n2 => 8, 2,
        dsweep_k12n2 => 12, 2,
        dsweep_k16n2 => 16, 2,
        dsweep_k20n2 => 20, 2,
    }

    // Hold K fixed, grow N: total size explodes but column length does not.
    sweep! {
        dsweep_k04n04 => 4, 4,
        dsweep_k04n16 => 4, 16,
        dsweep_k04n32 => 4, 32,
    }
}

// Jet-of-jets: the bivariate expansion, against the deleted packed
// multivariate design (PLAN Rejected #6). Products for C1 = C2 = C are
// [C(C+1)/2]^2, and total slots are C1*C2, so the C-ceiling work applies to
// the PRODUCT of the two counts, not to either one alone.
mod nested_sweep {
    use thermite::backend::x86_v3::f64x4 as W;
    use thermite_jet::TaylorJet;

    macro_rules! sweep {
        ($($fn_name:ident => $outer:literal, $inner:literal),* $(,)?) => {$(
            #[unsafe(no_mangle)]
            pub extern "C" fn $fn_name(
                a: &TaylorJet<TaylorJet<W, $inner>, $outer>,
                b: &TaylorJet<TaylorJet<W, $inner>, $outer>,
            ) -> TaylorJet<TaylorJet<W, $inner>, $outer> {
                *a * *b
            }
        )*};
    }

    sweep! {
        nest_2x2 => 2, 2,   // order 1 each, 4 slots
        nest_3x3 => 3, 3,   // order 2 each, 9 slots
        nest_4x4 => 4, 4,   // order 3 each, 16 slots
        nest_5x5 => 5, 5,   // order 4 each, 25 slots
        nest_3x5 => 3, 5,   // asymmetric: cheap in t, richer in s
    }

    // Three variables: the tensor product cubes, 27 slots at order 2.
    #[unsafe(no_mangle)]
    pub extern "C" fn nest_3x3x3(
        a: &TaylorJet<TaylorJet<TaylorJet<W, 3>, 3>, 3>,
        b: &TaylorJet<TaylorJet<TaylorJet<W, 3>, 3>, 3>,
    ) -> TaylorJet<TaylorJet<TaylorJet<W, 3>, 3>, 3> {
        *a * *b
    }
}

// Wide DiagonalJet: both loop orders over the real struct layout.
mod wide_diag {
    use thermite::backend::x86_v3::f64x4 as W;
    use thermite::prelude::*;
    use thermite::vector::ops::MulAddExt;
    use thermite_jet::DiagonalJet;

    type D34 = DiagonalJet<W, 3, 4>;
    type D48 = DiagonalJet<W, 4, 8>;

    #[unsafe(no_mangle)]
    pub extern "C" fn wd_mul_k3n4(a: &D34, b: &D34) -> D34 {
        *a * *b
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wd_mul_k4n8(a: &D48, b: &D48) -> D48 {
        *a * *b
    }

    // Column-major reference (the pre-rewrite order), on the same layout.
    fn col_mul<const K: usize, const N: usize>(
        a: &DiagonalJet<W, K, N>,
        b: &DiagonalJet<W, K, N>,
    ) -> DiagonalJet<W, K, N> {
        // Deref once: `coefficient` takes self by value, and calling it
        // through the reference copies the whole struct per call.
        let (a, b) = (*a, *b);
        let mut out = DiagonalJet::<W, K, N>::ZERO;
        out.value = a.value * b.value;
        let mut i = 0;
        while i < N {
            let mut k = 1;
            while k <= K {
                let mut acc = W::splat(0.0);
                let mut j = 0;
                while j <= k {
                    acc = a.coefficient(j, i).mul_adde(b.coefficient(k - j, i), acc);
                    j += 1;
                }
                out.deriv[k - 1][i] = acc;
                k += 1;
            }
            i += 1;
        }
        out
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wd_mul_col_k3n4(a: &D34, b: &D34) -> D34 {
        col_mul(a, b)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wd_mul_col_k4n8(a: &D48, b: &D48) -> D48 {
        col_mul(a, b)
    }

    // Is DiagonalJet's SEEDED fma at its FMA-port floor, or does it lose to
    // spilling the way TaylorJet's jet_fma! does? Floors: K3N4 = 36/2 = 18,
    // K4N8 = 112/2 = 56.
    #[unsafe(no_mangle)]
    pub extern "C" fn wd_mul_add_k3n4(a: &D34, b: &D34, c: &D34) -> D34 {
        a.mul_add(*b, *c)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wd_mul_add_k4n8(a: &D48, b: &D48, c: &D48) -> D48 {
        a.mul_add(*b, *c)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wd_div_k4n8(a: &D48, b: &D48) -> D48 {
        *a / *b
    }

    // How does the per-column atan2 workaround actually behave? If it is
    // already register-clean, a batched shifted-jet type would only be able to
    // make it worse: batching holds K*N coefficients live at once (32 ymm at
    // K4N8) where the column loop holds about K.
    #[unsafe(no_mangle)]
    pub extern "C" fn wd_atan2_k4n8(a: &D48, b: &D48) -> D48 {
        a.atan2(*b)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn wd_atan2_k2n2(a: &DiagonalJet<W, 2, 2>, b: &DiagonalJet<W, 2, 2>) -> DiagonalJet<W, 2, 2> {
        a.atan2(*b)
    }

    // Outer-product order WITHIN each column: the transform that bought
    // TaylorJet's Mul 45.5 over 56.5. Does the same win exist here?
    #[unsafe(no_mangle)]
    pub extern "C" fn wd_mul_outer_k4n8(a: &D48, b: &D48) -> D48 {
        const K: usize = 4;
        const N: usize = 8;
        let mut out = D48::ZERO;
        out.value = a.value * b.value;
        let mut i = 0;
        while i < N {
            // Column i as a contiguous local: [value, deriv[0][i], ...].
            let mut col = [W::splat(0.0); K + 1];
            let mut p = 0;
            while p <= K {
                let s = a.coefficient(p, i);
                let mut q = 0;
                while q <= K - p {
                    col[p + q] = s.mul_adde(b.coefficient(q, i), col[p + q]);
                    q += 1;
                }
                p += 1;
            }
            let mut k = 1;
            while k <= K {
                out.deriv[k - 1][i] = col[k];
                k += 1;
            }
            i += 1;
        }
        out
    }
}

// Spelling experiments on the raw convolution, bypassing the trait impls.
// The mystery under test: the SAME outer-product convolution packs 15 ymm
// FMAs when its result is negated and 1 when it is not.
mod exp {
    use thermite::prelude::*;
    use thermite::vector::ops::MulAddExt;
    type V = Vector<f64>;
    const C: usize = 13;

    #[unsafe(no_mangle)]
    pub extern "C" fn exp_outer_pos(a: &[V; C], b: &[V; C]) -> [V; C] {
        let mut out = [V::splat(0.0); C];
        let mut i = 0;
        while i < C {
            let s = a[i];
            let mut j = 0;
            while j < C - i {
                out[i + j] = s.mul_adde(b[j], out[i + j]);
                j += 1;
            }
            i += 1;
        }
        out
    }

    // Negated convolution (uniform fnmadd, zero seeds), then flip the sign
    // back. If the fneg is what protects the shape from reassociation, this
    // should pack like the nmul twin at the cost of C xors.
    #[unsafe(no_mangle)]
    pub extern "C" fn exp_outer_negneg(a: &[V; C], b: &[V; C]) -> [V; C] {
        let mut out = [V::splat(0.0); C];
        let mut i = 0;
        while i < C {
            let s = a[i];
            let mut j = 0;
            while j < C - i {
                out[i + j] = s.nmul_adde(b[j], out[i + j]);
                j += 1;
            }
            i += 1;
        }
        let mut k = 0;
        while k < C {
            out[k] = -out[k];
            k += 1;
        }
        out
    }

    // The WIDE case: each coefficient is a full ymm, SLP is irrelevant, and
    // the question flips to scheduling / register pressure. Outer-product
    // order holds all C accumulators live at once, chain order holds one.
    type W = thermite::backend::x86_v3::f64x4;

    #[unsafe(no_mangle)]
    pub extern "C" fn exp_wide_outer(a: &[W; C], b: &[W; C]) -> [W; C] {
        let mut out = [W::splat(0.0); C];
        let mut i = 0;
        while i < C {
            let s = a[i];
            let mut j = 0;
            while j < C - i {
                out[i + j] = s.mul_adde(b[j], out[i + j]);
                j += 1;
            }
            i += 1;
        }
        out
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn exp_wide_chain(a: &[W; C], b: &[W; C]) -> [W; C] {
        let mut out = [W::splat(0.0); C];
        let mut k = 0;
        while k < C {
            let mut acc = W::splat(0.0);
            let mut j = 0;
            while j <= k {
                acc = a[j].mul_adde(b[k - j], acc);
                j += 1;
            }
            out[k] = acc;
            k += 1;
        }
        out
    }

    // Diagonal convolution at the heavy end (K = 4, N = 8), both loop
    // orders, on bare arrays so the two are measured in an identical harness.
    const DK: usize = 4;
    const DN: usize = 8;

    #[inline(always)]
    fn dcoef(v: f64, d: &[[f64; DN]; DK], k: usize, i: usize) -> f64 {
        if k == 0 { v } else { d[k - 1][i] }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn exp_diag_col_k4n8(
        av: f64,
        ad: &[[f64; DN]; DK],
        bv: f64,
        bd: &[[f64; DN]; DK],
    ) -> [[f64; DN]; DK] {
        use thermite::vector::ops::MulAddExt;
        let mut out = [[0.0; DN]; DK];
        let mut i = 0;
        while i < DN {
            let mut k = 1;
            while k <= DK {
                let mut acc = 0.0;
                let mut j = 0;
                while j <= k {
                    acc = dcoef(av, ad, j, i).mul_adde(dcoef(bv, bd, k - j, i), acc);
                    j += 1;
                }
                out[k - 1][i] = acc;
                k += 1;
            }
            i += 1;
        }
        out
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn exp_diag_row_k4n8(
        av: f64,
        ad: &[[f64; DN]; DK],
        bv: f64,
        bd: &[[f64; DN]; DK],
    ) -> [[f64; DN]; DK] {
        use thermite::vector::ops::MulAddExt;
        let mut out = [[0.0; DN]; DK];
        let mut k = 1;
        while k <= DK {
            let mut row = [0.0; DN];
            let mut j = 0;
            while j <= k {
                let mut i = 0;
                while i < DN {
                    row[i] = dcoef(av, ad, j, i).mul_adde(dcoef(bv, bd, k - j, i), row[i]);
                    i += 1;
                }
                j += 1;
            }
            out[k - 1] = row;
            k += 1;
        }
        out
    }

    // Old per-output chain order, for reference.
    #[unsafe(no_mangle)]
    pub extern "C" fn exp_chain_pos(a: &[V; C], b: &[V; C]) -> [V; C] {
        let mut out = [V::splat(0.0); C];
        let mut k = 0;
        while k < C {
            let mut acc = V::splat(0.0);
            let mut j = 0;
            while j <= k {
                acc = a[j].mul_adde(b[k - j], acc);
                j += 1;
            }
            out[k] = acc;
            k += 1;
        }
        out
    }
}

// The negated twin: does LLVM distribute the post-convolution negation into
// the FMA chains (fmadd -> fnmadd), or pay C explicit sign flips?
#[unsafe(no_mangle)]
pub extern "C" fn jet_nmul_add_primal_v5(a: &JV5, b: &JV5, c: &PV5) -> JV5 {
    use thermite::math::policy::DefaultPolicy;
    use thermite::math::specialized::SpecializedCoreMath;
    a.nmul_add_primal::<DefaultPolicy>(*b, *c)
}

#[unsafe(no_mangle)]
pub extern "C" fn jet_nmul_add_primal_v13(a: &JV13, b: &JV13, c: &PV5) -> JV13 {
    use thermite::math::policy::DefaultPolicy;
    use thermite::math::specialized::SpecializedCoreMath;
    a.nmul_add_primal::<DefaultPolicy>(*b, *c)
}

// Does the AutoDiffJet seeding recursion const-fold, or walk at runtime?
// `nested_variable(v, var)` branches on `var`, but every call site passes a
// literal, so it should vanish. Compared against hand-written seeding.
mod ad_probe {
    use thermite::backend::x86_v3::f64x4 as W;
    use thermite_jet::TaylorJet;
    use thermite_jet::ad::{AutoDiffJet, Expansion, Jet3};

    #[inline(never)]
    fn kernel(a: Jet3<W, 3>, b: Jet3<W, 3>, c: Jet3<W, 3>) -> Jet3<W, 3> {
        a * a * b + b * c
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn ad_seeded(x: W, y: W, z: W) -> Jet3<W, 3> {
        let r: Expansion<Jet3<W, 3>, 3> = kernel.ad_jet([x, y, z]);
        r.into_jet()
    }

    // Keeps the wrapper: isolates whether repr(transparent) Expansion
    // wrap+unwrap is what costs, versus the nested_variable recursion.
    #[unsafe(no_mangle)]
    pub extern "C" fn ad_wrapped(inp: [W; 3]) -> Expansion<Jet3<W, 3>, 3> {
        kernel.ad_jet(inp)
    }

    // Manual seeding via the trait's own recursion, no AutoDiffJet at all.
    #[unsafe(no_mangle)]
    pub extern "C" fn ad_recursed(inp: [W; 3]) -> Jet3<W, 3> {
        use thermite_jet::NestedJet;
        kernel(
            Jet3::<W, 3>::nested_variable(inp[0], 0),
            Jet3::<W, 3>::nested_variable(inp[1], 1),
            Jet3::<W, 3>::nested_variable(inp[2], 2),
        )
    }

    // Same manual seeding, but taking the ARRAY, to isolate whether the
    // `[V; N]` parameter is what costs rather than the recursion.
    #[unsafe(no_mangle)]
    pub extern "C" fn ad_manual_arr(inp: [W; 3]) -> Jet3<W, 3> {
        let (x, y, z) = (inp[0], inp[1], inp[2]);
        let jx: Jet3<W, 3> = TaylorJet::variable(TaylorJet::constant(TaylorJet::constant(x)));
        let jy: Jet3<W, 3> = TaylorJet::constant(TaylorJet::variable(TaylorJet::constant(y)));
        let jz: Jet3<W, 3> = TaylorJet::constant(TaylorJet::constant(TaylorJet::variable(z)));
        kernel(jx, jy, jz)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn ad_manual(x: W, y: W, z: W) -> Jet3<W, 3> {
        let jx: Jet3<W, 3> = TaylorJet::variable(TaylorJet::constant(TaylorJet::constant(x)));
        let jy: Jet3<W, 3> = TaylorJet::constant(TaylorJet::variable(TaylorJet::constant(y)));
        let jz: Jet3<W, 3> = TaylorJet::constant(TaylorJet::constant(TaylorJet::variable(z)));
        kernel(jx, jy, jz)
    }
}

// Extraction with RUNTIME indices: the case where `factorial` was a loop.
#[unsafe(no_mangle)]
pub extern "C" fn ad_partial_runtime(
    r: &thermite_jet::Expansion<thermite_jet::ad::Jet3<thermite::backend::x86_v3::f64x4, 5>, 3>,
    i: usize,
    j: usize,
    k: usize,
) -> thermite::backend::x86_v3::f64x4 {
    r.partial([i, j, k])
}

// The common case: literal indices. Everything (bounds checks, the factorial
// table lookup, the multi-level walk) should fold to a single load.
#[unsafe(no_mangle)]
pub extern "C" fn ad_partial_const(
    r: &thermite_jet::Expansion<thermite_jet::ad::Jet3<thermite::backend::x86_v3::f64x4, 5>, 3>,
) -> thermite::backend::x86_v3::f64x4 {
    r.partial([2, 1, 0])
}
