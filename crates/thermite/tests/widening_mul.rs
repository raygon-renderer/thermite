//! Widening multiply correctness: `widening_mul` (`WideningMulVector`), the
//! lane-preserving `mul_low_halves` (`MulLowHalvesVector`), and the grouped
//! dot-accumulate `widening_dot_add` family (`DotAddVector`).
//!
//! Every `Simd` slot (fixed widths and the native `xN` ladder), every backend, every mode,
//! against an independent `i128` per-lane reference. `Native` is checked against the layout
//! the vector reports through `NATIVE_WIDENING`, which must be one of the two concrete
//! layouts.
#![cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "wasm32", feature = "wasm"),
    target_arch = "aarch64"
))]

mod harness;

use thermite::prelude::*;
use thermite::simd::Simd;
use thermite::vector::{DotAddVector, MulLowHalvesVector, WideningMulVector};
use thermite::widening::{EvenOdd, LoHi, Native, WideningLayout};

use harness::{Diff, corpus, rng};

/// Expected `(.0, .1)` for `n` input lanes and `m` output lanes. Missing input lanes (a
/// 1-lane input has no odd/high product) are zero.
fn reference(a: &[i128], b: &[i128], m: usize, lo_hi: bool) -> (Vec<i128>, Vec<i128>) {
    let n = a.len();
    let product = |i: usize| if i < n { a[i] * b[i] } else { 0 };
    let idx = |j: usize| if lo_hi { (j, m + j) } else { (2 * j, 2 * j + 1) };
    (
        (0..m).map(|j| product(idx(j).0)).collect(),
        (0..m).map(|j| product(idx(j).1)).collect(),
    )
}

fn lanes<W: GenericVector>(w: W) -> Vec<i128>
where
    W::Element: Into<i128>,
{
    (0..W::LANES).map(|i| w.extractv(i).into()).collect()
}

/// Check one `narrow => wide` pairing over the harness corpus, in all three modes.
#[inline(always)]
fn check<V, W>(label: &str)
where
    V: WideningMulVector<W>,
    W: GenericVector,
    V::Element: Diff + Into<i128>,
    W::Element: Into<i128>,
{
    assert!(
        !matches!(V::NATIVE_WIDENING, WideningLayout::Native),
        "{label}: NATIVE_WIDENING must name a concrete layout"
    );
    let native_lo_hi = matches!(V::NATIVE_WIDENING, WideningLayout::LoHi);

    let mut rng = rng();
    let inputs = corpus::<V::Element>(V::LANES, &mut rng);
    for (k, a) in inputs.iter().enumerate() {
        // Pair each input with a different one so the two operands' lanes disagree.
        let b = &inputs[(k * 7 + 3) % inputs.len()];
        let (va, vb) = (V::from_slice(a), V::from_slice(b));
        let ai: Vec<i128> = a[..V::LANES].iter().map(|&x| x.into()).collect();
        let bi: Vec<i128> = b[..V::LANES].iter().map(|&x| x.into()).collect();

        for (mode, lo_hi, (p, q)) in [
            ("EvenOdd", false, va.widening_mul::<EvenOdd>(vb)),
            ("LoHi", true, va.widening_mul::<LoHi>(vb)),
            ("Native", native_lo_hi, va.widening_mul::<Native>(vb)),
        ] {
            let (want0, want1) = reference(&ai, &bi, W::LANES, lo_hi);
            assert_eq!(lanes(p), want0, "{label} {mode} .0 for {a:?} * {b:?}");
            assert_eq!(lanes(q), want1, "{label} {mode} .1 for {a:?} * {b:?}");
        }
    }
}

/// Check `mul_low_halves` on one integer vector over the harness corpus, against an `i128`
/// reference that extends each low half per signedness.
#[inline(always)]
fn check_low_halves<V>(label: &str)
where
    V: MulLowHalvesVector,
    V::Element: Diff + Into<i128> + num_traits::Bounded,
{
    let half = core::mem::size_of::<V::Element>() * 4;
    let signed = <V::Element as num_traits::Bounded>::min_value().into() < 0;
    let extend = |x: i128| {
        let low = x & ((1i128 << half) - 1);
        if signed && low >= 1i128 << (half - 1) {
            low - (1i128 << half)
        } else {
            low
        }
    };

    let mut rng = rng();
    let inputs = corpus::<V::Element>(V::LANES, &mut rng);
    for (k, a) in inputs.iter().enumerate() {
        let b = &inputs[(k * 7 + 3) % inputs.len()];
        let got = lanes(V::from_slice(a).mul_low_halves(V::from_slice(b)));
        let want: Vec<i128> = (0..V::LANES)
            .map(|i| extend(a[i].into()) * extend(b[i].into()))
            .collect();
        assert_eq!(got, want, "{label} mul_low_halves for {a:?} * {b:?}");
    }
}

fn ints<E: Copy + Into<i128>>(x: &[E]) -> Vec<i128> {
    x.iter().map(|&v| v.into()).collect()
}

fn bounds<E: num_traits::Bounded + Into<i128>>() -> (i128, i128) {
    (E::min_value().into(), E::max_value().into())
}

/// Expected `widening_dot_add` lanes: `acc[i] + sum_{j<group} a[group*i+j] * b[..]`,
/// missing input lanes zero, then saturated to `[lo, hi]` or reduced mod `2^bits`.
fn dot_reference(a: &[i128], b: &[i128], acc: &[i128], group: usize, (lo, hi): (i128, i128), sat: bool) -> Vec<i128> {
    let span = hi - lo + 1;
    (0..acc.len())
        .map(|i| {
            let s: i128 = (group * i..group * (i + 1)).filter(|&k| k < a.len()).map(|k| a[k] * b[k]).sum();
            let s = acc[i] + s;
            if sat { s.clamp(lo, hi) } else { (s - lo).rem_euclid(span) + lo }
        })
        .collect()
}

/// Clamp 8-bit operand lanes into the relaxed precondition: `[-127, 127]`, except a signed
/// operand facing an unsigned one, which may also be `-128`.
fn relax<E>(x: &[E], other_signed: bool) -> Vec<E>
where
    E: Copy + num_traits::Bounded + Into<i128> + TryFrom<i128>,
{
    let (lo, _) = bounds::<E>();
    let floor = if lo < 0 && !other_signed { -128 } else { -127 };
    x.iter()
        .map(|&v| match E::try_from(v.into().clamp(floor, 127)) {
            Ok(v) => v,
            Err(_) => unreachable!(),
        })
        .collect()
}

/// Check one `lhs x rhs -> acc` dot-accumulate pairing over the harness corpora: exact and
/// saturating on every input, relaxed on inputs clamped into its precondition.
#[inline(always)]
fn check_dot<V, B, A>(label: &str)
where
    V: DotAddVector<B, A>,
    B: GenericVector,
    A: GenericVector,
    V::Element: Diff + Into<i128> + num_traits::Bounded + TryFrom<i128>,
    B::Element: Diff + Into<i128> + num_traits::Bounded + TryFrom<i128>,
    A::Element: Diff + Into<i128> + num_traits::Bounded,
{
    let group = core::mem::size_of::<A::Element>() / core::mem::size_of::<V::Element>();
    let byte = core::mem::size_of::<V::Element>() == 1;
    let range = bounds::<A::Element>();
    let (a_signed, b_signed) = (bounds::<V::Element>().0 < 0, bounds::<B::Element>().0 < 0);

    let mut rng = rng();
    let (ca, cb) = (corpus::<V::Element>(V::LANES, &mut rng), corpus::<B::Element>(B::LANES, &mut rng));
    let cacc = corpus::<A::Element>(A::LANES, &mut rng);

    for (k, a) in ca.iter().enumerate() {
        let b = &cb[(k * 7 + 3) % cb.len()];
        let acc = &cacc[(k * 5 + 1) % cacc.len()];
        let (va, vb, vacc) = (V::from_slice(a), B::from_slice(b), A::from_slice(acc));
        let (ai, bi, acci) = (ints(&a[..V::LANES]), ints(&b[..B::LANES]), ints(&acc[..A::LANES]));

        let want = dot_reference(&ai, &bi, &acci, group, range, false);
        assert_eq!(lanes(va.widening_dot_add(vb, vacc)), want, "{label} wrapping: {a:?} . {b:?} + {acc:?}");
        let want_sat = dot_reference(&ai, &bi, &acci, group, range, true);
        assert_eq!(lanes(va.widening_dot_add_sat(vb, vacc)), want_sat, "{label} sat: {a:?} . {b:?} + {acc:?}");

        let (ra, rb) = if byte {
            (relax(&a[..V::LANES], b_signed), relax(&b[..B::LANES], a_signed))
        } else {
            (a[..V::LANES].to_vec(), b[..B::LANES].to_vec())
        };
        let want_rel = dot_reference(&ints(&ra), &ints(&rb), &acci, group, range, false);
        let got_rel = V::from_slice(&ra).widening_dot_add_relaxed(B::from_slice(&rb), vacc);
        assert_eq!(lanes(got_rel), want_rel, "{label} relaxed: {ra:?} . {rb:?} + {acc:?}");
    }
}

/// Beyond the relaxed precondition on SSSE3/AVX2 `pmaddubsw`: each adjacent-pair sum
/// saturates to `i16` before the quad sum, per the instruction's definition.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
fn check_relaxed_saturates<V, B, A>(label: &str)
where
    V: DotAddVector<B, A, Element = u8>,
    B: GenericVector<Element = i8>,
    A: GenericVector<Element = i32>,
{
    let sat16 = |x: i128| x.clamp(i16::MIN.into(), i16::MAX.into());
    let rows: [(u8, u8, i8, i8); 4] = [(255, 255, 127, 127), (255, 255, -128, -128), (255, 0, 127, -128), (200, 255, 100, 127)];
    for (a0, a1, b0, b1) in rows {
        let a: Vec<u8> = (0..V::LANES).map(|i| if i % 2 == 0 { a0 } else { a1 }).collect();
        let b: Vec<i8> = (0..B::LANES).map(|i| if i % 2 == 0 { b0 } else { b1 }).collect();
        let acc: Vec<i32> = (0..A::LANES).map(|i| i as i32 * 1000 - 7).collect();
        let pair = sat16(i128::from(a0) * i128::from(b0) + i128::from(a1) * i128::from(b1));
        let want: Vec<i128> = acc.iter().map(|&c| i128::from(c) + 2 * pair).collect();
        let got = V::from_slice(&a).widening_dot_add_relaxed(B::from_slice(&b), A::from_slice(&acc));
        assert_eq!(lanes(got), want, "{label}: ({a0}, {a1}) . ({b0}, {b1})");
    }
}

for_each_backend! {
    fn dot_relaxed_beyond_precondition<S: Simd>() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            use thermite::isa::InstructionSet;
            if !matches!(S::ISA, InstructionSet::X86V2 | InstructionSet::X86V3) || cfg!(target_feature = "avxvnni") {
                return;
            }
            check_relaxed_saturates::<Vector<S::u8x16>, Vector<S::i8x16>, Vector<S::i32x4>>("u8x16.i8x16");
            check_relaxed_saturates::<Vector<S::u8xN>, Vector<S::i8xN>, Vector<S::i32xN>>("u8xN.i8xN");
        }
    }

    fn dot_u8_32<S: Simd>() {
        check_dot::<Vector<S::u8x4>, Vector<S::u8x4>, Vector<u32>>("u8x4.u8x4");
        check_dot::<Vector<S::u8x4>, Vector<S::i8x4>, Vector<i32>>("u8x4.i8x4");
        check_dot::<Vector<S::u8x8>, Vector<S::u8x8>, Vector<S::u32x2>>("u8x8.u8x8");
        check_dot::<Vector<S::u8x8>, Vector<S::i8x8>, Vector<S::i32x2>>("u8x8.i8x8");
        check_dot::<Vector<S::u8x16>, Vector<S::u8x16>, Vector<S::u32x4>>("u8x16.u8x16");
        check_dot::<Vector<S::u8x16>, Vector<S::i8x16>, Vector<S::i32x4>>("u8x16.i8x16");
        check_dot::<Vector<S::u8x32>, Vector<S::u8x32>, Vector<S::u32x8>>("u8x32.u8x32");
        check_dot::<Vector<S::u8x32>, Vector<S::i8x32>, Vector<S::i32x8>>("u8x32.i8x32");
        check_dot::<Vector<S::u8xN>, Vector<S::u8xN>, Vector<S::u32xN>>("u8xN.u8xN");
        check_dot::<Vector<S::u8xN>, Vector<S::i8xN>, Vector<S::i32xN>>("u8xN.i8xN");
    }

    fn dot_i8_32<S: Simd>() {
        check_dot::<Vector<S::i8x4>, Vector<S::u8x4>, Vector<i32>>("i8x4.u8x4");
        check_dot::<Vector<S::i8x4>, Vector<S::i8x4>, Vector<i32>>("i8x4.i8x4");
        check_dot::<Vector<S::i8x8>, Vector<S::u8x8>, Vector<S::i32x2>>("i8x8.u8x8");
        check_dot::<Vector<S::i8x8>, Vector<S::i8x8>, Vector<S::i32x2>>("i8x8.i8x8");
        check_dot::<Vector<S::i8x16>, Vector<S::u8x16>, Vector<S::i32x4>>("i8x16.u8x16");
        check_dot::<Vector<S::i8x16>, Vector<S::i8x16>, Vector<S::i32x4>>("i8x16.i8x16");
        check_dot::<Vector<S::i8x32>, Vector<S::u8x32>, Vector<S::i32x8>>("i8x32.u8x32");
        check_dot::<Vector<S::i8x32>, Vector<S::i8x32>, Vector<S::i32x8>>("i8x32.i8x32");
        check_dot::<Vector<S::i8xN>, Vector<S::u8xN>, Vector<S::i32xN>>("i8xN.u8xN");
        check_dot::<Vector<S::i8xN>, Vector<S::i8xN>, Vector<S::i32xN>>("i8xN.i8xN");
    }

    fn dot_u16_32<S: Simd>() {
        check_dot::<Vector<S::u16x2>, Vector<S::u16x2>, Vector<u32>>("u16x2.u16x2");
        check_dot::<Vector<S::u16x2>, Vector<S::i16x2>, Vector<i32>>("u16x2.i16x2");
        check_dot::<Vector<S::u16x4>, Vector<S::u16x4>, Vector<S::u32x2>>("u16x4.u16x4");
        check_dot::<Vector<S::u16x4>, Vector<S::i16x4>, Vector<S::i32x2>>("u16x4.i16x4");
        check_dot::<Vector<S::u16x8>, Vector<S::u16x8>, Vector<S::u32x4>>("u16x8.u16x8");
        check_dot::<Vector<S::u16x8>, Vector<S::i16x8>, Vector<S::i32x4>>("u16x8.i16x8");
        check_dot::<Vector<S::u16x16>, Vector<S::u16x16>, Vector<S::u32x8>>("u16x16.u16x16");
        check_dot::<Vector<S::u16x16>, Vector<S::i16x16>, Vector<S::i32x8>>("u16x16.i16x16");
        check_dot::<Vector<S::u16x32>, Vector<S::u16x32>, Vector<S::u32x16>>("u16x32.u16x32");
        check_dot::<Vector<S::u16x32>, Vector<S::i16x32>, Vector<S::i32x16>>("u16x32.i16x32");
        check_dot::<Vector<S::u16xN>, Vector<S::u16xN>, Vector<S::u32xN>>("u16xN.u16xN");
        check_dot::<Vector<S::u16xN>, Vector<S::i16xN>, Vector<S::i32xN>>("u16xN.i16xN");
    }

    fn dot_i16_32<S: Simd>() {
        check_dot::<Vector<S::i16x2>, Vector<S::u16x2>, Vector<i32>>("i16x2.u16x2");
        check_dot::<Vector<S::i16x2>, Vector<S::i16x2>, Vector<i32>>("i16x2.i16x2");
        check_dot::<Vector<S::i16x4>, Vector<S::u16x4>, Vector<S::i32x2>>("i16x4.u16x4");
        check_dot::<Vector<S::i16x4>, Vector<S::i16x4>, Vector<S::i32x2>>("i16x4.i16x4");
        check_dot::<Vector<S::i16x8>, Vector<S::u16x8>, Vector<S::i32x4>>("i16x8.u16x8");
        check_dot::<Vector<S::i16x8>, Vector<S::i16x8>, Vector<S::i32x4>>("i16x8.i16x8");
        check_dot::<Vector<S::i16x16>, Vector<S::u16x16>, Vector<S::i32x8>>("i16x16.u16x16");
        check_dot::<Vector<S::i16x16>, Vector<S::i16x16>, Vector<S::i32x8>>("i16x16.i16x16");
        check_dot::<Vector<S::i16x32>, Vector<S::u16x32>, Vector<S::i32x16>>("i16x32.u16x32");
        check_dot::<Vector<S::i16x32>, Vector<S::i16x32>, Vector<S::i32x16>>("i16x32.i16x32");
        check_dot::<Vector<S::i16xN>, Vector<S::u16xN>, Vector<S::i32xN>>("i16xN.u16xN");
        check_dot::<Vector<S::i16xN>, Vector<S::i16xN>, Vector<S::i32xN>>("i16xN.i16xN");
    }

    fn dot_u16_64<S: Simd>() {
        check_dot::<Vector<S::u16x4>, Vector<S::u16x4>, Vector<u64>>("u16x4.u16x4");
        check_dot::<Vector<S::u16x4>, Vector<S::i16x4>, Vector<i64>>("u16x4.i16x4");
        check_dot::<Vector<S::u16x8>, Vector<S::u16x8>, Vector<S::u64x2>>("u16x8.u16x8");
        check_dot::<Vector<S::u16x8>, Vector<S::i16x8>, Vector<S::i64x2>>("u16x8.i16x8");
        check_dot::<Vector<S::u16x16>, Vector<S::u16x16>, Vector<S::u64x4>>("u16x16.u16x16");
        check_dot::<Vector<S::u16x16>, Vector<S::i16x16>, Vector<S::i64x4>>("u16x16.i16x16");
        check_dot::<Vector<S::u16x32>, Vector<S::u16x32>, Vector<S::u64x8>>("u16x32.u16x32");
        check_dot::<Vector<S::u16x32>, Vector<S::i16x32>, Vector<S::i64x8>>("u16x32.i16x32");
        check_dot::<Vector<S::u16xN>, Vector<S::u16xN>, Vector<S::u64xN>>("u16xN.u16xN");
        check_dot::<Vector<S::u16xN>, Vector<S::i16xN>, Vector<S::i64xN>>("u16xN.i16xN");
    }

    fn dot_i16_64<S: Simd>() {
        check_dot::<Vector<S::i16x4>, Vector<S::u16x4>, Vector<i64>>("i16x4.u16x4");
        check_dot::<Vector<S::i16x4>, Vector<S::i16x4>, Vector<i64>>("i16x4.i16x4");
        check_dot::<Vector<S::i16x8>, Vector<S::u16x8>, Vector<S::i64x2>>("i16x8.u16x8");
        check_dot::<Vector<S::i16x8>, Vector<S::i16x8>, Vector<S::i64x2>>("i16x8.i16x8");
        check_dot::<Vector<S::i16x16>, Vector<S::u16x16>, Vector<S::i64x4>>("i16x16.u16x16");
        check_dot::<Vector<S::i16x16>, Vector<S::i16x16>, Vector<S::i64x4>>("i16x16.i16x16");
        check_dot::<Vector<S::i16x32>, Vector<S::u16x32>, Vector<S::i64x8>>("i16x32.u16x32");
        check_dot::<Vector<S::i16x32>, Vector<S::i16x32>, Vector<S::i64x8>>("i16x32.i16x32");
        check_dot::<Vector<S::i16xN>, Vector<S::u16xN>, Vector<S::i64xN>>("i16xN.u16xN");
        check_dot::<Vector<S::i16xN>, Vector<S::i16xN>, Vector<S::i64xN>>("i16xN.i16xN");
    }

    fn dot_u32_64<S: Simd>() {
        check_dot::<Vector<S::u32x2>, Vector<S::u32x2>, Vector<u64>>("u32x2.u32x2");
        check_dot::<Vector<S::u32x2>, Vector<S::i32x2>, Vector<i64>>("u32x2.i32x2");
        check_dot::<Vector<S::u32x4>, Vector<S::u32x4>, Vector<S::u64x2>>("u32x4.u32x4");
        check_dot::<Vector<S::u32x4>, Vector<S::i32x4>, Vector<S::i64x2>>("u32x4.i32x4");
        check_dot::<Vector<S::u32x8>, Vector<S::u32x8>, Vector<S::u64x4>>("u32x8.u32x8");
        check_dot::<Vector<S::u32x8>, Vector<S::i32x8>, Vector<S::i64x4>>("u32x8.i32x8");
        check_dot::<Vector<S::u32x16>, Vector<S::u32x16>, Vector<S::u64x8>>("u32x16.u32x16");
        check_dot::<Vector<S::u32x16>, Vector<S::i32x16>, Vector<S::i64x8>>("u32x16.i32x16");
        check_dot::<Vector<S::u32x32>, Vector<S::u32x32>, Vector<S::u64x16>>("u32x32.u32x32");
        check_dot::<Vector<S::u32x32>, Vector<S::i32x32>, Vector<S::i64x16>>("u32x32.i32x32");
        check_dot::<Vector<S::u32xN>, Vector<S::u32xN>, Vector<S::u64xN>>("u32xN.u32xN");
        check_dot::<Vector<S::u32xN>, Vector<S::i32xN>, Vector<S::i64xN>>("u32xN.i32xN");
    }

    fn dot_i32_64<S: Simd>() {
        check_dot::<Vector<S::i32x2>, Vector<S::u32x2>, Vector<i64>>("i32x2.u32x2");
        check_dot::<Vector<S::i32x2>, Vector<S::i32x2>, Vector<i64>>("i32x2.i32x2");
        check_dot::<Vector<S::i32x4>, Vector<S::u32x4>, Vector<S::i64x2>>("i32x4.u32x4");
        check_dot::<Vector<S::i32x4>, Vector<S::i32x4>, Vector<S::i64x2>>("i32x4.i32x4");
        check_dot::<Vector<S::i32x8>, Vector<S::u32x8>, Vector<S::i64x4>>("i32x8.u32x8");
        check_dot::<Vector<S::i32x8>, Vector<S::i32x8>, Vector<S::i64x4>>("i32x8.i32x8");
        check_dot::<Vector<S::i32x16>, Vector<S::u32x16>, Vector<S::i64x8>>("i32x16.u32x16");
        check_dot::<Vector<S::i32x16>, Vector<S::i32x16>, Vector<S::i64x8>>("i32x16.i32x16");
        check_dot::<Vector<S::i32x32>, Vector<S::u32x32>, Vector<S::i64x16>>("i32x32.u32x32");
        check_dot::<Vector<S::i32x32>, Vector<S::i32x32>, Vector<S::i64x16>>("i32x32.i32x32");
        check_dot::<Vector<S::i32xN>, Vector<S::u32xN>, Vector<S::i64xN>>("i32xN.u32xN");
        check_dot::<Vector<S::i32xN>, Vector<S::i32xN>, Vector<S::i64xN>>("i32xN.i32xN");
    }

    fn low_halves_8<S: Simd>() {
        check_low_halves::<Vector<S::u8x2>>("u8x2");
        check_low_halves::<Vector<S::u8x4>>("u8x4");
        check_low_halves::<Vector<S::u8x8>>("u8x8");
        check_low_halves::<Vector<S::u8x16>>("u8x16");
        check_low_halves::<Vector<S::u8x32>>("u8x32");
        check_low_halves::<Vector<S::u8xN>>("u8xN");
        check_low_halves::<Vector<S::i8x2>>("i8x2");
        check_low_halves::<Vector<S::i8x4>>("i8x4");
        check_low_halves::<Vector<S::i8x8>>("i8x8");
        check_low_halves::<Vector<S::i8x16>>("i8x16");
        check_low_halves::<Vector<S::i8x32>>("i8x32");
        check_low_halves::<Vector<S::i8xN>>("i8xN");
    }

    fn low_halves_16<S: Simd>() {
        check_low_halves::<Vector<S::u16x2>>("u16x2");
        check_low_halves::<Vector<S::u16x4>>("u16x4");
        check_low_halves::<Vector<S::u16x8>>("u16x8");
        check_low_halves::<Vector<S::u16x16>>("u16x16");
        check_low_halves::<Vector<S::u16x32>>("u16x32");
        check_low_halves::<Vector<S::u16xN>>("u16xN");
        check_low_halves::<Vector<S::i16x2>>("i16x2");
        check_low_halves::<Vector<S::i16x4>>("i16x4");
        check_low_halves::<Vector<S::i16x8>>("i16x8");
        check_low_halves::<Vector<S::i16x16>>("i16x16");
        check_low_halves::<Vector<S::i16x32>>("i16x32");
        check_low_halves::<Vector<S::i16xN>>("i16xN");
    }

    fn low_halves_32<S: Simd>() {
        check_low_halves::<Vector<S::u32x2>>("u32x2");
        check_low_halves::<Vector<S::u32x4>>("u32x4");
        check_low_halves::<Vector<S::u32x8>>("u32x8");
        check_low_halves::<Vector<S::u32x16>>("u32x16");
        check_low_halves::<Vector<S::u32x32>>("u32x32");
        check_low_halves::<Vector<S::u32xN>>("u32xN");
        check_low_halves::<Vector<S::i32x2>>("i32x2");
        check_low_halves::<Vector<S::i32x4>>("i32x4");
        check_low_halves::<Vector<S::i32x8>>("i32x8");
        check_low_halves::<Vector<S::i32x16>>("i32x16");
        check_low_halves::<Vector<S::i32x32>>("i32x32");
        check_low_halves::<Vector<S::i32xN>>("i32xN");
    }

    fn low_halves_64<S: Simd>() {
        check_low_halves::<Vector<S::u64x2>>("u64x2");
        check_low_halves::<Vector<S::u64x4>>("u64x4");
        check_low_halves::<Vector<S::u64x8>>("u64x8");
        check_low_halves::<Vector<S::u64x16>>("u64x16");
        check_low_halves::<Vector<S::u64x32>>("u64x32");
        check_low_halves::<Vector<S::u64xN>>("u64xN");
        check_low_halves::<Vector<S::i64x2>>("i64x2");
        check_low_halves::<Vector<S::i64x4>>("i64x4");
        check_low_halves::<Vector<S::i64x8>>("i64x8");
        check_low_halves::<Vector<S::i64x16>>("i64x16");
        check_low_halves::<Vector<S::i64x32>>("i64x32");
        check_low_halves::<Vector<S::i64xN>>("i64xN");
    }

    fn u8_to_u16<S: Simd>() {
        check::<Vector<S::u8x2>, Vector<u16>>("u8x2");
        check::<Vector<S::u8x4>, Vector<S::u16x2>>("u8x4");
        check::<Vector<S::u8x8>, Vector<S::u16x4>>("u8x8");
        check::<Vector<S::u8x16>, Vector<S::u16x8>>("u8x16");
        check::<Vector<S::u8x32>, Vector<S::u16x16>>("u8x32");
        check::<Vector<S::u8xN>, Vector<S::u16xN>>("u8xN");
    }

    fn i8_to_i16<S: Simd>() {
        check::<Vector<S::i8x2>, Vector<i16>>("i8x2");
        check::<Vector<S::i8x4>, Vector<S::i16x2>>("i8x4");
        check::<Vector<S::i8x8>, Vector<S::i16x4>>("i8x8");
        check::<Vector<S::i8x16>, Vector<S::i16x8>>("i8x16");
        check::<Vector<S::i8x32>, Vector<S::i16x16>>("i8x32");
        check::<Vector<S::i8xN>, Vector<S::i16xN>>("i8xN");
    }

    fn u16_to_u32<S: Simd>() {
        check::<Vector<S::u16x2>, Vector<u32>>("u16x2");
        check::<Vector<S::u16x4>, Vector<S::u32x2>>("u16x4");
        check::<Vector<S::u16x8>, Vector<S::u32x4>>("u16x8");
        check::<Vector<S::u16x16>, Vector<S::u32x8>>("u16x16");
        check::<Vector<S::u16x32>, Vector<S::u32x16>>("u16x32");
        check::<Vector<S::u16xN>, Vector<S::u32xN>>("u16xN");
    }

    fn i16_to_i32<S: Simd>() {
        check::<Vector<S::i16x2>, Vector<i32>>("i16x2");
        check::<Vector<S::i16x4>, Vector<S::i32x2>>("i16x4");
        check::<Vector<S::i16x8>, Vector<S::i32x4>>("i16x8");
        check::<Vector<S::i16x16>, Vector<S::i32x8>>("i16x16");
        check::<Vector<S::i16x32>, Vector<S::i32x16>>("i16x32");
        check::<Vector<S::i16xN>, Vector<S::i32xN>>("i16xN");
    }

    fn u32_to_u64<S: Simd>() {
        check::<Vector<S::u32x2>, Vector<u64>>("u32x2");
        check::<Vector<S::u32x4>, Vector<S::u64x2>>("u32x4");
        check::<Vector<S::u32x8>, Vector<S::u64x4>>("u32x8");
        check::<Vector<S::u32x16>, Vector<S::u64x8>>("u32x16");
        check::<Vector<S::u32x32>, Vector<S::u64x16>>("u32x32");
        check::<Vector<S::u32xN>, Vector<S::u64xN>>("u32xN");
    }

    fn i32_to_i64<S: Simd>() {
        check::<Vector<S::i32x2>, Vector<i64>>("i32x2");
        check::<Vector<S::i32x4>, Vector<S::i64x2>>("i32x4");
        check::<Vector<S::i32x8>, Vector<S::i64x4>>("i32x8");
        check::<Vector<S::i32x16>, Vector<S::i64x8>>("i32x16");
        check::<Vector<S::i32x32>, Vector<S::i64x16>>("i32x32");
        check::<Vector<S::i32xN>, Vector<S::i64xN>>("i32xN");
    }
}
