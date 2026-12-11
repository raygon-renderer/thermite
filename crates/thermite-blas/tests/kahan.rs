//! The compensated dot-product kernel actually compensates.
//!
//! `ScalarDotProductKahanKernel` carries a running compensation recovered by an error-free
//! transformation. Two properties of that recovery matter, and neither is visible in a value:
//!
//! 1. **Dekker's** two-operation form `(sum - a) - b` is only exact when `|a| >= |b|`. In
//!    `reduce` the two operands are _partial accumulators_ meeting at a tree join, with no
//!    ordering between them, so the kernel uses Knuth's unconditional `two_sum`.
//! 2. Spelled with `+` and `-`, the residual is folded to zero by `algebraic-scalar` on the
//!    scalar backend. The compensation silently vanishes and the kernel quietly becomes the
//!    uncompensated one. `FloatVectorWithBits::two_sum` is overridden strict per backend
//!    and is immune.
//!
//! Run on the **scalar backend** deliberately, so it can be run both ways:
//!
//! ```text
//! cargo nextest run -p thermite-blas --test kahan
//! cargo nextest run -p thermite-blas --features thermite/algebraic-scalar --test kahan
//! ```
//!
//! # What this does not cover
//!
//! The kernel implements **plain Kahan**, not Neumaier. Plain Kahan only recovers addends
//! that are small relative to the running sum. It still loses the compensation when a later
//! term is much _larger_ than the sum so far, because `y = input - c` then rounds `c` away.
//! An input built to exercise that (`[2^60, 1, -2^60, 1, ...]`, exact answer 2048) comes
//! back as `1` from both kernels, compensated or not. Switching to Neumaier would fix it
//! and is a real improvement, but it is a change to what the kernel _is_, not to whether
//! its error-free transformation survives, which is all this file claims.

use thermite::backend::scalar::Scalar;
use thermite_blas::SimpleLoad;
use thermite_blas::kernels::dot_product::{ScalarDotProductKahanKernel, ScalarDotProductKernel};
use thermite_blas::map_reduce::MapReduceKernel;

/// One large term followed by many addends below its ulp, the case plain Kahan is for.
///
/// `2^54` has an ulp of 4, so every subsequent `+1` is lost outright by an uncompensated
/// sum. 4096 of them land exactly on `2^54 + 4096`, which _is_ representable, so the exact
/// answer is an `f64` and the assertion can be an equality rather than a tolerance. All
/// products are exact, so every bit of error comes from the summation.
#[test]
fn kahan_dot_recovers_what_the_plain_kernel_drops() {
    let big = 2f64.powi(54);
    let mut a = vec![1.0f64; 4097];
    a[0] = big;
    let b = vec![1.0f64; 4097];
    let exact = big + 4096.0;

    let plain = ScalarDotProductKernel.run::<Scalar, _, 2>(&SimpleLoad, [&a, &b])[0];

    // The Kahan kernel returns `[sum, compensation]`, and applying it is the caller's job.
    let [sum, comp] = ScalarDotProductKahanKernel.run::<Scalar, _, 2>(&SimpleLoad, [&a, &b]);
    let kahan = sum + comp;

    println!("exact {exact}  plain {plain} (err {})  kahan {kahan}", (plain - exact).abs());

    assert!(
        plain != exact,
        "the plain kernel got {plain} exactly right, so this input does not discriminate and \
         the assertion below proves nothing - pick a harder one"
    );
    assert_eq!(
        kahan, exact,
        "compensated dot product is {kahan}, exact is {exact}. Equal to the plain kernel's \
         {plain} means the compensation was folded away - check that \
         ScalarDotProductKahanKernel still uses FloatVectorWithBits::two_sum rather than \
         spelling `(sum - a) - b`."
    );
}
