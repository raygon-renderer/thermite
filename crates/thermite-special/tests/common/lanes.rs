// Shared by the lane-independence tests: the native width of `Wide` (from `common/wide.rs`,
// include that first), with per-lane cases repeated across however many lanes it has. At one
// lane (the scalar backend) each such test reduces to its first case.
//
// Pulled in with `include!("common/lanes.rs")`.

/// `f64` at `Wide`'s native width.
#[allow(dead_code)]
type W = thermite::simd::f64xN<Wide>;

/// `u64` at the same width as [`W`].
#[allow(dead_code)]
type WU = thermite::simd::u64xN<Wide>;

/// Lane `i` from `cases[i % cases.len()]`.
#[allow(dead_code)]
fn spread<V: GenericVector>(cases: &[V::Element]) -> V {
    let lanes: Vec<V::Element> = (0..V::LANES).map(|i| cases[i % cases.len()]).collect();
    V::from_slice(&lanes)
}
