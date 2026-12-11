/// Reduces an 8-lane `f32` SIMD vector using two operations simultaneously, returning both results.
///
/// Splits the YMM into two XMM halves, applies both ops across the halves independently,
/// then delegates the 4-lane XMM reductions to `_mm_reduce_ps_v2!`.
#[rustfmt::skip]
macro_rules! _mm256_reduce2_ps_v3 {
    ($value:expr; $op1:ident $last1:ident, $op2:ident $last2:ident) => {#[allow(unused_unsafe)] unsafe {
        let ymm0 = $value;
        let xmm0 = arch::_mm256_castps256_ps128(ymm0);
        let xmm1 = arch::_mm256_extractf128_ps(ymm0, 1);
        let xmm_a = arch::$op1(xmm0, xmm1);
        let xmm_b = arch::$op2(xmm0, xmm1);
        (
            _mm_reduce_ps_v2!(xmm_a; $op1 $last1),
            _mm_reduce_ps_v2!(xmm_b; $op2 $last2),
        )
    }};
}

/// Reduces a 4-lane `f64` SIMD vector using two operations simultaneously, returning both results.
///
/// Splits the YMM into two XMM halves, applies both ops across the halves independently,
/// then delegates the 2-lane XMM reductions to `_mm_reduce_pd_v1!`.
#[rustfmt::skip]
macro_rules! _mm256_reduce2_pd_v3 {
    ($value:expr; $op1:ident $last1:ident, $op2:ident $last2:ident) => {#[allow(unused_unsafe)] unsafe {
        let ymm0 = $value;
        let xmm0 = arch::_mm256_castpd256_pd128(ymm0);
        let xmm1 = arch::_mm256_extractf128_pd(ymm0, 1);
        let xmm_a = arch::$op1(xmm0, xmm1);
        let xmm_b = arch::$op2(xmm0, xmm1);
        (
            _mm_reduce_pd_v1!(xmm_a; $op1 $last1),
            _mm_reduce_pd_v1!(xmm_b; $op2 $last2),
        )
    }};
}

/// Reduces an 8-lane `f32` SIMD vector to a single `f32` value using the specified operation.
#[rustfmt::skip]
macro_rules! _mm256_reduce_ps_v3 {
    ($value:expr; $op:ident $last:ident) => {#[allow(unused_unsafe)] unsafe {
        let ymm0 = $value;
        let xmm0 = arch::_mm256_castps256_ps128(ymm0);
        let xmm1 = arch::_mm256_extractf128_ps(ymm0, 1);

        let xmm0 = arch::$op(xmm0, xmm1);

        _mm_reduce_ps_v2!(xmm0; $op $last)
    }};
}

/// Reduces a 4-lane `f64` SIMD vector to a single `f64` value using the specified operation.
#[rustfmt::skip]
macro_rules! _mm256_reduce_pd_v3 {
    ($value:expr; $op:ident $last:ident) => {#[allow(unused_unsafe)] unsafe {
        let ymm0 = $value;
        let xmm0 = arch::_mm256_castpd256_pd128(ymm0);
        let xmm1 = arch::_mm256_extractf128_pd(ymm0, 1);

        let xmm0 = arch::$op(xmm0, xmm1);

        _mm_reduce_pd_v1!(xmm0; $op $last)
    }};
}

/// Reduces a 4-lane `f64` SIMD vector to a single `f64` value using the specified operation,
/// ignoring the last lane entirely.
#[rustfmt::skip]
macro_rules! _mm256_reduce_pd3_v3 {
    ($value:expr; $last:ident) => {#[allow(unused_unsafe)] unsafe {
        let ymm0 = $value;

        // [0, 1]
        let xmm0 = arch::_mm256_castpd256_pd128(ymm0);
        // [1, 0]
        let xmm1 = arch::_mm256_castpd256_pd128(arch::_mm256_permute4x64_pd(ymm0, 0b00_00_00_01));
        let xmm1 = arch::$last(xmm0, xmm1); // [0 + 1, 1]

        // [2, 0]
        let xmm2 = arch::_mm256_castpd256_pd128(arch::_mm256_permute4x64_pd(ymm0, 0b00_00_00_10));

        // [0 + 1 + 2, 1]
        arch::_mm_cvtsd_f64(arch::$last(xmm1, xmm2))

    }};
}

/// Reduces an 8-lane `i32` SIMD vector to a single `i32` value using the specified operation.
#[rustfmt::skip]
macro_rules! _mm256_reduce_epi32_v3 {
    ($value:expr; $op:ident $last:ident) => {{#[allow(unused_unsafe)] unsafe {
        let ymm0 = $value;
        let xmm0 = arch::_mm256_castsi256_si128(ymm0);
        let xmm1 = arch::_mm256_extractf128_si256(ymm0, 1);

        let xmm0 = arch::$op(xmm0, xmm1);

        _mm_reduce_epi32_v1!(xmm0; $op $last)
    }}};
}

/// Reduces a 16-lane 16-bit integer SIMD vector to a single lane value using `$op128` (the
/// 128-bit lane-wise op, e.g. `_mm_min_epi16`). Folds the two 128-bit halves, then delegates
/// to the 128-bit `_mm_reduce_epi16_v2!`. Returns an `i16` (cast at the call site for u16).
#[rustfmt::skip]
macro_rules! _mm256_reduce_epi16_v3 {
    ($value:expr; $op128:ident) => {{#[allow(unused_unsafe)] unsafe {
        let ymm0 = $value;
        let xmm0 = arch::_mm256_castsi256_si128(ymm0);
        let xmm1 = arch::_mm256_extracti128_si256(ymm0, 1);
        let xmm0 = arch::$op128(xmm0, xmm1); // fold high 8 lanes into low 8
        _mm_reduce_epi16_v2!(xmm0; $op128)
    }}};
}

/// Reduces a 32-lane 8-bit integer SIMD vector to a single lane value using `$op128` (the
/// 128-bit lane-wise op, e.g. `_mm_min_epi8`). Folds the two 128-bit halves, then delegates to
/// the 128-bit `_mm_reduce_epi8_v2!`. Returns an `i8` (cast at the call site for u8).
#[rustfmt::skip]
macro_rules! _mm256_reduce_epi8_v3 {
    ($value:expr; $op128:ident) => {{#[allow(unused_unsafe)] unsafe {
        let ymm0 = $value;
        let xmm0 = arch::_mm256_castsi256_si128(ymm0);
        let xmm1 = arch::_mm256_extracti128_si256(ymm0, 1);
        let xmm0 = arch::$op128(xmm0, xmm1); // fold high 16 lanes into low 16
        _mm_reduce_epi8_v2!(xmm0; $op128)
    }}};
}

macro_rules! _mm256_reduce_epi64_v3 {
    ($value:expr; $op:ident $last:ident) => {{#[allow(unused_unsafe)] unsafe {
        let ymm0 = $value;
        let xmm0 = arch::_mm256_castsi256_si128(ymm0);
        let xmm1 = arch::_mm256_extractf128_si256(ymm0, 1);

        let xmm0 = arch::$op(xmm0, xmm1);

        _mm_reduce_epi64_v1!(xmm0; $last)
    }}};
}

/// Stamps a hardware gather for an unsigned index register and its signed twin
/// from one body, so the two cannot drift.
///
/// With `rebase f`, the unsigned indices first go through `arch::f` (VSIB
/// sign-extends 32-bit indices, see `polyfills/gather.rs`), while the signed
/// indices reach the instruction unchanged. Without it (64-bit indices), both
/// impls run the body as-is. `|ptr, idx.0|` unwraps a reduced index register
/// to its raw vector before the body runs. The bodies see `ptr`/`idx` (and
/// `src`/`mask`) under the names given.
macro_rules! impl_gather_v3 {
    (
        $uidx:ty, $sidx:ty => $ty:ty $(, rebase $rebase:ident)?;
        |$ptr:ident, $idx:ident $(. $field:tt)?| $gather:expr;
        |$src:ident, $mask:ident| $gather_m:expr $(;)?
    ) => {
        #[thermite_macros::inline_always]
        impl IndexableRegister<$uidx> for $ty {
            unsafe fn gather($ptr: *const Self::Element, $idx: Storage<$uidx>) -> Storage<Self> {
                $( let $idx = $idx.$field; )?
                $( let ($ptr, $idx) = unsafe { arch::$rebase($ptr, $idx) }; )?
                unsafe { $gather }
            }

            unsafe fn gather_m(
                $src: Storage<Self>,
                $mask: Storage<Self::Mask>,
                $ptr: *const Self::Element,
                $idx: Storage<$uidx>,
            ) -> Storage<Self> {
                $( let $idx = $idx.$field; )?
                $( let ($ptr, $idx) = unsafe { arch::$rebase($ptr, $idx) }; )?
                unsafe { $gather_m }
            }
        }

        #[thermite_macros::inline_always]
        impl IndexableRegister<$sidx> for $ty {
            unsafe fn gather($ptr: *const Self::Element, $idx: Storage<$sidx>) -> Storage<Self> {
                $( let $idx = $idx.$field; )?
                unsafe { $gather }
            }

            unsafe fn gather_m(
                $src: Storage<Self>,
                $mask: Storage<Self::Mask>,
                $ptr: *const Self::Element,
                $idx: Storage<$sidx>,
            ) -> Storage<Self> {
                $( let $idx = $idx.$field; )?
                unsafe { $gather_m }
            }
        }
    };
}
