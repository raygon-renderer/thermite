//! Safe kernels over slices: element-wise maps ([`map_slices`],
//! [`map_slices_mut`]) and map-reduces ([`map_reduce_slices`],
//! [`map_reduce_slices_mut`]).
//!
//! A [`MapKernel`] takes `I` vectors and returns `O` vectors, and a
//! [`MapReduceKernel`] also folds each block into `A` accumulators. One driver
//! runs both over whole slices, tail included, through a single inlined copy of
//! the kernel: full blocks are read and written in place, and the ragged tail is
//! staged once into a buffer (a masked load that never reads past the slice) and
//! written back the same way. No lane of the kernel ever runs scalar, and the
//! hot loop carries no mask.
//!
//! Every function here is a `#[dispatch(V)]` boundary: the loop and the inlined
//! kernel are compiled with `V`'s backend features wherever they are called
//! from. Picking `V` for the running CPU is still the caller's job, typically
//! `f32xN` inside `dispatch_dyn!`.
//!
//! ```rust
//! use thermite::prelude::*;
//! use thermite::map::{MapKernel, map_slices};
//!
//! struct Axpy(f32);
//!
//! impl<V: FloatVector<Element = f32>> MapKernel<V, 2, 1> for Axpy {
//!     #[inline(always)]
//!     fn map(&self, [x, y]: [V; 2]) -> [V; 1] {
//!         [x.mul_adde(V::splat(self.0), y)]
//!     }
//! }
//!
//! let mut result = [0.0f32; 11];
//!
//! let x: &[f32] = &[1.0; 11];
//! let y: &[f32] = &[2.0; 11];
//! let out: &mut [f32] = &mut result;
//!
//! thermite::dispatch_dyn!(for<S> |x: &[f32], y: &[f32], out: &mut [f32]| {
//!     map_slices::<f32xN, _, 2, 1>([x, y], [out], &Axpy(3.0));
//! });
//!
//! assert_eq!(result, [5.0; 11]);
//! ```

use core::mem::MaybeUninit;

/// Runs a closure-like kernel over slices with [`map_slices`] or
/// [`map_slices_mut`], generating the [`MapKernel`] impl.
///
/// ```text
/// map_slices!([unsafe] VECTOR [: BOUNDS], [[CAPTURES,]] SLICES..., |PARAMS| BODY)
/// ```
///
/// - `VECTOR: BOUNDS` makes the impl generic over a vector named `V` with those
///   bounds, and runs it at `VECTOR`. Use this form inside generic code
///   (`#[dispatch]` functions, `dispatch_dyn!` bodies), where a nested impl
///   cannot name the outer generic parameters. `V` shadows any outer `V` inside
///   the body. A bound containing a top-level comma (`Foo<A, B>`) must be
///   parenthesized: `(Foo<A, B>)`.
/// - `VECTOR` alone implements the kernel for that concrete type, with `V` as an
///   alias for it in the body.
/// - `[alpha: f32, ...]` captures copies of locals into the kernel.
/// - `&x` slices are inputs and `&mut y` slices outputs, inputs first. With only
///   `&mut` slices the map runs in place: each is both an input and an output.
/// - One parameter per input (in place: per slice). With one output the body
///   returns a vector, with several an array of vectors.
/// - `unsafe` selects the `_unchecked` drivers: the slices must have equal
///   lengths, and the invocation must be inside an `unsafe` block.
///
/// Inside `dispatch_dyn!`, spell the vector as `Vector<S::f32xN>`: the `f32xN`
/// shorthand is not rewritten inside macro invocations.
///
/// ```rust
/// use thermite::prelude::*;
/// use thermite::backend::scalar::prelude::f32x4;
/// use thermite::math::TranscendentalMath;
///
/// let x = [1.0f32, 2.0, 3.0, 4.0, 5.0];
/// let y = [2.0f32; 5];
/// let mut out = [0.0f32; 5];
/// let alpha = 0.5f32;
///
/// thermite::map_slices!(f32x4: FloatVector<Element = f32> + TranscendentalMath, [alpha: f32],
///     &x, &y, &mut out, |x, y| x.powf(y) * V::splat(alpha));
///
/// assert_eq!(out, [0.5, 2.0, 4.5, 8.0, 12.5]);
///
/// // In place, two slices in and out.
/// let (mut a, mut b) = ([1.0f32; 5], [2.0f32; 5]);
/// thermite::map_slices!(f32x4, &mut a, &mut b, |a, b| [a + b, a - b]);
/// assert_eq!((a, b), ([3.0; 5], [-1.0; 5]));
/// ```
#[macro_export]
macro_rules! map_slices {
    (unsafe $($rest:tt)*) => { $crate::__map_slices_internal!(@head unchecked; $($rest)*) };
    ($($rest:tt)*) => { $crate::__map_slices_internal!(@head checked; $($rest)*) };
}

/// The stages of [`map_slices!`], selected by a leading `@tag`, in the order
/// they run: `@head` (vector, optional bound), `@bound` (collect the bound's
/// tokens), `@caps` (optional capture list), `@io` (sort `&` inputs from `&mut`
/// outputs, then the closure), `@emit` (kernel + driver call), and the leaves
/// `@kernel`, `@call`, `@ret`, `@count`. The header `[$mode ($V) $kind $bound]`
/// travels as one token tree.
#[doc(hidden)]
#[macro_export]
macro_rules! __map_slices_internal {
    (@head $mode:ident; $V:ty : $($rest:tt)*) => {
        $crate::__map_slices_internal!(@bound $mode ($V) []; $($rest)*)
    };
    (@head $mode:ident; $V:ty , $($rest:tt)*) => {
        $crate::__map_slices_internal!(@caps [$mode ($V) concrete []] $($rest)*)
    };

    // The bound runs to the first top-level comma.
    (@bound $mode:ident ($V:ty) [$($b:tt)*]; , $($rest:tt)*) => {
        $crate::__map_slices_internal!(@caps [$mode ($V) bound [$($b)*]] $($rest)*)
    };
    (@bound $mode:ident ($V:ty) [$($b:tt)*]; $t:tt $($rest:tt)*) => {
        $crate::__map_slices_internal!(@bound $mode ($V) [$($b)* $t]; $($rest)*)
    };

    (@caps $h:tt [$($c:ident : $ct:ty),* $(,)?] , $($rest:tt)*) => {
        $crate::__map_slices_internal!(@io $h [$($c : $ct),*] [] [] $($rest)*)
    };
    (@caps $h:tt $($rest:tt)*) => {
        $crate::__map_slices_internal!(@io $h [] [] [] $($rest)*)
    };

    (@io $h:tt $c:tt [$($i:expr),*] [$($o:expr),*] &mut $e:expr, $($rest:tt)*) => {
        $crate::__map_slices_internal!(@io $h $c [$($i),*] [$($o,)* $e] $($rest)*)
    };
    (@io $h:tt $c:tt [$($i:expr),*] [] & $e:expr, $($rest:tt)*) => {
        $crate::__map_slices_internal!(@io $h $c [$($i,)* $e] [] $($rest)*)
    };
    (@io $h:tt $c:tt $i:tt $o:tt | $($p:pat_param),* | $body:expr $(,)?) => {
        $crate::__map_slices_internal!(@emit $h $c $i $o [$($p),*] $body)
    };

    // In place: every slice is an input and an output.
    (@emit [$mode:ident ($V:ty) $kind:ident $b:tt] [$($c:ident : $ct:ty),*] [] [$($o:expr),+]
        [$($p:pat_param),*] $body:expr) => {{
        const __N: usize = $crate::__map_slices_internal!(@count $($o),+);
        $crate::__map_slices_internal!(@kernel $kind $b ($V) [$($c : $ct),*] __N __N [$($o),+] [$($p),*] $body);
        $crate::__map_slices_internal!(@call $mode mut ($V) __N [$(&mut ($o)[..]),+] [$($c),*])
    }};
    (@emit [$mode:ident ($V:ty) $kind:ident $b:tt] [$($c:ident : $ct:ty),*] [$($i:expr),+] [$($o:expr),+]
        [$($p:pat_param),*] $body:expr) => {{
        const __I: usize = $crate::__map_slices_internal!(@count $($i),+);
        const __O: usize = $crate::__map_slices_internal!(@count $($o),+);
        $crate::__map_slices_internal!(@kernel $kind $b ($V) [$($c : $ct),*] __I __O [$($o),+] [$($p),*] $body);
        $crate::__map_slices_internal!(@call $mode io ($V) __I __O [$(&($i)[..]),+] [$(&mut ($o)[..]),+] [$($c),*])
    }};

    (@kernel bound [$($b:tt)*] ($V:ty) [$($c:ident : $ct:ty),*] $I:ident $O:ident $outs:tt
        [$($p:pat_param),*] $body:expr) => {
        struct __MapSlicesKernel { $($c: $ct),* }

        impl<V: $($b)*> $crate::map::MapKernel<V, $I, $O> for __MapSlicesKernel {
            #[inline(always)]
            fn map(&self, [$($p),*]: [V; $I]) -> [V; $O] {
                $(let $c = self.$c;)*
                $crate::__map_slices_internal!(@ret $outs $body)
            }
        }
    };
    (@kernel concrete [] ($V:ty) [$($c:ident : $ct:ty),*] $I:ident $O:ident $outs:tt
        [$($p:pat_param),*] $body:expr) => {
        struct __MapSlicesKernel { $($c: $ct),* }

        impl $crate::map::MapKernel<$V, $I, $O> for __MapSlicesKernel {
            #[inline(always)]
            fn map(&self, [$($p),*]: [$V; $I]) -> [$V; $O] {
                #[allow(dead_code)]
                type V = $V;
                $(let $c = self.$c;)*
                $crate::__map_slices_internal!(@ret $outs $body)
            }
        }
    };

    (@call checked mut ($V:ty) $N:ident [$($s:expr),+] [$($c:ident),*]) => {
        $crate::map::map_slices_mut::<$V, _, $N>([$($s),+], &__MapSlicesKernel { $($c),* })
    };
    (@call unchecked mut ($V:ty) $N:ident [$($s:expr),+] [$($c:ident),*]) => {
        $crate::map::map_slices_mut_unchecked::<$V, _, $N>([$($s),+], &__MapSlicesKernel { $($c),* })
    };
    (@call checked io ($V:ty) $I:ident $O:ident [$($i:expr),+] [$($o:expr),+] [$($c:ident),*]) => {
        $crate::map::map_slices::<$V, _, $I, $O>([$($i),+], [$($o),+], &__MapSlicesKernel { $($c),* })
    };
    (@call unchecked io ($V:ty) $I:ident $O:ident [$($i:expr),+] [$($o:expr),+] [$($c:ident),*]) => {
        $crate::map::map_slices_unchecked::<$V, _, $I, $O>([$($i),+], [$($o),+], &__MapSlicesKernel { $($c),* })
    };

    // One output: the body is a vector. Several: an array of vectors.
    (@ret [$o:expr] $body:expr) => { [$body] };
    (@ret [$($o:expr),+] $body:expr) => { $body };

    (@count $($e:expr),*) => { 0usize $(+ { let _ = stringify!($e); 1 })* };
}

use generic_array::{ArrayLength, GenericArray, typenum::Unsigned};

use crate::{element::Element, map_layout, mask::GenericMask, vector::GenericVector};

/// A kernel for [`map_slices`] / [`map_slices_mut`]: `I` input vectors to `O`
/// output vectors, applied block by block.
///
/// Implement `map` with `#[inline(always)]`. It is inlined into the driver's
/// loop exactly once. Lanes past the end of the data (in the last block) hold
/// zero, and their results are discarded.
pub trait MapKernel<V, const I: usize, const O: usize> {
    fn map(&self, inputs: [V; I]) -> [V; O];
}

/// A kernel for [`map_reduce_slices`] / [`map_reduce_slices_mut`]: each block of
/// `I` input vectors becomes `A` accumulator contributions and `O` element
/// outputs.
///
/// The driver keeps `A` lane-wise accumulators, starting at [`identity`], and
/// returns [`finish`] of them. `finish` runs inside the dispatched function, so
/// the horizontal reduction gets the backend's features too.
///
/// Lanes past the end of the data (in the last block) hold zero. They run
/// through the kernel like any other lane. Afterwards their outputs are
/// discarded and their accumulator lanes restored, so `map` need not be neutral
/// on zero (`exp(0) = 1` is fine). This requires every method to be lane-wise:
/// lane `i` of a result may depend only on lane `i` of the arguments.
///
/// Implement every method with `#[inline(always)]`.
///
/// ```rust
/// use thermite::prelude::*;
/// use thermite::generic_array::typenum::U4;
/// use thermite::map::{MapReduceKernel, map_reduce_slices};
///
/// struct Dot;
///
/// impl<V: FloatVector> MapReduceKernel<V, 2, 1, 0> for Dot {
///     type Output = V::Element;
///     type Unroll = U4;
///
///     #[inline(always)]
///     fn identity(&self) -> [V; 1] { [V::ZERO] }
///
///     #[inline(always)]
///     fn map(&self, [x, y]: [V; 2]) -> ([V; 1], [V; 0]) { ([x * y], []) }
///
///     #[inline(always)]
///     fn reduce(&self, [a]: [V; 1], [b]: [V; 1]) -> [V; 1] { [a + b] }
///
///     #[inline(always)]
///     fn finish(&self, [a]: [V; 1]) -> V::Element { a.sum_elements() }
///
///     // Fused: one `mul_adde` per block instead of a multiply and an add.
///     #[inline(always)]
///     fn map_reduce(&self, [a]: [V; 1], [x, y]: [V; 2]) -> ([V; 1], [V; 0]) {
///         ([x.mul_adde(y, a)], [])
///     }
/// }
///
/// let x: &[f32] = &[1.0, 2.0, 3.0, 4.0, 5.0];
/// let y: &[f32] = &[2.0; 5];
///
/// let dot = thermite::dispatch_dyn!(for<S> |x: &[f32], y: &[f32]| -> f32 {
///     map_reduce_slices::<f32xN, _, 2, 1, 0>([x, y], [], &Dot)
/// });
///
/// assert_eq!(dot, 30.0);
/// ```
///
/// [`identity`]: MapReduceKernel::identity
/// [`finish`]: MapReduceKernel::finish
pub trait MapReduceKernel<V: GenericVector, const I: usize, const A: usize, const O: usize> {
    /// What the whole map-reduce returns.
    type Output;

    /// Vectors per loop iteration, each folded into its own accumulator set and
    /// joined with [`reduce`](Self::reduce) at the end. `U4` hides a
    /// latency-bound reduction (a sum). `U1`-`U2` suit kernels heavy enough to
    /// fill the registers on their own (exp). Relative to `V`, so the same
    /// unroll holds on every backend. At most `U8`.
    type Unroll: ArrayLength;

    /// The accumulators' start value: `0` for a sum, `-inf` for a max, `1` for a
    /// product.
    fn identity(&self) -> [V; A];

    /// One block: accumulator contributions and element outputs.
    fn map(&self, inputs: [V; I]) -> ([V; A], [V; O]);

    /// Combines a contribution into an accumulator, lane-wise. Also joins the
    /// unrolled accumulator sets.
    fn reduce(&self, acc: [V; A], contrib: [V; A]) -> [V; A];

    /// The horizontal reduction of the final accumulators: `sum_elements` for a
    /// sum, `max_element` for a max.
    fn finish(&self, acc: [V; A]) -> Self::Output;

    /// Map and reduce in one step. Override to fuse them (a dot product's
    /// `mul_adde`).
    #[inline(always)]
    fn map_reduce(&self, acc: [V; A], inputs: [V; I]) -> ([V; A], [V; O]) {
        let (contrib, out) = self.map(inputs);
        (self.reduce(acc, contrib), out)
    }
}

/// A [`MapKernel`] as a map-reduce kernel with no accumulators, so both share one
/// driver.
struct MapOnly<'a, K>(&'a K);

impl<V, K, const I: usize, const O: usize> MapReduceKernel<V, I, 0, O> for MapOnly<'_, K>
where
    V: GenericVector,
    K: MapKernel<V, I, O>,
{
    type Output = ();
    type Unroll = generic_array::typenum::U1;

    #[inline(always)]
    fn identity(&self) -> [V; 0] {
        []
    }

    #[inline(always)]
    fn map(&self, inputs: [V; I]) -> ([V; 0], [V; O]) {
        ([], self.0.map(inputs))
    }

    #[inline(always)]
    fn reduce(&self, _: [V; 0], _: [V; 0]) -> [V; 0] {
        []
    }

    #[inline(always)]
    fn finish(&self, _: [V; 0]) {}
}

/// Applies `kernel` over `inputs`, writing `outputs`. Every slice must have the
/// same length.
///
/// # Panics
///
/// If the slices differ in length.
#[thermite_macros::dispatch(V, thermite = "crate")]
pub fn map_slices<V, K, const I: usize, const O: usize>(
    inputs: [&[V::Element]; I],
    outputs: [&mut [V::Element]; O],
    kernel: &K,
) where
    V: GenericVector,
    K: MapKernel<V, I, O>,
{
    // SAFETY: CHECKED asserts the lengths.
    let (len, src, dst) = unsafe { split_io::<V::Element, I, O, true>(inputs, outputs) };

    // SAFETY: every slice holds `len` elements. The inputs are shared and the
    // outputs exclusive, so they do not alias.
    let [] = unsafe { map_reduce_raw::<V, _, I, 0, O>(len, src, dst, &MapOnly(kernel)) };
}

/// [`map_slices`] without the length check.
///
/// # Safety
///
/// Every slice must have the same length. The compiler is told so
/// (`assert_unchecked`), so a mismatch is undefined behavior.
#[thermite_macros::dispatch(V, thermite = "crate")]
pub unsafe fn map_slices_unchecked<V, K, const I: usize, const O: usize>(
    inputs: [&[V::Element]; I],
    outputs: [&mut [V::Element]; O],
    kernel: &K,
) where
    V: GenericVector,
    K: MapKernel<V, I, O>,
{
    // SAFETY: the caller guarantees equal lengths.
    let (len, src, dst) = unsafe { split_io::<V::Element, I, O, false>(inputs, outputs) };

    // SAFETY: as in `map_slices`.
    let [] = unsafe { map_reduce_raw::<V, _, I, 0, O>(len, src, dst, &MapOnly(kernel)) };
}

/// The common length and the raw pointers of `inputs` and `outputs`.
///
/// # Safety
///
/// Without `CHECKED`, every slice must have the same length.
#[inline(always)]
unsafe fn split_io<E, const I: usize, const O: usize, const CHECKED: bool>(
    inputs: [&[E]; I],
    outputs: [&mut [E]; O],
) -> (usize, [*const E; I], [*mut E; O]) {
    let len = if I > 0 {
        inputs[0].len()
    } else if O > 0 {
        outputs[0].len()
    } else {
        0
    };

    let mut src = [core::ptr::null(); I];
    let mut k = 0;
    while k < I {
        // SAFETY: forwarded from this function's contract.
        unsafe { same_len::<CHECKED>(inputs[k].len(), len) };
        src[k] = inputs[k].as_ptr();
        k += 1;
    }

    let mut dst = [core::ptr::null_mut(); O];
    let mut k = 0;
    while k < O {
        // SAFETY: forwarded from this function's contract.
        unsafe { same_len::<CHECKED>(outputs[k].len(), len) };
        dst[k] = outputs[k].as_mut_ptr();
        k += 1;
    }

    (len, src, dst)
}

/// Asserts `a == b`, or with `!CHECKED` promises it to the compiler.
///
/// # Safety
///
/// Without `CHECKED`, `a == b` must hold.
#[inline(always)]
unsafe fn same_len<const CHECKED: bool>(a: usize, b: usize) {
    if CHECKED {
        assert_eq!(a, b, "map_slices: slices differ in length");
    } else {
        // SAFETY: the `_unchecked` callers' contract.
        unsafe { core::hint::assert_unchecked(a == b) };
    }
}

/// Applies `kernel` to `data` in place: the `N` slices are read, transformed and
/// written back. Every slice must have the same length.
///
/// # Panics
///
/// If the slices differ in length.
#[thermite_macros::dispatch(V, thermite = "crate")]
pub fn map_slices_mut<V, K, const N: usize>(data: [&mut [V::Element]; N], kernel: &K)
where
    V: GenericVector,
    K: MapKernel<V, N, N>,
{
    // SAFETY: CHECKED asserts the lengths.
    let (len, src, dst) = unsafe { split_inplace::<V::Element, N, true>(data) };

    // SAFETY: every slice holds `len` elements. Each block reads all of its
    // inputs before writing any output, and blocks are disjoint, so reading and
    // writing the same memory is exact.
    let [] = unsafe { map_reduce_raw::<V, _, N, 0, N>(len, src, dst, &MapOnly(kernel)) };
}

/// [`map_slices_mut`] without the length check.
///
/// # Safety
///
/// Every slice must have the same length. The compiler is told so
/// (`assert_unchecked`), so a mismatch is undefined behavior.
#[thermite_macros::dispatch(V, thermite = "crate")]
pub unsafe fn map_slices_mut_unchecked<V, K, const N: usize>(data: [&mut [V::Element]; N], kernel: &K)
where
    V: GenericVector,
    K: MapKernel<V, N, N>,
{
    // SAFETY: the caller guarantees equal lengths.
    let (len, src, dst) = unsafe { split_inplace::<V::Element, N, false>(data) };

    // SAFETY: as in `map_slices_mut`, with equal lengths from the caller.
    let [] = unsafe { map_reduce_raw::<V, _, N, 0, N>(len, src, dst, &MapOnly(kernel)) };
}

/// Folds `kernel` over `inputs`, writing `outputs`, and returns `kernel.finish`
/// of the accumulators. Every slice must have the same length. Empty slices
/// finish `kernel.identity()`.
///
/// Each iteration folds `K::Unroll` consecutive vectors into as many independent
/// accumulator sets.
///
/// # Panics
///
/// If the slices differ in length.
#[thermite_macros::dispatch(V, thermite = "crate")]
pub fn map_reduce_slices<V, K, const I: usize, const A: usize, const O: usize>(
    inputs: [&[V::Element]; I],
    outputs: [&mut [V::Element]; O],
    kernel: &K,
) -> K::Output
where
    V: GenericVector,
    K: MapReduceKernel<V, I, A, O>,
{
    // SAFETY: CHECKED asserts the lengths.
    let (len, src, dst) = unsafe { split_io::<V::Element, I, O, true>(inputs, outputs) };

    // SAFETY: as in `map_slices`.
    let acc = unsafe { map_reduce_raw::<V, K, I, A, O>(len, src, dst, kernel) };
    kernel.finish(acc)
}

/// [`map_reduce_slices`] without the length check.
///
/// # Safety
///
/// Every slice must have the same length. The compiler is told so
/// (`assert_unchecked`), so a mismatch is undefined behavior.
#[thermite_macros::dispatch(V, thermite = "crate")]
pub unsafe fn map_reduce_slices_unchecked<V, K, const I: usize, const A: usize, const O: usize>(
    inputs: [&[V::Element]; I],
    outputs: [&mut [V::Element]; O],
    kernel: &K,
) -> K::Output
where
    V: GenericVector,
    K: MapReduceKernel<V, I, A, O>,
{
    // SAFETY: the caller guarantees equal lengths.
    let (len, src, dst) = unsafe { split_io::<V::Element, I, O, false>(inputs, outputs) };

    // SAFETY: as in `map_slices`.
    let acc = unsafe { map_reduce_raw::<V, K, I, A, O>(len, src, dst, kernel) };
    kernel.finish(acc)
}

/// [`map_reduce_slices`] in place: the `N` slices are read, transformed and
/// written back. Every slice must have the same length.
///
/// # Panics
///
/// If the slices differ in length.
#[thermite_macros::dispatch(V, thermite = "crate")]
pub fn map_reduce_slices_mut<V, K, const N: usize, const A: usize>(
    data: [&mut [V::Element]; N],
    kernel: &K,
) -> K::Output
where
    V: GenericVector,
    K: MapReduceKernel<V, N, A, N>,
{
    // SAFETY: CHECKED asserts the lengths.
    let (len, src, dst) = unsafe { split_inplace::<V::Element, N, true>(data) };

    // SAFETY: as in `map_slices_mut`.
    let acc = unsafe { map_reduce_raw::<V, K, N, A, N>(len, src, dst, kernel) };
    kernel.finish(acc)
}

/// [`map_reduce_slices_mut`] without the length check.
///
/// # Safety
///
/// Every slice must have the same length. The compiler is told so
/// (`assert_unchecked`), so a mismatch is undefined behavior.
#[thermite_macros::dispatch(V, thermite = "crate")]
pub unsafe fn map_reduce_slices_mut_unchecked<V, K, const N: usize, const A: usize>(
    data: [&mut [V::Element]; N],
    kernel: &K,
) -> K::Output
where
    V: GenericVector,
    K: MapReduceKernel<V, N, A, N>,
{
    // SAFETY: the caller guarantees equal lengths.
    let (len, src, dst) = unsafe { split_inplace::<V::Element, N, false>(data) };

    // SAFETY: as in `map_slices_mut`, with equal lengths from the caller.
    let acc = unsafe { map_reduce_raw::<V, K, N, A, N>(len, src, dst, kernel) };
    kernel.finish(acc)
}

/// The common length of `data` and its pointers, as both inputs and outputs.
///
/// # Safety
///
/// Without `CHECKED`, every slice must have the same length.
#[inline(always)]
unsafe fn split_inplace<E, const N: usize, const CHECKED: bool>(
    data: [&mut [E]; N],
) -> (usize, [*const E; N], [*mut E; N]) {
    let len = if N > 0 { data[0].len() } else { 0 };

    let mut src = [core::ptr::null(); N];
    let mut dst = [core::ptr::null_mut(); N];
    let mut k = 0;
    while k < N {
        // SAFETY: forwarded from this function's contract.
        unsafe { same_len::<CHECKED>(data[k].len(), len) };
        dst[k] = data[k].as_mut_ptr();
        src[k] = dst[k] as *const _;
        k += 1;
    }

    (len, src, dst)
}

/// Hides a pointer from the optimizer so the loop body cannot be specialized on
/// which buffer it reads. Without it LLVM duplicates the kernel into a full-block
/// path and a tail path, defeating the single inlined copy.
#[inline(always)]
#[crate::no_panic]
fn opaque<T>(p: *mut T) -> *mut T {
    cfg_select! {
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "arm",
            target_arch = "aarch64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "loongarch64",
        ) => {
            let mut p = p;
            // SAFETY: an empty template that only claims the register may change.
            unsafe { core::arch::asm!("/* {0} */", inout(reg) p, options(pure, nomem, nostack, preserves_flags)) };
            p
        }
        _ => core::hint::black_box(p),
    }
}

/// The shared driver: folds `kernel` over the slices and returns the joined
/// lane-wise accumulators.
///
/// # Safety
///
/// Every input pointer is valid for reading and every output pointer for writing
/// `len` elements. An input may equal an output, otherwise they must not overlap.
#[inline(always)]
unsafe fn map_reduce_raw<V, K, const I: usize, const A: usize, const O: usize>(
    len: usize,
    inputs: [*const V::Element; I],
    outputs: [*mut V::Element; O],
    kernel: &K,
) -> [V; A]
where
    V: GenericVector,
    K: MapReduceKernel<V, I, A, O>,
{
    // The staging buffers hold elements in memory order, which a `V` may not
    // (composites keep their parts separately), so they are raw storage sized
    // for at least LANES elements per vector.
    const { assert!(size_of::<V>() >= size_of::<V::Element>() * V::LANES) };
    const {
        assert!(
            K::Unroll::USIZE > 0 && K::Unroll::USIZE <= 8,
            "MapReduceKernel::Unroll must be U1..=U8"
        )
    };

    let u = K::Unroll::USIZE;

    if len == 0 {
        return kernel.identity();
    }

    let n = V::LANES;
    let block = n * u;

    // Full blocks end here. A one-lane backend with `U1` has no partial block,
    // so the staging below folds away.
    let full_end = map_layout::full_end(len, block);

    let mut acc: GenericArray<[V; A], K::Unroll> = splat_array(kernel.identity());

    // One block of `u` vectors each. A vector stored at element offset `j * n`
    // ends within `u * size_of::<V>()` bytes.
    let mut stage_in = [const { MaybeUninit::<GenericArray<V, K::Unroll>>::uninit() }; I];
    let mut stage_out = [const { MaybeUninit::<GenericArray<V, K::Unroll>>::uninit() }; O];

    // The body always reads `src` and writes `dst`. They walk the slices, then
    // are pointed at the staging buffers for one last pass over the tail.
    let mut src = inputs;
    let mut dst = outputs;
    let mut tail = false;

    // The tail block runs unmasked. `saved` holds the accumulators from before
    // it, and after the loop its dead lanes (`!live`) are restored from there.
    let mut live: GenericArray<V::Mask, K::Unroll> = splat_array(V::prefix_mask(n));
    let mut saved = acc.clone();

    if full_end == 0 {
        // SAFETY: only a partial block exists.
        unsafe {
            stage_tail::<V, I, O, K::Unroll>(
                0,
                len,
                &inputs,
                &mut stage_in,
                &mut src,
                &mut dst,
                &mut stage_out,
                &mut live,
            )
        };
        tail = true;
    }

    let mut idx = 0;
    loop {
        let mut s = [core::ptr::null_mut(); I];
        let mut k = 0;
        while k < I {
            s[k] = hide::<V, _>(src[k] as *mut V::Element);
            k += 1;
        }
        let mut d = [core::ptr::null_mut(); O];
        let mut k = 0;
        while k < O {
            d[k] = hide::<V, _>(dst[k]);
            k += 1;
        }

        // The only kernel call site, unrolled `u` times. Literal indices: LLVM
        // keeps a `while j < u` loop rolled once the body is large, which sends
        // the accumulators through memory.
        macro_rules! step {
            ($($j:literal)*) => {$(
                if u > $j {
                    let mut v = [V::EMPTY; I];
                    let mut k = 0;
                    while k < I {
                        // SAFETY: `s[k]` is a full in-bounds block or the staged buffer.
                        v[k] = unsafe { V::load(s[k].add($j * n)) };
                        k += 1;
                    }

                    let (a, r) = kernel.map_reduce(acc[$j], v);
                    acc[$j] = a;

                    let mut k = 0;
                    while k < O {
                        // SAFETY: `d[k]` is a full in-bounds block or the staging buffer.
                        unsafe { r[k].store(d[k].add($j * n)) };
                        k += 1;
                    }
                }
            )*};
        }
        step!(0 1 2 3 4 5 6 7);

        idx = map_layout::next_block(idx, block, full_end);

        if idx < full_end {
            let mut k = 0;
            while k < I {
                // SAFETY: the whole block ends within `full_end <= len` (`next_block`).
                src[k] = unsafe { inputs[k].add(idx) };
                k += 1;
            }
            let mut k = 0;
            while k < O {
                // SAFETY: as above.
                dst[k] = unsafe { outputs[k].add(idx) };
                k += 1;
            }
            continue;
        }

        if tail {
            let remaining = len - full_end;
            let mut k = 0;
            while k < O {
                let buf = stage_out[k].as_ptr().cast::<V::Element>();
                let mut j = 0;
                while j < u {
                    let (lo, count) = map_layout::tail_window(j, n, remaining);
                    // SAFETY: writes only `count` elements from `full_end + lo`,
                    // which are in bounds. Masked stores are slow on some CPUs
                    // (microcoded on AMD), so only the partial vector takes one.
                    unsafe {
                        let v = V::load(buf.add(j * n));
                        if count == n {
                            v.store(outputs[k].add(full_end + lo));
                        } else if count > 0 {
                            v.copy_to_slice_partial(core::slice::from_raw_parts_mut(
                                outputs[k].add(full_end + lo),
                                count,
                            ));
                        }
                    }
                    j += 1;
                }
                k += 1;
            }
            break;
        }

        if full_end < len {
            saved = acc.clone();

            // SAFETY: `full_end < len`, the partial block.
            unsafe {
                stage_tail::<V, I, O, K::Unroll>(
                    full_end,
                    len,
                    &inputs,
                    &mut stage_in,
                    &mut src,
                    &mut dst,
                    &mut stage_out,
                    &mut live,
                )
            };
            tail = true;
            continue;
        }

        break;
    }

    if tail {
        let mut j = 0;
        while j < u {
            let mut a = 0;
            while a < A {
                acc[j][a] = live[j].select(acc[j][a], saved[j][a]);
                a += 1;
            }
            j += 1;
        }
    }

    // Join the `u` accumulator sets as a tree.
    let mut stride = 1;
    while stride < u {
        let mut j = 0;
        while j + stride < u {
            acc[j] = kernel.reduce(acc[j], acc[j + stride]);
            j += stride * 2;
        }
        stride *= 2;
    }

    acc[0]
}

/// Stages the partial block `from..len` as `U` zero-padded vectors (masked loads
/// that never read past `len`), points `src` and `dst` at the staging buffers and
/// sets each vector's `live` lanes.
///
/// # Safety
///
/// `from < len`, and every input holds `len` elements.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[crate::no_panic]
unsafe fn stage_tail<V: GenericVector, const I: usize, const O: usize, U: ArrayLength>(
    from: usize,
    len: usize,
    inputs: &[*const V::Element; I],
    stage_in: &mut [MaybeUninit<GenericArray<V, U>>; I],
    src: &mut [*const V::Element; I],
    dst: &mut [*mut V::Element; O],
    stage_out: &mut [MaybeUninit<GenericArray<V, U>>; O],
    live: &mut GenericArray<V::Mask, U>,
) {
    let zero = <V::Element as Element>::ZERO;
    let n = V::LANES;
    let u = U::USIZE;
    let remaining = len - from;

    let mut k = 0;
    while k < I {
        let buf = stage_in[k].as_mut_ptr().cast::<V::Element>();
        let mut j = 0;
        while j < u {
            let (lo, count) = map_layout::tail_window(j, n, remaining);
            // SAFETY: `count` elements from `from + lo` are in bounds, and the store ends
            // within `buf`'s `u` vectors. Only the partial vector needs a masked load.
            unsafe {
                let v = if count == n {
                    V::load(inputs[k].add(from + lo))
                } else {
                    V::from_slice_or(core::slice::from_raw_parts(inputs[k].add(from + lo), count), zero)
                };
                v.store(buf.add(j * n));
            }
            j += 1;
        }
        src[k] = buf;
        k += 1;
    }

    let mut k = 0;
    while k < O {
        dst[k] = stage_out[k].as_mut_ptr().cast();
        k += 1;
    }

    let mut j = 0;
    while j < u {
        live[j] = V::prefix_mask(map_layout::tail_window(j, n, remaining).1);
        j += 1;
    }
}

/// A `GenericArray` of `N` copies of `x`.
#[inline(always)]
#[crate::no_panic]
fn splat_array<T: Copy, N: ArrayLength>(x: T) -> GenericArray<T, N> {
    let mut a = MaybeUninit::<GenericArray<T, N>>::uninit();
    let p = a.as_mut_ptr().cast::<T>();
    let mut j = 0;
    while j < N::USIZE {
        // SAFETY: `j < N`, and a `GenericArray` is laid out as `[T; N]`.
        unsafe { p.add(j).write(x) };
        j += 1;
    }
    // SAFETY: every element was written.
    unsafe { a.assume_init() }
}

/// `opaque`, except on a one-lane backend: with no partial block there is
/// nothing to protect, and the barrier would stop LLVM from auto-vectorizing
/// the loop.
#[inline(always)]
#[crate::no_panic]
fn hide<V: GenericVector, T>(p: *mut T) -> *mut T {
    if const { V::LANES == 1 } { p } else { opaque(p) }
}
