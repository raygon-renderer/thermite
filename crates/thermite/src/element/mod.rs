use generic_array::typenum;

/// Picks one of three types by the target's pointer width (16, 32 or 64 bits).
pub trait FindPointerSize<U16, U32, U64> {
    type Output;
}

impl<U16, U32, U64> FindPointerSize<U16, U32, U64> for () {
    #[cfg(target_pointer_width = "16")]
    type Output = U16;

    #[cfg(target_pointer_width = "32")]
    type Output = U32;

    #[cfg(target_pointer_width = "64")]
    type Output = U64;
}

/// The unsigned integer type corresponding to the pointer width of the target architecture.
///
/// It will be `u16` on 16-bit targets, `u32` on 32-bit targets, and `u64` on 64-bit targets.
pub type USize = <() as FindPointerSize<u16, u32, u64>>::Output;

/// The signed integer type corresponding to the pointer width of the target architecture.
///
/// It will be `i16` on 16-bit targets, `i32` on 32-bit targets, and `i64` on 64-bit targets.
pub type ISize = <() as FindPointerSize<i16, i32, i64>>::Output;

/// Common trait for types that can be used as elements in SIMD registers.
pub trait Element: 'static + Sized + Copy + Default + PartialEq + PartialOrd + core::fmt::Debug {
    /// Unsigned integer type to be used with operations that require unsigned counts, such as shifts.
    type Unsigned: UnsignedIntegerElement<Signed = Self::Signed>;
    /// SignedBits integer type to be used with operations that require signed counts, such as shifts.
    ///
    /// Always the same width as [`Unsigned`](Self::Unsigned). Not necessarily the width
    /// of `Self`: composite elements forward their inner element's twins.
    type Signed: SignedIntegerElement<Unsigned = Self::Unsigned, BitWidth = <Self::Unsigned as IntegerElement>::BitWidth>;

    const ZERO: Self;
    const ONE: Self;

    /// The greatest value under this type's natural total order, and the least.
    ///
    /// **Not the same as the greatest finite value for floats**, where these are
    /// the infinities, which is why these constants exist. A sorting network
    /// pads a partial register with a value that must sort past every real
    /// input, and `f32::MAX` does not sort past `f32::INFINITY`. Padding the
    /// prefix-scan ladder with `f32::MAX` turns a `+inf` input lane into
    /// `f32::MAX`.
    ///
    /// NaN is deliberately not accounted for. It is unordered, so no value
    /// sorts past it and no sentinel can. A float sort has to handle NaN before
    /// the network sees it (see `thermite-sort`).
    const ORDER_MAX: Self;
    /// The least value under this type's natural total order. See
    /// [`ORDER_MAX`](Self::ORDER_MAX).
    const ORDER_MIN: Self;

    /// Whether values of this type can be _unordered_ under [`PartialOrd`]
    /// (float NaN). `false` for every integer type.
    ///
    /// This is a compile-time gate, not a detector: sorting and searching
    /// algorithms use it to skip their NaN pre-pass entirely for types that
    /// cannot contain one, folding the code away at monomorphization. The
    /// runtime test for the lanes themselves is order-theoretic and needs no
    /// per-type code: a value is unordered iff `v != v`, so
    /// `v.cmp_eq(v)` masks the ordered lanes on any vector, including
    /// composite vectors, whose comparisons delegate to their value part.
    ///
    /// Composite element types (e.g. `Compensated<E>`) should forward their
    /// inner element's value rather than restate it.
    const HAS_UNORDERED: bool = false;

    /// Whether this is a floating-point element type. This is distinct
    /// from `HAS_UNORDERED` because some float types may
    /// not have NaN and so are ordered, but still have some special
    /// properties of floats.
    const IS_FLOAT: bool = false;

    fn from_i8(value: i8) -> Self;
    fn from_u8(value: u8) -> Self;
    fn from_u16(value: u16) -> Self;
}

pub trait ElementExt: Element {
    type Element: Element<Unsigned = Self::Unsigned, Signed = Self::Signed>;
}

impl<T: Element> ElementExt for T {
    type Element = Self;
}

pub trait MaskElement: 'static + Sized + Copy + Default + PartialEq + core::fmt::Debug {
    /// When used as a mask, represents "true"
    const TRUTHY: Self;
    /// When used as a mask, represents "false"
    const FALSY: Self;

    /// Convert the element, as a mask, to a boolean value.
    fn to_bool(self) -> bool;

    /// Create the element, as a mask, from a boolean value.
    #[inline(always)]
    fn from_bool(value: bool) -> Self {
        if value { Self::TRUTHY } else { Self::FALSY }
    }
}

pub trait SignedElement: Element + core::ops::Neg<Output = Self> {
    fn abs(self) -> Self;
    fn signum(self) -> Self;
}

macro_rules! impl_element {
    ($(($t:ty, $u:ty, $s:ty, $sign:ident)),+) => {$(
        impl MaskElement for $t {
            const TRUTHY: Self = !0;
            const FALSY: Self = 0;

            #[inline(always)] fn to_bool(self) -> bool { self != 0 }
        }

        impl Element for $t {
            type Unsigned = $u;
            type Signed = $s;

            const ZERO: Self = 0;
            const ONE: Self = 1;

            const ORDER_MAX: Self = <$t>::MAX;
            const ORDER_MIN: Self = <$t>::MIN;

            #[inline(always)] fn from_i8(value: i8) -> Self { value as $t }
            #[inline(always)] fn from_u8(value: u8) -> Self { value as $t }
            #[inline(always)] fn from_u16(value: u16) -> Self { value as $t }
        }

        impl IntegerElement for $t {
            type BitWidth = typenum::U<{ <$t>::BITS as usize }>;
            type IsSigned = typenum::$sign;

            #[inline(always)] fn logical_shr(self, n: $u) -> Self { ((self as $u) >> n) as $t }
            #[inline(always)] fn to_offset(self) -> isize { self as isize }
        }
    )+};

    (F $f:ty, $u:ty, $s:ty) => {
        impl MaskElement for $f {
            const TRUTHY: Self = <$f>::from_bits(!0);
            const FALSY: Self = <$f>::from_bits(0);

            #[inline(always)] fn to_bool(self) -> bool { self.to_bits() != 0 }
        }

        impl SignedElement for $f {
            #[inline(always)] fn abs(self) -> Self { <$f>::abs(self) }
            #[inline(always)] fn signum(self) -> Self { <$f>::signum(self) }
        }

        impl Element for $f {
            type Unsigned = $u;
            type Signed = $s;

            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;

            const ORDER_MAX: Self = <$f>::INFINITY;
            const ORDER_MIN: Self = <$f>::NEG_INFINITY;

            const HAS_UNORDERED: bool = true;
            const IS_FLOAT: bool = true;

            #[inline(always)] fn from_i8(value: i8) -> Self { value as $f }
            #[inline(always)] fn from_u8(value: u8) -> Self { value as $f }
            #[inline(always)] fn from_u16(value: u16) -> Self { value as $f }
        }
    }
}

impl_element! {
    (u8, u8, i8, B0),
    (u16, u16, i16, B0),
    (u32, u32, i32, B0),
    (u64, u64, i64, B0),
    (i8, u8, i8, B1),
    (i16, u16, i16, B1),
    (i32, u32, i32, B1),
    (i64, u64, i64, B1)
    //(f32, u32, i32),
    //(f64, u64, i64)
}

impl_element!(F f32, u32, i32);
impl_element!(F f64, u64, i64);

/// A trait for integer element types that can be used in SIMD operations.
///
/// This trait is implemented for all primitive integer types that also implement `Element`, and
/// wrapping addition and multiplication.
pub trait IntegerElement:
    Element
    + crate::divider::Denominator
    + num_traits::PrimInt
    + num_traits::WrappingAdd
    + num_traits::WrappingMul
    + num_traits::WrappingSub
    + core::ops::Shr<Output = Self>
    + core::ops::Shl<Output = Self>
    + core::ops::Shr<Self::Unsigned, Output = Self>
    + core::ops::Shl<Self::Unsigned, Output = Self>
{
    /// Width of this type in bits. Tied across the signed/unsigned twins by
    /// [`Element::Signed`], [`SignedIntegerElement`] and [`UnsignedIntegerElement`].
    type BitWidth: typenum::Unsigned;

    /// `B1` for signed integers, `B0` for unsigned. Lets impls dispatch on
    /// signedness without overlapping (see [`RawIntegerVector`](crate::vector::RawIntegerVector)).
    type IsSigned: typenum::Bit;

    /// Logical (zero-fill) right shift by `n` bits, independent of signedness.
    fn logical_shr(self, n: Self::Unsigned) -> Self;

    /// This value as a pointer offset in elements: zero-extended for unsigned
    /// types (an index), sign-extended for signed ones (an offset that may be
    /// negative). Used by gather/scatter.
    fn to_offset(self) -> isize;
}

// The `BitWidth` tie lives here and on `Element::Signed`, not on `IntegerElement`:
// tying it there is a cycle (E0391), and bounding the twin from the subtraits
// overflows the solver (E0275) in the `WellFormed*` blanket impls.
pub trait SignedIntegerElement:
    IntegerElement<
        Signed = Self,
        IsSigned = typenum::B1,
        BitWidth = <<Self as Element>::Unsigned as IntegerElement>::BitWidth,
    > + num_traits::Signed
    + TryInto<isize>
{
}
pub trait UnsignedIntegerElement:
    IntegerElement<Unsigned = Self, IsSigned = typenum::B0> + num_traits::Unsigned + TryInto<usize> + TryFrom<usize>
{
}

impl<S> SignedIntegerElement for S where
    S: IntegerElement<
            Signed = S,
            IsSigned = typenum::B1,
            BitWidth = <<S as Element>::Unsigned as IntegerElement>::BitWidth,
        > + num_traits::Signed
        + TryInto<isize>
{
}
impl<U> UnsignedIntegerElement for U where
    U: IntegerElement<Unsigned = U, IsSigned = typenum::B0> + num_traits::Unsigned + TryInto<usize> + TryFrom<usize>
{
}

/// An integer element with a twice-as-wide element of the same signedness: the output
/// element of [`WideningMulRegister`](crate::register::WideningMulRegister).
pub trait WideningElement: IntegerElement {
    type Wide: IntegerElement<IsSigned = Self::IsSigned>;

    /// Zero- or sign-extend to [`Wide`](Self::Wide), per signedness.
    fn widen(self) -> Self::Wide;
}

macro_rules! impl_widening_element {
    ($($narrow:ty => $wide:ty),* $(,)?) => {$(
        impl WideningElement for $narrow {
            type Wide = $wide;

            #[inline(always)]
            fn widen(self) -> $wide {
                self as $wide
            }
        }
    )*};
}

impl_widening_element!(u8 => u16, u16 => u32, u32 => u64, i8 => i16, i16 => i32, i32 => i64);

pub mod float;
pub use float::{FloatElement, FloatElementWithBits, IntConst, RatioConst};
