//! Filters, one independent filter per lane: recursive (SVF, biquad, first-order,
//! pink) and FIR ([`Fir`] with fixed taps, [`LaneFir`] with taps per lane).
//!
//! Per-sample coefficient ramps: [`SvfRamp`], [`BiquadRamp`]. Fourth-order SVF
//! cascade: [`Svf4`]. Frequency-domain evaluation of a response:
//! [`FrequencyResponse`].
//!
//! Lanes are channels and time is the loop: each output sample depends on
//! the previous one, so the parallelism is across signals. Every lane carries its own
//! coefficients, so one vector can hold channels with different cutoffs, resonances and
//! even response types. Filter design at init (Butterworth, minimum phase, spectra) is
//! in [`crate::design`].
//!
//! Every filter is a [`Node`](crate::node::Node): tuples chain them in series and
//! [`process_block`](crate::node::process_block) runs a bank over a `[T][G]` block.
//!
//! Designs take the sample rate and frequencies in Hz and amplitude gains, and each lane
//! is its own filter.
//!
//! # Coefficient storage
//!
//! The coefficient structs ([`BiquadCoefs<S>`], [`SvfCoefs<S>`], [`FirstOrderCoefs<S>`],
//! [`CombCoefs<S>`]) are generic over how they store their values: scalar storage
//! (`BiquadCoefs<f64>`) is one filter design shared by every lane, vector storage
//! (`BiquadCoefs<f64x4>`) gives each lane its own. A filter runs in `V` from any storage `S`
//! that converts into `V` through [`IntoVector`]: `Biquad<V, S = V>`. Each design comes as a
//! twin: the plain name takes scalars and computes the coefficients in the 1-lane register of
//! an ISA `S` ([`Fx1`]), `BiquadCoefs::lowpass::<S>(..)`. The `_v` name takes anything that
//! converts into `V` (per-lane values, or composites such as `Dual` whose derivatives carry
//! through the design), `BiquadCoefs::<V>::lowpass_v(..)`. The structs derive
//! [`Promote`](thermite::into_vector::Promote).

use thermite::element::FloatElementWithBits;
use thermite::prelude::*;

/// The 1-lane float vector of ISA `S` with element `F`, where the scalar designs compute
/// their coefficients: one lane of work, on the ISA's own instructions (FMA included).
pub type Fx1<S, F> = Vector<
    <S as SizedSimd<F, <F as FloatElementWithBits>::SignedBits, <F as FloatElementWithBits>::Bits>>::fx1,
>;

/// Conversion of a coefficient struct with fields `$f` into `V` field by field, and lane 0
/// of each field (for the scalar designs, computed in [`Fx1`]).
macro_rules! coefs_storage {
    ($name:ident { $($f:ident),* $(,)? }) => {
        /// The coefficients in `V`, field by field: per lane where the storage is.
        #[thermite::no_panic_all]
        impl<V, S: IntoVector<V>> IntoVector<$name<V>> for $name<S> {
            const IS_VECTOR: bool = S::IS_VECTOR;

            #[inline(always)]
            fn into_vector(self) -> $name<V> {
                $name { $($f: self.$f.into_vector()),* }
            }
        }

        #[thermite::no_panic_all]
        impl<V: GenericVector> $name<V> {
            /// Lane 0 of every coefficient.
            #[inline(always)]
            pub(crate) fn lane0(self) -> $name<V::Element> {
                $name { $($f: self.$f.extract::<0>()),* }
            }
        }
    };
}

/// Twin designs over one private body in `V`: `$name::<S>(scalars)` computes in [`Fx1`] and
/// keeps lane 0, `$name_v(values converting into V)` computes in `V`. `$kind` is the body's
/// return: `coefs` (`Self`), `pair` (`[Self; 2]`) or `value` (`V`).
macro_rules! designs {
    (@ret coefs, $t:ty, $c:ty) => { $c };
    (@ret pair, $t:ty, $c:ty) => { [$c; 2] };
    (@ret value, $t:ty, $c:ty) => { $t };
    (@lane0 coefs, $w:expr) => { $w.lane0() };
    (@lane0 pair, $w:expr) => {{ let [a, b] = $w; [a.lane0(), b.lane0()] }};
    (@lane0 value, $w:expr) => { $w.extract::<0>() };
    (
        $coefs:ident: $bound:path;
        $(
            $(#[$meta:meta])*
            $name:ident / $name_v:ident => $build:ident($($arg:ident: $ty:ident),* $(,)?) -> $kind:ident;
        )*
    ) => {
        #[thermite::no_panic_all]
        impl<F: thermite::register::well_formed::WellFormedFloatElement> $coefs<F> {
            $(
                $(#[$meta])*
                ///
                #[doc = concat!("Computed in the 1-lane register of ISA `S` ([`Fx1`](crate::filter::Fx1)); [`", stringify!($name_v), "`](Self::", stringify!($name_v), ") takes per-lane or composite values.")]
                #[inline(always)]
                pub fn $name<S: FloatSimd<F>>($($arg: F),*) -> designs!(@ret $kind, F, $coefs<F>)
                where
                    crate::filter::Fx1<S, F>: $bound + GenericVector<Element = F>,
                {
                    designs!(@lane0 $kind, $coefs::<crate::filter::Fx1<S, F>>::$build($(<crate::filter::Fx1<S, F>>::splat($arg)),*))
                }
            )*
        }

        #[thermite::no_panic_all]
        impl<V: $bound> $coefs<V> {
            $(
                #[doc = concat!("As [`", stringify!($name), "`](", stringify!($coefs), "::", stringify!($name), "), from values that convert into `V`: per-lane parameters, or composite ones whose derivatives carry through the design.")]
                #[inline(always)]
                pub fn $name_v<$($ty: IntoVector<V>),*>($($arg: $ty),*) -> designs!(@ret $kind, V, Self) {
                    Self::$build($($arg.into_vector()),*)
                }
            )*
        }
    };
}

/// Filter-at-rest twins of coefficient designs: `$name::<S>(scalars)` holds scalar
/// coefficients ([`designs!`]'s scalar form), `$name_v` vector ones.
macro_rules! filter_designs {
    (
        $filter:ident, $coefs:ident: $bound:path;
        $( $name:ident / $name_v:ident ($($arg:ident: $ty:ident),* $(,)?); )*
    ) => {
        #[thermite::no_panic_all]
        impl<V: FloatVector, F: thermite::register::well_formed::WellFormedFloatElement> $filter<V, F> {
            $(
                #[doc = concat!("At rest with [`", stringify!($coefs), "::", stringify!($name), "`] (scalar coefficients, computed in ISA `S`'s 1-lane register).")]
                #[inline(always)]
                pub fn $name<S: FloatSimd<F>>($($arg: F),*) -> Self
                where
                    crate::filter::Fx1<S, F>: $bound + GenericVector<Element = F>,
                {
                    Self::new($coefs::$name::<S>($($arg),*))
                }
            )*
        }

        #[thermite::no_panic_all]
        impl<V: $bound> $filter<V> {
            $(
                #[doc = concat!("At rest with [`", stringify!($coefs), "::", stringify!($name_v), "`] (coefficients in `V`).")]
                #[inline(always)]
                pub fn $name_v<$($ty: IntoVector<V>),*>($($arg: $ty),*) -> Self {
                    Self::new($coefs::$name_v($($arg),*))
                }
            )*
        }
    };
}

mod biquad;
mod comb;
mod fir;
mod first_order;
mod lane_fir;
mod lane_fir_index;
mod pink;
mod ramp;
mod response;
mod svf;
mod sweep;
#[cfg(feature = "alloc")]
mod zero_phase;

pub use biquad::{Biquad, BiquadCoefs};
pub use comb::{Comb, CombCoefs};
pub use fir::{Fir, fir3};
pub use first_order::{FirstOrder, FirstOrderCoefs};
pub use lane_fir::LaneFir;
pub use pink::Pinkpass;
pub use response::{Bin, FrequencyResponse, GroupDelay, freqz, freqz_p, group_delay_grid, group_delay_grid_p};
pub use ramp::{BiquadRamp, SvfRamp};
pub use svf::{Svf, Svf4, SvfCoefs};
pub use sweep::{SvfMode, SvfSweep};
#[cfg(feature = "alloc")]
pub use zero_phase::{filtfilt, filtfilt_p};
