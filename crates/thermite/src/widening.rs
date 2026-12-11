//! Product layouts for widening multiplication.
//!
//! A widening multiply is vertical: lane `i` of `a` times lane `i` of `b`, with each
//! product twice as wide as its inputs (`u8 -> u16`, `u16 -> u32`, `u32 -> u64`, and the
//! signed three). `N` products need two registers of the wide type, so the operation
//! always returns a pair, and a [`WideningMode`] decides which product lands where:
//!
//! | Mode | `.0` holds products of lanes | `.1` holds products of lanes | Native on |
//! |---|---|---|---|
//! | [`EvenOdd`] | `0, 2, 4, ..` | `1, 3, 5, ..` | x86 (`pmuludq`, `pmuldq`, mask + `pmullw`) |
//! | [`LoHi`] | `0 .. N/2` | `N/2 .. N` | NEON (`vmull`), wasm (`extmul`) |
//! | [`Native`] | whichever of the two is cheapest on the backend | | |
//!
//! [`Native`] is for results that are reduced or otherwise layout-insensitive (an integer
//! dot product, a sum of squares). Which product sits in which lane then differs between
//! backends, so anything that stores products per lane, or must be reproducible across
//! machines (hashes, RNGs), names [`EvenOdd`] or [`LoHi`].
//!
//! The two halves of the pair are computed independently wherever the backend allows, so
//! a caller that discards one pays only for the other.

/// The product layout of a widening multiply. See the [module docs](self).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WideningLayout {
    /// `.0` = even lanes, `.1` = odd lanes.
    EvenOdd,
    /// `.0` = the low half of the lanes, `.1` = the high half, both in lane order.
    LoHi,
    /// The cheapest of the other two on the current backend.
    Native,
}

/// A widening-multiply layout, as a compile-time parameter: `a.widening_mul::<EvenOdd>(b)`.
pub trait WideningMode {
    const LAYOUT: WideningLayout;
}

/// Even-lane products in `.0`, odd-lane products in `.1`.
pub struct EvenOdd;

/// Low-half products in `.0`, high-half products in `.1`, each in lane order.
pub struct LoHi;

/// The cheapest layout on the current backend, only for layout-insensitive results.
pub struct Native;

impl WideningMode for EvenOdd {
    const LAYOUT: WideningLayout = WideningLayout::EvenOdd;
}

impl WideningMode for LoHi {
    const LAYOUT: WideningLayout = WideningLayout::LoHi;
}

impl WideningMode for Native {
    const LAYOUT: WideningLayout = WideningLayout::Native;
}

/// Whether `mode` means [`LoHi`] on a register whose native layout is `native`.
#[inline(always)]
pub(crate) const fn is_lo_hi(mode: WideningLayout, native: WideningLayout) -> bool {
    match mode {
        WideningLayout::Native => matches!(native, WideningLayout::LoHi),
        _ => matches!(mode, WideningLayout::LoHi),
    }
}
