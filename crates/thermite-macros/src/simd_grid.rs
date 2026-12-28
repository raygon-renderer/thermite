//! The `Simd` trait family of thermite's `simd.rs`, generated: every `{element}x{lanes}` slot,
//! its bounds, the vector mirrors, the blanket impls, and the aliases and name lists derived
//! from them. `simd.rs` writes each trait's header and docs and hands the empty item to
//! `simd_grid!`. Nothing about a slot is written by hand there.
//!
//! # Reading the result
//!
//! The `reference` input below lists the expansion, one slot per line. `just simd-grid-doc`
//! writes that listing to `.claude/skills/thermite/references/simd-grid.md`; rerun it after
//! any change here.
//!
//! # Tables
//!
//! The tables are [`LANES`] (1, 2, 4, 8, 16, 32), [`ELEMS`] (`f32`, `i32`, `u32`, `f64`,
//! `i64`, `u64`, `i16`, `u16`, `i8`, `u8`), and the pointer-sized pair [`PTRS`], which has
//! slots from two lanes up.
//!
//! # Which function generates what
//!
//! | Trait in `simd.rs` | Slots | Generator |
//! |---|---|---|
//! | `Simd` | `f32x4`, ... registers | [`simd_slots`], rules in [`register_bounds`] |
//! | `SimdVectors` | the same names as `Vector`s | [`simd_vectors_slots`], rules in [`vector_bounds`] |
//! | `SimdVectorsWithRegisters` | constraints tying each vector to its register | [`with_registers_slots`] |
//! | `SizedSimd<F, I, U>` | `fx4`, `ix4`, `ux4`, ... | [`sized_simd_slots`] |
//! | `NativeSimd`, `NativeSimdVectors`, `NativeSimdVectorsWithRegisters` | `f32xN`, ... | [`native_slots`], [`native_vectors_slots`], [`native_with_registers_slots`] |
//! | `Simd3A`, `Simd3` and their vector and `WithRegisters` forms | `f32x3A`, `f32x3`, ... | [`lanes3_slots`], [`lanes3_vectors_slots`], [`lanes3_with_registers_slots`], [`lanes3_extend_slots`] |
//! | `FixedWidthSimd<Width>` | `f32xN` at a type-level lane count | [`fixed_width_slots`] |
//!
//! The lane-narrowing ops (widening multiply, dot-accumulate, SAD) are shared by every layer
//! through [`narrowing_ops_with`].
//!
//! # Macro inputs
//!
//! - a trait or blanket impl from the table above: its associated types are filled in.
//! - `impl Simd for X` or `impl Simd3 for X` (the `#[simd_grid_impl]` attribute form): every
//!   slot the backend does not write out is derived ([`fill_impl`]).
//! - `aliases;` and `aliases for <backend>;`: the `f32x4<S>` and backend-local aliases.
//! - `fixed_width;`: `FixedWidthSimd<U{k}>` for every multi-lane count.
//! - `reference`: the slot listing as a string literal.
//!
//! # Changing the grid
//!
//! - A new bound on a slot: one line in [`register_bounds`] and its mirror in
//!   [`vector_bounds`]. Every backend must then satisfy it.
//! - A new lane count: one entry in [`LANES`], its `U{k}` typenum imported in `simd.rs`, and
//!   whatever impls the backends are missing for the derived slots.
//! - A new element: one entry in [`ELEMS`].

use proc_macro2::TokenStream;
use quote::ToTokens;

/// Lane counts with a named slot. Only the pointer-sized elements have no `x1` slot.
///
/// A new lane count also needs its `U{k}` typenum imported in thermite's `simd.rs`.
pub const LANES: &[u32] = &[1, 2, 4, 8, 16, 32];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Float,
    Signed,
    Unsigned,
}

#[derive(Clone, Copy)]
struct Elem {
    name: &'static str,
    bits: u32,
    kind: Kind,
}

const fn elem(name: &'static str, bits: u32, kind: Kind) -> Elem {
    Elem { name, bits, kind }
}

const ELEMS: [Elem; 10] = [
    elem("f32", 32, Kind::Float),
    elem("i32", 32, Kind::Signed),
    elem("u32", 32, Kind::Unsigned),
    elem("f64", 64, Kind::Float),
    elem("i64", 64, Kind::Signed),
    elem("u64", 64, Kind::Unsigned),
    elem("i16", 16, Kind::Signed),
    elem("u16", 16, Kind::Unsigned),
    elem("i8", 8, Kind::Signed),
    elem("u8", 8, Kind::Unsigned),
];

/// The pointer-sized pair: float-free, cast-free index registers.
const PTRS: [(&str, &str, Kind); 2] = [("usize", "USize", Kind::Unsigned), ("isize", "ISize", Kind::Signed)];

impl Elem {
    /// Whether the element is 32 or 64 bits wide: the ones with a same-width float family, a
    /// per-backend one-lane register, and 3-lane slots.
    fn wide(self) -> bool {
        self.bits >= 32
    }

    /// Lane counts this element has slots for: all of them.
    fn lanes(self, lanes: &[u32]) -> impl Iterator<Item = u32> + '_ {
        lanes.iter().copied()
    }
}

/// One associated type (or associated-type constraint) and its bounds.
pub struct Slot {
    pub name: String,
    pub doc: String,
    pub bounds: Vec<String>,
}

/// How a slot is spelled at one layer of the grid.
#[derive(Clone, Copy)]
enum Layer {
    /// `Simd`: registers.
    Register,
    /// `SimdVectors`: `Vector` wrappers.
    Vector,
}

impl Layer {
    /// The bare 1-lane form: the scalar itself, or `Vector` of it.
    fn bare(self, name: &str) -> String {
        match self {
            Layer::Register => name.to_owned(),
            Layer::Vector => format!("Vector<{name}>"),
        }
    }

    fn named(self, name: &str, k: u32) -> String {
        match self {
            Layer::Register => format!("Self::{name}x{k}"),
            Layer::Vector => format!("<Self as SimdVectors>::{name}x{k}"),
        }
    }

    /// The slot for `name` at `k` lanes. The pointer-sized elements have no one-lane slot and
    /// use the bare scalar there.
    fn slot(self, name: &str, k: u32) -> String {
        match name {
            "usize" if k < 2 => self.bare("USize"),
            "isize" if k < 2 => self.bare("ISize"),
            _ => self.named(name, k.max(1)),
        }
    }

    /// Like [`slot`](Self::slot), but anything at or below one lane is the bare scalar. Used for
    /// the outputs of lane-narrowing ops (widening multiply, dot-accumulate, SAD).
    fn narrow(self, name: &str, k: u32) -> String {
        if k >= 2 {
            return self.named(name, k);
        }
        match name {
            "usize" => self.bare("USize"),
            "isize" => self.bare("ISize"),
            _ => self.bare(name),
        }
    }

    /// The six gather/scatter index slots at `k` lanes.
    fn index_args(self, k: u32) -> String {
        ["usize", "u32", "u64", "isize", "i32", "i64"].map(|n| self.slot(n, k)).join(", ")
    }
}

/// The lane-narrowing integer ops of one slot, as `(trait stem, type arguments)`. Shared by both
/// layers, which differ only in the `Register`/`Vector` suffix.
fn narrowing_ops(l: Layer, e: Elem, k: u32) -> Vec<(&'static str, String)> {
    narrowing_ops_with(e, k, &|name, k| l.slot(name, k), &|name, divisor| l.narrow(name, k / divisor))
}

/// [`narrowing_ops`] over any slot naming: `slot(name, k)` spells an element at this slot's own
/// lane count, `out(name, divisor)` the output element at `k / divisor` lanes.
fn narrowing_ops_with(
    e: Elem,
    k: u32,
    slot: &dyn Fn(&str, u32) -> String,
    out: &dyn Fn(&str, u32) -> String,
) -> Vec<(&'static str, String)> {
    let mut ops = Vec::new();
    if e.kind == Kind::Float || e.bits == 64 {
        return ops;
    }

    let sign = if e.kind == Kind::Signed { "i" } else { "u" };
    let me = slot(e.name, k);
    let partner = slot(&format!("{}{}", if e.kind == Kind::Signed { "u" } else { "i" }, e.bits), k);

    ops.push(("WideningMul", out(&format!("{sign}{}", e.bits * 2), 2)));

    // Dot-accumulate into lanes 2x and 4x wider. Mixed-sign products are signed.
    let mut dot = |bits: u32, divisor: u32| {
        ops.push(("DotAdd", format!("{me}, {}", out(&format!("{sign}{bits}"), divisor))));
        ops.push(("DotAdd", format!("{partner}, {}", out(&format!("i{bits}"), divisor))));
    };
    match e.bits {
        32 => dot(64, 2),
        16 => {
            dot(32, 2);
            if k >= 4 {
                dot(64, 4);
            }
        }
        _ => {
            if k >= 4 {
                dot(32, 4);
            }
        }
    }

    // Sum of absolute differences in groups of 2/4/8 lanes, into the same-width wider register.
    if e.kind == Kind::Unsigned {
        let mut groups = 2;
        let mut bits = e.bits * 2;
        while bits <= 64 {
            let stem = match bits {
                16 => "Sad16",
                32 => "Sad32",
                _ => "Sad64",
            };
            ops.push((stem, out(&format!("u{bits}"), groups)));
            groups *= 2;
            bits *= 2;
        }
    }

    ops
}

fn register_bounds(e: Elem, k: u32, lanes: &[u32]) -> Vec<String> {
    let l = Layer::Register;
    let (f, i, u) = (format!("f{}", e.bits), format!("i{}", e.bits), format!("u{}", e.bits));
    let (ik, uk) = (l.slot(&i, k), l.slot(&u, k));
    let mut b = Vec::new();

    let family = format!("Element = {}, Lanes = U{k}, Unsigned = {uk}, Signed = {ik}", e.name);
    let narrow_family = if e.wide() { String::new() } else { format!("<{family}>") };
    b.push(match e.kind {
        Kind::Float => format!("WellFormedFloatRegister<Bits = {uk}, SignedBits = {ik}>"),
        Kind::Signed => format!("WellFormedSignedIntegerRegister{narrow_family}"),
        Kind::Unsigned => format!("WellFormedUnsignedIntegerRegister{narrow_family}"),
    });
    if e.wide() {
        let fk = l.slot(&f, k);
        let (a, c) = match e.kind {
            Kind::Float => (&ik, &uk),
            Kind::Signed => (&fk, &uk),
            Kind::Unsigned => (&fk, &ik),
        };
        b.push(format!("FullyInteroperable<{a}, {c}, Lanes = U{k}, Element = {}, Unsigned = {uk}, Signed = {ik}>", e.name));
    }

    // Lane-preserving casts to every other element. The same-width family is covered by
    // `FullyInteroperable` (32/64-bit) or `BitCastRegister` (8/16-bit).
    for o in ELEMS {
        let same_family = o.bits == e.bits;
        let float_partner = same_family && o.kind == Kind::Float && e.kind != Kind::Float;
        if o.name != e.name && (!same_family || float_partner) {
            b.push(format!("CastRegister<{}>", l.slot(o.name, k)));
        }
    }
    if !e.wide() {
        b.push(format!("BitCastRegister<{}>", if e.kind == Kind::Signed { &uk } else { &ik }));
    }

    b.push(format!("IndexedBy<{}>", l.index_args(k)));

    if k == 1 {
        return b;
    }

    if k == 2 {
        // From two bare scalars and from two one-lane slots, which differ where the backend
        // has its own one-lane register.
        b.push(format!("FullConcatRegister<{}>", e.name));
        b.push(format!("FullConcatRegister<{}>", l.slot(e.name, 1)));
    } else {
        b.push(format!("FullConcatRegister<{}>", l.slot(e.name, k / 2)));
    }

    if e.bits * k >= 128 {
        b.push(format!("BlockRegister<Block = {}>", l.slot(e.name, 128 / e.bits)));
    }
    if e.kind == Kind::Float && k == 4 {
        b.push("LinAlg4Register".to_owned());
    }

    for (stem, args) in narrowing_ops(l, e, k) {
        b.push(format!("{stem}Register<{args}>"));
    }

    if e.kind == Kind::Unsigned {
        // Sub-f32 float transcoding to the same-lane f32 register.
        if e.bits == 8 {
            b.push(format!("PackedF8Register<{}>", l.slot("f32", k)));
        }
        if e.bits == 16 {
            b.push(format!("PackedF16Register<{}>", l.slot("f32", k)));
        }
        // Same-width reinterprets between the 128-bit unsigned registers, and the 256-bit ones
        // once the grid reaches `u8x32`.
        let total = e.bits * k;
        if total == 128 || (total == 256 && lanes.contains(&32)) {
            for o in ELEMS {
                if o.kind == Kind::Unsigned && o.bits < e.bits {
                    b.push(format!("BitCastRegister<{}>", l.slot(o.name, total / o.bits)));
                }
            }
        }
    }

    // Byte table lookup.
    if e.bits == 8 && k >= 16 {
        b.push(format!("IndexableRegister<{}>", l.slot("u8", k)));
    }

    b
}

fn vector_bounds(e: Elem, k: u32) -> Vec<String> {
    let l = Layer::Vector;
    let (i, u) = (format!("i{}", e.bits), format!("u{}", e.bits));
    let mut b = Vec::new();

    let mut family = format!("Lanes = U{k}, Element = {}", e.name);
    if !e.wide() {
        family = format!("{family}, Unsigned = {}, Signed = {}", l.slot(&u, k), l.slot(&i, k));
    }
    b.push(match e.kind {
        Kind::Float => format!("FloatVector<{family}>"),
        Kind::Signed => format!("SignedIntegerVector<{family}>"),
        Kind::Unsigned => format!("UnsignedIntegerVector<{family}>"),
    });

    b.push("SwizzleVector".to_owned());
    b.push(format!("VectorIndexedBy<{}>", l.index_args(k)));

    for o in ELEMS {
        if o.name != e.name {
            b.push(format!("CastVector<{}>", l.slot(o.name, k)));
        }
    }

    if k == 1 {
        return b;
    }

    b.push(format!("ConcatVector<{}>", l.narrow(e.name, k / 2)));

    if e.bits * k >= 128 {
        let block = l.slot(e.name, 128 / e.bits);
        b.push(match e.kind {
            Kind::Float => format!("FloatBlockVectorWithBits<Block = {block}>"),
            Kind::Signed => format!("SignedIntegerBlockVector<Block = {block}>"),
            Kind::Unsigned => format!("UnsignedIntegerBlockVector<Block = {block}>"),
        });
    }
    if e.kind == Kind::Float && k == 4 {
        b.push("LinAlg4Vector".to_owned());
    }

    for (stem, args) in narrowing_ops(l, e, k) {
        b.push(format!("{stem}Vector<{args}>"));
    }

    if e.kind == Kind::Unsigned {
        if e.bits == 8 {
            b.push(format!("PackedF8Vector<{}>", l.slot("f32", k)));
        }
        if e.bits == 16 {
            b.push(format!("PackedF16Vector<{}>", l.slot("f32", k)));
        }
    }

    b
}

fn slot_doc(what: &str, name: &str, k: u32, bits: Option<u32>) -> String {
    match bits {
        Some(bits) => format!("`{name}` {what} with {k} lane{} ({} bits).", if k == 1 { "" } else { "s" }, bits * k),
        None => format!("`{name}` {what} with {k} lanes."),
    }
}

/// Every `(element name, lanes, total bits)` in the grid, pointer-sized slots first.
fn grid(lanes: &[u32]) -> Vec<(&'static str, u32, Option<u32>)> {
    let mut out = Vec::new();
    for (name, ..) in PTRS {
        out.extend(lanes.iter().filter(|&&k| k >= 2).map(|&k| (name, k, None)));
    }
    for e in ELEMS {
        out.extend(e.lanes(lanes).map(|k| (e.name, k, Some(e.bits))));
    }
    out
}

/// The associated types of `Simd`.
pub fn simd_slots(lanes: &[u32]) -> Vec<Slot> {
    let l = Layer::Register;
    let mut out = Vec::new();

    for (name, scalar, kind) in PTRS {
        for &k in lanes.iter().filter(|&&k| k >= 2) {
            let (well_formed, block) = match kind {
                Kind::Signed => ("WellFormedSignedIntegerRegister", "SignedIntegerRegister"),
                _ => ("WellFormedUnsignedIntegerRegister", "UnsignedIntegerRegister"),
            };
            let mut bounds = vec![
                format!("{well_formed}<Element = crate::element::{scalar}, Lanes = U{k}>"),
                format!("IndexedBy<{}>", l.index_args(k)),
                format!("FullConcatRegister<{}>", l.slot(name, k / 2)),
            ];
            if k >= 4 {
                bounds.push(format!("BlockRegister<Block: {block}>"));
            }
            out.push(Slot { name: format!("{name}x{k}"), doc: slot_doc("register", name, k, None), bounds });
        }
    }

    for e in ELEMS {
        for k in e.lanes(lanes) {
            out.push(Slot {
                name: format!("{}x{k}", e.name),
                doc: slot_doc("register", e.name, k, Some(e.bits)),
                bounds: register_bounds(e, k, lanes),
            });
        }
    }

    out
}

/// The associated types of `SimdVectors`.
pub fn simd_vectors_slots(lanes: &[u32]) -> Vec<Slot> {
    let l = Layer::Vector;
    let mut out = Vec::new();

    for (name, scalar, kind) in PTRS {
        for &k in lanes.iter().filter(|&&k| k >= 2) {
            let vector = if kind == Kind::Signed { "SignedIntegerVector" } else { "UnsignedIntegerVector" };
            out.push(Slot {
                name: format!("{name}x{k}"),
                doc: slot_doc("vector", name, k, None),
                bounds: vec![
                    format!("{vector}<Lanes = U{k}, Element = crate::element::{scalar}>"),
                    format!("ConcatVector<{}>", l.slot(name, k / 2)),
                    "SwizzleVector".to_owned(),
                    format!("VectorIndexedBy<{}>", l.index_args(k)),
                ],
            });
        }
    }

    for e in ELEMS {
        for k in e.lanes(lanes) {
            out.push(Slot {
                name: format!("{}x{k}", e.name),
                doc: slot_doc("vector", e.name, k, Some(e.bits)),
                bounds: vector_bounds(e, k),
            });
        }
    }

    out
}

/// The associated-type constraints `SimdVectorsWithRegisters` puts on `SimdVectors`, tying each
/// vector slot to its register slot.
pub fn with_registers_slots(lanes: &[u32]) -> Vec<Slot> {
    let l = Layer::Vector;
    let mut out = Vec::new();
    let with_register = |kind: Kind| match kind {
        Kind::Float => "FloatVectorWithRegister",
        Kind::Signed => "SignedIntegerVectorWithRegister",
        Kind::Unsigned => "UnsignedIntegerVectorWithRegister",
    };

    for (name, _, kind) in PTRS {
        for &k in lanes.iter().filter(|&&k| k >= 2) {
            out.push(Slot {
                name: format!("{name}x{k}"),
                doc: String::new(),
                bounds: vec![format!("{}<Register = <Self as Simd>::{name}x{k}>", with_register(kind))],
            });
        }
    }

    for e in ELEMS {
        for k in e.lanes(lanes) {
            let name = format!("{}x{k}", e.name);
            let (f, i, u) = (format!("f{}", e.bits), format!("i{}", e.bits), format!("u{}", e.bits));
            let (fk, ik, uk) = (l.slot(&f, k), l.slot(&i, k), l.slot(&u, k));
            let mut bounds = Vec::new();

            let register = format!("Register = <Self as Simd>::{name}");
            bounds.push(match e.kind {
                Kind::Float => format!("FloatVectorWithRegister<{register}, SignedBits = {ik}, Bits = {uk}>"),
                kind => format!("{}<{register}>", with_register(kind)),
            });

            if e.wide() {
                bounds.push(match e.kind {
                    Kind::Float => format!("FIV<{ik}, {uk}>"),
                    Kind::Signed => format!("FIV<{fk}, {uk}>"),
                    Kind::Unsigned => format!("FIV<{fk}, {ik}>"),
                });
            }

            // The two register bounds `SimdVectors` cannot promise for every vector type, since
            // a composite vector has no single register behind it: byte table lookup, and the
            // same-width reinterprets between unsigned registers.
            if e.bits == 8 && k >= 16 {
                bounds.push(format!("IndexableVector<{}>", l.slot("u8", k)));
            }
            let total = e.bits * k;
            if e.kind == Kind::Unsigned && (total == 128 || (total == 256 && lanes.contains(&32))) {
                for o in ELEMS {
                    if o.kind == Kind::Unsigned && o.bits < e.bits {
                        bounds.push(format!("BitCastVector<{}>", l.slot(o.name, total / o.bits)));
                    }
                }
            }

            out.push(Slot { name, doc: String::new(), bounds });
        }
    }

    out
}

/// The fixed-width associated types of `SizedSimd<F, I, U>` (`fx4`, `ix4`, `ux4`, ...).
pub fn sized_simd_slots(lanes: &[u32]) -> Vec<Slot> {
    let l = Layer::Register;
    let mut out = Vec::new();

    for &k in lanes {
        let (fk, ik, uk) = (format!("Self::fx{k}"), format!("Self::ix{k}"), format!("Self::ux{k}"));
        let family = |elem: &str| format!("Lanes = U{k}, Element = {elem}, Unsigned = {uk}, Signed = {ik}");
        let index = format!("IndexedBy<{}>", l.index_args(k));

        let slots = [
            ("f", "F", format!("FullyInteroperable<{ik}, {uk}, {}>", family("F")), format!("FloatRegister<Bits = {uk}, SignedBits = {ik}>")),
            (
                "i",
                "I",
                format!("FullyInteroperable<{fk}, {uk}, {}>", family("I")),
                "SignedIntegerRegister<Element = <F as FloatElementWithBits>::SignedBits>".to_owned(),
            ),
            (
                "u",
                "U",
                format!("FullyInteroperable<{fk}, {ik}, {}>", family("U")),
                "UnsignedIntegerRegister<Element = <F as FloatElementWithBits>::Bits>".to_owned(),
            ),
        ];

        for (prefix, param, interop, register) in slots {
            let mut bounds = vec![interop, register, index.clone()];
            if k == 2 {
                bounds.push(format!("FullConcatRegister<{param}>"));
                bounds.push(format!("FullConcatRegister<Self::{prefix}x1>"));
            } else if k >= 4 {
                bounds.push(format!("FullConcatRegister<Self::{prefix}x{}>", k / 2));
            }
            if prefix == "f" && k == 4 {
                bounds.push("LinAlg4Register".to_owned());
            }
            let what = match prefix {
                "f" => "Float",
                "i" => "Signed integer",
                _ => "Unsigned integer",
            };
            out.push(Slot {
                name: format!("{prefix}x{k}"),
                doc: format!("{what} register with {k} lane{}.", if k == 1 { "" } else { "s" }),
                bounds,
            });
        }
    }

    out
}

// ---- Native-width (`xN`) slots ----------------------------------------------------------------

fn kind_stem(kind: Kind) -> &'static str {
    match kind {
        Kind::Float => "Float",
        Kind::Signed => "SignedInteger",
        Kind::Unsigned => "UnsignedInteger",
    }
}

/// The associated types of `NativeSimd`: one register per element at the backend's widest
/// width. The lane-narrowing ops land on the next wider element's `xN` slot.
pub fn native_slots() -> Vec<Slot> {
    let q = |name: &str| format!("Self::{name}xN");
    let mut out = Vec::new();

    for e in ELEMS {
        let (f, i, u) = (format!("f{}", e.bits), format!("i{}", e.bits), format!("u{}", e.bits));
        let (fk, ik, uk) = (q(&f), q(&i), q(&u));
        let lanes = format!("Self::Native{}Width", e.bits);
        let stem = kind_stem(e.kind);
        let mut b = Vec::new();

        if e.wide() {
            let (a, c) = match e.kind {
                Kind::Float => (&ik, &uk),
                Kind::Signed => (&fk, &uk),
                Kind::Unsigned => (&fk, &ik),
            };
            b.push(format!(
                "FullyInteroperable<{a}, {c}, Lanes = {lanes}, Element = {}, Unsigned = {uk}, Signed = {ik}>",
                e.name
            ));
            b.push(match e.kind {
                Kind::Float => format!("WellFormedFloatRegister<Bits = {uk}, SignedBits = {ik}>"),
                _ => format!("WellFormed{stem}Register"),
            });
        } else {
            b.push(format!("WellFormed{stem}Register<Element = {}, Lanes = {lanes}>", e.name));
        }

        b.push(format!("IndexableRegister<{uk}>"));
        b.push(format!("IndexableRegister<{ik}>"));
        b.push(format!("BlockRegister<Block: {stem}Register>"));
        for (op, args) in narrowing_ops_with(e, u32::MAX, &|name, _| q(name), &|name, _| q(name)) {
            b.push(format!("{op}Register<{args}>"));
        }

        out.push(Slot {
            name: format!("{}xN", e.name),
            doc: format!(
                "Native-width `{}` register: [`Native{}Width`](NativeIsa::Native{}Width) lanes.",
                e.name, e.bits, e.bits
            ),
            bounds: b,
        });
    }

    out
}

/// The associated types of `NativeSimdVectors`.
pub fn native_vectors_slots() -> Vec<Slot> {
    let q = |name: &str| format!("<Self as NativeSimdVectors>::{name}xN");
    let mut out = Vec::new();

    for e in ELEMS {
        let stem = kind_stem(e.kind);
        let mut b = vec![format!(
            "{stem}Vector<Lanes = <Self as NativeIsa>::Native{}Width, Element = {}>",
            e.bits, e.name
        )];
        b.push(if e.wide() { format!("IndexableVector<{}>", q(&format!("u{}", e.bits))) } else { "SwizzleVector".to_owned() });
        b.push(format!("{stem}BlockVector"));
        for (op, args) in narrowing_ops_with(e, u32::MAX, &|name, _| q(name), &|name, _| q(name)) {
            b.push(format!("{op}Vector<{args}>"));
        }

        out.push(Slot {
            name: format!("{}xN", e.name),
            doc: format!("Native-width `{}` vector: [`Native{}Width`](NativeIsa::Native{}Width) lanes.", e.name, e.bits, e.bits),
            bounds: b,
        });
    }

    out
}

/// One `*WithRegisters` constraint: the vector slot's register, and the same-width interop for
/// the 32/64-bit elements.
fn with_register_bounds(e: Elem, register: &str, q: &dyn Fn(&str) -> String, interop: bool) -> Vec<String> {
    let (fk, ik, uk) = (q(&format!("f{}", e.bits)), q(&format!("i{}", e.bits)), q(&format!("u{}", e.bits)));
    let stem = kind_stem(e.kind);
    let mut bounds = vec![match e.kind {
        Kind::Float => format!("FloatVectorWithRegister<Register = {register}, SignedBits = {ik}, Bits = {uk}>"),
        _ => format!("{stem}VectorWithRegister<Register = {register}>"),
    }];
    if interop {
        bounds.push(match e.kind {
            Kind::Float => format!("FIV<{ik}, {uk}>"),
            Kind::Signed => format!("FIV<{fk}, {uk}>"),
            Kind::Unsigned => format!("FIV<{fk}, {ik}>"),
        });
    }
    bounds
}

/// The constraints `NativeSimdVectorsWithRegisters` puts on `NativeSimdVectors`.
pub fn native_with_registers_slots() -> Vec<Slot> {
    let q = |name: &str| format!("<Self as NativeSimdVectors>::{name}xN");
    ELEMS
        .iter()
        .map(|&e| Slot {
            name: format!("{}xN", e.name),
            doc: String::new(),
            bounds: with_register_bounds(e, &format!("<Self as NativeSimd>::{}xN", e.name), &q, e.wide()),
        })
        .collect()
}

// ---- 3-lane slots: `Simd3A` (padded to 4 lanes) and `Simd3` (true 3-lane) -------------------

/// The elements with a 3-lane slot: the 32/64-bit ones.
fn wide_elems() -> impl Iterator<Item = Elem> {
    ELEMS.into_iter().filter(|e| e.wide())
}

/// The associated types of `Simd3A` (`suffix` = `3A`) or `Simd3` (`suffix` = `3`).
pub fn lanes3_slots(suffix: &str) -> Vec<Slot> {
    let q = |name: &str| format!("Self::{name}x{suffix}");
    let index = format!("IndexedBy<{}>", ["usize", "u32", "u64", "isize", "i32", "i64"].map(q).join(", "));
    let mut out = Vec::new();

    for (name, scalar, kind) in PTRS {
        out.push(Slot {
            name: format!("{name}x{suffix}"),
            doc: format!("3-lane `{name}` register."),
            bounds: vec![
                format!("WellFormed{}Register<Element = crate::element::{scalar}, Lanes = U3>", kind_stem(kind)),
                index.clone(),
            ],
        });
    }

    for e in wide_elems() {
        let (fk, ik, uk) = (q(&format!("f{}", e.bits)), q(&format!("i{}", e.bits)), q(&format!("u{}", e.bits)));
        let mut b = Vec::new();
        b.push(match e.kind {
            Kind::Float => format!("WellFormedFloatRegister<Bits = {uk}, SignedBits = {ik}>"),
            kind => format!("WellFormed{}Register", kind_stem(kind)),
        });
        if e.kind == Kind::Float {
            b.push("LinAlg3Register".to_owned());
        }
        let (a, c) = match e.kind {
            Kind::Float => (&ik, &uk),
            Kind::Signed => (&fk, &uk),
            Kind::Unsigned => (&fk, &ik),
        };
        b.push(format!("FullyInteroperable<{a}, {c}, Lanes = U3, Element = {}, Unsigned = {uk}, Signed = {ik}>", e.name));
        for o in wide_elems() {
            let float_partner = o.bits == e.bits && o.kind == Kind::Float && e.kind != Kind::Float;
            if o.name != e.name && (o.bits != e.bits || float_partner) {
                b.push(format!("CastRegister<{}>", q(o.name)));
            }
        }
        b.push(index.clone());

        out.push(Slot { name: format!("{}x{suffix}", e.name), doc: format!("3-lane `{}` register.", e.name), bounds: b });
    }

    out
}

/// The associated types of `Simd3AVectors` or `Simd3Vectors`.
pub fn lanes3_vectors_slots(suffix: &str) -> Vec<Slot> {
    let q = |name: &str| format!("<Self as Simd{suffix}Vectors>::{name}x{suffix}");
    let index = format!("VectorIndexedBy<{}>", ["usize", "u32", "u64", "isize", "i32", "i64"].map(q).join(", "));
    let mut out = Vec::new();

    for (name, scalar, kind) in PTRS {
        out.push(Slot {
            name: format!("{name}x{suffix}"),
            doc: format!("3-lane `{name}` vector."),
            bounds: vec![
                format!("{}Vector<Lanes = U3, Element = crate::element::{scalar}>", kind_stem(kind)),
                "SwizzleVector".to_owned(),
                index.clone(),
            ],
        });
    }

    for e in wide_elems() {
        let mut b = vec![format!("{}Vector<Lanes = U3, Element = {}>", kind_stem(e.kind), e.name)];
        if e.kind == Kind::Float {
            b.push("LinAlg3Vector".to_owned());
        }
        b.push("SwizzleVector".to_owned());
        b.push(index.clone());
        b.extend(wide_elems().filter(|o| o.name != e.name).map(|o| format!("CastVector<{}>", q(o.name))));

        out.push(Slot { name: format!("{}x{suffix}", e.name), doc: format!("3-lane `{}` vector.", e.name), bounds: b });
    }

    out
}

/// The constraints `Simd3AVectorsWithRegisters` / `Simd3VectorsWithRegisters` put on the
/// matching vectors trait.
pub fn lanes3_with_registers_slots(suffix: &str) -> Vec<Slot> {
    let q = |name: &str| format!("<Self as Simd{suffix}Vectors>::{name}x{suffix}");
    let register = |name: &str| format!("<Self as Simd{suffix}>::{name}x{suffix}");
    let mut out = Vec::new();

    for (name, _, kind) in PTRS {
        out.push(Slot {
            name: format!("{name}x{suffix}"),
            doc: String::new(),
            bounds: vec![format!("{}VectorWithRegister<Register = {}>", kind_stem(kind), register(name))],
        });
    }
    for e in wide_elems() {
        out.push(Slot {
            name: format!("{}x{suffix}", e.name),
            doc: String::new(),
            bounds: with_register_bounds(e, &register(e.name), &q, true),
        });
    }

    out
}

/// The supertrait constraints tying each 4-lane slot to the 3-lane slot it extends from.
pub fn lanes3_extend_slots(suffix: &str, vectors: bool) -> Vec<Slot> {
    let bound = if vectors { "ExtendVector" } else { "FullExtendRegister" };
    PTRS.iter()
        .map(|p| p.0)
        .chain(wide_elems().map(|e| e.name))
        .map(|name| Slot {
            name: format!("{name}x4"),
            doc: String::new(),
            bounds: vec![format!("{bound}<Self::{name}x{suffix}>")],
        })
        .collect()
}

// ---- `FixedWidthSimd<Width>`: the 32/64-bit slots at a type-level lane count ----------------

/// The associated types of `FixedWidthSimd<Width>`.
pub fn fixed_width_slots() -> Vec<Slot> {
    let q = |name: &str| format!("<Self as FixedWidthSimd<Width>>::{name}xN");
    let index = format!("IndexedBy<{}>", ["usize", "u32", "u64", "isize", "i32", "i64"].map(q).join(", "));
    let mut out = Vec::new();

    for (name, scalar, kind) in PTRS {
        out.push(Slot {
            name: format!("{name}xN"),
            doc: format!("`{name}` register with `Width` lanes."),
            bounds: vec![format!("WellFormed{}Register<Element = crate::element::{scalar}, Lanes = Width>", kind_stem(kind))],
        });
    }

    for e in wide_elems() {
        let (fk, ik, uk) = (q(&format!("f{}", e.bits)), q(&format!("i{}", e.bits)), q(&format!("u{}", e.bits)));
        let (a, c) = match e.kind {
            Kind::Float => (&ik, &uk),
            Kind::Signed => (&fk, &uk),
            Kind::Unsigned => (&fk, &ik),
        };
        let other = format!("{}{}", &e.name[..1], 96 - e.bits);
        out.push(Slot {
            name: format!("{}xN", e.name),
            doc: format!("`{}` register with `Width` lanes.", e.name),
            bounds: vec![
                match e.kind {
                    Kind::Float => format!("WellFormedFloatRegister<Bits = {uk}, SignedBits = {ik}>"),
                    kind => format!("WellFormed{}Register", kind_stem(kind)),
                },
                format!("FullyInteroperable<{a}, {c}, Lanes = Width, Element = {}, Unsigned = {uk}, Signed = {ik}>", e.name),
                index.clone(),
                format!("CastRegister<{}>", q(&other)),
            ],
        });
    }

    out
}

/// Whether `name` is a `Vector`-typed associated type on one of the `Simd*Vectors` traits, and so
/// a bare name `dispatch_dyn!` rewrites to `Vector<S::name>`.
pub fn is_vector_type_name(name: &str) -> bool {
    let Some((elem, suffix)) = name.rsplit_once('x') else { return false };
    let wide = matches!(elem, "f32" | "i32" | "u32" | "f64" | "i64" | "u64");
    let narrow = matches!(elem, "i16" | "u16" | "i8" | "u8");
    let ptr = matches!(elem, "usize" | "isize");

    match suffix {
        "N" => wide || narrow || elem == "usize",
        "3" | "3A" => wide || ptr,
        _ => match suffix.parse::<u32>() {
            Ok(k) if LANES.contains(&k) => wide || narrow || (ptr && k >= 2),
            _ => false,
        },
    }
}

fn parse<T: syn::parse::Parse>(what: &str, source: &str) -> syn::Result<T> {
    syn::parse_str(source).map_err(|e| {
        syn::Error::new(proc_macro2::Span::call_site(), format!("simd_grid!: generated {what} did not parse ({e}): {source}"))
    })
}

fn trait_items(slots: &[Slot]) -> syn::Result<Vec<syn::TraitItem>> {
    slots
        .iter()
        .map(|s| parse("associated type", &format!("#[doc = {:?}] type {}: {};", s.doc, s.name, s.bounds.join(" + "))))
        .collect()
}

/// Put the associated-type constraints `slots` on the supertrait `name`, adding the supertrait
/// when the header leaves it out.
fn constrain_supertrait(item: &mut syn::ItemTrait, name: &str, slots: &[Slot]) -> syn::Result<()> {
    let constraints = slots.iter().map(|s| format!("{}: {}", s.name, s.bounds.join(" + "))).collect::<Vec<_>>().join(", ");
    let bound: syn::TypeParamBound = parse("supertrait", &format!("{name}<{constraints}>"))?;

    for existing in item.supertraits.iter_mut() {
        if matches!(existing, syn::TypeParamBound::Trait(t) if t.path.is_ident(name)) {
            *existing = bound;
            return Ok(());
        }
    }
    item.supertraits.push(bound);
    Ok(())
}

/// The elements with a 3-lane slot, pointer-sized ones first.
fn lanes3_names() -> impl Iterator<Item = &'static str> {
    PTRS.iter().map(|p| p.0).chain(wide_elems().map(|e| e.name))
}

fn fill_trait(mut item: syn::ItemTrait) -> syn::Result<TokenStream> {
    let name = item.ident.to_string();
    match name.as_str() {
        "Simd" => item.items.extend(trait_items(&simd_slots(LANES))?),
        "SimdVectors" => item.items.extend(trait_items(&simd_vectors_slots(LANES))?),
        "SizedSimd" => item.items.extend(trait_items(&sized_simd_slots(LANES))?),
        "SimdVectorsWithRegisters" => constrain_supertrait(&mut item, "SimdVectors", &with_registers_slots(LANES))?,

        "NativeSimd" => item.items.extend(trait_items(&native_slots())?),
        "NativeSimdVectors" => item.items.extend(trait_items(&native_vectors_slots())?),
        "NativeSimdVectorsWithRegisters" => {
            constrain_supertrait(&mut item, "NativeSimdVectors", &native_with_registers_slots())?
        }

        "FixedWidthSimd" => item.items.extend(trait_items(&fixed_width_slots())?),

        // The 3-lane families: `Simd3A` hangs off `Simd`, `Simd3` off `Simd3A`, and the vector
        // traits mirror that chain.
        "Simd3A" | "Simd3" | "Simd3AVectors" | "Simd3Vectors" => {
            let vectors = name.ends_with("Vectors");
            let suffix = if name.starts_with("Simd3A") { "3A" } else { "3" };
            let parent = match (suffix, vectors) {
                ("3A", false) => "Simd",
                ("3A", true) => "SimdVectors",
                (_, false) => "Simd3A",
                (_, true) => "Simd3AVectors",
            };
            let slots = if vectors { lanes3_vectors_slots(suffix) } else { lanes3_slots(suffix) };
            item.items.extend(trait_items(&slots)?);
            constrain_supertrait(&mut item, parent, &lanes3_extend_slots(suffix, vectors))?;
        }
        "Simd3AVectorsWithRegisters" => {
            constrain_supertrait(&mut item, "Simd3AVectors", &lanes3_with_registers_slots("3A"))?
        }
        "Simd3VectorsWithRegisters" => constrain_supertrait(&mut item, "Simd3Vectors", &lanes3_with_registers_slots("3"))?,
        _ => return Err(syn::Error::new_spanned(&item.ident, "simd_grid!: no grid rules for this trait")),
    }
    Ok(item.into_token_stream())
}

fn fill_impl(mut item: syn::ItemImpl) -> syn::Result<TokenStream> {
    let Some((path, _)) = &item.trait_ else {
        return Err(syn::Error::new_spanned(&item, "simd_grid!: expected a trait impl"));
    };
    let Some(segment) = path.segments.last() else {
        return Err(syn::Error::new_spanned(path, "simd_grid!: empty trait path"));
    };

    let mut types = Vec::new();
    match segment.ident.to_string().as_str() {
        // A backend writes out the registers it implements; every other slot is derived.
        "Simd" => {
            let explicit: Vec<(String, String)> = item
                .items
                .iter()
                .filter_map(|i| match i {
                    syn::ImplItem::Type(t) => Some((t.ident.to_string(), t.ty.to_token_stream().to_string())),
                    _ => None,
                })
                .collect();
            let find = |slot: &str| explicit.iter().find(|(name, _)| name == slot).map(|(_, ty)| ty.as_str());
            // A written-out register that is not itself an array of narrower ones.
            let register = |slot: &str| find(slot).filter(|ty| !ty.starts_with("ArrayRegister"));
            // A backend with no multi-lane registers: every slot is lanes of the bare scalar.
            let scalar_lanes = !LANES.iter().any(|&l| l >= 2 && register(&format!("u32x{l}")).is_some());

            for (name, k, bits) in grid(LANES) {
                let slot = format!("{name}x{k}");
                if find(&slot).is_some() {
                    continue;
                }
                let ty = if k == 1 && bits.is_some_and(|bits| bits < 32) {
                    // One 8- or 16-bit lane is the bare scalar on every backend.
                    name.to_owned()
                } else if bits.is_none() {
                    if scalar_lanes {
                        format!("ArrayRegister<{}, {k}>", if name == "usize" { "USize" } else { "ISize" })
                    } else {
                        // Pointer-sized slots alias the 32- or 64-bit integer slot.
                        let sign = &name[..1];
                        format!("<() as FindPointerSize<(), Self::{sign}32x{k}, Self::{sign}64x{k}>>::Output")
                    }
                } else if let Some((l, base)) =
                    LANES.iter().rev().filter(|&&l| l < k).find_map(|&l| Some((l, register(&format!("{name}x{l}"))?)))
                {
                    // Wider than anything written out: an array of the widest register below it.
                    format!("ArrayRegister<{base}, {}>", k / l)
                } else if scalar_lanes {
                    format!("ArrayRegister<{name}, {k}>")
                } else {
                    return Err(syn::Error::new_spanned(
                        segment,
                        format!("simd_grid!: `{slot}` is missing and no narrower `{name}` slot is written out to build it from"),
                    ));
                };
                types.push(format!("type {slot} = {ty};"));
            }
        }
        "SimdVectors" => {
            for (name, k, _) in grid(LANES) {
                types.push(format!("type {name}x{k} = Vector<<Self as Simd>::{name}x{k}>;"));
            }
        }
        "NativeSimdVectors" => {
            for e in ELEMS {
                types.push(format!("type {0}xN = Vector<<Self as NativeSimd>::{0}xN>;", e.name));
            }
        }
        // The padded 3-lane registers are the 4-lane ones with the top lane masked off.
        "Simd3A" => {
            for name in lanes3_names() {
                types.push(format!("type {name}x3A = ReducedRegister<S::{name}x4, U1>;"));
            }
        }
        // A backend without true 3-lane registers reuses the padded ones.
        "Simd3" => {
            for name in lanes3_names() {
                let slot = format!("{name}x3");
                let written = item.items.iter().any(|i| matches!(i, syn::ImplItem::Type(t) if t.ident == slot));
                if !written {
                    types.push(format!("type {slot} = <Self as Simd3A>::{name}x3A;"));
                }
            }
        }
        "Simd3AVectors" | "Simd3Vectors" => {
            let suffix = if segment.ident == "Simd3AVectors" { "3A" } else { "3" };
            for name in lanes3_names() {
                types.push(format!("type {name}x{suffix} = Vector<<Self as Simd{suffix}>::{name}x{suffix}>;"));
            }
        }
        // `impl FixedWidthSimd<U1>` and `<U3>`; the power-of-two widths come from `fixed_width;`.
        "FixedWidthSimd" => {
            let width = segment.arguments.to_token_stream().to_string().replace(' ', "");
            for name in lanes3_names() {
                types.push(match (width.as_str(), name) {
                    ("<U1>", "usize") => "type usizexN = crate::element::USize;".to_owned(),
                    ("<U1>", "isize") => "type isizexN = crate::element::ISize;".to_owned(),
                    ("<U1>", _) => format!("type {name}xN = S::{name}x1;"),
                    ("<U3>", _) => format!("type {name}xN = S::{name}x3;"),
                    _ => {
                        return Err(syn::Error::new_spanned(segment, "simd_grid!: expected `FixedWidthSimd<U1>` or `<U3>`"));
                    }
                });
            }
        }
        "SizedSimd" => {
            // `impl SizedSimd<f32, i32, u32>`: the first argument names the element family.
            let args = segment.arguments.to_token_stream().to_string();
            let bits = if args.contains("f32") {
                32
            } else if args.contains("f64") {
                64
            } else {
                return Err(syn::Error::new_spanned(segment, "simd_grid!: expected `SizedSimd<f32, ..>` or `SizedSimd<f64, ..>`"));
            };
            for &k in LANES {
                for prefix in ["f", "i", "u"] {
                    types.push(format!("type {prefix}x{k} = S::{prefix}{bits}x{k};"));
                }
            }
        }
        _ => return Err(syn::Error::new_spanned(segment, "simd_grid!: no grid rules for this impl")),
    }

    for ty in types {
        item.items.push(parse("associated type", &ty)?);
    }
    Ok(item.into_token_stream())
}

/// `aliases;`: the generic `f32x4<S>` vector aliases.
fn aliases() -> syn::Result<TokenStream> {
    let mut out = String::new();
    for (name, k, bits) in grid(LANES) {
        let doc = slot_doc("vector", name, k, bits);
        out.push_str(&format!("#[doc = {doc:?}] pub type {name}x{k}<S> = Vector<<S as Simd>::{name}x{k}>;"));
    }
    parse("aliases", &out)
}

/// `aliases for <backend>;`: the same names with the backend baked in.
fn backend_aliases(backend: &syn::Type) -> syn::Result<TokenStream> {
    let backend = backend.to_token_stream().to_string();
    let mut out = String::new();
    for (name, k, _) in grid(LANES) {
        out.push_str(&format!("pub type {name}x{k} = crate::simd::{name}x{k}<{backend}>;"));
    }
    parse("backend aliases", &out)
}

/// `fixed_width;`: `FixedWidthSimd<U{k}>` for every multi-lane count.
fn fixed_width() -> syn::Result<TokenStream> {
    let mut out = String::new();
    for &k in LANES.iter().filter(|&&k| k >= 2) {
        out.push_str(&format!("impl<S: Simd> FixedWidthSimd<U{k}> for S {{"));
        for name in ["usize", "isize", "f32", "i32", "u32", "f64", "i64", "u64"] {
            out.push_str(&format!("type {name}xN = S::{name}x{k};"));
        }
        out.push('}');
    }
    parse("FixedWidthSimd impls", &out)
}

/// `reference`: every generated slot with its bounds, one per line, as Markdown.
fn reference() -> String {
    /// `<Self as Trait>::slot` reads as `Trait::slot` in the listing.
    fn short_paths(bounds: &str) -> String {
        let mut rest = bounds.replace("<Self as FixedWidthSimd<Width>>::", "Self::");
        let mut out = String::new();
        while let Some(start) = rest.find("<Self as ") {
            let Some(len) = rest[start..].find(">::") else { break };
            out.push_str(&rest[..start]);
            out.push_str(&rest[start + "<Self as ".len()..start + len]);
            out.push_str("::");
            rest = rest[start + len + ">::".len()..].to_owned();
        }
        out + &rest
    }

    /// One `## title` section. Each line is `` `owner::slot`: bounds ``, so a grep for the
    /// qualified name lands on exactly one line.
    fn section(out: &mut String, title: &str, note: &str, slots: &[Slot]) {
        let owner = title.trim_matches('`').split([' ', '<']).next().unwrap_or(title);
        let owner = if title.contains("supertrait") { format!("{owner} => ") } else { format!("{owner}::") };
        out.push_str(&format!("\n## {title}\n\n"));
        if !note.is_empty() {
            out.push_str(&format!("{note}\n\n"));
        }
        for slot in slots {
            out.push_str(&format!("- `{owner}{}`: {}\n", slot.name, short_paths(&slot.bounds.join(" + "))));
        }
    }

    let lanes = LANES.iter().map(u32::to_string).collect::<Vec<_>>().join(", ");
    let elems = ELEMS.iter().map(|e| e.name).collect::<Vec<_>>().join(", ");
    let mut out = format!(
        "# The `Simd` grid, slot by slot (generated)\n\n\
         Generated by `just simd-grid-doc` from `crates/thermite-macros/src/simd_grid.rs`. Do not edit.\n\n\
         One line per associated type: `Trait::slot`, then every bound the trait puts on it. Grep\n\
         for a slot (`Simd::u8x32`) or a bound (`Sad64Register`) instead of reading the file through.\n\n\
         Elements: {elems}, plus `usize`/`isize` from two lanes up. Lane counts: {lanes}.\n\
         Inside the bounds, `Self::x` is a slot of the section's own trait and `Trait::x` a slot of\n\
         another one. A bare scalar (`u64`) is the one-lane output of a lane-narrowing op.\n\
         A `Trait => slot` line is a constraint the trait puts on a slot of its supertrait.\n"
    );

    section(&mut out, "`Simd`", "Registers. Implemented by each backend.", &simd_slots(LANES));
    section(&mut out, "`SimdVectors`", "`Vector` wrappers of the `Simd` slots. Blanket-implemented.", &simd_vectors_slots(LANES));
    section(
        &mut out,
        "`SimdVectorsWithRegisters`",
        "Constraints on the `SimdVectors` slots, tying each vector to its `Simd` register.",
        &with_registers_slots(LANES),
    );
    section(
        &mut out,
        "`SizedSimd<F, I, U>`",
        "One element width at a time (`f32, i32, u32` or `f64, i64, u64`). Also has `NativeWidth` and `fxN`/`ixN`/`uxN`, written by hand in `simd.rs`.",
        &sized_simd_slots(LANES),
    );
    section(&mut out, "`NativeSimd`", "The backend's widest register per element.", &native_slots());
    section(&mut out, "`NativeSimdVectors`", "", &native_vectors_slots());
    section(&mut out, "`NativeSimdVectorsWithRegisters`", "Constraints on the `NativeSimdVectors` slots.", &native_with_registers_slots());

    for suffix in ["3A", "3"] {
        let parent = if suffix == "3A" { "Simd" } else { "Simd3A" };
        section(&mut out, &format!("`Simd{suffix}`"), "", &lanes3_slots(suffix));
        section(
            &mut out,
            &format!("`Simd{suffix}` supertrait"),
            &format!("Constraints `Simd{suffix}` puts on the 4-lane slots of `{parent}`."),
            &lanes3_extend_slots(suffix, false),
        );
        section(&mut out, &format!("`Simd{suffix}Vectors`"), "", &lanes3_vectors_slots(suffix));
        section(
            &mut out,
            &format!("`Simd{suffix}Vectors` supertrait"),
            &format!("Constraints on the 4-lane slots of `{parent}Vectors`."),
            &lanes3_extend_slots(suffix, true),
        );
        section(
            &mut out,
            &format!("`Simd{suffix}VectorsWithRegisters`"),
            &format!("Constraints on the `Simd{suffix}Vectors` slots."),
            &lanes3_with_registers_slots(suffix),
        );
    }

    section(&mut out, "`FixedWidthSimd<Width>`", "Implemented for `U1`, `U2`, `U3` (via `Simd3`), `U4`, `U8`, `U16`, `U32`.", &fixed_width_slots());
    out
}

enum Input {
    Trait(syn::ItemTrait),
    Impl(syn::ItemImpl),
    Aliases(Option<syn::Type>),
    FixedWidth,
    Reference,
}

impl syn::parse::Parse for Input {
    fn parse(input: syn::parse::ParseStream) -> syn::Result<Self> {
        if input.peek(syn::Ident) && !input.peek(syn::Token![impl]) {
            let fork = input.fork();
            let word: syn::Ident = fork.parse()?;
            if word == "reference" {
                input.parse::<syn::Ident>()?;
                return Ok(Input::Reference);
            }
            if word == "aliases" || word == "fixed_width" {
                input.parse::<syn::Ident>()?;
                let backend = if word == "aliases" && input.peek(syn::Token![for]) {
                    input.parse::<syn::Token![for]>()?;
                    Some(input.parse()?)
                } else {
                    None
                };
                input.parse::<Option<syn::Token![;]>>()?;
                return Ok(if word == "aliases" { Input::Aliases(backend) } else { Input::FixedWidth });
            }
        }

        match input.parse::<syn::Item>()? {
            syn::Item::Trait(item) => Ok(Input::Trait(item)),
            syn::Item::Impl(item) => Ok(Input::Impl(item)),
            other => Err(syn::Error::new_spanned(other, "simd_grid!: expected a trait, an impl, `aliases` or `fixed_width`")),
        }
    }
}

pub fn simd_grid_inner(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let result = syn::parse::<Input>(input).and_then(|input| match input {
        Input::Trait(item) => fill_trait(item),
        Input::Impl(item) => fill_impl(item),
        Input::Aliases(None) => aliases(),
        Input::Aliases(Some(backend)) => backend_aliases(&backend),
        Input::FixedWidth => fixed_width(),
        Input::Reference => Ok(proc_macro2::Literal::string(&reference()).into_token_stream()),
    });

    result.unwrap_or_else(|e| e.to_compile_error()).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_type_names() {
        for name in ["f32x1", "u8x1", "u8x16", "u8x32", "usizex4", "f64xN", "usizexN", "i32x3A", "usizex3", "isizex3", "isizex3A", "u16xN", "i8x2"] {
            assert!(is_vector_type_name(name), "{name}");
        }
        for name in ["usizex1", "isizexN", "u8x3", "u8x64", "f32x5", "f32", "x4", "Vector"] {
            assert!(!is_vector_type_name(name), "{name}");
        }
    }
}
