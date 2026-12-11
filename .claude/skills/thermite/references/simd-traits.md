# The `Simd` trait family: what slots and bounds exist

The traits in `crates/thermite/src/simd.rs` name every register and vector type a
backend has. Their associated types ("slots") and bounds are **generated** by
`thermite_macros::simd_grid!`, so `simd.rs` shows only empty trait headers.
This file is the map. For the exact bounds of one slot, grep
[simd-grid.md](simd-grid.md); never read that file through (130 KB).

```
grep -n '`Simd::u8x32`' .claude/skills/thermite/references/simd-grid.md          # one slot
grep -n 'Sad64Register' .claude/skills/thermite/references/simd-grid.md | cut -c1-60   # who has a bound
```

## Which trait names what

| Trait | Slots | Layer | Implemented by |
|---|---|---|---|
| `NativeSimd` | `{elem}xN` for all ten elements | registers | each backend, by hand |
| `Simd` | `{elem}x{1,2,4,8,16,32}` for all ten elements; `usizex{2..32}`, `isizex{2..32}` | registers | each backend (`#[simd_grid_impl]`) |
| `Simd3A` | `{f32,i32,u32,f64,i64,u64,usize,isize}x3A` | registers | blanket: 4-lane slot with one lane masked |
| `Simd3` | same elements, `x3` | registers | each backend (derived from `Simd3A` unless written) |
| `SizedSimd<F, I, U>` | `fx{1..32}`, `ix{1..32}`, `ux{1..32}`, `fxN`/`ixN`/`uxN`, `NativeWidth` | registers | blanket for `(f32,i32,u32)` and `(f64,i64,u64)` |
| `FloatSimd<F>` | none; `SizedSimd` with the integer types inferred | | blanket |
| `FixedWidthSimd<Width>` | `{f32,i32,u32,f64,i64,u64,usize,isize}xN` at `Width` lanes | registers | blanket for `U1`, `U2`, `U3`, `U4`, `U8`, `U16`, `U32` |
| `NativeSimdVectors`, `SimdVectors`, `Simd3AVectors`, `Simd3Vectors` | the same names as the register trait, as `Vector<..>` | vectors | blanket |
| `*VectorsWithRegisters` | no new slots; ties each vector slot to its register | vectors | blanket |

The ten elements: `f32`, `i32`, `u32`, `f64`, `i64`, `u64`, `i16`, `u16`, `i8`, `u8`.

Aliases: `f32x4<S>` = `Vector<<S as Simd>::f32x4>` for every `Simd` slot, plus the
`xN`, `x3`, `x3A` ones. Inside `dispatch_dyn!` a bare `f32x4` is rewritten to
`Vector<S::f32x4>` for every slot name.

## What a `Simd` slot is bounded by

`K` is the slot's lane count. "Wide" means a 32- or 64-bit element.

| Bound on the slot | Which slots |
|---|---|
| `WellFormed{Float,SignedInteger,UnsignedInteger}Register` | all |
| `FullyInteroperable<..>` with its same-width float/int partners | wide |
| `CastRegister<other>` for every element of a different width, at `K` | all |
| `CastRegister<float partner>` | wide integers |
| `BitCastRegister<opposite sign>` | 8/16-bit |
| `IndexedBy<usize, u32, u64, isize, i32, i64>` at `K` (gather indices) | all |
| `FullConcatRegister<slot at K/2>` | `K >= 2`; at `K = 2` the bare scalar and the `x1` slot |
| `BlockRegister<Block = the element's 128-bit slot>` | total width >= 128 bits |
| `LinAlg4Register` | `f32x4`, `f64x4` |
| `WideningMulRegister<2x-wide element at K/2>` | 8/16/32-bit integers, `K >= 2` |
| `DotAddRegister<rhs, acc>` | 32-bit: pairs into 64-bit. 16-bit: pairs into 32-bit, and quads into 64-bit from `K >= 4`. 8-bit: quads into 32-bit from `K >= 4`. Mixed-sign products accumulate signed |
| `Sad16/32/64Register` (sum of absolute differences) | unsigned 8/16/32-bit, `K >= 2`: groups of 2/4/8 lanes into the next wider elements |
| `PackedF8Register<f32xK>` | `u8`, `K >= 2` |
| `PackedF16Register<f32xK>` | `u16`, `K >= 2` |
| `BitCastRegister<narrower unsigned of the same total width>` | unsigned slots of 128 and 256 bits |
| `IndexableRegister<u8xK>` (byte table lookup) | `i8`/`u8` at `K >= 16` |

One-lane slots (`K = 1`) carry only the first six rows. The outputs of the
lane-narrowing ops are bare scalars when they come out at one lane
(`WideningMulRegister<u64>` on `u32x2`).

`usize`/`isize` slots: `WellFormed..Register<Element = USize, Lanes = UK>`,
`IndexedBy<..>`, `FullConcatRegister<slot at K/2>`, and from `K >= 4`
`BlockRegister<Block: ..IntegerRegister>`. No casts.

`SimdVectors` mirrors this with the `*Vector` traits (`CastVector`,
`ConcatVector`, `VectorIndexedBy`, `WideningMulVector`, `DotAddVector`,
`Sad*Vector`, `PackedF8Vector`/`PackedF16Vector`, the `*BlockVector` traits,
`LinAlg4Vector`, `SwizzleVector`). Two rows are not on `SimdVectors`, because a
composite vector (`Dual`, `Compensated`) has no single register behind it: byte
lookup and the same-width unsigned bitcasts. They are on
`SimdVectorsWithRegisters` instead, as `IndexableVector<u8xK>` and
`BitCastVector<..>` on the same slots, so bound on that trait to use them
generically.

`NativeSimd` slots carry the interop/well-formed bound, `IndexableRegister` by
their own unsigned and signed registers, `BlockRegister`, and the lane-narrowing
ops landing on the next wider element's `xN` slot. No cross-element casts.

## What each backend's slots are

| Backend | Native registers | Everything wider |
|---|---|---|
| Scalar, SPIR-V | none; `x1` is the bare scalar | `ArrayRegister<scalar, K>` |
| SSE2, SSE4.2, NEON, wasm | 128-bit: `f32x4`, `i32x4`, `u32x4`, `f64x2`, `i64x2`, `u64x2`, `i16x8`, `u16x8`, `i8x16`, `u8x16` | `ArrayRegister<128-bit register, n>` |
| AVX2 | also 256-bit: `f32x8`, `i32x8`, `u32x8`, `f64x4`, `i64x4`, `u64x4`, `i16x16`, `u16x16`, `i8x32`, `u8x32` | `ArrayRegister<256-bit register, n>` |
| AVX-512 (with an `avx512-tier*` feature) | also 512-bit: `f32x16`, `i32x16`, `u32x16`, `f64x8`, `i64x8`, `u64x8`, `i16x32`, `u16x32` | `ArrayRegister<512-bit register, n>` |

Slots narrower than 128 bits on the SIMD backends are `ReducedRegister`s over the
128-bit register (dead upper lanes kept zero). The 32/64-bit `x1` slots are
per-tier registers on x86 (`F32x1V3`) and bare scalars on NEON, wasm and Scalar.
The 8/16-bit `x1` slots are bare scalars everywhere.

Arrays are flat: `f64x32` on SSE2 is `ArrayRegister<F64x2V1, 16>`, never nested.
At one lane count, different elements therefore have different chunk counts. The
element-wise array impls relate only equal chunk counts; the 2x, 4 <-> 16 and
2 <-> 16 gaps come from the `impl_casts!` ladder in `register/array.rs`, and
2 <-> 8 is stamped per backend with `impl_cast_array_2_8!`.

## Changing the grid

All in `crates/thermite-macros/src/simd_grid.rs`; its module docs list which
function generates which trait.

- **A new bound on a slot:** one line in `register_bounds`, its mirror in
  `vector_bounds`. Then `cargo check` every backend (x86, `avx512-tier1`,
  aarch64, wasm) and add the impls the errors name.
- **A new lane count:** one entry in `LANES`, import its `U{k}` typenum in
  `simd.rs`. Backends derive the new slots; the errors name the missing impls
  (mostly casts and gathers between differently chunked arrays).
- **A backend with a new native register:** write that slot in its
  `impl Simd for X`; everything not written is derived.
- After any of these: `just simd-grid-doc` to regenerate
  [simd-grid.md](simd-grid.md), and extend the `each_lane!` rows in
  `tests/cast_matrix.rs` and `tests/diff_cast_matrix.rs`.

Core-change rule still applies: a new bound, slot or trait here needs the
owner's approval first.
