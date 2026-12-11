# Vector method reference

Methods on `Vector<R>`, grouped by providing trait. `V` = vector type,
`E = V::Element`, `M = V::Mask`. Defined in `crates/thermite/src/vector/mod.rs`
and `vector/ops.rs`.

> Every `[masked]` method gets `_c`/`_m`/`_z` siblings (last section). `_c`/`_z`:
> **mask is the first extra argument**; `_m` (merge): `src` first, then mask:
> `a.op_m(src, mask, rhs)`.

## 1. GenericVector

```rust
// Construction
V::new([e0, e1, ...])        V::splat(e)         V::single(e)   // single: lane 0 = e, rest 0
e.into_vector() -> T         // IntoVector (prelude): scalar broadcasts, vector passes through,
                             // both convert to composites (TaylorJet, Dual); T named or inferred
promote_value::<T>(s) -> T   // thermite::into_vector: T::from_primal(s.into_vector()), a constant of T
p.promote::<T>()             // Promote: a struct generic over storage S rebuilt with T storage, every
                             // field a constant of T; #[derive(thermite::Promote)] writes it
V::EMPTY                                              // all-zero (also ZERO/ONE/... on NumericVector)
const X: V = thermite::const_new!(f32: [1.0, 0.0, 0.0]);  // const vector value (usable in const fn / assoc consts)
v.into_array() -> GenericArray<E, V::Lanes>          V::from_slice(&[E])     v.copy_to_slice(&mut [E])
V::from_slice_or(&[E], fill)   v.copy_to_slice_partial(&mut [E])   // SAFE ragged tail: slice may be
                             // shorter than LANES (missing lanes = fill; writes only len lanes).
                             // One masked access, never past the end. Use for padded tails.
v.as_slice() -> &[E]         v.as_mut_slice() -> &mut [E]   // borrow lanes as a slice (VectorWithRegister
                                                            // trait; the prelude imports it)
V::LANES -> usize (const)    V::lanes() -> usize            // prefer lanes() in loop bounds/address math
                                                            // (forward-compatible with runtime-length backends)

// Lane access
v.extract::<I>() -> E        v.insert::<I>(e) -> V   v.broadcast::<I>() -> V     // compile-time index
v.extractv(i)    -> E        v.insertv(i, e) -> V    v.broadcastv(i) -> V        // runtime index
v.x() v.y() v.z() v.w()                                                          // GenericVector2/3/4
v.reverse()                  v.swap_bytes()

// Memory (unsafe; every non-masked form reads/writes a full LANES).
//   load / store                      ELEMENT alignment (any &[E] index, Box/Vec ok)
//   load_aligned / store_aligned      WHOLE-VECTOR alignment (16/32/64 B); faults
//                                     (0xc0000005) otherwise. Hot loops over
//                                     known-aligned memory: SSE folds only this form.
//   load_unaligned / store_unaligned  none (any byte address)
//   load_streaming / store_streaming  WHOLE-VECTOR alignment (movnt*)
V::load(ptr)  V::load_aligned(ptr)  V::load_unaligned(ptr)  V::load_streaming(ptr)
v.store(ptr)  v.store_aligned(ptr)  v.store_unaligned(ptr)  v.store_streaming(ptr)
V::load_z(mask, ptr)  V::load_m(src, mask, ptr)  v.store_masked(mask, ptr)
// Masked access (load_m / load_z / store_masked): ELEMENT alignment; only the
// mask-TRUE lanes must be in bounds (all in one allocation); masked-off lanes are
// never accessed and may lie past the end, so a ragged tail CAN be one masked
// access at the tail's start with the mask covering `len` lanes (LLVM LangRef
// since 2024, Miri-checked, notes/simd-survey/MASKED_LOADS.md). Never compute lane
// pointers with `ptr.add` past the end in your own code (UB even unread); use
// `wrapping_add`.
// Perf: AVX2 masked stores are slow on AMD Zen; lane staging may win.
V::align_slice(&[E])     -> (&[E], &[V], &[E])      // head, aligned middle, tail
V::align_slice_mut(&mut [E])                          // (prefer the SimdSlice trait, see slices doc)

// Gather / scatter / lookup  (I: VectorIndices, any integer vector of V's lane count)
//   unsigned idx = element index, full range (u32 reaches 2^32 - 1 on every backend);
//   signed idx   = element offset (in bounds iff 0 <= off < len; the raw *_ptr forms
//                  accept negative offsets from a mid-buffer pointer).
//   isizexN / ISize are the signed twins of usizexN / USize.
V::gather(slice, idx)   V::gather_or(slice, idx, or)   V::gather_or_zero(slice, idx)
V::gather_if(slice, mask, idx, or)
v.scatter(slice, idx)   v.scatter_if(slice, mask, idx)
V::lookup(table, unsigned_idx)    // small-table gather

// Widen / narrow
let wide:   W = narrow.extend()     let narrow: N = wide.narrow()        // zero-extend / drop upper
let wide:   W = narrow.extend_unspecified()   // upper lanes arbitrary; free on reduced registers
let splat:  W = x1.extend_unspecified::<W>().broadcast::<0>()   // smear a 1-lane value, no extract
let full:   F = lo.concat(hi)       let (lo, hi)  = full.split()

// Interleave / deinterleave (AoS <-> SoA)
let (lo, hi) = a.interleave(b)      let (a, b)    = lo.deinterleave(hi)
a.interleave_by::<GROUP>(b)  a.deinterleave_by::<GROUP>(b)   // group-granularity (GROUP must divide LANES)
V::interleave_radix([a, b, ...])   V::deinterleave_radix([...])   // radix-N, N inferred from array len;
    // concat(out)[q*N + r] == inputs[r].extract(q). N==2 -> native interleave, N==3 -> native radix-3.
V::deinterleave_radix_by::<N, GROUP>([...])  V::interleave_radix_by::<N, GROUP>([...])
    // two-axis unification (GROUP==1 -> _radix, N==2 -> _by). Square case N == LANES/GROUP is a
    // register-array transpose of GROUP-wide elements: ::<4,2> on 8-lane f32 = 4x4 interleaved-complex
    // transpose (8 ops on AVX2); ::<4,1> on f64x4 = 4x4 f64 transpose (FFT codelet / small-matrix primitive).
V::load_deinterleaved(...)  v.store_interleaved(...)   // AoS<->SoA memory form, arbitrary N (NEON LD3/ST3)

// Compaction, and its inverse (AVX-512 vpcompress/vpexpand; table fallback <=8 lanes)
v.compress(mask)            // stable left-pack of true lanes
v.compress_z(mask)          // left-pack true lanes, zero the rest
v.compress_m(src, mask)     // left-pack; lanes at/beyond popcount keep src's own lanes
                            // (position-addressed, not mask-addressed) - the accumulator
                            // step of a buffered stream compactor
v.expand(mask)              // scatter the packed low lanes back out to the true lanes;
                            // the EXACT inverse permutation of compress, so
                            // v.compress(m).expand(m) == v and v.expand(m).compress(m) == v
v.expand_z(mask)            // ...unselected lanes zeroed instead of reading the tail
v.expand_m(src, mask)       // ...unselected lanes take src

// Wavefront round trip: compact the active lanes, work on the packed front, scatter back.
let packed = v.compress_z(active);
let done   = kernel(packed);
let out    = done.expand_m(background, active);   // == active.select(kernel-per-lane, background)

// Two-vector element align (palignr family; any element type): the window of
// LANES lanes starting at lane OFFSET of [a, b]. OFFSET=0 -> a, OFFSET=LANES -> b.
a.align::<OFFSET>(b)   // sliding window across a load boundary; int backends use native byte aligns
V::HAS_NATIVE_ALIGN    // whether that's one instruction or a shuffle+blend fallback.
    // Same results either way, so it only picks a lowering - gate on it when building a
    // LADDER of aligns (the prefix-scan family), where the emulated form can lose to a
    // lane walk. Composites (Dual/Compensated/Complex) forward their inner vector's.

// Casting
v.cast::<W>()         // numeric cast, like `as`. FLOAT -> INT is `as` only for in-range
                      // finite lanes. NaN/out-of-range is backend-defined (x86: INT::MIN,
                      // not 0/clamp). `strict_ieee754` routes every FLOAT-SOURCE cast to
                      // saturating_cast. Integer casts keep wrapping, which is what `as` does.
v.fast_cast::<W>()    // faster, may skip edge cases (stays narrow even under strict_ieee754)
v.into_bits::<W>()    // zero-cost bit reinterpret
v.saturating_cast::<W>()  // exact `as`: NaN -> 0, out-of-range clamps to MIN/MAX. Same trait
                      // as `cast`, the two default to each other, so this resolves for every
                      // pair. Differs only for float -> int and same-sign integer narrowing.
                      // Elsewhere it falls through to `cast` (exact for widening, WRAPPING
                      // for sign-changing, where no saturating form exists).

// Shuffles (swizzle.rs; `Swizzle` trait + `swizzle!` macro)
a.swizzle(b, indices)              // runtime-index two-vector shuffle
                                   // (indices: Self::Unsigned, a live index vector; 0..LANES = a, LANES..2*LANES = b)
a.permutev(indices)                // runtime-index single-vector permute (indices: Self::Unsigned;
                                   // pshufb/vqtbl/i8x16.swizzle class)
a.swizzle_const::<I>(b)  a.permutev_const::<I>()  // compile-time indices via SwizzleIndices
thermite::swizzle!(v, [1, 0, 3, 2])  // const shuffle macro; stay in-register in hot loops

// Mask helpers
v.zz(mask)   // zero lanes where mask is FALSE   (keep where true)
v.nz(mask)   // zero lanes where mask is TRUE
V::prefix_mask(n)    V::suffix_mask(n)            // first / last n lanes true

// Scalar fallback (per-lane closures; see perf doc: avoid in hot target_feature code)
v.map(|x| ...)   v.fold(init, |acc, x| ...)   v.reduce(|a, b| ...)
```

## 2. BitwiseVector / BitshiftVector

```rust
a & b   a | b   a ^ b   !a              a.bitandnot(b)   // a & !b -- the SECOND operand is negated.
    // The register layer agrees: R::bitandnot(lhs, rhs) = lhs & !rhs.
V::ternlog::<IMM>(a, b, c)              V::bilog::<IMM>(a, b)   // see ternlog_imm! macro
a << n  a >> n   (n: u32 or V::Unsigned)
a.shli::<I>()  a.shri::<I>()  a.shl(n)  a.shr(n)  a.shlv(unsigned)  a.shrv(unsigned)
a.bshli::<I>()  a.bshri::<I>()                              // byte shifts
a.rol(n)  a.ror(n)  a.roli::<I>()  a.rori::<I>()  a.rolv(u)  a.rorv(u)   a.reverse_bits()
```

## 3. PartialOrdVector

```rust
let m: M = a.cmp_lt(b);   // also cmp_le, cmp_gt, cmp_ge, cmp_eq, cmp_ne  -> Mask

// Divergence -> a short run of uniform sub-packets: partition the lanes selected by
// `valid` into groups of equal value, in order of first occurrence, each lane once.
let mut groups = ids.group_by_value(valid);          // -> ValueGroups<V>
while let Some((value, lanes)) = groups.next_group() {   // also impls Iterator
    do_uniform_work(value, lanes);
}
groups.remaining()  groups.is_empty()   // stop part-way and keep the rest
// Cost scales with the number of DISTINCT values, not LANES (~broadcast + cmp + 2 mask
// ops per group); a uniform packet is one iteration. Pass Mask::TRUTHY for all lanes.
```

(`PartialEq`/`PartialOrd` for `Vector` itself are whole-vector: `==` is "all lanes
equal". For per-lane results use `cmp_*`.)

## 4. NumericVector

```rust
a + b   a - b   a * b   a / b   a % b     a.square()
a.min(b)   a.max(b)   a.clamp(lo, hi)
v.sum_elements()  v.prod_elements()  v.min_element()  v.max_element()
v.min_max_element() -> (E, E)    v.index_of(x) -> Option<usize>
// argmin/argmax: v.index_of(v.min_element()). A NaN query finds the first NaN
// lane, so the argmin of a NaN-reducing vector is still Some. Composites match
// like their own cmp_eq (Dual/Jet: the primal).

// Inclusive prefix scans: keep every partial in its own lane instead of collapsing
// to a scalar (bin offsets, compaction write indices, running extents).
v.prefix_sum()   v.prefix_min()   v.prefix_max()            // out[i] = op(v[0]..=v[i])
v.reverse_prefix_sum()  v.reverse_prefix_min()  v.reverse_prefix_max()  // out[i] = op(v[i]..)
// O(log2 LANES) align ladder where the backend has a native align, a sequential lane
// walk where it does not - chosen at compile time. No masked variants: neutralise the
// lanes you want out first, e.g. `v.zz(mask).prefix_sum()`.
// After prefix_sum the LAST lane is the whole-register total, so the carry into the
// next chunk is `scanned.reverse().broadcast::<0>()` - no horizontal reduction.
// min/max: exact including infinities; on NaN input, which operand wins is unspecified.
v.is_zero() -> M    v.is_all_zero() -> bool
V::pairwise_sum(lo, hi)    V::relaxed_pairwise_sum(lo, hi)
v.scale(e)                 // v * splat(e); lowers to OpVectorTimesScalar on SPIR-V
V::indexed()  // [0, 1, ..., LANES-1]      V::offset()  // splat(LANES)
// constants:
V::ZERO  V::ONE  V::TWO  V::MIN  V::MAX
```

## 5. SignedVector

```rust
v.abs()   v.signum()   v.copysign(sign)   -v
v.is_positive() -> M   v.is_negative() -> M   v.select_negative(if_neg, if_pos)
V::NEG_ONE   V::MIN_POSITIVE
```

## 6. Integer vectors

```rust
// IntegerVector
a.mulhi(b)  a.mullo(b)   a.saturating_add(b)  a.saturating_sub(b)
v.wrapping_sum()  v.wrapping_prod()   v.count_ones()  v.count_zeros()
v.leading_ones()  v.leading_zeros()   v.trailing_ones()  v.trailing_zeros()
v.count_conflicts()   // per lane, how many EARLIER lanes hold the same value
    // (AVX-512CD vpconflict + popcount; portable rotate ladder otherwise).
    // `.cmp_eq(V::ZERO)` is the first-occurrence mask, and the count IS the round
    // number for a conflicting read-modify-write: a lane of rank r is safe in round r.
    // That is what makes a vectorized histogram / bin increment correct where a plain
    // scatter silently drops duplicate writes.
// SignedIntegerVector
v.srai::<I>()  v.sra(n)  v.srav(unsigned)   a.avg_floor(b)  a.avg_ceil(b)
a.mulhrs(b)    // rounded Q(W-1) fixed-point multiply (i16: Q15, x86 PMULHRSW); rounds, not truncates
// UnsignedIntegerVector
v.is_power_of_two() -> M   a.avg(b)   v.parity()   v.ilog2p1()   v.next_power_of_two_m1()
a.abs_diff(b)              // |a - b| without overflow (saturating-sub form)
x.in_range(lo, hi) -> M    // mask of lo <= x <= hi, inclusive (branchless, one compare)

// Morton codes (Z-order curve): bit-interleave N coordinate vectors into one
// code and back. N = 2 or 3 typically (BVH/octree keys, grid binning).
// With `x86v3_full` (default) the 2D path uses CLMUL on u64 lanes.
let code = V::morton::<N>([x, y, ...]);   let [x, y, ...] = code.reverse_morton::<N>();

// Division by a precomputed divisor (constant-time, branchfree). See `divider` module.
use thermite::{BranchfreeDivider, Divider};
let d = BranchfreeDivider::u32(7);   let q = my_u32_vec / d;   // BranchfreeDivider::u32(1) unsupported
let d = denominators.to_divider();   let q = numerators / d;   // per-lane divisors
```

## 7. FloatVector

```rust
v.sqrt()  v.rcp()  v.rsqrt()                       // rcp/rsqrt approximate where HAS_APPROX_* (f32)
v.floor() v.ceil() v.round() v.trunc() v.fract()
v.abs()  v.signum()  v.copysign(s)  v.mul_sign(s)  v.signed_zero()
v.mix(a, b)            // a*(1-v) + b*v   (linear interp; v is the parameter)
v.one_minus_sq()       // accurate 1 - v*v (no cancellation; see perf doc)
v.next_up()  v.next_down()
v.is_nan() v.is_finite() v.is_infinite() v.is_normal() v.is_subnormal() v.is_zero_or_subnormal()
// constants (plus ~120 from FloatConsts: V::PI, V::E, V::LN_2, V::SQRT_2, ...):
V::HALF  V::NEG_ZERO  V::INFINITY  V::NEG_INFINITY  V::NAN  V::EPSILON

// Interleaved-complex arithmetic (x86 ADDSUBPS / VFMADDSUB semantics; masked
// variants exist; NEON/wasm use a sign-mask polyfill folded at compile time):
a.addsub(b)          // [a0-b0, a1+b1, a2-b2, ...]  even lanes subtract, odd add
a.fmaddsub(b, c)     // [a0*b0 - c0, a1*b1 + c1, ...]  fused multiply then addsub
a.fmsubadd(b, c)     // opposite parity: even lanes add, odd subtract
// complex mul over [re, im, ...] lanes: fmaddsub(a, wr_splat, a_swapped * wi_splat)

// FMA family. Sign conventions:
a.mul_adde(b, c)   // a*b + c   <- PREFER the `e` (estimating) forms by default
a.mul_sube(b, c)   // a*b - c
a.nmul_adde(b, c)  // c - a*b
a.nmul_sube(b, c)  // -a*b - c
a.mul_add(b, c)    // a*b + c, always single-rounded: real FMA, else a vectorized
                   // correctly-rounded emulation (bit-identical to FMA). See math.md.
```

See [performance.md](performance.md) for which FMA variant to use - this is the
single most common perf footgun.

## 8. FloatVectorWithBits

```rust
unsafe { v.native_ldexp(exp: V::SignedBits) }      unsafe { v.native_frexp() -> (V, V::SignedBits) }
unsafe { v.native_sin_cos::<P>() }  // and native_sin/cos/tan/exp/exp2/ln/log2/powf, gated by NATIVE_CAP
v.total_order() -> V::SignedBits    v.linear_order() -> V::SignedBits   // IEEE total order keys (NaN-safe sort)
```

Generic float code that needs bit access without requiring `FloatVectorWithBits`
can use `FloatVector::with_bits([...], kernel)`, which returns `Option` (None when
the concrete type lacks bit views, e.g. some composites).

## 9. Packed floats: fp16 / bf16 / fp8 (storage formats, not compute)

Sub-f32 formats live in **unsigned integer vectors** (u16 for the 16-bit
formats, u8 for fp8) and are transcoded to/from the same-lane-count `f32`
vector at boundaries - compute stays in f32. Formats
(`thermite::element::float::spec`, all implementing `FloatSpec`):

| Format | Layout (s/e/m, bias) | Specials |
|---|---|---|
| `Fp16` | 1/5/10, 15 | IEEE binary16: inf + NaN |
| `Fp16Fast` | same layout | `Unchecked`: inf/NaN elided for speed - unpack decodes all-ones-exponent as large normals, pack flushes non-finite/overflow to signed zero. Finite data only. |
| `Bf16` | 1/8/7, 127 | exactly the top 16 bits of an f32; inf + NaN |
| `Fp8E4M3` | 1/4/3, 7 | OCP: no inf, single NaN `S.1111.111`, max finite 448, out-of-range saturates |
| `Fp8E5M2` | 1/5/2, 15 | OCP, IEEE-style: inf + NaN |

```rust
use thermite::element::float::spec::Fp16;
use thermite::vector::PackedFloatVector;   // : GenericVector

// Blanket-implemented wherever the register implements PackedFloatRegister<S, FR>,
// e.g. u16x8<S>: PackedFloatVector<Fp16, f32x8<S>>.
fn widen<U, F>(halves: U) -> F where U: PackedFloatVector<Fp16, F> { halves.unpack() }

U::pack(f32_vec) -> U   // encode: round-to-nearest-ties-even; overflow per format
                        // (+-inf IEEE, saturate for no-inf schemes, flush for Unchecked)
u.unpack() -> F         // decode: EXACT (every sub-f32 value is representable in f32)
```

Backends override with hardware where it exists (F16C `vcvtph2ps` - assumed
with AVX2 under the default `x86v3_full` feature; AVX512-BF16 on that tier);
otherwise a generic branchless shift/mask/select fallback that is denormal-safe
(exact independent of the FPU's flush-to-zero mode).

## 10. Grouped integer reductions (`SadN`, `DotAddVector`)

Sums `|a - b|` over aligned groups of lanes into wider accumulator lanes. The
suffix is the **output element width**; the group size is
`output_bits / input_element_bits`, so the output is always a same-width view of
the input. Output lanes = `max(1, LANES / group)`; a register holding fewer lanes
than one group sums everything it has into a single lane.

**Every unsigned slot that can carry these does**, at every width, so generic code
never case-splits:

| input | group | `sad16` | `sad32` | `sad64` |
|---|---|---|---|---|
| `u8` | 2/4/8 | `u16`, half lanes | `u32`, quarter | `u64`, eighth |
| `u16` | 2/4 | -- | `u32`, half lanes | `u64`, quarter |
| `u32` | 2 | -- | -- | `u64`, half lanes |

Concretely: `u8x16 -> u16x8/u32x4/u64x2`, `u16x8 -> u32x4/u64x2`,
`u32x4 -> u64x2`, and likewise for `u8x8`/`u8x4`/`u8x2`, `u16x16`/`u16x4`/`u16x2`,
`u32x16`/`u32x8`/`u32x2`. Where a rung is narrower than one group the single
output lane sums the whole register (e.g. `u8x2.sad64()` sums both bytes).

The **`xN` native-width slots carry it too** (`u8xN`/`u16xN`/`u32xN`), and the lane
ratios line up on every backend: `u8xN.sad16()` is `u16xN`, `.sad32()` is `u32xN`,
`.sad64()` is `u64xN`. That is how AVX2's 256-bit byte register is reached - there
is no fixed-width `u8x32` slot, but `u8xN` *is* `u8x32` on v3, so `_mm256_sad_epu8`
(and the 256-bit `pmaddubsw`/`pmaddwd`) are on that path.

Below 128 bits there is no SIMD win, so the sub-native ladder is lane-wise on
every backend; `ArrayRegister` composites (`u16x16 = [u16x8; 2]`, ...) delegate to
the inner register, since a group never spans two of them.

> **Inference wart:** on the scalar backend the 1-lane elements also implement SAD
> (they are its `xN` slots), which makes the composite blanket a second applicable
> impl for `ArrayRegister`-backed vectors. Generic code is unambiguous because the
> `Simd`/`SimdVectors` bounds pin the output, but a *concrete* `a.sad16(b)` on such
> a vector may need an explicit output type.

> `Sad16` exists only for `u8` inputs - on `u16` its group would be one lane,
> i.e. just `abs_diff`.

```rust
use thermite::vector::{Sad16Vector, Sad32Vector, Sad64Vector};

a.sad16(b) -> u16x8    // groups of 2 bytes, each result <= 510
a.sad32(b) -> u32x4    // groups of 4 bytes, each result <= 1020
a.sad64(b) -> u64x2    // groups of 8 bytes, each result <= 2040 (x86 PSADBW semantics)

a.sad32_accum(acc, b)  // acc + a.sad32(b) - ~4.2e6 accumulations of headroom
a.sad64_accum(acc, b)  // acc + a.sad64(b) - effectively unbounded (~9e15)
```

`sad64`'s u64 lanes are deliberate accumulation headroom, so the intended shape of
a byte-buffer reduction is to accumulate through the loop and reduce horizontally
exactly once at the end:

```rust
let mut acc = u64x2::ZERO;
for (a, b) in blocks { acc = a.sad64_accum(acc, b); }
let total = acc.sum_elements();
```

**No `sad16_accum` exists** - a u16 lane saturates after only ~128 accumulations,
so widen deliberately (`sad32`/`sad64`) rather than accumulating the narrow form.

Instruction count past the absolute difference, per backend:

u8 input:

| | `sad16` | `sad32` | `sad64` |
|---|---|---|---|
| x86 v1 (SSE2) | SWAR | SWAR | **`psadbw`** (1) |
| x86 v2/v3 | **`pmaddubsw`** (1) | +**`pmaddwd`** (2) | **`psadbw`** (1) |
| NEON | **`vpaddlq_u8`** (1) | +**`vpaddlq_u16`** (2) | +**`vpaddlq_u32`** (3) |
| wasm | **`extadd_pairwise`** (1) | x2 (2) | x2 + fold (5) |
| scalar | SWAR | SWAR | SWAR |

u16 / u32 input:

| | u16 `sad32` | u16 `sad64` | u32 `sad64` |
|---|---|---|---|
| x86 (all) | SWAR | SWAR | SWAR |
| NEON | **`vpaddlq_u16`** (1) | +**`vpaddlq_u32`** (2) | **`vpaddlq_u32`** (1) |
| wasm | **`extadd_pairwise`** (1) | + fold | SWAR |
| scalar | lane-wise | lane-wise | lane-wise |

**x86 has no native form for the wider inputs.** `pmaddwd` against ones looks like
the `pmaddubsw` trick one size up, but it reads its inputs as **signed i16**, and a
u16 absolute difference reaches 65535 - anything over 32767 is treated as negative
and the result is wrong. (The u8 case is safe only because byte-pair sums cap at
510.) Same reasoning rules it out for u32.

`psadbw` is SSE2, so the u8 u64-grouping is one instruction on every x86 tier, and
NEON gets every grouping at every input width natively via `vabdq` + `vpaddlq`. The
portable fallback at full width is a SWAR cascade over a same-width reinterpret
(`sad_cascade_*` in `register/mod.rs`), not a scalar loop; the sub-native ladder
uses `sad_scalar_*`.

One correctness note in the cascades: the u32->u64 fold **must** mask before adding
(two u32 differences sum to 33 bits), unlike the narrower folds where the cheap
add-then-mask form is provably safe.

### Widening dot-accumulate (`DotAddVector<Rhs, Acc>`)

`a.widening_dot_add(b, acc)` = `acc[i] + sum_{j<G} a[G*i+j] * b[G*i+j]`; `Acc` has
the same total width, so `G` is the element-width ratio (u8/i8 -> 32: 4, 16 -> 32: 2,
16 -> 64: 4, 32 -> 64: 2). Every signedness mix; the accumulator is signed if either
operand is. `Rhs`/`Acc` are trait parameters (one lhs pairs with several), inferred
from the arguments.

```rust
let acc: i32xN = q_u8.widening_dot_add(row_i8, acc);          // exact, wrapping
let acc = q_u8.widening_dot_add_sat(row_i8, acc);             // saturate(acc + exact sum)
let acc = q_u8.widening_dot_add_relaxed(row_i8, acc);         // 8-bit lanes must be in [-127, 127]
```

`_relaxed` is the 3-uop AVX2 `vpmaddubsw` + `vpmaddwd` + `vpaddd` path (and wasm
`relaxed_dot_i8x16_i7x16_add`); outside its precondition lanes are unspecified (x86:
each adjacent pair saturates to i16). The exact AVX2 byte form widens to i16 halves,
~2.5x the uops. AVX512-VNNI tier 2+ makes `u8 x i8` and `i16 x i16` single
instructions in every variant; AVX-VNNI/-INT8/-INT16 and NEON `dotprod`/`i8mm` are
compile-time (`-C target-feature`) only. Lowering table: `DotAddRegister` docs.

## 11. LinAlg3Vector / LinAlg4Vector (3D/4D, lanes ARE the components)

```rust
a.dot3(b) -> E     a.cross3::<FAST>(b) -> V   a.refract(n, eta)   v.zero4()  v.one4()   // FAST = false is the accurate arm
v.min_element3()  v.max_element3()  v.sum_elements3()  v.prod_elements3()
V::mat3_transpose(&[V;3])   v.mat3_vec3_product::<COL_MAJOR>(&m)   V::mat3_product::<COL_MAJOR>(&l,&r)
V::mat3_det::<FAST>(&m)   V::mat3_inverse_inplace::<FAST>(&mut m) -> E   // returns determinant
V::mat3_inverse::<FAST>(..)   V::mat3_normal::<DIVIDE, FAST>(..)
// 4D:
a.dot4(b)   a.quat4_product::<FAST>(b)   a.quat4_vec3_product::<FAST>(v)   a.quat_to_mat3::<COL>()  a.quat_to_mat4::<COL>()
V::mat4_transpose/_product, V::mat4_det/_inverse/_inverse_inplace::<FAST>, mat4_vec4_product, mat4_vec3_product
```

Every `FAST` knob has one polarity: `false` is the accurate (compensated) arm and
the one to reach for by default; `true` is the cheaper form.

Note (known issue): `mat4_inverse` only catches exactly-singular
(zero-determinant) matrices, not ill-conditioned ones.

## 12. BlockVector (16-byte blocks)

A vector as `BLOCKS` consecutive 16-byte blocks of type `V::Block` (`f32x4`
for any f32 vector of 4+ lanes, on every backend, including the
`ArrayRegister`-emulated widths). x86 in-lane shuffles act per block; moving
whole blocks is the cross-lane cost.

```rust
V::Block  V::Blocks (typenum)  V::BLOCKS  V::BLOCK_LANES
v.extract_block::<K>() -> V::Block     v.insert_block::<K>(b) -> V
V::broadcast_block(b)                  v.to_blocks() / V::from_blocks(arr)   // GenericArray, lowest first
V::extract_block_mask::<K>(m)  V::insert_block_mask::<K>(m, bm)  V::broadcast_block_mask(bm)
// same one-block program in every block (never crosses blocks):
swizzle_in_blocks!(v, [1, 0, 3, 2])          swizzle_in_blocks!(a, b, [0, 4, 3, 7])  // table = BLOCK_LANES long
v.permute_in_blocks_const::<I>()   a.shuffle_in_blocks_const::<I>(b)            // I: SwizzleIndices<Block::Lanes>
a.interleave_lower_in_blocks(b)    a.interleave_upper_in_blocks(b)               // unpcklps/unpckhps per block
a.select_blocks::<PICK>(b)         // bit k of PICK: block k from b
```

On v3 these lower to one in-lane instruction each (`vunpcklps`,
`vpunpckhbw`, `vpermilps`, `vshufps`, `vblendps`, `vbroadcastf128`);
`interleave` / `interleave_by` stay whole-vector and pay the cross-block
fixup. `ArrayRegister` widths apply the op per chunk.

- `K < BLOCKS` is a `debug_assert`, not a compile error, so
  `if const { V::BLOCKS == 4 } { v.extract_block::<3>() }` ladders compile for
  every `V` (rustc const-evaluates items in dead `if const` arms too).
- Typed subtraits state the block's kind: `FloatBlockVector` (`V::Block:
  FloatVector`), `BitwiseBlockVector`, `BitshiftBlockVector`,
  `NumericBlockVector`, `SignedBlockVector`, `IntegerBlockVector`,
  `SignedIntegerBlockVector`, `UnsignedIntegerBlockVector`, and
  `FloatBlockVectorWithBits`, which also makes `V::Bits`' blocks the block's
  `Bits`. All blanket-implemented.
- Scalar backend `xN` (1 lane) is one partial block, `Block = Self`. The
  8/12-byte `x2`/`x3` slots do not implement it.
- `S: Simd` proves it with no where-clause: `Vector<<S as Simd>::f32x8>` is
  `FloatBlockVectorWithBits` with `Block = f32x4<S>` (every 16-byte-or-wider
  slot names its 16-byte sibling); `S::f32xN` (and the other `xN`) is
  `FloatBlockVector` etc. with no exact block type (bare `f32` on scalar).
- Mask block ops live on the vector, not the mask: one mask type serves
  several element widths (AVX-512 `KMask8`).

## Masked variants: `_c` / `_m` / `_z`

Generated for every `[masked]`/`[conditional]` method. **In `_c`/`_z` the mask is
the first extra argument; `_m` takes `src` first, then the mask.** For a binary
op `op(self, rhs)`:

```rust
a.op_c(mask, rhs)        // mask ? op(a, rhs) : a          (conditional: keep self where false)
a.op_m(src, mask, rhs)   // mask ? op(a, rhs) : src        (merge: src is FIRST, then mask)
a.op_z(mask, rhs)        // mask ? op(a, rhs) : 0          (zero where false)
```

For a unary op `op(self)` (e.g. `sqrt`, `abs`, `neg`):

```rust
v.op_c(mask)             v.op_m(src, mask)             v.op_z(mask)
```

Concrete examples:

```rust
a.add_c(mask, b)         // mask ? a+b : a
a.mul_m(src, mask, b)    // mask ? a*b : src
a.sub_z(mask, b)         // mask ? a-b : 0
v.sqrt_c(mask)           v.abs_c(mask)        v.neg_z(mask)
v.sqrt_m(fallback, mask) // mask ? sqrt(v) : fallback
```

Assignment forms exist too (`add_assign_c`, etc.). On AVX-512 these map to single
masked instructions; on pre-AVX512 some `_c` forms have optimized branchless
encodings, others lower to `select`.
