# The math library

Transcendental/real-math functions, a compile-time **policy** system for
precision/perf trade-offs, scalar shortcuts, ~120 float constants. Defined in
`crates/thermite/src/math/`.

## Math trait families

Each family is a pair: policy-parameterized `*WithPolicy` (methods suffixed `_p`,
generic over `<P: Policy>`) and default-policy `*Math` (same methods, no suffix,
`DefaultPolicy`). All require at least `FloatVector`. Declared by
`thermite_macros::math_traits!` in `math/mod.rs`.

| Trait | Requires | Provides (selection) |
|---|---|---|
| `FloatMath` | `FloatVectorWithBits` | `ldexp`, `frexp`, `flush_denormals` |
| `CoreMath` | `FloatVector` | `poly`/`poly_rev` over any `PolyCoeffs` source (`&[E; N]`, `&[E]`, `PerLane(..)`, `Primal(..)`), `poly_rational_n::<N, D>`, `approx_reciprocal`, `approx_div`, `approx_div_sqrt`, `inverse_sqrt`, `powi`, `powiv`, `harmonic_mean`/`harmonic_mean_n`, `inv_sum_inv`/`inv_sum_inv_n` (plain name = runtime slice, `_n` = const-N array) |
| `TranscendentalMath` | `CoreMath` | `sin`,`cos`,`tan`,`sin_cos`,`sin_pi`,`cos_pi`,`tan_pi`,`sinc`,`sinhc`,`cosh_m1`,`atanhc`,`asin`,`acos`,`atan`,`sinh`,`cosh`,`tanh`,`asinh`,`acosh`,`atanh`,`exp`,`exp2`,`exp10`,`exp_m1`,`ln`,`ln_1p`,`log1pmx`,`xlogy`,`xlog1py`,`log2`,`log10`,`log_n`,`cbrt`,`nth_root`,`powf`,`compound`,`versin`,`haversin`,... |
| `SpatialMath` | `CoreMath` | `hypot`/`hypot_n`/`hypot_s` and `inv_hypot`/`inv_hypot_n`/`inv_hypot_s` (two values / const-N array / runtime slice), `l1_norm`, `l2_norm`, `l2_norm_squared` |
| `RealMath` | `Transcendental + Spatial` | `atan2`, `lerp`, `rescale`, `to_degrees`, `to_radians`, `wrap_angle`, `angle_diff`, `logaddexp`, `smoothstep`, `inverse_smoothstep`, `smoothstep_derivative`, `smooth_interpolator`, `step` |

**Degree naming rule.** Every method with a compile-time degree or order carries an `_n` suffix (`nth_root_n::<3>()`, `log_n_n::<10>()`, `expint_n::<1>()`, `sph_bessel_n::<J, 2>()`), and the plain name is the runtime-degree form taking `n: u32` last (`nth_root(3)`, `expint(n)`). Same bits either way (the runtime forms index precomputed per-degree tables rather than recompute), so use the const form when the degree is a literal and the runtime form when it is a value. Never build a `match n` ladder of const instantiations.

**Exception: the `smoothstep` family is const-generic only.** `smoothstep::<N>(edges)`, `inverse_smoothstep::<N>(edges)` and `smoothstep_derivative::<N>(edges)` take the degree in the type and have no runtime-degree twin - the polynomial is a handful of FMAs, so there is nothing a table-driven runtime form could win. A caller with a runtime degree writes its own small ladder.


To *name* these in a bound, import explicitly (prelude imports them anonymously):

```rust
use thermite::math::{CoreMath, TranscendentalMath, SpatialMath, RealMath, FloatMath};
fn f<V: FloatVector + TranscendentalMath>(x: V) -> V { x.sin() + x.exp() }
```

## Policy variants `_p::<P>()`

Every math method has a policy sibling; the plain method delegates with
`DefaultPolicy`:

```rust
let a = x.sin();                         // DefaultPolicy
let b = x.sin_p::<HighPerformance>();
let c = x.exp_p::<Precision>();
```

### The Policy system (`math/policy.rs`)

A `Policy` is a compile-time type carrying a `PolicyParameters` const:

```rust
pub struct PolicyParameters {
    pub check_overflow: bool,        // handle inf/NaN/domain edges
    pub unroll_loops: bool,          // use unrolled/Estrin variants
    pub precision: PrecisionPolicy,  // Worst < Medium < Average < Best < Reference
    pub avoid_branching: bool,       // branchless even at a precision cost (good for SIMD)
    pub max_iterations: usize,       // cap for convergent methods
    pub use_compensation: bool,      // Kahan/compensated summation
    pub denormal_behavior: DenormalBehavior, // Ignore | FlushToZero | Crush | Preserve
    pub use_native: UseNative,       // None < Basic (ldexp/frexp) < Transcendentals < All
}
```

`UseNative` says how much of a backend's hardware-native math (`FloatVectorWithBits::NATIVE_CAP`,
today only SPIR-V) a policy may substitute: `Basic` = exact `ldexp`/`frexp`; `Transcendentals` =
one-for-one `exp2`/`exp`/`log2`/`ln`/`sin`/`cos`/`tan` and the log reduction; `All` adds the composed
forms (`powf`, `compound`, `*_m1` as native minus one). Custom policies should start from
`PolicyParameters::DEFAULT` (`Performance`'s) with `..` so a new field does not break them.

```rust
impl Policy for MyPolicy {
    const POLICY: PolicyParameters = PolicyParameters { precision: PrecisionPolicy::Best, ..PolicyParameters::DEFAULT };
}
```

Presets (`thermite::math::policy::policies`, re-exported):

| Preset | precision | overflow | branchless | compensated | denormals | native | use when |
|---|---|---|---|---|---|---|---|
| `UltraPerformance` | Worst | no | yes | no | Crush | All | fastest, sloppy |
| `HighPerformance` | Medium | no | no | no | Crush | All | fast |
| `Performance` | Average | yes | no | no | FlushToZero | Transcendentals | **CPU default** |
| `Precision` | Best | yes | no | no | FlushToZero | Basic | accuracy |
| `Size` | Average | yes | no | no | Crush | Transcendentals | **WASM default**, small code |
| `Reference` | Reference | yes | no | no | FlushToZero | None | validation only (slow) |
| `GpuDefault` | Average | yes | yes | no | Crush | All | SPIR-V default |

The denormals column is the default off WASM and aarch64. `DenormalBehavior::select_default`
returns `Preserve` under the `preserve_denormals` feature, `Ignore` under
`ignore_denormals`, and `Ignore` on WASM and aarch64 (so `Size` on WASM is `Ignore`, not
`Crush`). AArch64 runs subnormals at or near full speed except on A64FX.

`DefaultPolicy` = `Precision` under the `strict_ieee754` feature; otherwise
`Performance` on CPU, `Size` on WASM, `GpuDefault` on SPIR-V (cfg-selected).

Composable modifiers wrap a base policy `P`, all implement `Policy`:

```rust
ExtraPrecision<P>   LessPrecision<P>
WorstPrecision<P>   MediumPrecision<P>   AveragePrecision<P>   BestPrecision<P>   ReferencePrecision<P>
NoNative<P>   NativeBasic<P>   NativeTranscendentals<P>   NativeAll<P>
CheckOverflow<P, const ON: bool>   AvoidBranching<P, const ON: bool>
UnrollLoops<P, const ON: bool>     UseCompensation<P, const ON: bool>
MaxIterations<P, const N: usize>   CmpLessPrecision<A, B>   // min precision of two
PreserveDenormals<P>

// "HighPerformance but checked and extra-precise":
x.exp_p::<ExtraPrecision<CheckOverflow<HighPerformance, true>>>()
```

## FMA semantics (the #1 footgun)

Two families, four signs each:

| Estimating (PREFER) | Always-fused | Computes |
|---|---|---|
| `mul_adde(b, c)` | `mul_add(b, c)` | `a*b + c` |
| `mul_sube(b, c)` | `mul_sub(b, c)` | `a*b - c` |
| `nmul_adde(b, c)` | `nmul_add(b, c)` | `c - a*b` |
| `nmul_sube(b, c)` | `nmul_sub(b, c)` | `-a*b - c` |

- **Estimating (`*e`)**: real FMA if hardware has it, else separate `mul`+`add`.
  Default choice -- fast everywhere.
- **True FMA (no `e`)**: real FMA if available; otherwise a *vectorized,
  correctly rounded emulated FMA* (Boldo-Melquiond round-to-odd) that is
  **bit-identical to a hardware FMA for every input** -- unconditionally, no
  feature changes it, never scalar, never `libm`. Slower than the `e` forms
  (roughly 2-4x a plain multiply-add). So non-`e` forms are a full **accuracy
  guarantee** even without hardware FMA; gate on
  `matches!(V::HAS_NATIVE_FMA, tribool::True)` only to avoid the *emulation cost*.
  (`HAS_NATIVE_FMA` is a `Tribool`: `True`/`False`/`Indeterminate`, the last
  meaning runtime-decided, as on wasm. Exactness-by-uniform-rounding arguments
  gate on `matches!(.., tribool::False)` instead.)

Detail and ILP techniques: [performance.md](performance.md).

## Scalar shortcut: `ScalarMath` for bare `f32`/`f64`

Bare `f32`/`f64` do **not** implement `FloatVector`. For one-off scalar math,
`ScalarMath`/`ScalarMathWithPolicy` are implemented directly on `f32`/`f64`, all
methods `scalar_`-prefixed (avoids clashing with inherent `f64::sin`):

```rust
use thermite::math::ScalarMath;
let s = 0.5_f64.scalar_sin();
let e = 2.0_f32.scalar_exp_p::<HighPerformance>();
```

For *generic* code that must accept scalars, wrap the element: `x.into_vector()` (`IntoVector`, target named)
(or the longhand `Vector::<f64>::splat(x)`).

## FloatConsts: ~120 constants

Implemented for `f32`, `f64`, and every `Vector<R: FloatRegister>`. Prefer these
over recomputing (`V::SQRT_EPSILON`, not `V::EPSILON.sqrt()`). Coverage is a
superset of Boost.Math's constants table:

```
PI TAU E PHI EULER_GAMMA  FRAC_PI_2 FRAC_PI_3 FRAC_PI_4 FRAC_PI_6 FRAC_PI_8
FRAC_1_PI FRAC_2_PI  LN_2 LN_10 LN_PI  LOG2_E LOG2_10 LOG10_E LOG10_2
SQRT_2 SQRT_3 SQRT_E  FRAC_1_SQRT_2 FRAC_1_SQRT_3 FRAC_1_SQRT_PI FRAC_2_SQRT_PI
EPSILON SQRT_EPSILON FOURTH_ROOT_EPSILON  PI_SQUARED PI_CUBED PI_FOURTH
FRAC_1_3 FRAC_2_3 FRAC_1_4 FRAC_1_6  FRAC_PI_180 FRAC_180_PI  NEG_ZERO
SQRT_PI CBRT_PI FRAC_1_CBRT_PI  FRAC_2PI_3 FRAC_3PI_4 FRAC_4PI_3 FRAC_1_TAU
PI_MINUS_3 FOUR_MINUS_PI PI_POW_E E_POW_PI  SIN_1 COS_1 SINH_1 COSH_1
LN_PHI FRAC_1_LN_PHI  ZETA_2 ZETA_3 CATALAN GLAISHER KHINCHIN
FEIGENBAUM_DELTA PLASTIC_RATIO GAUSS DOTTIE PSI LAPLACE_LIMIT ...
```

**Constants are generated, never typed by hand.** `gen_consts.py` at the
workspace root is the single source of truth: its `CONSTS` list produces
thermite's `math/consts/mod.rs`, thermite-compensated's double-double splits,
and thermite-interval's enclosure pairs. Adding one is a single edit there plus
`python gen_consts.py` (`--check` fails if the tree is stale). No other crate
lists constant names - `thermite::for_each_float_const!(my_macro)` expands with
all of them, `for_each_math_const!` with all but the format-specific epsilons.
Verify with `cargo nextest run --release -p thermite-interval --test consts`,
which audits every constant for correct rounding by exact rational comparison.

## Algorithms module (`math/algorithms/`)

Generic numerical building blocks; convergent ones over `V: FloatVector` + a
`Policy`, reductions over any `V: Copy` (no policy):

```rust
newtons_method::<V, P, _>(x0, tol, active_mask, bounds, |x| (f, df)) -> (root, converged_mask)
                                             // hybrid Newton-bisection; stops on ABSOLUTE |f| <= tol
sum_f::<V, P, _>(tol, active_mask, start, end, |n| term) -> Result<V, V>   // convergent series, Kahan if policy asks
prod_f::<V, P, _>(tol, active_mask, start, end, |n| factor)                 // convergent product, same shape
aitken_sum::<V, P>(...)                      // Aitken delta^2 acceleration
reduce_in_place(&mut [V], op)   reduce_array::<V, N>([V; N], op) -> V   // O(log n)-depth tree reduction
```

These power the inverse-smoothstep and special-function kernels.

## Known math gotchas

- `smooth_interpolator_inverse` returns NaN at the midpoint (`y = 0.5`).
- `min`/`max` default to fast SSE-style asymmetric NaN propagation, not IEEE
  `minNum`/`maxNum`. `strict_ieee754` enables IEEE-correct behavior (also governs
  denormals/NaNs elsewhere, at a perf cost).
- `ldexp_f32` at extreme exponents (`ldexp(f32::MAX, i32::MIN)`) only flushes
  correctly under `strict_ieee754`.
- **Denormals are handled unevenly, and mixing the two halves is silently wrong.**
  `hypot` flushes them -- at *every* policy, `Precision` included -- while `*`, `+`
  and `sqrt` beside it do not. A formula combining both gives an answer that is
  neither the flushed one nor the true one: complex `sqrt` of a subnormal came out a
  factor of `sqrt(2)` low, because `|z|` was flushed while the `|re|` added to it
  survived. If a kernel touches the bottom of the range, make the two agree.
- Low-precision `hypot` (`Worst`) squares directly, so it underflows to zero for
  inputs as large as `1e-300` -- well above the subnormal range.
- At policies with `check_overflow = false` (`UltraPerformance`, `HighPerformance`)
  `exp` **saturates to roughly MAX rather than to infinity**, deliberately: the
  recombination would otherwise hand back `0 * inf = NaN` for exact-integer inputs.
  Consumers that divide two saturated values (`sinh/cosh`) therefore still cancel to
  `1.0`; consumers expecting a literal `inf` should ask for a checked policy.

## Denormal configuration is a *behaviour* switch, not just a dial

`thermite::features` exposes const bools -- `PRESERVE_DENORMALS`, `IGNORE_DENORMALS`,
`STRICT_IEEE754`, `ALGEBRAIC_SCALAR` -- usable in `if const`.
Reach for them when a formula's *degenerate case moves* between configurations:

```rust
// Which value hits zero first depends on the build; neither implies the other.
let degenerate = if const { features::PRESERVE_DENORMALS || features::IGNORE_DENORMALS } {
    t.is_zero()   // modulus keeps the subnormal, but halving the smallest underflows
} else {
    m.is_zero()   // hypot flushed the modulus, while |re| beside it survived
};
```

Test both. A guard keyed on the right value for the default build was silently wrong
under `preserve_denormals` -- same function, same input, opposite failure. Nothing in
the default test suite catches that.
