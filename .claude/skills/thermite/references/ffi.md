# thermite-ffi

C ABI over Thermite's math library: batch (array-at-a-time) `extern "C"`
functions, runtime-dispatched to the best backend. Crate type `cdylib` (name
`thermite`) -> `thermite.dll` / `libthermite.so`.

> **Rust code should ignore this crate** -- depend on `thermite` directly for
> inlining and type safety. This is for calling from C or another C-FFI language.

## Building the library

Requires **nightly** (the only part of Thermite that does). Header via
`cbindgen`; build with the `release-ffi` profile + `-nostdlib` (mirrors CI in
`.github/workflows/ffi_artifacts.yaml`):

```bash
cbindgen -q --config crates/thermite-ffi/cbindgen.toml --crate thermite-ffi --output thermite.h
RUSTFLAGS="-C link-arg=-nostdlib" \
  cargo +nightly build --profile release-ffi -p thermite-ffi --target x86_64-pc-windows-msvc
# (or --target x86_64-unknown-linux-gnu for libthermite.so)
```

Output in `target/<target>/release-ffi/`: `thermite.dll` (+ `.dll.lib` import
lib) or `libthermite.so`. `release-ffi` = opt-level=3, fat LTO, codegen-units=1,
strip, panic=abort. Windows CI compresses the dll with `mpress`. The header
comes straight from `cbindgen.toml` + the crate (no `cargo expand` step).

## C API shape

Global functions, or a caller-held vtable:

```c
#include "thermite.h"

void        thermite_init(void);                              // best backend, default policy
void        thermite_init_with_policy(int32_t policy);        // a ThermitePrecisionPolicy value
void        thermite_init_vtable(Thermite *vtable, int32_t policy);
const char *thermite_backend_name(void);                      // "<ISA>/<policy>", e.g. "X86V3/HighPerformance"
ThermiteDenormalResult thermite_disable_denormals(void);
ThermiteDenormalResult thermite_enable_denormals(void);
// Policy values: ThermitePrecisionPolicy_DefaultPolicy = 0, _HighPerformance = -1, _HighPrecision = 1
```

`Thermite` = vtable of function pointers + `name` and `alignment`.

**Naming scheme** (from the `decl_methods!` macro in `src/lib.rs`): every batch
op has an f32 and f64 form plus a mandatory **argument-shape suffix**:

- shape encodes the OUTPUTS and scalar params, not the input count: `_v` = one
  output, `_vv` = two outputs, `_vs` = one output plus scalar params, `_vvs` = two
  outputs plus scalars. Arguments run `len`, inputs, outputs, then scalars.
- **f32**: element marker `f` right before the shape -> `<op>f_<shape>`
  (`addf_v`, `sinf_v`, `sin_cosf_vv`, `clampf_vs`).
- **f64**: no `f` -> `<op>_<shape>` (`add_v`, `sin_v`, `clamp_vs`).
- vtable fields use exactly those names; free functions prefix `thermite_`.

Signature: `void op(size_t len, const T *in..., T *out...[, T scalars])`.
In-place allowed (same pointer in/out); overlapping-but-offset aliasing is not.

Usage (from `crates/thermite-ffi/examples/bench.c`):

```c
Thermite *vtable = malloc(sizeof(Thermite));
thermite_init_vtable(vtable, ThermitePrecisionPolicy_HighPerformance);
printf("backend: %s\n", vtable->name);
vtable->sin_cosf_vv(len, in, sin_out, cos_out);  // one input, two outputs
vtable->sinf_v(len, data, data);                 // in place
vtable->enable_denormals();
free(vtable);
```

Or after `thermite_init()`, free functions: `thermite_sinf_v(len, in, out)`,
`thermite_addf_v(len, a, b, out)`, etc.

## What's exported

Roughly the whole real-math surface, each op in f32 + f64 forms. Base names:

- **Arithmetic / rounding**: add, sub, mul, div, rem (fast), fmod (exact),
  min, max, abs, signum, round, floor, ceil, trunc, fract, next_up, next_down,
  mul_add/mul_sub/nmul_add/nmul_sub.
- **Core/transcendental**: inverse_sqrt, approx_reciprocal, sin, cos, tan, sin_cos
  (2 out), sin_cos_pi (2 out), sinh, cosh, tanh, sinh_cosh (2 out), asin, acos,
  atan, asinh, acosh, atanh, exp, exph, exp2, exp10, exp_m1, ln, ln_1p, log2,
  log10, log (base), cbrt, powf, atan2, hypot, sin_pi/cos_pi/tan_pi/sinc/sinc_pi.
- **Real math**: wrap_angle, angle_diff, to_degrees, to_radians, lerp,
  smoothstep, smootherstep, inverse_smoothstep, inverse_smootherstep,
  smooth_interpolator, smooth_interpolator_inverse, step, clamp, gaussian, powi.
- **Special**: erf, erfc, logistic_sigmoid, tgamma, lgamma, beta, erfinv.

Examples: `thermite_atan2f_v(len, y, x, out)` and `mul_addf_v` (three inputs,
one output) are `_v`; `sin_cosf_vv(len, x, sin_out, cos_out)` is `_vv`;
`clampf_vs(len, x, out, min, max)` is `_vs`. There is no `_vvv`.

## Crate features

`high_performance` / `high_precision` (default on) gate those policy paths;
`disable_dispatch` (also default on) inlines everything, measured slightly smaller
and ~39% faster per element than the dispatched build here;
`ignore_denormals` / `preserve_denormals` set denormal handling.
