thermite-fft
============

An ISA-portable SIMD FFT built on
[Thermite](https://github.com/raygon-renderer/thermite).

One generic kernel source compiles to SSE2, SSE4.2, AVX2, opt-in AVX-512, NEON,
WASM SIMD128 and scalar code, picked by runtime dispatch. The same kernels also
instantiate at `Complex<Dual<..>>` (a differentiable FFT) and
`Complex<Compensated<..>>` (a double-double FFT, which doubles as the crate's
accuracy oracle).

Any length works: mixed-radix Stockham for smooth lengths, Rader or Bluestein for
the rest. Complex and real transforms, single or batched, 1-D or N-D, plus an
allocation-free fixed-size path. The forward transform carries the negative
exponent (as FFTW, NumPy and RustFFT do) and nothing is normalized unless you ask.

Which entry point
-----------------

| You have | Plan with | Run with |
|---|---|---|
| one complex signal | `Planner::plan_single` | `SinglePlan::execute`, `execute_to` |
| many complex signals back to back | `Planner::plan_single` | `SinglePlan::execute_batched_aos` |
| many complex signals you can keep lane-major | `Planner::plan` | `Plan::execute_batched` |
| one real signal | `Planner::plan_real_single` | `RealSinglePlan::execute_r2c`, `execute_c2r` |
| many real signals back to back | `Planner::plan_real_single` | `execute_r2c_many`, `execute_c2r_many` |
| many real signals lane-major | `Planner::plan_real` | `RealPlan::execute_batched` |
| a row-major N-D array | `Planner::plan_nd`, `plan_real_nd` | `PlanNd::execute`, `RealPlanNd::execute_r2c` |
| a compile-time length, no allocation | `FixedFft::new`, `FixedRfft::new` | `FixedFft::process` |
| code inside `#[thermite::dispatch]`, or `Dual` / `Compensated` | `Planner::plan`, `plan_real` | `execute_generic`, `execute_real_generic`, `execute_nd_generic` |

Each of the three layers has its own buffer type:

1. **Vector API**: `&[C]` blocks, `C = Complex<V>`. Block `k` holds bin `k` of
   `V::LANES` signals. You're already inside a dispatched function and pick `V`
   yourself. These are plain generic functions, so they run at composite element
   types too.
2. **Lane-major, runtime-dispatched**: a `LaneMajor<E>` buffer the plan builds
   for this machine's lane count (`Plan::make_buffer`,
   `RealPlan::make_signal_buffer`). Fill it with `pack*` and read it with
   `unpack*`.
3. **Plain slices**: `&[Complex<E>]` or `&[E]`, with no alignment requirement.

Example
-------

```rust
use thermite_complex::Complex;
use thermite_fft::{Direction, Planner};

let planner = Planner::<f32>::new();
let fft = planner.plan_single(1000, Direction::Forward);
let mut scratch = fft.make_scratch();

let mut x = vec![Complex::new(0.0f32, 0.0); 1000];
x[0] = Complex::new(1.0, 0.0);
fft.execute(&mut x, &mut scratch);
```

The crate docs have more: lane-major batches, real signals through the vector API,
and a custom policy.

Scratch
-------

Every plan sizes its own scratch. `scratch_len()` is the count in complex values,
and `make_scratch()` allocates that much, aligned to 64 bytes. The vector API
counts in blocks instead, through `scratch_blocks()`. Entries that need a
different amount have their own pair (`destroying_scratch_len`,
`batched_aos_scratch_len`).

Every check is "at least", so one buffer as long as the largest requirement
serves several plans.

Policies
--------

Plans and planners carry an `FftPolicy` type, `DefaultFft` by default:

| Policy | What changes |
|---|---|
| `DefaultFft` | The fastest code, flat twiddle tables (about `N` entries). |
| `CompactFft` | Two-level twiddle tables of about `sqrt(N)` entries. |
| `SizeFft` | No generated straight-line bodies or unrolled codelets. In a probe binary using every entry point, 1.98 MB instead of 3.64 MB. Small transforms run slower (up to 2.8x at 8 points), but from about 1024 points up the speed is the same. |

`Planner::<E>::with_policy::<P>()` builds a planner for one. A custom policy sets
`FftPolicyParameters`, starting from `FftPolicyParameters::DEFAULT`. Besides the
above, it can flush denormals for the duration of each call, or cap the prime
factors the generic codelet handles.

Destroying the input
--------------------

`Planner::with_input(InputPolicy::Destroy)` lets the `*_destroying` entries use
the input buffer as scratch, like FFTW's `FFTW_DESTROY_INPUT`. The output is
bit-identical. The large two-pass transforms then keep their intermediate in the
input and need only their strip buffers as scratch.

Plan cache
----------

`plan_*` builds a new plan each call. The `cached_*` forms keep `Arc`-shared
plans inside the planner. There's no global cache, so a cache lives exactly as
long as its planner. It's also unbounded, and `clear_cache` / `retain_cached`
trim it.

Limitations
-----------

- Not published yet (`publish = false`).
- Every cache-size threshold was measured on one machine, a Ryzen 9 5950X. The
  `cpu-tuning` feature scales them by the detected L3, which is an informed
  guess for other machines, not a measurement.
- AVX-512 is tested under Intel SDE only, never on real hardware.
- `CompactFft` plans never take the large-`N` two-pass forms, and Bluestein and
  Rader inner tables stay flat under it. Single transforms of lengths the planar
  path cannot split (such as 3^12) do take the two-pass form, with a two-level
  table of about `N / LANES` entries.
- The scalar fallback for lengths no vector path covers copies the input first
  in the out-of-place entries.

Features
--------

| Feature | Default | Effect |
|---|---|---|
| `std` | off | Forwards to `thermite/std`. The crate is `no_std` + `alloc` otherwise. |
| `dual` | off | Instantiate the kernels at `Complex<Dual<..>>`. |
| `compensated` | off | Instantiate the kernels at `Complex<Compensated<..>>`, and widen `f64` twiddles through double-double. |
| `const-twiddles` | off | `FixedFft` tables as compile-time constants. `new` becomes a `const fn`, and the plan-free `fixed::fft` / `fixed::ifft` exist. |
| `cpu-tuning` | off | Scale the cache-size thresholds to the detected L3 share per core (`thermite-cpu`). |
| `internals` | off | Unstable. Exposes the implementation modules for this crate's own tests and benches. Never enable it in a dependent crate. |

License
-------

MIT or Apache-2.0, at your option.
