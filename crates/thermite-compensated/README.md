thermite-compensated
====================

Double-double compensated arithmetic for
[Thermite](https://github.com/raygon-renderer/thermite).

`Compensated<V>` stores a value and an error term, together representing a
number to roughly twice the precision of `V` alone. Every operation is built
from error-free transformations (`two_sum`, `two_diff`, `two_prod`, Veltkamp
splitting) that recover the rounding error an ordinary float would discard, and
feed it back into the next operation.

```text
Compensated<f64>        => ~106-bit significand (a "double-double" scalar)
Compensated<Vector<R>>  => LANES independent double-doubles, SIMD-parallel
```

The inner type `V` is any Thermite `FloatVector`, or an `f32`/`f64` at the
element level.

```rust
use thermite::prelude::*;
use thermite::math::TranscendentalMath;
use thermite_compensated::Compensated;

// Written once against trait bounds, so the same function that runs on a plain
// `Vector<R>` also runs at double-double precision. `#[dispatch]` is mandatory:
// without it the intrinsics never inline.
#[thermite::dispatch(V)]
fn gaussian<V: FloatVector + TranscendentalMath>(x: V) -> V { (-(x * x)).exp() }

type V = Vector<f64>;

let c = gaussian(Compensated::<V>::new(V::splat(0.5)));
let hi = c.value().extract::<0>();       // the rounded double result
let lo = c.error().extract::<0>();       // the bits below it
```

`Compensated<V>` implements the same `GenericVector -> FloatVector` stack as
`Vector<R>` itself, so generic code gains the extra precision without being
rewritten. `value()` folds the pair back into a single `V`. `uncompensated()`
and `error()` give the two halves separately.

Features
--------

| Feature | Default | Effect |
|---|---|---|
| `special` | on | Special functions (`thermite-special`) carried in compensated arithmetic: `erf`, `erfc`, `erfinv`, `probit`, `lambert_w`, and the activation family. |
| `std` | off | Forwards to `thermite/std`. The crate is `no_std` otherwise. |

### Working alongside `thermite/algebraic-scalar`

The two are compatible, and are tested together.

The hazard is real and worth stating. Every error-free transformation depends on
the compiler evaluating an expression exactly as written, and `algebraic-scalar`
makes scalar-backend arithmetic reassociable, at which point LLVM may fold
`(a - (s - v)) + (b - v)` to zero. The error term vanishes, the result stays
plausible, and nothing says anything.

Two things stop it. `ScalarValue for Vector<R>` delegates `two_sum`,
`two_diff`, `two_prod` and `square` to `FloatVectorWithBits`, whose bodies the
scalar backend overrides strict, so no caller can be re-bracketed. Bare `f32`
and `f64` keep the default bodies, since element-level `+` is plain strict Rust
either way. Separately, an operator that joins a cancelling subtraction is
exposed even when every transformation is strict, so the four sites that do
(`division_remainder`, the remainder join in the three division entry points,
and `Sub`'s `self.error - rhs.error`) take a `two_diff` or `two_sum` high word
instead of a bare `-`. That high word is the same correctly-rounded value the
operator produces, the residual is dead code, and the whole thing is free.

`tests/algebraic_scalar.rs` pins the transformations. The four operator joins
have no isolated reproducer, measured by reverting each one in turn, because the
fold needs the surrounding kernel, so their real guards are the kernel suites
(`trig_pi`, `erfinv`, `expint`, `elliptic`, `erfc_tail` and `gamma`) run with the
feature on.

Relationship to the other crates
--------------------------------

- **thermite** is the base. `Compensated` delegates every vector-trait method to
  its inner `V`, so it works on every backend and at every lane count.
- **thermite-special**, via the `special` feature. Provides the seeds that the
  compensated versions refine (for example `lambert_w` is seeded from the
  standard-precision result and refined with one compensated Halley step).
- **thermite-complex**, whose `compensated` feature makes
  `Complex<Compensated<V>>` valid: complex arithmetic in double-double.
- **thermite-dual** composes the other way: `Dual<Compensated<V>, N>`
  differentiates in double-double precision.

Status
------

Pre-release. Core arithmetic, the vector-trait surface, the transcendental
library and the Gamma family are complete, all carried in genuine double-double
arithmetic rather than delegated to the inner `V`.

License
-------

MIT OR Apache-2.0.
