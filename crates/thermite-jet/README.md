# thermite-jet

Truncated Taylor arithmetic (**jets**) for higher-order automatic
differentiation, built on [Thermite](https://crates.io/crates/thermite).

```text
TaylorJet<V, C>        =>  one variable, C coefficients (derivatives to order C-1)
DiagonalJet<V, K, N>   =>  N variables, pure derivatives d^k f / dx_i^k to order K
```

A jet carries a value together with the coefficients of its truncated Taylor
expansion, and arithmetic on jets propagates those coefficients exactly. Where
[`thermite-dual`](https://crates.io/crates/thermite-dual) gives you first
derivatives, a jet gives you the whole expansion to whatever order you ask for.

## Why not just nest duals?

Nesting a dual `K` deep to reach order `K` costs `2^K` storage and `3^K`
multiplies. A jet costs `K + 1` and roughly `K^2 / 2`:

| order K | nested duals (slots / mults) | jet (slots / mults) |
|---:|---:|---:|
| 2 | 4 / 9 | 3 / 6 |
| 4 | 16 / 81 | 5 / 15 |
| 8 | 256 / 6561 | 9 / 45 |

Exponential against quadratic. Past order three, nesting is not a viable option
and a jet barely notices. (For a Hessian _alone_ the gap is only about 2x.
This crate is about **order**, not about beating duals at first derivatives.)

## Representation

Coefficients are **normalized**, `c_k = f^(k)/k!`, so a product is a plain
truncated convolution with no binomial factors in the hot loop. Getting a raw
derivative back is a multiply by `k!`, paid once at extraction. The design
constraint throughout is _fast as a vector, extra work is fine when you go to
read the derivatives out_.

Storage is a plain array in struct-of-arrays form. Each coefficient is a full
`V`, so when `V` is a Thermite vector the **lanes stay the data-parallel axis**
and are untouched by the derivative structure. The same code behaves
identically at `Vector<f64>` (one lane) as at `f64x8`.

```rust
use thermite_jet::TaylorJet;

// Five coefficients => derivatives through order 4.
let x = TaylorJet::<f64, 5>::variable(2.0);
let y = (x * x + TaylorJet::constant(1.0)) / x;   // (x^2 + 1)/x

assert!((y.value() - 2.5).abs() < 1e-15);         // 2 + 1/2
assert!((y.derivative(1) - 0.75).abs() < 1e-15);  // 1 - 1/x^2
assert!((y.derivative(2) - 0.25).abs() < 1e-15);  // 2/x^3
```

**The parameter is the coefficient count, not the order.** `TaylorJet<V, 5>`
tracks derivatives through the fourth. That is a stable-Rust limitation: an
array length may use a const parameter but not do arithmetic on one, so
`[V; K + 1]` does not compile. `TaylorJet::<V, 5>::ORDER` reads back `4`.

## How large can `C` be?

At a 256-bit element type, **13 coefficients** (order 12) is the practical
ceiling: a multiply holds `3 * C` vectors live against 16 registers, and at
`C = 13` it still prices exactly at the machine's fused-multiply-add
throughput limit. Beyond that the falloff is a cliff, not a slope. Measured
on znver3 at `f64x4`, `C = 17` spills everything to the stack for roughly 3x
its arithmetic cost, and `C = 21` stops unrolling entirely.

Scalar element types have no such limit. The ceiling is a register-pressure
effect, and there the coefficients are register-sized individually.

For `DiagonalJet` the two parameters are priced very differently: **keep `K`
small, let `N` be as large as you like.** Arithmetic walks one axis at a time,
so a large `N` becomes a loop over independent columns with an already-optimal
body (`N = 32` costs nothing structurally), while `K = 8` already runs at
twice its arithmetic cost. That is the cheap direction for what the type is
for: low order, many axes.

## Two types, and what each refuses to do

`TaylorJet` is univariate. `DiagonalJet` runs `N` of those over a shared primal
and tracks only **pure** derivatives along each axis:

```rust
use thermite_jet::DiagonalJet;

let x = DiagonalJet::<f64, 2, 2>::variable(3.0, 0);
let y = DiagonalJet::<f64, 2, 2>::variable(4.0, 1);
let f = x * x * x + y * y;

assert_eq!(f.derivative(1, 0), 27.0);  // df/dx  = 3x^2
assert_eq!(f.derivative(2, 0), 18.0);  // d2f/dx2 = 6x
```

`DiagonalJet` **never computes mixed partials**, and they cannot be recovered
afterwards. The information is discarded at the first multiply. That is a
deliberate trade: `1 + K*N` slots instead of the `C(N+K, K)` a full multivariate
jet needs (at `K = 4, N = 10`, 41 against 1001). Per-axis propagation is exact
for what it stores, because single-variable Leibniz never reaches across
variables.

Use it for separable Laplacians, per-parameter sensitivity curves, and axis-wise
expansion. For mixed partials, see nesting below.

## Nesting jets in jets

Both jet types can be each other's value type, and a `TaylorJet` of `TaylorJet`
is a genuine **bivariate** expansion, mixed partials included, to arbitrary
order in both variables:

```rust
use thermite_jet::TaylorJet;

// Order 3 in t (outer), order 2 in s (inner).
type Bivariate = TaylorJet<TaylorJet<f64, 3>, 4>;

let s = TaylorJet::constant(TaylorJet::variable(2.0));
let t = TaylorJet::<TaylorJet<f64, 3>, 4>::variable(TaylorJet::constant(3.0));

let f = s * s * t * t * t;                  // s^2 * t^3
// coefficient [i][j] is (1/i!)(1/j!) d^{i+j}f / dt^i ds^j
assert_eq!(f.coefficient(1).coefficient(1), 6.0 * 2.0 * 3.0 * 3.0);  // d2f/dt ds
```

Storage is the **product** `C1 * C2`, not the sum, so this is the same
exponential blowup as nested duals and stays practical only for two or three
variables. Within that range it is strictly more capable than nesting `Dual`,
which gives first order only.

For many variables at low order, use `DiagonalJet` and accept that mixed
partials are gone. For a Hessian specifically, nest
[`thermite_dual::Dual`](https://crates.io/crates/thermite-dual).

## Nesting

With the optional `dual` feature, a [`Dual`](https://crates.io/crates/thermite-dual)
can be a jet's value type:

```text
TaylorJet<Dual<V, M>, C>   =>  order C-1 in one parameter,
                               plus a first-order gradient in M others
```

That is the shape for jet-transport ODE integration with parameter
sensitivities. It is **not** a route to second-or-higher order in many
variables. Stacking duals for that is the exponential blowup this crate exists
to avoid.

## Status

Both types are complete: core algebra, the exact `recip`/`sqrt` recurrences, the
full `GenericVector -> FloatVector` surface, `PrimalProjection`, and the full
transcendental math surface. A generic kernel bounded on
`FloatVector + TranscendentalMath` runs on either type unmodified and returns
correct derivatives to every tracked order.

Not yet implemented: the `thermite-special` surface (`erf`, the gamma family,
and friends).

## License

Licensed under either of Apache-2.0 or MIT at your option.
