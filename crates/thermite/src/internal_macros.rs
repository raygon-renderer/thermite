/// `a*b - c*d`, evaluated so the two products cannot cancel catastrophically.
///
/// Reads `FAST` from the enclosing function's const generic, so the whole
/// 4x4 det/inverse picks one form at monomorphization.
///
/// The accurate form recovers the rounding that `c * d` discarded
/// (`mul_sube(c, d, cd)` = `c*d - round(cd)`, subtracted, where pbrt computes the
/// opposite sign and adds it) and folds it back in. Same algorithm as
/// `LinAlg3Register::cross3<FAST = false>`. It costs two extra ops per site, and
/// guarantees that a 2x2 minor of a rank-deficient matrix comes back as exactly
/// zero, which is the reason this macro exists.
///
/// Only the estimating madd-family `_e` ops appear in the accurate arm, so it
/// NEVER lowers to the emulated FMA. Where they fuse, the residual is exact.
/// Where a wasm relaxed madd turns out unfused, the residual computes as
/// fl(cd) - fl(cd) = exactly 0 and the result degrades to the naive difference,
/// which still gives an exact zero self-minor at no extra cost. Both ops must stay
/// on `mul_sube` (one wasm instruction): `nmul_adde` is a different relaxed
/// instruction that the spec allows an engine to fuse differently, which would
/// break the cancellation.
///
/// `FAST` (and any register whose `HAS_NATIVE_FMA` is definitely unfused) takes
/// `mul_sube` instead. Which of the two lowerings that picks does not matter
/// here, because both are acceptable under `FAST` and on a definitely-unfused
/// register the naive one is the only option:
///
/// - unfused -> `a*b - c*d`, two roundings that cancel, so a self-minor is still
///   exactly zero. Only general cancellation suffers.
/// - fused -> `fma(a, b, -cd)`, one op cheaper again, but `a*b` stays exact while
///   `c*d` rounds, so a self-minor comes back as the discarded rounding rather
///   than zero. `FAST` accepts this edge case in exchange for the saved ops.
///
/// Runtime-decided fusing (`HAS_NATIVE_FMA` = `Indeterminate`, the wasm
/// relaxed-madd canary) must NOT take the single-`mul_sube` arm at `FAST = false`:
/// a fusing engine turns it into the broken mixed case above. It takes the
/// accurate arm, which is exact whichever way the engine resolves (see above).
macro_rules! dop {
    ($a:expr, $b:expr, $c:expr, $d:expr) => {{
        let (a, b, c, d) = ($a, $b, $c, $d);
        let cd = Self::mul(c, d);

        if const { !FAST && !matches!(Self::HAS_NATIVE_FMA, tribool::False) } {
            Self::sub(Self::mul_sube(a, b, cd), Self::mul_sube(c, d, cd))
        } else {
            Self::mul_sube(a, b, cd)
        }
    }};
}

/// Scale an unscaled adjugate by `1/det`, writing into `$out`.
///
/// `FAST` reciprocates once and multiplies four times: two roundings per
/// entry, the first shared by all sixteen. Otherwise four true divisions, one
/// correctly-rounded division per entry.
///
/// In isolation the division looks several times worse. In practice the gap on
/// `mat4_inverse` is small, because `vdivps` occupies only one FP pipe and the
/// caller reaches this point mostly bound on data dependencies, with the divider
/// idle. The gap is larger for `f64` than `f32`.
///
/// **Scale at the widest register available.** `vmulpd`/`vdivpd` cost the same at
/// 128 and 256 bits on znver3, so scaling a 2x128 pair issues every op twice.
/// For this reason [`LinAlg4Register::mat4_adjugate`] returns the adjugate
/// unscaled: `F64x4V3` computes it as a pair and recombines it before scaling.
/// This halves the `vdivpd` count for `f64x4`, and both settings of `FAST` get
/// faster, since scaling the pair would double the multiplies as well.
macro_rules! mat4_scale {
    ($out:ident, $adj:expr, $det:expr) => {{
        let adj = $adj;

        if const { FAST } {
            let rcp = Self::div(Self::ONE, Self::splat($det));

            $out[0] = Self::mul(adj[0], rcp);
            $out[1] = Self::mul(adj[1], rcp);
            $out[2] = Self::mul(adj[2], rcp);
            $out[3] = Self::mul(adj[3], rcp);
        } else {
            let det = Self::splat($det);

            $out[0] = Self::div(adj[0], det);
            $out[1] = Self::div(adj[1], det);
            $out[2] = Self::div(adj[2], det);
            $out[3] = Self::div(adj[3], det);
        }
    }};
}

macro_rules! impl_mat4_inverse {
    (DET_ONLY $input:ident, $swizzle:ident) => {{
        let [x_axis, y_axis, z_axis, w_axis] = *$input;

        // Determinant only: cofactor expansion along the first column using
        // just the first-row cofactor vector (`det = dot4(col0, C)`), so the
        // full adjugate the inverse path needs is never built.
        use crate::{math::FloatConsts as C, register::Element as E};

        // Three packings of the six 2x2 minors of the (z, w) columns:
        //   minor_a = [a2323, a2323, a1323, a1223]
        //   minor_b = [a1323, a0323, a0323, a0223]
        //   minor_c = [a1223, a0223, a0123, a0123]
        let z_hi = $swizzle!(Self: z_axis, [2, 2, 1, 1]);
        let w_hi = $swizzle!(Self: w_axis, [3, 3, 3, 2]);
        let z_lo = $swizzle!(Self: z_axis, [3, 3, 3, 2]);
        let w_lo = $swizzle!(Self: w_axis, [2, 2, 1, 1]);
        let z_b = $swizzle!(Self: z_axis, [1, 0, 0, 0]);
        let w_b = $swizzle!(Self: w_axis, [1, 0, 0, 0]);

        let minor_a = dop!(z_hi, w_hi, z_lo, w_lo);
        let minor_b = dop!(z_b, w_hi, z_lo, w_b);
        let minor_c = dop!(z_b, w_lo, z_hi, w_b);

        // y-column coefficients with alternating signs:
        //   coef_a = [ y1,-y0, y0,-y0]  coef_b = [-y2, y2,-y1, y1]  coef_c = [ y3,-y3, y3,-y2]
        let pnpn = const { reg::<Self, 4>([E::ZERO, C::NEG_ZERO, E::ZERO, C::NEG_ZERO]) };
        let npnp = const { reg::<Self, 4>([C::NEG_ZERO, E::ZERO, C::NEG_ZERO, E::ZERO]) };

        let coef_a = Self::bitxor($swizzle!(Self: y_axis, [1, 0, 0, 0]), pnpn);
        let coef_b = Self::bitxor($swizzle!(Self: y_axis, [2, 2, 1, 1]), npnp);
        let coef_c = Self::bitxor($swizzle!(Self: y_axis, [3, 3, 3, 2]), pnpn);

        let cof = Self::mul_adde(coef_c, minor_c, Self::mul_adde(coef_b, minor_b, Self::mul(coef_a, minor_a)));

        Self::dot4(x_axis, cof)
    }};

    ($input:ident, $swizzle:ident) => {{
        // Based on glam and https://github.com/g-truc/glm `glm_mat4_inverse`
        let [x_axis, y_axis, z_axis, w_axis] = *$input;

        let fac0 = {
            let swp0a = $swizzle!(Self: w_axis, z_axis, [3, 3, 7, 7]);
            let swp0b = $swizzle!(Self: w_axis, z_axis, [2, 2, 6, 6]);

            let swp00 = $swizzle!(Self: z_axis, y_axis, [2, 2, 6, 6]);
            let swp01 = $swizzle!(Self: swp0a, [0, 0, 0, 2]);
            let swp02 = $swizzle!(Self: swp0b, [0, 0, 0, 2]);
            let swp03 = $swizzle!(Self: z_axis, y_axis, [3, 3, 7, 7]);

            dop!(swp00, swp01, swp02, swp03)
        };

        let fac1 = {
            let swp0a = $swizzle!(Self: w_axis, z_axis, [3, 3, 7, 7]);
            let swp0b = $swizzle!(Self: w_axis, z_axis, [1, 1, 5, 5]);

            let swp00 = $swizzle!(Self: z_axis, y_axis, [1, 1, 5, 5]);
            let swp01 = $swizzle!(Self: swp0a, [0, 0, 0, 2]);
            let swp02 = $swizzle!(Self: swp0b, [0, 0, 0, 2]);
            let swp03 = $swizzle!(Self: z_axis, y_axis, [3, 3, 7, 7]);

            dop!(swp00, swp01, swp02, swp03)
        };

        let fac2 = {
            let swp0a = $swizzle!(Self: w_axis, z_axis, [2, 2, 6, 6]);
            let swp0b = $swizzle!(Self: w_axis, z_axis, [1, 1, 5, 5]);

            let swp00 = $swizzle!(Self: z_axis, y_axis, [1, 1, 5, 5]);
            let swp01 = $swizzle!(Self: swp0a, [0, 0, 0, 2]);
            let swp02 = $swizzle!(Self: swp0b, [0, 0, 0, 2]);
            let swp03 = $swizzle!(Self: z_axis, y_axis, [2, 2, 6, 6]);

            dop!(swp00, swp01, swp02, swp03)
        };

        let fac3 = {
            let swp0a = $swizzle!(Self: w_axis, z_axis, [3, 3, 7, 7]);
            let swp0b = $swizzle!(Self: w_axis, z_axis, [0, 0, 4, 4]);

            let swp00 = $swizzle!(Self: z_axis, y_axis, [0, 0, 4, 4]);
            let swp01 = $swizzle!(Self: swp0a, [0, 0, 0, 2]);
            let swp02 = $swizzle!(Self: swp0b, [0, 0, 0, 2]);
            let swp03 = $swizzle!(Self: z_axis, y_axis, [3, 3, 7, 7]);

            dop!(swp00, swp01, swp02, swp03)
        };

        let fac4 = {
            let swp0a = $swizzle!(Self: w_axis, z_axis, [2, 2, 6, 6]);
            let swp0b = $swizzle!(Self: w_axis, z_axis, [0, 0, 4, 4]);

            let swp00 = $swizzle!(Self: z_axis, y_axis, [0, 0, 4, 4]);
            let swp01 = $swizzle!(Self: swp0a, [0, 0, 0, 2]);
            let swp02 = $swizzle!(Self: swp0b, [0, 0, 0, 2]);
            let swp03 = $swizzle!(Self: z_axis, y_axis, [2, 2, 6, 6]);

            dop!(swp00, swp01, swp02, swp03)
        };

        let fac5 = {
            let swp0a = $swizzle!(Self: w_axis, z_axis, [1, 1, 5, 5]);
            let swp0b = $swizzle!(Self: w_axis, z_axis, [0, 0, 4, 4]);

            let swp00 = $swizzle!(Self: z_axis, y_axis, [0, 0, 4, 4]);
            let swp01 = $swizzle!(Self: swp0a, [0, 0, 0, 2]);
            let swp02 = $swizzle!(Self: swp0b, [0, 0, 0, 2]);
            let swp03 = $swizzle!(Self: z_axis, y_axis, [1, 1, 5, 5]);

            dop!(swp00, swp01, swp02, swp03)
        };

        use crate::{math::FloatConsts as C, register::Element as E};

        let sign_a = Self::new(GenericArray::from_array([C::NEG_ZERO, E::ZERO, C::NEG_ZERO, E::ZERO]));
        let sign_b = Self::new(GenericArray::from_array([E::ZERO, C::NEG_ZERO, E::ZERO, C::NEG_ZERO]));

        let temp0 = $swizzle!(Self: y_axis, x_axis, [0, 0, 4, 4]);
        let vec0 = $swizzle!(Self: temp0, [0, 2, 2, 2]);

        let temp1 = $swizzle!(Self: y_axis, x_axis, [1, 1, 5, 5]);
        let vec1 = $swizzle!(Self: temp1, [0, 2, 2, 2]);

        let temp2 = $swizzle!(Self: y_axis, x_axis, [2, 2, 6, 6]);
        let vec2 = $swizzle!(Self: temp2, [0, 2, 2, 2]);

        let temp3 = $swizzle!(Self: y_axis, x_axis, [3, 3, 7, 7]);
        let vec3 = $swizzle!(Self: temp3, [0, 2, 2, 2]);

        let sub00 = dop!(vec1, fac0, vec2, fac1);
        let add00 = Self::mul_adde(vec3, fac2, sub00);
        let inv0 = Self::bitxor(sign_b, add00);

        let sub01 = dop!(vec0, fac0, vec2, fac3);
        let add01 = Self::mul_adde(vec3, fac4, sub01);
        let inv1 = Self::bitxor(sign_a, add01);

        let sub02 = dop!(vec0, fac1, vec1, fac3);
        let add02 = Self::mul_adde(vec3, fac5, sub02);
        let inv2 = Self::bitxor(sign_b, add02);

        let sub03 = dop!(vec0, fac2, vec1, fac4);
        let add03 = Self::mul_adde(vec2, fac5, sub03);
        let inv3 = Self::bitxor(sign_a, add03);

        let row0 = $swizzle!(Self: inv0, inv1, [0, 0, 4, 4]);
        let row1 = $swizzle!(Self: inv2, inv3, [0, 0, 4, 4]);
        let row2 = $swizzle!(Self: row0, row1, [0, 2, 4, 6]);

        let dot0 = Self::dot4(x_axis, row2);

        ([inv0, inv1, inv2, inv3], dot0)
    }}
}

/// Emit `$body` once per literal, each guarded by `if $lit < $n`. This is a
/// force-unrolled `for $i in 0..$n` for `$n` up to the literal count (32), with a
/// runtime tail beyond it. `$n` may be a const generic or a local holding a product
/// of them. Either way the guards fold at monomorphization.
///
/// A plain `while` loop whose body is large (index arrays, mask materialization, a
/// permute+blend chain, a whole inner transpose) is rejected by LLVM's full
/// unroller even with a constant trip count. The induction variable then stays
/// runtime and nothing derived from it folds: register arrays indexed by it spill to
/// the stack (`memset`/`memcpy` staging), and masks get rebuilt lane by lane. With a
/// literal index the guards are compile-time constants, so everything folds
/// regardless of the unroller's body-size limit.
///
/// `crunchy::unroll!` (already a dependency) is the same trick, but its range
/// end must be a literal too, so it cannot consume a const-generic bound
/// directly and would still need the `if $lit < $n` guards plus a `limit_*`
/// feature to reach 32.
///
/// **Prefer the `const for` form whenever the bound is a constant expression** (a
/// const generic, or `(N * N)`-style arithmetic on them, parenthesized). Its guards are
/// `if const { $lit < $n }`, which rustc resolves at monomorphization and does not
/// codegen. The plain form's `if $lit < $n` is an ordinary comparison, so all 32
/// copies of the body reach LLVM, and `#[inline(always)]` callees are inlined into
/// every one before the dead ones are deleted. With a large body (an inner radix op or
/// transpose) and nesting, that multiplies the IR: it took a test binary's build from
/// minutes to tens of minutes and several GB of `rustc` memory. Use the plain form only
/// for a value bound (a radix passed as an argument), and keep its body small.
///
/// Exported (hidden) so dependent crates can reuse it. Not part of the public API.
#[doc(hidden)]
#[macro_export]
macro_rules! __unroll_small {
    (const for $i:ident < $n:tt $body:block) => {
        $crate::__unroll_small!(@emit_const $i $n $body
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
            16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);

        // Runtime tail for an exotic bound beyond the emitted literals.
        if const { $n > 32 } {
            let mut $i: usize = 32;
            while $i < $n {
                $body
                $i += 1;
            }
        }
    };
    // `ArrayRegister` chunk loops: literal-unrolled up to 4 chunks (the 2- and 4-chunk
    // emulated widths, where a runtime loop around a large inner op stages through the
    // stack), a plain loop beyond. Wider arrays are the scalar backend's one-lane chunks
    // and the rare 8-chunk widths, where `N` inlined copies of the inner op cost far more
    // compile time than the loop costs at run time.
    (chunks for $i:ident < $n:tt $body:block) => {
        if const { $n <= 4 } {
            $crate::__unroll_small!(@emit_const $i $n $body 0 1 2 3);
        } else {
            let mut $i: usize = 0;
            while $i < $n {
                $body
                $i += 1;
            }
        }
    };
    (@emit_const $i:ident $n:tt $body:block $($lit:literal)*) => {
        $(if const { $lit < $n } {
            let $i: usize = $lit;
            $body
        })*
    };
    (for $i:ident < $n:ident $body:block) => {
        $crate::__unroll_small!(@emit $i $n $body
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
            16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31);

        // Runtime tail for an exotic bound beyond the emitted literals.
        let mut $i = 32;
        while $i < $n {
            $body
            $i += 1;
        }
    };
    (@emit $i:ident $n:ident $body:block $($lit:literal)*) => {
        $(if $lit < $n {
            let $i = $lit;
            $body
        })*
    };
}

/// A `match` on a compile-time value, lowered to an `if const` chain.
///
/// rustc drops a dead branch at monomorphization only when its condition is a
/// constant `bool` (`if const { .. }`). A `match` on a constant, even
/// `match const { .. }`, instantiates every arm and everything those arms inline,
/// so a choice between generic bodies on a const must not be a `match`.
///
/// Arms are literals (`|` alternatives allowed) compared with `==`, each followed by
/// a comma, and the bare `_` arm is required and last. A tuple of two or more values
/// matches tuples of literals of the same length. Any arm but the last may carry an
/// `if` guard, which must itself be a constant expression. It is `&&`-ed onto the
/// arm's condition, and `_ if guard` is an arm on the guard alone:
///
/// ```ignore
/// const_match! { I / 2;
///     0 => a(),
///     1 | 2 => { b() },
///     4 if FAST => f(),
///     _ if I < 32 => g(),
///     _ => c(),
/// }
/// const_match! { (A, B, C);
///     (0, 1, true) => d(),
///     _ => e(),
/// }
/// ```
///
/// Exported (hidden) so dependent crates can reuse it. Not part of the public API.
#[doc(hidden)]
#[macro_export]
macro_rules! const_match {
    // One arm per step. The value (or value tuple) rides along as a single `tt`, so a
    // tuple arm's literals can be zipped against it in `@eq`.
    (@arms $kind:ident $value:tt; _ => $default:expr $(,)?) => { $default };
    (@arms $kind:ident $value:tt; _ if $guard:expr => $arm:expr, $($rest:tt)*) => {
        if const { $guard } {
            $arm
        } else {
            $crate::const_match!(@arms $kind $value; $($rest)*)
        }
    };
    (@arms tuple $value:tt; ($($lit:literal),+) $(if $guard:expr)? => $arm:expr, $($rest:tt)*) => {
        if const { $crate::const_match!(@eq $value ($($lit),+)) $(&& ($guard))? } {
            $arm
        } else {
            $crate::const_match!(@arms tuple $value; $($rest)*)
        }
    };
    (@arms scalar $value:tt; $($lit:literal)|+ $(if $guard:expr)? => $arm:expr, $($rest:tt)*) => {
        if const { ($(($value) == $lit)||+) $(&& ($guard))? } {
            $arm
        } else {
            $crate::const_match!(@arms scalar $value; $($rest)*)
        }
    };
    (@eq ($($value:expr),+) ($($lit:literal),+)) => { true $(&& ($value) == $lit)+ };
    (($first:expr, $($value:expr),+); $($arms:tt)*) => {
        $crate::const_match!(@arms tuple ($first, $($value),+); $($arms)*)
    };
    ($value:expr; $($arms:tt)*) => {
        $crate::const_match!(@arms scalar $value; $($arms)*)
    };
}
