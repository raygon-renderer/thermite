#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate proc_macro;

use proc_macro::TokenStream;

mod coarse_ops;
mod component;
mod dispatch;
mod internal;
mod math_traits;
mod promote;
mod region;
mod simd_grid;
mod unwrap;

/// Compile-time ISA dispatch for functions, `impl` blocks, traits, and modules.
///
/// Rewrites the annotated item so that every method/function body is wrapped in an
/// `#[inline(always)]` inner copy and then called through a per-backend
/// `#[target_feature(enable = "...")]` trampoline, selected at compile time by matching
/// on `<S as HasIsa>::ISA`, a const that is resolved when `S` is monomorphized.
///
/// # Syntax
///
/// ```rust,ignore
/// // `S` is the default SIMD type parameter name. Override it with a positional ident:
/// #[dispatch]
/// fn my_fn<S: HasIsa>(...) { ... }
///
/// // Explicit SIMD parameter name:
/// #[dispatch(V)]
/// fn my_fn<V: HasIsa>(...) { ... }
///
/// // Override the thermite crate path (needed when calling from inside thermite itself):
/// #[dispatch(thermite = "crate")]
/// fn my_fn<S: HasIsa>(...) { ... }
///
/// // Both together:
/// #[dispatch(V, thermite = "crate")]
/// fn my_fn<V: HasIsa>(...) { ... }
///
/// // Force every per-backend trampoline out of line:
/// #[dispatch(S, outline)]
/// fn my_fn<S: HasIsa>(...) { ... }
/// ```
///
/// # `outline`
///
/// Trampolines are `#[inline]` by default, so a trampoline whose features the caller
/// already has (always the baseline ISA, and every backend from a dispatched caller)
/// can inline into the caller and grow its stack frame. `outline` makes them
/// `#[inline(never)]`. Prefer it over `#[inline(never)]` on the function itself, which
/// outlines only the ISA `match` and costs dispatched callers a second call.
///
/// # Supported items
///
/// | Item | Effect |
/// |------|--------|
/// | `fn` | Wraps the body; the function gains per-backend trampolines. |
/// | `impl` block | Every method in the block is wrapped individually. |
/// | `trait` definition | Strips `#[skip_dispatch]` markers from trait methods (no-op otherwise). |
/// | `mod` | Recursively applies `#[dispatch]` to every `fn` and `impl` inside. |
///
/// # `#[skip_dispatch]`
///
/// Place `#[skip_dispatch]` on any individual `fn` or `impl` item (or on the
/// `impl` block itself) to opt it out of dispatch generation entirely.
///
/// # How it works
///
/// For a function `fn foo<S: HasIsa>(args...)`:
///
/// 1. The original body is moved into an `#[inline(always)]` copy named `foo`.
/// 2. For each backend a `#[target_feature(enable = "...")] unsafe fn __dispatch_<backend>`
///    is generated that calls `foo` under the appropriate CPU feature flags
///    (`#[inline]`, or `#[inline(never)]` with `outline`).
/// 3. The outer body becomes an `if const` chain on `<S as HasIsa>::ISA` that selects
///    the right trampoline. Only the taken arm is instantiated at monomorphization,
///    leaving no runtime branch.
///
/// `impl` blocks use a private helper trait to allow the trampolines to call back into
/// `Self` without recursion.
///
/// # Methods with receivers (`&self`, `&mut self`, `self`)
///
/// Applying `#[dispatch]` directly to a single method that has a receiver requires
/// supplying the **concrete implementing type** as the first attribute argument. This
/// is necessary because the macro only sees the method, not the surrounding `impl`
/// block, so it cannot infer `Self`. `impl Trait for Self` is not valid inside a
/// function body.
///
/// ```rust,ignore
/// impl MyType {
///     // OK: concrete type supplied explicitly.
///     #[dispatch(MyType)]
///     fn process(&self) { ... }
/// }
/// ```
///
/// The supplied ident is used both as the dispatch match type
/// (`<MyType as HasIsa>::ISA`) and as the impl target of the internal helper trait.
///
/// **Prefer annotating the whole `impl` block** when all (or most) methods need
/// dispatch. It avoids repeating the type name on every method:
///
/// ```rust,ignore
/// #[dispatch(Self)]          // `Self` is resolved correctly at the impl-block level
/// impl MyType {
///     fn process(&self) { ... }
///     #[skip_dispatch]       // opt individual methods out if needed
///     fn helper(&self) { ... }
/// }
/// ```
#[proc_macro_attribute]
pub fn dispatch(attr: proc_macro::TokenStream, item: proc_macro::TokenStream) -> proc_macro::TokenStream {
    dispatch::dispatch_inner(attr, item)
}

/// Runtime ISA-dispatched expression.
///
/// Comes in two forms:
///
/// - **Closure form**: wraps an arbitrary body in an `#[inline(always)]` inner function
///   generic over `S: Simd` (plus any caller-supplied extra generics), creates
///   `#[target_feature]`-annotated wrappers for each backend that has a complete
///   `Simd` implementation, then dispatches at runtime via `InstructionSet::get()`.
///   Every wrapper, the fallback included, is `#[inline(never)]`, so no branch
///   inlines into the caller's stack frame. The syntax is similar to closures, but
///   captures are done via arguments, and must be typed.
/// - **Call form**: runtime-dispatches a single call to a `#[dispatch]` function
///   without any closure-like syntax: `dispatch_dyn!(my_kernel(a, b))`. See
///   _"The call form"_ below.
///
/// **The fallback is the best compile-time baseline.** A backend whose features are
/// all enabled at compile time (`-C target-cpu`/`-C target-feature`, or the target's
/// defaults, such as SSE2 on x86_64) needs no runtime check, and nothing below it can
/// ever be selected. The highest such backend becomes the `_ =>` arm and the backends
/// below it, scalar included, are not instantiated at all. This is decided by `#[cfg]`
/// in the expansion, so it follows the calling crate's target flags, not the host's.
///
/// # The dispatch boundary hides the chosen backend
///
/// `dispatch_dyn!` picks the best available ISA at runtime and runs the body under it,
/// so the **outside world cannot know which backend was chosen**, and therefore cannot
/// mention its SIMD types. Concrete vector types like `Vector<<S as Simd>::f32x4>`,
/// `f32xN`, etc. depend on the generic `S`, which only exists _inside_ the body. The
/// per-backend `#[target_feature]` trampolines and the outer `match` arm aren't generic
/// over `S`, so a vector type in the parameter list or return type could not be named
/// at the call site.
///
/// In practice this means:
///
/// - **Parameters and return types must be ISA-agnostic.** Use scalar types
///   (`f32`, `i32`, `bool`), slices (`&[f32]`, `&mut [f32]`), owned containers
///   (`Vec<f32>`, `Box<[f32]>`), or any `Copy` / non-SIMD type. **Never** use
///   `f32x4`, `f32xN`, `Vector<S::f32x4>`, `Mask<S::f32x4>`, etc. in the macro's
///   signature.
/// - **All SIMD work happens inside the body.** Load from slices into vectors,
///   process, store back out. The body is where the SIMD rewriter and the generic
///   `S` are in scope. The macro signature is the I/O contract with the surrounding
///   scalar world.
///
/// # Syntax
///
/// ```rust,ignore
/// // Basic form, no explicit dispatch binding. Signature uses only ISA-agnostic types.
/// dispatch_dyn!(|data: &[f32]| -> f32 { /* SIMD work here */ });
///
/// // Explicit dispatch binding (recommended): `for<Ident>` names the backend type.
/// // Default bound is `Simd3`. `S` is in scope inside the body:
/// dispatch_dyn!(for<S> |data: &mut [f32]| {
///     let (head, mid, tail) = data.try_aligned_simd_iter_mut::<f32xN>();
///     for v in mid { *v = v.sin(); }
///     /* ... */
/// });
///
/// // Custom bound, to restrict or widen the set of usable Simd traits:
/// dispatch_dyn!(for<S: Simd> |data: &[f32]| -> f32 { /* ... */ });
/// dispatch_dyn!(for<S: Simd3 + MyCustomTrait> |data: &[f32]| { /* ... */ });
///
/// // With extra caller-provided generics and a where clause:
/// dispatch_dyn!(for<S> <T: Clone, const N: usize> |arg: T| -> T where T: Debug { arg });
///
/// // Override the thermite crate path (needed when calling from inside thermite itself):
/// dispatch_dyn!(thermite = "crate"; for<S> |data: &[f32]| -> f32 { /* ... */ });
/// ```
///
/// When `for<Ident>` is present, `Ident` is in scope inside `body` as a generic type
/// satisfying the stated bound (or `Simd3` by default). When omitted, no explicit
/// dispatch binding is in scope, so rely on the automatic SIMD type rewriting below.
///
/// Any extra generic parameters from `<...>` are assumed to be in scope at the macro call
/// site, and the macro passes them through as explicit turbofish arguments.
///
/// # The call form
///
/// When the work is already packaged as a `#[dispatch]` function, the closure form's
/// machinery is redundant: the callee carries its own per-backend `#[target_feature]`
/// trampolines internally, so all that's needed at the call site is the runtime
/// backend selection. The call form provides exactly that:
///
/// ```rust,ignore
/// #[dispatch(S)]
/// fn dot<S: Simd>(a: &[f32], b: &[f32]) -> f32 { /* ... */ }
///
/// // Bare form: the selected backend is injected as the callee's ONLY generic
/// // argument. Expands to (roughly):
/// //   match InstructionSet::get() {
/// //       InstructionSet::X86V3 => dot::<X86V3>(&a, &b),
/// //       /* ...one arm per backend... */
/// //       _ => dot::<X86V1>(&a, &b), // best compile-time baseline (Scalar without SSE2)
/// //   }
/// let r = dispatch_dyn!(dot(&a, &b));
///
/// // `for<Ident>` form: `Ident` marks where the backend type goes, so callees
/// // with extra generic parameters work too:
/// let r = dispatch_dyn!(for<S> dot::<S>(&a, &b));
/// let r = dispatch_dyn!(for<S> scale::<S, f32>(&a, factor));
///
/// // The `for<Ident>` form also dispatches METHOD calls on a receiver, when the
/// // method itself is generic over the backend (a `#[dispatch(S)] impl` block):
/// #[dispatch(S)]
/// impl Kernel {
///     fn run<S: Simd>(&self, data: &[f32]) -> f32 { /* ... */ }
/// }
/// let r = dispatch_dyn!(for<S> kernel.run::<S>(&data));
/// ```
///
/// Rules and caveats:
///
/// - **The bare form requires the SIMD parameter to be the callee's only generic
///   parameter** (partial turbofish is not allowed in Rust). For callees with extra
///   type/const parameters, and for method calls, use the `for<Ident>` form and
///   write the turbofish yourself.
/// - **Keep the call form to a single dispatched call** (free function or method).
///   Do all other work outside the macro (`dispatch_dyn!(dot(&a, &b)).sqrt()`, not
///   the other way around): any code inside the macro that isn't the `#[dispatch]`
///   callee is compiled without target features.
/// - **Arguments are ordinary expressions**, evaluated in the selected arm. Unlike the
///   closure form, no capture-by-name or reborrow rules apply. `dot(&data[..n])`
///   works directly.
/// - **The callee should be a `#[dispatch]` function.** The call form emits no
///   `#[target_feature]` wrappers of its own. Calling a plain generic function through
///   it is still correct, but the body will be compiled without target features
///   (i.e. at the baseline ISA, SSE2 on x86_64). Wrap arbitrary code in the closure form
///   instead.
/// - Trait bounds on the binder (`for<S: Bound>`) are rejected: the binder is replaced
///   by concrete backend types, so the callee's own bounds are what's checked.
/// - No automatic SIMD type rewriting is performed in the call form. `f32xN` etc. are
///   only rewritten inside closure-form bodies.
/// - The `thermite = "path";` prefix works the same as in the closure form.
///
/// # Automatic SIMD type rewriting
///
/// Before code generation the macro rewrites every **bare, unqualified** reference to a
/// known `Simd` associated-type name into its fully-qualified `Vector<S::...>` form.
/// For example, `f32x4` becomes `::thermite::Vector<S::f32x4>`.
///
/// The names that trigger rewriting are the `{element}x{lanes}` associated types of the
/// `Simd` family (see `simd_grid!`), such as `f32x4`, `u8x16`, `i32x3A` and `f64xN`.
///
/// The rewriting fires in all standard Rust type positions (annotations, return types,
/// generic arguments, `as` casts, trait bounds, `where` clauses, fn-pointer types) as
/// well as in **expression paths** such as `f32x4::splat(1.0)` or `f32x4::ZERO`, which
/// become `<::thermite::Vector<S::f32x4>>::splat(1.0)` and
/// `<::thermite::Vector<S::f32x4>>::ZERO` respectively.
///
/// **Explicit references are left untouched.** `S::f32x4`, `<S as Simd>::f32x4`, and
/// any multi-segment path (`my_mod::f32x4`) are not rewritten, so you can always opt
/// out by being explicit.
///
/// Macro invocations (`some_macro!(f32x4)`) are opaque to the rewriter and are also
/// left untouched.
///
/// # Argument forwarding and reborrow rules
///
/// The macro captures call-site locals **by name**: each parameter must correspond
/// to an in-scope binding of the same identifier. Forwarding to the per-backend
/// trampoline is type-driven, with different rules for slice DST parameters and
/// sized reference parameters:
///
/// | Declared parameter type | Emitted forwarding | What the caller may hold |
/// |---|---|---|
/// | `&[T]` / `&mut [T]` (slice DST)        | `&*ident` / `&mut *ident` | `Vec<T>`, `Box<[T]>`, `[T; N]`, `&[T]`, `&mut [T]`, any binding |
/// | `&str` / `&dyn Trait` (other DSTs)     | `&*ident` / `&mut *ident` | `String`, `Box<str>`, `Box<dyn Trait>`, `&str`, `&dyn Trait` |
/// | `&T` (sized, e.g. `&Vec<U>`, `&f64`)    | `&ident`                | the value itself, any binding, or a reference to it (deref-coerces) |
/// | `&mut T` (sized, e.g. `&mut Vec<U>`)   | `&mut ident`            | a `mut`-bound owned value **or** a `mut`-bound reference |
/// | anything else (by-value)               | `ident`                 | the value itself (moved) or a `Copy` primitive |
///
/// The slice-DST row uses `&*ident` rather than `&ident` so that `Vec<T>` / `Box<[T]>`
/// can be passed where `&[T]` is expected. Without that, the user would have to write
/// `&vec[..]` at the call site. For sized reference parameters the macro emits a plain
/// borrow because `&*ident` would invoke `Deref{,Mut}` and overshoot. For example, `&mut *vec`
/// where `vec: Vec<f64>` produces `&mut [f64]`, which does **not** match a `&mut Vec<f64>`
/// parameter.
///
/// ## Recommendations
///
/// 1. **Prefer slice / `str` parameters over wrapper types in the macro signature.**
///    `|data: &[f32]|` is more flexible than `|data: &Vec<f32>|`: it accepts owners,
///    boxed slices, and slice references uniformly, with no extra bindings. Only
///    use `&Vec<T>` / `&mut Vec<T>` when you need wrapper-specific methods
///    (e.g. `.push`, `.reserve`, `.clear`).
///
/// 2. **For a sized `&mut T` parameter, mark the caller's binding `mut`.** If the
///    caller is a function parameter, write `mut` in the signature:
///
///    ```rust,ignore
///    // Won't compile: `spectrum_buf` is not a `mut` binding, so the macro's
///    // `&mut spectrum_buf` is rejected.
///    fn render(spectrum_buf: &mut Vec<f64>) {
///        dispatch_dyn!(|spectrum_buf: &mut Vec<f64>| { spectrum_buf.push(1.0); });
///    }
///
///    // OK: one extra `mut` makes the binding itself mutable.
///    fn render(mut spectrum_buf: &mut Vec<f64>) {
///        dispatch_dyn!(|spectrum_buf: &mut Vec<f64>| { spectrum_buf.push(1.0); });
///    }
///    ```
///
///    Or, if you cannot change the signature, reborrow into a local first:
///
///    ```rust,ignore
///    fn render(spectrum_buf: &mut Vec<f64>) {
///        let spectrum_buf = &mut *spectrum_buf;
///        dispatch_dyn!(|spectrum_buf: &mut Vec<f64>| { spectrum_buf.push(1.0); });
///    }
///    ```
///
/// 3. **Owned by-value parameters move the caller's binding.** `|data: Vec<f32>|`
///    consumes the caller's `data`. Use a slice / reference parameter if you want
///    the caller to retain ownership.
///
/// 4. **SIMD types belong only in the body, never in the signature.** See
///    _"The dispatch boundary hides the chosen backend"_ above. Treat each
///    `dispatch_dyn!` invocation as a scalar-in / scalar-out island around a region
///    of SIMD work:
///
///    ```rust,ignore
///    // Pattern: load from slice, process with SIMD, store back to slice.
///    dispatch_dyn!(for<S> |xs: &[f32], out: &mut [f32]| {
///        let (head, mid, tail) = xs.try_aligned_simd_iter::<f32xN>();
///        let (oh,   om,  ot)   = out.try_aligned_simd_iter_mut::<f32xN>();
///        // ... SIMD body operates on f32xN<S> values ...
///    });
///    ```
///
///    If you need a vector value to escape the dispatch boundary, reduce it first
///    (`v.sum_elements()`, `v.max_element()`, `v.into_array()`) and return the scalar.
#[proc_macro]
pub fn dispatch_dyn(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    dispatch::dispatch_dyn_inner(input)
}

/// The `#[target_feature(enable = "...")]` string that `#[dispatch]` compiles the
/// given `InstructionSet` rung with, as a string literal: `target_features!(X86V3)`
/// is `"avx2,fma,popcnt,f16c,bmi1,bmi2,lzcnt,movbe,pclmulqdq"` with `x86v3_full`
/// (thermite's default) and `"avx2,fma,popcnt"` without it. The ISA
/// detector checks the CPU against this same string, so the two cannot drift.
#[proc_macro]
pub fn target_features(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    dispatch::target_features_inner(input.into()).into()
}

/// Derives `thermite::simd::HasIsa` by forwarding the `ISA` constant and the `Native`
/// backend type from a generic parameter.
///
/// By default the first type parameter is used as the source. Use `#[isa = S]` to pick a
/// different one. When the `thermite` crate is renamed, use `#[thermite = "other"]` to
/// refer to the correct crate name instead of the default external `::thermite` path.
///
/// # Example
/// ```ignore
/// #[derive(HasIsa)]
/// struct MyType<S: Simd, T> { ... }           // forwards from S
///
/// #[derive(HasIsa)]
/// #[isa = T]
/// struct MyType<S, T: Simd> { ... }           // forwards from T
///
/// // When the `thermite` crate is renamed to something else:
/// #[derive(HasIsa)]
/// #[thermite = "other"]
/// struct Inner<S: Simd> { ... }
/// ```
#[proc_macro_derive(HasIsa, attributes(isa, thermite))]
pub fn derive_has_isa(input: TokenStream) -> TokenStream {
    internal::derive_has_isa_inner(input)
}

/// Derives `thermite::vector::ComponentVector` for a composite vector struct: the bag of
/// every field's components, in field order.
///
/// Every field must be a `ComponentVector` (an array of `ComponentVector`s is one) with the
/// same `Component`. `PhantomData` fields, and any marked `#[component(skip)]`, are not
/// components: they are copied through and built with `Default`. Use `#[thermite("path")]`
/// when the `thermite` crate is renamed.
///
/// # Example
/// ```ignore
/// #[derive(Clone, Copy, ComponentVector, ErrorNorm)]
/// struct Dual<V, const N: usize> {
///     re: V,
///     dual: [V; N],
/// }
/// ```
#[proc_macro_derive(ComponentVector, attributes(component, thermite))]
pub fn derive_component_vector(input: TokenStream) -> TokenStream {
    component::derive_component_vector(syn::parse_macro_input!(input as syn::DeriveInput)).into()
}

/// Derives `thermite::math::ErrorNorm` field by field: the error measure of each field,
/// combined (`within` over all fields, the worst `error_ratio`, the `error_rms` over every
/// field's terms). A field type that overrides `ErrorNorm` keeps its measure inside the
/// composite. Needs `ComponentVector` too (usually derived alongside).
#[proc_macro_derive(ErrorNorm, attributes(component, thermite))]
pub fn derive_error_norm(input: TokenStream) -> TokenStream {
    component::derive_error_norm(syn::parse_macro_input!(input as syn::DeriveInput)).into()
}

/// Derives `thermite::math::scalar::Unwrap` field by field, for structs and enums.
///
/// `Unwrapped` is the same type with every type parameter `T` replaced by
/// `<T as Unwrap>::Unwrapped` (lifetimes and const parameters pass through), and each
/// field converts with its own `Unwrap`. Every type parameter gets a `T: Unwrap` bound.
///
/// - `PhantomData` fields are rebuilt fresh.
/// - `#[unwrap(skip)]` on a field moves it through unchanged; its type must not depend on
///   a type parameter.
/// - `#[unwrap(identity)]` on the type makes `Unwrapped = Self`, for types already built
///   in a vector type at both layers.
/// - `#[unwrap(bound = "...")]` replaces the default `T: Unwrap` bounds. Needed when the
///   type's own bounds must also hold for the unwrapped parameters.
/// - `#[thermite("path")]` when the `thermite` crate is renamed.
///
/// # Example
/// ```ignore
/// #[derive(Clone, Copy, Unwrap)]
/// struct Spring<V> {
///     omega: V,
///     zeta: V,
/// }
/// // impl<V: Unwrap> Unwrap for Spring<V> { type Unwrapped = Spring<V::Unwrapped>; .. }
/// ```
#[proc_macro_derive(Unwrap, attributes(unwrap, thermite))]
pub fn derive_unwrap(input: TokenStream) -> TokenStream {
    unwrap::derive_unwrap(syn::parse_macro_input!(input as syn::DeriveInput)).into()
}

/// Derives `thermite::into_vector::Promote` for a struct generic over its parameter storage
/// `S`: `Promoted<T>` is the struct with `S` replaced by `T`, each field converted by its type.
///
/// - `S` fields use `promote_value::<T>`, and `[S; K]` fields use `promote_array`.
/// - Other field types that mention `S` (a nested span or window): their own `Promote`.
/// - `PhantomData` is rebuilt; fields that mention no type parameter are cloned.
/// - `S` is the only type parameter, or the one named by `#[promote(storage = S)]`. It must be
///   unbounded on the struct. A field over another type parameter is an error: write the impl
///   by hand (adapters over whole windows do).
/// - `#[thermite("path")]` when the `thermite` crate is renamed.
///
/// # Example
/// ```ignore
/// #[derive(Clone, Copy, Promote)]
/// struct Tukey<S> {
///     span: Span<S>,
///     taper: S,
/// }
/// // impl<S: IntoVector<P>, P> Promote<P> for Tukey<S> { type Promoted<T> = Tukey<T>; .. }
/// ```
#[proc_macro_derive(Promote, attributes(promote, thermite))]
pub fn derive_promote(input: TokenStream) -> TokenStream {
    promote::derive_promote(syn::parse_macro_input!(input as syn::DeriveInput)).into()
}

/// `math_traits!`: generates the full math-trait family (policy + default
/// traits, dispatched blanket impls with trace region markers, and the
/// monolithic scalar aggregate) from real Rust trait declarations. Consumed
/// by `thermite` and `thermite-special`. See `math_traits.rs` for the
/// grammar. The region-marker machinery is emitted only when this crate's
/// `trace` feature is enabled (forwarded by `thermite/trace`).
#[proc_macro]
pub fn math_traits(input: TokenStream) -> TokenStream {
    math_traits::math_traits_inner(input)
}

/// `simd_grid!`: fills in the fixed-width `{element}x{lanes}` slots of thermite's `Simd` trait
/// family from the one grid table in `simd_grid.rs`. Accepts the trait or impl to fill, or one
/// of `aliases;`, `aliases for <backend>;`, `fixed_width;`.
#[doc(hidden)]
#[proc_macro]
pub fn simd_grid(input: TokenStream) -> TokenStream {
    simd_grid::simd_grid_inner(input)
}

/// Attribute form of [`simd_grid!`] for a backend's `impl Simd for X`: the impl writes out the
/// registers the backend implements, and every other slot is derived. Wider slots become an
/// `ArrayRegister` of the widest register written out below them, and the pointer-sized slots
/// alias the 32- or 64-bit integer slot.
#[doc(hidden)]
#[proc_macro_attribute]
pub fn simd_grid_impl(_attr: TokenStream, item: TokenStream) -> TokenStream {
    simd_grid::simd_grid_inner(item)
}

/// `coarse_ops!`: generates thermite-trace's `Op` enum and coarse recording
/// impls from the math surface `math_traits!` exports through the
/// `__math_surface!` callback chain. See `coarse_ops.rs` for the grammar.
#[doc(hidden)]
#[proc_macro]
pub fn coarse_ops(input: TokenStream) -> TokenStream {
    coarse_ops::coarse_ops_inner(input)
}

#[proc_macro_attribute]
pub fn register_trait(attr: TokenStream, item: TokenStream) -> TokenStream {
    internal::register_trait_inner(attr, item)
}

#[proc_macro_attribute]
pub fn double_pump_impl(attr: TokenStream, item: TokenStream) -> TokenStream {
    internal::double_pump_impl_inner(attr, item)
}

#[proc_macro_attribute]
pub fn array_impl(attr: TokenStream, item: TokenStream) -> TokenStream {
    internal::array_impl_inner(attr, item)
}

#[proc_macro_attribute]
pub fn reduced_impl(attr: TokenStream, item: TokenStream) -> TokenStream {
    internal::reduced_impl_inner(attr, item)
}

#[proc_macro_attribute]
pub fn inline_always(attr: TokenStream, item: TokenStream) -> TokenStream {
    internal::inline_always_inner(attr, item)
}

/// `thermite::no_panic`: appends a `# No Panics` section to the function's docs (and
/// rejects a `# Panics` section): one line linking thermite's README section, then
/// the optional reason string, `#[thermite::no_panic("..")]`. With the `no-panic` feature it also
/// applies the `no-panic` crate's attribute, so a reachable panic fails the link.
#[proc_macro_attribute]
pub fn no_panic(attr: TokenStream, item: TokenStream) -> TokenStream {
    internal::no_panic_inner(attr, item)
}

/// On an `impl` block or a trait: [`no_panic`] on every method that has a body,
/// except `const fn` and methods tagged `#[may_panic]` (the tags are removed). Takes
/// the path to the thermite crate, `::thermite` if omitted: `#[no_panic_all(crate)]`
/// inside thermite.
#[proc_macro_attribute]
pub fn no_panic_all(attr: TokenStream, item: TokenStream) -> TokenStream {
    internal::no_panic_all_inner(attr, item)
}

#[proc_macro_attribute]
pub fn vector_trait(attr: TokenStream, item: TokenStream) -> TokenStream {
    internal::vector_trait_inner(attr, item)
}

#[proc_macro_attribute]
pub fn vector_impl(attr: TokenStream, item: TokenStream) -> TokenStream {
    internal::vector_impl_inner(attr, item)
}
