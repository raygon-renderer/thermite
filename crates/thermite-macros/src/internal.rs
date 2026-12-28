use proc_macro::TokenStream;
use quote::{ToTokens, format_ident, quote, quote_spanned};
use syn::{
    Attribute, FnArg, GenericArgument, Ident, ImplItem, ItemImpl, ItemTrait, Pat, PathArguments, ReturnType, TraitItem,
    Type, parse_macro_input, parse_quote, parse_quote_spanned, punctuated::Punctuated, spanned::Spanned, token::Comma,
};

const MASKED: &str = "masked";
const CONDITIONAL: &str = "conditional";

/// Binary register ops `f(lhs, rhs)` where an all-zero `rhs` is the identity:
/// `f(lhs, ZERO) == lhs` on every lane.
///
/// Their `_c` variant needs no `blendv`. Zeroing `rhs` where the mask is false
/// already leaves `lhs` untouched there, so
///
/// ```ignore
/// f_c(mask, lhs, rhs) == f(lhs, rhs & from_mask(mask))
/// ```
///
/// an `and` plus the op, versus the op plus a select. Cheaper on every backend
/// (SSE2 emulates `blendv` with three instructions, and where `vblendvps` exists it
/// is still a longer-latency, more port-constrained uop than `vandps`). It also
/// keeps the mask off the result's critical path.
///
/// Gated on `HAS_EQUAL_SIZE_MASK` like the `_z` variants: the rewrite needs a
/// same-width all-ones/all-zeros mask register that `from_mask` can hand to
/// `bitand`.
///
/// Why each op qualifies:
///
/// - `bitxor`/`bitor`: `x ^ 0 == x`, `x | 0 == x`. Not `bitand`, whose identity
///   is all-ones rather than zero.
/// - `add`/`sub`: additive identity. `sub` is bit-exact everywhere (`-0.0 - 0.0`
///   is `-0.0`). `add` has one accepted deviation: `+0.0` is not the additive
///   identity under round-to-nearest, so a masked-off `-0.0` lane comes back
///   `+0.0` where `blendv` would preserve the sign. The hand-written `add_c`
///   overrides in the AVX2 float registers already make that trade.
/// - `saturating_add`/`saturating_sub`: saturation never triggers against zero.
/// - `abs_diff` (unsigned only): `(a -| 0) | (0 -| a) == a`.
/// - `addsub`: `a +/- 0.0` per alternating lane, with the same signed-zero deviation as
///   `add` on the lanes that add.
/// - `mul_sign`: `value ^ (NEG_ZERO & 0) == value`, bit-exactly.
///
/// Zero is not the identity for `mul`, `div`, `rem`, `mulhi`, `mullo`, `min`,
/// `max`, `avg`, `avg_floor`, `avg_ceil`, `mulhrs`, `copysign`
/// (`copysign(x, +0.0) == |x|`), or the FMA family (zeroing `rhs`/`acc` yields
/// `acc`/`lhs * rhs`, not `lhs`).
///
/// The maskable operand is not a `Storage<Self>` for the scalar- and
/// immediate-shift families, `scale`, `broadcastv`, and the `div_*` divider ops.
/// Variable shifts (`shlv`/`shrv`/`srav`) _are_ zero-identity, but take a
/// `Storage<Self::Unsigned>` and would need a cross-register mask cast.
const ZERO_IDENTITY_RHS: &[&str] = &[
    "bitxor",
    "bitor",
    "add",
    "sub",
    "saturating_add",
    "saturating_sub",
    "abs_diff",
    "addsub",
    "mul_sign",
];

/// True when `sig` is a binary `fn(Storage<Self>, Storage<Self>) -> Storage<Self>`
/// named in [`ZERO_IDENTITY_RHS`].
///
/// The shape check is what makes matching by name safe: a same-named method
/// elsewhere in the register hierarchy with a different signature (extra
/// operands, a non-`Storage<Self>` operand, const generics) falls back to
/// `blendv`.
fn zero_identity_rhs(sig: &syn::Signature) -> Option<&Ident> {
    if !ZERO_IDENTITY_RHS.contains(&sig.ident.to_string().as_str()) {
        return None;
    }

    // No const/type generics: the rewrite reasons about the op's algebra, which a
    // generic parameter can change (cf. `ternlog<IMM>`).
    if !sig.generics.params.is_empty() {
        return None;
    }

    if !is_self_storage(&sig.output) {
        return None;
    }

    let mut inputs = sig.inputs.iter();

    let (FnArg::Typed(lhs), FnArg::Typed(rhs), None) = (inputs.next()?, inputs.next()?, inputs.next()) else {
        return None;
    };

    if !is_self_storage_type(&lhs.ty) || !is_self_storage_type(&rhs.ty) {
        return None;
    }

    match &*rhs.pat {
        Pat::Ident(pi) => Some(&pi.ident),
        _ => None,
    }
}

/// Exactly `Storage<Self>`, excluding `Storage<Self::Unsigned>` and `Self::Element`.
fn is_self_storage_type(ty: &Type) -> bool {
    let Type::Path(tp) = ty else { return false };
    let Some(last) = tp.path.segments.last() else {
        return false;
    };

    last.ident == "Storage"
        && matches!(&last.arguments, PathArguments::AngleBracketed(args)
            if matches!(args.args.first(), Some(GenericArgument::Type(Type::Path(inner)))
                if inner.path.is_ident("Self")))
}

fn is_self_storage(ty: &ReturnType) -> bool {
    match ty {
        ReturnType::Type(_, ty) => is_self_storage_type(ty),
        ReturnType::Default => false,
    }
}

// --- Core Utilities ---

/// Remove `#[name]` if present, reporting whether it was there.
fn take_attribute(attrs: &mut Vec<Attribute>, name: &str) -> bool {
    let len = attrs.len();
    attrs.retain(|attr| !attr.path().is_ident(name));
    attrs.len() < len
}

/// The README section the `# No Panics` doc section links to.
const NO_PANIC_ANCHOR: &str = "panic-free-functions";

/// The thermite crate as an intra-doc link root: `crate` inside thermite.
fn doc_root(thermite: &syn::Path) -> &'static str {
    if thermite.is_ident("crate") { "crate" } else { "thermite" }
}

/// The `# No Panics` doc section for a marked function, appended after its own docs:
/// one line linking the README's section, then `reason` inline. `None` when the item
/// has no docs: a trait impl method without docs shows the trait's, and any doc
/// attribute would replace them. A `# Panics` section contradicts the mark, so it
/// becomes a compile error at that line. `root` is [`doc_root`]'s.
pub(crate) fn no_panic_doc(attrs: &[Attribute], root: &str, reason: Option<&str>) -> Option<Attribute> {
    let mut has_doc = false;
    for attr in attrs.iter().filter(|attr| attr.path().is_ident("doc")) {
        let syn::Meta::NameValue(nv) = &attr.meta else { continue };
        has_doc = true;
        if let syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(s), .. }) = &nv.value
            && s.value().lines().any(|line| line.trim() == "# Panics")
        {
            let msg = "a function marked `no_panic` cannot document `# Panics`: remove the \
                       section, or tag the function `#[may_panic]`";
            return Some(syn::parse_quote_spanned!(attr.span() => #[doc = ::core::compile_error!(#msg)]));
        }
    }
    if !has_doc {
        return None;
    }
    let mut text =
        format!("\n# No Panics\n\nChecked at link time with the [`no-panic` feature]({root}#{NO_PANIC_ANCHOR}).");
    if let Some(reason) = reason {
        text.push(' ');
        text.push_str(reason);
    }
    Some(parse_quote!(#[doc = #text]))
}

/// Removes `#[may_panic]`. For a method that takes the mark (it has a body, is not a
/// `const fn` and was not tagged), appends the `# No Panics` doc section and returns
/// the `no-panic` crate's attribute under the `no-panic` feature.
fn no_panic_mark(attrs: &mut Vec<Attribute>, sig: &syn::Signature, has_body: bool) -> Option<Attribute> {
    no_panic_mark_in(attrs, sig, has_body, &parse_quote!(crate))
}

/// [`no_panic_mark`] with the path to the thermite crate spelled by the caller.
fn no_panic_mark_in(
    attrs: &mut Vec<Attribute>,
    sig: &syn::Signature,
    has_body: bool,
    thermite: &syn::Path,
) -> Option<Attribute> {
    let may_panic = take_attribute(attrs, "may_panic");
    if may_panic || !has_body || sig.constness.is_some() {
        return None;
    }
    attrs.extend(no_panic_doc(attrs, doc_root(thermite), None));
    cfg!(feature = "no-panic").then(|| parse_quote!(#[#thermite::__no_panic_impl]))
}

/// `#[no_panic]` on one function: the `# No Panics` doc section (with the optional
/// reason string), and under the `no-panic` feature the `no-panic` crate's attribute.
pub fn no_panic_inner(attr: TokenStream, item: TokenStream) -> TokenStream {
    let reason = if attr.is_empty() {
        None
    } else {
        Some(parse_macro_input!(attr as syn::LitStr).value())
    };
    let mut f = parse_macro_input!(item as syn::ItemFn);
    // Inside thermite its re-exports are reached through `crate`.
    let thermite: syn::Path = if std::env::var("CARGO_CRATE_NAME").is_ok_and(|n| n == "thermite") {
        parse_quote!(crate)
    } else {
        parse_quote!(::thermite)
    };
    let doc = no_panic_doc(&f.attrs, doc_root(&thermite), reason.as_deref());
    f.attrs.extend(doc);
    if cfg!(feature = "no-panic") {
        f.attrs.push(parse_quote!(#[#thermite::__no_panic_impl]));
    }
    f.into_token_stream().into()
}

/// `#[no_panic_all]` on an `impl` block or a trait: every method with a body is marked
/// `#[no_panic]` under the `no-panic` feature, except `const fn` and those tagged
/// `#[may_panic]`. The argument is the path to the thermite crate (default `::thermite`).
pub fn no_panic_all_inner(attr: TokenStream, item: TokenStream) -> TokenStream {
    let thermite: syn::Path = if attr.is_empty() {
        parse_quote!(::thermite)
    } else {
        parse_macro_input!(attr as syn::Path)
    };

    match parse_macro_input!(item as syn::Item) {
        syn::Item::Impl(mut block) => {
            for item in &mut block.items {
                let ImplItem::Fn(method) = item else { continue };
                let mark = no_panic_mark_in(&mut method.attrs, &method.sig, true, &thermite);
                method.attrs.extend(mark);
            }
            block.into_token_stream().into()
        }
        syn::Item::Trait(mut def) => {
            for item in &mut def.items {
                let TraitItem::Fn(method) = item else { continue };
                let has_body = method.default.is_some();
                let mark = no_panic_mark_in(&mut method.attrs, &method.sig, has_body, &thermite);
                method.attrs.extend(mark);
            }
            def.into_token_stream().into()
        }
        other => syn::Error::new_spanned(other, "#[no_panic_all] goes on an `impl` block or a trait")
            .to_compile_error()
            .into(),
    }
}

/// The `#[doc]` attributes, to copy onto each generated variant.
fn get_doc_attrs(attrs: &[Attribute]) -> Vec<&Attribute> {
    attrs.iter().filter(|attr| attr.path().is_ident("doc")).collect()
}

/// Argument names to forward in the generated call. Panics on anything but a
/// plain identifier pattern.
fn extract_trait_arg_names(inputs: &Punctuated<FnArg, Comma>) -> impl Iterator<Item = &Ident> {
    inputs.iter().map(|arg| match arg {
        FnArg::Typed(pat_type) => match &*pat_type.pat {
            Pat::Ident(pat_ident) => &pat_ident.ident,
            _ => panic!("Macro only supports simple identifier arguments."),
        },
        FnArg::Receiver(_) => panic!("self receiver not supported."),
    })
}

#[rustfmt::skip]
fn skip_or_conditional_impl(method: &mut syn::ImplItemFn) -> (bool, bool) {
    let conditional = take_attribute(&mut method.attrs, CONDITIONAL);
    let skip = !(conditional || take_attribute(&mut method.attrs, MASKED)) || is_ineligible_return_type(&method.sig.output);
    (skip, conditional)
}

#[rustfmt::skip]
fn skip_or_conditional_trait(method: &mut syn::TraitItemFn) -> (bool, bool) {
    let conditional = take_attribute(&mut method.attrs, CONDITIONAL);
    let skip = !(conditional || take_attribute(&mut method.attrs, MASKED)) || is_ineligible_return_type(&method.sig.output);
    (skip, conditional)
}

/// The value of a `#[name = value]` or `#[name(value)]` attribute.
fn attr_value<T: syn::parse::Parse>(attr: &Attribute) -> syn::Result<T> {
    match &attr.meta {
        syn::Meta::NameValue(nv) => syn::parse2(nv.value.to_token_stream()),
        _ => attr.parse_args(),
    }
}

pub fn derive_has_isa_inner(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as syn::DeriveInput);

    let mut krate: Option<syn::Path> = None;
    let mut explicit_param: Option<Ident> = None;

    for attr in &input.attrs {
        let path = attr.path();

        if path.is_ident("thermite") {
            match attr_value::<syn::LitStr>(attr).and_then(|lit| lit.parse()) {
                Ok(path) => krate = Some(path),
                Err(e) => return e.to_compile_error().into(),
            }
        } else if path.is_ident("isa") {
            match attr_value::<Ident>(attr) {
                Ok(ident) => explicit_param = Some(ident),
                Err(e) => return e.to_compile_error().into(),
            }
        }
    }

    let krate: syn::Path = krate.unwrap_or_else(|| syn::parse_quote!(::thermite));

    // Resolve which type parameter to forward from.
    let isa_param: Ident = match explicit_param {
        Some(ident) => ident,
        None => {
            let first = input.generics.type_params().next();
            match first {
                Some(tp) => tp.ident.clone(),
                None => {
                    return syn::Error::new_spanned(
                        &input.ident,
                        "#[derive(HasIsa)] requires at least one type parameter, \
                         or an explicit `#[isa = S]` attribute",
                    )
                    .to_compile_error()
                    .into();
                }
            }
        }
    };

    let name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    quote! {
        unsafe impl #impl_generics #krate::simd::HasIsa for #name #ty_generics #where_clause {
            type Native = <#isa_param as #krate::simd::HasIsa>::Native;

            const ISA: #krate::isa::InstructionSet = <#isa_param as #krate::simd::HasIsa>::ISA;
        }
    }
    .into()
}

pub fn register_trait_inner(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut trait_def = parse_macro_input!(item as ItemTrait);
    let mut new_items: Vec<TraitItem> = Vec::new();

    for item in &mut trait_def.items {
        let TraitItem::Fn(method) = item else { continue };

        if method.default.is_some() {
            method.attrs.push(parse_quote!(#[inline(always)]));
        }

        let (skip, with_conditional) = skip_or_conditional_trait(method);

        if skip {
            continue;
        }

        let name = &method.sig.ident;
        let arg_names: Vec<_> = extract_trait_arg_names(&method.sig.inputs).collect();
        let (_, ty_gen, _) = method.sig.generics.split_for_impl();
        let turbo = ty_gen.as_turbofish();
        let doc = get_doc_attrs(&method.attrs);
        let safety = &method.sig.safety;

        // Shared by every variant. The unsafe block is redundant inside an unsafe
        // fn, but clippy complains without it.
        let call = quote_spanned! { name.span() =>
            #safety { Self::#name #turbo(#(#arg_names),*) }
        };

        if with_conditional {
            // --- Conditional (_c) variant ---
            let mut sig_c = method.sig.clone();
            sig_c.ident = format_ident!("{}_c", name);

            let Some(this) = get_first_arg_name(&sig_c.inputs).cloned() else {
                panic!("Expected at least one argument for conditional method.");
            };

            // Where `f(lhs, ZERO) == lhs`, mask the operand instead of selecting
            // the result: `and` + the op beats the op + `blendv`. See
            // `ZERO_IDENTITY_RHS`.
            let zero_identity_rhs = zero_identity_rhs(&method.sig).cloned();

            sig_c.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));

            let blendv = quote_spanned! { name.span() => Self::blendv(mask, #this, #call) };

            let body = match zero_identity_rhs {
                // Same `HAS_EQUAL_SIZE_MASK` gate as the `_z` variant below:
                // `from_mask` has to produce an all-ones/all-zeros register.
                Some(rhs) => quote_spanned! { name.span() =>
                    if const { <Self as CoreRegister>::HAS_EQUAL_SIZE_MASK } {
                        #safety {
                            Self::#name(#this, Self::bitand(<Self as CoreRegister>::from_mask(mask), #rhs))
                        }
                    } else {
                        #blendv
                    }
                },
                None => blendv,
            };

            let m_doc = format!("Computes [`{name}`](Self::{name}) when `mask` is true, returns `{this}` where false.");
            new_items.push(TraitItem::Fn(parse_quote_spanned! { sig_c.span() =>
                #(#doc)* #[doc = #m_doc] #[inline(always)] #[allow(unused)] #sig_c {
                    #body
                }
            }));
        }

        // --- Masked (_m) variant ---
        let mut sig_m = method.sig.clone();
        let m_name = format_ident!("{}_m", name);

        sig_m.ident = m_name.clone();
        sig_m.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));
        sig_m.inputs.insert(0, parse_quote!(src: Storage<Self>));

        let m_doc = format!("Merges [`{name}`](Self::{name}) with `src` using `mask`.");
        new_items.push(TraitItem::Fn(parse_quote_spanned! { sig_m.span() =>
            #(#doc)* #[doc = #m_doc] #[inline(always)] #[allow(unused)] #sig_m {
                Self::blendv(mask, src, #call)
            }
        }));

        // --- Zeroed (_z) variant ---
        // Defaults to `_m` with EMPTY rather than to the base op: `_m` may have a
        // better default on older platforms.
        let mut sig_z = method.sig.clone();
        sig_z.ident = format_ident!("{}_z", name);
        sig_z.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));

        let z_doc = format!("Computes [`{name}`](Self::{name}) masked (zeroed where mask is false).");
        new_items.push(TraitItem::Fn(parse_quote_spanned! { sig_z.span() =>
            #(#doc)* #[doc = #z_doc] #[inline(always)] #[allow(unused)] #sig_z {
                if const { <Self as CoreRegister>::HAS_EQUAL_SIZE_MASK } {
                    Self::bitand(<Self as CoreRegister>::from_mask(mask), #safety { #call })
                } else {
                    #safety { Self::#m_name #turbo (Self::EMPTY, mask, #(#arg_names),*) }
                }
            }
        }));
    }

    trait_def.items.extend(new_items);
    trait_def.into_token_stream().into()
}

pub fn double_pump_impl_inner(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut impl_block = parse_macro_input!(item as ItemImpl);
    let reg_ty = match extract_inner_generic(&impl_block.self_ty) {
        Some(ty) => ty,
        None => {
            return syn::Error::new_spanned(&impl_block.self_ty, "Expected DoublePumpRegister<R>")
                .to_compile_error()
                .into();
        }
    };

    let mut new_items = Vec::new();

    for item in &mut impl_block.items {
        // we only care about functions
        let ImplItem::Fn(method) = item else { continue };

        let (skip, with_conditional) = skip_or_conditional_impl(method);

        let name = &method.sig.ident;
        let safety = &method.sig.safety;
        let (_, ty_gen, _) = method.sig.generics.split_for_impl();
        let turbo = ty_gen.as_turbofish();

        // always mark as #[inline(always)], even if there is a custom body
        method.attrs.push(parse_quote!(#[inline(always)]));

        // Generate base body if empty
        if method.block.stmts.is_empty() {
            let (args_0, args_1) = split_args_for_dp_call(&method.sig.inputs);

            method.block = parse_quote!({
                #safety { DoublePumpRegister(
                    #reg_ty::#name #turbo(#args_0),
                    #reg_ty::#name #turbo(#args_1)
                ) }
            });
        }

        if !skip {
            let doc = get_doc_attrs(&method.attrs);

            if with_conditional {
                // --- Generate _c ---
                let mut sig_c = method.sig.clone();
                sig_c.ident = format_ident!("{}_c", name);
                sig_c.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));

                let (c0, c1) = split_args_for_dp_call(&sig_c.inputs);
                let c_name = &sig_c.ident;

                new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_c.span() =>
                    #(#doc)* #[inline(always)] #[allow(unused)] #sig_c {
                        #safety { DoublePumpRegister(
                            #reg_ty::#c_name #turbo(#c0),
                            #reg_ty::#c_name #turbo(#c1)
                        ) }
                    }
                }));
            }

            // --- Generate _m ---
            let mut sig_m = method.sig.clone();
            sig_m.ident = format_ident!("{}_m", name);
            sig_m.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));
            sig_m.inputs.insert(0, parse_quote!(src: Storage<Self>));

            let (m0, m1) = split_args_for_dp_call(&sig_m.inputs);
            let m_name = &sig_m.ident;

            new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_m.span() =>
                #(#doc)* #[inline(always)] #[allow(unused)] #sig_m {
                    #safety { DoublePumpRegister(
                        #reg_ty::#m_name #turbo(#m0),
                        #reg_ty::#m_name #turbo(#m1)
                    ) }
                }
            }));

            // --- Generate _z ---
            let mut sig_z = method.sig.clone();
            sig_z.ident = format_ident!("{}_z", name);
            sig_z.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));

            let (z0, z1) = split_args_for_dp_call(&sig_z.inputs);
            let z_name = &sig_z.ident;

            new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_z.span() =>
                #(#doc)* #[inline(always)] #[allow(unused)] #sig_z {
                    #safety { DoublePumpRegister(
                        #reg_ty::#z_name #turbo(#z0),
                        #reg_ty::#z_name #turbo(#z1)
                    ) }
                }
            }));
        }
    }

    impl_block.items.extend(new_items);
    impl_block.into_token_stream().into()
}

pub fn array_impl_inner(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut impl_block = parse_macro_input!(item as ItemImpl);
    let reg_ty = match extract_inner_generic(&impl_block.self_ty) {
        Some(ty) => ty,
        None => {
            return syn::Error::new_spanned(&impl_block.self_ty, "Expected ArrayRegister<R, N>")
                .to_compile_error()
                .into();
        }
    };

    let mut new_items = Vec::new();

    for item in &mut impl_block.items {
        let ImplItem::Fn(method) = item else { continue };

        let (skip, with_conditional) = skip_or_conditional_impl(method);

        let name = &method.sig.ident;
        let safety = &method.sig.safety;
        let (_, ty_gen, _) = method.sig.generics.split_for_impl();
        let turbo = ty_gen.as_turbofish();

        // always mark as #[inline(always)], even if there is a custom body
        method.attrs.push(parse_quote!(#[inline(always)]));

        let make_body = |sig: &syn::Signature, target_name: &Ident| -> proc_macro2::TokenStream {
            let num_inputs = sig.inputs.len();
            let mut arrays = Vec::with_capacity(num_inputs);
            let mut closure_params = Vec::with_capacity(num_inputs);
            let mut call_args = Vec::with_capacity(num_inputs);

            for input in &sig.inputs {
                if let FnArg::Typed(pt) = input {
                    let Pat::Ident(pi) = &*pt.pat else { continue };
                    let arg_name = &pi.ident;

                    if is_splittable(&pt.ty) {
                        arrays.push(quote!(#arg_name.0));
                        let reg_name = format_ident!("{}_reg", arg_name);
                        closure_params.push(reg_name.clone());
                        call_args.push(reg_name.to_token_stream());
                    } else {
                        call_args.push(arg_name.to_token_stream());
                    }
                }
            }

            let call = quote_spanned! { target_name.span() =>
                #safety { #reg_ty::#target_name #turbo(#(#call_args),*) }
            };

            match arrays.len() {
                0 => quote!({ ArrayRegister(#call) }),
                n => {
                    let array_zip = format_ident!("array_zip{n}");

                    quote!({
                       ArrayRegister(#array_zip(#(#arrays),*, #[inline(always)] |#(#closure_params),*| #call))
                    })
                }
            }
        };

        // Generate base body if empty
        if method.block.stmts.is_empty() {
            let body = make_body(&method.sig, name);
            method.block = parse_quote!( #body );
        }

        if !skip {
            let doc = get_doc_attrs(&method.attrs);

            if with_conditional {
                // --- Generate _c ---
                let mut sig_c = method.sig.clone();
                sig_c.ident = format_ident!("{}_c", name);
                sig_c.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));

                let c_name = &sig_c.ident;
                let body = make_body(&sig_c, c_name);

                new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_c.span() =>
                    #(#doc)* #[inline(always)] #[allow(unused)] #sig_c #body
                }));
            }

            // --- Generate _m ---
            let mut sig_m = method.sig.clone();
            sig_m.ident = format_ident!("{}_m", name);
            sig_m.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));
            sig_m.inputs.insert(0, parse_quote!(src: Storage<Self>));

            let m_name = &sig_m.ident;
            let body = make_body(&sig_m, m_name);

            new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_m.span() =>
                #(#doc)* #[inline(always)] #[allow(unused)] #sig_m #body
            }));

            // --- Generate _z ---
            let mut sig_z = method.sig.clone();
            sig_z.ident = format_ident!("{}_z", name);
            sig_z.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));

            let z_name = &sig_z.ident;
            let body = make_body(&sig_z, z_name);

            new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_z.span() =>
                #(#doc)* #[inline(always)] #[allow(unused)] #sig_z #body
            }));
        }
    }

    impl_block.items.extend(new_items);
    impl_block.into_token_stream().into()
}

pub fn reduced_impl_inner(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut impl_block = parse_macro_input!(item as ItemImpl);
    let reg_ty = match extract_inner_generic(&impl_block.self_ty) {
        Some(ty) => ty,
        None => {
            return syn::Error::new_spanned(&impl_block.self_ty, "Expected ReducedRegister<R>")
                .to_compile_error()
                .into();
        }
    };

    let mut new_items = Vec::new();

    for item in &mut impl_block.items {
        // we only care about functions
        let ImplItem::Fn(method) = item else { continue };

        let (skip, with_conditional) = skip_or_conditional_impl(method);

        let name = &method.sig.ident;
        let safety = &method.sig.safety;
        let (_, ty_gen, _) = method.sig.generics.split_for_impl();
        let turbo = ty_gen.as_turbofish();

        // always mark as #[inline(always)], even if there is a custom body
        method.attrs.push(parse_quote!(#[inline(always)]));

        // Generate base body if empty
        if method.block.stmts.is_empty() {
            let args = args_for_reduced_call(&method.sig.inputs);

            method.block = parse_quote!({
                #safety { ReducedRegister( #reg_ty::#name #turbo(#args), PhantomData ) }
            });
        }

        if !skip {
            let doc = get_doc_attrs(&method.attrs);

            if with_conditional {
                // --- Generate _c ---
                let mut sig_c = method.sig.clone();
                sig_c.ident = format_ident!("{}_c", name);
                sig_c.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));

                let args = args_for_reduced_call(&sig_c.inputs);
                let c_name = &sig_c.ident;

                new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_c.span() =>
                    #(#doc)* #[inline(always)] #[allow(unused)] #sig_c {
                        #safety { ReducedRegister( #reg_ty::#c_name #turbo(#args), PhantomData ) }
                    }
                }));
            }

            // --- Generate _m ---
            let mut sig_m = method.sig.clone();
            sig_m.ident = format_ident!("{}_m", name);
            sig_m.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));
            sig_m.inputs.insert(0, parse_quote!(src: Storage<Self>));

            let args = args_for_reduced_call(&sig_m.inputs);
            let m_name = &sig_m.ident;

            new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_m.span() =>
                #(#doc)* #[inline(always)] #[allow(unused)] #sig_m {
                    #safety { ReducedRegister( #reg_ty::#m_name #turbo(#args), PhantomData ) }
                }
            }));

            // --- Generate _z ---
            let mut sig_z = method.sig.clone();
            sig_z.ident = format_ident!("{}_z", name);
            sig_z.inputs.insert(0, parse_quote!(mask: Storage<Self::Mask>));

            let args = args_for_reduced_call(&sig_z.inputs);
            let z_name = &sig_z.ident;

            new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_z.span() =>
                #(#doc)* #[inline(always)] #[allow(unused)] #sig_z {
                    #safety { ReducedRegister( #reg_ty::#z_name #turbo(#args), PhantomData ) }
                }
            }));
        }
    }

    impl_block.items.extend(new_items);
    impl_block.into_token_stream().into()
}

pub fn inline_always_inner(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut impl_block = parse_macro_input!(item as ItemImpl);

    let inline_always: syn::Attribute = parse_quote!(#[inline(always)]);

    for item in &mut impl_block.items {
        let ImplItem::Fn(method) = item else { continue };
        method.attrs.push(inline_always.clone());
    }

    impl_block.into_token_stream().into()
}

pub fn vector_trait_inner(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut trait_def = parse_macro_input!(item as ItemTrait);
    let mut new_items: Vec<TraitItem> = Vec::new();

    for item in &mut trait_def.items {
        // we only care about functions
        let TraitItem::Fn(method) = item else { continue };

        let has_body = method.default.is_some();
        let no_panic = no_panic_mark(&mut method.attrs, &method.sig, has_body);
        if has_body {
            method.attrs.push(parse_quote!(#[inline(always)]));
            method.attrs.extend(no_panic);
        }

        let (skip, conditional) = skip_or_conditional_trait(method);

        if skip {
            continue;
        }

        let name = &method.sig.ident;

        let doc = get_doc_attrs(&method.attrs);

        // New arguments go after the self receiver, so 1 if there is one, else 0.
        let insert_idx = method
            .sig
            .inputs
            .first()
            .map(|arg| matches!(arg, FnArg::Receiver(_)))
            .unwrap_or(false) as usize;

        if conditional {
            // --- Conditional (_c) variant ---
            let mut sig_c = method.sig.clone();
            sig_c.ident = format_ident!("{}_c", name);
            sig_c.inputs.insert(insert_idx, parse_quote!(mask: Self::Mask));

            let m_doc = format!("Computes [`{name}`](Self::{name}) when `mask` is true, returns `self` where false.");
            new_items.push(TraitItem::Fn(
                parse_quote_spanned! { sig_c.span() => #(#doc)* #[doc = #m_doc] #sig_c; },
            ));
        }

        // --- Masked (_m) variant ---
        // signature: fn method_m(self, src: Storage<Self>, mask: Storage<Self::Mask>, ...)
        let mut sig_m = method.sig.clone();
        sig_m.ident = format_ident!("{}_m", name);
        sig_m.inputs.insert(insert_idx, parse_quote!(mask: Self::Mask));
        sig_m.inputs.insert(insert_idx, parse_quote!(src: Self));

        let m_doc = format!("Merges [`{name}`](Self::{name}) with `src` using `mask`.");
        new_items.push(TraitItem::Fn(
            parse_quote_spanned! { sig_m.span() => #(#doc)* #[doc = #m_doc] #sig_m; },
        ));

        // --- Zeroed (_z) variant ---
        // signature: fn method_z(self, mask: Storage<Self::Mask>, ...)
        let mut sig_z = method.sig.clone();
        sig_z.ident = format_ident!("{}_z", name);
        sig_z.inputs.insert(insert_idx, parse_quote!(mask: Self::Mask));

        let z_doc = format!("Computes [`{name}`](Self::{name}) masked (zeroed where mask is false).");
        new_items.push(TraitItem::Fn(
            parse_quote_spanned! { sig_z.span() => #(#doc)* #[doc = #z_doc] #sig_z; },
        ));
    }

    trait_def.items.extend(new_items);
    trait_def.into_token_stream().into()
}

pub fn vector_impl_inner(_attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut impl_block = parse_macro_input!(item as ItemImpl);
    let reg_ty = match extract_inner_generic(&impl_block.self_ty) {
        Some(ty) => ty,
        None => {
            return syn::Error::new_spanned(&impl_block.self_ty, "Expected Vector<R>")
                .to_compile_error()
                .into();
        }
    };

    let mut new_items = Vec::new();

    for item in &mut impl_block.items {
        let ImplItem::Fn(method) = item else { continue };

        let (skip, with_conditional) = skip_or_conditional_impl(method);

        let name = &method.sig.ident;
        let safety = &method.sig.safety;
        let (_, ty_gen, _) = method.sig.generics.split_for_impl();
        let turbo = ty_gen.as_turbofish();

        // always mark as #[inline(always)], even if there is a custom body
        method.attrs.push(parse_quote!(#[inline(always)]));
        let no_panic = no_panic_mark(&mut method.attrs, &method.sig, true);
        method.attrs.extend(no_panic.clone());

        if method.block.stmts.is_empty() {
            let args = args_for_vector_call(&method.sig.inputs);

            method.block = parse_quote_spanned!(method.span() => {
                Vector(#safety { #reg_ty::#name #turbo(#args) })
            });
        }

        if skip {
            continue;
        }

        let doc = get_doc_attrs(&method.attrs);

        let insert_idx = method
            .sig
            .inputs
            .first()
            .map(|arg| matches!(arg, FnArg::Receiver(_)))
            .unwrap_or(false) as usize;

        if with_conditional {
            // --- Generate _c ---
            let mut sig_c = method.sig.clone();
            sig_c.ident = format_ident!("{}_c", name);

            let args = args_for_vector_call(&sig_c.inputs);

            sig_c.inputs.insert(insert_idx, parse_quote!(mask: Mask<#reg_ty>));

            let c_name = &sig_c.ident;

            new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_c.span() =>
                #(#doc)* #[inline(always)] #no_panic #[allow(unused)] #sig_c {
                    Vector(#safety { #reg_ty::#c_name #turbo(mask.0, #args) })
                }
            }));
        }

        // --- Generate _m ---
        let mut sig_m = method.sig.clone();
        sig_m.ident = format_ident!("{}_m", name);

        let args = args_for_vector_call(&sig_m.inputs);

        sig_m.inputs.insert(insert_idx, parse_quote!(mask: Mask<#reg_ty>));
        sig_m.inputs.insert(insert_idx, parse_quote!(src: Self));

        let m_name = &sig_m.ident;

        new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_m.span() =>
            #(#doc)* #[inline(always)] #no_panic #[allow(unused)] #sig_m {
                Vector(#safety { #reg_ty::#m_name #turbo(src.0, mask.0, #args) })
            }
        }));

        // --- Generate _z ---
        let mut sig_z = method.sig.clone();
        sig_z.ident = format_ident!("{}_z", name);

        let args = args_for_vector_call(&sig_z.inputs);

        sig_z.inputs.insert(insert_idx, parse_quote!(mask: Mask<#reg_ty>));

        let z_name = &sig_z.ident;

        new_items.push(ImplItem::Fn(parse_quote_spanned! { sig_z.span() =>
            #(#doc)* #[inline(always)] #no_panic #[allow(unused)] #sig_z {
                Vector(#safety { #reg_ty::#z_name #turbo(mask.0, #args) })
            }
        }));
    }

    impl_block.items.extend(new_items);
    impl_block.into_token_stream().into()
}

// --- Private Helpers ---

fn extract_inner_generic(ty: &Type) -> Option<Type> {
    if let Type::Path(tp) = ty
        && let Some(segment) = tp.path.segments.last()
        && let PathArguments::AngleBracketed(args) = &segment.arguments
        && let Some(GenericArgument::Type(inner)) = args.args.first()
    {
        return Some(inner.clone());
    }

    None
}

#[rustfmt::skip]
fn is_splittable(ty: &Type) -> bool {
    let tp = match ty {
        Type::Path(tp) => tp,
        Type::Reference(r) => return is_splittable(&r.elem),
        _ => return false,
    };

    tp.path.is_ident("Self") || tp.path.segments.last()
        .is_some_and(|s| s.ident == "Storage" || s.ident == "DoublePumpRegister" || s.ident == "ReducedRegister" || s.ident == "Self")
}

#[rustfmt::skip]
fn is_vectorlike_type(ty: &Type) -> bool {
    let tp = match ty {
        Type::Path(tp) => tp,
        Type::Reference(r) => return is_vectorlike_type(&r.elem),
        _ => return false,
    };

    // Allow `Self::*`
    if tp.path.segments.first().is_some_and(|s| s.ident == "Self") {
        // Unless it's `Self::Element`
        if let Some(second) = tp.path.segments.get(1) && second.ident == "Element" {
            return false;
        }

        return true;
    }

    // Allow `Self`, `Vector`, `Mask`
    tp.path.is_ident("Self") || tp.path.segments.last().is_some_and(|s| s.ident == "Vector" || s.ident == "Mask")
}

fn is_ineligible_return_type(ty: &ReturnType) -> bool {
    match ty {
        ReturnType::Type(_, ty) => is_ineligible_type(ty),
        ReturnType::Default => true,
    }
}

fn is_ineligible_type(ty: &Type) -> bool {
    let tp = match ty {
        Type::Path(tp) => tp,
        Type::Reference(r) => return is_ineligible_type(&r.elem),
        _ => return false,
    };

    let Some(last) = tp.path.segments.last() else {
        return false;
    };

    if last.ident == "Element" {
        return true;
    }

    // `Storage<Self::Something>`
    if last.ident == "Storage"
        && let PathArguments::AngleBracketed(args) = &last.arguments
        && let Some(GenericArgument::Type(inner)) = args.args.first()
        && let Type::Path(inner_tp) = inner
        && let Some(inner_first) = inner_tp.path.segments.first()
        && inner_first.ident == "Self"
        && inner_tp.path.segments.len() > 1
    {
        return true;
    }

    false
}

fn split_args_for_dp_call(inputs: &Punctuated<FnArg, Comma>) -> (proc_macro2::TokenStream, proc_macro2::TokenStream) {
    let mut a0 = Vec::new();
    let mut a1 = Vec::new();

    for input in inputs {
        if let FnArg::Typed(pt) = input {
            let Pat::Ident(pi) = &*pt.pat else { continue };

            let name = &pi.ident;

            if is_splittable(&pt.ty) {
                a0.push(quote!(#name.0));
                a1.push(quote!(#name.1));
            } else {
                let name = name.to_token_stream();
                a0.push(name.clone());
                a1.push(name);
            }
        }
    }

    (quote!(#(#a0),*), quote!(#(#a1),*))
}

fn args_for_reduced_call(inputs: &Punctuated<FnArg, Comma>) -> proc_macro2::TokenStream {
    let args = inputs.iter().filter_map(|input| match input {
        FnArg::Receiver(r) => Some(quote_spanned!(r.span() => self.0)),
        FnArg::Typed(pt) => {
            let Pat::Ident(pi) = &*pt.pat else {
                return None;
            };

            let name = &pi.ident;

            Some(if is_splittable(&pt.ty) {
                quote!(#name.0)
            } else {
                name.to_token_stream()
            })
        }
    });

    quote!(#(#args),*)
}

fn args_for_vector_call(inputs: &Punctuated<FnArg, Comma>) -> proc_macro2::TokenStream {
    let args = inputs.iter().filter_map(|input| match input {
        FnArg::Receiver(r) => Some(quote_spanned!(r.span() => self.0)),
        FnArg::Typed(pt) => {
            let Pat::Ident(pi) = &*pt.pat else {
                return None;
            };

            let name = &pi.ident;

            Some(if is_vectorlike_type(&pt.ty) {
                quote!(#name.0)
            } else {
                name.to_token_stream()
            })
        }
    });

    quote!(#(#args),*)
}

fn get_first_arg_name(inputs: &Punctuated<FnArg, Comma>) -> Option<&Ident> {
    for input in inputs {
        if let FnArg::Typed(pt) = input {
            let Pat::Ident(pi) = &*pt.pat else { continue };

            return Some(&pi.ident);
        }
    }

    None
}
