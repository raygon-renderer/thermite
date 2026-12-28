use proc_macro2::{Group, TokenStream, TokenTree};
use quote::{ToTokens, quote};

use syn::{
    Attribute, Expr, ExprCall, ExprPath, FnArg, GenericParam, Ident, ImplItem, Item, ItemFn, ItemImpl, ItemMod,
    ItemTrait, Pat, Path, PathArguments, PathSegment, QSelf, ReceiverKind, ReturnType, Signature, Token, TraitItem,
    Type, TypeParamBound, WherePredicate,
    parse::{Parse, ParseStream, Parser as _},
    punctuated::Punctuated,
    visit_mut::VisitMut,
};

const SKIP_DISPATCH: &str = "skip_dispatch";

/// Describes a single dispatch backend used by both `#[dispatch]` and `dispatch_dyn!`.
struct Backend {
    /// Name of the corresponding `InstructionSet` variant (e.g. `"X86V3"`).
    isa: &'static str,

    /// Comma-separated CPU feature string passed to `#[target_feature(enable = "...")]`.
    /// Empty string means no additional target features are required (e.g. scalar).
    target_feature: &'static str,

    /// Thermite-crate-relative path to the concrete type that implements `Simd` for
    /// this backend (e.g. `"backend::x86_v3::X86V3"`).
    ///
    /// `None` when the backend does not yet have a complete, runtime-dispatchable `Simd`
    /// implementation (currently only SPIR-V). Such backends are skipped by `dispatch_dyn!` and
    /// their hardware falls through to the `_ =>` fallback rung.
    simd_type: Option<&'static str>,
}

/// Target features for the x86-v3 (AVX2 + FMA) backend.
///
/// With `x86v3_full`, the whole x86-64-v3 level (F16C, BMI1, BMI2, LZCNT, MOVBE on top
/// of AVX2 and FMA) plus PCLMULQDQ. Every AVX2 CPU has all of them. Runtime
/// detection still checks each name, so a hypervisor that masks one off falls back
/// to x86-v2.
/// Without it, base AVX2 + FMA (with the x86-v2 set they imply).
#[cfg(feature = "x86")]
const X86V3_TARGET_FEATURE: &str = cfg_select! {
    feature = "x86v3_full" => "avx2,fma,popcnt,f16c,bmi1,bmi2,lzcnt,movbe,pclmulqdq",
    _ => "avx2,fma,popcnt",
};

/// Target features for the x86-v2 backend: the SSE3 / SSSE3 / SSE4.1 / SSE4.2 and
/// POPCNT set (`addsubpd`, `pshufb`, `blendpd`, `popcnt`, ...). `sse4.2` implies the SSE
/// levels below it; they are listed so the string reads as the level it targets.
#[cfg(feature = "x86")]
const X86V2_TARGET_FEATURE: &str = "sse3,ssse3,sse4.1,sse4.2,popcnt";

/// Target features for the x86-v4 (AVX-512) backend, per compiled tier. Kept in
/// lockstep BY HAND with the `Avx512Features` consts in `backend::x86_v4`: a
/// const being `true` there does not make an intrinsic callable here. Every tier
/// includes the full v3 set (as with `x86v3_full`) plus `pclmulqdq` (the u64x2
/// Morton path uses the legacy `_mm_clmulepi64_si128`). The opmask interleave needs
/// `bmi2` for `pdep`.
#[cfg(all(feature = "x86", feature = "avx512-tier1"))]
const X86V4_TARGET_FEATURE: &str = cfg_select! {
    feature = "avx512-tier3" => "avx2,fma,popcnt,f16c,bmi1,bmi2,lzcnt,movbe,pclmulqdq,avx512f,avx512cd,avx512vl,avx512bw,avx512dq,avx512vbmi,avx512vbmi2,avx512vnni,avx512bitalg,avx512vpopcntdq,avx512ifma,gfni,vaes,vpclmulqdq,avx512bf16",
    feature = "avx512-tier2" => "avx2,fma,popcnt,f16c,bmi1,bmi2,lzcnt,movbe,pclmulqdq,avx512f,avx512cd,avx512vl,avx512bw,avx512dq,avx512vbmi,avx512vbmi2,avx512vnni,avx512bitalg,avx512vpopcntdq,avx512ifma,gfni,vaes,vpclmulqdq",
    _ => "avx2,fma,popcnt,f16c,bmi1,bmi2,lzcnt,movbe,pclmulqdq,avx512f,avx512cd,avx512vl,avx512bw,avx512dq",
};

/// The wasm rung, for both wasm32 and wasm64.
const WASM_ISA: &str = "WASM32";

const SCALAR: Backend = Backend {
    isa: "Scalar",
    target_feature: "",
    simd_type: Some("backend::scalar::Scalar"),
};

/// Every backend, lowest rung first. `dispatch_dyn!` relies on this order.
static BACKENDS: &[Backend] = cfg_select! {
    feature = "x86" => &[
        SCALAR,
        Backend { isa: "X86V1", target_feature: "sse2", simd_type: Some("backend::x86_v1::X86V1")  },
        Backend { isa: "X86V2", target_feature: X86V2_TARGET_FEATURE, simd_type: Some("backend::x86_v2::X86V2")  },

        // See `X86V3_TARGET_FEATURE` for what `x86v3_full` adds to the AVX2 rung.
        Backend {
            isa: "X86V3", target_feature: X86V3_TARGET_FEATURE, simd_type: Some("backend::x86_v3::X86V3")
        },

        // x86-v4 (AVX-512): the real backend when a tier feature is on. The
        // detector only reports `X86V4` when the CPU satisfies the COMPILED tier,
        // so the trampoline's feature set is always satisfiable there.
        #[cfg(feature = "avx512-tier1")]
        Backend {
            isa: "X86V4", target_feature: X86V4_TARGET_FEATURE, simd_type: Some("backend::x86_v4::X86V4Default")
        },

        // Without a tier feature the x86-v4 registers are not compiled, so V4
        // hardware deliberately maps to the _x86-v3_ backend. Without an arm here
        // it would fall into the `_ =>` fallback rung, far below what the
        // hardware supports. Every AVX-512F part is strictly newer than Haswell, so
        // the v3 trampoline's feature set is always satisfiable here.
        #[cfg(not(feature = "avx512-tier1"))]
        Backend {
            isa: "X86V4", target_feature: X86V3_TARGET_FEATURE, simd_type: Some("backend::x86_v3::X86V3")
        },
    ], feature = "neon" => &[
        SCALAR,
        // NEON/AdvSIMD is mandatory on aarch64 (the only ARM target the backend
        // supports), so `InstructionSet::get()` is constant and the `neon`
        // target feature is already in the target baseline. The trampoline
        // attribute is a stable no-op.
        Backend { isa: "NEON", target_feature: "neon", simd_type: Some("backend::neon::Neon")     },
    ], feature = "wasm" => &[
        SCALAR,
        Backend { isa: WASM_ISA, target_feature: "simd128", simd_type: Some("backend::wasm::Wasm")     },
    ], feature = "spirv" => &[
        Backend { isa: "SPIRV", target_feature: "", simd_type: None },
    ],
    _ => &[
        SCALAR,
    ]
};

/// One runtime-dispatchable backend as placed in a `dispatch_dyn!` expansion.
struct DynRung {
    backend: &'static Backend,
    simd_ty: TokenStream,
    /// `cfg` predicate: this rung keeps its own `InstructionSet` match arm.
    arm_cfg: TokenStream,
    /// `cfg` predicate: this rung is the `_ =>` fallback.
    fallback_cfg: TokenStream,
}

/// The `dispatch_dyn!` rungs, lowest first, with the `cfg` predicates that place them.
///
/// A rung is _baseline_ when every feature in its `target_feature` list is enabled at
/// compile time (`-C target-cpu`, `-C target-feature`, or the target's own defaults, such
/// as SSE2 on x86_64). Runtime detection can never pick a rung below a baseline one, so
/// those arms are dropped and the highest baseline rung becomes the `_ =>` fallback,
/// replacing scalar. Scalar's empty list makes it baseline everywhere, so it is always the floor.
///
/// The predicates are emitted as `#[cfg]` and evaluated in the crate the macro expands
/// into. This proc-macro is compiled for the host with the host's flags, so a `cfg!`
/// here would answer for the wrong machine.
fn dyn_rungs(thermite: &TokenStream) -> Vec<DynRung> {
    let mut rungs: Vec<&'static Backend> = BACKENDS.iter().filter(|b| b.simd_type.is_some()).collect();
    if rungs.first().is_none_or(|b| !b.target_feature.is_empty()) {
        rungs.insert(0, &SCALAR);
    }

    let baseline: Vec<TokenStream> = rungs
        .iter()
        .map(|b| {
            let feats = b.target_feature.split(',').filter(|f| !f.is_empty());
            quote! { all(#(target_feature = #feats),*) }
        })
        .collect();

    rungs
        .iter()
        .enumerate()
        .map(|(i, &backend)| {
            let this = &baseline[i];
            let at_or_above = &baseline[i..];
            let above = &baseline[i + 1..];
            DynRung {
                backend,
                simd_ty: backend_type_path(thermite, backend.simd_type.expect("filtered to dispatchable rungs")),
                arm_cfg: quote! { not(any(#(#at_or_above),*)) },
                fallback_cfg: quote! { all(#this, not(any(#(#above),*))) },
            }
        })
        .collect()
}

/// The runtime `match` arm of a featured rung. The two wasm targets share one backend, but
/// each has its own `InstructionSet` variant, which exists only on that target.
fn dyn_arm(thermite: &TokenStream, rung: &DynRung, call: &TokenStream) -> TokenStream {
    let arm_cfg = &rung.arm_cfg;

    if rung.backend.isa == WASM_ISA {
        return quote! {
            #[cfg(all(target_arch = "wasm32", #arm_cfg))]
            #thermite::isa::InstructionSet::WASM32 => #call,
            #[cfg(all(target_arch = "wasm64", #arm_cfg))]
            #thermite::isa::InstructionSet::WASM64 => #call,
        };
    }

    let isa = quote::format_ident!("{}", rung.backend.isa);
    quote! { #[cfg(#arm_cfg)] #thermite::isa::InstructionSet::#isa => #call, }
}

/// `target_features!(Rung)`: the rung's `target_feature` string from [`BACKENDS`].
pub fn target_features_inner(input: TokenStream) -> TokenStream {
    let isa: Ident = match syn::parse2(input) {
        Ok(isa) => isa,
        Err(e) => return e.to_compile_error(),
    };

    match BACKENDS.iter().find(|b| isa == b.isa) {
        Some(b) => syn::LitStr::new(b.target_feature, isa.span()).into_token_stream(),
        None => {
            let known = BACKENDS.iter().map(|b| b.isa).collect::<Vec<_>>().join(", ");
            syn::Error::new(isa.span(), format!("no dispatch backend `{isa}` in this build (known: {known})"))
                .to_compile_error()
        }
    }
}

/// Holds the directly parsed attributes (no intermediate Punctuated tree).
struct DispatchAttributes {
    simd: TokenStream,
    /// `true` when the user did not explicitly specify a dispatch type, so `S` is the default.
    simd_is_default: bool,
    thermite: TokenStream,
    /// Inline attribute for the per-backend trampolines: `#[inline]`, or
    /// `#[inline(never)]` under `#[dispatch(.., outline)]`.
    trampoline_inline: TokenStream,
}

pub fn dispatch_inner(attr: proc_macro::TokenStream, item: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let mut simd = quote! { S };
    let mut simd_is_default = true;
    let mut thermite = quote! { ::thermite };
    let mut outline = false;

    let attr_parser = syn::meta::parser(|meta| {
        if meta.path.is_ident("thermite") {
            let s: syn::LitStr = meta.value()?.parse()?;
            // `LitStr::parse` reports errors at the literal.
            let path: Path = s.parse()?;
            thermite = quote! { #path };
            Ok(())
        } else if meta.path.is_ident("outline") {
            outline = true;
            Ok(())
        } else if meta.path.get_ident().is_some() {
            let path = &meta.path;
            simd = quote! { #path };
            simd_is_default = false;
            Ok(())
        } else {
            Err(meta.error("unsupported dispatch attribute"))
        }
    });

    if let Err(err) = attr_parser.parse(attr) {
        return err.into_compile_error().into();
    }

    let attr_data = DispatchAttributes {
        simd,
        simd_is_default,
        thermite,
        trampoline_inline: if outline {
            quote! { #[inline(never)] }
        } else {
            quote! { #[inline] }
        },
    };

    let mut item = syn::parse_macro_input!(item as Item);

    match item {
        Item::Fn(ref mut fn_item) => gen_function(&attr_data, fn_item),
        Item::Impl(ref mut impl_block) => gen_impl_block(&attr_data, impl_block),
        Item::Trait(ref mut trait_item) => gen_trait_def(&attr_data, trait_item),
        Item::Mod(ref mut module) => gen_mod_def(&attr_data, module),
        _ => unimplemented!("#[dispatch] is only supported on naked functions, impl blocks or trait definitions!"),
    }

    item.into_token_stream().into()
}

// -----------------------------------------------------------------------------
// AST Traversal & Mutators
// -----------------------------------------------------------------------------

/// Helper to check for and remove specific internal attributes.
fn take_attribute(attrs: &mut Vec<Attribute>, name: &str) -> bool {
    let len = attrs.len();
    attrs.retain(|attr| !attr.path().is_ident(name));
    attrs.len() < len
}

struct TypeVisitor {
    self_ty: Box<Type>,
}

impl VisitMut for TypeVisitor {
    #[rustfmt::skip]    fn visit_type_mut(&mut self, i: &mut Type) {
        if let Type::Path(p) = i && p.qself.is_none() && p.path.segments.len() > 1
            && let Some(first) = p.path.segments.first_mut()
            && first.ident == "Self"
        {
            let mut path = Punctuated::new();
            let old_path = std::mem::take(&mut p.path.segments);
            for segment in old_path.into_iter().skip(1) {
                path.push(segment);
            }
            p.path.segments = path;
            p.path.leading_colon = Some(Default::default());
            p.qself = Some(QSelf {
                lt_token: Default::default(), ty: self.self_ty.clone(), position: 0, as_token: None, gt_token: Default::default(),
            });
        }

        syn::visit_mut::visit_type_mut(self, i);
    }
}

struct SelfTraitVisitor {
    depth: u32,
    method: Ident,
    trait_: Path,
    qself: QSelf,
}

impl SelfTraitVisitor {
    fn new(trait_: Path, self_ty: Box<Type>, method: Ident) -> SelfTraitVisitor {
        let qself = QSelf {
            lt_token: Default::default(),
            ty: self_ty,
            position: trait_.segments.len(),
            as_token: Some(Default::default()),
            gt_token: Default::default(),
        };

        SelfTraitVisitor {
            depth: 0,
            method,
            trait_,
            qself,
        }
    }
}

impl VisitMut for SelfTraitVisitor {
    fn visit_expr_mut(&mut self, i: &mut Expr) {
        if self.depth == 0 {
            match i {
                Expr::MethodCall(m) if m.method == self.method => {
                    if let Expr::Path(p) = &mut *m.receiver
                        && p.path.is_ident("self")
                    {
                        let mut path = self.trait_.clone();

                        // The turbofish is already `AngleBracketedGenericArguments`.
                        let arguments = match &m.turbofish {
                            None => PathArguments::None,
                            Some(tf) => PathArguments::AngleBracketed(tf.clone()),
                        };

                        path.segments.push(PathSegment {
                            ident: m.method.clone(),
                            arguments,
                        });

                        let call_attrs = std::mem::take(&mut m.attrs);
                        let path_attrs = std::mem::take(&mut p.attrs);

                        *i = Expr::Call(ExprCall {
                            attrs: call_attrs,
                            func: Box::new(Expr::Path(ExprPath {
                                attrs: path_attrs,
                                qself: Some(self.qself.clone()),
                                path,
                            })),
                            paren_token: m.paren_token,
                            args: {
                                let mut args = Punctuated::new();

                                // Reuse the exact receiver expression from the AST to preserve hygiene
                                args.push((*m.receiver).clone());

                                for arg in m.args.iter() {
                                    args.push(arg.clone());
                                }
                                args
                            },
                        });
                    }
                }
                Expr::Call(c) => {
                    if let Expr::Path(p) = &mut *c.func
                        && p.path.segments.len() == 2
                        && p.path.segments.first().unwrap().ident == "Self"
                        && p.path.segments.last().unwrap().ident == self.method
                    {
                        p.qself = Some(self.qself.clone());
                        // start off new path with trait_
                        let old_path = std::mem::replace(&mut p.path, self.trait_.clone());
                        // skip 1st `Self` segment, then append the rest
                        for segment in old_path.segments.into_iter().skip(1) {
                            p.path.segments.push(segment);
                        }
                    }
                }
                _ => {}
            }
        }

        syn::visit_mut::visit_expr_mut(self, i);
    }

    // Track scope changes to avoid rewriting non-associated scopes.
    fn visit_item_fn_mut(&mut self, i: &mut syn::ItemFn) {
        self.depth += 1;
        syn::visit_mut::visit_item_fn_mut(self, i);
        self.depth -= 1;
    }

    fn visit_impl_item_fn_mut(&mut self, i: &mut syn::ImplItemFn) {
        self.depth += 1;
        syn::visit_mut::visit_impl_item_fn_mut(self, i);
        self.depth -= 1;
    }

    fn visit_expr_closure_mut(&mut self, i: &mut syn::ExprClosure) {
        self.depth += 1;
        syn::visit_mut::visit_expr_closure_mut(self, i);
        self.depth -= 1;
    }

    fn visit_trait_item_fn_mut(&mut self, i: &mut syn::TraitItemFn) {
        self.depth += 1;
        syn::visit_mut::visit_trait_item_fn_mut(self, i);
        self.depth -= 1;
    }
}

struct DemutSelfVisitor;

impl VisitMut for DemutSelfVisitor {
    fn visit_fn_arg_mut(&mut self, i: &mut FnArg) {
        if let FnArg::Receiver(rcv) = i
            && matches!(rcv.kind, ReceiverKind::Value)
        {
            rcv.mutability = None;
        }
        syn::visit_mut::visit_fn_arg_mut(self, i);
    }
}

// -----------------------------------------------------------------------------
// Generators
// -----------------------------------------------------------------------------

/// Signature properties that cannot survive being rebuilt as a dispatch trampoline.
///
/// `#[dispatch]` re-emits each function as one `#[target_feature]` copy per backend
/// plus a const-folded ISA match. Three properties are incompatible with that:
///
/// - **`async`**: calling the copy only builds the future. Its body runs wherever it is
///   polled, without the copy's target features.
/// - **`const`**: a `#[target_feature]` fn cannot be `const`, so the per-backend
///   copies could never be const even if the trampolines did forward it.
/// - **variadic `...`**: only legal in an `extern` fn, so the generated trampolines
///   would not be well-formed.
///
/// None can be forwarded, and dropping them _silently_ would turn a
/// `#[dispatch] const fn` non-const with no diagnostic, failing only later at
/// some unrelated const-context call site. They are rejected here instead,
/// in the spirit of syn 3's `Modifiers::require_empty()`.
///
/// Checked _after_ `skip_dispatch`, so a skipped function keeps both. Nothing is
/// rebuilt for it, and the item is emitted from the mutated AST unchanged.
fn reject_unsupported_signature(sig: &Signature) -> Option<TokenStream> {
    if let Some(constness) = &sig.constness {
        return Some(
            syn::Error::new_spanned(
                constness,
                "#[dispatch] cannot be applied to a `const fn`: the generated per-backend copies carry #[target_feature], which a `const fn` cannot. Remove `const`, or mark this function #[skip_dispatch].",
            )
            .into_compile_error(),
        );
    }

    if let Some(asyncness) = &sig.asyncness {
        return Some(
            syn::Error::new_spanned(
                asyncness,
                "#[dispatch] cannot be applied to an `async fn`: its body runs when the future is polled, outside the per-backend copies. Dispatch the synchronous kernel it calls instead, or mark this function #[skip_dispatch].",
            )
            .into_compile_error(),
        );
    }

    if let Some(variadic) = &sig.variadic {
        return Some(
            syn::Error::new_spanned(
                variadic,
                "#[dispatch] cannot be applied to a variadic function: `...` is only legal in an `extern` fn, and the generated per-backend copies would not be well-formed. Mark this function #[skip_dispatch].",
            )
            .into_compile_error(),
        );
    }

    None
}

fn gen_mod_def(attr: &DispatchAttributes, mod_item: &mut ItemMod) {
    if take_attribute(&mut mod_item.attrs, SKIP_DISPATCH) {
        return;
    }

    if let Some((_, ref mut items)) = mod_item.content {
        for item in items {
            match item {
                Item::Fn(fn_item) => gen_function(attr, fn_item),
                Item::Impl(impl_block) => gen_impl_block(attr, impl_block),
                Item::Mod(module) => gen_mod_def(attr, module),
                Item::Trait(trait_item) => gen_trait_def(attr, trait_item),
                _ => {}
            }
        }
    }
}

fn gen_impl_block(attr: &DispatchAttributes, item_impl: &mut ItemImpl) {
    if take_attribute(&mut item_impl.attrs, SKIP_DISPATCH) {
        return;
    }

    let simd = &attr.simd;
    let thermite = &attr.thermite;
    let trampoline_inline = &attr.trampoline_inline;

    let mut tyv = TypeVisitor {
        self_ty: item_impl.self_ty.clone(),
    };

    let (impl_generics, type_generics, where_clause) = item_impl.generics.split_for_impl();
    let self_ty = &item_impl.self_ty;

    let extra_bounds = where_clause.map(|wc| {
        let mut extra_bounds = Vec::new();
        for pred in wc.predicates.iter() {
            if let WherePredicate::Type(ty) = pred
                && ty.bounded_ty == **self_ty
            {
                extra_bounds.push(&ty.bounds);
            }
        }
        quote! { : #(#extra_bounds +)* }
    });

    for item in &mut item_impl.items {
        if let ImplItem::Fn(f) = item {
            if take_attribute(&mut f.attrs, SKIP_DISPATCH) {
                continue;
            }

            if let Some(err) = reject_unsupported_signature(&f.sig) {
                f.block = syn::parse_quote! {{ #err }};
                continue;
            }

            let sig = &f.sig;
            let asyncness = &sig.asyncness;
            let abi = &sig.abi;
            let ident = &sig.ident;
            let fn_generics = &sig.generics;
            let inputs = &sig.inputs;
            let output = &sig.output;
            let defaultness = &f.modifiers.defaultness;

            let helper_trait_name = quote::format_ident!("__DispatchHelper_{}", ident);

            // The helper trait is in scope inside the body, so its method cannot share the name:
            // `other.method()` there would find both.
            let mut body_sig = sig.clone();
            body_sig.ident = quote::format_ident!("__dispatch_body_{}", ident);
            let body_ident = &body_sig.ident;

            let mut decl_sig = body_sig.clone();
            DemutSelfVisitor.visit_signature_mut(&mut decl_sig);

            tyv.visit_return_type_mut(&mut decl_sig.output);
            for arg in decl_sig.inputs.iter_mut() {
                tyv.visit_fn_arg_mut(arg);
            }
            if let Some(wc) = &mut decl_sig.generics.where_clause {
                tyv.visit_where_clause_mut(wc);
            }

            // Disambiguate recursive calls if implementing a trait
            if let Some((trait_, _)) = &item_impl.trait_ {
                SelfTraitVisitor::new(trait_.clone(), self_ty.clone(), ident.clone()).visit_block_mut(&mut f.block);
            }

            let (fn_impl_generics, _, fn_where_clause) = fn_generics.split_for_impl();

            let branch_defs = BACKENDS.iter().map(|b| {
                let dispatch_ident = format_backend(b.isa);
                let decl_inputs = &decl_sig.inputs;
                let decl_output = &decl_sig.output;
                let decl_wc = &decl_sig.generics.where_clause;

                quote! {
                    #asyncness unsafe #abi fn #dispatch_ident #fn_impl_generics(#decl_inputs) #decl_output #decl_wc;
                }
            });

            let dispatch_trait = quote! {
                #[allow(non_camel_case_types)] #[allow(clippy::missing_safety_doc)]
                unsafe trait #helper_trait_name #impl_generics #extra_bounds #where_clause {
                    #defaultness #decl_sig;
                    #(#branch_defs)*
                }
            };

            let forward_args = forward_args(inputs.iter(), false);
            let forward_tys = forward_tys(fn_generics.params.iter());

            let tf = quote! { ::<#(#forward_tys),*> };

            let branch_impls = BACKENDS.iter().map(|b| {
                let dispatch_ident = format_backend(b.isa);

                let target_feature_attr = if b.target_feature.is_empty() {
                    quote! {}
                } else {
                    let feat = b.target_feature;
                    quote! { #[target_feature(enable = #feat)] }
                };

                quote! {
                    #trampoline_inline #[allow(clippy::missing_safety_doc)]
                    #target_feature_attr
                    #asyncness unsafe #abi fn #dispatch_ident #fn_impl_generics(#inputs) #output #fn_where_clause {
                        <Self as #helper_trait_name #type_generics>::#body_ident #tf(#(#forward_args,)*)
                    }
                }
            });

            let original_block = &f.block;

            let dispatch_impl = quote! {
                unsafe impl #impl_generics #helper_trait_name #type_generics for #self_ty #where_clause {
                    #[inline(always)]
                    #defaultness #body_sig #original_block
                    #(#branch_impls)*
                }
            };

            let select = isa_select(
                thermite,
                simd,
                BACKENDS.iter().map(|b| {
                    let dispatch_ident = format_backend(b.isa);
                    (b.isa, quote! {
                        unsafe { <Self as #helper_trait_name #type_generics>::#dispatch_ident #tf(#(#forward_args,)*) }
                    })
                }),
            );

            f.block = syn::parse_quote! {{
                #dispatch_trait
                #dispatch_impl

                #select
            }};
        }
    }
}

fn gen_function(attr: &DispatchAttributes, f: &mut ItemFn) {
    if take_attribute(&mut f.attrs, SKIP_DISPATCH) {
        return;
    }

    if let Some(err) = reject_unsupported_signature(&f.sig) {
        *f.block = syn::parse_quote! {{ #err }};
        return;
    }

    let thermite = &attr.thermite;
    let trampoline_inline = &attr.trampoline_inline;

    let sig = &f.sig;
    let asyncness = &sig.asyncness;
    let safety = &sig.safety;
    let abi = &sig.abi;
    let ident = &sig.ident;
    let generics = &sig.generics;
    let inputs = &sig.inputs;
    let output = &sig.output;

    let (impl_generics, _, where_clause) = generics.split_for_impl();

    let forward_args = forward_args(inputs.iter(), false);
    let forward_tys = forward_tys(generics.params.iter());
    let tf = quote! { ::<#(#forward_tys),*> };

    // A method with a receiver reuses the helper-trait pattern from `gen_impl_block`,
    // and needs the concrete `Self` from `#[dispatch(Type)]` (see the `dispatch` docs).
    let has_receiver = inputs.iter().any(|arg| matches!(arg, FnArg::Receiver(_)));
    if has_receiver {
        if attr.simd_is_default {
            *f.block = syn::parse_quote! {{
                compile_error!(
                    "#[dispatch] on a method with a receiver requires the concrete type name. \
                    Either annotate the whole impl block (`#[dispatch(Self)] impl Type { ... }`), \
                    or supply the type to this attribute: `#[dispatch(TypeName)]`."
                );
            }};
            return;
        }
        // If the supplied dispatch ident is one of this method's own generic type
        // parameters (e.g. `fn my_method<S: Simd>(&self)` with `#[dispatch(S)]`), the
        // user wants to dispatch on the generic `S` while `Self` is some other concrete
        // type the macro cannot see from the method alone. The helper trait must be
        // implemented for `Self`, so this can only be expressed on the impl block.
        if let Ok(simd_ident) = syn::parse2::<Ident>(attr.simd.clone())
            && sig.generics.type_params().any(|tp| tp.ident == simd_ident)
        {
            *f.block = syn::parse_quote! {{
                compile_error!(
                    "#[dispatch(S)] names a generic type parameter of this method, so the \
                     concrete `Self` type is unknown and the dispatch helper cannot be \
                     implemented for it. Annotate the whole impl block instead: \
                     `#[dispatch(S)] impl Type { ... }` - there the dispatch type and `Self` \
                     are tracked separately."
                );
            }};
            return;
        }

        let simd = attr.simd.clone();

        let helper_trait_name = quote::format_ident!("__DispatchHelper_{}", ident);

        // A name of its own, as in `gen_impl_block`.
        let mut body_sig = sig.clone();
        body_sig.ident = quote::format_ident!("__dispatch_body_{}", ident);
        let body_ident = &body_sig.ident;

        let mut decl_sig = body_sig.clone();
        DemutSelfVisitor.visit_signature_mut(&mut decl_sig);

        let branch_defs = BACKENDS.iter().map(|b| {
            let dispatch_ident = format_backend(b.isa);
            let decl_inputs = &decl_sig.inputs;
            let decl_output = &decl_sig.output;
            let decl_wc = &decl_sig.generics.where_clause;
            quote! {
                #asyncness unsafe #abi fn #dispatch_ident #impl_generics(#decl_inputs) #decl_output #decl_wc;
            }
        });

        let dispatch_trait = quote! {
            #[allow(non_camel_case_types)] #[allow(clippy::missing_safety_doc)]
            unsafe trait #helper_trait_name {
                #decl_sig;
                #(#branch_defs)*
            }
        };

        let branch_impls = BACKENDS.iter().map(|b| {
            let dispatch_ident = format_backend(b.isa);
            let target_feature_attr = if b.target_feature.is_empty() {
                quote! {}
            } else {
                let feat = b.target_feature;
                quote! { #[target_feature(enable = #feat)] }
            };
            quote! {
                #trampoline_inline #[allow(clippy::missing_safety_doc)]
                #target_feature_attr
                #asyncness unsafe #abi fn #dispatch_ident #impl_generics(#inputs) #output #where_clause {
                    <Self as #helper_trait_name>::#body_ident #tf(#(#forward_args,)*)
                }
            }
        });

        let original_block = &f.block;

        let dispatch_impl = quote! {
            unsafe impl #helper_trait_name for #simd {
                #[inline(always)]
                #body_sig #original_block
                #(#branch_impls)*
            }
        };

        let select = isa_select(
            thermite,
            &simd,
            BACKENDS.iter().map(|b| {
                let dispatch_ident = format_backend(b.isa);
                (b.isa, quote! {
                    unsafe { <Self as #helper_trait_name>::#dispatch_ident #tf(#(#forward_args,)*) }
                })
            }),
        );

        *f.block = syn::parse_quote! {{
            #dispatch_trait
            #dispatch_impl
            #select
        }};

        return;
    }

    let simd = &attr.simd;

    let original_block = &f.block;

    let inner = quote! {
        #[inline(always)]
        #asyncness #safety #abi fn #ident #impl_generics(#inputs) #output #where_clause #original_block
    };

    let mut branches = Vec::new();

    for b in BACKENDS {
        let dispatch_ident = format_backend(b.isa);

        let target_feature = if b.target_feature.is_empty() {
            quote! {}
        } else {
            let feat = b.target_feature;
            quote! { #[target_feature(enable = #feat)] }
        };

        branches.push((b.isa, quote! {
            #trampoline_inline #target_feature
            #asyncness unsafe fn #dispatch_ident #impl_generics(#inputs) #output #where_clause {
                #ident #tf (#(#forward_args,)*)
            }

            unsafe { #dispatch_ident #tf (#(#forward_args,)*) }
        }));
    }

    let select = isa_select(&attr.thermite, simd, branches);

    *f.block = syn::parse_quote! {{
        #inner

        #select
    }};
}

fn gen_trait_def(_attr: &DispatchAttributes, trait_item: &mut ItemTrait) {
    for item in &mut trait_item.items {
        if let TraitItem::Fn(f) = item {
            take_attribute(&mut f.attrs, SKIP_DISPATCH);
        }
    }
}

fn format_backend(backend: &str) -> Ident {
    quote::format_ident!("__dispatch_{}", backend.to_lowercase())
}

/// Selects one backend body by `<simd as HasIsa>::ISA`, as an `if const` chain.
///
/// Not a `match const`: a match on an enum constant lowers to a discriminant read, which
/// rustc does not prune during monomorphization, so every arm (and everything it inlines)
/// would be instantiated and optimized for every type. A `bool` `if const` is pruned.
fn isa_select(
    thermite: &TokenStream,
    simd: &impl ToTokens,
    arms: impl IntoIterator<Item = (&'static str, TokenStream)>,
) -> TokenStream {
    let arms = arms.into_iter().map(|(isa, body)| {
        let pattern = isa_pattern(thermite, isa);
        quote! {
            if const { ::core::matches!(<#simd as #thermite::HasIsa>::ISA, #pattern) } { #body } else
        }
    });

    quote! {
        #(#arms)* { unsafe { ::core::hint::unreachable_unchecked() } }
    }
}

/// Match pattern for a backend's `const ISA` arm. `Unknown` (emulated
/// registers) shares the featureless `Scalar` arm.
fn isa_pattern(thermite: &TokenStream, backend: &str) -> TokenStream {
    let ident = quote::format_ident!("{}", backend);

    if backend == "Scalar" {
        quote! { #thermite::InstructionSet::Scalar | #thermite::InstructionSet::Unknown { .. } }
    } else if backend == WASM_ISA {
        // `WASM32` or `WASM64`, whichever exists on this target. Scalar comes first in the
        // chain, and there is no other rung.
        quote! { _ }
    } else {
        quote! { #thermite::InstructionSet::#ident }
    }
}

fn forward_tys<'a>(fn_generics: impl IntoIterator<Item = &'a GenericParam>) -> Vec<TokenStream> {
    let mut forward_tys = Vec::new();

    for generic in fn_generics.into_iter() {
        forward_tys.push(match generic {
            GenericParam::Type(ty) => {
                let ident = &ty.ident;
                quote! { #ident }
            }
            // Inferred. Naming them needs every early-bound one and no late-bound one, and
            // which is which depends on bounds anywhere in the signature.
            GenericParam::Lifetime(_) => continue,
            GenericParam::Const(c) => {
                let ident = &c.ident;
                quote! { #ident }
            }
        });
    }

    forward_tys
}

fn forward_args<'a>(inputs: impl IntoIterator<Item = &'a FnArg>, _inner: bool) -> Vec<TokenStream> {
    forward_args_impl(inputs, false)
}

/// Like [`forward_args`], but emits a reborrow for reference parameters: `&*ident` /
/// `&mut *ident` for DSTs, `&ident` / `&mut ident` for sized types. Used at the
/// outermost `dispatch_dyn!` call sites so the caller can pass an owned value (e.g.
/// `Vec<T>` where the macro signature expects `&[T]`) and have Rust apply deref
/// coercion. Calling `foo(vec)` with `foo(&[T])` does not coerce, but `foo(&vec)` does.
fn forward_args_reborrow<'a>(inputs: impl IntoIterator<Item = &'a FnArg>) -> Vec<TokenStream> {
    forward_args_impl(inputs, true)
}

fn forward_args_impl<'a>(inputs: impl IntoIterator<Item = &'a FnArg>, reborrow: bool) -> Vec<TokenStream> {
    let mut forward_args = Vec::new();

    for input in inputs {
        forward_args.push(match input {
            FnArg::Receiver(rcv) => {
                // Extract the exact self_token to preserve its hygiene span
                let self_token = &rcv.self_token;
                quote! { #self_token }
            }

            FnArg::Typed(arg) => {
                if let Pat::Ident(ref param) = *arg.pat {
                    let ident = &param.ident;
                    // Type-driven reborrow emission for reference parameters at the
                    // outermost macro call site.
                    //
                    //   - Slice / trait-object DST inner type (e.g. `&[T]`, `&mut [T]`,
                    //     `&dyn Trait`): emit `&*ident` / `&mut *ident`. Deref bridges
                    //     owners (`Vec<T>` -> `[T]`, `Box<[T]>` -> `[T]`, `String` ->
                    //     `str`) and reborrows references (`&[T]` -> `&[T]`,
                    //     `&mut [T]` -> `&mut [T]`).
                    //   - Sized inner type (e.g. `&Vec<T>`, `&mut Vec<T>`, `&T`): emit
                    //     plain `&ident` / `&mut ident`. We deliberately avoid `&*ident`
                    //     here because it would invoke `Deref{,Mut}` and overshoot to
                    //     the target type. For example, `&mut Vec<T>` would dereference
                    //     into `&mut [T]` and fail to match the parameter type.
                    //
                    // Trade-off: for a `&mut T` (sized) parameter, the caller's binding
                    // must be `mut`. A function parameter `fn foo(buf: &mut Vec<f64>)`
                    // is _not_ mut-bound by default. Pass `mut buf: &mut Vec<f64>` in
                    // the signature, or reborrow at the call site before invoking the
                    // macro (`let buf = &mut *buf;`).
                    match (reborrow, &*arg.ty) {
                        (true, Type::Reference(r)) => {
                            let inner_is_dst = matches!(&*r.elem, Type::Slice(_) | Type::TraitObject(_))
                                || matches!(&*r.elem, Type::Path(p) if p.path.is_ident("str"));
                            match (r.mutability.is_some(), inner_is_dst) {
                                (true, true) => quote! { &mut *#ident },
                                (true, false) => quote! { &mut #ident },
                                (false, true) => quote! { &*#ident },
                                (false, false) => quote! { &#ident },
                            }
                        }
                        _ => quote! { #ident },
                    }
                } else {
                    // Bubble up a spanned compiler error instead of panicking the rustc process
                    syn::Error::new_spanned(arg, "Unsupported pattern type in arguments. Expected Ident.")
                        .into_compile_error()
                }
            }
        })
    }

    forward_args
}

/// Rewrites bare `f32x4`-style type references inside a `dispatch_dyn!` body to their
/// fully-qualified form `#thermite::Vector<S::f32x4>`.
///
/// Only bare, single-segment, unqualified paths with **no** generic arguments are
/// matched. Multi-segment paths (`my_mod::f32x4`), paths that already carry generic
/// arguments (`f32x4::<Something>`), and qualified self-types (`<f32x4 as Trait>`) are
/// all left untouched.
struct SimdTypeReplacer<'a> {
    thermite: &'a TokenStream,
    /// The identifier bound to the dispatch type parameter (e.g. `S` from `for<S>`).
    dispatch_ident: &'a Ident,
}

impl SimdTypeReplacer<'_> {
    /// Whether a bare `ident` in a `dispatch_dyn!` body names a `Simd` associated type, to be
    /// rewritten to `#thermite::Vector<S::ident>`.
    fn is_simd_vector_type(ident: &Ident) -> bool {
        crate::simd_grid::is_vector_type_name(&ident.to_string())
    }
}

impl VisitMut for SimdTypeReplacer<'_> {
    /// Handles type positions: `let x: f32x4`, `-> f32x4`, function parameters, etc.
    fn visit_type_mut(&mut self, ty: &mut Type) {
        if let Type::Path(p) = &*ty
            && p.qself.is_none()
            && p.path.leading_colon.is_none()
            && p.path.segments.len() == 1
        {
            let seg = &p.path.segments[0];
            if matches!(seg.arguments, PathArguments::None) && Self::is_simd_vector_type(&seg.ident) {
                // Clone the ident before we drop the shared borrow on `ty`.
                let ident = &seg.ident;
                let span = ident.span();
                let thermite = &self.thermite;
                let s = &self.dispatch_ident;

                *ty = syn::parse_quote_spanned! { span => #thermite::Vector<#s::#ident> };

                // Do not recurse: the replacement is already fully expanded.
                return;
            }
        }

        syn::visit_mut::visit_type_mut(self, ty);
    }

    /// Handles expression positions: `f32x4::splat(1.0)`, `f32x4::ZERO`, etc.
    ///
    /// `f32x4::method` is an `Expr::Path` with two segments; the SIMD name is NOT in a
    /// type position so `visit_type_mut` never sees it. We rewrite
    /// `f32x4::rest` -> `<#thermite::Vector<S::f32x4>>::rest`.
    ///
    /// A bare `f32x4` with no further segments is not a valid standalone expression and
    /// is left alone (it would be a compile error regardless).
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        if let Expr::Path(p) = &*expr
            && p.qself.is_none()
            && p.path.leading_colon.is_none()
            && p.path.segments.len() >= 2
        {
            let first = &p.path.segments[0];
            if matches!(first.arguments, PathArguments::None) && Self::is_simd_vector_type(&first.ident) {
                let ident = &first.ident;
                let span = ident.span();
                let thermite = &self.thermite;
                let s = &self.dispatch_ident;
                let simd_ty: Type = syn::parse_quote_spanned! { span => #thermite::Vector<#s::#ident> };

                // Collect everything after the SIMD type name and build
                // `<::thermite::Vector<S::f32x4>>::remaining::path` via parse_quote!.
                let remaining: Punctuated<PathSegment, Token![::]> = p.path.segments.iter().skip(1).cloned().collect();

                *expr = syn::parse_quote_spanned! { span => <#simd_ty>::#remaining };

                // Do not recurse into the replacement.
                return;
            }
        }

        syn::visit_mut::visit_expr_mut(self, expr);
    }
}

/// Input syntax for `dispatch_dyn!`: two forms that share an optional prefix.
///
/// ```text
/// // Closure form: wraps an arbitrary body in per-backend #[target_feature] trampolines.
/// dispatch_dyn!(
///     [thermite = "path";]
///     [for<Ident [: Bound [+ Bound]*]>]
///     [<ExtraGenericParams>]
///     |arg: Type, ...|
///     [-> ReturnType]
///     [where ExtraWherePredicates]
///     { body }
/// )
///
/// // Call form: runtime-dispatches a call to a #[dispatch] function, which carries
/// // its own trampolines. Bare form injects the backend as the sole generic argument.
/// // The for<Ident> form substitutes `Ident` in the call expression.
/// dispatch_dyn!([thermite = "path";] func(args...))
/// dispatch_dyn!([thermite = "path";] for<Ident> expr)
/// ```
enum DispatchDynInput {
    Closure(DispatchDynClosure),
    Call(DispatchDynCall),
}

/// The closure form of `dispatch_dyn!`.
///
/// `body` may reference the `for<Ident>` binding as a generic type satisfying the stated
/// bound (default `Simd3`), as well as any extra generic parameters listed in
/// `<ExtraGenericParams>` (assumed to be in scope at the call site).
struct DispatchDynClosure {
    /// Path to the thermite crate root (defaults to `::thermite`).
    thermite: TokenStream,
    /// The identifier bound to the runtime-dispatched `Simd` type (from `for<S>`).
    /// Defaults to `S` if the `for<...>` clause is omitted.
    dispatch_ident: Ident,
    /// Explicit trait bounds on the dispatch type parameter (from `for<S: Bound + ...>`).
    /// If empty, the generated code defaults to `Simd3`.
    dispatch_bounds: Punctuated<TypeParamBound, Token![+]>,
    /// Zero or more extra generic parameters (`<T: Bound, const N: usize>`, etc.) that
    /// are threaded through the generated inner function and per-backend wrappers.
    /// The `where_clause` field on this `Generics` carries any `where` predicates.
    extra_generics: syn::Generics,
    inputs: Punctuated<FnArg, Token![,]>,
    output: ReturnType,
    body: syn::Block,
}

/// The call form of `dispatch_dyn!`.
///
/// Unlike the closure form, no `#[target_feature]` trampolines are generated: the
/// expansion is a plain `match InstructionSet::get()` whose arms instantiate the
/// expression at each backend's concrete `Simd` type. Correct per-backend codegen
/// therefore relies on the callee being a `#[dispatch]` function (or method), which
/// already carries its own trampolines internally.
///
/// The supported shape is a single dispatched call. The `for<Ident>` substitution is
/// token-level and thus technically works on any expression, but that is deliberately
/// undocumented: code inside the macro that isn't the `#[dispatch]` callee compiles
/// without target features, so anything beyond the call belongs outside the macro.
struct DispatchDynCall {
    /// Path to the thermite crate root (defaults to `::thermite`).
    thermite: TokenStream,
    /// `Some` for the `for<Ident> expr` form: every bare `Ident` token in `expr` is
    /// replaced with the backend type in each arm. `None` for the bare `func(args)`
    /// form, where the backend type is injected as the callee's sole generic argument.
    binder: Option<Ident>,
    expr: Expr,
}

impl Parse for DispatchDynInput {
    fn parse(stream: ParseStream) -> syn::Result<Self> {
        let mut thermite = quote! { ::thermite };

        // Optional `thermite = "some::path";` prefix.
        // The `Ident =` lookahead cannot be confused with a call-form expression:
        // `ident = ...` is an assignment, which is not a meaningful dispatch target.
        if stream.peek(syn::Ident) && stream.peek2(Token![=]) {
            let id: syn::Ident = stream.parse()?;
            if id != "thermite" {
                return Err(syn::Error::new(
                    id.span(),
                    "expected `thermite = \"crate-path\";` or `(args...)`",
                ));
            }
            stream.parse::<Token![=]>()?;
            let lit: syn::LitStr = stream.parse()?;
            stream.parse::<Token![;]>()?;
            let path: syn::Path = syn::parse_str(&lit.value()).map_err(|e| syn::Error::new(lit.span(), e))?;
            thermite = quote! { #path };
        }

        // Optional `for<S>` or `for<S: Bound + Bound2>`: the dispatch type binding.
        // Detected unambiguously: `for` keyword followed by `<`.
        let mut explicit_binder = None;
        if stream.peek(Token![for]) && stream.peek2(Token![<]) {
            stream.parse::<Token![for]>()?;
            stream.parse::<Token![<]>()?;
            let ty_param: syn::TypeParam = stream.parse()?;
            if ty_param.default.is_some() {
                return Err(syn::Error::new(
                    ty_param.ident.span(),
                    "default types (`= Type`) are not allowed in `for<...>` dispatch binding",
                ));
            }
            stream.parse::<Token![>]>()?;
            explicit_binder = Some((ty_param.ident, ty_param.bounds));
        }

        // Distinguish the closure form from the call form. The closure form continues
        // with `|args|` or `<ExtraGenerics> |args|`; anything else is an expression
        // (call form). A leading `<` is ambiguous between extra generics and a
        // qualified-path expression (`<Foo as Bar>::baz(..)`), so speculatively parse
        // generics and require the `|` that must follow them.
        let is_closure = stream.peek(Token![|])
            || (stream.peek(Token![<]) && {
                let fork = stream.fork();
                fork.parse::<syn::Generics>().is_ok() && fork.peek(Token![|])
            });

        if !is_closure {
            let binder = match explicit_binder {
                Some((ident, bounds)) => {
                    if !bounds.is_empty() {
                        return Err(syn::Error::new(
                            ident.span(),
                            "trait bounds on `for<...>` are not supported in the call form: the \
                             binder is substituted with concrete backend types, so the called \
                             function's own bounds apply. Remove the bounds, or use the closure \
                             form (`for<S: Bound> |args| { ... }`)",
                        ));
                    }
                    Some(ident)
                }
                None => None,
            };
            let expr: Expr = stream.parse()?;
            return Ok(DispatchDynInput::Call(DispatchDynCall { thermite, binder, expr }));
        }

        // Defaults to the identifier `S` with no explicit bounds (-> `Simd3` at codegen time).
        let (dispatch_ident, dispatch_bounds) =
            explicit_binder.unwrap_or_else(|| (Ident::new("S", proc_macro2::Span::call_site()), Punctuated::new()));

        // Optional `<ExtraGenericParams>`.
        let mut extra_generics: syn::Generics = if stream.peek(Token![<]) {
            stream.parse()?
        } else {
            syn::Generics::default()
        };

        // |arg: Type, ...|
        stream.parse::<Token![|]>()?;
        let mut inputs = Punctuated::<FnArg, Token![,]>::new();
        while !stream.peek(Token![|]) {
            inputs.push_value(stream.parse()?);
            if stream.peek(Token![|]) {
                break;
            }
            inputs.push_punct(stream.parse()?);
        }
        stream.parse::<Token![|]>()?;

        // optional `-> ReturnType`
        let output: ReturnType = stream.parse()?;

        // Optional `where ExtraWherePredicates`, attached to `extra_generics`.
        if stream.peek(Token![where]) {
            extra_generics.where_clause = Some(stream.parse()?);
        }

        // `{ body }`
        let body: syn::Block = stream.parse()?;

        Ok(DispatchDynInput::Closure(DispatchDynClosure {
            thermite,
            dispatch_ident,
            dispatch_bounds,
            extra_generics,
            inputs,
            output,
            body,
        }))
    }
}

/// Returns `#thermite::#path_str` as a `TokenStream`, where `path_str` is a
/// `"::"` separated path relative to the thermite crate root.
fn backend_type_path(thermite: &TokenStream, path_str: &str) -> TokenStream {
    let path: syn::Path = syn::parse_str(path_str).expect("invalid backend simd_type path");
    quote! { #thermite::#path }
}

pub fn dispatch_dyn_inner(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    match syn::parse_macro_input!(input as DispatchDynInput) {
        DispatchDynInput::Closure(closure) => dispatch_dyn_closure(closure),
        DispatchDynInput::Call(call) => dispatch_dyn_call(call),
    }
}

/// Recursively replaces every occurrence of the bare ident `target` in `ts` with the
/// `replacement` tokens, descending into groups. Bumps `count` once per replacement.
fn substitute_ident(ts: TokenStream, target: &str, replacement: &TokenStream, count: &mut usize) -> TokenStream {
    let mut out = TokenStream::new();
    for tt in ts {
        match tt {
            TokenTree::Ident(ref i) if *i == target => {
                *count += 1;
                out.extend(replacement.clone());
            }
            TokenTree::Group(g) => {
                let mut inner = Group::new(g.delimiter(), substitute_ident(g.stream(), target, replacement, count));
                inner.set_span(g.span());
                out.extend([TokenTree::Group(inner)]);
            }
            other => out.extend([other]),
        }
    }
    out
}

/// Builds one match arm's expression for the call form: the input expression
/// instantiated at the given concrete backend type.
fn call_form_arm(binder: Option<&Ident>, expr: &Expr, simd_ty: &TokenStream) -> TokenStream {
    match binder {
        // `for<S> expr`: substitute every bare `S` token with the backend type.
        Some(ident) => {
            let mut count = 0;
            substitute_ident(expr.to_token_stream(), &ident.to_string(), simd_ty, &mut count)
        }
        // Bare `func(args)`: inject the backend type as the callee's sole generic
        // argument (validated in `dispatch_dyn_call`).
        None => {
            let mut call = expr.clone();
            if let Expr::Call(c) = &mut call
                && let Expr::Path(p) = &mut *c.func
                && let Some(last) = p.path.segments.last_mut()
            {
                last.arguments = PathArguments::AngleBracketed(syn::parse_quote! { ::<#simd_ty> });
            }
            call.into_token_stream()
        }
    }
}

/// Expands the call form of `dispatch_dyn!`.
///
/// Emits a `match InstructionSet::get()` whose arms instantiate the expression at each
/// backend's concrete `Simd` type. No `#[target_feature]` wrappers are generated here:
/// a `#[dispatch]` callee already contains its own per-backend trampolines, and the
/// runtime match discharges their feature preconditions. (Calling a non-`#[dispatch]`
/// generic function this way is still _correct_, but its body is compiled without
/// target features. Use the closure form to wrap arbitrary code.)
fn dispatch_dyn_call(input: DispatchDynCall) -> proc_macro::TokenStream {
    let DispatchDynCall { thermite, binder, expr } = input;

    // Validate up front so errors surface once, with spans on the user's tokens.
    match &binder {
        Some(ident) => {
            let mut count = 0;
            substitute_ident(
                expr.to_token_stream(),
                &ident.to_string(),
                &TokenStream::new(),
                &mut count,
            );
            if count == 0 {
                return syn::Error::new(
                    ident.span(),
                    format!("the dispatch binder `{ident}` does not appear in the expression"),
                )
                .into_compile_error()
                .into();
            }
        }
        None => {
            let err = |tokens: &dyn ToTokens, msg: &str| -> proc_macro::TokenStream {
                syn::Error::new_spanned(tokens, msg).into_compile_error().into()
            };
            let Expr::Call(call) = &expr else {
                return err(
                    &expr,
                    "expected a plain `function(args)` call; for method calls, mark where the \
                     SIMD type goes with a `for<...>` binder: \
                     `dispatch_dyn!(for<S> receiver.method::<S>(args))`",
                );
            };
            let Expr::Path(path) = &*call.func else {
                return err(
                    &call.func,
                    "the called function must be a plain path; use a `for<...>` binder and \
                     write the SIMD type explicitly: `dispatch_dyn!(for<S> callee::<S>(args))`",
                );
            };
            // A `<T as Trait>::f(..)` callee has explicit generics on the qself, and
            // appending `::<Backend>` to the method segment would misplace them.
            if path.qself.is_some()
                || !matches!(
                    path.path.segments.last().map(|s| &s.arguments),
                    Some(PathArguments::None)
                )
            {
                return err(
                    &call.func,
                    "this callee already has explicit generic arguments; write the SIMD \
                     parameter explicitly with a `for<...>` binder: \
                     `dispatch_dyn!(for<S> func::<S, ...>(args))`",
                );
            }
        }
    }

    // One arm per featured rung, plus one cfg-selected `_ =>` fallback (see `dyn_rungs`).
    let rungs = dyn_rungs(&thermite);
    let mut arms = Vec::new();
    let mut fallbacks = Vec::new();
    for r in &rungs {
        let call = call_form_arm(binder.as_ref(), &expr, &r.simd_ty);
        let fallback_cfg = &r.fallback_cfg;
        if !r.backend.target_feature.is_empty() {
            arms.push(dyn_arm(&thermite, r, &call));
        }
        fallbacks.push(quote! { #[cfg(#fallback_cfg)] _ => #call, });
    }

    quote! {{
        match #thermite::isa::InstructionSet::get() {
            #(#arms)*
            #(#fallbacks)*
        }
    }}
    .into()
}

/// Expands the closure form of `dispatch_dyn!`.
fn dispatch_dyn_closure(input: DispatchDynClosure) -> proc_macro::TokenStream {
    let DispatchDynClosure {
        thermite,
        dispatch_ident,
        dispatch_bounds,
        extra_generics,
        inputs,
        output,
        mut body,
    } = input;

    // Rewrite bare SIMD type names (e.g. `f32x4`) in the body to their fully-qualified
    // `Vector<dispatch_ident::...>` form before any code generation happens.
    SimdTypeReplacer {
        thermite: &thermite,
        dispatch_ident: &dispatch_ident,
    }
    .visit_block_mut(&mut body);

    // Build the bound for the dispatch type parameter.
    // If the user wrote `for<S: Bound>` use that; otherwise default to `Simd3`.
    let dispatch_bound: TokenStream = if dispatch_bounds.is_empty() {
        quote! { #thermite::simd::Simd3 }
    } else {
        quote! { #dispatch_bounds }
    };

    let fwd_args = forward_args(inputs.iter(), false);
    // At the outermost call sites we receive identifiers from the macro caller's scope,
    // whose types may differ from the declared parameter types (e.g. caller passes
    // `Vec<f32>` while the parameter is `&[f32]`). Reborrow reference-typed parameters
    // so Rust's deref coercion can bridge the gap.
    let fwd_args_outer = forward_args_reborrow(inputs.iter());

    let extra_params = &extra_generics.params;
    let where_clause = &extra_generics.where_clause;

    // Forwarding turbofish arguments (type and const) for the extra generic params.
    let extra_fwd_tys = forward_tys(extra_generics.params.iter());

    // Turbofish for calling `__dispatch_dyn_inner::<BackendType [, T, N, ...]>(args)`
    let inner_tf = |simd_ty: &TokenStream| -> TokenStream {
        quote! { ::<#simd_ty, #(#extra_fwd_tys),*> }
    };

    // A `#[target_feature]` wrapper per featured rung, plus one cfg-selected fallback
    // (see `dyn_rungs`). The fallback needs no `#[target_feature]`: its rung is either
    // scalar or already enabled crate-wide.
    let rungs = dyn_rungs(&thermite);
    let mut branches = Vec::new();
    let mut fallbacks = Vec::new();
    for r in &rungs {
        let itf = inner_tf(&r.simd_ty);
        let fallback_cfg = &r.fallback_cfg;
        fallbacks.push(quote! {
            // Out of line like the featured arms, so the baseline ISA cannot inline
            // the body into the caller's stack frame.
            #[cfg(#fallback_cfg)]
            #[inline(never)]
            fn __dispatch_dyn_fallback <#extra_params> (#inputs) #output #where_clause {
                __dispatch_dyn_inner #itf (#(#fwd_args,)*)
            }
        });

        if r.backend.target_feature.is_empty() {
            continue;
        }
        let dispatch_ident = format_backend(r.backend.isa);
        let feat = r.backend.target_feature;
        let call = quote! {{
            #[inline(never)]
            #[target_feature(enable = #feat)]
            unsafe fn #dispatch_ident <#extra_params> (#inputs) #output #where_clause {
                __dispatch_dyn_inner #itf (#(#fwd_args,)*)
            }
            unsafe { #dispatch_ident ::<#(#extra_fwd_tys),*> (#(#fwd_args_outer,)*) }
        }};
        branches.push(dyn_arm(&thermite, r, &call));
    }

    quote! {{
        use #thermite::prelude::*;

        // `#body` is a `syn::Block` and tokenizes as `{ stmts }`, so we use it as the
        // function body directly. Wrapping it in another `{ #body }` would produce
        // `fn f() { { user_body } }` and trigger the `unused_braces` lint at the user's
        // call site.
        #[inline(always)]
        fn __dispatch_dyn_inner <#dispatch_ident: #dispatch_bound, #extra_params> (#inputs) #output #where_clause #body

        #(#fallbacks)*

        match #thermite::isa::InstructionSet::get() {
            #(#branches)*
            _ => __dispatch_dyn_fallback ::<#(#extra_fwd_tys),*> (#(#fwd_args_outer,)*)
        }
    }}
    .into()
}
