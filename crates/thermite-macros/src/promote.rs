//! `#[derive(Promote)]`: a struct generic over its storage `S`, rebuilt with every stored value
//! promoted into a composite `T` through `T`'s primal.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::visit::Visit;
use syn::{Data, DeriveInput, Fields, GenericParam, Ident, Type, parse_quote};

use crate::component::is_phantom;

/// Whether `ty` names the type parameter `id` anywhere.
fn mentions(ty: &Type, id: &Ident) -> bool {
    struct Find<'a>(&'a Ident, bool);
    impl<'ast> Visit<'ast> for Find<'_> {
        fn visit_path(&mut self, p: &'ast syn::Path) {
            if p.segments.first().is_some_and(|s| s.ident == *self.0) {
                self.1 = true;
            }
            syn::visit::visit_path(self, p);
        }
    }
    let mut f = Find(id, false);
    f.visit_type(ty);
    f.1
}

fn is_param(ty: &Type, id: &Ident) -> bool {
    matches!(ty, Type::Path(p) if p.qself.is_none() && p.path.is_ident(id))
}

pub fn derive_promote(input: DeriveInput) -> TokenStream {
    match derive(input) {
        Ok(ts) => ts,
        Err(e) => e.to_compile_error(),
    }
}

fn derive(input: DeriveInput) -> syn::Result<TokenStream> {
    let mut krate: syn::Path = parse_quote!(::thermite);
    let mut storage: Option<Ident> = None;
    for attr in &input.attrs {
        if attr.path().is_ident("thermite") {
            krate = attr.parse_args::<syn::LitStr>()?.parse()?;
        } else if attr.path().is_ident("promote") {
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("storage") {
                    storage = Some(meta.value()?.parse()?);
                    Ok(())
                } else {
                    Err(meta.error("expected `storage = S`"))
                }
            })?;
        }
    }
    let name = &input.ident;
    let types: Vec<&syn::TypeParam> = input.generics.type_params().collect();
    let s = match storage {
        Some(s) => s,
        None if types.len() == 1 => types[0].ident.clone(),
        None => {
            return Err(syn::Error::new_spanned(
                name,
                "#[derive(Promote)] needs `#[promote(storage = S)]` when the struct has several type parameters",
            ));
        }
    };
    let sp = types
        .iter()
        .find(|t| t.ident == s)
        .ok_or_else(|| syn::Error::new_spanned(&s, "the storage parameter is not a type parameter of the struct"))?;
    if !sp.bounds.is_empty() {
        return Err(syn::Error::new_spanned(sp, "the storage parameter must be unbounded on the struct"));
    }
    let others: Vec<&Ident> = types.iter().map(|t| &t.ident).filter(|i| **i != s).collect();

    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(name, "#[derive(Promote)] supports structs only"));
    };

    let tr = quote!(#krate::into_vector::Promote);
    let iv = quote!(#krate::into_vector);
    let (p, t) = (format_ident!("__P"), format_ident!("__T"));

    let mut exprs = Vec::new();
    for (i, f) in data.fields.iter().enumerate() {
        let access = match &f.ident {
            Some(id) => quote!(self.#id),
            None => {
                let idx = syn::Index::from(i);
                quote!(self.#idx)
            }
        };
        let ty = &f.ty;
        let expr = if is_phantom(ty) {
            quote!(::core::marker::PhantomData)
        } else if is_param(ty, &s) {
            quote!(#iv::promote_value::<#t>(#access))
        } else if matches!(ty, Type::Array(a) if is_param(&a.elem, &s)) {
            quote!(#iv::promote_array::<#t, _, _>(&#access))
        } else if mentions(ty, &s) {
            quote!(#tr::<#p>::promote::<#t>(&#access))
        } else if others.iter().any(|o| mentions(ty, o)) {
            return Err(syn::Error::new_spanned(
                ty,
                "a field over another type parameter is neither storage nor a copy: write the impl by hand",
            ));
        } else {
            quote!(::core::clone::Clone::clone(&#access))
        };
        exprs.push(match &f.ident {
            Some(id) => quote!(#id: #expr),
            None => expr,
        });
    }
    let body = match &data.fields {
        Fields::Named(_) => quote!(#name { #(#exprs),* }),
        Fields::Unnamed(_) => quote!(#name ( #(#exprs),* )),
        Fields::Unit => quote!(#name),
    };

    // `Promoted<__T>` is the struct with `S` replaced by `__T`.
    let args: Vec<TokenStream> = input
        .generics
        .params
        .iter()
        .map(|g| match g {
            GenericParam::Type(tp) if tp.ident == s => quote!(#t),
            GenericParam::Type(tp) => {
                let i = &tp.ident;
                quote!(#i)
            }
            GenericParam::Lifetime(l) => {
                let l = &l.lifetime;
                quote!(#l)
            }
            GenericParam::Const(c) => {
                let i = &c.ident;
                quote!(#i)
            }
        })
        .collect();

    let mut generics = input.generics.clone();
    generics.params.push(parse_quote!(#p));
    generics.make_where_clause().predicates.push(parse_quote!(#s: #iv::IntoVector<#p>));
    let (impl_g, _, where_c) = generics.split_for_impl();
    let (_, ty_g, _) = input.generics.split_for_impl();

    Ok(quote! {
        impl #impl_g #tr<#p> for #name #ty_g #where_c {
            type Promoted<#t> = #name <#(#args),*>;

            #[inline(always)]
            fn promote<#t: #krate::math::PrimalProjection<Primal = #p>>(&self) -> Self::Promoted<#t> {
                #body
            }
        }
    })
}
