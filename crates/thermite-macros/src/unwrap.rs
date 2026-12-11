//! `#[derive(Unwrap)]`: unwraps a struct or enum field by field, mapping every type
//! parameter `T` to `<T as Unwrap>::Unwrapped`.

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::punctuated::Punctuated;
use syn::{Data, DeriveInput, Fields, GenericParam, Ident, Token, WherePredicate, parse_quote};

use crate::component::is_phantom;

struct Opts {
    krate: syn::Path,
    identity: bool,
    bound: Option<Vec<WherePredicate>>,
}

fn parse_opts(input: &DeriveInput) -> syn::Result<Opts> {
    let mut opts = Opts {
        krate: parse_quote!(::thermite),
        identity: false,
        bound: None,
    };
    for attr in &input.attrs {
        if attr.path().is_ident("thermite") {
            opts.krate = attr.parse_args::<syn::LitStr>()?.parse()?;
        } else if attr.path().is_ident("unwrap") {
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("identity") {
                    opts.identity = true;
                    Ok(())
                } else if meta.path.is_ident("bound") {
                    let s: syn::LitStr = meta.value()?.parse()?;
                    let preds = s.parse_with(Punctuated::<WherePredicate, Token![,]>::parse_terminated)?;
                    opts.bound = Some(preds.into_iter().collect());
                    Ok(())
                } else {
                    Err(meta.error("expected `identity` or `bound = \"...\"`"))
                }
            })?;
        }
    }
    Ok(opts)
}

fn has_skip(attrs: &[syn::Attribute]) -> syn::Result<bool> {
    let mut skip = false;
    for attr in attrs.iter().filter(|a| a.path().is_ident("unwrap")) {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("skip") {
                skip = true;
                Ok(())
            } else {
                Err(meta.error("expected `skip`"))
            }
        })?;
    }
    Ok(skip)
}

/// The destructuring pattern and the rebuilt fields for one field list, converting each
/// field with `Unwrap::<method>`. `PhantomData` is rebuilt fresh, `#[unwrap(skip)]` moved.
fn convert(fields: &Fields, tr: &TokenStream, method: &Ident) -> syn::Result<(TokenStream, TokenStream)> {
    let (mut pats, mut exprs) = (Vec::new(), Vec::new());
    for (i, f) in fields.iter().enumerate() {
        let bind = format_ident!("__f{}", i);
        let (pat, expr) = if is_phantom(&f.ty) {
            (quote!(_), quote!(::core::marker::PhantomData))
        } else if has_skip(&f.attrs)? {
            (quote!(#bind), quote!(#bind))
        } else {
            (quote!(#bind), quote!(#tr::#method(#bind)))
        };
        match &f.ident {
            Some(id) => {
                pats.push(quote!(#id: #pat));
                exprs.push(quote!(#id: #expr));
            }
            None => {
                pats.push(pat);
                exprs.push(expr);
            }
        }
    }
    Ok(match fields {
        Fields::Named(_) => (quote!({ #(#pats),* }), quote!({ #(#exprs),* })),
        Fields::Unnamed(_) => (quote!(( #(#pats),* )), quote!(( #(#exprs),* ))),
        Fields::Unit => (quote!(), quote!()),
    })
}

pub fn derive_unwrap(input: DeriveInput) -> TokenStream {
    match derive(input) {
        Ok(ts) => ts,
        Err(e) => e.to_compile_error(),
    }
}

fn derive(input: DeriveInput) -> syn::Result<TokenStream> {
    let opts = parse_opts(&input)?;
    let krate = &opts.krate;
    let tr = quote!(#krate::math::scalar::Unwrap);
    let name = &input.ident;
    let mut generics = input.generics.clone();

    if opts.identity {
        let (impl_g, ty_g, where_c) = generics.split_for_impl();
        return Ok(quote! {
            impl #impl_g #tr for #name #ty_g #where_c {
                type Unwrapped = Self;

                #[inline(always)]
                fn wrap(value: Self) -> Self {
                    value
                }

                #[inline(always)]
                fn unwrap(self) -> Self {
                    self
                }
            }
        });
    }

    let args: Vec<TokenStream> = input
        .generics
        .params
        .iter()
        .map(|p| match p {
            GenericParam::Type(t) => {
                let i = &t.ident;
                quote!(<#i as #tr>::Unwrapped)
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
    let unwrapped = quote!(#name <#(#args),*>);

    {
        let wc = generics.make_where_clause();
        match &opts.bound {
            Some(preds) => wc.predicates.extend(preds.iter().cloned()),
            None => {
                for t in input.generics.type_params() {
                    let i = &t.ident;
                    wc.predicates.push(parse_quote!(#i: #tr));
                }
            }
        }
    }
    let (impl_g, ty_g, where_c) = generics.split_for_impl();

    let (wrap_body, unwrap_body) = {
        let (w, u) = (format_ident!("wrap"), format_ident!("unwrap"));
        match &input.data {
            Data::Struct(s) => {
                let (pat, wrapped) = convert(&s.fields, &tr, &w)?;
                let (_, unwrapped) = convert(&s.fields, &tr, &u)?;
                (
                    quote!(let #name #pat = value; Self #wrapped),
                    quote!(let Self #pat = self; #name #unwrapped),
                )
            }
            Data::Enum(e) => {
                let (mut wa, mut ua) = (Vec::new(), Vec::new());
                for v in &e.variants {
                    let vi = &v.ident;
                    let (pat, wrapped) = convert(&v.fields, &tr, &w)?;
                    let (_, unwrapped) = convert(&v.fields, &tr, &u)?;
                    wa.push(quote!(#name::#vi #pat => Self::#vi #wrapped));
                    ua.push(quote!(Self::#vi #pat => #name::#vi #unwrapped));
                }
                (quote!(match value { #(#wa,)* }), quote!(match self { #(#ua,)* }))
            }
            Data::Union(_) => {
                return Err(syn::Error::new_spanned(name, "#[derive(Unwrap)] supports structs and enums only"));
            }
        }
    };

    Ok(quote! {
        impl #impl_g #tr for #name #ty_g #where_c {
            type Unwrapped = #unwrapped;

            #[inline(always)]
            fn wrap(value: Self::Unwrapped) -> Self {
                #wrap_body
            }

            #[inline(always)]
            fn unwrap(self) -> Self::Unwrapped {
                #unwrap_body
            }
        }
    })
}
