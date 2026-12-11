//! `#[derive(ComponentVector)]` and `#[derive(ErrorNorm)]`: structural impls that apply the
//! trait to each field in order. `PhantomData` fields (or any marked `#[component(skip)]`)
//! are skipped and rebuilt with `Default`.

use proc_macro2::TokenStream;
use quote::quote;
use syn::{Data, DeriveInput, Fields, Member, Type, parse_quote};

struct Parsed {
    input: DeriveInput,
    krate: syn::Path,
    /// The fields that are components: (member, type).
    parts: Vec<(Member, Type)>,
    /// The fields that are not.
    skipped: Vec<Member>,
}

pub(crate) fn is_phantom(ty: &Type) -> bool {
    match ty {
        Type::Path(p) => p.path.segments.last().is_some_and(|s| s.ident == "PhantomData"),
        _ => false,
    }
}

fn has_skip(attrs: &[syn::Attribute]) -> bool {
    attrs
        .iter()
        .any(|a| a.path().is_ident("component") && a.parse_args::<syn::Ident>().is_ok_and(|i| i == "skip"))
}

fn parse(input: DeriveInput, what: &str) -> syn::Result<Parsed> {
    let mut krate: syn::Path = parse_quote!(::thermite);
    for attr in &input.attrs {
        if attr.path().is_ident("thermite")
            && let Ok(lit) = attr.parse_args::<syn::LitStr>()
        {
            krate = lit.parse()?;
        }
    }
    let fields = match &input.data {
        Data::Struct(s) => &s.fields,
        _ => {
            return Err(syn::Error::new_spanned(
                &input.ident,
                format!("#[derive({what})] supports structs only"),
            ));
        }
    };
    let (mut parts, mut skipped) = (Vec::new(), Vec::new());
    let list: Vec<&syn::Field> = match fields {
        Fields::Named(f) => f.named.iter().collect(),
        Fields::Unnamed(f) => f.unnamed.iter().collect(),
        Fields::Unit => Vec::new(),
    };
    for (i, f) in list.into_iter().enumerate() {
        let member = match &f.ident {
            Some(id) => Member::Named(id.clone()),
            None => Member::Unnamed(syn::Index::from(i)),
        };
        if is_phantom(&f.ty) || has_skip(&f.attrs) {
            skipped.push(member);
        } else {
            parts.push((member, f.ty.clone()));
        }
    }
    if parts.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.ident,
            format!("#[derive({what})] needs at least one component field"),
        ));
    }
    Ok(Parsed {
        input,
        krate,
        parts,
        skipped,
    })
}

/// The where-clause bounds every field type needs: a `ComponentVector` with the first
/// field's `Component`.
fn component_bounds(p: &Parsed, generics: &mut syn::Generics) -> TokenStream {
    let krate = &p.krate;
    let cv = quote!(#krate::vector::ComponentVector);
    let first = &p.parts[0].1;
    let comp = quote!(<#first as #cv>::Component);
    let name = &p.input.ident;
    let (_, ty_g, _) = p.input.generics.split_for_impl();
    let this: Type = parse_quote!(#name #ty_g);
    let wc = generics.make_where_clause();
    // Where-clauses do not elaborate through impls, so `Copy` is stated directly.
    wc.predicates.push(parse_quote!(#this: ::core::marker::Copy));
    wc.predicates.push(parse_quote!(#first: #cv));
    let mut seen = vec![first.clone()];
    for (_, ty) in &p.parts[1..] {
        // A repeated type needs no bound: `T: Trait<Component = <T as Trait>::Component>`
        // is a cycle.
        if !seen.contains(ty) {
            wc.predicates.push(parse_quote!(#ty: #cv<Component = #comp>));
            seen.push(ty.clone());
        }
    }
    comp
}

pub fn derive_component_vector(input: DeriveInput) -> TokenStream {
    let p = match parse(input, "ComponentVector") {
        Ok(p) => p,
        Err(e) => return e.to_compile_error(),
    };
    let krate = &p.krate;
    let cv = quote!(#krate::vector::ComponentVector);
    let cvm = quote!(#krate::vector::component);
    let mut generics = p.input.generics.clone();
    let comp = component_bounds(&p, &mut generics);
    let (impl_g, ty_g, where_c) = generics.split_for_impl();
    let name = &p.input.ident;

    let members: Vec<&Member> = p.parts.iter().map(|(m, _)| m).collect();
    let types: Vec<&Type> = p.parts.iter().map(|(_, t)| t).collect();
    let skipped = &p.skipped;
    let keep = quote!(#(#skipped: self.#skipped,)*);
    let fresh = quote!(#(#skipped: ::core::default::Default::default(),)*);

    quote! {
        impl #impl_g #cv for #name #ty_g #where_c {
            type Component = #comp;

            const COMPONENTS: usize = 0 #(+ <#types as #cv>::COMPONENTS)*;

            #[inline(always)]
            fn component(self, i: usize) -> Self::Component {
                let mut i = i;
                #(
                    if i < <#types as #cv>::COMPONENTS {
                        return #cv::component(self.#members, i);
                    }
                    i -= <#types as #cv>::COMPONENTS;
                )*
                let _ = i;
                ::core::panic!("component index out of range")
            }

            #[inline(always)]
            fn with_component(self, i: usize, value: Self::Component) -> Self {
                let (mut out, mut i) = (self, i);
                #(
                    if i < <#types as #cv>::COMPONENTS {
                        out.#members = #cv::with_component(out.#members, i, value);
                        return out;
                    }
                    i -= <#types as #cv>::COMPONENTS;
                )*
                let _ = (i, out);
                ::core::panic!("component index out of range")
            }

            #[inline(always)]
            fn splat_components(value: Self::Component) -> Self {
                Self { #(#members: #cv::splat_components(value),)* #fresh }
            }

            #[inline(always)]
            fn map_components<__F: #cvm::ComponentMap>(self) -> Self {
                Self { #(#members: #cv::map_components::<__F>(self.#members),)* #keep }
            }

            #[inline(always)]
            fn zip_components<__F: #cvm::ComponentZip>(self, other: Self) -> Self {
                Self { #(#members: #cv::zip_components::<__F>(self.#members, other.#members),)* #keep }
            }

            #[inline(always)]
            fn zip3_components<__F: #cvm::ComponentZip3>(self, b: Self, c: Self) -> Self {
                Self { #(#members: #cv::zip3_components::<__F>(self.#members, b.#members, c.#members),)* #keep }
            }

            #[inline(always)]
            fn fold_components<__F: #cvm::ComponentZip>(self, acc: Self::Component) -> Self::Component {
                #(let acc = #cv::fold_components::<__F>(self.#members, acc);)*
                acc
            }

            #[inline(always)]
            fn test_components<__T: #cvm::ComponentTest>(
                self,
                other: Self,
                acc: #cvm::ComponentMask<Self>,
            ) -> #cvm::ComponentMask<Self> {
                #(let acc = #cv::test_components::<__T>(self.#members, other.#members, acc);)*
                acc
            }
        }
    }
}

pub fn derive_error_norm(input: DeriveInput) -> TokenStream {
    let p = match parse(input, "ErrorNorm") {
        Ok(p) => p,
        Err(e) => return e.to_compile_error(),
    };
    let krate = &p.krate;
    let en = quote!(#krate::math::ErrorNorm);
    let cvm = quote!(#krate::vector::component);
    let mut generics = p.input.generics.clone();
    component_bounds(&p, &mut generics);
    {
        let wc = generics.make_where_clause();
        let mut seen: Vec<&Type> = Vec::new();
        for (_, ty) in &p.parts {
            if !seen.contains(&ty) {
                wc.predicates.push(parse_quote!(#ty: #en));
                seen.push(ty);
            }
        }
    }
    let (impl_g, ty_g, where_c) = generics.split_for_impl();
    let name = &p.input.ident;

    let members: Vec<&Member> = p.parts.iter().map(|(m, _)| m).collect();
    let types: Vec<&Type> = p.parts.iter().map(|(_, t)| t).collect();
    let skipped = &p.skipped;
    let keep = quote!(#(#skipped: self.#skipped,)*);
    let (m0, rest) = (members[0], &members[1..]);

    quote! {
        impl #impl_g #en for #name #ty_g #where_c {
            const ERROR_TERMS: usize = 0 #(+ <#types as #en>::ERROR_TERMS)*;

            #[inline(always)]
            fn error_abs(self) -> Self {
                Self { #(#members: #en::error_abs(self.#members),)* #keep }
            }

            #[inline(always)]
            fn within(self, scale: Self, tol: Self::Component) -> #cvm::ComponentMask<Self> {
                #en::within(self.#m0, scale.#m0, tol) #(& #en::within(self.#rest, scale.#rest, tol))*
            }

            #[inline(always)]
            fn exceeds(self, scale: Self, tol: Self::Component) -> #cvm::ComponentMask<Self> {
                #en::exceeds(self.#m0, scale.#m0, tol) #(| #en::exceeds(self.#rest, scale.#rest, tol))*
            }

            #[inline(always)]
            fn error_ratio_into(self, scale: Self, acc: Self::Component) -> Self::Component {
                #(let acc = #en::error_ratio_into(self.#members, scale.#members, acc);)*
                acc
            }

            #[inline(always)]
            fn error_sq_into(self, scale: Self, acc: Self::Component) -> Self::Component {
                #(let acc = #en::error_sq_into(self.#members, scale.#members, acc);)*
                acc
            }
        }
    }
}
