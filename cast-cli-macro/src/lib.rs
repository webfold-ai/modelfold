//! Proc-macro implementation for [`cast::cli::main`] and [`cast::cli::cli`].
//!
//! See `modelfold::cast::cli` for the user-facing docs. This crate is the
//! `proc-macro = true` sub-crate the runtime crate re-exports from. It exists
//! in its own crate because proc-macro crates cannot be regular libraries —
//! Rust requires `proc-macro = true` on a dedicated crate. Path-only dep
//! from `modelfold`, not in workspace members.

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as TokenStream2};
use quote::{format_ident, quote};
use syn::{
    parse::{Parse, ParseStream},
    parse_macro_input,
    spanned::Spanned,
    FnArg, ItemFn, LitBool, LitFloat, LitInt, LitStr, MetaList, Pat, Token,
};

// ---------------------------------------------------------------------------
// #[cli::main(name = "...", about = "...")]  on a `fn main(...)`.
// ---------------------------------------------------------------------------

/// Declarative arg-parse attribute. Wraps `fn main(<params with #[cli(...)]>)`
/// into a generated module that exposes:
///
///   * `pub struct Fields`         — typed parsed-fields struct.
///   * `pub fn parse(args)`        — pure parser, returns `Result<Fields, String>`.
///   * `pub fn dispatch(args) -> i32` — entry-point logic, returns exit code.
///   * `pub fn main()`             — calls `dispatch()` on real argv and exits.
#[proc_macro_attribute]
pub fn main(attr: TokenStream, item: TokenStream) -> TokenStream {
    let main_attr = match syn::parse2::<MainAttr>(attr.into()) {
        Ok(a) => a,
        Err(e) => return e.to_compile_error().into(),
    };
    let input_fn = parse_macro_input!(item as ItemFn);

    match expand_main(&main_attr, &input_fn) {
        Ok(ts) => ts.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

// ---------------------------------------------------------------------------
// #[cli(positional)] / #[cli(long = "...", default = "...")]  on a parameter.
// ---------------------------------------------------------------------------

/// Marker attribute on each parameter. The `main` macro reads these from the
/// function signature; this attribute itself just passes the parameter through.
#[proc_macro_attribute]
pub fn cli(_attr: TokenStream, item: TokenStream) -> TokenStream {
    item
}

// ---------------------------------------------------------------------------
// Parsing of `#[cli::main(name = "...", about = "...")]`.
// ---------------------------------------------------------------------------

struct MainAttr {
    name: String,
    about: String,
}

impl Parse for MainAttr {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut name: Option<String> = None;
        let mut about: String = String::new();

        while !input.is_empty() {
            let key: syn::Ident = input.parse()?;
            if key == "name" {
                let _eq: Token![=] = input.parse()?;
                let lit: LitStr = input.parse()?;
                name = Some(lit.value());
            } else if key == "about" {
                let _eq: Token![=] = input.parse()?;
                let lit: LitStr = input.parse()?;
                about = lit.value();
            } else {
                return Err(syn::Error::new(
                    key.span(),
                    "expected `name = \"...\"` or `about = \"...\"`",
                ));
            }
            if !input.is_empty() {
                let _comma: Token![,] = input.parse()?;
            }
        }

        let name =
            name.ok_or_else(|| syn::Error::new(Span::call_site(), "missing `name = \"...\"`"))?;
        Ok(MainAttr { name, about })
    }
}

// ---------------------------------------------------------------------------
// Per-field spec extracted from each parameter's `#[cli(...)]`.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct CliField {
    is_positional: bool,
    long: Option<String>,
    default: Option<String>,
    help: Option<String>,
}

fn parse_cli_list(list: &MetaList, out: &mut CliField) -> syn::Result<()> {
    list.parse_nested_meta(|m| {
        if m.path.is_ident("positional") {
            out.is_positional = true;
            Ok(())
        } else if m.path.is_ident("long") {
            let lit: LitStr = m.value()?.parse()?;
            out.long = Some(lit.value());
            Ok(())
        } else if m.path.is_ident("default") {
            let lit: LitStr = m.value()?.parse()?;
            out.default = Some(lit.value());
            Ok(())
        } else if m.path.is_ident("help") {
            let lit: LitStr = m.value()?.parse()?;
            out.help = Some(lit.value());
            Ok(())
        } else {
            Err(m.error(
                "unknown #[cli(...)] key (expected `positional`, `long`, `default`, or `help`)",
            ))
        }
    })
}

// ---------------------------------------------------------------------------
// Per-parameter spec (name, type, parsed `#[cli(...)]`).
// ---------------------------------------------------------------------------

struct ParamSpec {
    pat_ident: syn::Ident,
    ty: syn::Type,
    cli: CliField,
}

fn extract_params(input: &ItemFn) -> syn::Result<Vec<ParamSpec>> {
    let mut out = Vec::new();
    for arg in &input.sig.inputs {
        let FnArg::Typed(pat_type) = arg else {
            return Err(syn::Error::new(arg.span(), "expected typed parameter"));
        };
        let Pat::Ident(pat_ident) = &*pat_type.pat else {
            return Err(syn::Error::new(
                pat_type.pat.span(),
                "expected simple identifier parameter (e.g. `csv: PathBuf`)",
            ));
        };

        let mut cli = CliField::default();
        let mut found_cli = false;
        for attr in &pat_type.attrs {
            if attr.path().is_ident("cli") {
                if found_cli {
                    return Err(syn::Error::new(
                        attr.span(),
                        "duplicate `#[cli(...)]` on parameter",
                    ));
                }
                found_cli = true;
                match &attr.meta {
                    syn::Meta::List(list) => parse_cli_list(list, &mut cli)?,
                    other => {
                        return Err(syn::Error::new(other.span(), "expected `#[cli(...)]`"));
                    }
                }
            }
        }
        if !found_cli {
            return Err(syn::Error::new(
                pat_ident.span(),
                "missing `#[cli(...)]` attribute on parameter",
            ));
        }

        out.push(ParamSpec {
            pat_ident: pat_ident.ident.clone(),
            ty: (*pat_type.ty).clone(),
            cli,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Default-value conversion: string literal → typed expression.
// ---------------------------------------------------------------------------

fn last_segment(ty: &syn::Type) -> Option<String> {
    if let syn::Type::Path(p) = ty {
        p.path.segments.last().map(|s| s.ident.to_string())
    } else {
        None
    }
}

fn default_expr(ty: &syn::Type, default: &str) -> TokenStream2 {
    let seg = last_segment(ty).unwrap_or_default();
    match seg.as_str() {
        "String" => quote! { (#default).to_string() },
        "usize" => {
            let lit: LitInt =
                syn::parse_str(default).unwrap_or_else(|_| LitInt::new("0", Span::call_site()));
            quote! { #lit }
        }
        "u64" => {
            let lit: LitInt =
                syn::parse_str(default).unwrap_or_else(|_| LitInt::new("0", Span::call_site()));
            quote! { #lit }
        }
        "u32" => {
            let lit: LitInt =
                syn::parse_str(default).unwrap_or_else(|_| LitInt::new("0", Span::call_site()));
            quote! { #lit }
        }
        "i64" => {
            let lit: LitInt =
                syn::parse_str(default).unwrap_or_else(|_| LitInt::new("0", Span::call_site()));
            quote! { #lit }
        }
        "i32" => {
            let lit: LitInt =
                syn::parse_str(default).unwrap_or_else(|_| LitInt::new("0", Span::call_site()));
            quote! { #lit }
        }
        "f64" => {
            let lit: LitFloat =
                syn::parse_str(default).unwrap_or_else(|_| LitFloat::new("0.0", Span::call_site()));
            quote! { #lit }
        }
        "f32" => {
            let lit: LitFloat =
                syn::parse_str(default).unwrap_or_else(|_| LitFloat::new("0.0", Span::call_site()));
            quote! { #lit }
        }
        "bool" => {
            let b = default.parse::<bool>().unwrap_or(false);
            let bl = LitBool::new(b, Span::call_site());
            quote! { #bl }
        }
        "PathBuf" => quote! { std::path::PathBuf::from(#default) },
        _ => quote! { (#default).to_string() },
    }
}

// ---------------------------------------------------------------------------
// Macro entry: emit `mod <name> { ... }` + top-level `fn main()`.
// ---------------------------------------------------------------------------

fn expand_main(attr: &MainAttr, input: &ItemFn) -> syn::Result<TokenStream2> {
    let name = attr.name.clone();
    let about = attr.about.clone();

    if input.sig.inputs.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.sig,
            "#[cli::main] fn main() needs at least one `#[cli(...)]` parameter",
        ));
    }

    let params = extract_params(input)?;
    let user_body = &input.block;
    let user_ret_ty: TokenStream2 = match &input.sig.output {
        syn::ReturnType::Default => quote! { () },
        syn::ReturnType::Type(_, ty) => quote! { #ty },
    };

    // Force `non_snake_case` allow so user-supplied names like
    // `"AEMO-Demand"` don't break the build.
    let mod_ident = format_ident!("{}", sanitize_ident(&name));

    let positional_count: usize = params.iter().filter(|p| p.cli.is_positional).count();
    if positional_count > 1 {
        let span = params
            .iter()
            .find(|p| p.cli.is_positional)
            .map(|p| p.pat_ident.span())
            .unwrap_or_else(Span::call_site);
        return Err(syn::Error::new(
            span,
            "only one `#[cli(positional)]` parameter is supported",
        ));
    }

    // ------------------------------------------------------------------
    // Emit pieces.
    // ------------------------------------------------------------------

    let mut field_struct = TokenStream2::new();
    let mut default_inits = TokenStream2::new();
    let mut parse_steps = TokenStream2::new();
    let mut usage_positional = TokenStream2::new();
    let mut usage_flags = TokenStream2::new();
    let mut struct_fields = TokenStream2::new();
    let mut destructure_fields = TokenStream2::new();

    for p in &params {
        let fname = &p.pat_ident;
        let ty = &p.ty;
        let cli = &p.cli;

        field_struct.extend(quote! { pub #fname: #ty, });
        struct_fields.extend(quote! { #fname, });
        destructure_fields.extend(quote! { #fname, });

        if cli.is_positional {
            // Positional: typed default (empty/0/false), then parse from args.
            default_inits.extend(
                quote! { let mut #fname: #ty = <#ty as ::std::default::Default>::default(); },
            );

            // The positional is the first non-flag arg, with flag values
            // (args immediately following a known `--flag`) skipped. The
            // set of flag names is built at expansion time below.
            parse_steps.extend(quote! {
                let mut __found_positional = false;
                let mut __i: usize = 1;
                while __i < args.len() {
                    let __a = &args[__i];
                    if __a.starts_with("--") {
                        // Flag — skip it and its value (if any).
                        __i += 1;
                        if __i < args.len() && !args[__i].starts_with("--") {
                            __i += 1;
                        }
                    } else {
                        #fname = __a.parse::<#ty>().map_err(|_|
                            format!("invalid positional <{}>: {}", stringify!(#fname), __a)
                        )?;
                        __found_positional = true;
                        break;
                    }
                }
                if !__found_positional {
                    return Err(format!("missing positional <{}>", stringify!(#fname)));
                }
            });

            usage_positional.extend(quote! {
                __positional.push(format!("<{}>", stringify!(#fname).to_uppercase()));
            });
        } else {
            let long = cli.long.clone().unwrap_or_else(|| p.pat_ident.to_string());
            let default_str = cli.default.clone().ok_or_else(|| {
                syn::Error::new(
                    p.pat_ident.span(),
                    "non-positional `#[cli(...)]` requires `default = \"...\"`",
                )
            })?;

            let init = default_expr(ty, &default_str);
            default_inits.extend(quote! { let mut #fname: #ty = #init; });

            let flag = format!("--{}", long);
            let seg = last_segment(ty).unwrap_or_default();
            let body = match seg.as_str() {
                "String" => quote! {
                    for __w in args.windows(2) {
                        if __w[0] == #flag {
                            #fname = __w[1].clone();
                            break;
                        }
                    }
                },
                "PathBuf" => quote! {
                    for __w in args.windows(2) {
                        if __w[0] == #flag {
                            #fname = std::path::PathBuf::from(&__w[1]);
                            break;
                        }
                    }
                },
                "bool" => quote! {
                    for __w in args.windows(2) {
                        if __w[0] == #flag {
                            #fname = matches!(__w[1].as_str(), "1" | "true" | "yes" | "on");
                            break;
                        }
                    }
                },
                // Numeric / any FromStr type — fall back to default on bad.
                _ => quote! {
                    for __w in args.windows(2) {
                        if __w[0] == #flag {
                            if let Ok(__v) = __w[1].parse::<#ty>() {
                                #fname = __v;
                            }
                            break;
                        }
                    }
                },
            };
            parse_steps.extend(body);

            usage_flags.extend(quote! {
                __flags.push(format!("[--{} {}]", #long, #default_str));
            });
        }
    }

    // about_for_main is appended to the usage line as a second line.
    let about_line = if about.is_empty() {
        quote! { std::string::String::new() }
    } else {
        quote! { format!("\n  {}", #about) }
    };

    let usage_construction = quote! {
        let mut __positional: std::vec::Vec<std::string::String> = std::vec::Vec::new();
        #usage_positional
        let mut __flags: std::vec::Vec<std::string::String> = std::vec::Vec::new();
        #usage_flags
        let __usage: std::string::String = format!(
            "Usage: {} {}{}{}",
            #name,
            __positional.join(" "),
            if __flags.is_empty() {
                std::string::String::new()
            } else {
                std::string::String::from(" ") + &__flags.join(" ")
            },
            #about_line
        );
    };

    // The user's body wrapped in a closure that has the user's return type.
    // `Ok(()) => 0` / `Err(e) => 1` mapping is in `dispatch` below.
    // Closure syntax: `|| -> ReturnType { body }()` (note the `->` is required
    // when the return type is non-inferrable — `|| Type { body }` is not valid).
    let body_call = quote! {
        let __r: #user_ret_ty = (|| -> #user_ret_ty { #user_body })();
    };

    // Top-level entry — delegates into the module.
    let top_main = quote! {
        fn main() {
            #mod_ident::main();
        }
    };

    let module_body = quote! {
        //! Generated by `#[cli::main]`. Do not edit.

        #[allow(dead_code, non_camel_case_types)]
        pub struct Fields {
            #field_struct
        }

        /// Pure parser. `args[0]` is the program name.
        pub fn parse(args: &[std::string::String]) -> ::std::result::Result<Fields, std::string::String> {
            #default_inits
            #parse_steps
            Ok(Fields { #struct_fields })
        }

        /// Dispatch the parsed args through the user's body. Returns the exit
        /// code; never calls `exit()`. Tests call this directly with a fake argv.
        pub fn dispatch(args: &[std::string::String]) -> i32 {
            #usage_construction

            // --help / -h short-circuits to a usage message.
            if args.iter().any(|__a| __a == "--help" || __a == "-h") {
                eprintln!("{}", __usage);
                return 0;
            }

            // Insufficient args: need at least the program name.
            if args.len() < 2 {
                eprintln!("{}", __usage);
                return 2;
            }

            match parse(args) {
                Ok(__fields) => {
                    let Fields { #destructure_fields } = __fields;
                    #body_call
                    match __r {
                        Ok(()) => 0,
                        Err(__e) => {
                            eprintln!("error: {}", __e);
                            1
                        }
                    }
                }
                Err(__e) => {
                    eprintln!("{}", __usage);
                    eprintln!("error: {}", __e);
                    2
                }
            }
        }

        /// Real `main` — calls `dispatch` and exits with the returned code.
        pub fn main() {
            let __args: std::vec::Vec<std::string::String> = std::env::args().collect();
            let __code = dispatch(&__args);
            if __code != 0 {
                std::process::exit(__code);
            }
        }
    };

    let module = quote! {
        #[allow(non_snake_case, dead_code)]
        pub mod #mod_ident {
            #module_body
        }
    };

    Ok(quote! {
        #module
        #top_main
    })
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

fn sanitize_ident(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.chars().next().unwrap().is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}
