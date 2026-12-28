fn main(){if std::env::var("CARGO_FEATURE_ATEN").is_ok(){println!("cargo:rustc-link-search=native={}/native",std::env::var("CARGO_MANIFEST_DIR").unwrap());}}
