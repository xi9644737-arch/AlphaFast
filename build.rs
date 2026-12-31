// Optional native numeric bridge. It does not implement model behavior or
// depend on Python. Without an explicit LibTorch SDK, use tch's exact serial
// autograd implementation (e.g. a downstream cargo setup without headers).
fn main() {
    println!("cargo:rustc-check-cfg=cfg(undefined_batched_vjp)");
    println!("cargo:rerun-if-changed=tools/native_batched_vjp.cpp");
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    let Some(root)=std::env::var_os("LIBTORCH") else{return};
    let root=std::path::PathBuf::from(root);
    let include=root.join("include");
    if !include.join("ATen/LegacyVmapMode.h").is_file(){return}
    let mut cc=cc::Build::new();
    cc.cpp(true).file("tools/native_batched_vjp.cpp").include(&include)
        .include(include.join("torch/csrc/api/include"));
    if std::env::var("CARGO_CFG_TARGET_ENV").ok().as_deref()==Some("msvc") {
        cc.flag_if_supported("/std:c++20").flag_if_supported("/EHsc").define("NOMINMAX",None);
    }else{
        cc.flag_if_supported("-std=c++17");
        if let Ok(v)=std::env::var("LIBTORCH_CXX11_ABI"){cc.define("_GLIBCXX_USE_CXX11_ABI",Some(v.as_str()));}
    }
    cc.compile("undefined_native_vjp");
    println!("cargo:rustc-cfg=undefined_batched_vjp");
}
