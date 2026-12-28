use std::env;

fn main() {
    // blosc-src 0.3.9 lacks both fixes in third_party/c-blosc-patched/VENDORED.txt.
    println!("cargo:rerun-if-changed=c-blosc/blosc");
    println!("cargo:rerun-if-changed=rust/blosc-shuffle.c");
    println!("cargo:rerun-if-changed=third_party/c-blosc-patched");
    let mut build = cc::Build::new();
    build
        .include("c-blosc/blosc")
        .file("rust/blosc-shuffle.c")
        .file("third_party/c-blosc-patched/blosclz.c")
        .files(
            ["blosc", "fastcopy", "shuffle", "bitshuffle-generic"]
                .map(|name| format!("c-blosc/blosc/{name}.c")),
        );
    for (name, include) in [
        ("LZ4", "DEP_LZ4_INCLUDE"),
        ("ZLIB", "DEP_Z_INCLUDE"),
        ("ZSTD", "DEP_ZSTD_INCLUDE"),
    ] {
        build
            .define(&format!("HAVE_{name}"), None)
            .include(env::var_os(include).expect(include));
    }
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    for simd in ["sse2", "avx2"] {
        let upper = simd.to_uppercase();
        let disable = format!("DISABLE_NUMCODECS_{upper}");
        println!("cargo:rerun-if-env-changed={disable}");
        if features.split(',').any(|feature| feature == simd) && env::var_os(disable).is_none() {
            build
                .file(format!("c-blosc/blosc/shuffle-{simd}.c"))
                .file(format!("c-blosc/blosc/bitshuffle-{simd}.c"))
                .define(&format!("SHUFFLE_{upper}_ENABLED"), None)
                .define(&format!("__{upper}__"), None)
                .flag_if_supported(format!("-m{simd}"));
        }
    }
    build.compile("blosc");
}
