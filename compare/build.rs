fn main() {
    println!("cargo:rerun-if-env-changed=CMP_LIB");
    let d = std::env::var("CMP_LIB").expect("build with build.sh");
    println!("cargo:rerun-if-changed={d}/libcmp.a");
    println!("cargo:rustc-link-search=native={d}");
    println!("cargo:rustc-link-arg=-Wl,--gc-sections");
    println!("cargo:rustc-link-lib=static=cmp");
    let kind = if std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default().contains("crt-static") { "static=" } else { "" };
    if kind.is_empty() { println!("cargo:rustc-link-lib=stdc++") } else {
        // g++ knows where the static version is
        let o = std::process::Command::new("g++").arg("-print-file-name=libstdc++.a").output().unwrap();
        let p = String::from_utf8(o.stdout).unwrap();
        println!("cargo:rustc-link-search=native={}", std::path::Path::new(p.trim()).parent().unwrap().display());
        println!("cargo:rustc-link-lib=static=stdc++");
    }
}
