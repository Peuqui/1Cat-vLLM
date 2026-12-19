use std::env;
use std::path::PathBuf;

fn main() {
    // One backend library per architecture: ONECAT_SM_ARCH (70 by default, or 75) selects the
    // library this build links, `lib1cat_sm<arch>.so`, found through ONECAT_SM<arch>_LIB_DIR.
    println!("cargo:rerun-if-env-changed=ONECAT_SM_ARCH");
    let sm_arch = env::var("ONECAT_SM_ARCH").unwrap_or_else(|_| "70".to_string());
    assert!(
        matches!(sm_arch.as_str(), "70" | "75"),
        "ONECAT_SM_ARCH must be 70 or 75, got '{sm_arch}'"
    );
    let lib_dir_env = format!("ONECAT_SM{sm_arch}_LIB_DIR");
    let lib_name = format!("1cat_sm{sm_arch}");
    println!("cargo:rerun-if-env-changed={lib_dir_env}");

    let manifest_dir =
        PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set"));

    let header_dir = manifest_dir.join("../../csrc/sm70/include/onecat");
    if header_dir.exists() {
        println!("cargo:rerun-if-changed={}", header_dir.display());
    }

    let lib_dir = if let Ok(custom) = env::var(&lib_dir_env) {
        PathBuf::from(custom)
    } else {
        let candidates = [
            manifest_dir.join("../../build/cpp"),
            manifest_dir.join("../../build/csrc/sm70"),
            manifest_dir.join("../../build/sm70"),
            manifest_dir.join("../../build/sm75"),
            manifest_dir.join("../../build"),
        ];
        // A directory that holds this architecture's library wins over one that merely exists,
        // so a build/cpp of the other architecture is never picked for it.
        let holds_lib = |p: &PathBuf| p.join(format!("lib{lib_name}.so")).exists();
        candidates
            .iter()
            .find(|p| holds_lib(p))
            .or_else(|| candidates.iter().find(|p| p.exists()))
            .cloned()
            .unwrap_or_else(|| manifest_dir.join("../../build/csrc/sm70"))
    };

    let canonical_dir = lib_dir.canonicalize().unwrap_or(lib_dir);
    let lib_dir_str = canonical_dir.to_string_lossy();

    println!("cargo:rustc-link-search=native={lib_dir_str}");
    println!("cargo:rustc-link-lib=dylib={lib_name}");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_str}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
    } else if target_os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir_str}");
    }
}
