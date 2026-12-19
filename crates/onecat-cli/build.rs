// SPDX-License-Identifier: Apache-2.0
// Embed $ORIGIN and $ORIGIN/../lib RUNPATH into the `onecat` executable so
// co-located `lib1cat_sm70.so` / `lib1cat_sm75.so` (and bundled CUDA runtime libs) resolve with zero
// LD_LIBRARY_PATH.
// When `ONECAT_RELEASE_BUILD=1` is set, omit the absolute build-directory RPATH so release
// binaries contain no build-host filesystem paths.

fn main() {
    // The library directory variable is the one of the architecture this build links:
    // ONECAT_SM70_LIB_DIR, or ONECAT_SM75_LIB_DIR for ONECAT_SM_ARCH=75.
    println!("cargo:rerun-if-env-changed=ONECAT_SM_ARCH");
    let sm_arch = std::env::var("ONECAT_SM_ARCH").unwrap_or_else(|_| "70".to_string());
    let lib_dir_env = format!("ONECAT_SM{sm_arch}_LIB_DIR");
    println!("cargo:rerun-if-env-changed={lib_dir_env}");
    println!("cargo:rerun-if-env-changed=ONECAT_RELEASE_BUILD");
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib");
        let release_build = std::env::var("ONECAT_RELEASE_BUILD")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));
        if !release_build
            && let Ok(dir) = std::env::var(&lib_dir_env)
            && !dir.is_empty()
        {
            println!("cargo:rustc-link-arg-bins=-Wl,-rpath,{dir}");
        }
    }
}
