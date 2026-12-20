//! Build script for `xybrid-whisper-sys`.
//!
//! Compiles whisper.cpp's library — a single translation unit,
//! `src/whisper.cpp` — against the ggml that `xybrid-llama-sys` has already
//! built, and emits the link directives that resolve `libwhisper`.
//!
//! # The invariant
//!
//! **Exactly one ggml in the binary.** `llm-llamacpp` already links
//! `libggml{,-base,-cpu}.a` on every shipped platform; whisper.cpp must consume
//! that ggml and never configure its own bundled copy. Everything unusual about
//! this script follows from that one rule:
//!
//!   - `cc`, not `cmake`. Upstream's `src/CMakeLists.txt` builds `libwhisper`
//!     from exactly one source file plus headers, linking `ggml` and `Threads`.
//!     Nothing is generated at configure time, so `cc::Build` is sufficient —
//!     and running whisper's CMake would pull in `ggml/` as a subdirectory.
//!   - Headers and archives come from `DEP_LLAMA_SRC` / `DEP_LLAMA_ROOT`,
//!     forwarded by `xybrid-llama-sys` because it declares `links = "llama"`,
//!     and so does the ggml link line, `DEP_LLAMA_GGML_LINK_LIBS`: the ggml
//!     archives of that build's profile (a GPU backend included) and the
//!     libraries they need, resolved from its `native-build.json`.
//!   - [`assert_no_bundled_ggml`] fails the build if a ggml source file ever
//!     reaches the compile. The compatibility this crate relies on is
//!     *incidental* (whisper v1.9.2 targets ggml 0.18.1 and merely happens to
//!     use nothing newer than the pinned llama's 0.11.0 at the library level),
//!     so a future whisper bump must fail loudly rather than silently
//!     duplicating ggml.
//!
//! # Vendor location
//!
//! Pinned upstream tag `v1.9.2` (commit
//! `306c88f4d1286aec1bf96e544632897886af5501`). Source lives at workspace
//! `vendor/whisper-cpp/`, alongside `vendor/llama-cpp/`. Lookup order mirrors
//! `xybrid-llama-sys`:
//!
//!   1. `<workspace_root>/vendor/whisper-cpp/` — canonical, populated by
//!      `git submodule update --init`.
//!   2. Pinned-commit clone into `$OUT_DIR/whisper.cpp` — fallback for
//!      consumers without submodule access (crates.io tarball, pub cache).
//!
//! # Gating
//!
//! If the `bindings` cargo feature is off, this script is a no-op, so
//! `cargo check --workspace` never invokes a C++ compiler.

use std::env;
use std::path::{Path, PathBuf};
use std::process;

const WHISPER_CPP_REPO: &str = "https://github.com/ggml-org/whisper.cpp";
/// Pinned whisper.cpp upstream — keep in sync with the git submodule SHA in
/// `.gitmodules` / `git submodule status`. This is tag `v1.9.2`.
const WHISPER_CPP_COMMIT: &str = "306c88f4d1286aec1bf96e544632897886af5501";

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=XYBRID_WHISPER_SYS_WORKSPACE_ROOT");

    // Feature gate — keep the crate a no-op for default builds, so a CI runner
    // without a C++ toolchain can still `cargo check --workspace`.
    if env::var_os("CARGO_FEATURE_BINDINGS").is_none() {
        return;
    }

    compile_whisper_cpp();
}

/// Walk up from this crate's manifest dir to the workspace root (the directory
/// whose `Cargo.toml` contains a `[workspace]` table). Mirrors
/// `xybrid-llama-sys`'s resolution, including the explicit env escape hatch for
/// package managers and unusual layouts.
fn workspace_root(manifest_dir: &Path) -> PathBuf {
    if let Ok(root) = env::var("XYBRID_WHISPER_SYS_WORKSPACE_ROOT") {
        let explicit = PathBuf::from(root);
        if !explicit.as_os_str().is_empty() {
            return explicit;
        }
    }

    let mut dir = manifest_dir.to_path_buf();
    for _ in 0..6 {
        let Some(parent) = dir.parent() else { break };
        let candidate = parent.join("Cargo.toml");
        if candidate.exists() {
            if let Ok(content) = std::fs::read_to_string(&candidate) {
                if content.lines().any(|line| line.trim() == "[workspace]") {
                    return parent.to_path_buf();
                }
            }
        }
        dir = parent.to_path_buf();
    }
    manifest_dir.join("..").join("..")
}

/// Abort with a framed, actionable message. Build-script failures are otherwise
/// easy to lose in cargo's output.
fn fail(title: &str, details: &[String]) -> ! {
    const RULE: &str = "========================================================";
    println!("cargo:warning={RULE}");
    println!("cargo:warning=ERROR: {title}");
    println!("cargo:warning={RULE}");
    for line in details {
        println!("cargo:warning={line}");
    }
    println!("cargo:warning={RULE}");
    process::exit(1);
}

fn compile_whisper_cpp() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("cargo sets it"));
    let root = workspace_root(&manifest_dir);

    // `xybrid-llama-sys` forwards these because it declares `links = "llama"`.
    // Their absence means the llama build script did not run its `bindings`
    // path, so there is no ggml to link against — a configuration error, not
    // something to paper over by building our own.
    let llama_src = env::var("DEP_LLAMA_SRC")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            fail(
                "xybrid-whisper-sys: no ggml to build against",
                &[
                    "DEP_LLAMA_SRC is unset, which means xybrid-llama-sys did not run".into(),
                    "its native build. whisper.cpp is compiled against the ggml that".into(),
                    "llama.cpp provides — it never builds its own copy.".into(),
                    String::new(),
                    "Enable the `llm-llamacpp` feature alongside `asr-whispercpp`.".into(),
                ],
            )
        });
    let llama_root = env::var("DEP_LLAMA_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            fail(
                "xybrid-whisper-sys: no ggml archives to link",
                &["DEP_LLAMA_ROOT is unset; see the DEP_LLAMA_SRC diagnostic above.".into()],
            )
        });

    // Source-lookup order (see header comment).
    let vendored = root.join("vendor").join("whisper-cpp");
    let whisper_dir = if vendored.join("CMakeLists.txt").exists() {
        vendored
    } else {
        clone_pinned_commit(&out_dir)
    };

    println!("cargo:rerun-if-changed={}", whisper_dir.display());

    let ggml_include = llama_src.join("ggml").join("include");
    if !ggml_include.join("ggml.h").exists() {
        fail(
            "xybrid-whisper-sys: ggml headers not found",
            &[
                format!("Looked in: {}", ggml_include.display()),
                "This path comes from xybrid-llama-sys's DEP_LLAMA_SRC metadata.".into(),
            ],
        );
    }

    // Forwarded by xybrid-llama-sys (`links = "llama"`) once it has resolved an
    // NDK. Absent on non-Android builds, which is exactly when it is unused.
    let ndk_root = env::var("DEP_LLAMA_NDK").ok();
    generate_bindings(&whisper_dir, &ggml_include, &out_dir, ndk_root.as_deref());

    let source = whisper_dir.join("src").join("whisper.cpp");
    assert_no_bundled_ggml(&whisper_dir, &source);

    // Upstream's CMake injects this as a private compile definition
    // (`WHISPER_VERSION="${PROJECT_VERSION}"`), and `whisper_version()` returns
    // it. Parse it out of the vendored CMakeLists rather than hardcoding, so it
    // can never drift from whatever the submodule is pinned to.
    let version = project_version(&whisper_dir);

    let mut build = cc::Build::new();
    build
        // whisper-arch.h includes C++ headers before whisper.cpp defines this
        // itself. Define it from the command line so Windows CRT headers expose
        // M_PI from their first inclusion. The empty replacement matches the
        // later source definition without producing a redefinition warning.
        .define("_USE_MATH_DEFINES", "")
        .define("WHISPER_VERSION", format!("\"{version}\"").as_str())
        .cpp(true)
        // Upstream pins C++11 for `whisper` with a "don't bump" comment in
        // src/CMakeLists.txt; C++17 is what the rest of our native surface
        // uses and is a superset for this translation unit.
        .std("c++17")
        .file(&source)
        .include(whisper_dir.join("include"))
        .include(whisper_dir.join("src"))
        .include(&ggml_include);

    // Upstream's CMake compiles the library with warnings-as-information only;
    // ours is a vendored third-party TU, so silence the noise rather than let
    // it drown real diagnostics from first-party code.
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        build.flag_if_supported("-Wno-unused-function");
        build.flag_if_supported("-Wno-unused-variable");
        build.flag_if_supported("-Wno-deprecated-declarations");
    }

    let coreml = coreml_enabled();
    if coreml {
        // What upstream's src/CMakeLists.txt adds to the whisper target for
        // WHISPER_COREML and WHISPER_COREML_ALLOW_FALLBACK.
        build
            .define("WHISPER_USE_COREML", None)
            .define("WHISPER_COREML_ALLOW_FALLBACK", None);
    }

    build.compile("whisper");
    if coreml {
        compile_coreml_encoder(&manifest_dir, &whisper_dir);
    }

    // `cc::Build::compile` already emitted `-lwhisper` plus its search path.
    // Re-emit the ggml archives AFTER it: GNU ld resolves static archives left
    // to right, and cargo emits a dependency's link flags before its
    // dependents', so xybrid-llama-sys's `-lggml` lands too early to satisfy
    // whisper's references. Getting the order wrong is a link failure on Linux.
    // The archives, their order and the platform libraries after them (the
    // C++ runtime, Apple's frameworks, the Vulkan loader) come from
    // xybrid-llama-sys's `DEP_LLAMA_GGML_LINK_LIBS`, so they always match the
    // ggml it built, GPU backend included.
    //
    // The `-bundle` modifier is load-bearing. Repeating an archive is free for
    // an executable or a cdylib, because ld only pulls members that resolve a
    // pending undefined symbol. It is NOT free for a `staticlib`: rustc bundles
    // every member of every named archive into the output `.a`, so a plain
    // repeat lands a second copy of all of ggml and the final link dies with
    // ~1300 duplicate symbols. That is the Flutter macOS/iOS path.
    // `-bundle` keeps the ordering fix while leaving the single copy that
    // xybrid-llama-sys bundles as the only one in the archive.
    println!(
        "cargo:rustc-link-search=native={}/lib",
        llama_root.display()
    );
    println!(
        "cargo:rustc-link-search=native={}/lib64",
        llama_root.display()
    );
    println!("cargo:rustc-link-search=native={}", llama_root.display());
    for library in ggml_link_libs() {
        println!("cargo:rustc-link-lib={library}");
    }
}

/// The ggml link line `xybrid-llama-sys` publishes as
/// `DEP_LLAMA_GGML_LINK_LIBS`, comma-separated `kind=name` entries in link
/// order, as `cargo:rustc-link-lib` values. Its static archives become
/// `static:-bundle=`: whisper.cpp only re-orders them, and xybrid-llama-sys
/// already bundles the one copy a staticlib may carry.
fn ggml_link_libs() -> Vec<String> {
    let line = env::var("DEP_LLAMA_GGML_LINK_LIBS").unwrap_or_else(|_| {
        fail(
            "xybrid-whisper-sys: no ggml link line",
            &[
                "DEP_LLAMA_GGML_LINK_LIBS is unset, so xybrid-llama-sys did not publish".into(),
                "the ggml archives whisper.cpp links against. Build both crates from".into(),
                "the same xybrid release.".into(),
            ],
        )
    });
    line.split(',')
        .filter(|entry| !entry.is_empty())
        .map(|entry| match entry.strip_prefix("static=") {
            Some(archive) => format!("static:-bundle={archive}"),
            None => entry.to_string(),
        })
        .collect()
}

/// Whether to build whisper.cpp's Core ML encoder: the `coreml` feature, on
/// iOS. Elsewhere the feature is a no-op — on macOS Metal is the faster
/// encoder, and Bazel builds the bridge for iOS only, so cargo matches it.
fn coreml_enabled() -> bool {
    env::var_os("CARGO_FEATURE_COREML").is_some()
        && env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("ios")
}

/// Compile xybrid's Core ML encoder bridge, `native/xybrid-whisper-coreml.mm`.
///
/// It implements the C ABI whisper.cpp declares in `coreml/whisper-encoder.h`
/// in place of upstream's `src/coreml/*` sources, none of which are compiled:
/// upstream's bridge ignores prediction errors and copies unchecked output, and
/// its compat category replaces Core ML's async prediction methods process-wide.
/// See the file's header for what the replacement checks. Called after the
/// whisper archive is emitted, so the bridge it references links after it.
fn compile_coreml_encoder(manifest_dir: &Path, whisper_dir: &Path) {
    let native = manifest_dir.join("native");
    println!("cargo:rerun-if-changed={}", native.display());

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .flag("-fobjc-arc")
        // The shipped bindings target iOS 16, but a cargo build of this crate
        // can target an older iOS through IPHONEOS_DEPLOYMENT_TARGET; every
        // newer API must sit behind @available.
        .flag("-Werror=unguarded-availability-new")
        .include(&native)
        .include(whisper_dir.join("src"))
        .file(native.join("xybrid-whisper-coreml.mm"))
        .compile("xybrid-whisper-coreml");

    println!("cargo:rustc-link-lib=framework=CoreML");
    println!("cargo:rustc-link-lib=framework=Foundation");
}

/// Read `project("whisper.cpp" VERSION x.y.z)` out of the vendored
/// `CMakeLists.txt`.
///
/// This is the value upstream compiles into the library as `WHISPER_VERSION`
/// and returns from `whisper_version()`. Deriving it from the source tree keeps
/// it correct across submodule bumps without a second thing to remember to
/// update.
fn project_version(whisper_dir: &Path) -> String {
    const FALLBACK: &str = "unknown";
    let Ok(text) = std::fs::read_to_string(whisper_dir.join("CMakeLists.txt")) else {
        return FALLBACK.to_string();
    };

    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("project(") else {
            continue;
        };
        let Some((_, after)) = rest.split_once("VERSION") else {
            continue;
        };
        let version = after.trim().trim_end_matches(')').trim();
        if !version.is_empty() && version.starts_with(|c: char| c.is_ascii_digit()) {
            return version.to_string();
        }
    }

    println!(
        "cargo:warning=xybrid-whisper-sys: could not parse the whisper.cpp project version from {}; \
         whisper_version() will report \"{FALLBACK}\"",
        whisper_dir.join("CMakeLists.txt").display()
    );
    FALLBACK.to_string()
}

/// Fail if anything under the whisper source tree's bundled `ggml/` directory
/// would be compiled, or if the file we do compile went missing.
///
/// The ggml compatibility this crate relies on is incidental, not contractual:
/// whisper v1.9.2 is written against ggml 0.18.1 and merely happens to use
/// nothing newer than the pinned llama's 0.11.0 at the library level. A future
/// whisper bump must break the build loudly instead of quietly configuring a
/// second ggml and shipping two copies.
fn assert_no_bundled_ggml(whisper_dir: &Path, source: &Path) {
    if !source.exists() {
        fail(
            "xybrid-whisper-sys: whisper.cpp source file missing",
            &[
                format!("Expected: {}", source.display()),
                "Upstream may have split the library across multiple translation".into(),
                "units. If so, this build script needs updating — do NOT switch to".into(),
                "whisper's CMake, which would configure its bundled ggml.".into(),
            ],
        );
    }

    let bundled_ggml = whisper_dir.join("ggml");
    if bundled_ggml.exists() {
        // Its presence on disk is expected (it is part of the upstream tree).
        // What must never happen is it reaching the compile — assert that the
        // one file we build lives outside it.
        let inside = source.starts_with(&bundled_ggml);
        if inside {
            fail(
                "xybrid-whisper-sys: would compile whisper's bundled ggml",
                &[
                    format!("Source: {}", source.display()),
                    format!("Bundled ggml: {}", bundled_ggml.display()),
                    "This crate links the ggml that xybrid-llama-sys builds. Two".into(),
                    "ggml copies in one binary is the failure mode the whole design".into(),
                    "exists to prevent.".into(),
                ],
            );
        }
    }
}

/// Generate the FFI surface from `wrapper.h`. whisper.cpp's public header is
/// already plain C behind `extern "C"`, so unlike the llama.cpp side there is
/// no first-party `_c` shim to declare — `wrapper.h` only sets the include
/// order up for bindgen.
fn generate_bindings(
    whisper_dir: &Path,
    ggml_include: &Path,
    out_dir: &Path,
    ndk_root: Option<&str>,
) {
    let builder = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg(format!("-I{}", whisper_dir.join("include").display()))
        .clang_arg(format!("-I{}", ggml_include.display()))
        // Keep the surface to whisper's own world. `ggml_.*` is deliberately
        // not allowlisted: no consumer references a ggml symbol directly, and
        // allowlisting it would create a second Rust-side definition of types
        // xybrid-llama-sys already owns.
        .allowlist_function("whisper_.*")
        .allowlist_type("whisper_.*")
        .allowlist_var("WHISPER_.*")
        // This output is also committed for Bazel and compiled for every
        // supported target. Bindgen's layout tests bake in the generator
        // host's pointer width, so a 64-bit snapshot cannot compile for
        // Android armv7. The #[repr(C)] declarations themselves remain
        // target-correct because pointers and usize retain their native size.
        .layout_tests(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()));

    let bindings = with_cross_compile_sysroot(builder, ndk_root)
        .generate()
        .unwrap_or_else(|e| fail("xybrid-whisper-sys: bindgen failed", &[format!("{e}")]));

    bindings
        .write_to_file(out_dir.join("bindings.rs"))
        .unwrap_or_else(|e| {
            fail(
                "xybrid-whisper-sys: could not write bindings.rs",
                &[format!("{e}")],
            )
        });
}

/// Point libclang at the target's sysroot.
///
/// bindgen drives libclang, which resolves `<stdio.h>` (reached through
/// `ggml.h`) against its OWN sysroot — the host's. On any cross-build that is
/// the wrong one, and the parse fails with `fatal error: 'stdio.h' file not
/// found` before a single binding is emitted.
///
/// This mirrors the same block in `crates/llama-cpp-sys/build.rs`; the two must
/// stay in sync. The NDK path is not re-detected here — it arrives as
/// `DEP_LLAMA_NDK` from that crate's `links = "llama"` metadata, so there is
/// exactly one NDK-resolution implementation in the workspace.
fn with_cross_compile_sysroot(
    mut builder: bindgen::Builder,
    ndk_root: Option<&str>,
) -> bindgen::Builder {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target = env::var("TARGET").unwrap_or_default();

    // clang 21+ rejects Rust's `-sim` simulator triples verbatim and wants the
    // canonical `<arch>-apple-<os>-simulator` form (`arm64` is clang's spelling
    // of `aarch64`). Device and other triples pass through unchanged.
    let clang_target = match target.strip_suffix("-sim") {
        Some(base) => format!("{}-simulator", base.replace("aarch64", "arm64")),
        None => target.clone(),
    };
    builder = builder.clang_arg(format!("--target={clang_target}"));

    if target_os == "macos" || target_os == "ios" {
        let sdk = if target_os == "ios" {
            if target.contains("sim") {
                "iphonesimulator"
            } else {
                "iphoneos"
            }
        } else {
            "macosx"
        };
        if let Ok(out) = process::Command::new("xcrun")
            .args(["--show-sdk-path", "--sdk", sdk])
            .output()
        {
            if out.status.success() {
                let sdk_path = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !sdk_path.is_empty() {
                    builder = builder.clang_arg(format!("-isysroot{sdk_path}"));
                }
            }
        }
    } else if target_os == "android" {
        let Some(ndk) = ndk_root else {
            fail(
                "xybrid-whisper-sys: no Android NDK for bindgen",
                &[
                    "DEP_LLAMA_NDK is unset, so libclang would resolve <stdio.h>".into(),
                    "against the host sysroot and fail to parse ggml.h.".into(),
                    String::new(),
                    "xybrid-llama-sys emits this once it has detected the NDK;".into(),
                    "set ANDROID_NDK_HOME if its detection is not finding one.".into(),
                ],
            );
        };
        let host_tag = if cfg!(target_os = "macos") {
            "darwin-x86_64"
        } else if cfg!(target_os = "linux") {
            "linux-x86_64"
        } else {
            "windows-x86_64"
        };
        let sysroot = format!("{ndk}/toolchains/llvm/prebuilt/{host_tag}/sysroot");
        if Path::new(&sysroot).is_dir() {
            builder = builder.clang_arg(format!("--sysroot={sysroot}"));
        }
    }

    builder
}

/// Clone the pinned commit into `$OUT_DIR` for consumers that don't ship the
/// submodule. Mirrors `xybrid-llama-sys`'s fallback.
fn clone_pinned_commit(out_dir: &Path) -> PathBuf {
    let dir = out_dir.join("whisper.cpp");
    if dir.join("CMakeLists.txt").exists() {
        return dir;
    }

    let run = |args: &[&str]| -> bool {
        process::Command::new("git")
            .args(args)
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    };

    let dir_str = dir.to_string_lossy().to_string();
    let ok = std::fs::create_dir_all(&dir).is_ok()
        && run(&["-C", &dir_str, "init", "-q"])
        && run(&["-C", &dir_str, "remote", "add", "origin", WHISPER_CPP_REPO])
        && run(&[
            "-C",
            &dir_str,
            "fetch",
            "--depth",
            "1",
            "origin",
            WHISPER_CPP_COMMIT,
        ])
        && run(&["-C", &dir_str, "checkout", "-q", "FETCH_HEAD"]);

    if !ok {
        fail(
            "xybrid-whisper-sys: could not fetch whisper.cpp",
            &[
                format!("Tried to clone {WHISPER_CPP_REPO} at {WHISPER_CPP_COMMIT}"),
                format!("into {}", dir.display()),
                String::new(),
                "Populate the submodule instead:".into(),
                "  git submodule update --init vendor/whisper-cpp".into(),
            ],
        );
    }

    dir
}
