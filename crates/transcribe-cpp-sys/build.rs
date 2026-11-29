//! Build script for `xybrid-transcribe-sys`.
//!
//! Compiles transcribe.cpp's library against the ggml that `xybrid-llama-sys`
//! has already built, and emits the link directives that resolve
//! `libtranscribe`.
//!
//! # The invariant
//!
//! **Exactly one ggml in the binary**, the same rule `xybrid-whisper-sys`
//! follows. transcribe.cpp vendors ggml (plus six downstream patches) and its
//! CMake `add_subdirectory(ggml)`s it, so this script never runs that CMake:
//!
//!   - `cc`, not `cmake`. Upstream's `src/CMakeLists.txt` lists the library's
//!     sources explicitly and generates nothing at configure time. The list is
//!     parsed out of that file ([`library_sources`]) so a submodule bump can
//!     neither drop nor add a translation unit silently.
//!   - Headers and archives come from `DEP_LLAMA_SRC` / `DEP_LLAMA_ROOT`,
//!     forwarded by `xybrid-llama-sys` because it declares `links = "llama"`.
//!   - [`library_sources`] checks that every source resolves inside `src/`.
//!     The vendored `ggml/` cannot reach the compiler.
//!
//! # Stock ggml versus transcribe.cpp's patched ggml
//!
//! transcribe.cpp uses two things only its patched ggml has: the backend
//! registration filter (`ggml_backend_set_reg_filter`, patch 0002) and the
//! `device_uuid` field of `ggml_backend_dev_props` (patch 0006). Cargo rewrites
//! `src/transcribe.cpp` into `$OUT_DIR` before compiling. Each rewrite must
//! match exactly once. The host controls which ggml backends are available,
//! so explicit requests to narrow registration fail, and
//! `transcribe_device_info::device_uuid` is always NULL.
//!
//! # Gating
//!
//! If the `bindings` cargo feature is off, this script is a no-op, so
//! `cargo check --workspace` never invokes a C++ compiler.

use std::env;
use std::path::{Path, PathBuf};
use std::process;

/// Pinned transcribe.cpp upstream — keep in sync with the git submodule SHA
/// (`git submodule status vendor/transcribe-cpp`). This is tag `v0.5.2`.
const TRANSCRIBE_CPP_COMMIT: &str = "af4ea6d44ebf23ab6b70b6d698b8bb50d2ec3982";

/// Rewrites for stock ggml's registration and device info. See the module docs.
const STOCK_GGML_REWRITES: &[(&str, &str)] = &[
    (
        "static const bool s_backend_reg_filter_installed = [] {\n    \
         ggml_backend_set_reg_filter(&backend_reg_filter);\n    \
         return true;\n}();\n",
        "// xybrid: stock ggml has no registration filter (transcribe.cpp ggml\n\
         // patch 0002); the host decides which backends are compiled in.\n\
         [[maybe_unused]] static const bool s_backend_reg_filter_installed = [] {\n    \
         (void) &backend_reg_filter;\n    \
         return false;\n}();\n",
    ),
    (
        "static transcribe_status set_host_backend_mask(uint32_t mask) {\n",
        "static transcribe_status set_host_backend_mask(uint32_t mask) {\n    \
         if (effective_backend_mask(mask) != TRANSCRIBE_BACKEND_MASK_ALL) {\n        \
         transcribe::log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,\n                            \
         \"transcribe_init_backends_ex: shared ggml cannot restrict backend registration\");\n        \
         return TRANSCRIBE_ERR_BACKEND;\n    \
         }\n",
    ),
    (
        "                           [&] { return effective_backend_mask(host_backend_mask()); });\n",
        "                           [] { return static_cast<uint32_t>(TRANSCRIBE_BACKEND_MASK_ALL); });\n",
    ),
    (
        "    staged.device_uuid  = props.device_uuid;\n",
        "    // xybrid: stock ggml has no device_uuid (transcribe.cpp ggml patch 0006).\n    \
         staged.device_uuid  = nullptr;\n",
    ),
];

fn main() {
    println!("cargo:rerun-if-changed=wrapper.h");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=XYBRID_TRANSCRIBE_SYS_WORKSPACE_ROOT");
    println!("cargo:rerun-if-env-changed=XYBRID_LLAMA_CPP_VULKAN");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    if env::var_os("CARGO_FEATURE_BINDINGS").is_none() {
        return;
    }

    compile_transcribe_cpp();
}

/// Walk up to the workspace root (the directory whose `Cargo.toml` has a
/// `[workspace]` table). Mirrors `xybrid-whisper-sys`.
fn workspace_root(manifest_dir: &Path) -> PathBuf {
    if let Ok(root) = env::var("XYBRID_TRANSCRIBE_SYS_WORKSPACE_ROOT") {
        let explicit = PathBuf::from(root);
        if !explicit.as_os_str().is_empty() {
            return explicit;
        }
    }

    let mut dir = manifest_dir.to_path_buf();
    for _ in 0..6 {
        let Some(parent) = dir.parent() else { break };
        let candidate = parent.join("Cargo.toml");
        if let Ok(content) = std::fs::read_to_string(&candidate) {
            if content.lines().any(|line| line.trim() == "[workspace]") {
                return parent.to_path_buf();
            }
        }
        dir = parent.to_path_buf();
    }
    manifest_dir.join("..").join("..")
}

/// Abort with a framed, actionable message.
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

/// Cargo registry packages omit workspace submodules. Cache the same revision
/// in this build's output directory, reusing a previous fetch after a retry.
fn fetch_pinned_sources(out_dir: &Path) -> PathBuf {
    const UPSTREAM: &str = "https://github.com/handy-computer/transcribe.cpp";
    let dir = out_dir.join("transcribe.cpp");
    std::fs::create_dir_all(&dir).expect("create transcribe.cpp build directory");

    let git = |args: &[&str]| {
        process::Command::new("git")
            .current_dir(&dir)
            .args(args)
            .status()
            .is_ok_and(|status| status.success())
    };
    if !git(&["init", "-q"])
        || (!git(&["cat-file", "-e", TRANSCRIBE_CPP_COMMIT])
            && !git(&["fetch", "--depth=1", UPSTREAM, TRANSCRIBE_CPP_COMMIT]))
        || !git(&["checkout", "--detach", "-q", TRANSCRIBE_CPP_COMMIT])
    {
        fail(
            "xybrid-transcribe-sys: could not fetch the pinned transcribe.cpp source",
            &[format!("{UPSTREAM} at {TRANSCRIBE_CPP_COMMIT}")],
        );
    }
    dir
}

fn compile_transcribe_cpp() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("cargo sets it"));
    let root = workspace_root(&manifest_dir);
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    let llama_src = env::var("DEP_LLAMA_SRC")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            fail(
                "xybrid-transcribe-sys: no ggml to build against",
                &[
                    "DEP_LLAMA_SRC is unset, which means xybrid-llama-sys did not run".into(),
                    "its native build. transcribe.cpp is compiled against the ggml that".into(),
                    "llama.cpp provides — it never builds its own copy.".into(),
                ],
            )
        });
    let llama_root = env::var("DEP_LLAMA_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            fail(
                "xybrid-transcribe-sys: no ggml archives to link",
                &["DEP_LLAMA_ROOT is unset; see the DEP_LLAMA_SRC diagnostic above.".into()],
            )
        });

    let vendored = root.join("vendor/transcribe-cpp");
    let tc_dir = if vendored.join("src/CMakeLists.txt").is_file() {
        vendored
    } else {
        fetch_pinned_sources(&out_dir)
    };
    println!("cargo:rerun-if-changed={}", tc_dir.join("src").display());
    println!(
        "cargo:rerun-if-changed={}",
        tc_dir.join("include").display()
    );

    let ggml_include = llama_src.join("ggml").join("include");
    if !ggml_include.join("ggml.h").exists() {
        fail(
            "xybrid-transcribe-sys: ggml headers not found",
            &[format!("Looked in: {}", ggml_include.display())],
        );
    }

    let src_dir = tc_dir.join("src");
    let sources = library_sources(&src_dir);

    // The one file that needs the stock-ggml rewrite compiles from $OUT_DIR;
    // its quoted includes still resolve through `-I src`.
    let compat_dir = out_dir.join("transcribe-compat");
    std::fs::create_dir_all(&compat_dir).expect("create $OUT_DIR/transcribe-compat");
    let original = src_dir.join("transcribe.cpp");
    let rewritten = compat_dir.join("transcribe.cpp");
    rewrite_for_stock_ggml(&original, &rewritten);

    let apple = target_os == "macos" || target_os == "ios";
    let commit_short = &TRANSCRIBE_CPP_COMMIT[..7];

    let mut cpp = cc::Build::new();
    cpp.cpp(true)
        .std("c++17")
        .define("TRANSCRIBE_BUILD", None)
        // Static archive posture: drops Windows dllimport/export decoration.
        .define("TRANSCRIBE_STATIC", None)
        .define("TRANSCRIBE_COMMIT", format!("\"{commit_short}\"").as_str())
        // miniz trim flags reach both miniz.c and its consumer (see upstream
        // src/CMakeLists.txt): compress-only, no stdio, no time, no zlib names.
        .define("MINIZ_NO_INFLATE_APIS", None)
        .define("MINIZ_NO_STDIO", None)
        .define("MINIZ_NO_TIME", None)
        .define("MINIZ_NO_ZLIB_COMPATIBLE_NAMES", None)
        .include(tc_dir.join("include"))
        .include(&src_dir)
        .include(&ggml_include);
    if apple {
        // Upstream links Accelerate on Apple for the host decoder's
        // cblas_sgemm / cblas_sgemv. xybrid's ggml already links Accelerate.
        cpp.define("TRANSCRIBE_HAS_BLAS", "1");
        // xybrid's Apple ggml always has the Metal backend compiled in, which
        // is what this gates (a Metal capability query in load-common).
        cpp.define("TRANSCRIBE_HAS_METAL", "1");
    }
    if target_os == "windows" {
        cpp.define("_USE_MATH_DEFINES", None);
        cpp.define("_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR", None);
    }
    if target_env != "msvc" {
        // Upstream builds with hidden visibility; keep the static archive's
        // non-API symbols from leaking out of a cdylib that links it.
        cpp.flag("-fvisibility=hidden");
        cpp.flag("-fvisibility-inlines-hidden");
        cpp.flag_if_supported("-Wno-unused-parameter");
        cpp.flag_if_supported("-Wno-deprecated-declarations");
        cpp.flag_if_supported("-Wno-missing-field-initializers");
        cpp.flag_if_supported("-Wno-unused-function");
    } else {
        cpp.flag("/EHs");
    }
    for source in &sources {
        if source.extension().and_then(|e| e.to_str()) == Some("c") {
            continue;
        }
        if source == &original {
            cpp.file(&rewritten);
        } else {
            cpp.file(source);
        }
    }
    cpp.compile("transcribe");

    // Vendored miniz is C; upstream compiles it with warnings off.
    let mut c = cc::Build::new();
    c.define("MINIZ_NO_INFLATE_APIS", None)
        .define("MINIZ_NO_STDIO", None)
        .define("MINIZ_NO_TIME", None)
        .define("MINIZ_NO_ZLIB_COMPATIBLE_NAMES", None)
        .warnings(false);
    if target_env != "msvc" {
        c.flag("-fvisibility=hidden").flag("-w");
    }
    for source in sources
        .iter()
        .filter(|s| s.extension().and_then(|e| e.to_str()) == Some("c"))
    {
        c.file(source);
    }
    c.compile("transcribe-miniz");

    // Re-emit the ggml archives AFTER libtranscribe for the same reason as
    // xybrid-whisper-sys: cargo emits a dependency's link flags before its
    // dependents', and GNU ld resolves static archives left to right. The
    // `-bundle` modifier keeps a `staticlib` consumer from bundling a second
    // copy of every ggml member.
    println!(
        "cargo:rustc-link-search=native={}/lib",
        llama_root.display()
    );
    println!(
        "cargo:rustc-link-search=native={}/lib64",
        llama_root.display()
    );
    println!("cargo:rustc-link-search=native={}", llama_root.display());
    println!("cargo:rustc-link-lib=static:-bundle=ggml");
    println!("cargo:rustc-link-lib=static:-bundle=ggml-base");
    println!("cargo:rustc-link-lib=static:-bundle=ggml-cpu");
    emit_platform_deps(&target_os);

    let ndk_root = env::var("DEP_LLAMA_NDK").ok();
    generate_bindings(&tc_dir, &out_dir, ndk_root.as_deref());
}

/// The `add_library(transcribe ...)` source list from upstream's
/// `src/CMakeLists.txt`, as absolute paths. Fails if the block cannot be
/// found, is empty, names a missing file, or escapes the source directory.
fn library_sources(src_dir: &Path) -> Vec<PathBuf> {
    let cmake = src_dir.join("CMakeLists.txt");
    let text = std::fs::read_to_string(&cmake).unwrap_or_else(|e| {
        fail(
            "xybrid-transcribe-sys: cannot read src/CMakeLists.txt",
            &[format!("{}: {e}", cmake.display())],
        )
    });
    let canonical_src = src_dir.canonicalize().unwrap_or_else(|e| {
        fail(
            "xybrid-transcribe-sys: cannot resolve source directory",
            &[format!("{}: {e}", src_dir.display())],
        )
    });
    let Some(start) = text.find("add_library(transcribe") else {
        fail(
            "xybrid-transcribe-sys: add_library(transcribe ...) not found",
            &[format!("in {}", cmake.display())],
        );
    };
    let body = &text[start + "add_library(transcribe".len()..];
    let mut sources = Vec::new();
    let mut terminated = false;
    for line in body.lines() {
        // Strip comments first: upstream's comments inside the list contain
        // parentheses, so the closing `)` must be found in code only.
        let mut line = line.split('#').next().unwrap_or("").trim();
        if let Some(end) = line.find(')') {
            line = line[..end].trim();
            terminated = true;
        }
        for token in line.split_whitespace() {
            if !(token.ends_with(".cpp") || token.ends_with(".c")) {
                fail(
                    "xybrid-transcribe-sys: unexpected token in the library source list",
                    &[
                        format!("Token: {token}"),
                        "Upstream may have switched to generator expressions or variables;".into(),
                        "update library_sources() rather than switching to CMake.".into(),
                    ],
                );
            }
            let path = src_dir.join(token);
            let resolved = path.canonicalize().unwrap_or_else(|e| {
                fail(
                    "xybrid-transcribe-sys: cannot resolve listed source file",
                    &[format!("{}: {e}", path.display())],
                )
            });
            if !resolved.starts_with(&canonical_src) {
                fail(
                    "xybrid-transcribe-sys: listed source escapes src/",
                    &[format!(
                        "{} resolves to {}",
                        path.display(),
                        resolved.display()
                    )],
                );
            }
            if !resolved.is_file() {
                fail(
                    "xybrid-transcribe-sys: listed source file missing",
                    &[format!("{}", path.display())],
                );
            }
            sources.push(path);
        }
        if terminated {
            break;
        }
    }
    if !terminated {
        fail(
            "xybrid-transcribe-sys: unterminated add_library(transcribe ...)",
            &[format!("in {}", cmake.display())],
        );
    }
    if !sources
        .iter()
        .any(|s| s.extension().and_then(|e| e.to_str()) == Some("c"))
    {
        fail(
            "xybrid-transcribe-sys: vendored miniz.c missing from the source list",
            &[format!(
                "Parsed {} sources from {}",
                sources.len(),
                cmake.display()
            )],
        );
    }
    if sources.len() < 10 {
        fail(
            "xybrid-transcribe-sys: suspiciously short library source list",
            &[format!(
                "Parsed {} sources from {}",
                sources.len(),
                cmake.display()
            )],
        );
    }
    sources
}

/// Copy `src/transcribe.cpp` to `out`, applying [`STOCK_GGML_REWRITES`].
fn rewrite_for_stock_ggml(original: &Path, out: &Path) {
    let mut text = std::fs::read_to_string(original)
        .unwrap_or_else(|e| {
            fail(
                "xybrid-transcribe-sys: cannot read src/transcribe.cpp",
                &[format!("{}: {e}", original.display())],
            )
        })
        .replace("\r\n", "\n");
    for (old, new) in STOCK_GGML_REWRITES {
        let n = text.matches(old).count();
        if n != 1 {
            fail(
                "xybrid-transcribe-sys: stock-ggml rewrite no longer matches",
                &[
                    format!(
                        "Expected exactly 1 match in {}, found {n}:",
                        original.display()
                    ),
                    (*old).to_string(),
                    "transcribe.cpp changed a call site that needs its patched ggml.".into(),
                    "Check the new code against xybrid's ggml before updating the rewrite.".into(),
                ],
            );
        }
        text = text.replacen(old, new, 1);
    }
    std::fs::write(out, text).unwrap_or_else(|e| {
        fail(
            "xybrid-transcribe-sys: cannot write the rewritten transcribe.cpp",
            &[format!("{}: {e}", out.display())],
        )
    });
}

/// Platform libraries ggml's and transcribe's objects reference, re-emitted
/// after the archives. Match the backends linked by `xybrid-llama-sys`.
fn emit_platform_deps(target_os: &str) {
    match target_os {
        "android" => {
            println!("cargo:rustc-link-lib=c++_shared");
            println!("cargo:rustc-link-lib=log");
        }
        "linux" => {
            println!("cargo:rustc-link-lib=stdc++");
            println!("cargo:rustc-link-lib=pthread");
            // Cargo passes this same flag to xybrid-llama-sys. Its DEP_LLAMA_ROOT
            // already supplies the archive search paths, including ggml-vulkan.
            if matches!(env::var("XYBRID_LLAMA_CPP_VULKAN").as_deref(), Ok("1")) {
                if let Some(sdk) = env::var_os("VULKAN_SDK") {
                    let lib = PathBuf::from(sdk).join("lib");
                    if lib.is_dir() {
                        println!("cargo:rustc-link-search=native={}", lib.display());
                    }
                }
                println!("cargo:rustc-link-lib=static:-bundle=ggml-vulkan");
                println!("cargo:rustc-link-lib=vulkan");
            }
        }
        "macos" | "ios" => {
            println!("cargo:rustc-link-lib=c++");
            println!("cargo:rustc-link-lib=framework=Accelerate");
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=Foundation");
            println!("cargo:rustc-link-lib=framework=MetalKit");
            println!("cargo:rustc-link-lib=static:-bundle=ggml-metal");
        }
        _ => {}
    }
}

/// Generate the FFI surface from `wrapper.h` (`transcribe/extensions.h`).
fn generate_bindings(tc_dir: &Path, out_dir: &Path, ndk_root: Option<&str>) {
    let builder = bindgen::Builder::default()
        .header("wrapper.h")
        .clang_arg(format!("-I{}", tc_dir.join("include").display()))
        .clang_arg("-DTRANSCRIBE_STATIC")
        .allowlist_function("transcribe_.*")
        .allowlist_type("transcribe_.*")
        .allowlist_var("TRANSCRIBE_.*")
        // Upstream's committed bindings use newtype enums; match them so the
        // status codes compare as values.
        .newtype_enum("transcribe_.*")
        // Keep the checked-in snapshot independent of the host rustfmt version.
        .formatter(bindgen::Formatter::Prettyplease)
        .layout_tests(false)
        .generate_comments(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()));

    let bindings = with_cross_compile_sysroot(builder, ndk_root)
        .generate()
        .unwrap_or_else(|e| fail("xybrid-transcribe-sys: bindgen failed", &[format!("{e}")]));
    bindings
        .write_to_file(out_dir.join("bindings.rs"))
        .unwrap_or_else(|e| {
            fail(
                "xybrid-transcribe-sys: could not write bindings.rs",
                &[format!("{e}")],
            )
        });
}

/// Point libclang at the target's sysroot. Mirrors `xybrid-whisper-sys`.
fn with_cross_compile_sysroot(
    mut builder: bindgen::Builder,
    ndk_root: Option<&str>,
) -> bindgen::Builder {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target = env::var("TARGET").unwrap_or_default();
    let ios_simulator = target.ends_with("-sim") || target == "x86_64-apple-ios";
    let clang_target = match target.strip_suffix("-sim") {
        Some(base) => format!("{}-simulator", base.replace("aarch64", "arm64")),
        None if ios_simulator => format!("{target}-simulator"),
        None => target.clone(),
    };
    builder = builder.clang_arg(format!("--target={clang_target}"));

    if target_os == "macos" || target_os == "ios" {
        let sdk = if target_os == "ios" {
            if ios_simulator {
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
                "xybrid-transcribe-sys: no Android NDK for bindgen",
                &["DEP_LLAMA_NDK is unset; set ANDROID_NDK_HOME.".into()],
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
