//! Raw FFI bindings to [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp).
//!
//! # What makes this crate unusual
//!
//! It links transcribe.cpp against the ggml that [`xybrid-llama-sys`] already
//! builds, rather than the ggml transcribe.cpp vendors. The `bindings` feature
//! forwards to `xybrid-llama-sys/bindings`, and the build script compiles
//! transcribe.cpp's library sources against llama's ggml headers, with one
//! file rewritten for the two places that need transcribe.cpp's patched ggml
//! (see `build.rs`).
//!
//! The `links = "transcribe"` declaration in `Cargo.toml` enforces the other
//! half: a dependency graph that also pulls upstream's `transcribe-cpp-sys`,
//! which builds its own ggml, fails to resolve instead of linking two.
//!
//! # Activation
//!
//! The bindings are behind the `bindings` cargo feature. A default build is an
//! empty crate on every target.
//!
//! # Safety and stability
//!
//! Every item under [`bindings`] is `unsafe extern "C"` and mirrors the
//! upstream C ABI one-to-one. transcribe.cpp is pre-1.0 and may break its ABI
//! on minor releases; the version this crate compiles is pinned by the
//! `vendor/transcribe-cpp` submodule.
//!
//! [`xybrid-llama-sys`]: https://docs.rs/xybrid-llama-sys

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]

#[cfg(feature = "bindings")]
pub mod bindings {
    //! Generated FFI bindings emitted by `bindgen` against `wrapper.h`.
    //!
    //! The allowlist keeps the surface to `transcribe_.*` / `TRANSCRIBE_.*`.
    //! transcribe.cpp's public headers never include ggml, so no ggml type is
    //! duplicated here.
    #![allow(
        non_camel_case_types,
        non_snake_case,
        non_upper_case_globals,
        dead_code,
        improper_ctypes,
        clippy::all,
        clippy::pedantic,
        clippy::nursery,
        clippy::cargo
    )]

    #[cfg(feature = "committed-bindings")]
    include!("bindings.rs");
    #[cfg(not(feature = "committed-bindings"))]
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}

#[cfg(all(test, feature = "bindings"))]
mod tests {
    use super::bindings::*;
    use std::ffi::CStr;

    #[test]
    fn version_matches_pinned_submodule() {
        // SAFETY: transcribe_version returns a static NUL-terminated string.
        let version = unsafe { CStr::from_ptr(transcribe_version()) };
        assert_eq!(version.to_str().expect("utf-8"), "0.5.2");
    }

    #[test]
    fn abi_struct_size_is_live() {
        // SAFETY: a pure query into the linked library.
        let size =
            unsafe { transcribe_abi_struct_size(transcribe_abi_struct::TRANSCRIBE_ABI_RUN_PARAMS) };
        assert_eq!(size, std::mem::size_of::<transcribe_run_params>());
    }
}
