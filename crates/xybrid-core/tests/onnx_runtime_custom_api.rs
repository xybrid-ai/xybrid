//! An application that gives `ort` its own API needs no ONNX Runtime library.
//!
//! In a process of its own, because `ort` keeps the first API it is given.
#![cfg(not(any(target_os = "macos", target_os = "ios")))]

use xybrid_core::runtime_adapter::onnx::ensure_onnx_runtime;

#[test]
fn an_api_set_by_the_application_is_kept() {
    std::env::set_var("ORT_DYLIB_PATH", "/nonexistent/libonnxruntime.so");
    assert!(ort::set_api(ort::sys::stub::api()));
    ensure_onnx_runtime().unwrap();
}
