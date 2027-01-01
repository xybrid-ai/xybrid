//! A missing ONNX Runtime is an error, never a panic.
//!
//! In a process of its own, because `ort` loads one library per process and
//! the test changes `ORT_DYLIB_PATH`. Apple platforms link ONNX Runtime in.
#![cfg(not(any(target_os = "macos", target_os = "ios")))]

use std::path::{Path, PathBuf};

use xybrid_core::audio::vad::{VadConfig, VadSession};
use xybrid_core::runtime_adapter::onnx::{
    ensure_onnx_runtime, ExecutionProviderKind, ONNXSession, SessionOptions,
};

#[test]
fn a_missing_library_is_reported_by_every_caller() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("libonnxruntime.so");
    std::env::set_var("ORT_DYLIB_PATH", &missing);
    // Both callers check that the model file exists first; neither reads it.
    let model = dir.path().join("model.onnx");
    std::fs::write(&model, b"not a model").unwrap();

    let first = ensure_onnx_runtime().unwrap_err().to_string();
    assert!(first.contains("ORT_DYLIB_PATH"), "{first}");
    assert!(first.contains(missing.to_str().unwrap()), "{first}");

    // The second attempt is where `ort` alone would report success and then
    // panic, so the order matters here.
    assert_eq!(ensure_onnx_runtime().unwrap_err().to_string(), first);

    let session = ONNXSession::build(
        model.to_str().unwrap(),
        ExecutionProviderKind::Cpu,
        SessionOptions::default(),
    );
    let error = session.err().expect("no session without ONNX Runtime");
    assert_eq!(error.to_string(), first);

    let vad = VadSession::new(dir.path(), VadConfig::default());
    let error = vad.err().expect("no VAD without ONNX Runtime").to_string();
    assert!(error.contains(&first), "{error}");
}

/// `Session::builder()` panics when it is the first to load ONNX Runtime, so
/// only the loader may call it.
#[test]
fn sessions_are_opened_through_the_loader() {
    fn visit(dir: &Path, found: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, found);
            } else if path.extension().is_some_and(|e| e == "rs")
                && std::fs::read_to_string(&path)
                    .unwrap()
                    .contains("Session::builder(")
            {
                found.push(path);
            }
        }
    }
    // The runtime CARGO_MANIFEST_DIR, not `env!`: Bazel runs the test in a
    // sandbox where the compile-time path points nowhere.
    let src = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("src");
    let mut found = Vec::new();
    visit(&src, &mut found);
    assert_eq!(found, [src.join("runtime_adapter/onnx/loader.rs")]);
}
