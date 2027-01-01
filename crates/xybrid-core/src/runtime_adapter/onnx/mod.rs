//! ONNX Runtime backend module.
//!
//! This module provides ONNX Runtime inference for xybrid models.
//! It includes:
//! - `OnnxRuntimeAdapter`: High-level adapter implementing `RuntimeAdapter` trait
//! - `OnnxBackend`: Low-level backend implementing `InferenceBackend` trait
//! - `ONNXSession`: ONNX Runtime session wrapper
//! - `ONNXMobileRuntimeAdapter`: Android adapter (detects NNAPI; runs on the CPU)
//! - `ExecutionProviderKind`: Execution provider kinds (CPU, CoreML); every
//!   session the runtime builds uses CPU

mod adapter;
mod backend;
mod execution_provider;
mod loader;
mod profiling;
mod runtime;
mod session; // New runtime wrapper

#[cfg(any(target_os = "android", test))]
mod mobile;

// Re-exports
pub use adapter::OnnxRuntimeAdapter;
pub use backend::OnnxBackend;
pub use execution_provider::{
    parse_provider_string, select_optimal_provider, ExecutionProviderKind, ModelHints,
};
#[cfg(feature = "ort-coreml")]
pub use execution_provider::{CoreMLComputeUnits, CoreMLConfig};
pub use loader::ensure_onnx_runtime;
pub(crate) use loader::session_builder;
pub use profiling::ResolvedExecutionProviders;
pub use runtime::OnnxRuntime;
pub use session::{ONNXSession, SessionOptions};

#[cfg(any(target_os = "android", test))]
pub use mobile::ONNXMobileRuntimeAdapter;

/// Whether ONNX Runtime can be loaded in this process. Tests that run a model
/// skip without it.
#[cfg(test)]
pub(crate) fn ort_runtime_available() -> bool {
    ensure_onnx_runtime().is_ok()
}
