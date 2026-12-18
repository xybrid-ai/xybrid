//! LLM types and adapter - shared abstractions for local LLM inference.
//!
//! This module provides:
//! - `LlmBackend` trait - interface for LLM backends (mistral, llama_cpp)
//! - `LlmConfig` / `GenerationConfig` - configuration types
//! - `LlmRuntimeAdapter` - RuntimeAdapter implementation that uses backends
//!
//! # Architecture
//!
//! ```text
//! LlmRuntimeAdapter (RuntimeAdapter impl)
//!     │
//!     └── LlmBackend (trait - swappable)
//!             │
//!             ├── MistralBackend (mistral.rs - desktop)
//!             └── LlamaCppBackend (llama.cpp - Android + fallback)
//! ```

use crate::ir::{Envelope, EnvelopeKind};
use crate::runtime_adapter::{
    AdapterError, AdapterResult, ModelMetadata, RuntimeAdapter, RuntimeAdapterExt,
};
use std::collections::HashMap;
use std::path::Path;

// Re-export types from the always-available types module
pub use super::types::MultimodalChatMessage;
pub use super::types::{
    ChatMessage, GenerationConfig, LlmConfig, PartialToken, StreamingCallback, StreamingError,
};

// =============================================================================
// Result Type
// =============================================================================

/// Result type for LLM backend operations.
pub type LlmResult<T> = Result<T, AdapterError>;

/// Resolve the execution-provider label for the local LLM path. The
/// value lands on the inference span via `add_metadata` and is hoisted
/// to the wire payload by the SDK so the analytics backend can attribute
/// latency to the engine that actually ran (Metal vs CPU vs CUDA).
///
/// Build flags and the iOS target determine the answer. `llm-mistral-metal`
/// and `llm-mistral-cuda` select their accelerators. `llm-llamacpp` reports
/// Metal on macOS and physical iOS devices; the simulator uses CPU. On
/// Linux/Windows, `XYBRID_LLAMA_CPP_VULKAN=1` enables Vulkan.
/// For unknown or mock backends we report `cpu` rather than guessing —
/// wrong is worse than missing on a diagnostic field.
pub(crate) fn local_execution_provider(backend_name: &str) -> &'static str {
    match backend_name {
        "llama-cpp" => llamacpp_execution_provider(),
        "mistral" => mistral_execution_provider(),
        _ => "cpu",
    }
}

#[cfg(all(
    feature = "llm-llamacpp",
    any(target_os = "macos", all(target_os = "ios", not(target_abi = "sim")))
))]
fn llamacpp_execution_provider() -> &'static str {
    // Metal is available on macOS and physical iOS devices.
    "metal"
}

#[cfg(all(feature = "llm-llamacpp", target_os = "ios", target_abi = "sim"))]
fn llamacpp_execution_provider() -> &'static str {
    // The simulator binary includes Metal, but llama.cpp runs with zero GPU
    // layers there because Metal inference returns invalid tokens.
    "cpu"
}

#[cfg(all(
    feature = "llm-llamacpp",
    not(any(target_os = "macos", target_os = "ios"))
))]
fn llamacpp_execution_provider() -> &'static str {
    if option_env!("XYBRID_LLAMA_CPP_VULKAN") == Some("1") {
        "vulkan"
    } else {
        "cpu"
    }
}

#[cfg(not(feature = "llm-llamacpp"))]
fn llamacpp_execution_provider() -> &'static str {
    // Compiled in builds without llama.cpp linked (e.g. `llm-mistral`-only
    // or tests): the `"llama-cpp"` arm of `local_execution_provider` is
    // still reachable by backend name, so return a safe CPU fallback.
    "cpu"
}

#[cfg(feature = "llm-mistral-metal")]
fn mistral_execution_provider() -> &'static str {
    "metal"
}

#[cfg(all(feature = "llm-mistral-cuda", not(feature = "llm-mistral-metal")))]
fn mistral_execution_provider() -> &'static str {
    "cuda"
}

#[cfg(not(any(feature = "llm-mistral-metal", feature = "llm-mistral-cuda")))]
fn mistral_execution_provider() -> &'static str {
    "cpu"
}

fn unsupported_vision_input_error(backend_name: &str) -> AdapterError {
    AdapterError::InvalidInput(format!(
        "LLM backend '{}' does not support vision input",
        backend_name
    ))
}

fn unsupported_label_scoring_error(backend_name: &str) -> AdapterError {
    AdapterError::InvalidInput(format!(
        "LLM backend '{}' does not support label scoring",
        backend_name
    ))
}

/// Tool calls to stamp on a terminal streaming token.
///
/// Parsing runs only for requests that actually offered tools, mirroring
/// `build_llm_response_envelope`'s gate — so the terminal token and the
/// response envelope can never disagree about whether a turn called a tool.
/// Calls the backend already parsed ([`GenerationOutput::tool_calls`]) win.
fn parsed_tool_calls(
    output: &GenerationOutput,
    config: &GenerationConfig,
) -> Vec<crate::gateway::ToolCall> {
    if config.tools.is_empty() {
        return Vec::new();
    }
    output.tool_calls.clone().unwrap_or_else(|| {
        crate::runtime_adapter::tool_call::parse_tool_calls_with_tools(&output.text, &config.tools)
    })
}

// =============================================================================
// Generation Output
// =============================================================================

/// Generation output from LLM inference.
#[derive(Debug, Clone)]
pub struct GenerationOutput {
    /// Generated text
    pub text: String,
    /// Number of tokens generated
    pub tokens_generated: usize,
    /// Generation time in milliseconds
    pub generation_time_ms: u64,
    /// Tokens per second (wallclock — includes prefill + decode)
    pub tokens_per_second: f32,
    /// Finish reason: "stop", "length", "error"
    pub finish_reason: String,
    /// Time to first emitted chunk (ms). `None` for non-streaming backends.
    pub ttft_ms: Option<u64>,
    /// Mean inter-token latency (ms), computed from inter-chunk gaps.
    pub mean_itl_ms: Option<f32>,
    /// p95 inter-token latency (ms).
    pub p95_itl_ms: Option<u32>,
    /// Number of chunks emitted (≈ tokens when 1 token/chunk).
    pub emitted_chunks: Option<u32>,
    /// Per-gap inter-chunk latencies (ms), for histogram analysis if desired.
    pub inter_chunk_ms: Vec<u32>,
    /// Decode-only tokens/sec (excludes prefill time). Sourced from
    /// mistralrs's terminal `Usage.avg_compl_tok_per_sec`. Steady-state
    /// throughput, not wallclock.
    pub decode_tps: Option<f32>,
    /// Prefill tokens/sec. Sourced from `Usage.avg_prompt_tok_per_sec`.
    pub prefill_tps: Option<f32>,
    /// Vision image preprocessing latency in milliseconds. Present only when
    /// a vision-language run processes one or more images.
    pub image_preprocess_ms: Option<u32>,
    /// Captured chain-of-thought / reasoning text the model emitted in
    /// `<think>...</think>` blocks (or, for engines that surface it natively,
    /// the engine's reasoning channel). This is the *pre-strip* text — `text`
    /// always excludes it. `None` when the model produced no reasoning block
    /// or the backend doesn't surface one. vLLM-style `reasoning_content`.
    pub reasoning_content: Option<String>,
    /// Tool calls the backend already read from its own output framing.
    /// Inkling marks its calls with message blocks that `text` no longer
    /// carries, so only the backend can tell them from call notation an
    /// answer quotes. `None` means parse `text`: every other model writes
    /// its calls inline.
    pub tool_calls: Option<Vec<crate::gateway::ToolCall>>,
}

// =============================================================================
// Label Scoring
// =============================================================================

/// The label tokens that stand for one option of a [`ScoringRequest`].
///
/// The option's logit is the largest logit among its tokens at the prompt's
/// final position. `label` must be exactly one token of the model's
/// vocabulary. An alternative spelling (a model may answer `A` or ` A`)
/// joins the group only when it is one token too and not already in it;
/// others are skipped, as llama.cpp's decision server builds its label
/// groups. Labels are tokenized as plain text, so a special-token string
/// is never read as that special token.
///
/// `Debug` prints counts and lengths, never the labels.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct LabelGroup {
    /// The label; it must be one token.
    pub label: String,
    /// Further spellings, each kept only when it is one token.
    pub alternatives: Vec<String>,
}

impl LabelGroup {
    /// A group of one label.
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            alternatives: Vec::new(),
        }
    }

    /// A label and its alternative spellings.
    pub fn with_alternatives<I, S>(label: impl Into<String>, alternatives: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            label: label.into(),
            alternatives: alternatives.into_iter().map(Into::into).collect(),
        }
    }
}

impl std::fmt::Debug for LabelGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LabelGroup")
            .field("label_len", &self.label.len())
            .field("alternatives", &self.alternatives.len())
            .finish()
    }
}

/// A prompt to score, and the labels whose next-token logits stand for its
/// options. Read by [`LlmBackend::score_labels`]; nothing is generated.
///
/// `Debug` prints counts and the thinking flag, never the messages or the
/// labels.
///
/// # Example
///
/// ```
/// use xybrid_core::runtime_adapter::llm::{ChatMessage, LabelGroup, ScoringRequest};
///
/// let request = ScoringRequest::new(
///     vec![ChatMessage::user("Is the sky blue?\nA. yes\nB. no\nAnswer with a letter.")],
///     vec![LabelGroup::new("A"), LabelGroup::new("B")],
/// );
/// assert_eq!(request.label_groups.len(), 2);
/// assert_eq!(request.enable_thinking, None);
/// ```
#[derive(Clone)]
#[non_exhaustive]
pub struct ScoringRequest {
    /// The conversation, rendered through the model's embedded chat template
    /// with its generation prompt.
    pub messages: Vec<ChatMessage>,
    /// The template's `enable_thinking` flag. `None`, the default, leaves it
    /// out of the template context.
    pub enable_thinking: Option<bool>,
    /// One group per option, in option order.
    pub label_groups: Vec<LabelGroup>,
}

impl ScoringRequest {
    /// A request with the thinking flag left out of the template context.
    pub fn new(messages: Vec<ChatMessage>, label_groups: Vec<LabelGroup>) -> Self {
        Self {
            messages,
            enable_thinking: None,
            label_groups,
        }
    }

    /// Passes `enabled` to the template as its `enable_thinking` flag.
    #[must_use]
    pub fn with_thinking(mut self, enabled: bool) -> Self {
        self.enable_thinking = Some(enabled);
        self
    }
}

impl std::fmt::Debug for ScoringRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScoringRequest")
            .field("messages", &self.messages.len())
            .field("enable_thinking", &self.enable_thinking)
            .field("label_groups", &self.label_groups)
            .finish()
    }
}

/// What [`LlmBackend::score_labels`] read at the prompt's final position.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LabelLogits {
    /// One per label group, in request order: the largest logit among the
    /// group's tokens. Raw, with no temperature and no normalization.
    pub logits: Vec<f32>,
    /// The probability the model's full next-token distribution puts on all
    /// the groups' tokens together, at temperature 1, before the options are
    /// normalized against each other. A diagnostic only, as
    /// [`ChoiceScores::label_mass`](crate::ir::ChoiceScores::label_mass) is.
    pub label_mass: f32,
}

impl LabelLogits {
    /// One logit per label group, and the label mass.
    pub fn new(logits: Vec<f32>, label_mass: f32) -> Self {
        Self { logits, label_mass }
    }
}

// =============================================================================
// LLM Backend Trait
// =============================================================================

/// Trait for LLM inference backends.
///
/// This abstraction allows the LlmRuntimeAdapter to work with different
/// LLM engines (mistral.rs, llama.cpp, etc.) through a common interface.
pub trait LlmBackend: Send + Sync {
    /// Returns the name of this backend (e.g., "mistral", "llama-cpp").
    fn name(&self) -> &str;

    /// Returns supported model file formats.
    fn supported_formats(&self) -> Vec<&'static str>;

    /// Load a model from the specified configuration.
    fn load(&mut self, config: &LlmConfig) -> LlmResult<()>;

    /// Check if a model is currently loaded.
    fn is_loaded(&self) -> bool;

    /// Unload the current model, freeing resources.
    fn unload(&mut self) -> LlmResult<()>;

    /// Generate text from a list of chat messages.
    fn generate(
        &self,
        messages: &[ChatMessage],
        config: &GenerationConfig,
    ) -> LlmResult<GenerationOutput>;

    /// Generate text from a raw prompt (no chat template).
    fn generate_raw(&self, prompt: &str, config: &GenerationConfig) -> LlmResult<GenerationOutput>;

    /// Render the chat prompt for `messages` exactly as [`Self::generate`]
    /// would (native template, fallbacks, tool definitions from
    /// `config.tools`) WITHOUT running generation.
    ///
    /// This exists so the executor can compose protocol-faithful raw
    /// continuations (tool-result turns appended to a byte-identical first
    /// prompt, maximizing KV-prefix reuse) through [`Self::generate_raw`].
    /// Backends that never format chat prompts as text return the default
    /// invalid-input error.
    fn render_chat_prompt(
        &self,
        _messages: &[ChatMessage],
        _config: &GenerationConfig,
    ) -> LlmResult<String> {
        Err(AdapterError::InvalidInput(format!(
            "backend '{}' does not support chat-prompt rendering",
            self.name()
        )))
    }

    /// Generate text with streaming, calling the callback for each token.
    ///
    /// The callback receives a `PartialToken` for each generated token.
    /// If the callback returns an error, generation stops and the error is propagated.
    ///
    /// # Default Implementation
    ///
    /// The default implementation falls back to non-streaming `generate()` and
    /// emits all tokens at once. Override this for true streaming support.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # fn _example() -> Result<(), Box<dyn std::error::Error>> {
    /// use std::io::Write;
    /// use xybrid_core::runtime_adapter::llm::{ChatMessage, GenerationConfig, LlmBackend};
    ///
    /// # let backend: &dyn LlmBackend = unimplemented!();
    /// # let messages: Vec<ChatMessage> = vec![];
    /// # let config = GenerationConfig::default();
    /// backend.generate_streaming(&messages, &config, Box::new(|token| {
    ///     print!("{}", token.token);
    ///     std::io::stdout().flush().ok();
    ///     Ok(())
    /// }))?;
    /// # Ok(())
    /// # }
    /// ```
    fn generate_streaming(
        &self,
        messages: &[ChatMessage],
        config: &GenerationConfig,
        on_token: StreamingCallback<'_>,
    ) -> LlmResult<GenerationOutput> {
        // Default implementation: fall back to non-streaming and emit all at once
        let output = self.generate(messages, config)?;

        // Emit the entire output as a single "token". This lone token is
        // also the terminal one, so it carries the turn's parsed tool calls
        // — the streaming contract is identical whether a backend streams
        // natively or falls back to here.
        let partial = PartialToken {
            token: output.text.clone(),
            token_id: None,
            index: 0,
            cumulative_text: output.text.clone(),
            finish_reason: Some(output.finish_reason.clone()),
            tool_calls: Vec::new(),
            raw_text: None,
        }
        .with_tool_calls(parsed_tool_calls(&output, config), &output.text);

        let mut callback = on_token;
        callback(partial).map_err(AdapterError::from_streaming_callback_error)?;

        Ok(output)
    }

    /// Generate text from a raw prompt (no chat template) with streaming.
    ///
    /// The raw-prompt sibling of [`Self::generate_streaming`], and the seam
    /// tool-result continuations stream through: a continuation is a
    /// protocol-faithful raw prompt (see the executor's `tool_continuation`
    /// module), so it cannot ride the chat path.
    ///
    /// # Default Implementation
    ///
    /// Falls back to non-streaming [`Self::generate_raw`] and emits the whole
    /// output as one terminal token. Override for true streaming.
    fn generate_raw_streaming(
        &self,
        prompt: &str,
        config: &GenerationConfig,
        on_token: StreamingCallback<'_>,
    ) -> LlmResult<GenerationOutput> {
        let output = self.generate_raw(prompt, config)?;

        let partial = PartialToken {
            token: output.text.clone(),
            token_id: None,
            index: 0,
            cumulative_text: output.text.clone(),
            finish_reason: Some(output.finish_reason.clone()),
            tool_calls: Vec::new(),
            raw_text: None,
        }
        .with_tool_calls(parsed_tool_calls(&output, config), &output.text);

        let mut callback = on_token;
        callback(partial).map_err(AdapterError::from_streaming_callback_error)?;

        Ok(output)
    }

    /// Score label tokens at the end of a prompt, without generating.
    ///
    /// Renders `request.messages` through the model's embedded chat
    /// template, prefills the prompt from an empty state and reads the
    /// next-token logits at each group's tokens (see [`LabelGroup`]). A
    /// backend that keeps state between calls leaves none behind: the next
    /// call, scoring or generating, runs as it would on a fresh context.
    ///
    /// The default refuses; backends that can read raw next-token logits
    /// implement it.
    ///
    /// # Errors
    ///
    /// [`AdapterError::InvalidInput`] when the backend cannot score labels,
    /// the model has no embedded chat template, there are no label groups, a
    /// group's label is not one token, two groups share a token, or the
    /// prompt does not fit the context window. Messages name group indexes
    /// and counts, never the labels or the messages. A model that fails to
    /// run returns a runtime error.
    fn score_labels(&self, _request: &ScoringRequest) -> LlmResult<LabelLogits> {
        Err(unsupported_label_scoring_error(self.name()))
    }

    /// Check whether this backend accepts multimodal text/image messages.
    fn supports_vision(&self) -> bool {
        false
    }

    /// Generate text from backend-neutral multimodal messages.
    ///
    /// Text-only backends return the same typed unsupported error from both
    /// batch and streaming multimodal entry points.
    fn generate_multimodal(
        &self,
        _messages: &[MultimodalChatMessage],
        _config: &GenerationConfig,
    ) -> LlmResult<GenerationOutput> {
        Err(unsupported_vision_input_error(self.name()))
    }

    /// Generate text from backend-neutral multimodal messages with streaming.
    fn generate_multimodal_streaming(
        &self,
        _messages: &[MultimodalChatMessage],
        _config: &GenerationConfig,
        _on_token: StreamingCallback<'_>,
    ) -> LlmResult<GenerationOutput> {
        Err(unsupported_vision_input_error(self.name()))
    }

    /// Check if this backend supports true streaming.
    ///
    /// Backends that override `generate_streaming` should return `true`.
    fn supports_streaming(&self) -> bool {
        false
    }

    /// Get approximate memory usage in bytes.
    fn memory_usage(&self) -> Option<u64> {
        None
    }

    /// Get the maximum context length for the loaded model.
    fn context_length(&self) -> Option<usize> {
        None
    }

    /// Number of prompt tokens served from the backend's local KV cache
    /// on the most recent `generate*` call, when the backend supports
    /// multi-turn cache reuse. `None` for backends without cross-call
    /// cache state (the default — covers cloud, mistralrs, mock test
    /// backends). `Some(0)` for backends that *do* keep cache state but
    /// had no shared prefix on the most recent call (a fresh first
    /// turn, or a totally divergent prompt).
    ///
    /// Telemetry uses this to surface `prompt_cached_tokens` on
    /// inference events — the local-LLM mirror of the cloud-side
    /// `cache_read_input_tokens` field. Multi-turn workloads with a
    /// stable system prompt typically see 70-90% cache hits on every
    /// call after the first, which is the difference between a 7B
    /// model feeling responsive and feeling sluggish.
    fn last_cached_prefix_len(&self) -> Option<usize> {
        None
    }

    /// Canonical wire label for cost-attribution telemetry.
    ///
    /// Returns the closed-set `backend` value the inner `llm_inference`
    /// span should carry on the wire (`"llamacpp"` / `"mistralrs"` /
    /// future additions). Defaults to `None` so mock and test backends
    /// don't claim a real runtime identity.
    ///
    /// Real LLM backends override this and the inner-span sites call
    /// it *after* backend selection so the wire label reflects the
    /// runtime that actually executes the model — not the
    /// template-derived default produced by
    /// `backend_label_from_template`. This matters because the runtime
    /// is chosen by cargo feature (see [`Self::new`] precedence), so
    /// non-default-features builds (e.g. `llm-mistral` only, or
    /// `llm-mistral` + `llm-llamacpp` where the mistral arm wins) would
    /// otherwise mislabel unannotated GGUF bundles as `"llamacpp"`
    /// when mistral.rs is the executing backend.
    fn wire_label(&self) -> Option<&'static str> {
        None
    }
}

/// Factory function type for creating LLM backends.
pub type BackendFactory = fn() -> LlmResult<Box<dyn LlmBackend>>;

// =============================================================================
// LLM Runtime Adapter
// =============================================================================

/// LLM Runtime Adapter.
///
/// Provides local LLM inference through the RuntimeAdapter interface.
/// Uses a pluggable backend for actual inference.
pub struct LlmRuntimeAdapter {
    /// The underlying LLM backend
    backend: Box<dyn LlmBackend>,
    /// Model metadata
    metadata: Option<ModelMetadata>,
    /// Current model path
    current_model_path: Option<String>,
    /// Default generation config
    default_generation_config: GenerationConfig,
}

impl LlmRuntimeAdapter {
    /// Create a new LLM Runtime Adapter with the default backend.
    ///
    /// The default backend depends on feature flags:
    /// - `llm-mistral`: Uses MistralBackend (desktop, not Android)
    /// - `llm-llamacpp`: Uses LlamaCppBackend (Android compatible)
    ///
    /// If both are enabled, prefers MistralBackend on non-Android platforms
    /// and LlamaCppBackend on Android.
    #[cfg(feature = "llm-mistral")]
    pub fn new() -> AdapterResult<Self> {
        use crate::runtime_adapter::mistral::MistralBackend;
        let backend = MistralBackend::new()?;
        Ok(Self::with_backend(Box::new(backend)))
    }

    /// Create a new LLM Runtime Adapter with LlamaCppBackend.
    #[cfg(all(feature = "llm-llamacpp", not(feature = "llm-mistral")))]
    pub fn new() -> AdapterResult<Self> {
        use crate::runtime_adapter::llama_cpp::LlamaCppBackend;
        let backend = LlamaCppBackend::new()?;
        Ok(Self::with_backend(Box::new(backend)))
    }

    /// Create a new LLM Runtime Adapter with MistralBackend explicitly.
    ///
    /// Use this when you need to force MistralBackend regardless of metadata hints.
    #[cfg(feature = "llm-mistral")]
    pub fn with_mistral() -> AdapterResult<Self> {
        use crate::runtime_adapter::mistral::MistralBackend;
        let backend = MistralBackend::new()?;
        Ok(Self::with_backend(Box::new(backend)))
    }

    /// Create a new LLM Runtime Adapter with LlamaCppBackend explicitly.
    ///
    /// Use this when you need to force LlamaCppBackend (e.g., for models that
    /// require it like Gemma 3 which isn't supported by mistral.rs GGUF).
    #[cfg(feature = "llm-llamacpp")]
    pub fn with_llamacpp() -> AdapterResult<Self> {
        use crate::runtime_adapter::llama_cpp::LlamaCppBackend;
        let backend = LlamaCppBackend::new()?;
        Ok(Self::with_backend(Box::new(backend)))
    }

    /// Create a new LLM Runtime Adapter based on a backend hint.
    ///
    /// If the hint is "llamacpp" and the feature is available, uses LlamaCppBackend.
    /// Otherwise falls back to the default backend for the platform.
    #[cfg(any(feature = "llm-mistral", feature = "llm-llamacpp"))]
    pub fn with_backend_hint(hint: Option<&str>) -> AdapterResult<Self> {
        match hint {
            #[cfg(feature = "llm-llamacpp")]
            Some("llamacpp") => Self::with_llamacpp(),
            #[cfg(feature = "llm-mistral")]
            Some("mistral") => Self::with_mistral(),
            _ => Self::new(),
        }
    }

    /// Create a new adapter with a custom backend.
    pub fn with_backend(backend: Box<dyn LlmBackend>) -> Self {
        Self {
            backend,
            metadata: None,
            current_model_path: None,
            default_generation_config: GenerationConfig::default(),
        }
    }

    /// Set the default generation configuration.
    pub fn set_generation_config(&mut self, config: GenerationConfig) {
        self.default_generation_config = config;
    }

    /// Get the current generation configuration.
    pub fn generation_config(&self) -> &GenerationConfig {
        &self.default_generation_config
    }

    /// Get memory usage in bytes (if available).
    pub fn memory_usage(&self) -> Option<u64> {
        self.backend.memory_usage()
    }

    /// Get the context length of the loaded model.
    pub fn context_length(&self) -> Option<usize> {
        self.backend.context_length()
    }

    /// Canonical wire label of the underlying backend (see
    /// [`LlmBackend::wire_label`]). Inner LLM span sites call this to
    /// stamp the runtime that actually executed, overwriting the
    /// template-derived default from `backend_label_from_template`.
    pub fn wire_label(&self) -> Option<&'static str> {
        self.backend.wire_label()
    }

    /// Get a reference to the underlying backend.
    ///
    /// This is useful for accessing backend-specific features like streaming.
    pub fn backend(&self) -> &dyn LlmBackend {
        self.backend.as_ref()
    }

    /// Generate with custom configuration.
    pub fn generate_with_config(
        &self,
        prompt: &str,
        system: Option<&str>,
        config: &GenerationConfig,
    ) -> AdapterResult<GenerationOutput> {
        let mut messages = Vec::new();

        if let Some(sys) = system {
            messages.push(ChatMessage::system(sys));
        }
        messages.push(ChatMessage::user(prompt));

        self.backend.generate(&messages, config)
    }

    /// Extract model ID from path.
    fn extract_model_id(&self, path: &str) -> String {
        Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string()
    }

    /// Parse generation config from envelope metadata.
    fn parse_generation_config(&self, metadata: &HashMap<String, String>) -> GenerationConfig {
        let mut config = self.default_generation_config.clone();

        if let Some(max_tokens) = metadata.get("max_tokens").and_then(|s| s.parse().ok()) {
            config.max_tokens = max_tokens;
        }
        if let Some(temperature) = metadata.get("temperature").and_then(|s| s.parse().ok()) {
            config.temperature = temperature;
        }
        if let Some(top_p) = metadata.get("top_p").and_then(|s| s.parse().ok()) {
            config.top_p = top_p;
        }
        if let Some(min_p) = metadata.get("min_p").and_then(|s| s.parse().ok()) {
            config.min_p = min_p;
        }
        if let Some(top_k) = metadata.get("top_k").and_then(|s| s.parse().ok()) {
            config.top_k = top_k;
        }

        config
    }
}

impl LlmRuntimeAdapter {
    /// Load a model with a full LlmConfig, preserving context_length and other settings.
    pub fn load_model_with_config(&mut self, config: &LlmConfig) -> AdapterResult<()> {
        let path = &config.model_path;
        let model_path = Path::new(path);

        if !model_path.exists() {
            return Err(AdapterError::ModelNotFound(path.to_string()));
        }
        if let Some(vision_encoder_path) = &config.vision_encoder_path {
            let path = Path::new(vision_encoder_path);
            if !path.exists() {
                return Err(AdapterError::MissingArtifact {
                    artifact: "vision_encoder".to_string(),
                    path: vision_encoder_path.clone(),
                });
            }
        }

        self.backend.load(config)?;

        let model_id = self.extract_model_id(path);

        self.metadata = Some(ModelMetadata {
            model_id: model_id.clone(),
            version: "1.0.0".to_string(),
            runtime_type: self.backend.name().to_string(),
            model_path: path.to_string(),
            input_schema: {
                let mut schema = HashMap::new();
                schema.insert("text".to_string(), vec![1]);
                schema
            },
            output_schema: {
                let mut schema = HashMap::new();
                schema.insert("text".to_string(), vec![1]);
                schema
            },
        });

        self.current_model_path = Some(path.to_string());
        Ok(())
    }
}

impl RuntimeAdapter for LlmRuntimeAdapter {
    fn name(&self) -> &str {
        "llm"
    }

    fn supported_formats(&self) -> Vec<&'static str> {
        self.backend.supported_formats()
    }

    fn load_model(&mut self, path: &str) -> AdapterResult<()> {
        self.load_model_with_config(&LlmConfig::new(path))
    }

    fn execute(&self, input: &Envelope) -> AdapterResult<Envelope> {
        if !self.backend.is_loaded() {
            return Err(AdapterError::ModelNotLoaded(
                "No model loaded. Call load_model() first.".to_string(),
            ));
        }

        match &input.kind {
            EnvelopeKind::Text(prompt) => {
                let system = input.metadata.get("system_prompt").map(|s| s.as_str());
                let config = self.parse_generation_config(&input.metadata);

                let mut messages = Vec::new();
                if let Some(sys) = system {
                    messages.push(ChatMessage::system(sys));
                }
                messages.push(ChatMessage::user(prompt));

                let output = self.backend.generate(&messages, &config)?;

                let mut response_metadata = HashMap::new();
                response_metadata.insert(
                    "tokens_generated".to_string(),
                    output.tokens_generated.to_string(),
                );
                response_metadata.insert(
                    "generation_time_ms".to_string(),
                    output.generation_time_ms.to_string(),
                );
                response_metadata.insert(
                    "tokens_per_second".to_string(),
                    format!("{:.2}", output.tokens_per_second),
                );
                response_metadata.insert("finish_reason".to_string(), output.finish_reason.clone());

                // Streaming-path metrics — the canonical keys the platform's
                // span-extraction layer reads. Route to both the envelope
                // metadata (so downstream stages can see them) and
                // `xybrid_core::tracing::add_metadata` (so the span-level
                // wire path picks them up — see plan phase 0.4).
                if let Some(v) = output.ttft_ms {
                    let s = v.to_string();
                    response_metadata.insert("ttft_ms".to_string(), s.clone());
                    crate::tracing::add_metadata("ttft_ms", &s);
                }
                if let Some(v) = output.mean_itl_ms {
                    let s = format!("{:.4}", v);
                    response_metadata.insert("mean_itl_ms".to_string(), s.clone());
                    crate::tracing::add_metadata("mean_itl_ms", &s);
                }
                if let Some(v) = output.p95_itl_ms {
                    let s = v.to_string();
                    response_metadata.insert("p95_itl_ms".to_string(), s.clone());
                    crate::tracing::add_metadata("p95_itl_ms", &s);
                }
                if let Some(v) = output.emitted_chunks {
                    let s = v.to_string();
                    response_metadata.insert("emitted_chunks".to_string(), s.clone());
                    crate::tracing::add_metadata("emitted_chunks", &s);
                }
                if let Some(v) = output.decode_tps {
                    let s = format!("{:.4}", v);
                    response_metadata.insert("decode_tps".to_string(), s.clone());
                    crate::tracing::add_metadata("decode_tps", &s);
                }
                if let Some(v) = output.prefill_tps {
                    let s = format!("{:.4}", v);
                    response_metadata.insert("prefill_tps".to_string(), s.clone());
                    crate::tracing::add_metadata("prefill_tps", &s);
                }
                // Mirror the always-present scalars onto the span metadata
                // too so they reach the platform without relying on the
                // envelope metadata being serialized downstream.
                crate::tracing::add_metadata(
                    "tokens_generated",
                    output.tokens_generated.to_string(),
                );
                // Canonical `tokens_out` key for the analytics backend's
                // span extractor. Equal to `tokens_generated` by
                // construction — the SDK hoist lifts this onto the outer
                // payload so trace dashboards can render the column.
                crate::tracing::add_metadata("tokens_out", output.tokens_generated.to_string());
                crate::tracing::add_metadata(
                    "generation_time_ms",
                    output.generation_time_ms.to_string(),
                );
                crate::tracing::add_metadata(
                    "tokens_per_second",
                    format!("{:.2}", output.tokens_per_second),
                );
                crate::tracing::add_metadata("finish_reason", &output.finish_reason);
                // span_kind tells the console swim-lanes renderer which
                // bar color to use. llama.cpp with Metal compiled in runs
                // the forward pass on the GPU; otherwise it's CPU.
                #[cfg(all(
                    any(feature = "llm-mistral-metal", feature = "llm-llamacpp"),
                    target_os = "macos"
                ))]
                crate::tracing::add_metadata("span_kind", "gpu");
                #[cfg(not(all(
                    any(feature = "llm-mistral-metal", feature = "llm-llamacpp"),
                    target_os = "macos"
                )))]
                crate::tracing::add_metadata("span_kind", "cpu");

                // Resolved execution provider: which on-device engine
                // path actually ran. Cost-attribution telemetry needs
                // this to explain latency variance on the same chip +
                // model. Cloud LLMs get attribution from the `provider`
                // field on their adapter span instead, so we omit here.
                crate::tracing::add_metadata(
                    "execution_provider",
                    local_execution_provider(self.backend.name()),
                );

                // Local KV cache hits: only emit when the backend
                // actually reused a prefix (n > 0). `Some(0)` means
                // first-turn / divergent prompt and we want telemetry
                // to read like a non-cached call. `None` means the
                // backend doesn't track prefix reuse at all.
                if let Some(n) = self.backend.last_cached_prefix_len() {
                    if n > 0 {
                        crate::tracing::add_metadata("prompt_cached_tokens", n.to_string());
                    }
                }

                // Chain-of-thought, when the model emitted a `<think>` block
                // (or the engine surfaced reasoning natively). Content, not
                // telemetry: it rides the envelope metadata so the SDK/FFI can
                // surface it, but is intentionally NOT mirrored onto the span
                // via `add_metadata` — it can be large and may carry PII.
                if let Some(reasoning) = output.reasoning_content {
                    response_metadata.insert("reasoning_content".to_string(), reasoning);
                }

                Ok(Envelope {
                    kind: EnvelopeKind::Text(output.text),
                    metadata: response_metadata,
                })
            }
            EnvelopeKind::Audio(_) => Err(AdapterError::InvalidInput(
                "LLM adapter expects Text input, not Audio".to_string(),
            )),
            EnvelopeKind::Embedding(_) => Err(AdapterError::InvalidInput(
                "LLM adapter expects Text input, not Embedding".to_string(),
            )),
            EnvelopeKind::Image { .. } => Err(AdapterError::InvalidInput(
                "LLM adapter expects Text input, not Image".to_string(),
            )),
            EnvelopeKind::MultiPart(_) => Err(AdapterError::InvalidInput(
                "LLM adapter expects Text input, not MultiPart".to_string(),
            )),
            EnvelopeKind::DecisionRequest(_) | EnvelopeKind::Decisions(_) => {
                Err(crate::execution::decision::decision_kind_not_runtime_input())
            }
            EnvelopeKind::ChoiceRequest(_) | EnvelopeKind::ChoiceScores(_) => {
                Err(crate::execution::choice::choice_kind_not_runtime_input())
            }
        }
    }
}

impl RuntimeAdapterExt for LlmRuntimeAdapter {
    fn is_loaded(&self, _model_id: &str) -> bool {
        self.backend.is_loaded()
    }

    fn get_metadata(&self, _model_id: &str) -> AdapterResult<&ModelMetadata> {
        self.metadata
            .as_ref()
            .ok_or_else(|| AdapterError::ModelNotLoaded("No model loaded".to_string()))
    }

    fn infer(&self, _model_id: &str, input: &Envelope) -> AdapterResult<Envelope> {
        self.execute(input)
    }

    fn unload_model(&mut self, _model_id: &str) -> AdapterResult<()> {
        self.backend.unload()?;
        self.metadata = None;
        self.current_model_path = None;
        Ok(())
    }

    fn list_loaded_models(&self) -> Vec<String> {
        if self.backend.is_loaded() {
            self.metadata
                .as_ref()
                .map(|m| vec![m.model_id.clone()])
                .unwrap_or_default()
        } else {
            Vec::new()
        }
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // Note: Tests for PartialToken, ChatMessage, GenerationConfig, and LlmConfig
    // are in runtime_adapter/types.rs since those types are now defined there.

    #[test]
    fn local_execution_provider_maps_known_backends() {
        // We only assert the names we ship: backend names "llama-cpp"
        // and "mistral" must round-trip through the helper into a
        // non-empty string. Exact label depends on build flags + target,
        // so the assertions here stay shape-only — full per-cfg coverage
        // is enforced at compile time by the `#[cfg]` arms themselves.
        let llama = local_execution_provider("llama-cpp");
        assert!(!llama.is_empty(), "llama-cpp must map to a label");
        let mistral = local_execution_provider("mistral");
        assert!(!mistral.is_empty(), "mistral must map to a label");
    }

    #[cfg(all(
        feature = "llm-llamacpp",
        any(target_os = "linux", target_os = "windows")
    ))]
    #[test]
    fn llamacpp_execution_provider_matches_vulkan_build_setting() {
        let expected = if option_env!("XYBRID_LLAMA_CPP_VULKAN") == Some("1") {
            "vulkan"
        } else {
            "cpu"
        };
        assert_eq!(local_execution_provider("llama-cpp"), expected);
    }

    #[test]
    fn local_execution_provider_unknown_backend_falls_back_to_cpu() {
        // Mock backends in tests, or any name we don't recognise, get
        // "cpu" rather than a guess — wrong is worse than missing on
        // a diagnostic field.
        assert_eq!(local_execution_provider("mock"), "cpu");
        assert_eq!(local_execution_provider(""), "cpu");
    }

    #[test]
    fn test_generation_output_structure() {
        let output = GenerationOutput {
            text: "Hello world".to_string(),
            tokens_generated: 3,
            generation_time_ms: 100,
            tokens_per_second: 30.0,
            finish_reason: "stop".to_string(),
            ttft_ms: None,
            mean_itl_ms: None,
            p95_itl_ms: None,
            emitted_chunks: None,
            inter_chunk_ms: Vec::new(),
            decode_tps: None,
            prefill_tps: None,
            image_preprocess_ms: None,
            reasoning_content: None,
            tool_calls: None,
        };
        assert_eq!(output.text, "Hello world");
        assert_eq!(output.tokens_generated, 3);
        assert_eq!(output.generation_time_ms, 100);
        assert!((output.tokens_per_second - 30.0).abs() < f32::EPSILON);
        assert_eq!(output.finish_reason, "stop");
    }

    /// Backends that cannot read raw next-token logits refuse label scoring
    /// unless they override it.
    #[test]
    fn label_scoring_is_refused_by_default() {
        struct TextOnlyBackend;

        impl LlmBackend for TextOnlyBackend {
            fn name(&self) -> &str {
                "text-only"
            }
            fn supported_formats(&self) -> Vec<&'static str> {
                vec!["test"]
            }
            fn load(&mut self, _config: &LlmConfig) -> LlmResult<()> {
                Ok(())
            }
            fn is_loaded(&self) -> bool {
                true
            }
            fn unload(&mut self) -> LlmResult<()> {
                Ok(())
            }
            fn generate(
                &self,
                _messages: &[ChatMessage],
                _config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                unreachable!("label scoring never generates")
            }
            fn generate_raw(
                &self,
                _prompt: &str,
                _config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                unreachable!("label scoring never generates")
            }
        }

        let request = ScoringRequest::new(
            vec![ChatMessage::user("canary-context")],
            vec![LabelGroup::new("A"), LabelGroup::new("B")],
        );
        let refused = TextOnlyBackend
            .score_labels(&request)
            .expect_err("the default refuses");

        match refused {
            AdapterError::InvalidInput(message) => {
                assert!(
                    message.contains("does not support label scoring"),
                    "{message}"
                );
                assert!(message.contains("text-only"), "{message}");
            }
            other => panic!("expected invalid input, got {other:?}"),
        }
    }

    /// Debug output is safe to log: counts, lengths and the flag only.
    #[test]
    fn scoring_types_never_debug_print_their_text() {
        let request = ScoringRequest::new(
            vec![ChatMessage::user("canary-context")],
            vec![LabelGroup::with_alternatives(
                "canary-label",
                ["canary-alternative"],
            )],
        )
        .with_thinking(false);

        let printed = format!("{request:?}");

        assert!(!printed.contains("canary"), "{printed}");
        assert!(
            printed.contains("enable_thinking: Some(false)"),
            "{printed}"
        );
        assert!(printed.contains("label_len: 12"), "{printed}");
    }

    /// Test that the default streaming implementation emits all text as one token
    #[test]
    fn test_default_streaming_implementation() {
        // Create a mock backend that implements LlmBackend with default streaming
        struct MockBackend;

        impl LlmBackend for MockBackend {
            fn name(&self) -> &str {
                "mock"
            }
            fn supported_formats(&self) -> Vec<&'static str> {
                vec!["test"]
            }
            fn load(&mut self, _config: &LlmConfig) -> LlmResult<()> {
                Ok(())
            }
            fn is_loaded(&self) -> bool {
                true
            }
            fn unload(&mut self) -> LlmResult<()> {
                Ok(())
            }
            fn generate(
                &self,
                _messages: &[ChatMessage],
                _config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                Ok(GenerationOutput {
                    text: "Test response".to_string(),
                    tokens_generated: 2,
                    generation_time_ms: 50,
                    tokens_per_second: 40.0,
                    finish_reason: "stop".to_string(),
                    ttft_ms: None,
                    mean_itl_ms: None,
                    p95_itl_ms: None,
                    emitted_chunks: None,
                    inter_chunk_ms: Vec::new(),
                    decode_tps: None,
                    prefill_tps: None,
                    image_preprocess_ms: None,
                    reasoning_content: None,
                    tool_calls: None,
                })
            }
            fn generate_raw(
                &self,
                prompt: &str,
                config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                self.generate(&[ChatMessage::user(prompt)], config)
            }
            // Uses default generate_streaming implementation
        }

        let backend = MockBackend;
        assert!(!backend.supports_streaming()); // Default is false

        let messages = vec![ChatMessage::user("test")];
        let config = GenerationConfig::default();

        let mut received_tokens: Vec<PartialToken> = Vec::new();
        let result = backend.generate_streaming(
            &messages,
            &config,
            Box::new(|token| {
                received_tokens.push(token);
                Ok(())
            }),
        );

        assert!(result.is_ok());
        let output = result.unwrap();
        assert_eq!(output.text, "Test response");

        // Default implementation emits entire text as single "token"
        assert_eq!(received_tokens.len(), 1);
        assert_eq!(received_tokens[0].token, "Test response");
        assert_eq!(received_tokens[0].cumulative_text, "Test response");
        assert_eq!(received_tokens[0].finish_reason, Some("stop".to_string()));
        assert!(received_tokens[0].is_final());
    }

    /// A tools-bearing streaming turn must hand the caller typed calls plus
    /// the raw turn text on the terminal token — otherwise the loop cannot
    /// close without re-parsing text the caller never received.
    #[test]
    fn default_streaming_stamps_tool_calls_and_raw_text_on_the_terminal_token() {
        struct ToolEmittingBackend;

        const TURN: &str =
            "checking<|tool_call_start|>[get_temperature(room=\"kitchen\")]<|tool_call_end|>";

        impl LlmBackend for ToolEmittingBackend {
            fn name(&self) -> &str {
                "mock"
            }
            fn supported_formats(&self) -> Vec<&'static str> {
                vec!["test"]
            }
            fn load(&mut self, _config: &LlmConfig) -> LlmResult<()> {
                Ok(())
            }
            fn is_loaded(&self) -> bool {
                true
            }
            fn unload(&mut self) -> LlmResult<()> {
                Ok(())
            }
            fn generate(
                &self,
                _messages: &[ChatMessage],
                _config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                Ok(GenerationOutput {
                    text: TURN.to_string(),
                    tokens_generated: 8,
                    generation_time_ms: 50,
                    tokens_per_second: 40.0,
                    finish_reason: "stop".to_string(),
                    ttft_ms: None,
                    mean_itl_ms: None,
                    p95_itl_ms: None,
                    emitted_chunks: None,
                    inter_chunk_ms: Vec::new(),
                    decode_tps: None,
                    prefill_tps: None,
                    image_preprocess_ms: None,
                    reasoning_content: None,
                    tool_calls: None,
                })
            }
            fn generate_raw(
                &self,
                prompt: &str,
                config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                self.generate(&[ChatMessage::user(prompt)], config)
            }
        }

        let tools_config = GenerationConfig {
            tools: vec![crate::gateway::Tool::function(
                "get_temperature",
                "Room temperature.",
                serde_json::json!({"type": "object", "properties": {}}),
            )],
            ..Default::default()
        };

        let mut tokens: Vec<PartialToken> = Vec::new();
        ToolEmittingBackend
            .generate_streaming(
                &[ChatMessage::user("how warm is the kitchen?")],
                &tools_config,
                Box::new(|token| {
                    tokens.push(token);
                    Ok(())
                }),
            )
            .expect("streaming should succeed");

        let terminal = tokens.last().expect("a terminal token must be emitted");
        assert_eq!(terminal.tool_calls.len(), 1);
        assert_eq!(terminal.tool_calls[0].function.name, "get_temperature");
        assert_eq!(
            terminal.raw_text.as_deref(),
            Some(TURN),
            "the raw turn text is what `Envelope::tool_results` replays"
        );

        // A tools-off request parses nothing, even when the text happens to
        // contain markers — same gate as `build_llm_response_envelope`.
        let mut plain: Vec<PartialToken> = Vec::new();
        ToolEmittingBackend
            .generate_streaming(
                &[ChatMessage::user("hi")],
                &GenerationConfig::default(),
                Box::new(|token| {
                    plain.push(token);
                    Ok(())
                }),
            )
            .expect("streaming should succeed");
        assert!(plain.last().unwrap().tool_calls.is_empty());
        assert!(plain.last().unwrap().raw_text.is_none());
    }

    /// Test that callback errors propagate correctly in default streaming
    #[test]
    fn test_default_streaming_callback_error() {
        struct MockBackend;

        impl LlmBackend for MockBackend {
            fn name(&self) -> &str {
                "mock"
            }
            fn supported_formats(&self) -> Vec<&'static str> {
                vec!["test"]
            }
            fn load(&mut self, _config: &LlmConfig) -> LlmResult<()> {
                Ok(())
            }
            fn is_loaded(&self) -> bool {
                true
            }
            fn unload(&mut self) -> LlmResult<()> {
                Ok(())
            }
            fn generate(
                &self,
                _messages: &[ChatMessage],
                _config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                Ok(GenerationOutput {
                    text: "Test".to_string(),
                    tokens_generated: 1,
                    generation_time_ms: 10,
                    tokens_per_second: 100.0,
                    finish_reason: "stop".to_string(),
                    ttft_ms: None,
                    mean_itl_ms: None,
                    p95_itl_ms: None,
                    emitted_chunks: None,
                    inter_chunk_ms: Vec::new(),
                    decode_tps: None,
                    prefill_tps: None,
                    image_preprocess_ms: None,
                    reasoning_content: None,
                    tool_calls: None,
                })
            }
            fn generate_raw(
                &self,
                prompt: &str,
                config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                self.generate(&[ChatMessage::user(prompt)], config)
            }
        }

        let backend = MockBackend;
        let messages = vec![ChatMessage::user("test")];
        let config = GenerationConfig::default();

        // Callback that returns an error
        let result = backend.generate_streaming(
            &messages,
            &config,
            Box::new(|_token| Err("User cancelled".into())),
        );

        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("callback error") || err_msg.contains("User cancelled"));
    }

    /// Backends that never format chat prompts as text (cloud, mocks) must
    /// inherit a trait-level default that rejects with an invalid-input
    /// error naming the backend, rather than silently returning something.
    #[test]
    fn default_render_chat_prompt_returns_invalid_input() {
        struct MockBackend;

        impl LlmBackend for MockBackend {
            fn name(&self) -> &str {
                "mock"
            }
            fn supported_formats(&self) -> Vec<&'static str> {
                vec!["test"]
            }
            fn load(&mut self, _config: &LlmConfig) -> LlmResult<()> {
                Ok(())
            }
            fn is_loaded(&self) -> bool {
                true
            }
            fn unload(&mut self) -> LlmResult<()> {
                Ok(())
            }
            fn generate(
                &self,
                _messages: &[ChatMessage],
                _config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                unreachable!("test only exercises the default render_chat_prompt")
            }
            fn generate_raw(
                &self,
                _prompt: &str,
                _config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                unreachable!("test only exercises the default render_chat_prompt")
            }
            // Uses default render_chat_prompt implementation
        }

        let backend = MockBackend;
        let err = backend
            .render_chat_prompt(&[ChatMessage::user("hi")], &GenerationConfig::default())
            .unwrap_err();

        match err {
            AdapterError::InvalidInput(msg) => {
                assert!(
                    msg.contains("'mock' does not support chat-prompt rendering"),
                    "unexpected message: {msg}"
                );
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }

    #[test]
    fn default_multimodal_generation_errors_match_for_batch_and_streaming() {
        use crate::runtime_adapter::{MultimodalChatMessage, MultimodalMessagePart};

        struct MockBackend;

        impl LlmBackend for MockBackend {
            fn name(&self) -> &str {
                "mock"
            }
            fn supported_formats(&self) -> Vec<&'static str> {
                vec!["test"]
            }
            fn load(&mut self, _config: &LlmConfig) -> LlmResult<()> {
                Ok(())
            }
            fn is_loaded(&self) -> bool {
                true
            }
            fn unload(&mut self) -> LlmResult<()> {
                Ok(())
            }
            fn generate(
                &self,
                _messages: &[ChatMessage],
                _config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                unreachable!("multimodal default path must not call text generation")
            }
            fn generate_raw(
                &self,
                prompt: &str,
                config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                self.generate(&[ChatMessage::user(prompt)], config)
            }
        }

        let backend = MockBackend;
        let messages = vec![MultimodalChatMessage {
            role: crate::ir::MessageRole::User,
            parts: vec![MultimodalMessagePart::Text("describe".to_string())],
        }];
        let config = GenerationConfig::default();

        let batch_error = backend
            .generate_multimodal(&messages, &config)
            .unwrap_err()
            .to_string();
        let streaming_error = backend
            .generate_multimodal_streaming(&messages, &config, Box::new(|_| Ok(())))
            .unwrap_err()
            .to_string();

        assert_eq!(batch_error, streaming_error);
        assert!(batch_error.contains("does not support vision input"));
    }

    #[test]
    fn load_model_with_config_rejects_missing_vision_encoder_artifact_before_backend_load() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };

        struct LoadSpyBackend {
            load_called: Arc<AtomicBool>,
        }

        impl LlmBackend for LoadSpyBackend {
            fn name(&self) -> &str {
                "load-spy"
            }
            fn supported_formats(&self) -> Vec<&'static str> {
                vec!["gguf"]
            }
            fn load(&mut self, _config: &LlmConfig) -> LlmResult<()> {
                self.load_called.store(true, Ordering::SeqCst);
                Ok(())
            }
            fn is_loaded(&self) -> bool {
                true
            }
            fn unload(&mut self) -> LlmResult<()> {
                Ok(())
            }
            fn generate(
                &self,
                _messages: &[ChatMessage],
                _config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                unreachable!("test only exercises load_model_with_config")
            }
            fn generate_raw(
                &self,
                _prompt: &str,
                _config: &GenerationConfig,
            ) -> LlmResult<GenerationOutput> {
                unreachable!("test only exercises load_model_with_config")
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let model_path = dir.path().join("model.gguf");
        std::fs::write(&model_path, b"stub").unwrap();
        let missing_mmproj = dir.path().join("missing-mmproj.gguf");
        let load_called = Arc::new(AtomicBool::new(false));
        let backend = LoadSpyBackend {
            load_called: load_called.clone(),
        };
        let mut adapter = LlmRuntimeAdapter::with_backend(Box::new(backend));

        let err = adapter
            .load_model_with_config(
                &LlmConfig::new(model_path.to_string_lossy().to_string())
                    .with_vision_encoder(missing_mmproj.to_string_lossy().to_string()),
            )
            .unwrap_err();

        assert!(
            !load_called.load(Ordering::SeqCst),
            "missing mmproj should fail before backend.load()"
        );
        match err {
            AdapterError::MissingArtifact { artifact, path } => {
                assert_eq!(artifact, "vision_encoder");
                assert!(path.contains("missing-mmproj.gguf"));
            }
            other => panic!("expected MissingArtifact for missing mmproj, got {other:?}"),
        }
    }
}
