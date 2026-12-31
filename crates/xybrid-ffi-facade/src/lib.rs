//! FFI-agnostic facade over [`xybrid_sdk`].
//!
//! This crate exposes only the shapes every popular Rust FFI generator can
//! describe: owned data, concrete enums, `Arc<Self>` handles, no lifetimes,
//! no generics, no iterators across the boundary. The generator crates
//! ([`xybrid-bolt`], [`xybrid-ffi`], `bindings/flutter/rust`) describe
//! these types externally (BoltFFI macros, C ABI, FRB scan) and add their
//! own scaffolding — they should not need to reach into `xybrid-sdk`
//! directly for type re-translation.
//!
//! # Design rules
//!
//! 1. **No lifetimes, no generics, no iterators** in public signatures.
//! 2. **Owned data only** — `String` / `Vec<T>` / `Option<T>`, never
//!    `&str` / `&[T]` at the boundary.
//! 3. **`Arc<Self>` handles** for any object that crosses the boundary.
//!    BoltFFI uses it for handle types; FRB tolerates it.
//! 4. **Builders collapse into POD options records.** [`RunOptions`] and
//!    [`GenerationConfig`] are plain structs with `Default`; the facade
//!    rebuilds the SDK's builder chain internally.
//! 5. **One canonical [`Error`] enum** with `From<SdkError>`. `io::Error`,
//!    `anyhow::Error`, and trait objects never leak out.
//! 6. **`Send + Sync` everywhere.** Required by every FFI generator and by
//!    xybrid's multi-threaded tokio runtime.
//!
//! # Out of scope (deferred to follow-up PRs)
//!
//! - **ASR streaming.** [`xybrid_sdk::stream::XybridStream`] is wrapped
//!   separately in the same follow-up.
//!
//! [`xybrid-bolt`]: https://docs.rs/xybrid-bolt
//! [`xybrid-ffi`]: https://docs.rs/xybrid-ffi

mod observability_operations;
pub use observability_operations::*;

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use xybrid_sdk as sdk;

mod decision;
pub use decision::{
    DecisionAnswer, DecisionContent, DecisionLevel, DecisionOption, DecisionOrigin,
    DecisionQuestion, DecisionQuestionKind, DecisionRequest, DecisionScore, DecisionValue,
    Decisions, ScoreStatistic,
};

// ============================================================================
// Error
// ============================================================================

/// Canonical error surfaced across every FFI boundary.
///
/// Variants mirror [`sdk::SdkError`] but flatten non-FFI-safe payloads
/// ([`std::io::Error`], trait objects, embedded source chains) into a
/// `message` string plus a stable [`Error::code`].
#[derive(Debug, Clone)]
pub enum Error {
    ModelNotFound {
        id: String,
    },
    DirectoryNotFound {
        path: String,
    },
    MetadataNotFound {
        path: String,
    },
    MetadataInvalid {
        message: String,
    },
    LoadError {
        message: String,
    },
    InferenceError {
        message: String,
    },
    AbortedForCloudFallback {
        reason: String,
    },
    StreamingNotSupported,
    NotLoaded,
    ConfigError {
        message: String,
    },
    NetworkError {
        message: String,
    },
    Offline {
        message: String,
    },
    IoError {
        message: String,
    },
    CacheError {
        message: String,
    },
    PipelineError {
        message: String,
    },
    CircuitOpen {
        message: String,
    },
    RateLimited {
        retry_after_secs: u64,
    },
    Timeout {
        timeout_ms: u64,
    },
    /// A required model artifact (weights, tokenizer, …) was missing.
    MissingArtifact {
        message: String,
    },
    /// The model can't satisfy the request (e.g. image input to a text-only
    /// model).
    UnsupportedModelCapability {
        message: String,
    },
    /// The active backend/build can't satisfy the request (e.g. vision input
    /// without a vision-capable backend).
    UnsupportedBackendCapability {
        message: String,
    },
    /// An image envelope failed decode/validation (bad bytes, unsupported
    /// format, oversized payload).
    InvalidImage {
        message: String,
    },
    /// The caller stopped the operation — today, a cancelled model download.
    Cancelled {
        message: String,
    },
    /// Telemetry delivery is incomplete or unknown; do not rerun inference.
    TelemetryDelivery {
        message: String,
    },
}

impl Error {
    /// Stable numeric discriminant — consumers can branch without parsing
    /// [`Display`]. Append to the tail; never renumber existing variants.
    ///
    /// [`Display`]: std::fmt::Display
    pub fn code(&self) -> u32 {
        match self {
            Error::ModelNotFound { .. } => 1,
            Error::DirectoryNotFound { .. } => 2,
            Error::MetadataNotFound { .. } => 3,
            Error::MetadataInvalid { .. } => 4,
            Error::LoadError { .. } => 5,
            Error::InferenceError { .. } => 6,
            Error::AbortedForCloudFallback { .. } => 7,
            Error::StreamingNotSupported => 8,
            Error::NotLoaded => 9,
            Error::ConfigError { .. } => 10,
            Error::NetworkError { .. } => 11,
            Error::Offline { .. } => 12,
            Error::IoError { .. } => 13,
            Error::CacheError { .. } => 14,
            Error::PipelineError { .. } => 15,
            Error::CircuitOpen { .. } => 16,
            Error::RateLimited { .. } => 17,
            Error::Timeout { .. } => 18,
            Error::MissingArtifact { .. } => 19,
            Error::UnsupportedModelCapability { .. } => 20,
            Error::UnsupportedBackendCapability { .. } => 21,
            Error::InvalidImage { .. } => 22,
            Error::Cancelled { .. } => 23,
            Error::TelemetryDelivery { .. } => 24,
        }
    }

    /// Mirrors [`sdk::SdkError`]'s `RetryableError::is_retryable`. Useful
    /// in foreign code that can't call the trait method.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Error::NetworkError { .. }
                | Error::RateLimited { .. }
                | Error::Timeout { .. }
                | Error::Offline { .. }
        )
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::ModelNotFound { id } => write!(f, "Model not found: {id}"),
            Error::DirectoryNotFound { path } => write!(f, "Directory not found: {path}"),
            Error::MetadataNotFound { path } => {
                write!(f, "model_metadata.json not found in directory: {path}")
            }
            Error::MetadataInvalid { message } => {
                write!(f, "model_metadata.json is invalid: {message}")
            }
            Error::LoadError { message } => write!(f, "Failed to load model: {message}"),
            Error::InferenceError { message } => write!(f, "Inference failed: {message}"),
            Error::AbortedForCloudFallback { reason } => {
                write!(f, "Aborted for cloud fallback: {reason}")
            }
            Error::StreamingNotSupported => write!(f, "Streaming not supported by this model"),
            Error::NotLoaded => write!(f, "Model not loaded"),
            Error::ConfigError { message } => write!(f, "Invalid configuration: {message}"),
            Error::NetworkError { message } => write!(f, "Network error: {message}"),
            Error::Offline { message } => write!(f, "Registry unreachable: {message}"),
            Error::IoError { message } => write!(f, "IO error: {message}"),
            Error::CacheError { message } => write!(f, "Cache error: {message}"),
            Error::PipelineError { message } => write!(f, "Pipeline error: {message}"),
            Error::CircuitOpen { message } => write!(f, "Circuit breaker open: {message}"),
            Error::RateLimited { retry_after_secs } => {
                write!(f, "Rate limited, retry after {retry_after_secs} seconds")
            }
            Error::Timeout { timeout_ms } => write!(f, "Request timeout after {timeout_ms}ms"),
            Error::MissingArtifact { message } => write!(f, "Missing artifact: {message}"),
            Error::UnsupportedModelCapability { message } => {
                write!(f, "Unsupported model capability: {message}")
            }
            Error::UnsupportedBackendCapability { message } => {
                write!(f, "Unsupported backend capability: {message}")
            }
            Error::InvalidImage { message } => write!(f, "Invalid image input: {message}"),
            Error::Cancelled { message } => write!(f, "Cancelled: {message}"),
            Error::TelemetryDelivery { message } => {
                write!(f, "Telemetry delivery failed: {message}")
            }
        }
    }
}

impl std::error::Error for Error {}

impl From<sdk::SdkError> for Error {
    fn from(err: sdk::SdkError) -> Self {
        // The whole point of the facade: this `match` is written ONCE, not
        // duplicated across xybrid-ffi / xybrid-bolt / flutter bindings.
        //
        // The message-bearing variants now carry a `#[source]` cause (the SDK
        // stopped pre-formatting it into the message as of the error-source
        // refactor). The FFI boundary flattens to a single string, so fold the
        // source back into the message to preserve the detail consumers saw
        // before the refactor.
        let with_cause =
            |message: String, source: Option<Box<dyn std::error::Error + Send + Sync>>| match source
            {
                Some(cause) => format!("{message}: {}", error_chain(cause.as_ref())),
                None => message,
            };
        match err {
            sdk::SdkError::ModelNotFound(id) => Error::ModelNotFound { id },
            // Keep the existing foreign error surface while preserving the
            // registry code, runtime version and required floor in the message.
            err @ sdk::SdkError::OsVersionUnsupported { .. } => Error::ConfigError {
                message: err.to_string(),
            },
            sdk::SdkError::DirectoryNotFound(path) => Error::DirectoryNotFound { path },
            sdk::SdkError::MetadataNotFound(path) => Error::MetadataNotFound { path },
            sdk::SdkError::MetadataInvalid(message) => Error::MetadataInvalid { message },
            sdk::SdkError::LoadError { message, source } => Error::LoadError {
                message: with_cause(message, source),
            },
            sdk::SdkError::InferenceError { message, source } => Error::InferenceError {
                message: with_cause(message, source),
            },
            sdk::SdkError::AbortedForCloudFallback { reason } => Error::AbortedForCloudFallback {
                reason: reason.to_string(),
            },
            sdk::SdkError::StreamingNotSupported => Error::StreamingNotSupported,
            sdk::SdkError::NotLoaded => Error::NotLoaded,
            sdk::SdkError::ConfigError(message) => Error::ConfigError { message },
            sdk::SdkError::TelemetryDelivery(message) => Error::TelemetryDelivery { message },
            sdk::SdkError::NetworkError { message, source } => Error::NetworkError {
                message: with_cause(message, source),
            },
            sdk::SdkError::Offline { message, source } => Error::Offline {
                message: with_cause(message, source),
            },
            sdk::SdkError::IoError(e) => Error::IoError {
                message: e.to_string(),
            },
            sdk::SdkError::CacheError { message, source } => Error::CacheError {
                message: with_cause(message, source),
            },
            sdk::SdkError::PipelineError { message, source } => Error::PipelineError {
                message: with_cause(message, source),
            },
            sdk::SdkError::CircuitOpen(message) => Error::CircuitOpen { message },
            sdk::SdkError::RateLimited { retry_after_secs } => {
                Error::RateLimited { retry_after_secs }
            }
            sdk::SdkError::Timeout { timeout_ms } => Error::Timeout { timeout_ms },
            sdk::SdkError::Cancelled { message } => Error::Cancelled { message },
            // Capability / artifact errors (vision-era). First-class typed
            // variants so foreign consumers can branch on them; the structured
            // SDK fields are flattened into the diagnostic message.
            sdk::SdkError::MissingArtifact { artifact, path } => Error::MissingArtifact {
                message: format!("missing artifact '{artifact}' at {path}"),
            },
            sdk::SdkError::UnsupportedModelCapability {
                model_id,
                capability,
                hint,
            } => Error::UnsupportedModelCapability {
                message: format!("model '{model_id}' does not support {capability}; {hint}"),
            },
            sdk::SdkError::UnsupportedBackendCapability {
                model_id,
                backend,
                capability,
                hint,
            } => Error::UnsupportedBackendCapability {
                message: format!(
                    "model '{model_id}' requires {capability}, but backend/build '{backend}' does not support it; {hint}"
                ),
            },
        }
    }
}

impl From<xybrid_core::ir::envelope::EnvelopeError> for Error {
    fn from(e: xybrid_core::ir::envelope::EnvelopeError) -> Self {
        Error::InvalidImage {
            message: e.to_string(),
        }
    }
}

/// Convenience alias.
pub type Result<T> = std::result::Result<T, Error>;

// ============================================================================
// Envelope (input / output container)
// ============================================================================

/// Typed payload variants. FFI-safe mirror of
/// [`xybrid_core::ir::EnvelopeKind`].
#[derive(Debug, Clone, PartialEq)]
pub enum EnvelopeKind {
    Text {
        text: String,
    },
    Audio {
        bytes: Vec<u8>,
    },
    Embedding {
        values: Vec<f32>,
    },
    /// Encoded image input (PNG/JPEG/WebP) for vision-capable models. The
    /// bytes are decode-validated and the dimensions derived when this is
    /// lowered to the SDK in [`Envelope::into_sdk`] — so construction is
    /// cheap and validation surfaces as an [`Error::InvalidImage`] at run.
    Image {
        bytes: Vec<u8>,
        format: String,
    },
    /// Ordered parts of one logical multimodal message (e.g. text + images).
    MultiPart {
        parts: Vec<Envelope>,
    },
    /// Ordered text/JSON decision input, appended for wire compatibility.
    DecisionRequest {
        request: DecisionRequest,
    },
    /// Typed atomic decision output, appended for wire compatibility.
    Decisions {
        decisions: Decisions,
    },
}

/// Owned envelope carrying a typed payload plus string metadata.
///
/// Construct via [`Envelope::text`] / [`Envelope::audio`] /
/// [`Envelope::embedding`]; the SDK form is reconstructed at the FFI
/// boundary inside the facade.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    pub kind: EnvelopeKind,
    pub metadata: HashMap<String, String>,
}

impl Envelope {
    /// Build an envelope from typed decision data after structural validation.
    pub fn decision_request(request: DecisionRequest) -> Result<Self> {
        let core = request.into_sdk()?;
        Self::try_from_sdk(sdk::ir::Envelope::new(
            sdk::ir::EnvelopeKind::DecisionRequest(core),
        ))
    }

    /// Decode the bounded Liquid SystemOne JSON protocol without map round trips.
    pub fn decision_request_json(json: String) -> Result<Self> {
        let request = sdk::decode_decision_request(&json).map_err(Error::from)?;
        Self::try_from_sdk(sdk::ir::Envelope::new(
            sdk::ir::EnvelopeKind::DecisionRequest(request),
        ))
    }

    pub fn text(text: String) -> Self {
        Self {
            kind: EnvelopeKind::Text { text },
            metadata: HashMap::new(),
        }
    }

    pub fn audio(bytes: Vec<u8>) -> Self {
        Self {
            kind: EnvelopeKind::Audio { bytes },
            metadata: HashMap::new(),
        }
    }

    pub fn embedding(values: Vec<f32>) -> Self {
        Self {
            kind: EnvelopeKind::Embedding { values },
            metadata: HashMap::new(),
        }
    }

    /// Encoded image envelope (PNG/JPEG/WebP). Construction is infallible;
    /// the bytes are decode-validated when lowered in [`into_sdk`], surfacing
    /// as [`Error::InvalidImage`].
    ///
    /// [`into_sdk`]: Self::into_sdk
    pub fn image(bytes: Vec<u8>, format: String) -> Self {
        Self {
            kind: EnvelopeKind::Image { bytes, format },
            metadata: HashMap::new(),
        }
    }

    /// Multi-part message (e.g. text + image attachments) tagged with the
    /// `User` role, mirroring `xybrid_sdk::ir::Envelope::user_message`.
    pub fn multipart(parts: Vec<Envelope>) -> Self {
        Self {
            kind: EnvelopeKind::MultiPart { parts },
            metadata: HashMap::new(),
        }
        .with_role(MessageRole::User)
    }

    /// Continuation envelope for the turn *after* the model asked for tools.
    ///
    /// One `run` is one model turn, so the tool loop lives in your code: run
    /// a tools-bearing request, execute the calls on
    /// [`InferenceResult::tool_calls`], then run this envelope to feed the
    /// outcomes back.
    ///
    /// `user_text` is the original user message of the turn being continued;
    /// `prior_assistant_text` is that turn's raw output text, tool-call block
    /// included (i.e. [`InferenceResult::text`] verbatim). Pass `results` in
    /// call order, and run the continuation with the same
    /// [`GenerationConfig::tools`] as the original turn so the executor
    /// recomposes an identical chat prefix.
    ///
    /// Only the immediately prior assistant turn is replayed: multi-hop
    /// chains work turn by turn, but earlier tool exchanges are not re-sent.
    /// A continuation runs on every text path — batch, streaming, and both
    /// conversation-context variants. Image-bearing conversations are the one
    /// exception and are rejected: a continuation replays prior turns as a
    /// composed text prompt, and image embeddings cannot be re-evaluated from
    /// text.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ConfigError`] when a [`ToolResult::content_json`]
    /// isn't valid JSON.
    pub fn tool_results(
        user_text: String,
        prior_assistant_text: String,
        results: Vec<ToolResult>,
    ) -> Result<Self> {
        let sdk_results = results
            .into_iter()
            .map(|r| {
                let content: serde_json::Value =
                    serde_json::from_str(&r.content_json).map_err(|e| Error::ConfigError {
                        message: format!(
                            "tool result for '{}' has invalid content JSON: {e}",
                            r.name
                        ),
                    })?;
                Ok(sdk::ir::ToolCallResult {
                    call_id: r.call_id,
                    name: r.name,
                    content,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // Built through the SDK constructor rather than by re-deriving the
        // metadata keys here, so the continuation wire format has exactly one
        // definition and this can't silently drift from the executor.
        Self::try_from_sdk(sdk::ir::Envelope::tool_results(
            user_text,
            prior_assistant_text,
            &sdk_results,
        ))
    }

    /// Set the LLM message role on this envelope. Stored under
    /// `xybrid.role` metadata — matches the SDK's own convention so the
    /// envelope is interchangeable with `xybrid_sdk::ir::Envelope::with_role`.
    pub fn with_role(mut self, role: MessageRole) -> Self {
        self.metadata.insert(
            xybrid_core::ir::Envelope::ROLE_METADATA_KEY.to_string(),
            role.to_sdk().as_str().to_string(),
        );
        self
    }

    /// Read the LLM message role previously set via [`with_role`].
    ///
    /// Returns `None` for envelopes that carry no role, or whose role
    /// metadata string is unknown.
    ///
    /// [`with_role`]: Self::with_role
    pub fn role(&self) -> Option<MessageRole> {
        self.metadata
            .get(xybrid_core::ir::Envelope::ROLE_METADATA_KEY)
            .and_then(|raw| MessageRole::parse(raw))
    }

    /// Consuming conversion to the SDK type. `pub` so binding crates with
    /// their own Ffi envelope POD can convert through the facade.
    ///
    /// # Errors
    /// Returns [`Error::InvalidImage`] if an image envelope (here or nested in
    /// a [`MultiPart`]) fails decode/validation. Text/audio/embedding never
    /// fail.
    ///
    /// [`MultiPart`]: EnvelopeKind::MultiPart
    pub fn into_sdk(self) -> Result<sdk::ir::Envelope> {
        let Envelope { kind, metadata } = self;
        let sdk_kind = match kind {
            EnvelopeKind::DecisionRequest { request } => {
                sdk::ir::EnvelopeKind::DecisionRequest(request.into_sdk()?)
            }
            EnvelopeKind::Decisions { decisions } => {
                sdk::ir::EnvelopeKind::Decisions(decisions.into_sdk()?)
            }
            EnvelopeKind::Text { text } => sdk::ir::EnvelopeKind::Text(text),
            EnvelopeKind::Audio { bytes } => sdk::ir::EnvelopeKind::Audio(bytes),
            EnvelopeKind::Embedding { values } => sdk::ir::EnvelopeKind::Embedding(values),
            EnvelopeKind::Image { bytes, format } => {
                // Decode-validates the bytes and derives dimensions, then carry
                // this envelope's metadata onto the validated kind via
                // `with_metadata` so a `local_id` is always preserved/minted —
                // matching the non-image branches below.
                let env = sdk::ir::Envelope::image(bytes, format)?;
                return Ok(sdk::ir::Envelope::with_metadata(env.kind, metadata));
            }
            EnvelopeKind::MultiPart { parts } => {
                let sdk_parts = parts
                    .into_iter()
                    .map(Envelope::into_sdk)
                    .collect::<Result<Vec<_>>>()?;
                sdk::ir::EnvelopeKind::MultiPart(sdk_parts)
            }
        };
        Ok(sdk::ir::Envelope::with_metadata(sdk_kind, metadata))
    }

    /// Consuming conversion from the SDK type. `pub` so binding crates with
    /// their own Ffi envelope POD can convert through the facade.
    ///
    /// # Errors
    /// Returns [`Error::UnsupportedModelCapability`] if the envelope, or a part
    /// nested in a [`MultiPart`], carries a payload no facade type can hold:
    /// today a raw pixel image, a choice request or choice scores. Failing
    /// beats returning the result with that payload dropped or replaced.
    ///
    /// [`MultiPart`]: EnvelopeKind::MultiPart
    pub fn try_from_sdk(env: sdk::ir::Envelope) -> Result<Self> {
        let kind = match env.kind {
            sdk::ir::EnvelopeKind::DecisionRequest(request) => EnvelopeKind::DecisionRequest {
                request: DecisionRequest::try_from_sdk(&request)?,
            },
            sdk::ir::EnvelopeKind::Decisions(decisions) => EnvelopeKind::Decisions {
                decisions: Decisions::try_from_sdk(&decisions)?,
            },
            sdk::ir::EnvelopeKind::Text(text) => EnvelopeKind::Text { text },
            sdk::ir::EnvelopeKind::Audio(bytes) => EnvelopeKind::Audio { bytes },
            sdk::ir::EnvelopeKind::Embedding(values) => EnvelopeKind::Embedding { values },
            sdk::ir::EnvelopeKind::Image { source } => match source.as_encoded() {
                Some((bytes, format)) => EnvelopeKind::Image {
                    bytes: bytes.to_vec(),
                    format: format.as_str().to_string(),
                },
                // Raw (camera) images have no facade form. No model outputs
                // one today and `into_sdk` never builds one.
                None => return Err(unrepresentable("a raw pixel image")),
            },
            // No binding carries choice scoring yet; `ensure_ffi_supported`
            // refuses scorers at load, so no result here holds either kind.
            sdk::ir::EnvelopeKind::ChoiceRequest(_) => {
                return Err(unrepresentable("a choice request"))
            }
            sdk::ir::EnvelopeKind::ChoiceScores(_) => return Err(unrepresentable("choice scores")),
            sdk::ir::EnvelopeKind::MultiPart(parts) => EnvelopeKind::MultiPart {
                parts: parts
                    .into_iter()
                    .map(Envelope::try_from_sdk)
                    .collect::<Result<Vec<_>>>()?,
            },
        };
        Ok(Self {
            kind,
            metadata: env.metadata,
        })
    }

    /// Convert an envelope that [`ConversationContextHandle`] stored.
    ///
    /// Cannot fail: the handle stores only what [`Self::into_sdk`] built, and
    /// [`Self::try_from_sdk`] accepts every kind `into_sdk` produces. Keeping
    /// it infallible keeps the foreign `history()` signature unchanged.
    fn from_stored_history(env: sdk::ir::Envelope) -> Self {
        Self::try_from_sdk(env)
            .expect("conversation history holds only envelopes built by Envelope::into_sdk")
    }
}

/// The error for an SDK payload that no facade type can carry.
///
/// Conversions return it rather than a success with the payload dropped.
fn unrepresentable(payload: &str) -> Error {
    Error::UnsupportedModelCapability {
        message: format!("{payload} cannot be returned through the FFI bindings yet"),
    }
}

/// Refuses a model the FFI bindings cannot run yet: today a choice scorer,
/// whose request type no binding carries. Every facade load path calls this,
/// and so does Flutter's, which loads through the SDK directly.
///
/// # Errors
/// [`Error::UnsupportedModelCapability`] for a choice scorer.
pub fn ensure_ffi_supported(model: &sdk::XybridModel) -> Result<()> {
    if model.is_choice_scorer() {
        return Err(Error::UnsupportedModelCapability {
            message: format!(
                "model '{}' is a choice scorer; choice scoring is not available through the \
                 FFI bindings yet",
                model.model_id()
            ),
        });
    }
    Ok(())
}

// ============================================================================
// Conversation context (LLM chat)
// ============================================================================

/// LLM message role. Mirrors [`xybrid_core::ir::MessageRole`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageRole {
    System,
    User,
    Assistant,
}

impl MessageRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            MessageRole::System => "system",
            MessageRole::User => "user",
            MessageRole::Assistant => "assistant",
        }
    }

    /// Parse a lowercase role string (`"system"` / `"user"` / `"assistant"`)
    /// back into a [`MessageRole`]. Returns `None` for unknown inputs.
    ///
    /// Named `parse` rather than `from_str` to avoid collision with
    /// [`std::str::FromStr::from_str`]; foreign-language generators don't
    /// describe `FromStr`, so the inherent name is what callers see.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "system" => Some(MessageRole::System),
            "user" => Some(MessageRole::User),
            "assistant" => Some(MessageRole::Assistant),
            _ => None,
        }
    }

    fn to_sdk(self) -> sdk::ir::MessageRole {
        match self {
            MessageRole::System => sdk::ir::MessageRole::System,
            MessageRole::User => sdk::ir::MessageRole::User,
            MessageRole::Assistant => sdk::ir::MessageRole::Assistant,
        }
    }
}

/// FFI-friendly conversation handle. Generator crates wrap this in
/// `Arc<Self>` for opaque handle semantics.
///
/// The underlying [`sdk::ConversationContext`] is held by value behind a
/// `Mutex` so foreign callers can mutate it (`push` / `clear`) through a
/// shared `&self` — FFI handle methods only ever receive a shared
/// reference. The mutex is uncontended in normal usage — a conversation
/// handle is held by one host thread.
///
/// Every envelope it holds came through [`Envelope::into_sdk`] (`push`,
/// `set_system`); the other methods only drop, reorder or copy them. That is
/// why [`Self::history`] can convert back without failing.
pub struct ConversationContextHandle {
    inner: std::sync::Mutex<sdk::ConversationContext>,
}

impl ConversationContextHandle {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: std::sync::Mutex::new(sdk::ConversationContext::new()),
        })
    }

    pub fn with_id(id: String) -> Arc<Self> {
        Arc::new(Self {
            inner: std::sync::Mutex::new(sdk::ConversationContext::with_id(id)),
        })
    }

    /// Append an envelope (typically `MessageRole::User` or `Assistant`).
    ///
    /// # Errors
    /// [`Error::InvalidImage`] if the envelope carries an image that fails
    /// decode/validation (so multimodal history can't store a bad image).
    pub fn push(&self, envelope: Envelope) -> Result<()> {
        let sdk_env = envelope.into_sdk()?;
        if sdk_env.kind.contains_decision_kind() {
            return Err(unrepresentable("decisions in conversation history"));
        }
        self.lock().push(sdk_env);
        Ok(())
    }

    /// Set the persistent system prompt envelope. Survives [`clear`].
    ///
    /// # Errors
    /// [`Error::InvalidImage`] if the envelope carries an image that fails
    /// decode/validation.
    pub fn set_system(&self, envelope: Envelope) -> Result<()> {
        let sdk_env = envelope.into_sdk()?;
        if sdk_env.kind.contains_decision_kind() {
            return Err(unrepresentable("decisions in conversation history"));
        }
        let mut guard = self.lock();
        let new_ctx = std::mem::take(&mut *guard).with_system(sdk_env);
        *guard = new_ctx;
        Ok(())
    }

    /// Drop history; the system envelope (if any) is preserved.
    pub fn clear(&self) {
        let mut guard = self.lock();
        guard.clear();
    }

    pub fn id(&self) -> String {
        self.lock().id().to_string()
    }

    /// Number of history turns (excludes the system envelope).
    pub fn history_len(&self) -> u32 {
        self.lock().history().len() as u32
    }

    /// Whether a persistent system envelope is set.
    pub fn has_system(&self) -> bool {
        self.lock().system_envelope().is_some()
    }

    /// Set the max history length before FIFO pruning.
    ///
    /// Rebuilds the context and re-pushes history so pruning runs immediately
    /// (matches the pre-bolt C ABI). `with_max_history_len` alone only changes
    /// the cap; the SDK prunes on `push`, so a lower cap wouldn't trim existing
    /// turns until the next push.
    pub fn set_max_history_len(&self, len: u32) {
        let mut guard = self.lock();
        let id = guard.id().to_string();
        let system = guard.system_envelope().cloned();
        let history: Vec<_> = guard.history().to_vec();

        let mut new_ctx = sdk::ConversationContext::with_id(id).with_max_history_len(len as usize);
        if let Some(sys) = system {
            new_ctx = new_ctx.with_system(sys);
        }
        for envelope in history {
            new_ctx.push(envelope);
        }
        *guard = new_ctx;
    }

    /// Return history turns, excluding the persistent system envelope.
    pub fn history(&self) -> Vec<Envelope> {
        self.lock()
            .history()
            .iter()
            .cloned()
            .map(Envelope::from_stored_history)
            .collect()
    }

    /// Cheap clone of the inner SDK context for use at the FFI boundary
    /// (e.g. passing into `XybridModel::run_with_context`).
    fn snapshot(&self) -> sdk::ConversationContext {
        self.lock().clone()
    }

    /// Lock the inner context, recovering the guard if the mutex is poisoned.
    ///
    /// A poisoned mutex means a prior call panicked mid-update. We recover
    /// rather than re-panic for two reasons: this runs at the FFI boundary,
    /// where a panic would abort the host app (iOS / Android / Flutter) over a
    /// recoverable condition; and it matches the codebase-wide convention of
    /// surviving lock poison instead of propagating it. The conversation state
    /// is plain message history, so a partially-applied update is at worst
    /// slightly stale, never unsound.
    fn lock(&self) -> std::sync::MutexGuard<'_, sdk::ConversationContext> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

// ============================================================================
// Tool calling
// ============================================================================

/// A tool (function) the model may ask to call.
///
/// FFI-safe mirror of [`sdk::Tool`]: the JSON Schema describing the
/// arguments travels as a JSON *string* rather than a `serde_json::Value`,
/// because no FFI generator can describe an arbitrary JSON tree.
///
/// Offer tools by putting them on [`GenerationConfig::tools`]; the calls the
/// model emits come back on [`InferenceResult::tool_calls`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolDefinition {
    /// Function name the model will emit, e.g. `get_weather`.
    pub name: String,
    /// What the tool does. The model reads this to decide when to call it.
    pub description: String,
    /// JSON Schema for the arguments, as a JSON string. Pass
    /// `{"type":"object","properties":{}}` for a tool that takes none.
    pub parameters_json: String,
}

impl ToolDefinition {
    /// Lower to the SDK type.
    ///
    /// # Errors
    /// Returns [`Error::ConfigError`] when `parameters_json` is not valid
    /// JSON. Validated up front by [`GenerationConfig::validate`] so this
    /// surfaces from the run call rather than from deep inside the executor.
    fn to_sdk(&self) -> Result<sdk::Tool> {
        let parameters: serde_json::Value =
            serde_json::from_str(&self.parameters_json).map_err(|e| Error::ConfigError {
                message: format!(
                    "tool '{}' has invalid parameters JSON Schema: {e}",
                    self.name
                ),
            })?;
        Ok(sdk::Tool::function(
            self.name.clone(),
            self.description.clone(),
            parameters,
        ))
    }
}

/// One tool call the model emitted this turn.
///
/// FFI-safe mirror of [`sdk::ToolCall`] — `arguments_json` is the raw JSON
/// object the model produced, left as a string for the same reason as
/// [`ToolDefinition::parameters_json`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// Correlation id for this call, e.g. `call_0`. Echo it back as
    /// [`ToolResult::call_id`].
    pub id: String,
    /// Which tool the model wants to run.
    pub name: String,
    /// Arguments as a JSON object string.
    pub arguments_json: String,
}

impl ToolCall {
    fn from_sdk(call: sdk::ToolCall) -> Self {
        Self {
            id: call.id,
            name: call.function.name,
            arguments_json: call.function.arguments,
        }
    }
}

/// The outcome of running one tool, fed back to the model next turn.
///
/// FFI-safe mirror of [`sdk::ir::ToolCallResult`]. Build the continuation
/// envelope with [`Envelope::tool_results`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolResult {
    /// The [`ToolCall::id`] this answers.
    pub call_id: String,
    /// The tool that was invoked.
    pub name: String,
    /// The tool's output as a JSON string. Wrap plain values — `"42"`,
    /// `"\"sunny\""` — so the whole field parses as JSON.
    pub content_json: String,
}

// ============================================================================
// Generation + Run options
// ============================================================================

/// LLM generation parameters. All fields are `Option<_>` — `None` means
/// "use the model's default". No builder; foreign callers populate fields
/// directly.
#[derive(Debug, Clone, Default)]
pub struct GenerationConfig {
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub top_k: Option<u32>,
    pub repetition_penalty: Option<f32>,
    pub stop_sequences: Vec<String>,
    /// Optional GBNF grammar constraining generation to structured output
    /// (local llama backend only; other backends ignore it). Produce one from
    /// a JSON Schema with [`json_schema_to_gbnf`], or pass raw GBNF.
    pub grammar: Option<String>,
    /// Tools the model may call this turn. Empty means no tool calling — the
    /// existing behavior, byte-for-byte unchanged.
    ///
    /// Tool calling is llama.cpp-only today and unsupported paths fail
    /// closed rather than silently generating without the tools: a model
    /// with no embedded chat template, the mistralrs backend, and the cloud
    /// fallback leg all reject tool-bearing requests.
    pub tools: Vec<ToolDefinition>,
}

impl GenerationConfig {
    fn from_sdk(config: sdk::GenerationConfig) -> Self {
        let sdk::GenerationConfig {
            max_tokens,
            temperature,
            top_p,
            min_p,
            top_k,
            repetition_penalty,
            stop_sequences,
            grammar,
            tools,
        } = config;
        let tools = tools
            .into_iter()
            .map(|tool| {
                let sdk::Tool {
                    tool_type: _,
                    function,
                } = tool;
                let sdk::FunctionDefinition {
                    name,
                    description,
                    parameters,
                } = function;
                ToolDefinition {
                    name,
                    description: description.unwrap_or_default(),
                    parameters_json: parameters
                        .unwrap_or_else(|| serde_json::json!({}))
                        .to_string(),
                }
            })
            .collect();
        Self {
            max_tokens: Some(u32::try_from(max_tokens).unwrap_or(u32::MAX)),
            temperature: Some(temperature),
            top_p: Some(top_p),
            min_p: Some(min_p),
            top_k: Some(u32::try_from(top_k).unwrap_or(u32::MAX)),
            repetition_penalty: Some(repetition_penalty),
            stop_sequences,
            grammar,
            tools,
        }
    }

    /// Greedy decoding — deterministic, temperature 0.
    pub fn greedy() -> Self {
        Self {
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            ..Self::default()
        }
    }

    /// Higher temperature for creative output.
    pub fn creative() -> Self {
        Self {
            temperature: Some(0.9),
            top_p: Some(0.95),
            top_k: Some(50),
            ..Self::default()
        }
    }

    /// Apply the explicitly set fields over a caller-provided SDK config.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ConfigError`] when a [`ToolDefinition`] carries a
    /// `parameters_json` that isn't valid JSON. Every other field lowers
    /// infallibly; tools are the one place a foreign caller hands us a
    /// string we have to parse, and lowering it here — rather than dropping
    /// the tool — means a typo'd schema surfaces at the `run` call instead
    /// of silently producing a model that was never offered the tool.
    pub fn apply_over(&self, mut cfg: sdk::GenerationConfig) -> Result<sdk::GenerationConfig> {
        if let Some(v) = self.max_tokens {
            cfg.max_tokens = v as usize;
        }
        if let Some(v) = self.temperature {
            cfg.temperature = v;
        }
        if let Some(v) = self.top_p {
            cfg.top_p = v;
        }
        if let Some(v) = self.min_p {
            cfg.min_p = v;
        }
        if let Some(v) = self.top_k {
            cfg.top_k = v as usize;
        }
        if let Some(v) = self.repetition_penalty {
            cfg.repetition_penalty = v;
        }
        if !self.stop_sequences.is_empty() {
            cfg.stop_sequences = self.stop_sequences.clone();
        }
        if let Some(g) = &self.grammar {
            cfg.grammar = Some(g.clone());
        }
        if !self.tools.is_empty() {
            cfg.tools = self
                .tools
                .iter()
                .map(ToolDefinition::to_sdk)
                .collect::<Result<Vec<_>>>()?;
        }
        Ok(cfg)
    }

    /// Materialize the SDK type over the global defaults.
    ///
    /// Run paths with a model in scope should prefer
    /// `apply_over(model.default_generation_config())` so model-level defaults
    /// are preserved.
    ///
    /// # Errors
    ///
    /// See [`apply_over`](Self::apply_over).
    pub fn to_sdk(&self) -> Result<sdk::GenerationConfig> {
        self.apply_over(sdk::GenerationConfig::default())
    }
}

/// Convert a JSON Schema (as a JSON string) into a GBNF grammar for
/// [`GenerationConfig::grammar`].
///
/// Kept as a free function rather than folded into `to_sdk` so the
/// option-bag → SDK mapping stays infallible; schema conversion is the one
/// step that can fail (invalid JSON, unsupported schema construct).
pub fn json_schema_to_gbnf(schema_json: &str) -> Result<String> {
    sdk::json_schema_str_to_gbnf(schema_json).map_err(|e| Error::ConfigError {
        message: e.to_string(),
    })
}

/// Abort signals the caller can observe. FFI-safe subset of
/// [`sdk::AbortSignal`] — `UserCancelled` is intentionally omitted because
/// user cancellation is expressed through [`CancellationToken`], not through
/// the abort policy list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbortSignal {
    MemoryPressureWarn,
    MemoryPressureCritical,
    ThermalHot,
    ThermalCritical,
}

impl AbortSignal {
    fn to_sdk(self) -> sdk::AbortSignal {
        match self {
            AbortSignal::MemoryPressureWarn => sdk::AbortSignal::MemoryPressureWarn,
            AbortSignal::MemoryPressureCritical => sdk::AbortSignal::MemoryPressureCritical,
            AbortSignal::ThermalHot => sdk::AbortSignal::ThermalHot,
            AbortSignal::ThermalCritical => sdk::AbortSignal::ThermalCritical,
        }
    }
}

/// POD replacement for [`sdk::RunOptions`] + [`sdk::AbortPolicy`] builders.
///
/// Drops the non-FFI-safe fields from `sdk::RunOptions`
/// (`Arc<dyn ResourceSnapshotProvider>`, `DeviceMetrics`,
/// `CancellationToken`). Cancellation is exposed separately as an explicit
/// [`CancellationToken`] handle argument.
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    pub generation_config: Option<GenerationConfig>,

    // AbortPolicy, flattened:
    pub abort_on: Vec<AbortSignal>,
    pub fallback_to_cloud: bool,
    pub max_grace_tokens: u32,

    pub correlation_id: Option<String>,

    // Observation, flattened:
    /// W3C `traceparent` of the caller's span; the run becomes its child.
    /// Invalid values are rejected before execution.
    pub traceparent: Option<String>,
    /// W3C `tracestate` accompanying `traceparent`.
    pub tracestate: Option<String>,
    /// Caller-owned conversation id recorded on the run.
    pub conversation_id: Option<String>,
    /// Skip the detailed trace for this run (metrics are still recorded).
    pub suppress_trace: bool,

    /// Caller-supplied id of one continuous live-capture session (a camera
    /// or microphone loop), opaque to the SDK. Every run of the session is
    /// counted in metrics, while detailed traces are kept for roughly one
    /// run per live trace interval per session (see
    /// [`ObservabilityConfigHandle::set_live_trace_interval_ms`]). A blank
    /// value is ignored. `None` for one-shot runs. Applies to model runs: a
    /// pipeline run ignores it and traces every run.
    pub frame_session_id: Option<String>,
}

/// Observation controls shared by load, pipeline, inference and ASR entry points.
#[derive(Debug, Clone, Default)]
pub struct ObservationControls {
    pub traceparent: Option<String>,
    pub tracestate: Option<String>,
    pub conversation_id: Option<String>,
    pub suppress_trace: bool,
}

impl ObservationControls {
    /// Validate explicit context before starting any work.
    pub fn to_sdk(&self) -> Result<Option<sdk::ObservationOptions>> {
        let parent =
            self.traceparent
                .as_deref()
                .map(|tp| {
                    sdk::ObservationContext::from_traceparent(tp, self.tracestate.as_deref())
                        .map_err(|e| Error::ConfigError {
                            message: e.to_string(),
                        })
                })
                .transpose()?;
        if parent.is_none() && self.conversation_id.is_none() && !self.suppress_trace {
            return Ok(None);
        }
        Ok(Some(sdk::ObservationOptions {
            parent,
            conversation_id: self.conversation_id.clone(),
            trace: if self.suppress_trace {
                sdk::observability::TraceMode::Suppress
            } else {
                sdk::observability::TraceMode::Default
            },
            ..sdk::ObservationOptions::default()
        }))
    }
}

impl RunOptions {
    fn observation(&self) -> Result<Option<sdk::ObservationOptions>> {
        ObservationControls {
            traceparent: self.traceparent.clone(),
            tracestate: self.tracestate.clone(),
            conversation_id: self.conversation_id.clone(),
            suppress_trace: self.suppress_trace,
        }
        .to_sdk()
    }

    /// Materialize the SDK type over global defaults.
    ///
    /// Run paths with a model in scope should prefer [`Self::to_sdk_over`].
    ///
    /// # Errors
    ///
    /// See [`GenerationConfig::apply_over`].
    pub fn to_sdk(&self, cancel: Option<&CancellationToken>) -> Result<sdk::RunOptions> {
        self.to_sdk_over(cancel, sdk::GenerationConfig::default())
    }

    /// Materialize the SDK type over model-resolved generation defaults.
    ///
    /// # Errors
    ///
    /// See [`GenerationConfig::apply_over`].
    pub fn to_sdk_over(
        &self,
        cancel: Option<&CancellationToken>,
        generation_base: sdk::GenerationConfig,
    ) -> Result<sdk::RunOptions> {
        let mut policy = sdk::AbortPolicy::default()
            .with_cloud_fallback(self.fallback_to_cloud)
            .with_max_grace_tokens(self.max_grace_tokens);
        for sig in &self.abort_on {
            policy = policy.stop_on(sig.to_sdk());
        }

        // Supplying a handle IS the opt-in. `AbortState::detect_user_cancelled`
        // only honours a cancelled token when the policy observes
        // `UserCancelled`, and the FFI `AbortSignal` wire enum deliberately
        // omits that variant — it is not a device-pressure signal a host polls,
        // it is implied by handing over a stop button. Without this the token
        // latches `is_cancelled()` and inference ignores it.
        if cancel.is_some() {
            policy = policy.stop_on(sdk::AbortSignal::UserCancelled);
        }

        let mut opts = sdk::RunOptions::new().with_abort_policy(policy);
        if let Some(gc) = &self.generation_config {
            opts = opts.with_generation_config(gc.apply_over(generation_base)?);
        }
        if let Some(cid) = &self.correlation_id {
            opts = opts.with_correlation_id(cid.clone());
        }
        if let Some(observation) = self.observation()? {
            opts = opts.with_observation(observation);
        }
        // A frame session marks the run as live capture: every frame is
        // counted, and traces are sampled per session.
        if let Some(id) = self
            .frame_session_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
        {
            opts = opts.with_frame_session(id);
        }
        if let Some(tok) = cancel {
            opts = opts.with_cancellation_token(tok.inner.clone());
        }
        Ok(opts)
    }
}

/// Cooperative cancellation handle.
///
/// Foreign callers hold the `Arc<CancellationToken>` and signal cancel
/// from any thread (e.g. a UI "stop" button). Pass the same handle to
/// [`XybridModel::run_with_options`] / `run_async_with_options` to make
/// it observable inside the run.
pub struct CancellationToken {
    inner: sdk::CancellationToken,
}

impl CancellationToken {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: sdk::CancellationToken::new(),
        })
    }

    pub fn cancel(&self) {
        self.inner.cancel();
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}

// ============================================================================
// Inference result
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputType {
    Text,
    Audio,
    Embedding,
    Unknown,
    Decisions,
}

impl OutputType {
    pub fn from_sdk(t: sdk::OutputType) -> Self {
        match t {
            sdk::OutputType::Text => OutputType::Text,
            sdk::OutputType::Audio => OutputType::Audio,
            sdk::OutputType::Embedding => OutputType::Embedding,
            sdk::OutputType::Decisions => OutputType::Decisions,
            // A scorer never loads through the facade (`ensure_ffi_supported`).
            sdk::OutputType::Unknown | sdk::OutputType::ChoiceScores => OutputType::Unknown,
        }
    }

    /// The output type an envelope's payload reports as, mirroring the SDK's
    /// classification of a model result.
    fn of_envelope(kind: &EnvelopeKind) -> Self {
        match kind {
            EnvelopeKind::Text { .. } => OutputType::Text,
            EnvelopeKind::Audio { .. } => OutputType::Audio,
            EnvelopeKind::Embedding { .. } => OutputType::Embedding,
            EnvelopeKind::Decisions { .. } => OutputType::Decisions,
            EnvelopeKind::Image { .. }
            | EnvelopeKind::MultiPart { .. }
            | EnvelopeKind::DecisionRequest { .. } => OutputType::Unknown,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageLatency {
    pub stage_id: String,
    pub latency_ms: u32,
}

#[derive(Debug, Clone, Default)]
pub struct InferenceMetrics {
    pub total_ms: u32,
    pub ttft_ms: Option<u32>,
    pub tokens_per_second: Option<f32>,
    pub prefill_tps: Option<f32>,
    pub decode_tps: Option<f32>,
    pub tokens_out: Option<u32>,
    pub stage_latencies_ms: Vec<StageLatency>,
}

impl InferenceMetrics {
    pub fn from_sdk(m: &sdk::InferenceMetrics) -> Self {
        Self {
            total_ms: m.total_ms,
            ttft_ms: m.ttft_ms,
            tokens_per_second: m.tokens_per_second,
            prefill_tps: m.prefill_tps,
            decode_tps: m.decode_tps,
            tokens_out: m.tokens_out,
            stage_latencies_ms: m
                .stage_latencies_ms
                .iter()
                .map(|s| StageLatency {
                    stage_id: s.stage_id.clone(),
                    latency_ms: s.latency_ms,
                })
                .collect(),
        }
    }
}

/// POD result returned by [`XybridModel::run`] / [`XybridModel::run_async`].
///
/// `unwrap_*` accessors are deliberately omitted — they don't translate to
/// non-Rust languages. Callers branch on [`output_type`](Self::output_type)
/// and read the corresponding field.
///
/// [`output_type`]: Self::output_type
#[derive(Debug, Clone)]
pub struct InferenceResult {
    pub envelope: Envelope,
    pub output_type: OutputType,
    pub model_id: String,
    pub latency_ms: u32,
    /// Where this result actually came from, even when both legs requested the same model id.
    pub execution_target: ExecutionTarget,
    pub metrics: InferenceMetrics,
    /// Tool calls the model emitted this turn.
    ///
    /// Non-empty only when the request offered tools via
    /// [`GenerationConfig::tools`] and the model emitted at least one
    /// well-formed call. Run each one, then feed the outcomes back with
    /// [`Envelope::tool_results`].
    ///
    /// The raw tool-call block stays in [`text`](Self::text) untouched, and
    /// malformed model output yields an empty vec rather than an error.
    pub tool_calls: Vec<ToolCall>,
    /// Trace and span ids (lowercase hex) of the run's inference span, for
    /// linking feedback and evaluations. `None` when the run was not traced.
    pub observation: Option<ObservationRef>,
}

/// Trace and span ids of a recorded operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservationRef {
    /// 32 lowercase hex digits.
    pub trace_id: String,
    /// 16 lowercase hex digits.
    pub span_id: String,
}

impl ObservationRef {
    fn from_sdk(r: &sdk::ObservationRef) -> Self {
        Self {
            trace_id: r.trace_id.clone(),
            span_id: r.span_id.clone(),
        }
    }

    fn to_sdk(&self) -> Result<sdk::ObservationRef> {
        sdk::ObservationRef::new(&self.trace_id, &self.span_id).map_err(|e| Error::ConfigError {
            message: format!("invalid observation reference: {e}"),
        })
    }
}

/// Where a result was produced — the observed fact, not a routing preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTarget {
    Local,
    Cloud,
}

impl ExecutionTarget {
    fn from_sdk(provenance: sdk::ExecutionProvenance) -> Self {
        match provenance {
            sdk::ExecutionProvenance::Local => Self::Local,
            sdk::ExecutionProvenance::Cloud => Self::Cloud,
        }
    }
}

/// Lifecycle of a model download — either a standalone [`ModelDownload`] or
/// the background download behind a speculative load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadState {
    Downloading,
    Ready,
    Failed,
    /// The host called `cancel`.
    Cancelled,
}

/// One consistent read of download progress, bytes and state.
///
/// `progress` is aggregated across every artifact the model needs, never
/// moves backwards, and reaches 1.0 only alongside [`DownloadState::Ready`].
/// `total_bytes` is `None` when the source declares no size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DownloadStatus {
    pub state: DownloadState,
    /// 0.0..=1.0.
    pub progress: f32,
    /// Bytes written so far, across every artifact.
    pub downloaded_bytes: u64,
    /// Declared total across every artifact, or `None` when unknown.
    pub total_bytes: Option<u64>,
}

impl DownloadStatus {
    fn from_sdk(status: sdk::DownloadStatus) -> Self {
        let state = match status.state {
            sdk::DownloadState::Downloading => DownloadState::Downloading,
            sdk::DownloadState::Ready => DownloadState::Ready,
            sdk::DownloadState::Failed => DownloadState::Failed,
            sdk::DownloadState::Cancelled => DownloadState::Cancelled,
        };
        Self {
            state,
            progress: status.progress,
            downloaded_bytes: status.downloaded_bytes,
            total_bytes: status.total_bytes,
        }
    }
}

/// A token emitted by a pull-based inference stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamToken {
    pub token: String,
    pub token_id: Option<i64>,
    pub index: u64,
    pub cumulative_text: String,
    /// `"tool_calls"` when the turn ended on a parseable tool-call block.
    pub finish_reason: Option<String>,
    /// Tool calls parsed from the completed turn — populated on the
    /// **terminal** token only (the one carrying `finish_reason`).
    ///
    /// A streaming caller halts here and dispatches these instead of parsing
    /// raw text: the protocol blocks are suppressed from the emitted stream,
    /// so the call text never reaches the token callback. Empty on every
    /// mid-stream token and on turns that emitted no call. Feed the outcomes
    /// back with [`Envelope::tool_results`] and stream the continuation
    /// through the same call.
    pub tool_calls: Vec<ToolCall>,
    /// The completed turn's raw output text, tool-call block included — pass
    /// it to [`Envelope::tool_results`] as `prior_assistant_text`.
    ///
    /// `Some` only alongside a non-empty [`Self::tool_calls`]. It is not the
    /// same as `cumulative_text`, which reports the *emitted* text with the
    /// protocol blocks suppressed.
    pub raw_text: Option<String>,
}

impl StreamToken {
    fn from_sdk(token: xybrid_core::runtime_adapter::types::PartialToken) -> Self {
        Self {
            token: token.token,
            token_id: token.token_id,
            index: token.index as u64,
            cumulative_text: token.cumulative_text,
            finish_reason: token.finish_reason,
            tool_calls: token
                .tool_calls
                .into_iter()
                .map(ToolCall::from_sdk)
                .collect(),
            raw_text: token.raw_text,
        }
    }
}

/// Owned PCM16 LE delivery, copied before the native callback returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TtsAudioChunk {
    pub pcm: Vec<u8>,
    pub sample_rate: u32,
    pub channels: u32,
    pub first_sample: u64,
}
impl From<xybrid_core::execution::TtsAudioChunk> for TtsAudioChunk {
    fn from(packet: xybrid_core::execution::TtsAudioChunk) -> Self {
        Self {
            pcm: packet.pcm,
            sample_rate: packet.sample_rate,
            channels: packet.channels,
            first_sample: packet.first_sample,
        }
    }
}

/// An item returned by [`StreamingSession::next`].
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Token(StreamToken),
    Audio(TtsAudioChunk),
    Complete(InferenceResult),
    Error(Error),
}

impl StreamEvent {
    /// The event that ends a stream: `Complete` only when the result converts,
    /// so a stream never completes with its output dropped.
    fn terminal(result: sdk::SdkResult<sdk::InferenceResult>) -> Self {
        match result
            .map_err(Error::from)
            .and_then(InferenceResult::try_from_sdk)
        {
            Ok(result) => StreamEvent::Complete(result),
            Err(error) => StreamEvent::Error(error),
        }
    }
}

const STREAM_CHANNEL_CAPACITY: usize = 32;

/// Pull-based bridge over the SDK's callback streaming API.
///
/// A worker thread runs inference and writes into a bounded channel. Foreign
/// callers repeatedly call [`next`](Self::next), keeping callbacks and Rust
/// references on their respective sides of the FFI boundary.
pub struct StreamingSession {
    receiver: Mutex<Receiver<StreamEvent>>,
    audio_cancel: Option<sdk::CancellationToken>,
    /// Set once [`Self::next`] hands over the terminal event. The run is over
    /// then, so dropping the session no longer cancels `audio_cancel`, which
    /// may be the caller's own token.
    ended: AtomicBool,
}

impl StreamingSession {
    fn spawn(
        produce: impl FnOnce(SyncSender<StreamEvent>) + Send + 'static,
    ) -> std::io::Result<Arc<Self>> {
        let (sender, receiver) = mpsc::sync_channel(STREAM_CHANNEL_CAPACITY);
        let context = sdk::observability::CapturedContext::capture();
        std::thread::Builder::new()
            .name("xybrid-stream".into())
            .spawn(move || {
                let _context = context.enter();
                produce(sender)
            })?;
        Ok(Arc::new(Self {
            receiver: Mutex::new(receiver),
            audio_cancel: None,
            ended: AtomicBool::new(false),
        }))
    }

    /// Block until the next token or terminal event is available.
    ///
    /// Returns `None` only after the producer disconnects. A normal inference
    /// sends exactly one [`StreamEvent::Complete`] or [`StreamEvent::Error`]
    /// before disconnecting.
    pub fn next(&self) -> Option<StreamEvent> {
        let receiver = self.receiver.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            let event = receiver.recv().ok()?;
            if matches!(event, StreamEvent::Audio(_))
                && self
                    .audio_cancel
                    .as_ref()
                    .is_some_and(sdk::CancellationToken::is_cancelled)
            {
                continue;
            }
            if matches!(event, StreamEvent::Complete(_) | StreamEvent::Error(_)) {
                self.ended.store(true, Ordering::Release);
            }
            return Some(event);
        }
    }

    /// Runs `run` on the worker as a token stream: each token it hands to the
    /// callback goes to [`Self::next`], then the run's terminal event.
    ///
    /// Dropping the session before the terminal event is the caller's
    /// cancellation. The next token finds no receiver and the callback
    /// returns [`sdk::AbortReason::UserCancelled`], so the run stops at that
    /// token and the SDK ends it `cancelled` (span, duration metric, no
    /// exception), as if the caller had cancelled its token.
    fn spawn_tokens(
        run: impl FnOnce(&mut TokenCallback) -> sdk::SdkResult<sdk::InferenceResult> + Send + 'static,
    ) -> std::io::Result<Arc<Self>> {
        Self::spawn(move |sender| {
            let tokens = sender.clone();
            let mut on_token = move |token: sdk::PartialToken| {
                tokens
                    .send(StreamEvent::Token(StreamToken::from_sdk(token)))
                    // The receiver is gone: the caller dropped the session.
                    .map_err(|_| Box::new(sdk::AbortReason::UserCancelled) as sdk::StreamingError)
            };
            let result = run(&mut on_token);
            let _ = sender.send(StreamEvent::terminal(result));
        })
    }

    /// [`Self::spawn_tokens`] for tests of the crates that wrap the facade:
    /// `run` stands in for the SDK run, so a test can pace its tokens and see
    /// how the run stops (M-TEST-UTIL).
    ///
    /// # Panics
    ///
    /// When the worker thread cannot be spawned.
    #[cfg(any(test, feature = "test-util"))]
    pub fn spawn_tokens_for_test(
        run: impl FnOnce(&mut TokenCallback) -> sdk::SdkResult<sdk::InferenceResult> + Send + 'static,
    ) -> Arc<Self> {
        Self::spawn_tokens(run).expect("test streaming worker should spawn")
    }

    #[cfg(test)]
    fn spawn_for_test(produce: impl FnOnce(SyncSender<StreamEvent>) + Send + 'static) -> Arc<Self> {
        Self::spawn(produce).expect("test streaming worker should spawn")
    }
}

/// The token callback a streaming worker hands to the SDK run.
type TokenCallback =
    dyn FnMut(sdk::PartialToken) -> std::result::Result<(), sdk::StreamingError> + Send;

impl Drop for StreamingSession {
    fn drop(&mut self) {
        if *self.ended.get_mut() {
            return;
        }
        if let Some(cancel) = &self.audio_cancel {
            cancel.cancel();
        }
    }
}

// A full playback queue must remain interruptible while native's callback
// is blocked. Terminal delivery waits only until the receiver drains or drops.
fn send_audio_event(
    sender: &SyncSender<StreamEvent>,
    mut event: StreamEvent,
    cancel: &sdk::CancellationToken,
    terminal: bool,
) -> bool {
    loop {
        if !terminal && cancel.is_cancelled() {
            return false;
        }
        match sender.try_send(event) {
            Ok(()) => return true,
            Err(mpsc::TrySendError::Disconnected(_)) => {
                cancel.cancel();
                return false;
            }
            Err(mpsc::TrySendError::Full(pending)) => {
                event = pending;
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
}

impl InferenceResult {
    /// Typed decisions, without adding fields to the frozen result record.
    pub fn decisions(&self) -> Option<&Decisions> {
        match &self.envelope.kind {
            EnvelopeKind::Decisions { decisions } => Some(decisions),
            _ => None,
        }
    }

    /// Total input token usage across decision passes, or ordinary model input.
    pub fn tokens_in(&self) -> Option<u64> {
        self.envelope
            .metadata
            .get("tokens_in")
            .and_then(|value| value.parse().ok())
    }

    /// Generated output token usage (zero for decisions).
    pub fn tokens_out(&self) -> Option<u64> {
        self.envelope
            .metadata
            .get("tokens_out")
            .and_then(|value| value.parse().ok())
    }

    /// Convert an SDK result.
    ///
    /// # Errors
    /// Returns [`Error::UnsupportedModelCapability`] when the output envelope
    /// cannot be converted (see [`Envelope::try_from_sdk`]).
    pub fn try_from_sdk(result: sdk::InferenceResult) -> Result<Self> {
        let output_type = OutputType::from_sdk(result.output_type());
        let model_id = result.model_id().to_string();
        let latency_ms = result.latency_ms();
        let execution_target = ExecutionTarget::from_sdk(result.provenance());
        let metrics = InferenceMetrics::from_sdk(result.metrics());
        let tool_calls = result
            .tool_calls()
            .into_iter()
            .map(ToolCall::from_sdk)
            .collect();
        let observation = result.observation_ref().map(ObservationRef::from_sdk);
        let envelope = Envelope::try_from_sdk(result.into_envelope())?;
        Ok(Self {
            envelope,
            output_type,
            model_id,
            latency_ms,
            execution_target,
            metrics,
            tool_calls,
            observation,
        })
    }

    /// Convenience: text payload, if the result is `OutputType::Text`.
    pub fn text(&self) -> Option<&str> {
        match &self.envelope.kind {
            EnvelopeKind::Text { text } => Some(text.as_str()),
            _ => None,
        }
    }

    /// Convenience: the model's chain-of-thought / reasoning text, if any.
    ///
    /// Surfaced from the response envelope's `reasoning_content` metadata —
    /// the same key the SDK's [`reasoning_content`] accessor reads — so it is
    /// independent of the payload [`kind`]: a text result carries its answer
    /// in `text()` and its `<think>` reasoning here. Returns `None` when the
    /// model emitted no reasoning or the backend doesn't surface one.
    ///
    /// [`reasoning_content`]: sdk::InferenceResult::reasoning_content
    /// [`kind`]: Envelope::kind
    pub fn reasoning_content(&self) -> Option<&str> {
        self.envelope
            .metadata
            .get("reasoning_content")
            .map(String::as_str)
    }

    /// Convenience: audio bytes, if the result is `OutputType::Audio`.
    pub fn audio_bytes(&self) -> Option<&[u8]> {
        match &self.envelope.kind {
            EnvelopeKind::Audio { bytes } => Some(bytes.as_slice()),
            _ => None,
        }
    }

    /// Convenience: embedding vector, if the result is `OutputType::Embedding`.
    pub fn embedding(&self) -> Option<&[f32]> {
        match &self.envelope.kind {
            EnvelopeKind::Embedding { values } => Some(values.as_slice()),
            _ => None,
        }
    }
}

impl ExecutionTarget {
    /// Map a pipeline stage's routing target to coarse provenance.
    ///
    /// The orchestrator records `local`, `cloud` or `fallback:<id>` (a
    /// xybrid-hosted server). `device` is accepted as a local spelling too.
    /// Anything else is reported as cloud, so a spelling added later can never
    /// claim that remote work ran on-device.
    fn from_pipeline_target(target: &str) -> Self {
        match target {
            "local" | "device" => Self::Local,
            _ => Self::Cloud,
        }
    }
}

// ============================================================================
// Pipeline handle
// ============================================================================

/// What one stage of a pipeline run produced.
#[derive(Debug, Clone)]
pub struct StageResult {
    /// Stage identifier from the pipeline YAML (`id:`), or the model ID when
    /// the stage declares none. Matches [`Pipeline::stage_names`].
    pub stage_id: String,
    /// This stage's output, which is also the next stage's input — the
    /// transcript of an ASR stage, the reply of an LLM stage.
    pub envelope: Envelope,
    pub output_type: OutputType,
    pub latency_ms: u32,
    /// Where this stage ran. Stages of one pipeline can run in different
    /// places.
    pub execution_target: ExecutionTarget,
    /// Generation figures (TTFT, tokens per second) when this stage is a
    /// language model; `total_ms` is the stage latency and
    /// `stage_latencies_ms` is empty.
    pub metrics: InferenceMetrics,
    pub observation: Option<ObservationRef>,
}

impl StageResult {
    fn try_from_sdk(stage: sdk::PipelineStageTiming) -> Result<Self> {
        let metrics =
            sdk::InferenceMetrics::from_metadata(&stage.output.metadata, stage.latency_ms);
        let envelope = Envelope::try_from_sdk(stage.output)?;
        Ok(Self {
            observation: stage.observation_ref.as_ref().map(ObservationRef::from_sdk),
            execution_target: ExecutionTarget::from_pipeline_target(&stage.target),
            output_type: OutputType::of_envelope(&envelope.kind),
            envelope,
            stage_id: stage.name,
            latency_ms: stage.latency_ms,
            metrics: InferenceMetrics::from_sdk(&metrics),
        })
    }

    /// Convenience: text payload, if this stage produced text.
    pub fn text(&self) -> Option<&str> {
        match &self.envelope.kind {
            EnvelopeKind::Text { text } => Some(text.as_str()),
            _ => None,
        }
    }
}

/// Result of a pipeline run: the final output plus every stage's own output.
#[derive(Debug, Clone)]
pub struct PipelineResult {
    /// The final stage's output — the same envelope as the last entry of
    /// [`stages`](Self::stages).
    pub envelope: Envelope,
    pub output_type: OutputType,
    /// Wall-clock time of the whole run.
    pub latency_ms: u32,
    /// Every executed stage, in order.
    pub stages: Vec<StageResult>,
    pub observation: Option<ObservationRef>,
}

impl PipelineResult {
    /// Fails if the final output or any stage's output cannot be converted
    /// (see [`Envelope::try_from_sdk`]): a run never reports success with one
    /// of its outputs missing.
    fn try_from_sdk(result: sdk::PipelineExecutionResult) -> Result<Self> {
        Ok(Self {
            observation: result
                .observation_ref
                .as_ref()
                .map(ObservationRef::from_sdk),
            envelope: Envelope::try_from_sdk(result.output)?,
            output_type: OutputType::from_sdk(result.output_type),
            latency_ms: result.total_latency_ms,
            stages: result
                .stages
                .into_iter()
                .map(StageResult::try_from_sdk)
                .collect::<Result<_>>()?,
        })
    }

    /// The stage with this identifier, if it ran.
    pub fn stage(&self, stage_id: &str) -> Option<&StageResult> {
        self.stages.iter().find(|stage| stage.stage_id == stage_id)
    }

    /// Convenience: final text payload, if the last stage produced text.
    pub fn text(&self) -> Option<&str> {
        match &self.envelope.kind {
            EnvelopeKind::Text { text } => Some(text.as_str()),
            _ => None,
        }
    }

    /// Convenience: final audio bytes, if the last stage produced audio.
    pub fn audio_bytes(&self) -> Option<&[u8]> {
        match &self.envelope.kind {
            EnvelopeKind::Audio { bytes } => Some(bytes.as_slice()),
            _ => None,
        }
    }
}

/// FFI-friendly handle around a loaded multi-stage pipeline.
///
/// Construction intentionally collapses the SDK's `PipelineRef -> Pipeline`
/// sequence into one fallible operation. Foreign callers receive one opaque
/// handle with constructors, introspection, and execution methods.
pub struct Pipeline {
    inner: sdk::Pipeline,
}

impl Pipeline {
    /// Parse and load a pipeline from YAML content.
    pub fn from_yaml(yaml: String) -> Result<Arc<Self>> {
        let pipeline = sdk::PipelineRef::from_yaml(&yaml)?.load()?;
        Ok(Arc::new(Self { inner: pipeline }))
    }

    /// Read, parse, and load a pipeline from a YAML file.
    pub fn from_file(path: String) -> Result<Arc<Self>> {
        let pipeline = sdk::PipelineRef::from_file(path)?.load()?;
        Ok(Arc::new(Self { inner: pipeline }))
    }

    /// Load a pipeline bundle.
    ///
    /// Pipeline bundles are YAML files today. Keeping a distinct constructor
    /// preserves the foreign API when richer bundle formats are introduced.
    pub fn from_bundle(path: String) -> Result<Arc<Self>> {
        Self::from_file(path)
    }

    /// Execute every stage, downloading any missing models first.
    ///
    /// Observation controls apply to the workflow and every stage;
    /// `correlation_id` is copied onto the run's telemetry.
    ///
    /// # Errors
    ///
    /// [`Error::ConfigError`] when `options` sets `generation_config` or
    /// `abort_on` — a pipeline run cannot honour either, and ignoring them
    /// would look like success. Per-stage generation settings belong in the
    /// pipeline YAML. Otherwise any load or stage failure.
    pub fn run(&self, envelope: Envelope, options: RunOptions) -> Result<PipelineResult> {
        let sdk_options = pipeline_run_options(options)?;
        let envelope = envelope.into_sdk()?;
        let result = self.inner.run_with_options(&envelope, &sdk_options)?;
        PipelineResult::try_from_sdk(result)
    }

    /// Pipeline name from the YAML definition, if present.
    pub fn name(&self) -> Option<String> {
        self.inner.name().map(str::to_string)
    }

    /// Stage identifiers in execution order.
    pub fn stage_names(&self) -> Vec<String> {
        self.inner.stage_names()
    }

    /// Number of stages in the pipeline.
    pub fn stage_count(&self) -> u32 {
        u32::try_from(self.inner.stage_count()).unwrap_or(u32::MAX)
    }
}

/// Keep the [`RunOptions`] fields a pipeline run honours and reject those
/// that would change what it generates (`generation_config`, `abort_on`).
/// The remaining fields are inert here and accepted: the cloud-fallback
/// knobs, and `frame_session_id`, which samples model runs only.
fn pipeline_run_options(options: RunOptions) -> Result<sdk::RunOptions> {
    if options.generation_config.is_some() {
        return Err(Error::ConfigError {
            message: "generation_config is not supported on pipeline runs; set per-stage \
                      options in the pipeline YAML"
                .into(),
        });
    }
    if !options.abort_on.is_empty() {
        return Err(Error::ConfigError {
            message: "abort_on is not supported on pipeline runs".into(),
        });
    }
    let mut sdk_options = sdk::RunOptions::new();
    sdk_options.observation = options.observation()?;
    if let Some(correlation_id) = options.correlation_id {
        sdk_options = sdk_options.with_correlation_id(correlation_id);
    }
    Ok(sdk_options)
}

// ============================================================================
// Device / platform push API (host → Rust, one-way)
// ============================================================================

/// Thermal pressure tier reported by the host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThermalState {
    Normal,
    Warm,
    Hot,
    Critical,
}

impl ThermalState {
    fn to_sdk(self) -> sdk::ThermalState {
        match self {
            ThermalState::Normal => sdk::ThermalState::Normal,
            ThermalState::Warm => sdk::ThermalState::Warm,
            ThermalState::Hot => sdk::ThermalState::Hot,
            ThermalState::Critical => sdk::ThermalState::Critical,
        }
    }
}

/// Push the latest thermal state from the host into the SDK's global
/// [`ResourceMonitor`]. One-way (host → Rust), no callbacks.
///
/// [`ResourceMonitor`]: sdk::ResourceMonitor
pub fn set_thermal_state(state: ThermalState) {
    sdk::set_thermal_state(state.to_sdk());
}

pub fn clear_thermal_state() {
    sdk::clear_thermal_state();
}

/// Push battery level as a 0–100 percentage. Same lifecycle as
/// [`set_thermal_state`]. Values above 100 are clamped by the SDK.
pub fn set_battery_level(percent: u8) {
    sdk::set_battery_level(percent);
}

pub fn clear_battery_level() {
    sdk::clear_battery_level();
}

// ============================================================================
// Voice info (TTS models)
// ============================================================================

/// FFI mirror of [`sdk::VoiceInfo`]. Plain fields, no methods, so every
/// generator describes it as a record.
///
/// `index` and `preview_url` from the core type are deliberately dropped:
/// `index` is a load-time embedding offset that's meaningless to foreign
/// consumers, and `preview_url` is unused by all current bindings. Add
/// them back here if a binding starts surfacing them.
#[derive(Debug, Clone)]
pub struct VoiceInfo {
    pub id: String,
    pub name: String,
    pub gender: Option<String>,
    pub language: Option<String>,
    pub style: Option<String>,
}

impl VoiceInfo {
    pub fn from_sdk(v: sdk::VoiceInfo) -> Self {
        Self {
            id: v.id,
            name: v.name,
            gender: v.gender,
            language: v.language,
            style: v.style,
        }
    }
}

// ============================================================================
// Model loader + model handle
// ============================================================================

/// Prepares a raw GGUF file for a directory load and returns that directory.
///
/// Generates `model_metadata.json` from the GGUF header and writes it beside
/// the file unless one is already there, so a second call writes nothing and
/// a hand-written metadata file is never replaced. The sidecar appears whole
/// or not at all, so concurrent calls for one file are safe. A bare file name
/// (`model.gguf`) resolves to the current directory, `.`. The returned
/// directory is what `xybrid_sdk::ModelLoader::from_directory` expects.
///
/// This reads the GGUF header and may write the sidecar, so call it off a UI
/// thread. [`ModelLoader::from_model_file`] is this step plus a directory
/// loader.
///
/// # Errors
///
/// [`Error::ConfigError`] when `path` is empty or names no file, or when the
/// metadata cannot be generated; [`Error::IoError`] when the sidecar cannot be
/// written, for example into a read-only app bundle or on a filesystem that
/// does not support hard links. An existing sidecar does not need a hard link.
pub fn prepare_model_file(path: &str) -> Result<std::path::PathBuf> {
    if path.is_empty() {
        return Err(Error::ConfigError {
            message: "path is empty".to_string(),
        });
    }
    let gguf_path = std::path::Path::new(path);
    if !gguf_path.exists() {
        return Err(Error::ConfigError {
            message: format!("GGUF file not found: {path}"),
        });
    }

    let metadata = sdk::metadata_gen::generate_metadata_for_gguf_file(gguf_path).map_err(|e| {
        Error::ConfigError {
            message: format!("failed to generate metadata for GGUF file: {e}"),
        }
    })?;

    let parent_dir = model_file_directory(gguf_path).ok_or_else(|| Error::ConfigError {
        message: "cannot determine parent directory of GGUF file".to_string(),
    })?;

    // Write the sidecar only if absent, so re-loading the same file is
    // idempotent and never clobbers a user-authored metadata file. It is
    // published whole, so a concurrent first load never reads half of it.
    let metadata_path = parent_dir.join("model_metadata.json");
    if !metadata_path.exists() {
        let json = serde_json::to_string_pretty(&metadata).map_err(|e| Error::ConfigError {
            message: format!("failed to serialize metadata: {e}"),
        })?;
        publish_if_absent(&metadata_path, json.as_bytes()).map_err(|e| Error::IoError {
            message: format!("failed to write model_metadata.json: {e}"),
        })?;
    }

    Ok(parent_dir.to_path_buf())
}

/// Publishes `contents` as `path` unless a file is already there, without
/// ever exposing a partial file. The bytes go to a uniquely named temporary
/// file in the same directory, which is then hard-linked into place; a link
/// never replaces an existing file. Losing that race to a concurrent call is
/// success. If the filesystem cannot publish without replacement, this fails
/// without modifying the destination.
fn publish_if_absent(path: &std::path::Path, contents: &[u8]) -> std::io::Result<()> {
    publish_if_absent_with_link(path, contents, |source, destination| {
        std::fs::hard_link(source, destination)
    })
}

fn publish_if_absent_with_link(
    path: &std::path::Path,
    contents: &[u8],
    link: impl FnOnce(&std::path::Path, &std::path::Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    use std::hash::{Hash, Hasher};
    use std::io::{ErrorKind, Write};

    // Process, thread and time keep concurrent writers on separate names;
    // `create_new` refuses to share one if they ever collide.
    let mut thread = std::collections::hash_map::DefaultHasher::new();
    std::thread::current().id().hash(&mut thread);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or_default();
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("file");
    let temporary = path.with_file_name(format!(
        ".{name}.{}.{:x}.{nanos}.tmp",
        std::process::id(),
        thread.finish()
    ));

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let written = file.write_all(contents);
    drop(file);
    let published = written.and_then(|()| match link(&temporary, path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error),
    });
    let _ = std::fs::remove_file(&temporary);
    published
}

/// The directory a GGUF's sidecar belongs in: its parent, or `.` for a bare
/// file name, whose parent is the empty path that no directory load accepts.
fn model_file_directory(gguf_path: &std::path::Path) -> Option<&std::path::Path> {
    match gguf_path.parent() {
        Some(parent) if parent.as_os_str().is_empty() => Some(std::path::Path::new(".")),
        parent => parent,
    }
}

/// FFI-friendly model loader. Constructors return `Arc<Self>` so the same
/// loader can be passed across threads or held by the host while the
/// `load` future runs.
pub struct ModelLoader {
    inner: sdk::ModelLoader,
}

impl ModelLoader {
    /// Resolve via the xybrid registry API. Recommended path.
    pub fn from_registry(id: String) -> Arc<Self> {
        Arc::new(Self {
            inner: sdk::ModelLoader::from_registry(&id),
        })
    }

    /// Registry resolution forced to a specific platform string.
    pub fn from_registry_with_platform(id: String, platform: String) -> Arc<Self> {
        Arc::new(Self {
            inner: sdk::ModelLoader::from_registry_with_platform(&id, &platform),
        })
    }

    /// Try the registry id at the cloud gateway while the weights download.
    /// Only ids also listed in the gateway catalog can be served remotely.
    ///
    /// Requires a resolvable API key, an uncached model, and a chat model the
    /// registry serves as a direct download (a GGUF or vision-language
    /// variant, not a `.xyb` bundle); otherwise this behaves exactly like
    /// [`Self::from_registry`]. [`Self::will_speculate`] checks the first two
    /// before loading; `is_cloud_serving` on the loaded model reports the
    /// outcome.
    pub fn from_registry_speculative(id: String) -> Arc<Self> {
        Arc::new(Self {
            inner: sdk::ModelLoader::from_registry(&id).with_speculative_cloud(true),
        })
    }

    /// Speculative variant of [`Self::from_registry_with_platform`].
    pub fn from_registry_speculative_with_platform(id: String, platform: String) -> Arc<Self> {
        Arc::new(Self {
            inner: sdk::ModelLoader::from_registry_with_platform(&id, &platform)
                .with_speculative_cloud(true),
        })
    }

    /// Whether [`Self::load`] may speculate: speculation enabled, an API key
    /// resolves, and the model is not already cached. Never touches the
    /// network, so it cannot know the model type: the load asks the registry
    /// and speculates only for a chat model.
    pub fn will_speculate(&self) -> bool {
        self.inner.will_speculate()
    }

    /// Load from a local model directory (must contain `model_metadata.json`).
    pub fn from_directory(path: String) -> Result<Arc<Self>> {
        let inner = sdk::ModelLoader::from_directory(path).map_err(Error::from)?;
        Ok(Arc::new(Self { inner }))
    }

    /// Load from a local `.xyb` bundle file.
    pub fn from_bundle(path: String) -> Result<Arc<Self>> {
        let inner = sdk::ModelLoader::from_bundle(path).map_err(Error::from)?;
        Ok(Arc::new(Self { inner }))
    }

    /// Resolve a HuggingFace repo (`org/repo` or `org/repo:variant`).
    pub fn from_huggingface(repo: String) -> Arc<Self> {
        Arc::new(Self {
            inner: sdk::ModelLoader::from_huggingface_parsed(&repo),
        })
    }

    /// Resolve a HuggingFace repository pinned to an explicit revision.
    pub fn from_huggingface_with_revision(repo: String, revision: String) -> Arc<Self> {
        Arc::new(Self {
            inner: sdk::ModelLoader::from_huggingface_with_revision(&repo, &revision),
        })
    }

    /// Load from a raw GGUF file: auto-generate `model_metadata.json` from the
    /// GGUF header (writing it next to the file if absent), then load the parent
    /// directory. Mirrors the pre-bolt C ABI's `from_model_file`; the sidecar
    /// step is [`prepare_model_file`], which runs here, at construction.
    ///
    /// # Errors
    /// [`Error::ConfigError`] on an empty/missing path or metadata-generation
    /// failure; [`Error::IoError`] if the metadata sidecar can't be written.
    pub fn from_model_file(path: String) -> Result<Arc<Self>> {
        let directory = prepare_model_file(&path)?;
        let inner = sdk::ModelLoader::from_directory(directory).map_err(Error::from)?;
        Ok(Arc::new(Self { inner }))
    }

    pub fn model_id(&self) -> Option<String> {
        self.inner.model_id().map(str::to_string)
    }

    pub fn version(&self) -> Option<String> {
        self.inner.version().map(str::to_string)
    }

    pub fn source_type(&self) -> String {
        self.inner.source_type().to_string()
    }

    /// A loader with validated controls for its next load operation.
    pub fn with_observation(&self, controls: ObservationControls) -> Result<Arc<Self>> {
        let observation = controls.to_sdk()?;
        let mut inner = self.inner.clone();
        if let Some(observation) = observation {
            inner = inner.observation(observation);
        }
        Ok(Arc::new(Self { inner }))
    }

    /// Synchronous load. For UI hosts use [`load_async`](Self::load_async).
    pub fn load(&self) -> Result<Arc<XybridModel>> {
        let model = self.inner.load().map_err(Error::from)?;
        ensure_ffi_supported(&model)?;
        Ok(Arc::new(XybridModel { inner: model }))
    }

    /// Async load — the SDK offloads to `spawn_blocking` internally so this
    /// is safe to `await` from UI runtimes.
    pub async fn load_async(&self) -> Result<Arc<XybridModel>> {
        let model = self.inner.load_async().await.map_err(Error::from)?;
        ensure_ffi_supported(&model)?;
        Ok(Arc::new(XybridModel { inner: model }))
    }

    /// Start the download in the background and return a handle to watch.
    ///
    /// This is what gives a blocking host a progress bar: `load` has no
    /// object to poll while it runs, this does. The download fills the normal
    /// SDK cache, so the later `load` hits it and returns at once. Returns
    /// immediately; a source with nothing to fetch comes back `Ready`.
    pub fn start_download(&self) -> Arc<ModelDownload> {
        Arc::new(ModelDownload {
            inner: self.inner.start_download(),
        })
    }
}

/// FFI-friendly handle over a background model download.
///
/// Three ways to read it, all fed by the same aggregated source:
/// [`Self::status`] for a snapshot, [`Self::next_status`] to block until it
/// changes, and [`Self::watch`] for pushed updates. `watch` takes a Rust
/// closure that never crosses the FFI boundary — binding crates use it to
/// feed their own transport (a BoltFFI stream, a flutter_rust_bridge sink).
pub struct ModelDownload {
    inner: Arc<sdk::ModelDownload>,
}

impl ModelDownload {
    /// Start downloading a registry model without loading it.
    pub fn from_registry(id: String) -> Arc<Self> {
        Arc::new(Self {
            inner: sdk::ModelLoader::from_registry(&id).start_download(),
        })
    }

    /// Registry download forced to a specific platform string.
    pub fn from_registry_with_platform(id: String, platform: String) -> Arc<Self> {
        Arc::new(Self {
            inner: sdk::ModelLoader::from_registry_with_platform(&id, &platform).start_download(),
        })
    }

    /// Current snapshot. Never blocks — safe from a UI thread or a render loop.
    pub fn status(&self) -> DownloadStatus {
        DownloadStatus::from_sdk(self.inner.status())
    }

    /// Whether the download reached a terminal state.
    pub fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }

    /// The failure message once the download ended in `Failed` or `Cancelled`.
    pub fn error(&self) -> Option<String> {
        self.inner.error()
    }

    /// Block until the status changes, `timeout_ms` elapses, or the download
    /// finishes, then report the snapshot.
    ///
    /// Terminal states return immediately, so a host loop driven by this
    /// cannot hang. Call it off the UI thread. A `timeout_ms` of 0 makes it a
    /// non-blocking read, identical to [`Self::status`].
    pub fn next_status(&self, timeout_ms: u64) -> DownloadStatus {
        DownloadStatus::from_sdk(
            self.inner
                .next_status_snapshot(Duration::from_millis(timeout_ms)),
        )
    }

    /// Block until the download reaches a terminal state or `timeout_ms`
    /// elapses.
    pub fn wait(&self, timeout_ms: u64) -> DownloadStatus {
        DownloadStatus::from_sdk(self.inner.wait(Duration::from_millis(timeout_ms)))
    }

    /// Ask the download to stop. Idempotent; a no-op once terminal.
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    /// Register a Rust-side observer for pushed updates. The current snapshot
    /// arrives synchronously, so a late subscriber still gets a first frame.
    pub fn watch<F>(&self, observer: F)
    where
        F: Fn(DownloadStatus) + Send + Sync + 'static,
    {
        self.inner
            .watch(move |status| observer(DownloadStatus::from_sdk(status)));
    }
}

/// FFI-friendly handle around a loaded [`sdk::XybridModel`].
///
/// `Arc<Self>` for shareability across threads / callbacks / generators.
/// The inner SDK model already clones cheaply (shared `Arc<RwLock<…>>`),
/// so cloning the facade handle is also cheap.
pub struct XybridModel {
    inner: sdk::XybridModel,
}

impl XybridModel {
    /// The immutable observation of the operation that originally loaded this model.
    pub fn load_observation_ref(&self) -> Option<ObservationRef> {
        self.inner
            .load_observation_ref()
            .map(ObservationRef::from_sdk)
    }

    // -- Identity / capability accessors ------------------------------------

    pub fn model_id(&self) -> String {
        self.inner.model_id().to_string()
    }

    pub fn version(&self) -> String {
        self.inner.version().to_string()
    }

    pub fn output_type(&self) -> OutputType {
        OutputType::from_sdk(self.inner.output_type())
    }

    pub fn is_loaded(&self) -> bool {
        self.inner.is_loaded()
    }

    /// Whether a run would try the gateway because the local weights are not ready.
    pub fn is_cloud_serving(&self) -> bool {
        self.inner.is_cloud_serving()
    }

    /// Snapshot of the background download: state + progress in one read, so a
    /// polling host never sees a torn pair. Reports `Ready` at 1.0 for an
    /// ordinary local model, so hosts need no special case.
    pub fn download_status(&self) -> DownloadStatus {
        DownloadStatus::from_sdk(self.inner.download_status())
    }

    /// Block until the download reaches a terminal state or `timeout_ms`
    /// elapses, then report it.
    ///
    /// The polling helper for hosts that just want "tell me when it's
    /// on-device": call it from a background thread / coroutine / detached
    /// task, in the same place `load` is already called off the UI thread.
    /// Deliberately a blocking call rather than a progress *callback* — no
    /// closure has to cross the FFI boundary. Returns immediately for a
    /// non-speculative model.
    ///
    /// A `timeout_ms` of 0 makes this a non-blocking read, identical to
    /// [`Self::download_status`].
    pub fn await_download(&self, timeout_ms: u64) -> DownloadStatus {
        DownloadStatus::from_sdk(self.inner.await_download(timeout_ms))
    }

    /// Register a Rust-side observer for pushed download updates on a
    /// speculatively-loaded model — the push counterpart of
    /// [`Self::await_download`].
    ///
    /// The current snapshot arrives synchronously and the observer is dropped
    /// once the download is terminal. The closure never crosses the FFI
    /// boundary; binding crates forward it into their own transport.
    pub fn watch_download<F>(&self, observer: F)
    where
        F: Fn(DownloadStatus) + Send + Sync + 'static,
    {
        self.inner
            .watch_download(move |status| observer(DownloadStatus::from_sdk(status)));
    }

    pub fn supports_streaming(&self) -> bool {
        self.inner.supports_streaming()
    }

    /// Whether this model emits true token-by-token output.
    pub fn supports_token_streaming(&self) -> bool {
        self.inner.supports_token_streaming()
    }

    /// Return the model's resolved generation defaults.
    pub fn default_generation_config(&self) -> GenerationConfig {
        GenerationConfig::from_sdk(self.inner.default_generation_config())
    }

    pub fn is_llm(&self) -> bool {
        self.inner.is_llm()
    }

    /// Whether the model bundle declares local tool-calling support.
    ///
    /// Advisory tri-state: `None` means the bundle says nothing, so the host
    /// cannot tell. Gate tool UI on it; enforcement stays at run time — a
    /// tools-bearing request against a model whose chat template has no tool
    /// support fails as invalid input regardless of what this reports.
    pub fn supports_tool_calling(&self) -> Option<bool> {
        self.inner.supports_tool_calling()
    }

    pub fn has_voices(&self) -> bool {
        self.inner.has_voices()
    }

    pub fn voices(&self) -> Vec<VoiceInfo> {
        self.inner
            .voices()
            .unwrap_or_default()
            .into_iter()
            .map(VoiceInfo::from_sdk)
            .collect()
    }

    pub fn default_voice(&self) -> Option<VoiceInfo> {
        self.inner.default_voice().map(VoiceInfo::from_sdk)
    }

    pub fn voice(&self, voice_id: String) -> Option<VoiceInfo> {
        self.inner.voice(&voice_id).map(VoiceInfo::from_sdk)
    }

    // -- Inference ----------------------------------------------------------

    fn refuse_decision_surface(&self, envelope: &sdk::ir::Envelope, surface: &str) -> Result<()> {
        if self.inner.is_decision_model() || envelope.kind.contains_decision_kind() {
            return Err(Error::UnsupportedModelCapability {
                message: format!("decision models do not support {surface}"),
            });
        }
        Ok(())
    }

    /// Run inference with no overrides.
    pub fn run(&self, envelope: Envelope) -> Result<InferenceResult> {
        let env = envelope.into_sdk()?;
        let result = self.inner.run(&env, None).map_err(Error::from)?;
        InferenceResult::try_from_sdk(result)
    }

    /// Run inference with explicit [`RunOptions`] and an optional
    /// cancellation handle.
    pub fn run_with_options(
        &self,
        envelope: Envelope,
        options: RunOptions,
        cancel: Option<Arc<CancellationToken>>,
    ) -> Result<InferenceResult> {
        // A decision run ends a cancelled token with `Cancelled`. Other models
        // keep reporting it through the abort policy, as before decisions.
        if self.inner.is_decision_model()
            && cancel.as_ref().is_some_and(|token| token.is_cancelled())
        {
            return Err(Error::Cancelled {
                message: "decision cancelled".into(),
            });
        }
        let env = envelope.into_sdk()?;
        if options.generation_config.is_some() {
            self.refuse_decision_surface(&env, "generation settings")?;
        }
        if options.fallback_to_cloud {
            self.refuse_decision_surface(&env, "cloud fallback")?;
        }
        let opts =
            options.to_sdk_over(cancel.as_deref(), self.inner.default_generation_config())?;
        let result = self
            .inner
            .run_with_options(&env, &opts)
            .map_err(Error::from)?;
        InferenceResult::try_from_sdk(result)
    }

    /// Run inference with conversation history (LLM chat).
    ///
    /// The context is passed by value (the inner SDK type clones cheaply)
    /// so the caller's [`ConversationContextHandle`] remains untouched —
    /// matching the SDK's "does not mutate the context" contract.
    pub fn run_with_context(
        &self,
        envelope: Envelope,
        context: Arc<ConversationContextHandle>,
        generation_config: Option<GenerationConfig>,
    ) -> Result<InferenceResult> {
        let env = envelope.into_sdk()?;
        self.refuse_decision_surface(&env, "conversation history")?;
        let ctx = context.snapshot();
        let gc = generation_config
            .as_ref()
            .map(|config| config.apply_over(self.inner.default_generation_config()))
            .transpose()?;
        let result = self
            .inner
            .run_with_context(&env, &ctx, gc.as_ref())
            .map_err(Error::from)?;
        InferenceResult::try_from_sdk(result)
    }

    /// Run inference with conversation history, explicit [`RunOptions`] and an
    /// optional cancellation handle.
    ///
    /// The options counterpart of [`Self::run_with_context`], mirroring
    /// [`Self::run_with_options`]. Prefer this when the caller has anything
    /// beyond a generation config to say — the plain `run_with_context` reads
    /// only the generation config, so abort signals and cloud fallback would
    /// otherwise be silently dropped.
    pub fn run_with_context_options(
        &self,
        envelope: Envelope,
        context: Arc<ConversationContextHandle>,
        options: RunOptions,
        cancel: Option<Arc<CancellationToken>>,
    ) -> Result<InferenceResult> {
        let env = envelope.into_sdk()?;
        self.refuse_decision_surface(&env, "conversation history")?;
        let ctx = context.snapshot();
        let opts =
            options.to_sdk_over(cancel.as_deref(), self.inner.default_generation_config())?;
        let result = self
            .inner
            .run_with_context_options(&env, &ctx, &opts)
            .map_err(Error::from)?;
        InferenceResult::try_from_sdk(result)
    }

    /// Async inference. The SDK offloads to `spawn_blocking` internally.
    ///
    /// Takes no [`RunOptions`]: the run has no explicit parent, conversation
    /// id or trace suppression, and takes its parent only from the ambient
    /// OpenTelemetry context where the future first runs (a context the host
    /// attached on another thread is not seen; poll the future under that
    /// context or wrap it with `FutureExt::with_context`). Hosts that pass a
    /// `traceparent` use [`Self::run_with_options`] or [`Self::run_stream`],
    /// which take [`RunOptions`].
    pub async fn run_async(&self, envelope: Envelope) -> Result<InferenceResult> {
        let env = envelope.into_sdk()?;
        let result = self
            .inner
            .run_async(&env, None)
            .await
            .map_err(Error::from)?;
        InferenceResult::try_from_sdk(result)
    }

    /// Start inference and return a pull-based token stream.
    ///
    /// The returned session owns a bounded channel and the inference worker
    /// owns a clone of the model, so both remain alive until inference ends.
    /// Dropping the session before its terminal event cancels the run: it
    /// stops at its next token and is recorded as a user cancellation
    /// (`error.type` `cancelled`), not as an error.
    ///
    /// # Errors
    ///
    /// Returns an error when the envelope is invalid or the worker thread
    /// cannot be created. Inference failures arrive as [`StreamEvent::Error`].
    pub fn run_stream(
        &self,
        envelope: Envelope,
        options: RunOptions,
        cancel: Option<Arc<CancellationToken>>,
    ) -> Result<Arc<StreamingSession>> {
        let envelope = envelope.into_sdk()?;
        self.refuse_decision_surface(&envelope, "streaming")?;
        let options =
            options.to_sdk_over(cancel.as_deref(), self.inner.default_generation_config())?;
        let model = self.inner.clone();
        let context = sdk::observability::CapturedContext::capture();

        if model.output_type() == sdk::OutputType::Audio {
            let token = options.cancellation_token.clone().unwrap_or_default();
            let mut options = options;
            options.cancellation_token = Some(token.clone());
            let worker_cancel = token.clone();
            let (sender, receiver) = mpsc::sync_channel(STREAM_CHANNEL_CAPACITY);
            std::thread::Builder::new()
                .name("xybrid-tts-stream".into())
                .spawn(move || {
                    let _context = context.enter();
                    let started = std::time::Instant::now();
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        model.run_tts_streaming(&envelope, &options, |packet| {
                            send_audio_event(
                                &sender,
                                StreamEvent::Audio(packet.into()),
                                &worker_cancel,
                                false,
                            )
                        })
                    }));
                    let terminal = match result {
                        Ok(result) => match result.map_err(Error::from).and_then(|summary| {
                            let mut result =
                                InferenceResult::try_from_sdk(sdk::InferenceResult::new(
                                    summary.summary.into_envelope(),
                                    model.model_id(),
                                    started.elapsed().as_millis() as u32,
                                ))?;
                            result.observation =
                                summary.observation.as_ref().map(ObservationRef::from_sdk);
                            Ok(result)
                        }) {
                            Ok(result) => StreamEvent::Complete(result),
                            Err(error) => StreamEvent::Error(error),
                        },
                        Err(_) => StreamEvent::Error(Error::InferenceError {
                            message: "TTS worker panicked".into(),
                        }),
                    };
                    send_audio_event(&sender, terminal, &worker_cancel, true);
                })
                .map_err(|e| Error::InferenceError {
                    message: format!("failed to start TTS worker: {e}"),
                })?;
            return Ok(Arc::new(StreamingSession {
                receiver: Mutex::new(receiver),
                audio_cancel: Some(token),
                ended: AtomicBool::new(false),
            }));
        }

        StreamingSession::spawn_tokens(move |on_token| {
            model.run_streaming_with_options(&envelope, &options, on_token)
        })
        .map_err(|error| Error::InferenceError {
            message: format!("failed to start streaming worker: {error}"),
        })
    }

    /// Start context-aware inference and return a pull-based token stream.
    ///
    /// Mirrors [`run_stream`](Self::run_stream) but seeds the worker with a
    /// snapshot of `context`'s conversation history so multi-turn chat streams.
    ///
    /// # Errors
    ///
    /// Returns an error when the envelope is invalid or the worker thread
    /// cannot be created. Inference failures arrive as [`StreamEvent::Error`].
    pub fn run_stream_with_context(
        &self,
        envelope: Envelope,
        context: Arc<ConversationContextHandle>,
        options: RunOptions,
        cancel: Option<Arc<CancellationToken>>,
    ) -> Result<Arc<StreamingSession>> {
        let envelope = envelope.into_sdk()?;
        self.refuse_decision_surface(&envelope, "streaming")?;
        let ctx = context.snapshot();
        let options =
            options.to_sdk_over(cancel.as_deref(), self.inner.default_generation_config())?;
        let model = self.inner.clone();

        StreamingSession::spawn_tokens(move |on_token| {
            model.run_streaming_with_context_options(&envelope, &ctx, &options, on_token)
        })
        .map_err(|error| Error::InferenceError {
            message: format!("failed to start streaming worker: {error}"),
        })
    }

    // -- Lifecycle ----------------------------------------------------------

    pub fn warmup(&self) -> Result<()> {
        self.inner.warmup().map_err(Error::from)
    }

    pub async fn warmup_async(&self) -> Result<()> {
        self.inner.warmup_async().await.map_err(Error::from)
    }

    pub fn unload(&self) -> Result<()> {
        self.inner.unload().map_err(Error::from)
    }

    /// Open a live ASR session on this model: feed microphone PCM in, read
    /// partial transcripts out.
    ///
    /// This is the live-capture surface, distinct from one-shot transcription
    /// of a finished buffer (`run`). The model is already loaded, so opening a
    /// session starts a worker and warms the weights — it does not reload.
    ///
    /// # Errors
    ///
    /// [`Error::StreamingNotSupported`] if the model is not an ASR model,
    /// [`Error::ConfigError`] if the sample rate is not 16 kHz, and
    /// [`Error::LoadError`] if the worker thread cannot be spawned.
    pub fn stream(&self, config: StreamingConfig) -> Result<Arc<AsrSession>> {
        let sdk_config = config.to_sdk()?;
        let stream = self.inner.stream(sdk_config).map_err(Error::from)?;
        AsrSession::spawn(stream)
    }
}

// ============================================================================
// Live ASR session
// ============================================================================

/// 16 kHz mono — the only sample rate the ASR backends accept.
pub const REQUIRED_SAMPLE_RATE: u32 = 16_000;

/// How voice-activity detection (VAD) chunking is resolved for a session.
///
/// One decision in one type, rather than a `bool` + `Option<String>` pair
/// where "disabled, yet a model directory is set" is representable.
///
/// There is deliberately no "on, with the default model" variant: nothing
/// ships a bundled Silero model, and the core handles VAD-enabled-without-a-
/// directory by printing a warning and silently falling back to fixed-window
/// chunking. A variant whose only possible meaning is "quietly did nothing"
/// is worse than no variant, so enabling VAD requires naming a directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VadMode {
    /// Fixed time-window chunking; no voice-activity detection.
    Off,
    /// VAD on, using the Silero model in this directory, which must contain a
    /// `model.onnx`.
    Enabled { model_dir: String },
}

/// Configuration for a live ASR session.
///
/// The model is not named here — it comes from the loaded [`XybridModel`] the
/// session is opened on. This only configures *how* the audio is chunked.
#[derive(Debug, Clone)]
pub struct StreamingConfig {
    /// Sample rate of the audio you will feed. Must be
    /// [`REQUIRED_SAMPLE_RATE`]; validated rather than forwarded, because the
    /// backends are fixed at 16 kHz.
    pub sample_rate: u32,
    /// Voice-activity-detection mode.
    pub vad: VadMode,
    /// VAD sensitivity, 0.0–1.0. Ignored when `vad` is [`VadMode::Off`].
    pub vad_threshold: f32,
    /// Language hint (e.g. `"en"`); `None` uses the model default.
    pub language: Option<String>,
    /// Whisper encoder context in mel frames; `None` uses the model default.
    pub audio_ctx: Option<u32>,
    pub observation: Option<ObservationControls>,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            sample_rate: REQUIRED_SAMPLE_RATE,
            vad: VadMode::Off,
            vad_threshold: 0.5,
            language: None,
            audio_ctx: None,
            observation: None,
        }
    }
}

impl StreamingConfig {
    /// Validate and convert to the SDK's `StreamConfig`.
    fn to_sdk(&self) -> Result<sdk::StreamConfig> {
        if self.sample_rate != REQUIRED_SAMPLE_RATE {
            return Err(Error::ConfigError {
                message: format!(
                    "sample_rate must be {REQUIRED_SAMPLE_RATE} Hz, got {}",
                    self.sample_rate
                ),
            });
        }
        let (enable_vad, vad_model_dir) = match &self.vad {
            VadMode::Off => (false, None),
            VadMode::Enabled { model_dir } => (true, Some(model_dir.clone())),
        };
        Ok(sdk::StreamConfig {
            enable_vad,
            vad_threshold: self.vad_threshold,
            vad_model_dir,
            language: self.language.clone(),
            audio_ctx: self.audio_ctx,
            observation: self
                .observation
                .as_ref()
                .map(ObservationControls::to_sdk)
                .transpose()?
                .flatten(),
        })
    }
}

/// A partial transcript emitted while audio is streaming.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialResult {
    /// Best-effort transcript so far. Cumulative, not a delta.
    pub text: String,
    /// `true` once this span is committed and will not change.
    pub is_stable: bool,
    /// Monotonic chunk sequence number this result corresponds to.
    pub chunk_sequence: u64,
    /// Audio covered so far, in milliseconds.
    pub audio_duration_ms: u64,
    pub decoder_observation: Option<ObservationRef>,
}

impl From<sdk::PartialResult> for PartialResult {
    fn from(p: sdk::PartialResult) -> Self {
        Self {
            text: p.text,
            is_stable: p.is_stable,
            chunk_sequence: p.chunk_index,
            audio_duration_ms: p.audio_duration_ms,
            decoder_observation: p.decoder_observation.as_ref().map(ObservationRef::from_sdk),
        }
    }
}

/// Final transcription and the workflow that produced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptionResult {
    pub text: String,
    pub duration_ms: u64,
    pub chunks_processed: u64,
    pub observation: Option<ObservationRef>,
}
impl From<sdk::TranscriptionResult> for TranscriptionResult {
    fn from(result: sdk::TranscriptionResult) -> Self {
        Self {
            text: result.text,
            duration_ms: result.duration_ms,
            chunks_processed: result.chunks_processed,
            observation: result.observation.as_ref().map(ObservationRef::from_sdk),
        }
    }
}

/// What a live ASR session reports to its observers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsrEvent {
    /// A rolling-window chunk produced a transcript.
    Partial(PartialResult),
    /// The session is over — flushed, closed, or its worker died. No further
    /// events follow, so a binding closes its stream here.
    Finished,
}

/// An in-process observer of a live ASR session. Never crosses an FFI
/// boundary; bindings forward events into their own transport from inside one.
pub(crate) type AsrObserver = Box<dyn Fn(AsrEvent) + Send + Sync>;

/// Observer bookkeeping for one session.
///
/// Everything lives under a single mutex on purpose. The observers, the
/// pending partial and the finished flag are read and written together, and
/// splitting them across locks is exactly how a terminal event gets delivered
/// to an empty list and then dropped.
#[derive(Default)]
struct AsrFanout {
    observers: Vec<AsrObserver>,
    /// Latest partial produced before any observer attached. Partial text is
    /// cumulative, so keeping only the most recent loses nothing, and it is
    /// delivered the instant someone subscribes.
    pending: Option<PartialResult>,
    finished: bool,
}

impl AsrFanout {
    fn emit(&mut self, partial: PartialResult) {
        if self.observers.is_empty() {
            self.pending = Some(partial);
            return;
        }
        for observer in &self.observers {
            observer(AsrEvent::Partial(partial.clone()));
        }
    }

    fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        for observer in &self.observers {
            observer(AsrEvent::Finished);
        }
        // Nothing more will be emitted, so release the host closures rather
        // than holding them for the session's lifetime.
        self.observers.clear();
    }

    fn watch(&mut self, observer: AsrObserver) {
        if let Some(partial) = self.pending.take() {
            observer(AsrEvent::Partial(partial));
        }
        if self.finished {
            observer(AsrEvent::Finished);
            return;
        }
        self.observers.push(observer);
    }
}

/// Commands applied, in order, by the session's worker thread.
enum AsrCommand {
    Feed(Vec<f32>),
    Flush(SyncSender<Result<TranscriptionResult>>),
    Reset(SyncSender<Result<()>>),
}

/// A live ASR session: feed microphone PCM in, read partial transcripts out.
///
/// The session owns a worker thread that holds the SDK stream for its whole
/// lifetime. Commands reach it over a channel, so they apply in submission
/// order — audio fed in order is transcribed in order — and the heavy
/// inference never runs on the caller's thread.
///
/// Audio is PCM **f32, mono, 16 kHz**. Converting from the platform's
/// microphone format is the caller's job, deliberately kept out of the FFI
/// layer.
pub struct AsrSession {
    commands: Mutex<Option<SyncSender<AsrCommand>>>,
    fanout: Arc<Mutex<AsrFanout>>,
    /// Set by [`AsrSession::cancel`]. The worker checks it before each
    /// command, so a cancel abandons the queued backlog instead of waiting
    /// for it to transcribe.
    cancelled: Arc<AtomicBool>,
    /// First per-chunk failure, if any. The core removes a chunk from its
    /// buffer *before* transcribing it, so a failed chunk's audio is gone —
    /// never retried, never in the transcript. Remembering it here is what
    /// stops [`AsrSession::flush`] returning a silently holed transcript as
    /// success.
    failure: Arc<Mutex<Option<String>>>,
}

impl AsrSession {
    /// Spawn the worker that owns `stream` and start accepting commands.
    fn spawn(stream: sdk::XybridStream) -> Result<Arc<Self>> {
        let (sender, receiver) = mpsc::sync_channel::<AsrCommand>(ASR_COMMAND_CAPACITY);
        let fanout = Arc::new(Mutex::new(AsrFanout::default()));
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        let worker = AsrWorkerState {
            fanout: Arc::clone(&fanout),
            cancelled: Arc::clone(&cancelled),
            failure: Arc::clone(&failure),
        };
        std::thread::Builder::new()
            .name("xybrid-asr".into())
            .spawn(move || asr_worker(stream, receiver, worker))
            .map_err(|e| Error::LoadError {
                message: format!("failed to spawn ASR worker thread: {e}"),
            })?;
        Ok(Arc::new(Self {
            commands: Mutex::new(Some(sender)),
            fanout,
            cancelled,
            failure,
        }))
    }

    /// Subscribe to partial transcripts and the terminal event.
    ///
    /// A partial produced before this call is delivered immediately, so audio
    /// fed before subscribing is never silently lost. Subscribing to an
    /// already-finished session yields [`AsrEvent::Finished`] at once rather
    /// than hanging.
    ///
    /// Rust-side only: the closure never crosses an FFI boundary.
    pub fn watch<F>(&self, observer: F)
    where
        F: Fn(AsrEvent) + Send + Sync + 'static,
    {
        self.fanout
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .watch(Box::new(observer));
    }

    /// Feed PCM f32 mono 16 kHz samples.
    ///
    /// Hands the buffer to the worker and returns; inference happens there.
    /// Blocks only if the command queue is full, which back-pressures a
    /// producer feeding faster than the model can transcribe.
    ///
    /// # Errors
    ///
    /// If the session has been flushed or closed, so the worker is no longer
    /// accepting audio.
    pub fn feed(&self, samples: Vec<f32>) -> Result<()> {
        self.send(AsrCommand::Feed(samples))
    }

    /// Finalize: drain buffered audio and return the complete transcript.
    ///
    /// The session is over afterwards — further [`Self::feed`] calls fail and
    /// observers have seen [`AsrEvent::Finished`]. Blocks until the worker
    /// finishes the last chunk, so call it off a UI thread.
    pub fn flush(&self) -> Result<TranscriptionResult> {
        let (reply, answer) = mpsc::sync_channel(1);
        self.send(AsrCommand::Flush(reply))?;
        // The worker always replies before exiting; a receive error means it
        // died mid-flush, which is a worker-gone condition either way.
        let transcript = answer.recv().unwrap_or_else(|_| Err(asr_worker_gone()))?;
        match self.take_failure() {
            Some(message) => Err(Error::InferenceError { message }),
            None => Ok(transcript),
        }
    }

    /// Reset to transcribe fresh audio without reloading the model.
    pub fn reset(&self) -> Result<()> {
        let (reply, answer) = mpsc::sync_channel(1);
        self.send(AsrCommand::Reset(reply))?;
        answer.recv().unwrap_or_else(|_| Err(asr_worker_gone()))
    }

    /// Stop the session and release the model, discarding any buffered audio.
    ///
    /// Idempotent. Use [`Self::flush`] instead when you want the transcript;
    /// this is the "user walked away" path. Named `cancel` rather than
    /// `close` so the bolt mirror does not collide with the `close()` BoltFFI
    /// generates on every handle for the host's disposal idiom.
    pub fn cancel(&self) {
        // Flag first, *then* drop the sender. Dropping alone is not enough:
        // `Receiver::recv` yields every already-queued command before it
        // reports disconnection, so the worker would transcribe the whole
        // backlog — holding the model and the CPU — after the caller believed
        // it had stopped. The worker checks this flag before each command.
        self.cancelled.store(true, Ordering::Relaxed);
        self.commands
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }

    /// Whether the session is still accepting audio.
    ///
    /// Goes false the moment [`Self::cancel`] is called, not when the worker
    /// notices — a stop button must read as stopped immediately.
    pub fn is_running(&self) -> bool {
        !self.cancelled.load(Ordering::Relaxed)
            && !self
                .fanout
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .finished
    }

    /// Take the recorded per-chunk failure, if one happened.
    fn take_failure(&self) -> Option<String> {
        self.failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    fn send(&self, command: AsrCommand) -> Result<()> {
        // Clone the sender out and release the lock before sending. `feed`
        // blocks when the queue is full, and holding the lock across that
        // would make a concurrent `cancel` — the stop button — wait for the
        // backlog it is trying to abandon.
        let sender = {
            let guard = self.commands.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().ok_or_else(asr_worker_gone)?.clone()
        };
        sender.send(command).map_err(|_| asr_worker_gone())
    }
}

/// How many commands may queue before `feed` back-pressures the producer.
///
/// Microphone capture hands over ~10–100 ms of audio per call, so this is
/// seconds of slack. An unbounded queue would instead let a fast producer
/// grow memory without limit while the model falls behind.
const ASR_COMMAND_CAPACITY: usize = 64;

fn asr_worker_gone() -> Error {
    Error::ConfigError {
        message: "ASR session is no longer running; open a new session".into(),
    }
}

/// Render an error with its full `source()` chain.
///
/// SDK errors carry the root cause as `#[source]`, which `Display` alone drops
/// — "Feed failed" instead of "Feed failed: Inference error: dtype mismatch".
fn error_chain(e: &dyn std::error::Error) -> String {
    let mut out = e.to_string();
    let mut source = e.source();
    while let Some(cause) = source {
        let message = cause.to_string();
        // `thiserror` wrappers such as XybridError::Inference already render
        // their source at the end of Display. Keep traversing for deeper SDK
        // causes, but don't append that same diagnostic a second time.
        if !out.ends_with(&message) {
            out.push_str(": ");
            out.push_str(&message);
        }
        source = cause.source();
    }
    out
}

/// The shared state an ASR worker reports through.
struct AsrWorkerState {
    fanout: Arc<Mutex<AsrFanout>>,
    cancelled: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<String>>>,
}

/// Owns the SDK stream and applies commands in order until the channel closes,
/// a flush finalizes the session, or the caller cancels.
fn asr_worker(stream: sdk::XybridStream, commands: Receiver<AsrCommand>, state: AsrWorkerState) {
    let AsrWorkerState {
        fanout,
        cancelled,
        failure,
    } = state;
    // Pay the model's cold-start cost while the host is still opening the
    // microphone, instead of on top of the first visible partial. Feeds that
    // arrive meanwhile queue on the command channel and drain against a warm
    // model. Non-fatal: a real failure resurfaces on the first chunk.
    if let Err(e) = stream.warmup() {
        log::warn!("ASR warm-up failed (continuing cold): {}", error_chain(&e));
    }

    // The SDK returns its cached latest partial from *every* feed, and feeds
    // queued behind one inference all drain at once when it finishes — without
    // this, one chunk's transcript would be delivered once per queued feed.
    let mut last_sent_sequence: Option<u64> = None;

    while let Ok(command) = commands.recv() {
        // Checked before every command, not just between feeds: a cancel has
        // to abandon whatever is already queued, or it would sit transcribing
        // the backlog long after the caller stopped listening.
        if cancelled.load(Ordering::Relaxed) {
            break;
        }
        match command {
            AsrCommand::Feed(samples) => match stream.feed(&samples) {
                Ok(Some(partial)) => {
                    let partial = PartialResult::from(partial);
                    if last_sent_sequence == Some(partial.chunk_sequence) {
                        continue;
                    }
                    last_sent_sequence = Some(partial.chunk_sequence);
                    fanout
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .emit(partial);
                }
                Ok(None) => {}
                Err(e) => {
                    // Keep transcribing — a transient failure should not end a
                    // live session — but remember it. The core extracts a
                    // chunk from its buffer before transcribing, so this
                    // chunk's audio is already gone and will never reach the
                    // transcript. `flush` reports this instead of handing back
                    // a holed transcript that looks complete.
                    let message = format!("ASR chunk failed: {}", error_chain(&e));
                    log::warn!("{message}");
                    let mut recorded = failure.lock().unwrap_or_else(|e| e.into_inner());
                    recorded.get_or_insert(message);
                }
            },
            AsrCommand::Flush(reply) => {
                let outcome = stream.flush().map(TranscriptionResult::from).map_err(|e| {
                    Error::InferenceError {
                        message: format!("ASR flush failed: {}", error_chain(&e)),
                    }
                });
                let _ = reply.send(outcome);
                break; // session finalized
            }
            AsrCommand::Reset(reply) => {
                let outcome = stream.reset().map_err(|e| Error::InferenceError {
                    message: format!("ASR reset failed: {}", error_chain(&e)),
                });
                // A fresh utterance starts clean — including any failure
                // recorded against the audio that is being discarded.
                last_sent_sequence = None;
                *failure.lock().unwrap_or_else(|e| e.into_inner()) = None;
                let mut guard = fanout.lock().unwrap_or_else(|e| e.into_inner());
                guard.pending = None;
                drop(guard);
                let _ = reply.send(outcome);
            }
        }
    }

    // Reached on flush, on `close`, and on the handle being dropped — every
    // way a session can end, so observers always get their terminal event.
    fanout.lock().unwrap_or_else(|e| e.into_inner()).finish();
}

// ============================================================================
// Model cache management
// ============================================================================

/// Logical storage area containing a cached model entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheEntryLocation {
    Registry,
    Extracted,
    HuggingFace,
    HuggingFaceHub,
}

impl From<sdk::CacheEntryLocation> for CacheEntryLocation {
    fn from(location: sdk::CacheEntryLocation) -> Self {
        match location {
            sdk::CacheEntryLocation::Registry => Self::Registry,
            sdk::CacheEntryLocation::Extracted => Self::Extracted,
            sdk::CacheEntryLocation::HuggingFace => Self::HuggingFace,
            sdk::CacheEntryLocation::HuggingFaceHub => Self::HuggingFaceHub,
        }
    }
}

/// One model entry occupying managed cache storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheEntry {
    pub model_id: String,
    pub location: CacheEntryLocation,
    pub path: String,
    pub size_bytes: u64,
}

impl From<sdk::CacheEntryInfo> for CacheEntry {
    fn from(entry: sdk::CacheEntryInfo) -> Self {
        Self {
            model_id: entry.model_id,
            location: entry.location.into(),
            path: entry.path.to_string_lossy().into_owned(),
            size_bytes: entry.size_bytes,
        }
    }
}

/// Aggregate model-cache storage status.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheStatus {
    pub total_size_bytes: u64,
    /// Number of physical entries across all managed cache locations.
    pub entry_count: u32,
    /// Number of distinct model identifiers represented by those entries.
    pub model_count: u32,
    /// Number of models ready in the runtime extraction cache.
    pub extracted_model_count: u32,
    pub cache_root: String,
}

fn open_cache() -> Result<sdk::CacheManager> {
    sdk::CacheManager::new().map_err(Error::from)
}

fn cache_entries_from(manager: &sdk::CacheManager) -> Result<Vec<CacheEntry>> {
    manager
        .cache_entries()
        .map(|entries| entries.into_iter().map(Into::into).collect())
        .map_err(Error::from)
}

fn cache_status_from(manager: &sdk::CacheManager) -> Result<CacheStatus> {
    let entries = cache_entries_from(manager)?;
    let model_count = entries
        .iter()
        .map(|entry| entry.model_id.as_str())
        .collect::<HashSet<_>>()
        .len();
    let extracted_model_count = manager.list_extracted_model_ids().len();

    Ok(CacheStatus {
        total_size_bytes: entries.iter().map(|entry| entry.size_bytes).sum(),
        entry_count: u32::try_from(entries.len()).unwrap_or(u32::MAX),
        model_count: u32::try_from(model_count).unwrap_or(u32::MAX),
        extracted_model_count: u32::try_from(extracted_model_count).unwrap_or(u32::MAX),
        cache_root: manager.cache_root().to_string_lossy().into_owned(),
    })
}

/// Returns aggregate storage usage across every managed model-cache location.
pub fn cache_status() -> Result<CacheStatus> {
    cache_status_from(&open_cache()?)
}

/// Lists every physical model entry occupying managed cache storage.
pub fn cache_entries() -> Result<Vec<CacheEntry>> {
    cache_entries_from(&open_cache()?)
}

/// Returns whether a model occupies any managed cache entry.
pub fn cache_is_model_cached(model_id: String) -> Result<bool> {
    open_cache()?
        .is_model_cached(&model_id)
        .map_err(Error::from)
}

/// Resolves the preferred local cache path for a model, if present.
pub fn cache_model_path(model_id: String) -> Result<Option<String>> {
    open_cache()?
        .cached_model_path(&model_id)
        .map(|path| path.map(|value| value.to_string_lossy().into_owned()))
        .map_err(Error::from)
}

/// Lists model IDs that are extracted, validated, and ready to run offline.
pub fn cache_list_extracted_model_ids() -> Result<Vec<String>> {
    Ok(open_cache()?.list_extracted_model_ids())
}

/// Removes every managed cache entry for one model.
///
/// Do not call concurrently with a load of the same model.
pub fn cache_remove_model(model_id: String) -> Result<u32> {
    open_cache()?.clear_model(&model_id).map_err(Error::from)
}

/// Clears all managed model-cache storage.
///
/// Do not call concurrently with any model load.
pub fn cache_clear() -> Result<u32> {
    open_cache()?.clear().map_err(Error::from)
}

// ============================================================================
// Process-global init
// ============================================================================

/// One-stop SDK initialization for platform bindings.
///
/// Wraps [`sdk::init()`]'s builder so every foreign-language SDK gets the
/// same unified setup: pass an API key for cloud routing, override the LLM
/// gateway URL, and `.run()` the configuration. Omitting `api_key` runs
/// anonymously (local inference) — the same semantics as the Rust builder.
/// Observability export is configured separately with
/// [`ObservabilityConfigHandle`]; an API key alone never starts it.
///
/// Blank strings are treated as absent so hosts can forward empty
/// `String.fromEnvironment` / `BuildConfig` values without accidentally
/// configuring anything. This is the canonical init path the Swift
/// `Xybrid.initialize(apiKey:gatewayUrl:)` and Kotlin
/// `Xybrid.init(context, apiKey, gatewayUrl)` wrappers call.
pub fn configure_runtime(api_key: Option<String>, gateway_url: Option<String>) {
    let non_blank = |value: Option<String>| {
        value
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };

    let mut builder = sdk::init();
    if let Some(key) = non_blank(api_key) {
        builder = builder.api_key(key);
    }
    if let Some(gateway) = non_blank(gateway_url) {
        builder = builder.gateway_url(gateway);
    }
    builder.run();
}

/// Register the platform cache directory used for model bundles.
///
/// Mandatory on Android (the SDK uses it to seed `HOME`, `HF_HOME`, and
/// `XDG_CACHE_HOME`). Optional on iOS / macOS / Linux / Windows. First
/// call wins.
pub fn init_sdk_cache_dir(path: String) {
    sdk::init_sdk_cache_dir(path);
}

pub fn get_sdk_cache_dir() -> Option<String> {
    sdk::get_sdk_cache_dir().and_then(|p| p.to_str().map(str::to_string))
}

pub fn is_sdk_cache_configured() -> bool {
    sdk::is_sdk_cache_configured()
}

/// Register the binding identifier (`"flutter"`, `"godot"`, `"kotlin"`,
/// `"python"`, `"react-native"`, `"swift"`, `"unity"`) reported in the `X-Xybrid-Client`
/// registry header and on telemetry events.
///
/// Each binding calls this once at SDK init with its hard-coded constant.
/// React Native wraps the Swift and Kotlin SDKs and calls it before them.
/// Unknown strings fall back to [`sdk::DEFAULT_BINDING`] to bound cardinality
/// on the registry side. First call wins.
pub fn set_binding(binding: String) {
    sdk::set_binding(resolve_binding(&binding));
}

/// Set the binding reported until one is registered with [`set_binding`],
/// which it never blocks. Native libraries name the SDK that usually ships
/// them this way. Names outside the accepted set fall back to
/// [`sdk::DEFAULT_BINDING`]. First call wins.
pub fn set_fallback_binding(binding: String) {
    sdk::set_fallback_binding(resolve_binding(&binding));
}

/// Map a binding name onto the accepted set, or [`sdk::DEFAULT_BINDING`].
fn resolve_binding(binding: &str) -> &'static str {
    match binding {
        "flutter" => "flutter",
        "godot" => "godot",
        "kotlin" => "kotlin",
        "python" => "python",
        "react-native" => "react-native",
        "swift" => "swift",
        "unity" => "unity",
        _ => sdk::DEFAULT_BINDING,
    }
}

pub fn get_binding() -> String {
    sdk::get_binding().to_string()
}

pub fn set_api_key(api_key: String) {
    sdk::set_api_key(&api_key);
}

pub fn set_provider_api_key(provider: String, api_key: String) {
    sdk::set_provider_api_key(&provider, &api_key);
}

pub fn has_api_key() -> bool {
    sdk::has_api_key()
}

/// Point the cloud gateway at a platform base URL (staging, self-hosted).
///
/// Held in process memory, not the environment — safe to call after telemetry
/// threads have started. Pass a bare base URL; the `/v1` suffix is internal.
pub fn set_platform_url(url: String) {
    sdk::set_platform_url(&url);
}

/// Try the registry chat model's id at the gateway while its weights download.
/// Only ids also listed in the gateway catalog can be served remotely.
///
/// Only takes effect when an API key resolves. An uncached load asks the
/// registry first, so other models (ASR, TTS, `.xyb` bundles) download and
/// load as usual. [`ModelLoader::from_registry_speculative`] opts a single
/// load in instead.
pub fn set_speculative_cloud(enabled: bool) {
    sdk::set_speculative_cloud(enabled);
}

/// Whether the global speculative-cloud default is on.
pub fn is_speculative_cloud_enabled() -> bool {
    sdk::is_speculative_cloud_enabled()
}

/// Whether a speculative load of `model_id` may speculate right now: an API
/// key resolves and the model is not already cached.
///
/// A free function rather than a method because the foreign bindings collapse
/// the loader into `XybridModel::from_*` constructors, leaving nowhere to hang
/// a pre-load query. Never touches the network, so it cannot know the model
/// type: the load asks the registry and speculates only for a chat model.
pub fn will_speculate_for_model(model_id: String) -> bool {
    sdk::ModelLoader::from_registry(&model_id)
        .with_speculative_cloud(true)
        .will_speculate()
}

/// Release every idle loaded model's memory, returning how many were released.
///
/// The host hint behind automatic model release: call it from
/// `didReceiveMemoryWarning` (iOS), `onTrimMemory` (Android), or your own
/// desktop logic. Models with a run in flight are skipped, and a released
/// model reloads itself on its next use — the caller never has to reload
/// anything or handle a new error.
///
/// Deliberately a plain call, not a callback registration: nothing is
/// signalled back across the FFI boundary.
pub fn release_memory() -> u32 {
    sdk::release_memory() as u32
}

/// Enable or disable automatic model release for subsequent loads.
///
/// When enabled, loading a model while the device reports memory pressure
/// first releases least-recently-used idle models. Off by default.
/// [`release_memory`] works regardless of this setting.
pub fn set_auto_release(enabled: bool) {
    sdk::set_auto_release(enabled);
}

/// Whether automatic model release is enabled process-wide.
pub fn is_auto_release_enabled() -> bool {
    sdk::auto_release_policy().on_pressure
}

// ============================================================================
// Observability (OpenTelemetry export config + lifecycle)
// ============================================================================
//
// Export is off until a host builds an [`ObservabilityConfigHandle`] and calls
// [`ObservabilityConfigHandle::init`]. Spans, metrics, and logs never cross the
// FFI boundary — they are exported Rust→network. Only this control plane, run
// options' trace context, result references, and feedback do.

/// The SDK version string, sourced from `CARGO_PKG_VERSION` at compile time.
pub fn version() -> String {
    sdk::SDK_VERSION.to_string()
}

/// The default Xybrid OTLP trace endpoint.
pub fn observability_default_traces_endpoint() -> String {
    sdk::observability::XYBRID_TRACES_ENDPOINT.to_string()
}

#[derive(Debug, Clone)]
enum ExportTarget {
    Xybrid { api_key: String },
    Otlp { endpoint: String },
}

#[derive(Debug, Clone)]
struct ObservabilityDraft {
    target: ExportTarget,
    traces_endpoint: Option<String>,
    headers: Vec<(String, String)>,
    json: bool,
    service_name: Option<String>,
    service_version: Option<String>,
    resource_attributes: Vec<(String, String)>,
    metadata_only: bool,
    max_content_bytes: Option<u32>,
    live_trace_interval_ms: Option<u32>,
    device_id: Option<String>,
    redaction_rules: Vec<sdk::observability::RedactionRule>,
    provider_origins: Vec<String>,
}

impl ObservabilityDraft {
    fn new(target: ExportTarget) -> Self {
        Self {
            target,
            traces_endpoint: None,
            headers: Vec::new(),
            json: false,
            service_name: None,
            service_version: None,
            resource_attributes: Vec::new(),
            metadata_only: false,
            max_content_bytes: None,
            live_trace_interval_ms: None,
            device_id: None,
            redaction_rules: Vec::new(),
            provider_origins: Vec::new(),
        }
    }

    fn build(self) -> sdk::ObservabilityConfig {
        use sdk::observability::{ContentPolicy, KeyValue, OtlpConfig, Protocol};
        let mut otlp = match &self.target {
            ExportTarget::Xybrid { api_key } => match &self.traces_endpoint {
                Some(endpoint) => OtlpConfig::xybrid_traces_to(endpoint, api_key),
                None => OtlpConfig::xybrid_traces(api_key),
            },
            ExportTarget::Otlp { endpoint } => {
                let mut config = OtlpConfig::collector(endpoint);
                if let (Some(endpoint), Some(traces)) =
                    (&self.traces_endpoint, config.traces.as_mut())
                {
                    traces.endpoint = endpoint.clone();
                }
                config
            }
        };
        for signal in [&mut otlp.traces, &mut otlp.metrics, &mut otlp.logs]
            .into_iter()
            .flatten()
        {
            signal.headers.extend(self.headers.iter().cloned());
            if self.json {
                signal.protocol = Protocol::HttpJson;
            }
        }
        if let Some(name) = self.service_name {
            otlp = otlp.with_service(name, self.service_version);
        }
        for (key, value) in self.resource_attributes {
            otlp = otlp.with_resource_attribute(KeyValue::new(key, value));
        }
        let mut content = if self.metadata_only {
            ContentPolicy::metadata_only()
        } else {
            ContentPolicy::from_env()
        };
        if let Some(bytes) = self.max_content_bytes {
            content = content.with_max_attribute_bytes(bytes as usize);
        }
        let mut config =
            sdk::ObservabilityConfig::otlp(otlp).content(content.with_rules(self.redaction_rules));
        for origin in self.provider_origins {
            config = config
                .propagate_context_to(&origin)
                .expect("draft origins were validated by allow_provider_context");
        }
        if let Some(id) = self.device_id {
            config = config.device_id(id);
        }
        if let Some(ms) = self.live_trace_interval_ms {
            config = config.live_trace_interval(std::time::Duration::from_millis(u64::from(ms)));
        }
        config
    }
}

/// Interior-mutable observability configuration under construction.
///
/// Generator crates wrap this in `Arc<Self>` for opaque-handle semantics; FFI
/// handle methods only receive `&self`, hence the mutex. [`Self::init`] takes
/// the draft, leaving the handle empty (setters then no-op).
pub struct ObservabilityConfigHandle {
    inner: Mutex<Option<ObservabilityDraft>>,
}

impl ObservabilityConfigHandle {
    /// Traces to the Xybrid dashboard, authenticated with `api_key`. Metrics
    /// and logs are not sent (route them through a Collector with
    /// [`Self::otlp`]).
    pub fn xybrid(api_key: String) -> Arc<Self> {
        Self::with(ExportTarget::Xybrid { api_key })
    }

    /// Traces, metrics, and logs to an OTLP/HTTP endpoint such as an
    /// OpenTelemetry Collector (`http://host:4318`).
    pub fn otlp(endpoint: String) -> Arc<Self> {
        Self::with(ExportTarget::Otlp { endpoint })
    }

    fn with(target: ExportTarget) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Some(ObservabilityDraft::new(target))),
        })
    }

    /// Override the full trace endpoint URL (staging, self-hosted).
    pub fn set_traces_endpoint(&self, endpoint: String) {
        self.with_draft(|d| d.traces_endpoint = Some(endpoint));
    }

    /// Add an HTTP header sent with every export request.
    pub fn set_header(&self, name: String, value: String) {
        self.with_draft(|d| d.headers.push((name, value)));
    }

    /// Send OTLP JSON instead of protobuf.
    pub fn set_json_protocol(&self, json: bool) {
        self.with_draft(|d| d.json = json);
    }

    /// Set the reported service (app) name and version.
    pub fn set_service(&self, name: String, version: Option<String>) {
        self.with_draft(|d| {
            d.service_name = Some(name);
            d.service_version = version;
        });
    }

    /// Attach a resource attribute (for example `deployment.environment`).
    pub fn set_resource_attribute(&self, key: String, value: String) {
        self.with_draft(|d| d.resource_attributes.push((key, value)));
    }

    /// Record metadata only: no prompts, outputs, or tool payloads.
    pub fn set_metadata_only(&self, metadata_only: bool) {
        self.with_draft(|d| d.metadata_only = metadata_only);
    }

    /// Maximum bytes per captured content attribute (longer content is
    /// truncated with a marker). The value is clamped, never rejected, to the
    /// retained-operation budget: at most 416 KiB (208 KiB with
    /// [`Self::set_json_protocol`], because OTLP/JSON can double content),
    /// which keeps a span's content within the 480 KiB export request with
    /// 64 KiB left for its other data.
    pub fn set_max_content_bytes(&self, bytes: u32) {
        self.with_draft(|d| d.max_content_bytes = Some(bytes));
    }

    /// Allows trace context to one exact third-party HTTP(S) origin.
    pub fn allow_provider_context(&self, origin: String) -> Result<()> {
        let _ = sdk::observability::ObservabilityConfig::with_observer(
            sdk::observability::Observer::disabled(),
        )
        .propagate_context_to(&origin)?;
        self.with_draft(|d| d.provider_origins.push(origin));
        Ok(())
    }

    /// Sets a caller-owned device identifier.
    pub fn set_device_id(&self, id: String) {
        self.with_draft(|d| d.device_id = Some(id));
    }

    /// Appends a literal replacement. Rules apply in insertion order to string values.
    ///
    /// # Errors
    /// [`Error::ConfigError`] for an empty search string.
    pub fn add_literal_redaction(&self, find: String, replacement: String) -> Result<()> {
        let rule =
            sdk::observability::RedactionRule::replace_literal(find, replacement).map_err(|e| {
                Error::ConfigError {
                    message: e.to_string(),
                }
            })?;
        self.with_draft(|d| d.redaction_rules.push(rule));
        Ok(())
    }

    /// Omits exactly one governed content attribute key.
    ///
    /// # Errors
    /// [`Error::ConfigError`] for an empty key.
    pub fn omit_content_attribute(&self, key: String) -> Result<()> {
        let rule = sdk::observability::RedactionRule::omit_attribute(key).map_err(|e| {
            Error::ConfigError {
                message: e.to_string(),
            }
        })?;
        self.with_draft(|d| d.redaction_rules.push(rule));
        Ok(())
    }

    /// Minimum interval between traced frames of one live session.
    pub fn set_live_trace_interval_ms(&self, ms: u32) {
        self.with_draft(|d| d.live_trace_interval_ms = Some(ms));
    }

    /// Start exporting with this configuration, replacing any previous one.
    ///
    /// # Errors
    /// [`Error::ConfigError`] if the handle was already consumed or the
    /// configuration is rejected.
    pub fn init(&self) -> Result<()> {
        let draft = self.lock().take().ok_or_else(|| Error::ConfigError {
            message: "observability config already consumed".to_string(),
        })?;
        sdk::observability::init_observability(draft.build()).map_err(Error::from)
    }

    fn with_draft(&self, f: impl FnOnce(&mut ObservabilityDraft)) {
        if let Some(draft) = self.lock().as_mut() {
            f(draft);
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Option<ObservabilityDraft>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Delivery counts for a single signal. Pending includes queued and in-flight items.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SignalStats {
    pub accepted: u64,
    pub exported: u64,
    pub dropped: u64,
    pub failed: u64,
    pub pending: u64,
}

impl From<sdk::observability::SignalStats> for SignalStats {
    fn from(s: sdk::observability::SignalStats) -> Self {
        Self {
            accepted: s.accepted,
            exported: s.exported,
            dropped: s.dropped,
            failed: s.failed,
            pending: s.pending,
        }
    }
}

/// Delivery counters of the observability pipeline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ObservabilityStats {
    pub enabled: bool,
    pub traces: SignalStats,
    pub logs: SignalStats,
    pub metrics: SignalStats,
}

/// Delivery counters of the observability pipeline.
///
/// While export is on, the live counters. After [`observability_shutdown`],
/// `enabled` is `false` and the counters are the shut-down session's final
/// ones, settled by the shutdown (what it failed in flight or dropped from
/// the queue included, nothing pending), until the next
/// [`ObservabilityConfigHandle::init`] starts a new session's. All zero
/// before any init. An init that replaces a running session starts the new
/// session's counters at once: shut down first to read the old one's.
pub fn observability_stats() -> ObservabilityStats {
    let enabled = sdk::observability::is_enabled();
    sdk::observability::stats().map_or(
        ObservabilityStats {
            enabled,
            ..ObservabilityStats::default()
        },
        |s| ObservabilityStats {
            enabled,
            traces: s.traces.into(),
            logs: s.logs.into(),
            metrics: s.metrics.into(),
        },
    )
}

/// Export queued telemetry, waiting at most `timeout_ms`.
///
/// # Errors
/// [`Error::Timeout`]-style error when the bound is exceeded.
pub fn observability_flush(timeout_ms: u32) -> Result<()> {
    sdk::flush_observability(std::time::Duration::from_millis(u64::from(timeout_ms)))
        .map_err(Error::from)
}

/// Flush and stop exporting, waiting at most `timeout_ms`. Idempotent.
///
/// The session's final counters stay readable through
/// [`observability_stats`] until the next init.
///
/// # Errors
/// When the bound is exceeded.
pub fn observability_shutdown(timeout_ms: u32) -> Result<()> {
    sdk::shutdown_observability(std::time::Duration::from_millis(u64::from(timeout_ms)))
        .map_err(Error::from)
}

/// Record end-user feedback on a run (see [`InferenceResult::observation`]).
/// Returns `false` when no logs signal is configured.
///
/// # Errors
/// When `target` is not a valid trace/span id pair.
pub fn observability_record_feedback(
    target: &ObservationRef,
    score: Option<f64>,
    label: Option<String>,
    comment: Option<String>,
) -> Result<bool> {
    let feedback = sdk::observability::Feedback {
        score,
        label,
        comment,
    };
    Ok(sdk::observability::record_feedback(
        &target.to_sdk()?,
        &feedback,
    ))
}

/// Record an evaluation result on a run. Returns `false` when no logs signal
/// is configured.
///
/// # Errors
/// When `target` is not a valid trace/span id pair.
pub fn observability_record_evaluation(
    target: &ObservationRef,
    name: String,
    score_value: Option<f64>,
    score_label: Option<String>,
    explanation: Option<String>,
) -> Result<bool> {
    let evaluation = sdk::observability::Evaluation {
        name,
        score_value,
        score_label,
        explanation,
        response_id: None,
    };
    Ok(sdk::observability::record_evaluation(
        &target.to_sdk()?,
        &evaluation,
    ))
}

// ============================================================================
// Bundle inspection
// ============================================================================
//
// Read-only inspection of `.xyb` model bundles (tar + zstd) for editor tooling
// and asset workflows: open, read manifest/metadata, enumerate + extract files.
// Mirrors the pre-bolt C ABI's bundle surface. Every method takes/returns simple
// types, so the whole surface generates natively (no hand-port).

/// FFI-friendly handle around an opened [`sdk::bundler::XyBundle`].
///
/// Generator crates wrap this in `Arc<Self>` for opaque-handle semantics. The
/// bundle is immutable after [`open`](Self::open), so every accessor takes a
/// shared `&self` and no interior mutability is needed.
pub struct BundleHandle {
    inner: sdk::bundler::XyBundle,
}

impl BundleHandle {
    /// Open and parse a `.xyb` bundle (decompress zstd, parse tar, validate the
    /// manifest).
    ///
    /// # Errors
    /// [`Error::ConfigError`] on an empty path, or if the bundle can't be opened
    /// or is malformed.
    pub fn open(path: String) -> Result<Arc<Self>> {
        if path.is_empty() {
            return Err(Error::ConfigError {
                message: "path is empty".to_string(),
            });
        }
        let inner = sdk::bundler::XyBundle::load(&path).map_err(|e| Error::ConfigError {
            message: format!("failed to open bundle: {e}"),
        })?;
        Ok(Arc::new(Self { inner }))
    }

    /// The model identifier from the manifest.
    pub fn model_id(&self) -> String {
        self.inner.manifest().model_id.clone()
    }

    /// The version string from the manifest.
    pub fn version(&self) -> String {
        self.inner.manifest().version.clone()
    }

    /// The target platform from the manifest.
    pub fn target(&self) -> String {
        self.inner.manifest().target.clone()
    }

    /// The SHA-256 hash from the manifest.
    pub fn hash(&self) -> String {
        self.inner.manifest().hash.clone()
    }

    /// Whether the bundle carries a `model_metadata.json`.
    pub fn has_metadata(&self) -> bool {
        self.inner.manifest().has_metadata
    }

    /// Number of files in the bundle (excludes `manifest.json`).
    pub fn file_count(&self) -> u32 {
        self.inner.manifest().files.len() as u32
    }

    /// The file name at `index`, or `None` if out of bounds.
    pub fn file_name(&self, index: u32) -> Option<String> {
        self.inner.manifest().files.get(index as usize).cloned()
    }

    /// The full bundle manifest serialized as JSON.
    ///
    /// # Errors
    /// [`Error::ConfigError`] if the manifest can't be serialized.
    pub fn manifest_json(&self) -> Result<String> {
        serde_json::to_string(self.inner.manifest()).map_err(|e| Error::ConfigError {
            message: format!("failed to serialize manifest: {e}"),
        })
    }

    /// The `model_metadata.json` contents, or `None` if the bundle has none.
    ///
    /// # Errors
    /// [`Error::ConfigError`] if reading the entry fails.
    pub fn metadata_json(&self) -> Result<Option<String>> {
        self.inner
            .get_metadata_json()
            .map_err(|e| Error::ConfigError {
                message: format!("failed to read metadata: {e}"),
            })
    }

    /// Extract every bundle file to `output_dir` (created if absent), preserving
    /// relative paths.
    ///
    /// # Errors
    /// [`Error::ConfigError`] if extraction fails.
    pub fn extract(&self, output_dir: String) -> Result<()> {
        self.inner
            .extract_to(&output_dir)
            .map_err(|e| Error::ConfigError {
                message: format!("failed to extract bundle: {e}"),
            })
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn bare_run_options() -> RunOptions {
        RunOptions {
            generation_config: None,
            abort_on: Vec::new(),
            fallback_to_cloud: false,
            max_grace_tokens: 0,
            correlation_id: None,
            traceparent: None,
            tracestate: None,
            conversation_id: None,
            suppress_trace: false,
            frame_session_id: None,
        }
    }

    #[test]
    fn a_frame_session_marks_the_run_as_live_capture() {
        // Every binding that goes through this conversion gets live frame
        // sessions: the id reaches the SDK run and flips live mode, which is
        // what `live_trace_interval` samples by.
        let live = RunOptions {
            frame_session_id: Some(" camera-7 ".into()),
            ..bare_run_options()
        }
        .to_sdk(None)
        .unwrap();
        assert!(live.live_mode);
        assert_eq!(live.frame_session_id.as_deref(), Some("camera-7"));

        // One-shot runs, and blank ids, are untouched.
        for blank in [None, Some(String::new()), Some("  ".into())] {
            let one_shot = RunOptions {
                frame_session_id: blank.clone(),
                ..bare_run_options()
            }
            .to_sdk(None)
            .unwrap();
            assert!(!one_shot.live_mode, "{blank:?}");
            assert_eq!(one_shot.frame_session_id, None, "{blank:?}");
        }
    }

    fn test_audio_event() -> StreamEvent {
        StreamEvent::Audio(TtsAudioChunk {
            pcm: vec![1, 0],
            sample_rate: 24000,
            channels: 1,
            first_sample: 0,
        })
    }

    #[test]
    fn audio_backpressure_can_be_cancelled_without_draining() {
        let (sender, receiver) = mpsc::sync_channel(1);
        sender.send(test_audio_event()).unwrap();
        let cancel = sdk::CancellationToken::new();
        let worker_cancel = cancel.clone();
        let (done, wait) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            done.send(send_audio_event(
                &sender,
                test_audio_event(),
                &worker_cancel,
                false,
            ))
            .unwrap();
        });
        cancel.cancel();
        assert!(!wait
            .recv_timeout(Duration::from_secs(2))
            .expect("cancel must unblock full queue"));
        worker.join().unwrap();
        drop(receiver);
    }

    #[test]
    fn audio_cancel_discards_queued_packets_but_preserves_terminal_failure() {
        let (sender, receiver) = mpsc::sync_channel(2);
        sender.send(test_audio_event()).unwrap();
        sender
            .send(StreamEvent::Error(Error::InferenceError {
                message: "test failure".into(),
            }))
            .unwrap();
        let cancel = sdk::CancellationToken::new();
        let session = StreamingSession {
            receiver: Mutex::new(receiver),
            audio_cancel: Some(cancel.clone()),
            ended: AtomicBool::new(false),
        };
        cancel.cancel();
        assert!(matches!(session.next(), Some(StreamEvent::Error(_))));
        drop(session);
        assert!(!send_audio_event(
            &sender,
            test_audio_event(),
            &cancel,
            true
        ));
    }

    /// An audio session holding `events`, and the token it was started with.
    fn audio_session(events: Vec<StreamEvent>) -> (StreamingSession, sdk::CancellationToken) {
        let (sender, receiver) = mpsc::sync_channel(events.len());
        for event in events {
            sender.send(event).unwrap();
        }
        let cancel = sdk::CancellationToken::new();
        let session = StreamingSession {
            receiver: Mutex::new(receiver),
            audio_cancel: Some(cancel.clone()),
            ended: AtomicBool::new(false),
        };
        (session, cancel)
    }

    #[test]
    fn dropping_an_ended_audio_stream_leaves_the_callers_token_alone() {
        // Bindings read the token to tell a cancelled run from a failed one,
        // and the caller may pass the same token to its next run.
        let failed = StreamEvent::Error(Error::NotLoaded);
        let completed = StreamEvent::Complete(text_result_with_metadata(HashMap::new()));
        for terminal in [failed, completed] {
            let (session, cancel) = audio_session(vec![test_audio_event(), terminal]);
            assert!(matches!(session.next(), Some(StreamEvent::Audio(_))));
            assert!(matches!(
                session.next(),
                Some(StreamEvent::Error(_) | StreamEvent::Complete(_))
            ));
            drop(session);
            assert!(!cancel.is_cancelled());
        }
    }

    #[test]
    fn dropping_an_audio_stream_before_its_terminal_event_cancels_the_run() {
        let (session, cancel) = audio_session(vec![test_audio_event(), test_audio_event()]);
        assert!(matches!(session.next(), Some(StreamEvent::Audio(_))));
        assert!(!cancel.is_cancelled());
        drop(session);
        assert!(cancel.is_cancelled());
    }

    #[test]
    fn a_cancel_handle_opts_the_policy_into_user_cancelled() {
        // Without this the token latches `is_cancelled()` and inference
        // ignores it: `AbortState::detect_user_cancelled` only fires when the
        // policy observes `UserCancelled`, and the FFI `AbortSignal` wire enum
        // has no such variant for hosts to set.
        let token = CancellationToken::new();
        let opts = bare_run_options()
            .to_sdk_over(Some(&token), sdk::GenerationConfig::default())
            .expect("options convert");

        assert!(opts.abort_policy.observes(sdk::AbortSignal::UserCancelled));
    }

    #[test]
    fn no_cancel_handle_leaves_user_cancelled_unobserved() {
        let opts = bare_run_options()
            .to_sdk_over(None, sdk::GenerationConfig::default())
            .expect("options convert");

        assert!(!opts.abort_policy.observes(sdk::AbortSignal::UserCancelled));
    }

    #[test]
    fn cache_status_counts_physical_entries_and_distinct_models() {
        let temp = tempfile::TempDir::new().unwrap();
        let cache_root = temp.path().join("cache");
        let models = cache_root.join("models");
        let registry_entry = models.join("model-a");
        let extracted_entry = cache_root.join("extracted").join("model-a");
        std::fs::create_dir_all(&registry_entry).unwrap();
        std::fs::create_dir_all(&extracted_entry).unwrap();
        std::fs::write(registry_entry.join("bundle.xyb"), b"abc").unwrap();
        std::fs::write(extracted_entry.join("model.bin"), b"12345").unwrap();
        let manager = sdk::CacheManager::with_dir(models).unwrap();

        let status = cache_status_from(&manager).unwrap();

        assert_eq!(status.total_size_bytes, 8);
        assert_eq!(status.entry_count, 2);
        assert_eq!(status.model_count, 1);
        assert_eq!(status.extracted_model_count, 0);
        assert_eq!(status.cache_root, cache_root.to_string_lossy());
    }

    #[test]
    fn cache_ready_count_tracks_validation_not_physical_directories() {
        let temp = tempfile::TempDir::new().unwrap();
        let root = temp.path().join("cache");
        let extracted = root.join("extracted/ready");
        std::fs::create_dir_all(&extracted).unwrap();
        std::fs::write(
            extracted.join("model_metadata.json"),
            r#"{
            "model_id":"ready", "version":"1.0",
            "execution_template":{"type":"Onnx","model_file":"model.onnx"},
            "preprocessing":[],"postprocessing":[],"files":["model.onnx"],"metadata":{}
        }"#,
        )
        .unwrap();
        let manager = sdk::CacheManager::with_dir(root.join("models")).unwrap();
        assert_eq!(
            cache_status_from(&manager).unwrap().extracted_model_count,
            0
        );

        std::fs::write(extracted.join("model.onnx"), b"model").unwrap();
        assert_eq!(manager.list_extracted_model_ids(), vec!["ready"]);
        assert_eq!(
            cache_status_from(&manager).unwrap().extracted_model_count,
            1
        );

        std::fs::remove_file(extracted.join("model.onnx")).unwrap();
        let status = cache_status_from(&manager).unwrap();
        assert_eq!(status.extracted_model_count, 0);
        assert_eq!(status.entry_count, 1);
        assert!(status.total_size_bytes > 0);
    }

    #[test]
    fn cache_entry_conversion_preserves_location_and_path() {
        let entry = sdk::CacheEntryInfo {
            model_id: "owner/repo".into(),
            location: sdk::CacheEntryLocation::HuggingFace,
            path: std::path::PathBuf::from("cache/hf/repo"),
            size_bytes: 42,
        };

        assert_eq!(
            CacheEntry::from(entry),
            CacheEntry {
                model_id: "owner/repo".into(),
                location: CacheEntryLocation::HuggingFace,
                path: "cache/hf/repo".into(),
                size_bytes: 42,
            }
        );
    }

    #[test]
    fn error_code_is_stable() {
        assert_eq!(Error::ModelNotFound { id: "x".into() }.code(), 1);
        assert_eq!(Error::NotLoaded.code(), 9);
        assert_eq!(Error::Timeout { timeout_ms: 0 }.code(), 18);
    }

    #[test]
    fn telemetry_delivery_preserves_message_and_appended_code() {
        let error = Error::from(sdk::SdkError::TelemetryDelivery(
            "acknowledgement lost".into(),
        ));
        assert_eq!(error.code(), 24);
        assert!(!error.is_retryable());
        assert!(
            matches!(error, Error::TelemetryDelivery { message } if message == "acknowledgement lost")
        );
    }

    #[test]
    fn error_is_retryable_matches_sdk_semantics() {
        assert!(Error::NetworkError {
            message: "x".into()
        }
        .is_retryable());
        assert!(Error::RateLimited {
            retry_after_secs: 1
        }
        .is_retryable());
        assert!(Error::Timeout { timeout_ms: 1 }.is_retryable());
        assert!(Error::Offline {
            message: "x".into()
        }
        .is_retryable());

        assert!(!Error::ModelNotFound { id: "x".into() }.is_retryable());
        assert!(!Error::CircuitOpen {
            message: "x".into()
        }
        .is_retryable());
        assert!(!Error::NotLoaded.is_retryable());
    }

    #[test]
    fn pipeline_construction_collapses_ref_and_exposes_stage_ids() {
        static CACHE: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
        let cache = CACHE.get_or_init(|| tempfile::tempdir().expect("create facade test cache"));
        sdk::init_sdk_cache_dir(cache.path());
        let pipeline = Pipeline::from_yaml(
            r#"
name: assistant
stages:
  - id: answer
    model: gpt-4o-mini
    target: cloud
    provider: openai
"#
            .into(),
        )
        .expect("cloud-only pipeline should resolve without model downloads");

        assert_eq!(pipeline.name().as_deref(), Some("assistant"));
        assert_eq!(pipeline.stage_names(), vec!["answer"]);
        assert_eq!(pipeline.stage_count(), 1);
    }

    fn sdk_stage(
        name: &str,
        target: &str,
        kind: sdk::ir::EnvelopeKind,
        metadata: HashMap<String, String>,
    ) -> sdk::PipelineStageTiming {
        sdk::PipelineStageTiming {
            observation_ref: None,
            name: name.into(),
            latency_ms: 40,
            target: target.into(),
            reason: "test".into(),
            output: sdk::ir::Envelope::with_metadata(kind, metadata),
        }
    }

    /// A voice-assistant run: the transcript and the reply must survive next
    /// to the final audio, each stage with its own provenance and metrics.
    #[test]
    fn pipeline_result_keeps_every_stage_output() {
        let mut llm_metadata = HashMap::new();
        llm_metadata.insert("ttft_ms".into(), "12".into());
        let tts_audio = sdk::ir::EnvelopeKind::Audio(vec![1, 2, 3]);
        let sdk_result = sdk::PipelineExecutionResult {
            observation_ref: None,
            name: Some("assistant".into()),
            stages: vec![
                sdk_stage(
                    "asr",
                    "local",
                    sdk::ir::EnvelopeKind::Text("what time is it".into()),
                    HashMap::new(),
                ),
                sdk_stage(
                    "llm",
                    "cloud",
                    sdk::ir::EnvelopeKind::Text("It is noon.".into()),
                    llm_metadata,
                ),
                sdk_stage("tts", "local", tts_audio.clone(), HashMap::new()),
            ],
            total_latency_ms: 125,
            output_type: sdk::OutputType::Audio,
            output: sdk::ir::Envelope::new(tts_audio),
        };

        let result = PipelineResult::try_from_sdk(sdk_result).expect("every stage output converts");

        assert_eq!(result.output_type, OutputType::Audio);
        assert_eq!(result.audio_bytes(), Some([1u8, 2, 3].as_slice()));
        assert_eq!(result.latency_ms, 125);
        let ids: Vec<&str> = result.stages.iter().map(|s| s.stage_id.as_str()).collect();
        assert_eq!(ids, ["asr", "llm", "tts"]);

        let asr = result.stage("asr").expect("asr stage");
        assert_eq!(asr.text(), Some("what time is it"));
        assert_eq!(asr.output_type, OutputType::Text);
        assert_eq!(asr.execution_target, ExecutionTarget::Local);

        let llm = result.stage("llm").expect("llm stage");
        assert_eq!(llm.text(), Some("It is noon."));
        assert_eq!(llm.execution_target, ExecutionTarget::Cloud);
        assert_eq!(llm.metrics.ttft_ms, Some(12));
        assert_eq!(llm.metrics.total_ms, 40);
        assert!(llm.metrics.stage_latencies_ms.is_empty());

        assert_eq!(result.stages[2].output_type, OutputType::Audio);
        assert_eq!(result.stages[2].envelope.kind, result.envelope.kind);
        assert!(result.stage("missing").is_none());
    }

    #[test]
    fn pipeline_and_asr_conversions_keep_their_own_references() {
        let workflow = sdk::ObservationRef {
            trace_id: "4bf92f3577b34da6a3ce929d0e0e4736".into(),
            span_id: "00f067aa0ba902b7".into(),
        };
        let inference = sdk::ObservationRef {
            span_id: "11f067aa0ba902b7".into(),
            ..workflow.clone()
        };
        let mut stage = sdk_stage(
            "draft",
            "cloud",
            sdk::ir::EnvelopeKind::Text("answer".into()),
            HashMap::new(),
        );
        stage.observation_ref = Some(inference.clone());
        let result = PipelineResult::try_from_sdk(sdk::PipelineExecutionResult {
            observation_ref: Some(workflow.clone()),
            name: None,
            total_latency_ms: 40,
            output_type: sdk::OutputType::Text,
            output: stage.output.clone(),
            stages: vec![stage],
        })
        .unwrap();
        let reference = result.observation.unwrap();
        assert_eq!(reference.trace_id, workflow.trace_id);
        assert_eq!(reference.span_id, workflow.span_id);
        let reference = result.stages[0].observation.as_ref().unwrap();
        assert_eq!(reference.span_id, inference.span_id);
        let transcription = TranscriptionResult::from(sdk::TranscriptionResult {
            text: "transcript".into(),
            duration_ms: 125,
            chunks_processed: 2,
            observation: Some(workflow.clone()),
        });
        assert_eq!(transcription.text, "transcript");
        assert_eq!(transcription.observation.unwrap().span_id, workflow.span_id);
    }

    #[test]
    fn pipeline_run_options_keep_correlation_id() {
        let options = RunOptions {
            correlation_id: Some("turn-7".into()),
            fallback_to_cloud: true,
            max_grace_tokens: 8,
            ..RunOptions::default()
        };

        let sdk_options = pipeline_run_options(options).expect("inert fields are accepted");

        assert_eq!(sdk_options.correlation_id.as_deref(), Some("turn-7"));

        // A frame session samples model runs only: a pipeline run accepts the
        // option and is not marked live.
        let live = RunOptions {
            frame_session_id: Some("camera-7".into()),
            ..RunOptions::default()
        };
        let sdk_options = pipeline_run_options(live).expect("a frame session is inert here");
        assert!(!sdk_options.live_mode);
        assert_eq!(sdk_options.frame_session_id, None);
    }

    #[test]
    fn pipeline_run_options_reject_what_a_pipeline_cannot_honour() {
        let generation = RunOptions {
            generation_config: Some(GenerationConfig::default()),
            ..RunOptions::default()
        };
        let abort = RunOptions {
            abort_on: vec![AbortSignal::ThermalHot],
            ..RunOptions::default()
        };

        for options in [generation, abort] {
            let err = pipeline_run_options(options).expect_err("must not be silently ignored");
            assert!(matches!(err, Error::ConfigError { .. }), "got {err:?}");
        }
    }

    #[test]
    fn pipeline_target_mapping_never_reports_remote_work_as_local() {
        assert_eq!(
            ExecutionTarget::from_pipeline_target("device"),
            ExecutionTarget::Local
        );
        assert_eq!(
            ExecutionTarget::from_pipeline_target("local"),
            ExecutionTarget::Local
        );
        assert_eq!(
            ExecutionTarget::from_pipeline_target("cloud"),
            ExecutionTarget::Cloud
        );
        assert_eq!(
            ExecutionTarget::from_pipeline_target("fallback:xybrid-edge"),
            ExecutionTarget::Cloud
        );
        assert_eq!(
            ExecutionTarget::from_pipeline_target("unexpected-remote-target"),
            ExecutionTarget::Cloud
        );
    }

    #[test]
    fn error_from_sdk_io_flattens_message() {
        let io = std::io::Error::other("disk on fire");
        let sdk_err = sdk::SdkError::IoError(io);
        match Error::from(sdk_err) {
            Error::IoError { message } => assert!(message.contains("disk on fire")),
            other => panic!("expected IoError, got {other:?}"),
        }
    }

    #[test]
    fn os_compatibility_refusal_keeps_its_diagnostic_at_the_foreign_boundary() {
        let error = Error::from(sdk::SdkError::OsVersionUnsupported {
            model_id: "phonon-31m-en".into(),
            platform: "ios-arm64".into(),
            os: "ios-15.7".into(),
            min_os: vec!["ios-16.0".into()],
            message: "This model needs iOS 16 or later".into(),
        });
        assert!(matches!(error, Error::ConfigError { .. }));
        assert_eq!(error.code(), 10);
        for detail in [
            "OS_VERSION_UNSUPPORTED",
            "phonon-31m-en",
            "ios-15.7",
            "ios-16.0",
            "This model needs iOS 16 or later",
        ] {
            assert!(error.to_string().contains(detail));
        }
    }

    #[test]
    fn error_from_sdk_preserves_nested_causes() {
        let constructors: [fn(String, sdk::SdkError) -> sdk::SdkError; 6] = [
            |message, cause| sdk::SdkError::LoadError {
                message,
                source: Some(Box::new(cause)),
            },
            |message, cause| sdk::SdkError::InferenceError {
                message,
                source: Some(Box::new(cause)),
            },
            |message, cause| sdk::SdkError::NetworkError {
                message,
                source: Some(Box::new(cause)),
            },
            |message, cause| sdk::SdkError::Offline {
                message,
                source: Some(Box::new(cause)),
            },
            |message, cause| sdk::SdkError::CacheError {
                message,
                source: Some(Box::new(cause)),
            },
            |message, cause| sdk::SdkError::PipelineError {
                message,
                source: Some(Box::new(cause)),
            },
        ];
        for wrap in constructors {
            let inner = sdk::SdkError::LoadError {
                message: "read metadata".into(),
                source: Some(Box::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "access denied",
                ))),
            };
            let error = Error::from(wrap("operation failed".into(), inner));
            assert!(error
                .to_string()
                .ends_with("operation failed: Failed to load model: read metadata: access denied"));
        }
    }

    #[test]
    fn error_from_sdk_does_not_repeat_displayed_core_causes() {
        let causes = [
            xybrid_core::error::XybridError::Inference(
                xybrid_core::error::InferenceError::Backend("dtype mismatch".into()),
            ),
            xybrid_core::error::XybridError::Io(std::io::Error::other("disk unreadable")),
        ];
        for cause in causes {
            let expected = format!("Inference failed: Execution failed: {cause}");
            let error = sdk::SdkError::InferenceError {
                message: "Execution failed".into(),
                source: Some(Box::new(cause)),
            };
            assert_eq!(Error::from(error).to_string(), expected);
        }
    }

    #[test]
    fn envelope_roundtrip_preserves_text_and_metadata() {
        let env = Envelope::text("hello".into()).with_role(MessageRole::User);
        let sdk_env = env.clone().into_sdk().unwrap();
        let back = Envelope::try_from_sdk(sdk_env).unwrap();

        assert_eq!(
            back.kind,
            EnvelopeKind::Text {
                text: "hello".into()
            }
        );
        // SDK assigns a local-id metadata key on `with_metadata`; the role
        // we set must survive the round trip.
        assert_eq!(
            back.metadata
                .get(xybrid_core::ir::Envelope::ROLE_METADATA_KEY),
            Some(&"user".to_string())
        );
    }

    #[test]
    fn image_envelope_invalid_bytes_surfaces_typed_invalid_image() {
        // Garbage bytes can't be decoded → fallible `into_sdk` yields the
        // typed `InvalidImage` (code 22), never a panic across the boundary.
        let err = Envelope::image(vec![0xde, 0xad, 0xbe, 0xef], "png".into())
            .into_sdk()
            .unwrap_err();
        assert!(matches!(err, Error::InvalidImage { .. }));
        assert_eq!(err.code(), 22);
    }

    #[test]
    fn multipart_envelope_propagates_nested_image_error() {
        // A bad image nested in a multipart message must surface, not panic.
        let msg = Envelope::multipart(vec![
            Envelope::text("describe".into()),
            Envelope::image(vec![0x00, 0x01], "jpeg".into()),
        ]);
        assert!(matches!(msg.into_sdk(), Err(Error::InvalidImage { .. })));
    }

    #[test]
    fn envelope_roundtrip_audio() {
        let env = Envelope::audio(vec![1, 2, 3, 4]);
        let back = Envelope::try_from_sdk(env.into_sdk().unwrap()).unwrap();
        assert_eq!(
            back.kind,
            EnvelopeKind::Audio {
                bytes: vec![1, 2, 3, 4]
            }
        );
    }

    #[test]
    fn envelope_roundtrip_embedding() {
        let env = Envelope::embedding(vec![0.1, 0.2, 0.3]);
        let back = Envelope::try_from_sdk(env.into_sdk().unwrap()).unwrap();
        assert_eq!(
            back.kind,
            EnvelopeKind::Embedding {
                values: vec![0.1, 0.2, 0.3]
            }
        );
    }

    fn text_result_with_metadata(metadata: HashMap<String, String>) -> InferenceResult {
        InferenceResult {
            envelope: Envelope {
                kind: EnvelopeKind::Text {
                    text: "the answer".into(),
                },
                metadata,
            },
            output_type: OutputType::Text,
            model_id: "m".into(),
            latency_ms: 0,
            execution_target: ExecutionTarget::Local,
            metrics: InferenceMetrics::default(),
            tool_calls: Vec::new(),
            observation: None,
        }
    }

    #[test]
    fn reasoning_content_reads_from_envelope_metadata() {
        let mut metadata = HashMap::new();
        metadata.insert("reasoning_content".to_string(), "let me think".to_string());
        let result = text_result_with_metadata(metadata);

        // Answer text and reasoning are surfaced independently.
        assert_eq!(result.text(), Some("the answer"));
        assert_eq!(result.reasoning_content(), Some("let me think"));
    }

    #[test]
    fn reasoning_content_absent_is_none() {
        let result = text_result_with_metadata(HashMap::new());
        assert_eq!(result.reasoning_content(), None);
    }

    #[test]
    fn message_role_roundtrip() {
        for role in [
            MessageRole::System,
            MessageRole::User,
            MessageRole::Assistant,
        ] {
            // sdk → facade round trip via the as_str / parse pair.
            assert_eq!(MessageRole::parse(role.to_sdk().as_str()), Some(role));
            assert_eq!(MessageRole::parse(role.as_str()), Some(role));
        }
        assert_eq!(MessageRole::parse("nope"), None);
    }

    #[test]
    fn envelope_role_accessor_roundtrips() {
        let env = Envelope::text("hi".into()).with_role(MessageRole::Assistant);
        assert_eq!(env.role(), Some(MessageRole::Assistant));
        let plain = Envelope::text("hi".into());
        assert_eq!(plain.role(), None);
    }

    #[test]
    fn generation_config_to_sdk_applies_overrides() {
        let gc = GenerationConfig {
            max_tokens: Some(64),
            temperature: Some(0.3),
            top_k: Some(40),
            stop_sequences: vec!["</s>".into()],
            ..GenerationConfig::default()
        };
        let sdk_gc = gc.to_sdk().expect("no tools, so lowering cannot fail");
        assert_eq!(sdk_gc.max_tokens, 64);
        assert!((sdk_gc.temperature - 0.3).abs() < f32::EPSILON);
        assert_eq!(sdk_gc.top_k, 40);
        assert_eq!(sdk_gc.stop_sequences, vec!["</s>".to_string()]);
    }

    #[test]
    fn generation_config_apply_over_preserves_unset_base_fields() {
        let base = sdk::GenerationConfig {
            max_tokens: 3584,
            temperature: 0.7,
            ..sdk::GenerationConfig::default()
        };
        let gc = GenerationConfig {
            top_k: Some(12),
            ..GenerationConfig::default()
        };

        let sdk_gc = gc
            .apply_over(base)
            .expect("no tools, so lowering cannot fail");

        assert_eq!(sdk_gc.max_tokens, 3584);
        assert!((sdk_gc.temperature - 0.7).abs() < f32::EPSILON);
        assert_eq!(sdk_gc.top_k, 12);
    }

    #[test]
    fn generation_config_empty_stop_sequences_preserve_model_defaults() {
        // Given
        let base = sdk::GenerationConfig {
            stop_sequences: vec!["</s>".to_string()],
            ..sdk::GenerationConfig::default()
        };

        // When
        let from_facade = GenerationConfig::default()
            .apply_over(base)
            .expect("empty tools cannot fail to lower");

        // Then
        assert_eq!(from_facade.stop_sequences, vec!["</s>"]);
    }

    #[test]
    fn generation_config_from_sdk_preserves_resolved_fields() {
        // Given
        let sdk_config = sdk::GenerationConfig {
            max_tokens: 321,
            temperature: 0.4,
            top_p: 0.8,
            min_p: 0.1,
            top_k: 17,
            repetition_penalty: 1.2,
            stop_sequences: vec!["stop".into()],
            grammar: Some("root ::= \"ok\"".into()),
            tools: vec![sdk::Tool::function(
                "weather",
                "Weather lookup",
                serde_json::json!({"type": "object"}),
            )],
        };

        // When
        let config = GenerationConfig::from_sdk(sdk_config);

        // Then
        assert_eq!(config.max_tokens, Some(321));
        assert_eq!(config.temperature, Some(0.4));
        assert_eq!(config.top_p, Some(0.8));
        assert_eq!(config.min_p, Some(0.1));
        assert_eq!(config.top_k, Some(17));
        assert_eq!(config.repetition_penalty, Some(1.2));
        assert_eq!(config.stop_sequences, vec!["stop"]);
        assert_eq!(config.grammar.as_deref(), Some("root ::= \"ok\""));
        assert_eq!(config.tools.len(), 1);
        assert_eq!(config.tools[0].name, "weather");
        assert_eq!(config.tools[0].description, "Weather lookup");
        assert_eq!(config.tools[0].parameters_json, r#"{"type":"object"}"#);
    }

    #[test]
    fn huggingface_revision_loader_preserves_requested_revision() {
        // Given / When
        let loader = ModelLoader::from_huggingface_with_revision(
            "xybrid-ai/model".into(),
            "revision-123".into(),
        );

        // Then
        assert_eq!(loader.model_id().as_deref(), Some("xybrid-ai/model"));
        assert_eq!(loader.version().as_deref(), Some("revision-123"));
    }

    #[test]
    fn huggingface_revision_loader_preserves_variant() {
        let loader = ModelLoader::from_huggingface_with_revision(
            "xybrid-ai/model-GGUF:Q8_0".into(),
            "revision-123".into(),
        );

        assert_eq!(loader.model_id().as_deref(), Some("xybrid-ai/model-GGUF"));
        assert_eq!(loader.version().as_deref(), Some("revision-123"));
    }

    #[test]
    fn generation_config_defaults_preserve_sdk_defaults() {
        // An empty facade config must not silently override the SDK's
        // baked-in defaults. Verifies the `if let Some(...)` guards.
        let baseline = sdk::GenerationConfig::default();
        let from_facade = GenerationConfig::default()
            .to_sdk()
            .expect("no tools, so lowering cannot fail");
        assert_eq!(from_facade.max_tokens, baseline.max_tokens);
        assert_eq!(from_facade.temperature, baseline.temperature);
        assert_eq!(from_facade.top_k, baseline.top_k);
        assert_eq!(from_facade.stop_sequences, baseline.stop_sequences);
    }

    #[test]
    fn run_options_builds_policy_and_cancel_token() {
        let cancel = CancellationToken::new();
        let opts = RunOptions {
            generation_config: Some(GenerationConfig::greedy()),
            abort_on: vec![
                AbortSignal::MemoryPressureCritical,
                AbortSignal::ThermalCritical,
            ],
            fallback_to_cloud: true,
            max_grace_tokens: 16,
            correlation_id: Some("trace-1".into()),
            ..bare_run_options()
        };
        let sdk_opts = opts
            .to_sdk(Some(&cancel))
            .expect("no tools, so lowering cannot fail");

        assert!(sdk_opts.generation_config.is_some());
        assert!(sdk_opts.abort_policy.fallback_to_cloud);
        assert_eq!(sdk_opts.abort_policy.max_grace_tokens, 16);
        assert!(sdk_opts
            .abort_policy
            .observes(sdk::AbortSignal::MemoryPressureCritical));
        assert!(sdk_opts
            .abort_policy
            .observes(sdk::AbortSignal::ThermalCritical));
        assert_eq!(sdk_opts.correlation_id.as_deref(), Some("trace-1"));
        assert!(sdk_opts.cancellation_token.is_some());
    }

    #[test]
    fn run_options_without_generation_config_preserves_none() {
        let base = sdk::GenerationConfig {
            max_tokens: 3584,
            ..sdk::GenerationConfig::default()
        };

        let sdk_opts = RunOptions::default()
            .to_sdk_over(None, base)
            .expect("no tools, so lowering cannot fail");

        assert!(sdk_opts.generation_config.is_none());
    }

    fn weather_tool() -> ToolDefinition {
        ToolDefinition {
            name: "get_weather".into(),
            description: "Current weather for a city.".into(),
            parameters_json: r#"{"type":"object","properties":{"city":{"type":"string"}}}"#.into(),
        }
    }

    #[test]
    fn tools_lower_into_the_sdk_generation_config() {
        let gc = GenerationConfig {
            tools: vec![weather_tool()],
            ..GenerationConfig::default()
        };

        let sdk_gc = gc.to_sdk().expect("valid schema lowers");

        assert_eq!(sdk_gc.tools.len(), 1);
        let function = &sdk_gc.tools[0].function;
        assert_eq!(function.name, "get_weather");
        assert_eq!(
            function.description.as_deref(),
            Some("Current weather for a city.")
        );
        assert_eq!(
            function.parameters.as_ref().and_then(|p| p.get("type")),
            Some(&serde_json::json!("object"))
        );
    }

    #[test]
    fn no_tools_leaves_the_sdk_tool_list_empty() {
        // The zero-tool path must stay byte-for-byte what it was before tool
        // calling existed — an empty `tools` vec, not a `Some(vec![])`.
        let sdk_gc = GenerationConfig::default().to_sdk().expect("lowers");
        assert!(sdk_gc.tools.is_empty());
    }

    #[test]
    fn invalid_tool_schema_fails_the_run_instead_of_dropping_the_tool() {
        let gc = GenerationConfig {
            tools: vec![ToolDefinition {
                name: "broken".into(),
                description: "d".into(),
                parameters_json: "{not json".into(),
            }],
            ..GenerationConfig::default()
        };

        let error = gc.to_sdk().expect_err("invalid schema must not lower");

        assert!(matches!(error, Error::ConfigError { .. }));
        assert!(error.to_string().contains("broken"));
    }

    #[test]
    fn invalid_tool_schema_surfaces_through_run_options() {
        let opts = RunOptions {
            generation_config: Some(GenerationConfig {
                tools: vec![ToolDefinition {
                    name: "broken".into(),
                    description: "d".into(),
                    parameters_json: "[".into(),
                }],
                ..GenerationConfig::default()
            }),
            ..RunOptions::default()
        };

        assert!(matches!(opts.to_sdk(None), Err(Error::ConfigError { .. })));
    }

    #[test]
    fn stream_token_carries_the_terminal_turns_tool_calls() {
        // The core suppresses tool-call blocks from the emitted stream, so a
        // streaming caller has nothing to re-parse — the typed calls have to
        // survive the SDK → facade translation on the terminal token.
        let token = StreamToken::from_sdk(xybrid_core::runtime_adapter::types::PartialToken {
            token: String::new(),
            token_id: None,
            index: 7,
            cumulative_text: "checking".into(),
            finish_reason: Some("tool_calls".into()),
            raw_text: Some(
                "checking<|tool_call_start|>[get_temperature(room=\"kitchen\")]<|tool_call_end|>"
                    .into(),
            ),
            tool_calls: vec![xybrid_core::gateway::ToolCall {
                id: "call_0".into(),
                tool_type: "function".into(),
                function: xybrid_core::gateway::FunctionCall {
                    name: "get_temperature".into(),
                    arguments: r#"{"room":"kitchen"}"#.into(),
                },
            }],
        });

        assert_eq!(token.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(
            token.tool_calls,
            vec![ToolCall {
                id: "call_0".into(),
                name: "get_temperature".into(),
                arguments_json: r#"{"room":"kitchen"}"#.into(),
            }]
        );
        // The raw turn text is what closes the loop: `cumulative_text` has the
        // protocol block suppressed, so only this can be replayed as
        // `prior_assistant_text`.
        assert!(
            token
                .raw_text
                .as_deref()
                .is_some_and(|raw| raw.contains("<|tool_call_start|>")),
            "a terminal token with calls must carry the replayable raw text"
        );
    }

    #[test]
    fn a_mid_stream_token_carries_no_tool_calls() {
        let token = StreamToken::from_sdk(xybrid_core::runtime_adapter::types::PartialToken::new(
            "hel".into(),
            0,
            "hel".into(),
        ));
        assert!(token.tool_calls.is_empty());
        assert!(token.raw_text.is_none());
    }

    #[test]
    fn tool_calls_are_parsed_off_the_response_envelope() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "tool_calls".to_string(),
            r#"[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]"#
                .to_string(),
        );
        let sdk_result = sdk::InferenceResult::new(
            sdk::ir::Envelope::with_metadata(
                sdk::ir::EnvelopeKind::Text("calling a tool".into()),
                metadata,
            ),
            "m",
            0,
        );

        let result = InferenceResult::try_from_sdk(sdk_result).expect("a text result converts");

        assert_eq!(
            result.tool_calls,
            vec![ToolCall {
                id: "call_0".into(),
                name: "get_weather".into(),
                arguments_json: r#"{"city":"Paris"}"#.into(),
            }]
        );
        // The raw block is left in the text — parsing is additive.
        assert_eq!(result.text(), Some("calling a tool"));
    }

    #[test]
    fn a_response_without_tool_calls_yields_an_empty_vec() {
        let result = text_result_with_metadata(HashMap::new());
        assert!(result.tool_calls.is_empty());
    }

    #[test]
    fn tool_results_envelope_carries_the_continuation_metadata() {
        let envelope = Envelope::tool_results(
            "weather in Paris?".into(),
            r#"<|tool_call_start|>[get_weather(city="Paris")]<|tool_call_end|>"#.into(),
            vec![ToolResult {
                call_id: "call_0".into(),
                name: "get_weather".into(),
                content_json: r#"{"temperature_c":17.5}"#.into(),
            }],
        )
        .expect("valid JSON content");

        assert_eq!(
            envelope.kind,
            EnvelopeKind::Text {
                text: "weather in Paris?".into()
            }
        );
        assert!(envelope
            .metadata
            .get("tool_prior_text")
            .expect("prior text is carried")
            .contains("get_weather"));
        assert!(envelope
            .metadata
            .get("tool_responses")
            .expect("responses are carried")
            .contains("17.5"));
    }

    #[test]
    fn tool_results_envelope_rejects_non_json_content() {
        let error = Envelope::tool_results(
            "u".into(),
            "prior".into(),
            vec![ToolResult {
                call_id: "call_0".into(),
                name: "get_weather".into(),
                content_json: "not json".into(),
            }],
        )
        .expect_err("invalid content must not build an envelope");

        assert!(matches!(error, Error::ConfigError { .. }));
        assert!(error.to_string().contains("get_weather"));
    }

    #[test]
    fn cancellation_token_is_observable_through_arc() {
        let token = CancellationToken::new();
        let clone = Arc::clone(&token);
        assert!(!token.is_cancelled());
        clone.cancel();
        assert!(token.is_cancelled());
    }

    #[test]
    fn streaming_session_delivers_tokens_then_completion_in_order() {
        let session = StreamingSession::spawn_for_test(|sender| {
            sender
                .send(StreamEvent::Token(StreamToken {
                    token: "hel".into(),
                    token_id: Some(1),
                    index: 0,
                    cumulative_text: "hel".into(),
                    finish_reason: None,
                    tool_calls: Vec::new(),
                    raw_text: None,
                }))
                .expect("test stream receiver should remain connected");
            sender
                .send(StreamEvent::Token(StreamToken {
                    token: "lo".into(),
                    token_id: Some(2),
                    index: 1,
                    cumulative_text: "hello".into(),
                    finish_reason: Some("stop".into()),
                    tool_calls: Vec::new(),
                    raw_text: None,
                }))
                .expect("test stream receiver should remain connected");
            sender
                .send(StreamEvent::Complete(text_result_with_metadata(
                    HashMap::new(),
                )))
                .expect("test stream receiver should remain connected");
        });

        assert!(matches!(
            session.next(),
            Some(StreamEvent::Token(StreamToken { index: 0, .. }))
        ));
        assert!(matches!(
            session.next(),
            Some(StreamEvent::Token(StreamToken { index: 1, .. }))
        ));
        assert!(matches!(session.next(), Some(StreamEvent::Complete(_))));
        assert!(session.next().is_none());
    }

    /// A token run the test paces: token `i` is handed to the callback once
    /// the test sends its permit. Reports how many callbacks it made and the
    /// error that stopped it.
    fn paced_tokens(
        permits: mpsc::Receiver<()>,
        report: mpsc::Sender<(usize, Option<sdk::StreamingError>)>,
    ) -> impl FnOnce(&mut TokenCallback) -> sdk::SdkResult<sdk::InferenceResult> + Send + 'static
    {
        move |on_token| {
            let mut callbacks = 0;
            let mut stopped = None;
            for index in 0..5 {
                permits
                    .recv_timeout(Duration::from_secs(30))
                    .expect("the test paces every token");
                callbacks += 1;
                let token = sdk::PartialToken {
                    token: format!("t{index}"),
                    token_id: None,
                    index,
                    cumulative_text: String::new(),
                    finish_reason: None,
                    tool_calls: Vec::new(),
                    raw_text: None,
                };
                if let Err(error) = on_token(token) {
                    stopped = Some(error);
                    break;
                }
            }
            report.send((callbacks, stopped)).unwrap();
            Err(sdk::SdkError::InferenceError {
                message: "stopped".into(),
                source: None,
            })
        }
    }

    #[test]
    fn dropping_a_token_stream_stops_its_run_at_the_next_token_as_a_user_cancellation() {
        let (permit, permits) = mpsc::channel();
        let (report, reported) = mpsc::channel();
        let session = StreamingSession::spawn_tokens_for_test(paced_tokens(permits, report));
        for index in 0..2 {
            permit.send(()).unwrap();
            assert!(
                matches!(session.next(), Some(StreamEvent::Token(StreamToken { index: i, .. })) if i as usize == index)
            );
        }

        drop(session);
        // The next token finds no receiver.
        permit.send(()).unwrap();
        let (callbacks, stopped) = reported
            .recv_timeout(Duration::from_secs(30))
            .expect("the run returns");

        assert_eq!(callbacks, 3, "it stops at the token after the drop");
        let stopped = stopped.expect("the callback stopped the run");
        // The SDK records this error as the caller's cancellation.
        assert_eq!(
            stopped.downcast_ref::<sdk::AbortReason>(),
            Some(&sdk::AbortReason::UserCancelled),
            "{stopped}"
        );
    }

    #[test]
    fn streaming_session_delivers_typed_terminal_error() {
        let session = StreamingSession::spawn_for_test(|sender| {
            sender
                .send(StreamEvent::Error(Error::NotLoaded))
                .expect("test stream receiver should remain connected");
        });

        assert!(matches!(
            session.next(),
            Some(StreamEvent::Error(Error::NotLoaded))
        ));
        assert!(session.next().is_none());
    }

    #[test]
    fn conversation_context_push_history_clear() {
        let ctx = ConversationContextHandle::new();
        ctx.push(Envelope::text("hi".into()).with_role(MessageRole::User))
            .unwrap();
        ctx.push(Envelope::text("hello".into()).with_role(MessageRole::Assistant))
            .unwrap();

        let hist = ctx.history();
        assert_eq!(hist.len(), 2);
        assert!(matches!(hist[0].kind, EnvelopeKind::Text { ref text } if text == "hi"));

        ctx.clear();
        assert!(ctx.history().is_empty());
    }

    /// A 1×1 RGB PNG: small enough to inline, valid enough to decode.
    const ONE_PIXEL_PNG: [u8; 69] = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x63, 0x10,
        0x54, 0x32, 0x06, 0x00, 0x00, 0xae, 0x00, 0x67, 0x2b, 0xe3, 0x72, 0xf3, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];

    /// A raw camera frame: valid in the SDK, with no facade form.
    fn raw_pixel_image() -> sdk::ir::Envelope {
        sdk::ir::Envelope::image_raw(
            vec![17, 34, 51],
            sdk::ir::PixelFormat::Rgb8,
            1,
            1,
            vec![sdk::ir::ImagePlane {
                offset: 0,
                row_stride: 3,
                pixel_stride: 3,
                width: 1,
                height: 1,
            }],
            None,
        )
        .expect("a 1x1 RGB frame is valid")
    }

    fn sdk_text(text: &str) -> sdk::ir::Envelope {
        sdk::ir::Envelope::new(sdk::ir::EnvelopeKind::Text(text.into()))
    }

    fn assert_unconvertible<T: std::fmt::Debug>(outcome: Result<T>) {
        match outcome {
            Err(Error::UnsupportedModelCapability { message }) => {
                assert!(message.contains("raw pixel image"), "{message}")
            }
            other => panic!("expected UnsupportedModelCapability, got {other:?}"),
        }
    }

    #[test]
    fn a_raw_image_anywhere_in_an_envelope_fails_the_conversion() {
        assert_unconvertible(Envelope::try_from_sdk(raw_pixel_image()));

        let nested = sdk::ir::Envelope::new(sdk::ir::EnvelopeKind::MultiPart(vec![
            sdk_text("look at this"),
            raw_pixel_image(),
        ]));
        assert_unconvertible(Envelope::try_from_sdk(nested));
    }

    fn sdk_choice_request() -> sdk::ir::Envelope {
        sdk::ir::Envelope::choice_request(
            sdk_text("FORM Intake"),
            vec![
                sdk::Choice::new("tel", "fill Tel"),
                sdk::Choice::new("name", "fill Name"),
            ],
        )
    }

    fn sdk_choice_scores() -> sdk::ir::Envelope {
        sdk::ir::Envelope::new(sdk::ir::EnvelopeKind::ChoiceScores(sdk::ChoiceScores {
            entries: vec![sdk::ChoiceScore {
                id: "tel".into(),
                logit: 1.0,
                score: 1.0,
                fixed: false,
            }],
            label_mass: None,
        }))
    }

    #[test]
    fn choice_kinds_anywhere_in_an_envelope_fail_the_conversion() {
        let nested = sdk::ir::Envelope::new(sdk::ir::EnvelopeKind::MultiPart(vec![
            sdk_text("look at this"),
            sdk_choice_request(),
        ]));
        for (envelope, payload) in [
            (sdk_choice_request(), "a choice request"),
            (sdk_choice_scores(), "choice scores"),
            (nested, "a choice request"),
        ] {
            match Envelope::try_from_sdk(envelope) {
                Err(Error::UnsupportedModelCapability { message }) => {
                    assert!(message.contains(payload), "{message}")
                }
                other => panic!("expected UnsupportedModelCapability, got {other:?}"),
            }
        }
        assert_eq!(
            OutputType::from_sdk(sdk::OutputType::ChoiceScores),
            OutputType::Unknown
        );
    }

    /// A model directory holding only `model_metadata.json`.
    fn metadata_only_model(template: serde_json::Value) -> tempfile::TempDir {
        let dir = tempfile::TempDir::new().unwrap();
        let metadata = serde_json::json!({
            "model_id": "m",
            "version": "1.0",
            "execution_template": template,
            "files": [],
        });
        std::fs::write(dir.path().join("model_metadata.json"), metadata.to_string()).unwrap();
        dir
    }

    #[test]
    fn ffi_loads_refuse_choice_scorers() {
        let manifest_dir =
            std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set for tests");
        let spec_path = std::path::Path::new(&manifest_dir)
            .join("../../integration-tests/fixtures/choice/specs/cua-s1-forms.json");
        let spec: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(spec_path).unwrap()).unwrap();
        let scorer =
            metadata_only_model(serde_json::json!({ "type": "ChoiceScorer", "scorer": spec }));
        let path = scorer.path().to_string_lossy().to_string();

        let assert_refused = |outcome: Result<Arc<XybridModel>>| match outcome {
            Err(Error::UnsupportedModelCapability { message }) => {
                assert!(message.contains("choice scorer"), "{message}")
            }
            Err(other) => panic!("expected UnsupportedModelCapability, got {other:?}"),
            Ok(_) => panic!("a choice scorer must not load through the facade"),
        };
        let loader = ModelLoader::from_directory(path.clone()).unwrap();
        assert_refused(loader.load());
        let runtime = tokio::runtime::Runtime::new().unwrap();
        assert_refused(runtime.block_on(loader.load_async()));

        let sdk_model = sdk::ModelLoader::from_directory(&path)
            .unwrap()
            .load()
            .unwrap();
        assert!(ensure_ffi_supported(&sdk_model).is_err());

        // Every other model still loads.
        let chat =
            metadata_only_model(serde_json::json!({ "type": "Gguf", "model_file": "model.gguf" }));
        ModelLoader::from_directory(chat.path().to_string_lossy().to_string())
            .unwrap()
            .load()
            .expect("a chat model loads through the facade");
    }

    /// A header-only GGUF: an `lfm3` model declaring a 262,144-token context,
    /// the same bytes as the SDK's metadata-generation test.
    fn write_gguf_header(path: &std::path::Path) {
        const GGUF_TYPE_UINT32: u32 = 4;
        const GGUF_TYPE_STRING: u32 = 8;
        fn string(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        bytes.extend_from_slice(&2u64.to_le_bytes()); // key-value count
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        string(&mut bytes, "lfm3");
        string(&mut bytes, "lfm3.context_length");
        bytes.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
        bytes.extend_from_slice(&262_144u32.to_le_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn prepare_model_file_reports_a_missing_or_empty_path() {
        let dir = tempfile::TempDir::new().unwrap();
        let missing = dir.path().join("missing.gguf");
        let missing = missing.to_string_lossy().to_string();

        match prepare_model_file(&missing) {
            Err(Error::ConfigError { message }) => {
                assert_eq!(message, format!("GGUF file not found: {missing}"))
            }
            other => panic!("expected ConfigError, got {other:?}"),
        }
        assert!(matches!(
            prepare_model_file(""),
            Err(Error::ConfigError { .. })
        ));
        assert!(!dir.path().join("model_metadata.json").exists());
        assert!(matches!(
            ModelLoader::from_model_file(missing),
            Err(Error::ConfigError { .. })
        ));
    }

    #[test]
    fn prepare_model_file_writes_a_capped_sidecar_beside_the_gguf() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf = dir.path().join("LFM3-1.7B-Q4_0.gguf");
        write_gguf_header(&gguf);
        let gguf = gguf.to_string_lossy().to_string();

        assert_eq!(prepare_model_file(&gguf).unwrap(), dir.path());

        let sidecar: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("model_metadata.json")).unwrap(),
        )
        .unwrap();
        let template = &sidecar["execution_template"];
        assert_eq!(template["type"], "Gguf");
        assert_eq!(template["model_file"], "LFM3-1.7B-Q4_0.gguf");
        assert_eq!(template["context_length"], 4096);
        assert_eq!(sidecar["metadata"]["max_context_length"], 262_144);

        let loader = ModelLoader::from_model_file(gguf).unwrap();
        assert_eq!(loader.source_type(), "directory");
        loader.load().expect("the prepared directory loads");
    }

    #[test]
    fn prepare_model_file_keeps_an_existing_sidecar() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf = dir.path().join("model.gguf");
        write_gguf_header(&gguf);
        let gguf = gguf.to_string_lossy().to_string();
        let sidecar = dir.path().join("model_metadata.json");
        let authored = serde_json::json!({
            "model_id": "authored",
            "version": "1.0",
            "execution_template": { "type": "Gguf", "model_file": "model.gguf" },
            "files": [],
        })
        .to_string();
        std::fs::write(&sidecar, &authored).unwrap();

        prepare_model_file(&gguf).unwrap();
        assert_eq!(std::fs::read_to_string(&sidecar).unwrap(), authored);

        // A generated sidecar is left as it is on the next call too.
        std::fs::remove_file(&sidecar).unwrap();
        prepare_model_file(&gguf).unwrap();
        let generated = std::fs::read(&sidecar).unwrap();
        assert_eq!(prepare_model_file(&gguf).unwrap(), dir.path());
        assert_eq!(std::fs::read(&sidecar).unwrap(), generated);
    }

    #[test]
    fn publish_if_absent_writes_a_missing_file_and_leaves_no_temporary() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("model_metadata.json");

        publish_if_absent(&path, b"generated").unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), b"generated");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn publish_if_absent_never_replaces_an_existing_file() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("model_metadata.json");
        std::fs::write(&path, b"authored").unwrap();

        publish_if_absent(&path, b"generated").unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), b"authored");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    /// A sidecar written in place could be seen by a second first load after
    /// it was created and before it was complete, and that load then failed to
    /// parse it. Every racing load must succeed and leave no temporary file.
    #[test]
    fn concurrent_first_loads_of_one_model_file_all_succeed() {
        const LOADERS: usize = 8;
        for _ in 0..20 {
            let dir = tempfile::TempDir::new().unwrap();
            let gguf = dir.path().join("model.gguf");
            write_gguf_header(&gguf);
            let gguf = gguf.to_string_lossy().to_string();
            let start = std::sync::Barrier::new(LOADERS);
            std::thread::scope(|scope| {
                for _ in 0..LOADERS {
                    scope.spawn(|| {
                        start.wait();
                        if let Err(error) = ModelLoader::from_model_file(gguf.clone()) {
                            panic!("a concurrent first load failed: {error}");
                        }
                    });
                }
            });
            let mut names: Vec<_> = std::fs::read_dir(dir.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            names.sort();
            assert_eq!(names, ["model.gguf", "model_metadata.json"]);
        }
    }

    #[test]
    fn sidecar_publication_fails_safely_without_hard_links() {
        use std::io::{Error, ErrorKind};

        for competing_writer in [false, true] {
            let dir = tempfile::TempDir::new().unwrap();
            let sidecar = dir.path().join("model_metadata.json");
            let existing = b"user-authored metadata";
            let error =
                publish_if_absent_with_link(&sidecar, b"generated metadata", |source, target| {
                    assert_eq!(std::fs::read(source).unwrap(), b"generated metadata");
                    if competing_writer {
                        std::fs::write(target, existing).unwrap();
                    }
                    Err(Error::new(ErrorKind::Unsupported, "hard links unavailable"))
                })
                .unwrap_err();

            assert_eq!(error.kind(), ErrorKind::Unsupported);
            if competing_writer {
                assert_eq!(std::fs::read(&sidecar).unwrap(), existing);
            } else {
                assert!(!sidecar.exists());
            }
            assert_eq!(
                std::fs::read_dir(dir.path()).unwrap().count(),
                usize::from(competing_writer)
            );
        }
    }

    /// Tests the pure helper: a load relative to the process's working
    /// directory would need `set_current_dir`, which races other tests.
    #[test]
    fn a_bare_model_file_name_resolves_to_the_current_directory() {
        use std::path::Path;
        assert_eq!(
            model_file_directory(Path::new("m.gguf")),
            Some(Path::new("."))
        );
        assert_eq!(
            model_file_directory(Path::new("models/m.gguf")),
            Some(Path::new("models"))
        );
        assert_eq!(
            model_file_directory(Path::new("/m.gguf")),
            Some(Path::new("/"))
        );
        assert_eq!(model_file_directory(Path::new("/")), None);
    }

    #[test]
    fn a_result_that_cannot_be_converted_fails_instead_of_losing_its_output() {
        let result = sdk::InferenceResult::new(raw_pixel_image(), "m", 0);

        assert_unconvertible(InferenceResult::try_from_sdk(result));
    }

    #[test]
    fn a_stream_ends_in_an_error_when_its_result_cannot_be_converted() {
        let unconvertible = sdk::InferenceResult::new(raw_pixel_image(), "m", 0);
        match StreamEvent::terminal(Ok(unconvertible)) {
            StreamEvent::Error(Error::UnsupportedModelCapability { .. }) => {}
            other => panic!("expected a terminal error, got {other:?}"),
        }

        let text = sdk::InferenceResult::new(sdk_text("done"), "m", 0);
        match StreamEvent::terminal(Ok(text)) {
            StreamEvent::Complete(result) => assert_eq!(result.text(), Some("done")),
            other => panic!("expected completion, got {other:?}"),
        }
        assert!(matches!(
            StreamEvent::terminal(Err(sdk::SdkError::NotLoaded)),
            StreamEvent::Error(Error::NotLoaded)
        ));
    }

    #[test]
    fn a_pipeline_fails_when_any_of_its_outputs_cannot_be_converted() {
        let text = || sdk::ir::EnvelopeKind::Text("ok".into());
        let mut camera = sdk_stage("camera", "local", text(), HashMap::new());
        camera.output = raw_pixel_image();
        let stage_output = sdk::PipelineExecutionResult {
            observation_ref: None,
            name: None,
            stages: vec![camera, sdk_stage("llm", "local", text(), HashMap::new())],
            total_latency_ms: 80,
            output_type: sdk::OutputType::Text,
            output: sdk_text("ok"),
        };
        assert_unconvertible(PipelineResult::try_from_sdk(stage_output));

        let final_output = sdk::PipelineExecutionResult {
            observation_ref: None,
            name: None,
            stages: vec![sdk_stage("llm", "local", text(), HashMap::new())],
            total_latency_ms: 40,
            output_type: sdk::OutputType::Unknown,
            output: raw_pixel_image(),
        };
        assert_unconvertible(PipelineResult::try_from_sdk(final_output));
    }

    /// `history()` cannot fail because the handle only ever holds what
    /// `Envelope::into_sdk` built. Change the handle every way it can change
    /// and read the history back after each.
    #[test]
    fn history_reads_back_every_kind_after_every_change() {
        let image = || Envelope::image(ONE_PIXEL_PNG.to_vec(), "png".into());
        let turns = [
            Envelope::text("hi".into()).with_role(MessageRole::User),
            Envelope::audio(vec![1, 2, 3]),
            Envelope::embedding(vec![0.5, -0.5]),
            image(),
            Envelope::multipart(vec![Envelope::text("describe".into()), image()]),
        ];
        // Storing mints a local id on nested parts; it is not part of the
        // content, so compare without it.
        fn content(kind: &EnvelopeKind) -> EnvelopeKind {
            match kind {
                EnvelopeKind::MultiPart { parts } => EnvelopeKind::MultiPart {
                    parts: parts
                        .iter()
                        .map(|part| {
                            let mut metadata = part.metadata.clone();
                            metadata.remove(xybrid_core::ir::Envelope::LOCAL_ID_METADATA_KEY);
                            Envelope {
                                kind: content(&part.kind),
                                metadata,
                            }
                        })
                        .collect(),
                },
                other => other.clone(),
            }
        }
        let kinds = |envelopes: &[Envelope]| {
            envelopes
                .iter()
                .map(|envelope| content(&envelope.kind))
                .collect::<Vec<_>>()
        };

        let ctx = ConversationContextHandle::new();
        ctx.set_system(Envelope::text("be brief".into()).with_role(MessageRole::System))
            .unwrap();
        for turn in &turns {
            ctx.push(turn.clone()).unwrap();
        }
        assert_eq!(kinds(&ctx.history()), kinds(&turns));
        assert_eq!(ctx.history()[0].role(), Some(MessageRole::User));

        // Replacing the system prompt keeps the turns.
        ctx.set_system(Envelope::text("be terse".into()).with_role(MessageRole::System))
            .unwrap();
        assert_eq!(kinds(&ctx.history()), kinds(&turns));

        // Lowering the cap prunes the oldest turns at once, and a later push
        // past it drops the oldest again.
        ctx.set_max_history_len(2);
        assert_eq!(kinds(&ctx.history()), kinds(&turns[3..]));
        ctx.push(turns[0].clone()).unwrap();
        assert_eq!(
            kinds(&ctx.history()),
            kinds(&[turns[4].clone(), turns[0].clone()])
        );

        // The copy a run receives holds the same turns.
        let snapshot: Vec<Envelope> = ctx
            .snapshot()
            .history()
            .iter()
            .cloned()
            .map(Envelope::try_from_sdk)
            .collect::<Result<_>>()
            .unwrap();
        assert_eq!(kinds(&snapshot), kinds(&ctx.history()));

        // Clearing drops the turns and keeps the system prompt.
        ctx.clear();
        assert!(ctx.history().is_empty());
        assert!(ctx.has_system());
    }

    /// Every name a shipped SDK registers.
    const PLATFORM_BINDINGS: [&str; 7] = [
        "flutter",
        "godot",
        "kotlin",
        "python",
        "react-native",
        "swift",
        "unity",
    ];

    #[test]
    fn resolve_binding_keeps_every_platform_binding() {
        for binding in PLATFORM_BINDINGS {
            assert_eq!(resolve_binding(binding), binding);
        }
    }

    /// A name `resolve_binding` collapses makes that whole SDK report `rust`,
    /// which is how React Native and Python went unattributed. This reads the
    /// bindings' sources and xybrid-bolt's per-platform defaults, so it only
    /// runs from a checkout (`cargo test`), not from a Bazel sandbox that has
    /// neither.
    #[test]
    fn every_name_a_binding_registers_is_accepted() {
        let repo = std::path::PathBuf::from(
            std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set for tests"),
        )
        .join("../..");
        let roots = [repo.join("bindings"), repo.join("crates/xybrid-bolt/src")];
        if !roots.iter().all(|root| root.is_dir()) {
            eprintln!("skipped: no bindings/ checkout at {}", repo.display());
            return;
        }
        let mut found = Vec::new();
        for root in &roots {
            collect_registered_bindings(root, &mut found);
        }
        for sdk in PLATFORM_BINDINGS {
            assert!(
                found.iter().any(|(_, name)| name == sdk),
                "no `{sdk}` registration found; did its call change shape? {found:?}"
            );
        }
        for (file, name) in &found {
            assert_eq!(
                resolve_binding(name),
                name,
                "{file} registers `{name}`, which resolve_binding collapses"
            );
        }
    }

    /// Collect `(file, name)` for each literal registration under `dir`:
    /// `setBinding("…")`, `SetBinding("…")`, `set_binding("…")`,
    /// `set_fallback_binding("…")`, and the Flutter crate's `FLUTTER_BINDING`
    /// constant.
    fn collect_registered_bindings(dir: &std::path::Path, found: &mut Vec<(String, String)>) {
        const SOURCES: [&str; 7] = ["cs", "java", "kt", "py", "rs", "swift", "ts"];
        const SKIPPED_DIRS: [&str; 4] = ["build", "node_modules", "Pods", "target"];
        let entries = std::fs::read_dir(dir).expect("scanned sources should be readable");
        for path in entries.flatten().map(|entry| entry.path()) {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            if path.is_dir() {
                if !name.starts_with('.') && !SKIPPED_DIRS.contains(&name.as_ref()) {
                    collect_registered_bindings(&path, found);
                }
                continue;
            }
            let extension = path.extension().unwrap_or_default().to_string_lossy();
            if !SOURCES.contains(&extension.as_ref()) {
                continue;
            }
            let Ok(source) = std::fs::read_to_string(&path) else {
                continue;
            };
            for marker in [
                "etBinding(",
                "et_binding(",
                "_fallback_binding(",
                "_BINDING: &str = ",
            ] {
                for (at, _) in source.match_indices(marker) {
                    let call = source[at + marker.len()..].trim_start_matches("binding: ");
                    let literal = call
                        .strip_prefix('"')
                        .and_then(|rest| rest.split('"').next());
                    if let Some(literal) = literal {
                        found.push((path.display().to_string(), literal.to_string()));
                    }
                }
            }
        }
    }

    #[test]
    fn resolve_binding_collapses_unknown_names_to_default() {
        for binding in [
            "",
            "rust-sdk",
            "React Native",
            "react_native",
            "reactnative",
            // Reserved for Xybrid's synthetic checks and fixture downloads.
            "monitor",
            "fixtures",
        ] {
            assert_eq!(resolve_binding(binding), sdk::DEFAULT_BINDING);
        }
    }

    #[test]
    fn set_binding_resolves_known_platforms_only() {
        // Process-global; this test is best-effort and may no-op if another
        // test set the binding first. The contract we care about is that
        // `get_binding()` returns one of the accepted values.
        set_binding("flutter".into());
        let bound = get_binding();
        assert!(PLATFORM_BINDINGS.contains(&bound.as_str()) || bound == sdk::DEFAULT_BINDING);
    }

    #[test]
    fn binding_setter_rejects_unknown() {
        // First-set-wins on the underlying OnceLock: another test may already
        // have pinned the value, so assert the result is in the accepted set.
        // `resolve_binding_collapses_unknown_names_to_default` covers the
        // mapping itself.
        set_binding("not-a-real-binding".into());
        let bound = get_binding();
        assert!(PLATFORM_BINDINGS.contains(&bound.as_str()) || bound == sdk::DEFAULT_BINDING);
    }

    #[test]
    fn default_traces_endpoint_matches_sdk() {
        assert_eq!(
            observability_default_traces_endpoint(),
            sdk::observability::XYBRID_TRACES_ENDPOINT
        );
    }

    #[test]
    fn version_tracks_cargo_pkg_version() {
        assert_eq!(version(), sdk::SDK_VERSION);
        assert!(!version().is_empty());
    }

    #[test]
    fn observability_builder_maps_to_sdk_config_and_consumes() {
        let handle = ObservabilityConfigHandle::otlp("http://collector.internal:4318".into());
        handle.set_header("x-team".into(), "ml".into());
        handle.set_json_protocol(true);
        handle.set_service("demo-app".into(), Some("1.2.3".into()));
        handle.set_resource_attribute("deployment.environment".into(), "staging".into());
        handle.set_metadata_only(true);
        handle.set_live_trace_interval_ms(250);

        let draft = handle.lock().take().expect("draft present before init");
        let debug = format!("{:?}", draft.clone().build());
        assert!(
            debug.contains("http://collector.internal:4318/v1/traces"),
            "{debug}"
        );
        assert!(debug.contains("x-team"), "{debug}");
        assert!(debug.contains("HttpJson"), "{debug}");
        assert!(debug.contains("demo-app"), "{debug}");
        assert!(debug.contains("staging"), "{debug}");
        assert!(debug.contains("250ms"), "{debug}");

        // Consumed: later setters no-op and init reports the misuse.
        handle.set_header("ignored".into(), "x".into());
        assert!(handle.lock().is_none());
        assert!(handle.init().is_err());
    }

    #[test]
    fn xybrid_preset_targets_traces_only() {
        let handle = ObservabilityConfigHandle::xybrid("xy_test".into());
        handle.set_traces_endpoint("https://ingest.staging.example/v1/traces".into());
        let debug = format!("{:?}", handle.lock().take().unwrap().build());
        assert!(
            debug.contains("https://ingest.staging.example/v1/traces"),
            "{debug}"
        );
        assert!(debug.contains("metrics: None"), "{debug}");
        assert!(debug.contains("logs: None"), "{debug}");
    }

    #[test]
    fn run_options_carry_trace_context() {
        let opts = RunOptions {
            traceparent: Some("00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01".into()),
            conversation_id: Some("conv-1".into()),
            ..bare_run_options()
        };
        let observation = opts
            .to_sdk(None)
            .unwrap()
            .observation
            .expect("observation set");
        assert_eq!(
            observation.parent.unwrap().trace_id(),
            "0af7651916cd43dd8448eb211c80319c"
        );
        assert_eq!(observation.conversation_id.as_deref(), Some("conv-1"));
        // Invalid explicit parents must fail before execution.
        let opts = RunOptions {
            traceparent: Some("garbage".into()),
            ..bare_run_options()
        };
        assert!(opts.to_sdk(None).is_err());
    }

    /// Build a partial with just the fields the fanout cares about.
    fn partial(sequence: u64, text: &str) -> PartialResult {
        PartialResult {
            text: text.to_string(),
            is_stable: false,
            chunk_sequence: sequence,
            audio_duration_ms: sequence * 100,
            decoder_observation: None,
        }
    }

    /// Collect events an observer receives.
    fn recorder() -> (Arc<Mutex<Vec<AsrEvent>>>, AsrObserver) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let observer: AsrObserver = Box::new(move |event| {
            sink.lock().unwrap_or_else(|e| e.into_inner()).push(event);
        });
        (seen, observer)
    }

    /// `feed` is non-blocking and the host subscribes a moment later, so the
    /// first transcripts routinely land before anyone is listening. Dropping
    /// them would lose the opening words of every utterance.
    #[test]
    fn a_partial_produced_before_subscribing_is_delivered_on_subscribe() {
        let mut fanout = AsrFanout::default();
        fanout.emit(partial(1, "hello"));
        fanout.emit(partial(2, "hello there"));

        let (seen, observer) = recorder();
        fanout.watch(observer);

        // Only the most recent is held: partial text is cumulative, so the
        // newer one already contains the older.
        let events = seen.lock().unwrap().clone();
        assert_eq!(events, vec![AsrEvent::Partial(partial(2, "hello there"))]);
    }

    #[test]
    fn subscribing_to_a_finished_session_terminates_at_once() {
        let mut fanout = AsrFanout::default();
        fanout.finish();

        let (seen, observer) = recorder();
        fanout.watch(observer);

        // Terminal immediately rather than hanging, and not retained — a
        // stream that never closes is what strands a host's `for await`.
        assert_eq!(seen.lock().unwrap().clone(), vec![AsrEvent::Finished]);
        assert!(fanout.observers.is_empty());
    }

    #[test]
    fn finish_notifies_every_observer_once_then_drops_them() {
        let mut fanout = AsrFanout::default();
        let (first, first_observer) = recorder();
        let (second, second_observer) = recorder();
        fanout.watch(first_observer);
        fanout.watch(second_observer);

        fanout.emit(partial(1, "hi"));
        fanout.finish();
        // Idempotent: a session that is flushed and then dropped reaches this
        // twice, and the host must not see two terminal events.
        fanout.finish();

        let expected = vec![AsrEvent::Partial(partial(1, "hi")), AsrEvent::Finished];
        assert_eq!(first.lock().unwrap().clone(), expected);
        assert_eq!(second.lock().unwrap().clone(), expected);
        assert!(
            fanout.observers.is_empty(),
            "host closures retained past the terminal event"
        );
    }

    #[test]
    fn streaming_config_rejects_a_sample_rate_the_backends_cannot_accept() {
        let config = StreamingConfig {
            sample_rate: 44_100,
            ..StreamingConfig::default()
        };
        let error = config.to_sdk().expect_err("44.1 kHz must be rejected");
        assert!(matches!(error, Error::ConfigError { .. }), "got {error:?}");

        // Rejected rather than resampled: silently accepting it would produce
        // confident nonsense instead of an error.
        assert!(StreamingConfig::default().to_sdk().is_ok());
    }

    /// A cancel must abandon queued audio, not wait for it.
    ///
    /// Dropping the command sender alone does not do this: `Receiver::recv`
    /// yields every buffered command before reporting disconnection, so the
    /// worker would transcribe the whole backlog — holding the model and the
    /// CPU — after the caller believed it had stopped.
    #[test]
    fn cancel_abandons_the_queued_backlog() {
        let (sender, receiver) = mpsc::sync_channel::<AsrCommand>(ASR_COMMAND_CAPACITY);
        let cancelled = Arc::new(AtomicBool::new(false));

        // Queue work, then cancel before the worker gets to any of it.
        for _ in 0..8 {
            sender.send(AsrCommand::Feed(vec![0.0; 16])).unwrap();
        }
        cancelled.store(true, Ordering::Relaxed);
        drop(sender);

        // Stand in for the worker's command loop.
        let mut processed = 0;
        while let Ok(_command) = receiver.recv() {
            if cancelled.load(Ordering::Relaxed) {
                break;
            }
            processed += 1;
        }

        assert_eq!(processed, 0, "cancelled worker drained the backlog");
    }

    /// A failed chunk is gone: the core extracts it from its buffer before
    /// transcribing, so the audio never reaches the transcript. Returning
    /// that transcript as success hides the hole.
    #[test]
    fn a_recorded_chunk_failure_turns_flush_into_an_error() {
        let failure: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        // First failure wins; later ones must not overwrite the root cause.
        {
            let mut recorded = failure.lock().unwrap();
            recorded.get_or_insert("ASR chunk failed: dtype mismatch".to_string());
        }
        {
            let mut recorded = failure.lock().unwrap();
            recorded.get_or_insert("ASR chunk failed: something later".to_string());
        }

        let taken = failure.lock().unwrap().take();
        assert_eq!(
            taken.as_deref(),
            Some("ASR chunk failed: dtype mismatch"),
            "the first failure is the one worth reporting"
        );
        // Taken, so a second flush of a reset session is not haunted by it.
        assert!(failure.lock().unwrap().is_none());
    }

    /// Enabling VAD always carries a model directory.
    ///
    /// The core reads `enable_vad` without a `vad_model_dir` as "warn on
    /// stderr and silently use fixed windows", and nothing ships a bundled
    /// Silero model — so a config that could produce that pair would be a
    /// feature that quietly does nothing.
    #[test]
    fn enabling_vad_always_carries_a_model_directory() {
        let enabled = StreamingConfig {
            vad: VadMode::Enabled {
                model_dir: "/models/silero".into(),
            },
            ..StreamingConfig::default()
        }
        .to_sdk()
        .expect("valid config");
        assert!(enabled.enable_vad);
        assert_eq!(enabled.vad_model_dir.as_deref(), Some("/models/silero"));

        // The pairing the enum exists to make unrepresentable: no model
        // directory can survive VAD being off.
        let off = StreamingConfig::default().to_sdk().expect("valid config");
        assert!(!off.enable_vad);
        assert_eq!(off.vad_model_dir, None);
    }
}
