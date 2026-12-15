//! Godot 4.5+ GDExtension bindings for xybrid.
//!
//! The Godot-facing API uses `Dictionary` records so GDScript can branch on
//! `{ ok = true }` / `{ ok = false }` without exceptions crossing the extension
//! boundary. All SDK translation routes through `xybrid-ffi-facade`.
//!
//! Blocking calls (`load`, `run`) have async twins (`load_async`,
//! `run_async`) that return an `XybridTask`; see the `task` module.

mod task;

use std::sync::Arc;

use godot::builtin::{Array, GString, PackedByteArray, PackedFloat32Array, VarDictionary, Variant};
use godot::classes::{IRefCounted, RefCounted};
use godot::init::InitStage;
use godot::prelude::*;
use xybrid_ffi_facade as facade;

pub use task::XybridTask;

type Dictionary = VarDictionary;

/// The name this binding reports in the `X-Xybrid-Client` registry header.
const GODOT_BINDING: &str = "godot";

/// How deep `multipart` envelopes may nest. Godot dictionaries hold
/// references, so a script can build one that contains itself; the bound
/// turns that into a refusal instead of unbounded recursion on the main
/// thread.
const MAX_ENVELOPE_DEPTH: usize = 8;

struct XybridGodotExtension;

// SAFETY: godot-rust owns the generated GDExtension entry point for this
// marker type; the type carries no state and only registers Godot classes.
#[gdextension]
unsafe impl ExtensionLibrary for XybridGodotExtension {
    fn on_stage_init(stage: InitStage) {
        // Registered when the extension loads, so a model loaded before
        // `XybridRuntime.init()` still reports this binding.
        if stage == InitStage::Scene {
            facade::set_binding(GODOT_BINDING.to_string());
            #[cfg(any(target_os = "linux", target_os = "windows"))]
            load_bundled_ort();
        }
    }

    fn on_main_loop_frame() {
        task::drain();
    }

    fn on_stage_deinit(stage: InitStage) {
        // The engine is still alive here, so pending tasks can be dropped.
        if stage == InitStage::MainLoop {
            task::shutdown();
        }
    }
}

/// The editor executable lives outside the addon. Godot resolves the actual
/// extension path both in the project and after export, where it copies the
/// extension and its dependencies next to the game executable.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn load_bundled_ort() {
    use godot::sys::{self, GodotFfi};
    use std::path::PathBuf;

    // Let ort honor an explicit override without changing Godot's environment.
    if std::env::var("ORT_DYLIB_PATH").is_ok_and(|path| !path.is_empty()) {
        return;
    }

    // SAFETY: Scene initialization runs on the main thread with a live
    // library handle. get_library_path constructs one String in the slot.
    let library = unsafe {
        GString::new_with_uninit(|out| {
            (sys::get_interface().get_library_path)(sys::get_library(), out.cast())
        })
    };
    let runtime = PathBuf::from(library.to_string()).with_file_name(if cfg!(windows) {
        "onnxruntime.dll"
    } else {
        "libonnxruntime.so"
    });
    if runtime.is_absolute() && runtime.is_file() {
        match ort::init_from(&runtime) {
            Ok(builder) => {
                builder.commit();
            }
            Err(error) => godot_warn!("Could not load {}: {error}", runtime.display()),
        }
    }
}

/// Why a call failed: an SDK error, or a request this binding refused before
/// it reached the SDK.
#[derive(Debug, Clone)]
enum Failure {
    Sdk(facade::Error),
    /// Reported with code 0, which no SDK error uses.
    Refused(String),
}

impl From<facade::Error> for Failure {
    fn from(error: facade::Error) -> Self {
        Self::Sdk(error)
    }
}

fn refused(message: impl Into<String>) -> Failure {
    Failure::Refused(message.into())
}

#[derive(GodotClass)]
#[class(base=RefCounted)]
pub struct XybridRuntime {
    base: Base<RefCounted>,
}

#[godot_api]
impl IRefCounted for XybridRuntime {
    fn init(base: Base<Self::Base>) -> Self {
        Self { base }
    }
}

#[godot_api]
impl XybridRuntime {
    /// Configure the SDK. Blank arguments are ignored.
    #[func]
    pub fn init(
        &self,
        #[opt(default = "")] api_key: GString,
        #[opt(default = "")] gateway_url: GString,
        #[opt(default = "")] cache_dir: GString,
    ) -> Dictionary {
        let cache_dir = cache_dir.to_string();
        if !cache_dir.trim().is_empty() {
            if let Err(failure) = configure_cache_dir(cache_dir) {
                return failure_to_dictionary(failure);
            }
        }

        facade::configure_runtime(optional_string(api_key), optional_string(gateway_url));
        ok_nil()
    }

    /// Set the model cache directory. The first directory set stays for the
    /// whole process, so setting a different one later fails.
    #[func]
    pub fn set_cache_dir(&self, path: GString) -> Dictionary {
        match configure_cache_dir(path.to_string()) {
            Ok(()) => ok_nil(),
            Err(failure) => failure_to_dictionary(failure),
        }
    }

    #[func]
    pub fn model_from_registry(
        &self,
        id: GString,
        #[opt(default = "")] platform: GString,
    ) -> Dictionary {
        let id = id.to_string();
        if id.trim().is_empty() {
            return failure_to_dictionary(refused("model id cannot be blank"));
        }

        let platform = platform.to_string();
        let loader = if platform.trim().is_empty() {
            facade::ModelLoader::from_registry(id)
        } else {
            facade::ModelLoader::from_registry_with_platform(id, platform)
        };
        ok_variant(loader_to_gd(loader).to_variant())
    }

    #[func]
    pub fn model_from_directory(&self, path: GString) -> Dictionary {
        match facade::ModelLoader::from_directory(path.to_string()) {
            Ok(loader) => ok_variant(loader_to_gd(loader).to_variant()),
            Err(error) => err(error),
        }
    }

    #[func]
    pub fn model_from_bundle(&self, path: GString) -> Dictionary {
        match facade::ModelLoader::from_bundle(path.to_string()) {
            Ok(loader) => ok_variant(loader_to_gd(loader).to_variant()),
            Err(error) => err(error),
        }
    }

    #[func]
    pub fn model_from_huggingface(&self, repo: GString) -> Dictionary {
        let repo = repo.to_string();
        if repo.trim().is_empty() {
            return failure_to_dictionary(refused("HuggingFace repo cannot be blank"));
        }

        ok_variant(loader_to_gd(facade::ModelLoader::from_huggingface(repo)).to_variant())
    }
}

/// Set the SDK cache directory, failing when the SDK keeps another one.
///
/// The SDK keeps the first directory it is given and ignores later calls, so
/// the directory in effect is read back instead of assumed.
fn configure_cache_dir(path: String) -> Result<(), Failure> {
    if path.trim().is_empty() {
        return Err(refused("cache_dir cannot be blank"));
    }

    facade::init_sdk_cache_dir(path.clone());
    match facade::get_sdk_cache_dir() {
        Some(active) if active == path => Ok(()),
        Some(active) => Err(refused(format!(
            "cache_dir is already set to `{active}` for this process"
        ))),
        None => Err(refused("cache_dir could not be set")),
    }
}

/// Created by `XybridRuntime.model_from_*`.
#[derive(GodotClass)]
#[class(no_init, base=RefCounted)]
pub struct XybridModelLoader {
    base: Base<RefCounted>,
    inner: Arc<facade::ModelLoader>,
}

#[godot_api]
impl XybridModelLoader {
    /// Load the model, blocking until it is ready.
    #[func]
    pub fn load(&self) -> Dictionary {
        match task::guarded(|| self.inner.load().map_err(Failure::from)) {
            Ok(model) => ok_variant(model_to_gd(model).to_variant()),
            Err(failure) => failure_to_dictionary(failure),
        }
    }

    /// Load the model on a worker thread. The task completes with the
    /// result `load()` returns. A load cannot be cancelled.
    #[func]
    pub fn load_async(&self) -> Gd<XybridTask> {
        task::start_load(Arc::clone(&self.inner))
    }
}

/// Created by `XybridModelLoader.load()`.
#[derive(GodotClass)]
#[class(no_init, base=RefCounted)]
pub struct XybridModel {
    base: Base<RefCounted>,
    inner: Arc<facade::XybridModel>,
}

#[godot_api]
impl XybridModel {
    /// Run the model once, blocking until it answers.
    ///
    /// `run_options.context` takes an `XybridConversationContext`, whose
    /// history the model sees before `envelope`.
    #[func]
    pub fn run(
        &self,
        envelope: Dictionary,
        generation_config: Dictionary,
        run_options: Dictionary,
    ) -> Dictionary {
        let outcome = RunRequest::from_dictionaries(&envelope, &generation_config, &run_options)
            .and_then(|request| task::guarded(|| request.execute(&self.inner, None)));
        run_outcome_to_dictionary(outcome)
    }

    /// Run the model on a worker thread with the arguments of `run`. A
    /// cancelled task completes with `ok == false` once the backend stops.
    /// Runs on one model queue behind each other.
    #[func]
    pub fn run_async(
        &self,
        envelope: Dictionary,
        generation_config: Dictionary,
        run_options: Dictionary,
    ) -> Gd<XybridTask> {
        let request = RunRequest::from_dictionaries(&envelope, &generation_config, &run_options);
        task::start_run(Arc::clone(&self.inner), request)
    }

    #[func]
    pub fn warmup(&self) -> Dictionary {
        unit_outcome_to_dictionary(task::guarded(|| self.inner.warmup().map_err(Failure::from)))
    }

    #[func]
    pub fn unload(&self) -> Dictionary {
        unit_outcome_to_dictionary(task::guarded(|| self.inner.unload().map_err(Failure::from)))
    }
}

/// One model run, converted from Godot values and ready to execute on any
/// thread.
struct RunRequest {
    envelope: facade::Envelope,
    options: facade::RunOptions,
    context: Option<Arc<facade::ConversationContextHandle>>,
}

impl RunRequest {
    fn from_dictionaries(
        envelope: &Dictionary,
        generation_config: &Dictionary,
        run_options: &Dictionary,
    ) -> Result<Self, Failure> {
        let envelope = dictionary_to_envelope(envelope, 0)?;
        let mut options = dictionary_to_run_options(run_options)?;
        options.generation_config = dictionary_to_generation_config(generation_config);
        let context = run_options_context(run_options)?;
        Ok(Self {
            envelope,
            options,
            context,
        })
    }

    /// Run on the calling thread. One SDK entry point per call shape: with a
    /// conversation context or without.
    fn execute(
        self,
        model: &facade::XybridModel,
        cancel: Option<Arc<facade::CancellationToken>>,
    ) -> Result<facade::InferenceResult, Failure> {
        let result = match self.context {
            Some(context) => {
                model.run_with_context_options(self.envelope, context, self.options, cancel)
            }
            None => model.run_with_options(self.envelope, self.options, cancel),
        };
        result.map_err(Failure::from)
    }
}

fn run_outcome_to_dictionary(outcome: Result<facade::InferenceResult, Failure>) -> Dictionary {
    match outcome {
        Ok(result) => ok_variant(result_to_dictionary(result).to_variant()),
        Err(failure) => failure_to_dictionary(failure),
    }
}

#[derive(GodotClass)]
#[class(base=RefCounted)]
pub struct XybridConversationContext {
    base: Base<RefCounted>,
    inner: Arc<facade::ConversationContextHandle>,
}

#[godot_api]
impl IRefCounted for XybridConversationContext {
    fn init(base: Base<Self::Base>) -> Self {
        Self {
            base,
            inner: facade::ConversationContextHandle::new(),
        }
    }
}

#[godot_api]
impl XybridConversationContext {
    #[func]
    pub fn push(&self, envelope: Dictionary) -> Dictionary {
        let outcome = dictionary_to_envelope(&envelope, 0)
            .and_then(|envelope| self.inner.push(envelope).map_err(Failure::from));
        unit_outcome_to_dictionary(outcome)
    }

    #[func]
    pub fn set_system(&self, envelope: Dictionary) -> Dictionary {
        let outcome = dictionary_to_envelope(&envelope, 0)
            .and_then(|envelope| self.inner.set_system(envelope).map_err(Failure::from));
        unit_outcome_to_dictionary(outcome)
    }

    #[func]
    pub fn clear(&self) {
        self.inner.clear();
    }
}

fn unit_outcome_to_dictionary(outcome: Result<(), Failure>) -> Dictionary {
    match outcome {
        Ok(()) => ok_nil(),
        Err(failure) => failure_to_dictionary(failure),
    }
}

fn loader_to_gd(loader: Arc<facade::ModelLoader>) -> Gd<XybridModelLoader> {
    Gd::from_init_fn(|base| XybridModelLoader {
        base,
        inner: loader,
    })
}

fn model_to_gd(model: Arc<facade::XybridModel>) -> Gd<XybridModel> {
    Gd::from_init_fn(|base| XybridModel { base, inner: model })
}

fn optional_string(value: GString) -> Option<String> {
    let value = value.to_string();
    if value.trim().is_empty() {
        None
    } else {
        Some(value)
    }
}

fn ok_nil() -> Dictionary {
    let mut dict = Dictionary::new();
    dict.set("ok", true);
    dict.set("value", &Variant::nil());
    dict
}

fn ok_variant(value: Variant) -> Dictionary {
    let mut dict = Dictionary::new();
    dict.set("ok", true);
    dict.set("value", &value);
    dict
}

fn err(error: facade::Error) -> Dictionary {
    failure_to_dictionary(Failure::Sdk(error))
}

fn failure_to_dictionary(failure: Failure) -> Dictionary {
    let (code, retryable, message) = match failure {
        Failure::Sdk(error) => (error.code(), error.is_retryable(), error.to_string()),
        Failure::Refused(message) => (0, false, message),
    };
    let mut dict = Dictionary::new();
    dict.set("ok", false);
    dict.set("code", i64::from(code));
    dict.set("retryable", retryable);
    dict.set("message", message);
    dict
}

/// Convert an envelope Dictionary. `depth` counts the `multipart` envelopes
/// around this one.
fn dictionary_to_envelope(dict: &Dictionary, depth: usize) -> Result<facade::Envelope, Failure> {
    let kind = get_string(dict, "kind").ok_or_else(|| refused("envelope.kind is required"))?;
    let mut envelope = match kind.as_str() {
        "text" => facade::Envelope::text(get_string(dict, "text").unwrap_or_default()),
        "audio" => facade::Envelope::audio(get_bytes(dict, "bytes")?),
        "embedding" => facade::Envelope::embedding(get_f32s(dict, "values")?),
        "image" => facade::Envelope::image(
            get_bytes(dict, "bytes")?,
            get_string(dict, "format").unwrap_or_else(|| "png".to_string()),
        ),
        "multipart" => {
            if depth >= MAX_ENVELOPE_DEPTH {
                return Err(refused(format!(
                    "multipart envelopes nest deeper than {MAX_ENVELOPE_DEPTH} levels"
                )));
            }
            let parts = get_dictionary_array(dict, "parts")?
                .into_iter()
                .map(|part| dictionary_to_envelope(&part, depth + 1))
                .collect::<Result<Vec<_>, _>>()?;
            facade::Envelope::multipart(parts)
        }
        "decision_request" => {
            let json = get_string(dict, "json")
                .ok_or_else(|| refused("envelope.json is required for a decision_request"))?;
            facade::Envelope::decision_request_json(json)?
        }
        _ => return Err(refused(format!("unsupported envelope.kind `{kind}`"))),
    };

    envelope.metadata.extend(get_metadata(dict)?);

    if let Some(role) = get_string(dict, "role") {
        let role = facade::MessageRole::parse(&role)
            .ok_or_else(|| refused(format!("unsupported envelope.role `{role}`")))?;
        envelope = envelope.with_role(role);
    }

    Ok(envelope)
}

/// Read `envelope.metadata`: string keys, values converted to strings.
fn get_metadata(dict: &Dictionary) -> Result<Vec<(String, String)>, Failure> {
    let Some(value) = get_variant(dict, "metadata") else {
        return Ok(Vec::new());
    };
    let metadata = value
        .try_to::<Dictionary>()
        .map_err(|_| refused("envelope.metadata must be a Dictionary"))?;
    Ok(metadata
        .iter_shared()
        .map(|(key, value)| (key.stringify().to_string(), value.stringify().to_string()))
        .collect())
}

fn dictionary_to_generation_config(dict: &Dictionary) -> Option<facade::GenerationConfig> {
    if dict.is_empty() {
        return None;
    }

    Some(facade::GenerationConfig {
        max_tokens: get_i64(dict, "max_tokens").and_then(|v| u32::try_from(v).ok()),
        temperature: get_f64(dict, "temperature").map(|v| v as f32),
        top_p: get_f64(dict, "top_p").map(|v| v as f32),
        min_p: get_f64(dict, "min_p").map(|v| v as f32),
        top_k: get_i64(dict, "top_k").and_then(|v| u32::try_from(v).ok()),
        repetition_penalty: get_f64(dict, "repetition_penalty").map(|v| v as f32),
        stop_sequences: get_string_array(dict, "stop_sequences").unwrap_or_default(),
        grammar: get_string(dict, "grammar").filter(|v| !v.trim().is_empty()),
        ..Default::default()
    })
}

fn dictionary_to_run_options(dict: &Dictionary) -> Result<facade::RunOptions, Failure> {
    let abort_on = get_string_array(dict, "abort_on")
        .unwrap_or_default()
        .into_iter()
        .map(|signal| match signal.as_str() {
            "memory_pressure_warn" => Ok(facade::AbortSignal::MemoryPressureWarn),
            "memory_pressure_critical" => Ok(facade::AbortSignal::MemoryPressureCritical),
            "thermal_hot" => Ok(facade::AbortSignal::ThermalHot),
            "thermal_critical" => Ok(facade::AbortSignal::ThermalCritical),
            _ => Err(refused(format!(
                "unsupported run_options.abort_on value `{signal}`"
            ))),
        })
        .collect::<Result<_, _>>()?;
    let non_blank = |key: &str| get_string(dict, key).filter(|v| !v.trim().is_empty());

    Ok(facade::RunOptions {
        fallback_to_cloud: get_bool(dict, "fallback_to_cloud").unwrap_or(false),
        max_grace_tokens: get_i64(dict, "max_grace_tokens")
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0),
        correlation_id: non_blank("correlation_id"),
        abort_on,
        traceparent: non_blank("traceparent"),
        tracestate: non_blank("tracestate"),
        conversation_id: non_blank("conversation_id"),
        suppress_trace: get_bool(dict, "suppress_trace").unwrap_or(false),
        frame_session_id: non_blank("frame_session_id"),
        ..Default::default()
    })
}

/// Read `run_options.context`, an `XybridConversationContext`.
fn run_options_context(
    dict: &Dictionary,
) -> Result<Option<Arc<facade::ConversationContextHandle>>, Failure> {
    let Some(value) = get_variant(dict, "context").filter(|value| !value.is_nil()) else {
        return Ok(None);
    };
    let context = value
        .try_to::<Gd<XybridConversationContext>>()
        .map_err(|_| refused("run_options.context must be an XybridConversationContext"))?;
    let inner = context.bind().inner.clone();
    Ok(Some(inner))
}

fn result_to_dictionary(result: facade::InferenceResult) -> Dictionary {
    let mut dict = Dictionary::new();
    dict.set("output_type", output_type_name(result.output_type));
    dict.set("model_id", result.model_id.as_str());
    dict.set("latency_ms", i64::from(result.latency_ms));
    dict.set(
        "execution_target",
        execution_target_name(result.execution_target),
    );
    dict.set("metrics", &metrics_to_dictionary(&result.metrics));
    dict.set("metadata", &metadata_to_dictionary(&result.envelope));
    dict.set("envelope", &envelope_to_dictionary(&result.envelope));
    if let Some(text) = result.text() {
        dict.set("text", text);
    }
    if let Some(bytes) = result.audio_bytes() {
        dict.set("audio_bytes", &PackedByteArray::from(bytes));
    }
    if let Some(values) = result.embedding() {
        dict.set("embedding", &PackedFloat32Array::from(values));
    }
    if let Some(decisions) = result.decisions() {
        dict.set("decisions", &decisions_to_dictionary(decisions));
    }
    dict
}

fn metrics_to_dictionary(metrics: &facade::InferenceMetrics) -> Dictionary {
    let mut dict = Dictionary::new();
    dict.set("total_ms", i64::from(metrics.total_ms));
    set_optional_u32(&mut dict, "ttft_ms", metrics.ttft_ms);
    set_optional_f32(&mut dict, "tokens_per_second", metrics.tokens_per_second);
    set_optional_f32(&mut dict, "prefill_tps", metrics.prefill_tps);
    set_optional_f32(&mut dict, "decode_tps", metrics.decode_tps);
    set_optional_u32(&mut dict, "tokens_out", metrics.tokens_out);

    let mut stages = Array::<Dictionary>::new();
    for stage in &metrics.stage_latencies_ms {
        let mut stage_dict = Dictionary::new();
        stage_dict.set("stage_id", stage.stage_id.as_str());
        stage_dict.set("latency_ms", i64::from(stage.latency_ms));
        stages.push(&stage_dict);
    }
    dict.set("stage_latencies_ms", &stages);
    dict
}

fn envelope_to_dictionary(envelope: &facade::Envelope) -> Dictionary {
    let mut dict = Dictionary::new();
    // Every kind is named, so a new facade kind fails the build here.
    match &envelope.kind {
        facade::EnvelopeKind::Text { text } => {
            dict.set("kind", "text");
            dict.set("text", text.as_str());
        }
        facade::EnvelopeKind::Audio { bytes } => {
            dict.set("kind", "audio");
            dict.set("bytes", &PackedByteArray::from(bytes.as_slice()));
        }
        facade::EnvelopeKind::Embedding { values } => {
            dict.set("kind", "embedding");
            dict.set("values", &PackedFloat32Array::from(values.as_slice()));
        }
        facade::EnvelopeKind::Image { bytes, format } => {
            dict.set("kind", "image");
            dict.set("bytes", &PackedByteArray::from(bytes.as_slice()));
            dict.set("format", format.as_str());
        }
        facade::EnvelopeKind::MultiPart { parts } => {
            dict.set("kind", "multipart");
            let mut arr = Array::<Dictionary>::new();
            for part in parts {
                arr.push(&envelope_to_dictionary(part));
            }
            dict.set("parts", &arr);
        }
        // An input kind: a model never answers with one, and the facade has
        // no encoder back to the JSON it was decoded from.
        facade::EnvelopeKind::DecisionRequest { .. } => {
            dict.set("kind", "decision_request");
        }
        facade::EnvelopeKind::Decisions { decisions } => {
            dict.set("kind", "decisions");
            dict.set("decisions", &decisions_to_dictionary(decisions));
        }
    }

    dict.set("metadata", &metadata_to_dictionary(envelope));
    if let Some(role) = envelope.role() {
        dict.set("role", role.as_str());
    }
    dict
}

fn metadata_to_dictionary(envelope: &facade::Envelope) -> Dictionary {
    let mut dict = Dictionary::new();
    for (key, value) in &envelope.metadata {
        dict.set(key.as_str(), value.as_str());
    }
    dict
}

fn decisions_to_dictionary(decisions: &facade::Decisions) -> Dictionary {
    let mut answers = Array::<Dictionary>::new();
    for answer in &decisions.answers {
        answers.push(&decision_answer_to_dictionary(answer));
    }
    let mut dict = Dictionary::new();
    dict.set("answers", &answers);
    dict.set("passes", i64::from(decisions.passes));
    dict.set("input_tokens", saturating_i64(decisions.input_tokens));
    dict
}

fn decision_answer_to_dictionary(answer: &facade::DecisionAnswer) -> Dictionary {
    let mut distribution = Array::<Dictionary>::new();
    for score in &answer.distribution {
        let mut entry = Dictionary::new();
        entry.set("key", score.key.as_str());
        entry.set("raw_score", f64::from(score.raw_score));
        entry.set("probability", score.probability);
        entry.set(
            "origin",
            match score.origin {
                facade::DecisionOrigin::Caller => "caller",
                facade::DecisionOrigin::Fixed => "fixed",
            },
        );
        distribution.push(&entry);
    }

    let mut value = Dictionary::new();
    match &answer.value {
        facade::DecisionValue::Choice { key } => {
            value.set("kind", "choice");
            value.set("key", key.as_str());
        }
        facade::DecisionValue::YesNo { p_yes } => {
            value.set("kind", "yes_no");
            value.set("p_yes", *p_yes);
        }
        facade::DecisionValue::Score {
            value: score,
            statistic,
        } => {
            value.set("kind", "score");
            value.set("value", *score);
            value.set(
                "statistic",
                match statistic {
                    facade::ScoreStatistic::Median => "median",
                    facade::ScoreStatistic::Expected => "expected",
                },
            );
        }
    }

    let mut dict = Dictionary::new();
    dict.set("question_id", answer.question_id.as_str());
    dict.set("distribution", &distribution);
    dict.set("value", &value);
    if let Some(confidence) = answer.confidence {
        dict.set("confidence", confidence);
    }
    dict
}

fn output_type_name(output_type: facade::OutputType) -> &'static str {
    match output_type {
        facade::OutputType::Text => "text",
        facade::OutputType::Audio => "audio",
        facade::OutputType::Embedding => "embedding",
        facade::OutputType::Unknown => "unknown",
        facade::OutputType::Decisions => "decisions",
    }
}

fn execution_target_name(target: facade::ExecutionTarget) -> &'static str {
    match target {
        facade::ExecutionTarget::Local => "local",
        facade::ExecutionTarget::Cloud => "cloud",
    }
}

fn saturating_i64(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn set_optional_u32(dict: &mut Dictionary, key: &str, value: Option<u32>) {
    if let Some(value) = value {
        dict.set(key, i64::from(value));
    }
}

fn set_optional_f32(dict: &mut Dictionary, key: &str, value: Option<f32>) {
    if let Some(value) = value {
        dict.set(key, f64::from(value));
    }
}

fn get_variant(dict: &Dictionary, key: &str) -> Option<Variant> {
    dict.get(key)
}

fn get_string(dict: &Dictionary, key: &str) -> Option<String> {
    get_variant(dict, key).and_then(|v| v.try_to::<GString>().ok().map(|s| s.to_string()))
}

fn get_bool(dict: &Dictionary, key: &str) -> Option<bool> {
    get_variant(dict, key).and_then(|v| v.try_to::<bool>().ok())
}

fn get_i64(dict: &Dictionary, key: &str) -> Option<i64> {
    get_variant(dict, key).and_then(|v| v.try_to::<i64>().ok())
}

fn get_f64(dict: &Dictionary, key: &str) -> Option<f64> {
    get_variant(dict, key).and_then(|v| variant_to_f64(&v))
}

/// A number as `f64`. GDScript stores `0` as an INT and `0.0` as a FLOAT, so
/// both count; any other type does not.
fn variant_to_f64(value: &Variant) -> Option<f64> {
    value
        .try_to::<f64>()
        .ok()
        .or_else(|| value.try_to::<i64>().ok().map(|v| v as f64))
}

fn get_bytes(dict: &Dictionary, key: &str) -> Result<Vec<u8>, Failure> {
    let Some(value) = get_variant(dict, key) else {
        return Ok(Vec::new());
    };

    if let Ok(bytes) = value.try_to::<PackedByteArray>() {
        return Ok(bytes.as_slice().to_vec());
    }
    if let Ok(values) = value.try_to::<Array<Variant>>() {
        return values
            .iter_shared()
            .map(|v| {
                let value = v
                    .try_to::<i64>()
                    .map_err(|_| format!("{key} contains non-integer value"))?;
                byte_from_i64(value, key)
            })
            .collect::<Result<_, String>>()
            .map_err(Failure::Refused);
    }
    if let Ok(values) = value.try_to::<Array<i64>>() {
        return values
            .iter_shared()
            .map(|v| byte_from_i64(v, key))
            .collect::<Result<_, String>>()
            .map_err(Failure::Refused);
    }

    Err(refused(format!(
        "{key} must be a PackedByteArray or Array[int]"
    )))
}

fn byte_from_i64(value: i64, key: &str) -> Result<u8, String> {
    u8::try_from(value).map_err(|_| format!("{key} contains byte outside 0..=255"))
}

fn get_f32s(dict: &Dictionary, key: &str) -> Result<Vec<f32>, Failure> {
    let Some(value) = get_variant(dict, key) else {
        return Ok(Vec::new());
    };

    if let Ok(values) = value.try_to::<PackedFloat32Array>() {
        return Ok(values.as_slice().to_vec());
    }
    if let Ok(values) = value.try_to::<Array<Variant>>() {
        return values
            .iter_shared()
            .map(|v| {
                variant_to_f64(&v)
                    .map(|value| value as f32)
                    .ok_or_else(|| refused(format!("{key} contains non-numeric value")))
            })
            .collect();
    }
    if let Ok(values) = value.try_to::<Array<f64>>() {
        return Ok(values.iter_shared().map(|v| v as f32).collect());
    }
    if let Ok(values) = value.try_to::<Array<i64>>() {
        return Ok(values.iter_shared().map(|v| v as f32).collect());
    }

    Err(refused(format!(
        "{key} must be a PackedFloat32Array or Array[float]"
    )))
}

fn get_string_array(dict: &Dictionary, key: &str) -> Option<Vec<String>> {
    get_variant(dict, key).and_then(|value| {
        if let Ok(values) = value.try_to::<Array<Variant>>() {
            Some(
                values
                    .iter_shared()
                    .filter_map(|v| v.try_to::<GString>().ok().map(|s| s.to_string()))
                    .collect(),
            )
        } else {
            value
                .try_to::<Array<GString>>()
                .ok()
                .map(|values| values.iter_shared().map(|s| s.to_string()).collect())
        }
    })
}

fn get_dictionary_array(dict: &Dictionary, key: &str) -> Result<Vec<Dictionary>, Failure> {
    let Some(value) = get_variant(dict, key) else {
        return Ok(Vec::new());
    };

    if let Ok(values) = value.try_to::<Array<Dictionary>>() {
        return Ok(values.iter_shared().collect());
    }
    if let Ok(values) = value.try_to::<Array<Variant>>() {
        return values
            .iter_shared()
            .map(|v| {
                v.try_to::<Dictionary>()
                    .map_err(|_| refused(format!("{key} elements must be Dictionaries")))
            })
            .collect();
    }

    Err(refused(format!("{key} must be an Array of Dictionaries")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "Godot Dictionary requires an initialized Godot engine"]
    fn text_envelope_round_trips_through_dictionary() {
        let mut dict = Dictionary::new();
        dict.set("kind", "text");
        dict.set("text", "hello");
        dict.set("role", "user");

        let envelope = dictionary_to_envelope(&dict, 0).unwrap();
        assert_eq!(envelope.role(), Some(facade::MessageRole::User));

        let back = envelope_to_dictionary(&envelope);
        assert_eq!(get_string(&back, "kind").as_deref(), Some("text"));
        assert_eq!(get_string(&back, "text").as_deref(), Some("hello"));
    }

    #[test]
    #[ignore = "Godot Dictionary requires an initialized Godot engine"]
    fn generation_config_reads_optional_overrides() {
        let mut dict = Dictionary::new();
        dict.set("max_tokens", 32_i64);
        dict.set("temperature", 0.25_f64);

        let config = dictionary_to_generation_config(&dict).unwrap();
        assert_eq!(config.max_tokens, Some(32));
        assert_eq!(config.temperature, Some(0.25));
    }

    #[test]
    #[ignore = "Godot Dictionary requires an initialized Godot engine"]
    fn error_dictionary_contains_stable_fields() {
        let dict = err(facade::Error::NotLoaded);
        assert_eq!(get_bool(&dict, "ok"), Some(false));
        assert_eq!(get_i64(&dict, "code"), Some(9));
        assert_eq!(get_bool(&dict, "retryable"), Some(false));
    }

    #[test]
    fn byte_from_i64_accepts_only_byte_range() {
        assert_eq!(byte_from_i64(0, "bytes"), Ok(0));
        assert_eq!(byte_from_i64(255, "bytes"), Ok(255));
        assert_eq!(
            byte_from_i64(-1, "bytes"),
            Err("bytes contains byte outside 0..=255".to_string())
        );
        assert_eq!(
            byte_from_i64(256, "bytes"),
            Err("bytes contains byte outside 0..=255".to_string())
        );
    }
}
