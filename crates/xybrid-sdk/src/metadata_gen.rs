//! Auto-generation of `model_metadata.json` from HuggingFace model cards and model file inspection.
//!
//! When a HuggingFace repo doesn't contain a `model_metadata.json`, this module attempts to
//! generate one by:
//!
//! 1. Parsing the HF model card (README.md YAML frontmatter) for task type and library info
//! 2. Scanning the directory for model files (.onnx, .gguf, .safetensors, .tflite, .litertlm)
//! 3. For GGUF models: reading binary metadata (architecture, context_length)
//! 4. For ONNX models: inspecting input/output tensor names and shapes via ort
//! 5. Falling back to a generic template if auto-detection fails

use crate::gguf_files::{gguf_model_parts, is_gguf_companion};
use crate::model::{SdkError, SdkResult};
use serde::Deserialize;
use std::collections::HashMap;
use std::io::{Read, Seek};
use std::path::Path;
use xybrid_core::execution::{
    template::GenerationParams, ExecutionTemplate, ModelMetadata, VisionEncoderConfig,
    VisionPreprocessingPreset,
};

// ============================================================================
// Public API
// ============================================================================

/// Attempt to auto-generate a `model_metadata.json` for a downloaded HuggingFace repo.
///
/// Scans the directory for model files, parses the README.md model card, inspects
/// supporting files (tokenizer.json, config.json, etc.), and uses ONNX tensor
/// inspection (when the `onnx-inspect` feature is enabled) to produce a best-effort
/// `ModelMetadata`.
///
/// Returns `Ok((metadata, task_inference))` on success and writes `model_metadata.json`
/// to `cache_dir`. The `TaskInference` is `Some` when ONNX tensor info was available
/// and can be used to check confidence and alternatives.
///
/// Falls back to a generic template if specific detection fails, logging a warning.
/// Inspect a model directory and generate `ModelMetadata` without writing to disk.
///
/// This is the core generation logic used by both `generate_metadata()` (which writes)
/// and `xybrid init` (which may prompt before writing).
///
/// The `model_id_override` parameter allows callers to override the auto-derived model_id.
pub fn inspect_and_generate(
    dir: &Path,
    repo: &str,
    model_id_override: Option<&str>,
) -> SdkResult<(ModelMetadata, Option<TaskInference>)> {
    log::info!(
        target: "xybrid_sdk",
        "Inspecting model directory '{}'",
        dir.display()
    );

    // 1. Parse HF model card if README.md exists
    let model_card = parse_hf_model_card(&dir.join("README.md"));

    // 2. Scan for model files
    let model_files = detect_model_files(dir);

    if model_files.is_empty() {
        return Err(SdkError::load(format!(
            "No model files (.onnx, .gguf, .safetensors, .tflite, .litertlm) found in '{}'",
            dir.display()
        )));
    }

    // 3. Inspect supporting files (tokenizer.json, config.json, preprocessor_config.json)
    let supporting_files = inspect_supporting_files(dir);

    // 4. Inspect model files for metadata
    let gguf_info = model_files
        .iter()
        .find(|f| f.format == ModelFormat::Gguf && !is_gguf_companion(&f.filename))
        .map(|f| read_gguf_metadata(&dir.join(&f.filename)))
        .transpose()?
        .flatten();

    let onnx_info = model_files
        .iter()
        .find(|f| f.format == ModelFormat::Onnx)
        .and_then(|f| inspect_onnx_model(&dir.join(&f.filename)));

    // 5. Infer task from tensor patterns when ONNX info is available
    let task_inference = onnx_info
        .as_ref()
        .map(|onnx| infer_task_from_tensors(onnx, &supporting_files, model_card.as_ref()));

    // 6. Derive model_id: use override, prefer repo name (HF case), fall back to directory name
    let model_id = if let Some(id) = model_id_override {
        id.to_string()
    } else {
        let raw_name = if repo.is_empty() {
            dir.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown-model")
        } else {
            repo.rsplit('/').next().unwrap_or(repo)
        };
        sanitize_model_id(raw_name)
    };

    // 7. List all non-hidden files in directory (excluding README.md, model_metadata.json)
    let all_files = list_model_files(dir);

    // 8. Build metadata from collected info
    let mut metadata = build_metadata(
        &model_id,
        &model_files,
        model_card.as_ref(),
        gguf_info.as_ref(),
        onnx_info.as_ref(),
        &supporting_files,
        task_inference.as_ref(),
        &all_files,
        dir,
    );
    list_split_model_parts(&mut metadata, &model_files);

    Ok((metadata, task_inference))
}

/// Auto-generate a `model_metadata.json` for a downloaded HuggingFace repo.
///
/// Calls [`inspect_and_generate`] and writes the result to disk.
pub fn generate_metadata(
    cache_dir: &Path,
    repo: &str,
) -> SdkResult<(ModelMetadata, Option<TaskInference>)> {
    let (metadata, task_inference) = inspect_and_generate(cache_dir, repo, None)?;

    // Write to cache directory
    write_metadata(cache_dir, &metadata)?;

    Ok((metadata, task_inference))
}

/// Write a `ModelMetadata` to `model_metadata.json` in the given directory.
pub fn write_metadata(dir: &Path, metadata: &ModelMetadata) -> SdkResult<()> {
    let metadata_path = dir.join("model_metadata.json");
    let json = serde_json::to_string_pretty(metadata).map_err(|e| {
        SdkError::MetadataInvalid(format!("Failed to serialize generated metadata: {}", e))
    })?;
    std::fs::write(&metadata_path, &json)?;

    log::info!(
        target: "xybrid_sdk",
        "Generated model_metadata.json at {}",
        metadata_path.display()
    );
    Ok(())
}

/// Refresh a previously generated chat sidecar when its GGUF header identifies a
/// decision or speech model. Preserve authored metadata and use the corrected
/// template in memory even if the cache directory is read-only.
pub(crate) fn refresh_generated_gguf_sidecar(
    dir: &Path,
    metadata: &ModelMetadata,
) -> Option<ModelMetadata> {
    let generated = metadata
        .metadata
        .get("auto_generated")
        .and_then(serde_json::Value::as_bool);
    let ExecutionTemplate::Gguf { model_file, .. } = &metadata.execution_template else {
        return None;
    };
    if generated != Some(true) {
        return None;
    }
    let info = read_gguf_metadata(&dir.join(model_file)).ok().flatten()?;
    let mut refreshed = metadata.clone();
    if info.decision_marked {
        refreshed.execution_template = ExecutionTemplate::Decision(
            xybrid_core::execution::template::DecisionTemplate::new(model_file.clone()),
        );
        refreshed
            .metadata
            .insert("task".into(), serde_json::json!("decision"));
    } else if info.transcribe_asr() {
        set_transcribe_template(&mut refreshed, model_file);
    } else {
        return None;
    }
    if let Err(error) = replace_metadata(dir, &refreshed) {
        log::warn!(
            target: "xybrid_sdk",
            "Could not rewrite the generated model_metadata.json in {}: {}",
            dir.display(),
            error
        );
    }
    Some(refreshed)
}

/// Fill in a missing chat architecture from the GGUF header for tool-call
/// tracing. Leave the sidecar on disk unchanged.
pub(crate) fn name_gguf_architecture(dir: &Path, metadata: &mut ModelMetadata) {
    let (ExecutionTemplate::Gguf { model_file, .. }
    | ExecutionTemplate::VisionLanguage { model_file, .. }) = &metadata.execution_template
    else {
        return;
    };
    // Generated metadata uses "unknown" when it couldn't read the header.
    if metadata
        .metadata
        .get("architecture")
        .and_then(|v| v.as_str())
        .is_some_and(|name| !name.is_empty() && name != "unknown")
    {
        return;
    }
    let architecture = read_gguf_metadata(&dir.join(model_file))
        .ok()
        .flatten()
        .and_then(|info| info.architecture);
    if let Some(architecture) = architecture {
        metadata.metadata.insert(
            "architecture".to_string(),
            serde_json::Value::String(architecture),
        );
    }
}

/// Replaces `model_metadata.json` with a new file. Writing through the old
/// one would also change a cache snapshot it is hard-linked to.
fn replace_metadata(dir: &Path, metadata: &ModelMetadata) -> std::io::Result<()> {
    let json = serde_json::to_string_pretty(metadata)?;
    let staged = dir.join(format!(".model_metadata.json.{}.tmp", uuid::Uuid::new_v4()));
    std::fs::write(&staged, json)
        .and_then(|()| std::fs::rename(&staged, dir.join("model_metadata.json")))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&staged);
        })
}

/// Sanitize a name to lowercase kebab-case for use as a model_id.
/// Strips non-alphanumeric characters (except hyphens), replaces spaces and underscores with hyphens.
fn sanitize_model_id(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '.' {
                c.to_ascii_lowercase()
            } else if c == ' ' || c == '_' {
                '-'
            } else {
                // skip non-alphanumeric characters
                '\0'
            }
        })
        .filter(|&c| c != '\0')
        .collect::<String>()
        // Collapse multiple consecutive hyphens
        .split('-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

/// List all non-hidden files in a directory, excluding README.md and model_metadata.json.
/// Public wrapper for use by CLI commands.
pub fn list_model_files_pub(dir: &Path) -> Vec<String> {
    list_model_files(dir)
}

/// List all non-hidden files in a directory, excluding README.md and model_metadata.json.
fn list_model_files(dir: &Path) -> Vec<String> {
    let mut files = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            // Skip hidden files, README.md, and model_metadata.json
            if name.starts_with('.') || name == "README.md" || name == "model_metadata.json" {
                continue;
            }
            if entry.path().is_file() || entry.path().is_symlink() {
                files.push(name);
            }
        }
    }
    files.sort();
    files
}

/// Generate `ModelMetadata` for a standalone GGUF file on disk.
///
/// Reads the GGUF binary header to extract architecture and context length,
/// then returns a ready-to-use `ModelMetadata` without writing anything to disk.
/// The context window is the model's native context capped at 4,096 tokens;
/// the native value is kept as `metadata.max_context_length`.
/// This enables `--model-file ./path/to/model.gguf` workflows.
pub fn generate_metadata_for_gguf_file(gguf_path: &Path) -> SdkResult<ModelMetadata> {
    if !gguf_path.exists() {
        return Err(SdkError::load(format!(
            "GGUF file not found: {}",
            gguf_path.display()
        )));
    }

    let filename = gguf_path
        .file_name()
        .and_then(|f| f.to_str())
        .ok_or_else(|| SdkError::load("Invalid GGUF file path"))?
        .to_string();

    let model_id = filename
        .trim_end_matches(".gguf")
        .to_lowercase()
        .replace(' ', "-");

    let gguf_info = read_gguf_metadata(gguf_path)?;

    let file_info = ModelFileInfo {
        filename: filename.clone(),
        format: ModelFormat::Gguf,
        size_bytes: std::fs::metadata(gguf_path).map(|m| m.len()).unwrap_or(0),
    };

    Ok(build_gguf_metadata(
        &model_id,
        &filename,
        &file_info,
        "text-generation",
        None,
        gguf_info.as_ref(),
    ))
}

// ============================================================================
// HuggingFace Model Card Parsing
// ============================================================================

/// Parsed information from a HuggingFace model card (README.md YAML frontmatter).
#[derive(Debug, Clone, Default)]
pub(crate) struct HfModelCard {
    /// The `pipeline_tag` field (e.g., "text-generation", "text-to-speech", "automatic-speech-recognition")
    pub pipeline_tag: Option<String>,
    /// The `library_name` field (e.g., "transformers", "onnx", "gguf")
    pub library_name: Option<String>,
    /// The `tags` field (e.g., ["gguf", "llama", "text-generation"])
    pub tags: Vec<String>,
    /// The `model_name` field
    pub model_name: Option<String>,
    /// The `language` or `languages` field
    pub languages: Vec<String>,
    /// The `license` field
    pub license: Option<String>,
}

/// Intermediate deserialization target for YAML frontmatter.
#[derive(Debug, Deserialize, Default)]
struct RawFrontmatter {
    pipeline_tag: Option<String>,
    library_name: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    model_name: Option<String>,
    #[serde(default)]
    language: LanguageField,
    license: Option<String>,
}

/// The `language` field can be a string or list of strings.
#[derive(Debug, Deserialize, Default)]
#[serde(untagged)]
enum LanguageField {
    Single(String),
    Multiple(Vec<String>),
    #[default]
    None,
}

fn parse_hf_model_card(readme_path: &Path) -> Option<HfModelCard> {
    let content = std::fs::read_to_string(readme_path).ok()?;

    // Extract YAML frontmatter between --- delimiters
    let frontmatter = extract_yaml_frontmatter(&content)?;

    let raw: RawFrontmatter = serde_yaml::from_str(&frontmatter)
        .map_err(|e| {
            log::debug!(target: "xybrid_sdk", "Failed to parse model card YAML: {}", e);
            e
        })
        .ok()?;

    let languages = match raw.language {
        LanguageField::Single(s) => vec![s],
        LanguageField::Multiple(v) => v,
        LanguageField::None => Vec::new(),
    };

    Some(HfModelCard {
        pipeline_tag: raw.pipeline_tag,
        library_name: raw.library_name,
        tags: raw.tags,
        model_name: raw.model_name,
        languages,
        license: raw.license,
    })
}

fn extract_yaml_frontmatter(content: &str) -> Option<String> {
    let trimmed = content.trim_start();
    if !trimmed.starts_with("---") {
        return None;
    }

    // Find the closing ---
    let after_first = &trimmed[3..];
    let end_pos = after_first.find("\n---")?;
    Some(after_first[..end_pos].to_string())
}

// ============================================================================
// Model File Detection
// ============================================================================

/// Detected model file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelFormat {
    Onnx,
    Gguf,
    SafeTensors,
    TfLite,
    LiteRtLm,
}

/// Information about a detected model file.
#[derive(Debug, Clone)]
pub(crate) struct ModelFileInfo {
    pub filename: String,
    pub format: ModelFormat,
    pub size_bytes: u64,
}

/// Find the model files in `dir`, best candidate first.
///
/// Looks at the top level of `dir`. Only when no model is there does it look
/// for GGUF files in subdirectories, where some Hugging Face repositories keep
/// one folder per quantization; those are named by their path below `dir`.
fn detect_model_files(dir: &Path) -> Vec<ModelFileInfo> {
    let mut files = detect_top_level_model_files(dir);
    let has_model = files
        .iter()
        .any(|file| file.format != ModelFormat::Gguf || !is_gguf_companion(&file.filename));
    if !has_model {
        files.extend(
            list_snapshot_files(dir)
                .into_iter()
                .filter(|path| {
                    path.contains('/')
                        && path.ends_with(".gguf")
                        // Other cached revisions live in hidden directories.
                        && !path.split('/').any(|component| component.starts_with('.'))
                })
                .filter_map(|filename| {
                    let metadata = std::fs::metadata(dir.join(&filename)).ok()?;
                    metadata.is_file().then_some(ModelFileInfo {
                        filename,
                        format: ModelFormat::Gguf,
                        size_bytes: metadata.len(),
                    })
                }),
        );
    }
    sort_model_files(&mut files);
    files
}

/// Recursively list the files under `dir` as repo-relative paths (POSIX
/// separators), sorted for determinism.
///
/// Symlink entries are listed even when their target is missing, so callers
/// can distinguish "snapshot has this file" (entry present) from "the file's
/// payload is actually readable" (see the completeness check in
/// `cache::hf_shared::select_snapshot_files`).
pub(crate) fn list_snapshot_files(dir: &Path) -> Vec<String> {
    fn walk(dir: &Path, prefix: &str, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name().to_string_lossy().into_owned();
            let relative = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}/{name}")
            };
            if file_type.is_dir() {
                walk(&entry.path(), &relative, out);
            } else if file_type.is_file() || file_type.is_symlink() {
                out.push(relative);
            }
        }
    }

    let mut files = Vec::new();
    walk(dir, "", &mut files);
    files
}

fn detect_top_level_model_files(dir: &Path) -> Vec<ModelFileInfo> {
    let mut files = Vec::new();

    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return files,
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            // Also follow symlinks
            if path.is_symlink() {
                if let Ok(target) = std::fs::metadata(&path) {
                    if !target.is_file() {
                        continue;
                    }
                } else {
                    continue;
                }
            } else {
                continue;
            }
        }

        let filename = entry.file_name().to_string_lossy().to_string();
        let format = match filename.rsplit('.').next() {
            Some("onnx") => ModelFormat::Onnx,
            Some("gguf") => ModelFormat::Gguf,
            Some("safetensors") => ModelFormat::SafeTensors,
            Some("tflite") => ModelFormat::TfLite,
            Some("litertlm") => ModelFormat::LiteRtLm,
            _ => continue,
        };

        let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);

        files.push(ModelFileInfo {
            filename,
            format,
            size_bytes,
        });
    }

    files
}

/// Sort GGUF files by quantization preference (Q4_K_M first), others by size descending.
///
/// Equal preference falls back to the name, which puts the first part of a
/// split model, the one llama.cpp loads from, ahead of the others.
fn sort_model_files(files: &mut [ModelFileInfo]) {
    // This ensures auto-generation picks the best edge-friendly variant, not the largest.
    const GGUF_QUANT_PREFERENCE: &[&str] = &[
        "Q4_K_M", "Q4_K_S", "Q4_0", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q1_0", "F16", "BF16",
        "F32",
    ];

    files.sort_by(|a, b| {
        // GGUF files: sort by quantization preference
        if a.format == ModelFormat::Gguf && b.format == ModelFormat::Gguf {
            let rank_a = GGUF_QUANT_PREFERENCE
                .iter()
                .position(|q| a.filename.to_uppercase().contains(q))
                .unwrap_or(usize::MAX);
            let rank_b = GGUF_QUANT_PREFERENCE
                .iter()
                .position(|q| b.filename.to_uppercase().contains(q))
                .unwrap_or(usize::MAX);
            rank_a
                .cmp(&rank_b)
                .then_with(|| a.filename.cmp(&b.filename))
        } else {
            // Non-GGUF: sort by size descending (largest first)
            b.size_bytes.cmp(&a.size_bytes)
        }
    });
}

/// Lists every detected part of a split GGUF in `files`, not only the first.
fn list_split_model_parts(metadata: &mut ModelMetadata, model_files: &[ModelFileInfo]) {
    let Some(first) = metadata
        .files
        .first()
        .filter(|file| file.ends_with(".gguf"))
    else {
        return;
    };
    let other_parts: Vec<String> = gguf_model_parts(first)
        .into_iter()
        .filter(|part| {
            !metadata.files.contains(part) && model_files.iter().any(|file| file.filename == *part)
        })
        .collect();
    metadata.files.splice(1..1, other_parts);
}

// ============================================================================
// GGUF Metadata Reading
// ============================================================================

/// Extracted metadata from a GGUF file header.
#[derive(Debug, Clone, Default)]
pub(crate) struct GgufInfo {
    /// The model architecture (e.g., "llama", "qwen2", "gemma")
    pub architecture: Option<String>,
    /// The model name from GGUF metadata
    pub model_name: Option<String>,
    /// Context length from GGUF metadata
    pub context_length: Option<u64>,
    /// Number of parameters (if available)
    pub parameter_count: Option<u64>,
    /// Quantization type inferred from filename
    pub quantization: Option<String>,
    pub projector_type: Option<String>,
    pub image_size: Option<u64>,
    pub patch_size: Option<u64>,
    /// A named decision template or decision calibration metadata is present,
    /// and the decision type is not one that also generates text.
    pub decision_marked: bool,
}

impl GgufInfo {
    // These are the two speech architectures exercised by the integration spike.
    // Other families can opt in through an explicit TranscribeCpp sidecar.
    fn transcribe_asr(&self) -> bool {
        matches!(
            self.architecture.as_deref(),
            Some("parakeet" | "moonshine_streaming")
        )
    }
}

fn set_transcribe_template(metadata: &mut ModelMetadata, model_file: &str) {
    metadata.execution_template = ExecutionTemplate::TranscribeCpp {
        model_file: model_file.into(),
    };
    metadata
        .metadata
        .insert("backend".into(), serde_json::json!("transcribecpp"));
    metadata
        .metadata
        .insert("task".into(), serde_json::json!("speech-recognition"));
    metadata.metadata.remove("context_length");
    metadata.metadata.remove("max_context_length");
}

fn is_vision_projector_filename(filename: &str) -> bool {
    filename.to_ascii_lowercase().contains("mmproj")
}

// GGUF value types
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

fn read_gguf_metadata(path: &Path) -> SdkResult<Option<GgufInfo>> {
    read_gguf_metadata_inner(path).transpose()
}

// Unknown/corrupt formats retain the existing best-effort fallback. An
// explicit inspection limit is an error: partial classification is unsafe.
fn read_gguf_metadata_inner(path: &Path) -> Option<SdkResult<GgufInfo>> {
    let file = std::fs::File::open(path)
        .map_err(|e| {
            log::debug!(target: "xybrid_sdk", "Failed to open GGUF file: {}", e);
            e
        })
        .ok()?;

    let mut reader = std::io::BufReader::new(file);
    let mut info = GgufInfo::default();

    // Read magic number (4 bytes: "GGUF")
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).ok()?;
    if &magic != b"GGUF" {
        log::debug!(target: "xybrid_sdk", "Not a GGUF file: invalid magic");
        return None;
    }

    // Read version (u32 LE)
    let version = read_u32_le(&mut reader)?;
    if !(2..=3).contains(&version) {
        log::debug!(target: "xybrid_sdk", "Unsupported GGUF version: {}", version);
        return None;
    }

    // Read tensor count and metadata KV count
    let _tensor_count = if version >= 3 {
        read_u64_le(&mut reader)?
    } else {
        read_u32_le(&mut reader)? as u64
    };

    let metadata_kv_count = if version >= 3 {
        read_u64_le(&mut reader)?
    } else {
        read_u32_le(&mut reader)? as u64
    };

    // Match the decision native wrapper's metadata-copy bound: a header this
    // large is refused rather than classified from a prefix.
    if metadata_kv_count > 65_536 {
        return Some(Err(SdkError::MetadataInvalid(
            "GGUF metadata entry count exceeds the inspection limit".into(),
        )));
    }

    let mut vision_projector_type = None;
    let mut decision_marker = false;
    let mut generates_text = false;

    // A decision marker usually follows the architecture and context keys, so
    // read every declared entry instead of stopping at the first useful ones.
    // An entry this reader cannot parse or skip (a truncated file, a value
    // type newer than it knows) ends the scan and classifies from what was
    // read: that keeps such a chat model loading. Should a decision marker
    // hide behind it, the native chat loader still refuses the artifact.
    for _ in 0..metadata_kv_count {
        let key = match read_gguf_string(&mut reader) {
            Some(k) => k,
            None => break,
        };
        let value_type = match read_u32_le(&mut reader) {
            Some(v) => v,
            None => break,
        };

        // We only care about specific keys
        match key.as_str() {
            k if xybrid_core::execution::decision::is_decision_metadata_key(k) => {
                decision_marker = true;
                // A marker whose value cannot be read or skipped still marks
                // the file. End the scan and keep it: the decision runtime
                // then refuses the artifact for what it is, where a chat
                // sidecar would only fail later in the chat loader.
                if xybrid_core::execution::decision::is_decision_type_key(k)
                    && value_type == GGUF_TYPE_STRING
                {
                    let Some(kind) = read_gguf_string(&mut reader) else {
                        break;
                    };
                    generates_text |=
                        xybrid_core::execution::decision::decision_type_generates_text(&kind);
                } else if !skip_gguf_value(&mut reader, value_type) {
                    break;
                }
            }
            "general.architecture" => {
                if value_type == GGUF_TYPE_STRING {
                    info.architecture = read_gguf_string(&mut reader);
                } else {
                    skip_gguf_value(&mut reader, value_type);
                }
            }
            "general.name" => {
                if value_type == GGUF_TYPE_STRING {
                    info.model_name = read_gguf_string(&mut reader);
                } else {
                    skip_gguf_value(&mut reader, value_type);
                }
            }
            "clip.projector_type" => {
                if value_type == GGUF_TYPE_STRING {
                    info.projector_type = read_gguf_string(&mut reader);
                } else {
                    skip_gguf_value(&mut reader, value_type);
                }
            }
            // Projectors converted for mixed modalities (LiquidAI's LFM3-VL
            // mmproj among them) name the vision projector here instead.
            // llama.cpp reads it only when the default key is absent.
            "clip.vision.projector_type" => {
                if value_type == GGUF_TYPE_STRING {
                    vision_projector_type = read_gguf_string(&mut reader);
                } else {
                    skip_gguf_value(&mut reader, value_type);
                }
            }
            "clip.vision.image_size" => {
                info.image_size = read_gguf_uint_value(&mut reader, value_type);
            }
            "clip.vision.patch_size" => {
                info.patch_size = read_gguf_uint_value(&mut reader, value_type);
            }
            k if k.ends_with(".context_length") => {
                info.context_length = read_gguf_uint_value(&mut reader, value_type);
            }
            _ => {
                // Skip values we don't need
                if !skip_gguf_value(&mut reader, value_type) {
                    break;
                }
            }
        }

        // Decision markers commonly appear after architecture/context keys.
        // Scan the whole header before classifying the execution protocol.
    }

    // A decision type that also generates text stays a chat model, as it was
    // before decision models existed. The native chat loader has the same rule.
    info.decision_marked = decision_marker && !generates_text;

    if info.projector_type.is_none() {
        info.projector_type = vision_projector_type;
    }

    // Infer quantization from filename
    let filename = path.file_name().and_then(|f| f.to_str()).unwrap_or("");
    info.quantization = infer_quantization_from_filename(filename);

    log::debug!(target: "xybrid_sdk", "GGUF metadata: {:?}", info);
    Some(Ok(info))
}

fn infer_quantization_from_filename(filename: &str) -> Option<String> {
    let lower = filename.to_lowercase();
    // Common GGUF quantization patterns
    for q in &[
        "q1_0", "q2_k", "q3_k_s", "q3_k_m", "q3_k_l", "q4_0", "q4_1", "q4_k_s", "q4_k_m", "q5_0",
        "q5_1", "q5_k_s", "q5_k_m", "q6_k", "q8_0", "f16", "f32",
    ] {
        if lower.contains(q) {
            return Some(q.to_uppercase());
        }
    }
    None
}

// GGUF binary reading helpers

fn read_u32_le<R: Read>(reader: &mut R) -> Option<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf).ok()?;
    Some(u32::from_le_bytes(buf))
}

fn read_u64_le<R: Read>(reader: &mut R) -> Option<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf).ok()?;
    Some(u64::from_le_bytes(buf))
}

fn read_gguf_string<R: Read>(reader: &mut R) -> Option<String> {
    let len = usize::try_from(read_u64_le(reader)?).ok()?;
    if len > 1_000_000 {
        return None; // Sanity limit
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).ok()?;
    String::from_utf8(buf).ok()
}

fn read_gguf_uint_value<R: Read + Seek>(reader: &mut R, value_type: u32) -> Option<u64> {
    match value_type {
        GGUF_TYPE_UINT8 => {
            let mut buf = [0u8; 1];
            reader.read_exact(&mut buf).ok()?;
            Some(buf[0] as u64)
        }
        GGUF_TYPE_UINT16 => {
            let mut buf = [0u8; 2];
            reader.read_exact(&mut buf).ok()?;
            Some(u16::from_le_bytes(buf) as u64)
        }
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 => Some(read_u32_le(reader)? as u64),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 => read_u64_le(reader),
        _ => {
            skip_gguf_value(reader, value_type);
            None
        }
    }
}

/// Byte width of a GGUF value type whose values all have the same size.
fn gguf_fixed_width(value_type: u32) -> Option<u64> {
    match value_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

/// Move `bytes` forward. A buffered reader keeps its buffer when the target
/// is inside it.
fn skip_gguf_bytes<R: Seek>(reader: &mut R, bytes: u64) -> bool {
    i64::try_from(bytes).is_ok_and(|bytes| reader.seek_relative(bytes).is_ok())
}

/// Skip a GGUF value of the given type. Returns false if the reader is at EOF or corrupted.
fn skip_gguf_value<R: Read + Seek>(reader: &mut R, value_type: u32) -> bool {
    if let Some(width) = gguf_fixed_width(value_type) {
        return skip_gguf_bytes(reader, width);
    }
    match value_type {
        GGUF_TYPE_STRING => read_u64_le(reader).is_some_and(|len| skip_gguf_bytes(reader, len)),
        GGUF_TYPE_ARRAY => {
            // Array: element_type (u32) + count (u64) + elements
            let Some(elem_type) = read_u32_le(reader) else {
                return false;
            };
            let Some(count) = read_u64_le(reader) else {
                return false;
            };
            // Fixed-width elements are skipped in one seek. A seek per
            // element that leaves the reader's buffer discards it, and the
            // next one finds it empty again: every element became a system
            // call, over 500,000 of them for the scores and token types of a
            // 262,144-entry vocabulary.
            if let Some(width) = gguf_fixed_width(elem_type) {
                return count
                    .checked_mul(width)
                    .is_some_and(|bytes| skip_gguf_bytes(reader, bytes));
            }
            // Returning success after skipping only part of an array loses
            // header alignment and can hide a later decision marker.
            // GGUF arrays cannot nest, and the bound covers modern vocabularies.
            if count > 1_000_000 || elem_type == GGUF_TYPE_ARRAY {
                return false;
            }
            (0..count).all(|_| skip_gguf_value(reader, elem_type))
        }
        _ => false,
    }
}

// ============================================================================
// Supporting File Inspection
// ============================================================================

/// Information extracted from supporting files in a model directory.
#[derive(Debug, Clone, Default)]
pub(crate) struct SupportingFileInfo {
    /// Tokenizer type detected from tokenizer.json `model.type` field
    pub tokenizer_type: Option<String>,
    /// Vocabulary size from tokenizer.json
    pub vocab_size: Option<usize>,
    /// Hidden size from config.json
    pub hidden_size: Option<u64>,
    /// Number of labels from config.json
    pub num_labels: Option<u64>,
    /// Vocab size from config.json (may differ from tokenizer.json)
    pub config_vocab_size: Option<u64>,
    /// Max position embeddings from config.json
    pub max_position_embeddings: Option<u64>,
    /// Model type from config.json (e.g., "bert", "gpt2", "whisper")
    pub model_type: Option<String>,
    /// Image normalization mean from config.json or preprocessor_config.json
    pub image_mean: Option<Vec<f64>>,
    /// Image normalization std from config.json or preprocessor_config.json
    pub image_std: Option<Vec<f64>>,
    /// Image size from preprocessor_config.json
    pub image_size: Option<u64>,
    /// Whether normalization is enabled from preprocessor_config.json
    pub do_normalize: Option<bool>,
    /// Detected supporting files by name
    pub has_tokens_txt: bool,
    pub has_voices_bin: bool,
    pub has_npz_files: bool,
    pub has_vocab_json: bool,
    pub has_vocab_txt: bool,
    pub has_tokenizer_json: bool,
}

/// Inspect supporting files (tokenizer.json, config.json, preprocessor_config.json, etc.)
/// in a model directory and extract structured information.
///
/// All file reads are best-effort: missing files result in None fields, never errors.
pub(crate) fn inspect_supporting_files(dir: &Path) -> SupportingFileInfo {
    let mut info = SupportingFileInfo {
        has_tokens_txt: dir.join("tokens.txt").exists(),
        has_voices_bin: dir.join("voices.bin").exists(),
        has_vocab_json: dir.join("vocab.json").exists(),
        has_vocab_txt: dir.join("vocab.txt").exists(),
        has_tokenizer_json: dir.join("tokenizer.json").exists(),
        ..Default::default()
    };

    // Check for any .npz files
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Some(ext) = entry.path().extension() {
                if ext == "npz" {
                    info.has_npz_files = true;
                    break;
                }
            }
        }
    }

    // Parse tokenizer.json
    if let Some(tokenizer_val) = read_json_file(&dir.join("tokenizer.json")) {
        // Detect tokenizer type from model.type
        if let Some(model_type) = tokenizer_val
            .get("model")
            .and_then(|m| m.get("type"))
            .and_then(|t| t.as_str())
        {
            info.tokenizer_type = Some(model_type.to_string());
        }

        // Extract vocab size from model.vocab length
        let vocab_len = tokenizer_val
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| {
                if let Some(obj) = v.as_object() {
                    Some(obj.len())
                } else {
                    v.as_array().map(|arr| arr.len())
                }
            });

        if let Some(len) = vocab_len.filter(|&l| l > 0) {
            info.vocab_size = Some(len);
        } else if let Some(added) = tokenizer_val.get("added_tokens").and_then(|a| a.as_array()) {
            if !added.is_empty() {
                info.vocab_size = Some(added.len());
            }
        }
    }

    // Parse config.json
    if let Some(config_val) = read_json_file(&dir.join("config.json")) {
        info.hidden_size = config_val.get("hidden_size").and_then(|v| v.as_u64());
        info.num_labels = config_val.get("num_labels").and_then(|v| v.as_u64());
        info.config_vocab_size = config_val.get("vocab_size").and_then(|v| v.as_u64());
        info.max_position_embeddings = config_val
            .get("max_position_embeddings")
            .and_then(|v| v.as_u64());
        info.model_type = config_val
            .get("model_type")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        // Image mean/std can be in config.json for some vision models
        if let Some(mean) = extract_f64_array(&config_val, "image_mean") {
            info.image_mean = Some(mean);
        }
        if let Some(std_val) = extract_f64_array(&config_val, "image_std") {
            info.image_std = Some(std_val);
        }
    }

    // Parse preprocessor_config.json
    if let Some(preproc_val) = read_json_file(&dir.join("preprocessor_config.json")) {
        // Image size: can be a direct number, or nested in size.height/size.width
        if info.image_size.is_none() {
            if let Some(size) = preproc_val.get("image_size").and_then(|v| v.as_u64()) {
                info.image_size = Some(size);
            } else if let Some(size_obj) = preproc_val.get("size").and_then(|v| v.as_object()) {
                // Try height or shortest_edge
                if let Some(h) = size_obj.get("height").and_then(|v| v.as_u64()) {
                    info.image_size = Some(h);
                } else if let Some(se) = size_obj.get("shortest_edge").and_then(|v| v.as_u64()) {
                    info.image_size = Some(se);
                }
            }
        }

        info.do_normalize = preproc_val.get("do_normalize").and_then(|v| v.as_bool());

        // Image mean/std from preprocessor_config override config.json values
        if let Some(mean) = extract_f64_array(&preproc_val, "image_mean") {
            info.image_mean = Some(mean);
        }
        if let Some(std_val) = extract_f64_array(&preproc_val, "image_std") {
            info.image_std = Some(std_val);
        }
    }

    info
}

/// Read a JSON file and return it as a serde_json::Value. Returns None on any error.
fn read_json_file(path: &Path) -> Option<serde_json::Value> {
    let content = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&content).ok()
}

/// Extract an array of f64 values from a JSON object by key.
fn extract_f64_array(val: &serde_json::Value, key: &str) -> Option<Vec<f64>> {
    val.get(key)?
        .as_array()?
        .iter()
        .map(|v| v.as_f64())
        .collect()
}

// ============================================================================
// ONNX Model Inspection
// ============================================================================

/// Extracted information from an ONNX model's input/output tensors.
#[derive(Debug, Clone, Default)]
pub(crate) struct OnnxInfo {
    /// Input tensor names and their shapes (negative dims = dynamic)
    pub inputs: Vec<TensorInfo>,
    /// Output tensor names and their shapes
    pub outputs: Vec<TensorInfo>,
}

/// Information about a single tensor.
#[derive(Debug, Clone)]
pub(crate) struct TensorInfo {
    pub name: String,
    pub shape: Vec<i64>,
    pub dtype: String,
}

/// Inspect an ONNX model to extract input/output tensor information.
///
/// Loads the ONNX file via ORT Session and extracts tensor names, shapes, and element types.
/// Requires the `onnx-inspect` feature flag.
#[cfg(feature = "onnx-inspect")]
fn inspect_onnx_model(path: &Path) -> Option<OnnxInfo> {
    use ort::session::Session;
    use xybrid_core::runtime_adapter::onnx::ensure_onnx_runtime;

    let session = ensure_onnx_runtime()
        .map_err(|e| e.to_string())
        .and_then(|()| {
            Session::builder()
                .and_then(|b| b.commit_from_file(path))
                .map_err(|e| e.to_string())
        });
    let session = match session {
        Ok(s) => s,
        Err(e) => {
            log::warn!(
                target: "xybrid_sdk",
                "Failed to load ONNX model at {}: {}",
                path.display(),
                e
            );
            return None;
        }
    };

    let inputs = session
        .inputs()
        .iter()
        .map(|input| {
            let shape = input
                .dtype()
                .tensor_shape()
                .map(|s| s.to_vec())
                .unwrap_or_default();

            let dtype = input
                .dtype()
                .tensor_type()
                .map(|t| format!("{:?}", t))
                .unwrap_or_else(|| "unknown".to_string());

            TensorInfo {
                name: input.name().to_string(),
                shape,
                dtype,
            }
        })
        .collect();

    let outputs = session
        .outputs()
        .iter()
        .map(|output| {
            let shape = output
                .dtype()
                .tensor_shape()
                .map(|s| s.to_vec())
                .unwrap_or_default();

            let dtype = output
                .dtype()
                .tensor_type()
                .map(|t| format!("{:?}", t))
                .unwrap_or_else(|| "unknown".to_string());

            TensorInfo {
                name: output.name().to_string(),
                shape,
                dtype,
            }
        })
        .collect();

    Some(OnnxInfo { inputs, outputs })
}

/// Inspect an ONNX model to extract input/output tensor information.
///
/// Without the `onnx-inspect` feature, returns None and falls back to
/// task-based inference from the HF model card.
#[cfg(not(feature = "onnx-inspect"))]
fn inspect_onnx_model(_path: &Path) -> Option<OnnxInfo> {
    log::debug!(
        target: "xybrid_sdk",
        "ONNX tensor inspection not available (enable 'onnx-inspect' feature). \
         Using task-based inference from model card instead."
    );
    None
}

// ============================================================================
// Metadata Construction
// ============================================================================

fn build_metadata(
    model_id: &str,
    model_files: &[ModelFileInfo],
    card: Option<&HfModelCard>,
    gguf_info: Option<&GgufInfo>,
    onnx_info: Option<&OnnxInfo>,
    supporting_files: &SupportingFileInfo,
    task_inference: Option<&TaskInference>,
    all_files: &[String],
    cache_dir: &Path,
) -> ModelMetadata {
    let primary = model_files
        .iter()
        .find(|file| file.format != ModelFormat::Gguf || !is_gguf_companion(&file.filename))
        .unwrap_or(&model_files[0]);

    // Determine task: prefer task inference, then model card, then tags
    let task = task_inference
        .map(|ti| ti.task.clone())
        .or_else(|| card.and_then(|c| c.pipeline_tag.clone()))
        .or_else(|| infer_task_from_tags(card))
        .unwrap_or_else(|| "unknown".to_string());

    match primary.format {
        ModelFormat::Gguf
            if gguf_info.is_some_and(|info| info.decision_marked || info.transcribe_asr()) =>
        {
            // Decision and speech checkpoints each use a single model file.
            build_gguf_metadata(model_id, model_id, primary, &task, card, gguf_info)
        }
        ModelFormat::Gguf => model_files
            .iter()
            .find(|file| {
                file.format == ModelFormat::Gguf && is_vision_projector_filename(&file.filename)
            })
            .and_then(|projector| {
                read_gguf_metadata(&cache_dir.join(&projector.filename))
                    .ok()
                    .flatten()
                    .filter(|info| {
                        matches!(
                            info.projector_type.as_deref(),
                            Some("qwen3vl_merger" | "lfm3vl")
                        )
                    })
                    .map(|info| (projector, info))
            })
            .map_or_else(
                || build_gguf_metadata(model_id, model_id, primary, &task, card, gguf_info),
                |(projector, projector_info)| match projector_info.projector_type.as_deref() {
                    Some("lfm3vl") => build_lfm3vl_metadata(
                        model_id,
                        primary,
                        projector,
                        gguf_info,
                        &projector_info,
                    ),
                    _ => build_qwen3vl_metadata(
                        model_id,
                        primary,
                        projector,
                        gguf_info,
                        &projector_info,
                    ),
                },
            ),
        ModelFormat::Onnx => build_onnx_metadata(
            model_id,
            model_id,
            primary,
            &task,
            card,
            onnx_info,
            supporting_files,
            task_inference,
            all_files,
            cache_dir,
        ),
        ModelFormat::SafeTensors => {
            build_safetensors_metadata(model_id, model_id, primary, &task, card, model_files)
        }
        ModelFormat::TfLite => build_uninspected_metadata(
            model_id,
            primary,
            &task,
            card,
            xybrid_core::execution::ExecutionTemplate::TfLite {
                model_file: primary.filename.clone(),
            },
        ),
        ModelFormat::LiteRtLm => build_uninspected_metadata(
            model_id,
            primary,
            &task,
            card,
            xybrid_core::execution::ExecutionTemplate::LiteRtLm {
                model_file: primary.filename.clone(),
                context_length: None,
            },
        ),
    }
}

fn build_uninspected_metadata(
    model_id: &str,
    primary: &ModelFileInfo,
    task: &str,
    card: Option<&HfModelCard>,
    execution_template: xybrid_core::execution::ExecutionTemplate,
) -> ModelMetadata {
    let mut metadata_map = HashMap::new();
    metadata_map.insert(
        "task".to_string(),
        serde_json::Value::String(task.to_string()),
    );
    metadata_map.insert(
        "source_repo".to_string(),
        serde_json::Value::String(model_id.to_string()),
    );
    metadata_map.insert("auto_generated".to_string(), serde_json::Value::Bool(true));

    let description = card
        .and_then(|c| c.model_name.clone())
        .unwrap_or_else(|| format!("{} (auto-generated)", model_id));

    ModelMetadata {
        model_id: model_id.to_string(),
        version: "1.0".to_string(),
        execution_template,
        preprocessing: Vec::new(),
        postprocessing: Vec::new(),
        files: vec![primary.filename.clone()],
        vision_encoder: None,
        description: Some(description),
        metadata: metadata_map,
        voices: None,
        max_chunk_chars: None,
        trim_trailing_samples: None,
    }
}

/// Metadata for a GGUF language model without a vision projector.
///
/// llama.cpp allocates the KV cache for the whole context window at load, so
/// the window is the GGUF's native context capped at 4,096 tokens, the size
/// the vision builders use. Uncapped, LFM3 1.7B (262,144 tokens) would
/// reserve about 5.9 GB of f16 KV cache. The native value is kept as
/// `max_context_length`.
fn build_gguf_metadata(
    model_id: &str,
    repo: &str,
    primary: &ModelFileInfo,
    task: &str,
    card: Option<&HfModelCard>,
    gguf_info: Option<&GgufInfo>,
) -> ModelMetadata {
    use xybrid_core::execution::ExecutionTemplate;

    const DEFAULT_CONTEXT_LENGTH: usize = 4096;

    // A declared 0 counts as unknown: llama.cpp reads `n_ctx = 0` as "use the
    // training context", the allocation this cap exists to avoid.
    let max_context_length = gguf_info
        .and_then(|g| g.context_length)
        .filter(|&tokens| tokens > 0)
        .and_then(|tokens| usize::try_from(tokens).ok());
    let context_length = max_context_length.map_or(DEFAULT_CONTEXT_LENGTH, |native| {
        native.min(DEFAULT_CONTEXT_LENGTH)
    });

    let architecture = gguf_info
        .and_then(|g| g.architecture.clone())
        .unwrap_or_else(|| "unknown".to_string());

    let mut metadata_map = HashMap::new();
    metadata_map.insert(
        "task".to_string(),
        serde_json::Value::String(task.to_string()),
    );
    metadata_map.insert(
        "architecture".to_string(),
        serde_json::Value::String(architecture.clone()),
    );
    metadata_map.insert(
        "backend".to_string(),
        serde_json::Value::String("llamacpp".to_string()),
    );
    metadata_map.insert(
        "context_length".to_string(),
        serde_json::json!(context_length),
    );
    if let Some(max_context_length) = max_context_length {
        metadata_map.insert(
            "max_context_length".to_string(),
            serde_json::json!(max_context_length),
        );
    }
    metadata_map.insert(
        "source_repo".to_string(),
        serde_json::Value::String(repo.to_string()),
    );
    metadata_map.insert("auto_generated".to_string(), serde_json::Value::Bool(true));

    if let Some(q) = gguf_info.and_then(|g| g.quantization.clone()) {
        metadata_map.insert("quantization".to_string(), serde_json::Value::String(q));
    }

    if let Some(card) = card {
        if !card.languages.is_empty() {
            metadata_map.insert("languages".to_string(), serde_json::json!(card.languages));
        }
        if let Some(license) = &card.license {
            metadata_map.insert(
                "license".to_string(),
                serde_json::Value::String(license.clone()),
            );
        }
    }

    let description = gguf_info
        .and_then(|g| g.model_name.clone())
        .or_else(|| card.and_then(|c| c.model_name.clone()))
        .unwrap_or_else(|| format!("{} (auto-generated from {})", model_id, repo));

    let decision_marked = gguf_info.is_some_and(|info| info.decision_marked);
    if decision_marked {
        metadata_map.insert("task".to_string(), serde_json::json!("decision"));
    }
    let mut metadata = ModelMetadata {
        model_id: model_id.to_string(),
        version: "1.0".to_string(),
        execution_template: if decision_marked {
            ExecutionTemplate::Decision(xybrid_core::execution::template::DecisionTemplate::new(
                primary.filename.clone(),
            ))
        } else {
            ExecutionTemplate::Gguf {
                model_file: primary.filename.clone(),
                chat_template: None,
                context_length,
                generation_params: None,
            }
        },
        preprocessing: Vec::new(),
        postprocessing: Vec::new(),
        files: vec![primary.filename.clone()],
        vision_encoder: None,
        description: Some(description),
        metadata: metadata_map,
        voices: None,
        max_chunk_chars: None,
        trim_trailing_samples: None,
    };
    if !decision_marked && gguf_info.is_some_and(GgufInfo::transcribe_asr) {
        set_transcribe_template(&mut metadata, &primary.filename);
    }
    metadata
}

fn build_qwen3vl_metadata(
    model_id: &str,
    primary: &ModelFileInfo,
    projector: &ModelFileInfo,
    gguf_info: Option<&GgufInfo>,
    projector_info: &GgufInfo,
) -> ModelMetadata {
    const DEFAULT_CONTEXT_LENGTH: usize = 4096;
    // Qwen3VL reasons by default, and its think channel shares the answer budget.
    // 3584 is a ceiling, not a target: non-thinking variants stop at EOS long
    // before it, and it leaves 512 tokens of prompt headroom in the 4096-token
    // operational context.
    const QWEN3VL_DEFAULT_MAX_TOKENS: usize = 3584;

    let max_context_length = gguf_info
        .and_then(|info| info.context_length)
        .and_then(|value| usize::try_from(value).ok());
    let context_length = DEFAULT_CONTEXT_LENGTH;
    let image_size = projector_info
        .image_size
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(768);
    let patch_size = projector_info
        .patch_size
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(16);
    let architecture = gguf_info
        .and_then(|info| info.architecture.clone())
        .unwrap_or_else(|| "unknown".to_string());
    let quantization = gguf_info
        .and_then(|info| info.quantization.clone())
        .unwrap_or_else(|| "unknown".to_string());

    let mut metadata = HashMap::new();
    metadata.insert(
        "task".to_string(),
        serde_json::Value::String("vlm".to_string()),
    );
    metadata.insert(
        "architecture".to_string(),
        serde_json::Value::String(architecture),
    );
    metadata.insert(
        "vision_architecture".to_string(),
        serde_json::Value::String("qwen3vl_merger".to_string()),
    );
    metadata.insert(
        "backend".to_string(),
        serde_json::Value::String("llamacpp".to_string()),
    );
    metadata.insert(
        "context_length".to_string(),
        serde_json::json!(context_length),
    );
    if let Some(max_context_length) = max_context_length {
        metadata.insert(
            "max_context_length".to_string(),
            serde_json::json!(max_context_length),
        );
    }
    metadata.insert(
        "quantization".to_string(),
        serde_json::Value::String(quantization),
    );
    metadata.insert("auto_generated".to_string(), serde_json::Value::Bool(true));

    ModelMetadata {
        model_id: model_id.to_string(),
        version: "1.0".to_string(),
        execution_template: ExecutionTemplate::VisionLanguage {
            model_file: primary.filename.clone(),
            chat_template: None,
            context_length,
            generation_params: Some(GenerationParams {
                max_tokens: Some(QWEN3VL_DEFAULT_MAX_TOKENS),
                ..Default::default()
            }),
        },
        preprocessing: Vec::new(),
        postprocessing: Vec::new(),
        files: vec![primary.filename.clone(), projector.filename.clone()],
        vision_encoder: Some(VisionEncoderConfig {
            file: projector.filename.clone(),
            preprocessing_preset: VisionPreprocessingPreset::SigLip,
            image_size,
            patch_size: Some(patch_size),
            max_image_tokens: None,
        }),
        description: Some(format!("{} (auto-generated Qwen3VL GGUF)", model_id)),
        metadata,
        voices: None,
        max_chunk_chars: None,
        trim_trailing_samples: None,
    }
}

/// Metadata for a GGUF language model paired with an LFM3-VL projector
/// (`lfm3vl`).
///
/// The projector reads images at native resolution, up to 4,096 tokens each,
/// so one photo would fill the 4,096-token operational context. The image
/// budget is capped at 1,024 tokens (about one megapixel). Sampling follows
/// LiquidAI's recommendation for LFM3; thinking stays off because the
/// metadata does not set `reasoning`.
fn build_lfm3vl_metadata(
    model_id: &str,
    primary: &ModelFileInfo,
    projector: &ModelFileInfo,
    gguf_info: Option<&GgufInfo>,
    projector_info: &GgufInfo,
) -> ModelMetadata {
    const DEFAULT_CONTEXT_LENGTH: usize = 4096;
    const MAX_IMAGE_TOKENS: usize = 1024;

    let max_context_length = gguf_info
        .and_then(|info| info.context_length)
        .and_then(|value| usize::try_from(value).ok());
    let image_size = projector_info
        .image_size
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(512);
    let patch_size = projector_info
        .patch_size
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(16);
    let architecture = gguf_info
        .and_then(|info| info.architecture.clone())
        .unwrap_or_else(|| "unknown".to_string());
    let quantization = gguf_info
        .and_then(|info| info.quantization.clone())
        .unwrap_or_else(|| "unknown".to_string());

    let mut metadata = HashMap::new();
    metadata.insert(
        "task".to_string(),
        serde_json::Value::String("vlm".to_string()),
    );
    metadata.insert(
        "architecture".to_string(),
        serde_json::Value::String(architecture),
    );
    metadata.insert(
        "vision_architecture".to_string(),
        serde_json::Value::String("lfm3vl".to_string()),
    );
    metadata.insert(
        "backend".to_string(),
        serde_json::Value::String("llamacpp".to_string()),
    );
    metadata.insert(
        "context_length".to_string(),
        serde_json::json!(DEFAULT_CONTEXT_LENGTH),
    );
    if let Some(max_context_length) = max_context_length {
        metadata.insert(
            "max_context_length".to_string(),
            serde_json::json!(max_context_length),
        );
    }
    metadata.insert(
        "quantization".to_string(),
        serde_json::Value::String(quantization),
    );
    metadata.insert("auto_generated".to_string(), serde_json::Value::Bool(true));

    ModelMetadata {
        model_id: model_id.to_string(),
        version: "1.0".to_string(),
        execution_template: ExecutionTemplate::VisionLanguage {
            model_file: primary.filename.clone(),
            chat_template: None,
            context_length: DEFAULT_CONTEXT_LENGTH,
            generation_params: Some(GenerationParams {
                temperature: Some(0.1),
                top_k: Some(50),
                repetition_penalty: Some(1.1),
                ..Default::default()
            }),
        },
        preprocessing: Vec::new(),
        postprocessing: Vec::new(),
        files: vec![primary.filename.clone(), projector.filename.clone()],
        vision_encoder: Some(VisionEncoderConfig {
            file: projector.filename.clone(),
            preprocessing_preset: VisionPreprocessingPreset::SigLip,
            image_size,
            patch_size: Some(patch_size),
            max_image_tokens: Some(MAX_IMAGE_TOKENS),
        }),
        description: Some(format!("{} (auto-generated LFM3-VL GGUF)", model_id)),
        metadata,
        voices: None,
        max_chunk_chars: None,
        trim_trailing_samples: None,
    }
}

fn build_onnx_metadata(
    model_id: &str,
    _repo: &str,
    primary: &ModelFileInfo,
    task: &str,
    card: Option<&HfModelCard>,
    onnx_info: Option<&OnnxInfo>,
    supporting_files: &SupportingFileInfo,
    task_inference: Option<&TaskInference>,
    all_files: &[String],
    cache_dir: &Path,
) -> ModelMetadata {
    use xybrid_core::execution::template::TokenizerType;
    use xybrid_core::execution::{PostprocessingStep, PreprocessingStep};

    // Use task inference results when available (they incorporate supporting file info)
    let (preprocessing, postprocessing) = if let Some(ti) = task_inference {
        (ti.preprocessing.clone(), ti.postprocessing.clone())
    } else {
        // Fallback: manual step inference from task string
        let has_tokenizer_json = cache_dir.join("tokenizer.json").exists();
        let tokenizer_file = if has_tokenizer_json {
            "tokenizer.json"
        } else {
            "vocab.txt"
        };

        let mut preprocessing = Vec::new();
        let mut postprocessing = Vec::new();

        match task {
            "automatic-speech-recognition" | "speech-recognition" => {
                preprocessing.push(PreprocessingStep::AudioDecode {
                    sample_rate: 16000,
                    channels: 1,
                });
                postprocessing.push(PostprocessingStep::CTCDecode {
                    vocab_file: "vocab.json".to_string(),
                    blank_index: 0,
                });
            }
            "text-to-speech" | "tts" => {
                preprocessing.push(PreprocessingStep::Phonemize {
                    tokens_file: "tokens.txt".to_string(),
                    dict_file: None,
                    backend: Default::default(),
                    language: None,
                    add_padding: true,
                    normalize_text: false,
                    silence_tokens: None,
                });
                postprocessing.push(PostprocessingStep::TTSAudioEncode {
                    sample_rate: 24000,
                    apply_postprocessing: true,
                    trim_trailing_silence: false,
                });
            }
            "text-classification" | "sentiment-analysis" => {
                preprocessing.push(PreprocessingStep::Tokenize {
                    vocab_file: tokenizer_file.to_string(),
                    tokenizer_type: TokenizerType::WordPiece,
                    max_length: supporting_files.max_position_embeddings.map(|v| v as usize),
                    add_special_tokens: false,
                });
                postprocessing.push(PostprocessingStep::Argmax { dim: None });
            }
            "token-classification" | "ner" => {
                preprocessing.push(PreprocessingStep::Tokenize {
                    vocab_file: tokenizer_file.to_string(),
                    tokenizer_type: TokenizerType::WordPiece,
                    max_length: supporting_files.max_position_embeddings.map(|v| v as usize),
                    add_special_tokens: false,
                });
                postprocessing.push(PostprocessingStep::Argmax { dim: None });
            }
            "image-classification" => {
                let mean = supporting_files
                    .image_mean
                    .as_ref()
                    .map(|v| v.iter().map(|&x| x as f32).collect())
                    .unwrap_or_else(|| vec![0.485, 0.456, 0.406]);
                let std = supporting_files
                    .image_std
                    .as_ref()
                    .map(|v| v.iter().map(|&x| x as f32).collect())
                    .unwrap_or_else(|| vec![0.229, 0.224, 0.225]);
                preprocessing.push(PreprocessingStep::Normalize { mean, std });
                postprocessing.push(PostprocessingStep::Argmax { dim: None });
            }
            "feature-extraction" | "sentence-similarity" => {
                preprocessing.push(PreprocessingStep::Tokenize {
                    vocab_file: tokenizer_file.to_string(),
                    tokenizer_type: TokenizerType::WordPiece,
                    max_length: supporting_files.max_position_embeddings.map(|v| v as usize),
                    add_special_tokens: false,
                });
            }
            _ => {
                if let Some(info) = onnx_info {
                    let mut files_vec = Vec::new();
                    infer_steps_from_onnx(
                        info,
                        &mut preprocessing,
                        &mut postprocessing,
                        &mut files_vec,
                        tokenizer_file,
                    );
                } else {
                    log::warn!(
                        target: "xybrid_sdk",
                        "Could not determine preprocessing/postprocessing for task '{}'. \
                         The generated model_metadata.json may need manual adjustment.",
                        task
                    );
                }
            }
        }
        (preprocessing, postprocessing)
    };

    // Use the full file list from directory scanning
    let files = if all_files.is_empty() {
        // Fallback: at least include the primary model file
        vec![primary.filename.clone()]
    } else {
        all_files.to_vec()
    };

    let mut metadata_map = HashMap::new();
    metadata_map.insert(
        "task".to_string(),
        serde_json::Value::String(task.to_string()),
    );
    metadata_map.insert("auto_generated".to_string(), serde_json::Value::Bool(true));

    // Add architecture from supporting files
    if let Some(model_type) = &supporting_files.model_type {
        metadata_map.insert(
            "architecture".to_string(),
            serde_json::Value::String(model_type.clone()),
        );
    }

    if let Some(info) = onnx_info {
        let input_names: Vec<String> = info.inputs.iter().map(|i| i.name.clone()).collect();
        let output_names: Vec<String> = info.outputs.iter().map(|o| o.name.clone()).collect();
        metadata_map.insert("onnx_inputs".to_string(), serde_json::json!(input_names));
        metadata_map.insert("onnx_outputs".to_string(), serde_json::json!(output_names));
    }

    if let Some(card) = card {
        if !card.languages.is_empty() {
            metadata_map.insert("languages".to_string(), serde_json::json!(card.languages));
        }
        if let Some(license) = &card.license {
            metadata_map.insert(
                "license".to_string(),
                serde_json::Value::String(license.clone()),
            );
        }
    }

    let description = card
        .and_then(|c| c.model_name.clone())
        .unwrap_or_else(|| format!("{} (auto-generated)", model_id));

    ModelMetadata {
        model_id: model_id.to_string(),
        version: "1.0".to_string(),
        execution_template: xybrid_core::execution::ExecutionTemplate::Onnx {
            model_file: primary.filename.clone(),
        },
        preprocessing,
        postprocessing,
        files,
        vision_encoder: None,
        description: Some(description),
        metadata: metadata_map,
        voices: None,
        max_chunk_chars: None,
        trim_trailing_samples: None,
    }
}

fn build_safetensors_metadata(
    model_id: &str,
    repo: &str,
    primary: &ModelFileInfo,
    task: &str,
    card: Option<&HfModelCard>,
    all_files: &[ModelFileInfo],
) -> ModelMetadata {
    let mut files: Vec<String> = vec![primary.filename.clone()];

    for f in all_files {
        if f.format == ModelFormat::SafeTensors && f.filename != primary.filename {
            files.push(f.filename.clone());
        }
    }

    let architecture = card
        .and_then(|c| {
            c.tags.iter().find(|t| {
                matches!(
                    t.as_str(),
                    "whisper"
                        | "llama"
                        | "gpt2"
                        | "bert"
                        | "t5"
                        | "mistral"
                        | "phi"
                        | "gemma"
                        | "qwen"
                )
            })
        })
        .cloned();

    let mut metadata_map = HashMap::new();
    metadata_map.insert(
        "task".to_string(),
        serde_json::Value::String(task.to_string()),
    );
    metadata_map.insert(
        "source_repo".to_string(),
        serde_json::Value::String(repo.to_string()),
    );
    metadata_map.insert("auto_generated".to_string(), serde_json::Value::Bool(true));

    let description = card
        .and_then(|c| c.model_name.clone())
        .unwrap_or_else(|| format!("{} (auto-generated from {})", model_id, repo));

    ModelMetadata {
        model_id: model_id.to_string(),
        version: "1.0".to_string(),
        execution_template: xybrid_core::execution::ExecutionTemplate::SafeTensors {
            model_file: primary.filename.clone(),
            architecture,
            config_file: None,
            tokenizer_file: None,
        },
        preprocessing: Vec::new(),
        postprocessing: Vec::new(),
        files,
        vision_encoder: None,
        description: Some(description),
        metadata: metadata_map,
        voices: None,
        max_chunk_chars: None,
        trim_trailing_samples: None,
    }
}

// ============================================================================
// Task Inference from Tensor Patterns
// ============================================================================

/// Confidence level for task inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Confidence {
    /// Strong signal: HF pipeline_tag or unambiguous tensor pattern
    High,
    /// Reasonable guess: tensor names match known patterns but could be wrong
    Medium,
    /// Ambiguous: multiple interpretations possible, check `alternatives`
    Low,
}

/// Result of task inference from ONNX tensor patterns and supporting files.
#[derive(Debug, Clone)]
pub struct TaskInference {
    /// Inferred task name (e.g., "text-classification", "text-to-speech")
    pub task: String,
    /// Suggested preprocessing steps
    pub preprocessing: Vec<xybrid_core::execution::PreprocessingStep>,
    /// Suggested postprocessing steps
    pub postprocessing: Vec<xybrid_core::execution::PostprocessingStep>,
    /// Confidence level of the inference
    pub confidence: Confidence,
    /// Alternative interpretations when confidence is Low
    pub alternatives: Vec<TaskInference>,
}

/// Infer the task, preprocessing, and postprocessing from ONNX tensor metadata,
/// supporting file info, and an optional HuggingFace model card.
///
/// Uses a 3-priority heuristic:
/// 1. HF model card `pipeline_tag` (highest confidence)
/// 2. ONNX input name patterns (medium confidence)
/// 3. ONNX output shape analysis (lowest confidence)
pub(crate) fn infer_task_from_tensors(
    onnx: &OnnxInfo,
    files: &SupportingFileInfo,
    hf_card: Option<&HfModelCard>,
) -> TaskInference {
    use xybrid_core::execution::template::TokenizerType;
    use xybrid_core::execution::{PostprocessingStep, PreprocessingStep};

    // Helper: choose tokenizer file
    let tokenizer_file = if files.has_tokenizer_json {
        "tokenizer.json"
    } else {
        "vocab.txt"
    };

    // Helper: determine TokenizerType from supporting files
    let tokenizer_type = match files.tokenizer_type.as_deref() {
        Some("BPE") => TokenizerType::BPE,
        Some("Unigram") => TokenizerType::SentencePiece,
        _ => TokenizerType::WordPiece, // default for BERT-family
    };

    let max_length = files.max_position_embeddings.map(|v| v as usize);

    // ImageNet defaults for vision models
    let image_mean = files
        .image_mean
        .as_ref()
        .map(|v| v.iter().map(|&x| x as f32).collect::<Vec<f32>>())
        .unwrap_or_else(|| vec![0.485, 0.456, 0.406]);
    let image_std = files
        .image_std
        .as_ref()
        .map(|v| v.iter().map(|&x| x as f32).collect::<Vec<f32>>())
        .unwrap_or_else(|| vec![0.229, 0.224, 0.225]);

    // -----------------------------------------------------------------------
    // Priority 1: HF model card pipeline_tag
    // -----------------------------------------------------------------------
    if let Some(card) = hf_card {
        if let Some(tag) = &card.pipeline_tag {
            if let Some(inf) = infer_from_pipeline_tag(
                tag,
                tokenizer_file,
                tokenizer_type.clone(),
                max_length,
                &image_mean,
                &image_std,
                files,
            ) {
                return inf;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Priority 2: ONNX input name patterns
    // -----------------------------------------------------------------------
    let input_names: Vec<&str> = onnx.inputs.iter().map(|i| i.name.as_str()).collect();

    let has_input_ids = input_names.contains(&"input_ids") || input_names.contains(&"token_ids");
    let has_attention_mask = input_names.contains(&"attention_mask");
    let has_tokens = input_names.contains(&"tokens");
    let has_style = input_names.contains(&"style");
    let has_speed = input_names.contains(&"speed");
    let has_pixel_values = input_names.contains(&"pixel_values");
    let has_input_features =
        input_names.contains(&"input_features") || input_names.contains(&"input_values");

    // TTS pattern: tokens + style + speed
    if has_tokens && has_style && has_speed {
        return TaskInference {
            task: "text-to-speech".to_string(),
            preprocessing: vec![PreprocessingStep::Phonemize {
                tokens_file: "tokens.txt".to_string(),
                dict_file: None,
                backend: Default::default(),
                language: None,
                add_padding: true,
                normalize_text: false,
                silence_tokens: None,
            }],
            postprocessing: vec![PostprocessingStep::TTSAudioEncode {
                sample_rate: 24000,
                apply_postprocessing: true,
                trim_trailing_silence: false,
            }],
            confidence: Confidence::High,
            alternatives: Vec::new(),
        };
    }

    // ASR pattern: input_features or input_values
    if has_input_features {
        return TaskInference {
            task: "automatic-speech-recognition".to_string(),
            preprocessing: vec![PreprocessingStep::AudioDecode {
                sample_rate: 16000,
                channels: 1,
            }],
            postprocessing: vec![PostprocessingStep::CTCDecode {
                vocab_file: if files.has_vocab_json {
                    "vocab.json".to_string()
                } else {
                    tokenizer_file.to_string()
                },
                blank_index: 0,
            }],
            confidence: Confidence::Medium,
            alternatives: Vec::new(),
        };
    }

    // Vision pattern: pixel_values
    if has_pixel_values {
        return TaskInference {
            task: "image-classification".to_string(),
            preprocessing: vec![PreprocessingStep::Normalize {
                mean: image_mean,
                std: image_std,
            }],
            postprocessing: vec![PostprocessingStep::Softmax { dim: None }],
            confidence: Confidence::Medium,
            alternatives: Vec::new(),
        };
    }

    // NLP pattern: input_ids + attention_mask
    if has_input_ids && has_attention_mask {
        // Ambiguous: could be classification, feature-extraction, token-classification, etc.
        // Use output shapes to disambiguate (Priority 3)
        return infer_nlp_task_from_outputs(
            onnx,
            tokenizer_file,
            tokenizer_type,
            max_length,
            files,
        );
    }

    // -----------------------------------------------------------------------
    // Priority 3: Output shape analysis (fallback)
    // -----------------------------------------------------------------------
    infer_from_output_shapes(
        onnx,
        tokenizer_file,
        tokenizer_type,
        max_length,
        &image_mean,
        &image_std,
        files,
    )
}

/// Map a HF pipeline_tag to task inference with preprocessing/postprocessing.
fn infer_from_pipeline_tag(
    tag: &str,
    tokenizer_file: &str,
    tokenizer_type: xybrid_core::execution::template::TokenizerType,
    max_length: Option<usize>,
    image_mean: &[f32],
    image_std: &[f32],
    files: &SupportingFileInfo,
) -> Option<TaskInference> {
    use xybrid_core::execution::{PostprocessingStep, PreprocessingStep};

    let inf = match tag {
        "automatic-speech-recognition" | "speech-recognition" => TaskInference {
            task: "automatic-speech-recognition".to_string(),
            preprocessing: vec![PreprocessingStep::AudioDecode {
                sample_rate: 16000,
                channels: 1,
            }],
            postprocessing: vec![PostprocessingStep::CTCDecode {
                vocab_file: if files.has_vocab_json {
                    "vocab.json".to_string()
                } else {
                    tokenizer_file.to_string()
                },
                blank_index: 0,
            }],
            confidence: Confidence::High,
            alternatives: Vec::new(),
        },
        "text-to-speech" | "tts" => TaskInference {
            task: "text-to-speech".to_string(),
            preprocessing: vec![PreprocessingStep::Phonemize {
                tokens_file: "tokens.txt".to_string(),
                dict_file: None,
                backend: Default::default(),
                language: None,
                add_padding: true,
                normalize_text: false,
                silence_tokens: None,
            }],
            postprocessing: vec![PostprocessingStep::TTSAudioEncode {
                sample_rate: 24000,
                apply_postprocessing: true,
                trim_trailing_silence: false,
            }],
            confidence: Confidence::High,
            alternatives: Vec::new(),
        },
        "text-classification" | "sentiment-analysis" => TaskInference {
            task: "text-classification".to_string(),
            preprocessing: vec![PreprocessingStep::Tokenize {
                vocab_file: tokenizer_file.to_string(),
                tokenizer_type,
                max_length,
                add_special_tokens: false,
            }],
            postprocessing: vec![PostprocessingStep::Softmax { dim: None }],
            confidence: Confidence::High,
            alternatives: Vec::new(),
        },
        "token-classification" | "ner" => TaskInference {
            task: "token-classification".to_string(),
            preprocessing: vec![PreprocessingStep::Tokenize {
                vocab_file: tokenizer_file.to_string(),
                tokenizer_type,
                max_length,
                add_special_tokens: false,
            }],
            postprocessing: vec![PostprocessingStep::Argmax { dim: None }],
            confidence: Confidence::High,
            alternatives: Vec::new(),
        },
        "image-classification" => TaskInference {
            task: "image-classification".to_string(),
            preprocessing: vec![PreprocessingStep::Normalize {
                mean: image_mean.to_vec(),
                std: image_std.to_vec(),
            }],
            postprocessing: vec![PostprocessingStep::Softmax { dim: None }],
            confidence: Confidence::High,
            alternatives: Vec::new(),
        },
        "feature-extraction" | "sentence-similarity" => TaskInference {
            task: "feature-extraction".to_string(),
            preprocessing: vec![PreprocessingStep::Tokenize {
                vocab_file: tokenizer_file.to_string(),
                tokenizer_type,
                max_length,
                add_special_tokens: false,
            }],
            postprocessing: vec![PostprocessingStep::MeanPool { dim: 1 }],
            confidence: Confidence::High,
            alternatives: Vec::new(),
        },
        _ => return None,
    };

    Some(inf)
}

/// For NLP models (input_ids + attention_mask), use output shapes to disambiguate.
fn infer_nlp_task_from_outputs(
    onnx: &OnnxInfo,
    tokenizer_file: &str,
    tokenizer_type: xybrid_core::execution::template::TokenizerType,
    max_length: Option<usize>,
    files: &SupportingFileInfo,
) -> TaskInference {
    use xybrid_core::execution::{PostprocessingStep, PreprocessingStep};

    let tokenize_step = PreprocessingStep::Tokenize {
        vocab_file: tokenizer_file.to_string(),
        tokenizer_type: tokenizer_type.clone(),
        max_length,
        add_special_tokens: false,
    };

    // Analyze output shapes
    if let Some(output) = onnx.outputs.first() {
        let shape = &output.shape;

        // [batch, num_classes] where num_classes is small (<1000) → classification
        if shape.len() == 2 {
            let num_classes = shape.get(1).copied().unwrap_or(0);
            if num_classes > 0 && num_classes < 1000 {
                // Could also be num_labels for token classification, but 2D suggests sequence-level
                return TaskInference {
                    task: "text-classification".to_string(),
                    preprocessing: vec![tokenize_step],
                    postprocessing: vec![PostprocessingStep::Softmax { dim: None }],
                    confidence: Confidence::Medium,
                    alternatives: Vec::new(),
                };
            }
        }

        // [batch, seq, hidden] → could be feature-extraction or token-classification
        if shape.len() == 3 {
            let hidden_dim = shape.get(2).copied().unwrap_or(0);
            let num_labels = files.num_labels.map(|v| v as i64);

            // If hidden dim matches a known small label count, it's token classification
            if let Some(labels) = num_labels {
                if hidden_dim == labels {
                    return TaskInference {
                        task: "token-classification".to_string(),
                        preprocessing: vec![tokenize_step],
                        postprocessing: vec![PostprocessingStep::Argmax { dim: None }],
                        confidence: Confidence::Medium,
                        alternatives: Vec::new(),
                    };
                }
            }

            // Large hidden dim → likely embeddings (feature-extraction)
            // But could also be token-classification with many labels
            let feature_extraction = TaskInference {
                task: "feature-extraction".to_string(),
                preprocessing: vec![tokenize_step.clone()],
                postprocessing: vec![PostprocessingStep::MeanPool { dim: 1 }],
                confidence: Confidence::Low,
                alternatives: Vec::new(),
            };

            let token_classification = TaskInference {
                task: "token-classification".to_string(),
                preprocessing: vec![tokenize_step],
                postprocessing: vec![PostprocessingStep::Argmax { dim: None }],
                confidence: Confidence::Low,
                alternatives: Vec::new(),
            };

            // Default to feature-extraction with token-classification as alternative
            return TaskInference {
                task: feature_extraction.task.clone(),
                preprocessing: feature_extraction.preprocessing.clone(),
                postprocessing: feature_extraction.postprocessing.clone(),
                confidence: Confidence::Low,
                alternatives: vec![token_classification],
            };
        }
    }

    // Can't disambiguate from outputs — generic NLP with MeanPool
    TaskInference {
        task: "feature-extraction".to_string(),
        preprocessing: vec![tokenize_step],
        postprocessing: vec![PostprocessingStep::MeanPool { dim: 1 }],
        confidence: Confidence::Low,
        alternatives: Vec::new(),
    }
}

/// Fallback: infer from output shapes alone when input patterns don't match.
fn infer_from_output_shapes(
    onnx: &OnnxInfo,
    tokenizer_file: &str,
    tokenizer_type: xybrid_core::execution::template::TokenizerType,
    max_length: Option<usize>,
    image_mean: &[f32],
    image_std: &[f32],
    _files: &SupportingFileInfo,
) -> TaskInference {
    use xybrid_core::execution::{PostprocessingStep, PreprocessingStep};

    if let Some(output) = onnx.outputs.first() {
        let shape = &output.shape;

        // [batch, small_classes] → classification (could be image or text)
        if shape.len() == 2 {
            let num_classes = shape.get(1).copied().unwrap_or(0);
            if num_classes > 0 && num_classes <= 1000 {
                // Check if any input looks image-like: [batch, channels, H, W]
                let has_image_input = onnx
                    .inputs
                    .iter()
                    .any(|i| i.shape.len() == 4 && i.shape.get(1).copied().unwrap_or(0) <= 4);

                if has_image_input {
                    return TaskInference {
                        task: "image-classification".to_string(),
                        preprocessing: vec![PreprocessingStep::Normalize {
                            mean: image_mean.to_vec(),
                            std: image_std.to_vec(),
                        }],
                        postprocessing: vec![PostprocessingStep::Softmax { dim: None }],
                        confidence: Confidence::Medium,
                        alternatives: Vec::new(),
                    };
                }

                return TaskInference {
                    task: "text-classification".to_string(),
                    preprocessing: vec![PreprocessingStep::Tokenize {
                        vocab_file: tokenizer_file.to_string(),
                        tokenizer_type,
                        max_length,
                        add_special_tokens: false,
                    }],
                    postprocessing: vec![PostprocessingStep::Softmax { dim: None }],
                    confidence: Confidence::Low,
                    alternatives: Vec::new(),
                };
            }
        }

        // [batch, large_dim] where large_dim > 1000 → likely TTS audio output
        if shape.len() == 2 {
            let dim = shape.get(1).copied().unwrap_or(0);
            if dim > 10000 {
                return TaskInference {
                    task: "text-to-speech".to_string(),
                    preprocessing: vec![PreprocessingStep::Phonemize {
                        tokens_file: "tokens.txt".to_string(),
                        dict_file: None,
                        backend: Default::default(),
                        language: None,
                        add_padding: true,
                        normalize_text: false,
                        silence_tokens: None,
                    }],
                    postprocessing: vec![PostprocessingStep::TTSAudioEncode {
                        sample_rate: 24000,
                        apply_postprocessing: true,
                        trim_trailing_silence: false,
                    }],
                    confidence: Confidence::Low,
                    alternatives: Vec::new(),
                };
            }
        }
    }

    // Completely ambiguous — return unknown with Low confidence
    TaskInference {
        task: "unknown".to_string(),
        preprocessing: Vec::new(),
        postprocessing: Vec::new(),
        confidence: Confidence::Low,
        alternatives: Vec::new(),
    }
}

/// Try to infer preprocessing/postprocessing from ONNX input/output tensor names.
fn infer_steps_from_onnx(
    info: &OnnxInfo,
    preprocessing: &mut Vec<xybrid_core::execution::PreprocessingStep>,
    postprocessing: &mut Vec<xybrid_core::execution::PostprocessingStep>,
    files: &mut Vec<String>,
    tokenizer_file: &str,
) {
    use xybrid_core::execution::template::TokenizerType;
    use xybrid_core::execution::{PostprocessingStep, PreprocessingStep};

    let input_names: Vec<&str> = info.inputs.iter().map(|i| i.name.as_str()).collect();

    // Check for tokenized text inputs (input_ids, attention_mask)
    let has_token_inputs = input_names
        .iter()
        .any(|n| *n == "input_ids" || *n == "tokens" || *n == "token_ids");

    if has_token_inputs {
        preprocessing.push(PreprocessingStep::Tokenize {
            vocab_file: tokenizer_file.to_string(),
            tokenizer_type: TokenizerType::WordPiece,
            max_length: Some(512),
            add_special_tokens: false,
        });
        files.push(tokenizer_file.to_string());
    }

    // Check for audio inputs
    let has_audio_inputs = input_names
        .iter()
        .any(|n| n.contains("audio") || n.contains("waveform") || n.contains("mel"));

    if has_audio_inputs {
        preprocessing.push(PreprocessingStep::AudioDecode {
            sample_rate: 16000,
            channels: 1,
        });
    }

    // Check outputs for logits (likely classification)
    let output_names: Vec<&str> = info.outputs.iter().map(|o| o.name.as_str()).collect();
    let has_logits = output_names.iter().any(|n| n.contains("logits"));

    if has_logits {
        postprocessing.push(PostprocessingStep::Argmax { dim: None });
    }
}

fn infer_task_from_tags(card: Option<&HfModelCard>) -> Option<String> {
    let card = card?;
    for tag in &card.tags {
        match tag.as_str() {
            "text-generation" | "text-generation-inference" => {
                return Some("text-generation".to_string())
            }
            "text-to-speech" | "tts" => return Some("text-to-speech".to_string()),
            "automatic-speech-recognition" | "asr" => {
                return Some("automatic-speech-recognition".to_string())
            }
            "text-classification" | "sentiment-analysis" => {
                return Some("text-classification".to_string())
            }
            "token-classification" | "ner" => return Some("token-classification".to_string()),
            "image-classification" => return Some("image-classification".to_string()),
            "feature-extraction" | "sentence-similarity" => {
                return Some("feature-extraction".to_string())
            }
            _ => {}
        }
    }
    None
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn test_extract_yaml_frontmatter() {
        let content = "---\npipeline_tag: text-generation\ntags:\n  - gguf\n---\n# Model Card\nSome description";
        let fm = extract_yaml_frontmatter(content).unwrap();
        assert!(fm.contains("pipeline_tag"));
        assert!(fm.contains("text-generation"));
    }

    #[test]
    fn test_extract_yaml_frontmatter_missing() {
        let content = "# Just a README\nNo frontmatter here.";
        assert!(extract_yaml_frontmatter(content).is_none());
    }

    #[test]
    fn test_parse_hf_model_card() {
        let dir = TempDir::new().unwrap();
        let readme = dir.path().join("README.md");
        std::fs::write(
            &readme,
            "---\npipeline_tag: text-generation\nlibrary_name: gguf\nlanguage:\n  - en\n  - zh\ntags:\n  - gguf\n  - llama\nlicense: apache-2.0\n---\n# Model\n",
        )
        .unwrap();

        let card = parse_hf_model_card(&readme).unwrap();
        assert_eq!(card.pipeline_tag.as_deref(), Some("text-generation"));
        assert_eq!(card.library_name.as_deref(), Some("gguf"));
        assert_eq!(card.languages, vec!["en", "zh"]);
        assert_eq!(card.license.as_deref(), Some("apache-2.0"));
        assert!(card.tags.contains(&"gguf".to_string()));
    }

    #[test]
    fn test_detect_model_files() {
        let dir = TempDir::new().unwrap();

        // Create dummy model files
        std::fs::write(dir.path().join("model.onnx"), b"dummy onnx").unwrap();
        std::fs::write(dir.path().join("model.gguf"), b"dummy gguf").unwrap();
        std::fs::write(dir.path().join("readme.md"), b"not a model").unwrap();

        let files = detect_model_files(dir.path());
        assert_eq!(files.len(), 2);
        assert!(files.iter().any(|f| f.format == ModelFormat::Onnx));
        assert!(files.iter().any(|f| f.format == ModelFormat::Gguf));
    }

    #[test]
    fn test_generate_metadata_tflite() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("model.tflite"), b"dummy tflite").unwrap();

        let (metadata, _) = generate_metadata(dir.path(), "test/tflite").unwrap();

        assert!(metadata.files.contains(&"model.tflite".to_string()));
        match metadata.execution_template {
            xybrid_core::execution::ExecutionTemplate::TfLite { model_file } => {
                assert_eq!(model_file, "model.tflite");
            }
            other => panic!("Expected TfLite execution template, got {other:?}"),
        }
    }

    #[test]
    fn test_generate_metadata_litertlm() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("model.litertlm"), b"dummy litertlm").unwrap();

        let (metadata, _) = generate_metadata(dir.path(), "test/litertlm").unwrap();

        assert!(metadata.files.contains(&"model.litertlm".to_string()));
        match metadata.execution_template {
            xybrid_core::execution::ExecutionTemplate::LiteRtLm {
                model_file,
                context_length,
            } => {
                assert_eq!(model_file, "model.litertlm");
                assert_eq!(context_length, None);
            }
            other => panic!("Expected LiteRtLm execution template, got {other:?}"),
        }
    }

    #[test]
    fn split_model_in_a_subdirectory_is_the_model_not_its_projector() {
        let first = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
        let second = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";
        let dir = TempDir::new().unwrap();
        for file in [
            second,
            first,
            "mmproj-BF16.gguf",
            // Left behind by an SDK that took the drafter for the model.
            "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
            // Another cached revision of the same repository.
            ".revisions/abc/Qwen4-35B-A3B-Q4_K_M.gguf",
        ] {
            let path = dir.path().join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"dummy gguf").unwrap();
        }

        let (metadata, _) = generate_metadata(dir.path(), "unsloth/Qwen4-35B-A3B-GGUF").unwrap();

        assert_eq!(metadata.files, [first, second]);
        match metadata.execution_template {
            xybrid_core::execution::ExecutionTemplate::Gguf { model_file, .. } => {
                assert_eq!(model_file, first);
            }
            other => panic!("Expected Gguf execution template, got {other:?}"),
        }
    }

    #[test]
    fn a_top_level_model_hides_gguf_files_in_subdirectories() {
        let dir = TempDir::new().unwrap();
        std::fs::create_dir(dir.path().join("other")).unwrap();
        std::fs::write(dir.path().join("model-Q8_0.gguf"), b"dummy").unwrap();
        std::fs::write(dir.path().join("other/model-Q4_K_M.gguf"), b"dummy").unwrap();

        let (metadata, _) = generate_metadata(dir.path(), "org/model").unwrap();

        assert_eq!(metadata.files, ["model-Q8_0.gguf"]);
    }

    #[test]
    fn test_generate_metadata_prefers_existing_gguf_behavior() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("model.gguf"), b"larger dummy gguf").unwrap();
        std::fs::write(dir.path().join("model.tflite"), b"tflite").unwrap();

        let (metadata, _) = generate_metadata(dir.path(), "test/mixed").unwrap();

        match metadata.execution_template {
            xybrid_core::execution::ExecutionTemplate::Gguf { model_file, .. } => {
                assert_eq!(model_file, "model.gguf");
            }
            other => panic!("Expected Gguf execution template, got {other:?}"),
        }
    }

    #[test]
    fn test_infer_quantization_from_filename() {
        assert_eq!(
            infer_quantization_from_filename("Qwen3.5-0.8B-Q4_K_M.gguf"),
            Some("Q4_K_M".to_string())
        );
        assert_eq!(
            infer_quantization_from_filename("model-Q8_0.gguf"),
            Some("Q8_0".to_string())
        );
        assert_eq!(
            infer_quantization_from_filename("model-F16.gguf"),
            Some("F16".to_string())
        );
        assert_eq!(infer_quantization_from_filename("model.gguf"), None);
    }

    #[test]
    fn speech_ggufs_select_batch_transcription_even_with_old_generated_chat_metadata() {
        use std::io::Write;
        for arch in ["parakeet", "moonshine_streaming"] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("model.gguf");
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(b"GGUF").unwrap();
            f.write_all(&3u32.to_le_bytes()).unwrap();
            f.write_all(&0u64.to_le_bytes()).unwrap();
            f.write_all(&1u64.to_le_bytes()).unwrap();
            write_gguf_test_string(&mut f, "general.architecture");
            f.write_all(&8u32.to_le_bytes()).unwrap();
            write_gguf_test_string(&mut f, arch);
            drop(f);
            let generated = generate_metadata_for_gguf_file(&path).unwrap();
            assert!(matches!(
                generated.execution_template,
                ExecutionTemplate::TranscribeCpp { .. }
            ));
            assert_eq!(generated.metadata["task"], "speech-recognition");
            let mut stale = generated.clone();
            stale.execution_template = ExecutionTemplate::Gguf {
                model_file: "model.gguf".into(),
                chat_template: None,
                context_length: 4096,
                generation_params: None,
            };
            let refreshed = refresh_generated_gguf_sidecar(dir.path(), &stale).unwrap();
            assert!(matches!(
                refreshed.execution_template,
                ExecutionTemplate::TranscribeCpp { .. }
            ));
        }
    }

    #[test]
    fn test_read_gguf_metadata_valid() {
        let dir = TempDir::new().unwrap();
        let gguf_path = dir.path().join("test.gguf");

        // Write a minimal valid GGUF v3 file
        let mut f = std::fs::File::create(&gguf_path).unwrap();
        // Magic
        f.write_all(b"GGUF").unwrap();
        // Version (3)
        f.write_all(&3u32.to_le_bytes()).unwrap();
        // Tensor count (0)
        f.write_all(&0u64.to_le_bytes()).unwrap();
        // Metadata KV count (2)
        f.write_all(&2u64.to_le_bytes()).unwrap();

        // KV 1: general.architecture = "llama"
        write_gguf_test_string(&mut f, "general.architecture");
        f.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut f, "llama");

        // KV 2: llama.context_length = 8192 (uint32)
        write_gguf_test_string(&mut f, "llama.context_length");
        f.write_all(&GGUF_TYPE_UINT32.to_le_bytes()).unwrap();
        f.write_all(&8192u32.to_le_bytes()).unwrap();

        drop(f);

        let info = read_gguf_metadata(&gguf_path).unwrap().unwrap();
        assert_eq!(info.architecture.as_deref(), Some("llama"));
        assert_eq!(info.context_length, Some(8192));
    }

    /// The projector type comes from `clip.projector_type`, then from
    /// `clip.vision.projector_type`, whichever order the header lists them in.
    #[test]
    fn test_read_gguf_metadata_projector_type_falls_back_to_the_vision_key() {
        fn projector(keys: &[(&str, &str)]) -> Option<String> {
            let dir = TempDir::new().unwrap();
            let gguf_path = dir.path().join("mmproj.gguf");
            let mut f = std::fs::File::create(&gguf_path).unwrap();
            f.write_all(b"GGUF").unwrap();
            f.write_all(&3u32.to_le_bytes()).unwrap();
            f.write_all(&0u64.to_le_bytes()).unwrap();
            f.write_all(&(keys.len() as u64).to_le_bytes()).unwrap();
            for (key, value) in keys {
                write_gguf_test_string(&mut f, key);
                f.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
                write_gguf_test_string(&mut f, value);
            }
            drop(f);
            read_gguf_metadata(&gguf_path)
                .unwrap()
                .unwrap()
                .projector_type
        }

        assert_eq!(
            projector(&[("clip.vision.projector_type", "lfm3vl")]).as_deref(),
            Some("lfm3vl")
        );
        for keys in [
            [
                ("clip.vision.projector_type", "lfm3vl"),
                ("clip.projector_type", "qwen3vl_merger"),
            ],
            [
                ("clip.projector_type", "qwen3vl_merger"),
                ("clip.vision.projector_type", "lfm3vl"),
            ],
        ] {
            assert_eq!(projector(&keys).as_deref(), Some("qwen3vl_merger"));
        }
    }

    #[test]
    fn test_read_gguf_metadata_invalid_magic() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("bad.gguf");
        std::fs::write(&path, b"NOT_GGUF_data").unwrap();
        assert!(read_gguf_metadata(&path).unwrap().is_none());
    }

    #[test]
    fn test_generate_metadata_gguf() {
        let dir = TempDir::new().unwrap();

        // Write README.md with frontmatter
        std::fs::write(
            dir.path().join("README.md"),
            "---\npipeline_tag: text-generation\nlanguage: en\n---\n# Test Model\n",
        )
        .unwrap();

        // Write minimal GGUF file
        let gguf_path = dir.path().join("model-Q4_K_M.gguf");
        let mut f = std::fs::File::create(&gguf_path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&0u64.to_le_bytes()).unwrap();
        f.write_all(&1u64.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut f, "general.architecture");
        f.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut f, "qwen2");
        drop(f);

        let (metadata, _) = generate_metadata(dir.path(), "test-org/test-model").unwrap();

        assert_eq!(metadata.model_id, "test-model");
        assert_eq!(metadata.version, "1.0");
        assert!(metadata.preprocessing.is_empty());
        assert!(metadata.postprocessing.is_empty());
        assert!(metadata.files.contains(&"model-Q4_K_M.gguf".to_string()));

        // Check execution template
        match &metadata.execution_template {
            xybrid_core::execution::ExecutionTemplate::Gguf { model_file, .. } => {
                assert_eq!(model_file, "model-Q4_K_M.gguf");
            }
            _ => panic!("Expected Gguf execution template"),
        }

        // Check metadata fields
        assert_eq!(
            metadata.metadata.get("task").and_then(|v| v.as_str()),
            Some("text-generation")
        );
        assert_eq!(
            metadata
                .metadata
                .get("architecture")
                .and_then(|v| v.as_str()),
            Some("qwen2")
        );
        assert_eq!(
            metadata
                .metadata
                .get("auto_generated")
                .and_then(|v| v.as_bool()),
            Some(true)
        );

        // Verify JSON was written
        let metadata_path = dir.path().join("model_metadata.json");
        assert!(metadata_path.exists());

        // Verify it round-trips
        let json = std::fs::read_to_string(&metadata_path).unwrap();
        let parsed: ModelMetadata = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.model_id, "test-model");
    }

    /// A text GGUF runs at its native context capped at 4,096 tokens, like the
    /// vision builders: llama.cpp reserves the KV cache for the whole window
    /// at load. The native value is kept as `max_context_length`.
    #[test]
    fn build_gguf_metadata_caps_context_and_keeps_native_value() {
        let primary = ModelFileInfo {
            filename: "model-Q4_K_M.gguf".to_string(),
            format: ModelFormat::Gguf,
            size_bytes: 0,
        };
        // (declared context, context_length, max_context_length)
        let cases: [(Option<u64>, u64, Option<u64>); 5] = [
            (Some(262_144), 4096, Some(262_144)),
            (Some(4096), 4096, Some(4096)),
            (Some(2048), 2048, Some(2048)),
            (None, 4096, None),
            (Some(0), 4096, None),
        ];

        for (declared, expected, expected_max) in cases {
            let info = GgufInfo {
                architecture: Some("lfm3".to_string()),
                context_length: declared,
                ..Default::default()
            };
            let metadata = build_gguf_metadata(
                "model",
                "org/model",
                &primary,
                "text-generation",
                None,
                Some(&info),
            );

            // The serialized form is what lands in `model_metadata.json`.
            let json = serde_json::to_value(&metadata).unwrap();
            assert_eq!(
                json["execution_template"]["context_length"], expected,
                "declared {declared:?}"
            );
            assert_eq!(
                json["metadata"]["context_length"], expected,
                "declared {declared:?}"
            );
            assert_eq!(
                json["metadata"]["max_context_length"],
                serde_json::json!(expected_max),
                "declared {declared:?}"
            );
        }
    }

    /// `--model-file` and `fromModelFile` take the window from the GGUF
    /// header, so LFM3 1.7B's declared 262,144 tokens must not become it.
    #[test]
    fn generate_metadata_for_gguf_file_caps_long_native_context() {
        let dir = TempDir::new().unwrap();
        let gguf_path = dir.path().join("LFM3-1.7B-QAD-Q4_0.gguf");
        let mut f = std::fs::File::create(&gguf_path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        f.write_all(&0u64.to_le_bytes()).unwrap();
        f.write_all(&2u64.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut f, "general.architecture");
        f.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut f, "lfm3");
        write_gguf_test_string(&mut f, "lfm3.context_length");
        f.write_all(&GGUF_TYPE_UINT32.to_le_bytes()).unwrap();
        f.write_all(&262_144u32.to_le_bytes()).unwrap();
        drop(f);

        let metadata = generate_metadata_for_gguf_file(&gguf_path).unwrap();

        metadata.validate().unwrap();
        assert!(matches!(
            metadata.execution_template,
            xybrid_core::execution::ExecutionTemplate::Gguf {
                ref model_file,
                context_length: 4096,
                ..
            } if model_file == "LFM3-1.7B-QAD-Q4_0.gguf"
        ));
        assert_eq!(
            metadata
                .metadata
                .get("max_context_length")
                .and_then(|value| value.as_u64()),
            Some(262_144)
        );
    }

    #[test]
    fn decision_marker_after_context_never_becomes_a_generative_template() {
        for marker in [
            "tokenizer.chat_template.systemone",
            "systemone.temperature",
            "lfm3.decision.type",
        ] {
            let dir = TempDir::new().unwrap();
            let path = dir.path().join("arbitrary-name.gguf");
            let mut file = std::fs::File::create(&path).unwrap();
            file.write_all(b"GGUF").unwrap();
            file.write_all(&3u32.to_le_bytes()).unwrap();
            file.write_all(&0u64.to_le_bytes()).unwrap();
            file.write_all(&1005u64.to_le_bytes()).unwrap();
            write_gguf_test_string(&mut file, "general.architecture");
            file.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
            write_gguf_test_string(&mut file, "lfm3");
            write_gguf_test_string(&mut file, "lfm3.context_length");
            file.write_all(&GGUF_TYPE_UINT32.to_le_bytes()).unwrap();
            file.write_all(&262_144u32.to_le_bytes()).unwrap();
            // The legacy header sniff stopped after 1,000 metadata entries.
            for index in 0..1001 {
                write_gguf_test_string(&mut file, &format!("test.padding.{index}"));
                file.write_all(&GGUF_TYPE_UINT8.to_le_bytes()).unwrap();
                file.write_all(&[0]).unwrap();
            }
            // d1's vocabulary exceeds the old 100,000-element skip bound.
            write_gguf_test_string(&mut file, "tokenizer.ggml.tokens");
            file.write_all(&GGUF_TYPE_ARRAY.to_le_bytes()).unwrap();
            file.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
            file.write_all(&125_000u64.to_le_bytes()).unwrap();
            file.write_all(&vec![0; 125_000 * 8]).unwrap();
            write_gguf_test_string(&mut file, marker);
            file.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
            write_gguf_test_string(&mut file, "placeholder; validated by native loader");
            drop(file);
            let metadata = generate_metadata_for_gguf_file(&path).unwrap();
            assert!(matches!(
                metadata.execution_template,
                ExecutionTemplate::Decision(_)
            ));
            assert_eq!(metadata.metadata["task"], "decision");
            let mut projector = std::fs::File::create(dir.path().join("mmproj.gguf")).unwrap();
            projector.write_all(b"GGUF").unwrap();
            projector.write_all(&3u32.to_le_bytes()).unwrap();
            projector.write_all(&0u64.to_le_bytes()).unwrap();
            projector.write_all(&1u64.to_le_bytes()).unwrap();
            write_gguf_test_string(&mut projector, "clip.vision.projector_type");
            projector
                .write_all(&GGUF_TYPE_STRING.to_le_bytes())
                .unwrap();
            write_gguf_test_string(&mut projector, "lfm3vl");
            drop(projector);
            let (metadata, _) = inspect_and_generate(dir.path(), "test/d1", None).unwrap();
            assert!(matches!(
                metadata.execution_template,
                ExecutionTemplate::Decision(_)
            ));
        }
    }

    #[test]
    fn decision_classification_refuses_headers_beyond_the_inspection_limit() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("model.gguf");
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"GGUF").unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();
        file.write_all(&0u64.to_le_bytes()).unwrap();
        file.write_all(&65_537u64.to_le_bytes()).unwrap();
        drop(file);

        assert!(matches!(
            generate_metadata_for_gguf_file(&path),
            Err(SdkError::MetadataInvalid(_))
        ));
        assert!(matches!(
            inspect_and_generate(dir.path(), "test/model", None),
            Err(SdkError::MetadataInvalid(_))
        ));
    }

    /// Counts the seeks that reach the file, each of which is a system call.
    struct CountingSeeks<R> {
        inner: R,
        seeks: usize,
    }

    impl<R: Read> Read for CountingSeeks<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.inner.read(buf)
        }
    }

    impl<R: Seek> Seek for CountingSeeks<R> {
        fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
            self.seeks += 1;
            self.inner.seek(pos)
        }
    }

    #[test]
    fn fixed_width_arrays_are_skipped_without_a_seek_per_element() {
        // The scores of a 262,144-entry vocabulary, then the next value.
        let mut value = Vec::new();
        value.extend(GGUF_TYPE_FLOAT32.to_le_bytes());
        value.extend(262_144u64.to_le_bytes());
        value.resize(value.len() + 262_144 * 4, 0);
        value.extend(0xfeed_u32.to_le_bytes());
        let mut reader = std::io::BufReader::new(CountingSeeks {
            inner: std::io::Cursor::new(value),
            seeks: 0,
        });

        assert!(skip_gguf_value(&mut reader, GGUF_TYPE_ARRAY));
        assert_eq!(read_u32_le(&mut reader), Some(0xfeed));
        assert!(reader.get_ref().seeks <= 2, "{}", reader.get_ref().seeks);
    }

    #[test]
    fn an_array_longer_than_any_file_ends_the_scan() {
        // The byte count overflows for one, and exceeds a seek offset for the other.
        for element_type in [GGUF_TYPE_UINT64, GGUF_TYPE_UINT8] {
            let mut value = Vec::new();
            value.extend(element_type.to_le_bytes());
            value.extend(u64::MAX.to_le_bytes());
            let mut reader = std::io::BufReader::new(std::io::Cursor::new(value));
            assert!(!skip_gguf_value(&mut reader, GGUF_TYPE_ARRAY));
        }
    }

    #[test]
    fn decision_marker_is_found_after_a_long_fixed_width_array() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("model.gguf");
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"GGUF").unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();
        file.write_all(&0u64.to_le_bytes()).unwrap();
        file.write_all(&2u64.to_le_bytes()).unwrap();
        // One element more than the bound that string arrays keep.
        write_gguf_test_string(&mut file, "tokenizer.ggml.token_type");
        file.write_all(&GGUF_TYPE_ARRAY.to_le_bytes()).unwrap();
        file.write_all(&GGUF_TYPE_INT32.to_le_bytes()).unwrap();
        file.write_all(&1_000_001u64.to_le_bytes()).unwrap();
        file.write_all(&vec![0; 1_000_001 * 4]).unwrap();
        write_gguf_test_string(&mut file, "lfm3.decision.type");
        file.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut file, "lfm3-d1");
        drop(file);

        let metadata = generate_metadata_for_gguf_file(&path).unwrap();
        assert!(matches!(
            metadata.execution_template,
            ExecutionTemplate::Decision(_)
        ));
    }

    #[test]
    fn a_decision_type_that_generates_text_stays_a_chat_model() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("granite-switch.gguf");
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(b"GGUF").unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();
        file.write_all(&0u64.to_le_bytes()).unwrap();
        file.write_all(&3u64.to_le_bytes()).unwrap();
        // Granite Switch as upstream converts it: a decision adapter on a
        // text model, with the decision template next to the chat one.
        for (key, value) in [
            ("general.architecture", "graniteswitch"),
            ("tokenizer.chat_template.systemone", "{{ questions }}"),
            ("graniteswitch.decision.type", "granite-switch"),
        ] {
            write_gguf_test_string(&mut file, key);
            file.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
            write_gguf_test_string(&mut file, value);
        }
        drop(file);

        let metadata = generate_metadata_for_gguf_file(&path).unwrap();
        assert!(matches!(
            metadata.execution_template,
            ExecutionTemplate::Gguf { .. }
        ));
        assert_ne!(metadata.metadata.get("task"), Some(&"decision".into()));
    }

    #[test]
    fn a_decision_marker_whose_value_cannot_be_read_still_marks_the_file() {
        // A type whose string is cut off, and a value type this reader does
        // not know: the scan ends there, and the file is still a decision one.
        for (key, value_type) in [
            ("lfm3.decision.type", GGUF_TYPE_STRING),
            ("lfm3.decision.temperature.choice", 99),
        ] {
            let dir = TempDir::new().unwrap();
            let path = dir.path().join("model.gguf");
            let mut file = std::fs::File::create(&path).unwrap();
            file.write_all(b"GGUF").unwrap();
            file.write_all(&3u32.to_le_bytes()).unwrap();
            file.write_all(&0u64.to_le_bytes()).unwrap();
            file.write_all(&2u64.to_le_bytes()).unwrap();
            write_gguf_test_string(&mut file, "general.architecture");
            file.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
            write_gguf_test_string(&mut file, "lfm3");
            write_gguf_test_string(&mut file, key);
            file.write_all(&value_type.to_le_bytes()).unwrap();
            drop(file);

            let metadata = generate_metadata_for_gguf_file(&path).unwrap();
            assert!(
                matches!(metadata.execution_template, ExecutionTemplate::Decision(_)),
                "{key}"
            );
            assert_eq!(metadata.metadata["architecture"], "lfm3", "{key}");
        }
    }

    /// A header with the architecture, then a decision type when `decision`.
    fn write_minimal_gguf(path: &Path, decision: bool) {
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(b"GGUF").unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();
        file.write_all(&0u64.to_le_bytes()).unwrap();
        file.write_all(&(1 + u64::from(decision)).to_le_bytes())
            .unwrap();
        write_gguf_test_string(&mut file, "general.architecture");
        file.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut file, "lfm3");
        if decision {
            write_gguf_test_string(&mut file, "lfm3.decision.type");
            file.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
            write_gguf_test_string(&mut file, "lfm3-d1");
        }
    }

    #[test]
    fn a_sidecar_generated_before_decisions_is_refreshed_for_a_decision_artifact() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("d1.gguf");
        // What an SDK without decision support generated: a chat template.
        write_minimal_gguf(&path, false);
        let stale = generate_metadata_for_gguf_file(&path).unwrap();
        assert!(matches!(
            stale.execution_template,
            ExecutionTemplate::Gguf { .. }
        ));
        assert_eq!(stale.metadata["auto_generated"], true);
        write_metadata(dir.path(), &stale).unwrap();
        write_minimal_gguf(&path, true);

        let refreshed = refresh_generated_gguf_sidecar(dir.path(), &stale).unwrap();

        // The template a fresh generation gives, on the old sidecar's identity.
        let fresh = generate_metadata_for_gguf_file(&path).unwrap();
        assert_eq!(
            serde_json::to_value(&refreshed.execution_template).unwrap(),
            serde_json::to_value(&fresh.execution_template).unwrap()
        );
        assert_eq!(refreshed.metadata["task"], "decision");
        assert_eq!(refreshed.model_id, stale.model_id);
        // The file was replaced, so the next load reads a decision sidecar
        // and has nothing left to refresh.
        let on_disk: ModelMetadata = serde_json::from_str(
            &std::fs::read_to_string(dir.path().join("model_metadata.json")).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            on_disk.execution_template,
            ExecutionTemplate::Decision(_)
        ));
        assert!(refresh_generated_gguf_sidecar(dir.path(), &on_disk).is_none());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn only_a_generated_chat_sidecar_of_a_decision_artifact_is_refreshed() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("model.gguf");
        write_minimal_gguf(&path, false);
        let generated = generate_metadata_for_gguf_file(&path).unwrap();
        // A chat model keeps its generated sidecar.
        assert!(refresh_generated_gguf_sidecar(dir.path(), &generated).is_none());

        // A sidecar a person wrote is theirs, even for a decision artifact.
        write_minimal_gguf(&path, true);
        let mut authored = generated;
        authored.metadata.remove("auto_generated");
        assert!(refresh_generated_gguf_sidecar(dir.path(), &authored).is_none());
        assert!(!dir.path().join("model_metadata.json").exists());
    }

    #[test]
    fn missing_chat_architecture_uses_the_gguf_header_in_memory() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("model.gguf");
        write_minimal_gguf(&path, false);
        let generated = generate_metadata_for_gguf_file(&path).unwrap();

        // A missing key or a placeholder from incomplete metadata generation.
        for value in [None, Some("unknown"), Some("")] {
            let mut incomplete = generated.clone();
            incomplete.metadata.remove("architecture");
            if let Some(value) = value {
                incomplete
                    .metadata
                    .insert("architecture".into(), serde_json::json!(value));
            }
            name_gguf_architecture(dir.path(), &mut incomplete);
            assert_eq!(incomplete.metadata["architecture"], "lfm3");
        }
        // In memory only.
        assert!(!dir.path().join("model_metadata.json").exists());

        // A sidecar that names an architecture keeps it.
        let mut named = generated.clone();
        named
            .metadata
            .insert("architecture".into(), serde_json::json!("custom"));
        name_gguf_architecture(dir.path(), &mut named);
        assert_eq!(named.metadata["architecture"], "custom");

        // Weights whose header cannot be read name nothing.
        let mut unreadable = generated;
        unreadable.metadata.remove("architecture");
        std::fs::write(&path, b"not a GGUF").unwrap();
        name_gguf_architecture(dir.path(), &mut unreadable);
        assert!(!unreadable.metadata.contains_key("architecture"));
    }

    #[test]
    fn generate_metadata_emits_vision_language_for_qwen3vl_projector_pair() {
        let dir = TempDir::new().unwrap();

        let language_path = dir.path().join("Bonsai-27B-Q1_0.gguf");
        let mut language = std::fs::File::create(language_path).unwrap();
        language.write_all(b"GGUF").unwrap();
        language.write_all(&3u32.to_le_bytes()).unwrap();
        language.write_all(&0u64.to_le_bytes()).unwrap();
        language.write_all(&2u64.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut language, "general.architecture");
        language.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut language, "qwen35");
        write_gguf_test_string(&mut language, "qwen35.context_length");
        language.write_all(&GGUF_TYPE_UINT32.to_le_bytes()).unwrap();
        language.write_all(&262_144u32.to_le_bytes()).unwrap();
        drop(language);

        let dspark_path = dir.path().join("Bonsai-27B-dspark-Q4_1.gguf");
        let mut dspark = std::fs::File::create(dspark_path).unwrap();
        dspark.write_all(b"GGUF").unwrap();
        dspark.write_all(&3u32.to_le_bytes()).unwrap();
        dspark.write_all(&0u64.to_le_bytes()).unwrap();
        dspark.write_all(&2u64.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut dspark, "general.architecture");
        dspark.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut dspark, "draft");
        write_gguf_test_string(&mut dspark, "draft.context_length");
        dspark.write_all(&GGUF_TYPE_UINT32.to_le_bytes()).unwrap();
        dspark.write_all(&8192u32.to_le_bytes()).unwrap();
        drop(dspark);

        let projector_path = dir.path().join("Bonsai-27B-mmproj-Q8_0.gguf");
        let mut projector = std::fs::File::create(projector_path).unwrap();
        projector.write_all(b"GGUF").unwrap();
        projector.write_all(&3u32.to_le_bytes()).unwrap();
        projector.write_all(&0u64.to_le_bytes()).unwrap();
        projector.write_all(&5u64.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut projector, "general.architecture");
        projector
            .write_all(&GGUF_TYPE_STRING.to_le_bytes())
            .unwrap();
        write_gguf_test_string(&mut projector, "clip");
        write_gguf_test_string(&mut projector, "general.type");
        projector
            .write_all(&GGUF_TYPE_STRING.to_le_bytes())
            .unwrap();
        write_gguf_test_string(&mut projector, "mmproj");
        write_gguf_test_string(&mut projector, "clip.projector_type");
        projector
            .write_all(&GGUF_TYPE_STRING.to_le_bytes())
            .unwrap();
        write_gguf_test_string(&mut projector, "qwen3vl_merger");
        write_gguf_test_string(&mut projector, "clip.vision.image_size");
        projector
            .write_all(&GGUF_TYPE_UINT32.to_le_bytes())
            .unwrap();
        projector.write_all(&768u32.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut projector, "clip.vision.patch_size");
        projector
            .write_all(&GGUF_TYPE_UINT32.to_le_bytes())
            .unwrap();
        projector.write_all(&16u32.to_le_bytes()).unwrap();
        drop(projector);

        let (metadata, _) = generate_metadata(dir.path(), "prism-ml/Bonsai-27B-gguf").unwrap();

        assert!(matches!(
            metadata.execution_template,
            xybrid_core::execution::ExecutionTemplate::VisionLanguage {
                ref model_file,
                ref generation_params,
                context_length: 4096,
                ..
            } if model_file == "Bonsai-27B-Q1_0.gguf"
                && generation_params
                    == &Some(GenerationParams {
                        max_tokens: Some(3584),
                        ..Default::default()
                    })
        ));
        assert_eq!(
            metadata
                .metadata
                .get("max_context_length")
                .and_then(|value| value.as_u64()),
            Some(262_144)
        );
        assert_eq!(
            metadata
                .vision_encoder
                .as_ref()
                .map(|encoder| encoder.file.as_str()),
            Some("Bonsai-27B-mmproj-Q8_0.gguf")
        );
        assert_eq!(
            metadata
                .vision_encoder
                .as_ref()
                .map(|encoder| encoder.image_size),
            Some(768)
        );
        assert_eq!(
            metadata
                .vision_encoder
                .as_ref()
                .and_then(|encoder| encoder.patch_size),
            Some(16)
        );
        assert_eq!(
            metadata
                .metadata
                .get("architecture")
                .and_then(|value| value.as_str()),
            Some("qwen35")
        );
    }

    /// An LFM3-VL repo (language GGUF plus `lfm3vl` projector) gets the
    /// projector loaded and its image budget capped; without the cap one
    /// photo would fill the context.
    #[test]
    fn generate_metadata_emits_capped_vision_language_for_lfm3vl_projector_pair() {
        let dir = TempDir::new().unwrap();

        let language_path = dir.path().join("LFM3-VL-2B-QAD-Q4_0.gguf");
        let mut language = std::fs::File::create(language_path).unwrap();
        language.write_all(b"GGUF").unwrap();
        language.write_all(&3u32.to_le_bytes()).unwrap();
        language.write_all(&0u64.to_le_bytes()).unwrap();
        language.write_all(&2u64.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut language, "general.architecture");
        language.write_all(&GGUF_TYPE_STRING.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut language, "lfm3");
        write_gguf_test_string(&mut language, "lfm3.context_length");
        language.write_all(&GGUF_TYPE_UINT32.to_le_bytes()).unwrap();
        language.write_all(&128_000u32.to_le_bytes()).unwrap();
        drop(language);

        // LiquidAI's mmproj names its projector under the vision key only.
        let projector_path = dir.path().join("mmproj-LFM3-VL-2B-Q8_0.gguf");
        let mut projector = std::fs::File::create(projector_path).unwrap();
        projector.write_all(b"GGUF").unwrap();
        projector.write_all(&3u32.to_le_bytes()).unwrap();
        projector.write_all(&0u64.to_le_bytes()).unwrap();
        projector.write_all(&3u64.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut projector, "clip.vision.projector_type");
        projector
            .write_all(&GGUF_TYPE_STRING.to_le_bytes())
            .unwrap();
        write_gguf_test_string(&mut projector, "lfm3vl");
        write_gguf_test_string(&mut projector, "clip.vision.image_size");
        projector
            .write_all(&GGUF_TYPE_UINT32.to_le_bytes())
            .unwrap();
        projector.write_all(&512u32.to_le_bytes()).unwrap();
        write_gguf_test_string(&mut projector, "clip.vision.patch_size");
        projector
            .write_all(&GGUF_TYPE_UINT32.to_le_bytes())
            .unwrap();
        projector.write_all(&16u32.to_le_bytes()).unwrap();
        drop(projector);

        let (metadata, _) = generate_metadata(dir.path(), "LiquidAI/LFM3-VL-2B-GGUF").unwrap();

        metadata.validate().unwrap();
        assert!(matches!(
            metadata.execution_template,
            xybrid_core::execution::ExecutionTemplate::VisionLanguage {
                ref model_file,
                ref generation_params,
                context_length: 4096,
                ..
            } if model_file == "LFM3-VL-2B-QAD-Q4_0.gguf"
                && generation_params
                    == &Some(GenerationParams {
                        temperature: Some(0.1),
                        top_k: Some(50),
                        repetition_penalty: Some(1.1),
                        ..Default::default()
                    })
        ));
        let encoder = metadata
            .vision_encoder
            .as_ref()
            .expect("the projector is loaded as the vision encoder");
        assert_eq!(encoder.file, "mmproj-LFM3-VL-2B-Q8_0.gguf");
        assert_eq!(encoder.image_size, 512);
        assert_eq!(encoder.patch_size, Some(16));
        assert_eq!(encoder.max_image_tokens, Some(1024));
        assert_eq!(
            metadata
                .metadata
                .get("vision_architecture")
                .and_then(|value| value.as_str()),
            Some("lfm3vl")
        );
        assert_eq!(
            metadata
                .metadata
                .get("max_context_length")
                .and_then(|value| value.as_u64()),
            Some(128_000)
        );
    }

    #[test]
    fn test_generate_metadata_no_model_files() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("README.md"), "# Empty repo").unwrap();

        let result = generate_metadata(dir.path(), "test/empty");
        assert!(result.is_err());
    }

    fn write_gguf_test_string(f: &mut std::fs::File, s: &str) {
        f.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
        f.write_all(s.as_bytes()).unwrap();
    }

    #[test]
    fn test_inspect_supporting_files_tokenizer_bpe() {
        let dir = TempDir::new().unwrap();

        // Create a minimal tokenizer.json with model.type = "BPE"
        let tokenizer_json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": {
                    "hello": 0,
                    "world": 1,
                    "foo": 2
                }
            },
            "added_tokens": []
        });
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::to_string(&tokenizer_json).unwrap(),
        )
        .unwrap();

        let info = inspect_supporting_files(dir.path());

        assert_eq!(info.tokenizer_type.as_deref(), Some("BPE"));
        assert_eq!(info.vocab_size, Some(3));
        assert!(info.has_tokenizer_json);
        assert!(!info.has_tokens_txt);
        assert!(!info.has_voices_bin);
    }

    #[test]
    fn test_inspect_supporting_files_config_json() {
        let dir = TempDir::new().unwrap();

        let config_json = serde_json::json!({
            "hidden_size": 768,
            "num_labels": 2,
            "vocab_size": 30522,
            "max_position_embeddings": 512,
            "model_type": "bert"
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string(&config_json).unwrap(),
        )
        .unwrap();

        let info = inspect_supporting_files(dir.path());

        assert_eq!(info.hidden_size, Some(768));
        assert_eq!(info.num_labels, Some(2));
        assert_eq!(info.config_vocab_size, Some(30522));
        assert_eq!(info.max_position_embeddings, Some(512));
        assert_eq!(info.model_type.as_deref(), Some("bert"));
    }

    #[test]
    fn test_inspect_supporting_files_preprocessor_config() {
        let dir = TempDir::new().unwrap();

        let preproc_json = serde_json::json!({
            "size": { "height": 224, "width": 224 },
            "do_normalize": true,
            "image_mean": [0.485, 0.456, 0.406],
            "image_std": [0.229, 0.224, 0.225]
        });
        std::fs::write(
            dir.path().join("preprocessor_config.json"),
            serde_json::to_string(&preproc_json).unwrap(),
        )
        .unwrap();

        let info = inspect_supporting_files(dir.path());

        assert_eq!(info.image_size, Some(224));
        assert_eq!(info.do_normalize, Some(true));
        assert_eq!(info.image_mean, Some(vec![0.485, 0.456, 0.406]));
        assert_eq!(info.image_std, Some(vec![0.229, 0.224, 0.225]));
    }

    #[test]
    fn test_inspect_supporting_files_file_detection() {
        let dir = TempDir::new().unwrap();

        std::fs::write(dir.path().join("tokens.txt"), "a\nb\nc").unwrap();
        std::fs::write(dir.path().join("voices.bin"), b"dummy").unwrap();
        std::fs::write(dir.path().join("vocab.json"), "{}").unwrap();
        std::fs::write(dir.path().join("embeddings.npz"), b"dummy").unwrap();

        let info = inspect_supporting_files(dir.path());

        assert!(info.has_tokens_txt);
        assert!(info.has_voices_bin);
        assert!(info.has_vocab_json);
        assert!(info.has_npz_files);
        assert!(!info.has_vocab_txt);
        assert!(!info.has_tokenizer_json);
    }

    #[test]
    fn test_inspect_supporting_files_missing_files() {
        let dir = TempDir::new().unwrap();
        // Empty directory — all fields should be None/false
        let info = inspect_supporting_files(dir.path());

        assert!(info.tokenizer_type.is_none());
        assert!(info.vocab_size.is_none());
        assert!(info.hidden_size.is_none());
        assert!(info.model_type.is_none());
        assert!(!info.has_tokens_txt);
        assert!(!info.has_voices_bin);
    }

    #[test]
    fn test_inspect_supporting_files_preprocessor_shortest_edge() {
        let dir = TempDir::new().unwrap();

        let preproc_json = serde_json::json!({
            "size": { "shortest_edge": 256 },
            "do_normalize": false
        });
        std::fs::write(
            dir.path().join("preprocessor_config.json"),
            serde_json::to_string(&preproc_json).unwrap(),
        )
        .unwrap();

        let info = inspect_supporting_files(dir.path());

        assert_eq!(info.image_size, Some(256));
        assert_eq!(info.do_normalize, Some(false));
    }

    #[test]
    fn test_inspect_supporting_files_tokenizer_wordpiece() {
        let dir = TempDir::new().unwrap();

        let tokenizer_json = serde_json::json!({
            "model": {
                "type": "WordPiece",
                "vocab": {}
            },
            "added_tokens": [
                { "id": 0, "content": "[PAD]" },
                { "id": 1, "content": "[UNK]" },
                { "id": 2, "content": "[CLS]" }
            ]
        });
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::to_string(&tokenizer_json).unwrap(),
        )
        .unwrap();

        let info = inspect_supporting_files(dir.path());

        assert_eq!(info.tokenizer_type.as_deref(), Some("WordPiece"));
        // vocab is empty, so falls back to added_tokens count
        assert_eq!(info.vocab_size, Some(3));
    }

    #[test]
    #[cfg(feature = "onnx-inspect")]
    fn test_inspect_onnx_model_mnist() {
        // The mnist fixture has input: Input3 [1,1,28,28] float32
        let model_path = std::path::PathBuf::from(
            std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set for tests"),
        )
        .join("../../integration-tests/fixtures/models/mnist/model.onnx");
        if !model_path.exists() {
            eprintln!(
                "Skipping test: mnist fixture not found at {}",
                model_path.display()
            );
            return;
        }

        let info = inspect_onnx_model(&model_path).expect("inspect_onnx_model returned None");

        // Verify inputs
        assert!(!info.inputs.is_empty(), "Expected at least one input");
        let first_input = &info.inputs[0];
        assert_eq!(first_input.name, "Input3");
        assert_eq!(first_input.shape, vec![1, 1, 28, 28]);

        // Verify outputs
        assert!(!info.outputs.is_empty(), "Expected at least one output");
    }

    // ========================================================================
    // infer_task_from_tensors tests
    // ========================================================================

    #[test]
    fn test_infer_nlp_inputs_with_2d_output() {
        // input_ids + attention_mask with [batch, num_classes] output → text-classification
        let onnx = OnnxInfo {
            inputs: vec![
                TensorInfo {
                    name: "input_ids".into(),
                    shape: vec![1, 128],
                    dtype: "Int64".into(),
                },
                TensorInfo {
                    name: "attention_mask".into(),
                    shape: vec![1, 128],
                    dtype: "Int64".into(),
                },
            ],
            outputs: vec![TensorInfo {
                name: "logits".into(),
                shape: vec![1, 2],
                dtype: "Float32".into(),
            }],
        };
        let files = SupportingFileInfo {
            has_tokenizer_json: true,
            tokenizer_type: Some("WordPiece".into()),
            max_position_embeddings: Some(512),
            ..Default::default()
        };

        let result = infer_task_from_tensors(&onnx, &files, None);
        assert_eq!(result.task, "text-classification");
        assert_eq!(result.confidence, Confidence::Medium);
        assert!(!result.preprocessing.is_empty());
        assert!(matches!(
            result.preprocessing[0],
            xybrid_core::execution::PreprocessingStep::Tokenize { .. }
        ));
        assert!(matches!(
            result.postprocessing[0],
            xybrid_core::execution::PostprocessingStep::Softmax { .. }
        ));
    }

    #[test]
    fn test_infer_nlp_inputs_with_3d_output_meanpool() {
        // input_ids + attention_mask with [batch, seq, hidden] output → feature-extraction (ambiguous)
        let onnx = OnnxInfo {
            inputs: vec![
                TensorInfo {
                    name: "input_ids".into(),
                    shape: vec![1, 128],
                    dtype: "Int64".into(),
                },
                TensorInfo {
                    name: "attention_mask".into(),
                    shape: vec![1, 128],
                    dtype: "Int64".into(),
                },
            ],
            outputs: vec![TensorInfo {
                name: "last_hidden_state".into(),
                shape: vec![1, 128, 384],
                dtype: "Float32".into(),
            }],
        };
        let files = SupportingFileInfo::default();

        let result = infer_task_from_tensors(&onnx, &files, None);
        assert_eq!(result.task, "feature-extraction");
        assert!(matches!(
            result.postprocessing[0],
            xybrid_core::execution::PostprocessingStep::MeanPool { .. }
        ));
        // Should have token-classification as alternative
        assert_eq!(result.confidence, Confidence::Low);
        assert!(!result.alternatives.is_empty());
        assert_eq!(result.alternatives[0].task, "token-classification");
    }

    #[test]
    fn test_infer_vision_pixel_values() {
        // pixel_values input → image-classification
        let onnx = OnnxInfo {
            inputs: vec![TensorInfo {
                name: "pixel_values".into(),
                shape: vec![1, 3, 224, 224],
                dtype: "Float32".into(),
            }],
            outputs: vec![TensorInfo {
                name: "logits".into(),
                shape: vec![1, 1000],
                dtype: "Float32".into(),
            }],
        };
        let files = SupportingFileInfo {
            image_mean: Some(vec![0.5, 0.5, 0.5]),
            image_std: Some(vec![0.5, 0.5, 0.5]),
            ..Default::default()
        };

        let result = infer_task_from_tensors(&onnx, &files, None);
        assert_eq!(result.task, "image-classification");
        assert_eq!(result.confidence, Confidence::Medium);
        // Should use custom mean/std from files
        if let xybrid_core::execution::PreprocessingStep::Normalize { mean, .. } =
            &result.preprocessing[0]
        {
            assert_eq!(mean, &[0.5, 0.5, 0.5]);
        } else {
            panic!("Expected Normalize preprocessing");
        }
    }

    #[test]
    fn test_infer_vision_from_output_shape() {
        // 4D image-like input + [batch, classes<1000] output → image-classification (fallback)
        let onnx = OnnxInfo {
            inputs: vec![TensorInfo {
                name: "Input3".into(),
                shape: vec![1, 1, 28, 28],
                dtype: "Float32".into(),
            }],
            outputs: vec![TensorInfo {
                name: "Plus214_Output_0".into(),
                shape: vec![1, 10],
                dtype: "Float32".into(),
            }],
        };
        let files = SupportingFileInfo::default();

        let result = infer_task_from_tensors(&onnx, &files, None);
        assert_eq!(result.task, "image-classification");
        assert!(matches!(
            result.postprocessing[0],
            xybrid_core::execution::PostprocessingStep::Softmax { .. }
        ));
    }

    #[test]
    fn test_infer_tts_inputs() {
        // tokens + style + speed → text-to-speech
        let onnx = OnnxInfo {
            inputs: vec![
                TensorInfo {
                    name: "tokens".into(),
                    shape: vec![1, -1],
                    dtype: "Int64".into(),
                },
                TensorInfo {
                    name: "style".into(),
                    shape: vec![1, 256],
                    dtype: "Float32".into(),
                },
                TensorInfo {
                    name: "speed".into(),
                    shape: vec![1],
                    dtype: "Float32".into(),
                },
            ],
            outputs: vec![TensorInfo {
                name: "audio".into(),
                shape: vec![1, -1],
                dtype: "Float32".into(),
            }],
        };
        let files = SupportingFileInfo {
            has_tokens_txt: true,
            has_voices_bin: true,
            ..Default::default()
        };

        let result = infer_task_from_tensors(&onnx, &files, None);
        assert_eq!(result.task, "text-to-speech");
        assert_eq!(result.confidence, Confidence::High);
        assert!(matches!(
            result.preprocessing[0],
            xybrid_core::execution::PreprocessingStep::Phonemize { .. }
        ));
        assert!(matches!(
            result.postprocessing[0],
            xybrid_core::execution::PostprocessingStep::TTSAudioEncode { .. }
        ));
    }

    #[test]
    fn test_infer_hf_card_overrides_tensors() {
        // HF card pipeline_tag should take priority over tensor patterns
        let onnx = OnnxInfo {
            inputs: vec![
                TensorInfo {
                    name: "input_ids".into(),
                    shape: vec![1, 128],
                    dtype: "Int64".into(),
                },
                TensorInfo {
                    name: "attention_mask".into(),
                    shape: vec![1, 128],
                    dtype: "Int64".into(),
                },
            ],
            outputs: vec![TensorInfo {
                name: "output".into(),
                shape: vec![1, 128, 384],
                dtype: "Float32".into(),
            }],
        };
        let files = SupportingFileInfo::default();
        let card = HfModelCard {
            pipeline_tag: Some("feature-extraction".into()),
            ..Default::default()
        };

        let result = infer_task_from_tensors(&onnx, &files, Some(&card));
        assert_eq!(result.task, "feature-extraction");
        assert_eq!(result.confidence, Confidence::High);
        assert!(matches!(
            result.postprocessing[0],
            xybrid_core::execution::PostprocessingStep::MeanPool { .. }
        ));
    }

    #[test]
    fn test_infer_asr_input_features() {
        // input_features → ASR
        let onnx = OnnxInfo {
            inputs: vec![TensorInfo {
                name: "input_features".into(),
                shape: vec![1, 80, 3000],
                dtype: "Float32".into(),
            }],
            outputs: vec![TensorInfo {
                name: "logits".into(),
                shape: vec![1, 1500, 51865],
                dtype: "Float32".into(),
            }],
        };
        let files = SupportingFileInfo {
            has_vocab_json: true,
            ..Default::default()
        };

        let result = infer_task_from_tensors(&onnx, &files, None);
        assert_eq!(result.task, "automatic-speech-recognition");
        assert_eq!(result.confidence, Confidence::Medium);
    }

    #[test]
    fn test_infer_uses_supporting_file_params() {
        // Verify that tokenizer type and max_length from supporting files are used
        let onnx = OnnxInfo {
            inputs: vec![
                TensorInfo {
                    name: "input_ids".into(),
                    shape: vec![1, 128],
                    dtype: "Int64".into(),
                },
                TensorInfo {
                    name: "attention_mask".into(),
                    shape: vec![1, 128],
                    dtype: "Int64".into(),
                },
            ],
            outputs: vec![TensorInfo {
                name: "logits".into(),
                shape: vec![1, 3],
                dtype: "Float32".into(),
            }],
        };
        let files = SupportingFileInfo {
            has_tokenizer_json: true,
            tokenizer_type: Some("BPE".into()),
            max_position_embeddings: Some(1024),
            ..Default::default()
        };

        let result = infer_task_from_tensors(&onnx, &files, None);
        if let xybrid_core::execution::PreprocessingStep::Tokenize {
            vocab_file,
            tokenizer_type,
            max_length,
            ..
        } = &result.preprocessing[0]
        {
            assert_eq!(vocab_file, "tokenizer.json");
            assert!(matches!(
                tokenizer_type,
                xybrid_core::execution::template::TokenizerType::BPE
            ));
            assert_eq!(*max_length, Some(1024));
        } else {
            panic!("Expected Tokenize preprocessing");
        }
    }

    // ========================================================================
    // sanitize_model_id tests
    // ========================================================================

    #[test]
    fn test_sanitize_model_id_basic() {
        assert_eq!(sanitize_model_id("My Model"), "my-model");
        assert_eq!(sanitize_model_id("my_model_v2"), "my-model-v2");
        assert_eq!(sanitize_model_id("UPPER-case"), "upper-case");
        assert_eq!(sanitize_model_id("model (copy)"), "model-copy");
        assert_eq!(sanitize_model_id("a--b__c  d"), "a-b-c-d");
        assert_eq!(sanitize_model_id("model.onnx"), "model.onnx");
    }

    #[test]
    fn test_sanitize_model_id_kebab_case() {
        assert_eq!(
            sanitize_model_id("Qwen3.5-0.8B-Q4_K_M"),
            "qwen3.5-0.8b-q4-k-m"
        );
        assert_eq!(sanitize_model_id("all-MiniLM-L6-v2"), "all-minilm-l6-v2");
    }

    // ========================================================================
    // generate_metadata integration tests
    // ========================================================================

    #[test]
    fn test_generate_metadata_returns_task_inference_for_onnx() {
        let dir = TempDir::new().unwrap();

        // Create a dummy ONNX file (won't be loaded without onnx-inspect feature)
        std::fs::write(dir.path().join("model.onnx"), b"dummy onnx data").unwrap();

        let (metadata, _task_inference) =
            generate_metadata(dir.path(), "test-org/test-onnx").unwrap();

        assert_eq!(metadata.model_id, "test-onnx");
        assert_eq!(metadata.version, "1.0");
        assert!(
            metadata
                .metadata
                .get("auto_generated")
                .and_then(|v| v.as_bool())
                == Some(true)
        );
    }

    #[test]
    fn test_generate_metadata_empty_repo_uses_dir_name() {
        let dir = tempfile::Builder::new()
            .prefix("my-custom-model")
            .tempdir()
            .unwrap();

        std::fs::write(dir.path().join("model.onnx"), b"dummy").unwrap();

        let (metadata, _) = generate_metadata(dir.path(), "").unwrap();

        // Model ID should be derived from directory name (with tempdir suffix stripped won't be exact,
        // but should start with the prefix)
        assert!(
            metadata.model_id.starts_with("my-custom-model"),
            "Expected model_id to start with 'my-custom-model', got: {}",
            metadata.model_id
        );
    }

    #[test]
    fn test_generate_metadata_populates_all_files() {
        let dir = TempDir::new().unwrap();

        std::fs::write(dir.path().join("model.onnx"), b"dummy onnx").unwrap();
        std::fs::write(dir.path().join("vocab.json"), "{}").unwrap();
        std::fs::write(dir.path().join("config.json"), "{}").unwrap();
        // These should be excluded:
        std::fs::write(dir.path().join("README.md"), "# Model").unwrap();
        std::fs::write(dir.path().join(".gitkeep"), "").unwrap();

        let (metadata, _) = generate_metadata(dir.path(), "test/model").unwrap();

        // Should include model.onnx, vocab.json, config.json but NOT README.md or .gitkeep
        assert!(metadata.files.contains(&"model.onnx".to_string()));
        assert!(metadata.files.contains(&"vocab.json".to_string()));
        assert!(metadata.files.contains(&"config.json".to_string()));
        assert!(!metadata.files.contains(&"README.md".to_string()));
        assert!(!metadata.files.contains(&".gitkeep".to_string()));
        // model_metadata.json itself should also be excluded
        assert!(!metadata.files.contains(&"model_metadata.json".to_string()));
    }

    #[test]
    fn test_generate_metadata_uses_supporting_files() {
        let dir = TempDir::new().unwrap();

        // ONNX model + preprocessor config for an image model
        std::fs::write(dir.path().join("model.onnx"), b"dummy").unwrap();
        std::fs::write(
            dir.path().join("README.md"),
            "---\npipeline_tag: image-classification\n---\n# Vision\n",
        )
        .unwrap();
        let preproc = serde_json::json!({
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.25, 0.25, 0.25],
            "size": { "height": 384, "width": 384 }
        });
        std::fs::write(
            dir.path().join("preprocessor_config.json"),
            serde_json::to_string(&preproc).unwrap(),
        )
        .unwrap();

        let (metadata, _) = generate_metadata(dir.path(), "test/vision").unwrap();

        // Without onnx-inspect, task inference won't have ONNX info, so
        // the fallback path should still pick up image_mean/std from supporting files
        if let Some(xybrid_core::execution::PreprocessingStep::Normalize { mean, std }) =
            metadata.preprocessing.first()
        {
            // Should use custom values from preprocessor_config, not ImageNet defaults
            assert_eq!(mean, &[0.5f32, 0.5, 0.5]);
            assert_eq!(std, &[0.25f32, 0.25, 0.25]);
        } else {
            panic!("Expected Normalize preprocessing for image-classification");
        }
    }

    #[test]
    #[cfg(feature = "onnx-inspect")]
    fn test_generate_metadata_mnist_fixture() {
        // Integration test: run generate_metadata on the real mnist fixture
        let fixture_dir = std::path::PathBuf::from(
            std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set for tests"),
        )
        .join("../../integration-tests/fixtures/models/mnist");
        if !fixture_dir.exists() {
            eprintln!(
                "Skipping test: mnist fixture not found at {}",
                fixture_dir.display()
            );
            return;
        }

        // Create a temp copy so we don't write model_metadata.json into the fixture dir
        let tmp = TempDir::new().unwrap();
        let model_src = fixture_dir.join("model.onnx");
        std::fs::copy(&model_src, tmp.path().join("model.onnx")).unwrap();

        let (metadata, task_inference) = generate_metadata(tmp.path(), "").unwrap();

        // Should detect as ONNX with image-classification task
        assert!(matches!(
            metadata.execution_template,
            xybrid_core::execution::ExecutionTemplate::Onnx { .. }
        ));

        // Task inference should be available since we have onnx-inspect
        let ti = task_inference.expect("Should have TaskInference with onnx-inspect feature");

        // MNIST has input: Input3 [1,1,28,28] and output: Plus214_Output_0 [1,10]
        // This should match the image-classification pattern (4D input + small class count output)
        assert_eq!(ti.task, "image-classification");
        assert!(matches!(ti.confidence, Confidence::Medium));

        // Should have Normalize preprocessing and Softmax postprocessing
        assert!(
            !metadata.preprocessing.is_empty(),
            "Should have preprocessing"
        );
        assert!(matches!(
            metadata.preprocessing[0],
            xybrid_core::execution::PreprocessingStep::Normalize { .. }
        ));
        assert!(
            !metadata.postprocessing.is_empty(),
            "Should have postprocessing"
        );
        assert!(matches!(
            metadata.postprocessing[0],
            xybrid_core::execution::PostprocessingStep::Softmax { .. }
        ));

        // Files should include model.onnx
        assert!(metadata.files.contains(&"model.onnx".to_string()));
    }
}
