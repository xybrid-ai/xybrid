//! Safe RAII wrapper for a loaded llama.cpp model.
//!
//! Owns `llama_model*` through a shared [`ModelHandle`]: the native model is
//! freed when the last of the [`LlamaModel`] and the contexts created from it
//! is dropped. Inherent methods over the model pointer cover tokenization,
//! detokenization, special-token lookup, chat template extraction, and the
//! recurrent / hybrid architecture predicates the KV-cache prefix-reuse path
//! gates on.

use std::ffi::{c_void, CStr};
use std::sync::Arc;

use crate::error::{LlamaError, LlamaResult};
use crate::ffi;
use crate::utf8::Utf8Decoder;

/// Opaque handle to a loaded llama.cpp model.
///
/// A [`LlamaContext`](crate::LlamaContext) or `MtmdContext` created from the
/// model shares its native handle, so dropping the `LlamaModel` first is safe:
/// the native model stays loaded until the last of them is dropped.
pub struct LlamaModel {
    handle: Arc<ModelHandle>,
    /// Set by the decision loaders for a model that may create a
    /// [`DecisionContext`](crate::DecisionContext); `None` for a chat model
    /// and for a vocabulary-only load.
    pub(crate) decision: Option<crate::DecisionDevice>,
}

/// The native `llama_model*`, freed when its last owner drops.
///
/// [`LlamaModel`] and every context created from it hold one, because native
/// contexts keep reading the model they were created from.
pub(crate) struct ModelHandle {
    ptr: *mut c_void,
}

impl ModelHandle {
    #[inline]
    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for ModelHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: ptr came from `ffi::load_model_from_file`, checked
            // non-null on construction. Drop runs once, after every
            // `LlamaModel` and context sharing this handle is gone.
            unsafe { ffi::free_model(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl LlamaModel {
    pub(crate) fn from_decision_ptr(
        ptr: *mut c_void,
        decision: Option<crate::DecisionDevice>,
    ) -> Self {
        Self {
            handle: Arc::new(ModelHandle { ptr }),
            decision,
        }
    }

    /// Load a model from a GGUF file.
    ///
    /// `n_gpu_layers` is forwarded verbatim to llama.cpp's loader (a
    /// negative value means "all layers on the GPU"; zero keeps model layers
    /// on the CPU). For a decision configuration, use
    /// [`Self::load_decision_cpu`] or [`Self::load_decision_metal`] instead.
    pub fn load(path: &str, n_gpu_layers: i32) -> LlamaResult<Self> {
        let c_path = ffi::cstring(path, "model path")?;
        // SAFETY: `c_path` outlives the call; `n_gpu_layers` is plain
        // data. A null return surfaces as `LoadFailed`.
        let ptr = unsafe { ffi::load_model_from_file(&c_path, n_gpu_layers) };
        if ptr.is_null() {
            return Err(LlamaError::LoadFailed(path.to_string()));
        }
        let model = Self {
            handle: Arc::new(ModelHandle { ptr }),
            decision: None,
        };
        // A decision artifact must never silently enter causal generation,
        // including when old explicit GGUF metadata bypasses SDK detection.
        // The scan cannot fail: its limits belong to decision admission, and
        // must not refuse a chat model that loaded before decisions existed.
        // That includes a model that answers decisions and generates text,
        // which upstream serves as a chat model too.
        if model.is_decision_only() {
            return Err(LlamaError::InvalidInput(
                "decision artifact requires an explicit decision execution profile".into(),
            ));
        }
        Ok(model)
    }

    /// Returns the raw pointer for the `xybrid-llama` internals.
    ///
    /// `pub(crate)` so neither downstream nor docs.rs renders it as
    /// callable. Consumers stay on the safe surface.
    #[inline]
    pub(crate) fn as_ptr(&self) -> *const c_void {
        self.handle.as_ptr()
    }

    /// The shared native handle, for contexts that must keep the model loaded.
    #[inline]
    pub(crate) fn handle(&self) -> &Arc<ModelHandle> {
        &self.handle
    }

    /// A handle with no native model, for tests. Only native wrappers that
    /// reject a null model may receive it.
    #[cfg(test)]
    pub(crate) fn test_stub() -> Self {
        Self {
            handle: Arc::new(ModelHandle {
                ptr: std::ptr::null_mut(),
            }),
            decision: None,
        }
    }

    /// Tokenize `text` without special-token parsing.
    ///
    /// Returns the model's preferred token ID sequence. `add_special`
    /// controls whether the BOS token is prepended (varies per model
    /// family).
    pub fn tokenize(&self, text: &str, add_special: bool) -> LlamaResult<Vec<i32>> {
        self.tokenize_internal(text, add_special, false)
    }

    /// Tokenize `text` with special-token parsing enabled.
    ///
    /// Special tokens such as `<|im_end|>`, `<start_of_turn>`,
    /// `<end_of_turn>` are recognized and emitted as their dedicated
    /// token IDs instead of being broken into characters. Use this for
    /// chat-templated prompts and for stop sequences that reference
    /// special tokens.
    pub fn tokenize_special(&self, text: &str, add_special: bool) -> LlamaResult<Vec<i32>> {
        self.tokenize_internal(text, add_special, true)
    }

    fn tokenize_internal(
        &self,
        text: &str,
        add_special: bool,
        parse_special: bool,
    ) -> LlamaResult<Vec<i32>> {
        let text_len = i32::try_from(text.len()).map_err(|_| {
            LlamaError::InvalidInput("tokenizer input exceeds native length limit".into())
        })?;
        // SAFETY: `text` is length-delimited and outlives both calls. Probe + real call follow
        // llama.cpp's documented two-pass tokenization protocol.
        let probe = unsafe {
            ffi::tokenize_probe(self.as_ptr(), text, text_len, add_special, parse_special)
        };
        let required = probe.checked_abs().ok_or(LlamaError::TokenizationFailed)?;
        if required <= 0 {
            return Ok(Vec::new());
        }
        let capacity = required;
        let mut tokens = Vec::new();
        tokens
            .try_reserve_exact(capacity as usize)
            .map_err(|_| LlamaError::TokenizationFailed)?;
        tokens.resize(capacity as usize, 0i32);
        // SAFETY: `tokens` is writable for `capacity` i32 elements.
        let result = unsafe {
            ffi::tokenize_into(
                self.as_ptr(),
                text,
                text_len,
                tokens.as_mut_ptr(),
                capacity,
                add_special,
                parse_special,
            )
        };
        if result < 0 || result > capacity {
            return Err(LlamaError::TokenizationFailed);
        }
        tokens.truncate(result as usize);
        Ok(tokens)
    }

    /// Detokenize `tokens` to a UTF-8 string, rendering special tokens
    /// (e.g. `<|im_end|>`) verbatim in their text form.
    ///
    /// The pieces are joined as bytes and decoded once, so a character that a
    /// byte-level vocabulary splits across tokens survives. Bytes that cannot
    /// be UTF-8 become U+FFFD. A character the tokens leave unfinished at the
    /// end (the budget ran out between its bytes) has no text and is dropped,
    /// as the streaming callback never receives one either. In `generate_raw`,
    /// which keeps the final EOG token, a character left unfinished directly
    /// before it decodes as `�` followed by the EOG text instead, because the
    /// EOG's bytes follow it in the same call.
    pub fn detokenize(&self, tokens: &[i32]) -> LlamaResult<String> {
        let mut bytes = Vec::new();
        let mut buf = vec![0u8; 256];
        for &token in tokens {
            bytes.extend_from_slice(self.piece_bytes(token, &mut buf));
        }
        let mut decoder = Utf8Decoder::default();
        let text = decoder.push(&bytes).into_owned();
        decoder.discard_unfinished();
        Ok(text)
    }

    /// Write `token`'s piece, special tokens rendered, into `buf`, growing it
    /// when the piece does not fit, and return the bytes written.
    fn piece_bytes<'b>(&self, token: i32, buf: &'b mut Vec<u8>) -> &'b [u8] {
        // SAFETY: `buf` is writable for `buf.len()` bytes.
        let mut len = unsafe {
            ffi::token_to_piece(
                self.as_ptr(),
                token,
                buf.as_mut_ptr() as *mut std::os::raw::c_char,
                buf.len(),
                0,
                true,
            )
        };
        if len < 0 {
            // llama.cpp returns the size a piece needs, negated, when `buf` is
            // too small for it.
            buf.resize(len.unsigned_abs() as usize, 0);
            // SAFETY: as above, after the resize.
            len = unsafe {
                ffi::token_to_piece(
                    self.as_ptr(),
                    token,
                    buf.as_mut_ptr() as *mut std::os::raw::c_char,
                    buf.len(),
                    0,
                    true,
                )
            };
        }
        let len = usize::try_from(len).unwrap_or(0).min(buf.len());
        &buf[..len]
    }

    /// BOS (beginning-of-sequence) token.
    pub fn token_bos(&self) -> i32 {
        // SAFETY: the handle keeps the model pointer live.
        unsafe { ffi::token_bos(self.as_ptr()) }
    }

    /// Primary EOS token. For end-of-generation checks across modern
    /// multi-EOG vocabularies, prefer [`Self::vocab_is_eog`].
    pub fn token_eos(&self) -> i32 {
        // SAFETY: the handle keeps the model pointer live.
        unsafe { ffi::token_eos(self.as_ptr()) }
    }

    /// True when `token` is registered as an end-of-generation token in
    /// the model vocabulary. Covers ALL EOG tokens (Llama 3:
    /// `<|eot_id|>` + `<|end_of_text|>`; Gemma: `<end_of_turn>`;
    /// Qwen: `<|im_end|>` + `<|endoftext|>`).
    pub fn vocab_is_eog(&self, token: i32) -> bool {
        // SAFETY: the handle keeps the model pointer live.
        unsafe { ffi::vocab_is_eog(self.as_ptr(), token) }
    }

    /// True when tokenizing with `add_special` prepends the BOS token.
    ///
    /// Reads the GGUF `tokenizer.ggml.add_bos_token` flag. When it is
    /// unset (LFM3), the BOS token only reaches the model if the prompt
    /// text carries it, which is how the model's chat template renders
    /// `bos_token`.
    pub fn adds_bos(&self) -> bool {
        // SAFETY: the handle keeps the model pointer live.
        unsafe { ffi::vocab_get_add_bos(self.as_ptr()) }
    }

    /// Vocabulary size.
    pub fn n_vocab(&self) -> usize {
        // SAFETY: the handle keeps the model pointer live.
        unsafe { ffi::n_vocab(self.as_ptr()) as usize }
    }

    /// Returns `true` for fully recurrent architectures (Mamba, RWKV).
    /// Most callers want [`Self::has_recurrent_state`] instead — it
    /// additionally covers hybrid models (LFM2, Qwen35, Granite-hybrid,
    /// …) that share the same KV-cache truncation hazard.
    pub fn is_recurrent(&self) -> bool {
        // SAFETY: the handle keeps the model pointer live.
        unsafe { ffi::model_is_recurrent(self.as_ptr()) }
    }

    /// Returns `true` for any model with recurrent state — fully
    /// recurrent (Mamba, RWKV) or hybrid (LFM2 / LFM2MOE, Qwen35 /
    /// Qwen35MOE, Granite-hybrid, …). Callers that manipulate the KV
    /// cache by position — in particular the multi-turn prefix-reuse
    /// path in `LlamaCppBackend::prepare_kv_cache_and_get_tail` — must
    /// skip those optimisations on these models and full-clear the
    /// cache between turns instead. Truncating recurrent state
    /// mid-sequence leaves the residual state inconsistent with the new
    /// prefix length and `llama_decode` fails on the diverging tail
    /// (wrapper error code -3 — see [`LlamaError::DecodeFailed`]).
    pub fn has_recurrent_state(&self) -> bool {
        // SAFETY: the handle keeps the model pointer live.
        unsafe { ffi::model_has_recurrent_state(self.as_ptr()) }
    }

    /// The model's built-in chat template, if any, from GGUF metadata.
    /// Returns `None` when the model doesn't embed a template — callers
    /// fall back to their preferred default (commonly ChatML).
    pub fn chat_template(&self) -> Option<String> {
        // SAFETY: the handle keeps the model pointer live. The returned C
        // string is owned by llama.cpp; we copy it into an owned String
        // before any further C-side mutation could invalidate it.
        let ptr = unsafe { ffi::model_chat_template(self.as_ptr()) };
        if ptr.is_null() {
            return None;
        }
        // SAFETY: ptr is a non-null, NUL-terminated C string owned by
        // llama.cpp, valid for the model's lifetime.
        unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .ok()
            .map(|s| s.to_string())
    }
}

// Send + Sync audit (epic Open decision §3 / brief Phase 2.9).
//
// Classification of every `llama_model_*_c` symbol consumed via
// `ffi::*` and called above:
//
//   - llama_load_model_from_file_c  : constructor, never aliased
//   - llama_free_model_c            : Drop only, never aliased
//   - llama_tokenize_c              : read-only over model vocab; the
//                                     mutable write target is the caller's
//                                     out-buffer, not model state
//   - llama_token_to_piece_c        : read-only over model vocab + writes
//                                     to caller's out-buffer
//   - llama_token_bos_c             : read-only
//   - llama_token_eos_c             : read-only
//   - llama_vocab_is_eog_c          : read-only
//   - llama_vocab_get_add_bos_c     : read-only
//   - llama_model_chat_template_c   : read-only (returns interior C string)
//   - llama_n_vocab_c               : read-only
//   - llama_model_is_recurrent_c    : read-only
//   - llama_model_has_recurrent_state_c : read-only
//   - llama_format_chat_with_model_c    : read-only over model template;
//                                         writes to caller's out-buffer
//
// All non-constructor / non-Drop symbols are read-only against the model
// handle. There is no quantization or reload path exposed in this surface
// that would mutate the model in-place. `Send + Sync` is therefore sound.
//
// Quantization paths in llama.cpp DO mutate model state, but they are not
// reachable through this safe surface (no symbol for them is in
// `llama-cpp-sys::bindings`). If a future binding adds one, this audit
// must be re-run before the symbol joins the allowlist.
//
// The audit applies to `ModelHandle`, which owns the pointer. `LlamaModel`
// is `Send + Sync` through its `Arc`, which contexts on other threads share.
unsafe impl Send for ModelHandle {}
unsafe impl Sync for ModelHandle {}
