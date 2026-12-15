//! Offline speech recognition with transcribe.cpp, using xybrid's ggml.

use std::ffi::{c_char, CStr, CString};
use std::fmt;
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::sync::Mutex;

use xybrid_transcribe_sys::bindings as ffi;

use crate::audio::decode_wav_audio;
use crate::ir::{
    Envelope, EnvelopeKind, TimestampGranularity, TranscriptSpan, TranscriptTimestamps,
};
use crate::runtime_adapter::{AdapterError, AdapterResult, ModelRuntime};

/// Loads one GGUF speech recognition model and transcribes complete audio envelopes.
#[derive(Default)]
pub struct TranscribeCppRuntime {
    // The native session may change threads, but its result buffers may only
    // be accessed by one caller at a time.
    loaded: Option<(PathBuf, Mutex<Session>)>,
}

impl fmt::Debug for TranscribeCppRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscribeCppRuntime")
            .field("loaded", &self.loaded.is_some())
            .finish_non_exhaustive()
    }
}

impl ModelRuntime for TranscribeCppRuntime {
    fn name(&self) -> &str {
        "transcribecpp"
    }

    fn supported_formats(&self) -> Vec<&str> {
        vec!["gguf"]
    }

    fn is_loaded(&self, model_path: &Path) -> bool {
        self.loaded
            .as_ref()
            .is_some_and(|(path, _)| path == model_path)
    }

    fn load(&mut self, model_path: &Path) -> AdapterResult<()> {
        if !self.is_loaded(model_path) {
            // Free the old weights before allocating the next model on mobile.
            self.loaded = None;
            let session = Session::open(model_path)?;
            self.loaded = Some((model_path.to_owned(), Mutex::new(session)));
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn execute(&mut self, input: &Envelope) -> AdapterResult<Envelope> {
        let EnvelopeKind::Audio(bytes) = &input.kind else {
            return Err(AdapterError::InvalidInput(
                "transcribe.cpp expects an audio envelope".into(),
            ));
        };
        let (_, session) = self
            .loaded
            .as_mut()
            .ok_or_else(|| AdapterError::ModelNotLoaded("No transcribe.cpp model loaded".into()))?;
        let session = session.get_mut().map_err(|_| {
            AdapterError::RuntimeError("transcribe.cpp session lock poisoned".into())
        })?;
        let pcm = decode_wav_audio(bytes, 16_000, 1)
            .map_err(|e| AdapterError::InvalidInput(format!("Audio decode failed: {e}")))?;
        session.transcribe(&pcm)
    }
}

/// Owns a session and the model loaded by transcribe_open.
struct Session(NonNull<ffi::transcribe_session>);

// SAFETY: transcribe.h permits moving an idle session between threads. Only
// &mut Session can run inference, and no result borrows escape a call.
unsafe impl Send for Session {}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: ours is the sole owner, and all borrows have ended.
        unsafe { ffi::transcribe_session_free(self.0.as_ptr()) };
    }
}

impl Session {
    fn open(path: &Path) -> AdapterResult<Self> {
        let path = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|_| AdapterError::InvalidInput("Model path contains a null byte".into()))?;
        let mut session = ptr::null_mut();
        // SAFETY: the init function initializes the entire ABI struct. All
        // input storage and the output slot outlive the synchronous open.
        let status = unsafe {
            let mut params = MaybeUninit::uninit();
            ffi::transcribe_model_load_params_init(params.as_mut_ptr());
            let mut params = params.assume_init();
            params.backend = ffi::transcribe_backend_request::TRANSCRIBE_BACKEND_CPU;
            ffi::transcribe_open(path.as_ptr(), &params, ptr::null(), &mut session)
        };
        if status != ffi::transcribe_status::TRANSCRIBE_OK {
            return Err(AdapterError::ModelNotLoaded(format!(
                "transcribe.cpp: {}",
                status_text(status)
            )));
        }
        NonNull::new(session).map(Self).ok_or_else(|| {
            AdapterError::ModelNotLoaded("transcribe.cpp opened a null session".into())
        })
    }

    fn transcribe(&mut self, pcm: &[f32]) -> AdapterResult<Envelope> {
        let count = i32::try_from(pcm.len()).map_err(|_| {
            AdapterError::InvalidInput("Audio exceeds the transcribe.cpp sample count limit".into())
        })?;
        // SAFETY: the model and session are live and exclusively borrowed.
        // Native run uses the input only for this call; null params select
        // transcription and the richest supported timestamp granularity.
        let status =
            unsafe { ffi::transcribe_run(self.0.as_ptr(), pcm.as_ptr(), count, ptr::null()) };
        check_result(status)?;

        // SAFETY: the native result belongs to the session and remains valid
        // until the next run. All returned text and rows are copied first.
        let text = unsafe { copy_text(ffi::transcribe_full_text(self.0.as_ptr()))? };
        Ok(transcript_envelope(text, self.timestamps()))
    }

    fn timestamps(&self) -> AdapterResult<Option<TranscriptTimestamps>> {
        use ffi::transcribe_timestamp_kind as Kind;

        let session = self.0.as_ptr();
        // SAFETY: the run has completed, and no call mutates its results while
        // the handle is borrowed. Each table is paired with its ABI row initializer,
        // count and accessor. Returned rows are copied before the borrow ends.
        unsafe {
            let granularity = match ffi::transcribe_returned_timestamp_kind(session) {
                Kind::TRANSCRIBE_TIMESTAMPS_NONE => return Ok(None),
                Kind::TRANSCRIBE_TIMESTAMPS_SEGMENT => TimestampGranularity::Segment,
                Kind::TRANSCRIBE_TIMESTAMPS_WORD => TimestampGranularity::Word,
                Kind::TRANSCRIBE_TIMESTAMPS_TOKEN => TimestampGranularity::Token,
                other => {
                    return Err(AdapterError::InferenceFailed(format!(
                        "Unknown transcribe.cpp timestamp kind: {}",
                        other.0
                    )))
                }
            };
            let segments = read_rows(
                session,
                ffi::transcribe_n_segments(session),
                ffi::transcribe_segment_init,
                ffi::transcribe_get_segment,
                |row| (row.text, row.t0_ms, row.t1_ms),
            )?;
            let words = if granularity != TimestampGranularity::Segment {
                read_rows(
                    session,
                    ffi::transcribe_n_words(session),
                    ffi::transcribe_word_init,
                    ffi::transcribe_get_word,
                    |row| (row.text, row.t0_ms, row.t1_ms),
                )?
            } else {
                Vec::new()
            };
            let tokens = if granularity == TimestampGranularity::Token {
                read_rows(
                    session,
                    ffi::transcribe_n_tokens(session),
                    ffi::transcribe_token_init,
                    ffi::transcribe_get_token,
                    |row| (row.text, row.t0_ms, row.t1_ms),
                )?
            } else {
                Vec::new()
            };
            Ok(Some(TranscriptTimestamps {
                granularity,
                segments,
                words,
                tokens,
            }))
        }
    }
}

fn transcript_envelope(
    text: String,
    timestamps: AdapterResult<Option<TranscriptTimestamps>>,
) -> Envelope {
    let mut output = Envelope::new(EnvelopeKind::Text(text));
    let encoded = timestamps.and_then(|timing| {
        timing
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(|e| AdapterError::SerializationError(e.to_string()))
    });
    let (key, value) = match encoded {
        Ok(Some(json)) => (Envelope::TRANSCRIPT_TIMESTAMPS_METADATA_KEY, json),
        Ok(None) => return output,
        Err(error) => (
            Envelope::TRANSCRIPT_TIMESTAMPS_ERROR_METADATA_KEY,
            error.to_string(),
        ),
    };
    output.metadata.insert(key.into(), value);
    output
}

/// # Safety
/// The count, initializer and getter must describe the same row table of the
/// live, unmodified session. The initializer must initialize all fields of R.
/// The projection must return a session-owned NUL-terminated text pointer.
unsafe fn read_rows<R>(
    session: *const ffi::transcribe_session,
    count: i32,
    init: unsafe extern "C" fn(*mut R),
    get: unsafe extern "C" fn(
        *const ffi::transcribe_session,
        i32,
        *mut R,
    ) -> ffi::transcribe_status,
    fields: impl Fn(R) -> (*const c_char, i64, i64),
) -> AdapterResult<Vec<TranscriptSpan>> {
    (0..count)
        .map(|index| {
            let mut row = MaybeUninit::uninit();
            // SAFETY: the caller paired init/get with this table and index is in range.
            let (text, start_ms, end_ms) = unsafe {
                init(row.as_mut_ptr());
                check_result(get(session, index, row.as_mut_ptr()))?;
                fields(row.assume_init())
            };
            // SAFETY: row text is valid for the duration of this read.
            Ok(TranscriptSpan {
                text: unsafe { copy_text(text)? },
                start_ms,
                end_ms,
            })
        })
        .collect()
}

/// # Safety
/// A non-null pointer must address a live, NUL-terminated native result.
unsafe fn copy_text(text: *const c_char) -> AdapterResult<String> {
    if text.is_null() {
        return Err(AdapterError::InferenceFailed(
            "Missing transcribe.cpp result text".into(),
        ));
    }
    // SAFETY: caller guarantees the lifetime and termination. Subword tokens
    // may contain only part of a UTF-8 sequence, so display them lossily.
    Ok(unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned())
}

fn status_text(status: ffi::transcribe_status) -> String {
    // SAFETY: the native library returns a static C string for every status.
    unsafe { CStr::from_ptr(ffi::transcribe_status_string(status.0 as i32)) }
        .to_string_lossy()
        .into_owned()
}

fn check_result(status: ffi::transcribe_status) -> AdapterResult<()> {
    use ffi::transcribe_status as Status;
    match status {
        Status::TRANSCRIBE_OK => Ok(()),
        Status::TRANSCRIBE_ERR_INVALID_ARG
        | Status::TRANSCRIBE_ERR_INPUT_TOO_SHORT
        | Status::TRANSCRIBE_ERR_INPUT_TOO_LONG => {
            Err(AdapterError::InvalidInput(status_text(status)))
        }
        Status::TRANSCRIBE_ERR_ABORTED => Err(AdapterError::Cancelled),
        // Partial text from a truncated or repeating decode is not a completed batch result.
        other => Err(AdapterError::InferenceFailed(status_text(other))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_text_and_unloaded_model() {
        let mut runtime = TranscribeCppRuntime::default();
        let text = Envelope::new(EnvelopeKind::Text("hello".into()));
        assert!(matches!(
            runtime.execute(&text),
            Err(AdapterError::InvalidInput(_))
        ));
        let audio = Envelope::new(EnvelopeKind::Audio(Vec::new()));
        assert!(matches!(
            runtime.execute(&audio),
            Err(AdapterError::ModelNotLoaded(_))
        ));
    }

    #[test]
    fn a_partial_decode_is_never_reported_as_complete() {
        for status in [
            ffi::transcribe_status::TRANSCRIBE_ERR_OUTPUT_TRUNCATED,
            ffi::transcribe_status::TRANSCRIBE_ERR_OUTPUT_REPETITION,
        ] {
            assert!(matches!(
                check_result(status),
                Err(AdapterError::InferenceFailed(_))
            ));
        }
    }

    #[test]
    fn failed_alignment_keeps_transcript_and_records_cause() {
        let output = transcript_envelope(
            "hello".into(),
            Err(AdapterError::InferenceFailed(
                "unsupported timestamp kind".into(),
            )),
        );
        assert!(matches!(output.kind, EnvelopeKind::Text(text) if text == "hello"));
        assert!(
            output.metadata[Envelope::TRANSCRIPT_TIMESTAMPS_ERROR_METADATA_KEY]
                .contains("unsupported timestamp kind")
        );
        assert!(!output
            .metadata
            .contains_key(Envelope::TRANSCRIPT_TIMESTAMPS_METADATA_KEY));
    }
}
