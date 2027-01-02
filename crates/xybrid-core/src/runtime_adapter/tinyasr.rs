//! Batch speech recognition with the vendored TinyASR engine.
//!
//! One language pack plus Silero VAD transcribes a complete recording and
//! times every word. The engine is Rust and CPU only, with no ggml. It never
//! guesses the language: each request runs in the one its `language` metadata
//! names, which the executor fills from the bundle when the caller gives none.
//!
//! Live transcription is not wired up: the engine's own streaming session does
//! not fit the fixed audio windows `StreamSession` feeds its runtimes.

use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use tinyasr::{Files, Models, Transcription, Word};

use crate::audio::decode_wav_audio;
use crate::ir::{
    Envelope, EnvelopeKind, TimestampGranularity, TranscriptSpan, TranscriptTimestamps,
};
use crate::runtime_adapter::{AdapterError, AdapterResult, ModelRuntime};

/// Upstream advises one thread per fast core, since slower cores hold the others
/// back. It measured twice the speed with four on an Apple M5 Pro, and no gain
/// past two on a Snapdragon 8 Elite.
const MAX_THREADS: usize = 4;

/// Samples given to the engine per push. It drops the audio behind each
/// sentence it returns by shifting its buffer, so a recording pushed whole
/// would be held twice and moved once per sentence.
const PUSH_SAMPLES: usize = 30 * tinyasr::SAMPLE_RATE as usize;

/// Largest size a gzipped language pack may expand to. Published packs expand
/// to at most 50 MB; the cap stops a corrupt or hostile file from exhausting
/// memory.
const MAX_UNPACKED_PACK_BYTES: u64 = 128 * 1024 * 1024;

/// The same for the Silero VAD model, which is about 2 MB.
const MAX_UNPACKED_VAD_BYTES: u64 = 16 * 1024 * 1024;

const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

/// Loads one TinyASR language pack and transcribes complete audio envelopes.
pub struct TinyAsrRuntime {
    vad_path: PathBuf,
    loaded: Option<(PathBuf, Models)>,
}

impl TinyAsrRuntime {
    /// Create an empty runtime that finds speech with the Silero VAD model at
    /// `vad_path` (ONNX v5 or v6, optionally gzipped).
    #[must_use]
    pub fn new(vad_path: impl Into<PathBuf>) -> Self {
        Self {
            vad_path: vad_path.into(),
            loaded: None,
        }
    }

    /// The Silero VAD model this runtime loads beside a language pack.
    #[must_use]
    pub fn vad_path(&self) -> &Path {
        &self.vad_path
    }
}

impl fmt::Debug for TinyAsrRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TinyAsrRuntime")
            .field("loaded", &self.loaded.is_some())
            .finish_non_exhaustive()
    }
}

impl ModelRuntime for TinyAsrRuntime {
    fn name(&self) -> &str {
        "tinyasr"
    }

    fn supported_formats(&self) -> Vec<&str> {
        vec!["tzf", "tzf.gz"]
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
            let models = open(model_path, &self.vad_path)?;
            self.loaded = Some((model_path.to_owned(), models));
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn execute(&mut self, input: &Envelope) -> AdapterResult<Envelope> {
        let EnvelopeKind::Audio(bytes) = &input.kind else {
            return Err(AdapterError::InvalidInput(
                "TinyASR expects an audio envelope".into(),
            ));
        };
        let (_, models) = self
            .loaded
            .as_ref()
            .ok_or_else(|| AdapterError::ModelNotLoaded("No TinyASR model loaded".into()))?;
        let language = input
            .metadata
            .get("language")
            .map(|value| value.trim())
            .unwrap_or_default();
        // The engine rejects nothing but the language here, and its message
        // points at an API xybrid does not expose.
        let mut transcription = Transcription::new(models, language, tinyasr::DEFAULT_BEAM)
            .map_err(|_| {
                AdapterError::InvalidInput(format!(
                    "TinyASR recognizes one language per request, and this model does not have \
                     {language:?}. Set 'language' to one of: {}",
                    models.langs().join(", ")
                ))
            })?;
        let pcm = decode_wav_audio(bytes, tinyasr::SAMPLE_RATE, 1)
            .map_err(|e| AdapterError::InvalidInput(format!("Audio decode failed: {e}")))?;
        let mut pieces = Vec::new();
        for samples in pcm.chunks(PUSH_SAMPLES) {
            transcription.push(samples);
            pieces.extend(transcription.by_ref());
        }
        transcription.finish();
        pieces.extend(transcription.by_ref());
        transcript_envelope(pieces.into_iter())
    }
}

fn open(model_path: &Path, vad_path: &Path) -> AdapterResult<Models> {
    let failed = |reason: &str| {
        AdapterError::ModelNotLoaded(format!("TinyASR: {}: {reason}", model_path.display()))
    };
    let mut models = if is_gzip(model_path)? || is_gzip(vad_path)? {
        Models::load(Files {
            asr: &read_unpacked(model_path, MAX_UNPACKED_PACK_BYTES)?,
            vad: &read_unpacked(vad_path, MAX_UNPACKED_VAD_BYTES)?,
        })
    } else {
        // Streams the weights, so the raw file is never in memory beside them.
        Models::load_file(model_path, vad_path)
    }
    .map_err(failed)?;
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    models.set_threads(cores.min(MAX_THREADS));
    Ok(models)
}

fn read_error(path: &Path, error: std::io::Error) -> AdapterError {
    AdapterError::ModelNotLoaded(format!("TinyASR cannot read {}: {error}", path.display()))
}

fn is_gzip(path: &Path) -> AdapterResult<bool> {
    let mut head = Vec::with_capacity(GZIP_MAGIC.len());
    File::open(path)
        .and_then(|file| file.take(GZIP_MAGIC.len() as u64).read_to_end(&mut head))
        .map_err(|e| read_error(path, e))?;
    Ok(head == GZIP_MAGIC)
}

/// Reads a model file, unpacking it when it is gzipped, to at most `limit`
/// bytes.
fn read_unpacked(path: &Path, limit: u64) -> AdapterResult<Vec<u8>> {
    if !is_gzip(path)? {
        return std::fs::read(path).map_err(|e| read_error(path, e));
    }
    let file = File::open(path).map_err(|e| read_error(path, e))?;
    unpack(BufReader::new(file), limit).map_err(|e| read_error(path, e))
}

fn unpack(gzip: impl Read, limit: u64) -> std::io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(gzip)
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(std::io::Error::other(format!(
            "expands past the {limit} byte limit"
        )));
    }
    Ok(bytes)
}

/// Join the engine's pieces, each a stretch of speech cut at pauses, into the
/// transcript, with one timed segment per piece.
fn transcript_envelope(pieces: impl Iterator<Item = Vec<Word>>) -> AdapterResult<Envelope> {
    let mut text = String::new();
    let mut segments = Vec::new();
    let mut words = Vec::new();
    for piece in pieces {
        let (Some(first), Some(last)) = (piece.first(), piece.last()) else {
            continue;
        };
        let (start_ms, end_ms) = (millis(first.start), millis(last.end));
        let joins_previous = first.join;
        let mut segment = String::new();
        for word in piece {
            // Khmer syllables and Chinese characters are timed one by one but
            // written without spaces.
            if !segment.is_empty() && !word.join {
                segment.push(' ');
            }
            segment.push_str(&word.text);
            words.push(TranscriptSpan {
                start_ms: millis(word.start),
                end_ms: millis(word.end),
                text: word.text,
            });
        }
        if !text.is_empty() && !joins_previous {
            text.push(' ');
        }
        text.push_str(&segment);
        segments.push(TranscriptSpan {
            text: segment,
            start_ms,
            end_ms,
        });
    }
    let timestamps = serde_json::to_string(&TranscriptTimestamps {
        granularity: TimestampGranularity::Word,
        segments,
        words,
        tokens: Vec::new(),
    })
    .map_err(|e| AdapterError::SerializationError(e.to_string()))?;
    let mut output = Envelope::new(EnvelopeKind::Text(text));
    output.metadata.insert(
        Envelope::TRANSCRIPT_TIMESTAMPS_METADATA_KEY.into(),
        timestamps,
    );
    Ok(output)
}

fn millis(seconds: f32) -> i64 {
    (f64::from(seconds) * 1000.0).round() as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn word(text: &str, start: f32, end: f32, join: bool) -> Word {
        Word {
            text: text.into(),
            start,
            end,
            join,
        }
    }

    fn gzip(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap()
    }

    #[test]
    fn rejects_text_and_unloaded_model() {
        let mut runtime = TinyAsrRuntime::new("vad.onnx");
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
    fn missing_and_invalid_files_name_the_file_and_leave_nothing_loaded() {
        let dir = tempfile::tempdir().unwrap();
        let (model, vad) = (dir.path().join("model.tzf"), dir.path().join("vad.onnx"));
        let mut runtime = TinyAsrRuntime::new(&vad);
        let error = runtime.load(&model).unwrap_err().to_string();
        assert!(error.contains("model.tzf"), "{error}");

        for bytes in [b"not a model".to_vec(), gzip(b"not a model")] {
            std::fs::write(&model, &bytes).unwrap();
            std::fs::write(&vad, &bytes).unwrap();
            assert!(matches!(
                runtime.load(&model),
                Err(AdapterError::ModelNotLoaded(_))
            ));
            assert!(!runtime.is_loaded(&model));
        }
    }

    #[test]
    fn a_gzipped_vad_model_is_held_to_its_own_smaller_limit() {
        let dir = tempfile::tempdir().unwrap();
        let (model, vad) = (dir.path().join("model.tzf.gz"), dir.path().join("vad.gz"));
        std::fs::write(&model, gzip(b"not a model")).unwrap();
        // A size a language pack may have.
        let zeros = vec![0; MAX_UNPACKED_VAD_BYTES as usize + 1];
        std::fs::write(&vad, gzip(&zeros)).unwrap();

        let error = TinyAsrRuntime::new(&vad).load(&model).unwrap_err();
        let error = error.to_string();
        assert!(error.contains("vad.gz"), "{error}");
        assert!(error.contains("limit"), "{error}");
    }

    #[test]
    fn unpacking_stops_at_the_limit() {
        let packed = gzip(&[7; 100]);
        assert_eq!(unpack(packed.as_slice(), 100).unwrap(), [7; 100]);
        assert!(unpack(packed.as_slice(), 99).is_err());
    }

    #[test]
    fn joins_pieces_and_keeps_unspaced_scripts_together() {
        let output = transcript_envelope(
            vec![
                vec![
                    word("Hello,", 0.52, 0.9, false),
                    word("you.", 1.0, 1.24, false),
                ],
                Vec::new(),
                vec![word("你", 2.0, 2.2, false), word("好", 2.2, 2.4, true)],
            ]
            .into_iter(),
        )
        .unwrap();
        assert!(matches!(&output.kind, EnvelopeKind::Text(text) if text == "Hello, you. 你好"));
        let timing: TranscriptTimestamps =
            serde_json::from_str(&output.metadata[Envelope::TRANSCRIPT_TIMESTAMPS_METADATA_KEY])
                .unwrap();
        assert_eq!(timing.granularity, TimestampGranularity::Word);
        assert_eq!(timing.words.len(), 4);
        assert_eq!(
            timing.segments,
            [
                TranscriptSpan {
                    text: "Hello, you.".into(),
                    start_ms: 520,
                    end_ms: 1240
                },
                TranscriptSpan {
                    text: "你好".into(),
                    start_ms: 2000,
                    end_ms: 2400
                },
            ]
        );
    }
}
