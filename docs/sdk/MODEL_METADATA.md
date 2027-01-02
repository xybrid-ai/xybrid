# model_metadata.json Reference

> Every model directory must contain a `model_metadata.json` file that tells xybrid how to execute the model.
>
> **JSON Schema**: [`model_metadata.schema.json`](model_metadata.schema.json) — use with your editor for validation and autocomplete.

## Top-Level Structure

```json
{
  "model_id": "string (required)",
  "version": "string (required)",
  "description": "string (optional)",
  "execution_template": { "type": "..." },
  "preprocessing": [],
  "postprocessing": [],
  "files": ["model.onnx"],
  "metadata": {},
  "voices": null,
  "max_chunk_chars": null,
  "trim_trailing_samples": null
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model_id` | string | yes | Unique model identifier (e.g., `"kokoro-82m"`) |
| `version` | string | yes | Model version (e.g., `"1.0"`) |
| `description` | string | no | Human-readable description |
| `execution_template` | object | yes | Defines the model format and runtime — see [Execution Templates](#execution-templates) |
| `preprocessing` | array | no | Steps applied to input before model execution — see [Preprocessing Steps](#preprocessing-steps) |
| `postprocessing` | array | no | Steps applied to model output — see [Postprocessing Steps](#postprocessing-steps) |
| `files` | string[] | yes | All files in the model bundle (used for cache validation) |
| `metadata` | object | no | Arbitrary key-value metadata (task, architecture, license, etc.) |
| `voices` | object | no | Voice configuration for TTS models — see [Voice Configuration](#voice-configuration) |
| `max_chunk_chars` | integer | no | Maximum characters per TTS chunk (default: 350) |
| `trim_trailing_samples` | integer | no | Audio samples to trim per TTS chunk (default: 0) |

---

## Execution Templates

The `execution_template` field defines what model format to load and which runtime to use. Each type is identified by the `"type"` discriminator.

### `Onnx`

ONNX model execution via ONNX Runtime. The most common format.

```json
{
  "type": "Onnx",
  "model_file": "model.onnx"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model_file` | string | yes | Path to `.onnx` file (relative to model directory) |

### `Gguf`

GGUF model execution for local LLMs via llama.cpp.

```json
{
  "type": "Gguf",
  "model_file": "model-Q4_K_M.gguf",
  "chat_template": null,
  "context_length": 4096
}
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `model_file` | string | yes | — | Path to `.gguf` file |
| `chat_template` | string | no | `null` | Path to chat template JSON file |
| `context_length` | integer | no | `4096` | Maximum context length in tokens |

llama.cpp reserves the KV cache for all `context_length` tokens when the model
loads, so memory follows this value, not the prompt length. When xybrid
generates the file itself (a Hugging Face repo without one, `--model-file`,
`fromModelFile`, `xybrid init`), `context_length` is the model's native context
capped at 4,096 tokens, and the native value is recorded as
`metadata.max_context_length`. Uncapped, LFM3 1.7B's 262,144 tokens would
reserve about 5.9 GB of KV cache.

To allow longer conversations, raise `context_length` in the generated file. It
is written next to the GGUF for `--model-file` and `fromModelFile`, and to the
model's cache directory for Hugging Face repos
(`xybrid fetch --huggingface <repo>` prints it). `xybrid run --model-file`
regenerates the metadata on every run instead of reading the file, so run the
edited directory with `xybrid run --directory`.

### `TranscribeCpp`

Use this template for batch speech recognition with a transcribe.cpp GGUF.
The required `model_file` is relative to the bundle root. Enable
`asr-transcribecpp` in Cargo or `--//:asr_transcribecpp=true` in Bazel.

```json
{
  "type": "TranscribeCpp",
  "model_file": "parakeet.gguf"
}
```

Pass a recording as an audio envelope. The CPU runtime returns transcript
text and, when the model supplies alignment, timestamps in milliseconds
from the beginning of the recording.

### `TinyAsr`

Use this template for batch speech recognition with
[TinyASR](https://huggingface.co/TelegramMessenger/TinyASR), Telegram's compact
speech models. Enable `asr-tinyasr` in Cargo. It has no Bazel flag yet, so the
prebuilt SDKs do not include it.

```json
{
  "type": "TinyAsr",
  "model_file": "en-ru-uk.tzf.gz",
  "vad_file": "silero_vad.onnx.gz",
  "language": "en"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model_file` | string | yes | Language pack, `.tzf` or `.tzf.gz` |
| `vad_file` | string | yes | Silero VAD model (ONNX v5 or v6), optionally gzipped |
| `language` | string | yes | Language used when a request names none; one of the pack's codes |

Pass a recording as an audio envelope. The CPU runtime returns punctuated text
with segment and word timestamps in milliseconds from the beginning of the
recording. Set the envelope's `language` metadata to choose another of the
pack's languages. In a pack with regional variants, a plain code such as `en`
selects the first one. TinyASR does not detect the language, and a code the
pack lacks is an error that lists the ones it has. Live transcription is not
supported with this template.

Uncompressed files use less memory while loading, because a gzipped pack is
unpacked in memory first.

On 32-bit ARM Linux and Android the engine needs NEON, which Rust's `armv7`
targets leave off: build with `-C target-feature=+neon`.

### `ZzzPhonon`

Phonon speech from one GGUF through the opt-in `tts-zzz` CPU backend. The
`model_file` field is required; optional bundled voice, language and sampling
settings use the engine defaults when omitted. Temperature `0` selects the
bundle's default. See [Phonon speech](PHONON.md) for metadata, request overrides,
streaming, cancellation and custom native builds.

### `SafeTensors`

SafeTensors model execution via Candle (pure Rust). Used for Whisper models.

```json
{
  "type": "SafeTensors",
  "model_file": "model.safetensors",
  "architecture": "whisper",
  "config_file": "config.json",
  "tokenizer_file": "tokenizer.json"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model_file` | string | yes | Path to `.safetensors` file |
| `architecture` | string | no | Model architecture for routing (e.g., `"whisper"`) |
| `config_file` | string | no | Path to model configuration JSON |
| `tokenizer_file` | string | no | Path to tokenizer JSON |

### `CoreMl`

CoreML model execution (Apple platforms only).

```json
{
  "type": "CoreMl",
  "model_file": "model.mlmodel"
}
```

### `TfLite`

TensorFlow Lite model execution (mobile).

```json
{
  "type": "TfLite",
  "model_file": "model.tflite"
}
```

### `LiteRtLm`

Legacy LiteRT-LM metadata, retained for serialization compatibility. The current
browser SDK (`@xybrid/web`) uses `Gguf` and rejects this template;
native runtimes reject this template with an explicit error.

```json
{
  "type": "LiteRtLm",
  "model_file": "model.litertlm",
  "context_length": 2048
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model_file` | string | yes | Path to `.litertlm` file (relative to model directory) |
| `context_length` | integer | no | Legacy context length in tokens; omit when unset. Must be at least 1 when present |

### `ModelGraph`

Multi-model DAG execution (pipeline of multiple models in a single bundle).

```json
{
  "type": "ModelGraph",
  "stages": [
    {
      "name": "encoder",
      "model_file": "encoder.onnx",
      "execution_mode": { "type": "SingleShot" },
      "inputs": ["audio"],
      "outputs": ["encoder_output"],
      "config": {}
    },
    {
      "name": "decoder",
      "model_file": "decoder.onnx",
      "execution_mode": {
        "type": "Autoregressive",
        "max_tokens": 256,
        "start_token_id": 1,
        "end_token_id": 2,
        "repetition_penalty": 1.1
      },
      "inputs": ["encoder_output"],
      "outputs": ["text"],
      "config": {}
    }
  ],
  "config": {}
}
```

#### Execution Modes

Each stage in a `ModelGraph` has an `execution_mode`:

| Mode | Description | Use Case |
|------|-------------|----------|
| `SingleShot` | Run the model once (default) | Encoders, classifiers |
| `Autoregressive` | Loop until end token | Text generation, decoding |
| `WhisperDecoder` | Whisper-specific with KV cache | Whisper ASR |
| `IterativeRefinement` | Multiple passes with schedule | Diffusion models |

### `ChoiceScorer`

A decision model: it reads one context and a closed list of candidates and
returns one score per candidate instead of generating output. It accepts only a
choice request (`Envelope::choice_request` in Rust, `xybrid run --choice` from
the CLI), and only through a batch run (`run`, `run_with_options`,
`run_async`). Streaming, conversation history
and pipelines refuse it, as does every other model, and the language bindings
refuse to load it. `scorer` says how a request becomes
model input, and its `"type"` names the kind of scorer. `OnnxByteOptionScorer`
is the only kind today.

```json
{
  "type": "ChoiceScorer",
  "scorer": {
    "type": "OnnxByteOptionScorer",
    "model_file": "cua-s1-forms.onnx",
    "context": {
      "offset": 1,
      "max_len": 224,
      "overflow": "Truncate",
      "ids_input": "context_ids",
      "mask_input": "context_mask"
    },
    "choice": {
      "offset": 1,
      "max_len": 96,
      "overflow": "Truncate",
      "ids_input": "option_ids",
      "mask_input": "option_token_mask"
    },
    "choice_mask_input": "option_mask",
    "logits_output": "logits",
    "max_choices": 64,
    "fixed_choices": [
      { "id": "check", "text": "check" },
      { "id": "click", "text": "click" },
      { "id": "skip", "text": "skip" }
    ]
  }
}
```

`OnnxByteOptionScorer` reads the context and each candidate's text as UTF-8
bytes: byte `b` becomes the id `b + offset`, a row is cut at `max_len` bytes
(possibly inside a multi-byte character) and zero padded, and its mask is true
where an id was written. The ONNX model takes five tensors and returns one
float32 logit per candidate row:

| Input | Type | Shape |
|---|---|---|
| `context.ids_input` | int64 | `[1, context.max_len]` |
| `context.mask_input` | bool | `[1, context.max_len]` |
| `choice.ids_input` | int64 | `[1, N, choice.max_len]` |
| `choice.mask_input` | bool | `[1, N, choice.max_len]` |
| `choice_mask_input` | bool | `[1, N]` |

`N` is either a dynamic axis (one row per candidate) or a fixed size of at
least `max_choices`, whose unused rows are masked and never scored.

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model_file` | string | yes | Path to the `.onnx` file (relative to the model directory) |
| `context`, `choice` | object | yes | Byte encoding of the context and of each candidate's text: `offset` (at least 1, so no byte id is the padding id 0), `max_len` (at least 1), `overflow` (`"Truncate"` keeps the first `max_len` bytes, `"Reject"` refuses the request) and the `ids_input` and `mask_input` tensor names |
| `choice_mask_input` | string | yes | Bool input marking which candidate rows are offered |
| `logits_output` | string | yes | Float32 output holding one logit per candidate row |
| `max_choices` | integer | yes | Most candidates one request may offer, fixed choices included; at least 2 |
| `fixed_choices` | array | no | Candidates (`id`, `text`) the model always offers, after the caller's; their ids are reserved |
| `scoring_temperature` | number | no | Divides every logit before the softmax; finite and greater than 0 (default 1) |

Unknown fields are rejected. The spec is checked when the model loads, and an
invalid one fails the load with `MetadataInvalid`. The first run (or
`warmup()`) checks the ONNX model against it: input names, element types,
ranks, fixed dimensions and the output's type.

A request's candidates are the caller's choices followed by the fixed choices.
Ids must be non-empty and unique, so a caller may not reuse a fixed id; there
must be between 2 and `max_choices` candidates in all; and the context must be
non-empty text. Scores come back in that order. Each has the raw `logit`, a
`score` (the softmax of `logit / scoring_temperature` over the candidates) and
whether it is `fixed`. Scores rank the offered candidates against each other;
they are not calibrated probabilities that a candidate is right. Set
`metadata.task` to `"decision"`.

---

## Preprocessing Steps

Preprocessing transforms input data before model execution. Each step is identified by `"type"`.

### `AudioDecode`

Converts raw WAV bytes to PCM float32 samples.

```json
{ "type": "AudioDecode", "sample_rate": 16000, "channels": 1 }
```

| Field | Type | Description |
|-------|------|-------------|
| `sample_rate` | integer | Target sample rate in Hz |
| `channels` | integer | Number of channels (1 = mono, 2 = stereo) |

**Input**: `Envelope::Audio(wav_bytes)` → **Output**: Float32 PCM samples

### `Phonemize`

Converts text to phoneme token IDs for TTS models.

```json
{
  "type": "Phonemize",
  "tokens_file": "tokens.txt",
  "backend": "MisakiDictionary",
  "dict_file": null,
  "language": null,
  "add_padding": true,
  "normalize_text": false,
  "silence_tokens": null
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `tokens_file` | string | — | Path to token-to-ID mapping file |
| `backend` | string | `"MisakiDictionary"` | Phonemizer backend (see below) |
| `dict_file` | string | `null` | Dictionary file path (CmuDictionary only) |
| `language` | string | `null` | Language code for EspeakNG (e.g., `"en-us"`) |
| `add_padding` | boolean | `true` | Add padding tokens at start/end |
| `normalize_text` | boolean | `false` | Apply text cleanup before phonemization |
| `silence_tokens` | integer | `null` | Silence tokens to prepend (smooths plosives) |

**Phonemizer backends**:

| Backend | Dependencies | Notes |
|---------|-------------|-------|
| `MisakiDictionary` | None (pure Rust) | **Recommended.** Bundled dictionaries + rule-based G2P fallback |
| `CmuDictionary` | None (pure Rust) | Legacy ARPABET-based, English only |
| `EspeakNG` | `espeak-ng` system install | Multi-language support |
| `OpenPhonemizer` | ONNX model (~59MB) | Dictionary + neural G2P fallback |

**Input**: `Envelope::Text(string)` → **Output**: Token IDs (i64)

### `Tokenize`

Tokenizes text using a vocabulary file.

```json
{ "type": "Tokenize", "vocab_file": "vocab.json", "tokenizer_type": "BPE", "max_length": 512 }
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `vocab_file` | string | — | Path to vocabulary file |
| `tokenizer_type` | string | — | `"BPE"`, `"WordPiece"`, or `"SentencePiece"` |
| `max_length` | integer | `null` | Maximum sequence length (truncate if exceeded) |
| `add_special_tokens` | boolean | `false` | Wrap the text in the special tokens the tokenizer's post-processor defines, such as `<bos>`/`<eos>` or `[CLS]`/`[SEP]`. Truncation keeps the closing ones; a `max_length` with no room for text before them is an error |

**Input**: `Envelope::Text(string)` → **Output**: Token IDs

An ONNX model fed token IDs gets `input_ids`, `attention_mask` and
`token_type_ids`, whichever it declares. A multimodal embedding model's
`image_features`, `video_features` and `audio_features` inputs (EmbeddingGemma
2's ONNX export has them) get zero rows, so its text model runs alone. Any
other input fails to run. The ONNX session is kept between calls.

### `MelSpectrogram`

Converts audio to mel spectrogram for ASR models.

```json
{
  "type": "MelSpectrogram",
  "preset": "whisper",
  "n_mels": 80,
  "sample_rate": 16000,
  "fft_size": 400,
  "hop_length": 160,
  "mel_scale": "slaney",
  "max_frames": 3000
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `preset` | string | `null` | Use preset config: `"whisper"`, `"whisper-large"` |
| `n_mels` | integer | `80` | Number of mel frequency bins |
| `sample_rate` | integer | `16000` | Audio sample rate in Hz |
| `fft_size` | integer | `400` | FFT window size |
| `hop_length` | integer | `160` | Hop length between frames |
| `mel_scale` | string | `"slaney"` | Mel scale type: `"slaney"` or `"htk"` |
| `max_frames` | integer | `3000` | Maximum output frames (3000 = 30s at 100fps) |

### `Normalize`

Normalizes tensor values per channel: `(x - mean) / std`.

```json
{ "type": "Normalize", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225] }
```

### `Resize`

Resizes image to target dimensions.

```json
{ "type": "Resize", "width": 224, "height": 224, "interpolation": "Bilinear" }
```

Interpolation methods: `"Nearest"`, `"Bilinear"` (default), `"Bicubic"`.

### `CenterCrop`

Center-crops image to target dimensions.

```json
{ "type": "CenterCrop", "width": 224, "height": 224 }
```

### `Reshape`

Reshapes tensor to target dimensions.

```json
{ "type": "Reshape", "shape": [1, 1, 28, 28] }
```

---

## Postprocessing Steps

Postprocessing transforms model output into the final result.

### `CTCDecode`

CTC (Connectionist Temporal Classification) decoding for ASR models.

```json
{ "type": "CTCDecode", "vocab_file": "vocab.json", "blank_index": 0 }
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `vocab_file` | string | — | Path to vocabulary file |
| `blank_index` | integer | `0` | Blank token index |

**Input**: Logits tensor → **Output**: `Envelope::Text(decoded_string)`

### `TTSAudioEncode`

Converts TTS float32 waveform output to PCM audio bytes.

```json
{ "type": "TTSAudioEncode", "sample_rate": 24000, "apply_postprocessing": true, "trim_trailing_silence": false }
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `sample_rate` | integer | — | Output sample rate in Hz |
| `apply_postprocessing` | boolean | `true` | Apply normalization and silence trimming |
| `trim_trailing_silence` | boolean | `false` | Trim trailing near-silence from waveform |

**Input**: Float32 waveform → **Output**: `Envelope::Audio(pcm_bytes)`

The waveform is the model's only output or, when it has several, the output
named `waveform` (preferred) or `audio`. KittenTTS 0.8, for example, also
returns per-phoneme `duration`. A TTS model with several outputs and neither
name fails to run.

#### Optional `duration` output (phoneme timings)

An ONNX TTS model can also return how long each input token lasts. When it
does, the result reports when each phoneme is spoken in the returned audio,
which is what lip sync and word highlighting need. Nothing in
`model_metadata.json` turns this on: the SDK reads the first output named
`duration`, `durations` or `pred_dur`, in that order, next to the waveform.
A model with a single output has no duration output, since that output is the
waveform.

- **Shape.** One value per token id the model was fed, pads included, as
  `[1, N]` or `[N]`. Values are whole frames: INT64 (Kokoro's type) or INT32;
  float32 values are rounded.
- **Unit.** The SDK does not assume a frame size. It scales the durations to
  the length of the waveform the model returned, before any truncation, so a
  phoneme's edges fall at `round(samples × running total / total)`. For
  Kokoro-82M one frame is exactly 600 samples (25 ms at 24 kHz).
- **Time origin.** Times are seconds from the first sample of the returned
  audio. Leading silence removed by `apply_postprocessing` is subtracted, and
  spans past the kept audio (trimmed trailing silence, `trim_trailing_samples`)
  are cut short or dropped. Long text synthesized in chunks has each chunk's
  spans moved to where that chunk starts in the crossfaded audio, and the
  overlap at a join is cut, so spans never overlap.
- **Entries.** One per token that `Phonemize` produced from the text, named by
  its symbol in the tokens file: phoneme characters, stress marks (`ˈ`, `ˌ`),
  spaces and punctuation. Padding (`add_padding`) and `silence_tokens` are not
  listed, so there can be gaps between entries. The end pad is not listed
  either: when it is audible, the silence trim keeps it and the audio runs on
  after the last entry. KittenTTS 0.8 leaves up to about 0.1 s there (its
  Micro and Mini end pads carry the release of the last sound); Kokoro-82M's
  end pad is silent and trimmed, so its last entry ends with the audio.
- **Alignment.** The times are the model's own alignment, not measured from
  the audio. Kokoro-82M's entries run about 45 ms behind the audible speech at
  speed 1.0, and its first phoneme after the leading pad drifts with speed:
  late below 1.0 (up to about 0.3 s at 0.5), slightly early above it.
  Mid-utterance entries stay within a few tens of milliseconds at any speed.
  Lip sync usually starts each mouth shape a little early anyway; an app that
  needs the first phoneme exact can snap it to the audio's onset.
- **No timings.** If the duration output cannot be read as numbers, has a
  different length than the token ids, or sums to zero, the run returns its
  audio without timings. A model without a duration output returns the same
  audio bytes as before and no `phoneme_timings` key.

The timings ride in the audio envelope's metadata under `phoneme_timings` as a
JSON array:

```json
[{"phoneme":"h","start":0.0125,"end":0.05},{"phoneme":"ə","start":0.05,"end":0.1}]
```

Rust reads them with `InferenceResult::phoneme_timings()` and Unity with
`InferenceResult.PhonemeTimings`; see
[Phoneme timings](API_REFERENCE.md#phoneme-timings-tts). Streaming synthesis,
the zzz engine templates (`ZzzPhonon`, `ZzzEmbed`), codec TTS (NeuTTS) and
runs answered by the cloud report none.

**Adding the output to Kokoro.** Stock Kokoro-82M keeps its durations inside
the graph and declares only `audio`.
[`tools/conformance/expose_tts_duration.py`](../../tools/conformance/expose_tts_duration.py)
finds that tensor by its structure (the single INT64 `Cast` feeding the
`Gather` → `CumSum` that builds the alignment) and adds an `Identity` output
named `duration` over it. Existing nodes, weights and initializers are left
untouched, so the audio stays byte-identical:

```bash
uv run --no-project --python 3.12 --with-requirements tools/conformance/requirements-forms.txt \
  python tools/conformance/expose_tts_duration.py kokoro-82m/model.onnx kokoro-82m-timed/model.onnx
```

Copy the rest of the model directory next to the new `model.onnx` and leave
`model_file`, `preprocessing` and `postprocessing` as they are. Give the copy
its own `model_id` (for example `kokoro-82m-timed`): `.xyb` bundles are
extracted into a cache keyed by `model_id`, so a repacked bundle that keeps
the old id loads the old, untimed model. To confirm the audio did not change,
see [TTS duration output](../../tools/conformance/README.md#tts-duration-output).

### `WhisperDecode`

Decodes Whisper token IDs to text using a HuggingFace tokenizer.

```json
{ "type": "WhisperDecode", "tokenizer_file": "tokenizer.json" }
```

### `BPEDecode`

Decodes BPE tokens to text.

```json
{ "type": "BPEDecode", "vocab_file": "vocab.json" }
```

### `Argmax`

Returns the index of the maximum value (class prediction).

```json
{ "type": "Argmax", "dim": null }
```

### `Softmax`

Applies softmax to get probabilities.

```json
{ "type": "Softmax", "dim": 1 }
```

### `TopK`

Returns top-K predictions with scores.

```json
{ "type": "TopK", "k": 5, "dim": null }
```

### `Threshold`

Applies threshold to convert probabilities to binary predictions.

```json
{ "type": "Threshold", "threshold": 0.5, "return_indices": false }
```

### `TemperatureSample`

Applies temperature sampling for token generation.

```json
{ "type": "TemperatureSample", "temperature": 0.7, "top_k": 40, "top_p": 0.9 }
```

### `Denormalize`

Inverse of `Normalize`: `x * std + mean`.

```json
{ "type": "Denormalize", "mean": [0.5], "std": [0.5] }
```

### `MeanPool`

Mean pooling over token embeddings to produce a sentence embedding.

```json
{ "type": "MeanPool", "dim": 1 }
```

### `L2Normalize`

Scales each vector along the last axis to unit length. Put it after `MeanPool`
for a model whose sentence-transformers pipeline ends in `Normalize`: the
vectors then match the reference, and cosine similarity is a dot product. An
all-zero vector is left as is.

```json
{ "type": "L2Normalize" }
```

---

## Voice Configuration

TTS models can include a `voices` section to define available voices.

```json
{
  "voices": {
    "format": "embedded",
    "file": "voices.bin",
    "loader": "binary_f32_256",
    "default": "af_heart",
    "selection_strategy": "FixedIndex",
    "catalog": [
      {
        "id": "af_heart",
        "name": "Heart",
        "gender": "female",
        "language": "en-US",
        "style": "neutral",
        "index": 0
      }
    ]
  }
}
```

### Voice Formats

| Format | Description | Example Models |
|--------|-------------|---------------|
| `embedded` | All voices in a single binary file | Kokoro, KittenTTS |
| `per_model` | Each voice is a separate model file | Piper |
| `cloning` | Voice cloning from reference audio | (future) |

### Voice Loaders (for `embedded` format)

| Loader | Description |
|--------|-------------|
| `binary_f32_256` | Contiguous f32 arrays, 256 dims (1024 bytes/voice) |
| `numpy_npz` | NumPy .npz archive |
| `json_base64` | JSON with base64-encoded embeddings (future) |

### Voice Selection Strategies

| Strategy | Description |
|----------|-------------|
| `FixedIndex` | Select by catalog index (default) |
| `TokenLength` | Select from voicepack by phoneme token count (Kokoro) |

---

## Metadata Conventions

The `metadata` field is freeform, but these keys are conventional:

| Key | Type | Description |
|-----|------|-------------|
| `task` | string | Model task: `"text-to-speech"`, `"speech-recognition"`, `"text-generation"`, `"image_classification"`, `"embedding"`, `"decision"` |
| `architecture` | string | Model architecture (e.g., `"qwen35"`, `"whisper"`) |
| `backend` | string | Inference backend (e.g., `"llamacpp"`, `"onnxruntime"`) |
| `parameters` | integer | Parameter count |
| `license` | string | Model license (e.g., `"Apache-2.0"`) |
| `sample_rate` | integer | Audio sample rate (audio models) |
| `family` | string | Model family or organization |
| `source` | string | Source URL (e.g., HuggingFace repo) |
| `ram_minimum_mb` | integer | Minimum RAM in MB |
| `ram_recommended_mb` | integer | Recommended RAM in MB |

---

## Complete Examples

### ONNX Classification (MNIST)

```json
{
  "model_id": "mnist-digit-recognition",
  "version": "12",
  "description": "MNIST handwritten digit recognition. Input: [1,1,28,28] grayscale. Output: [1,10] probabilities.",
  "execution_template": {
    "type": "Onnx",
    "model_file": "model.onnx"
  },
  "preprocessing": [
    { "type": "Reshape", "shape": [1, 1, 28, 28] },
    { "type": "Normalize", "mean": [0.0], "std": [255.0] }
  ],
  "postprocessing": [
    { "type": "Softmax", "dim": 1 }
  ],
  "files": ["model.onnx"],
  "metadata": {
    "task": "image_classification",
    "num_classes": 10
  }
}
```

### ONNX Text Embedding (EmbeddingGemma 2)

The text model of [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2)
from `onnx-community/embeddinggemma-2-ONNX`. Keep `model_q4.onnx_data` next to
`model_q4.onnx`: the graph reads its weights from that file. Avoid the `fp16`
and `q4f16` exports: the model returns NaN or degraded vectors in float16.
Callers add the prompt: `task: search result | query: ` before a query and
`title: none | text: ` before a document.

```json
{
  "model_id": "embeddinggemma-2",
  "version": "q4",
  "execution_template": {
    "type": "Onnx",
    "model_file": "model_q4.onnx"
  },
  "preprocessing": [
    {
      "type": "Tokenize",
      "vocab_file": "tokenizer.json",
      "tokenizer_type": "BPE",
      "max_length": 8192,
      "add_special_tokens": true
    }
  ],
  "postprocessing": [
    { "type": "MeanPool", "dim": 1 },
    { "type": "L2Normalize" }
  ],
  "files": ["model_q4.onnx", "model_q4.onnx_data", "tokenizer.json"],
  "metadata": {
    "task": "text-embedding",
    "embedding_dim": 768
  }
}
```

### ONNX TTS with Phonemize (Kokoro)

```json
{
  "model_id": "kokoro-82m",
  "version": "1.0",
  "description": "Kokoro 82M - High-quality TTS with 24 voices",
  "execution_template": {
    "type": "Onnx",
    "model_file": "model.onnx"
  },
  "preprocessing": [
    {
      "type": "Phonemize",
      "tokens_file": "tokens.txt",
      "backend": "MisakiDictionary",
      "add_padding": true,
      "normalize_text": true
    }
  ],
  "postprocessing": [
    { "type": "TTSAudioEncode", "sample_rate": 24000, "apply_postprocessing": true }
  ],
  "files": ["model.onnx", "voices.bin", "tokens.txt", "misaki/us_gold.json"],
  "voices": {
    "format": "embedded",
    "file": "voices.bin",
    "loader": "binary_f32_256",
    "default": "af_heart",
    "selection_strategy": "TokenLength",
    "catalog": [
      { "id": "af_heart", "name": "Heart", "gender": "female", "language": "en-US", "index": 0 }
    ]
  },
  "metadata": {
    "task": "text-to-speech",
    "parameters": 82000000,
    "sample_rate": 24000
  }
}
```

### GGUF LLM (Qwen)

```json
{
  "model_id": "qwen3.5-0.8b",
  "version": "1.0",
  "description": "Qwen 3.5 0.8B - Lightweight LLM for on-device text generation",
  "execution_template": {
    "type": "Gguf",
    "model_file": "Qwen3.5-0.8B-Q4_K_M.gguf",
    "context_length": 4096
  },
  "preprocessing": [],
  "postprocessing": [],
  "files": ["Qwen3.5-0.8B-Q4_K_M.gguf"],
  "metadata": {
    "task": "text-generation",
    "architecture": "qwen35",
    "backend": "llamacpp",
    "parameters": 800000000,
    "license": "Apache-2.0",
    "ram_minimum_mb": 512,
    "ram_recommended_mb": 1024
  }
}
```
