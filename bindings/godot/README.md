# Xybrid for Godot

This desktop GDExtension is built from source. It uses [godot-rust](https://github.com/godot-rust/gdext) (MPL-2.0) and the shared `xybrid-ffi-facade`. No prebuilt addon is published.

## Build and install

Use Godot 4.5 or newer, stable Rust, Python 3 (`python3`) and a desktop build toolchain. Build the debug library for the editor from the repository root. These commands install it in the included starter project.

```bash
tools/scripts/build-godot.sh debug
mkdir -p examples/godot/starter/addons
cp -R bindings/godot/addons/xybrid examples/godot/starter/addons/
```

Open `examples/godot/starter/project.godot` in the editor. Launch Godot with `XYBRID_GODOT_MODEL=lfm2.5-230m` and press **F5** to run a prompt. With no model ID, the starter only initializes the SDK.

To run a model you already have on disk, set `XYBRID_GODOT_MODEL_DIR` to the directory holding it (the one containing `model_metadata.json`) and press **F5**:

```bash
XYBRID_GODOT_MODEL_DIR=/home/you/models/lfm2.5-230m godot --editor --path examples/godot/starter
```

The directory wins over `XYBRID_GODOT_MODEL`: if both are set, the local directory is used and nothing is downloaded. A directory that does not exist, or that holds no model, is reported as an error instead of falling back to a download. With `XYBRID_GODOT_MODEL_DIR` unset or blank, the starter uses the registry as before.

For your own project, copy the same folder to `res://addons/xybrid`. Run `tools/scripts/build-godot.sh release` before a release export and copy the addon again. Restart the editor after replacing native code. Hot reload is disabled while the extension owns worker threads.

The build uses the host architecture. On macOS it signs `Xybrid Godot.framework` ad hoc. The default ONNX Runtime download has no Intel Mac binary. Runtime tests cover Apple silicon with Godot 4.5.1 and 4.7.2, and Linux x86-64 with Godot 4.5.1. Mobile and web exports are outside this preview.

On Linux and Windows x86-64, the build downloads ONNX Runtime 1.23.2 from Microsoft’s NuGet package, verifies its SHA-256 and caches it in Cargo’s target directory. Copy the whole addon so `libonnxruntime.so` or `onnxruntime.dll` stays beside the extension. Godot exports both libraries next to the game executable and their notices under `licenses/xybrid`.

Windows machines also need the [x64 Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). To use a different ONNX Runtime library, set `ORT_DYLIB_PATH` to its full path before starting Godot or the game.

## Redistribution

Keep the notices with the addon and exported games. The addon’s `bin/` directory includes these files.

- `xybrid-NOTICE.txt` contains Xybrid’s notice and Apache-2.0 license.
- `NOTICE` contains the llama.cpp notices.
- [`MPL-2.0-NOTICE.txt`](MPL-2.0-NOTICE.txt) contains the MPL-2.0 license and versioned source links for godot-rust and `option-ext`.

Linux and Windows exports include these files alongside the ONNX Runtime notices in `licenses/xybrid`. On macOS, look in `Xybrid Godot.framework/Resources`.

The source links refer to the unmodified crates in `Cargo.lock`. If you change MPL-covered files, make the corresponding source, including your changes, available to recipients under [MPL-2.0](https://www.mozilla.org/en-US/MPL/2.0/#responsibilities). Update the notice before building so recipients can find that source.

## Load and run

Attach this script to a Node. The first registry load downloads the model. To run offline with a local model, replace `model_from_registry` with `model_from_directory(path)` for a directory containing `model_metadata.json`, or `model_from_bundle(path)`. Pass a filesystem path, using `ProjectSettings.globalize_path()` for files on disk under `user://`.

```gdscript
extends Node

var model: XybridModel

func _ready() -> void:
	var runtime := XybridRuntime.new()
	var cache := OS.get_user_data_dir().path_join("xybrid-cache")
	var configured := runtime.init("", "", cache)
	if not configured.ok:
		push_error(configured.message)
		return

	var source := runtime.model_from_registry("lfm2.5-230m")
	if not source.ok:
		push_error(source.message)
		return

	var loader: XybridModelLoader = source.value
	var loaded: Dictionary = await loader.load_async().completed
	if not loaded.ok:
		push_error(loaded.message)
		return
	model = loaded.value

	var prompt := {"kind": "text", "text": "What is the capital of France?"}
	var result: Dictionary = await model.run_async(prompt, {"max_tokens": 32}, {}).completed
	if result.ok:
		print(result.value.text)
	else:
		push_error(result.message)
```

All three arguments to `init(api_key, gateway_url, cache_dir)` default to empty strings. Local inference needs no API key. A key configures the cloud gateway and does not enable telemetry export. The first cache path set in the process wins. Both `init` and `set_cache_dir` reject a later change to a different path.

## Tasks and cancellation

Call the extension on the main thread. `load_async()` and `run_async(envelope, generation_config, run_options)` return an `XybridTask`. The worker delivers one result through the main thread's `completed` signal. Await it immediately as above. A late listener misses the signal, so check `is_done()` if you kept the task.

```gdscript
var task := model.run_async(prompt, {}, {})
# Store the task to cancel it later with task.cancel().
var result: Dictionary = task.result() if task.is_done() else await task.completed
```

- `cancel()` requests cancellation of a run. The task finishes with `ok == false` once the backend stops. Text generation checks between tokens. A batch backend may finish computing before the task discards the answer. Loads cannot be cancelled.
- Calls on the same model run one at a time. The blocking equivalents are `load()` and `run(envelope, generation_config, run_options)`. `warmup()` and `unload()` also block.
- On shutdown the extension cancels runs and waits up to two seconds. A worker still running then is detached. Let loads finish before quitting, especially on Windows where shutdown is untested.

## Inputs and results

Calls that can fail return either `{"ok": true, "value": ...}` or `{"ok": false, "code": ..., "retryable": ..., "message": ...}`. A successful run includes `model_id`, `output_type`, `latency_ms`, `metrics`, `execution_target` (`local` or `cloud`), `envelope` and `metadata`. Read the payload from `text`, `audio_bytes`, `embedding` or `decisions` as appropriate.

| Envelope `kind` | Input fields |
| --- | --- |
| `text` | `text`, optional `role` of `system`, `user` or `assistant` |
| `audio` | `bytes` as a `PackedByteArray` |
| `embedding` | `values` as a `PackedFloat32Array` |
| `image` | `bytes` and `format` (defaults to `png`) |
| `multipart` | `parts` as an array of envelopes |
| `decision_request` | `json` as a decision request string for a compatible local model |

Envelope `metadata` is a dictionary of strings. For Kokoro, pass `{"voice_id": "af_bella", "speed": "1.0"}` in `metadata`. Kokoro returns little-endian PCM16 audio (`metadata.format` is `pcm16`). Read `int(result.value.metadata.sample_rate)` and `int(result.value.metadata.channels)` before playback. A decision result contains `decisions.answers`, `passes` and `input_tokens`. Leave generation settings empty for decisions.

### Play speech through an `AudioStreamPlayer`

Add an `AudioStreamPlayer` node to the scene that owns the script (here it is a child named `Speaker`) and call `play_speech` with the dictionary that `run_async(...).completed` returns. Check `ok` before reading `value.audio_bytes`. `pcm16` is raw little-endian 16-bit audio without a WAV header, so the bytes go straight into an `AudioStreamWAV`. Read the sample rate and channel count from `value.metadata` as integers and apply both, otherwise the clip plays at the wrong speed and pitch.

```gdscript
@onready var speaker: AudioStreamPlayer = $Speaker

func say(model: XybridModel, text: String) -> void:
	var result: Dictionary = await model.run_async({"kind": "text", "text": text}, {}, {}).completed
	play_speech(result)

func play_speech(result: Dictionary) -> void:
	if not result.ok:
		push_error("speech failed (%d): %s" % [result.code, result.message])
		return
	var value: Dictionary = result.value
	var metadata: Dictionary = value.metadata
	if metadata.get("format", "pcm16") != "pcm16":
		push_error("unexpected audio format: %s" % metadata.format)
		return
	var stream := AudioStreamWAV.new()
	stream.format = AudioStreamWAV.FORMAT_16_BITS
	stream.mix_rate = int(metadata.sample_rate)
	stream.stereo = int(metadata.get("channels", "1")) == 2
	stream.data = value.audio_bytes
	speaker.stream = stream
	speaker.play()
```

The example plays one completed utterance; for a second one, call `play_speech` again with the next result.

`generation_config` accepts `max_tokens`, `temperature`, `top_p`, `min_p`, `top_k`, `repetition_penalty`, `stop_sequences` and `grammar`. Pass conversation history through `run_options.context` and add turns yourself.

```gdscript
var history := XybridConversationContext.new()
history.set_system({"kind": "text", "role": "system", "text": "Be concise."})
history.push({"kind": "text", "role": "user", "text": "My name is Ada."})
var prompt := {"kind": "text", "role": "user", "text": "What is my name?"}
var task := model.run_async(prompt, {}, {"context": history})
var answer: Dictionary = await task.completed
```

## Error codes

Codes in each row correspond to the errors in order. Cancellation can also arrive as an inference error (6) when generation stops inside the backend. Only codes 11, 12, 17 and 18 set `retryable`.

| Code | Error |
| --- | --- |
| 0 | Invalid binding input or worker failure |
| 1–5 | `ModelNotFound`, `DirectoryNotFound`, `MetadataNotFound`, `MetadataInvalid`, `LoadError` |
| 6–10 | `InferenceError`, `AbortedForCloudFallback`, `StreamingNotSupported`, `NotLoaded`, `ConfigError` |
| 11–15 | `NetworkError`, `Offline`, `IoError`, `CacheError`, `PipelineError` |
| 16–19 | `CircuitOpen`, `RateLimited`, `Timeout`, `MissingArtifact` |
| 20–22 | `UnsupportedModelCapability`, `UnsupportedBackendCapability`, `InvalidImage` |
| 23–24 | `Cancelled`, `TelemetryDelivery` |

## Contributor checks

Run the headless smoke test from the repository root. It builds the debug addon, checks the missing-weights error and runs the small ONNX speech fixture in `integration-tests/fixtures/tts/fake` offline. Set `GODOT_BIN` to the executable if it is outside your path.

```bash
tools/scripts/godot-smoke.sh
```

The build script stages the library under `bindings/godot/addons/xybrid/bin/<platform>/<profile>/`. The macOS framework lives under `bin/macos/<profile>/`.

| Build variable | Effect |
| --- | --- |
| `XYBRID_GODOT_FEATURES` | Overrides `platform-macos` on macOS or `platform-desktop` elsewhere. |
| `XYBRID_GODOT_MACOS_TARGETS` | Space-separated Rust targets for a custom macOS build. A universal build needs ONNX Runtime for both architectures. |
| `XYBRID_GODOT_SKIP_CODESIGN=1` | Skips ad hoc signing for local experiments. |
| `XYBRID_GODOT_SKIP_BUILD=1` | Runs the smoke test against the staged debug library. |
