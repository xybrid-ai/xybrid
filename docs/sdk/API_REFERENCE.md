# SDK Public API Reference

> **This file is the source of truth for all SDK public APIs.**
>
> **RULE**: Any change to public-facing APIs in Flutter, Kotlin, Swift, Unity, or future SDKs
> MUST first update this file. Implementation follows the spec, not the other way around.
>
> **Machine-readable companion**: See [`api-surface.yaml`](api-surface.yaml) for the structured
> contract used by CI validation and the `/sync-api` command.

## API Change Process

1. Propose API change in this file (via PR or discussion)
2. Get approval on the API design
3. Update this reference document AND `api-surface.yaml`
4. Implement in all SDKs (Dart, Kotlin, Swift, C#)

## Implementation Status

<!-- Keep this legend and the per-section matrices in sync with api-surface.yaml -->

| Symbol | Meaning |
|--------|---------|
| ✅ | Implemented and tested |
| 🚧 | Partially implemented or stub |
| — | Not yet implemented |

### SDK Naming Conventions

Each SDK uses idiomatic naming for its platform. The spec uses canonical names;
SDKs may prefix or adjust casing:

| Spec Name | Dart | Kotlin | Swift | C# (Unity) |
|-----------|------|--------|-------|-------------|
| `Envelope` | `XybridEnvelope` | `XybridEnvelope` | `XybridEnvelope` | `Envelope` |
| `InferenceResult` | `XybridResult` | `XybridResult` | `XybridResult` | `InferenceResult` |
| `ModelSource` | loader factories | `ModelSource` | `ModelSource` | loader factories |
| `ModelLoader` | `XybridModelLoader` | `XybridModelLoader` (`ModelLoader`) | `ModelLoader` | `ModelLoader` |
| `OutputType` enum | `FfiOutputType` | `OutputType` | `OutputType` | `OutputType` |
| `PipelineInputType` | `FfiPipelineInputType` | `PipelineInputType` | — | — |

---

## Core Pattern: Loader → Model → Run

All SDKs follow the same three-step pattern:

```
1. Describe a Model →  Xybrid.model("whisper-tiny-ggml")
2. Load the Model   →  await loader.load()
3. Run Inference    →  await model.run(envelope: input)
```

Creating a loader is cheap and performs no network, disk, or native-runtime
work. `load()` is the explicit boundary for resolving, downloading, and loading
a model. Bindings may also expose an explicitly named synchronous variant for
worker-thread and non-async callers.

---

## 1. Xybrid (Entry Point)

The main SDK entry point with static methods.

### Dart

```dart
class Xybrid {
  // Initialization
  static Future<void> init({
    String? apiKey,
    String? gatewayUrl,
    String? ingestUrl,
    String? resourceTelemetry,
    String? appLabel,     // first-party apps only; see "App label" below
  });

  // Runtime configuration
  static void setApiKey(String apiKey);
  static void setGatewayUrl(String gatewayUrl);

  // Model Loading (returns XybridModelLoader)
  static XybridModelLoader model({
    String? modelId,      // From registry
    String? platform,     // Optional platform override
    String? bundlePath,   // From local bundle
    String? modelDir,     // From local directory
  });

  // Pipeline Loading (returns XybridPipelineRef)
  static XybridPipelineRef pipeline({
    String? yaml,         // From YAML string
    String? filePath,     // From YAML file
  });

  // Cache
  static Future<CacheStatus> modelCacheStatus();
  static Future<List<CacheEntry>> modelCacheEntries();
  static Future<bool> hasCachedModelData(String modelId);
  static Future<String?> cachedModelPath(String modelId);
  static Future<List<String>> extractedModelIds();
  static Future<int> removeCachedModel(String modelId);
  static Future<int> clearModelCache();

  // Compatibility check: extracted and ready to load, not merely downloaded
  static bool isModelCached(String modelId);
}
```

### Kotlin

```kotlin
object Xybrid {
  // Initialization (Android requires Context)
  fun init(context: Context)

  // API Key Management
  fun setApiKey(apiKey: String)

  // Model description (no I/O)
  fun model(id: String): ModelLoader
  fun model(source: ModelSource): ModelLoader

  // Model storage
  fun modelCacheStatus(): XybridCacheStatus
  fun modelCacheEntries(): List<XybridCacheEntry>
  fun hasCachedModelData(modelId: String): Boolean
  fun cachedModelPath(modelId: String): String?
  fun extractedModelIds(): List<String>
  fun removeCachedModel(modelId: String): Int
  fun clearModelCache(): Int

  // Each also has a suspend twin that runs on Dispatchers.IO:
  // modelCacheStatusAsync(), removeCachedModelAsync(modelId), ...
}
```

### Swift

```swift
extension Xybrid {
  // Model description (no I/O)
  static func model(_ id: String) -> ModelLoader
  static func model(_ source: ModelSource) -> ModelLoader

  // Model storage
  static func modelCacheStatus() throws -> XybridCacheStatus
  static func modelCacheEntries() throws -> [XybridCacheEntry]
  static func hasCachedModelData(_ modelId: String) throws -> Bool
  static func cachedModelPath(_ modelId: String) throws -> String?
  static func extractedModelIds() throws -> [String]
  static func removeCachedModel(_ modelId: String) throws -> UInt32
  static func clearModelCache() throws -> UInt32

  // Each also has an async twin that runs off the calling actor:
  // modelCacheStatusAsync(), removeCachedModelAsync(_:), ...
}
```

### Unity C#

```csharp
XybridCacheStatus status = XybridClient.ModelCacheStatus();
XybridCacheEntry[] entries = XybridClient.ModelCacheEntries();
bool present = XybridClient.HasCachedModelData(modelId);
string path = XybridClient.CachedModelPath(modelId); // null when absent
string[] ready = XybridClient.ExtractedModelIds();
uint removed = XybridClient.RemoveCachedModel(modelId);
uint cleared = XybridClient.ClearModelCache();
```

`modelCacheEntries` reports physical storage entries, so one model may appear
more than once (for example, as both a downloaded registry bundle and an
extracted runtime directory). `hasCachedModelData` means that at least one such
entry exists; use `extractedModelIds` when the application specifically needs
models that are validated and ready to run offline. Deletion returns the number
of physical roots removed. Do not delete a model while it is loading, or clear
the cache while any model load is in flight.

### Implementation Status

| Method | Dart | Kotlin | Swift | C# |
|--------|------|--------|-------|----|
| `init()` | ✅ | ✅ | ✅ | ✅ |
| `init(appLabel:)` | ✅ | — | — | — |
| `setApiKey()` | ✅ | — | — | — |
| `setGatewayUrl()` | ✅ | — | — | — |
| `model()` | ✅ | ✅ | ✅ | ✅ |
| `pipeline()` | ✅ | — | — | — |
| `isModelCached()` | ✅ | — | — | — |
| `releaseMemory()` | ✅ | ✅ | ✅ | ✅ |
| `setAutoRelease()` | ✅ | ✅ | ✅ | ✅ |
| `isAutoReleaseEnabled` | ✅ | ✅ | ✅ | ✅ |
| `setSpeculativeCloud()` | ✅ | ✅ | ✅ | ✅ |
| `isSpeculativeCloudEnabled` | ✅ | ✅ | ✅ | ✅ |
| `hasApiKey` | — | ✅ | ✅ | ✅ |
| `setProviderApiKey()` | — | ✅ | ✅ | ✅ |
| `jsonSchemaToGbnf()` | ✅ | ✅ | ✅ | ✅ |
| `modelCacheStatus()` | ✅ | ✅ | ✅ | ✅ |
| `modelCacheEntries()` | ✅ | ✅ | ✅ | ✅ |
| `hasCachedModelData()` | ✅ | ✅ | ✅ | ✅ |
| `cachedModelPath()` | ✅ | ✅ | ✅ | ✅ |
| `extractedModelIds()` | ✅ | ✅ | ✅ | ✅ |
| `removeCachedModel()` | ✅ | ✅ | ✅ | ✅ |
| `clearModelCache()` | ✅ | ✅ | ✅ | ✅ |

`jsonSchemaToGbnf()` is a top-level function in Dart, Kotlin and Swift. C# has
no top-level functions, so Unity exposes it as `XybridClient.JsonSchemaToGbnf`.

Unity's `Initialize()` declares `gatewayUrl` **last**, after `ingestUrl`, so its
pre-existing positional call sites keep compiling; the other bindings order it
before `ingestUrl`.

### App label

`appLabel` names a first-party app in registry analytics, so traffic from
Xybrid's own apps is reported apart from third-party adoption. Most apps leave
it unset.

```dart
await Xybrid.init(appLabel: 'offlinegpt');
```

```rust
xybrid_sdk::init().app_label("offlinegpt").run();
```

- Pass a string literal from the app's source code. Never pass a value read at
  build time (`String.fromEnvironment`, `--dart-define`, `env!`,
  `option_env!`, a Gradle `buildConfigField`): it would ship inside every
  build. CI rejects build-time reads of labels.
- A label matches `[a-z][a-z0-9_-]{0,31}`. The SDK drops one that doesn't and
  logs a warning; init does not fail.
- The SDK sends it as `app=<label>` in the `X-Xybrid-Client` registry header.
  `XYBRID_TELEMETRY_OPTOUT` drops it with the rest of the header.
- The registry keeps the label only when it is on its allowlist of Xybrid's own
  apps, and records any other well-formed label as `other`. No other app names
  are collected.
- The first label set in a process wins; a later `init` keeps it.
- It grants nothing: responses, rate limits and routing are the same with or
  without it.

Rust and Dart implement it; Kotlin, Swift and C# are planned. The wire format
is in [`docs/telemetry/registry.md`](../telemetry/registry.md).

---

## 2. XybridModelLoader

Creates model instances from various sources.

### Dart

```dart
class XybridModelLoader {
  // Factory methods
  factory XybridModelLoader.fromRegistry(String modelId);
  factory XybridModelLoader.fromBundle(String path);
  factory XybridModelLoader.fromDirectory(String path);
  // Raw llama.cpp GGUF; load() writes model_metadata.json beside it if absent
  factory XybridModelLoader.fromModelFile(String path);

  // Try the registry id at the gateway while the weights download
  factory XybridModelLoader.fromRegistrySpeculative(String modelId);

  // May load() speculate? (enabled + API key + not cached; the registry
  // then decides whether it is a chat model)
  bool get willSpeculate;

  // Load the model
  Future<XybridModel> load();

  // Load with progress events
  Stream<LoadEvent> loadWithProgress();
}
```

Pinned revisions are available on the generated Bolt model surface. The Hub
resolves a branch, tag, or commit input to an immutable commit SHA before
selecting the materialized cache. These constructors load synchronously and
must run off the UI thread:

```kotlin
val model = XybridModel.fromHuggingfaceWithRevision("org/repo:Q8_0", "v1.0")
```

```swift
let model = try XybridModel(fromHuggingfaceWithRevision: "org/repo:Q8_0", revision: "v1.0")
```

```csharp
var model = XybridModel.FromHuggingfaceWithRevision("org/repo:Q8_0", "v1.0");
```

### Kotlin

```kotlin
sealed interface ModelSource {
    data class Registry(val id: String) : ModelSource
    data class Bundle(val path: String) : ModelSource
    data class Directory(val path: String) : ModelSource
    data class HuggingFace(val repo: String) : ModelSource
    data class ModelFile(val path: String) : ModelSource
    data class RegistrySpeculative(val id: String) : ModelSource
}

class XybridModelLoader {
  companion object {
    fun fromRegistry(modelId: String): XybridModelLoader
    fun fromBundle(path: String): XybridModelLoader
    fun fromDirectory(path: String): XybridModelLoader
    fun fromModelFile(path: String): XybridModelLoader
    fun fromRegistrySpeculative(id: String): XybridModelLoader
  }

  val willSpeculate: Boolean

  suspend fun load(): XybridModel
  fun loadBlocking(): XybridModel
}
```

### Swift

```swift
public enum ModelSource {
  case registry(String)
  case bundle(URL)
  case directory(URL)
  case huggingFace(String)
  case registrySpeculative(String)
  case modelFile(URL)  // raw GGUF; load() writes model_metadata.json beside it if absent
}

public struct ModelLoader {
  let source: ModelSource

  static func fromRegistrySpeculative(_ id: String) -> Self
  static func fromModelFile(_ url: URL) -> Self
  var willSpeculate: Bool { get }

  func load() async throws -> XybridModel
  func loadSync() throws -> XybridModel
}
```

### C# (Unity)

```csharp
public class ModelLoader
{
    public static ModelLoader FromRegistry(string modelId);
    public static ModelLoader FromBundle(string bundlePath);
    public static ModelLoader FromDirectory(string directoryPath);
    public Model Load();
}
```

### `fromDirectory()`

Loads a model from a local directory containing a `model_metadata.json` and its referenced model files. Use this for models not in the xybrid registry — for example, custom-trained models, models downloaded from HuggingFace, or models bundled directly with your app.

**Parameters:**

| Name | Type | Description |
|------|------|-------------|
| `path` | `String` | Absolute path to a directory containing `model_metadata.json` and model files |

**Returns:** `XybridModelLoader` — call `.load()` to get a ready-to-use `XybridModel`.

**Errors:**

| Error | When |
|-------|------|
| `DirectoryNotFound` | The specified path does not exist or is not a directory |
| `MetadataNotFound` | No `model_metadata.json` file in the directory |
| `MetadataInvalid` | `model_metadata.json` exists but contains invalid JSON |

**Usage Example:**

```dart
// Dart / Flutter
final loader = XybridModelLoader.fromDirectory('/path/to/my-model');
final model = await loader.load();
final result = await model.run(envelope: XybridEnvelope.text("Hello!"));
```

```kotlin
// Kotlin / Android
val loader = Xybrid.model(ModelSource.directory("/data/local/tmp/my-model"))
val model = loader.load()
val result = model.runAsync(XybridEnvelope.text("Hello!"))
```

```swift
// Swift / iOS
let loader = Xybrid.model(.directory(modelURL))
let model = try await loader.load()
let result = try await model.runAsync(envelope: .text("Hello!"))
```

```csharp
// C# / Unity
var loader = ModelLoader.FromDirectory(Path.Combine(Application.streamingAssetsPath, "my-model"));
using var result = loader.Load().Run(Envelope.Text("Hello!"));
```

### `fromHuggingFace()`

Downloads a model from a HuggingFace Hub repository and caches it locally. Model metadata (`model_metadata.json`) is auto-generated from the model card and file inspection if not present in the repository. For a GGUF, the generated context is capped at 4,096 tokens; see [`Gguf`](MODEL_METADATA.md#gguf) to raise it.

> **Note:** Requires the `huggingface` feature flag to be enabled at compile time.

**Parameters:**

| Name | Type | Description |
|------|------|-------------|
| `repo` | `String` | HuggingFace repository ID (e.g., `"xybrid-ai/kokoro-82m"`) |

**Returns:** `XybridModelLoader` — call `.load()` to download (if needed) and get a ready-to-use `XybridModel`.

**Usage Example:**

```dart
// Dart / Flutter
final loader = XybridModelLoader.fromHuggingFace('xybrid-ai/kokoro-82m');
final model = await loader.load();
final result = await model.run(envelope: XybridEnvelope.text("Hello!"));
```

```kotlin
// Kotlin / Android
val loader = Xybrid.model(ModelSource.huggingFace("xybrid-ai/kokoro-82m"))
val model = loader.load()
val result = model.runAsync(XybridEnvelope.text("Hello!"))
```

```swift
// Swift / iOS
let loader = Xybrid.model(.huggingFace("xybrid-ai/kokoro-82m"))
let model = try await loader.load()
let result = try await model.runAsync(envelope: .text("Hello!"))
```

```csharp
// C# / Unity
var loader = ModelLoader.FromHuggingFace("xybrid-ai/kokoro-82m");
using var model = loader.Load();
var result = model.Run(Envelope.Text("Hello!"));
```

### Implementation Status

| Method | Dart | Kotlin | Swift | C# |
|--------|------|--------|-------|----|
| `fromRegistry()` | ✅ | ✅ | ✅ | ✅ |
| `fromBundle()` | ✅ | ✅ | ✅ | ✅ |
| `fromDirectory()` | ✅ | ✅ | ✅ | ✅ |
| `fromHuggingFace()` | ✅ | ✅ | ✅ | ✅ |
| `fromHuggingfaceWithRevision()` | — | ✅ | ✅ | ✅ |
| `fromModelFile()` | ✅ | ✅ | ✅ | ✅ |
| `load()` | ✅ | ✅ | ✅ | ✅ |
| `loadWithProgress()` | ✅ | — | — | — |
| `download()` / `StartDownload()` | — | ✅ | ✅ | ✅ |
| `fromRegistrySpeculative()` | ✅ | ✅ | ✅ | ✅ |
| `willSpeculate` | ✅ | ✅ | ✅ | ✅ |

`fromRegistrySpeculative()` lets runs try the **same registry id** at the gateway
while its weights download, then switches to on-device. This needs an API key,
an uncached model, and a direct-download chat variant (GGUF or vision-language,
not a `.xyb` bundle); otherwise it behaves like `fromRegistry()`. `willSpeculate`
checks local preconditions; the load checks the variant with the registry.
Neither checks the gateway catalog. `isCloudServing()` predicts that a run will
try the gateway, not that the gateway will accept the id.
The per-load opt-in is independent of the `setSpeculativeCloud()` default.

The gateway can reject an unlisted id (404), return 502 when its catalog is
unknown, or refuse the workspace or its quota. If no token reached the caller,
the run waits for the download and tries locally. A successful local result
includes the cloud attempt's error message:
`result.speculative_cloud_error()` in Rust, `result.speculativeCloudError` in
Flutter (also on its final stream token), `result.SpeculativeCloudError`
in Unity, or `speculative_cloud_error` in Bolt result envelope metadata.
If the download fails or the stream already delivered output, the cloud error
is returned instead; partial output is never replayed.

---

## 2b. XybridDownload

A model download running in the background, decoupled from loading it.

`load()` blocks on the Bolt bindings, so while it runs there is no object to
poll — which is why those SDKs had no progress bar at all on an ordinary
registry load. A download handle is that object. It fills the normal SDK cache,
so the `load()` afterwards returns immediately.

Dart reaches the same capability through
[`loadWithProgress()`](#2-xybridmodelloader), whose events carry the same
fields.

### Swift

```swift
let loader = Xybrid.model("qwen3-0.6b")
guard let download = loader.download() else { return }
for await status in download.progress() {
    bar.progress = Float(status.progress)
    label.text = "\(status.downloadedBytes) / \(status.totalBytes ?? 0)"
}
let model = try await loader.load()   // cached: returns at once
```

### Kotlin

```kotlin
val loader = Xybrid.model("qwen3-0.6b")
loader.download()?.progress()?.collect { status ->
    bar.progress = (status.progress * 100).toInt()
}
val model = loader.load()
```

### C#

```csharp
using var download = ModelLoader.FromRegistry("qwen3-0.6b").StartDownload();
while (!download.IsFinished())
{
    slider.value = download.Status().Progress;   // never blocks
    yield return null;
}
```

### Python

```python
download = xybrid.XybridDownload.from_registry("qwen3-0.6b")
for status in download.progress():
    print(status.downloaded_bytes, status.total_bytes, status.progress)
```

### Implementation Status

| Method | Dart | Kotlin | Swift | C# |
|--------|------|--------|-------|----|
| `fromRegistry()` | — | ✅ | ✅ | ✅ |
| `status()` | — | ✅ | ✅ | ✅ |
| `progress()` | — | ✅ | ✅ | ✅ |
| `isFinished()` | — | ✅ | ✅ | ✅ |
| `error()` | — | ✅ | ✅ | ✅ |
| `cancel()` | — | ✅ | ✅ | ✅ |

`progress()` is generated from one BoltFFI stream declaration, so it arrives as
an `AsyncStream` in Swift, a `Flow` in Kotlin, an `IAsyncEnumerable` in C# and
an iterable subscription in Python. It emits the current snapshot first (a late
subscriber still gets a frame), then closes on the terminal state. Cancelling
the consuming task / scope / token only unsubscribes — call `cancel()` to stop
the transfer itself, which takes effect within one chunk read and discards the
partial file.

`status()` never blocks, so it is safe to read once per frame from a Unity
coroutine or a UI thread.

---

## 2c. XybridStreamingSession

Live-capture ASR: feed microphone PCM in, read partial transcripts out.

This is a different surface from one-shot transcription. `XybridModel.run()`
takes a finished audio buffer and returns one transcript; a session takes
audio *as it arrives* and emits a running transcript, which is what dictation
and live captioning need.

Audio must be PCM **float32, mono, 16 kHz**. Converting from the platform's
microphone format is the caller's job — deliberately kept out of the FFI
layer, where it would have to be re-solved per binding.

### Swift

```swift
let model = try await Xybrid.model("whisper-tiny").load()
let session = try model.stream(config: .voiceActivity(modelDir: vadModelDir, language: "en"))

Task {
    for await partial in session.partials() {
        label.text = partial.text           // cumulative; render in place
    }
}

// From the AVAudioEngine tap, already converted to 16 kHz mono Float32:
try session.feed(samples: pcm)

// When the user stops talking:
let transcript = try session.flush()
```

### Kotlin

```kotlin
val model = Xybrid.model("whisper-tiny").load()
val session = model.stream(streamingConfigWithVad(modelDir = vadModelDir, language = "en"))

scope.launch {
    session.partials().collect { partial -> textView.text = partial.text }
}

// From the AudioRecord loop, converted to float mono 16 kHz:
session.feed(pcm)

val transcript = session.flush()
```

### C#

```csharp
using var session = model.Stream(StreamingConfigs.VoiceActivity(vadModelDir, language: "en"));

// Drive the UI from the partial stream.
await foreach (var partial in session.Partials(cancellationToken))
{
    label.text = partial.Text;
}

// From the Microphone clip, converted to float mono 16 kHz:
session.Feed(pcm);

string transcript = session.Flush();
```

### Dart

Flutter reaches the same capability through its own session type, which
predates this one:

```dart
final session = await model.stream(config);
session.subscribe().listen((partial) => setState(() => _text = partial.text));
session.feed(pcm);
final transcript = await session.flush();
```

### Implementation Status

| Method | Dart | Kotlin | Swift | C# |
|--------|------|--------|-------|----|
| open a session | ✅ | ✅ | ✅ | ✅ |
| `feed()` | ✅ | ✅ | ✅ | ✅ |
| `partials()` | ✅ | ✅ | ✅ | ✅ |
| `flush()` | ✅ | ✅ | ✅ | ✅ |
| `reset()` | ✅ | ✅ | ✅ | ✅ |
| `cancel()` | — | ✅ | ✅ | ✅ |

### Notes

`partials()` is generated from one BoltFFI stream declaration, so it arrives
as an `AsyncStream` in Swift, a `Flow` in Kotlin, an `IAsyncEnumerable` in C#
and an iterable subscription in Python. A partial produced before you
subscribe is delivered immediately — `feed()` returns straight away, so the
first transcripts routinely land before the stream is attached, and dropping
them would lose the opening words of every utterance.

`flush()` ends the session and returns the full transcript. `cancel()` ends it
and discards the audio — the "user walked away" path. It is named `cancel`
rather than `close` because BoltFFI already generates a `close()` on every
handle for the host's disposal idiom.

Partial text is **cumulative, not a delta**: render each one in place of the
previous, don't append.

VAD (voice-activity detection) chunking cuts on speech boundaries instead of a
fixed clock, which avoids the stutter you get when a window lands mid-word.
**It requires a Silero VAD model directory** containing a `model.onnx` — none
ships with the SDK, and the engine falls back to fixed windows without one.

---

## 3. XybridModel

Loaded model instance for running inference.

### Dart

```dart
class XybridModel {
  // Properties
  String get modelId;

  // Voice discovery (TTS models only)
  List<VoiceInfo>? get voices;
  VoiceInfo? get defaultVoice;
  bool get hasVoices;
  VoiceInfo? voice({required String voiceId});

  // Inference
  Future<XybridResult> run({
    required Envelope envelope,
    GenerationConfig? config,
  });
  Future<XybridResult> runWithContext({
    required Envelope envelope,
    required ConversationContext context,
    GenerationConfig? config,
  });

  // Streaming (LLM token-by-token)
  Stream<StreamToken> runStreaming({
    required Envelope envelope,
    GenerationConfig? config,
  });
  Stream<StreamToken> runStreamingWithFallback({
    required Envelope envelope,
    required RunOptions options,
    GenerationConfig? config,
  });
  Stream<StreamToken> runStreamingWithContext({
    required Envelope envelope,
    required ConversationContext context,
    GenerationConfig? config,
  });

  // Streaming TTS (audio chunk-by-chunk)
  // Emits each sentence-chunk's raw PCM (+ sample rate) as it is synthesized,
  // instead of one batched WAV, so playback can start after the first sentence.
  // Unsubscribing the stream (barge-in) stops synthesis at the next chunk.
  Stream<TtsStreamEvent> runTtsStreaming({
    required Envelope envelope,
    required RunOptions options,
  });

  // Unity uses RunTtsStreaming(envelope, onAudio, cancellationToken) and
  // RunTtsStreamingAsync with the same arguments. Audio is owned PCM16 LE,
  // carrying sampleRate, channels and firstSample (per-channel offset).
  // Both return TtsStreamResult: completed, cancelled, limited, or failed.
  // Calls run off the main/audio thread; callbacks run on the draining worker.
  // The existing native RunStream/StreamNext/StreamResult/StreamClose protocol
  // delivers Audio events for TTS models and Token events for text models.
  // Kitten cancellation reaches the active native session without the model
  // lock; pre-cancelled/queued requests never synthesize. Cancellation discards
  // queued audio; callers invalidate already scheduled playback themselves.
  // Dispose only after the asynchronous run has returned.
  // Batch Kitten output uses the existing raw PCM16 LE audio contract.
  // Unity InferenceResult.SpeechStatus / LimitedChunks expose partial limits;
  // Success is false for limited/cancelled batch output, with AudioBytes retained.
  // RunTts (byte-only convenience) therefore throws on a limit.
  // Kitten Run with a cancellation token collects the controlled stream, so
  // live interruption also retains a cancelled batch outcome/partial PCM.
  // ZzzEmbed metadata adds sentence_chunks=false and accelerate=false. The
  // latter is macOS-only. max_tokens=0 uses available LM-window room, with the
  // engine's split-chunk runaway guard; explicit caps remain explicit. Kitten
  // owns text splitting and preserves expression markup. Limited output is
  // partial audio, never an unqualified completed request.

  // Benchmarking
  Future<BenchmarkResult> benchmark({
    required Envelope envelope,
    required int iterations,
    required int warmupIterations,
  });

  // Lifecycle
  //
  // Both run on a background worker and return a Future — `unload()` is NOT a
  // synchronous `void`. `unload()` genuinely frees model memory: the executor
  // is reset and the underlying ORT / GGUF inference session is dropped.
  Future<void> warmup();
  Future<void> unload();

  // Hardware info (planned; Rust only today, as ExecutionProviderInfo::current()).
  // Describes ONNX Runtime: name is always "cpu"; coremlAvailable means the
  // Core ML execution provider is linked into the build, not in use.
  ExecutionProviderInfo executionProviderInfo();
}
```

### Kotlin

```kotlin
class XybridModel {
  val modelId: String
  fun defaultGenerationConfig(): XybridGenerationConfig

  // Voice discovery (TTS models only)
  val voices: List<VoiceInfo>?
  val defaultVoice: VoiceInfo?
  val hasVoices: Boolean
  fun voice(voiceId: String): VoiceInfo?

  suspend fun run(
    envelope: Envelope,
    config: GenerationConfig? = null
  ): XybridResult

  suspend fun runWithContext(
    envelope: Envelope,
    context: ConversationContext,
    config: GenerationConfig? = null
  ): XybridResult

  // Lifecycle — `unload()` frees model memory (resets the executor, drops the
  // ORT / GGUF session). Sync on the model; `*Async` variants hop to Dispatchers.IO.
  fun warmup()
  fun unload()
  suspend fun warmupAsync()
  suspend fun unloadAsync()
}
```

### Rust

```rust
impl XybridModel {
    pub fn run_with_options(
        &self,
        envelope: &Envelope,
        options: &RunOptions,
    ) -> SdkResult<InferenceResult>;

    pub fn run_streaming_with_options<F>(
        &self,
        envelope: &Envelope,
        options: &RunOptions,
        on_token: F,
    ) -> SdkResult<InferenceResult>;
}
```

The generated Swift and C# model types expose the same generation-default call
as `defaultGenerationConfig()` / `DefaultGenerationConfig()`. These reads use
load-time metadata snapshots, so they do not wait behind an in-flight
inference's model write lock.

### Choice scoring (Rust)

A `ChoiceScorer` model (see [`MODEL_METADATA.md`](MODEL_METADATA.md#choicescorer))
scores a closed list of candidates against one context instead of generating
output. Build the input with `Envelope::choice_request` and run it through
`run`, `run_with_options` or `run_async`; the scores come back in
`InferenceResult::choice_scores()`.

```rust
use xybrid_sdk::ir::{Envelope, EnvelopeKind};
use xybrid_sdk::{Choice, ModelLoader};

let model = ModelLoader::from_directory("models/cua-s1-forms")?.load()?;
model.warmup()?; // loads the scorer and checks the model against its spec

let request = Envelope::choice_request(
    Envelope::new(EnvelopeKind::Text("FORM Intake\nELEMENT Edit \"Phone\" value=\"\"".into())),
    vec![
        Choice::new("tel", "fill Tel: (503) 555-0142"),
        Choice::new("name", "fill Name: Jane Doe"),
    ],
);
let result = model.run(&request, None)?;
let scores = result.choice_scores().expect("a scorer returns choice scores");
let best = &scores.entries[scores.best().expect("at least two candidates")];
println!("{} {:.3}", best.id, best.score);
```

- `is_choice_scorer()` tells a scorer apart, and `fixed_choices()` lists the
  candidates it appends after the caller's; their ids are reserved.
- `ChoiceScores.entries` holds one `ChoiceScore { id, logit, score, fixed }`
  per candidate, the caller's choices first, then the fixed ones. `best()` is
  the index of the highest score and `margin()` its lead over the runner-up.
  Scores rank the offered candidates against each other; they are not
  calibrated probabilities.
- Every other entry point (streaming, `*_with_context`, pipelines) refuses a
  scorer, every other model refuses a choice request, and a scorer refuses any
  other input, all before any backend or cloud call; the `run*` methods report
  `SdkError::UnsupportedModelCapability`. Choice requests never go to the
  cloud.
- An invalid request (an empty context, fewer than two or more than
  `max_choices` candidates, or an empty, repeated or reserved id) fails with
  `SdkError::InferenceError`. Errors name positions and counts, never ids,
  texts or the context. When ONNX Runtime fails, its own message, which can
  quote input bytes, is withheld, and so is the shape of a wrong-shaped output,
  which a model can derive from the request. Scorer sessions and runs set ONNX
  Runtime's own log level to fatal, so ONNX Runtime logs nothing below fatal
  for them, such as that message or a warning that quotes what the request
  produced. Its process-wide logger is not covered; by default it follows
  `ORT_LOG`.
- The language bindings refuse to load a choice scorer.
- From the command line, `xybrid run --input-text <context> --choice ID=TEXT`
  sends the same request and prints the scores; see the
  [CLI reference](../content/docs/cli/reference/run.mdx#choice-scoring).

### Implementation Status

| Method | Dart | Kotlin | Swift | C# |
|--------|------|--------|-------|----|
| `modelId` | — | — | — | ✅ |
| `voices` | — | ✅ | ✅ | ✅ |
| `defaultVoice` | — | 🚧 | 🚧 | ✅ |
| `hasVoices` | — | ✅ | ✅ | ✅ |
| `defaultGenerationConfig()` | — | ✅ | ✅ | ✅ |
| `voice()` | — | ✅ | ✅ | ✅ |
| `run()` | ✅ | ✅ | ✅ | ✅ |
| `runWithOptions()` / `run_with_options()` | Rust ✅ | 🚧 `run(envelope, options)` | 🚧 `run(envelope:options:)` | planned |
| `runWithContext()` | ✅ | ✅ | ✅ | ✅ |
| `runWithContextOptions()` / `run_with_context_options()` | Rust ✅ | 🚧 `runWithContext(envelope, context, options)` | 🚧 `runWithContext(envelope:context:options:)` | planned |
| `runStreaming()` | ✅ | 🚧 `streamTokens` | 🚧 `streamTokens` | ✅ |
| `runStreamingWithOptions()` / `run_streaming_with_options()` | Rust ✅ | 🚧 `streamTokens` | 🚧 `streamTokens` | planned |
| `runTtsStreaming()` / `run_tts_streaming()` | ✅ | — | — | — |
| `runStreamingWithFallback()` | ✅ | planned | planned | planned |
| `runStreamingWithContext()` | ✅ | 🚧 pull API `runStreamWithContext` | 🚧 pull API `runStreamWithContext` | ✅ |
| `runStreamingWithContextOptions()` / `run_streaming_with_context_options()` | Rust ✅ | 🚧 pull API `runStreamWithContext` | 🚧 pull API `runStreamWithContext` | planned |
| `benchmark()` | — | — | — | — |
| `warmup()` | ✅ | ✅ | ✅ | — |
| `unload()` | ✅ | ✅ | ✅ | — |
| `isCloudServing()` | ✅ | ✅ | ✅ | ✅ |
| `downloadStatus()` | ✅ | ✅ | ✅ | ✅ |
| `awaitDownload()` | — | ✅ | ✅ | ✅ |
| `downloadProgress()` | ✅ | ✅ | ✅ | ✅ |
| `executionProviderInfo()` / `ExecutionProviderInfo::current()` | Rust ✅ | planned | planned | planned |

While a speculative load is still downloading, `isCloudServing()` is true and
`downloadStatus()` returns a consistent read of the state (`downloading` /
`ready` / `failed` / `cancelled`), a `0.0..=1.0` fraction, `downloadedBytes`
and `totalBytes`. The fraction is aggregated across every artifact the model
needs and never moves backwards; `1.0` is reserved for `ready`, because
checksum verification and extraction still run after the last byte lands.
`totalBytes` is null when the source publishes no size (a Hugging Face repo, or
a registry entry without one) — `downloadedBytes` is exact either way.

`awaitDownload(timeoutMs)` blocks until the download settles — call it off the
UI thread. `downloadProgress()` is the pushed form on every SDK: a
flutter_rust_bridge stream sink on Dart, and a BoltFFI stream elsewhere, which
carries items Rust → host only so no closure crosses the FFI boundary.

`XybridResult.executionTarget` reports whether the device or the cloud produced
the answer, even when both legs requested the same model id.

---

## 4. XybridPipeline

Multi-stage inference pipelines.

### Dart

```dart
class XybridPipeline {
  // Factory methods
  factory XybridPipeline.fromYaml(String yamlContent);
  factory XybridPipeline.fromFile(String path);
  factory XybridPipeline.fromBundle(String path);

  // Properties
  String? get name;
  BigInt get stageCount;
  List<String> get stageNames;

  // Execution
  Future<XybridResult> run({required Envelope envelope});
}
```

### Kotlin

```kotlin
class XybridPipeline {
  companion object {
    fun fromYaml(yaml: String): XybridPipeline
    fun fromFile(path: String): XybridPipeline
    fun fromBundle(path: String): XybridPipeline

    suspend fun fromYamlAsync(yaml: String): XybridPipeline
    suspend fun fromFileAsync(path: String): XybridPipeline
    suspend fun fromBundleAsync(path: String): XybridPipeline
  }

  fun name(): String?
  fun stageCount(): UInt
  fun stageNames(): List<String>
  fun run(envelope: XybridEnvelope, options: XybridRunOptions?): XybridPipelineResult
  fun run(envelope: XybridEnvelope): XybridPipelineResult
  suspend fun runAsync(envelope: XybridEnvelope, options: XybridRunOptions? = null): XybridPipelineResult
}

// Sugar on the result
fun XybridPipelineResult.stage(id: String): XybridStageResult?
val XybridPipelineResult.text: String?
val XybridPipelineResult.audioBytes: ByteArray?
val XybridStageResult.text: String?
val XybridStageResult.audioBytes: ByteArray?
```

### Swift

```swift
let pipeline = try await XybridPipeline.fromYamlAsync(yaml)
print(pipeline.name() ?? "unnamed")
print(pipeline.stageNames())

let result = try await pipeline.runAsync(envelope: input)
transcript.text = result.stage("asr")?.text   // what it heard
reply.text = result.stage("llm")?.text        // what it answered
try player.play(result.audioBytes)            // the final output

for stage in result.stages {
    print("\(stage.stageId): \(stage.latencyMs) ms on \(stage.executionTarget)")
}
```

The generated handle also provides blocking `init(fromYaml:)`,
`init(fromFile:)`, `init(fromBundle:)`, and `run(envelope:options:)` calls.

### C# (Unity)

```csharp
using var pipeline = Pipeline.FromYaml(yaml);
Debug.Log($"{pipeline.Name}: {pipeline.StageCount} stages");

PipelineResult result = pipeline.Run(input);
transcript.text = result.Stage("asr")?.Text;
reply.text = result.Stage("llm")?.Text;
foreach (StageResult stage in result.Stages)
{
    Debug.Log($"{stage.StageId}: {stage.LatencyMs} ms on {stage.ExecutionTarget}");
}
```

### Pipeline result

A run returns every stage's output, not only the final one, so an
`ASR -> LLM -> TTS` pipeline exposes the transcript and the reply as well as
the audio.

| `XybridPipelineResult` | |
|---|---|
| `envelope` | The final stage's output (same as the last stage's `envelope`) |
| `outputType` | Type of the final output |
| `latencyMs` | Wall-clock time of the whole run |
| `stages` | Every executed stage, in order |

| `XybridStageResult` | |
|---|---|
| `stageId` | The YAML `id:`, or the model ID when the stage declares none; matches `stageNames()` |
| `envelope` | This stage's output, which is also the next stage's input |
| `outputType` | Type of this stage's output |
| `latencyMs` | This stage's latency |
| `executionTarget` | Where this stage ran (`local` / `cloud`); stages can differ |
| `metrics` | TTFT and tokens per second when the stage is a language model |

Of `XybridRunOptions`, only `correlationId` applies to a pipeline run. Setting
`generationConfig` or `abortOn` fails with `ConfigError` instead of being
ignored; per-stage generation settings belong in the pipeline YAML.

A run fails if any stage's output cannot be represented, as described under
[Result Types](#7-result-types); Dart, which returns only the final output,
checks that one.

### Rust

```rust
impl Pipeline {
    pub fn run_with_options(
        &self,
        envelope: &Envelope,
        options: &RunOptions,
    ) -> PipelineResult<PipelineExecutionResult>;

    pub async fn run_async_with_options(
        &self,
        envelope: &Envelope,
        options: &RunOptions,
    ) -> PipelineResult<PipelineExecutionResult>;
}

impl Xybrid {
    pub fn run_pipeline_with_options(
        yaml: &str,
        envelope: &Envelope,
        options: &RunOptions,
    ) -> PipelineResult<PipelineExecutionResult>;

    pub fn run_pipeline_streaming_with_options<F>(
        yaml: &str,
        envelope: &Envelope,
        options: &RunOptions,
        on_token: F,
    ) -> PipelineResult<PipelineExecutionResult>;
}
```

### Implementation Status

| Method | Dart | Kotlin | Swift | C# |
|--------|------|--------|-------|----|
| `fromYaml()` | ✅ | ✅ | ✅ | ✅ |
| `fromFile()` | ✅ | ✅ | ✅ | ✅ |
| `fromBundle()` | ✅ | ✅ | ✅ | ✅ |
| `name` | ✅ | ✅ | ✅ | ✅ |
| `stageCount` | ✅ | ✅ | ✅ | ✅ |
| `stageNames` | ✅ | ✅ | ✅ | ✅ |
| `run()` | ✅ | ✅ | ✅ | ✅ |
| `run(envelope, options)` / `run_with_options()` | Rust ✅ | ✅ | ✅ | — |
| per-stage outputs (`result.stages`) | Rust ✅ | ✅ | ✅ | ✅ |
| `runPipelineStreamingWithOptions()` / `run_pipeline_streaming_with_options()` | Rust ✅ | planned | planned | planned |

All foreign SDKs intentionally expose one pipeline handle. Their constructors
collapse Rust's `PipelineRef` parse/resolve step, avoiding a second opaque FFI
handle that exists only to return the first one. Dart still returns the final
stage only, as an `XybridResult` whose `metrics.stageLatenciesMs` lists each
stage's latency.

---

## 5. Envelope

Universal input/output container.

`Envelope.decisionRequestJson(json)` accepts a bounded Liquid SystemOne JSON string;
`Envelope.decisionRequest(request)` accepts ordered typed builders. Both use the
existing model `run` surface. JSON content remains text at foreign boundaries to
preserve order, signed zero and large integers. Decisions are local-only: streaming,
history, generation options, cloud fallback and pipelines are refused in text/v1.
See [native decision examples](../guides/decision-bindings.md) for all SDKs.

**Design Note**: Envelope is task-agnostic. Optional metadata parameters (like `voiceId` and `speed`)
are passed through to pipeline stages that understand them. Stages that don't need these params
simply ignore them. This allows a single envelope type to flow through multi-stage pipelines
(e.g., ASR → LLM → TTS) without type changes.

Image envelopes carry encoded bytes plus a `format` tag (`"png" | "jpeg" | "webp"`); preprocessing
pipelines decode and resize them. The shared image constructor validates the encoded payload before
any binding or CLI surface hands it to model execution. Defaults are capped at 10 MiB encoded bytes
and 16,777,216 decoded pixels, with PNG, JPEG, and WebP supported. Animated WebP is rejected for v1;
EXIF orientation is not applied at envelope construction and remains the responsibility of the
future image preprocessing step. Debug output, human-readable JSON, telemetry summaries, and errors
must report only low-risk metadata such as format, byte count, width, and height, never image bytes.

Multi-part user messages combine a text prompt with one or more image envelopes for vision-language
models — see `Envelope.userMessage` below. The `images` list accepts only image envelopes returned
by `Envelope.image` or `Envelope.imageRaw`; text, audio, embedding, or nested multi-part envelopes
are invalid.

Raw image envelopes are the binding surface for camera or canvas frames that already exist
as pixels (the Dart binding is implemented; Kotlin/Swift/C# remain planned).
`Envelope.imageRaw` carries owned pixel bytes plus explicit `ImagePlane` descriptors
rather than a single stride, so packed RGB/BGRA/RGBA, NV12/NV21, and I420 buffers are all
representable without JPEG re-encoding. YUV inputs require `YuvColorInfo`; RGB-family inputs must
not carry it. Unsupported v1 raw formats such as P010, 10-bit YUV, premultiplied alpha, or opaque
handles surface as `UnsupportedPixelFormat` before any pixel bytes are read. Debug output and JSON
summaries report only format, byte count, dimensions, and plane count.

### Dart

```dart
class XybridEnvelope {
  // Factory methods
  factory XybridEnvelope.text(
    String text, {
    String? voiceId,      // Optional: TTS voice selection
    double? speed,        // Optional: TTS speed multiplier
  });
  factory XybridEnvelope.audio(
    List<int> audioBytes, {
    int sampleRate = 16000,
    int channels = 1,
  });
  factory XybridEnvelope.embedding(List<double> embedding);

  // Vision
  factory XybridEnvelope.image({
    required List<int> bytes,
    required String format, // "png" | "jpeg" | "jpg" | "webp"
  });

  // Raw vision frames (camera/canvas pixels, no JPEG re-encoding)
  factory XybridEnvelope.imageRaw({
    required List<int> pixels,
    required PixelFormat pixelFormat,
    required int width,
    required int height,
    required List<ImagePlane> planes,
    YuvColorInfo? color,
  });
  factory XybridEnvelope.userMessage({
    required String text,
    List<XybridEnvelope> images = const [],
  });

  // Role support (for conversational context)
  factory XybridEnvelope.textWithRole(String text, MessageRole role);
  XybridEnvelope withRole(MessageRole role);
}
```

### Kotlin

```kotlin
sealed class XybridEnvelope {
  data class Text(
    val text: String,
    val voiceId: String? = null,
    val speed: Double? = null
  ) : XybridEnvelope()
  data class Audio(
    val bytes: ByteArray,
    val sampleRate: UInt = 16000u,
    val channels: UInt = 1u
  ) : XybridEnvelope()
  data class Embedding(val data: List<Float>) : XybridEnvelope()

  // Vision
  data class Image(
    val bytes: ByteArray,
    val format: String,          // "png" | "jpeg" | "webp"
  ) : XybridEnvelope()
  data class UserMessage(
    val text: String,
    val images: List<XybridEnvelope> = emptyList(),
  ) : XybridEnvelope()

  // Raw vision frames (planned)
  data class RawImage(
    val pixels: ByteArray,
    val pixelFormat: PixelFormat,
    val width: Int,
    val height: Int,
    val planes: List<ImagePlane>,
    val color: YuvColorInfo? = null,
  ) : XybridEnvelope()
}

object Envelope {
  fun text(text: String): XybridEnvelope
  fun text(text: String, voiceId: String, speed: Double = 1.0): XybridEnvelope
  fun audio(bytes: ByteArray, sampleRate: UInt = 16000u, channels: UInt = 1u): XybridEnvelope
  fun embedding(data: List<Float>): XybridEnvelope
  fun image(bytes: ByteArray, format: String): XybridEnvelope
  fun userMessage(text: String, images: List<XybridEnvelope> = emptyList()): XybridEnvelope
}
```

### Swift

```swift
// Generated enum cases
let encoded = XybridEnvelope.image(bytes: imageData, format: "jpeg")
let message = XybridEnvelope.userMessage(text: "describe this", images: [encoded])

// Validated convenience overloads
let checkedImage = try XybridEnvelope.image(imageData, format: "jpg")
let checkedMessage = try XybridEnvelope.userMessage("describe this", images: [checkedImage])
```

### C# (Unity)

```csharp
// Encoded vision input
using var image = Envelope.Image(imageBytes, "jpeg");
using var message = Envelope.UserMessage(
    "Describe this image",
    new[] { image }
);

using var result = model.Run(message);
```

### Implementation Status

| Factory | Dart | Kotlin | Swift | C# |
|---------|------|--------|-------|----|
| `text()` | ✅ | ✅ | ✅ | ✅ |
| `text(voiceId, speed)` | ✅ | ✅ | ✅ | ✅ |
| `audio()` | ✅ | ✅ | ✅ | ✅ |
| `embedding()` | ✅ | ✅ | ✅ | — |
| `textWithRole()` | ✅ | — | — | ✅ |
| `withRole()` | ✅ | — | — | — |
| `image()` | ✅ | ✅ | ✅ | ✅ |
| `imageRaw()` | ✅ | 📋 | 📋 | 📋 |
| `userMessage()` | ✅ | ✅ | ✅ | ✅ |

Legend: ✅ implemented · 📋 planned · — not applicable for this binding.

---

## 6. VoiceInfo (TTS Voice Metadata)

Voice metadata for TTS models. Available via `XybridModel.voices` for models with voice support.

### Dart

```dart
class VoiceInfo {
  final String id;           // Unique voice identifier (e.g., "af_bella")
  final String name;         // Display name (e.g., "Bella")
  final String? gender;      // "male", "female", "neutral"
  final String? language;    // BCP-47 language tag (e.g., "en-US")
  final String? style;       // Voice style (e.g., "cheerful", "professional")
  final bool isDefault;      // Whether this is the model's default voice
}
```

### Kotlin

```kotlin
data class VoiceInfo(
  val id: String,
  val name: String,
  val gender: String?,
  val language: String?,
  val style: String?,
  val isDefault: Boolean
)
```

### Implementation Status

| Property | Dart | Kotlin | Swift | C# |
|----------|------|--------|-------|----|
| `id` | — | ✅ | ✅ | ✅ |
| `name` | — | ✅ | ✅ | ✅ |
| `gender` | — | ✅ | ✅ | ✅ |
| `language` | — | ✅ | ✅ | ✅ |
| `style` | — | ✅ | ✅ | ✅ |
| `isDefault` | — | — | — | — |

### Usage Example

```dart
// Load TTS model
final loader = Xybrid.model(modelId: "kokoro-82m");
final model = await loader.load();

// Discover available voices
if (model.hasVoices) {
  print("Available voices:");
  for (final voice in model.voices!) {
    final marker = voice.isDefault ? " (default)" : "";
    print("  ${voice.id}: ${voice.name}$marker");
  }
}

// Run with specific voice
final result = await model.run(
  envelope: XybridEnvelope.text(
    "Hello world!",
    voiceId: "am_adam",
    speed: 1.0,
  ),
);

// Use default voice (omit voiceId)
final result2 = await model.run(
  envelope: XybridEnvelope.text("Hello!"),
);
```

### Pipeline Usage

The optional `voiceId` and `speed` parameters work seamlessly in pipelines:

```dart
// Pipeline: ASR → LLM → TTS
final pipeline = XybridPipeline.fromYaml('''
name: voice-assistant
stages:
  - model: whisper-tiny-ggml
  - model: llama-3-8b
  - model: kokoro-82m
''');
await pipeline.load();

final result = await pipeline.run(
  envelope: XybridEnvelope.audio(micInput),
);
```

For pipeline-level voice configuration, use stage config in YAML:

```yaml
name: voice-assistant
stages:
  - model: whisper-tiny-ggml
  - model: llama-3-8b
  - model: kokoro-82m
    config:
      voice_id: "am_adam"
      speed: 1.0
```

---

## 7. Result Types

Decision results expose `decisions` (`Decisions` in C#), containing ordered typed
answers, `passes` and total `inputTokens`. Distribution probabilities remain f64;
JSON bridges encode a negative-infinite raw score as `"-Infinity"`. `tokensIn`
and `tokensOut` read envelope usage metadata (`tokensOut` is zero for decisions). These accessors add no fields to frozen result wire
records. Swift/Kotlin/Python/Unity use an appended decision envelope variant;
Flutter ships its new internal result carrier and regenerated Rust/Dart bridge
together. Actual model/package/device qualification remains a release gate.

> **Audio format**: TTS models produce raw PCM audio bytes (16-bit signed, little-endian).
> Typical sample rate is 24kHz mono (e.g., Kokoro TTS). The audio is returned as raw bytes,
> not base64-encoded. Convert to WAV or feed directly to platform audio APIs.

A result always carries its output. If a run produces an output the binding has
no field for, the run fails instead of returning success with empty payload
fields: `UnsupportedModelCapability` (code 20) on Kotlin, Swift, C# and Python,
an `Unsupported model capability:` error on Dart. Streams end with that error
instead of a completion. No shipped model produces such an output today.

### Dart

```dart
class XybridResult {
  final bool success;
  final String? error;
  final String? text;
  final Uint8List? audioBytes;   // Raw PCM bytes (16-bit signed LE)
  final Float32List? embedding;
  final int latencyMs;
  final String? reasoningContent;

  // Convenience
  bool get isFailure;
  Uint8List? audioAsWav({int sampleRate = 24000, int channels = 1});
}
```

### Kotlin

```kotlin
data class XybridResult(
  val success: Boolean,
  val error: String?,
  val text: String?,
  val audioBytes: ByteArray?,    // Raw PCM bytes (16-bit signed LE)
  val embedding: FloatArray?,
  val outputType: OutputType,
  val latencyMs: Int,
  val modelId: String,
  val reasoningContent: String?
) {
  val isFailure: Boolean
  val latencySeconds: Double
}

enum class OutputType { TEXT, AUDIO, EMBEDDING, UNKNOWN }
```

### C# (Unity)

```csharp
public sealed class InferenceResult : IDisposable
{
  public bool Success { get; }
  public string Error { get; }
  public string Text { get; }
  public byte[] AudioBytes { get; }     // Raw PCM bytes (16-bit signed LE)
  public float[] Embedding { get; }
  public OutputType OutputType { get; }
  public uint LatencyMs { get; }
  public string ReasoningContent { get; }
  public bool HasAudio { get; }
  public bool HasEmbedding { get; }
  public IReadOnlyList<PhonemeTiming> PhonemeTimings { get; }  // Never null
  public bool HasPhonemeTimings { get; }
}

public enum OutputType { Text, Audio, Embedding, Unknown }
```

### InferenceMetrics

Typed inference metrics surfaced on every `XybridResult`. LLM-specific fields
(`ttftMs`, `tokensPerSecond`, `prefillTps`, `decodeTps`, `tokensOut`) are
`null` when the model is ASR/TTS/embedding. `stageLatenciesMs` is empty for
`model.run()` and populated for `pipeline.run()`.

Population is best-effort: fields are parsed from the `Envelope.metadata`
string map written by `runtime_adapter::llm` and `execution::executor`.
Local LLM runs populate the LLM scalars; **cloud LLM runs currently surface
only `totalMs`** (the cloud adapter writes `backend` to envelope metadata
but not per-run scalars — those ride on span metadata today). Unparseable
values become `null`. Input-token counts (`promptTokens` / `tokensIn`) are
not on this surface yet — they exist as span metadata only and will be
added once an adapter writes the key to the envelope.

```dart
class XybridInferenceMetrics {
  final int totalMs;
  final int? ttftMs;
  final double? tokensPerSecond;
  final double? prefillTps;
  final double? decodeTps;
  final int? tokensOut;
  final List<XybridStageLatency> stageLatenciesMs;
}

class XybridStageLatency {
  final String stageId;
  final int latencyMs;
}
```

```kotlin
data class XybridInferenceMetrics(
  val totalMs: Int,
  val ttftMs: Int?,
  val tokensPerSecond: Double?,
  val prefillTps: Double?,
  val decodeTps: Double?,
  val tokensOut: Int?,
  val stageLatenciesMs: List<XybridStageLatency>
)

data class XybridStageLatency(val stageId: String, val latencyMs: Int)
```

```swift
public struct XybridInferenceMetrics {
  public let totalMs: Int
  public let ttftMs: Int?
  public let tokensPerSecond: Double?
  public let prefillTps: Double?
  public let decodeTps: Double?
  public let tokensOut: Int?
  public let stageLatenciesMs: [XybridStageLatency]
}

public struct XybridStageLatency {
  public let stageId: String
  public let latencyMs: Int
}
```

```csharp
public sealed class InferenceMetrics
{
  public uint TotalMs { get; }
  public uint? TtftMs { get; }
  public float? TokensPerSecond { get; }
  public float? PrefillTps { get; }
  public float? DecodeTps { get; }
  public uint? TokensOut { get; }
  public IReadOnlyList<StageLatency> StageLatenciesMs { get; }
}

public sealed class StageLatency
{
  public string StageId { get; }
  public uint LatencyMs { get; }
}
```

### Phoneme timings (TTS)

A TTS result says when each phoneme is spoken in its audio if the model
declares a per-token duration output (`duration`, `durations` or `pred_dur`;
see [`TTSAudioEncode`](MODEL_METADATA.md#ttsaudioencode)). Use it to drive lip
sync or word highlighting from the playback clock. KittenTTS 0.8 declares
`duration`; stock Kokoro-82M needs the output added first, which
`tools/conformance/expose_tts_duration.py` does without changing the audio.
For every other model the list is empty.

Each entry is one token the model was fed, named by its symbol in the tokens
file: a phoneme character, a stress mark (`ˈ`, `ˌ`), a space or a punctuation
mark. `start` and `end` are seconds from the first sample of `audioBytes`, the
audio exactly as returned, after silence trimming and the crossfades between
long-text chunks. Entries are in order, never overlap and stay within the
audio. Pads and silence tokens are not listed, so there can be gaps between
entries, and audio after the last one when the model's end pad is audible (up
to about 0.1 s on KittenTTS 0.8; none on Kokoro-82M).

```rust
// xybrid_core::ir::PhonemeTiming, also reachable as xybrid_sdk::ir::PhonemeTiming
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhonemeTiming {
    pub phoneme: String,
    pub start: f32,  // seconds
    pub end: f32,    // seconds
}

impl InferenceResult {
    /// Empty when the key is absent or malformed.
    pub fn phoneme_timings(&self) -> Vec<PhonemeTiming>;
}
```

```csharp
public sealed class PhonemeTiming
{
  public string Phoneme { get; }
  public float Start { get; }   // Seconds from the first sample of AudioBytes
  public float End { get; }
}
```

```csharp
using var result = model.Run(Envelope.Text(line, voiceId, speed));
result.ThrowIfFailed();
byte[] pcm = result.AudioBytes;
foreach (var t in result.PhonemeTimings)
    Debug.Log($"{t.Phoneme}: {t.Start:F3}-{t.End:F3} s");
```

The timings travel in the result envelope's metadata under `phoneme_timings`
(`Envelope::PHONEME_TIMINGS_METADATA_KEY` in Rust) as a JSON array. The key is
absent, not empty, when there are none:

```json
[{"phoneme":"h","start":0.0125,"end":0.05},{"phoneme":"ə","start":0.05,"end":0.1}]
```

Kotlin, Swift and Python have no typed field yet; read that entry from
`result.envelope.metadata` and parse the JSON. Dart results carry no envelope
metadata, so Dart has no timings yet. No binding gets timings from streaming
TTS, the zzz speech engines (Phonon, Kitten TTS 2), codec TTS (NeuTTS) or runs
answered by the cloud.

### Implementation Status

| Property | Dart | Kotlin | Swift | C# |
|----------|------|--------|-------|----|
| `success` | ✅ | ✅ | ✅ | ✅ |
| `error` | ✅ | — | — | ✅ |
| `text` | ✅ | ✅ | ✅ | ✅ |
| `audioBytes` | ✅ | ✅ | ✅ | ✅ |
| `embedding` | ✅ | ✅ | ✅ | ✅ |
| `outputType` | — | — | — | ✅ |
| `latencyMs` | ✅ | ✅ | ✅ | ✅ |
| `modelId` | — | — | — | ✅ |
| `reasoningContent` | ✅ | ✅ | ✅ | ✅ |
| `isFailure` | ✅ | ✅ | ✅ | ✅ |
| `audioAsWav()` | ✅ | — | — | — |
| `metrics` | ✅ | ✅ | ✅ | ✅ |
| `metrics.ttftMs` | ✅ | ✅ | ✅ | ✅ |
| `metrics.tokensPerSecond` | ✅ | ✅ | ✅ | ✅ |
| `metrics.stageLatenciesMs` | ✅ | ✅ | ✅ | ✅ |
| `phonemeTimings` | — | — | — | ✅ |
| `hasPhonemeTimings` | — | — | — | ✅ |

---

## 8. Supporting Types

### ConversationContext

Multi-turn LLM conversation support.

```dart
class ConversationContext {
  factory ConversationContext();
  ConversationContext withSystem(Envelope systemMessage);
  void push(Envelope message);
}
```

```kotlin
class ConversationContext {
  fun withSystem(systemMessage: Envelope): ConversationContext
  fun push(message: Envelope)
  fun history(): List<Envelope>
}
```

The generated Swift and C# context types expose the same `history()` /
`History()` snapshot. History deliberately excludes the persistent system
envelope.

**Multi-turn vision** (planned): when a user message contains images
(built via `Envelope.userMessage(text, images: [...])`), the image-bearing envelope
stays attached to its turn in the conversation history. Vision-capable backends
re-prefill image tokens at each turn that references them, matching `llama.cpp`'s
`mtmd` defaults. There is no separate image-embedding cache in the planned initial implementation; image bytes
remain in memory for as long as the `ConversationContext` references them.

### MessageRole

```dart
enum MessageRole { system, user, assistant }
```

```kotlin
enum class MessageRole { SYSTEM, USER, ASSISTANT }
```

### Raw-Frame Types (PixelFormat, ImagePlane, YuvColorInfo)

Supporting types for `Envelope.imageRaw` (see §5). The Rust shapes already exist
in `xybrid-core` (gated by the `vision` feature); the **Dart** binding surface is
implemented (realtime vision Phase B) and Kotlin/Swift/C# remain planned. They let
camera or canvas frames flow in as raw pixels — packed RGB/BGRA/RGBA, NV12/NV21, and
I420 — with explicit per-plane descriptors instead of JPEG re-encoding.

`PixelFormat` is the set of accepted raw pixel layouts. Unsupported v1 formats (P010,
10-bit YUV, premultiplied alpha, opaque handles) surface as `UnsupportedPixelFormat`
before any pixel bytes are read.

```dart
enum PixelFormat { rgb8, rgba8, bgra8, nv12, nv21, i420 }
```

```kotlin
enum class PixelFormat { RGB8, RGBA8, BGRA8, NV12, NV21, I420 }
```

`ImagePlane` describes one memory plane inside a raw pixel buffer. Packed RGB-family
inputs carry a single plane; NV12/NV21 carry two; I420 carries three. Plane validation
enforces row stride, pixel stride, and extents.

```dart
class ImagePlane {
  final int offset;       // byte offset where this plane begins
  final int rowStride;    // bytes between adjacent rows
  final int pixelStride;  // bytes between adjacent samples in a row
  final int width;        // plane width in samples (chroma may be subsampled)
  final int height;       // plane height in samples (chroma may be subsampled)
}
```

```kotlin
data class ImagePlane(
  val offset: Int,
  val rowStride: Int,
  val pixelStride: Int,
  val width: Int,
  val height: Int,
)
```

`YuvColorInfo` carries the color metadata required for raw YUV frames (`nv12`, `nv21`,
`i420`). RGB-family raw inputs must **not** carry it.

```dart
enum YuvColorMatrix { bt601, bt709, bt2020 }
enum YuvColorRange { limited, full }

class YuvColorInfo {
  final YuvColorMatrix matrix;
  final YuvColorRange range;
}
```

```kotlin
enum class YuvColorMatrix { BT601, BT709, BT2020 }
enum class YuvColorRange { LIMITED, FULL }

data class YuvColorInfo(
  val matrix: YuvColorMatrix,
  val range: YuvColorRange,
)
```

### GenerationConfig (LLM Generation Parameters)

Optional configuration for controlling LLM text generation. All fields are nullable —
when `null`, the model's defaults are used. Can be passed to **all inference methods**
(`run`, `runWithContext`, `runStreaming`, `runStreamingWithContext`), not just streaming.

#### Dart

```dart
class GenerationConfig {
  final int? maxTokens;            // Max tokens to generate (default: 2048)
  final double? temperature;       // Sampling temperature (default: 0.7)
  final double? topP;              // Nucleus sampling threshold (default: 0.9)
  final double? minP;              // Adaptive pruning threshold (default: 0.05)
  final int? topK;                 // Top-k sampling, 0 = disabled (default: 40)
  final double? repetitionPenalty; // Repetition penalty, 1.0 = off (default: 1.1)
  final List<String>? stopSequences;

  // Presets
  const GenerationConfig.greedy();    // temperature=0, topP=1, topK=0
  const GenerationConfig.creative();  // temperature=0.9, topP=0.95, topK=50
}
```

#### Kotlin

```kotlin
data class GenerationConfig(
  val maxTokens: UInt?,
  val temperature: Float?,
  val topP: Float?,
  val minP: Float?,
  val topK: UInt?,
  val repetitionPenalty: Float?,
  val stopSequences: List<String>?
)

// Presets
GenerationConfigs.greedy()    // temperature=0, topP=1, topK=0
GenerationConfigs.creative()  // temperature=0.9, topP=0.95, topK=50
```

#### Structured output (`grammar`)

`grammar` constrains decoding to a GBNF grammar. Build one from a JSON Schema
with `jsonSchemaToGbnf()`, or pass raw GBNF. llama.cpp-only — other backends
ignore it.

| Binding | Surface |
|---------|---------|
| Dart | `GenerationConfig.grammar` |
| Kotlin | `XybridGenerationConfig.grammar` |
| Swift | `XybridGenerationConfig.make(grammar:)` |
| C# (Unity) | `GenerationConfig.SetGrammar()` |

#### Usage

```dart
// Custom parameters
final result = await model.run(
  envelope: XybridEnvelope.text("Hello!"),
  config: GenerationConfig(temperature: 0.3, topK: 20, maxTokens: 256),
);

// Preset
final stream = model.runStreaming(
  envelope: XybridEnvelope.text("Write a poem"),
  config: GenerationConfig.creative(),
);
```

### RunOptions and AbortPolicy

Per-run controls for cooperative cancellation and resource-driven local abort.
Rust SDK methods with options are available as model-level `run_with_options`,
`run_with_context_options`, `run_streaming_with_options`, and
`run_streaming_with_context_options`, `run_tts_streaming` and its async partner,
plus pipeline-level `run_with_options`,
`run_async_with_options`, `Xybrid::run_pipeline_with_options`, and
`Xybrid::run_pipeline_streaming_with_options`.

```rust
let token = CancellationToken::new();
let options = RunOptions::new()
    .with_generation_config(GenerationConfig::greedy())
    .with_cancellation_token(token.clone())
    .with_abort_policy(
        AbortPolicy::default()
            .stop_on(AbortSignal::UserCancelled)
            .stop_on(AbortSignal::MemoryPressureCritical)
            .with_cloud_fallback(true)
            .with_max_grace_tokens(2),
    )
    .with_correlation_id("run-123");

let result = model.run_streaming_with_options(&envelope, &options, |token| {
    print!("{}", token.token);
    Ok(())
});
```

`fallback_to_cloud` is carried in policy and telemetry contracts so binding
layers and platform routing can restart on cloud where supported; local Rust
streaming abort is cooperative and checked before every emitted token.

TTS checks the same resource policy before synthesis and before audio packet
delivery. Kitten also polls it while native inference runs, independently of
the model lock; ONNX can stop only at chunk boundaries. Resource aborts return
`AbortedForCloudFallback` when the policy permits fallback, or an inference
error otherwise. `max_grace_tokens` counts additional audio packets on this
path; polling does not spend that budget. User cancellation returns a cancelled
TTS summary immediately after the backend drains, without packet grace or cloud
fallback. These checks preserve the fallback decision; they do not themselves
start a cloud request.
Completed and limited backend results remain authoritative if a resource
signal arrives during finalization. A resource fallback requires the backend
to confirm that local synthesis was interrupted; late signals do not restart
speech that has already finished.

**User cancellation (all bindings).** A caller
can abort an in-flight local streaming run via a `CancellationToken` cancel
handle. In Rust the token is paired with `RunOptions`
(`with_cancellation_token`); in Dart the caller constructs a
`CancellationToken` and passes it to the streaming run methods
(`runStreaming` / `runStreamingWithContext` / `runStreamingWithFallback`) via
the optional `cancellationToken` parameter. Cancellation is **cooperative**:
the token's cancelled state is checked before every emitted token, so it takes
effect at the next token boundary, not mid-token, and surfaces as the
`AbortSignal::UserCancelled` policy signal. When the token is cancelled — or
the Dart stream is unsubscribed mid-run (sink-close-as-cancel, with or without
a token) — Rust halts generation at the next token and **releases the model
write lock promptly**, so a follow-up run can start. The Dart cancel handle
exposes `cancel()` and an `isCancelled` getter.

**Abandoning a stream cancels its run.** Dropping the Rust `run_stream` stream,
dropping a facade streaming session, closing a Bolt stream (`stream_close`) or
unsubscribing the Dart stream before its terminal event stops the run at its
next token, as a cancelled token would. A Rust token callback does the same by
returning `AbortReason::UserCancelled`. Observability records the run as
cancelled (`error.type` `cancelled`), not as an error; see
[run outcomes](observability-coverage.md#run-outcomes).

```dart
final cancel = CancellationToken();
final stream = model.runStreaming(
  XybridEnvelope.text('Tell me a long story'),
  cancellationToken: cancel,
);
final sub = stream.listen((token) { /* ... */ });
// Later, stop Rust generation at its next token. Either call does it on its
// own; the token suits code that does not hold the subscription.
cancel.cancel();
await sub.cancel();
```

**The bolt bindings (Kotlin, Swift, C#).** The token reaches them as a
`XybridCancellationToken` handle with `cancel()` and `isCancelled()`, and it is
a **required** argument on every generated run entry point — BoltFFI cannot
express an optional handle parameter, so there is no way to say "no token" at
that layer. The hand-written wrappers hide this: they manufacture a throwaway
token for callers who do not supply one, and they bridge the host's own
cancellation primitive to it.

| Binding | Cancel a run by |
|---------|-----------------|
| Dart | passing a `CancellationToken`, or unsubscribing the stream |
| Swift | cancelling the `Task` around `runAsync` / `streamTokens` (or breaking out of the `for try await` loop), or passing a token to `run(envelope:options:cancel:)` |
| Kotlin | cancelling the coroutine around `runAsync` / `streamTokens`, or passing a token to the generated `run` |
| C# (Unity) | passing a `System.Threading.CancellationToken` to `Run` / `RunStreaming` |

> **Streaming stops mid-flight; batch does not.** Token checks happen at token
> boundaries, which only the streaming path has. A batch run honours a token
> that is already cancelled when it starts (`check_before_run`), but once the
> backend is generating, `run_with_options` has no token-aware path to stop it
> and the call finishes normally. Reach for the streaming surface when a
> mid-flight stop button matters. Decision models are the exception: their
> batch run polls the token between passes and inside each pass, and ends with
> `Cancelled` (see [decisions](decisions.md)).

```swift
// Swift — cancelling the consuming task stops native generation
let task = Task {
    for try await token in model.streamTokens(envelope: .text("Tell me a long story")) {
        render(token)
    }
}
task.cancel()   // generation stops at the next token
```

```kotlin
// Kotlin — cancelling the collector stops native generation, not just collection
val job = scope.launch { model.streamTokens(envelope).collect { render(it) } }
job.cancel()
```

```csharp
// C# / Unity
using var cts = new CancellationTokenSource();
var result = model.Run(Envelope.Text("Tell me a long story"), cancellationToken: cts.Token);
cts.Cancel();
```

**Preemptive cancel-and-replace (implemented, issue 11).** A continuous
live-capture loop wants *latest-frame-wins* semantics: when a new frame arrives
while the previous frame's inference is still running, the new run should cancel
the old one rather than head-of-line block behind it (every streaming call takes
the model's write lock for the whole generation). `runStreaming` and
`runStreamingWithContext` accept an optional `preempt` flag (default `false`).
When `preempt = true` **and** a `cancellationToken` is supplied, the new run
registers its token in the model's in-flight slot and cancels the previously
registered run **before** acquiring the write lock — the displaced run halts at
its next token, releases the lock, and the new run starts promptly. The
in-flight slot is a **separate mutex** on the model, held only for the brief
token swap and never across the write lock, so the two locks cannot deadlock and
a third concurrent start serializes safely on the slot. `preempt = false` (the
default for chat and one-shot callers) never touches the slot and is behaviorally
identical to the pre-preempt path; `preempt` with no token is a no-op.

```dart
// Live loop: each new frame cancels the in-flight one (latest-frame-wins).
final cancel = CancellationToken();
final stream = model.runStreaming(
  XybridEnvelope.text(frameQuestion),
  cancellationToken: cancel,
  preempt: true,
);
```

**Live mode / frame session (Rust, Dart, and the Bolt bindings: Swift, Kotlin,
Python, Unity and React Native through `RunOptions.frame_session_id`).** For
continuous live-capture loops (e.g. the Flutter vision-live loop), `RunOptions`
carries an optional `frameSessionId`: a caller-supplied id for one continuous
live-capture session, opaque to the SDK. `with_frame_session(frameSessionId)`
sets the id and `liveMode = true`; the facade and Bolt field does the same,
and ignores a blank id. It applies to batch and streaming model runs alike.
Pipelines take no frame session.

Every frame of a live session is counted in metrics. Detailed traces are
sampled per session: a frame is traced when at least the live trace interval
(`ObservabilityConfig::live_trace_interval`, 1 s by default) has passed since
the session's last traced frame, and the frames in between record metrics
only. The SDK remembers at most 1,024 sessions and forgets one 300 s after its
last frame. A traced live run carries `xybrid.live.session_id`. In-process
telemetry events for live runs carry `frame_session_id` and `live_mode`.
Defaults are `frameSessionId = null` and `liveMode = false`, which leaves
one-shot runs unchanged. In Dart there is no standalone `RunOptions` builder
yet; the capability is reachable through the optional `frameSessionId`
parameter of the streaming run methods (`runStreaming` /
`runStreamingWithContext`).

```rust
// Rust — tag every run of one live-capture session.
let session_id = uuid::Uuid::new_v4().to_string(); // caller-generated
let options = RunOptions::new()
    .with_cancellation_token(token.clone())
    .with_frame_session(session_id); // sets frameSessionId + liveMode = true
```

```dart
// Dart — tag a live-capture session via the streaming parameter.
final sessionId = const Uuid().v4(); // caller-generated, one per live session
final stream = model.runStreaming(
  envelope,
  cancellationToken: token,
  preempt: true,
  frameSessionId: sessionId,
);
```

`AbortSignal` is the shared policy enum. Rust currently supports
`UserCancelled`, `MemoryPressureWarn`, `MemoryPressureCritical`, `ThermalHot`,
and `ThermalCritical`; the Flutter `AbortSignal` enum exposes the customer-facing
fallback signals `memoryPressureCritical` and `thermalCritical`. User
cancellation is reachable from Dart (issue 10) via the `CancellationToken`
handle rather than a Dart `AbortSignal.userCancelled` value — passing a
cancelled token makes the run observe `UserCancelled` under the hood.

Flutter exposes the customer opt-in surface as `RunOptions.cloudFallback(...)`
plus `AbortPolicy.cloudFallback(...)`; plain `RunOptions()` stays neutral and
does not opt into cloud retry. The Flutter FFI adapter maps that policy to the
Rust SDK abort policy, including the selected memory/thermal stop signals,
`fallbackToCloud`, and grace-token budget, and uses
`runStreamingWithFallback(...)` for the continuous token stream.

For a resource-triggered retry, Rust's `run_streaming_with_fallback` requests
the on-device id unless the envelope explicitly names a cloud `model`.
Flutter's `runStreamingWithFallback` uses `cloudModel` or its existing default,
`openai/gpt-4o-mini`.

`cloudGatewayUrl` is an optional override for the Xybrid cloud gateway base URL.
Customer builds accept HTTPS Xybrid gateway hosts with a `/v1` base path. Debug
builds also accept localhost, private IP, and link-local gateways so apps can
exercise fallback against the local platform stack. URLs with embedded
credentials, query strings, fragments, unsupported schemes, or missing `/v1`
are rejected before the cloud retry starts.

Routing feedback is recorded inside the core orchestrator using low-cardinality
resource buckets. The SDK keeps `correlation_id` as an opaque string for
cross-binding compatibility; telemetry may include flat `routing_source`,
`routing_reason`, `outcome_category`, `abort_reason`, `fallback_target`,
`fallback_reason`, and `fallback_outcome` fields. Live-mode runs additionally
carry the flat `frame_session_id` and `live_mode` fields (implemented, issue 14);
those inferences are rate-limited per `frame_session_id` (~1 wire row/sec) at the
telemetry dispatch funnel rather than emitted per frame, so a continuous live
stream stays low-cardinality.

### Implementation Status

| Type | Dart | Kotlin | Swift | C# |
|------|------|--------|-------|----|
| `ConversationContext` | ✅ | ✅ | ✅ | ✅ |
| `MessageRole` | ✅ | — | — | ✅ |
| `GenerationConfig` | ✅ | ✅ | ✅ | ✅ |
| `PixelFormat` | ✅ | 📋 | 📋 | 📋 |
| `ImagePlane` | ✅ | 📋 | 📋 | 📋 |
| `YuvColorInfo` | ✅ | 📋 | 📋 | 📋 |
| `RunOptions` | ✅ | planned | planned | planned |
| `RunOptions.frameSessionId` (sets live mode) | ✅ | ✅ | ✅ | ✅ |
| `AbortPolicy` | ✅ | planned | planned | planned |
| `AbortSignal` | ✅ | planned | planned | planned |
| `AbortSignal.userCancelled` (Dart surface via CancellationToken) | ✅ | 📋 | 📋 | 📋 |
| `CancellationToken` | ✅ | planned | planned | planned |
| `StreamToken` | ✅ | — | — | ✅ |

---

## 9. Configuration Types

### Dart

```dart
class TelemetryConfiguration {
  final String serverUrl;  // default: "https://api.xybrid.ai"

  factory TelemetryConfiguration.local({int port = 8000});
}

class XybridConfiguration {
  final String? registry;
  final String? apiKey;
  final int timeoutMs;       // default: 30000
  final int retryAttempts;   // default: 3

  factory XybridConfiguration.local(String registryPath);
  const XybridConfiguration.defaults();
}
```

### Kotlin

```kotlin
data class TelemetryConfiguration(
  val serverUrl: String = "https://api.xybrid.ai"
) {
  companion object {
    fun local(port: Int = 8000): TelemetryConfiguration
  }
}

data class XybridConfiguration(
  val registry: String? = null,
  val apiKey: String? = null,
  val timeoutMs: Int = 30000,
  val retryAttempts: Int = 3
) {
  companion object {
    fun local(registryPath: String): XybridConfiguration
    fun defaults(): XybridConfiguration
  }
}
```

### C# (Unity)

The Unity SDK ships a fluent telemetry builder (`Xybrid.TelemetryConfig`) plus three
static lifecycle methods on `Xybrid.XybridClient` (`InitializeTelemetry`, `FlushTelemetry`,
`ShutdownTelemetry`). Construct a config, hand it to `XybridClient.InitializeTelemetry`
(which consumes the native handle), call `FlushTelemetry()` whenever you want a
synchronous drain, and `ShutdownTelemetry()` once at app exit.

```csharp
public sealed class TelemetryConfig : IDisposable
{
    public TelemetryConfig(string apiKey); // binds to the SDK default ingest URL
    public string Endpoint { get; }        // currently resolved ingest endpoint
    public TelemetryConfig WithEndpoint(string endpoint); // self-hosted override
    public TelemetryConfig WithAppVersion(string appVersion);
    public TelemetryConfig WithDeviceLabel(string deviceLabel);
    public TelemetryConfig WithDeviceAttribute(string key, string value);
    public TelemetryConfig WithBatchSize(uint batchSize);
    public TelemetryConfig WithFlushInterval(TimeSpan interval);
    public bool IsDisposed { get; }
    public void Dispose();
}

public static class XybridClient
{
    public static void InitializeTelemetry(TelemetryConfig config);
    public static void FlushTelemetry();
    public static void ShutdownTelemetry();
}
```

**Usage example — default ingest endpoint:**

```csharp
// C# / Unity
XybridClient.Initialize();

var config = new TelemetryConfig(
        apiKey: Environment.GetEnvironmentVariable("XYBRID_TELEMETRY_API_KEY"))
    .WithAppVersion("1.4.2")
    .WithDeviceLabel(SystemInfo.deviceModel)
    .WithDeviceAttribute("build", "release")
    .WithBatchSize(64)
    .WithFlushInterval(TimeSpan.FromSeconds(30));

// config.Endpoint reports "https://ingest.xybrid.dev" until overridden
XybridClient.InitializeTelemetry(config); // consumes config; subsequent Dispose is a no-op

// ... run inferences ...

XybridClient.FlushTelemetry();   // call from OnApplicationPause(true) on mobile
XybridClient.ShutdownTelemetry(); // call from OnApplicationQuit
```

**Self-hosted endpoint:**

```csharp
var config = new TelemetryConfig(apiKey)
    .WithEndpoint("https://telemetry.internal.example.com")
    .WithAppVersion("1.4.2");
// config.Endpoint now reports the override.
XybridClient.InitializeTelemetry(config);
```

### Rust — `SdkConfig`

The Rust SDK ships a small `SdkConfig` struct that holds the folder set by
`init_sdk_cache_dir`. Its `binding` field, `with_binding()` and `binding()` are
deprecated: no API reads a config's binding, so it never reaches a request.
Register the identifier reported in the `X-Xybrid-Client` registry header
before the first registry call instead:

```rust
xybrid_sdk::init().binding("my-tool").run();
// or
xybrid_sdk::set_binding("my-tool");
```

The bindings `monitor` and `fixtures` are reserved for Xybrid's synthetic
checks and test-fixture downloads. `set_binding`, `set_fallback_binding`,
`init().binding()` and `RegistryClient::with_binding` ignore them and log a
warning, and `build_client_header` reports them as `rust`.

Every binding's identifier, and where each SDK registers it, is listed in
[`docs/telemetry/registry.md`](../telemetry/registry.md) with the full wire
format.

### Implementation Status

| Type | Dart | Kotlin | Swift | C# | Rust |
|------|------|--------|-------|----|------|
| `TelemetryConfiguration` | 🚧 | — | — | ✅ | — |
| `XybridConfiguration` | — | — | — | — | — |
| `SdkConfig` | — | — | — | — | ✅ |

| Method (C# `XybridClient` / `TelemetryConfig`) | Dart | Kotlin | Swift | C# |
|-----------------------------------------------|------|--------|-------|----|
| `TelemetryConfig(apiKey)` ctor | — | — | — | ✅ |
| `Endpoint` property | — | — | — | ✅ |
| `WithEndpoint()` | — | — | — | ✅ |
| `WithAppVersion()` | — | — | — | ✅ |
| `WithDeviceLabel()` | — | — | — | ✅ |
| `WithDeviceAttribute()` | — | — | — | ✅ |
| `WithBatchSize()` | — | — | — | ✅ |
| `WithFlushInterval()` | — | — | — | ✅ |
| `XybridClient.InitializeTelemetry()` | ✅ | — | — | ✅ |
| `XybridClient.FlushTelemetry()` | — | — | — | ✅ |
| `XybridClient.ShutdownTelemetry()` | — | — | — | ✅ |

| Method (Rust `SdkConfig`) | Rust |
|---------------------------|------|
| `with_binding(binding)` | Deprecated, no effect |
| `binding()` | Deprecated, no effect |

> **Note**: On Dart, prefer passing `apiKey` (and optional `ingestUrl`) to
> `Xybrid.init()` — that bundles telemetry startup into initialization.
> `Xybrid.initTelemetry(endpoint, apiKey)` (shipped in xybrid#97) is retained
> as a legacy entry point for callers that must start telemetry after `init()`;
> both routes share the same process-wide once-guard. Flush / shutdown / batch
> configuration are not yet exposed on Dart; events flush on the Rust exporter's
> default 5 s interval. The C# (Unity) SDK remains the reference implementation
> of the wider telemetry-config surface. Every binding registers its
> identifier at the entry points listed in
> [`docs/telemetry/registry.md`](../telemetry/registry.md).

---

## API Versioning

| Version | Status | Breaking Changes |
|---------|--------|------------------|
| 0.1.0   | Draft  | Initial API definition |

---

## Notes for Implementers

### Dart-specific

- Wrapper classes (`XybridModel`, `XybridEnvelope`, etc.) around FRB-generated FFI types
- `BigInt` for u64/usize values
- `Float32List` for embedding vectors
- Generated by `flutter_rust_bridge`

### Kotlin-specific

- Use `suspend` for async operations
- Use `sealed interface` for sum types (`Envelope`, `ModelSource`)
- Use `data class` for value types
- Use `companion object` for factory methods
- Use Kotlin naming conventions (camelCase, enum UPPER_CASE)
- `init()` takes Android `Context` parameter (platform requirement)

### Swift-specific

- Uses hand-written Swift facades over BoltFFI-generated types
- Uses `URL` for local bundle, directory, and GGUF file model sources
- Uses `async throws` for model loading; `loadSync()` is the explicit blocking form

### Unity/C#-specific

- Synchronous API (no async/await — runs on Unity main thread)
- Uses BoltFFI (`xybrid-bolt`)
- `IDisposable` pattern for resource management

### Cross-SDK Consistency

1. Same method names (adjusted for language conventions)
2. Same parameter order
3. Same default values
4. Same error semantics (Result vs Exception)
