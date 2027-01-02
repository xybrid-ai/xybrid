# Xybrid Flutter SDK

Run LLMs, ASR, and TTS natively in Flutter apps — private, offline, no cloud required.

[![pub package](https://img.shields.io/pub/v/xybrid_flutter.svg)](https://pub.dev/packages/xybrid_flutter)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

## Installation

```bash
flutter pub add xybrid_flutter
```

Or add to your `pubspec.yaml`:

```yaml
dependencies:
  xybrid_flutter: ^0.26.0
```

<details>
<summary>Alternative installation (git / local path)</summary>

**From git** (unreleased changes):

```yaml
dependencies:
  xybrid_flutter:
    git:
      url: https://github.com/xybrid-ai/xybrid.git
      ref: master
      path: bindings/flutter
```

</details>

## Quick Start

```dart
import 'package:xybrid_flutter/xybrid_flutter.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  // Runs locally with no key. Configure observability explicitly to export.
  await Xybrid.init();

  // Load a TTS model from the registry
  final model = await XybridModelLoader.fromRegistry('kokoro-82m').load();

  // Run text-to-speech
  final result = await model.run(XybridEnvelope.text('Hello from Xybrid!'));
  print('Audio: ${result.audioBytes?.length} bytes');
}
```

Inference runs locally without an account. `apiKey` configures cloud authentication;
export is off until you explicitly configure observability.
Key prefixes and scopes, what gets exported, and provisional workspaces:
[API keys](https://docs.xybrid.dev/en/docs/concepts/api-keys).

## Phonon and Kitten TTS 2

Choose a precompiled plugin that lists Phonon in its changelog.
It includes ZZZ on Android arm64, iOS
arm64 devices and simulators, Apple Silicon Macs and Linux x86-64-v3.
The Windows and other Android packages omit the engine.

The pub.dev package includes a generated `NOTICES` file that Flutter adds
to the app's license registry. It includes the license and third-party notices
for ONNX Runtime, which iOS, macOS, Linux and Windows apps contain.

**Git installs** lack this file even when CargoKit downloads a precompiled
library with ZZZ. Include the `NOTICES` from
the [matching pub.dev package](https://pub.dev/packages/xybrid_flutter/versions)
with your app. You can also find all fourteen engine notices, including the
runtime terms, under `assets/xybrid/zzz/` in `xybrid-android-v<version>.zip`
on the [same GitHub release](https://github.com/xybrid-ai/xybrid/releases).

```dart
final model = await Xybrid.model('phonon-31m-en').load();
try {
  final audio = await model.run(XybridEnvelope.text('Hello from Xybrid.'));
  final wav = audio.audioAsWav(sampleRate: 24000);
  print(wav?.length);
} finally {
  await model.unload();
}
```

For Kitten TTS 2, use `await XybridModelLoader.fromDirectory(kittenDir).load()`
with a [converted local bundle](https://github.com/xybrid-ai/xybrid/tree/master/bindings/unity/Samples~/KittenTts).
Both models also support `model.runTtsStreaming`. A local CargoKit source
build still needs a separately enabled engine.

## Observability

```dart
await Xybrid.init(
  apiKey: const String.fromEnvironment('XYBRID_API_KEY'), // optional cloud auth
  observability: ObservabilityConfig.xybrid(
    apiKey: const String.fromEnvironment('XYBRID_API_KEY'),
    metadataOnly: true,
  ),
);
// Or: ObservabilityConfig.otlp(endpoint: 'http://localhost:4318',
//   serviceName: 'my-app', metadataOnly: true)

final result = await model.run(
  XybridEnvelope.text('Hello'),
  options: const RunOptions(observation: ObservationOptions(
    conversationId: 'conversation-1',
    // Optional W3C traceparent/tracestate link this run to a caller's span.
  )),
);
final reference = result.observation; // null when untraced/suppressed
if (reference != null) {
  XybridObservability.recordFeedback(reference, score: 1.0);
}
await XybridObservability.flush(timeoutMs: 5000);
await XybridObservability.shutdown(timeoutMs: 5000);
```

Xybrid's preset exports traces only. A Collector receives traces, metrics, and
logs; feedback/evaluation returns `false` if logs are unavailable. Explicit export
configuration captures prompts, outputs, and tool payloads by default unless
`metadataOnly` is set or the native environment disables content. No observability
credentials are needed for offline inference. Export configuration is independent of cloud
authentication, and changing either does not change the other's key.
Legacy `ingestUrl` and `initTelemetry` calls preserve metadata-only export;
use explicit observability configuration to enable content capture.

The same `RunOptions.observation` works with `runWithContext`, `runStreaming`,
`runStreamingWithContext`, `runStreamingWithFallback`, and `runTtsStreaming`.
`suppressTrace: true` skips detailed spans while retaining aggregate metrics.
An invalid explicit `traceparent` is rejected before any work starts: `run`
and `XybridPipeline.run` throw `XybridException`, token streams end with an
error token, `runTtsStreaming` fails its stream with a `StateError`, and
`XybridStreamSession.fromModel`, `withObservation` and the manual `start*`
calls throw. Every token stream (`runStreaming`, `runStreamingWithContext`,
`runStreamingWithFallback`) merges `observation` and metrics into one terminal
token, preserving its native index and finish reason. Tool calls are delivered
once.

Every traced surface takes observation controls and returns a reference
(`null` when untraced or suppressed):

| Surface | Controls | Reference |
|---|---|---|
| `model.run(...)` and token streams | `RunOptions.observation` | `result.observation`; the terminal `StreamToken.observation` |
| Model load | `XybridModelLoader.withObservation(options)` | `model.loadObservationRef` |
| Pipeline | `pipeline.run(envelope, observation: options)` | `result.observation` (the workflow); `result.metrics.stageLatenciesMs[i].observation` (each stage's inference) |
| Live ASR | `XybridStreamSession.fromModel(model, observation: options)` | `(await session.flush()).observation` (the session); `partial.decoderObservation` (each decoder run) |
| Streamed TTS | `runTtsStreaming(..., options: RunOptions(observation: options))` | `onComplete: (result) => result.observation` |

```dart
final pipeline = XybridPipeline.fromYaml(yaml);
final run = await pipeline.run(
  XybridEnvelope.audio(bytes: audioBytes, sampleRate: 16000),
  observation: const ObservationOptions(conversationId: 'conversation-1'),
);
final workflow = run.observation;
final stages = run.metrics.stageLatenciesMs.map((stage) => stage.observation);
```

`XybridObservability.init(config)` replaces an exporter and propagates config
errors; corrected config can be retried. `shutdown` disables native exporter
state and is idempotent; a later `init` restarts export. Flush/shutdown run off
the UI isolate, have bounded timeouts, and surface native lifecycle errors. Counters
and state are available through `XybridObservability.stats`; after shutdown the
counters are the session's final ones (what the shutdown failed or dropped
included) until the next `init`.

Migration: `Xybrid.init(apiKey: ...)` now configures authentication only. Pass
`observability:` to enable export. The explicit legacy
`Xybrid.init(apiKey: ..., ingestUrl: ...)` and `Xybrid.initTelemetry` still start
a real OTLP trace exporter: bare URLs map to `/v1/traces`, full endpoint paths
are preserved. Existing custom receivers must accept OTLP instead of legacy
platform events. Legacy initialization now replaces prior config (the obsolete
process-wide once-guard is gone); `isTelemetryInitialized` reports actual native
state, including shutdown. Dedicated `initTelemetry` preserves the current cloud
key; combined `init(apiKey: ..., ingestUrl: ...)` configures both with the supplied
key. `resourceTelemetry` keeps configuring CPU/memory
sampling independently of export (`off`, `boundary`, `summary[:ms]`,
`debug_local[:ms]`). Invalid modes and malformed intervals now fail before
export is enabled or replaced.

Migration (breaking): `XybridStreamSession.flush()` returns an
`FfiTranscriptionResult` instead of a `String`. Read `.text` for the
transcript; `durationMs`, `chunksProcessed` and `observation` come with it.
`FfiTtsStreamEvent.complete` now carries an `FfiTtsStreamResult` (status,
sample rate, channels, sample and chunk counts, `observation`).
`runTtsStreaming` passes it to the new `onComplete` callback and, when the
status is `limited`, fails the stream with a `StateError` after the partial
audio. A `traceparent` that is not valid W3C now fails the call instead of
being ignored.

### Manual operations

Record work Xybrid does not run itself (a tool, another runtime's inference, a
model load) with a manual handle. `context()` returns the W3C context to pass
to children, `observationRef()` the reference for feedback. The first terminal
call (`complete`, `fail` or `cancel`) wins. Disposing an unfinished handle
cancels it without flushing.

```dart
final workflow = await XybridObservability.startWorkflow('answer-question',
    options: const ObservationOptions(conversationId: 'conversation-1'));
final parent = await workflow.context(); // null when untraced or suppressed
final child = parent == null
    ? null
    : ObservationOptions(
        traceparent: parent.traceparent, tracestate: parent.tracestate);

final tool = await XybridObservability.startTool(
  const ToolCallInfo(name: 'search', callId: 'call-1', argumentsJson: '{"q":"rivers"}'),
  options: child,
);
try {
  await tool.recordResult(resultJson: '{"hits":3}');
  await tool.complete();
} catch (error) {
  await tool.fail(errorType: 'tool_error', message: '$error');
}

final answer = await model.run(
  XybridEnvelope.text('Name three rivers.'),
  options: RunOptions(observation: child),
);
await workflow.complete();
tool.dispose();
workflow.dispose();
```

`XybridObservability.startInference(InferenceRequest(...))` records another
runtime's inference (`recordInputMessages`, `recordOutputMessages`,
`recordUsage`, `recordFirstToken`, `recordChunk`, `recordFinishReasons`), and
`startModelLoad(ModelLoadInfo(model: ...))` a load (`recordCacheHit`). Content
arguments are JSON strings; they go through the same capture mode, redaction
rules and size budgets as the SDK's own content.

## Features

### Model Loading

Load models from the Xybrid registry, a local bundle or a raw GGUF file:

```dart
// From registry (downloads + caches automatically)
final model = await XybridModelLoader.fromRegistry('kokoro-82m').load();

// From local bundle
final model = await XybridModelLoader.fromBundle('path/to/model.xyb').load();

// From a raw llama.cpp GGUF file (no model_metadata.json needed)
final model = await XybridModelLoader.fromModelFile('/abs/path/model.gguf').load();

// Check if already cached
if (Xybrid.isModelCached('kokoro-82m')) {
  print('Model ready, no download needed');
}
```

`fromModelFile` touches no disk until `load()`, which generates
`model_metadata.json` from the GGUF header and writes it next to the file
unless one is already there, with the context capped at 4,096 tokens (raise
its `context_length` for longer chats). So the directory must be writable:
assets are not files on disk and the iOS app bundle is read-only, so copy the
GGUF into a directory of its own under `getApplicationSupportDirectory()`
first. An existing `model_metadata.json` is used as is, so keep one GGUF per
directory. The generated metadata has no vision projector; load a vision GGUF
with an mmproj through `fromDirectory`. A missing file makes `load()` throw an
`XybridException` containing `GGUF file not found: <path>`, and
`loadWithProgress()` emits only `LoadComplete` or `LoadError`.

### Download Progress

Track model downloads with progress events:

```dart
final loader = XybridModelLoader.fromRegistry('kokoro-82m');

await for (final event in loader.loadWithProgress()) {
  switch (event) {
    case LoadProgress(:final progress, :final downloadedBytes, :final totalBytes):
      print('Downloading: ${(progress * 100).toInt()}% '
          '($downloadedBytes / ${totalBytes ?? '?'} bytes)');
    case LoadComplete():
      print('Model ready!');
    case LoadError(:final message):
      print('Error: $message');
  }
}
```

`progress` spans every file the model needs and never moves backwards.
`totalBytes` is `null` when the source publishes no size; `downloadedBytes` is
exact either way, so megabytes, speed and time remaining are all derivable.

### Input Envelopes

Type-safe inputs for different model types:

```dart
// Text (for TTS or LLM)
final textInput = XybridEnvelope.text('Hello world');

// Text with TTS voice selection
final ttsInput = XybridEnvelope.text('Hello', voiceId: 'af_heart', speed: 1.0);

// Audio (for ASR / speech-to-text)
final audioInput = XybridEnvelope.audio(
  bytes: wavBytes,
  sampleRate: 16000,
  channels: 1,
);

// Embedding vector
final embeddingInput = XybridEnvelope.embedding([0.1, 0.2, 0.3]);

// Vision-language prompt with an encoded image
final image = XybridEnvelope.image(bytes: pngBytes, format: 'png');
final visionInput = XybridEnvelope.userMessage(
  text: 'Describe this image.',
  images: [image],
);
```

### Inference Results

```dart
final result = await model.run(envelope);

if (result.success) {
  // Text output (ASR transcription or LLM response)
  print(result.text);

  // Audio output (TTS) — get as WAV for playback
  final wav = result.audioAsWav(sampleRate: 24000, channels: 1);

  // Embedding output
  print(result.embedding);

  // Inference timing
  print('Latency: ${result.latencyMs}ms');
}
```

### Reasoning (thinking models)

Reasoning models (metadata `reasoning: true`, e.g. `lfm2.5-1.2b-thinking`)
produce a chain-of-thought before their answer. Xybrid keeps it out of the
answer text and surfaces it on `reasoningContent` — `null` for non-thinking
models. Nothing to enable; just read it if you want it.

```dart
final result = await model.run(XybridEnvelope.text(
    'Is 97 a prime number? Reason, then answer.'));

if (result.text != null) print('Answer: ${result.text}');
if (result.reasoningContent != null) print('Reasoning: ${result.reasoningContent}');
```

### Structured Output (JSON Schema)

Constrain a local llama model so its output is always schema-valid — no
retry loop, no parse failures. `jsonSchemaToGbnf` turns a JSON Schema into the
GBNF grammar `GenerationConfig.grammar` expects:

```dart
final grammar = jsonSchemaToGbnf(
  schemaJson: '{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}',
);

final result = await model.run(
  XybridEnvelope.text('Extract the city: "I flew into Paris last night."'),
  config: GenerationConfig.greedy(grammar: grammar),
);
// result.text is guaranteed to parse against the schema
```

`GenerationConfig.greedy` is the usual pairing — deterministic decoding plus a
grammar is the standard extraction shape. Raw GBNF works too: pass it to
`grammar` directly.

### Tool Calling

One `run` is one model turn, so the loop lives in your code: run a request
carrying tools, execute the calls the model asks for, then run a continuation
envelope that feeds the outcomes back.

```dart
final tools = [
  ToolDefinition(
    name: 'get_weather',
    description: 'Current weather for a city',
    parametersJson: '{"type":"object","properties":{"city":{"type":"string"}}}',
  ),
];
final config = GenerationConfig.greedy(tools: tools);

const question = 'Weather in Paris?';
final first = await model.run(XybridEnvelope.text(question), config: config);

if (first.hasToolCalls) {
  final results = [
    for (final call in first.toolCalls)
      ToolResult(callId: call.id, name: call.name, contentJson: runTool(call)),
  ];

  final answer = await model.run(
    XybridEnvelope.toolResults(
      userText: question,
      priorAssistantText: first.text!,  // raw output, tool-call block included
      results: results,
    ),
    config: config,  // same tools as the first turn
  );
}
```

Two rules the loop depends on: run the continuation with the **same tools** as
the original turn so the executor rebuilds an identical chat prefix, and pass
`priorAssistantText` **verbatim** — tool-call block included.

Gate your tool UI on the bundle's advisory flag:

```dart
if (model.supportsToolCalling == true) showToolsToggle();
```

`null` means the bundle says nothing and never implies support. Tool calling is
llama.cpp-only; unsupported paths reject tool-bearing requests rather than
silently generating without them.

### LLM Streaming

Stream tokens in real-time as the LLM generates:

```dart
final model = await XybridModelLoader.fromRegistry('qwen-2.5-0.5b').load();

await for (final token in model.runStreaming(XybridEnvelope.text('What is ML?'))) {
  stdout.write(token.token);

  if (token.isFinal) {
    print('\n--- Done (${token.finishReason}) ---');
  }
}
```

### Conversation Memory

Multi-turn LLM conversations with automatic history management:

```dart
final model = await XybridModelLoader.fromRegistry('qwen-2.5-0.5b').load();
final context = ConversationContext();
context.setSystem('You are a helpful assistant.');

// Turn 1
context.pushText('What is Rust?', MessageRole.user);
final result = await model.runWithContext(
  XybridEnvelope.text('What is Rust?'),
  context,
);
context.pushText(result.text!, MessageRole.assistant);

// Turn 2 — the model remembers Turn 1
context.pushText('How does it compare to Go?', MessageRole.user);
final result2 = await model.runWithContext(
  XybridEnvelope.text('How does it compare to Go?'),
  context,
);
```

Streaming with context also supported:

```dart
await for (final token in model.runStreamingWithContext(envelope, context)) {
  stdout.write(token.token);
}
```

## Platform Support

Precompiled libraries ship for iOS (device and Simulator, arm64), macOS on
Apple Silicon (M1+), Android (arm64-v8a, x86_64), Linux (x86_64) and Windows
(x86_64). Where a model runs depends on its format:

| Model format | iOS device | iOS Simulator | macOS | Android, Linux, Windows |
|--------------|------------|---------------|-------|-------------------------|
| GGUF (llama.cpp: LLMs, vision-language models) | Metal GPU | CPU | Metal GPU | CPU |
| Whisper (whisper.cpp) | CPU; optional Core ML encoder | CPU; optional Core ML encoder | Metal GPU | CPU |
| ONNX (ONNX Runtime) | CPU | CPU | CPU | CPU |

On iOS, whisper.cpp runs the encoder on Core ML when a
`<model>-encoder.mlmodelc` (e.g. `ggml-base.en-encoder.mlmodelc`) sits beside
the model file. ONNX Runtime's Core ML execution provider is linked on iOS and
macOS, but the SDK does not select it yet, so ONNX models run on the CPU. The
precompiled libraries do not include Candle.

### Model Support

| Model | Type | All Platforms |
|-------|------|:---:|
| Kokoro 82M | TTS | ✅ |
| KittenTTS Nano | TTS | ✅ |
| Whisper Tiny (whisper.cpp) | ASR | ✅ |
| Wav2Vec2 (ONNX) | ASR | ✅ |
| SmolLM2 360M | LLM | ✅ |
| Qwen 2.5 0.5B | LLM | ✅ |
| Qwen 3.5 0.8B | LLM | ✅ |
| Qwen 3.5 2B | LLM | ✅ |
| Gemma 3 1B | LLM | ✅ |
| Llama 3.2 1B | LLM | ✅ |

### Platform Requirements

- **macOS**: 14.0+, Xcode 15+, Apple Silicon
- **iOS**: 16.0+, Xcode 15+
- **Android**: Android 10 (API 29)+, NDK r25+, 64-bit only (`arm64-v8a` and `x86_64`)
- **Linux/Windows**: x86_64

The precompiled libraries are built for these versions, and the plugin
declares them, so an app that targets an older one fails at build time:
`pod install` rejects the plugin, or the Android manifest merge fails. Raise
your app's minimums:

- **Android**: `minSdk = 29` in `defaultConfig` of
  `android/app/build.gradle.kts` (Flutter's default, `flutter.minSdkVersion`,
  is lower).
- **iOS**: `platform :ios, '16.0'` in `ios/Podfile`, and an iOS Deployment
  Target of 16.0 for the Runner target in Xcode.
- **macOS**: `platform :osx, '14.0'` in `macos/Podfile`, and a macOS
  Deployment Target of 14.0 for the Runner target in Xcode.

## Native Libraries

Native ML runtimes are resolved automatically at build time:

- **Android**: ONNX Runtime pulled from Maven Central (`com.microsoft.onnxruntime:onnxruntime-android`)
- **iOS**: ONNX Runtime is part of the precompiled library, so nothing extra is downloaded or installed. (Monorepo source builds fetch an ONNX Runtime xcframework from HuggingFace into `~/.xybrid/cache/ort-ios/`; simulator source builds also need `xz`.)
- **macOS**: ONNX Runtime is part of the precompiled library.
- **Linux/Windows**: The first x86-64 build downloads Microsoft's ONNX Runtime and bundles it with the app (22 MB on Linux, 14 MB on Windows). Windows PCs also need the latest [Visual C++ Redistributable (x64)](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

CargoKit downloads the Rust library from the GitHub release matching your
Flutter package version. It verifies the Ed25519 signature on the manifest
with the key pinned in the package, checks the package version and crate hash,
then verifies the compressed library's size and SHA-256 before unpacking it.
The published package uses these libraries even when Rust is installed.
Packages through 0.22.0 continue to use their own `precompiled_<hash>` releases.

The first build downloads roughly 10 MB per Android ABI and 30–50 MB for iOS
or macOS. The shared cache at `~/.xybrid/cache/precompiled/` stores the signed
manifest and gzip assets by crate hash. CargoKit verifies them on every reuse,
so a populated cache works offline after `flutter clean` or in another app.
Entries unused for 90 days are removed. Set `XYBRID_PRECOMPILED_CACHE_DIR` to
move the cache or set it to an empty value to disable it.
`XYBRID_PRECOMPILED_URL_PREFIX` can point to a mirror with the same
`v<version>/<asset>` layout and original signed files. For Linux and Windows
apps, the mirror also needs the ONNX Runtime file from release v0.26.0. These
builds keep it in the same cache and do not remove it.

Pass `-v` to Flutter, or open the native build log in Xcode or Android Studio,
to see download progress and the source of the library:

```
INFO: Downloading precompiled xybrid-flutter-v<version>-aarch64-apple-ios.a.gz (33.6 MB) from https://github.com/…
INFO: Using precompiled xybrid_flutter for aarch64-apple-ios (downloaded)
```

Later builds can show `(cached)` for an app cache hit or `(shared cache)` after
`flutter clean`. A line starting with `Building xybrid_flutter for` identifies
a source build inside the monorepo.

Building from source is for monorepo development, where the workspace root and
the `xybrid-*` crates are present. There it is the default whenever a Rust
toolchain is installed, because cargokit's crate hash only covers
`bindings/flutter/rust` — a precompiled binary would not pick up edits to
`xybrid-core`, `xybrid-sdk` or `xybrid-ffi-facade`.

Either default can be overridden with a `cargokit_options.yaml` next to your
app's `pubspec.yaml`:

```yaml
use_precompiled_binaries: false
```

## Example App

A full example app with 8 demo screens (TTS, ASR, LLM chat, pipelines, device info) is available:

```sh
https://github.com/xybrid-ai/xybrid/tree/master/examples/flutter
```

## API Reference

| Class | Purpose |
|-------|---------|
| `Xybrid` | SDK initialization, cache checking, factory methods |
| `XybridModelLoader` | Load models from the registry, Hugging Face, a local bundle or directory, or a GGUF file |
| `XybridModel` | Run inference (batch, streaming, with context) |
| `XybridEnvelope` | Type-safe inputs: audio, text, embedding |
| `XybridResult` | Inference output: text, audio, embedding, latency |
| `StreamToken` | Individual LLM token during streaming |
| `ConversationContext` | Multi-turn conversation history with FIFO pruning |
| `XybridPipeline` | Multi-stage pipeline execution from YAML |
| `MessageRole` | Enum: `system`, `user`, `assistant` |
| `LoadEvent` | Download progress events: `LoadProgress`, `LoadComplete`, `LoadError` |

Full API documentation: [pub.dev/documentation/xybrid_flutter](https://pub.dev/documentation/xybrid_flutter/latest/)

## Telemetry

The plugin reports `binding=flutter` in a small `X-Xybrid-Client` header attached to registry metadata calls. See [docs/telemetry/registry.md](../../docs/telemetry/registry.md) for the exact wire format and the opt-out switch (`XYBRID_TELEMETRY_OPTOUT=1`).

## Decision requests

Liquid d1 text/JSON models use the existing `run` method and return typed
decisions without generated text. Load a local directory containing the pinned
GGUF and its `model_metadata.json` with the `lfm3-d1/text/v1` decision template:

```dart
final model = await XybridModelLoader.fromDirectory('/models/d1-2b-q4km').load();
final request = DecisionRequest(
  state: DecisionContent.jsonText('{"ticket":"Charged twice","order":9007199254740993}'),
  questions: [
    DecisionQuestion.choice(
      id: 'route',
      instructions: DecisionContent.text('Which team should handle this?'),
      options: [
        DecisionOption('billing', description: DecisionContent.text('Payments and refunds')),
        const DecisionOption('technical'),
      ],
    ),
  ],
);
final cancel = CancellationToken();
final result = await model.run(
  XybridEnvelope.decisionRequest(request),
  cancellationToken: cancel,
);
final answer = result.decisions!.answers.single;
final selected = (answer.value as ChoiceDecision).key;
```

`XybridEnvelope.decisionRequestJson` also accepts bounded Liquid SystemOne JSON
directly. Keep structured content as JSON text to retain object order, signed
zero and integers above `2^53`; the native decoder validates it. Questions and
options retain caller order. Probabilities are full-precision protocol outputs,
not an application action or abstention policy. Decisions support 1–16 questions,
choice, yes/no and median ordinal scores, with 4,096 input tokens per question.
Inference is local-only: streaming, conversation context, generation settings,
cloud overrides and pipelines are refused. Cancellation applies before and
between passes and at native abort boundaries. Rust and Dart generated bridge
artifacts must be shipped together; FRB rejects a content-hash mismatch.

This source integration does not establish packaged-device or numerical
qualification; those remain release gates documented in the decision plan.

The real bridge smoke test accepts `XYBRID_FLUTTER_NATIVE_LIBRARY` (a matching
Flutter cdylib) and `XYBRID_DECISION_MODEL_DIR` (the pinned local model directory).
Run `XYBRID_REQUIRE_MODELS=1 flutter test test/decision_native_test.dart` with
both paths set to require execution; missing artifacts fail that invocation.
Ordinary package tests report this smoke test as skipped when artifacts are absent.


## License

Apache 2.0 — see [LICENSE](LICENSE)
