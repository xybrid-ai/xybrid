# @xybrid/react-native

On-device AI for React Native — LLMs, speech recognition, text-to-speech,
embeddings and vision — backed by the same Rust SDK as Xybrid's Swift, Kotlin,
Flutter and Unity bindings. Runs offline with no account; add an API key to
light up cloud fallback, and an observability config to export traces.

```ts
import { Envelope, ModelLoader } from '@xybrid/react-native';

const model = await ModelLoader.fromRegistry('qwen3.5-0.8b').load();
const result = await model.run(Envelope.text('Write a haiku about the sea.'));
console.log(result.text);
await model.release();
```

> **Status: preview.** The API mirrors the Swift and Kotlin SDKs and is
> covered by tests on every change, but it may still move before 1.0.

## Requirements

| | |
|---|---|
| React Native | 0.76 or newer, **New Architecture** (the default since 0.76; the only option since 0.82) |
| iOS | 16.0+. Simulator builds need an Apple Silicon Mac (there is no x86_64 simulator slice). Phonon / Kitten TTS 2 speech on devices and the arm64 simulator from 0.24.0 ([below](#phonon-and-kitten-tts-2)) |
| Android | API 29+ (Android 10; before 0.16.0: API 24+), `arm64-v8a`, `armeabi-v7a`, `x86_64`. Phonon / Kitten TTS 2 speech on `arm64-v8a` only ([below](#phonon-and-kitten-tts-2)) |
| Expo | SDK 52+ with a [development build](https://docs.expo.dev/develop/development-builds/introduction/) — not Expo Go |

## Install

```sh
npm install @xybrid/react-native
cd ios && pod install
```

- **iOS** — `pod install` downloads the Rust core (`XybridFFI.xcframework`)
  from this version's GitHub Release, checks it against the SHA-256 pinned in
  the package, and caches it in `~/.xybrid/cache/xcframework`. Behind a proxy or
  offline, point `XYBRID_NATIVES_BASE_URL` at a mirror, or
  `XYBRID_XCFRAMEWORK_PATH` at a local copy (directory or `.zip`). If your app
  targets iOS below 16.0, raise it in the Podfile (`platform :ios, '16.0'`).
- **Android** — Gradle pulls `ai.xybrid:xybrid-kotlin` (the Kotlin SDK with
  the native libraries) from Maven Central. The library declares no
  repositories of its own: React Native's Gradle plugin already adds Maven
  Central to every project. If your `settings.gradle` owns the repositories
  (`PREFER_SETTINGS`), keep `mavenCentral()` in it. The SDK requires Android 10:
  set `minSdkVersion = 29` (or higher) in the `ext` block of
  `android/build.gradle`. Below that, the build fails at the manifest merge.
- **Expo** — `npx expo install @xybrid/react-native`, add the opt-in plugin to
  `app.json`, then `npx expo prebuild` / `npx expo run:ios|android`. The plugin
  sets `android.minSdkVersion=29`, or leaves a higher value alone, and is
  idempotent across repeated prebuilds:

  ```json
  {
    "expo": {
      "plugins": [
        "@xybrid/react-native"
      ]
    }
  }
  ```

  Releases before 0.25.0 have no plugin. With one of those, install
  `expo-build-properties` and set its `android.minSdkVersion` to 29 instead.

### Kotlin SDK previews (maintainers)

Previews are not available yet: their repository,
`https://maven.xybrid.dev/previews`, is not live. The plugin's support for them
is described here for maintainers. Without the `preview` option, the plugin
adds no repository and does not read your Gradle scripts' repository setup.

Pass `["@xybrid/react-native", { "preview": "<exact-preview-version>" }]` to
test one exact preview from `https://maven.xybrid.dev/previews` (unsigned,
30-day lifetime) without changing the committed production dependency pin.
Removing the option again (or setting it to `null`) removes the
`xybridKotlinPreview` line the plugin wrote and its previews repository on
the next prebuild, so the app returns to the stable pin; a value you set in
`gradle.properties` yourself is left alone. The plugin follows the
repository mode of `settings.gradle`: with `dependencyResolutionManagement`
in `PREFER_SETTINGS` or `FAIL_ON_PROJECT_REPOS` mode it injects into
settings only; in `PREFER_PROJECT` mode (Gradle's default) into settings and
into `android/build.gradle`'s `allprojects` repositories, because React
Native's Gradle plugin gives every project repositories of its own, which
hide the settings ones; without `dependencyResolutionManagement` into
`allprojects` only. Removing the `preview` option also gives back a
`xybridKotlinPreview` value you had set before the plugin replaced it.
The plugin reads the mode from plain `repositoriesMode` assignments in
`settings.gradle` (or `settings.gradle.kts`), skipping comments and strings;
the last one that runs wins, as in Gradle. It follows straight-line code and
`if`/`else` branches only. When the mode is set any other way (in a closure,
loop, `when` or function, or through a getter, alias or variable), or a
branch or early return can leave a different mode, the plugin stops with an
error instead of guessing; pass `{ "repositoriesMode": "PREFER_SETTINGS" }`
(or the mode your build uses) to tell it. Pass it too when the mode is set
outside that file (an applied script or a settings plugin): the plugin
cannot see that mode and gives no error, so with no
`dependencyResolutionManagement` in `settings.gradle` it adds the repository
to the project only. Pass it as well when `settings.gradle` holds a Groovy slashy string
(`/…/`, `$/…/$`) or a `/` where one could start, whose reading can shift;
the plugin then adds a `dependencyResolutionManagement` block of its own at
the end of the file. Every edit sits between `// @xybrid/react-native
repositories` markers and is checked: if adding the repository would change
how Gradle reads the script (a closure parameter list the plugin cannot
read for certain, or a Groovy lambda or closure on the next line that would
join the added block, for example), or a `return` before the edit could skip it
(one above the `dependencyResolutionManagement` or `allprojects` block, or
above a block the plugin adds at the end of a script), the plugin stops; add
the filtered repository yourself and pass `{ "repositories": false }`, which
also makes the plugin remove the blocks it added. When a `return` inside that
block comes before its `repositories` block, the plugin puts a
`repositories` block of its own first in the block instead. React Native's own Gradle plugin adds
project repositories during configuration, so use
`PREFER_SETTINGS`: `FAIL_ON_PROJECT_REPOS` rejects those repositories and
needs the React Native Gradle plugin's settings mode or a host workaround. Preview versions are not
discoverable through shared metadata; use the coordinates printed by the
preview workflow run.

## Quick tour

### Configure (optional)

Local inference needs no setup. Call `initialize` first only when you have
options — an API key enables the platform features on top of the same local
runtime: cloud fallback and speculative cloud serving.

```ts
import { Xybrid } from '@xybrid/react-native';

await Xybrid.initialize({ apiKey: XYBRID_API_KEY });
```

Options apply once per app process; calling again with different options
rejects with `xybrid_config_error` (restart the app to change them).
Key prefixes and scopes, what gets exported, and provisional workspaces:
[API keys](https://docs.xybrid.dev/en/docs/concepts/api-keys).

### Observability (OpenTelemetry)

Export is off until you configure it; an API key alone does not enable it.
Build a config from a preset and call `init()`:

```ts
import { Observability, ObservabilityConfig } from '@xybrid/react-native';

// Traces to the Xybrid dashboard.
await ObservabilityConfig.xybrid(XYBRID_API_KEY).setService('my-app', '1.4.0').init();

// Or traces, metrics and logs to your own OpenTelemetry Collector.
await ObservabilityConfig.otlp('http://collector:4318')
  .setResourceAttribute('deployment.environment', 'staging')
  .setMetadataOnly(true) // prompts and outputs are captured unless you opt out
  .init();
```

Runs report where they were recorded, and accept a parent trace:

```ts
const result = await model.run(prompt, { traceparent, conversationId: chatId });
if (result.observation) {
  await Observability.recordFeedback(result.observation, { score: 1, comment: 'helpful' });
}
await Observability.flush(2000); // e.g. when the app backgrounds
```

`suppressTrace: true` skips a run's detailed trace (metrics are still
recorded). For a camera or microphone loop, pass the same `frameSessionId` on
every run of the loop: each frame is counted in metrics, and detailed traces
are kept for roughly one frame per `liveTraceIntervalMs` per session, instead
of one trace per frame. Feedback and evaluations (`Observability.recordEvaluation`) need a
logs signal, so they resolve `false` with the Xybrid preset, which exports
traces only. `Observability.stats()` reports accepted, exported, dropped,
failed and pending counts per signal (`traces`, `logs`, `metrics`);
`Observability.shutdown(timeoutMs)` flushes and stops export, after which
`stats()` keeps the session's final counters (what the shutdown failed or
dropped included) until the next `init()`. A flush or
shutdown that cannot deliver everything rejects with
`xybrid_telemetry_delivery`; the inference already succeeded, so do not rerun it.

References (`result.observation`, pipeline and stage `observation`, a session's
`flush()` result, `info().loadObservationRef`) use the portable
`{ trace_id, span_id }` shape, so they can be passed to `@xybrid/observability`
or your server unchanged. Pipelines, `ModelLoader.withObservation(...)`,
`model.stream({ observation })` and `runTtsStreaming` take the same trace
fields as `run`.

Record work Xybrid does not run itself (a tool, another runtime's inference)
with a manual operation, and pass its `context()` as a child's options. The
first terminal call wins. Call `dispose()` when done: releasing an unfinished
operation cancels it without flushing, and so does module teardown.

```ts
import { ToolObservation, WorkflowObservation } from '@xybrid/react-native';

const workflow = await WorkflowObservation.start('answer-question');
try {
  const tool = await ToolObservation.start(
    { name: 'search', argumentsJson: '{"q":"otel"}' },
    await workflow.context(),
  );
  await tool.recordResult('{"hits":3}');
  await tool.complete();
  await tool.dispose();
  await workflow.complete();
} catch (error) {
  await workflow.fail('application_error');
  throw error;
} finally {
  await workflow.dispose();
}
```

### Load and run

```ts
import { Envelope, GenerationConfigs, ModelLoader } from '@xybrid/react-native';

const model = await ModelLoader.fromRegistry('qwen3.5-0.8b').load();
await model.warmup(); // optional: pay cold start now, not on the first run

const result = await model.run(Envelope.text('Summarise: …'), {
  generationConfig: GenerationConfigs.greedy({ maxTokens: 128 }),
});
result.text;              // the answer
result.reasoningContent;  // <think> text, if the model emitted any
result.metrics;           // totalMs, ttftMs, tokensPerSecond, …
result.executionTarget;   // 'local' or 'cloud'
```

Other sources: `ModelLoader.fromBundle(path)`, `fromDirectory(path)`,
`fromHuggingFace('org/repo', { revision })`, `fromModelFile('model.gguf')`
(`file://` URLs work too). `model.info()` returns the model id, output type
and capabilities; `model.unload()` frees the weights but keeps the handle;
`model.release()` frees everything.

### Stream tokens, with a stop button

```ts
const controller = new AbortController();

for await (const token of model.runStreaming(Envelope.text('Tell me a story'), {
  signal: controller.signal,
})) {
  setText((previous) => previous + token.token);
}
// Elsewhere (a Stop button, unmount): controller.abort();
```

Generation stops natively when the loop ends — completion, `break`, an
error, or `abort()`. An aborted run rejects with `xybrid_cancelled`. A loop that
is simply abandoned is never cleaned up (JavaScript runs no `finally` on
garbage collection), so abort on unmount. The final `InferenceResult` is the
generator's return value.

### Conversations

```ts
import { ConversationContext, Envelope } from '@xybrid/react-native';

const chat = await ConversationContext.create();
await chat.setSystem('You are concise.');

const question = Envelope.user('What is the capital of France?');
const reply = await model.run(question, { context: chat });
await chat.push(question);       // the run never changes the context:
await chat.push(reply.envelope); // push both turns yourself, after the run
```

### Structured output

```ts
import { jsonSchemaToGbnf } from '@xybrid/react-native';

const grammar = await jsonSchemaToGbnf({
  type: 'object',
  properties: { name: { type: 'string' }, total: { type: 'number' } },
  required: ['name', 'total'],
});
const result = await model.run(Envelope.text('Extract: 2x espresso, 8.40 EUR'), {
  generationConfig: { grammar, maxTokens: 128 },
});
JSON.parse(result.text!);
```

### Tool calling

One `run` is one model turn; the loop is yours.

```ts
const tools = [{ name: 'weather', description: 'Current weather', parameters: { type: 'object', properties: { city: { type: 'string' } } } }];
const prompt = 'Weather in Paris?';

const first = await model.run(Envelope.text(prompt), { generationConfig: { tools } });
if (first.toolCalls.length > 0) {
  const results = await Promise.all(first.toolCalls.map(async (call) => ({
    callId: call.id,
    name: call.name,
    content: await runTool(call.name, JSON.parse(call.argumentsJson)),
  })));
  const next = await Envelope.toolResults(prompt, first.text ?? '', results);
  const answer = await model.run(next, { generationConfig: { tools } });
}
```

When streaming, the terminal token carries `toolCalls` and `rawText` (use
`rawText` as `priorAssistantText`).

### Vision

```ts
const message = Envelope.userMessage('What is in this photo?', [
  Envelope.image(photoBase64, 'jpeg'),
]);
const result = await visionModel.run(message);
```

### Text-to-speech

```ts
const tts = await ModelLoader.fromRegistry('kokoro-82m').load();
const voices = await tts.voices();
const speech = await tts.run(Envelope.text('Hello!', { voiceId: voices[0].id, speed: 1.1 }));
speech.audioBytesBase64; // WAV/PCM, base64
```

#### Phonon and Kitten TTS 2

Check the installed version with
`node -p "require('@xybrid/react-native/package.json').version"`.
The npm release can lag the native SDKs. Version 0.20.0 predates iOS
speech. Use a package at 0.24.0 or later for both platforms. While npm
approval is pending, install the matching `xybrid-react-native-<version>.tgz`
from [the release assets](https://github.com/xybrid-ai/xybrid/releases)
when available. See the [installed-package and iPhone checks](consumer-smoke/README.md).

The zzz speech engine is linked into the Kotlin SDK's arm64-v8a library on
Android and, from 0.24.0, into both slices of the XCFramework that
`pod install` downloads on iOS. So Android arm64-v8a devices, iOS devices and
the arm64 iOS Simulator also run Phonon (`phonon-31m-en` from the registry) and
Kitten TTS 2 (a local bundle through `ModelLoader.fromDirectory`).
The armeabi-v7a and x86_64 libraries, the iOS XCFramework of 0.23.0 and
earlier, and a local `//bindings/apple:XybridFFI` build do not include the
engine: there the registry does not serve `phonon-31m-en` and loading a Kitten
bundle rejects with `xybrid_unsupported_backend_capability`.

```ts
const phonon = await ModelLoader.fromRegistry('phonon-31m-en').load();
const hello = await phonon.run(Envelope.text('Hello from Phonon.', { voiceId: 'easton' }));
hello.audioBytesBase64; // raw PCM16 little-endian, 24 kHz mono, base64

const kitten = await ModelLoader.fromDirectory(kittenBundleDir).load();
```

The engine's runtime terms and upstream licenses (fourteen files) ship with
the native libraries:

- **Android**: in the AAR under `assets/xybrid/zzz/`. Android merges them into
  every APK that includes the package; do not exclude them.
- **iOS** includes the speech notices under `XybridFFI.xcframework/Notices/zzz/`.
  The pod copies the full `Notices/` tree into `XybridNotices.bundle/Notices/`,
  including `llama/NOTICE` and `onnxruntime/`.
  Published XCFrameworks through v0.26.0 lack the ONNX Runtime texts.
  For those versions,
  [add the notices separately](../apple/README.md#third-party-notices).
  Keep this bundle in your app. It sits at the app's root or inside
  `react_native_xybrid.framework` when the Podfile uses dynamic
  `use_frameworks!`. Releases before 0.24.0 do not add it.

Voices and options are in [Phonon speech](../../docs/sdk/PHONON.md). The
Kitten bundle's files, checksums and `model_metadata.json` are in the
[Unity Kitten sample](../unity/Samples~/KittenTts/README.md); keep
`accelerate` false on Android and iOS (use `true` only on macOS).

### Speech recognition

Batch — transcribe a recording:

```ts
const asr = await ModelLoader.fromRegistry('whisper-tiny-ggml').load();
const { text } = await asr.run(Envelope.audio(wavBase64)); // 16 kHz mono by default
```

Live — feed microphone audio as it arrives (Float32, mono, 16 kHz):

```ts
const session = await asr.stream({ language: 'en' });
(async () => {
  for await (const partial of session.partials()) setCaption(partial.text);
})();
await session.feed(float32Samples);       // from your audio callback
const { text } = await session.flush();  // when the user stops talking
await session.release();
```

### Pipelines

```ts
import { Pipeline } from '@xybrid/react-native';

const pipeline = await Pipeline.fromFile(`${documentDirectory}voice-assistant.yaml`);
const result = await pipeline.run(Envelope.audio(recordingBase64));
const heard = result.stages.find((stage) => stage.stageId === 'asr')?.text;
play(result.audioBytesBase64);
```

### Downloads, speculative cloud, cache and memory

```ts
// Download with a progress bar, then load instantly from cache.
const loader = ModelLoader.fromRegistry('qwen3.5-0.8b');
const download = await loader.download();
for await (const status of download!.progress()) setProgress(status.progress);
const model = await loader.load();

// With an API key, a direct GGUF or vision-language chat variant tries its
// registry id at the gateway while it downloads.
const fast = await ModelLoader.fromRegistrySpeculative('lfm2.5-350m').load();
await fast.isCloudServing(); // predicts an attempt, not gateway availability
const answer = await fast.run(Envelope.text('Hello'));
const cloudError = answer.envelope.metadata?.speculative_cloud_error;
// Present if the cloud attempt failed before output and this run succeeded locally.

await Xybrid.modelCacheStatus();       // bytes and models on disk
await Xybrid.removeCachedModel('qwen3.5-0.8b');
Xybrid.releaseMemoryOnWarning();       // free idle models on OS memory warnings
```

### Errors

Every rejection has a stable `code` (`XybridErrorCodes` lists them):

```ts
import { isRetryable, isXybridError } from '@xybrid/react-native';

try {
  await model.run(envelope);
} catch (error) {
  if (isXybridError(error) && error.code === 'xybrid_model_not_found') { /* … */ }
  if (isRetryable(error)) { /* network, rate limit, timeout, offline */ }
}
```

`xybrid_handle` means the object was released; `xybrid_invalid_argument`
means a malformed argument (bad envelope, options, base64).

## How it works

```
JS / TS (src/) ── TurboModule (src/NativeXybrid.ts, Codegen)
  ├── iOS      ios/XybridModule.mm → XybridModuleImpl.swift → Swift SDK (Xybrid.swift) ─┐
  └── Android  XybridModule.kt → Kotlin SDK (ai.xybrid:xybrid-kotlin)                 ─┤
                                                                   xybrid-bolt (BoltFFI)
                                                                   → xybrid-ffi-facade → xybrid-sdk → xybrid-core
```

- Native objects (models, contexts, streams, sessions…) are opaque handles in
  one registry per platform; `release()` frees them, and a model's release
  also stops the streams started from it.
- Envelopes cross as a payload plus string metadata, exactly like the Rust
  type; convenience fields (`voiceId`, `sampleRate`, `role`…) are folded in on
  the JS side (`src/wire.ts`), so both native shims stay generic.
- Binary payloads (audio, images) cross as base64 strings: TurboModules have no
  zero-copy buffer type. Fine for prompts, clips and TTS output; a JSI buffer
  path is on the roadmap for high-rate audio.

## Developing in this repo

```sh
npm install && npm test          # types, unit tests, spec conformance, SDK parity
npm run test:ios                 # Swift type-check + codec tests (macOS, Xcode)
npm run test:android             # Kotlin codec tests on the JVM (kotlinc + java)
```

Run the example app (`example/`) against the working tree:

```sh
# iOS: build the Rust core; `pod install` picks up bazel-bin automatically.
bazel build --config=ios //bindings/apple:XybridFFI
cd example && npm install && npx expo run:ios

# Android: build the AAR, publish the Kotlin SDK to mavenLocal (the example
# prefers mavenLocal), then run.
bazel build -c opt --config=remote //bindings/kotlin:xybrid_kotlin_aar
#   stage its jni/* into bindings/kotlin/libs/ — see bindings/kotlin/README.md
(cd ../kotlin && ./gradlew publishToMavenLocal)
cd example && npm install && npx expo run:android
```

The example runs a smoke test on launch and logs each step with a
`[xybrid-smoke]` prefix.

**Adding SDK surface.** `tests/parity.test.mjs` reads every export of
`crates/xybrid-bolt/src/lib.rs` and fails until each new function, method,
field, enum variant or error variant is mapped in `parity.json` (or excluded
with a reason). To map one: add the method to `src/NativeXybrid.ts`, implement
it in `ios/XybridModuleImpl.swift` (+ its forwarder in `ios/XybridModule.mm`)
and `android/.../XybridModule.kt`, expose it in `src/`, and record it in
`parity.json`. `tests/spec-conformance.test.mjs` checks the iOS selectors and
Kotlin overrides against the spec.
