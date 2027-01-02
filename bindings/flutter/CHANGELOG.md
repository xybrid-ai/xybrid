# Changelog

## Unreleased

* A missing ONNX Runtime no longer causes a panic on Android, Linux or Windows.
  Running an ONNX model returns an error that names the file, the reason and
  how to fix it.
* ONNX models now work in Linux and Windows apps without extra setup. The plugin
  bundles ONNX Runtime on x86-64, which adds 22 MB on Linux and 14 MB on
  Windows. Windows PCs also need the latest Microsoft Visual C++
  Redistributable. A mirror set with `XYBRID_PRECOMPILED_URL_PREFIX` must also
  serve the ONNX Runtime file from v0.26.0.

## 0.26.0

* **Android now requires Android 10 (API 29).** Set `minSdk = 29` or higher
  in your app's `android/app/build.gradle.kts`.
* The precompiled plugin includes Phonon and Kitten TTS 2 on Android arm64,
  iOS arm64 devices and simulators, macOS on Apple Silicon and Linux x86-64-v3.
  Load `phonon-31m-en` from the registry or supply a converted Kitten directory.
  The pub.dev package includes the engine's terms and notices in the app's
  license registry.
* On Linux and macOS desktop, `XybridModelLoader.fromHuggingFace` now finds
  GGUF models in subfolders, downloads every part of a split model and
  reports any missing parts.
* On the same two platforms, the loader skips separate DFlash and MTP draft
  files and rebuilds a cache containing the wrong or incomplete model.
  The precompiled Android, iOS and Windows libraries omit Hugging Face loading.

## 0.25.1

* Fixed in the native runtime: Qwen4 tool arguments that spell `<think>`,
  `</think>` or `<tool_call>` no longer cut the call short, and an answer that
  ends like the start of a custom stop sequence keeps its last letters.

## 0.25.0

* Updated the native llama.cpp runtime to v1.2.0.

## 0.24.0

* Added: custom native builds with `tts-zzz` can load Gradium's
  `phonon-13.3m-en`, `phonon-6.8m-en` and `phonon-4.5m-en-9voices` as
  converted GGUFs through `ZzzPhonon`. They are licensed CC BY-NC 4.0, for
  non-commercial use only. The 13.3M and 6.8M carry a `default` voice plus 37
  English catalog voices; the 4.5M has nine built-in voices and defaults to
  `tilly`. These builds now pin zzz engine `v0.1.0-rc.11` and also report the
  `zzz-phonon-small` registry backend. Standard precompiled Flutter binaries
  continue to omit this optional backend.

## 0.23.0

* Flutter builds download native libraries from the versioned Xybrid GitHub
  release. CargoKit verifies the signed manifest and each gzip asset on
  download and cache reuse. A stalled download (no response 90 seconds after
  the request, or no data for 60 seconds) is retried instead of hanging the
  build; a host that does not accept the connection within 30 seconds fails
  the download without retries. `XYBRID_PRECOMPILED_URL_PREFIX` points the
  downloads at a mirror with the same `v<version>/<asset>` layout and the
  original signed files.
* Added: `Xybrid.init(appLabel: '…')` names one of Xybrid's own apps in
  registry analytics (`app=<label>` in the `X-Xybrid-Client` header), so its
  traffic is reported apart from third-party adoption. Most apps never set
  it. Pass a string literal, never `String.fromEnvironment`; a label outside
  `[a-z][a-z0-9_-]{0,31}` is dropped with a warning, and the first label set
  in a process wins.
* Updated the native llama.cpp runtime to v1.1.1.
* Added: Inkling 2 chat models. Each part of a turn is its own message block:
  `text` holds the answer, `reasoningContent` the thinking blocks, and tool
  calls come only from Inkling's call blocks. The runtime above adds their
  `inkling2` architectures.
* Changed: Liquid d1 decisions answer every question of a request in one
  model evaluation, as llama.cpp's server does. Answers to requests with
  several questions differ from 0.22.0's and match `llama-server`'s;
  single-question answers are unchanged. The 4,096-token budget now covers
  all of a request's questions together, so a request whose questions each
  fit on their own can be refused.
* Fixed: `jsonSchemaToGbnf` grammars allow the bounded whitespace models
  write between tokens, so small models such as FunctionGemma 270M no longer
  fill values with junk. Properties keep the order the schema lists them in
  instead of being sorted alphabetically.
* Fixed: changing a model's `reasoning` metadata, or the new
  `reasoning_effort` (a level such as `"low"`, or a number), reloads its
  cached adapter. Prompts kept rendering with the first settings.

## 0.22.0

* Updated the native llama.cpp runtime to v1.0.0.
* Fixed Whisper prompt tokenization. The runtime trims the prompt and adds a
  leading space before tokenization. It treats blank prompts as absent.

## 0.21.0

* Added: `XybridModelLoader.fromModelFile(path)` loads a raw llama.cpp GGUF
  with no `model_metadata.json`. Creating the loader touches no disk; `load()`
  writes the generated metadata next to the file unless one is already there,
  with the context capped at 4,096 tokens, so the directory must be writable
  and support hard links (FAT32 and exFAT do not): copy assets and bundled
  files under `getApplicationSupportDirectory()` first.
  `loadWithProgress()` emits only `LoadComplete` or `LoadError`.
* Fixed: `runStreamingWithContext` ends a successful turn on one final token,
  as `runStreaming` and `runStreamingWithFallback` do. It used to emit the
  native terminal token and then a second final token (`token: ''`,
  `index: 0`) for the metrics. On a tool-call turn that second token reported
  `finishReason: 'stop'`, empty `toolCalls` and a `cumulativeText` containing
  the raw tool-call block, and a turn cut off by `maxTokens` ended on
  `'stop'` instead of `'length'`. The single final token keeps the terminal
  token's `index`, `cumulativeText`, `finishReason`, `toolCalls` and
  `rawText`, and carries `metrics` and `observation`. Code that expected two
  `isFinal` tokens per turn sees one. When a tool-call block is suppressed but
  does not parse, the stream no longer carries the raw output; `runWithContext`
  returns it in `XybridResult.text`.
* Changed: the iOS and macOS pods no longer link MetalPerformanceShaders.
  Nothing in the native library references it; a custom build with
  `candle-metal` must add the framework itself.

## 0.20.0

* Added: registry calls made under CI (`CI` set to anything but empty, `0` or
  `false`, or `XYBRID_CI=1`) end the `X-Xybrid-Client` header with `ci=1`, so
  registry analytics can leave test traffic out of real usage. `XYBRID_CI=0`
  keeps a CI run unlabelled, and `XYBRID_TELEMETRY_OPTOUT` still drops the
  header.
* Fixed: `runStreamingWithFallback` asks the Xybrid gateway for
  `openai/gpt-4o-mini` when `RunOptions.cloudModel` is unset. It sent
  `gpt-4o-mini`, which the managed gateway answers with 404
  `model_not_found`: it takes frontier models by their canonical OpenRouter id
  only. A `cloudModel` you set is sent unchanged, so use a canonical id there
  too (for example `anthropic/claude-haiku-4.5`).

## 0.19.0

* Fixed: pipeline stages with no explicit target or cloud provider now download
  and load their local model, including passthrough GGUFs. A model downloaded by
  `loadModels` is recognized as ready on later runs.
* Fixed: LFM3 with thinking disabled no longer repeats its answer or emits stray
  think tags when a system prompt, conversation history or tool continuation is
  present. Streamed text agrees with the final result.
* Changed: refreshed the native libraries and regenerated FRB binding comments
  for Rust 1.100.

## 0.18.0

* Liquid d1 decision models (`lfm3-d1/text/v1`). `XybridEnvelope.decisionRequest`
  and `XybridEnvelope.decisionRequestJson` build a request for a local d1 model
  from a state and 1 to 16 questions (`DecisionQuestion.choice`, `.yesNo`,
  `.score`), and `XybridResult.decisions` holds one typed answer per question
  with its probabilities. Pass structured state with `DecisionContent.jsonText`
  to keep key order and integers above 2^53. Decision models run on the device
  CPU through the existing `run`; streaming, conversation context, pipelines
  and cloud fallback refuse them. Not qualified on devices yet: see the README.
  Generated FRB glue updated for these types.
* Observation controls for loading and live ASR; decoder/session, pipeline and
  streamed-TTS references. Typed manual workflow/tool/inference/load handles
  support explicit completion, failure and cancellation.
* Caller-owned device IDs, ordered native redaction rules and explicit provider
  propagation origins. Generated FRB glue updated for these fields.
* Added explicit OpenTelemetry export configuration, exporter stats, bounded
  flush/shutdown, and feedback/evaluation APIs through `XybridObservability`.
  `RunOptions.observation` forwards W3C context, conversation IDs and trace
  suppression on batch and token-streaming runs. Results and stream completion
  tokens expose observation references; streamed tool calls remain single-use.
  Normal/fallback streams retain one successful terminal token and its native
  finish reason/index while attaching completion metrics and observation data.
* Changed: an API key alone configures authentication without enabling export.
  Pass `observability:` to `Xybrid.init` to opt in. Explicit legacy `ingestUrl`
  and `initTelemetry` configure OTLP traces (bare URLs gain `/v1/traces`) and
  replace previous configuration. Legacy receivers must accept OTLP. Native
  legacy calls preserve metadata-only export (no prompt/output content).
  Exporter state now reflects shutdown; invalid configurations can be corrected/retried.
  Invalid resource modes/intervals fail before export is enabled or replaced.
  Resource sampling remains independent of export. See README for migration.
* Breaking: `XybridStreamSession.flush()` returns an `FfiTranscriptionResult`
  instead of a `String`. Read `.text` for the transcript; the record also
  carries `durationMs`, `chunksProcessed` and the session's `observation`.
* Breaking: `FfiTtsStreamEvent.complete` carries an `FfiTtsStreamResult`
  (status, sample rate, channels, sample and chunk counts, `observation`).
  Code that constructs the event (mocks, fakes) must pass one. `runTtsStreaming`
  hands it to the new `onComplete` callback, and fails the stream with a
  `StateError` after the partial audio when the status is `limited`.
* Changed: an explicit `traceparent` that is not valid W3C now fails the call
  (`XybridException`, an error token, or a thrown error for sessions, loaders
  and manual handles) instead of being ignored.
* `XybridPipeline.run` accepts `observation:`; pipeline results now carry the
  workflow reference and each stage's reference in `metrics.stageLatenciesMs`.
* Fixed: unsubscribing a token stream (`runStreaming`,
  `runStreamingWithContext`, `runStreamingWithFallback`) that was started
  without a `CancellationToken` now halts generation at the next token and
  releases the model write lock, as the docs already said; the run used to
  continue to the end. Observability records the run as cancelled.
* Changed: a token callback that fails for any reason now ends its run as
  cancelled in observability, as a streaming pipeline already did; an untyped
  failure used to be recorded as an inference error. What the stream reports
  to its listener is unchanged.
* Changed: the default budget of captured content per run is 416 KiB when
  traces are sent as OTLP/protobuf (the default) and 208 KiB as OTLP/JSON,
  instead of 208 KiB for both.


## 0.17.0

* Breaking: the plugin declares the platform minimums its precompiled libraries
  are built for: iOS 16.0 (was 13.0), macOS 14.0 (was 10.15) and Android 9,
  API 28 (`minSdkVersion` was 21). An app that targets an older version now
  fails at build time, in `pod install` or the Android manifest merge, instead
  of when it loads the native library on an older device. Raise the app's
  minimums: `minSdk = 28` in `defaultConfig` of `android/app/build.gradle.kts`
  (Flutter's default, `flutter.minSdkVersion`, is lower);
  `platform :ios, '16.0'` in `ios/Podfile` and an iOS Deployment Target of 16.0
  for the Runner target; `platform :osx, '14.0'` in `macos/Podfile` and a macOS
  Deployment Target of 14.0. The libraries themselves are unchanged.
* Added: LFM3 1.7B text and LFM3-VL 2B vision support through the existing
  model APIs, including reasoning, tool calls and tool-result continuations.
  Vision metadata can cap image tokens, and Hugging Face loading of
  `LiquidAI/LFM3-VL-2B-GGUF` includes its projector with a 1,024-token image
  cap. LFM3-Audio and LFM3-Omni are not supported.
* Fixed: newly generated GGUF metadata caps the default context at 4,096
  tokens to avoid allocating the model's full native KV cache. Increase
  `execution_template.context_length` in the generated metadata for longer
  conversations; previously generated files retain their configured context.
* Fixed: llama.cpp results and streams preserve Unicode characters split
  across tokens and trailing text, emit text before an in-token stop sequence,
  report correct finish reasons, and deliver the terminal event even when
  reasoning filtering suppresses every text delta.
* Changed: precompiled libraries continue to use llama.cpp v0.8.0. Release
  checks reject stale precompiled libraries and verify Apple deployment floors.
  The new Rust decision data types and ONNX phoneme-timing metadata are not
  exposed in Dart.

## 0.16.0

* Changed: precompiled native libraries now use llama.cpp v0.8.0.
* Fixed: registry resolution sends runtime OS compatibility information and
  retains backend/OS refusal diagnostics, including with telemetry disabled.
* Fixed: Android builds support Gradle 9 / AGP 9 and copy `libc++_shared.so`
  from the host app's selected NDK. Apple build logs no longer dump the environment.
* Fixed: `load()` throws `XybridException` with the native diagnostic, and run
  failures retain their causes without duplicated inference prefixes. Cached
  speech models fail during load when the build lacks a usable zzz backend.
* Standard precompiled Flutter binaries continue to omit the optional speech
  backend; native iOS speech linkage remains unqualified.

## 0.15.0

* Changed: precompiled native libraries now use llama.cpp v0.7.0.

## 0.14.0

## 0.13.1

* Changed: custom `tts-zzz` builds now pin the Phonon + Kitten TTS 2-only
  engine profile from `v0.1.0-rc.8`. Standard precompiled Flutter binaries
  continue to omit this optional backend.

## 0.13.0

* Added: custom native builds with `tts-zzz` can load Gradium's public
  `phonon-31m-en` (Apache-2.0) as a converted GGUF through `ZzzPhonon`; it
  carries a `default` voice plus 37 English catalog voices. These builds now
  pin zzz engine `v0.1.0-rc.7` and report the `zzz-phonon-31m` registry
  backend. Standard precompiled Flutter binaries continue to omit this
  optional backend.

## 0.12.0

* Added: custom native builds with `tts-zzz` can load converted Phonon GGUF
  bundles through `ZzzPhonon` and receive audio through the existing run APIs.
  Omitted voices and temperature `0` select the GGUF bundle defaults. Standard
  precompiled Flutter binaries continue to omit this optional backend.
* Changed: text-embedding models retain their ONNX session between calls.
  Model metadata can enable tokenizer special tokens and `L2Normalize`,
  including for EmbeddingGemma 2 text embeddings. The Dart API is unchanged.
* Changed: choice-scoring models are available in Rust; language bindings
  reject these bundles at load with an unsupported-capability error.

## 0.11.0

* Changed: `XybridModelLoader.fromRegistrySpeculative` asks the registry
  before serving from the cloud, and speculates only for a chat model served
  as a direct GGUF download. Other models, including `.xyb` bundles such as
  `qwen3.5-0.8b`, download and load normally. An uncached speculative load now
  fails when the registry is unreachable. `willSpeculate` still reads only the
  local cache; `XybridModel.isCloudServing` reports the outcome.
* Changed: a run, pipeline run or stream whose output `XybridResult` has no
  field for fails with an `Unsupported model capability:` error, instead of
  returning `success: true` with text, audio and embedding all empty. No
  shipped model produces such an output, so existing results are unchanged.
* Fixed: `runStreaming` and `runStreamingWithFallback` ignored an error that
  arrived after the final token, so a run that failed once generation stopped
  looked like a successful stop. They now end the stream with the error token.
* Fixed: registry requests and telemetry say `flutter` on every platform.
  On iOS, macOS, Linux and Windows without an API key they said `rust`.
* Fixed: a llama.cpp run stopped on one of its first tokens, by a cancel,
  memory or thermal pressure, or cloud fallback, no longer fails with an
  unrelated native error. `runStreamingWithFallback` now reaches the cloud
  when it stops that early.

## 0.10.1

* Fixed: llama.cpp inference on the iOS Simulator uses the CPU to avoid
  invalid special-token output. Physical iOS devices continue to use Metal.

## 0.10.0

Stable release of the Dart changes in 0.10.0-rc1, including model-cache
management and byte-level download progress. See the rc1 entry below for the
full list.

* Fixed: a download that loses the network part-way (Wi-Fi to cellular, a
  lift, a tunnel) waits up to two minutes for it to return and resumes, instead
  of failing about seven seconds into the outage.

## 0.10.0-rc1

Model-cache management and download progress in bytes reach Dart, and large
models now download on slow connections.

* Added: complete model-cache management through `Xybrid`, including aggregate
  status, physical entries, preferred paths, ready-model IDs,
  per-model deletion, and full clearing. These new operations return Futures
  and run off the UI isolate. The existing `isModelCached` retains
  its ready-to-load meaning; `hasCachedModelData` also counts archives and
  shared downloads that still need extraction (xybrid-ai/xybrid#505)
* Added: `LoadProgress` now carries `downloadedBytes` and `totalBytes` alongside
  `progress`, so a UI can show megabytes, speed and time remaining instead of a
  bare percentage. `totalBytes` is null when the source publishes no size.
  Existing `case LoadProgress(:final progress)` call sites are unaffected.
* Fixed: the bar no longer resets for each file of a multi-file model (a vision
  model plus its projector), and no longer rewinds when a download retries.
  `progress` is now scaled against the summed size of every artifact.
* Fixed: progress events are throttled to roughly ten a second instead of one
  per 8 KiB chunk, which previously pushed ~130,000 events per GB across the
  FFI boundary.
* Fixed: large models download on slow connections. The whole transfer had a
  5-minute limit (a 229 MB model needed about 6 Mbit/s) and every retry started
  over; a silent connection is now dropped after 30 seconds and the retry
  resumes where it stopped.
* Fixed: a model whose registry entry publishes no size (such as
  `lfm2.5-350m`) stayed at 0% until it finished. `totalBytes` now comes from
  the server for single-file models, and a first `LoadProgress` at 0 bytes
  arrives as the download starts.
* Fixed: native logs (`dev.xybrid.sdk` on iOS, tag `xybrid` on Android) now
  start in `Xybrid.init` on every platform. iOS apps without an API key got
  none.
* Fixed: a Rust panic during a load or a streaming run now ends the stream
  with an error event instead of closing it silently.
* Added: `FfiDownloadState.cancelled`, for downloads stopped by the caller.

## 0.9.0

No Dart API changes. This release is about the first build: the precompiled
native library is smaller, downloaded compressed, cached per machine instead of
per app, and its download is finally visible in the build log. iOS builds no
longer fetch an ONNX Runtime copy they never link.

* Changed: the precompiled native libraries are built with fat LTO, so each one
  carries only the code reachable from the exported FFI functions — the iOS
  static library drops from 181 MB to 119 MB (xybrid-ai/xybrid#570)
* Changed: precompiled binaries are published and downloaded gzip-compressed,
  each with its own ed25519 signature, verified before decompressing and with a
  fallback to the uncompressed asset — the iOS download drops from 119 MB to
  34 MB (xybrid-ai/xybrid#573)
* Changed: verified downloads are cached in `~/.xybrid/cache/precompiled/`, so
  `flutter clean` and new projects reuse the native library instead of
  downloading it again; `XYBRID_PRECOMPILED_CACHE_DIR` relocates or disables the
  cache (xybrid-ai/xybrid#572)
* Changed: cargokit logs the native download at INFO — target, size, source URL,
  progress, and whether each target was downloaded or reused from cache.
  Previously silent for minutes, which read as a Rust compile
  (xybrid-ai/xybrid#571)
* Fixed: iOS builds from pub.dev no longer download an unused ~17 MB ONNX
  Runtime xcframework, and simulator builds no longer fail with "xz is required"
  on a Mac without Homebrew `xz` (xybrid-ai/xybrid#575)

## 0.8.0

No Dart API changes. Flutter desktop model loads can reuse compatible files
from the standard Hugging Face cache, and the macOS native runtime gains Core
ML execution support. Android native packaging also receives the release-wide
JNI fix, while Apple token streams preserve producer backpressure.

* Added: desktop Hugging Face loads reuse matching snapshots and
  content-addressed blobs before downloading duplicate model files
  (xybrid-ai/xybrid#536)
* Added: native Core ML model execution on macOS (xybrid-ai/xybrid#548)
* Fixed: Apple token streams preserve producer backpressure and clean up safely
  when consumption is cancelled (xybrid-ai/xybrid#549)
* Fixed: Android release artifacts carry the corrected callable JNI library;
  this does not change the Dart API (xybrid-ai/xybrid#555)

## 0.7.0

Streaming tool loops can now keep both live output and conversation history,
and apps can release idle model memory without throwing away model handles.

* Added: a terminal streaming token carries typed `toolCalls`,
  `finishReason: "tool_calls"`, and `rawText`, so callers dispatch a tool without
  parsing protocol text and retain the exact assistant turn needed for the
  continuation (xybrid-ai/xybrid#542)
* Added: `tool_results` continuations work through
  `runStreamingWithContext`, preserving history and token-by-token output on the
  second turn (xybrid-ai/xybrid#542)
* Added: `Xybrid.releaseMemory`, `Xybrid.setAutoRelease`, and
  `Xybrid.isAutoReleaseEnabled`. Explicit release skips busy models and an
  evicted model reloads itself on its next use; automatic release is off by
  default (xybrid-ai/xybrid#539)
* Fixed: a terminal tool call is delivered exactly once. The native terminal
  token and the completion event previously exposed the same call, which could
  make a straightforward `hasToolCalls` loop dispatch every tool twice
  (xybrid-ai/xybrid#542)
* Fixed: cloud fallback preserves `maxTokens`, `temperature`, `topP`, and exact
  `stopSequences` values instead of silently using gateway defaults or
  corrupting whitespace- and comma-bearing stops (xybrid-ai/xybrid#545)
* Changed: image-bearing tool continuations still fail closed, with an error
  that explains image embeddings cannot be reconstructed from replayed text
  (xybrid-ai/xybrid#542)

## 0.6.0

Structured output, reasoning text, and tool-capability reporting reach the Dart
surface, and the package finally ships a runnable example app.

* Added: `GenerationConfig.grammar` and `jsonSchemaToGbnf` — constrain
  generation to a JSON Schema, with the greedy and creative presets taking an
  optional grammar so the usual extraction shape is a single call. Both had
  reached the generated layer and stopped at the hand-written wrapper
  (xybrid-ai/xybrid#511)
* Added: `XybridResult.reasoningContent`, what a thinking model emits separately
  from its answer (xybrid-ai/xybrid#511)
* Added: `XybridModel.supportsToolCalling`, the bundle's tool-calling metadata
  flag as an advisory tri-state — `null` means the bundle says nothing
  (xybrid-ai/xybrid#515)
* Added: a runnable single-screen example app in `example/`, replacing the
  `example.md` snippet file. The snippets themselves remain in the package
  README (xybrid-ai/xybrid#525, xybrid-ai/xybrid#152)
* Fixed: `flutter build macos` failed with 1287 duplicate `ggml_*` symbols — one
  Rust staticlib carried two copies of ggml (xybrid-ai/xybrid#528)
* Changed: the Dart unit tests under `test/` run in CI for the first time, so
  wrapper-level regressions are caught before release (xybrid-ai/xybrid#511)

## 0.5.0

Live streaming speech recognition, now on the whisper.cpp backend, plus the
speculative-cloud surface.

* Added: live streaming ASR — `XybridStreamSession` with a rolling window over
  fed audio, partial and final transcript events, and a demo screen in the
  example app (xybrid-ai/xybrid#453)
* Added: `XybridStreamSession.fromModel(..., audioCtx:)`, an optional Whisper
  encoder-context override in mel frames. `null` keeps the model bundle's
  default (xybrid-ai/xybrid#481)
* Added: speculative cloud fallback and download visibility —
  `fromRegistrySpeculative`, `willSpeculate`, `isCloudServing`,
  `downloadStatus`, `downloadProgress` (a push `StreamSink` of load events),
  `setPlatformUrl`, and `setSpeculativeCloud`. Results carry
  `executionTarget`, so a device answer is distinguishable from a gateway one;
  a pipeline reports its final stage's target (xybrid-ai/xybrid#459)
* Changed: ASR runs on whisper.cpp rather than Candle — 3.6x faster to a first
  partial on a Pixel 8, and the first partial itself arrives ~3.5 s sooner
  thanks to warm-up windowing. **The registry id `whisper-tiny` no longer
  loads**; use `whisper-tiny-ggml` (xybrid-ai/xybrid#462, xybrid-ai/xybrid#465,
  xybrid-ai/xybrid#476, xybrid-ai/xybrid#458)
* Changed: transcripts no longer contain bracketed non-speech annotations such
  as `[BLANK_AUDIO]`, audio longer than 30 seconds no longer repeats text past
  its end, and unsupported `prompt` metadata now returns an input error instead
  of being ignored (xybrid-ai/xybrid#484)
* Fixed: building the example for Android from source failed in
  `xybrid-whisper-sys` with `'stdio.h' file not found`; bindgen now gets the
  NDK sysroot (xybrid-ai/xybrid#468)

## 0.4.1

No Dart API changes. Fixes to the iOS build and to diagnostics on both mobile
platforms.

* Fixed: iOS builds linked the device ONNX Runtime slice when targeting the simulator and failed with `building for 'iOS-simulator', but linking in object file built for 'iOS'`. The simulator slice is now preferred, falling back to a checksum-pinned fetch of the same artifact (xybrid-ai/xybrid#450)
* Fixed: telemetry export failures were discarded silently and the binding installed no native log sink, so nothing reached logcat or the unified log. Export errors now log with attempt count and cause, and `Xybrid.init` installs `android_logger` on Android and `oslog` on iOS (xybrid-ai/xybrid#448)
* Fixed: registry URL failover logged at `debug`, below the default mobile log level, so a failing registry looked like a silent hang. It now logs at `warn` (xybrid-ai/xybrid#449)

## 0.4.0

Stable release of the 0.4.0 line. No Flutter API changes since `0.4.0-rc1`.

* Changed: the precompiled Windows native is now an MSVC-ABI DLL plus import library produced by the Bazel release graph, includes the llama.cpp vision path, and is load-tested on Windows before release (xybrid-ai/xybrid#416, xybrid-ai/xybrid#418, xybrid-ai/xybrid#419, xybrid-ai/xybrid#420)

## 0.4.0-rc1

Release candidate for 0.4.0.

* Fixed: the package would not build for anyone with a Rust toolchain installed — it failed with `error inheriting 'edition' from workspace root manifest`. cargokit disables precompiled binaries whenever `rustup` is on `PATH`, and this package cannot be built from source, so it fell through to a build that could never succeed. The published package now always uses its precompiled binaries, and a source build that cannot succeed fails with an explanation instead of a cargo error. `use_precompiled_binaries` still overrides (xybrid-ai/xybrid#338)

## 0.4.0-alpha

Prerelease exercising the new release pipeline.

* Fixed: `libxybrid_flutter.so` not found when compiling from source on Linux (xybrid-ai/xybrid#340)
* Changed: the precompiled binaries (desktop + mobile) are now built by Bazel with hermetic toolchains — same download, naming, and signature; the Linux `.so` now loads on older-glibc distros than before (xybrid-ai/xybrid#369, xybrid-ai/xybrid#371)

## 0.3.0

* Fixed: model cache clearing now reports the number of cache roots actually removed (previously counted scanned `.xyb` entries, ~0 for the nested registry-bundle layout), so "clear cache" no longer reports success when nothing was cached; `extracted/`, `hf/`, and `hf-hub/` stay co-located under a relative cache root (xybrid-ai/xybrid#309)

## 0.2.2

Structured output on Flutter. Local llama generation can now be constrained to a
JSON Schema so small models emit guaranteed-valid JSON for on-device data
extraction: `FfiGenerationConfig` gains a `grammar` field, and a new
`jsonSchemaToGbnf` helper converts a JSON Schema to the GBNF grammar the backend
enforces (xybrid-ai/xybrid#310, xybrid-ai/xybrid#311).

## 0.2.1

Vision (VLM) now runs on every Flutter target. `0.2.0` shipped on-device
vision on Android and iOS; `0.2.1` brings the native VLM backend
(`llm-llamacpp-vision`, llama.cpp's mtmd) to the **desktop** targets too —
macOS, Linux, and Windows — so a Flutter desktop app can run a vision-language
model out of the box, matching mobile (xybrid-ai/xybrid#296).

* Fixed: GGUF models with custom or non-standard chat templates now load and run — when llama.cpp's built-in template matcher rejects the embedded template, it is rendered via a real Jinja engine (minijinja) instead of failing (xybrid-ai/xybrid#304)

## 0.2.0-rc1

Release candidate for `0.2.0`, published so consumers can validate the vision
binding against real integrations ahead of the stable tag. No functional
changes from `0.2.0` — see the `0.2.0` entry below for the full change set.

## 0.2.0-alpha

Prerelease of `0.2.0`, published to validate the release pipeline ahead of the
stable tag. No functional changes from `0.2.0` — see the `0.2.0` entry below
for the full change set.

## 0.2.0

The vision release. The binding gains on-device multimodal input and the
real-time camera vision primitives behind Studio's live loop.

* On-device vision (VLM): new `XybridEnvelope.image` (encoded PNG/JPEG/WebP), `XybridEnvelope.imageRaw` (raw camera/canvas pixel frames), and `XybridEnvelope.multiPart` (user-role message with image attachments) for running vision-language models from Dart (xybrid-ai/xybrid#245, #265)
* Reachable streaming cancellation: new `CancellationToken` whose `cancel()` drives a real runtime abort end-to-end — the generation halts at the next token and releases the model lock, instead of the old behavior where "stop" only unsubscribed while the runtime kept generating (xybrid-ai/xybrid#245)
* Live-loop run options on the model handle: `preempt` (latest-frame-wins — a new run preempts the in-flight one so a live loop no longer head-of-line-blocks behind a stale frame) and `frameSessionId` for tagging live inferences (xybrid-ai/xybrid#245)
* Raw-frame path avoids per-frame JPEG re-encoding: `imageRaw` packs RGB pixel buffers straight through to the multimodal runtime; the encoded `image` path remains the fallback (xybrid-ai/xybrid#245)
* Streaming TTS support on top of the new audio generation path (xybrid-ai/xybrid#245)
* Live-mode telemetry is rate-limited by a per-session sampler (≈1 row/sec/session), so live camera sessions no longer emit a telemetry row per frame (xybrid-ai/xybrid#245)
* `XybridModel.warmup` / `unload` are now exposed on the Flutter binding, completing the sync/async method symmetry (xybrid-ai/xybrid#293)
* Fixed: TTS text chunking is now UTF-8-safe — multi-byte codepoints are no longer split mid-character (xybrid-ai/xybrid#249)
* Fixed: `.npz` voice files are detected by magic header rather than file extension (xybrid-ai/xybrid#252)
* Fixed: `tokens_out` is now emitted on local LLM telemetry paths (xybrid-ai/xybrid#253)

## 0.1.2

* Audio inputs now detect MP3, OGG, and FLAC in addition to WAV, and mono audio is upmixed to stereo when a model expects two channels (xybrid-ai/xybrid#132, #141)
* Robustness: the underlying SDK/core no longer panics on poisoned locks, unchecked length headers, or non-contiguous ONNX output tensors — these are recovered or handled gracefully (xybrid-ai/xybrid#233, #234, #235, #231, #232, #237)
* The Xybrid API key is no longer placed in the process environment (xybrid-ai/xybrid#214)
* Registry requests now honor `Retry-After` on `429` responses (xybrid-ai/xybrid#134)

## 0.1.1

* New bundled `init()` entry point starts anonymous-by-default telemetry from an API key; the standalone `initTelemetry` is now legacy (xybrid-ai/xybrid#188, #195)
* `PlatformEvent` payloads now carry `sdk_version` and `binding`, so telemetry is attributable to the SDK build and the Flutter binding that emitted it (xybrid-ai/xybrid#183)
* Fixed: the SDK no longer leaks the leading bytes of its own API key into emitted telemetry (xybrid-ai/xybrid#209)
* Fixed: cache TTL handling is panic-safe — a backwards system clock no longer panics the cache layer (xybrid-ai/xybrid#203)
* Example app now reads `XYBRID_API_KEY` from the environment at init (xybrid-ai/xybrid#207)

## 0.1.0

Production release of the 0.1.0 line. No Flutter-binding code changes since rc4 — closes the rc series.

Cumulative since the last published-to-pub.dev release (rc3):

* `XybridResult` now exposes typed `InferenceMetrics` (CPU / memory / GPU / wall-clock per inference); the underlying telemetry is also surfaced in the bundled Flutter demos
* Streaming-LLM cloud fallback now routes off live device pressure signals (CPU / memory / thermal) instead of static thresholds
* `ModelWarmup` events emit from `XybridModel.warmup` and arrive in the binding's telemetry stream, so first-token latency is attributable to warmup vs. inference
* `streaming` is now a top-level field on `PlatformEvent` payloads instead of nested under metadata
* GGUF bundles without an explicit backend annotation now report `llamacpp` in telemetry instead of `unknown`
* New `Denormalize` postprocessing step in the SDK core (mirror of `Normalize`), useful for round-tripping model output back into input-space coordinates
* Fixed: `ModelComplete` events were dropped on streaming fast-path inference; now emitted on every code path
* Fixed: internal orchestrator pipeline-frame events no longer leak to the binding as opaque payloads

## 0.1.0-rc4

* `XybridResult` now exposes typed `InferenceMetrics` (CPU / memory / GPU / wall-clock per inference); the underlying telemetry is also surfaced in the bundled Flutter demos
* Streaming-LLM cloud fallback now routes off live device pressure signals (CPU / memory / thermal) instead of static thresholds
* `ModelWarmup` events emit from `XybridModel.warmup` and arrive in the binding's telemetry stream, so first-token latency is attributable to warmup vs. inference
* `streaming` is now a top-level field on `PlatformEvent` payloads instead of nested under metadata
* GGUF bundles without an explicit backend annotation now report `llamacpp` in telemetry instead of `unknown`
* New `Denormalize` postprocessing step in the SDK core (mirror of `Normalize`), useful for round-tripping model output back into input-space coordinates
* Fixed: `ModelComplete` events were dropped on streaming fast-path inference; now emitted on every code path
* Fixed: internal orchestrator pipeline-frame events no longer leak to the binding as opaque payloads

## 0.1.0-rc3

* Adaptive cloud fallback for streaming LLM: pipelines can now transparently fall back to a cloud runtime when on-device streaming generation stalls or errors mid-stream; configurable via new run options on the underlying SDK
* Streaming and chat-context LLM telemetry spans now include backend and quantization tags (previously dropped on these code paths)
* Hybrid LLM architectures (Mamba / SSM-style) now load and run cleanly through the bundled llama.cpp runtime

## 0.1.0-rc2

* Republishes 0.1.0-rc1 — the rc1 pub.dev publish was skipped due to an upstream compile failure in `xybrid-core` on `aarch64-linux-android` (fixed in xybrid-ai/xybrid#112). No API or behavior changes in the Flutter binding itself.

## 0.1.0-rc1

* Registry calls now send the `X-Xybrid-Client` telemetry header identifying the Flutter binding, SDK / core versions, platform, and enabled backends; respects the `XYBRID_TELEMETRY_OPTOUT` env var
* Per-inference resource telemetry: CPU / memory / GPU pressure metrics now flow into telemetry events from the underlying SDK
* Cloud LLM telemetry exposes provider-agnostic prompt-cache token counts (`cache_creation` / `cache_read`)

## 0.1.0-beta12

* LLM telemetry expansion: swim-lane spans, device profile metadata, and Pipeline::run hardening on top of beta11's streaming telemetry
* Fixed Windows precompile path mangling that was blocking native binaries from publishing to pub.dev

## 0.1.0-beta11

* Added LLM streaming telemetry: TTFT, decode/prefill TPS, and ITL now exposed via the SDK for both `llama_cpp` and `mistral` backends
* Added `Device` struct with a stable cross-platform device identifier
* Added NeuTTS codec TTS support
* Improved offline behavior: actionable errors and cached-models fallback when the registry is unreachable

## 0.1.0-beta10

* Version bump to track core release. No Flutter API changes.

## 0.1.0-beta9

* Added `fromDirectory()` for loading custom local models
* Added `fromHuggingFace()` for loading models directly from HuggingFace Hub
* Fixed cargokit version hash not triggering rebuilds across releases

## 0.1.0-beta8

* Fixed LLM model loading failing with "Unknown frame descriptor" on all platforms — passthrough GGUF models now load correctly (#16)

## 0.1.0-beta7

* Fixed `libc++_shared.so` missing from Android APK — replaced symlinks with NDK copy task
* Fixed Android 16KB page alignment for newer devices

## 0.1.0-beta6

* Version bump to track core release. No Flutter API changes.

## 0.1.0-beta5

* Qwen 3.5 model support via updated llama.cpp backend
* Automatic `<think>` tag stripping for reasoning models

## 0.1.0-beta4

* Version bump to track core release. No Flutter API changes.

## 0.1.0-beta3

* Version bump to track core release. No Flutter API changes.

## 0.1.0-beta2

* Version bump — core runtime fix (reverted ORT to `2.0.0-rc.11`). No Flutter API changes.

## 0.1.0-beta1

* Version bump to track core release. No Flutter API changes.

## 0.1.0-alpha8

* Version bump to track core release. No Flutter API changes.

## 0.1.0-alpha7

### Features

* **GenerationConfig**: Control LLM generation parameters (temperature, top_p, max_tokens, etc.) via optional `config` parameter on all `XybridModel` run and streaming methods
* **GenerationConfig presets**: `GenerationConfig.greedy()` and `GenerationConfig.creative()` named constructors for common configurations

## 0.1.0-alpha6

### Features

* Xybrid Studio video polish and UI improvements

## 0.1.0-alpha5

### Features

* **Registry model loading**: Load models directly from the xybrid registry with `Xybrid.model(modelId: '...')`
* **LLM chat streaming**: Real-time token-by-token streaming for LLM inference
* **Conversation context**: Multi-turn conversation memory with `ConversationContext`
* **Pipeline execution**: Run multi-stage ML pipelines from YAML definitions
* **5-platform support**: macOS, iOS, Android, Linux, Windows

### Improvements

* Remote model usage example added to Flutter example app
* Updated LLM demo screen in Flutter example app
* Kotlin SDK published to Maven Central (`ai.xybrid:xybrid-kotlin:0.1.0-alpha3`)

## 0.1.0-alpha4

### Features

* **TTS quality improvements**: Silence token handling, center-break chunking, voice mixing, CJK punctuation, inter-chunk crossfading, configurable speed
* **Composable model system**: Metadata-driven TTS input mapping, voice selection strategy
* **KittenTTS phonemizer fix**: Switched from CmuDict to MisakiDictionary for correct phoneme output

### Improvements

* Model naming convention standardized (e.g., `kitten-tts-nano-0.2`)
* TTS registry cleaned up with proper model versioning

## 0.1.0-alpha3

### Features

* **LLM hardening**: Thread-safe llama.cpp wrapper, multi-token EOG, min_p sampling
* **Windows support**: MSVC CRT mismatch resolved, Git Bash CFLAGS fix
* **Unity iOS build**: C FFI library building for iOS targets

### Improvements

* Release CI fixes across all platforms
* Test CI and release workflow updates
* Metadata generation tooling for automated model config

## 0.1.0-alpha2

### Features

* **Conversation memory**: `ConversationContext` with configurable FIFO pruning, `ChatTemplateFormatter` (ChatML, Llama 2)
* **Unified ORT iOS**: Shared `vendor/ort-ios/` xcframework across all build paths
* **xtask auto-detection**: Build commands automatically select platform features based on target triple

### Breaking Changes

* Feature flag cascade fix: `ort-download` + `ort-dynamic` now caught at compile time
* Platform presets renamed for clarity

## 0.1.0-alpha1

### Features

* **Platform SDK restructure**: UniFFI bindings (Swift/Kotlin), xybrid-ffi (C API)
* **Thin Flutter FFI**: ~150 LOC Dart bridge via flutter_rust_bridge
* **xtask build commands**: `cargo xtask build-ffi`, `build-uniffi`, `build-xcframework`, `build-android`, `build-flutter`
* **GitHub Actions CI**: Automated builds for all platforms

### Breaking Changes

* `xybrid_core::llm` module renamed to `xybrid_core::cloud`
* `PipelineLoader` renamed to `PipelineRef`
* `XybridPipeline` renamed to `Pipeline`
* Direct TTS API removed (use pipeline execution instead)

### Platform Support

| Platform | ONNX Runtime | Candle | LLM |
|----------|-------------|--------|-----|
| macOS | download-binaries | Metal | llama.cpp |
| iOS | vendor/ort-ios/ | Metal | llama.cpp |
| Android | load-dynamic | - | llama.cpp |
| Linux | download-binaries | CPU | llama.cpp |
| Windows | download-binaries | CPU | llama.cpp |
