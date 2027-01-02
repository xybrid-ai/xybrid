# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **TinyASR speech recognition in Rust.** Enable `asr-tinyasr` to transcribe
  recordings with Telegram's compact models through the `TinyAsr` template. A
  29 to 38 MiB language pack returns punctuated text with segment and word
  timestamps, on the CPU and without llama.cpp. Each request runs in one
  language, set by the bundle or the request.

### Fixed

- **A missing ONNX Runtime no longer crashes the process.** On Linux, Windows
  and Android, running an ONNX model without a usable ONNX Runtime now returns
  an error that names the file, the reason and how to fix it. Xybrid also finds
  the library beside a plugin that contains it, not only beside the executable.
  The Rust crate still does not include ONNX Runtime on Linux and Windows. See
  [Installation](docs/INSTALLATION.md#onnx-runtime-on-linux-and-windows).
- **ONNX models work with the installed CLI on Linux and Windows.** Releases now
  carry ONNX Runtime 1.23.2 for both, and the install scripts put it beside
  `xybrid`. On Windows they also need the latest Microsoft Visual C++
  Redistributable.
- **Flutter apps on Linux and Windows run ONNX models without extra setup.** The
  plugin bundles ONNX Runtime on x86-64, which adds 22 MB on Linux and 14 MB on
  Windows. Windows PCs also need the latest Microsoft Visual C++
  Redistributable.
- `xybrid --version` prints the version.

## [0.26.0] - 2026-12-31

### Changed

- **Flutter and Unity now require Android 10 (API 29).** Set Flutter's `minSdk`
  and Unity's **Minimum API Level** to 29 or higher. The arm64-v8a speech
  engine needs native thread-local storage. Other Android ABIs omit ZZZ.
- Custom `tts-zzz` builds now pin engine `v0.1.0-rc.12`. Stage the
  [slice for your target](crates/zzz-sys/README.md) again before rebuilding.

### Added

- **Phonon and Kitten TTS 2 in native releases.** Flutter and Unity get the
  engine on Android arm64, iOS arm64, Apple Silicon Macs and Linux x86-64-v3.
  Flutter also supports the arm64 iOS simulator. Unity adds Windows 10+
  on x86-64-v3 CPUs. Before creating a draft, release preparation runs
  Phonon through Unity C# against the Windows and Linux resolver bundles.
- **First prebuilt Python wheels.** Download the matching CPython 3.10–3.14
  wheel from the [GitHub release](https://github.com/xybrid-ai/xybrid/releases).
  These wheels are unavailable on PyPI. They require macOS 14+ on Apple
  Silicon or Linux x86_64 with glibc 2.28+.
- The CLI and Python wheels include Phonon and Kitten TTS 2 on Apple Silicon
  and Linux x86_64. The SDK offers no ZZZ speech on x86 CPUs below x86-64-v3.
  Windows CLI and Flutter omit ZZZ. Kitten TTS 2 synthesis remains
  unverified in the Flutter, Unity, CLI and Python packages. See the
  [speech guide](docs/sdk/PHONON.md) for notices and the separate model bundle.
- Release preparation checks the Swift package and installed React Native
  tarball on the iOS simulator and preserves that tarball for npm staging.

### Fixed

- **Split GGUF models load straight from Hugging Face.** The SDK downloaded only
  the first part of a model published in several files, such as
  `ggml-org/Qwen4-35B-A3B-GGUF`. It now downloads every part, and names the
  missing ones when a repository is incomplete. Models kept in a subfolder, such
  as `unsloth/Qwen4-35B-A3B-GGUF`, are found too.
- **Draft files are no longer mistaken for the model.** Loading from Hugging
  Face skips separate DFlash and MTP files. A copy cached with the wrong or an
  incomplete model is rebuilt on the next load.
- **React Native reports why a stream failed.** When a stream was refused or
  failed, for example for a language the model does not speak, the app got
  `xybrid_cancelled` with "The run was cancelled". It now gets the real error
  code and message, and `xybrid_cancelled` only when the app cancelled.
- **A finished speech stream no longer cancels the token it was given.** Kotlin,
  Swift, Unity and Python apps that pull a speech stream themselves found their
  cancellation token cancelled once the stream had completed or failed, so the
  next run with that token stopped at once. Closing a stream that is still
  speaking still cancels it.

## [0.25.1] - 2026-12-28

### Changed

- **The Kotlin SDK is published on Maven Central again.** The Xybrid Maven
  repository that 0.25.0 announced (`https://maven.xybrid.dev/releases`) never
  went live. Android and React Native apps need only `mavenCentral()`; if you
  added that repository, remove it. The Expo config plugin no longer adds it
  either: by default it only raises `android.minSdkVersion` to 29.

### Fixed

- **Qwen4 tool arguments keep reasoning and call markers as text.** An argument that
  spells `<think>`, `</think>` or `<tool_call>` no longer ends the model's
  reasoning early, cuts the call short or breaks the turn that sends the tool's
  result back. The same spellings in a user message reach the model as text.
  Two limits remain: `</tool_call>` inside an argument still ends the call, and
  prompts with images still read these spellings as control tokens.
- **An answer that ends like a custom stop sequence keeps its last letters.** On
  llama.cpp, with the stop `User:`, an answer the model ended itself came back,
  and streamed, as `It needs a GP` instead of `It needs a GPU`. Now only a
  complete stop cuts it. The stream also keeps an ending that could have opened
  a tag, such as the `<th` of `<think>`, so it now ends like the returned text.
  An answer the token budget cuts short still drops the start of a stop, now all
  of it (`##` of `###`). Line breaks on either side of a tool call are no longer
  read as the stop `\n\n`, which ended the stream early. A custom stop with a
  non-ASCII character, such as `Réponse:`, no longer panics.

## [0.25.0] - 2026-12-22

### Added

- **Qwen4 chat protocol on llama.cpp.** Qwen4 (Qwen4-35B-A3B) opens every
  prompt with a system turn that states the reasoning effort, and starts
  each answer inside a `<think>` channel. xybrid now renders its prompts
  through the model's own template, with or without tools: `reasoning: false`
  sets the effort to `off` and closes the channel before the answer, and for
  a reasoning model the optional `reasoning_effort` metadata picks `xhigh`,
  `high` (the default) or `low`. Any other level is an error from the
  template. Tools are listed in the wrapper shape the template expects, calls
  are read from the `<tool_call>` notation Qwen4 shares with LFM3, and tool
  results continue the conversation as `tool` turns. Qwen4 spells a boolean
  or null argument the way Python does (`True`, `False`, `None`); those are
  typed against the tool's schema like JSON's `true`, `false` and `null`.
  Other families' calls are read as before. Images work through the
  existing `VisionLanguage` template with the model's `qwen3vl_merger`
  projector. Loading a Qwen4 GGUF needs llama.cpp v1.1.1 or later, the
  version pinned since 0.23.0: earlier releases know neither the `qwen4exp`
  architecture nor the `qwen4` pre-tokenizer.
- **Expo config plugin for the Xybrid Maven repository.** Add
  `"@xybrid/react-native"` to `plugins` in `app.json`: `expo prebuild` then
  raises `android.minSdkVersion` to at least 29 and adds the repository that
  Android apps now need (see Changed). The plugin follows the repository mode
  set in `android/settings.gradle`, and stops with an error when that file
  sets it in a way the plugin cannot read; the `repositoriesMode` option then
  names the mode. Set that option too when an applied script or a settings
  plugin sets the mode, because the plugin cannot see that and gives no error.
  With `repositories: false` it leaves the Gradle scripts to you. See the
  [React Native README](bindings/react-native/README.md) (#942, #947).

### Changed

- **llama.cpp:** update to [v1.2.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) (commit `7b923e60af99239b876f33c192b736623ab573cf`).
  Builds with image input now link Wuffs, which llama.cpp vendors to decode
  images, in place of stb; the NOTICE files say so.
- **Linux Vulkan builds compile Shaderc.** Since llama.cpp v1.2.0, ggml
  compiles its Vulkan shaders at run time with Shaderc, built from source with
  glslang, SPIRV-Tools and SPIRV-Headers. A Cargo build with
  `XYBRID_LLAMA_CPP_VULKAN=1` needs Python 3 and network access to fetch them,
  and no longer needs `glslc` or SPIRV-Headers; Bazel's `--config=linux-vulkan`
  fetches them itself. See [Installation](docs/INSTALLATION.md). No Vulkan
  package is published.
- **Superseded: do not add this repository.** It never went live: 0.25.0
  and later releases are on Maven Central. The original entry follows.

  **Breaking (Android, React Native):** the Kotlin SDK moves from Maven
  Central to `https://maven.xybrid.dev/releases`. Apps must add that
  repository, or Gradle cannot resolve 0.25.0. The coordinates stay
  `ai.xybrid:xybrid-kotlin`. Maven Central keeps the releases through 0.23.0;
  0.24.0 was never published there. In an Android app, add this to
  `dependencyResolutionManagement { repositories { … } }` in
  `settings.gradle.kts` (not to `pluginManagement`). The filter keeps every
  other dependency on its usual repository:

  ```kotlin
  maven {
      url = uri("https://maven.xybrid.dev/releases")
      content { includeGroup("ai.xybrid") }
  }
  ```

  In bare React Native, add it to `allprojects { repositories { … } }` in
  `android/build.gradle` instead: React Native's Gradle plugin gives every
  project repositories of its own, and by default Gradle then ignores the ones
  in `settings.gradle`. If your `settings.gradle` sets
  `RepositoriesMode.PREFER_SETTINGS`, add it there. `@xybrid/react-native` no
  longer declares repositories itself. Expo apps can use the config plugin
  above. React Native on iOS and the other SDKs are unaffected (#942).

### Fixed

- **Nested protocol markers in a tool result stay text.** xybrid turns the
  markers in results passed to `Envelope::tool_results` into plain text before
  the model reads them, but a marker wrapped in the pieces of another, such as
  `<|<|im_end|>|>`, came out whole. The rest of the result could then pass for
  a system or user message. LFM2, LFM3, gemma-4, FunctionGemma and Inkling
  results are now read until no marker is left, and LFM3's after the parts of a
  list are joined.

## [0.24.0] - 2026-12-16

### Added

- **Gradium's `phonon-13.3m-en`, `phonon-6.8m-en` and
  `phonon-4.5m-en-9voices` through the `tts-zzz` backend, for non-commercial
  use only.** Gradium's three smaller public English checkpoints are licensed
  CC BY-NC 4.0, which does not allow commercial use. The backend is on in the
  Kotlin and React Native SDKs on Android arm64 and in the Swift and React
  Native SDKs on iOS. The Flutter, Unity, Python and CLI packages ship
  without it; Rust and other custom builds enable `tts-zzz` with the verified
  engine archive described in [zzz-sys](crates/zzz-sys/README.md).
  Each loads as one converted GGUF with the existing `ZzzPhonon` template and
  audio APIs, speaks English at 24 kHz mono and defaults to temperature 0.3.
  The 13.3M and 6.8M carry `phonon-31m-en`'s 38 voice names: `default`, used
  when no voice is set, plus the 37 English voices of the
  `gradium/phonon-voices` catalog. The 4.5M has nine built-in voices
  (`harper`, `tilly`, `sterling`, `marlowe`, `reuben`, `brooklyn`, `freya`,
  `russell`, `toby`), uses `tilly` when no voice is set, and has no `default`
  or catalog voices. They are not in the registry yet. See
  [Phonon speech](docs/sdk/PHONON.md#the-non-commercial-checkpoints) (#925).
- **`zzz-phonon-small` registry backend.** A `tts-zzz` build reports it
  whenever its zzz engine is available (as for `zzz-phonon-31m`), and
  `resolve` sends it in its `&backends=` query even when telemetry is
  opted out, so the registry can serve those three checkpoints only to builds
  whose engine loads them. 0.23.0 builds report `tts-zzz` and
  `zzz-phonon-31m`, but their `v0.1.0-rc.10` engine rejects all three
  (#925).
- **Godot 4.5+ desktop binding.** Build the [GDExtension](bindings/godot/README.md)
  from source to load and run models from GDScript. The included starter uses
  async tasks to keep the scene responsive during inference. Thanks to
  [@dsh0416](https://github.com/dsh0416) for the original binding in
  [#306](https://github.com/xybrid-ai/xybrid/pull/306) (#894).
- **iOS speech: Phonon and Kitten TTS 2 in the release XCFramework.** The
  `XybridFFI-v<version>.xcframework.zip` that Swift Package Manager and the
  React Native pod install now links the zzz speech engine into both slices:
  `ios-arm64` (devices) and `ios-arm64-simulator` (the arm64 simulator on
  Apple Silicon Macs). Swift and React Native apps on iOS load
  `phonon-31m-en` from the registry and Kitten TTS 2 from a local bundle. The
  zip carries the engine's fourteen notices under
  `XybridFFI.xcframework/Notices/zzz/`, beside llama.cpp's
  `XybridFFI.xcframework/Notices/llama/NOTICE`. An app that ships the
  framework must include them: the React Native pod now copies the folder
  into the app as `XybridNotices.bundle/Notices/`, and the Swift README gives a
  Run Script build phase that copies its contents into a Swift package app as
  `XybridNotices/`. Release preparation now gates the zip with
  `tools/scripts/verify_zzz_apple.py --speech`; pull-request builds of
  `//bindings/apple:XybridFFI` stay speech-free. Flutter and Unity are
  unchanged and ship no speech. See `docs/sdk/PHONON.md` (#921, #922).

### Changed

- **zzz speech engine:** update the pinned engine to `v0.1.0-rc.11`, the
  first engine release that loads `phonon-13.3m-en`, `phonon-6.8m-en` and
  `phonon-4.5m-en-9voices` (`v0.1.0-rc.10` rejects them). It is the engine
  that the Android AAR's arm64-v8a slice (Kotlin, React Native) and the
  release iOS XCFramework's `ios-arm64` and `ios-arm64-simulator` slices
  (Swift, and React Native on iOS) link, and that custom `tts-zzz` builds
  stage; all of them now also report `zzz-phonon-small`. Only the six
  archives and their SHA-256 pins change: the `phonon-kitten-tts2` profile,
  the `zzz_embed` ABI 1 and its exported functions, receipt schema 5 and its
  fourteen notices (byte for byte), and every slice's CPU target, deployment
  minimum and system libraries are as in `v0.1.0-rc.10` (#925).

### Fixed

- **Speech playback.** Batch synthesis with `TTSAudioEncode` now reports
  `format`, `sample_rate` and `channels` in the output metadata. Players can
  interpret the PCM bytes even when the model supplies no phoneme timings
  (#894).

## [0.23.0] - 2026-12-14

### Added

- **App label for Xybrid's own apps.** `xybrid_sdk::init().app_label("…")`
  (Rust) and `Xybrid.init(appLabel: '…')` (Flutter) add `app=<label>` to the
  `X-Xybrid-Client` registry header, so first-party apps such as OfflineGPT
  are reported apart from third-party adoption. The registry keeps only its
  allowlisted first-party names and records any other value as `other`. A
  label must match `[a-z][a-z0-9_-]{0,31}`; any other value is dropped with a
  warning, and init does not fail. Pass a string literal: CI now fails when
  an app label is not one, or when a label, `XYBRID_CI` or
  `XYBRID_TRAFFIC_TOKEN` is read at build time
  (`tools/scripts/check_build_time_labels.py`). Other bindings will follow
  (#902).
- **Traffic token for Xybrid's own traffic.** The Rust SDK sends
  `X-Xybrid-Traffic-Token` on registry metadata calls when
  `XYBRID_TRAFFIC_TOKEN` or `~/.config/xybrid/traffic-token` holds one, so
  the registry can label requests from Xybrid's CI, monitors, team machines
  and coding-agent sandboxes. It is read at run time and sent only over HTTPS
  to Xybrid's registry hosts: never to a custom registry URL, a model
  download or a redirect's target (a redirected request is sent again
  without it). The SDK never logs it, and leaves it off while ureq debug
  logging is on, because that logging prints request headers. It is not sent
  when telemetry is opted out. Outside developers have no token and need
  none. It grants nothing: responses and rate limits are unchanged. See
  `docs/telemetry/registry.md` (#902).
- **Inkling chat protocol on llama.cpp.** Thinking Machines' Inkling 2 models
  write each part of a turn as its own message block. xybrid now splits their
  turns by block on every chat, streaming and tool-continuation path: `text`
  holds the answer, `reasoningContent` the thinking blocks, and text inside a
  block (a literal `<think>`, or another model's tool-call notation) stays
  text. Tool calls come only from Inkling's call blocks (JSON in
  `<|content_invoke_tool_json|>`): they are parsed, suppressed from streams and
  continued with their results, and the backend reports them on the new
  `GenerationOutput::tool_calls`. Prompts render through the model's own
  template, where `reasoning: false` sets the thinking effort to `"none"` and
  the new optional `reasoning_effort` model metadata (a level such as `"low"`,
  or a number) sets it for a reasoning model. The template engine now accepts
  `tojson(sort_keys=…, separators=…)` and `raise_exception`, which Inkling's
  template uses. Loading an Inkling GGUF also needs the `inkling2` /
  `inkling2_loop` architectures, which llama.cpp added in v1.1.0 and the
  v1.1.1 pin below includes (#858).

### Changed

- **iOS speech groundwork (no speech ships yet).** The zzz speech engine
  (Phonon, Kitten TTS 2) can now be linked into the iOS XCFramework in
  isolation: a Mach-O prelink keeps only its eight `zzz_embed_*` functions
  external, so the libc and libm copies the engine bundles cannot serve the
  rest of an app. Release preparation still ships the speech-free
  XCFramework, and now checks it with `tools/scripts/verify_zzz_apple.py
  --no-speech` before it attests and pins the checksum (#896, #910).
- **The registry bindings `monitor` and `fixtures` are reserved** for
  Xybrid's synthetic checks and test-fixture downloads, which registry
  analytics leave out. `set_binding`, `set_fallback_binding`,
  `init().binding()` and `RegistryClient::with_binding` now ignore them with
  a warning, and `build_client_header` reports them as `rust` (#902).
- **zzz speech engine:** update the pinned engine to `v0.1.0-rc.10`
  (`crates/zzz-sys/natives-manifest.json`), the Phonon and Kitten TTS 2
  engine that the Android AAR's arm64-v8a slice links (Kotlin, React Native)
  and custom `tts-zzz` builds stage. Only the six archives and their SHA-256
  pins change: the `phonon-kitten-tts2` profile, the `zzz_embed` ABI 1,
  receipt schema 5 and its fourteen notices, and every slice's CPU target,
  deployment minimum and system libraries are as in `v0.1.0-rc.9` (#903).
- **llama.cpp:** update to [v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) (commit `1579b02545274244eb159d204218d8dfab37baf0`) (#860, #884).
- **Liquid d1 decisions answer every question of a request in one pass.** As
  in llama.cpp v1.1.0's server, the questions are packed after the state,
  each attending to the state but not to the others: a request takes one
  model evaluation, `usage.passes` is 1 and `evaluated_tokens` counts the
  packed prompt. Answers to requests with several questions differ from
  0.22.0's, at times markedly, and match `llama-server`'s; single-question
  answers are unchanged. The 4,096-token budget covers the whole packed
  prompt, so questions that fit one at a time can be refused together
  (#860).
- **Breaking (Rust):** `xybrid_llama::DecisionContext::evaluate` takes a
  `&DecisionPass` instead of separate token and label slices, and refuses a
  pass that reads more than 16 positions;
  `xybrid_core::execution::decision::prepare::prepare` returns
  `PreparedPass`es, `PreparedQuestion::tokens` is replaced by
  `output_index`, and `prepare_one` is now `prepare_set` (#860).
- **Breaking (Rust):** in `xybrid_core::runtime_adapter`, `GenerationOutput`
  has a new public `tool_calls` field, so a custom `LlmBackend` (the trait,
  not `xybrid_sdk::LlmBackend`) that builds one with a struct literal must
  set it: `None` keeps xybrid parsing tool calls from `text`, as before, and
  is right unless the backend reads calls from its own output framing.
  `LlmConfig` has a new public `reasoning_effort` field: a struct literal
  sets it or ends with `..Default::default()` (#858).
- **Flutter native libraries ship on the versioned GitHub release.** Each
  release includes ten gzip libraries and their signed manifest. Release
  preparation verifies the staged libraries, and publication checks that
  their native inputs match the release PR's merge commit before tagging. A
  stalled library download (no response 90 seconds after the request, or no
  data for 60 seconds) is retried instead of hanging the build; a release
  host that does not accept the connection within 30 seconds fails the
  download without retries. `XYBRID_PRECOMPILED_URL_PREFIX` points the
  downloads at a mirror with the same `v<version>/<asset>` layout and the
  original signed files (#874, #897).

### Fixed

- **Android, React Native and Expo: the SDK loads in apps that shrink with R8.**
  The Kotlin AAR shipped no keep rules, so a minified release build (Expo 58's
  default among them) removed the Java names `libxybrid_bolt.so` looks up
  through JNI; `JNI_OnLoad` returned `JNI_ERR` and every call failed with
  `NoSuchMethodError` in `ai.xybrid.Native.<clinit>`. The AAR now ships
  `bindings/kotlin/consumer-rules.pro` as its `proguard.txt`. On 0.22.0 and
  earlier, add that file's two `-keep` rules to the app's `proguard-rules.pro`
  (#870).
- **`jsonSchemaToGbnf` grammars no longer force small models into junk JSON.**
  The converter allowed no whitespace anywhere (#310), but models write
  `"key": "value"` with a space, and Gemma's tokenizer puts that space in the
  same token as the next quote. The grammar banned the one token the model
  wanted, so greedy decoding filled values with junk such as
  `{"day":": ","task":": "}` or special-token text, on FunctionGemma 270M
  among others. Grammars now allow a bounded amount of whitespace between
  tokens: at most two newlines and twenty spaces or tabs per position, as
  llama.cpp's own converter does, so #310's whitespace loop cannot return.
  String values now reject raw control characters, which JSON allows only
  escaped. Properties keep the order the schema lists them in: every SDK's
  `jsonSchemaToGbnf` and Rust's `json_schema_str_to_gbnf` used to sort them
  alphabetically. Rust's `json_schema_to_gbnf(&Value)` follows the `Value`'s
  own key order (#873).
- **Changing a model's `reasoning` (or new `reasoning_effort`) metadata
  reloads its cached LLM adapter.** The executor reused an adapter loaded for
  the same GGUF under other thinking settings, so prompts kept rendering with
  the first ones (#858).
- **Gateway cost estimates for GPT-4o use OpenAI's current rates.**
  `ModelInfo::for_model("gpt-4o")` priced it at $5 input and $15 output per
  million tokens, so `estimate_cost` overstated input by 2x and output by
  1.5x. It now uses $2.50 and $10 (#889).
- **The Android example no longer builds its API key into the APK.** It
  copied `XYBRID_API_KEY` and `XYBRID_TRACES_ENDPOINT` from the build
  machine's environment, a Gradle property or `local.properties` into
  `BuildConfig`, so an APK built with the key set carried it to everyone who
  installed it. The app now reads both at run time from a private file that
  device backups leave out, and sets them from an in-app card. If you built
  or shared the example with a key set, rotate that key. The Flutter
  example's README now warns that `--dart-define` values are compiled into
  the app (#901).

## [0.22.0] - 2026-12-02

### Added

- **Batch speech recognition with timestamps in Rust.** Enable
  `asr-transcribecpp` to run GGUF speech models on the CPU through the
  `TranscribeCpp` template. `InferenceResult::transcript_timestamps()` returns
  model-provided alignment in milliseconds from the start of the recording.
  Parakeet supplies segment, word and token timings when available. The
  transcript remains available if alignment fails (#864).
- **Kotlin: load a local GGUF file.** `ModelLoader.fromModelFile(path)` and
  `Xybrid.model(ModelSource.modelFile(path))` load a raw GGUF with no
  `model_metadata.json`, as Swift, React Native and Unity already do: `load()`
  generates the metadata from the GGUF header and writes it next to the file
  unless one is there. `ModelSource` gains a `ModelFile` case, so a `when` over
  it without an `else` needs one more branch (#812).
- **CLI: Keenable web search in the REPL.** `XYBRID_SEARCH_PROVIDER=keenable`
  searches the open web with no API key; set `KEENABLE_API_KEY` to use the
  authenticated endpoint instead (#735).

### Changed

- **llama.cpp:** update to [v1.0.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.0.0) (commit `b1b770d90d94cad9e9ea5b993bdbc383a522fb28`).
- **React Native release verification.** An Expo 58 consumer smoke test
  exercises the published SDK on the Android emulator and iOS Simulator (#862).

### Fixed

- **Whisper transcription prompts** now have surrounding whitespace trimmed
  and a single leading space added before tokenization. Blank prompts are
  treated as absent, and prompts containing an embedded NUL byte return an
  error (#674).

## [0.21.0] - 2026-11-22

### Added

- **A run that recovers on-device after a failed speculative cloud attempt
  reports the gateway's error** in `speculative_cloud_error` result metadata:
  `speculative_cloud_error()` in Rust, `speculativeCloudError` in Flutter and
  `SpeculativeCloudError` in Unity.
- **Flutter: load a local GGUF file.** `XybridModelLoader.fromModelFile(path)`
  loads a raw llama.cpp GGUF with no `model_metadata.json`, as Swift's
  `ModelLoader.fromModelFile`, React Native's `fromModelFile` and Unity's
  `FromModelFile` already do: `load()` generates the metadata from the GGUF
  header and writes it next to the file unless one is there, with the context
  capped at 4,096 tokens. Creating the loader does no disk I/O, and
  `loadWithProgress()` reports only `LoadComplete` or `LoadError`. The
  facade's sidecar step is now the public `prepare_model_file`, shared by the
  bolt bindings and Flutter (#813).
- **CLI: `xybrid connect --via <entrypoint>`** names the setup entrypoint that
  led to a new workspace: `web-copy`, `setup-prompt`, `llms-txt`, `skill`,
  `mcp` or `docs`; any other value is dropped. It is sent as `client_info.via`
  only when the platform's challenge allows collection. A saved request
  retries with the same value unless a replacement challenge no longer allows
  it, and reusing a saved key or adding a project sends nothing new. The
  `xybrid-connect` skill and the `connect` docs pass `--via` only when
  `xybrid connect --help` lists it, so an older CLI keeps working. The skill's
  reference script, `xybrid_agent_connect.py`, takes the same option, so its
  published SHA-256 changed (#831).

### Changed

- **Apple: the SDKs no longer link MetalPerformanceShaders.** `Package.swift`,
  the `swift` branch manifest, the React Native pod and the Flutter iOS and
  macOS pods dropped `MetalPerformanceShaders`, and the first three also
  dropped `MetalPerformanceShadersGraph`. They were added in 0.1.0-beta4 for
  Candle's Metal backend, whose `metal` dependency references
  `MPSSupportsMTLDevice`; Candle left the platform presets in #476, and no
  library shipped in v0.20.0 references either framework. CI now fails if the
  XCFramework or the Flutter Apple libraries reference an MPS symbol, and links
  the XCFramework's device slice. An app whose own code uses
  MetalPerformanceShaders, or a custom build with `candle-metal`, must link the
  framework itself (#807).

### Fixed

- **The trusted SDK source checker accepts normal release bumps.** It checks
  only registered install pins in docs, accepts the observability JS and web
  version pins, and recognizes the exact changelog heading and llama.cpp release
  stamp written by the release tools without allowing unrelated edits (#811).
- **The speculative cloud docs stop claiming the gateway serves every registry
  chat model.** A speculative run requests the registry id, and the gateway
  answers only when its catalog lists it.
- **The Swift samples on the iOS page and in the Swift README compile.** Error
  Handling catches the generated `XybridError` cases (`modelNotFound(id:)`,
  `inferenceError(message:)`, `ioError(message:)`), Result Handling switches on
  `XybridOutputType` instead of strings and no longer reads a `result.error`
  that does not exist, and the README's audio envelope uses
  `audio(pcmData:sampleRate:channels:)`. A failed run throws, so the samples no
  longer check `result.success` (#804).
- **The Swift README describes the current build.** Its Structure tree points
  at the repo-root `Package.swift`, the local XCFramework steps include the
  `set-natives-mode.sh` toggle, Troubleshooting covers the Bazel and SwiftPM
  flow, and the dead "Full Plan" links are gone from the Swift, Kotlin and tools
  READMEs, along with the two placeholder build scripts they described (#805).
- **The docs stop claiming ONNX models run on Core ML or NNAPI.** The pipeline
  `execution_provider` key is documented as parsed but not applied yet (every
  ONNX session runs on the CPU), and the Flutter platform tables say what each
  model format runs on (#806).
- **Apple build comments describe the build.** `ort-coreml` is described as
  linking ONNX Runtime's Core ML execution provider (not Neural Engine
  acceleration), including in the error shown when it is enabled off Apple.
  The iOS `.bazelrc` config no longer calls the iOS build CPU-only with Metal
  off, and the XCFramework and Flutter pod comments no longer list Candle among
  what the iOS library links (#807).
- **The streaming docs list the real `finishReason` values** (`stop`,
  `length`, `tool_calls`), say how each SDK reports a failed stream, and
  document `tokenId`, `toolCalls` and `rawText` (#808).
- **The Unity examples target iOS 16**, the floor the Unity iOS library is
  built for, and the starter README's iOS, Windows and platform notes are
  current (#809).
- **Stale docs claims from #646.** The custom-models guide's Rust, Flutter and
  Kotlin snippets match the SDKs, every page agrees that the platform presets
  include the vision path, the cache docs say cached models do not expire, and
  the feature matrix names `xybrid-llama-sys`, lists no CLI default features
  and shows `candle-hub` on rustls (#646).
- **Rust: `ExecutionProviderInfo::current()` reports what ONNX Runtime runs
  on.** `name` is `cpu` on every build: it was `coreml-ane` or `coreml` when
  xybrid-sdk's `ort-coreml` feature was on, although every ONNX session is
  built on the CPU execution provider. `coreml_available` is true whenever
  ONNX Runtime's Core ML execution provider is linked, including under the
  `platform-ios` and `platform-macos` presets, where it was false; it means
  linked, not in use. Loading a pipeline whose stage sets `execution_provider`
  to anything but `cpu` logs a warning, and `xybrid run`, `xybrid repl` and
  `xybrid prepare` print one (#806).
- **Flutter: `runStreamingWithContext` ends a turn on one final token.** It
  emitted the native terminal token and then a second final token for the
  metrics. On a tool-call turn that second token reported `finishReason:
  'stop'`, no `toolCalls`, and a `cumulativeText` that included the raw
  tool-call block; a turn cut off by `maxTokens` also ended on `'stop'`
  instead of `'length'`. The stream now merges the two, as `runStreaming` and
  `runStreamingWithFallback` do: the last token keeps the native index, text,
  finish reason, `toolCalls` and `rawText`, and carries `metrics` and
  `observation`. Code that expected two `isFinal` tokens per turn sees one.
  When a tool-call block is suppressed but does not parse, the stream no
  longer carries the raw output; `runWithContext` returns it in
  `XybridResult.text` (#820).
- **`fromModelFile` accepts a bare file name.** A GGUF named without a
  directory, such as `model.gguf` in the working directory, now loads. The
  shared facade step wrote its `model_metadata.json` and then failed with
  `Directory not found` (#813).
- **Two first loads of the same GGUF no longer race.** `fromModelFile` wrote
  `model_metadata.json` in place, so a load starting at the same moment could
  read the file half written and fail to parse it. The sidecar is now written
  to a temporary file and linked into place, and an existing one is never
  replaced. Publishing it needs hard links: on a filesystem without them, such
  as FAT32 or exFAT, a first load with no `model_metadata.json` beside the
  GGUF now fails with an I/O error instead of writing the file in place. A
  GGUF whose sidecar is already there still loads (#813).

## [0.20.0] - 2026-11-17

### Added

- **Registry telemetry:** CI runs now label their registry calls. When the
  `CI` environment variable is set (GitHub Actions, GitLab CI, CircleCI,
  Buildkite and most other CI services set it) to anything but empty, `0` or
  `false`, the `X-Xybrid-Client` header ends with `; ci=1`, so registry
  analytics can leave test traffic, such as suites resolving fake model ids,
  out of real usage. `XYBRID_CI=1` (or `true`) labels a run where `CI` is
  unset, such as a coding-agent sandbox or a development machine, and
  `XYBRID_CI=0` (or `false`) keeps a CI run unlabelled. `ci=0` is never sent,
  registries that predate the key ignore it, and `XYBRID_TELEMETRY_OPTOUT`
  still drops the whole header. Every SDK built on the Rust core sends it; the
  browser SDK (`@xybrid/web`) can't read environment variables and doesn't.
  See [Registry call telemetry](docs/telemetry/registry.md#labelling-ci-runs).
- **Swift: load a local GGUF file.** `ModelLoader.fromModelFile(_:)` and
  `Xybrid.model(.modelFile(url))` load a raw GGUF with no `model_metadata.json`,
  as React Native's `fromModelFile` and Unity's `FromModelFile` already do:
  `load()` generates the metadata from the GGUF header and writes it next to the
  file unless one is there. `ModelSource` gains a `.modelFile(URL)` case, so a
  `switch` over it without a `default` needs one more arm.

### Fixed

- **SDK:** loading a pipeline no longer asks the model registry about its
  cloud and provider stages. `PipelineRef::load`, which every binding's
  pipeline constructor goes through, checked whether each stage's model was
  cached by resolving it in the registry, including stages that name a
  provider or `target: cloud`, `server` or `integration`. Their models
  (`gpt-4o-mini`) are not registry ids, so each load spent a registry round
  trip per such stage and got a 404 back. Only device and auto stages are
  checked now; what a stage reports (`Pipeline::stages`) is unchanged.
- **Flutter:** the cloud fallback (`runStreamingWithFallback`) asks the Xybrid
  gateway for `openai/gpt-4o-mini` when the app sets no `cloudModel`. It sent
  `gpt-4o-mini`, a short id the managed gateway (`api.xybrid.dev`) no longer
  accepts: it names frontier models by their canonical OpenRouter id
  (`vendor/model`), so every such fallback failed with `404 model_not_found`.
  A `cloudModel` the app sets is sent unchanged, so it needs a canonical id
  too (`anthropic/claude-haiku-4.5`, not `claude-haiku-4.5`).
- **Rust:** `LlmClientConfig::default()` and
  `xybrid_core::gateway::GatewayConfig::default()`, which target the Xybrid
  gateway, default to `openai/gpt-4o-mini` instead of `gpt-4o-mini`. An
  `LlmClientConfig` with `backend: Direct` that relied on the default must now
  set `default_model` to the provider's own id.
- **Docs and examples:** the pipeline, hybrid execution and `xybrid run`
  pages (English and Chinese), the CLI's `hybrid-platform.yaml` and
  `hiiipe.yaml`, the `cloud_fallback_demo` and `voice_assistant_gateway_demo`
  examples and the staging acceptance tooling name the gateway's cloud model
  by its canonical id. A cloud stage written from them on the default
  `backend: gateway` sent `gpt-4o-mini` (or `deepseek-flash`) and got
  `404 model_not_found`. With `backend: direct`, a stage still uses the
  provider's own model id.
- **The Swift README no longer calls the SDK "Coming Soon".** Its opening banner
  told production users to pick Flutter or Kotlin, while the same README
  documents the SwiftPM install of the shipped package. The Chinese and
  Japanese READMEs and the pipelines page also stop listing Swift, Kotlin and
  Unity pipelines as coming soon or planned, matching the English README.
- **The iOS docs match the Swift package.** The iOS page, the Swift README and
  the pages that repeat them drop the "early access" label and the iOS 13 /
  macOS 10.15 minimums: the package supports iOS 16.0 and later, on devices and
  the arm64 Simulator, and ships no macOS slice. The accelerator tables (the
  iOS page, the READMEs, the installation guide and the feature matrix) no
  longer claim the Apple Neural Engine: GGUF models run on llama.cpp's Metal
  backend on devices and on the CPU in the Simulator, and ONNX models run on the
  CPU. The Simulator known issue
  ([#179](https://github.com/xybrid-ai/xybrid/issues/179), fixed in 0.4.0-alpha)
  is gone, and building needs Xcode 15.3 (Swift 5.10).
- **The iOS example README is current.** It targets iOS 16.0, loads models
  with `Xybrid.model(...).load()` instead of the blocking `Model(fromRegistry:)`,
  and no longer says Swift lacks token streaming: `streamTokens` has shipped,
  and the iOS page, the Swift README, the streaming docs and the API reference
  now document it (Kotlin's `streamTokens` too), and the streaming page no
  longer calls live transcription planned. What Swift still lacks for live
  vision is named instead: Flutter's `preempt` flag and raw-frame `imageRaw`
  envelopes.
- **`Package.swift` points external users at the current release.** Its
  install comment said `exact: "0.1.0-beta13"`; it now uses `from:` with the
  current version, and `just bump-version` rewrites it with the other SwiftPM
  install snippets. The trusted zzz SDK source policy accepts that line moving
  with the version in a release bump.

## [0.19.0] - 2026-11-14

### Added

- **Agent setup:** the skills installer now includes `xybrid-connect` and its
  reference script, with a SHA-256 check before replacing an installed copy.
  The CLI installers describe the optional `xybrid connect` command, and the
  documentation covers `connect`, `auth` and provisional workspace deadlines
  in English and Chinese. Agent signup is available in production; trace
  export still requires explicit configuration.

### Changed

- **Cargo:** refreshed the generated llama.cpp native manifest for the LFM3
  fix below, so matching prebuilt archives are available to external builds.
- **Flutter:** regenerated the FRB binding comments for Rust 1.100.

### Fixed

- **SDK:** a pipeline stage with no `target:` and no provider runs locally
  again when its model is a passthrough GGUF or not downloaded yet. The SDK
  treated an extracted passthrough model as missing, skipped the download
  when its routing check preferred the cloud, and the stage then failed with
  `Missing 'provider' in metadata`. `Pipeline::load_models` now downloads
  every local stage's model, as the CLI does, and `Pipeline::is_ready`
  reports a stage downloaded by `load_models` as ready, so later runs don't
  reload it.
- **LFM3 with thinking off (llama.cpp):** a turn is one answer again. With a
  system prompt or earlier turns in the conversation, LFM3 wrote a first
  answer, a stray `</think>` and the answer once more. A batch run filed the
  first answer under `reasoning_content`, but a stream had already sent all
  three, so `xybrid repl --stream` printed
  `The capital of France is Paris.</think>The capital of France is Paris.`
  and stream and final text disagreed, on tool continuations too. LFM3's
  thinking-off prompt ends with the think channel closed, and after such a
  prompt the sampler can no longer pick `<think>` or `</think>`. That makes
  thinking off strict for LFM3: it cannot open a think block of its own
  either. Thinking-on runs are unchanged. In
  `xybrid-llama`, `generate_with_stops`, `generate_streaming` and
  `generate_from_current_logits_streaming` take a `banned_tokens` list after
  `grammar`; pass `&[]` to ban nothing.
- **CLI:** `xybrid connect` gave the wrong date to claim a provisional
  workspace by. Its `tell_the_user` and the comment it writes above the key
  in the `--write-env` file said to claim by the key's expiry
  (`key_expires_at`), but the workspace can be claimed until it is deleted
  (`claim_expires_at`, a week later on Xybrid's platform), and claiming
  restores an expired key. Both now say to claim by `claim_expires_at`, and
  still give `key_expires_at` as the date the key, and with it platform
  access, stops. The `xybrid-connect` skill's reference script,
  `xybrid_agent_connect.py`, made the same mistake and is fixed too, so its
  published SHA-256 changed. The deadlines themselves, the JSON report and
  the saved credentials are unchanged.

## [0.18.0] - 2026-11-12

### Added

- **CLI:** `xybrid connect` gives a project a Xybrid key without an account,
  for coding agents. It creates (or reuses) a claimable workspace with a
  restricted client key, saves the key privately, and writes it to an
  untracked, gitignored project file with `--write-env`. It never enables
  trace export and never prints the key; `--json` prints one object with
  `tell_the_user`, the claim link and the workspace's deadlines. A second
  repository on the same machine becomes a new project in the same unclaimed
  workspace; `--new` starts another. Exit codes: 0 created or existing, 3
  signup closed, 4 offline, 5 CI or opted out, 6 project file tracked by Git,
  7 workspace expired but still claimable. Agent signup is turned on per
  environment by Xybrid; until then `connect` exits with 3.
- **CLI:** `xybrid auth status` shows the project's key source, the
  workspace's lifecycle and whether traces have arrived; `xybrid auth claim`
  shows the private link to claim the workspace with GitHub; `xybrid auth
  logout` removes the project's saved credentials. `--platform-url` accepts
  the production and staging APIs and pins their console and ingest; other
  hosts need `--allow-custom-host`.

- Application-owned observability sessions and typed workflow, tool, inference
  and model-load handles, with explicit parents, first-terminal-wins completion
  and cancellation on last-owner disposal.
- Observation controls and returned references across model loads, pipelines,
  streamed TTS and live ASR, including native bindings and React Native cleanup.
- Caller-owned device IDs, declarative redaction and opt-in third-party context
  propagation. Export remains explicitly configured and offline use stays available.
- Resource samples export peak CPU utilization
  (`xybrid.genai.resource.cpu.peak_utilization`, 0–1), minimum available memory
  (`xybrid.genai.resource.memory.min_available_bytes`) and memory pressure
  (`xybrid.genai.resource.memory.pressure`: `normal`, `warn` or `critical`).
  The Rust SDK maps them from its resource summary; unmeasured values stay
  absent. Rust and JS `ResourceSample` gained the matching optional fields.
- Live frame sessions in every binding. `RunOptions.frame_session_id` in the
  facade and Bolt names one continuous capture loop (a camera or microphone)
  on a model run: every frame is counted in metrics, and detailed traces are
  kept for roughly one frame per live trace interval per session. It was
  reachable only from Rust and Flutter, so the interval setting did nothing
  elsewhere. Swift `XybridRunOptions.make(frameSessionId:)`, Kotlin
  `runOptions(frameSessionId = …)`, Unity `ObservationOptions.FrameSessionId`
  and React Native `frameSessionId` default to none. It applies to model
  runs; a pipeline run ignores it. The generated
  `XybridRunOptions` record gained the field, so code that builds it directly
  (Python, or the Swift, Kotlin and C# initializers) passes one more
  argument: `None`, `nil` or `null` for a one-shot run.
- **Rust:** per-destination OTLP response hooks in `xybrid-observability`
  (`otlp::ResponseHook`, `SignalEndpoint::with_response_hook`). A hook sees
  every HTTP response of its destination once, including retries and the
  shutdown drain, and may disable that destination alone; what it no longer
  sends is counted as `dropped`, never as exported.
  `SignalEndpoint::is_xybrid_preset` marks the endpoint the Xybrid preset built.
- **Rust:** Xybrid workspace feedback. With the Xybrid preset, trace ingest
  reports a `xybrid connect` key's provisional deadline or its expiry
  (`WorkspaceNotice`), read through `ObservabilitySession::workspace_feedback`
  or `observability::workspace_feedback`. The CLI prints it after a run's
  final export, with one claim line a day pointing at `xybrid auth claim`.
- **Liquid d1 decision models (`lfm3-d1/text/v1`).** A local LiquidAI d1-2B
  GGUF answers 1 to 16 typed questions about a text or ordered-JSON state,
  without generating text: one choice among up to 255 options, yes/no, or an
  ordinal score with 2 to 10 levels. A request is an
  `EnvelopeKind::DecisionRequest` on the ordinary `run`, `run_async` and
  `run_with_options`, and the result (`OutputType::Decisions`) holds one
  answer per question with the probabilities it was read from. Model metadata
  uses the new `ExecutionTemplate::Decision`. It needs `llm-llamacpp` and runs
  on the CPU, one pass of at most 4,096 tokens per question. Streaming,
  conversation history, pipelines, cloud fallback and the browser refuse
  decision requests. This is an implementation, not a qualified release: see
  `docs/sdk/decisions.md` and `docs/development/decision-conformance.md`. The
  registry serves no decision model yet (no build reports the
  `llamacpp-lfm3-d1-text-v1` capability), so load a local directory.
  - **Rust:** `xybrid_sdk::decode_decision_request`,
    `InferenceResult::decisions`, `tokens_in` and `tokens_out`.
  - **CLI:** `xybrid run --decision-request <file|->` prints one
    `xybrid.decision.v1` JSON record; `--output` writes it to a file.
  - **Bindings:** a `decisionRequest` and a `decisionRequestJson` envelope and
    a `decisions` result accessor in Swift, Kotlin, Flutter and React Native,
    `XybridEnvelope.decision_request_json` in Python and
    `Envelope.DecisionRequestJson` in Unity. Pass structured state as JSON
    text: a dictionary or a JavaScript object can reorder keys and lose
    integers above 2^53.

### Changed

- A decision model ends a batch run with `SdkError::Cancelled` when its
  `CancellationToken` is cancelled, before or during the run, whatever the
  abort policy observes. Every other model keeps its batch contract.
- llama.cpp chat loading refuses a GGUF that carries decision metadata (a
  `systemone` template, `systemone.*` keys or `<architecture>.decision.*`
  keys) and cannot generate text: it is a decision model, loaded through
  `ExecutionTemplate::Decision`. A model that does both, such as Granite
  Switch, still loads as a chat model.
- At any `XYBRID_LLAMACPP_VERBOSITY`, a thread prints no llama.cpp log while
  it tokenizes, or while it loads or runs a decision model: those diagnostics
  can quote the prompt. Other threads keep their logs.
- `Envelope::from_bytes` and `Envelope::from_json` errors no longer carry the
  decoder's message, which could quote the payload. They name the kind of
  failure, and for JSON its line and column.
- Metadata generated from a GGUF (`from_model_file`, a Hugging Face repository
  without `model_metadata.json`, `xybrid init`) reads the whole file header to
  find decision metadata. A header that declares more than 65,536 metadata
  entries is refused with `MetadataInvalid`. A sidecar marked `auto_generated`
  that names a decision model as a chat model is rewritten on load.
- **Python:** `XybridModel.run` releases the GIL during the native call, so
  another thread can call `cancel()` on the run's token meanwhile. Calls on
  one model run one at a time, and `close()` waits for an active run. Models
  that share one cancellation token still run at the same time.
- Packages that contain llama.cpp carry its notices (llama.cpp, ggml, Jinja
  and nlohmann-json; the source is `crates/llama-cpp-sys/NOTICE`): the Kotlin
  AAR and the Android zip at `assets/xybrid/llama/NOTICE`, the Flutter, Python,
  Unity, React Native and web packages, the Apple XCFramework zip, and a `.NOTICE`
  asset beside each CLI binary. Keep them when you redistribute.
- When Xybrid's trace ingest reports that a key's unclaimed workspace expired
  (HTTP 401 with `X-Xybrid-Workspace: expired` and a `workspace_expired`
  status), every binding using the Xybrid preset stops sending traces to it
  for the rest of the session. Later spans are counted as `dropped` in the
  existing exporter stats; local inference, local spans and other destinations
  continue. Claim the workspace and start observability again to resume.
- The first-inference nudge points at `xybrid connect` and the console, and
  says that a key alone exports nothing. Its docs link now opens the API keys
  page (`/docs/concepts/api-keys`); the old `/sdk/observability` link was a 404.

- Portable observability contract v2 preserves numeric/null wire types and
  unsampled references, bounds retained content and delivery queues, and cancels
  HTTP work on lifecycle deadlines. Per-signal counters report delivery outcomes.
- Observability content budgets are clamped so that a span's content fits the
  export request bound (480 KiB by default) with 64 KiB left for the span's
  other data: a raised budget truncates or omits (and lists) content instead
  of dropping the span. The clamp follows how the exporter writes content.
  OTLP/protobuf, the default protocol, sends it as retained, so the default
  retained-operation budget is 416 KiB; OTLP/JSON can double it, so the same
  request carries 208 KiB. A packaged pipeline fits content as protobuf only
  when its traces signal, and its logs signal if it has one (content sent as
  events rides it within the same budget), both use protobuf. Providers the
  application owns are fitted as JSON until the policy names protobuf (Rust
  `ContentPolicy::with_span_content_encoding`, JS
  `content.spanContentEncoding`). A request bound under 128 KiB reserves half
  of itself instead of 64 KiB, so a small bound still carries content.
  That allowance is reserved, not enforced, so a span whose other data
  outgrows it (large application attributes or resource, many or very long
  omitted prompt-variable names) can still be dropped as an oversized item.
  Content for spans that are not recording is no longer processed, a Rust
  redaction hook that panics fails closed, a span processor that panics (Rust)
  or throws (JS) while a span ends is contained (that span is lost; a failure
  while a span starts still propagates), and Rust and JS per-signal stats
  report `buffered_bytes` / `bufferedBytes`.
- After `shutdown_observability` (and the bindings' observability shutdown),
  `stats()` keeps the shut-down session's final per-signal counters, including
  what the shutdown failed in flight or dropped from the queue, until the next
  initialization; it used to read zero. Export still reports disabled.
- A per-run observability session or observer (`ObservationOptions::session`,
  `::observer`) can only lower content capture: its policy is capped by the
  session the run would otherwise use (the enclosing operation's, else the
  default; a disabled one caps nothing, so the next one out caps), so a
  per-run setting that would capture more is ignored.
  `ContentPolicy::capped_by` and `Observer::content_capped_by` (Rust) build
  such capped policies and observers.
- The live-frame sampler remembers at most 1,024 frame sessions (least
  recently used evicted) besides forgetting sessions 300 s after their last
  frame, and no longer scans every session per frame.
- `XybridModel::run_async` and `run_stream` (and the facade's async run) take
  their caller's parent only from the ambient OpenTelemetry context; this is
  now documented, with `FutureExt::with_context` for spawned futures.
- Dropping a Rust `XybridModel::run_stream` stream before its terminal event
  now stops the run at its next token and releases the model write lock; the
  run used to generate to the end. Unsubscribing a Flutter token stream
  started without a `CancellationToken` now does the same, as it already did
  with one, and closing a facade streaming session or a Bolt stream
  (`stream_close`) early already stopped its run. Observability records these
  runs as `cancelled`.
- A token callback that returns an error stops a model stream as the
  caller's cancellation whatever the error's type (a typed
  `CloudFallbackAbort` aside, which hands over to the cloud leg):
  observability records the run as `cancelled`, as a streaming pipeline
  already did. An untyped
  callback error used to be recorded as `inference_error`, although the model
  had not failed. The error returned to the caller is unchanged.
- JavaScript exporter support covers aligned OpenTelemetry 3.0/0.300 and
  3.1/0.301 families. The core entry point stays independent of SDK packages.
- CLI traces are scoped to each operation; `--trace-export PATH` explicitly
  writes an artifact. See `docs/sdk/observability-coverage.md` for migration and
  execution coverage.

### Fixed

- Cloud calls no longer sleep for whatever `Retry-After` a server sends. A 429
  whose error code or type is `insufficient_quota` (a spent quota, such as an
  unclaimed agent workspace's) fails at once with the server's message instead
  of being retried, and repeats of it no longer open the gateway circuit
  breaker, so a long-lived `Cloud` keeps returning that message rather than
  "try again later". Other waits are honored up to
  `xybrid_core::http::MAX_RETRY_AFTER` (60 s per call, in total); a longer
  `Retry-After` returns the rate-limit error at once. `Retry-After` is read as
  seconds or as an HTTP-date (`xybrid_core::http::parse_retry_after`), so a
  far-off date gives up at once instead of waiting a 60 s default. Registry
  calls (across every registry URL they try) and model downloads follow the
  same bound.
- An opened circuit breaker recovers after its open duration instead of
  refusing every later call until reset. The gateway client and registry calls
  took a half-open circuit's only test request twice (once to fail fast, once
  for the attempt), so the probe was never sent. Nor is that request kept any
  longer by a retried call that gives up on a long `Retry-After`, or by a
  registry probe that ends offline (it is given back) or with a compatibility
  refusal (it closes the circuit). `CircuitBreaker::is_refusing` checks without
  taking a request, and `CircuitBreaker::release` gives one back.
- A registry call whose failures open a URL's circuit (three 5xx, or one 429)
  now moves on to the next registry URL instead of failing with "circuit
  open", and without first sleeping out a `Retry-After` for a retry the open
  circuit would refuse. When no URL answers, the call reports the registry's
  own error, so a 429 surfaces as `RateLimited` with its `Retry-After`.

### Migration

- Analyze saved traces with `xybrid trace FILE`; the session/latest selectors
  were removed. `--trace-export PATH` now writes OTLP/JSON instead of Chrome
  trace JSON.
- Observability stats now contain per-signal accepted, exported, dropped,
  failed and pending counters. Update consumers of the previous flat fields.
- Rust streamed TTS returns `TtsStreamResult` (core summary plus observation),
  and ASR flush returns a transcription result carrying its session reference.
  Public streaming, stage and pipeline result records gained observation fields;
  update exhaustive struct literals and serialized-result consumers.
- Live ASR `flush()` returns a transcription record instead of a string in every
  binding: Swift, Kotlin and Python `XybridTranscriptionResult`, Unity
  `XybridBolt.XybridTranscriptionResult`, React Native `TranscriptionResult`
  and Flutter `FfiTranscriptionResult`. Read `text` (Unity `Text`) for the
  transcript; the record also carries the duration, the chunk count and the
  session's observation reference.
- Flutter `FfiTtsStreamEvent.complete` carries an `FfiTtsStreamResult`.
  `runTtsStreaming` reports it through `onComplete` and fails the stream with
  a `StateError` when the output was limited.
- Invalid explicit W3C parents are rejected. Validate caller-supplied
  `traceparent` values before passing observation options.
- React Native observation references use `{trace_id, span_id}`. Replace reads
  of `traceId` and `spanId` with the corresponding snake-case fields.
- Unity `Pipeline.Run` and `Model.Stream` accept optional observation controls.
  Recompile assemblies using the wrappers to pick up the changed signatures.
- Python observation context managers classify interruption and cancellation
  separately from application errors. Release still cancels unfinished work
  without flushing.
- Delivery failures from flush/shutdown use `TelemetryDelivery` in native
  bindings. Inspect delivery stats or retry export; do not rerun inference to
  recover a missing acknowledgement.
- **Rust:** `xybrid_observability::otlp::SignalEndpoint` gained a private
  field, so it can no longer be built with a struct literal. Use
  `SignalEndpoint::new` and its `with_*` methods.

## [0.17.0] - 2026-11-05

### Added

- **Rust:** decision-model data types in `xybrid_core::ir::decision`,
  re-exported from `xybrid_core::ir` and `xybrid_sdk`. `DecisionRequest` is a
  state plus choice, yes/no and score questions; `Decisions` holds one answer
  per question with the distribution it was read from, checked against it on
  construction and decoding. `OrderedJson` carries JSON content with its key
  order and number identity. Decoding refuses oversized payloads before
  allocating them. Data only: nothing runs them yet.
- **LFM3 tool calling (llama.cpp backend):** tool-bearing requests to LFM3
  models parse their `<tool_call><function=…><parameter=…>` calls into
  `tool_calls`. LFM3 writes every argument as text, and each one is typed
  against the tool's JSON Schema the way llama.cpp types it: a `string`
  parameter keeps `75001` as text, an `integer` one gets `75001`.
  `Envelope::tool_results` continuations replay the call and each result as
  LFM3's own `tool` turn, and streaming suppresses LFM3 call blocks like the
  other families'. With thinking on, a continuation's reasoning goes to
  `reasoning_content`, never to the stream or to `text`, even when the token
  budget runs out mid-thought. Qwen 3.5 writes the same notation, so its calls
  parse too, but its continuations are rejected: xybrid implements LFM3's
  tool-result framing, not Qwen 3.5's. Rust callers can type the arguments
  with `tool_call::parse_tool_calls_with_tools`.
- **Vision (llama.cpp):** `vision_encoder.max_image_tokens` in
  `model_metadata.json` caps how many tokens one image becomes; the vision
  encoder scales larger images down to fit. Native-resolution encoders need it:
  LFM3-VL 2B turns a 12-megapixel photo into about 4,000 tokens, which alone
  fills a 4,096-token context and takes minutes to encode on a CPU. Without the
  field each encoder keeps its own limit, so existing bundles are unchanged.
  Loading `LiquidAI/LFM3-VL-2B-GGUF` from Hugging Face now loads its vision
  projector too (it ran text-only), with a 1,024-token image cap and LiquidAI's
  recommended sampling.
- **LFM3 (llama.cpp backend):** LiquidAI's LFM3 1.7B and LFM3-VL 2B GGUFs
  load and run, with thinking switched by the metadata `reasoning` flag, tool
  calling and image input (see the [reasoning](docs/content/docs/guides/reasoning.mdx),
  [tool calling](docs/content/docs/guides/tool-calling.mdx) and
  [vision](docs/content/docs/guides/vision-models.mdx) guides). The integration
  fixtures `lfm3-1.7b` and `lfm3-vl-2b` pin LiquidAI's quantization-aware Q4_0
  builds. LFM3-Audio 2B and LFM3-Omni 2B are not supported: they need
  llama.cpp's audio input and speech generation, which xybrid does not wrap.
- **`llamacpp-lfm3` and `llamacpp-lfm3vl` registry backends.** Every
  `llm-llamacpp` build reports `llamacpp-lfm3`, and every
  `llm-llamacpp-vision` build also reports `llamacpp-lfm3vl`. `resolve` sends
  both in its `&backends=` query even when telemetry is opted out, so the
  registry can serve the LFM3 models only to builds that run them. Older
  builds report `llm-llamacpp` too but can't run LFM3: 0.15.0 and earlier
  lack the `lfm3` architecture, and 0.16.0 loads it without LFM3's prompt
  format, tool calls or image-token cap.

- **Phoneme timings from ONNX TTS models, for lip sync.** When an ONNX TTS
  model declares a per-token duration output (named `duration`, `durations`
  or `pred_dur`), the result now says when each phoneme is spoken: the
  phoneme and its start and end, in seconds from the first sample of the
  returned audio. Silence trimming and the crossfades between long-text
  chunks are already accounted for, and pads and silence tokens are left out.
  Rust reads them with `InferenceResult::phoneme_timings()` and Unity with
  `InferenceResult.PhonemeTimings` and `HasPhonemeTimings`. Kotlin, Swift and
  Python have no typed field yet: they parse the `phoneme_timings` JSON entry
  of the result envelope's metadata. Dart results carry no metadata, so Dart
  gets no timings. KittenTTS 0.8 already declares `duration`. Stock Kokoro-82M
  does not; `tools/conformance/expose_tts_duration.py` adds the output to its
  ONNX graph without changing the audio (see
  [`TTSAudioEncode`](docs/sdk/MODEL_METADATA.md#ttsaudioencode)). A model
  without such an output returns the same audio as before and no new metadata
  key. Streaming TTS, the zzz speech engines (Phonon, Kitten TTS 2), codec TTS
  (NeuTTS) and runs answered by the cloud report no timings.

### Changed

- **Rust:** `xybrid-core` turns on serde_json's `float_roundtrip` feature, so
  every crate that links it parses JSON floats correctly rounded (serde_json's
  default is best-effort and can be one ulp off). Float-dense JSON parses about
  19–32% slower.
- **Breaking (Flutter):** `xybrid_flutter` now declares the platform minimums
  its precompiled libraries are built for: iOS 16.0 (was 13.0), macOS 14.0
  (was 10.15) and Android 9, API 28 (`minSdkVersion` was 21). An app that
  targets an older version used to build and could then fail to load the
  native library on an older device; now `pod install` rejects the plugin or
  the Android manifest merge fails. Raise the app's minimums: `minSdk = 28` in
  the app's Gradle `defaultConfig` (Flutter's default, `flutter.minSdkVersion`,
  is lower); `platform :ios, '16.0'` in `ios/Podfile` and an iOS Deployment
  Target of 16.0 for the Runner target; `platform :osx, '14.0'` in
  `macos/Podfile` and a macOS Deployment Target of 14.0. The libraries are
  unchanged. The Flutter README's macOS 13.3 was too low: the libraries'
  llama.cpp and whisper.cpp code is built for macOS 14.0.
- **Build tooling:** upgrade rules_rs to 0.2.0 and remove its local patch.
  llama.cpp remains pinned to v0.8.0.

### Fixed

- Text GGUFs whose `model_metadata.json` xybrid generates (a Hugging Face repo
  without one, `--model-file`, `fromModelFile`, `xybrid init`) now run with
  the model's native context capped at 4,096 tokens, as generated vision GGUF
  metadata already did. The generated file used the native context, and
  llama.cpp reserves the KV cache for all of it at load: LFM3 1.7B (262,144
  tokens) reserved about 5.9 GB of f16 KV cache and now reserves about 92 MB;
  Qwen 3.5 0.8B went from about 3.2 GB to 50 MB. The native value is kept as
  `metadata.max_context_length`, and `metadata.context_length` records the
  context in use. A conversation that outgrows 4,096 tokens fails with
  "Input too long". To allow more, raise `execution_template.context_length`
  in the generated file (the `metadata` keys only describe it) and run the
  directory with `xybrid run --directory`: `xybrid run --model-file`
  regenerates the metadata on every run (see
  [`Gguf`](docs/sdk/MODEL_METADATA.md#gguf)). Files generated by earlier
  versions keep their native context until deleted, except under
  `xybrid run --model-file`, which regenerates them.
- llama.cpp raw-prompt generation (`generate_raw`, which tool-result
  continuations use) reported `finish_reason: "length"` for every answer, even
  one that ended on an end-of-generation token or a stop sequence. Every
  llama.cpp path now reports `stop` for those, and `length` only for an answer
  cut off unfinished, by the token budget or a failed decode. Codec TTS reads
  only the generated text and is unaffected. In chat and streaming generation,
  an empty stop sequence no longer erases the answer or suppresses the whole
  stream, and a partial stop trimmed off an answer the budget cut short no
  longer counts as `stop`.
- llama.cpp streaming always ends with the terminal token that carries
  `finish_reason` once any token was generated. When the text filter suppressed
  every delta, as for a reasoning model whose budget ran out mid-thought, the
  callback never received it.
- llama.cpp chat answers keep a final `e`. The cleanup that trims a partial
  chat-template marker off the end matched the start of `end_of_turn>`, so a
  grammar-constrained `true` came back as `tru` after the stream had shown
  `true`.
- llama.cpp output keeps characters the vocabulary splits across tokens. Each
  token's bytes were decoded on their own, so a character spread over several
  tokens vanished from the stream and from the final text: qwen3-0.6b returned
  `ok` for a grammar-constrained `🙂 ok`, and `本` for `日本語`. Text is now
  decoded across token boundaries. Bytes that cannot be UTF-8 become U+FFFD, and
  a character the budget cuts off midway is dropped from both.
- llama.cpp streaming emits the text ahead of a stop sequence that completes
  inside a token. With the stop `he` and the token `The`, the stream sent
  nothing while the final text was `T`. When two stops complete in one chunk,
  the stream now cuts at the earlier one, as the final text does.
- **llama.cpp backend:** LFM3 chat prompts render through the model's own chat
  template. llama.cpp's built-in matcher reads LFM3's template as plain ChatML
  and drops the thinking state every assistant turn opens with (`<think>` to
  reason, `<think></think>` to answer directly), so the model reasoned without
  an opening tag and sometimes answered a question nobody asked. The `reasoning`
  flag in the model metadata picks the state.
- **llama.cpp backend:** prompts rendered through a model's chat template now
  start with BOS when its vocabulary leaves BOS to the template (LFM3's
  GGUFs set `tokenizer.ggml.add_bos_token` to false), as llama.cpp's own chat
  path does. Vocabularies that add BOS themselves are unchanged.
- **llama.cpp backend:** reasoning models no longer get a doubled think block
  in tool-bearing prompts. The template render asked for thinking off, so
  templates such as Qwen 3.5's closed an empty think block that priming then
  reopened (`<think>\n\n</think>\n\n<think>\n`); it now asks for thinking on
  when the model's `reasoning` flag is set. gemma-4 still renders with
  thinking off.
- **Rust builds:** refresh the generated llama.cpp native manifest for the
  current wrapper, restoring matching prebuilt archives for external Cargo
  builds on supported targets.
- **Release preparation:** reject stale Flutter precompiled libraries after
  native inputs change, verify Apple libraries against their declared OS
  minimums, and check the draft XCFramework against the SwiftPM and React
  Native checksums before publishing. Documentation install pins now update
  with every version bump and are checked in CI.

## [0.16.0] - 2026-10-30

### Added

- **Android, React Native:** on-device speech with Phonon and Kitten TTS 2 in
  `ai.xybrid:xybrid-kotlin` and `@xybrid/react-native` on Android. The AAR's
  arm64-v8a library now links the zzz speech engine statically, so on Android
  arm64-v8a devices `phonon-31m-en` loads from the xybrid registry and a
  Kitten TTS 2 bundle loads from a local directory, through the existing model
  and run APIs (see [Phonon speech](docs/sdk/PHONON.md)). The armeabi-v7a and
  x86_64 libraries are built without the engine: there the registry does not
  serve `phonon-31m-en` and a Kitten bundle fails to load. On iOS the standard
  Swift package, Flutter plugin and React Native module are unchanged and have
  no speech engine, so the registry does not serve them `phonon-31m-en`; its
  `ios-arm64` entry serves only custom `tts-zzz` builds, whose speech linkage
  remains unqualified. The AAR also carries the
  engine's fourteen notice files (its runtime terms and the upstream licenses)
  under `assets/xybrid/zzz/`. Android merges library assets into the APK, so
  every app that ships the SDK carries them.

### Changed

- **llama.cpp:** update to [v0.8.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.8.0) (commit `8642541b255bfb5dc39cd351a178be09013a55d6`).

- **Breaking (Android, React Native):** `ai.xybrid:xybrid-kotlin` and
  `@xybrid/react-native` now require Android 10 (API 29); their `minSdk` was 24.
  The AAR's arm64-v8a natives are now built against API 29. An app with a lower
  `minSdk` fails the manifest merge at build time. Raise it to 29: `minSdk = 29`
  in the app's Gradle `defaultConfig`; with Expo, `android.minSdkVersion: 29`
  through `expo-build-properties` (or set the `android.minSdkVersion=29` gradle
  property from your own config plugin, since `expo prebuild` regenerates
  `android/`); in bare React Native, `minSdkVersion = 29` in the root
  `android/build.gradle` `ext` block. Flutter and Unity Android requirements are
  unchanged.

### Removed

- **Breaking (Rust):** the inert Android speech companion is removed: the
  `android-companion` Cargo feature on `xybrid-zzz-sys`, the
  `tts-zzz-android-companion` features on `xybrid-core`, `xybrid-sdk` and
  `xybrid-bolt`, the Bazel flag `--//:tts_zzz_android_companion` and the
  `//bindings/kotlin:xybrid_kotlin_zzz_aar` target. Crates that enable either
  feature must drop it. `xybrid_zzz_sys::UnavailableReason` drops its
  companion-only variants and keeps `UnsupportedCpu`, so code naming a removed
  variant must be updated. The removal does not affect custom static `tts-zzz`
  builds.

### Fixed

- Registry resolution sends the runtime Android API, Apple OS or GNU libc
  version and retains backend/OS compatibility refusal reasons. Rust registry
  responses expose the artifact's `min_os` floors; older registry responses
  remain readable.
- Flutter Android builds support Gradle 9 / AGP 9 and copy `libc++_shared.so`
  from the host app's selected NDK. Apple build logs no longer dump the environment.
- Custom speech builds accept a configurable Python 3.11+ interpreter through
  `XYBRID_ZZZ_PYTHON` and a per-target root in `XYBRID_ZZZ_PREBUILT_DIR`.
- Speech models fail during load when the runtime lacks a usable zzz backend,
  including when the model is cached. Flutter load failures throw
  `XybridException`, and native diagnostics retain their causes without an extra
  inference prefix.
- Rust builds with `asr-whispercpp` on hosts with libclang 22 or newer generate
  a usable `whisper_full_params` binding. The llama.cpp and whisper.cpp build
  scripts now use bindgen 0.72.1, which resolves forward-declared structs that
  older bindgen emitted as opaque placeholders.
- Unity iOS players import native symbols from the statically linked application
  (`__Internal`). The generated bindings previously tried to load `xybrid_bolt`
  as a dynamic library. The Unity Editor continues using its host's dynamic library,
  including when iOS is the selected build target.
- Unity iOS builds link Accelerate for the native archive's vDSP calls.
  The build hook also repairs framework metadata in already downloaded native
  bundles, preserving custom dependencies and the plugin GUID.

## [0.15.0] - 2026-10-26

### Changed

- **llama.cpp:** update to [v0.7.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.7.0) (commit `620d2225cc436ab0b001e3200e590e3b286ef9ab`).

### Fixed

- Windows Cargo builds from a Git checkout now use the prebuilt llama.cpp
  archives. The hashed source files retain LF line endings, so their hashes
  match the generated native manifest.

## [0.14.0] - 2026-10-25

### Changed

- Custom `tts-zzz` builds now pin engine `v0.1.0-rc.9`. Its
  `phonon-kitten-tts2` archives carry the engine's runtime terms and fourteen
  third-party notices, which the verifier checks byte for byte. The pins add
  static slices for iOS devices, the iOS arm64 simulator and Linux arm64.
  Standard prebuilt SDK packaging is unchanged and still omits zzz.
- **llama.cpp:** update to [v0.6.0](https://github.com/ggml-org/llama.cpp/releases/tag/v0.6.0) (commit `d81235049384534c167caea52b85a694f6103d14`).

### Fixed

- **Unity Android builds no longer fail on a duplicate `libc++_shared.so`.**
  When Unity's GameActivity packages its own copy, Gradle stopped at
  `mergeDebugNativeLibs` with "2 files found with path
  'lib/arm64-v8a/libc++_shared.so'" (seen with Unity 6000.6.4f1). The Unity
  Android library now links libc++ statically, and the Unity Android natives
  no longer include `libc++_shared.so`. That also removes two packaging
  faults: the x86_64 bundle shipped an arm64 `libc++_shared.so`, and the
  armeabi-v7a bundle shipped none although its library needs one. After an
  update, the copy earlier releases installed under
  `Assets/Xybrid/Plugins/Android/` is removed the next time the Android
  natives are downloaded.
- **The Unity README gives the real Android cache location.** Models live
  under `Application.persistentDataPath/xybrid`: the SDK is given its `models`
  subfolder and keeps runtime-ready files beside it in `extracted`.
- **The Unity docs no longer claim Intel Mac support.** The macOS native
  library is Apple Silicon (arm64) only; the README said Intel Macs ran it
  through Rosetta 2, which runs x86_64 code on Apple Silicon and not the
  reverse. The docs site's Unity page also listed Windows and Linux as planned
  and left out iOS and Android. Both now carry the same platform table, with
  the iOS 16 minimum and Unity's removal of Android x86_64 in Unity 6.5.

### Planned

- **Multimodal KV-prefix reuse**: the per-frame prefill cost lever for live vision — **deferred** from 0.2.0, not yet implemented.

---

## [0.13.1] - 2026-10-22

Custom `tts-zzz` builds use the Phonon + Kitten TTS 2-only engine profile;
the published Rust sys crate can verify that engine without a source checkout.
No API changes. Standard prebuilt SDK packaging is unchanged.

### Changed

- Custom `tts-zzz` builds now pin engine `v0.1.0-rc.8`'s
  `phonon-kitten-tts2` profile: only Phonon and Kitten TTS 2, with the
  existing `zzz_embed` ABI. Other engine models and APIs are excluded.
  Standard prebuilt SDK packaging is unchanged.

### Fixed

- The published `xybrid-zzz-sys` crate includes its verifier and uses its
  packaged manifest, so an enabled build can verify a privately staged
  engine without the xybrid source workspace.

---

## [0.13.0] - 2026-10-21

Gradium's public Phonon checkpoint, `phonon-31m-en` (Apache-2.0), runs through
the opt-in `tts-zzz` backend on zzz engine `v0.1.0-rc.7`. Standard prebuilt SDK
packaging is unchanged.

### Added

- **Phonon `phonon-31m-en` through the opt-in `tts-zzz` backend.** Gradium's
  public English checkpoint (Apache-2.0) loads as one converted GGUF with the
  existing `ZzzPhonon` template and audio APIs. It carries 38 voices:
  `default`, used when no voice is set, plus the 37 English voices of the
  `gradium/phonon-voices` catalog. Its default temperature is 0.3 and it
  speaks English at 24 kHz mono. The two earlier private Phonon previews
  still load. See [Phonon speech](docs/sdk/PHONON.md).
- **`zzz-phonon-31m` registry backend.** Every `tts-zzz` build reports it,
  and `resolve` sends it in its `&backends=` query even when telemetry is
  opted out, so the registry can serve `phonon-31m-en` only to builds whose
  engine loads it. 0.12.0 builds report `tts-zzz` but cannot load that model.

### Changed

- **zzz engine pin bumped to `v0.1.0-rc.7`**, the first engine release that
  loads `phonon-31m-en`; `v0.1.0-rc.6` rejects it. The engine's C ABI is
  unchanged, so the SDK exposes no new Phonon options.

---

## [0.12.0] - 2026-10-20

Phonon joins Kitten behind the opt-in `tts-zzz` feature for custom native
builds. Both use the existing audio APIs; standard prebuilt SDK packaging
is unchanged. This release also adds Rust choice scoring and EmbeddingGemma 2
text embeddings, and keeps embedding sessions resident between calls.

Rust consumers must update exhaustive matches for the new template, envelope
and output variants, and `Tokenize` struct literals. Existing bundle metadata
and foreign binding APIs remain compatible; choice scorers remain Rust-only.

### Added

- **Phonon speech through the opt-in `tts-zzz` backend.** Load a single GGUF
  with the `ZzzPhonon` execution template, then use the existing batch and
  audio-streaming APIs, including async calls, cancellation and resource-abort
  controls. Voice, language, temperature and seed overrides travel through
  existing request options. Omitted voices and temperature `0` select the
  bundle defaults. Sessions remain resident and reusable after cancellation
  or returned errors. The combined engine archive also preserves Kitten TTS 2;
  standard prebuilt SDK artifacts continue to require a custom `tts-zzz` build
  for either model.

- **Choice scoring in the Rust SDK.** A `ChoiceScorer` model scores a closed
  list of candidates against one context: build the input with
  `Envelope::choice_request` and call `run`, `run_with_options` or
  `run_async`. `InferenceResult::choice_scores()` returns one raw logit and
  one softmax score per candidate, the caller's choices first, then the
  scorer's fixed ones. The first kind of scorer is `OnnxByteOptionScorer`, an
  ONNX model over UTF-8 byte ids; CUA-S1-FORMS matches its PyTorch reference
  through the SDK within 2e-5 in logits. The executor checks the model against
  its spec once and keeps that session for later runs, and `warmup()` scores a
  synthetic request. Telemetry reports the decision task, the backend and the
  number of candidates, never ids, texts or scores. When ONNX Runtime fails a
  scorer run, its message is withheld from the error, and so is the shape of a
  wrong-shaped output, which a model can derive from the request. Scorer
  sessions and runs set ONNX Runtime's own log level to fatal, so ONNX Runtime
  logs nothing below fatal for them, such as that message or a warning that
  quotes what the request produced. Its process-wide logger is not covered; by
  default it follows `ORT_LOG`. The language bindings still refuse to load a
  scorer.
- **`xybrid run --choice` scores candidates from the CLI.** Pass the context as
  `--input-text` and each candidate as `--choice ID=TEXT` (repeatable) to a
  choice scorer from `--directory`, `--model`, `--bundle` or `--huggingface`.
  The CLI prints every candidate's score and raw logit in the order offered,
  the scorer's fixed choices last, marks the best one and prints the margin;
  `--output` saves the scores as JSON. A scorer given no `--choice` scores its
  fixed choices. Requests are checked before the model runs, also by
  `--dry-run`, and the refusals number candidates from 0 without quoting ids
  or texts. Other models refuse `--choice`; a scorer refuses `--input-audio`,
  `--input-image`, `--voice` and `--max-tokens`; and `xybrid repl` and
  `--speculative-cloud` refuse a scorer.
- **EmbeddingGemma 2 runs as a local text-embedding model.** Google's open
  (Apache 2.0) embedding model returns 768-dimensional unit vectors for text
  in over 100 languages and for code. Its ONNX export also declares image,
  video and audio inputs, which the token-ID path now gives zero rows, so the
  text model runs alone. On the q4 export the vectors match the model's own
  `sentence_embedding` output to a cosine of at least 0.9999. The
  `embeddinggemma-2` test fixture shows the metadata; callers prefix queries
  with `task: search result | query: ` and documents with
  `title: none | text: `. Image, video and audio input are not supported yet.
- **`Tokenize` can add the tokenizer's special tokens.** With
  `add_special_tokens: true`, the text is wrapped in the special tokens the
  tokenizer's post-processor defines (`<bos>`/`<eos>`, `[CLS]`/`[SEP]`), and
  truncation to `max_length` keeps the closing ones. Without them,
  EmbeddingGemma 2's vectors dropped as low as a cosine of 0.61 against the
  correct ones. The default stays `false`, so existing models are unchanged.
- **An `L2Normalize` postprocessing step** scales embeddings to unit length.
  Put it after `MeanPool` for models whose sentence-transformers pipeline
  ends in `Normalize`.

### Changed

- **Rust:** `ExecutionTemplate` gains `ZzzPhonon`; exhaustive matches need
  an additional arm. Existing Kitten bundle metadata remains compatible.

- **Embedding models keep their ONNX session between calls.** The token-ID
  (BERT-style) path built a new session on every call and dropped it: 44 of
  about 52 ms for a MiniLM embedding on an M4 Max, against 2 ms of
  inference. It now keeps one session per loaded model, as TTS already did,
  and `warmup()` builds it ahead of the first real call.
- **Breaking (Rust):** `PreprocessingStep::Tokenize` gains an
  `add_special_tokens` field and `PostprocessingStep` gains an `L2Normalize`
  variant, so struct literals and exhaustive matches need updating. Existing
  `model_metadata.json` files are unaffected.
- **Breaking (Rust):** choice requests have a typed place in the API.
  `EnvelopeKind` gains `ChoiceRequest` (a sealed `ChoiceRequest`: one context
  and the caller's choices) and `ChoiceScores`, `ExecutionTemplate` gains
  `ChoiceScorer`, and the SDK's `OutputType` gains `ChoiceScores`, so
  exhaustive matches over these enums need new arms. Existing envelopes keep
  their binary encoding. A `ChoiceScorer` model accepts only a choice request,
  and only through `run`, `run_with_options` or `run_async`. Every other entry
  point and every other model refuse choice requests and choice scores,
  including inside a multi-part message, conversation history or a pipeline,
  before any backend or cloud call. The bindings refuse to load a choice
  scorer, and an invalid scorer spec fails the load with `MetadataInvalid`.

---

## [0.11.0] - 2026-10-06

The browser SDK now runs Xybrid's own Rust llama.cpp path compiled to
WebAssembly, replacing the LiteRT preview, and ships with each GitHub Release.
Speculative loads ask the registry before serving from the cloud, early stops
in llama.cpp runs report as stops, and every SDK reports its own name to the
registry and telemetry. Unity on Android can load models.

This release breaks the `@xybrid/web` preview API (`XybridModel` and LiteRT
models are gone) and renames two `xybrid-ffi-facade` conversions in Rust. The
foreign binding APIs are unchanged.

### Added

- **The browser SDK runs GGUF models through Xybrid's Rust runtime.**
  `@xybrid/web` compiles the existing `xybrid-llama` wrappers and the pinned
  llama.cpp to WebAssembly, with a CPU/WASM SIMD build and an experimental
  WebGPU build that needs `shader-f16`. `XybridLlm` loads a GGUF from a URL,
  the registry or Hugging Face with integrity checks, streams tokens in a
  worker, cancels generation, enforces the context limit and reports memory
  and speed. The gzipped runtime is about 1.1 MiB (CPU) or 1.5 MiB (WebGPU),
  plus the model. CI builds both runtimes and runs real GGUF generation in
  Chromium; WebGPU generation has not been verified on GPU hardware yet.
- **ONNX choice-scoring primitives in `xybrid-core`.** `OnnxChoiceScorer`
  scores a closed list of candidates against one context without generating
  text, from a `ChoiceScorerSpec`. It matches the PyTorch reference for the
  CUA-S1-FORMS fixtures within 2e-5 in logits on macOS and Linux. No SDK entry
  point runs a scorer yet.
- **Per-sequence state snapshots in `xybrid-llama`.**
  `LlamaContext::state_seq_save` and `state_seq_restore` copy a sequence's
  KV cache and recurrent state out and back in, through three new
  `llama_state_seq_*_c` shim functions. This makes prefix reuse possible on
  recurrent and hybrid models such as LFM2, where `kv_cache_seq_rm` cannot
  truncate: prefill a shared system prompt once, then restore it before each
  request. Snapshots are opaque (`LlamaSeqSnapshot`) and only restore into
  the context that saved them, because llama.cpp does not validate the bytes
  and can abort on bad ones. A `seq_id` the context does not hold, or a
  failed restore, returns an error, and a failed restore leaves the sequence
  empty. `xybrid-core` does not use it yet.
- **Kitten TTS 2 via the pinned zzz engine (`tts-zzz`).** `xybrid-zzz-sys`
  carries hand-written ABI-1 FFI for the prebuilt `libzzz_embed.a` and
  statically links the privately staged pinned slice through
  `tools/scripts/zzz_pull.py` verification — the crate never compiles zzz;
  an enabled build fails on unsupported targets or unverified slices. The
  safe surface (`KittenSession`, streaming audio callback, typed errors)
  plugs into `xybrid-core` as the `ZzzEmbed` execution template (four asset
  paths: language and decoder GGUFs plus both voice JSONs), executed by a
  new `zzz` runtime that synthesizes text to WAV envelopes with the
  engine's 24 kHz mono output. Feature-gated off every platform preset
  until native CI fetches the pinned slices. Model weights and voices stay
  separate files. Raw archives, receipts and staging remain private.
- **Web SDK release packaging.** Releases include `@xybrid/web` as an npm
  archive with its ESM client, declarations, worker, CPU/WASM SIMD and
  experimental WebGPU runtimes. Preparation checks the actual archive in an
  isolated consumer and Chromium; npm publication stages that same artifact
  for approval, using `next` for prereleases.
- **Daily llama.cpp stable-release intake (POC).** Official upstream releases
  produce reviewed dependency-update PRs, with real grammar and vision tests.
  Once validation and the refreshed native manifest are ready, automation
  prepares a release branch for the existing reviewed release pipeline.
- **`XybridModel::is_speculative`** reports whether a load served the model
  from the cloud while it downloaded. It stays `true` once the download lands;
  `is_cloud_serving` reports whether the cloud still answers.

### Changed

- **Breaking (`@xybrid/web`):** the LiteRT runtime and the tensor
  `XybridModel` API are removed. Use `XybridLlm` with GGUF models and `Gguf`
  metadata instead of `.litertlm` / `LiteRtLm`. `wasmPath` now defaults to
  `/xybrid/runtime`. Registry and Hugging Face loading, streaming, generation
  options, load cancellation and typed errors keep their shape.
- **A speculative load asks the registry before serving from the cloud.**
  When speculation is on and the model is not cached, the load now resolves
  the model first and serves it from the gateway only if the registry
  describes a chat model: a GGUF or vision-language variant served as a direct
  download. Every other model downloads and loads as if speculation were off.
  Before, every uncached registry model was speculated, so speech and TTS
  models had their requests sent to the gateway as chat. Models packaged as
  `.xyb` bundles are no longer speculated either; on today's registry that is
  `qwen3.5-0.8b` and `qwen3.5-2b`.

  The check costs one registry request before the load returns; the download
  reuses its answer. An uncached speculative load now fails when the registry
  is unreachable, instead of returning a model whose download then fails.
  Cached models still load offline without a registry request.
  `will_speculate` (`willSpeculate` in the bindings) still reads only the local
  cache, so it can return `true` for a model the load then declines to
  speculate. The loaded model's `is_speculative` (Rust) or `isCloudServing`
  (bindings) tells.
- **The bindings never report success with the output missing.** A run,
  pipeline run or stream whose output a binding has no field for now fails with
  `UnsupportedModelCapability` (code 20) on Kotlin, Swift, C# and Python, and
  with an `Unsupported model capability:` error on Dart. Before, Dart returned
  `success: true` with every payload field empty, and the other bindings
  replaced a raw pixel image with the text `[raw image]`. No shipped model
  produces such an output, so existing results are unchanged.
- **Breaking (Rust):** in `xybrid-ffi-facade`, `Envelope::from_sdk` and
  `InferenceResult::from_sdk` are now `Envelope::try_from_sdk` and
  `InferenceResult::try_from_sdk`, returning `Result`. The foreign APIs are
  unchanged.

### Fixed

- **KittenTTS no longer returns its phoneme durations instead of speech.**
  KittenTTS 0.8 models (nano, micro and mini) return per-phoneme durations
  next to the waveform, and synthesis used whichever output came first. In
  about four runs out of ten, "Hello world" came back as 15 samples, under a
  millisecond of sound, and the run still succeeded. Short, long and streamed
  text were all affected. Synthesis now uses the output named `waveform` (or
  `audio`); a TTS model with several outputs and neither name fails with an
  error instead of guessing. Kokoro has a single output and was not affected.
- **Stopping a llama.cpp run on one of its first tokens no longer reports a
  native failure.** When memory or thermal pressure, a cancel, or an
  `on_token` error stopped generation on one of the first four tokens (five
  for vision models), the run failed with an unrelated error such as
  `Generation failed with error code -2 (sampler chain creation failed)`.
  Cloud fallback therefore never reached the cloud, and a cancel did not read
  as a cancel. Those stops now behave as they do later in the run.
- **Dart streams no longer drop an error that follows the final token.**
  `runStreaming` and `runStreamingWithFallback` ignored any error that arrived
  after the final token, so a run that failed once generation stopped looked
  like a successful stop. They now end the stream with the error token, as
  `runStreamingWithContext` already did.
- **`xybrid run` and `xybrid repl` with `--speculative-cloud` handle a model
  that loads locally.** `run` saved only streamed text, so a TTS model's
  `--output` came out empty; it now prints and saves the audio as WAV, as
  plain `run` does. The REPL failed every turn on a model that is not a chat
  model and now runs it like any registry model. Both show a download bar while
  such a model downloads, and report whether the load speculated even when the
  download finishes at once.
- **Registry requests and telemetry name the SDK that sent them.** Several
  paths reported the fallback `rust` instead:
  - Python always did: the SDK rejected the name `python`. It is accepted now
    and registered on `import xybrid`, so `xybrid.init()` stays optional.
  - Flutter did on iOS, macOS, Linux and Windows unless an API key was set,
    because `Xybrid.init` reached no registering call there.
    `XybridRustLib.init()` now registers `flutter` on every platform.
  - Swift and Unity did whenever an app skipped `Xybrid.initialize()` or
    `XybridClient.Initialize()`, including through the generated constructors.
    The native library now reports `swift` on Apple platforms and `kotlin` on
    Android until an SDK registers its own name, and Unity registers from the
    static constructors of the generated types.
  - The `xybrid` CLI now reports `cli` instead of `rust`.
  - The browser SDK (`@xybrid/web`) sent no header at all; it now sends
    `binding=web` with its version.

  A test now fails if a binding registers a name the SDK would reject.
- **Unity on Android can load models.** Android has no default model cache
  folder, and the Unity SDK never set one, so every registry and bundle load
  failed. It now uses `Application.persistentDataPath/xybrid/models`, unless
  the app sets its own folder first.
- **`init_sdk_cache_dir` keeps its first folder entirely.** A later call left
  the folder alone but still pointed `HF_HOME` and related variables at its
  own path.

### Deprecated

- **`SdkConfig::with_binding()` and `SdkConfig::binding()`.** No API reads a
  config's binding, so they never changed what requests report. Use
  `xybrid_sdk::set_binding` or `xybrid_sdk::init().binding()`.

---

## [0.10.1] - 2026-09-27

### Fixed

- **Readable llama.cpp output on the iOS Simulator.** Simulator builds now run
  llama.cpp inference on the CPU. This fixes the invalid special-token output
  observed in fresh Expo and bare React Native apps with 0.10.0. Physical iOS
  devices continue to use Metal. The fix was verified with local XCFramework
  builds in both Expo and bare React Native apps on an iPhone 17 Pro simulator.

---

## [0.10.0] - 2026-09-26

This is the stable release of the React Native, model-cache, pipeline, live
speech and download-progress work in 0.10.0-rc1. See the release-candidate
entry below for the full SDK changes.

### Fixed

- **A download survives losing the network for a while.** Once bytes have
  arrived, "network unreachable" errors no longer count against the retry
  budget: the download waits up to two minutes for the connection to return,
  then resumes. Before, every retry failed on the DNS lookup at once and the
  budget ran out about seven seconds into an outage (caught cutting a Pixel 8's
  Wi-Fi for 10 seconds mid-download). A download that starts offline still
  fails fast.

### Known issues

- In fresh Expo and bare React Native apps, the published rc1 built and loaded
  a local model on the iOS Simulator, but inference returned invalid special
  tokens. This was reproduced on an iPhone 17 Pro simulator running iOS 26.5;
  inference on a physical iPhone was not tested.

---

## [0.10.0-rc1] - 2026-09-25

React Native becomes a first-class SDK: it runs on iOS, covers the whole SDK
surface and publishes to npm as `@xybrid/react-native`. Every binding gains
model-cache management, pipelines that return each stage's output, live speech
recognition and download progress in bytes; downloads survive slow links;
Android runs llama.cpp with the fastest CPU instructions each phone has; and
the shipped SDKs report their real version.

This release changes a few Rust signatures (`pipeline::StageTiming` gains a
public `output` field; `ModelLoader::load_with_progress` and
`RegistryClient::fetch` / `fetch_extracted` take a `DownloadStatus` callback)
and adds a `Cancelled` download state that exhaustive `switch` / `when` /
`match` statements in the bindings must handle.

### Added

- **React Native catches up with the other SDKs, and runs on iOS.** The iOS
  half of `@xybrid/react-native` never compiled against the SDK it bundles, and
  its method selectors did not match the ones React Native's code generator
  dispatches by — so every call would have crashed. Both are fixed, and the
  package now covers the whole SDK surface: API-key initialization (cloud
  fallback, speculative cloud, telemetry), a stop button through the standard
  `AbortSignal`, conversation context, tool calling, image input, model
  introspection, pipelines, live ASR sessions, background downloads with
  progress, cache management and memory release. Android became a real
  TurboModule and no longer frees native objects that an in-flight call is
  still using. Registry requests and telemetry identify it as `react-native`
  (the SDK now accepts that binding name) instead of the Swift or Kotlin SDK
  underneath. Verified end to end on a Pixel 8 and the iOS Simulator.
- **React Native can no longer silently fall behind.** A test reads every
  export of `xybrid-bolt` and fails until each new function, field or error is
  wired into React Native (or excluded with a reason); another checks the iOS
  selectors against the spec on any machine; CI now builds the example app for
  the iOS Simulator (#589) as well as Android.
- **React Native is ready to publish.** `pod install` fetches the iOS core from
  the GitHub Release and checks the checksum the release pins, so the npm
  package stays around 120 KiB; `release-publish.yml` gains an npm job
  (trusted publishing, provenance), off until the maintainer enables it — see
  `bindings/react-native/RELEASING.md`.

- **Applications can manage model storage from every binding.** Swift, Kotlin,
  Python, Unity C#, and Dart now expose aggregate cache status, physical entry
  details, preferred paths, ready-model IDs, per-model deletion, and full cache
  clearing. Lookups and per-model deletion validate identifiers
  before constructing paths and removes registry, extraction, direct Hugging
  Face, and owned Hub-cache data without touching sibling models (#505).
  Ready counts exclude incomplete extractions. Dart cache operations run off
  the UI isolate, and Swift and Kotlin pair each call with an `…Async` twin.
- **Multi-stage pipelines on Swift, Kotlin and Unity.** Those SDKs had no
  pipelines at all — only Flutter and Rust did. `XybridPipeline` (`Pipeline`
  on Unity) loads from YAML, a file or a bundle, lists its stages and runs
  them; Swift and Kotlin add async conveniences (#502).
- **A pipeline run returns every stage's output, not only the last one.** An
  `ASR -> LLM -> TTS` run now exposes the transcript and the reply alongside
  the audio: `result.stage("asr")?.text`. Each stage carries its own latency,
  where it ran, and generation metrics for a language-model stage. In Rust,
  `StageTiming` gains an `output` envelope. Flutter still returns the final
  stage only.

- **Live ASR on Swift, Kotlin and Unity.** Those SDKs could transcribe a
  finished buffer but had no live-capture surface at all — only Flutter did.
  `model.stream(config)` now opens a session: feed microphone PCM in, read
  partial transcripts out of a pushed stream (`AsyncStream` on Swift, `Flow`
  on Kotlin, `IAsyncEnumerable` on C#, an iterable on Python), then `flush()`
  for the full transcript or `cancel()` to discard. Voice-activity chunking is
  configurable, and audio is PCM float32 mono 16 kHz.

- **Download progress with bytes, on every surface.** `DownloadStatus` now
  carries `downloaded_bytes` and `total_bytes` alongside the fraction, so apps
  can render megabytes, speed and time remaining instead of a bare percentage.
  The fraction is aggregated across *all* of a model's artifacts, never moves
  backwards, and reaches 1.0 only once the model is actually ready.
- **A download handle, separate from loading.** `ModelLoader::start_download()`
  (Rust), `XybridDownload` (Swift / Kotlin / C# / Python) and
  `ModelLoader.download()` / `StartDownload()` start the transfer in the
  background and hand back something to watch — which the blocking `load` call
  never gave the native bindings. The later `load` hits the cache and returns
  at once.
- **Pushed progress streams on the native bindings.** Built on BoltFFI 0.30's
  stream primitive, so `download.progress()` is an `AsyncStream` in Swift, a
  `Flow` in Kotlin, an `IAsyncEnumerable` in C# and an iterable in Python.
  `XybridModel.download_progress()` is the same stream for a speculative load
  (issue #504). Flutter keeps `loadWithProgress()` / `downloadProgress()`,
  whose events gain the new byte fields.
- **Cancellable downloads.** `cancel()` stops a transfer within one chunk read
  and discards the partial file; the status moves to a new `Cancelled` state.

### Fixed

- **Shipped SDKs report their real version.** The iOS XCFramework, the Android
  AAR, the CLI and Flutter's precompiled Android library are built with Bazel,
  which filled the SDK's compiled-in version with `0.0.0` — so `version()`,
  every registry request and every telemetry event said `0.0.0`. Bazel now
  reads the version from `Cargo.toml`, like Cargo does.
- **Multi-file models no longer reset the progress bar.** A vision model plus
  its projector ran 0→1 once per file; progress is now scaled against the
  summed size of every artifact, so finishing the first file reads its real
  share. The speculative path no longer parks at 99.99% from the second file on.
- **A retry no longer rewinds the bar.** The reported byte count is a
  high-water mark, so when a retry has to restart a file the bar stalls through
  the re-transfer instead of snapping back to 0.
- **Progress updates are throttled** to roughly ten a second instead of one per
  8 KiB chunk (~130,000 events per GB previously pushed across the FFI boundary).
- **Hugging Face downloads report real bytes.** Progress there remains
  file-count based (the Hub gives no sizes up front, so `total_bytes` is null),
  but `downloaded_bytes` is now exact.
- **Large models download on slow links.** A 5-minute limit covered the whole
  transfer, so a model bigger than five minutes of the link's bandwidth could
  never finish (229 MB needs about 6 Mbit/s), and each of the three attempts
  restarted at byte 0. The limit is now a 30-second stall timeout: a slow link
  takes as long as it needs, a silent connection is dropped quickly, and a
  retry resumes from the partial file. A resumed range must carry the original
  file's `ETag` (Hugging Face's CDN ignores `If-Range`), or the download starts
  over rather than splicing two versions. Only attempts that add no bytes count
  against the retry budget.
- **Progress for models with no declared size.** A single-file model whose
  registry entry has `size_bytes = 0` (such as `lfm2.5-350m`) sat at 0% until
  the end. The server's announced size now fills in the total, and also
  replaces a stale registry size.
- **A progress frame at 0 bytes as the transfer starts**, so an app can tell a
  download that is connecting from one that is stuck.
- **Flutter: native logs on iOS without an API key.** Logging started only from
  `initSdkCacheDir` (Android-only in `Xybrid.init`), `setApiKey` or telemetry
  setup; it now starts inside `Xybrid.init` on every platform.
- **Flutter: a panic no longer looks like success.** A panic on a load or
  streaming worker thread closed the Dart stream with no event; it now arrives
  as the stream's `Error` event.
- **`fetch_extracted` resolves once**, not twice, for bundle models.
- Pipeline stages are now named by their YAML `id:` rather than the model ID,
  so per-stage latencies and results match `stageNames()` (#502). Telemetry
  stage names change the same way.

### Changed

- **Android (Kotlin, React Native) uses the fastest CPU instructions each phone
  has.** The arm64 AAR used to run llama.cpp and whisper.cpp on plain Armv8.0
  code on every device. It now ships llama.cpp's CPU variants and picks the best
  one the device supports when the SDK loads — dot-product and fp16 on
  Cortex-A55/A75 and later, int8 matrix multiply on Armv9-era cores, the old
  baseline everywhere else. In the app on a Pixel 8 with LFM2.5-230M, prompt
  processing goes from about 210 to about 600 tokens/s, generation from about
  41 to 65 tokens/s, and speech recognition gets about 15% faster. The arm64
  native libraries grow by about 4 MB.
- **Breaking (Rust):** `pipeline::StageTiming` has a new public `output`
  field, so code that builds one with a struct literal must set it.
- **Breaking (Rust):** `ModelLoader::load_with_progress`,
  `RegistryClient::fetch` and `RegistryClient::fetch_extracted` take a
  `Fn(DownloadStatus)` callback instead of `Fn(f32)`. Read `status.progress`
  for the old value.
- **Breaking (bindings):** `DownloadState` gained a `Cancelled` variant, which
  affects exhaustive `switch` / `when` statements over it.
- `xybrid fetch`, `run`, `bundle` and the REPL drive their progress bars from
  the reported byte counts rather than back-computing them from the fraction,
  so a multi-file model's bar is correctly sized.
- `tokenizers` 0.22.2 → 0.23.2. Token ids and decoded text are unchanged.
  Encoding a MiniLM input past its 128-token truncation is ~24% faster;
  loading a `tokenizer.json` and short encodes move by 3% or less.
- Text models (the `Tokenize` step) and ONNX Whisper decoding (the
  `WhisperDecode` step) parse `tokenizer.json` once per loaded model instead
  of on every run. One all-MiniLM-L6-v2 embedding drops from ~43 ms to ~35 ms
  on an M4 Max; the Whisper decode step from ~28 ms to a few microseconds.
  A `tokenizer.json` replaced on disk is picked up on the next run.

---

## [0.9.0] - 2026-09-20

Policy-routed hybrid inference lands: a pipeline stage can carry a local GGUF
model and an OpenAI-compatible cloud leg at the same time, and a compiled policy
bundle decides which leg serves each request. Binding downloads also get
substantially smaller and, for the first time, visible in the build log.

This release changes a few Rust orchestration signatures (`Orchestrator::with_engines`
is removed, `Orchestrator::with_all` no longer takes policy/routing engines, and
`PolicyRule.action` is now a `PolicyAction`). The Swift, Kotlin and Unity SDKs gain
model-release controls; Flutter, React Native and Python are unchanged.

### Added

- **Policy DSL and cloud preference.** Bundles are compiled at load time and
  support `input.kind`, `input.text` (`contains` / `matches` / `==` / `!=`),
  `input.text_len`, `metrics.battery_level`, `metrics.cpu_pct`,
  `metrics.memory_pressure`, `metrics.thermal_state` and bare `true` / `false`;
  actions are `allow`, `deny`, `route_cloud` (alias `prefer_cloud`) and
  `redact`, plus `deny_cloud_if` / `route_cloud_if` shorthand lists. Invalid
  rules are rejected at load and a failed reload keeps the previous bundle.
- **Hybrid stages in `xybrid run`.** `target: auto` with a `provider` resolves
  the local bundle *and* keeps the cloud leg; `cloud_model` names the model
  sent to the provider; shared `system_prompt` / `temperature` / `max_tokens`
  / `top_p` apply to both legs with the same precedence (input metadata, then
  YAML, then template defaults). Unknown targets or providers are errors.
- **OpenAI-compatible direct providers and DeepSeek thinking mode.**
  `backend: direct` for OpenAI, DeepSeek, OpenRouter and Custom uses the
  gateway transport at the provider's documented base URL with
  `$<PROVIDER>_API_KEY`; `thinking: enabled|disabled` is a typed request
  option serialized as DeepSeek's `"thinking": {"type": ...}`. Batch and SSE
  share one request-body builder.
- **`Backend` in CLI results** (`template-executor` vs
  `cloud:<provider>:gateway`) and `StageExecutionResult.adapter`, so a routing
  label can be checked against what actually ran.
- `OrchestrationAuthority::resolve_stage` and `load_policies`,
  `StageResolution`, `PolicyAction`, `PolicyRoute`, `ThinkingMode`,
  `CompletionRequest::with_thinking`, `MockRuntimeAdapter::with_name` /
  `captured_inputs`.
- Primary example `crates/xybrid-cli/examples/hybrid-platform.yaml` uses a
  Xybrid API key and platform-held provider credentials. The separate
  `hybrid-deepseek.yaml` example supports direct-provider testing. Both use
  policies under `crates/xybrid-cli/examples/policies/`, alongside the
  `test-policy-routing` workflow that drives the real binary through a policy
  with a real local model and a local fake DeepSeek endpoint.
- **Model-release controls on Swift, Kotlin and Unity.** `releaseMemory()`,
  `setAutoRelease(_:)` and `isAutoReleaseEnabled` (Kotlin: `@JvmStatic` members on
  `object Xybrid`, `releaseMemory` returning `Int` so the Java name is not mangled;
  Unity: `ReleaseMemory()`, `SetAutoRelease(bool)`, `IsAutoReleaseEnabled` on
  `XybridClient`). These were exported by `xybrid-bolt` and reachable from Flutter,
  but missing from every other hand-written wrapper.

### Changed

- **Apple: smaller `XybridFFI.xcframework`.** The Swift package's binary target is now
  built with fat LTO (`--config=rust-lto`, shared with the Flutter precompile lane), so
  each slice carries only the Rust code reachable from the exported FFI functions.
  Measured: release zip 99.9 MB -> 63.6 MB; device slice 176 MB -> 117 MB, simulator
  slice 171 MB -> 111 MB. All 91 functions declared in `xybrid-bolt.h` remain exported.
  PR CI builds the XCFramework with the same config, so the Swift wrapper is compiled
  and unit-tested against exactly what ships.
- **Flutter: precompiled binaries are downloaded gzip-compressed.** The release lane
  publishes every native library as-is and as `<asset>.gz`, each with its own ed25519
  signature; cargokit prefers the compressed form, verifies it *before* decompressing,
  and falls back to the uncompressed asset if the compressed one is missing (older
  releases) or fails verification. Measured: iOS static library 119.2 MB -> 33.6 MB,
  Android arm64 26.9 MB -> 9.5 MB; verify + unpack costs 0.6 s. The shared cache stores
  the compressed form, so it shrinks by the same factor. `verify-binaries` also checks
  that each compressed asset decodes to its uncompressed twin. A publisher re-run over a
  partial release derives the missing assets from the already-published, signature-
  verified binary instead of this run's rebuild, deletes unusable orphans (a binary
  without its signature), and never signs bytes it cannot verify.
- **Flutter: precompiled binaries are cached per machine, not per app.** cargokit
  keeps verified downloads in `~/.xybrid/cache/precompiled/<crate-hash>/`, so
  `flutter clean` and new projects copy the native library locally instead of
  downloading it again. Each reuse re-verifies the ed25519 signature against the
  package's pinned key; a corrupted or swapped entry is deleted and re-downloaded.
  Entries unused for 90 days are pruned. `XYBRID_PRECOMPILED_CACHE_DIR` relocates
  the cache (e.g. a CI-persisted path) or, set empty, disables it. Downloads into
  the app's build directory are now written atomically.
- **Flutter: precompiled-binary downloads are visible in the build log.**
  cargokit now logs at INFO which native library it downloads, its size, and
  the source URL, then progress every 10 s and a size/time/throughput summary;
  each target also reports whether its binary was downloaded or reused from
  cache. Previously all of this was FINE-level, so a first build that fetched a
  ~180 MB static library was silent for minutes and read as a Rust compile.
- **Smaller Flutter precompiled natives.** The `release/v*` precompile lane now
  builds the Flutter staticlib/cdylib with fat LTO (`--config=flutter-precompile`).
  Measured on the darwin staticlib: macOS 175 MB -> 112 MB, iOS 181 MB -> 119 MB;
  the Rust objects shrink 79 MB -> 25 MB, the remainder is the bundled ONNX Runtime.
  Cuts the first-build download and `-force_load` link for pub.dev consumers.
- **Policy is a dispatch invariant.** Every stage decision evaluates the
  policy once against the actual input and one device snapshot; a denial (or
  a required transform) restricts the target to the device ahead of explicit
  `cloud` / `server` targets, model availability, hysteresis, reliability
  history, device stress and remote advice, and is re-applied immediately
  before dispatch. A denied stage with no usable local leg fails locally
  instead of running on cloud. `RemoteAuthority` consults advice only for
  decisions the policy, an explicit target, availability or a policy
  preference did not already settle, and never for a denied input.
- **Credentials are scoped to the destination.** An explicit `api_key`
  (literal or `$ENV`) always wins and never falls through; the Xybrid platform
  key is sent only to the configured platform gateway origin (exact
  scheme/host/port); a provider key only to that provider's origin; any other
  endpoint — including a self-hosted gateway reached via `gateway_url` — is
  anonymous unless `api_key` is set. Point the platform at such a gateway with
  `init().gateway_url(..)` / `set_gateway_url`, `XYBRID_GATEWAY_URL` or
  `set_platform_url` to keep the platform key flowing.
- **The executor dispatches on the routing target**, not on the presence of a
  provider. A hybrid stage routed local whose bundle is missing or invalid
  errors instead of falling back to another adapter or to cloud; local
  fallback never selects the cloud adapter and vice versa.
- `--dry-run` decides the first stage through the same authority (and honours
  `--policy`) at the current device snapshot; later stages print UNKNOWN
  instead of fabricated outputs.
- `Orchestrator::with_engines` removed; `Orchestrator::with_all` no longer
  takes policy/routing engines; `PolicyRule.action` is a `PolicyAction`;
  `PolicyResult` gains `route`; `CompletionRequest` gains `thinking`.
- The SDK streaming fast path makes one `resolve_stage` decision (one policy
  evaluation, one resource snapshot) instead of separate policy and target
  calls.
- **BoltFFI 0.29.3 -> 0.30.1**, with `--deny-skipped` wired into all four binding
  generators so a dropped declaration fails the build instead of shipping a quietly
  smaller surface. The Kotlin bindings gain KDoc (0.30 pipes Rust doc comments into
  generated output) and the Python wire layer is reshaped, so its pure-Python half and
  compiled bridge move together.
- **Apple binding generation now has a drift gate.** `gen-bolt-bindings.sh --check`
  regenerates into a staging directory and fails on any disagreement with the crate;
  an `apple-bolt-drift` CI job runs it. Kotlin, Python and Unity already had one, so a
  regenerated Swift binding or C header could previously disagree with the crate and
  nothing would fail.

### Fixed

- **Flutter iOS: builds from pub.dev no longer download an unused ONNX Runtime, and no
  longer need `xz`.** The precompiled library already contains ONNX Runtime and nothing in
  the podspec links a separate copy, yet every iOS build fetched a ~17 MB xcframework
  (plus a ~9 MB simulator slice, 154 MB on disk) into `~/.xybrid/cache/ort-ios/`. The
  simulator path also aborted with "xz is required" on any Mac without Homebrew `xz`,
  which macOS does not ship. `build_pod.sh` now resolves ONNX Runtime only where a source
  build is possible (the monorepo), decided by `source_build_possible.sh`, the shell twin
  of cargokit's existing rule.
- `Orchestrator::load_policies` (and therefore `xybrid run --policy`) wrote
  into an engine nothing consulted, so policies never affected routing.
- The CLI mapped any provider other than openai/anthropic/google to OpenAI, so
  `provider: deepseek` silently called the wrong API.
- `Orchestrator::new()` / the SDK `Pipeline` served cloud stages from a fake
  adapter that slept 50 ms and returned `cloud-output-<text>`; the real
  OpenAI-compatible adapter is registered now, and a provider-less cloud stage
  fails honestly.
- `xybrid_sdk::init().gateway_url(..)` / `set_gateway_url` (and Flutter's
  `Xybrid.setGatewayUrl`) wrote an SDK-local cell that no pipeline read, so an
  SDK pipeline cloud stage without a stage-level `gateway_url` was sent to the
  ambient/production gateway — with the Xybrid bearer key — instead of the
  configured one. The setting now lives in the core cell
  (`xybrid_core::cloud::set_xybrid_gateway_url`), consulted ahead of
  `XYBRID_GATEWAY_URL`, and a loopback regression test asserts the receiving
  endpoint.
- `input.kind == "<v>"` matched a text payload equal to the literal.
- Shared YAML generation options only reached the cloud leg; the local
  template executor now receives them too.
- `backend: direct` with `anthropic` ignored the stage's `api_key` and
  `gateway_url`; both now reach the native client. Google and ElevenLabs,
  which have no native direct client, are rejected when the bundle loads
  instead of failing at request time.
- An HTTP 200 with no answer text (empty `content`, no choices) is a
  non-retryable parse error instead of a silent empty success.
- BoltFFI 0.29.3 silently dropped `release_memory`, `set_auto_release` and
  `is_auto_release_enabled` from the Swift and C# surfaces and from the C header,
  while emitting them correctly for Kotlin. 0.30.1 emits all three.
- The pinned `boltffi_cli` in `test-ci.yml` had drifted to 0.25.3 against a 0.29.3
  runtime — exactly the skew its own comment warns about. The rust-cache key now
  carries the CLI version, because `which boltffi ||` short-circuits on a cached
  binary and would otherwise keep serving the old CLI after a bump.

---

## [0.8.0] - 2026-09-08

Desktop model loading can reuse weights already present in the shared Hugging
Face cache, macOS gains a native Core ML runtime adapter, and the Kotlin AAR is
callable on Android. Apple token streams also preserve producer
backpressure and enforce one-shot consumption.

There are no intentional breaking API changes in this release.

### Added

- **Reuse the shared Hugging Face cache on desktop.** Before downloading model
  files, the SDK probes the standard Hub cache roots, resolves mutable
  revisions authoritatively, and reuses matching snapshot files or
  content-addressed blobs. Missing or unusable files fall back to the normal
  download path, while dangling materialized symlinks heal automatically
  (#536).
- **Native Core ML execution on macOS.** The Core ML runtime adapter now loads
  compiled models, maps tensor inputs and outputs, and releases per-load
  compiled bundles with their model lifetime (#548).
- **Sentence-transformer ranking example.** The `sentence_ranker` example
  demonstrates embedding text with `all-MiniLM-L6-v2`, cosine scoring, and
  ranked output, with its unit tests included in CI (#550, #559).

### Fixed

- **The published Kotlin AAR now contains a callable JNI library.** Its native
  filename matches `System.loadLibrary("xybrid_bolt")`, and the Bazel link
  includes every generated `Java_ai_xybrid_Native_*` trampoline over the Bolt
  C ABI. Android CI compares the final ELF exports with the generated JNI
  source and executes a real JNI round trip on an emulator, so a filename-only
  or C-ABI-only artifact cannot ship again (#530, #555).
- **Apple token streams preserve backpressure.** `streamTokens` no longer lets
  the native producer outrun a slow consumer, stream cleanup stays off the
  cancelling thread, and each stream can be consumed only once (#549).

---

## [0.7.0] - 2026-08-28

Streaming tool loops now keep both live token delivery and conversation history.
The terminal token carries parsed calls plus the raw assistant turn needed for
the continuation, and every text execution path accepts that continuation.
Separately, apps can opt into releasing idle models under memory pressure; an
evicted model reloads itself transparently on its next use.

**Upgrade notes.** `PartialToken`, the SDK `StreamToken`, and the FFI facade
`StreamToken` gain `tool_calls` and `raw_text`. Code using their constructors is
unchanged, but external Rust code that builds these public types with struct
literals must populate the new fields. Image-bearing tool continuations remain
unsupported because their embeddings cannot be reconstructed from replayed
text.

### Added

- **Tool calling works in a streaming chat.** A tools-bearing streaming run now
  halts at the call boundary and hands back typed calls: the terminal stream
  token carries `finish_reason: "tool_calls"`, the parsed `tool_calls`, and
  `raw_text` (the turn's output *with* its protocol block, which is what the
  continuation replays). Nothing needs parsing on the caller's side — call
  blocks were already suppressed from the token feed. Exposed on every stream
  token: Rust, Swift, Kotlin, Python, Unity C#, and Dart. Every foreign binding
  also exposes the idiomatic `hasToolCalls` / `has_tool_calls` convenience on
  results and stream tokens (#542, #546).
- **`tool_results` continuations run on every text path.** `execute_with_context`,
  `execute_streaming`, and `execute_streaming_with_context` compose the
  continuation instead of rejecting it, so a chat screen keeps both its history
  and its token-by-token output across a tool turn. Backed by a new
  `LlmBackend::generate_raw_streaming`. Reference loop:
  `crates/xybrid-core/examples/functiongemma_tools_streaming_context.rs` (#542).
- **Idle models can release their memory without invalidating their handles.**
  `release_memory()` evicts least-recently-used idle models and skips busy runs;
  the next use reloads an evicted model from disk transparently. Automatic
  release is opt-in through `ModelLoader::with_auto_release` or the
  process-global `set_auto_release`, and only runs before a load when the device
  reports memory pressure. The explicit release call works regardless of that
  setting. The Rust, BoltFFI, Python, and Dart surfaces expose the controls
  (#539).

### Fixed

- **Cloud fallback no longer discards the caller's `GenerationConfig`.**
  `run_streaming_with_fallback` handed the cloud adapter the untouched
  envelope, and that adapter reads its request settings from envelope metadata
  alone — so `max_tokens`, `temperature`, `top_p`, and `stop_sequences` were
  dropped and the gateway answered with its own defaults. The run still
  succeeded with plausible output, so nothing signalled the loss. All four now
  reach the cloud leg. Metadata already on the envelope still wins: it targets
  the cloud leg specifically, while `GenerationConfig` describes the run in
  general.
- **Stop sequences survive the metadata bridge.** `stop_sequences` crosses the
  envelope as a JSON array now, not a comma-delimited string. The old encoding
  corrupted the most common values there are: `"\n\n"` trimmed away to empty
  and was dropped, so a run that should have stopped at a blank line continued
  to `max_tokens`; `"\nUser:"` arrived as `"User:"`; anything containing a
  comma was split in two. The local leg kept the caller's exact values, so the
  two legs stopped on different text. Local and cloud now share one encoder and
  one parser; hand-written comma-separated metadata is still read.
- **`top_p` and `stop_sequences` reach cloud at all.** `CloudRuntimeAdapter`
  never read either from metadata, so both were dropped on *every* cloud path
  — speculative serving included — even though the gateway request body has
  always serialised them.

### Changed

- The only tool-continuation shape that still fails closed is an
  **image-bearing conversation** — a continuation replays prior turns as a
  composed text prompt, and image embeddings cannot be re-evaluated from text.
  The error message and the tool-calling guide now say that it is a property of
  the replay mechanism rather than an unfinished path (#542).

---

## [0.6.0] - 2026-08-25

Tool calling reaches every binding, and an external `cargo build --features
llm-llamacpp` stops compiling llama.cpp. FunctionGemma joins the local
tool-calling backends, tool calls cross the FFI boundary into Swift, Kotlin,
Python, Unity C# and Dart, and `supportsToolCalling` lets an app gate its tool
UI on what a bundle actually declares. Separately, `xybrid-llama-sys` resolves a
prebuilt, SHA-256-verified llama.cpp slice over plain HTTPS — no oras, no
environment variable, no CMake — turning the dominant cold-build cost from
roughly twenty minutes into a download.

**Upgrade notes.** The HuggingFace cache moves to a repository-hash layout, so
caches written by 0.5.0 and earlier are not reused: the next
`from_huggingface(...)` load re-downloads the model, and the old copy stays on
disk until it is evicted. It remains listed under its raw on-disk label
(`owner--repo` under `hf/`, `models--owner--repo` under `hf-hub/`) and is
removed by a targeted eviction on that label. Kotlin callers should drop
`import ai.xybrid.reasoningContent` — `reasoningContent` is now a member of
`XybridResult` rather than an extension property, which is source-compatible at
the call site but needs a recompile against the new AAR.

### Added

- **Prebuilt llama.cpp for a plain `cargo build`.** `xybrid-llama-sys` resolves
  its native archives in three steps — an explicitly staged
  `XYBRID_NATIVES_PREBUILT_DIR/<target>`, then a slice named in the generated
  `natives-manifest.txt`, then the CMake source build. The middle step is new:
  it fetches the layer over plain HTTPS from `ghcr.io/xybrid-ai/llama-natives`
  and verifies its SHA-256, needing no oras, no environment variable and no
  CMake, which takes the dominant cold-build cost for an external
  `--features llm-llamacpp` consumer from roughly twenty minutes to a download.
  Slices are cached by digest under `$CARGO_HOME/xybrid-natives/` and shared
  across projects. Every miss falls through to the source build, so the fast
  path can only fail to accelerate a build, never break one; the manifest pins
  the sha256 of `build.rs`, `wrapper.cpp`, `wrapper.h` and the llama.cpp commit,
  so a local edit to any of them disarms every row until CI republishes. Set
  `XYBRID_NATIVES_FORCE_SOURCE=1` to opt out (#526).
- **FunctionGemma tool calling.** The local llama.cpp backend recognizes
  FunctionGemma's call protocol, including its space-separated form, alongside
  the existing tool-calling models (#512).
- **Tool calls cross the FFI boundary.** Tool definitions travel out on
  `RunOptions` and parsed calls come back on the result, so Swift, Kotlin,
  Python and Unity C# callers drive a tool loop turn by turn — the caller
  executes the tool and issues another `run`, with no cross-boundary callback
  (#513).
- **`supportsToolCalling` on every binding.** `XybridModel` surfaces the
  bundle's `tool_calling` metadata flag as an advisory tri-state — `null` means
  the bundle says nothing — so an app can gate its tool UI on model capability.
  Available on Swift, Kotlin, Python, Unity C# and Flutter. Enforcement stays at
  run time: a tools-bearing request against a model whose chat template has no
  tool support fails either way (#515).
- **Grammar, `jsonSchemaToGbnf` and `reasoningContent` in Dart.** All three had
  reached the generated layer and stopped at the hand-written Flutter wrapper.
  `GenerationConfig.grammar` now passes through, the greedy and creative presets
  take an optional grammar so the usual extraction shape is one call,
  `jsonSchemaToGbnf` is re-exported, and `XybridResult.reasoningContent` is
  readable. The Dart unit tests under `bindings/flutter/test` also run in CI for
  the first time (#511).
- **`TemperatureSample` postprocessing step.** Pipeline templates can sample a
  token from logits with temperature, optional top-k and optional top-p, rather
  than taking the argmax — sampling from the final sequence position, with
  temperature zero preserved as exact argmax (#521).
- **A runnable Flutter example app.** `xybrid_flutter` ships a real
  single-screen app in `example/` instead of a snippet file, so a consumer of
  the published package has something to run (#525, #152).
- **Reasoning text as a typed field on the Bolt bindings.** `XybridResult`
  gains `reasoningContent`, carrying what a thinking model emits separately
  from its answer, on Swift, Kotlin, Python, and Unity C#. It is appended last
  on the wire — `#[data]` PODs serialize in declaration order — and the
  envelope keeps its `reasoning_content` metadata, so a consumer reading that
  metadata is unaffected. Each generator's decoder probes for the tail before
  reading it and falls back to the metadata when it is absent (#508).
- **Conversation history readback.** `ConversationContext.history()` returns
  the turns a context holds, excluding the persistent system envelope, on
  Swift, Kotlin, Python, and Unity C# (#508).
- **Revision-pinned HuggingFace loading.** `from_huggingface_with_revision`
  resolves a branch, tag, or commit SHA to an immutable commit and pins the
  load to it. Pinned and mutable refs occupy separate cache namespaces, so
  `main` and a commit of `main` no longer alias, and a resolved revision that
  is already materialized still loads when the Hub is unreachable (#508).
- **The resolved default generation config.** `defaultGenerationConfig` returns
  what a `run*` call uses when given no explicit config — template
  `generation_params` layered over global defaults, including the
  reasoning-budget floor — so a caller building an explicit config can start
  from the model's own defaults rather than `GenerationConfig::default()`. It
  no longer requires an LLM backend feature to be compiled in, and reads
  without waiting on an in-flight run (#508).

### Changed

- **The HuggingFace cache is keyed by repository hash.** Both `hf/` and
  `hf-hub/` directories move from a slash-to-`--` encoding (`owner--repo`,
  `models--owner--repo`) to `repo--<sha256(repo)>`, with the repository id
  recorded in a `.repo-id` marker inside each directory. The old encoding was
  not injective — `a/b--c` and `a--b/c` both wrote to `a--b--c` — so two
  unrelated repositories could share one cache. Directories under the old
  layout are not adopted, because their label cannot be decoded back to a
  repository id; they stay visible to cache listing and evictable under that
  raw label. See the upgrade note above (#508).
- **Envelope metadata crosses the FFI boundary in a deterministic order.**
  `XybridEnvelope.metadata` is sorted by key rather than emitted in `HashMap`
  iteration order, so two conversions of the same envelope produce identical
  wire bytes (#508).

### Fixed

- **Streaming stop-boundary panics.** Three fixes in `StreamingTextFilter`'s
  `last_emitted_len` invariant: a stop sequence completing across chunks could
  land the emission boundary below already-emitted text, after which the
  cumulative slice went out of bounds and panicked mid-stream. The boundary is
  now clamped after a complete-stop truncation, and the potential-stop scan
  holds the longest matching tail prefix per pattern and the earliest hold
  across patterns, rather than the shortest prefix of the first pattern that
  matched — the under-hold that let a later chunk complete a stop behind the
  boundary (#518).
- **A second ggml bundled into staticlib targets.** `flutter build macos` failed
  on the example app with 1287 duplicate `ggml_*` symbols: one Rust staticlib
  carried two copies, from `whisper-cpp-sys`'s deliberate ggml re-emission on
  top of the one llama.cpp already links (#528).
- **Published native slices are portable.** llama.cpp's `GGML_NATIVE` defaults
  on for non-cross builds, so each published slice inherited the CPU of the
  runner that built it — the x86_64 Linux slice carried AVX-512 and AMX, and the
  aarch64 Linux slice carried SVE, either of which is an illegal-instruction
  trap on a consumer without them, while the cross-built darwin x86_64 slices
  had the inverse problem and shipped scalar ggml. Slices now pin an explicit
  x86-64-v3 baseline (SSE4.2/AVX/AVX2/BMI2/FMA/F16C) on non-Android x86_64 and
  plain armv8-a on aarch64, so no consumer traps and the cross-built slices
  regain SIMD (#534).
- **Windows slice publishing and darwin cross-arch linking.** GNU tar on the
  Windows runner read the `D:` drive-letter prefix as a remote host, so neither
  `x86_64-pc-windows-msvc` slice ever published; and llama.cpp's vendored
  cpp-httplib defaults `LLAMA_OPENSSL` on, so the arm64 macOS runner
  cross-building x86_64 picked up an arm64 libcrypto and failed to link. The
  slices ship only static archives, so tool-binary TLS is now off (#529).
- **`clippy::chunks_exact_to_as_chunks` under Rust 1.98.** Constant-size slice
  chunking moves to `as_chunks`, restoring a green `-D warnings` build on the
  stable toolchain (#522).
- **crates.io publish ordering.** The whisper crates publish before
  `xybrid-core`, which is what broke v0.5.0's publish run, and the generated
  Python binding's `PACKAGE_VERSION` is synced by the version bump rather than
  being left behind for `gen_python_bolt.py --check` to reject (#488, #490).

### Performance

- **Metal for whisper.cpp on Apple silicon.** Measured inference latency drops
  2.7-7.8x on an M1 Pro with no word-level regressions. Other targets stay on
  CPU until measured independently (#491).
- **Cached stream language detection.** A streaming session detects its language
  once and reuses the result across windows instead of re-detecting per chunk
  (#493).

---

## [0.5.0] - 2026-08-11

Speech recognition moves off Candle and onto whisper.cpp, running on the same
ggml that llama.cpp already links — 3.6x faster to a first partial on a Pixel 8
for 0.2 MiB of binary, and the first time Linux and Windows have local Whisper
at all. Candle is retired from all four platform presets as a result; the
features remain opt-in, so this removes a default, not a capability. Live
streaming ASR lands on Flutter with warm-up windowing and a span-reconciled
transcript, every binding gains the speculative-cloud surface that 0.4.1 shipped
Rust-only, all bindings move to BoltFFI 0.29.3 (the Python SDK is now generated
rather than hand-ported), and desktop Linux gets an opt-in Vulkan build of
llama.cpp.

**Upgrade notes.** Registry model id `whisper-tiny` resolves to a
SafeTensors/Candle bundle and no longer runs on a default build — use
`whisper-tiny-ggml`, a multilingual Q5_1 GGML bundle served as its own id, or
build with `--features candle`. The Python SDK now requires **Python >= 3.10**
and ships one wheel per interpreter ABI.

### Added

- **whisper.cpp speech recognition on the shared ggml.** A three-layer stack
  mirroring the llama.cpp one — `crates/whisper-cpp-sys` (raw FFI, compiled
  with `cc` against llama's ggml headers, never whisper's bundled copy),
  `crates/xybrid-whisper` (safe RAII handle, no `unsafe` on the public surface),
  and a `WhisperCppRuntime` in core behind `ExecutionTemplate::GgmlWhisper`.
  Measured on a Pixel 8 (5 s window, tiny.en Q5_1, 4 threads): 744 ms against
  ~3.5 s for the Candle path. Note the container: whisper.cpp verifies
  `GGML_FILE_MAGIC` and never moved to GGUF, so these are `ggml-*.bin` files
  (#462).
- **whisper.cpp is built by Bazel and enabled in every platform preset.**
  `//:whisper` is a plain `cc_library` on `//:llama` rather than a second
  `cmake()` target, so "exactly one ggml" is a property of the build graph and
  CI fails if that stops being true. Cost on the stripped cdylib: +0.2 MiB
  (#465).
- **Live streaming ASR on Flutter**, with the rolling-window streaming API
  bound through `flutter_rust_bridge` and a demo screen in the example app
  (#453).
- **Warm-up windows and a span-reconciled transcript for live streaming.** The
  first chunks use growing windows (1.5 s, 3 s) instead of waiting for a full
  5 s one, landing the first partial ~3.5 s sooner, and the accumulator tracks
  the audio span each segment covers so overlapping windows replace rather than
  repeat earlier text (#458).
- **An `audio_ctx` streaming override**, threaded through core `StreamConfig`,
  the SDK builder, and the Flutter binding, so a caller can trim the Whisper
  encoder window without repackaging the model bundle. `None` keeps the bundle
  default (#481).
- **Speculative cloud, download progress, and result provenance on every
  binding.** `ExecutionProvenance` on `InferenceResult` tells a device answer
  from a gateway answer, `DownloadState`/`DownloadStatus` plus
  `download_status`/`await_download`/`is_cloud_serving` expose the background
  download, and `set_speculative_cloud` / `from_registry_speculative` /
  `set_platform_url` reach Swift, Kotlin, Unity C#, Python, React Native, and
  Dart. Progress is polled everywhere except Flutter, which gets a push
  `StreamSink`: FRB sinks are safe, while boltffi's inline-closure return ABI
  is not, so no closure crosses that boundary (#459).
- **llama.cpp Vulkan builds for desktop Linux**: consumers can now set
  `XYBRID_LLAMA_CPP_VULKAN=1` when building `platform-desktop` to compile the
  bundled backend with `GGML_VULKAN=ON`; local LLM telemetry reports `vulkan`
  for those builds. Windows is not supported yet — ggml builds its GLSL
  compiler as a nested CMake project whose paths exceed Windows' 260-character
  limit under cargo's `OUT_DIR`, so the build fails wherever the repo is
  checked out. Every other target rejects the variable with a clear error.
- **A Vulkan lane on the Bazel graph** (`--config=linux-vulkan`). The Linux CLI
  builds from Bazel, which writes llama.cpp's cmake defines itself and never
  reads `XYBRID_LLAMA_CPP_VULKAN` — so the environment variable above reaches
  cargo builds only. The new `--//:vulkan` flag selects `//:llama_vulkan`,
  mirroring how `--//:metal` selects `//:llama_metal`, and a CI job builds and
  smokes the resulting CLI (Vulkan backend symbols present, `libvulkan.so.1` a
  real link dependency). That target runs on the local machine rather than a
  remote worker, because ggml's Vulkan build needs `glslc`, the Vulkan headers
  and a host compiler where cmake runs, and the remote image has none of them.
  Published Linux binaries are unchanged and stay CPU-only: a Vulkan build
  requires a Vulkan loader on the machine that runs it, so it belongs in a
  separate artifact rather than in place of the default one.
- **A warning when a GPU offload request cannot be honored.** `gpu_layers`
  defaults to 99 and llama.cpp keeps every layer on the CPU when no GPU backend
  was compiled in, so until now the only symptom of a CPU-only build on a
  machine with an idle GPU was that inference ran slowly. Model load now logs
  this once, pointing at the platform's GPU build options (#485).
- **A Device Logs guide** — where SDK logs land per platform (logcat tag
  `xybrid`, unified-log subsystem `dev.xybrid.sdk`, host-registered logger on
  desktop), the commands to read them, and what the telemetry-export and
  registry-failover warnings look like (#457).

### Changed

- **Candle is retired from all four platform presets.** whisper.cpp supersedes
  it for ASR at a fraction of the cost — measured on the stripped cdylib,
  Candle is 1.3–1.9 MiB against whisper.cpp's 0.2 MiB, 6.5–9.5x its
  replacement — and Whisper was its only live model here. The `candle*`
  features stay declared and buildable as an opt-in. Consequence for callers:
  the registry id `whisper-tiny` (a SafeTensors bundle) no longer loads on a
  default build, and fails with a message naming both the feature and the GGML
  alternative rather than a bare `Runtime 'candle' not configured`. The demos
  and examples point at `whisper-tiny-ggml` (#476).
- **whisper.cpp transcription is hardened**, with three user-visible changes:
  bracketed non-speech annotations such as `[BLANK_AUDIO]` are suppressed
  rather than emitted as transcript text (a caller-facing opt-out is tracked in
  #483); timestamp tokens are decoded for audio longer than 30 seconds, so a
  padded final window no longer repeats text past the end of the real audio;
  and unsupported `prompt` metadata returns `InvalidInput` instead of being
  silently ignored, without echoing the prompt back. Twelve real-model
  regression cases move off Candle onto a checksum-pinned multilingual GGML
  model, covering WER, window boundaries, 66-second input, per-request language
  and translation, and the two behaviours above (#484).
- **Streaming sessions share the model's loaded executor.** Each session used
  to build its own, reloading whisper weights from disk on every open (~2.5 s),
  and then ran a full silent warm-up inference even when the weights were
  already resident. `ModelHandle.executor` is now shared, `ModelRuntime` gained
  `is_loaded`, and the warm-up returns early when the executor is already warm,
  so second and later sessions open with no hidden compute. Unloading mid-stream
  swaps in a fresh executor rather than pulling weights out from under a running
  transcription (#461, #464).
- **BoltFFI 0.25.3 → 0.29.3.** Every exported C symbol is renamed
  (`boltffi_set_api_key` → `boltffi_function_xybrid_bolt_set_api_key`), so all
  generated bindings — Swift, Kotlin, Unity C#, Python — were regenerated
  together; the wire format itself is unchanged. The Cargo package is renamed
  `xybrid-bolt` → `xybrid_bolt` because 0.29's C# generator rejects the
  hyphenated name; the cdylib and Bazel `crate_name` were already
  `xybrid_bolt`, so no artifact moved. Unity's 576-line hand-ported inference
  supplement collapsed to ~85 lines, since 0.29 emits the inference path 0.25.3
  dropped.
- **Python SDK on generated bindings.** The 1,900-line hand-ported ctypes wire
  layer is gone; `xybrid/_bolt/` is boltffi output, regenerated by
  `tools/scripts/gen_python_bolt.py` and byte-compared in CI. The SDK's
  Pythonic surface (envelope factories, `result.text`, model properties, typed
  `xybrid.ModelNotFound`-style exceptions) is unchanged for callers but now
  lives in `xybrid/_sugar.py` and `xybrid/_errors.py`. **Breaking for the
  distribution**: 0.29's Python target compiles a CPython extension rather than
  emitting ctypes, so the SDK requires **Python >= 3.10** and ships one wheel
  per interpreter ABI instead of a single `py3-none` wheel.
- **Docs corrected for the Candle retirement.** Preset tables, platform
  rationales, and every runnable example that named the now-unloadable
  `whisper-tiny`; the `candle` feature-reference rows stay and now say
  explicitly that they are opt-in. Also fills gaps that predate the change:
  `asr-whispercpp` and `ExecutionTemplate::GgmlWhisper` were absent from these
  docs despite shipping in every preset, telemetry's `backend` enum lacked
  `whispercpp`, and the feature matrix claimed every preset is text-only when
  they have carried the llama.cpp vision path for far longer (#479).

### Fixed

- **The READMEs claimed CUDA acceleration on Linux and Windows, which no build
  provides.** `GGML_CUDA` is `OFF` on every target in both the cargo and Bazel
  paths, `llm-mistral-cuda` is a marker feature whose backing crate is commented
  out of the workspace, and Candle — the one component with a real CUDA path —
  was retired from the platform presets. The hardware-acceleration table now
  reads CPU for Linux (with Vulkan as a build-time opt-in) and CPU for Windows,
  in all three translations (#485).
- **A gateway request with no model no longer silently runs OpenAI.** Both
  request builders fell back to `gpt-4o-mini`, so a caller who forgot to set a
  model paid for a third-party provider and saw the resulting failure as an
  opaque gateway 502 rather than a client bug. It is now an `InvalidInput`
  error. The per-provider defaults stay, since there the caller has already
  chosen the provider (#463).
- **Swift and Kotlin SDKs register a native log sink.** `xybrid-bolt` never
  registered a log backend, so every `log::warn!` in the SDK — telemetry send
  failures, registry failovers — was discarded on those two SDKs, the same hole
  #448 closed for Flutter (#452).
- **The cargo-built CLI had no whisper.cpp on any platform.** Its manifest
  re-listed its own backend sets instead of forwarding to the SDK presets, so
  `asr-whispercpp` never reached it and only the Bazel-built CLI had ASR. It
  now forwards, removing the drift class rather than this instance of it
  (#476).
- **`asr-whispercpp` is advertised in the registry client's backend list.** It
  was missing from `ALL_FEATURES`, so the `backends=` header under-reported the
  backend set for as long as the backend had existed (#476).
- **Cross-compiling whisper.cpp gave bindgen the wrong sysroot.** A cargo
  Android build — which is what cargokit does for Flutter — died on
  `ggml.h:214:10: fatal error: 'stdio.h' file not found`, because libclang
  resolves headers against the host sysroot. `xybrid-llama-sys` now emits
  `cargo:ndk=<path>` and the whisper crate consumes it, keeping one
  NDK-resolution implementation in the workspace; the Apple `-isysroot` and
  simulator-triple handling come along in the same helper. CI missed it because
  every Android lane goes through Bazel, which compiles committed bindings and
  never runs bindgen (#468).
- **`gen_python_bolt.py` no longer deletes the staged native artifacts.** It
  pruned every file it had not generated, so regenerating removed the compiled
  bridge and the cdylib beside it and broke `import xybrid`.
- **`XYBRID_FEATURES` reaches the Python native build again.** The staged
  cdylib comes from the wheel `boltffi pack python` builds, so features are now
  forwarded to that build (`--cargo-arg`) instead of only to a separate
  `cargo build` whose output was discarded.
- **Three workflows no longer fail in every fork.** Unity Editor CI, the
  Bazel Windows Flutter DLL smoke, and the weekly Build Natives cron each
  assumed a non-`pull_request` event implies secrets are present, which is
  false for a contributor syncing their fork's master and for inherited crons.
  None of them gated anything here, but they buried real failures in forks
  under noise a contributor cannot fix (#480).

---

## [0.4.1] - 2026-08-05

Patch release on the 0.4.0 line. The headline is the explicit model-loading
lifecycle restored on Swift and Kotlin: the documented
`Xybrid.model(...).load()` flow existed on Flutter, Rust, and Unity but not on
those two SDKs, so their published quickstarts described an API 0.4.0 did not
ship. Token streaming also reaches Apple, Kotlin, and React Native, speculative
cloud fallback lands, and the mobile telemetry pipeline is now device-verified
on both platforms.

### Added

- **Token streaming on Apple, Kotlin, and React Native.** The pull-based
  streaming sessions that 0.4.0 introduced on the bolt surface (`run_stream` →
  `stream_next` / `stream_result` / `stream_close`, shipped for Unity) now
  reach the remaining bindings: Apple `model.streamTokens()`
  (`AsyncThrowingStream`), Kotlin `model.streamTokens()` (`Flow`), and React
  Native `model.runStreaming()` (async generator). The regenerated Swift and
  Kotlin bolt bindings surface the streaming methods. Stopping consumption —
  breaking out of the loop, cancelling the task/coroutine, or releasing the
  model — closes the session and aborts generation at the next token boundary
  instead of running to `max_tokens`; mid-stream failures carry the same typed
  errors as `run` (#438).
- **Speculative cloud fallback.** When a registry model has not been downloaded
  yet and an API key is present, the SDK serves inference from the platform
  gateway while the weights download in the background, then switches to local
  transparently — exposed as `run`/`repl --speculative-cloud`. Both this path
  and the existing reactive cloud fallback now send the registry model id to
  the gateway so it routes to the same model running on the CPU cluster,
  instead of defaulting to a hosted third-party model (#264).
- **Grammar-constrained output on React Native.** `GenerationConfig.grammar`
  now crosses the TurboModule boundary instead of being silently dropped, and
  `jsonSchemaToGbnf()` is exposed in JavaScript, closing the structured-output
  gap that Swift, Kotlin, C, and Dart already had (#442).

### Fixed

- **Swift and Kotlin regain an explicit model-loading step.** `Xybrid.model(id)`
  and `Xybrid.model(source)` return a cheap, unloaded `ModelLoader`; all
  network, disk, and runtime initialization happens at a named `load()`
  boundary, with `loadSync()` / `loadBlocking()` for worker threads. Registry,
  bundle, directory, and Hugging Face sources are strongly typed through
  `ModelSource`. The direct constructors and factories still work, so existing
  code compiles unchanged; the hidden-loading async factories are deprecated in
  favour of the loader flow (#451).
- **Flutter's iOS build linked the wrong ONNX Runtime slice.** Simulator builds
  resolved to the device `ios-arm64` slice and failed to link. The build now
  prefers the simulator slice, falling back to a checksum-pinned fetch of the
  same artifact the Bazel graph uses (#450).
- **Telemetry export failures were silently discarded.** Exporter transport
  errors are now logged with attempt count and cause, and the Flutter binding
  installs a native log sink on both platforms (`android_logger` on Android,
  `oslog` on iOS) so those lines reach logcat and the unified log (#448).
- **Registry URL failover was invisible on mobile.** It now logs at `warn`
  rather than `debug`, which the default mobile log level hides. Both mobile
  platforms are now device-verified end to end for the metrics pipeline (#449).
- **Unity release packaging failed on staged Bazel outputs.** Bazel's outputs
  are read-only; they are now made owner-writable before post-processing, which
  unblocks the Linux, macOS, and iOS strip steps (#432).

### Changed

- **`xybrid-llama-sys` declares `links = "llama"`.** A dependency graph pulling
  in both this crate and crates.io's `llama-cpp-sys-2` now fails at resolution
  time, naming both packages, instead of static-linking two copies of the same
  ggml/llama archives into one binary. No effect on compiled output (#441).
- Dependency bumps: `schemars` 0.8.22 → 1.2.2, `tokenizers` 0.19.1 → 0.22.2,
  `dialoguer` 0.11.0 → 0.12.0.

---

## [0.4.0] - 2026-07-31

Stable release of the 0.4.0 line. Since `0.4.0-rc1`, local Whisper gains
correct long-audio and per-request language/task handling, the Windows Flutter
and Unity natives move onto the tested MSVC Bazel path, and Kotlin callers get
a compatibility shim for the loader API removed during the BoltFFI migration.
The `0.4.0-rc1` and `0.4.0-alpha` entries below cover the rest of the changes
since 0.3.0.

### Fixed

- **Candle Whisper now transcribes audio of any length** instead of failing at
  roughly 15 seconds or truncating past 30 seconds. Audio is decoded in
  correctly trimmed windows, padding-only output is discarded, Whisper's
  suppress-token and no-speech rules are applied, and model-backed regression
  tests cover clips through 66 seconds (#426).
- **Whisper honors each request's language and task.** Transcription and
  translation select the correct decode prefix without leaking state between
  calls; unsupported languages, prompts, non-zero temperatures, and timestamp
  granularities now return an explicit input error instead of being silently
  ignored (#426).
- **Kotlin's migration docs referenced a removed `XybridModelLoader`.** The
  examples now use `XybridModel` directly, and a deprecated compatibility shim
  keeps applications written against the old loader shape compiling through
  the 0.4.x line (#329, #412).

### Changed

- **Flutter's Windows native is now MSVC ABI from end to end.** The shipped DLL
  and import library are cross-compiled by the Bazel release graph, include the
  llama.cpp vision path, and are load-tested on Windows before release
  (#416–#420).
- **Unity's Windows native now comes from the same Bazel graph** and is checked
  through real IL2CPP runtime smokes on Windows and Linux (#414, #421).
- **Release builds resolve exact Bazel outputs through one checked helper** and
  share one remote-execution configuration, removing ambiguous `bazel-bin`
  lookups and drift between shipping jobs (#424, #427).

---

## [0.4.0-rc1] - 2026-07-28

Release candidate for 0.4.0. Two consumer-visible fixes on top of `0.4.0-alpha`
— the published Flutter package could not be built by anyone with a Rust
toolchain installed, and Linux `.so`s linked the C++ runtime dynamically — plus
the Unity SDK moving fully onto BoltFFI and the Bazel graph growing from
"builds the artifacts" to "builds and tests them".

### Fixed

- **Flutter: the published pub.dev package would not build** for any consumer
  with a Rust toolchain installed. cargokit disables precompiled binaries
  whenever `rustup` is on `PATH`, and the published package cannot be built
  from source — its Rust crate inherits `edition` from a workspace root that is
  not published and depends on sibling crates by path — so the build died on an
  unrelated cargo manifest error. The choice is now made from the crate's
  location: published package always precompiled, monorepo checkout still
  source-built so edits to `xybrid-core`/`xybrid-sdk`/`xybrid-ffi-facade` are
  picked up (#338, #408, #409).
- **Linux `.so`s linked `libstdc++` dynamically** while binaries got it
  statically, so the shipped cdylibs required a C++ runtime on the host
  (#407).
- **Unity shipped debug natives** in the release bundles (#391), and desktop
  ONNX Runtime was missing from them (#379).

### Changed

- **Unity is fully on BoltFFI.** The managed layer, run/stream/context,
  telemetry, bundle and model-file paths all go through `xybrid_bolt`, and its
  natives for macOS, Android, Linux and iOS are built by Bazel
  (#380–#390, #392–#394).
- **Bazel now runs the test suite**, not just the builds — 38 test targets
  covering the `tests/` binaries across `xybrid-core`, `xybrid-sdk`,
  `xybrid-llama`, `xtask`, the CLI and integration-tests (#397–#403).
- **Unity CI runs EditMode tests in a real Unity Editor** on Linux, plus a
  Windows IL2CPP gate for the Bazel-built DLL (#396, #406).

### Removed

- **`xybrid-ffi` crate (pre-bolt C ABI)**: with Unity migrated onto BoltFFI,
  the C-ABI crate, its cbindgen header, and the csbindgen C# generation
  (`Runtime/Native/NativeMethods.g.cs`) are gone. The Unity SDK now loads
  `xybrid_bolt` on every platform (`cargo xtask build-ffi` builds bolt).

---

## [0.4.0-alpha] - 2026-07-18

Prerelease. The headline is invisible on purpose: nearly every shipped artifact
is now produced by one Bazel build graph on remote execution instead of
per-platform cargo builds — same names, same delivery, same signatures. This
alpha exists to exercise that new release pipeline end-to-end before a stable
cut. Alongside it: a browser SDK preview, a Python SDK, and reasoning-model
fixes.

### Added

- **Browser SDK preview (`@xybrid/web`)** backed by LiteRT.js and LiteRT-LM (#346).
- **Python SDK** — BoltFFI-based, ctypes over the `xybrid-bolt` cdylib (#327).
- **Reasoning capture**: `<thinking>` and gemma-4 reasoning formats recognized
  via a marker table and surfaced separately from the answer (#336, docs #331).
- **Bonsai-27B 1-bit runtime**: Qwen3VL companion artifacts and text-only VLM
  routing (#356).

### Fixed

- **Reasoning models silently produced empty answers** when the entire output
  was a thinking block (#355, #358).
- **SwiftPM manifest honesty**: the package no longer advertises a macOS slice
  that never shipped, and the iOS floor is `.v16` to match the binary — both
  previously failed at link time instead of resolve time (#357).
- **Flutter on Linux**: `libxybrid_flutter.so` not found when compiling from
  source (#340).

### Changed

- **The build factory: cargo → Bazel + remote execution** for every release
  artifact — the CLI on Linux (#347), macOS (#348, #350), and Windows (#352,
  #354), the Android AAR (#341), the iOS XCFramework with device + simulator
  slices (#362–#367), and the Flutter precompiled binaries (#369, #371).
  Consumer-visible effects: the Windows CLI switches toolchain flavor
  MSVC → MinGW (behaviorally identical for a self-contained CLI), and Linux
  artifacts now carry a hermetic glibc ≤ 2.31 floor, so they load on older
  distros than the previous runner-glibc builds. Bazel is also the required
  CI gate; the duplicate cargo CLI jobs are retired (#360, #361).
- **Dead execution strategies removed** from the core resolver
  (Standard/Tts/Llm) (#353).

---

## [0.3.0] - 2026-07-06

Local tool calling, Unity on OpenUPM, and honest cache clearing. The local
llama.cpp backend gains function/tool calling; the Unity SDK is re-platformed
onto a managed-only OpenUPM package that fetches its natives at import; and the
model-cache clear/discovery paths are corrected to report what they actually
remove.

### Changed

- **Unity SDK distribution moved to OpenUPM** (#321, #324). The Unity package now
  ships managed-only via the OpenUPM scoped registry (`ai.xybrid`); per-platform
  native libraries are downloaded from the GitHub Release at import by an editor
  resolver (SHA-256 verified) into `Assets/Xybrid/Plugins/`, **including the
  ~326 MB iOS slice** that previously required manual setup. **Breaking for Unity
  consumers:** the `#upm` git-branch install is replaced (install via OpenUPM or
  the `?path=/bindings/unity` git URL), and the `publish-upm` CI job is retired.
- **Model cache clearing reports what it removed** (#309). **Breaking:** `clear()`
  / `clear_model_roots()` now return the number of cache *roots* removed (was the
  scanned `.xyb` entry count, ~0 for the nested registry-bundle layout), and the
  CLI now warns when nothing was cached instead of always reporting success.
  `cache_root()` keeps `extracted/`, `hf/`, and `hf-hub/` co-located under the
  cache root for a bare relative `models` root instead of resolving them
  CWD-relative. `clear*` operations are documented as unsafe against concurrent
  loads.

### Added

- **Local tool calling for the llama.cpp backend** (#323): function/tool calls
  are parsed from local LLM output for LFM2 and Gemma-family models, with
  streaming tool-call continuation, an example, and a CLI REPL. See the
  tool-calling guide.
- **Unity native-library resolver + release bundles** (#321). An editor resolver
  downloads/verifies the per-platform natives on import and before player builds;
  CI publishes `xybrid-unity-native-<platform>-v<version>.zip` bundles + a
  SHA-256 manifest as release assets (managed by `cargo xtask package-unity-natives`).

### Fixed

- **Internal path-dep pins** realigned to the workspace version (#318).

---

## [0.2.2] - 2026-07-04

Structured output on-device. The local llama.cpp backend can now be constrained
to a grammar so small models (e.g. LFM2.5-230M) emit guaranteed-valid JSON for
data-extraction workloads, and that capability is exposed across every binding.

### Added

- **JSON-Schema / GBNF constrained decoding for the local llama backend**
  (#310): `GenerationConfig` gains a `grammar` field with chainable
  `with_grammar` / `with_json_schema` builders, backed by a new
  JSON-Schema→GBNF converter (`runtime_adapter::grammar`) covering the
  object / array / scalar / enum subset, including nullable (`["string","null"]`)
  fields and `\uXXXX` escapes. The grammar is prepended to the llama.cpp sampler
  chain at the single shared chokepoint, so all generate paths are constrained
  with no new type crossing the ABI. Ships with an end-to-end
  `lfm2_230m_grammar` example proving schema-valid receipt→JSON extraction on
  LFM2.5-230M where the unconstrained baseline fails. New
  `XybridError::Grammar` variant.
- **Grammar constraint exposed across all FFI surfaces** (#311): structured
  output now works from Swift, Kotlin, C, and Dart. The SDK re-exports
  `json_schema_to_gbnf` / `json_schema_str_to_gbnf` / `GrammarError`; the schema
  crosses the FFI boundary as text and is converted natively. Bolt (Swift /
  Kotlin), the C ABI (`xybrid_generation_config_set_grammar`,
  `xybrid_json_schema_to_gbnf`), and Flutter (`FfiGenerationConfig.grammar`,
  `jsonSchemaToGbnf`) all gain the `grammar` field and converter; committed
  Swift/Kotlin wrappers, the C header, and the FRB bindings are regenerated.

### Fixed

- **Compact JSON from schema→GBNF** (#310): the converter's whitespace rule
  allowed unbounded inter-token whitespace, letting a greedy model emit newlines
  until `max_tokens` (truncated output, `finish_reason=length`). The converter
  now emits compact (minified) JSON to remove the trap; output stays valid JSON.
- **Grammar converter robustness** (#310): NULL-check the llama sampler chain
  before use; error on non-object `properties` instead of silently matching
  `{}`; JSON-escape object keys before GBNF-escaping so control characters match
  their JSON-escaped form.

---

## [0.2.1] - 2026-06-25

The native VLM ships enabled. `0.2.0` landed the vision *foundation* — image
envelopes, preprocessing, and the mtmd backend in the codebase — but kept the
native VLM backend opt-in, so the default mobile/desktop binaries could not
actually run a vision-language model. `0.2.1` turns it on in every platform
preset: vision-language inference works out of the box, at a measured
~0.7–1.5 MiB stripped size cost.

### Added

- **Native VLM backend shipped enabled** (#296): `llm-llamacpp-vision`
  (llama.cpp's mtmd/clip) is now part of every platform preset
  (`platform-android` / `platform-ios` / `platform-macos` / `platform-desktop`),
  so the default XCFramework, Android AAR, Flutter/React Native natives, and CLI
  run vision-language models with no build-from-source step. The prebuilt-natives
  CI now publishes `vision` slices alongside `base`, so vision builds stay on the
  fast cached path instead of recompiling llama.cpp.

### Fixed

- **Unrecognized GGUF chat templates now render** (#304): when llama.cpp's
  hardcoded template matcher rejects a model's embedded chat template, xybrid
  falls back to a real Jinja engine (minijinja) to render it instead of failing
  — so GGUF models with custom or non-standard chat templates load and run
  correctly. Gated into `llm-llamacpp`, so non-llama builds pay zero cost.
- **Readable Apple FFI errors** (#296): `FfiError` now conforms to
  `LocalizedError`, so model-load and other low-level FFI failures surface their
  real message (e.g. a registry `ModelNotFound`) instead of the opaque
  "The operation couldn't be completed. (Xybrid.FfiError error 1.)".
- **Release tooling**: `version-sync` is now React-Native-aware (#298), and a
  spurious `bindings/flutter/rust/Cargo.lock` that broke dependency resolution
  was removed (#300).

---

## [0.2.0-rc1] - 2026-06-21

Release candidate for `0.2.0`. This is the stable `0.2.0` tree under a
prerelease tag — published across every distribution channel (crates.io,
pub.dev, Maven Central, SPM) so consumers can validate the vision/BoltFFI
release against real integrations before the final tag. No functional changes
from the `0.2.0` candidate — see the [0.2.0] entry below for the full change
set.

---

## [0.2.0-alpha] - 2026-06-19

Prerelease of `0.2.0` cut to validate the release pipeline and exercise the
new BoltFFI binding surface across every distribution channel (crates.io,
pub.dev, Maven Central, SPM) ahead of the stable tag. No functional changes
from the `0.2.0` candidate — see the [0.2.0] entry below for the full change
set.

---

## [0.2.0] - 2026-06-17

The vision release. xybrid gains an on-device multimodal stack — VLM inference,
real-time camera vision primitives, and streaming TTS — and the FFI surface is
re-platformed from UniFFI onto BoltFFI through a single shared facade. This is a
**breaking release** for binding consumers: the Swift / Kotlin / Java / C# / RN
bindings are now generated through `xybrid-bolt` + `xybrid-ffi-facade` rather
than UniFFI, and the run/envelope call shapes changed accordingly.

### Added

- **On-device vision foundation** (#245): VLM inference, real-time camera vision
  primitives, and streaming TTS land in the runtime. The vision pipeline is now
  unconditional rather than feature-gated (#263).
- **Vision envelopes through bolt** (#265): `Image` / `MultiPart` envelopes and
  typed capability errors are threaded through the BoltFFI bindings; generation
  config is now plumbed through `XybridModel.run` (#262).
- **Reachable streaming cancellation**: cancelling a streaming generation drives a
  real runtime abort end-to-end (`FfiCancellationToken` + options-aware streaming
  routing + sink-closed-as-cancel), so generation halts at the next token and
  releases the model lock. `UserCancelled` is the default abort outcome.
- **Preemptive cancel-and-replace slot** on the model handle: a new run can preempt
  the in-flight run (latest-frame-wins), so a live loop no longer head-of-line-blocks
  behind a stale frame.
- **Raw-frame `mtmd` path + `imageRaw` binding**: a packed-RGB `mtmd_bitmap_init`
  shim routes `ImageSource::Raw` through `mtmd` without per-frame JPEG re-encoding;
  the `imageRaw` envelope binding is exposed to Dart/FRB. The encoded `image` path
  is unchanged and remains the fallback.
- **Live-mode telemetry tagging + per-session sampler**: live inferences are tagged
  (`live_mode` + `frame_session_id`) and rate-limited by a per-session sampler
  (≈1 row/sec/session, TTL-bounded), so live sessions don't emit a telemetry row
  per frame.
- **Speculative cloud loader decision layer** (#250): `set_speculative_cloud` +
  `ModelLoader::with_speculative_cloud` / `will_speculate` let the loader begin a
  cloud execution while the local model is still downloading.
- **React Native binding** (#93, #260): a React Native binding, now ported onto
  BoltFFI alongside the other foreign-language bindings, with a runnable Expo
  example and an Android build-from-source CI gate (#294).
- **Async/suspend conveniences restored** (#269) for Swift and Kotlin load + run.
- **Model `warmup` / `unload` exposed on Flutter** (#293), filling the sync/async
  symmetry across the binding surface.

### Changed

- **FFI bindings migrated from UniFFI to BoltFFI** (#205) via a shared
  `xybrid-ffi-facade` — one canonical SDK→foreign-language translation feeding the
  Swift / Kotlin / Java / C# / WASM bindings. **Breaking** for binding consumers.
- **Executor decomposition**: LLM envelope and gen-config helpers deduped (#261),
  LLM telemetry extracted into `execution::llm_telemetry` (#251), and TTS chunking
  + audio crossfade extracted from the executor (#239).
- **iOS LiveVision example** migrated to the bolt `run()` shape (#267).
- **Docs**: docs site refreshed — restored deploys, surfaced hidden nav, added
  missing pages (#254); local-first foundation vs additive platform layer
  clarified (#248).
- **Release/CI**: `llama-cpp-sys` renamed to `xybrid-llama-sys` (#247) and both
  `xybrid-llama-sys` + `xybrid-llama` now publish to crates.io (#246); native
  build cache is warmed on master pushes (#268); Swift + Kotlin wrapper compiles
  are gated in CI (#275). A prebuilt-llama.cpp-slices pipeline on ghcr
  (compile-once/link-many) now covers Android (3 ABIs), iOS device + simulator,
  and Linux x86_64, cutting native build time from ~25 min to seconds
  (#281, #284–#286, #288, #289, #291).

### Fixed

- **BoltFFI CLI/runtime aligned to 0.25.3** (#276): a CLI/runtime skew mis-generated
  unit-ok `Result<(), E>` exports (model warmup/unload) as a `void` foreign function
  that dropped the error and leaked the result buffer; pinned in lockstep.
- **Android `.so` is strip-safe and 16 KB-page aligned** (#287): the bolt `.so` now
  links `c++_shared` + 16 KB alignment via a clang shim instead of a post-link
  patchelf step (which appended a LOAD segment AGP strip corrupted, crashing
  `dlopen` on 16 KB-page devices); guarded by a dlopen CI gate.
- **Kotlin image format validation** restored and `EnvelopeTest` fixed for the bolt
  envelope shape (#266); `displayMessage` `when()` made exhaustive over the new
  error variants (#273).
- **iOS-simulator bindgen** now passes clang the canonical simulator triple (#274),
  unblocking the cross-compile vision compile-check.
- **`tokens_out` emitted** on local LLM telemetry paths (#253).
- **`.npz` voice files detected** by magic header rather than extension (#252).
- **TTS text chunking is UTF-8-safe** (#249) — no longer splits multi-byte
  codepoints mid-character.

---

## [0.1.2] - 2026-06-06

A robustness and supply-chain hardening release. The headline is a sweeping
panic-safety pass across `xybrid-core` and `xybrid-sdk` — poisoned locks,
unchecked arithmetic, and non-contiguous tensors no longer abort the process —
plus a wider set of audio input formats and a leaner, restructured native build.
No public API changes.

### Added

- **Audio format detection for MP3, OGG, and FLAC** (#132): `AudioFormat::detect_format`
  now recognizes these container formats in addition to WAV.
- **Mono → stereo upmixing** in `prepare_audio_samples` (#141): mono inputs are
  upmixed to stereo when a model expects two channels.

### Changed

- **`llama.cpp` integration split** into `llama-cpp-sys` + `xybrid-llama` crates (#166),
  separating the `-sys` build from the higher-level backend.
- **`resolve_file_path` consolidated** into `execution::path` (#238); the SDK chains
  error causes via `#[source]` instead of stringizing them (#220).
- **Generated native libraries (~125MB) are no longer committed** (#226): they are
  built/downloaded rather than vendored into git.
- **CI**: each release now ships a CycloneDX SBOM (#230); the release flow unblocks
  pub.dev publishing, the merge gate, and draft re-creation (#218).
- **Deps**: `console` 0.15 → 0.16 (#29); `base64` 0.21 → 0.22 (#34).

### Fixed

- **Panic-safety hardening across core and SDK**: poisoned-lock recovery instead of
  panicking in the llama.cpp `is_loaded` context lock (#237), the telemetry-session
  lock (#236), the SDK telemetry locks (#234), the event-bus locks (#233), and the
  routing-engine lock (#228); `with_retry` no longer panics when the circuit is open
  for every attempt (#227).
- **Checked arithmetic** in the WAV chunk parser (#232) and the voice-codes length
  header (#231), and **non-contiguous ONNX output tensors** are now handled without
  panicking (#235).
- **Keep the Xybrid API key out of the process environment** (#214).
- **Keep the test-fixtures fallback out of release builds** (#225).
- **Honor `Retry-After` on registry `429` responses** (#134).

### Docs

- Added governance, maintainers, dependency, and release-verification docs (#224),
  plus an OpenSSF Best Practices badge (#221).
- Documented the two `candle` unsafe blocks with SAFETY comments (#229).
- Examples inject `apiKey` + `ingestUrl` via platform-native env vars (#219); install
  versions synced and the stale Pipelines concept page removed (#222).

### Known issues

- **iOS Simulator slice still missing from the published xcframework**
  ([#179](https://github.com/xybrid-ai/xybrid/issues/179)): unchanged from 0.1.0.
  Swift consumers building against the iOS Simulator on Apple Silicon still need the
  `useLocalNatives = true` workaround after vendoring the ORT iOS simulator slice.

### Consumer install lines

```swift
// Swift Package Manager
.package(url: "https://github.com/xybrid-ai/xybrid", from: "0.1.2")
```

```yaml
# Flutter / pub.dev
xybrid_flutter: ^0.1.2
```

---

## [0.1.1] - 2026-05-30

First patch on the 0.1.0 line. Headline is the new `Xybrid.init()` entry point —
anonymous-by-default telemetry wired up uniformly across every binding — plus a
round of FFI soundness/safety hardening across the C ABI.

### Added

- **`Xybrid.init()` builder with anonymous-by-default telemetry** (#188): a single
  SDK entry point that starts telemetry from an API key, anonymous unless configured
  otherwise. Brought to every binding in lockstep: Swift `Xybrid.initialize()` (#196),
  Kotlin `Xybrid.init()` (#201), Unity `XybridClient.Initialize()` (#202), and the
  Flutter bundled `init()` (#195, which also marks the old `initTelemetry` legacy).
- **Error retryability across bindings**: inherent `SdkError::is_retryable` /
  `retry_after` (#198), surfaced to Swift and Kotlin through UniFFI (#200).
- **Typed `XybridOutputType` enum** for the result output kind in the C FFI (#194).
- **Telemetry stamps `sdk_version` and `binding`** on every `PlatformEvent` (#183),
  so events are attributable to the SDK build and language binding that emitted them.

### Changed

- **SDK**: one shared blocking body backs pipeline `run` / `run_async` (#210);
  platform detection deduplicated to a single `cfg` ladder (#206).
- **FFI**: handle-lifecycle helpers consolidated behind a macro (#192).
- **Docs**: READMEs and reference docs aligned with the bundled `init()` telemetry
  (#204); the Flutter example reads `XYBRID_API_KEY` at init (#207); SAFETY comments
  added to every `llama_cpp` unsafe block and impl (#191).
- **CI**: workflow token permissions scoped to least privilege (#211); native build
  workflows skipped on markdown-only changes (#208); docs deploy only when `docs/`
  changes (#186); apple release-prep jobs parallelized, NDK cached (#184); verify-release
  SPM + Flutter version parsing tightened (#182).

### Fixed

- **Redact Xybrid's own api-key prefix in telemetry** (#209): the SDK no longer leaks
  the leading bytes of its own key into emitted events.
- **Cache TTL clock handling is now panic-safe** (#203): a backwards clock no longer
  panics the cache layer.
- **FFI soundness and panic-safety**:
  - removed the unsound `unsafe impl Sync` from `StreamCallbackCtx` (#187);
  - every `extern "C"` body now guards against panics unwinding across the C ABI (#185);
  - accessor strings are cached in handle state to fix a use-after-free contract (#189).

### Known issues

- **iOS Simulator slice still missing from the published xcframework**
  ([#179](https://github.com/xybrid-ai/xybrid/issues/179)): unchanged from 0.1.0.
  Swift consumers building against the iOS Simulator on Apple Silicon still need the
  `useLocalNatives = true` workaround after vendoring the ORT iOS simulator slice.

### Consumer install lines

```swift
// Swift Package Manager
.package(url: "https://github.com/xybrid-ai/xybrid", from: "0.1.1")
```

```yaml
# Flutter / pub.dev
xybrid_flutter: ^0.1.1
```

---

## [0.1.0] - 2026-05-27

Production release of the 0.1.0 line. No code changes since rc4 — this release closes the rc series and finalizes the release toolchain that was iterated through rc1 → rc4.

### Release infrastructure (since rc4)

- **SLSA build provenance attestations** (#178): Every release asset (XCFramework zip, Android `.so` zip, all CLI binaries) is now signed and recorded in GitHub's transparency log via Sigstore. Consumers verify with `gh attestation verify <file> --repo xybrid-ai/xybrid`.
- **Consumer-side resolution verification** (#177): `just verify-release <version>` spins up minimal consumer projects in a tmp dir for each registry (SPM / Cargo / Flutter pub.dev / Maven Central) and runs end-to-end resolution against the published artifacts. Also exercises an iOS Simulator xcodebuild against `examples/ios/XybridExample`.
- **pub.dev OIDC binding moved to GitHub Actions environment** (#176): The trusted-publisher binding now gates on a `pub-dev-publish` environment claim rather than a tag-pattern claim, decoupling pub.dev publishes from the workflow trigger type. (See [#179](https://github.com/xybrid-ai/xybrid/issues/179) follow-up — full automation of pub.dev publishes pending.)
- **`workflow_dispatch` recovery path on `release-publish.yml`** (#175): If the `pull_request: closed` event doesn't reach Actions (race condition, deleted PR, etc.) the publish flow can be re-run manually with `gh workflow run release-publish.yml --field tag=v<version>`. The publish-release step is gated on `isDraft=true` so it's a no-op when the release is already live.

### Cumulative highlights — what 0.1.0 ships (vs. 0.1.0-rc3)

Everything that landed in rc4 is in 0.1.0:

- **`InferenceMetrics` across every binding** (INF-15 series, #120, #131, #135, #138, #139, #142): typed per-inference CPU / memory / GPU / wall-clock metrics now visible from Rust SDK, Kotlin + Swift (UniFFI), Dart (`XybridResult`), and Unity (C FFI accessors). Surfaced in the bundled Flutter demos and Unity docs.
- **Streaming-LLM cloud fallback uses live device signals** (#121): real CPU / memory / thermal pressure feeds the routing decision instead of static thresholds.
- **`ModelWarmup` telemetry events** (#158 + #164): `XybridModel::warmup` emits dedicated `ModelWarmup` spans; warmup events drain on event boundaries so they don't bleed into subsequent inferences.
- **`streaming` field hoisted to top-level `PlatformEvent`** (#162): downstream consumers no longer descend into metadata to filter streaming events.
- **GGUF backend label defaults to `llamacpp`** (#119): unannotated GGUF bundles attribute correctly in telemetry instead of showing `unknown`.
- **`Denormalize` postprocessing step** (#133): inverse of `Normalize`, useful for round-tripping model output back into input-space coordinates.
- **Release-branch flow** (#169, #171, #173): replaces the tag-driven release. `release-prep.yml` + `release-publish.yml` keep master's SPM checksum in sync, eliminate force-moved tags, and stage every release through a reviewable PR + draft release.

### Fixed

- **SPM `branch: "master"` consumers** unblocked (#167, #169): the new release-branch flow keeps master's `Package.swift` `xybridFFIChecksum` in sync with the released xcframework. The recommended consumer line is now `from: "0.1.0"`, but `branch: "master"` works too.
- Streaming fast-path `ModelComplete` events restored (#137), orchestrator pipeline-frame events filtered at SDK bridge (#146), CLI REPL routes cached models locally (#165), warmup span collector drains on event boundary (#164) — all from rc4.

### Known issues — deferred to v0.1.1

- **iOS Simulator slice missing from the published xcframework** ([#179](https://github.com/xybrid-ai/xybrid/issues/179)): Swift consumers cannot build against the iOS Simulator on Apple Silicon without a workaround. Pre-existed in rc1 through rc4. Workaround: build locally with `useLocalNatives = true` after vendoring the ORT iOS simulator slice.
- **pub.dev publish requires one manual step**: `flutter pub publish -f` from a maintainer's machine after merging the release PR. Refactor tracked separately.

### Consumer install lines

```swift
// Swift Package Manager
.package(url: "https://github.com/xybrid-ai/xybrid", from: "0.1.0")
```

```yaml
# Flutter / pub.dev
xybrid_flutter: ^0.1.0
```

```toml
# Rust / crates.io
xybrid = "0.1.0"
```

```kotlin
// Kotlin / Maven Central
implementation("ai.xybrid:xybrid-kotlin:0.1.0")
```

```sh
# Unity / UPM
https://github.com/xybrid-ai/xybrid.git#upm
```

---

## [0.1.0-rc4] - 2026-05-26

### Added

- **`InferenceMetrics` on result types across every binding** (INF-15 — #120, #131, #135, #138): Typed per-inference metrics (CPU / memory / GPU / wall-clock) are now exposed on the SDK result type and threaded through to Kotlin + Swift (UniFFI), Dart (`XybridResult`), and Unity (C FFI accessors). Flutter demos and Unity docs now surface them end-to-end (#139, #142).
- **Live-signal routing for streaming cloud fallback** (#121): The streaming-LLM fallback policy now consumes real-time device pressure signals (CPU / memory / thermal) instead of static thresholds when deciding whether to spill to cloud.
- **`ModelWarmup` telemetry event** (#158): `XybridModel::warmup` now emits a dedicated `ModelWarmup` span; the CLI REPL routes its warmup through this event so first-token latency is attributable to warmup vs. inference.
- **`streaming` field hoisted to `PlatformEvent` top-level payload** (#162): Previously nested under metadata, now a top-level field so downstream consumers don't have to descend into the payload to filter streaming events.
- **GGUF backend label defaults to `llamacpp` on unannotated bundles** (#119): Telemetry events from bundles that don't carry an explicit backend tag now default to `llamacpp` rather than `unknown`, so dashboards correctly attribute GGUF traffic.
- **`Denormalize` postprocessing step in core** (#133): New core postprocessing primitive that inverts a `Normalize` step, useful for round-tripping model output back into input-space coordinates.

### Fixed

- **`ModelComplete` events on streaming fast-path inference** (#137): The streaming fast-path was skipping the `ModelComplete` emission, leaving downstream consumers waiting on a terminal event that never arrived. Now emitted on every path.
- **Orchestrator pipeline-frame events filtered at SDK bridge** (#146): Internal `PipelineFrame` events from the orchestrator no longer leak to binding consumers as opaque payloads.
- **REPL routes cached models locally** (#165): The CLI REPL was occasionally re-resolving cached models through the cloud router; it now short-circuits to the local cache when the model is present on disk.
- **`ModelWarmup` span collector drained on event boundary** (#164): Warmup spans were leaking into the subsequent event's batch; the span collector is now drained when `ModelWarmup` is published.
- **SPM consumers on `branch: "master"` no longer hit checksum mismatch** (#167, #169): The new release-branch flow keeps master's `Package.swift` `xybridFFIChecksum` in sync with the released xcframework asset. Tag-pinned (`exact:` / `from:`) and `branch: "swift"` consumers were unaffected; this fixes the `branch: "master"` case that had been silently broken since rc1.

### Build / CI

- **Release-branch flow** (#169, #171): New `release-prep.yml` + `release-publish.yml` workflows. A maintainer cuts `release/v<version>`, runs `just bump-version`, and pushes — CI builds every artifact, patches the SPM checksum back to the branch, creates a draft GitHub Release with all assets, and opens a PR to master. Merging the PR publishes the draft (tag created at merge commit) and publishes to crates.io / pub.dev / Maven Central. The legacy `release.yml` is kept as a `workflow_dispatch`-only break-glass.
- **`version-sync.sh` now bumps `bindings/flutter/rust/Cargo.toml`** (#173): `just bump-version` was silently leaving the Flutter rust crate behind because the crate hardcodes its version (cargokit hashes the file). The bump script now keeps it in sync; master's previously-stale rc1 version is brought up too.
- **`publish-crates` job pushes the four crates to crates.io** (#143, #145): `xybrid-macros`, `xybrid-core`, `xybrid-sdk`, and the `xybrid` umbrella now publish from the release workflow.
- **Discord notifications + contributor welcome workflow** (#147, #148): Release publish notifies the project Discord; new contributors get a welcome message on their first PR.

### Docs

- **Vision envelopes + multi-part user messages** (#123): SDK docs now cover the input shape for vision payloads and the multi-part message format.
- **`XYBRID_LLAMACPP_VERBOSITY` env var documented** (#156).
- **Doctest examples compile under `no_run`** (#168): All public-API doctests now compile cleanly even without runtime dependencies present, so `cargo test --doc` runs green in CI.
- **README install snippets bumped to 0.1.0-rc4** (this release, see also #157 for the rc3 equivalent).
- **New-contributor pointers** (#130): READMEs now point first-time contributors at the `good-first-issue` and area labels.

---

## [0.1.0-rc3] - 2026-05-16

### Added

- **Adaptive cloud fallback for streaming LLM** (#114): Streaming LLM pipelines can now transparently fall back to a cloud runtime when on-device generation stalls or errors mid-stream. New `RunOptions` controls expose the fallback policy on the SDK; the cloud runtime adapter, llama.cpp adapter, mistral adapter, and orchestrator authority layer all participate in the new flow.

### Fixed

- **Backend and quantization tags on streaming LLM spans** (#118): Telemetry spans emitted from streaming and chat-context LLM execution now carry backend and quantization labels (previously dropped on these code paths), so dashboards correctly attribute traffic to the runtime that actually served the request.
- **Hybrid LLM architecture support in llama.cpp adapter** (#109, #117): Skip KV prefix-reuse and broaden the recurrent-state gate so hybrid (Mamba / SSM-style) architectures load and run cleanly through the llama.cpp runtime adapter. Adds an `llm_context_integration` test to lock in the behavior.

### Build / CI

- **Inline Flutter publish in release workflow** (#116): The release workflow no longer composes `publish-flutter` as a reusable job — inlining it avoids the `actions/checkout@v6` ref-moved guard that was triggered by the rc2 manifest-checksum self-patch (which force-moves the tag).

---

## [0.1.0-rc2] - 2026-05-14

### Fixed

- **Apple device detection compile on non-Apple aarch64 targets** (#112): `detect_apple_device` in `xybrid-core` now compiles on `aarch64-linux-android` and `aarch64-unknown-linux-gnu`. The missing tail expression triggered E0317 on those targets, which silently blocked `Build Unity → Build Android Libraries` and the Release workflow's `Precompile Flutter (linux)` job in 0.1.0-rc1.

### Release

- **Flutter (pub.dev) and Unity (UPM)** ship for 0.1.0-rc2. Both were skipped in 0.1.0-rc1 because the aarch64 compile failure above blocked their upstream build jobs; no code/API changes in the Flutter or Unity bindings themselves.

### Build / CI

- **Release workflow self-patches the SPM manifest checksum** (#111): the XCFramework SHA computed by CI is now written into `xybridFFIChecksum` in `Package.swift`, committed, and the tag is force-moved to the patched commit. Removes the chicken-and-egg between the tag-time manifest and the CI-rebuilt zip bytes.

---

## [0.1.0-rc1] - 2026-04-30

### Added

- **Per-inference resource telemetry** (#53): `xybrid-core` exposes CPU / memory / GPU pressure metrics per inference and `xybrid-sdk` folds them into telemetry events; new `device::resource` module with pressure sampling and a Criterion bench.
- **Provider-agnostic prompt-cache token counts** (#52): Cloud LLM responses report `cache_creation` / `cache_read` token counts uniformly across providers; legacy field names continue to deserialize.
- **Registry telemetry header** (#60): `X-Xybrid-Client` header on registry calls advertises binding, SDK version, core version, platform, and enabled backends; honors `XYBRID_TELEMETRY_OPTOUT`. Binding identifier is wired through Flutter, Kotlin, Swift, Unity, and Rust; CLI gains `xybrid telemetry status`.
- **Unity / C# telemetry surface** (#56): `TelemetryConfig` API with Editor domain-reload guard, configuration sample scene, and Editor tests; C FFI exposes telemetry init / config / event hooks.
- **Swift Package Manager root manifest** (#62): Top-level `Package.swift` with a `useLocalNatives` toggle for switching between published binaries and local-built XCFrameworks; `set-natives-mode.sh` and `sync-spm-checksum.sh` helpers.
- **Localized docs**: Japanese README (#58) and Chinese localization for newly added documentation pages (#55).

### Fixed

- **Apple SPM MPS link** (#62): Corrected Metal Performance Shaders linker flags so the Apple SPM target builds cleanly against the unified XCFramework.

---

## [0.1.0-beta12] - 2026-04-20

### Added

- **LLM telemetry expansion** (#45): Swim-lane spans, device profile metadata, and Pipeline::run hardening build on the streaming telemetry landed in beta11.

### Fixed

- **Flutter Windows publish** (#48): Fixed backslash mangling in the Windows precompile CI job that was stripping `\a`, `\x` from `${{ github.workspace }}` when bash parsed the path, preventing Flutter native binaries from being published to pub.dev.
- **Example crate name collision** (#49): Renamed `voice_assistant_demo` in `xybrid-core` examples to avoid a conflict with the example of the same name in `xybrid-sdk`.

---

## [0.1.0-beta11] - 2026-04-19

### Added

- **LLM streaming telemetry** (#40): TTFT, decode/prefill TPS, and ITL metrics emitted by the SDK for both `llama_cpp` and `mistral` backends. Streaming paths in both backends hardened with regression coverage for `<think>...</think>` tag filtering.
- **Device struct** (#42): SDK exposes a `Device` struct with a stable cross-platform device identifier for telemetry and routing.
- **NeuTTS codec TTS** (#43): Codec-based TTS integration via the llama.cpp runtime adapter.
- **Actionable offline errors and cached-models fallback**: Offline load no longer trips the circuit breaker, `SdkError::Offline` now propagates through `xybrid-uniffi`, and the SDK falls back to the local cache with a clear error when the registry is unreachable.

### Fixed

- **Rust 1.95 clippy clean** (#41): Satisfied `collapsible_match` and `unnecessary_sort_by` lints introduced in Rust 1.95.

---

## [0.1.0-beta10] - 2026-04-07

### Added

- **CLI install scripts** (#19): Shell and PowerShell install scripts with installation guide
- **Chinese documentation**: Full Chinese localization for all documentation pages
- **CI hardening**: Dependabot grouping, concurrency groups, OpenSSF Scorecard audit

### Fixed

- **Passthrough model download**: Fix bare model download unpack for passthrough GGUF models
- **HuggingFace CLI feature**: Enable `huggingface` feature in CLI for all platforms
- **Install script release selection**: Fix release binary selection in install scripts

---

## [0.1.0-beta9] - 2026-04-02

### Added

- **Custom model loading** (#15): `fromDirectory()` exposed in all SDK bindings (Flutter, Kotlin, Swift, Unity), `fromHuggingFace()` in Rust SDK with auto-generated `model_metadata.json`, JSON Schema published
- **`xybrid init` command** (#18): Auto-generate `model_metadata.json` by inspecting ONNX/GGUF/SafeTensors model files
- **HuggingFace models in REPL mode** (#20): Use HuggingFace models directly in interactive CLI sessions
- **`xybrid run <file>` command**: Run inference directly on a model file
- **LFM2.5-350M model spec**: Liquid AI passthrough model added to registry
- **CLI UI refresh**: Updated welcome screen, improved token/latency display, general UI cleanup

### Fixed

- **Android arm64 performance regression**: Enable dotprod GEMM kernels (`GGML_CPU_ARM_ARCH=8.2`) — fixes 3-5x throughput drop on Cortex-A76+ devices (Snapdragon 855+, Tensor G1+)
- **Smart GGUF variant selection**: Better variant matching when loading from HuggingFace
- **Flutter binding version hash**: Fixed cargokit static hash not updating across releases
- **CI test gating**: Fixture validation and init tests now skip gracefully when model files are unavailable

---

## [0.1.0-beta8] - 2026-03-24

### Fixed

- **LLM model loading on Android**: Fixed "Unknown frame descriptor" error when loading passthrough GGUF models (gemma-3-1b, smollm2-360m, qwen-3.5-0.8b) — `load_from_registry_api` now uses `fetch_extracted()` to correctly handle both `.xyb` bundles and passthrough variants (#16)

---

## [0.1.0-beta7] - 2026-03-21

### Added

- **Android sample app overhaul**: Audio playback via `PcmPlayer`, improved `InferenceCard` and `ModelLoadingCard` UI components, updated model catalog

### Fixed

- **Android 16KB page alignment**: Added `-Wl,-z,max-page-size=16384` linker flag for Android targets to support 16KB page size devices
- **Android `libc++_shared.so` missing from APK**: Replaced broken symlinks with a `copyNdkLibs` Gradle task that copies from the NDK at build time (fixes pub.dev packaging)

---

## [0.1.0-beta6] - 2026-03-18

### Fixed

- **Android FP16 assembler**: Fixed FP16 assembler issue on Android builds
- **Android OpenSSL**: Fixed whisper OpenSSL pull on Android
- **Unity macOS and Linux builds**: Fixed build failures for Unity on macOS and Linux
- **Unity missing meta files**: Added missing Unity `.meta` files
- **Candle device module**: Added missing `Debug` import in candle device module
- **Android bindings cleanup**: Removed committed `.gradle/` files from Android bindings

### Changed

- **CI: Strip Android and Linux builds for Unity**: Reduced binary size by stripping symbols
- **CI: Removed iOS from UPM build** temporarily
- **Documentation updates**: Cleaned up READMEs, added X social link

---

## [0.1.0-beta5] - 2026-03-11

### Added

- **Qwen 3.5 support**: Updated vendored llama.cpp to support `qwen35` architecture (0.8B and 2B models)
- **Think tag stripping**: Automatically strips `<think>...</think>` reasoning blocks from Qwen 3.5 and similar models in both batch and streaming generation
- **`XYBRID_LLAMACPP_VERBOSITY` env var**: Surface llama.cpp C++ logs for debugging model load failures (set to 4 for full debug output)

### Changed

- **Vendored llama.cpp**: Updated from Jan 30 to Mar 11 2026 (adds qwen35, qwen3next architectures)
- **Improved error messages**: Model load failures now include file path and hint about unsupported architectures

---

## [0.1.0-beta4] - 2026-03-10

### Added

- **Swift SDK (UniFFI)**: Regenerated UniFFI bindings with full API surface — `XybridVoiceInfo`, `XybridGenerationConfig`, expanded error enum
- **Swift Package.swift binaryTarget**: Replaced source-based FFI target with `.binaryTarget` pointing to local XCFramework
- **XCFramework headers**: Added `-headers` flag to `xcodebuild -create-xcframework` in xtask for SPM module resolution
- **Module map**: Created `module.modulemap` for `xybrid_uniffiFFI` clang module
- **System framework linking**: Metal, MetalPerformanceShaders, MetalPerformanceShadersGraph, CoreML, Accelerate, Security, libc++
- **iOS example app rewrite**: Real SDK integration — removed all mock/simulated code, uses real `import Xybrid` with model loading, voice picker, and audio playback
- **Swift release workflow**: `publish-swift` job builds XCFramework, computes checksum, publishes URL-based Package.swift to `swift` orphan branch
- **Unity platform .meta files**: Import settings for all target platforms (Windows, Linux, Android ABIs, iOS static lib)
- **UPM branch CI**: Publishes `upm` branch with pre-built native libraries for Unity Package Manager

### Changed

- **Unity CI**: Updated `build-unity.yml` to wait for release to exist before publishing
- **xtask**: Updated library name detection to use target triple instead of host OS for cross-compilation

---

## [0.1.0-beta3] - 2026-03-07

### Added

- **Unity CI pipeline** (`build-unity.yml`): Automated native library builds for all Unity platforms (macOS arm64, Windows x86_64, Linux x86_64, iOS arm64, Android arm64/armv7/x86_64)
- **UPM branch distribution**: CI publishes `upm` branch with pre-built native libraries for Unity Package Manager Git URL install (`https://github.com/xybrid-ai/xybrid.git#upm`)
- **Unity platform .meta files**: Import settings for all target platforms (Windows, Linux, Android ABIs, iOS static lib)
- **C# bindings sync check**: CI validates `NativeMethods.g.cs` stays in sync with `xybrid-ffi`
- **`cargo xtask build-unity`**: New subcommand for building Unity native libraries locally
- **Unity SDK packaging**: `xybrid-unity-sdk-<version>.tar.gz` attached to GitHub Releases
- **Android cargo-ndk support**: `build-ffi` uses cargo-ndk for Android cross-compilation (matches Kotlin/Flutter CI)

### Fixed

- Fixed library name detection in xtask to use target triple instead of host OS for cross-compilation
- Removed x86_64-apple-darwin from Unity targets (ORT has no prebuilt binaries; arm64 via Rosetta 2)

---

## [0.1.0-beta2] - 2026-03-06

### Fixed

- Reverted to ort `2.0.0-rc.11` to resolve compatibility regressions from rc.12

---

## [0.1.0-beta1] - 2026-03-04

### Added

- **CLI modular refactor**: Split monolithic `main.rs` into modular command files
- **Bundle download**: `xybrid fetch` now supports direct `.xyb` bundle downloads
- **Missing model warnings**: CLI warns when referenced models are not cached
- **Pass-through model resolution**: Models resolve through registry transparently
- **ORT upgrade**: Upgraded to ort 2.0.0-rc.12 (reverted in beta2)
- Chinese README translation (`README.zh-CN.md`)

### Changed

- Updated version-sync.sh tooling
- Updated API reference documentation
- Unity build artifacts updated

---

## [0.1.0-alpha8] - 2026-03-01

### Added

- **OpenPhonemizer support**: New phonemizer backend option (#10)
- **Per-model chunk sizing**: Model metadata can now specify chunk size for execution
- **Unified API contract**: Added `api-surface.yaml` and `api-contract-check.sh` for SDK contract validation
- **Telemetry integration tests**: OpenTelemetry span exporter (`UreqSpanExporter`) in xybrid-sdk
- **OpenTelemetry API**: Added tracing API to xybrid-core
- **KittenTTS Micro 0.8**: New model fixture
- Chinese README (`README.zh-CN.md`)

### Changed

- Improved G2P / dictionary quality
- Adaptive LLM defaults for Android (performance tuning)
- Telemetry cleanup and integration test improvements

### Fixed

- Removed `opt_level()` and environment variable usage in tests
- Fixed integration test model fixtures

---

## [0.1.0-alpha7] - 2026-02-18

### Added

- **GenerationConfig SDK propagation**: Surfaced `GenerationConfig` (temperature, top_p, max_tokens, min_p, top_k, repetition_penalty, stop_sequences) through all three SDK bindings
  - Flutter/Dart: `GenerationConfig` class with `greedy()` / `creative()` presets, optional `config` parameter on all run/streaming methods
  - Kotlin/Android: `XybridGenerationConfig` UniFFI Record with `GenerationConfigs.greedy()` / `creative()` presets
  - Unity/C#: `GenerationConfig : IDisposable` with opaque handle pattern, setter methods, `Greedy()` / `Creative()` factories

### Fixed

- Rust SDK `run_async()` now accepts `Option<&GenerationConfig>` (was hard-coded to `None`, blocking Kotlin config passthrough)
- Fixed LLM generation max tokens on macOS

---

## [0.1.0-alpha6] - 2026-02-20

### Added

- **Flutter pub.dev preparation**: Prepared `xybrid_flutter` for pub.dev publication
- **Flutter model status APIs**: Exposed model status query APIs in Flutter SDK
- **ORT binary externalization**: Externalized ORT binaries from Flutter package (36MB → 137KB)

### Fixed

- Flutter publish configuration fixes
- Model offloading memory issue resolved

---

## [0.1.0-alpha5] - 2026-02-16

### Added

- **TTS quality improvements** (#9): Silence tokens, center-break chunking, voice mixing, CJK punctuation, inter-chunk crossfading, configurable speed
- **KittenTTS Integration V1.0 Prep**: Fixed phonemizer mismatch (CmuDict → Misaki), Python parity validation
- **Composable model system**: Pluggable phonemizer backends for TTS

### Fixed

- Phonemization token mapping fixes
- Backend phonemization boundary fixes
- Regenerated UniFFI Kotlin bindings

---

## [0.1.0-alpha4] - 2026-02-14

### Added

- **Kokoro TTS quality parity**: Closed quality gap with official Python pipeline (#8)
- **Swift/Kotlin voice selection**: Voice selection support in Apple and Kotlin SDKs
- **Unity TTS and voice support**: Full TTS pipeline with voice selection in Unity SDK

### Fixed

- Resolved chat template token leaks in LLM output
- Converted broken doctests from `no_run` to `ignore` across all crates
- Resolved all CI clippy failures

### Changed

- Documentation cleanup across README, Kotlin docs
- CI workflow updates

---

## [0.1.0-alpha3] - 2026-02-12

### Added

- **Kotlin Android SDK**: Real inference via UniFFI + TemplateExecutor with ORT bundling
- **Metadata generation tooling**: Automated model metadata generation
- **Flutter remote usage example**: Example demonstrating remote model loading
- **Unity iOS build support**: C FFI library building for iOS targets
- **min_p sampling**: Added to llama.cpp sampler chain (default 0.05)

### Fixed

- **Thread safety**: Removed unsafe `impl Sync for LlamaContext`, added Mutex wrapping
- **Multi-token EOG**: `llama_vocab_is_eog()` for Llama 3, Gemma, Qwen end-of-generation detection
- **llama.cpp audit fixes #4–#13**: Comprehensive wrapper audit
- **Hot loop optimization**: Hoisted `candidates_data` allocation out of generation hot loop
- **Callback ordering**: Check end-of-generation BEFORE emitting to callback
- **flash_attn_type**: Use enum for context params instead of raw values
- **Windows CRT mismatch**: Static CRT (/MT) for llama_wrapper to match esaxx-rs
- **Windows MSVC CRT**: Resolved CRT mismatch for CLI builds
- **Git Bash CFLAGS**: Use `-MD` not `/MD` to prevent path mangling
- Unity build folder output directories corrected
- llama.cpp pub cache failure resolved
- Release build failures across all platforms (#6)

### Changed

- Updated Kotlin bindings publish configuration
- Updated `libxybrid_ffi.dylib` for latest SDK
- Updated LLM demo screen in Flutter example app
- CI workflow updates (test-ci.yml, release.yml)

---

## [0.1.0-alpha2] - 2026-02-10

### Added

- Unity macOS build artifacts
- Sample and integration test cleanup

### Fixed

- Prevented heap corruption in llama.cpp when prompt exceeds 512 tokens

---

## [0.1.0-alpha1] - 2026-02-09

### Added

- **Version bump tooling**: `version-sync.sh`, `just version`, `just bump-version`
- **Unity C# SDK**: Exposed xyb bundler to C# library, updated to latest APIs
- **Open source community files**: CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md, GitHub templates
- **README overhaul**: SDK hierarchy, Quick Start, Models by task, Features matrix
- **Documentation lean-down**: Restructured internals to concepts, cleaned up docs
- **CI infrastructure**: sccache, FRB binary caching, FRB staleness check, workflow_dispatch
- **Flutter precompile configuration**

### Fixed

- Force `/MD` (dynamic CRT) on Windows builds to fix esaxx-rs
- Added missing `-std=c++17` in cc-rs build
- FRB install fixes
- Removed `NativeMethods.Bundle.cs`

### Changed

- Converted llama.cpp to submodule
- Replaced cloning with submodule in builds

---

## [0.1.0] - 2026-01-27

First production release of xybrid - a hybrid cloud-edge ML inference orchestrator.

### Added

#### CLI

- `xybrid models list` - List models from registry
- `xybrid models search <query>` - Search models
- `xybrid models info <id>` - Show model details
- `xybrid plan <pipeline.yaml>` - Show execution plan
- `xybrid fetch --model <id>` - Download model with progress
- `xybrid fetch <pipeline.yaml>` - Pre-download pipeline models
- `xybrid cache list` - Show cached models
- `xybrid cache status` - Cache statistics
- `xybrid cache clear` - Clear cache
- `xybrid run <pipeline.yaml>` - Execute pipeline
- `xybrid run --model <id>` - Direct model execution from registry
- `xybrid run --voice <index>` - TTS voice selection
- `xybrid run --output <file>` - Save output (WAV/text/JSON)
- `xybrid run --trace` - Execute with tracing

#### Core Runtime

- ONNX Runtime execution with preprocessing/postprocessing
- Whisper ASR with Metal acceleration (macOS/iOS)
- Metadata-driven model execution
- Policy-based orchestration with offline-first routing
- CoreML/ANE acceleration for Apple devices

#### LLM Inference

- Local LLM execution for GGUF models
- Desktop: CPU, Metal (macOS), CUDA (Linux/Windows)
- Android: Optimized for ARM devices
- Runtime backend selection via model metadata

#### SDK

- `PipelineRef::from_yaml()` - Instant YAML parsing
- `Pipeline::load_models()` - Model preloading with progress
- `Pipeline::run()` - Execute inference
- `RegistryClient` - Model discovery, resolution, and caching
- Telemetry with batching

#### Preprocessing

- `AudioDecode` - WAV bytes to float samples
- `Phonemize` - Text to phoneme tokens
- `Tokenize` - Text tokenization

#### Postprocessing

- `CTCDecode` - Logits to text transcription
- `TTSAudioEncode` - Waveform to PCM audio bytes
- `ArgMax` - Classification output

### Models Supported

- **Kokoro-82M** (TTS) - 24 voices
- **KittenTTS-nano** (TTS) - Lightweight
- **Whisper-tiny** (ASR) - Real-time capable
- **Wav2Vec2-base-960h** (ASR) - English
- **all-MiniLM-L6-v2** (Embeddings) - 384-dim vectors
- **MobileNetV2** (Vision) - 6.8x ANE speedup
- **Qwen 2.5 0.5B** (LLM) - On-device chat

### Platform Support

| Platform | ASR/TTS/Vision | LLM | Hardware Acceleration |
|----------|----------------|-----|----------------------|
| macOS arm64 | ✅ | ✅ | CoreML ANE, Metal GPU |
| macOS x86_64 | ✅ | ✅ | CoreML GPU |
| Linux x86_64 | ✅ | ✅ | CUDA |
| Windows x86_64 | ✅ | ✅ | CUDA |
| Android arm64 | ✅ | ✅ | CPU (NNAPI planned) |
| iOS arm64 | ✅ | Planned | CoreML ANE, Metal GPU |

## Roadmap

### Planned

- Android NNAPI execution provider
- MLX runtime for Apple Silicon
- Voice cloning support
- Streaming TTS
