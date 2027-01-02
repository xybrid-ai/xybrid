# Xybrid Swift SDK (iOS)

Native iOS SDK for [Xybrid](https://github.com/xybrid-ai/xybrid), providing on-device ML inference via BoltFFI-generated Swift bindings.

## Installation

### Swift Package Manager (Recommended)

Add Xybrid to your Xcode project:

1. In Xcode, select **File > Add Package Dependencies...**
2. Enter: `https://github.com/xybrid-ai/xybrid`
3. Set **Dependency Rule** to **Up to Next Major Version** → `0.26.0`
4. Select the **Xybrid** library product

Or add it to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/xybrid-ai/xybrid", from: "0.26.0")
]
```

Then add the dependency to your target:

```swift
.target(
    name: "YourApp",
    dependencies: ["Xybrid"]
)
```

## Usage

```swift
import Xybrid

// Once, at app launch. Runs locally as-is; an `apiKey` authenticates the cloud
// gateway but exports nothing (see "Observability" below).
Xybrid.initialize()

// Describing the source is cheap; load() is the explicit async boundary.
let model = try await Xybrid.model("kokoro-82m").load()

// Create an envelope for TTS
let envelope = XybridEnvelope.text(
    text: "Hello, world!",
    voiceId: "af",
    speed: 1.0
)

// Run inference without blocking the caller's executor.
let result = try await model.runAsync(envelope: envelope)

// Access the result (a failed run throws instead of returning one)
if let audioBytes = result.audioBytes {
    // Play or save the audio
}
```

### Streaming tokens

For a chat UI, stream an LLM's answer as it is generated instead of waiting for
`runAsync`:

```swift
let model = try await Xybrid.model("qwen3-0.6b").load()

for try await token in model.streamTokens(envelope: XybridEnvelope.text("Tell me a joke")) {
    print(token.token, terminator: "")
}
```

`streamTokens` returns an `AsyncSequence` of `XybridStreamToken`. Cancelling the
task that consumes it, or breaking out of the loop, stops generation at the
next token.

### Loading a local GGUF file

A llama.cpp GGUF file the app downloaded loads directly, with no
`model_metadata.json` to write:

```swift
let model = try await Xybrid.model(.modelFile(ggufURL)).load()
```

`load()` generates `model_metadata.json` from the GGUF header and writes it
next to the file, unless one is already there. The generated file caps the
context at 4,096 tokens; raise its `context_length` for longer chats. Put each
GGUF in its own directory inside the app container, such as Application
Support: the app bundle is read-only, and a `model_metadata.json` already in
the directory is used as is, so a second GGUF there would load the first one's
model. Copy a file the user picks into the app container before loading it.

### Speech (Phonon / Kitten TTS 2)

From 0.24.0, the release XCFramework links the zzz speech engine into both
slices, so iOS devices run Phonon and Kitten TTS 2 on-device, as does the arm64
iOS Simulator on Apple Silicon Macs. 0.23.0 and earlier ship without it: there
the registry does not serve `phonon-31m-en` and a Kitten bundle fails to load
(`XybridError.unsupportedBackendCapability`). A local build of
`//bindings/apple:XybridFFI` has no speech either (see
[The release XCFramework](#the-release-xcframework-speech-and-notices)).

Both models return raw PCM16 little-endian audio, 24 kHz mono:

```swift
import Foundation
import Xybrid

// Phonon: phonon-31m-en from the registry; `voice` picks one of its voices.
let phonon = try await Xybrid.model("phonon-31m-en").load()
let hello = try await phonon.runAsync(
    envelope: XybridEnvelope.text("Hello from Phonon.", voice: "easton"))
let pcm = hello.audioBytes

// Kitten TTS 2: a local directory holding the four bundle files beside a
// model_metadata.json with a ZzzEmbed template.
let kittenDir = URL.applicationSupportDirectory
    .appendingPathComponent("kitten-tts-2", isDirectory: true)
let kitten = try await Xybrid.model(.directory(kittenDir)).load()
let speech = try await kitten.runAsync(envelope: XybridEnvelope.text("Hello from Kitten."))
```

[Phonon speech](../../docs/sdk/PHONON.md) lists Phonon's voices and options.
The Kitten bundle's files, checksums and `model_metadata.json` are in the
[Unity Kitten sample](../unity/Samples~/KittenTts/README.md); keep
`accelerate` false on iOS (the engine accepts it on macOS only) and measure
`threads` on the target device.

To play audio while it is synthesized, pull a stream. `streamNext` blocks until
the next event, so call it off the main actor:

```swift
let cancel = XybridCancellationToken()
let streamId = try phonon.runStream(
    envelope: XybridEnvelope.text("Hello from Phonon."), options: nil, cancel: cancel)
defer { phonon.streamClose(streamId: streamId) }
streaming: while true {
    let event = try phonon.streamNext(streamId: streamId)
    switch event.kind {
    case .audio:
        if let chunk = event.audio {
            // chunk.pcm: PCM16 LE at chunk.sampleRate and chunk.channels.
        }
    case .token:
        break
    case .complete:
        break streaming
    }
}
let result = try phonon.streamResult(streamId: streamId)
```

Each `.audio` chunk starts where the previous one ended (`firstSample` counts
samples per channel). The final result repeats no audio; its envelope metadata
carries `tts_status`, `completed` for a finished run. Calling `cancel.cancel()`
from another thread stops synthesis: no `.audio` event follows, the stream ends
with `.complete`, `tts_status` is `cancelled`, and the model stays usable.

The engine's runtime terms and upstream licenses (fourteen files) ship in the
release zip, `XybridFFI-v<version>.xcframework.zip`, under
`XybridFFI.xcframework/Notices/zzz/`, for example
`Notices/zzz/RUNTIME_TERMS.md`, `Notices/zzz/THIRD_PARTY_NOTICES.md` and
`Notices/zzz/LICENSES/Zig-MIT.txt`. An app that ships the framework must
ship these notices too. [Third-party notices](#third-party-notices) shows how.
The Apache-2.0 license covers xybrid's own sources. The engine linked into
both slices has its own runtime terms and licenses.

### Third-party notices

The XCFramework's `Notices/` folder contains llama.cpp's `llama/NOTICE`,
the ONNX Runtime license and third-party notices under `onnxruntime/`, and
the speech engine's fourteen notices under `zzz/` in speech builds.
Swift Package Manager links the slices but leaves the notices in the
download folder. Copy the whole folder into your app. The React Native pod
does this automatically in `XybridNotices.bundle/Notices/`.

Published XCFrameworks through v0.26.0 lack the ONNX Runtime texts. If you
ship one of those versions, include the [license](https://github.com/microsoft/onnxruntime/blob/v1.23.2/LICENSE)
and [third-party notices](https://github.com/microsoft/onnxruntime/blob/v1.23.2/ThirdPartyNotices.txt)
in your app's open-source notices.

Add a Run Script build phase to the app target (Build Phases, +, New Run Script
Phase), untick "Based on dependency analysis" so it runs on every build, and
paste:

<!-- spm-notices-script: tools/scripts/tests/test_spm_notices_script.py runs this block -->
```bash
set -euo pipefail
# Xcode resolves the package's binary target under SourcePackages/artifacts,
# beside Build/ in this project's derived data. XYBRID_SOURCE_PACKAGES names
# another SourcePackages folder.
artifacts="${XYBRID_SOURCE_PACKAGES:-${BUILD_DIR%/Build/*}/SourcePackages}/artifacts/xybrid"
framework=$(find "$artifacts" -maxdepth 3 -type d -name XybridFFI.xcframework -print -quit 2>/dev/null || true)
if [ -z "$framework" ] || [ ! -f "$framework/Notices/llama/NOTICE" ]; then
  echo "error: Xybrid's notices were not found under $artifacts" >&2
  exit 1
fi
destination="${TARGET_BUILD_DIR}/${UNLOCALIZED_RESOURCES_FOLDER_PATH}/XybridNotices"
rm -rf "$destination"
mkdir -p "$destination"
cp -R "$framework/Notices/." "$destination/"
```

The app then holds the entire tree under `XybridNotices/`
(`Bundle.main.url(forResource: "XybridNotices", withExtension: nil)`).
The build fails if it cannot find `llama/NOTICE`. The script reads the package's
download folder, so turn off User Script Sandboxing for the app target
(`ENABLE_USER_SCRIPT_SANDBOXING = NO`, on by default for targets created in
Xcode 15 or later). When packages are not resolved under
`<derived data>/SourcePackages` (`xcodebuild -clonedSourcePackagesDirPath
<dir>`, a `SYMROOT` override, or a Legacy, Shared or Custom build location in
the workspace settings), pass the folder as `XYBRID_SOURCE_PACKAGES=<dir>`, on
the `xcodebuild` command line or as a build setting; the script stays the same
for every build.

Instead of a script, you can unzip the release asset
`XybridFFI-v<version>.xcframework.zip` and add its
`XybridFFI.xcframework/Notices` folder to the app target. In Xcode 16 or later,
add it with "Create folders", select it, and set Build Rules to "Apply Once to
Folder" in the File inspector; otherwise Xcode copies its files loose into the
app. In earlier Xcode, choose "Create folder references". The app then holds
the entire `Notices/` tree. Take the folder again on every Xybrid update.

### Reasoning (thinking models)

Reasoning models (metadata `reasoning: true`, e.g. `lfm2.5-1.2b-thinking`)
produce a chain-of-thought before their answer. Xybrid keeps it out of the
answer text and surfaces it on `reasoningContent` — `nil` for non-thinking
models. Nothing to enable; just read it if you want it.

```swift
let model = try await Xybrid.model("lfm2.5-1.2b-thinking").load()
let result = try await model.runAsync(envelope: XybridEnvelope.text(
    "Is 97 a prime number? Reason, then answer."))

if let answer = result.text { print("Answer:", answer) }
if let reasoning = result.reasoningContent { print("Reasoning:", reasoning) }
```

### Observability (OpenTelemetry)

Export is off until you start it; an API key alone does not enable it. Once
started, each run is exported as an OpenTelemetry trace, with prompts and
outputs included unless you call `.metadataOnly()`.
Key prefixes and scopes, what gets exported, and provisional workspaces:
[API keys](https://docs.xybrid.dev/en/docs/concepts/api-keys).

```swift
// Traces to Xybrid (get a key at console.xybrid.dev)
try Xybrid.Observability.xybrid(apiKey: key)
    .service("MyApp", version: "1.4.0")
    .start()

// Or traces, metrics, and logs to any OTLP/HTTP endpoint (OpenTelemetry Collector)
try Xybrid.Observability.otlp(endpoint: "http://collector:4318")
    .metadataOnly()
    .start()

// Join your own trace, and tag the run with your conversation id
let result = try await model.runAsync(
    envelope: envelope,
    options: .make(traceparent: currentTraceparent, conversationId: chatId)
)

// Link user feedback to the run's trace (needs the OTLP preset's logs signal)
if let observation = result.observation {
    try Xybrid.Observability.recordFeedback(for: observation, score: 1, label: "thumbs_up")
}

// Before the app suspends
try await Xybrid.Observability.flushAsync()
```

`Xybrid.Observability.stats` reports accepted, exported, dropped, failed, and
pending counts per signal (`traces`, `logs`, `metrics`); after `shutdown` they are
the session's final counters (what the shutdown failed or dropped included)
until the next `start()`. A flush or shutdown that
cannot deliver everything throws `XybridError.telemetryDelivery`; the inference
already succeeded, so do not rerun it. `suppressTrace: true` in
`XybridRunOptions.make(...)` skips the detailed trace for one run. For a camera
or microphone loop, pass the same `frameSessionId` on every run of the loop:
each frame is counted in metrics, and detailed traces are kept for roughly one
frame per `setLiveTraceIntervalMs` per session. Pipelines
take the same trace fields and return `observation` references for the workflow
and each stage; ASR sessions take them through
`XybridStreamingConfig.default.observed(by:)` or
`voiceActivity(modelDir:observation:)`, and `flush()` returns the session's
reference.

Record work Xybrid does not run itself (a tool, another runtime's inference)
with a manual operation. Pass `context()?.childOptions` to its children. The
first terminal call wins, and releasing an unfinished one cancels it without
flushing:

```swift
try await Xybrid.Observability.withWorkflow("answer-question") { workflow in
    let call = XybridToolCallInfo(name: "search", callId: nil, toolType: nil,
                                  description: nil, argumentsJson: #"{"q":"otel"}"#)
    let tool = try Xybrid.Observability.startTool(call, options: workflow.context()?.childOptions)
    try tool.recordResult(resultJson: #"{"hits":3}"#)
    tool.complete()
}
```

`withWorkflow` completes on return, cancels on `CancellationError`, and fails
with the label `application_error` (never the error text) otherwise.

`Tests/XybridTests/ObservabilityRuntimeTests.swift` runs the shared
[observability runtime scenario](../../tools/scripts/observability_capture/scenario.md)
through this API against a local OTLP receiver. It skips unless the scenario
driver supplies the receiver, which the `Run observability scenario (iOS
Simulator)` step of `build-apple.yml`'s `Build XCFramework` job does. To run it on a Mac, with the local
xcframework unzipped (see below) and a booted simulator:

```bash
./bindings/apple/scripts/set-natives-mode.sh --set-local
SIM_ID=<booted simulator UDID>   # xcrun simctl list devices booted
python3 tools/scripts/observability_capture/run_scenario.py --binding swift --out-dir out/swift -- \
  env "TEST_RUNNER_XYBRID_SCENARIO_ENDPOINT={endpoint}" \
      "TEST_RUNNER_XYBRID_SCENARIO_EXPECTATIONS={expectations}" \
      "TEST_RUNNER_XYBRID_SCENARIO_WORKDIR={workdir}" \
  xcodebuild test -scheme Xybrid -destination "platform=iOS Simulator,id=$SIM_ID" \
    -only-testing:XybridTests/ObservabilityRuntimeTests CODE_SIGNING_ALLOWED=NO
./bindings/apple/scripts/set-natives-mode.sh --set-remote   # before committing
```

`xcodebuild` passes a variable to the simulator's test runner only with the
`TEST_RUNNER_` prefix, which it strips.

### Available Types

| Type | Description |
|------|-------------|
| `ModelSource` | Registry, bundle, directory, local GGUF file, or Hugging Face model location |
| `ModelLoader` | Cheap model reference; call `load()` to perform I/O |
| `XybridModel` | A loaded model ready for inference |
| `XybridEnvelope` | Input data container (audio, text, embedding, image, or multi-part user message) |
| `XybridResult` | Inference result with output data (a failed run throws `XybridError`) |
| `XybridError` | Error enum for error handling |

### Creating Envelopes

```swift
// Text-to-Speech input
let ttsEnvelope = XybridEnvelope.text(
    text: "Convert this to speech",
    voiceId: "af",     // Optional voice ID
    speed: 1.0         // Optional speed multiplier
)

// Speech-to-Text input
let asrEnvelope = XybridEnvelope.audio(
    pcmData: audioData,
    sampleRate: 16000,
    channels: 1
)

// Embedding input
let embeddingEnvelope = XybridEnvelope.embedding(
    data: [0.1, 0.2, 0.3]
)

// Vision-language input
let image = try XybridEnvelope.image(imageData, format: "jpeg")
let prompt = try XybridEnvelope.userMessage(
    "Describe this image",
    images: [image]
)
```

For larger VLM variants, validate on iPhone 15 Pro or newer. Smaller devices should use
capability checks before loading a vision bundle so unsupported paths fail with a clear
runtime error instead of an opaque memory pressure failure.

## Structure

The Swift package manifest is the repo-root [`Package.swift`](../../Package.swift),
not a file in this directory. It serves both SPM consumers and local
development; its `useLocalNatives` flag picks the xcframework.

```
apple/
├── BUILD.bazel                      # Bazel targets for XybridFFI.xcframework
├── Sources/
│   └── Xybrid/                      # Swift source
│       ├── Xybrid.swift             # Public API, extensions, type aliases
│       └── xybrid_bolt.swift        # BoltFFI-generated Swift bindings (DO NOT EDIT)
├── Tests/
│   └── XybridTests/                 # Swift unit tests (the XybridTests target)
├── include/
│   └── xybrid-bolt.h                # BoltFFI-generated C header the xcframework ships (DO NOT EDIT)
├── scripts/                         # set-natives-mode.sh, sync-spm-checksum.sh, gen-bolt-bindings.sh, ...
└── XCFrameworks/                    # Local-dev unzip target for the Bazel-built xcframework
    └── XybridFFI.xcframework/       # (gitignored; unzipped from bazel-bin)
```

## Supported Platforms

| Platform | Minimum Version |
|----------|-----------------|
| iOS (device and Simulator, arm64) | 16.0 |

Building an app against the package needs Xcode 15.3 or later (Swift 5.10).
The package declares iOS only. The xcframework ships no macOS slice; for a
macOS app, use the [Flutter SDK](../flutter/) (macOS 14+ on Apple Silicon) or
the [Rust crate](../../crates/xybrid/).

## Building the XCFramework

This section is for local development only. Apps that add the package with SPM
get the release XCFramework automatically: with `useLocalNatives = false`, the
committed state, SPM downloads `XybridFFI-v<version>.xcframework.zip` from the
GitHub release.

### Prerequisites

| Tool | Required Version | Installation |
|------|------------------|--------------|
| Xcode | 15.3+ | Mac App Store |
| Bazel (via bazelisk) | per `.bazelversion` | `brew install bazelisk` |
| Xcode Command Line Tools | Latest | `xcode-select --install` |

### Building

The xcframework builds with Bazel (which brings its own Rust toolchain — no
rustup targets needed). Install Bazel via
[bazelisk](https://github.com/bazelbuild/bazelisk) (`brew install bazelisk`),
then:

```bash
# From the xybrid repo root
bazel build --config=ios //bindings/apple:XybridFFI

# Unzip it where the Swift package's local-natives mode looks
unzip -o bazel-bin/bindings/apple/XybridFFI.xcframework.zip -d bindings/apple/XCFrameworks

# Point the root Package.swift at the local xcframework
./bindings/apple/scripts/set-natives-mode.sh --set-local
```

This produces `XCFrameworks/XybridFFI.xcframework` containing:
- iOS device (arm64)
- iOS simulator (arm64)

This build has no speech engine. The release XCFramework links it (see
[The release XCFramework](#the-release-xcframework-speech-and-notices)); to
build that locally, see
[Speech runtime tests](#speech-runtime-tests-phonon-kitten-tts-2).

Without `--set-local`, the package keeps using the release xcframework, not your
build. `useLocalNatives = true` is for local development only. Toggle back to
remote mode before committing:
`./bindings/apple/scripts/set-natives-mode.sh --set-remote`.

### Build Output

After a successful build:

```
bindings/apple/XCFrameworks/
└── XybridFFI.xcframework/
    ├── Info.plist
    ├── Notices/llama/NOTICE            # llama.cpp's notice
    ├── Notices/onnxruntime/            # LICENSE and ThirdPartyNotices.txt
    ├── ios-arm64/
    │   └── XybridFFI.framework/        # static framework (binary, Headers/, Modules/)
    └── ios-arm64-simulator/
        └── XybridFFI.framework/
```

### The release XCFramework (speech and notices)

From 0.24.0, releases ship the speech build. The Build XCFramework job of
`.github/workflows/release-prep.yml` builds `//bindings/apple:XybridFFI_zzz`
with `--config=ios --config=rust-lto --//:tts_zzz=true` and publishes
`bazel-bin/bindings/apple/XybridFFI_zzz.xcframework.zip` as
`XybridFFI-v<version>.xcframework.zip`. That is the asset the root
`Package.swift` binary target downloads, and the one the React Native pod
installs on iOS. `:XybridFFI` stays the speech-free build that pull requests
build and gate (`build-apple.yml`, `verify_zzz_apple.py --no-speech`).

`XybridFFI_zzz` wraps the `:XybridFFI` ZIP and adds the notices of **both**
engine slices, `@zzz_ios//:notices` and `@zzz_ios_sim//:notices`. It fails at
analysis without `--//:tts_zzz=true`. Each repository exports only
independently verified schema-5 files as `notices/<canonical-relative-path>`;
missing pins and frozen schema-4 inputs expose an analysis-failing `:notices`
target.

The final ZIP preserves every framework payload byte and adds the exact
fourteen immutable notices under `XybridFFI.xcframework/Notices/zzz/`:
`RUNTIME_TERMS.md`, `THIRD_PARTY_NOTICES.md` and twelve files in `LICENSES/`.
The wrapper retains the llama.cpp and ONNX Runtime texts from `:XybridFFI`
and checks both ONNX Runtime files against their pinned originals.
Each speech inventory must match the verifier's fixed paths and hashes. Missing,
additional, duplicated or changed notices fail; an already packaged notice set
must be complete and identical. The wrapper accepts the actual two-slice arm64
iOS device/simulator layout, checks its plist, and rejects links, aliases,
unsupported ZIP metadata and payloads beyond fixed byte/count bounds. It never
extracts or executes ZIP contents and never replaces an existing output.

Release preparation gates the zip with `tools/scripts/verify_zzz_apple.py
xcframework <zip> --nm nm --speech` before it is attested and its checksum is
pinned: on both slices, the engine API defined once and nothing else of the
engine external, the `tts-zzz` runtime, the fourteen notices byte-exact, and no
member defining `memcpy`, `strlen`, `expf` or other libc names externally.

A credential-free final-package check is available from the reviewed SDK tree:

```bash
python3 bindings/apple/pack_zzz_notices.py verify --archive path/to/XybridFFI-v<version>.xcframework.zip
```

This verifier rejects published XCFrameworks through v0.26.0 because they
lack the ONNX Runtime license and third-party notices. Exit zero confirms
the ZIP layout, CRCs, both ONNX Runtime texts and all fourteen speech notice
hashes. This check does not prove native symbols, runtime behavior, provenance
or installed application notice retention. An app that ships the framework
must ship these notices itself (see [Third-party notices](#third-party-notices)).

### Speech runtime tests (Phonon, Kitten TTS 2)

`Tests/XybridTests/SpeechRuntimeTests.swift` synthesizes speech through this
package's public API: Phonon (`phonon-31m-en` from the registry) in batch,
streamed and cancelled, and Kitten TTS 2 in batch from a local bundle. Every
test skips unless `XYBRID_SPEECH=1`, so `xcodebuild test` on the standard,
speech-free XCFramework (as in `build-apple.yml`) skips them.

Pull requests cannot link the private engine. The proof lane is
`.github/workflows/test-zzz-apple.yml` ("CI: zzz Apple XCFramework"). It runs on
`master` with the `zzz-engine` environment: it stages both iOS slices, builds
`:XybridFFI` and `:XybridFFI_zzz`, gates both with
`tools/scripts/verify_zzz_apple.py`, and deletes the staged engine. It then runs
`SpeechRuntimeTests` on an arm64 iOS Simulator and fails if any Phonon test was
skipped. Kitten is skipped there, because its weights are private model-store
assets. A push runs it on `macos-26`. A manual dispatch can set its `runner`
input to `macos-15`, the image release-prep builds the XCFramework on (Xcode
16.4), to prove the build and the gate under the release toolchain before a
release branch is cut. The release itself takes the engine credentials from
the `zzz-release` environment, not `zzz-engine`.

On an Apple Silicon Mac with Xcode and an iOS simulator runtime, run the
following from the repository root. The script uses a temporary copy of
the package and leaves `Package.swift` unchanged.

```bash
# SwiftPM downloads the release pinned by this checkout.
bindings/apple/scripts/test-speech.sh

# Test an unpublished release with the same simulator checks.
bindings/apple/scripts/test-speech.sh /path/to/XybridFFI.xcframework.zip
```

Set `XYBRID_SPEECH_RESULTS` to an existing directory to keep the WAVs and
counters. Set `XYBRID_KITTEN_DIR` to the absolute path of a [converted
Kitten TTS 2 bundle](../unity/Samples~/KittenTts/README.md#assets-and-metadata)
to require Kitten synthesis too. Phonon needs network access on first use.
Each invocation requires fresh audio and a completion marker for every
requested test. Release preparation runs these checks against the candidate
archive before creating a draft.

A physical iPhone needs a signed host app. The [Expo device
check](../react-native/consumer-smoke/README.md#physical-iphone) tests the
same framework through the installed pod and saves a JSON report. To test
the Swift API directly, install the release with SwiftPM in a signed iOS
app and run the [speech example](#speech-phonon--kitten-tts-2). Include the
[notice copy phase](#third-party-notices) when distributing the app.

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `DEVELOPER_DIR` | Path to Xcode.app | Auto-detected |

### Troubleshooting

#### SPM can't find the local xcframework, or ignores your build

**Cause**: The root `Package.swift` is in remote mode, or the xcframework is not
where local mode looks.

**Fix**: Run `./bindings/apple/scripts/set-natives-mode.sh --status`.

- `useLocalNatives = false`: SPM uses the release xcframework. Run
  `./bindings/apple/scripts/set-natives-mode.sh --set-local`.
- `useLocalNatives = true`: SPM reads
  `bindings/apple/XCFrameworks/XybridFFI.xcframework`. Check that this
  directory exists. If it does not, run the `unzip` command above from the repo
  root.

Do not add the xcframework to your Xcode project's "Frameworks, Libraries, and
Embedded Content" yourself. Apps depend on the `Xybrid` product, and SPM
resolves the `XybridFFI` binary target.

#### "Cannot find 'boltffi_…' in scope" in `xybrid_bolt.swift`

**Cause**: The xcframework's C header is older than the committed Swift
bindings. In remote mode, the release xcframework can predate the bindings on
`master`. In local mode, the unzipped xcframework can predate your last pull.

**Fix**: Build and unzip the xcframework again (see [Building](#building)),
then run `./bindings/apple/scripts/set-natives-mode.sh --set-local`.

### Non-macOS Developers

XCFramework builds require macOS with Xcode. If you're developing on Linux or Windows:

1. **Use prebuilt XCFrameworks**: Download from [GitHub Releases](https://github.com/xybrid-ai/xybrid/releases)
2. **Use CI**: Push your changes and let GitHub Actions build the XCFramework
3. **Use a macOS VM or CI service**: If you need local builds

## FFI Strategy

The Swift bindings are generated from `crates/xybrid-bolt/` using [BoltFFI](https://crates.io/crates/boltffi):
- Single Rust source generates Swift, Kotlin, Java, C#, WASM, and a C header
- Native async/await support
- Memory-safe wrappers
- Automatic error handling

## Telemetry

The Apple binding reports `binding=swift` in a small `X-Xybrid-Client` header attached to registry metadata calls. See [docs/telemetry/registry.md](../../docs/telemetry/registry.md) for the exact wire format and the opt-out switch (`XYBRID_TELEMETRY_OPTOUT=1`).
