<div align="center">
<p align="center">
  <a href="./README.md">English</a> · <a href="./README.zh-CN.md">简体中文</a> · <a href="./README.ja-JP.md">日本語</a>
</p>


<p align="center">
  <img src="./docs/logo.jpg" alt="Xybrid Logo" width="180"/>
</p>

<h1 align="center">Xybrid</h1>

<p align="center">
  <strong>Run LLMs, ASR, and TTS natively in apps and games.</strong><br/>
  <a href="#flutter">Flutter</a> · <a href="#swift">Swift</a> · <a href="#kotlin">Kotlin</a> · <a href="#react-native">React Native</a> · <a href="#unity">Unity</a> · <a href="#rust">Rust</a><br/>
  Private, offline, no cloud required.
</p>

<p align="center">

[![Docs][docs-shield]][docs-url]
[![Website][website-shield]][website-url]
[![Follow on X][twitter-shield]][twitter-url]
[![Discord][discord-shield]][discord-url]

</p>

<p align="center">

[![Build][build-shield]][build-url]
[![License][license-shield]][license-url]
[![OpenSSF Scorecard][scorecard-shield]][scorecard-url]
[![OpenSSF Best Practices][bestpractices-shield]][bestpractices-url]
<br>
[![Release][release-shield]][release-url]
[![crates.io][crates-shield]][crates-url]
[![pub.dev][pubdev-shield]][pubdev-url]
[![Maven repository][maven-shield]][maven-url]
[![npm][npm-shield]][npm-url]
[![Swift Package Manager][spm-shield]][spm-url]
<br>
[![Ask DeepWiki][deepwiki-shield]][deepwiki-url]
[![Greptile: The War on Bugs][greptile-shield]][greptile-url]
[![Visitors][visitors-shield]][visitors-url]

</p>

<!-- Primary — for-the-badge -->
[docs-shield]: https://img.shields.io/badge/Docs-docs.xybrid.dev-1F6FEB?style=for-the-badge&logo=readthedocs&logoColor=white
[docs-url]: https://docs.xybrid.dev/
[website-shield]: https://img.shields.io/badge/Website-xybrid.ai-4285F4?style=for-the-badge
[website-url]: https://www.xybrid.ai/
[discord-shield]: https://img.shields.io/badge/Join_Discord-5865F2?style=for-the-badge&logo=discord&logoColor=white
[discord-url]: https://discord.gg/YhFHHkhbad

<!-- Project health — flat-square -->
[build-shield]: https://img.shields.io/github/actions/workflow/status/xybrid-ai/xybrid/ci.yml?branch=master&style=flat-square
[build-url]: https://github.com/xybrid-ai/xybrid/actions
[release-shield]: https://img.shields.io/github/v/release/xybrid-ai/xybrid?style=flat-square&sort=semver
[release-url]: https://github.com/xybrid-ai/xybrid/releases
[license-shield]: https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square
[license-url]: https://opensource.org/licenses/Apache-2.0
[scorecard-shield]: https://api.scorecard.dev/projects/github.com/xybrid-ai/xybrid/badge
[scorecard-url]: https://scorecard.dev/viewer/?uri=github.com/xybrid-ai/xybrid
[bestpractices-shield]: https://www.bestpractices.dev/projects/13041/badge
[bestpractices-url]: https://www.bestpractices.dev/projects/13041

<!-- Packages — flat-square -->
[crates-shield]: https://img.shields.io/crates/v/xybrid?style=flat-square&label=crates.io&logo=rust
[crates-url]: https://crates.io/crates/xybrid
[pubdev-shield]: https://img.shields.io/pub/v/xybrid_flutter?style=flat-square&label=pub.dev
[pubdev-url]: https://pub.dev/packages/xybrid_flutter
[maven-shield]: https://img.shields.io/badge/Maven-maven.xybrid.dev-blue?style=flat-square
[maven-url]: https://maven.xybrid.dev/releases/ai/xybrid/xybrid-kotlin/
[npm-shield]: https://img.shields.io/npm/v/%40xybrid%2Freact-native?style=flat-square&label=npm&logo=npm
[npm-url]: https://www.npmjs.com/package/@xybrid/react-native
[spm-shield]: https://img.shields.io/badge/Swift_Package_Manager-compatible-F05138?style=flat-square&logo=swift&logoColor=white
[spm-url]: https://github.com/xybrid-ai/xybrid

<!-- Community — flat-square -->
<!-- DeepWiki's own badge.svg sits behind a bot checkpoint that GitHub's image
     proxy can't pass; this is the same badge rendered by shields.io. -->
[deepwiki-shield]: https://img.shields.io/badge/Ask_DeepWiki-007EC6?labelColor=black&logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAMAAABEpIrGAAAAsVBMVEVHcEwmWMYZy38Akt0gwZoSaFIbYssUmr4gwJkBlN4WbNE4acofwZkBj9k4aMkBk94WgM0bsIM4aMkewJc2ZMM3Z8cbvIwYpHsewJYAftgBkt0fvpgBkt0cv44cv5wzYckAjtsCk90pasUboXsgwJkfwpYfwJg4aMoct44yXswAkd0BkN84Z8cBktwduZIjcO85lM4hwZo5acoBleA6a88iyaABmOQ8b9QhxZ0CnOoizaOW4DOvAAAAMHRSTlMAKCfW%2FAgWA%2F7%2FDfvMc9j7MU%2Frj3XBcRW%2FJMbe7kUxjI%2FlUzzz6tPQkJ%2BjVmW1oeulmmslAAAByUlEQVQ4y32Tia6jIBSGUVFcqliXtlq73rm3d50ERNC%2B%2F4PNQetoptMeE0PgC%2F9%2FFhCaBSH9Hz2J%2BONgPDl2DolSUWY%2FPL8oEQRCfPxHpFc3Ah5wHoiI6I05NXgjAOgQF3Jn1Dlo4XMPDDes09UE2d%2BREvl3lijBg4CrHNmrbcM2u9u5nwsRcAFfFHFY5sZ607Yua3GqpQiKE6G9cZHZThblZ4T2mLnMxde3ATASMUj72o0Pbs1fADDcLHqAjEDugJ3lC%2BztMGYTADcoLaFyH%2B02DP9%2BWS4ahrXE4laALFKcq8vZfscNY8312mxfr27bLJZjnsYhSDIHmUxLu9h9N%2Fep%2B7pazwoZQw%2B1Nwi33epu7c2p8RooeqCdAHMGoOJIq3CUwIMEniRIaHVe3ZVnO2Vgsh1MstEkQUXVUc%2BjXfk3zbemxS6%2BpQmlPtUeALJ8VKj4JHvAelBqFFdSS3h1SPzQKr%2F%2BaRa0%2B0cCIWtJLauG5U%2FfbgyG01uiNqQhyzA8ddKj1OvK28AsZyN3DKE4X6AEWrU1jJx9N7RFpdPxpHU%2FtMOQG9SjfTp3Yz8KgRVKpfx88Dqhpseq606h%2F%2Bzxfh6LJ8eEDKWbxx9XEDwqzP1SVgAAAABJRU5ErkJggg%3D%3D
[deepwiki-url]: https://deepwiki.com/xybrid-ai/xybrid
[greptile-shield]: https://www.greptile.com/badge.svg
[greptile-url]: https://www.greptile.com/?utm_source=oss_badge&utm_medium=readme&utm_campaign=greptile_for_open_source
[twitter-shield]: https://img.shields.io/badge/Follow-%40xybrid__ai-000000?style=for-the-badge&logo=x&logoColor=white
[twitter-url]: https://x.com/xybrid_ai
[visitors-shield]: https://visitor-badge.laobi.icu/badge?page_id=xybrid-ai.xybrid
[visitors-url]: https://github.com/xybrid-ai/xybrid
</div>

<p align="center">
  <img src="docs/demo-desktop.gif" alt="Desktop demo" width="540">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/demo-android.gif" alt="Android demo" width="150">
</p>

## Quick Start

Install and run a model in your language of choice.

<p align="center">
  <a href="https://docs.xybrid.dev/en/docs/sdks/flutter"><img src="https://img.shields.io/badge/Flutter-02569B?style=for-the-badge&logo=flutter&logoColor=white" alt="Flutter SDK"></a>
  <a href="https://docs.xybrid.dev/en/docs/sdks/ios"><img src="https://img.shields.io/badge/Swift-F05138?style=for-the-badge&logo=swift&logoColor=white" alt="Swift SDK"></a>
  <a href="https://docs.xybrid.dev/en/docs/sdks/kotlin"><img src="https://img.shields.io/badge/Kotlin-7F52FF?style=for-the-badge&logo=kotlin&logoColor=white" alt="Kotlin SDK"></a>
  <a href="https://docs.xybrid.dev/en/docs/sdks/react-native"><img src="https://img.shields.io/badge/React_Native-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React Native SDK"></a>
  <a href="https://docs.xybrid.dev/en/docs/sdks/unity"><img src="https://img.shields.io/badge/Unity-000000?style=for-the-badge&logo=unity&logoColor=white" alt="Unity SDK"></a>
  <br>
  <a href="https://crates.io/crates/xybrid"><img src="https://img.shields.io/badge/Rust-000000?style=for-the-badge&logo=rust&logoColor=white" alt="Rust crate"></a>
  <a href="bindings/python/"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python SDK"></a>
  <a href="https://docs.xybrid.dev/en/docs/sdks/web"><img src="https://img.shields.io/badge/Web_preview-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="Web SDK preview"></a>
  <a href="https://github.com/xybrid-ai/xybrid/releases"><img src="https://img.shields.io/badge/CLI-4EAA25?style=for-the-badge&logo=gnubash&logoColor=white" alt="CLI"></a>
</p>

Each badge links to its platform setup. See the full
[Installation Guide](https://docs.xybrid.dev/en/docs/quickstart) for all options.

### Flutter

**Install** in `pubspec.yaml`:

```yaml
dependencies:
  xybrid_flutter: ^0.25.0
```

The plugin needs iOS 16.0, macOS 14.0 and Android 9 (API 28) or later; the [Flutter guide](https://docs.xybrid.dev/en/docs/sdks/flutter#requirements) shows how to raise your app's minimums.

**Run a model:**

```dart
final model = await Xybrid.model('kokoro-82m').load();
final result = await model.run(XybridEnvelope.text('Hello world'));
// result → 24kHz WAV audio
```

### Kotlin

**Add the repository** in `settings.gradle.kts` (filtered to `ai.xybrid`, so unrelated dependencies are never resolved through Xybrid):

```kotlin
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven {
            url = uri("https://maven.xybrid.dev/releases")
            content { includeGroup("ai.xybrid") }
        }
    }
}
```

**Install** in `build.gradle.kts`:

```gradle
dependencies {
    implementation("ai.xybrid:xybrid-kotlin:0.25.0")
}
```

Stable releases are signed and immutable. Manual previews live at
`https://maven.xybrid.dev/previews` (unsigned, exact versions, kept 30 days).
Maven Central holds the Kotlin SDK through 0.23.0; 0.24.0 was not published
there, and future releases ship from the Xybrid repository.

Releases 0.16.0 and later require Android 10 (API 29): set `minSdk = 29` or higher in your app's `defaultConfig`, or the build fails at the manifest merge.

Downloading models from the registry needs network access, and the SDK declares no permissions: add `<uses-permission android:name="android.permission.INTERNET" />` to your app's `AndroidManifest.xml`.

Call `Xybrid.init(context)` once in `Application.onCreate()`, then run Phonon
from a coroutine on an `arm64-v8a` device.

```kotlin
import ai.xybrid.Envelope
import ai.xybrid.Xybrid
import ai.xybrid.audioBytes
import ai.xybrid.runAsync

val phonon = Xybrid.model("phonon-31m-en").load()
val result = phonon.runAsync(Envelope.text("Hello from Phonon.", voiceId = "easton"))
val pcm = result.audioBytes // 24 kHz mono PCM16, little-endian
```

[Kotlin speech example](bindings/kotlin/README.md#speech-phonon--kitten-tts-2)

### Swift

**Install** in `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/xybrid-ai/xybrid.git", from: "0.25.0")
]
```

**Run a model:**

```swift
let model = try await Xybrid.model("kokoro-82m").load()
let result = try await model.runAsync(envelope: Envelope.text("Hello world"))
// result → 24kHz WAV audio
```

### React Native

**Install** in a React Native 0.76+ app with the New Architecture (or an Expo SDK 52+ development build):

```sh
npm install @xybrid/react-native@0.25.0
```

For bare React Native, run `cd ios && pod install`. For Expo, run `npx expo prebuild`; Expo Go cannot load the native module.

On Android, releases 0.16.0 and later require `minSdkVersion` 29 (Android 10). The React Native and Expo templates default to 24; the [React Native guide](https://docs.xybrid.dev/en/docs/sdks/react-native#installation) shows how to raise it.

**Run a model:**

```ts
import { Envelope, GenerationConfigs, ModelLoader } from '@xybrid/react-native';

const model = await ModelLoader.fromRegistry('lfm2.5-230m').load();
const result = await model.run(Envelope.text('Name three rivers.'), {
  generationConfig: GenerationConfigs.greedy({ maxTokens: 64 }),
});
console.log(result.text);
await model.release();
```

See the [React Native guide](https://docs.xybrid.dev/en/docs/sdks/react-native) for Expo setup, streaming, and cancellation. On the iOS Simulator, llama.cpp uses the CPU for reliable inference; iOS devices retain Metal acceleration.

### Unity

<p align="center">
  <img src="docs/game-demo.gif" alt="Game demo" width="480">
</p>

**Install via OpenUPM** (recommended):

```sh
openupm add ai.xybrid.sdk
```

Or add `https://package.openupm.com` as a scoped registry for scope `ai.xybrid`.

**Install manually** — add the git subfolder as a UPM package:

```sh
https://github.com/xybrid-ai/xybrid.git?path=/bindings/unity
```

Native libraries download automatically on import. See the
[Unity SDK guide](https://docs.xybrid.dev/en/docs/sdks/unity) for details.

**Run a model:**

```csharp
var model = XybridClient.LoadModel("kokoro-82m");
var result = model.Run(Envelope.Text("Hello world"));
// result → 24kHz WAV audio
```

### Rust

**Install** in `Cargo.toml`:

```toml
[dependencies]
xybrid = "0.25.0"
```

**Run a model:**

```rust
let model = Xybrid::model("kokoro-82m").load()?;
let result = model.run(&Envelope::text("Hello world"))?;
// result → 24kHz WAV audio
```

### CLI

**Install:**

```bash
# macOS / Linux
curl -sSL https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.ps1 | iex
```

**Run a model:**

```sh
xybrid run --model kokoro-82m --input-text "Hello world" -o output.wav
```

<details>
<summary><h3>Multi-Model Inference Pipelines — MMP (Experimental)</h3></summary>

Chain models together into a single multi-model inference pipeline (MMP) — build a voice assistant in 3 lines of YAML:

```yaml
# voice-assistant.yaml
name: voice-assistant
stages:
  - id: asr
    model: whisper-tiny-ggml  # Speech → text
  - model: qwen3.5-0.8b       # Process with LLM
  - model: kokoro-82m         # Text → speech
```

**CLI:**
```sh
xybrid run --config voice-assistant.yaml --input-audio question.wav -o response.wav
```

**Flutter:**
```dart
final pipeline = Xybrid.pipeline(yaml: yamlString);
final result = await pipeline.run(XybridEnvelope.audio(bytes: audioBytes, sampleRate: 16000));
```

**Kotlin:**
```kotlin
val pipeline = XybridPipeline.fromYamlAsync(yamlString)
val result = pipeline.runAsync(inputEnvelope)
val transcript = result.stage("asr")?.text  // every stage's output, not just the last
```

**Swift:**
```swift
let pipeline = try await XybridPipeline.fromYamlAsync(yamlString)
let result = try await pipeline.runAsync(envelope: inputEnvelope)
let transcript = result.stage("asr")?.text  // every stage's output, not just the last
```

**Unity (C#):**
```csharp
using var pipeline = Pipeline.FromYaml(yamlString);
PipelineResult result = pipeline.Run(inputEnvelope);
string transcript = result.Stage("asr")?.Text;  // every stage's output, not just the last
```

**Rust:**
```rust
let pipeline = Xybrid::pipeline(&yaml_string).load()?;
pipeline.load_models()?;
let result = pipeline.run(&Envelope::audio(audio_bytes))?;
```

</details>

---

## Featured model families

These are the flagship models in the [model registry](https://www.xybrid.ai/models), each loaded by its ID.
The registry lists more (`xybrid models list`), and each backend also runs models from outside it.

### Language models

| Family | Registry IDs | Highlights |
|--------|--------------|------------|
| **Qwen 3.5** · Alibaba | [`qwen3.5-0.8b`](https://www.xybrid.ai/models/qwen3.5-0.8b) · [`qwen3.5-2b`](https://www.xybrid.ai/models/qwen3.5-2b) | 201 languages, [thinking mode](https://docs.xybrid.dev/en/docs/guides/reasoning) |
| **Gemma 4** · Google | [`gemma-4-e2b`](https://www.xybrid.ai/models/gemma-4-e2b) · [`gemma-4-e4b`](https://www.xybrid.ai/models/gemma-4-e4b) | [Tool calling](https://docs.xybrid.dev/en/docs/guides/tool-calling); 2.3B and 4.5B effective parameters |
| **LFM3** · Liquid AI | [`lfm3-1.7b`](https://www.xybrid.ai/models/lfm3-1.7b) | Reasoning, tool calling, 16 languages |
| **LFM2.5** · Liquid AI | [`lfm2.5-230m`](https://www.xybrid.ai/models/lfm2.5-230m) · [`lfm2.5-350m`](https://www.xybrid.ai/models/lfm2.5-350m) | Tool calling at 230M and 350M parameters |
| **Bonsai 27B** · PrismML | [`bonsai-27b`](https://www.xybrid.ai/models/bonsai-27b) | 1-bit weights, 27B parameters; text and image input; macOS on Apple Silicon |

**Plus virtually any GGUF.** If llama.cpp can load it, Xybrid runs it, with no registry
entry and no metadata to write: Llama, Mistral, Phi, DeepSeek, or your own fine-tune.

```sh
xybrid run --huggingface "unsloth/Qwen3.5-4B-GGUF:Q4_K_M" --input-text "Hello"  # from Hugging Face
xybrid run --model-file ./my-model.gguf --input-text "Hello"                     # from disk
```

In an app, `fromModelFile` loads the same file in Flutter, Swift, Kotlin and React Native;
Unity has `FromModelFile` and Python `from_model_file`.

### Vision-language models

| Model | Registry ID | Highlights |
|-------|-------------|------------|
| **LFM3-VL 2B** · Liquid AI | [`lfm3-vl-2b`](https://www.xybrid.ai/models/lfm3-vl-2b) | Documents, charts, app screens, object grounding; tool calling |
| **LFM2-VL 450M** · Liquid AI | [`lfm2-vl-450m`](https://www.xybrid.ai/models/lfm2-vl-450m) | About 308 MB with its projector |
| **Bonsai 27B** · PrismML | [`bonsai-27b`](https://www.xybrid.ai/models/bonsai-27b) | 27B parameters with 1-bit weights; macOS on Apple Silicon |

**Plus** any llama.cpp vision GGUF paired with its `mmproj` projector, such as Gemma 4,
whose registry IDs load text only: [vision model setup](https://docs.xybrid.dev/en/docs/guides/vision-models).

### Speech-to-text

| Model | Registry IDs | Highlights |
|-------|--------------|------------|
| **Whisper Tiny / Base** · OpenAI | [`whisper-tiny-ggml`](https://www.xybrid.ai/models/whisper-tiny-ggml) · [`whisper-base-ggml`](https://www.xybrid.ai/models/whisper-base-ggml) · [`whisper-tiny-en-ggml`](https://www.xybrid.ai/models/whisper-tiny-en-ggml) · [`whisper-base-en-ggml`](https://www.xybrid.ai/models/whisper-base-en-ggml) | 39M and 74M parameters; the `-en` IDs are English-only; Core ML encoder on iOS |
| **Whisper Small / Medium** · OpenAI | [`whisper-small-ggml`](https://www.xybrid.ai/models/whisper-small-ggml) · [`whisper-medium-ggml`](https://www.xybrid.ai/models/whisper-medium-ggml) | 244M and 769M parameters |
| **Whisper Large v3 Turbo** · OpenAI | [`whisper-large-v3-turbo-ggml`](https://www.xybrid.ai/models/whisper-large-v3-turbo-ggml) | 809M parameters, the most accurate |

**Plus NVIDIA Parakeet** from a GGUF you supply: batch transcription with segment, word and
token timestamps on transcribe.cpp. Rust only for now, behind the opt-in `asr-transcribecpp`
feature ([`TranscribeCpp` template](docs/sdk/MODEL_METADATA.md#transcribecpp)).

### Text-to-speech

| Model | Registry IDs | Highlights |
|-------|--------------|------------|
| **Phonon 31M** · Gradium | [`phonon-31m-en`](https://www.xybrid.ai/models/phonon-31m-en) | English, streaming, 38 voices; Android arm64 in the Kotlin and React Native SDKs; iOS in the Swift and React Native SDKs from 0.24.0 |
| **Kokoro 82M** · hexgrad | [`kokoro-82m`](https://www.xybrid.ai/models/kokoro-82m) | 24 American and British English voices; all platforms |
| **NeuTTS Nano / Air** · Neuphonic | [`neutts-nano-q4`](https://www.xybrid.ai/models/neutts-nano-q4) · [`neutts-air-q4`](https://www.xybrid.ai/models/neutts-air-q4) | 120M and about 500M parameters; English, 6 and 2 preset voices |
| **Phonon 13.3M / 6.8M / 4.5M** · Gradium | [`phonon-13.3m-en`](docs/sdk/PHONON.md#the-non-commercial-checkpoints) · [`phonon-6.8m-en`](docs/sdk/PHONON.md#the-non-commercial-checkpoints) · [`phonon-4.5m-en-9voices`](docs/sdk/PHONON.md#the-non-commercial-checkpoints) | **Non-commercial use only** (CC BY-NC 4.0); English, streaming, 38 voices (4.5M: 9 built-in voices); Android arm64 in the Kotlin and React Native SDKs; not in the registry yet |

Xybrid worked with Gradium to bring Phonon text-to-speech to Android. `phonon-31m-en` runs
on-device in Kotlin and React Native apps on arm64 devices with Android 10 or later. From 0.24.0,
it also runs in Swift and React Native apps on iOS devices and the arm64 iOS Simulator. The
[Phonon guide](docs/sdk/PHONON.md) covers voices, streaming, the engine notices an iOS app must
ship, and custom builds for macOS and Linux.

### Bring your own model

Outside the registry, the format decides what you need:

- **GGUF** (llama.cpp): nothing. Xybrid reads the settings from the GGUF header.
- **ONNX** (ONNX Runtime): a `model_metadata.json` that describes the model's inputs, preprocessing and outputs.
- **SafeTensors** (Candle): an architecture Xybrid implements, which today is Whisper.

[Custom model guide](docs/guides/custom-models.md)

<details>
<summary>Model setup</summary>

> **Note**: BYM support is experimental. The `model_metadata.json` schema is stable, but the AI-assisted tooling (`/xybrid-init`) is under active development and may not handle all model types yet.

**With an AI assistant** (Claude Code, Codex, etc.):

```sh
# Install xybrid skills into your project
curl -sSL https://raw.githubusercontent.com/xybrid-ai/xybrid/master/tools/scripts/install-skills.sh | bash

# Generate model_metadata.json from a HuggingFace model
claude /xybrid-init onnx-community/Kokoro-82M-v1.0-ONNX
```

Skills are agent-agnostic and live in [`agents/skills/`](agents/skills/). The installer symlinks them for Claude Code (`.claude/skills`) and Codex (`.codex/skills`).

The installer also adds `/xybrid-connect`, which connects your project to the Xybrid console with no sign-up. It runs `xybrid connect` (CLI 0.18.0 or newer) to create a provisional workspace, keeps its restricted key in a gitignored file, and gives you a private link to claim the workspace with GitHub. Unclaimed, the key stops after 7 days and the workspace is deleted after 14. See [API keys](https://docs.xybrid.dev/en/docs/concepts/api-keys#provisional-workspaces).

**Manually** — create `model_metadata.json` in your model directory:

```json
{
  "model_id": "my-model",
  "version": "1.0",
  "execution_template": { "type": "Onnx", "model_file": "model.onnx" },
  "preprocessing": [],
  "postprocessing": [],
  "files": ["model.onnx"],
  "metadata": { "task": "text-generation" }
}
```

See the [model metadata docs](docs/sdk/MODEL_METADATA.md) for the full schema, or look at existing examples in [`integration-tests/fixtures/models/`](integration-tests/fixtures/models/).

</details>

---

## Features

| Capability | iOS | Android | macOS | Linux | Windows |
|------------|-----|---------|-------|-------|---------|
| Speech-to-Text | ✅ | ✅ | ✅ | ✅ | ✅ |
| Text-to-Speech | ✅ | ✅ | ✅ | ✅ | ✅ |
| LLM | ✅ | ✅ | ✅ | ✅ | ✅ |
| Vision Models | ✅ | ✅ | ✅ | ✅ | ✅ |
| Tool Calling | ✅ | ✅ | ✅ | ✅ | ✅ |
| Embeddings | 🔜 | 🔜 | 🔜 | 🔜 | 🔜 |
| Multi-Model Pipelines (MMP) | ✅ | ✅ | ✅ | ✅ | ✅ |
| Model Download & Caching | ✅ | ✅ | ✅ | ✅ | ✅ |
| Hardware Acceleration | Metal (llama.cpp) on devices; CPU on Simulator | CPU | Metal | CPU, opt-in Vulkan | CPU |

**SDK MMP support:** Flutter ✅ · Rust ✅ · Kotlin ✅ · Swift ✅ · React Native ✅ · Unity ✅

**Tool calling:** local models call functions you define — your tools are plain
data and the loop is your code. See the
[Tool Calling guide](https://docs.xybrid.dev/en/docs/guides/tool-calling).

**Embeddings:** text embedding models (e.g. EmbeddingGemma 2,
all-MiniLM) already run as bring-your-own models: see the
[custom models guide](docs/guides/custom-models.md#sentence-embeddings).
Registry models are coming.

---

## Why Xybrid?

- **Private / offline** — inference runs on-device and keeps working with no
  network after the first model download.
- **One API, five platforms** — iOS, Android, macOS, Linux, Windows.
- **Many backends, one API** — ONNX Runtime, llama.cpp (GGUF), whisper.cpp,
  Candle, CoreML, the zzz speech engine, and transcribe.cpp.
- **Multi-model pipelines** — chain ASR → LLM → TTS in one call.
- **Tool calling** — local models call functions you define, on every SDK.
- **Swap models without shipping an app** — models resolve from the registry at
  runtime and cache on device.
- **Cloud fallback** — opt in per run
  ([docs](https://docs.xybrid.dev/en/docs/concepts/hybrid-execution)).
- **Telemetry you control** — opt-in behind an API key
  ([docs](docs/telemetry/registry.md)).
- **Hardware acceleration** — Metal on Apple, opt-in
  Vulkan on Linux; Android and Windows are CPU today
  ([docs](docs/INSTALLATION.md#platform-features)).

### How it compares

| | Xybrid | Ollama | llama.cpp | ONNX Runtime |
|---|---|---|---|---|
| Mobile (iOS/Android) | ✅ | ❌ | ❌ | ✅ |
| Game engine (Unity) | ✅ | ❌ | ❌ | ❌ |
| Multi-model pipelines (MMP) | ✅ | ❌ | ❌ | ❌ |
| ASR + TTS + LLM in one SDK | ✅ | ❌ | ❌ | ❌ |
| Runs in-process (no server) | ✅ | ❌ | ✅ | ✅ |
| No cloud required | ✅ | ✅ | ✅ | ✅ |

---

## Community

- [Documentation](https://docs.xybrid.dev)
- [Discord](https://discord.gg/YhFHHkhbad)
- [X (Twitter)](https://x.com/xybrid_ai)
- [GitHub Issues](https://github.com/xybrid-ai/xybrid/issues)

## Contributing

We welcome contributions! See [CONTRIBUTING.md](./CONTRIBUTING.md) for guidelines on setting up your development environment, submitting pull requests, and adding new models.

**New here?** Browse the [`good first issue`](https://github.com/xybrid-ai/xybrid/labels/good%20first%20issue) label for small, self-contained tasks. Tasks are also grouped by area: [`area: core`](https://github.com/xybrid-ai/xybrid/labels/area%3A%20core), [`area: sdk`](https://github.com/xybrid-ai/xybrid/labels/area%3A%20sdk), [`area: examples`](https://github.com/xybrid-ai/xybrid/labels/area%3A%20examples), [`area: bindings`](https://github.com/xybrid-ai/xybrid/labels/area%3A%20bindings), [`area: tests`](https://github.com/xybrid-ai/xybrid/labels/area%3A%20tests). Medium-difficulty tasks live under [`help wanted`](https://github.com/xybrid-ai/xybrid/labels/help%20wanted).

## Star History

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/xybrid-ai/xybrid/star-history/star-history-dark.svg">
  <img alt="Star history for xybrid-ai/xybrid" src="https://raw.githubusercontent.com/xybrid-ai/xybrid/star-history/star-history.svg">
</picture>

## License

Apache License 2.0 — see [LICENSE](./LICENSE) for details.
