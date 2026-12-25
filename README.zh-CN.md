<div align="center">
<p align="center">
  <a href="./README.md">English</a> · <a href="./README.zh-CN.md">简体中文</a> · <a href="./README.ja-JP.md">日本語</a>
</p>


<p align="center">
  <img src="./docs/logo.jpg" alt="Xybrid Logo" width="180"/>
</p>

<h1 align="center">Xybrid</h1>

<p align="center">
  <strong>在应用与游戏中原生运行 LLM、ASR 与 TTS。</strong><br/>
  <a href="#flutter">Flutter</a> · <a href="#swift">Swift</a> · <a href="#kotlin">Kotlin</a> · <a href="#unity">Unity</a> · <a href="#rust">Rust</a><br/>
  隐私优先，离线可用，无需云端。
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
[![Maven 仓库][maven-shield]][maven-url]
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



## 快速开始

选择你喜欢的语言，安装并运行模型。

<p align="center">
  <a href="https://docs.xybrid.dev/zh/docs/sdks/flutter"><img src="https://img.shields.io/badge/Flutter-02569B?style=for-the-badge&logo=flutter&logoColor=white" alt="Flutter SDK"></a>
  <a href="https://docs.xybrid.dev/zh/docs/sdks/ios"><img src="https://img.shields.io/badge/Swift-F05138?style=for-the-badge&logo=swift&logoColor=white" alt="Swift SDK"></a>
  <a href="https://docs.xybrid.dev/zh/docs/sdks/kotlin"><img src="https://img.shields.io/badge/Kotlin-7F52FF?style=for-the-badge&logo=kotlin&logoColor=white" alt="Kotlin SDK"></a>
  <a href="https://docs.xybrid.dev/zh/docs/sdks/unity"><img src="https://img.shields.io/badge/Unity-000000?style=for-the-badge&logo=unity&logoColor=white" alt="Unity SDK"></a>
  <br>
  <a href="https://crates.io/crates/xybrid"><img src="https://img.shields.io/badge/Rust-000000?style=for-the-badge&logo=rust&logoColor=white" alt="Rust crate"></a>
  <a href="bindings/python/"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python SDK"></a>
  <a href="https://docs.xybrid.dev/zh/docs/sdks/web"><img src="https://img.shields.io/badge/Web_preview-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="Web SDK preview"></a>
  <a href="https://github.com/xybrid-ai/xybrid/releases"><img src="https://img.shields.io/badge/CLI-4EAA25?style=for-the-badge&logo=gnubash&logoColor=white" alt="CLI"></a>
</p>

每个徽章都链接到对应平台的配置说明。完整选项请参阅
[安装指南](https://docs.xybrid.dev/zh/docs/quickstart)。

### CLI

**安装：**

```bash
# macOS / Linux
curl -sSL https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.ps1 | iex
```

**运行模型：**

```sh
xybrid run --model kokoro-82m --input-text "国破山河在，城春草木深" -o output.wav
```

### Flutter

**安装** 在 `pubspec.yaml`：

```yaml
dependencies:
  xybrid_flutter: ^0.25.0
```

**运行模型：**

```dart
final model = await Xybrid.model('kokoro-82m').load();
final result = await model.run(XybridEnvelope.text('国破山河在，城春草木深'));
// 输出 → 24kHz WAV 音频
```

### Kotlin

**添加仓库** 到 `settings.gradle.kts`（仅筛选 `ai.xybrid`，避免通过 Xybrid 解析无关依赖）：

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

**安装** 在 `build.gradle.kts`：

```gradle
dependencies {
    implementation("ai.xybrid:xybrid-kotlin:0.25.0")
}
```

稳定版本经过签名且不可变。手动预览版本位于
`https://maven.xybrid.dev/previews`（未签名、使用精确版本，保留 30 天）。
Maven Central 上 Kotlin SDK 止于 0.23.0；0.24.0 未发布到该处，后续版本均从
Xybrid 仓库分发。

0.16.0 及更高版本需要 Android 10（API 29）：请在应用的 `defaultConfig` 中将 `minSdk` 设为 29 或更高，否则构建会在清单合并阶段失败。

从注册表下载模型需要网络访问，而 SDK 不声明任何权限：请在应用的 `AndroidManifest.xml` 中添加 `<uses-permission android:name="android.permission.INTERNET" />`。

在 `Application.onCreate()` 中调用一次 `Xybrid.init(context)`，然后在 `arm64-v8a` 设备上从协程中运行 Phonon。

```kotlin
import ai.xybrid.Envelope
import ai.xybrid.Xybrid
import ai.xybrid.audioBytes
import ai.xybrid.runAsync

val phonon = Xybrid.model("phonon-31m-en").load()
val result = phonon.runAsync(Envelope.text("Hello from Phonon.", voiceId = "easton"))
val pcm = result.audioBytes // 24 kHz 单声道 PCM16，小端序
```

[Kotlin 语音示例](bindings/kotlin/README.md#speech-phonon--kitten-tts-2)

### Swift

**安装** 在 `Package.swift`：

```swift
dependencies: [
    .package(url: "https://github.com/xybrid-ai/xybrid.git", from: "0.25.0")
]
```

**运行模型：**

```swift
let model = try await Xybrid.model("kokoro-82m").load()
let result = try await model.runAsync(envelope: Envelope.text("国破山河在，城春草木深"))
// 输出 → 24kHz WAV 音频
```

### Unity

<p align="center">
  <img src="docs/game-demo.gif" alt="游戏演示" width="480">
</p>

**通过 OpenUPM 安装**（推荐）：

```sh
openupm add ai.xybrid.sdk
```

或将 `https://package.openupm.com` 添加为作用域 `ai.xybrid` 的 scoped registry。

**手动安装** —— 将 git 子目录作为 UPM 包添加：

```sh
https://github.com/xybrid-ai/xybrid.git?path=/bindings/unity
```

原生库会在首次导入时自动下载。详情参见
[Unity SDK 指南](https://docs.xybrid.dev/zh/docs/sdks/unity)。

**运行模型：**

```csharp
var model = XybridClient.LoadModel("kokoro-82m");
var result = model.Run(Envelope.Text("国破山河在，城春草木深"));
// 输出 → 24kHz WAV 音频
```

### Rust

**安装** 在 `Cargo.toml`：

```toml
[dependencies]
xybrid = "0.25.0"
```

**运行模型：**

```rust
let model = Xybrid::model("kokoro-82m").load()?;
let result = model.run(&Envelope::text("国破山河在，城春草木深"))?;
// 输出 → 24kHz WAV 音频
```

完整安装选项、硬件加速与 CLI 参考请参阅 [安装指南](docs/INSTALLATION.zh.md)。各平台的详细设置请参阅对应 SDK 的 README：[Flutter](bindings/flutter/) · [Unity](bindings/unity/) · [Swift](bindings/apple/) · [Kotlin](bindings/kotlin/) · [Rust](crates/)。

<details>
<summary><h3>多模型推理流水线 — MMP（实验性）</h3></summary>

将多个模型链接成一条多模型推理流水线（MMP）——用 3 行 YAML 搭建语音助手：

```yaml
# voice-assistant.yaml
name: voice-assistant
stages:
  - id: asr
    model: whisper-tiny-ggml  # 语音 → 文本
  - model: qwen3.5-0.8b       # 用 LLM 处理
  - model: kokoro-82m         # 文本 → 语音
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
val transcript = result.stage("asr")?.text  // 每个阶段的输出，而不只是最后一个
```

**Swift:**
```swift
let pipeline = try await XybridPipeline.fromYamlAsync(yamlString)
let result = try await pipeline.runAsync(envelope: inputEnvelope)
let transcript = result.stage("asr")?.text  // 每个阶段的输出，而不只是最后一个
```

**Unity (C#):**
```csharp
using var pipeline = Pipeline.FromYaml(yamlString);
PipelineResult result = pipeline.Run(inputEnvelope);
string transcript = result.Stage("asr")?.Text;  // 每个阶段的输出，而不只是最后一个
```

**Rust:**
```rust
let pipeline = Xybrid::pipeline(&yaml_string).load()?;
pipeline.load_models()?;
let result = pipeline.run(&Envelope::audio(audio_bytes))?;
```

</details>

---

## 精选模型系列

以下是[模型注册表](https://www.xybrid.ai/models)中的旗舰模型，均可通过 ID 直接加载。
注册表中还有更多模型（`xybrid models list`），每个后端也能运行注册表之外的模型。

### 语言模型

| 系列 | 注册表 ID | 亮点 |
|------|-----------|------|
| **Qwen 3.5** · 阿里巴巴 | [`qwen3.5-0.8b`](https://www.xybrid.ai/models/qwen3.5-0.8b) · [`qwen3.5-2b`](https://www.xybrid.ai/models/qwen3.5-2b) | 201 种语言，[思考模式](https://docs.xybrid.dev/zh/docs/guides/reasoning) |
| **Gemma 4** · Google | [`gemma-4-e2b`](https://www.xybrid.ai/models/gemma-4-e2b) · [`gemma-4-e4b`](https://www.xybrid.ai/models/gemma-4-e4b) | [工具调用](https://docs.xybrid.dev/zh/docs/guides/tool-calling)；有效参数分别为 2.3B 和 4.5B |
| **LFM3** · Liquid AI | [`lfm3-1.7b`](https://www.xybrid.ai/models/lfm3-1.7b) | 推理、工具调用，16 种语言 |
| **LFM2.5** · Liquid AI | [`lfm2.5-230m`](https://www.xybrid.ai/models/lfm2.5-230m) · [`lfm2.5-350m`](https://www.xybrid.ai/models/lfm2.5-350m) | 仅 230M 和 350M 参数即支持工具调用 |
| **Bonsai 27B** · PrismML | [`bonsai-27b`](https://www.xybrid.ai/models/bonsai-27b) | 1-bit 权重，27B 参数；支持文本和图像输入；仅限 Apple Silicon Mac |

**此外，几乎所有 GGUF 模型都能运行。** 只要 llama.cpp 能加载，就无需注册表条目，也无需编写元数据：Llama、Mistral、Phi、DeepSeek，或你自己微调的模型都可以。

```sh
xybrid run --huggingface "unsloth/Qwen3.5-4B-GGUF:Q4_K_M" --input-text "Hello"  # 从 Hugging Face 加载
xybrid run --model-file ./my-model.gguf --input-text "Hello"                     # 从本地文件加载
```

在应用中，Flutter、Swift、Kotlin 和 React Native 用 `fromModelFile` 加载同一个文件；Unity 用 `FromModelFile`，Python 用 `from_model_file`。

### 视觉语言模型

| 模型 | 注册表 ID | 亮点 |
|------|-----------|------|
| **LFM3-VL 2B** · Liquid AI | [`lfm3-vl-2b`](https://www.xybrid.ai/models/lfm3-vl-2b) | 文档、图表、应用界面、目标定位；工具调用 |
| **LFM2-VL 450M** · Liquid AI | [`lfm2-vl-450m`](https://www.xybrid.ai/models/lfm2-vl-450m) | 连同投影器约 308 MB |
| **Bonsai 27B** · PrismML | [`bonsai-27b`](https://www.xybrid.ai/models/bonsai-27b) | 27B 参数，1-bit 权重；仅限 Apple Silicon Mac |

**此外**，任何搭配 `mmproj` 投影器的 llama.cpp 视觉 GGUF 都能运行，例如 Gemma 4（其注册表 ID 只加载文本）。
详见[视觉模型配置指南](https://docs.xybrid.dev/zh/docs/guides/vision-models)。

### 语音转文本

| 模型 | 注册表 ID | 亮点 |
|------|-----------|------|
| **Whisper Tiny / Base** · OpenAI | [`whisper-tiny-ggml`](https://www.xybrid.ai/models/whisper-tiny-ggml) · [`whisper-base-ggml`](https://www.xybrid.ai/models/whisper-base-ggml) · [`whisper-tiny-en-ggml`](https://www.xybrid.ai/models/whisper-tiny-en-ggml) · [`whisper-base-en-ggml`](https://www.xybrid.ai/models/whisper-base-en-ggml) | 39M 和 74M 参数；带 `-en` 的 ID 仅支持英语；iOS 上使用 Core ML 编码器 |
| **Whisper Small / Medium** · OpenAI | [`whisper-small-ggml`](https://www.xybrid.ai/models/whisper-small-ggml) · [`whisper-medium-ggml`](https://www.xybrid.ai/models/whisper-medium-ggml) | 244M 和 769M 参数 |
| **Whisper Large v3 Turbo** · OpenAI | [`whisper-large-v3-turbo-ggml`](https://www.xybrid.ai/models/whisper-large-v3-turbo-ggml) | 809M 参数，准确率最高 |

**此外还支持 NVIDIA Parakeet**（GGUF 需自行提供）：基于 transcribe.cpp 批量转写，并提供句段、单词和 token 级时间戳。
目前仅支持 Rust，需启用可选的 `asr-transcribecpp` 特性（[`TranscribeCpp` 模板](docs/sdk/MODEL_METADATA.md#transcribecpp)）。

### 文本转语音

| 模型 | 注册表 ID | 亮点 |
|------|-----------|------|
| **Phonon 31M** · Gradium | [`phonon-31m-en`](https://www.xybrid.ai/models/phonon-31m-en) | 英语，流式合成，38 种音色；Kotlin 和 React Native SDK 的 Android arm64 版本；自 0.24.0 起，Swift 和 React Native SDK 的 iOS 版本 |
| **Kokoro 82M** · hexgrad | [`kokoro-82m`](https://www.xybrid.ai/models/kokoro-82m) | 24 种美式和英式英语音色；全平台 |
| **NeuTTS Nano / Air** · Neuphonic | [`neutts-nano-q4`](https://www.xybrid.ai/models/neutts-nano-q4) · [`neutts-air-q4`](https://www.xybrid.ai/models/neutts-air-q4) | 120M 和约 500M 参数；英语，分别有 6 种和 2 种预设音色 |
| **Phonon 13.3M / 6.8M / 4.5M** · Gradium | [`phonon-13.3m-en`](docs/sdk/PHONON.md#the-non-commercial-checkpoints) · [`phonon-6.8m-en`](docs/sdk/PHONON.md#the-non-commercial-checkpoints) · [`phonon-4.5m-en-9voices`](docs/sdk/PHONON.md#the-non-commercial-checkpoints) | **仅限非商业用途**（CC BY-NC 4.0）；英语，流式合成，38 种音色（4.5M 为 9 种内置音色）；Kotlin 和 React Native SDK 的 Android arm64 版本；尚未上架注册表 |

Xybrid 与 Gradium 合作，将 Phonon 文本转语音带到 Android。在搭载 Android 10 或更高版本的 arm64 设备上，Kotlin 和 React Native 应用可以在本地运行 `phonon-31m-en`。自 0.24.0 起，Swift 和 React Native 应用也可以在 iOS 设备和 arm64 iOS 模拟器上运行它。
[Phonon 指南](docs/sdk/PHONON.md)介绍了音色、流式合成、iOS 应用必须附带的引擎许可声明，以及 macOS 和 Linux 的自定义构建。

### 自定义模型

在注册表之外，所需内容取决于模型格式：

- **GGUF**（llama.cpp）：无需任何额外文件。Xybrid 从 GGUF 文件头读取设置。
- **ONNX**（ONNX Runtime）：需要一个 `model_metadata.json`，描述模型的输入、预处理和输出。
- **SafeTensors**（Candle）：仅支持 Xybrid 已实现的架构，目前为 Whisper。

[自定义模型指南](docs/guides/custom-models.zh.md)

<details>
<summary>模型设置</summary>

> **注意**：自定义模型支持为实验性功能。`model_metadata.json` schema 已稳定，但 AI 辅助工具（`/xybrid-init`）仍在积极开发中，可能尚不支持所有模型类型。

**使用 AI 助手**（Claude Code、Codex 等）：

```sh
# 将 xybrid skills 安装到你的项目中
curl -sSL https://raw.githubusercontent.com/xybrid-ai/xybrid/master/tools/scripts/install-skills.sh | bash

# 从 HuggingFace 模型生成 model_metadata.json
claude /xybrid-init onnx-community/Kokoro-82M-v1.0-ONNX
```

Skills 与 agent 无关，位于 [`agents/skills/`](agents/skills/)。安装脚本会为 Claude Code（`.claude/skills`）和 Codex（`.codex/skills`）创建符号链接。

安装脚本还会添加 `/xybrid-connect`，无需注册即可把你的项目连接到 Xybrid 控制台。它运行 `xybrid connect`（需要 CLI 0.18.0 或更高版本）创建一个临时工作区，把受限密钥保存在已加入 gitignore 的文件中，并给你一个私密链接，用 GitHub 认领该工作区。如果不认领，密钥会在 7 天后停止工作，工作区会在 14 天后被删除。参见 [API 密钥](https://docs.xybrid.dev/zh/docs/concepts/api-keys#临时工作区)。

**手动创建** — 在模型目录中新建 `model_metadata.json`：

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

完整 schema 见 [model metadata 文档](docs/sdk/MODEL_METADATA.md)，或参考 [`integration-tests/fixtures/models/`](integration-tests/fixtures/models/) 中的现有示例。

</details>

---

## 功能

| 能力 | iOS | Android | macOS | Linux | Windows |
|------|-----|---------|-------|-------|---------|
| 语音转文本 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 文本转语音 | ✅ | ✅ | ✅ | ✅ | ✅ |
| LLM | ✅ | ✅ | ✅ | ✅ | ✅ |
| 视觉模型 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 工具调用 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 嵌入模型 | 🔜 | 🔜 | 🔜 | 🔜 | 🔜 |
| 多模型流水线（MMP） | ✅ | ✅ | ✅ | ✅ | ✅ |
| 模型下载与缓存 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 硬件加速 | 真机 Metal（llama.cpp）；模拟器 CPU | CPU | Metal | CPU，可选 Vulkan | CPU |

**SDK MMP 支持：** Flutter ✅ · Rust ✅ · Kotlin ✅ · Swift ✅ · React Native ✅ · Unity ✅

**工具调用：** 本地模型调用你定义的函数——工具就是普通数据，循环由你的代码掌控。
参见[工具调用指南](https://docs.xybrid.dev/zh/docs/guides/tool-calling)。

**嵌入模型：** 文本嵌入模型（如 EmbeddingGemma 2、all-MiniLM）已可作为自带模型运行，
参见[自定义模型指南](docs/guides/custom-models.zh.md#句子嵌入)。注册表中的嵌入模型即将推出。

---

## 为什么选择 Xybrid？

- **私密 / 离线** — 推理在设备端运行，首次下载模型后即使无网络也能继续使用。
- **一套 API，五个平台** — iOS、Android、macOS、Linux、Windows。
- **多后端，统一 API** — ONNX Runtime、llama.cpp（GGUF）、whisper.cpp、Candle、CoreML、zzz 语音引擎和 transcribe.cpp。
- **多模型流水线** — 在单次调用中串联 ASR → LLM → TTS。
- **工具调用** — 本地模型调用你定义的函数，所有 SDK 均支持。
- **无需发版即可更换模型** — 模型在运行时从注册表解析并缓存在设备上。
- **云端回退** — 按次调用选择启用（[文档](https://docs.xybrid.dev/zh/docs/concepts/hybrid-execution)）。
- **可控的遥测** — 需通过 API 密钥主动启用（[文档](docs/telemetry/registry.md)）。
- **硬件加速** — Apple 平台支持 Metal，Linux 可选启用 Vulkan；Android 与 Windows 目前为 CPU（[文档](docs/INSTALLATION.md#platform-features)）。

### 与其他方案对比

| | Xybrid | Ollama | llama.cpp | ONNX Runtime |
|---|---|---|---|---|
| 移动端（iOS/Android） | ✅ | ❌ | ❌ | ✅ |
| 游戏引擎（Unity） | ✅ | ❌ | ❌ | ❌ |
| 多模型流水线（MMP） | ✅ | ❌ | ❌ | ❌ |
| ASR + TTS + LLM 统一 SDK | ✅ | ❌ | ❌ | ❌ |
| 进程内运行（无需服务器） | ✅ | ❌ | ✅ | ✅ |
| 无需云端 | ✅ | ✅ | ✅ | ✅ |

---

## 社区

- [文档](https://docs.xybrid.dev)
- [Discord](https://discord.gg/YhFHHkhbad)
- [X (Twitter)](https://x.com/xybrid_ai)
- [GitHub Issues](https://github.com/xybrid-ai/xybrid/issues)

## 贡献

我们欢迎贡献！请参阅 [CONTRIBUTING.md](./CONTRIBUTING.md) 了解开发环境设置、提交 PR 和添加新模型的指南。

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=xybrid-ai/xybrid&type=date&legend=bottom-right)](https://www.star-history.com/#xybrid-ai/xybrid&type=date&legend=bottom-right)

## 许可证

Apache License 2.0 — 详见 [LICENSE](./LICENSE)。
