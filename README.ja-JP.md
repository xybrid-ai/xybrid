<div align="center">
<p align="center">
  <a href="./README.md">English</a> · <a href="./README.zh-CN.md">简体中文</a> · <a href="./README.ja-JP.md">日本語</a>
</p>


<p align="center">
  <img src="./docs/logo.jpg" alt="Xybrid Logo" width="180"/>
</p>

<h1 align="center">Xybrid</h1>

<p align="center">
  <strong>LLM、ASR、TTSをアプリやゲームでネイティブに実行。</strong><br/>
  <a href="#flutter">Flutter</a> · <a href="#swift">Swift</a> · <a href="#kotlin">Kotlin</a> · <a href="#unity">Unity</a> · <a href="#rust">Rust</a><br/>
  プライベート、オフライン、クラウド不要。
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
[![Maven リポジトリ][maven-shield]][maven-url]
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
  <img src="docs/demo-desktop.gif" alt="デスクトップデモ" width="540">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/demo-android.gif" alt="Androidデモ" width="150">
</p>



## クイックスタート

お好みの言語でインストールしてモデルを実行できます。

<p align="center">
  <a href="https://docs.xybrid.dev/en/docs/sdks/flutter"><img src="https://img.shields.io/badge/Flutter-02569B?style=for-the-badge&logo=flutter&logoColor=white" alt="Flutter SDK"></a>
  <a href="https://docs.xybrid.dev/en/docs/sdks/ios"><img src="https://img.shields.io/badge/Swift-F05138?style=for-the-badge&logo=swift&logoColor=white" alt="Swift SDK"></a>
  <a href="https://docs.xybrid.dev/en/docs/sdks/kotlin"><img src="https://img.shields.io/badge/Kotlin-7F52FF?style=for-the-badge&logo=kotlin&logoColor=white" alt="Kotlin SDK"></a>
  <a href="https://docs.xybrid.dev/en/docs/sdks/unity"><img src="https://img.shields.io/badge/Unity-000000?style=for-the-badge&logo=unity&logoColor=white" alt="Unity SDK"></a>
  <br>
  <a href="https://crates.io/crates/xybrid"><img src="https://img.shields.io/badge/Rust-000000?style=for-the-badge&logo=rust&logoColor=white" alt="Rust crate"></a>
  <a href="bindings/python/"><img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python SDK"></a>
  <a href="https://docs.xybrid.dev/en/docs/sdks/web"><img src="https://img.shields.io/badge/Web_preview-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="Web SDK preview"></a>
  <a href="https://github.com/xybrid-ai/xybrid/releases"><img src="https://img.shields.io/badge/CLI-4EAA25?style=for-the-badge&logo=gnubash&logoColor=white" alt="CLI"></a>
</p>

各バッジからプラットフォームごとのセットアップ手順を参照できます。すべての
オプションは[インストールガイド](https://docs.xybrid.dev/en/docs/quickstart)をご覧ください。

### CLI

**インストール:**

```bash
# macOS / Linux
curl -sSL https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.ps1 | iex
```

**モデルを実行:**

```sh
xybrid run --model kokoro-82m --input-text "Hello world" -o output.wav
```

### Flutter

**インストール** `pubspec.yaml`:

```yaml
dependencies:
  xybrid_flutter: ^0.25.0
```

**モデルを実行:**

```dart
final model = await Xybrid.model('kokoro-82m').load();
final result = await model.run(XybridEnvelope.text('Hello world'));
// result → 24kHz WAVオーディオ
```

### Kotlin

**リポジトリを追加** `settings.gradle.kts`（`ai.xybrid` のみに絞り、無関係な依存関係が Xybrid のリポジトリから解決されないようにします）:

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

**インストール** `build.gradle.kts`:

```gradle
dependencies {
    implementation("ai.xybrid:xybrid-kotlin:0.25.0")
}
```

安定版は署名済みで不変です。手動プレビューは
`https://maven.xybrid.dev/previews` にあり（未署名、正確なバージョン、30 日間保持）、
Maven Central の Kotlin SDK は 0.23.0 までです。0.24.0 はそこに公開されておらず、今後のリリースは Xybrid リポジトリから配布されます。

0.16.0 以降は Android 10（API 29）が必要です。アプリの `defaultConfig` で `minSdk` を 29 以上に設定してください。設定しないとマニフェストのマージでビルドが失敗します。

レジストリからモデルをダウンロードするにはネットワークアクセスが必要ですが、SDK は権限を宣言しません。アプリの `AndroidManifest.xml` に `<uses-permission android:name="android.permission.INTERNET" />` を追加してください。

`Application.onCreate()` で `Xybrid.init(context)` を一度呼び出し、
`arm64-v8a` デバイスでコルーチンから Phonon を実行します。

```kotlin
import ai.xybrid.Envelope
import ai.xybrid.Xybrid
import ai.xybrid.audioBytes
import ai.xybrid.runAsync

val phonon = Xybrid.model("phonon-31m-en").load()
val result = phonon.runAsync(Envelope.text("Hello from Phonon.", voiceId = "easton"))
val pcm = result.audioBytes // 24 kHz モノラル PCM16、リトルエンディアン
```

[Kotlin の音声合成サンプル](bindings/kotlin/README.md#speech-phonon--kitten-tts-2)

### Swift

**インストール** `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/xybrid-ai/xybrid.git", from: "0.25.0")
]
```

**モデルを実行:**

```swift
let model = try await Xybrid.model("kokoro-82m").load()
let result = try await model.runAsync(envelope: Envelope.text("Hello world"))
// result → 24kHz WAVオーディオ
```

### Unity

<p align="center">
  <img src="docs/game-demo.gif" alt="ゲームデモ" width="480">
</p>

**OpenUPM でインストール**（推奨）:

```sh
openupm add ai.xybrid.sdk
```

または `https://package.openupm.com` をスコープ `ai.xybrid` の scoped registry として追加します。

**手動インストール** — git サブフォルダを UPM パッケージとして追加:

```sh
https://github.com/xybrid-ai/xybrid.git?path=/bindings/unity
```

ネイティブライブラリは初回インポート時に自動でダウンロードされます。詳細は
[Unity SDK ガイド](https://docs.xybrid.dev/en/docs/sdks/unity)を参照してください。

**モデルを実行:**

```csharp
var model = XybridClient.LoadModel("kokoro-82m");
var result = model.Run(Envelope.Text("Hello world"));
// result → 24kHz WAVオーディオ
```

### Rust

**インストール** `Cargo.toml`:

```toml
[dependencies]
xybrid = "0.25.0"
```

**モデルを実行:**

```rust
let model = Xybrid::model("kokoro-82m").load()?;
let result = model.run(&Envelope::text("Hello world"))?;
// result → 24kHz WAVオーディオ
```

すべてのオプション、ハードウェアアクセラレーション、CLIリファレンスについては、完全な[インストールガイド](docs/INSTALLATION.md)を参照してください。プラットフォーム固有のセットアップについては、各SDKのREADMEを参照してください: [Flutter](bindings/flutter/) · [Unity](bindings/unity/) · [Swift](bindings/apple/) · [Kotlin](bindings/kotlin/) · [Rust](crates/)。

<details>
<summary><h3>マルチモデル推論パイプライン — MMP（実験的機能）</h3></summary>

複数のモデルを1つのマルチモデル推論パイプライン（MMP）として連鎖させ、3行のYAMLで音声アシスタントを構築:

```yaml
# voice-assistant.yaml
name: voice-assistant
stages:
  - id: asr
    model: whisper-tiny-ggml  # 音声 → テキスト
  - model: qwen3.5-0.8b       # LLMで処理
  - model: kokoro-82m         # テキスト → 音声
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
val transcript = result.stage("asr")?.text  // 最後のステージだけでなく、すべてのステージの出力
```

**Swift:**
```swift
let pipeline = try await XybridPipeline.fromYamlAsync(yamlString)
let result = try await pipeline.runAsync(envelope: inputEnvelope)
let transcript = result.stage("asr")?.text  // 最後のステージだけでなく、すべてのステージの出力
```

**Unity (C#):**
```csharp
using var pipeline = Pipeline.FromYaml(yamlString);
PipelineResult result = pipeline.Run(inputEnvelope);
string transcript = result.Stage("asr")?.Text;  // 最後のステージだけでなく、すべてのステージの出力
```

**Rust:**
```rust
let pipeline = Xybrid::pipeline(&yaml_string).load()?;
pipeline.load_models()?;
let result = pipeline.run(&Envelope::audio(audio_bytes))?;
```

</details>

---

## 注目のモデルファミリー

[モデルレジストリ](https://www.xybrid.ai/models)の主要モデルです。いずれも ID を指定するだけで読み込めます。
レジストリにはほかのモデルもあり（`xybrid models list`）、各バックエンドはレジストリ外のモデルも実行できます。

### 言語モデル

| ファミリー | レジストリ ID | 特長 |
|------------|---------------|------|
| **Qwen 3.5** · Alibaba | [`qwen3.5-0.8b`](https://www.xybrid.ai/models/qwen3.5-0.8b) · [`qwen3.5-2b`](https://www.xybrid.ai/models/qwen3.5-2b) | 201 言語、[思考モード](https://docs.xybrid.dev/en/docs/guides/reasoning) |
| **Gemma 4** · Google | [`gemma-4-e2b`](https://www.xybrid.ai/models/gemma-4-e2b) · [`gemma-4-e4b`](https://www.xybrid.ai/models/gemma-4-e4b) | [ツール呼び出し](https://docs.xybrid.dev/en/docs/guides/tool-calling)、実効パラメータ数 2.3B と 4.5B |
| **LFM3** · Liquid AI | [`lfm3-1.7b`](https://www.xybrid.ai/models/lfm3-1.7b) | 推論、ツール呼び出し、16 言語 |
| **LFM2.5** · Liquid AI | [`lfm2.5-230m`](https://www.xybrid.ai/models/lfm2.5-230m) · [`lfm2.5-350m`](https://www.xybrid.ai/models/lfm2.5-350m) | 230M と 350M のパラメータ数でツール呼び出しに対応 |
| **Bonsai 27B** · PrismML | [`bonsai-27b`](https://www.xybrid.ai/models/bonsai-27b) | 1 ビット重み、27B パラメータ、テキストと画像の入力、Apple Silicon 搭載の macOS のみ |

**さらに、ほぼすべての GGUF モデルも動かせます。** llama.cpp が読み込めるモデルなら、レジストリへの登録もメタデータの記述も不要です。
Llama、Mistral、Phi、DeepSeek、独自にファインチューニングしたモデルも使えます。

```sh
xybrid run --huggingface "unsloth/Qwen3.5-4B-GGUF:Q4_K_M" --input-text "Hello"  # Hugging Face から
xybrid run --model-file ./my-model.gguf --input-text "Hello"                     # ローカルファイルから
```

アプリでは、Flutter、Swift、Kotlin、React Native の `fromModelFile` で同じファイルを読み込めます。
Unity では `FromModelFile`、Python では `from_model_file` を使います。

### 視覚言語モデル

| モデル | レジストリ ID | 特長 |
|--------|---------------|------|
| **LFM3-VL 2B** · Liquid AI | [`lfm3-vl-2b`](https://www.xybrid.ai/models/lfm3-vl-2b) | 文書、グラフ、アプリ画面、物体のグラウンディング、ツール呼び出し |
| **LFM2-VL 450M** · Liquid AI | [`lfm2-vl-450m`](https://www.xybrid.ai/models/lfm2-vl-450m) | プロジェクター込みで約 308 MB |
| **Bonsai 27B** · PrismML | [`bonsai-27b`](https://www.xybrid.ai/models/bonsai-27b) | 1 ビット重みの 27B パラメータ、Apple Silicon 搭載の macOS のみ |

**さらに**、`mmproj` プロジェクターと組み合わせた llama.cpp の視覚 GGUF も動かせます。たとえば Gemma 4 です（レジストリ ID ではテキストのみ読み込みます）。
詳しくは[視覚モデルの設定ガイド](https://docs.xybrid.dev/en/docs/guides/vision-models)を参照してください。

### 音声認識

| モデル | レジストリ ID | 特長 |
|--------|---------------|------|
| **Whisper Tiny / Base** · OpenAI | [`whisper-tiny-ggml`](https://www.xybrid.ai/models/whisper-tiny-ggml) · [`whisper-base-ggml`](https://www.xybrid.ai/models/whisper-base-ggml) · [`whisper-tiny-en-ggml`](https://www.xybrid.ai/models/whisper-tiny-en-ggml) · [`whisper-base-en-ggml`](https://www.xybrid.ai/models/whisper-base-en-ggml) | 39M と 74M パラメータ、`-en` 付きの ID は英語専用、iOS では Core ML エンコーダーを使用 |
| **Whisper Small / Medium** · OpenAI | [`whisper-small-ggml`](https://www.xybrid.ai/models/whisper-small-ggml) · [`whisper-medium-ggml`](https://www.xybrid.ai/models/whisper-medium-ggml) | 244M と 769M パラメータ |
| **Whisper Large v3 Turbo** · OpenAI | [`whisper-large-v3-turbo-ggml`](https://www.xybrid.ai/models/whisper-large-v3-turbo-ggml) | 809M パラメータ、最高精度 |

**さらに NVIDIA Parakeet** も、ユーザーが用意した GGUF で動かせます。transcribe.cpp によるバッチ文字起こしで、セグメント、単語、トークン単位のタイムスタンプを返します。
現在は Rust のみで、オプションの `asr-transcribecpp` フィーチャーが必要です（[`TranscribeCpp` テンプレート](docs/sdk/MODEL_METADATA.md#transcribecpp)）。

### テキスト読み上げ

| モデル | レジストリ ID | 特長 |
|--------|---------------|------|
| **Phonon 31M** · Gradium | [`phonon-31m-en`](https://www.xybrid.ai/models/phonon-31m-en) | 英語、ストリーミング、38 音声、Kotlin と React Native SDK の Android arm64 版、0.24.0 以降は Swift と React Native SDK の iOS 版 |
| **Kokoro 82M** · hexgrad | [`kokoro-82m`](https://www.xybrid.ai/models/kokoro-82m) | アメリカ英語とイギリス英語の 24 音声、全プラットフォーム |
| **NeuTTS Nano / Air** · Neuphonic | [`neutts-nano-q4`](https://www.xybrid.ai/models/neutts-nano-q4) · [`neutts-air-q4`](https://www.xybrid.ai/models/neutts-air-q4) | 120M と約 500M パラメータ、英語のプリセット音声がそれぞれ 6 種類と 2 種類 |
| **Phonon 13.3M / 6.8M / 4.5M** · Gradium | [`phonon-13.3m-en`](docs/sdk/PHONON.md#the-non-commercial-checkpoints) · [`phonon-6.8m-en`](docs/sdk/PHONON.md#the-non-commercial-checkpoints) · [`phonon-4.5m-en-9voices`](docs/sdk/PHONON.md#the-non-commercial-checkpoints) | **非商用利用のみ**（CC BY-NC 4.0）、英語、ストリーミング、38 音声（4.5M は内蔵の 9 音声）、Kotlin と React Native SDK の Android arm64 版、レジストリには未登録 |

Xybrid は Gradium と協力し、Phonon の音声合成を Android に対応させました。Android 10 以降の arm64 デバイスでは、Kotlin と React Native のアプリで `phonon-31m-en` をオンデバイスで実行できます。0.24.0 以降は、Swift と React Native のアプリでも iOS デバイスと arm64 の iOS シミュレーターで実行できます。
音声の選択、ストリーミング、iOS アプリに同梱が必要なエンジンのライセンス表記、macOS と Linux 向けのカスタムビルドは [Phonon ガイド](docs/sdk/PHONON.md)で説明しています。

### 独自モデルの使用

レジストリ外のモデルで必要なものは、形式によって決まります。

- **GGUF**（llama.cpp）：何も不要です。Xybrid が GGUF ヘッダーから設定を読み取ります。
- **ONNX**（ONNX Runtime）：モデルの入力、前処理、出力を記述した `model_metadata.json` が必要です。
- **SafeTensors**（Candle）：Xybrid が実装したアーキテクチャに限られ、現在は Whisper です。

[カスタムモデルガイド](docs/guides/custom-models.md)

<details>
<summary>モデルの設定</summary>

> **注意**: BYMサポートは実験的な機能です。`model_metadata.json`のスキーマは安定していますが、AI支援ツール（`/xybrid-init`）は現在活発に開発中であり、すべてのモデルタイプに対応しているとは限りません。

**AIアシスタントを使用する場合**（Claude Code、Codexなど）:

```sh
# プロジェクトにxybridスキルをインストール
curl -sSL https://raw.githubusercontent.com/xybrid-ai/xybrid/master/tools/scripts/install-skills.sh | bash

# HuggingFaceモデルからmodel_metadata.jsonを生成
claude /xybrid-init onnx-community/Kokoro-82M-v1.0-ONNX
```

スキルはエージェント非依存で、[`agents/skills/`](agents/skills/)に配置されます。インストーラーはClaude Code（`.claude/skills`）とCodex（`.codex/skills`）にシンボリックリンクを作成します。

インストーラーは`/xybrid-connect`も追加します。サインアップなしでプロジェクトをXybridコンソールに接続するスキルです。`xybrid connect`（CLI 0.18.0以降）を実行して仮のワークスペースを作成し、制限付きキーをgitignore済みのファイルに保存し、GitHubでワークスペースをクレーム（引き継ぎ）するための非公開リンクを渡します。クレームしない場合、キーは7日後に停止し、ワークスペースは14日後に削除されます。詳しくは[APIキー](https://docs.xybrid.dev/en/docs/concepts/api-keys#provisional-workspaces)を参照してください。

**手動の場合** — モデルディレクトリに`model_metadata.json`を作成:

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

完全なスキーマについては[モデルメタデータドキュメント](docs/sdk/MODEL_METADATA.md)を参照するか、[`integration-tests/fixtures/models/`](integration-tests/fixtures/models/)の既存の例をご覧ください。

</details>

---

## 機能

| 機能 | iOS | Android | macOS | Linux | Windows |
|------------|-----|---------|-------|-------|---------|
| 音声認識 | ✅ | ✅ | ✅ | ✅ | ✅ |
| テキスト読み上げ | ✅ | ✅ | ✅ | ✅ | ✅ |
| LLM | ✅ | ✅ | ✅ | ✅ | ✅ |
| 画像認識モデル | ✅ | ✅ | ✅ | ✅ | ✅ |
| ツール呼び出し | ✅ | ✅ | ✅ | ✅ | ✅ |
| 埋め込み | 🔜 | 🔜 | 🔜 | 🔜 | 🔜 |
| マルチモデルパイプライン（MMP） | ✅ | ✅ | ✅ | ✅ | ✅ |
| モデルのダウンロードとキャッシュ | ✅ | ✅ | ✅ | ✅ | ✅ |
| ハードウェアアクセラレーション | 実機は Metal（llama.cpp）、シミュレータは CPU | CPU | Metal | CPU、オプトインのVulkan | CPU |

**SDK MMP サポート:** Flutter ✅ · Rust ✅ · Kotlin ✅ · Swift ✅ · React Native ✅ · Unity ✅

**ツール呼び出し:** ローカルモデルが自分で定義した関数を呼び出せます。ツールは単なる
データで、ループを回すのは自分のコードです。詳しくは
[ツール呼び出しガイド](https://docs.xybrid.dev/en/docs/guides/tool-calling)を参照してください。

**埋め込み:** テキスト埋め込みモデル（EmbeddingGemma 2、all-MiniLM など）は、すでに
持ち込みモデルとして実行できます。詳しくは
[カスタムモデルガイド](docs/guides/custom-models.md#sentence-embeddings)（英語）を参照してください。
レジストリのモデルは近日公開予定です。

---

## なぜXybridなのか？

- **プライベート / オフライン** — 推論はオンデバイスで実行され、初回のモデルダウンロード後はネットワークなしでも動作します。
- **1つのAPIで5プラットフォーム** — iOS、Android、macOS、Linux、Windows。
- **複数バックエンドを1つのAPIで** — ONNX Runtime、llama.cpp（GGUF）、whisper.cpp、Candle、CoreML、zzz 音声エンジン、transcribe.cpp。
- **マルチモデルパイプライン** — ASR → LLM → TTS を1回の呼び出しで連鎖。
- **ツール呼び出し** — ローカルモデルが自分で定義した関数を呼び出せます。すべてのSDKで利用可能。
- **アプリを再リリースせずにモデルを差し替え** — モデルは実行時にレジストリから解決され、デバイス上にキャッシュされます。
- **クラウドフォールバック** — 実行ごとにオプトイン（[ドキュメント](https://docs.xybrid.dev/en/docs/concepts/hybrid-execution)）。
- **制御できるテレメトリ** — APIキーによるオプトイン（[ドキュメント](docs/telemetry/registry.md)）。
- **ハードウェアアクセラレーション** — Apple では Metal、Linux ではオプトインの Vulkan。Android と Windows は現時点では CPU（[ドキュメント](docs/INSTALLATION.md#platform-features)）。

### 比較

| | Xybrid | Ollama | llama.cpp | ONNX Runtime |
|---|---|---|---|---|
| モバイル（iOS/Android） | ✅ | ❌ | ❌ | ✅ |
| ゲームエンジン（Unity） | ✅ | ❌ | ❌ | ❌ |
| マルチモデルパイプライン（MMP） | ✅ | ❌ | ❌ | ❌ |
| ASR + TTS + LLMを1つのSDKで | ✅ | ❌ | ❌ | ❌ |
| インプロセス実行（サーバー不要） | ✅ | ❌ | ✅ | ✅ |
| クラウド不要 | ✅ | ✅ | ✅ | ✅ |

---

## コミュニティ

- [ドキュメント](https://docs.xybrid.dev)
- [Discord](https://discord.gg/YhFHHkhbad)
- [X (Twitter)](https://x.com/xybrid_ai)
- [GitHub Issues](https://github.com/xybrid-ai/xybrid/issues)

## コントリビューション

コントリビューションを歓迎します！開発環境のセットアップ、プルリクエストの提出、新しいモデルの追加に関するガイドラインについては、[CONTRIBUTING.md](./CONTRIBUTING.md)を参照してください。

## スター履歴

[![Star History Chart](https://api.star-history.com/svg?repos=xybrid-ai/xybrid&type=date&legend=bottom-right)](https://www.star-history.com/#xybrid-ai/xybrid&type=date&legend=bottom-right)

## ライセンス

Apache License 2.0 — 詳細は[LICENSE](./LICENSE)を参照してください。
