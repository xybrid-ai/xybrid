# Xybrid Android Example

This is a native Android example app demonstrating how to integrate the Xybrid SDK using Kotlin and Jetpack Compose. It loads a model from a local bundle directory and runs real TTS inference via `TemplateExecutor`.

## Features

- **SDK Initialization**: Shows proper SDK startup flow with loading and error states
- **Model Loading**: Loads models from a local bundle path using `XybridModel.fromBundle()`
- **TTS Inference**: Runs text-to-speech inference with result display and latency metrics from `XybridResult.latencyMs`
- **Error Handling**: Displays `XybridError` messages (ModelNotFound, InferenceError, IoError, etc.)
- **Jetpack Compose UI**: Modern declarative UI with Material 3 design
- **Proper Async Handling**: Uses Kotlin coroutines for all SDK operations on `Dispatchers.IO`

## Prerequisites

| Tool | Required Version | Notes |
|------|------------------|-------|
| Android Studio | Hedgehog (2023.1.1) or later | [Download](https://developer.android.com/studio) |
| JDK | 11+ | Included with Android Studio |
| Android SDK | API 29+ (Android 10) | Via SDK Manager |
| Rust toolchain | With Android targets | For building native libraries |
| Android NDK | r26+ | For cross-compilation |

## Quick Start

### 1. Open and Build (published SDK)

By default the example resolves `ai.xybrid:xybrid-kotlin` from the filtered
Xybrid Maven repository (`https://maven.xybrid.dev/releases`) configured in
`settings.gradle.kts` — no native build is needed:

```bash
cd xybrid/examples/android
open -a "Android Studio" .
```

Or build from the command line:

```bash
./gradlew assembleDebug
```

Stable releases are signed and immutable. Historical Maven Central versions
remain resolvable through 0.23.0; 0.24.0 was not published there. To test a
manual preview, add the filtered `https://maven.xybrid.dev/previews`
repository and pin the exact version reported by the preview workflow run.

### Local working-tree SDK (`-PxybridLocal=true`)

To build the SDK from this checkout instead of the published artifact, build
the Bazel AAR and stage its jniLibs where `bindings/kotlin` expects them:

```bash
# From the xybrid repo root — build the AAR, then stage its jniLibs where
# this example's Gradle module looks (bindings/kotlin/libs/)
bazel build -c opt //bindings/kotlin:xybrid_kotlin_aar
rm -rf bindings/kotlin/libs && mkdir -p bindings/kotlin/libs /tmp/aar
unzip -o -q bazel-bin/bindings/kotlin/xybrid-kotlin.aar 'jni/*' -d /tmp/aar
cp -r /tmp/aar/jni/* bindings/kotlin/libs/

cd examples/android
./gradlew -PxybridLocal=true assembleDebug
```

This stages `libxybrid_bolt.so`, `libonnxruntime.so`, and `libc++_shared.so` for each ABI (arm64-v8a, armeabi-v7a, x86_64) into `bindings/kotlin/libs/`.

See [bindings/kotlin/README.md](../../bindings/kotlin/README.md) for detailed build instructions.

### 3. Set your API key (optional)

The app reads its Xybrid API key (and optionally a trace endpoint, a full OTLP
trace URL) **at run time** from its own private storage. Nothing is compiled
into the APK, so building the app never puts a key inside it, whatever your
environment, `local.properties` or Gradle properties hold. (Earlier versions
built `XYBRID_API_KEY` into `BuildConfig`. That shipped the key to everyone
who installed the APK. The build now ignores those settings and prints a
warning.)

**In the app.** Open the **Xybrid API key** card, tap **Set key**, paste
your key (and a trace endpoint if you want one), and tap **Save & restart**.
The SDK reads its configuration once per process, so the app restarts to apply
it. **Remove key & restart** goes back to anonymous.

**With adb (debug builds).** Copy
[`xybrid.properties.example`](xybrid.properties.example) to
`xybrid.properties` (gitignored), fill in your key, and push it into the app's
private storage:

```bash
adb shell "run-as ai.xybrid.example sh -c 'mkdir -p no_backup && cat > no_backup/xybrid.properties'" < xybrid.properties
adb shell am force-stop ai.xybrid.example   # applies on the next start
```

`run-as` only works on debuggable builds, which is what Android Studio
installs. To remove the key:
`adb shell run-as ai.xybrid.example rm no_backup/xybrid.properties`, then
`adb shell am force-stop ai.xybrid.example` (a running app keeps the key it
started with).

The key stays in the app's `no_backup` directory: other apps can't read it,
and it is left out of device backups. Both values are optional: without a key
the app runs anonymously (on-device inference, no trace export). With a key,
`MainActivity` passes it to `Xybrid.init` and also starts trace export with
`Xybrid.Observability.xybrid(apiKey).start()`. The SDK never exports on the
key alone. A trace endpoint points those traces at a self-hosted or tunneled
endpoint instead of Xybrid. Get a key at
[console.xybrid.dev](https://console.xybrid.dev).

### 4. Obtain Model Files

The app loads models from the device filesystem. You need to place model files on the device before running inference.

**Option A: Push from fixtures (recommended for development)**

If you have model files in the repo's `fixtures/models/` directory:

```bash
# Push a model directory to the device/emulator
adb push ../../integration-tests/fixtures/models/kokoro-82m /data/local/tmp/models/kokoro-82m
```

Then update the model path in the app to `/data/local/tmp/models/kokoro-82m`.

**Option B: Push to app-private storage**

```bash
# Get the app's files directory path (after installing the app)
adb shell run-as ai.xybrid.example mkdir -p files/models/kokoro-82m

# Push model files
adb push model_metadata.json /sdcard/tmp_model/
adb push model.onnx /sdcard/tmp_model/
adb push tokens.txt /sdcard/tmp_model/
adb push voices.bin /sdcard/tmp_model/

# Copy into app storage
adb shell run-as ai.xybrid.example cp /sdcard/tmp_model/* files/models/kokoro-82m/
```

The app defaults to `<app-files-dir>/models/kokoro-82m` — you can edit the path in the UI.

**Required model files** (for kokoro-82m TTS):
- `model_metadata.json` — Execution configuration
- `model.onnx` — ONNX model file
- `tokens.txt` — Phoneme token vocabulary
- `voices.bin` — Voice embeddings

### 5. Run the App

1. Select a device or emulator (API 29+)
2. Click **Run** (Shift+F10)
3. Tap **Initialize SDK**
4. Enter the model bundle path (or use the default)
5. Tap **Load Model**
6. Enter text and tap **Run Inference**

## SDK Usage Patterns

### Model Loading (from bundle)

```kotlin
import ai.xybrid.XybridModel
import ai.xybrid.XybridError
import ai.xybrid.displayMessage

try {
    val model = XybridModel.fromBundle("/path/to/model.xyb")
    // Model ready for inference
} catch (e: XybridError.ModelNotFound) {
    println("Model not found: ${e.displayMessage}")
} catch (e: XybridError.IoError) {
    println("I/O error: ${e.displayMessage}")
}
```

### Text-to-Speech (TTS)

```kotlin
import ai.xybrid.Envelope

val envelope = Envelope.text(
    text = "Hello, world!",
    voiceId = "af_bella",  // Optional voice ID
    speed = 1.0            // Optional speed multiplier
)

val result = model.run(envelope)
if (result.success) {
    val audioBytes = result.audioBytes   // PCM audio data
    val latencyMs = result.latencyMs     // Inference latency
}
```

### Thinking / Reasoning models (chain-of-thought)

Reasoning models (flagged `reasoning: true` in their metadata, e.g.
`lfm2.5-1.2b-thinking`) produce a chain-of-thought before their answer. xybrid
strips the `<think>…</think>` reasoning out of the answer text and surfaces it
separately on `result.reasoningContent` — `null` for non-thinking models.

```kotlin
import ai.xybrid.Envelope
import ai.xybrid.text

val result = model.run(Envelope.text("Is 97 a prime number? Reason, then answer."))

// The answer — never contains the <think> reasoning markup
result.text?.let { println("Answer: $it") }

// The chain-of-thought — null unless the model is a thinking model
result.reasoningContent?.let { println("Reasoning: $it") }
```

In this example app: pick **"LFM2.5 1.2B Thinking"** from the model list, run a
prompt, and expand the **Reasoning (chain-of-thought)** section under the answer.

### Error Handling with Coroutines

```kotlin
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import ai.xybrid.XybridError
import ai.xybrid.displayMessage

suspend fun loadAndRun(path: String, text: String) {
    withContext(Dispatchers.IO) {
        try {
            val model = XybridModel.fromBundle(path)
            val result = model.run(Envelope.text(text))
            // Handle result...
        } catch (e: XybridError) {
            println("Error: ${e.displayMessage}")
        }
    }
}
```

## Project Structure

```
android/
├── app/
│   ├── src/main/
│   │   ├── java/ai/xybrid/example/
│   │   │   ├── MainActivity.kt         # Activity entry point (reads the key at run time)
│   │   │   ├── XybridExampleApp.kt      # Main Compose UI with real SDK calls
│   │   │   ├── settings/                # The run-time API key store
│   │   │   └── ui/theme/                # Material 3 theme
│   │   ├── res/                         # Android resources
│   │   └── AndroidManifest.xml
│   └── build.gradle.kts                 # App module build config
├── build.gradle.kts                     # Root build config
├── settings.gradle.kts                  # Filtered Xybrid Maven repository + local module switch
├── gradle.properties                    # Gradle settings
├── xybrid.properties.example            # API key file to push with adb
└── README.md                            # This file
```

## Troubleshooting

### Build Fails: "SDK location not found"

Set `ANDROID_HOME` environment variable or let Android Studio configure it automatically:

```bash
export ANDROID_HOME="$HOME/Library/Android/sdk"
```

### UnsatisfiedLinkError at Runtime

Native libraries aren't built or included. Build them with:

```bash
bazel build -c opt //bindings/kotlin:xybrid_kotlin_aar
```

### Model Not Found Error

Ensure the model directory exists on the device and contains `model_metadata.json`. Check with:

```bash
adb shell ls -la /data/local/tmp/models/kokoro-82m/
```

### Gradle Sync Failed

1. File > Invalidate Caches / Restart
2. Delete `.gradle` and `build` directories
3. Sync Project with Gradle Files

## Requirements

| Requirement | Value |
|-------------|-------|
| Minimum SDK | API 29 (Android 10) |
| Target SDK | API 34 (Android 14) |
| Kotlin | 1.8.22 |
| Compose BOM | 2023.06.01 |
| AGP | 7.4.2 |

## API Reference

- **[SDK API Reference](../../docs/sdk/API_REFERENCE.md)** - Complete API specification
- **[Kotlin SDK Docs](../../docs/sdk/kotlin.md)** - Kotlin-specific documentation
- **[Online Documentation](https://docs.xybrid.dev/docs/sdks/android)** - Full guides and tutorials

## Related

- [Main Examples README](../README.md) - All platform examples
- [Xybrid Kotlin SDK](../../bindings/kotlin/README.md)
- [Xybrid Repository](https://github.com/xybrid-ai/xybrid)

## License

MIT License - See [LICENSE](../../LICENSE) for details.
