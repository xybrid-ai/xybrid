# Xybrid Example Apps

Platform-specific reference implementations demonstrating how to integrate the Xybrid SDK for on-device ML inference.

## Quick Start

| Platform | Directory | Command | Sample |
|----------|-----------|---------|--------|
| [Browser/Web preview](#browserweb-preview) | `../bindings/web/` | `cd ../bindings/web && pnpm install && pnpm dev:example` | In-browser LiteRT a+b tensor demo |
| [Flutter](#flutter) | `flutter/` | `cd flutter && flutter run` | [README](flutter/README.md) |
| [iOS (Swift)](#ios-swift) | `ios/` | `open ios/XybridExample.xcodeproj` | [README](ios/README.md) |
| [Android (Kotlin)](#android-kotlin) | `android/` | `cd android && ./gradlew assembleDebug` | [README](android/README.md) |
| [Unity](#unity) | `unity/` | Open in Unity Hub | [xybrid-unity-tavern](https://github.com/xybrid-ai/xybrid-unity-tavern) |
| [Godot](#godot) | `godot/starter/` | `../tools/scripts/godot-smoke.sh` | [README](../bindings/godot/README.md) |

---

## Godot

The Godot 4.5+ desktop starter uses `load_async()` and `run_async()` to keep the scene responsive.
Build the [GDExtension](../bindings/godot/README.md) from source and copy it into the project.
Run these commands from the repository root.

```bash
tools/scripts/build-godot.sh debug
mkdir -p examples/godot/starter/addons
cp -R bindings/godot/addons/xybrid examples/godot/starter/addons/
XYBRID_GODOT_MODEL=lfm2.5-230m godot --editor --path examples/godot/starter
```

Press **F5** to run the model. The first load downloads it. Without `XYBRID_GODOT_MODEL`,
the scene only initializes the SDK. The addon uses godot-rust (MPL-2.0).

To run a model that is already on disk, point `XYBRID_GODOT_MODEL_DIR` at the directory
holding it and press **F5**. The directory wins over `XYBRID_GODOT_MODEL`, so nothing is
downloaded, and a bad directory is reported as an error rather than retried from the registry.

```bash
XYBRID_GODOT_MODEL_DIR=/home/you/models/lfm2.5-230m godot --editor --path examples/godot/starter
```

For a headless check without model weights, run the smoke script from the repository root.
It builds and stages the addon automatically. Set `GODOT_BIN` if needed.

```bash
tools/scripts/godot-smoke.sh
```

---

## Browser/Web Preview

Browser-native LiteRT.js adapter example: loads a pinned TFLite addition model,
runs it entirely in the browser on wasm or WebGPU, and verifies every output
equals elementwise a+b.

### Getting Started

```bash
cd ../bindings/web
pnpm install
pnpm dev:example
```

---

## Flutter

Cross-platform example app for iOS, Android, and macOS using the Flutter SDK binding.

### Prerequisites

| Tool | Required Version | Installation |
|------|------------------|--------------|
| Flutter | 3.19.0+ | [flutter.dev/docs/get-started/install](https://flutter.dev/docs/get-started/install) |
| Dart | 3.3.0+ | Included with Flutter |
| Xcode | 15.0+ | Mac App Store (for iOS/macOS) |
| Android Studio | Hedgehog+ | [developer.android.com/studio](https://developer.android.com/studio) (for Android) |
| Deployment Target | iOS 16.0+, macOS 14.0+ (Apple Silicon) | - |
| Android SDK | API 29+ (Android 10) | Via SDK Manager |

### Getting Started

```bash
cd flutter
flutter pub get
flutter run
```

### Features Demonstrated

- **SDK Initialization**: Async `Xybrid.init()` with loading/error states
- **Model Loading**: `XybridModelLoader.fromRegistry()` with progress indication
- **Text-to-Speech (TTS)**: `XybridEnvelope.text()` inference with audio playback
- **Speech-to-Text (ASR)**: Microphone recording with `XybridEnvelope.audio()`
- **Pipelines**: Multi-stage workflows via `XybridPipeline.fromYaml()`
- **Error Handling**: `XybridException` patterns with retry logic

See [flutter/README.md](flutter/README.md) for detailed documentation.

---

## iOS (Swift)

Native iOS example using SwiftUI and the Xybrid Swift SDK.

### Prerequisites

| Tool | Required Version | Installation |
|------|------------------|--------------|
| Xcode | 15.3+ | Mac App Store |
| iOS Deployment Target | 16.0+ | - |
| Bazel (via bazelisk) | per `.bazelversion` | `brew install bazelisk` (for the XCFramework build) |

### Getting Started

```bash
# Open in Xcode
open ios/XybridExample.xcodeproj

# Or build from command line
cd ios
xcodebuild -project XybridExample.xcodeproj \
  -scheme XybridExample \
  -destination 'generic/platform=iOS Simulator' \
  EXCLUDED_ARCHS=x86_64 \
  CODE_SIGNING_ALLOWED=NO
```

**Note**: To enable full SDK functionality, build the XCFramework first:

```bash
# From xybrid repo root
bazel build --config=ios //bindings/apple:XybridFFI
unzip -o bazel-bin/bindings/apple/XybridFFI.xcframework.zip -d bindings/apple/XCFrameworks
./bindings/apple/scripts/set-natives-mode.sh --set-local   # revert with --set-remote before committing
```

### Features Demonstrated

- **SDK Initialization**: Async startup with Swift concurrency
- **Model Loading**: Text field for model ID, load button with progress
- **TTS Inference**: Text input, inference execution, audio playback
- **Live Camera Vision**: On-device VLM captions that refresh as the scene changes
- **Structured Extraction**: LFM2.5-230M turns text into schema-valid JSON through GBNF constrained decoding
- **Result Display**: Status, latency metrics, Play Audio button
- **Error Handling**: User-friendly error messages with retry

See [ios/README.md](ios/README.md) for detailed documentation.

---

## Android (Kotlin)

Native Android example using Jetpack Compose and the Xybrid Kotlin SDK.

### Prerequisites

| Tool | Required Version | Installation |
|------|------------------|--------------|
| Android Studio | Hedgehog (2023.1.1)+ | [developer.android.com/studio](https://developer.android.com/studio) |
| JDK | 11+ | Included with Android Studio |
| Android SDK | API 29+ (Android 10) | Via SDK Manager |
| Rust | 1.70+ | [rustup.rs](https://rustup.rs) (for native lib build) |

### Getting Started

```bash
cd android

# Set Android SDK location (if not using Android Studio)
export ANDROID_HOME="$HOME/Library/Android/sdk"  # macOS
# export ANDROID_HOME="$HOME/Android/Sdk"        # Linux

# Build
./gradlew assembleDebug

# Install to connected device
adb install app/build/outputs/apk/debug/app-debug.apk
```

**Note**: To enable full SDK functionality, build native libraries first:

```bash
# From xybrid repo root — build the AAR, then stage its jniLibs where the
# example's Gradle module looks (bindings/kotlin/libs/)
bazel build -c opt //bindings/kotlin:xybrid_kotlin_aar
rm -rf bindings/kotlin/libs && mkdir -p bindings/kotlin/libs /tmp/aar
unzip -o -q bazel-bin/bindings/kotlin/xybrid-kotlin.aar 'jni/*' -d /tmp/aar
cp -r /tmp/aar/jni/* bindings/kotlin/libs/
```

### Features Demonstrated

- **SDK Initialization**: Proper startup flow with loading states
- **Model Loading**: Registry-based model download and caching
- **TTS Inference**: Text input, inference execution with result display
- **Coroutines**: Kotlin coroutine usage for async operations
- **Material 3**: Modern Jetpack Compose UI

See [android/README.md](android/README.md) for detailed documentation.

---

## Unity

Unity example project for on-device ML inference in games.

### Prerequisites

| Tool | Required Version | Installation |
|------|------------------|--------------|
| Unity | 2022.3 LTS | [unity.com/download](https://unity.com/download) |
| Xcode | 14.0+ | Mac App Store (for iOS builds) |
| Android Studio | Hedgehog+ | [developer.android.com/studio](https://developer.android.com/studio) (for Android builds) |
| Rust | 1.70+ | [rustup.rs](https://rustup.rs) (for native lib build) |

### Getting Started

1. Open Unity Hub
2. Click "Open" and select the `examples/unity` directory
3. Wait for Unity to import the project
4. Open `Assets/Scenes/SampleScene`
5. Press Play to test in the editor

**Note**: To enable full SDK functionality, build native libraries first:

```bash
# Host platform — builds and stages into the Unity package (editor testing)
cargo xtask build-ffi --deploy-unity

# Device targets mirror .github/workflows/build-unity.yml: build the bolt
# native with Bazel, then stage it (with its Unity .meta) into
# bindings/unity/Runtime/Plugins/<Platform>/ — no manual copying:
bazel build --config=ios //crates/xybrid-bolt:xybrid_bolt_staticlib               # iOS
bazel build --config=macos-metal -c opt //crates/xybrid-bolt:xybrid_bolt_cdylib   # macOS
bazel build --config=android-arm64 //crates/xybrid-bolt:xybrid_bolt_cdylib        # Android (also android-armv7, android-x86_64)
python3 tools/scripts/stage_unity_native.py --lib <bazelisk cquery --output=files path> --target <triple>
```

See [unity/README.md](unity/README.md) for details.

### Features Demonstrated

- **SDK Initialization**: Automatic startup on scene load
- **Model Loading**: Registry-based model download
- **TTS Inference**: UI Canvas with text input and results display
- **Latency Metrics**: Real-time timing measurement
- **Cross-Platform**: Builds for iOS, Android, macOS

See [unity/README.md](unity/README.md) for detailed documentation.

---

## Common Issues

### "Module/Library not found"

Native libraries need to be built from Rust before the SDK works:

| Example | Build Command |
|----------|---------------|
| iOS | `bazel build --config=ios //bindings/apple:XybridFFI` + unzip into `bindings/apple/XCFrameworks` (see the iOS section above) |
| Android | `bazel build -c opt //bindings/kotlin:xybrid_kotlin_aar` + stage jniLibs into `bindings/kotlin/libs/` (see the Android section above) |
| Unity | `cargo xtask build-ffi --deploy-unity` (see the Unity section above) |

### "Model not found"

1. Check internet connectivity
2. Verify the model ID exists in the registry: `xybrid models list`
3. For offline usage, download models first: `xybrid fetch --model <model-id>`

### Build failures

| Issue | Solution |
|-------|----------|
| "SDK location not found" (Android) | Set `ANDROID_HOME` environment variable |
| "Target 'aarch64-apple-ios' not installed" | Run `rustup target add aarch64-apple-ios` |
| "minSdk is too high" (Android) | Use Android 10 (API 29) or later for the Kotlin, Flutter and Unity examples |
| Xcode signing errors | Configure development team in Xcode |

### Microphone permission denied

Ensure permission declarations are configured:

| Platform | File | Setting |
|----------|------|---------|
| iOS | `Info.plist` | `NSMicrophoneUsageDescription` |
| Android | `AndroidManifest.xml` | `android.permission.RECORD_AUDIO` |
| macOS | `Info.plist` + entitlements | `NSMicrophoneUsageDescription` + `com.apple.security.device.audio-input` |

---

## SDK API Reference

The Xybrid SDK follows a consistent pattern across all platforms:

```
1. Initialize SDK    →  Xybrid.init()
2. Load Model        →  loader.load()
3. Run Inference     →  model.run(envelope)
```

### Core API Documentation

- **[API Reference](../docs/sdk/API_REFERENCE.md)** - Complete SDK API specification
- **[Flutter SDK](../bindings/flutter/README.md)** - Flutter-specific documentation
- **[Kotlin SDK](../bindings/kotlin/README.md)** - Kotlin-specific documentation
- **[Swift SDK](../bindings/apple/README.md)** - Swift-specific documentation

### Online Documentation

- **[docs.xybrid.dev](https://docs.xybrid.dev)** - Full documentation site
- **[docs.xybrid.dev/docs/quickstart](https://docs.xybrid.dev/docs/quickstart)** - Quickstart, then a guide per SDK

---

## Project Structure

```
examples/
├── README.md           # This file
├── flutter/            # Flutter cross-platform example
│   ├── lib/main.dart   # Demo screens (7 demos)
│   ├── pubspec.yaml    # Dependencies
│   └── README.md       # Flutter-specific docs
├── ios/                # Native iOS (Swift) example
│   ├── XybridExample/  # SwiftUI source
│   └── README.md       # iOS-specific docs
├── android/            # Native Android (Kotlin) example
│   ├── app/            # Jetpack Compose source
│   └── README.md       # Android-specific docs
└── unity/              # Unity game example
    ├── Assets/         # Scenes, scripts, plugins
    └── README.md       # Unity-specific docs
```

---

## Contributing Examples

When adding new examples:

1. **Create the example** in the appropriate platform directory
2. **Include a README.md** with prerequisites, setup, and run instructions
3. **Keep dependencies minimal** and well-documented
4. **Test on actual devices** when possible
5. **Follow existing patterns** and code style
6. **Link to API documentation** where appropriate

---

## License

MIT License - See [LICENSE](../LICENSE) for details.

## Related

- [Main Xybrid Repository](https://github.com/xybrid-ai/xybrid)
- [Xybrid Model Registry](https://huggingface.co/xybrid-ai)
- [Xybrid Documentation](https://docs.xybrid.dev)
