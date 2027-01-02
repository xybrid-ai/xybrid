# React Native installed-package checks

Standalone Expo app that qualifies the **published** `@xybrid/react-native`
package (npm + Maven Central + release XCFramework) on current Expo.

Pinned versions (update deliberately after new releases):

| Package | Version |
|---------|---------|
| Expo | 58.0.25 |
| React Native | 0.88.1 |
| React | 19.3.0 |

The `@xybrid/react-native` version in `package.json` and the lockfile is only
the baseline for local runs. CI installs the version under test over it.

## When it runs

Before a release draft, `release-prep.yml` tests the packed SDK and its
candidate XCFramework on an arm64 iOS simulator. After npm approval,
`verify-react-native-published.yml` checks the public installation on iOS
and an Android x86_64 emulator. It also runs weekly against npm `latest`.

```sh
gh workflow run verify-react-native-published.yml -f version=<published-version>
```

On iOS with SDK 0.24.0 or later the app first checks Phonon speech. It
requires audible mono PCM16 at 24 kHz, contiguous sample offsets, a
cancelled stream and a new batch after cancellation.

The Android job builds a single minified APK for arm64-v8a and x86_64.
From SDK 0.16.0 it verifies that only arm64-v8a includes speech, that its
library links against Android API 29 and that all fourteen notices survive
packaging. The emulator runs the x86_64 code. It cannot test ARM64 synthesis.

On both platforms the app loads FunctionGemma 270M from a staged documents path, runs
version / load / info / warmup / inference / streaming / cancel / conversation /
constrained JSON / release checks, and writes
`xybrid-consumer-smoke-report.json` into the app sandbox. CI host runners
launch a Release build (embedded Hermes bundle — no Metro), collect that JSON,
and fail on missing, stale, incomplete, or failed reports.

Android `minSdkVersion` is 29 via `expo-build-properties`. iOS keeps Expo’s
higher minimum (the published pod declares 16.0).

## Local setup

For the published Android package, run the following commands in a fresh
checkout. Expo's default `mavenCentral()` resolves the Kotlin dependency.

```sh
cd bindings/react-native/consumer-smoke
npm ci
npm install --no-save "@xybrid/react-native@$VERSION"
CI=1 npx expo prebuild --platform android --no-install
npx expo run:android
```

Stage the FunctionGemma weights and `model_metadata.json` in the app's
`models/functiongemma-270m-it/` directory. The CI host runner under
`tools/scripts/rn_consumer_smoke/` stages the fixture before launch.

## Simulator

Use an Apple Silicon Mac with Xcode, an iOS simulator runtime, CocoaPods
and Node 22. Run from the repository root in a clean checkout of the
release you want to qualify. The first Phonon load downloads its weights.

```sh
export XYBRID_CI=1
./integration-tests/download.sh functiongemma-270m-it
sim="$(bindings/apple/scripts/boot-ci-simulator.sh 'Xybrid consumer')"
bindings/react-native/scripts/test-candidate-ios.sh "$sim" "$PWD/.context/tmp/tested-npm"
```

The script runs `npm pack`, installs the result and lets CocoaPods resolve
the pinned public zip. For a candidate, set `XYBRID_XCFRAMEWORK_PATH` to
the absolute path of a zip matching the release pins. Set
`XYBRID_RN_ARCHIVE_DIR` to a directory holding the release tarball and
its matching `.sha256` to test those bytes instead of packing sources.
The check compares the installed notice tree to the one in the framework.

## Physical iPhone

Use a paired, unlocked iPhone in Developer Mode, an Xcode signing team,
and an npm package with iOS speech (0.24.0 or later). The app uses Expo's
deployment minimum. The test installs and launches a signed Release build
of this app and copies fixtures into its Documents directory.

1. From the repository root, prepare the model and install the SDK. Set
   `SDK` to the npm package spec or the absolute path of the tested
   `.tgz`. For a draft zip, keep `XYBRID_XCFRAMEWORK_PATH` set through
   `pod install`.

   ```sh
   export XYBRID_CI=1
   ./integration-tests/download.sh functiongemma-270m-it
   (
     cd bindings/react-native/consumer-smoke
     npm ci
     npm install --no-save "$SDK"
     CI=1 npx expo prebuild --platform ios --no-install
     cd ios && pod install
     open consumersmoke.xcworkspace
   )
   ```

2. In Xcode, choose the iPhone and your signing team. Set the scheme to
   **Release** and build. Locate the signed `consumersmoke.app` in the
   `Release-iphoneos` products directory. Use `xcrun devicectl list devices`
   to identify the phone. If you changed the bundle ID for signing, pass
   it as `--bundle-id`.

3. To require Kitten TTS 2, set `XYBRID_KITTEN_DIR` to an absolute path
   containing the [converted bundle](../../unity/Samples~/KittenTts/README.md#assets-and-metadata)
   with `accelerate` set to `false`. Allow space for both models on the
   phone. With the variable unset the runner exercises Phonon only.

   ```sh
   python3 tools/scripts/rn_consumer_smoke/run_ios.py \
     --device "$DEVICE" --app "$APP" \
     --model-dir integration-tests/fixtures/models/functiongemma-270m-it \
     --out-dir .context/tmp/iphone-speech --timeout 1200
   ```

The command requires a new run ID from this install. Keep
`xybrid-consumer-smoke-report.json` with the device model and OS version
as test evidence. A Kitten run must have a successful `kitten` entry in
addition to `phonon`. Remove the test app when finished to clear its local
fixtures. Keep model files out of commits and CI uploads.
