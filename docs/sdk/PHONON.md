# Phonon speech

Phonon and Kitten TTS 2 run locally on the CPU. **The engine and model
weights ship separately.** Load `phonon-31m-en` from the registry, or load
a converted bundle from a local directory. Kitten TTS 2 requires the
[converted model, decoder and two voice files](../../bindings/unity/Samples~/KittenTts/README.md#assets-and-metadata)
beside a [ZzzEmbed manifest](../../bindings/unity/Samples~/KittenTts/model_metadata.json).
KittenTTS 0.8 uses a different backend.

## Prebuilt packages

Through v0.25.1, only the Android AAR and iOS XCFramework contain ZZZ.
For Flutter, Unity, Python wheels and the CLI, check that the
[release notes](https://github.com/xybrid-ai/xybrid/releases) list Phonon
for your package. On npm, approval can lag the GitHub release.

| Package | Speech targets | Where the engine notices go |
|---|---|---|
| [Kotlin](../../bindings/kotlin/README.md#speech-phonon--kitten-tts-2) | Android 10+ arm64-v8a | The AAR merges `assets/xybrid/zzz/` into the APK |
| [Swift](../../bindings/apple/README.md#speech-phonon--kitten-tts-2) | iOS 16+ arm64 device and simulator since 0.24.0 | Add the [SwiftPM copy phase](../../bindings/apple/README.md#third-party-notices) |
| [React Native](../../bindings/react-native/README.md#phonon-and-kitten-tts-2) | Same Android AAR and iOS XCFramework. iOS requires npm package 0.24.0+ | The pod copies `XybridNotices.bundle/Notices/` on iOS |
| [Flutter](../../bindings/flutter/README.md) | Android 10+ arm64, iOS 16+ arm64 device and simulator, macOS 14+ arm64, Linux x86-64-v3 | The pub.dev package's `NOTICES` enters Flutter's app license registry |
| [Unity](../../bindings/unity/README.md) | Android 10+ arm64, iOS 16+ arm64 device, macOS 14+ arm64, Linux x86-64-v3 and Windows 10+ x86-64-v3 | The player build adds `StreamingAssets/Xybrid/Notices/zzz/` |
| [Python wheels](../../bindings/python/README.md) | CPython 3.10–3.14 on macOS 14+ arm64 and Linux x86-64-v3 with glibc 2.28+ | Preserve `xybrid/notices/`, including the ONNX Runtime terms on both macOS and Linux |
| [CLI](../../crates/xybrid-cli/README.md) | macOS arm64 and Linux x86-64-v3 | Keep the release's matching `.NOTICE` sidecar |

The fourteen notices include the runtime terms. Preserve them in distributed
applications, including statically linked apps. The model and voice licences
apply separately. Speech uses neither Metal nor a cloud service.

Android packages include speech only for arm64-v8a. The Linux x86_64 engine
requires glibc 2.28 or newer. A linked SDK can require a newer OS.

## Custom builds

Default source builds leave `tts-zzz` off. The pinned rc.12 engine also
supports Linux ARM64 (glibc 2.28+) and Windows x86_64 (Windows 10+, MSVC)
for custom builds. On Windows only Unity ships the engine. Follow the
[Windows build and offline test](../../crates/zzz-sys/README.md#windows-x86_64)
and load a converted local bundle with `ModelLoader::from_directory`.
Both Linux and Windows x86_64 require an x86-64-v3 CPU. On older CPUs the
SDK omits the ZZZ capabilities. See [zzz-sys](../../crates/zzz-sys/README.md)
for the full list of engine targets and minimums.

## Check an installed package

Use a clean consumer project with the matching release package. For manual
qualification, set `XYBRID_CI=1`. To exercise Kitten too, set
`XYBRID_KITTEN_DIR` to the absolute path of the converted directory. Leave
it unset for a Phonon-only run. A successful Phonon run gives no evidence
of Kitten execution.

```bash
# Run at the repository root with the wheel installed in the active environment.
export XYBRID_CI=1
python -I tools/scripts/check_speech.py
python -I tools/scripts/check_speech.py --cli "$(command -v xybrid)"

# On an Apple Silicon Mac with Xcode and an iOS simulator runtime.
bindings/apple/scripts/test-speech.sh
```

The Swift check resolves the package's pinned release by default. Pass a
candidate XCFramework zip as its first argument to test before publication.
Set `XYBRID_SPEECH_RESULTS` to an existing directory to retain the WAVs and
counters. The simulator check requires fresh Phonon batch, streaming and
cancellation results, plus Kitten batch when requested. The [Expo consumer
instructions](../../bindings/react-native/consumer-smoke/README.md) cover a
signed iPhone build and the installed npm tarball.

Before creating a draft, release preparation also checks audible PCM and
stream completion in an installed Flutter Linux app, the extracted Unity
Linux and Windows x64 bundles through C#, and each desktop wheel. It verifies
the WAV from each stripped desktop CLI. The Windows job uses the pinned
public Phonon GGUF and the DLLs from the release ZIP. It runs under .NET
on Windows Server 2025, outside the Unity Editor.

### Verified Phonon installs

The iOS checks used the [v0.25.0 XCFramework](https://github.com/xybrid-ai/xybrid/releases/tag/v0.25.0)
on an arm64 iOS 27.3 simulator. They checked mono PCM16 at 24 kHz and
confirmed that the model could speak again after cancelling a stream.

| Date | Installation | Result |
|---|---|---|
| 2026-12-27 | SwiftPM, remote binary target | 101,760 samples in batch and 101,760 across 53 streamed packets. Cancellation stopped the stream after one packet. |
| 2026-12-28 | Expo 58.0.25, React Native 0.88.1, the packed SDK and CocoaPods | 65,280 streamed samples and 65,280 in the batch after cancellation. The installed notice tree matched the framework, including all 14 ZZZ files. |

The Expo app installed a tarball built from the v0.25.0 tag (SHA-256
`82648cca13df5981f04198d0eca76fb36906de70d63e811330aba19fb208105f`).
The [published-package check](../../bindings/react-native/consumer-smoke/README.md)
runs separately after npm approval. The matching Android arm64 Expo APK
resolved the signed Kotlin 0.25.0 AAR from Maven Central. The APK check
verified API 29, the ten native libraries, all fourteen ZZZ notices and
all 200 names used by JNI after minification.

On 2026-12-31, the Expo consumer installed a tarball built from
[v0.25.1](https://github.com/xybrid-ai/xybrid/releases/tag/v0.25.1) (SHA-256
`4866b1985f81699c8d447927e7d0f8a3ea0ea2a98b541a7b31f0a47e08932cf8`).
Both the arm64-only and the arm64 + x86_64 minified APKs passed the same
packaging checks against Kotlin 0.25.1 from Maven Central. Only arm64
contained the engine.

A native probe loaded the arm64 libraries from the AAR and then from the
minified APK under QEMU with Android 10's bionic runtime. For
`phonon-31m-en`, batch and streaming produced byte-identical mono PCM16
across both runs (65,280 samples at 24 kHz, 34 packets, peak 13,214).
The APK probe cancelled a second stream after 1,920 samples, received
`tts_status=cancelled` and completed the next batch on the same model.
This exercised the Bolt API directly. Android JavaScript execution and
physical-device synthesis remain unverified by this probe.

On 2026-12-28, local Apple Silicon builds with the then-current rc.11 engine
passed these desktop checks with `phonon-31m-en`. These were candidate
builds. The public desktop packages through v0.25.1 lack this engine.

| Candidate | Phonon result |
|---|---|
| Stripped macOS CLI | The WAV contained 65,280 mono PCM16 samples at 24 kHz, with a peak magnitude of 13,214. |
| Unity C# API with the macOS Bolt library | Batch and streaming returned matching sample counts. The check ran under .NET outside the Unity Editor. |
| Installed macOS arm64 Python wheels | Batch and streaming passed separately on CPython 3.10, 3.11, 3.12, 3.13 and 3.14. |

### Still unverified as of 2026-12-31

- A full release build with the pinned ZZZ `v0.1.0-rc.12` engine.
- Phonon synthesis on Linux x86_64 with the private ZZZ engine.
- Phonon synthesis on a [physical iPhone](../../bindings/react-native/consumer-smoke/README.md#physical-iphone).
- Kitten TTS 2 synthesis with a converted bundle supplied through `XYBRID_KITTEN_DIR`.

## Checkpoints

Use **`phonon-31m-en`**, Gradium's public English checkpoint
([`gradium/phonon-31m-en`](https://huggingface.co/gradium/phonon-31m-en),
Apache-2.0). The two older bundles were earlier private previews; they still
load.

Gradium's three smaller English checkpoints, `phonon-13.3m-en`,
`phonon-6.8m-en` and `phonon-4.5m-en-9voices`, are licensed CC BY-NC 4.0:
**non-commercial use only**. They need zzz engine `v0.1.0-rc.11` or later; see
[the non-commercial checkpoints](#the-non-commercial-checkpoints).

| Bundle | Status | Licence | Default voice | Default temperature |
|---|---|---|---|---|
| `phonon-31m-en` | Recommended; public | Apache-2.0 | `default` | 0.3 |
| `phonon-13.3m-en` | Public GGUF on Hugging Face | CC BY-NC 4.0, non-commercial use only | `default` | 0.3 |
| `phonon-6.8m-en` | Public GGUF on Hugging Face | CC BY-NC 4.0, non-commercial use only | `default` | 0.3 |
| `phonon-4.5m-en-9voices` | Public GGUF on Hugging Face | CC BY-NC 4.0, non-commercial use only | `tilly` | 0.3 |
| Gradium `7e71a02d@200` | Earlier private preview | Not public | `freya` | 0.3 |
| 202605 beta | Earlier private preview | Not public | `marlowe` | 0.4 |

`phonon-31m-en` needs the zzz engine pinned by this SDK version,
`v0.1.0-rc.12` ([natives-manifest.json](../../crates/zzz-sys/natives-manifest.json)).
The SDK stages the `phonon-kitten-tts2` profile, which contains only Phonon
and Kitten TTS 2, exposes the unchanged `zzz_embed` ABI, and carries the
engine's runtime terms and fourteen third-party notices. The
`v0.1.0-rc.6` engine pinned by xybrid 0.12.0 rejects the public checkpoint.
`tts-zzz` builds of this SDK version advertise the `zzz-phonon-31m` registry backend, which is
how the registry tells them apart from 0.12.0 builds (see
[registry telemetry](../telemetry/registry.md#backends-values)).

Every bundle produces 24 kHz mono audio. Gradium's own files
(`model.q8.gguf`, the tokenizer and the voice safetensors) do not load
directly: the engine reads one self-contained GGUF that holds the weights,
tokenizer and voices.

### Getting phonon-31m-en

- **From the xybrid registry**, as model id `phonon-31m-en`. The registry
  serves the same existing GGUF for `android-arm64`, `macos-arm64`,
  `linux-x86_64` and, following the deployed
  [registry compatibility update](https://github.com/xybrid-ai/xybrid-platform/pull/308),
  `ios-arm64`. Every entry requires `zzz-phonon-31m`; clients missing that
  backend receive a structured HTTP 404. The Android SDK advertises it from
  its arm64-v8a library only, and from 0.24.0 the iOS XCFramework (Swift and
  React Native) from both slices. The new Flutter, Unity, Python and CLI
  release binaries advertise it on the supported platforms above.
  Windows Unity uses `windows-x86_64`. Until the registry serves that key,
  use the local bundle below with `Xybrid.ModelLoader.FromDirectory`.

  ```rust,ignore
  let model = ModelLoader::from_registry("phonon-31m-en").load()?;
  ```

- **Load a local bundle.** Download the converted
  [`Phonon-31m-en.gguf`](https://huggingface.co/xybrid-ai/Phonon-31M-EN/resolve/6cee2abde9d77efa2453e053b3e212c8e1b7fd56/Phonon-31m-en.gguf)
  and save the JSON below as `model_metadata.json` in the same directory.
  Pass that directory to `Xybrid.ModelLoader.FromDirectory` in Unity or
  `ModelLoader::from_directory` in Rust.

  The file is 74,446,144 bytes with SHA-256
  `749244c33060d81af3ea5b66bef627bf9fdd05d6f2a2c86dfcb943dc4b63e2e6`.
  It was built from `gradium/phonon-31m-en` at revision
  `52433c46975bfa13144c56204c9f4ee1c5b148aa` and `gradium/phonon-voices` at
  revision `da6c9ec0d47be8df5c87c730a3aa97187f3229c3`.

Local and cached Phonon or Kitten bundles are also checked during loading.
If the runtime lacks a usable zzz backend, `load()` returns
`UnsupportedBackendCapability` with a hint to use a `tts-zzz` build and its
pinned engine slice. Flutter reports the diagnostic through `XybridException`.

```json
{
  "model_id": "phonon-31m-en",
  "version": "1.0",
  "execution_template": {
    "type": "ZzzPhonon",
    "model_file": "Phonon-31m-en.gguf"
  },
  "files": ["Phonon-31m-en.gguf"],
  "metadata": { "task": "text-to-speech" }
}
```

### The non-commercial checkpoints

Gradium published three smaller English checkpoints on 2026-12-14. The
weights, tokenizer and voices in their repositories are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which **does
not allow commercial use**, and a converted bundle carries the same licence.
Gradium's original checkpoints on Hugging Face require accepting the terms
on each model page. Approval is automatic. Xybrid's converted GGUFs below
are available without signing in. Each name counts the parameters without
the Mimi decoder, which adds 2.7M.

| Model id | Hugging Face repository and revision | Voices | zzz bundle profile |
|---|---|---|---|
| `phonon-13.3m-en` | [`gradium/phonon-13.3m-en`](https://huggingface.co/gradium/phonon-13.3m-en) at `69ad221909af44d07c33103d381fa853b632d3d7` | 38: `default` and the 37 English catalog voices | `phonon_13_3m_en_v1` |
| `phonon-6.8m-en` | [`gradium/phonon-6.8m-en`](https://huggingface.co/gradium/phonon-6.8m-en) at `eaeeb489e98d5e6f22cff7cfd5c6d47ca3589b7f` | 38: `default` and the 37 English catalog voices | `phonon_6_8m_en_v1` |
| `phonon-4.5m-en-9voices` | [`gradium/phonon-4.5m-en-9voices`](https://huggingface.co/gradium/phonon-4.5m-en-9voices) at `36894c6cb669fb9ee6cd6c733a019f0263dd7962` | 9 built-in voices, default `tilly` | `phonon_4_5m_en_9voices_v1` |

On the 6.8M and 13.3M, `default` is the checkpoint's own voice
(`default-voice.safetensors`), used when no voice is set. At the pinned
revisions each is one of the catalog voices, byte for byte: Zoey on the 6.8M
and Harper on the 13.3M. So `default` and `zoey` sound the same on the 6.8M,
and `default` and `harper` sound the same on the 13.3M.

They need zzz engine `v0.1.0-rc.11` or later. The `v0.1.0-rc.10` engine
pinned by xybrid 0.23.0 rejects all three, although 0.23.0 already
advertises `zzz-phonon-31m`. From the SDK release that pins rc.11, `tts-zzz`
builds therefore also advertise a second registry backend, `zzz-phonon-small`
(see [registry telemetry](../telemetry/registry.md#backends-values)). The engine
was checked against Gradium's reference runtime, xn-ptts `v0.9.0`, on a Mac,
and ran all three bundles on a Pixel 8; no speed figures are published for
them.

- **From the xybrid registry**, once they are registered there, as the model
  ids above. Every entry will require `zzz-phonon-small`; any other build,
  0.23.0 included, receives a structured HTTP 404 (`BACKEND_REQUIRED`). Until
  the entries exist, these ids do not resolve.

  ```rust,ignore
  let model = ModelLoader::from_registry("phonon-6.8m-en").load()?;
  ```

- **Bring your own converted bundle.** Download the GGUF from Xybrid on
  Hugging Face ([13.3M](https://huggingface.co/xybrid-ai/Phonon-13.3M-EN),
  [6.8M](https://huggingface.co/xybrid-ai/Phonon-6.8M-EN) or
  [4.5M](https://huggingface.co/xybrid-ai/Phonon-4.5M-EN-9Voices)).
  The Phonon converter is not public. The repositories do not include
  `model_metadata.json`. Create it beside the GGUF using the example above.
  Set `model_id` to the ID in the first table and use the downloaded filename
  for `execution_template.model_file` and the entry in `files`. Load the
  directory with `ModelLoader::from_directory`.

  | File | Bytes | SHA-256 |
  |---|---:|---|
  | `Phonon-13.3m-en.gguf` | 32,045,312 | `d3cb2ee74e1da6c3332b287ac420858647265d63202901b89d916d379993e87f` |
  | `Phonon-6.8m-en.gguf` | 24,514,560 | `730b12976bf86efd433103c8977f9269e8e6d88396cc8ddc9ec4ac19a2a9e0b2` |
  | `Phonon-4.5m-en-9voices.gguf` | 11,643,136 | `9967db72588c7dca7dd6b15791d44b38fe48653343daa823235f2a081d26a429` |

  Each is converted from the revision above and carries the bundle profile
  in the first table. The 6.8M and 13.3M bundles are built from
  `config.json`, `model.q8.gguf`, `tokenizer.json` and
  `default-voice.safetensors`, plus the 37 English voices of
  `gradium/phonon-voices` at revision
  `da6c9ec0d47be8df5c87c730a3aa97187f3229c3`, as for `phonon-31m-en`. The
  4.5M bundle is built from `config.json`, `model.q8.gguf` and
  `tokenizer.json` and always holds its nine voices.

### Registry compatibility

Each registry variant declares an OS floor in its optional `min_os` array:

| Registry platform | `min_os` |
|---|---|
| `android-arm64` | `["android-api-29"]` |
| `ios-arm64` | `["ios-16.0"]` |
| `macos-arm64` | `["macos-13.0"]` |
| `linux-x86_64` | `["glibc-2.28"]` |

The SDK sends the detected runtime version as an optional `os` resolve query
parameter: `android-api-N`, `ios-X.Y`, `macos-X.Y` or `glibc-X.Y`. Linux uses
the GNU libc version, not the kernel version. The parameter is omitted when
the runtime version is unknown or the request explicitly targets a different
platform. It controls compatibility even when registry telemetry is opted
out. Missing or malformed tokens preserve the registry's legacy behavior and
do not enforce an OS floor; a successful resolve alone does not qualify the
native SDK.

When no compatible fallback exists, the registry returns HTTP 404 with
`BACKEND_REQUIRED` for missing backend capabilities, or
`OS_VERSION_UNSUPPORTED` for a runtime below the variant's floor. The SDK
reports backend refusals as `UnsupportedBackendCapability`, retaining the
registry code and message in its hint. Rust reports OS refusals as
`SdkError::OsVersionUnsupported`; foreign bindings use their existing
`ConfigError` with the full `OS_VERSION_UNSUPPORTED` diagnostic. Both refusals
are permanent and nonretryable. OS floors also appear in model-detail and
resolve responses; the Linux x86-64-v3 CPU requirement remains a separate SDK
check. See [registry compatibility](../telemetry/registry.md#resolve-compatibility) for
the request and response contract.

### Voices

`phonon-31m-en` carries 38 voices. `default` is the checkpoint's own default
voice, used when you omit `voice`. The other 37 are the English voices of
Gradium's [`gradium/phonon-voices`](https://huggingface.co/gradium/phonon-voices)
catalog (Apache-2.0). Their names are the catalog's display names folded to
ASCII and lowercased, with each run of other characters replaced by `_`:
"Captain Silas Blackwater" is `captain_silas_blackwater` and "Elodie-Rose" is
`elodie_rose`. Gradium's own runtime names voices differently: the
`en_us_Easton` of its quickstart is `easton` here.

| Catalog group | Voices |
|---|---|
| US English (`en-us`) | female: `delia`, `everly`, `hadley`, `harper`, `juniper`, `zoey`; male: `easton`, `micah`, `miles`, `preston`, `russell`, `trevor` |
| British English (`en-gb`) | female: `bryony`, `elodie_rose`, `freya`, `imogen`, `lottie`, `maeve`, `pippa`; male: `alfie`, `edwin`, `hugh`, `spencer`, `teddy`, `toby` |
| Characters | `azgorath`, `captain_silas_blackwater`, `fairy_godmother`, `fennick_the_young_elf`, `grub_the_ogre`, `master_aldric`, `morwenna_of_the_deep`, `old_mortlake`, `sir_bramwell`, `the_snow_queen`, `the_thing_under_the_stairs`, `vyrmathrax_the_ancient` |

`phonon-13.3m-en` and `phonon-6.8m-en` carry the same 38 voice names. Their
`default` is a catalog voice, byte for byte: Harper on `phonon-13.3m-en` and
Zoey on `phonon-6.8m-en`, so there `default` sounds the same as `harper` or
`zoey`.

`phonon-4.5m-en-9voices` has no voice files: its nine voices are built into
the checkpoint, and omitting `voice` selects `tilly`. It has no `default`
voice and no catalog voices.

| Gender (Gradium's model card) | Voices |
|---|---|
| female | `brooklyn`, `freya`, `harper`, `marlowe`, `tilly` (default) |
| male | `reuben`, `russell`, `sterling`, `toby` |

Names are lowercase: Gradium's runtime takes `--voice Harper`, which is
`harper` here. `freya`, `harper`, `russell` and `toby` share their names with
catalog voices, but on this checkpoint they are its own built-in voices.

For the previews, omitting `voice` selects `marlowe` (beta) or `freya`
(`7e71a02d@200`), with a bundled-voice fallback when a conversion omits that
speaker. Voice names must exist in the GGUF; the SDK cannot list them.
External voice files and voice cloning are outside this API.

## Options

Optional template fields are `voice`, `language`, `temperature`, `seed`,
`max_frames_per_chunk` and `max_chunk_tokens`. Omitted fields use native
defaults. Temperature `0` selects the bundle default (see the table above); it
does not request greedy sampling for this TTS backend. Positive finite
temperatures override it. Seed `0` is valid. Frame/token capacities must be
positive.

Language defaults to English; the engine also accepts `fr`, `de`, `es` and
`pt`. The language selects how text is normalized (numbers, symbols, dates),
not the pronunciation. Every checkpoint in the tables under
[Checkpoints](#checkpoints) speaks English only, so keep `en`: text in other
languages is read with English pronunciation.

The checkpoint's speaking-rate condition (xn-ptts' `duration_delta`) is not
exposed through the SDK; synthesis uses the bundle's value.

```rust,ignore
use xybrid_sdk::{ModelLoader, RunOptions};
use xybrid_sdk::ir::{Envelope, EnvelopeKind};

let model = ModelLoader::from_directory("models/phonon-31m-en")?.load()?;
let input = Envelope::new(EnvelopeKind::Text("Hello there.".into()));
let result = model.run(&input, None)?;
let pcm16_le = result.audio_bytes().expect("audio output");

let summary = model.run_tts_streaming(&input, &RunOptions::default(), |packet| {
    // Enqueue owned PCM16 LE audio for playback. first_sample is per channel.
    playback.enqueue(packet.pcm, packet.sample_rate, packet.channels);
    true
})?;
```

Request envelope metadata can override `voice_id`, `language`, `seed` and
`temperature`. An explicit `GenerationConfig.temperature` takes precedence
over temperature metadata, then the template, then native defaults. The same
rules apply to batch, `run_with_options`, `run_tts_streaming` and their async
forms. `GenerationConfig.max_tokens` is an LLM option, not a Phonon frame or
text-chunk capacity. These settings do not change Kitten's existing metadata.

## Streaming and sessions

Streaming delivers owned 24 kHz mono PCM16 packets during synthesis, without
packet normalization or fades. Returning `false` or cancelling the request's
`CancellationToken` stops delivery and inference. The summary distinguishes
`Completed`, `Cancelled` and `Limited`; limited audio is partial. Already
delivered packets cannot be retracted. Resource-abort and cloud-fallback
policies retain the existing SDK semantics.

Matching model, voice and open settings reuse one resident session. Language
is selected per utterance. A different voice or sampling configuration opens
a replacement session; later requests resolve their own settings again.
Returned errors and cancellation leave the model reusable. Keep mapped GGUF
files unchanged until the model is disposed. Bolt's existing `run_stream`
transport delivers the same packets and terminal metadata to language bindings.

## Attribution and responsible use

`phonon-31m-en` is by [Gradium](https://huggingface.co/gradium). Phonon
builds on Kyutai's [Pocket TTS](https://github.com/kyutai-labs/pocket-tts)
and the Mimi codec. Its weights, tokenizer and voices, and the
`gradium/phonon-voices` catalog, are released under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). The zzz
bundle repackages those files into one GGUF for the zzz engine. Gradium's
[model card](https://huggingface.co/gradium/phonon-31m-en) covers its
benchmarks, intended use and limitations.

`phonon-13.3m-en`, `phonon-6.8m-en` and `phonon-4.5m-en-9voices` are also
by Gradium and build on Pocket TTS and Mimi. The weights, tokenizer and voices
in their repositories are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
which requires attribution and does not allow commercial use; the zzz bundles
repackage them under the same licence. The catalog voices added to the 6.8M
and 13.3M bundles stay Apache-2.0. Gradium's model cards
([13.3M](https://huggingface.co/gradium/phonon-13.3m-en),
[6.8M](https://huggingface.co/gradium/phonon-6.8m-en),
[4.5M](https://huggingface.co/gradium/phonon-4.5m-en-9voices)) cover their
intended use and limitations.

Gradium asks that Phonon not be used to impersonate a real person, to deceive
listeners about who is speaking, or to clone a voice without the speaker's
consent. Tell listeners when speech is synthetic where that matters to them.

## Local qualification

Run local qualification against the existing model store with
`ZZZ_REQUIRE_FIXTURES=1` and the verified `XYBRID_ZZZ_PREBUILT_DIR`. The
tests read `Phonon-31m-en.gguf`, `Phonon-7e71a02d-200.gguf`,
`Phonon-202605-beta1.gguf`, `Phonon-13.3m-en.gguf`, `Phonon-6.8m-en.gguf` and
`Phonon-4.5m-en-9voices.gguf` from `~/.zzz/models`; the last three need a
`v0.1.0-rc.11` or later engine:

```sh
cargo test -p xybrid-zzz-sys --features bindings --test phonon -- --test-threads=1
cargo test -p xybrid-sdk --features tts-zzz --test zzz_phonon -- --test-threads=1
cargo test -p xybrid-ffi-facade --features xybrid-sdk/tts-zzz --test zzz_phonon -- --test-threads=1
```

Use `CARGO_INCREMENTAL=0`, `CARGO_PROFILE_DEV_DEBUG=0`,
`CARGO_PROFILE_TEST_DEBUG=0` and `CARGO_BUILD_JOBS=2` for bounded local builds.
Without local fixtures, these model tests print a skip reason; the required
fixture flag makes missing models fail qualification.
