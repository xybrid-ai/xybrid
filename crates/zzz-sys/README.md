# zzz-sys

[natives-manifest.json](natives-manifest.json) pins the zzz CPU binaries for
Phonon and Kitten TTS 2, including release versions, archive checksums, ABI requirements,
and linker metadata.

| Pinned binary target | Compiled baseline |
| --- | --- |
| macOS ARM64 | macOS 13+ |
| Android ARM64 | Android API 29+ |
| Linux x86_64 | x86-64-v3 CPU, glibc 2.28+ |
| iOS ARM64 device / simulator | iOS 16+ |
| Linux ARM64 | baseline ARM64 CPU, glibc 2.28+ |
| Windows x86_64 (MSVC) | x86-64-v3 CPU, Windows 10+ |

On Linux and Windows x86_64, Rust checks the complete x86-64-v3 CPU feature set and
OS-enabled AVX state before every engine FFI call, including capability
probes and native defaults. Unsupported CPUs return ABI version `0`, report
no supported models, and reject session work with a `LoadFailed` error naming
the required CPU floor. `availability()` reports the same condition as
`UnavailableReason::UnsupportedCpu` without opening model files. ABI `0`
means the runtime is unavailable; it does not mean the pinned artifact failed
ABI verification. Native defaults return zeroed settings with `struct_size`
set in this case; opening a session checks availability before validating
settings. Other target slices retain their existing behavior. The Rust host
must itself be built for its intended CPU baseline; this check cannot make a
host binary compiled for v3 run on v2.

Privately stage a pinned slice before native builds with
`python3 tools/scripts/zzz_pull.py --target <target>` from the repository root;
see `--help` for authentication, offline archives and staged verification.
The tool prints the verified slice path for `XYBRID_ZZZ_PREBUILT_DIR`. Keep its
archives, receipts and staging directories private. Model weights are supplied
separately. The same verifier is included in the published crate as
`zzz_pull.py`, beside `natives-manifest.json`; run it with
`python3 <crate-directory>/zzz_pull.py --target <target>`. It works without this
workspace and does not include the engine binary or private credentials.

### Windows x86_64

Use `x86_64-pc-windows-msvc` with the dynamic Microsoft C runtime. The archive
includes `lib/zzz_embed.lib`. Cargo reads the verified system libraries
(`ntdll`, `kernel32`, `msvcrt`) from its receipt. Give the thread opening the
model at least 1 MiB of free stack. Keep the executable at its normal CPU
baseline so the runtime can reject older processors safely.

For a native test, use Python 3.13 or newer and Windows PowerShell. The
verifier checks Windows access controls on the staging directories and files.
Only the current user, SYSTEM and local Administrators may have access. Use
a local NTFS directory with no junctions. With an authorized local archive
and `Phonon-31m-en.gguf` in your profile's `.zzz/models` directory, run the
following in PowerShell from the repository root.

```powershell
$env:XYBRID_ZZZ_PYTHON = (Get-Command python.exe).Source
$env:XYBRID_ZZZ_PREBUILT_DIR = python -I tools/scripts/zzz_pull.py --target x86_64-pc-windows-msvc --archive $archive
if ($LASTEXITCODE) { throw "Engine staging failed" }
$env:ZZZ_REQUIRE_FIXTURES = "1"
cargo test -p xybrid-sdk --features tts-zzz --test zzz_phonon zzz_phonon_31m_offline_dialogue -- --exact
```

For a private cross-build, stage the same archive on macOS or Linux and pass
the resulting directory to Bazel. Use local execution with shared caches
disabled. Keep the engine's fourteen notices with the application.

```sh
bazel build --config=windows-msvc -c opt --//:tts_zzz=true \
  --repo_env=XYBRID_ZZZ_PREBUILT_DIR="$XYBRID_ZZZ_PREBUILT_DIR" \
  --remote_executor= --remote_cache= --disk_cache= //crates/xybrid-bolt:xybrid_bolt_cdylib
```

Unity releases listing Windows speech include the MSVC engine. Windows
CLI, Flutter and default source builds leave speech disabled.
The GNU Windows target has no engine archive.

### Python and prebuilt directory selection

The verifier requires **Python 3.11+**, including for offline verification. It
checks the interpreter version before reading inputs or downloading anything.
Cargo uses `python3` by default; set `XYBRID_ZZZ_PYTHON=python3.11` (or an
absolute executable path) to select another interpreter. This variable names
one executable, with no shell arguments; paths containing spaces work. Invoke
manual staging commands with that same Python executable. Bazel's repository
helper also accepts `--repo_env=XYBRID_ZZZ_PYTHON=<executable>`.

`XYBRID_ZZZ_PREBUILT_DIR` accepts either of these private layouts:

- **One slice:** the exact directory printed by `zzz_pull.py`, containing
  `RECEIPT.json`, `.pinned-archive.tar.gz`, `lib/`, `include/`, and the other
  verified payload files. Existing single-slice overrides keep working.
- **Multiple targets:** a private root containing complete verified slices
  directly under their Rust target triples, such as
  `<root>/aarch64-apple-darwin/` and `<root>/aarch64-linux-android/`. Move or copy
  each entire staged directory into the matching child, preserving private
  permissions (directories `0700`, files `0600`); symlinked slices are rejected.
  The `--dest` option still stages using release/target/profile/checksum keys;
  it does not create this flat layout automatically.

Cargo and the verifier select `<root>/<requested Rust target>` when that child
exists; otherwise they treat the override as one slice. A present but invalid
child fails verification and never falls back. The root must also have private
permissions when selecting a child. Every selected slice is fully reverified
against the committed pin, including its retained archive. A missing, wrong,
or tampered override fails without downloading a replacement. For example:

```bash
XYBRID_ZZZ_PREBUILT_DIR=/private/engine-slices \
  python3.11 crates/zzz-sys/zzz_pull.py --target aarch64-linux-android --verify-only
```

The command prints the selected slice directory only on success. A wrong-target
receipt reports the requested and provided Rust targets when both are recognized;
unrecognized receipt values and private paths are never echoed in that diagnostic.
An enabled unsupported target still fails the build, even when an override is set.

## Rust bindings

`xybrid-zzz-sys` carries the ABI-1 FFI for `libzzz_embed.a` or `zzz_embed.lib` plus a thin safe
surface (`PhononSession`, `KittenSession`, typed `ZzzError`s). Both share the
same streaming, cancellation and ownership machinery. Default builds are a no-op shell;
enabling `bindings` links the pinned slice for the build target through the
same `zzz_pull.py` verification (cache hits are reverified; `XYBRID_ZZZ_USE_GH_AUTH`
opts local builds into stored gh credentials for activation) and fails the
build when the target is unsupported or the pinned slice is missing or fails
verification.

The `phonon-kitten-tts2` profile supplies exactly those two models in one
archive and exposes only the `zzz_embed` API. Single-model archives export
overlapping symbols and cannot be linked together. Staging verifies all 18
payload files, the exact model/API declarations and the archive's SHA-256
before either Cargo or Bazel links it. This SDK pins engine `v0.1.0-rc.12`
with receipt schema 5. The full `combined` engine is not accepted.

Receipt schema 4 remains accepted only for the frozen `rc.8` release. The
current schema-5 pins require the immutable 14-file notice
inventory, including runtime terms and upstream license texts. Each archive's
manifest entry must pin the exact schema-5 `notice_files` map; the receipt map
and every notice's bytes must match it before staging. Changing notice bytes
requires a new receipt schema. All seven current archives were independently
compared with their published counterparts and inspected, staged and reverified
through the packaged helper. Speech in a release requires an explicit Bazel flag and verification of
the linked artifact. For the release matrix and consumer checks, see
[SDK releases](#sdk-releases), [Android SDK](#android-sdk) and
[iOS XCFramework](#ios-xcframework).

### Additional static platforms

Cargo and Bazel recognize the following pinned schema-5 targets. All use
the baseline ARM64 CPU. Enabling static `bindings` requires the exact verified
staged slice. Schema 4 and frozen release tags cannot supply these new slices. No x86 iOS simulator
or Mac Catalyst support is added.

| Rust target | Receipt Zig target | Slice | Minimum | System libraries |
| --- | --- | --- | --- | --- |
| `aarch64-apple-ios` | `aarch64-ios-none` | `ios-arm64` | iOS 16.0 | `System` |
| `aarch64-apple-ios-sim` | `aarch64-ios-simulator` | `ios-arm64-simulator` | iOS 16.0 | `System` |
| `aarch64-unknown-linux-gnu` | `aarch64-linux-gnu` | `linux-arm64` | glibc 2.28 | `c`, `m`, `pthread`, `dl` |

These requirements follow the engine's release slice contract. Pins and
receipts must preserve that CPU, minimum, system-library list and device or
simulator ABI. Bazel uses the existing iOS 16 configurations and pinned Apple
toolchains: its two ARM64 selects distinguish apple_support's
[`device` and `simulator` constraints](https://github.com/bazelbuild/apple_support/blob/2.2.0/constraints/BUILD),
as emitted by [rules_rs 0.2.0's pinned rules_rust mapping](https://github.com/hermeticbuild/rules_rust/blob/2ab43f0bbaa406ffb1a0dd64ae2ecb8f7734f733/rust/platform/triple_mappings.bzl).
Linux ARM64 additionally requires the GNU libc constraint.

Bazel loads packages from unselected `select` arms. For only these three new
targets, a genuinely absent target row produces an inert repository whose
`zzz` rule fails when selected for analysis. Resolving that unused repository
does not require a staged slice. Existing targets always retain strict
verification, and any attempted new target row (including a malformed or
duplicate pin) takes the verifier path. A selected target cannot silently omit
the engine.

`PhononSettings::default()` reads the linked engine's defaults. Temperature `0`
selects the GGUF's default; a positive finite value overrides it. Seed `0` is
valid. Omitting the voice lets the engine select a bundled voice; this surface
does not load external voice files or clone voices. Keep mapped model files
unchanged until all session/cancellation handles are gone.

## SDK releases

Through 0.25.1, the Android AAR and iOS XCFramework are the only standard
packages with ZZZ. Release preparation now also builds speech into Flutter,
Unity, Python wheels and the CLI. See the [platform matrix and installed-package
tests](../../docs/sdk/PHONON.md). The default Cargo and Bazel builds still
work without the private engine. On [Windows MSVC](#windows-x86_64), Unity
ships speech. Linux arm64 supports custom speech builds only.

`tools/scripts/zzz_release.py` builds the additional libraries and executables
in the same two trusted jobs, after the AAR or XCFramework. The jobs delete
staged inputs and verify the exact set of linked binaries before upload.
The Python wheels and Unity bundles share a stripped desktop Bolt library.
The separate packaging jobs verify all fourteen notices against the pins
using the release Android zip. It holds the same notice set as every slice.
They preserve those bytes in Flutter's `NOTICES`, Unity's
`<platform>/Notices/zzz/`, Python's `xybrid/notices/zzz/` and the CLI's
`.NOTICE` sidecar. The Unity player hook adds them to StreamingAssets.

## Android SDK

The Android SDK (the `ai.xybrid:xybrid-kotlin` AAR, which React Native also
uses) links the engine, as does the iOS XCFramework (see
[iOS XCFramework](#ios-xcframework)). The AAR's release build
passes `--//:tts_zzz=true` and statically links the pinned
`aarch64-linux-android` slice into its arm64-v8a `libxybrid_bolt.so`.
All four Android SDKs require Android 10 (API 29) in the new release builds.

- armeabi-v7a and x86_64 have no pinned slice. Under the flag they build
  without speech through `//bazel/zzz:android_without_slice`, so one flag-on
  AAR build covers every ABI. Every crate that forwards `tts-zzz` uses the same
  select with that group first; `tools/scripts/tests/test_zzz_feature_wiring.py`
  checks this per platform. Any other target without a slice (Windows GNU, macOS
  x86_64, Linux musl, x86 Android) still fails as incompatible when the flag is
  set.
- The flag is target-scoped (`scope = "target"`), so build tools in the exec
  configuration never select the engine. A Bazel build therefore resolves only
  its target platform's slice, not the build host's.
- Flutter and Unity use `--config=android-arm64`, whose platform
  `//bazel/toolchains/android:arm64_api29` selects the same API-29 toolchain
  as the AAR and keeps llama.cpp static. Flutter uses shared libc++.
  Unity links libc++ statically. Their other Bazel ABIs stay at API 28.
- The fourteen notices travel in the AAR at `assets/xybrid/zzz/<path>`
  (`//bazel/zzz:notices.bzl`). Analysis fails unless the verified slice
  exports exactly those files. Android merges library assets into the APK, so
  every app that ships the SDK carries them.
- The engine is isolated before it is linked. The archive carries its own
  runtime (string and math routines, compiler-rt helpers) and defines
  memcpy, strlen, expf, `__stack_chk_fail` and more as global or weak
  symbols, and the AAR's alwayslink Rust staticlib pulls in the whole
  archive. Linked as is, those copies satisfied xybrid's own references in
  `libxybrid_bolt.so` instead of bionic's. The Android slice therefore reaches
  this crate only as `//bazel/zzz:android_engine` (`bazel/zzz/isolate.bzl`):
  the archive prelinked with the target toolchain's `ld -r` into one object
  whose only global definitions are the eight `zzz_embed_*` functions of
  `src/api.rs`. Every other definition is local, the undefined imports stay
  as they were, and the build action fails unless exactly that API is left
  global. `--unique` keeps every input section apart, so the final link's
  `--gc-sections` still drops dead engine code, and any `ld -r` warning fails
  the action (a relocation into a discarded COMDAT section, which a final link
  refuses, is only a warning there). A common symbol fails the action too: a
  relocatable link cannot allocate one, so the engine must be built with
  `-fno-common`. The AAR gate (`tools/scripts/verify_zzz_android.py`) then
  requires every `libxybrid_bolt.so` to import memcpy, memset, memcmp,
  strlen and `__stack_chk_fail` from bionic, and
  `bazel/zzz/selftest` proves the mechanism on a fake engine.
- The two iOS slices are isolated the same way, with Apple's tools:
  `//bazel/zzz:ios_engine` and `:ios_sim_engine` run
  `bazel/zzz/isolate_engine_macho.sh`, which prelinks the archive with
  Xcode's `ld -r -arch arm64 -platform_version ... -force_load ...
  -exported_symbols_list` (LLVM's objcopy cannot localize Mach-O symbols and
  ld64.lld has no `-r`). The platform is explicit because ld otherwise takes
  it from `IPHONEOS_DEPLOYMENT_TARGET`, which names the device, and refuses
  the simulator's objects. Every
  definition but the API becomes non-external; the output keeps
  `MH_SUBSECTIONS_VIA_SYMBOLS`, so the app's `-dead_strip` still drops dead
  engine code. The action fails unless exactly the API is left external, the
  set of defined C symbols is unchanged, no new undefined symbol appears and no
  common symbol is left. This matters more on iOS than on Android: the
  XCFramework is a static framework, so an engine copy of memcpy would serve
  the customer's whole app, not only xybrid. `tools/scripts/verify_zzz_apple.py`
  gates the XCFramework zip (the API defined once per slice, no external
  memcpy, strlen, expf, ..., the libc canary still referenced, the notices
  byte-exact), and `//bazel/zzz/selftest:apple_selftest` proves the mechanism
  on a fake engine in build-apple.yml.
- `//bazel/zzz:macos_engine` uses the same Mach-O isolation with Apple's
  tools on a Mac. `//bazel/zzz:linux_engine` and `:linux_arm64_engine` use
  the ELF rule with the hermetic LLVM executables.
- `//bazel/zzz:windows_engine` uses `llvm-objcopy` to rename every external
  COFF definition outside the eight-function API, including weak aliases.
  References between archive members follow the same rename. This keeps
  engine code that requires x86-64-v3 out of DLL startup on older CPUs.
  CI and release preparation check the final Unity DLL's Microsoft CRT
  imports, including `memcpy`, `strlen` and `exp`.

The desktop toolchains have synthetic self-tests under `//bazel/zzz/selftest`.
Cargo's `build.rs` still links `static=zzz_embed` directly, so its bundled
runtime can interpose on the host's libc.

## iOS XCFramework

From 0.24.0, releases link the engine into the XCFramework that Swift Package
Manager and React Native on iOS install (`XybridFFI-<tag>.xcframework.zip`).
release-prep's Build XCFramework job stages the pinned `aarch64-apple-ios` and
`aarch64-apple-ios-sim` slices and builds `//bindings/apple:XybridFFI_zzz` with
`--//:tts_zzz=true`, so the `ios-arm64` (device) and `ios-arm64-simulator`
(arm64 simulator) slices both link it, isolated as described above. The job
takes the engine credentials from the `zzz-release` environment, which only it
and the Build Android job bind, and fails without them. Pull requests build the
speech-free `//bindings/apple:XybridFFI`. The Swift package has iOS slices
only, so it brings no speech to macOS.

- The fourteen notices travel in the zip at
  `XybridFFI.xcframework/Notices/zzz/<path>`, beside llama.cpp's
  `Notices/llama/NOTICE` (`bindings/apple/zzz_notices.bzl`). An app that
  ships the framework must include them: the React Native pod copies the
  folder in as `XybridNotices.bundle/Notices/`, and a Swift package app copies
  its contents to `XybridNotices/` with the Run Script phase in
  `bindings/apple/README.md`.
- `tools/scripts/verify_zzz_apple.py --speech` gates the zip in release-prep.
  `test-zzz-apple.yml` builds and gates the same target on `master`, then runs
  `SpeechRuntimeTests` through the Swift package on an arm64 iOS Simulator.
