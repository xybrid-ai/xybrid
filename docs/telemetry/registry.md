# Registry Call Telemetry

The Xybrid SDK attaches a single header — `X-Xybrid-Client` — to every metadata request it makes against the model registry. The header reports the binding that originated the call, the SDK and core versions, the build platform, the active backend feature set, whether the process runs under CI, and, for Xybrid's own apps, which app made the call. It is the only telemetry surface on outside developers' registry traffic. Xybrid's own machines also send a traffic token (see [Xybrid's own traffic](#xybrids-own-traffic)). Outcome reporting (`/v1/anon` and friends) is intentionally not part of this path.

This page documents exactly what is sent, why it exists, how to opt out, and how CI runs are labelled.
Resolve requests also carry functional compatibility parameters, including
an optional runtime OS token; these are separate from the telemetry header.

## Opting out

Set the environment variable before any registry call is made:

```sh
export XYBRID_TELEMETRY_OPTOUT=1
```

When the variable is set to any of `1`, `true`, or `yes` (case-insensitive, surrounding whitespace ignored), the SDK omits `X-Xybrid-Client` (and `X-Xybrid-Traffic-Token`; see [Xybrid's own traffic](#xybrids-own-traffic)) from every registry request and omits automatically detected device attributes from observability resources. Explicit OpenTelemetry export is configured separately and is not disabled by this variable. Use `OTEL_SDK_DISABLED=true` for the CLI or environment-based OTLP configuration; applications using explicit configurations can omit initialization or call `shutdown_observability`. See the [SDK observability guide](../../crates/xybrid-sdk/README.md#observability-and-local-telemetry). The opt-out does not remove the `backends` or optional `os` query parameters from resolve requests, because they decide which file the registry serves; see [Resolve compatibility](#resolve-compatibility).

The value is read once per process and cached, so changing it after the first registry call has no effect for that run.

### Verifying opt-out

The CLI reports the resolved opt-out state:

```sh
$ xybrid telemetry status
registry telemetry: enabled
```

```sh
$ XYBRID_TELEMETRY_OPTOUT=1 xybrid telemetry status
registry telemetry: disabled (XYBRID_TELEMETRY_OPTOUT=1)
```

The command exits 0 in both cases — it is a status report, not an error.

## Labelling CI runs

Test suites and pipelines resolve models too, often fake or unpublished ones, and their requests would otherwise count as real use. When the SDK runs under continuous integration it ends the header with `; ci=1`. The registry records the label, so its analytics can leave those requests out of the fleet numbers; registries that predate the key ignore it.

Two environment variables decide, in this order (values are case-insensitive, surrounding whitespace ignored):

1. `XYBRID_CI`: `1` or `true` labels the run and `0` or `false` doesn't, whatever `CI` says. Any other value is ignored.
2. `CI`: any value but empty, `0` or `false` labels the run.

GitHub Actions, GitLab CI, CircleCI, Buildkite, Travis CI and most other CI services set `CI` on every job, so nothing needs configuring there. A build service that doesn't set `CI` (Jenkins, for example) can label its jobs with:

```sh
export XYBRID_CI=1
```

`XYBRID_CI=0` keeps a process that serves real users from being labelled: a CI job that does, or a container image that bakes in `ENV CI=true`, as many Node images do.

`ci=0` is never sent: a run outside CI sends the header without a `ci` key. The opt-out wins over the label: with `XYBRID_TELEMETRY_OPTOUT` set, no header is sent at all. Like the opt-out, both variables are read once per process, on the first registry call, and cached. They are read at run time only: nothing in the SDK reads them while it is built.

The label only removes a run from the counts. It grants nothing: responses, rate limits and caching are the same with or without it.

## What is sent

The header is a single line, semicolon-separated:

```
X-Xybrid-Client: binding=flutter; sdk_version=0.11.0; core_version=0.11.0; platform=ios-arm64; backends=asr-whispercpp,asr-whispercpp-coreml,llm-llamacpp,llm-llamacpp-vision,ort-coreml,ort-download,vision
```

Under CI, the same header ends with `ci=1`:

```
X-Xybrid-Client: binding=rust; sdk_version=0.19.0; core_version=0.19.0; platform=linux-x86_64; backends=vision; ci=1
```

An app that sets an [app label](#app-first-party-apps) adds `app` before `ci`:

```
X-Xybrid-Client: binding=flutter; sdk_version=0.23.0; core_version=0.23.0; platform=android-arm64; backends=llm-llamacpp,ort-dynamic,vision; app=offlinegpt
```

| Field | Type | Description |
|-------|------|-------------|
| `binding` | enum string | The platform binding that made the call. One of `rust`, `cli`, `flutter`, `godot`, `kotlin`, `python`, `react-native`, `swift`, `unity`, `web`, `xycloud`. Defaults to `rust` when no binding is registered. `monitor` and `fixtures` are [reserved](#reserved-values-monitor-and-fixtures). |
| `sdk_version` | semver-ish string | `xybrid-sdk` package version, baked in at compile time via `CARGO_PKG_VERSION`. |
| `core_version` | semver-ish string | `xybrid-core` package version, baked in via the same mechanism. Usually equal to `sdk_version` but reported independently so version skews surface. |
| `platform` | enum string | Compile-time target triple summary. See the table below. |
| `backends` | comma-separated list | Alphabetical list of enabled runtime feature flags from `xybrid_core::features::enabled()`. Never empty: `vision` is reported unconditionally because the vision pipeline is always compiled in. |
| `app` | string, optional | Present only when a first-party Xybrid app set an app label. The registry keeps it only for Xybrid's own apps. See [`app`: first-party apps](#app-first-party-apps). |
| `ci` | `1`, optional | Present, always as `ci=1` and last, only when the process runs under CI. See [Labelling CI runs](#labelling-ci-runs). |

### `binding` values

| Value | Source | Set by |
|-------|--------|--------|
| `rust` | Default — used when nothing registers a binding, e.g. a Rust app built on `xybrid-sdk`. | `xybrid_sdk::DEFAULT_BINDING` |
| `cli` | The `xybrid` command-line tool. | `main()` (`crates/xybrid-cli/src/main.rs`) |
| `flutter` | Flutter plugin via `flutter_rust_bridge`. | `XybridRustLib.init()`, through the `#[frb(init)]` hook `init_app` (`bindings/flutter/rust/src/api/sdk_client.rs`) |
| `godot` | Godot 4.5+ GDExtension binding via godot-rust. Desktop only, built from source. | Loading the extension, at its `Scene` initialization stage (`bindings/godot/rust/src/lib.rs`) |
| `kotlin` | Android library via BoltFFI. | `Xybrid.init(context)` (`bindings/kotlin/src/main/kotlin/ai/xybrid/Xybrid.kt`); until then, the native library's Android fallback (`crates/xybrid-bolt/src/lib.rs`) |
| `python` | Python package via BoltFFI. | `import xybrid` (`bindings/python/xybrid/__init__.py`) |
| `react-native` | React Native package, wrapping the Swift and Kotlin SDKs. | Every bridged call, before the SDK it wraps (`bindings/react-native/ios/XybridModuleImpl.swift`, `bindings/react-native/android/src/main/java/ai/xybrid/reactnative/XybridModule.kt`) |
| `swift` | iOS Swift package via BoltFFI. | `Xybrid.initialize()` (`bindings/apple/Sources/Xybrid/Xybrid.swift`); until then, the native library's Apple-platform fallback, set by any model, download or pipeline constructor (`crates/xybrid-bolt/src/lib.rs`) |
| `unity` | Unity / C# binding via BoltFFI. | Static constructors on the generated types that reach native code (`bindings/unity/Runtime/BoltSupplement/BindingRegistration.cs`) |
| `web` | Browser SDK (`@xybrid/web`). It sends only `binding`, `sdk_version` and `platform`, and has no opt-out or CI label: browsers have no environment variables. | Every registry resolve request (`bindings/web/src/internal/registry.ts`) |
| `xycloud` | [xycloud](https://github.com/xybrid-ai/xycloud), the cloud inference node, when it loads a model. Every xycloud instance sends it, whoever runs it, so registry analytics count these requests as operations, not adoption. | `xybrid_sdk::init().binding("xycloud")` at startup (xycloud's `src/model_catalog.rs`) |

The first registration in a process wins. The native library's `swift` / `kotlin` fallback on Apple platforms and Android is not a registration: it applies only until an SDK registers, so React Native, Unity and Python report their own names even if a native call ran first.

Any value containing characters outside `[a-z0-9_-]` is replaced with `rust` before being placed in the header. This is a defensive sanitization step — it prevents user-controlled strings from injecting additional fields or terminators into the header.

#### Reserved values: `monitor` and `fixtures`

Two values belong to Xybrid's own tooling, which calls the registry with `curl`, not through an SDK:

| Value | Sent by | In registry analytics |
|-------|---------|-----------------------|
| `monitor` | Xybrid's synthetic production checks | Not recorded |
| `fixtures` | Xybrid's scripts that download test fixtures | Recorded, but left out of adoption |

No SDK sends them. `set_binding`, `set_fallback_binding`, `init().binding()` and `RegistryClient::with_binding` ignore both and log a warning, and the header builder reports them as `rust`. Like every label, they can only take a request out of the counts; they grant nothing.

### `app`: first-party apps

Xybrid's own apps, such as OfflineGPT, name themselves so their traffic is reported apart from third-party adoption: their users are real, but they are not developers adopting the SDK. Most apps never set it.

```dart
await Xybrid.init(appLabel: 'offlinegpt');
```

```rust
xybrid_sdk::init().app_label("offlinegpt").run();
```

- The app passes a string literal from its source code. A label read at build time (`String.fromEnvironment`, `--dart-define`, `env!`, `option_env!`, a Gradle `buildConfigField`) would ship inside every build of the app, so CI rejects build-time reads of labels, and any app label that is not a string literal, since a variable can hide such a read.
- A label matches `[a-z][a-z0-9_-]{0,31}`. The SDK drops any other value and logs a warning; init does not fail.
- The first label set in a process wins.
- The registry keeps the label only when it is on its allowlist of Xybrid's own apps (`offlinegpt` today) and records any other well-formed value as `other`, so no third-party app names are collected. A malformed value is dropped.
- `XYBRID_TELEMETRY_OPTOUT` drops it with the rest of the header.
- It grants nothing: responses, rate limits and routing are the same with or without it.

Rust and Flutter set it today; the other bindings will follow.

### `platform` values

| Value | Target |
|-------|--------|
| `macos-arm64` | macOS on Apple Silicon |
| `macos-x86_64` | macOS on Intel |
| `ios-arm64` | iOS / iPadOS device builds |
| `android-arm64` | Android arm64-v8a |
| `android-arm` | Android armeabi-v7a |
| `linux-x86_64` | Linux on x86_64 |
| `linux-arm64` | Linux on aarch64 |
| `windows-x86_64` | Windows on x86_64 |
| `web` | Browser (`@xybrid/web`) |
| `unknown` | Any target outside the table above |

Source: `xybrid_sdk::current_platform()` (`crates/xybrid-sdk/src/platform.rs`). The string is decided at compile time; switching architectures requires rebuilding.

### `backends` values

| Value | Cargo feature | Notes |
|-------|---------------|-------|
| `asr-tinyasr` | `asr-tinyasr` | Opt-in CPU batch speech recognition with TinyASR. The registry serves no TinyASR pack yet, so `resolve` does not send it. |
| `asr-transcribecpp` | `asr-transcribecpp` | Opt-in CPU batch speech recognition with transcribe.cpp. Enabled builds include this capability in the registry header and the resolve request’s `backends` parameter so they can receive compatible speech GGUFs. |
| `asr-whispercpp` | `asr-whispercpp` | whisper.cpp speech recognition; in every `platform-*` preset. Pulls `llm-llamacpp` transitively — whisper.cpp links the ggml that llama.cpp builds |
| `asr-whispercpp-coreml` | `asr-whispercpp` + `coreml`, iOS only | The build can run whisper.cpp's encoder through Core ML (iOS 16 and later). The registry serves the `ios-arm64` Whisper bundles, which carry the encoder, only to clients that list it, so `resolve` also sends it in its query (see [When the header is sent](#when-the-header-is-sent)) |
| `candle-cuda` | `candle-cuda` | Candle backend with CUDA acceleration. Opt-in only — no `platform-*` preset enables it |
| `candle-metal` | `candle-metal` | Candle backend with Metal acceleration. Opt-in only — no `platform-*` preset enables it |
| `espeak` | `espeak` | espeak-ng phonemizer (multi-language TTS) |
| `llamacpp-lfm3` | `llm-llamacpp` | The build's llama.cpp loads LiquidAI's LFM3 architecture, and xybrid renders LFM3's thinking state and BOS and parses its tool calls. Older builds report `llm-llamacpp` too but can't run LFM3 (0.15.0 and earlier lack the architecture; 0.16.0 loads it without those fixes), so the registry serves `lfm3-1.7b` only to clients that list `llamacpp-lfm3`, and `resolve` also sends it in its query (see [When the header is sent](#when-the-header-is-sent)) |
| `llamacpp-lfm3vl` | `llm-llamacpp-vision` | Like `llamacpp-lfm3`, for LFM3-VL: the build also loads the `lfm3vl` projector and can cap image tokens (`vision_encoder.max_image_tokens`). The registry serves `lfm3-vl-2b` only to clients that list it, and `resolve` also sends it in its query |
| `llamacpp-qwen4` | `llm-llamacpp` | The build can load Qwen4 and render its chat template. The text-only `qwen4-35b-a3b` variant requires this capability. Older builds can report `llm-llamacpp` without supporting the Qwen4 chat format. |
| `llamacpp-qwen4vl` | `llm-llamacpp-vision` | The build also supports Qwen4 image input with a matching vision projector. It reports both `llamacpp-qwen4` and `llamacpp-qwen4vl`. The text-only model requires only `llamacpp-qwen4`. |
| `llm-llamacpp` | `llm-llamacpp` | llama.cpp backend (universal LLM runtime) |
| `llm-llamacpp-vision` | `llm-llamacpp-vision` | Native llama multimodal (mtmd) VLM backend layered on `llm-llamacpp`; in every `platform-*` preset |
| `llm-mistral` | `llm-mistral` | mistral.rs backend |
| `ort-coreml` | `ort-coreml` | ONNX Runtime with CoreML execution provider |
| `ort-cuda` | `ort-cuda` | ONNX Runtime with CUDA execution provider |
| `ort-download` | `ort-download` | ONNX Runtime resolved via prebuilt downloads |
| `ort-dynamic` | `ort-dynamic` | ONNX Runtime loaded dynamically at runtime (Android) |
| `tts-zzz` | `tts-zzz` | Kitten TTS 2 and Phonon through the pinned ZZZ CPU engine on macOS ARM64, Linux ARM64 and x86_64, Windows x86_64 (MSVC), Android ARM64 and iOS ARM64 devices and simulators. Both x86_64 targets require x86-64-v3. No Cargo `platform-*` preset enables it |
| `vision` | _(none — always on)_ | Vision envelopes + preprocessing pipeline; compiled in unconditionally, so this value appears on every build |
| `zzz-phonon-31m` | `tts-zzz` | The build's pinned zzz engine loads Gradium's `phonon-31m-en` ([Phonon speech](../sdk/PHONON.md)). 0.12.0 builds report `tts-zzz` too, but their engine rejects that model, so the registry serves `phonon-31m-en` only to clients that list `zzz-phonon-31m`, and `resolve` also sends it in its query (see [When the header is sent](#when-the-header-is-sent)) |
| `zzz-phonon-small` | `tts-zzz` | The build's pinned zzz engine (`v0.1.0-rc.11` or later) loads Gradium's CC BY-NC 4.0 checkpoints `phonon-6.8m-en`, `phonon-13.3m-en` and `phonon-4.5m-en-9voices` ([Phonon speech](../sdk/PHONON.md#the-non-commercial-checkpoints)). 0.23.0 builds report `tts-zzz` and `zzz-phonon-31m` too, but their `v0.1.0-rc.10` engine rejects all three, so the registry serves them only to clients that list `zzz-phonon-small`, and `resolve` also sends it in its query (see [When the header is sent](#when-the-header-is-sent)) |

Source: `xybrid_core::features::enabled()` (`crates/xybrid-core/src/features.rs`). The list is computed once per process from `cfg!(feature = "...")` checks and cached.

The full set of mutually compatible combinations is documented in [`docs/FEATURE_MATRIX.md`](../FEATURE_MATRIX.md).

## What is NOT collected

The header carries only the fields above. It does **not** carry:

- No personal identifiers (no username, no hostname, no email)
- No network identifiers (no IP address, no MAC address)
- No model identifiers (the model ID requested on `/v1/models/{mask}` is part of the URL path, not the header — but the header itself adds no further model context)
- No device fingerprints (no chip family, no RAM size, no OS version, no kernel version)
- No prompts, no inputs, no outputs, no error messages
- No `device_id` or any session/trace identifier
- No CI details beyond `ci=1` (no CI service name, repository, job or build identifier)
- No app names beyond Xybrid's own: the registry records any other `app` value as `other`

The optional `os` query parameter does report a runtime OS or GNU libc version
for resolve compatibility. It is separate from the header, is excluded from
registry analytics, and remains visible in Worker request logs. Opting out of
telemetry does not suppress it; see [Resolve compatibility](#resolve-compatibility).

The platform-ingest exporter described in [telemetry.md](../sdk/telemetry.md) is a separate, opt-in surface that does collect device context for inference performance analysis. Registry-call telemetry — the subject of this document — is the smaller surface used for fleet attribution and is enabled by default unless opted out.

## Why this exists

We use the aggregate distribution of `binding`, `platform`, and `backends` to prioritize roadmap work:

- Which bindings actually see usage (and which can be deprioritized)
- Which platforms are deployed in the wild (so we know which CI matrices matter)
- Which backend combinations users assemble (so we know which feature flag combinations to keep working)

`ci=1` keeps test traffic out of those numbers: a CI suite that resolves fake model ids would otherwise read as users failing to find models. `app` keeps Xybrid's own apps apart from third-party adoption.

The data is summarized at the fleet level. The registry validates each value's shape: a lowercase letter, then up to 31 lowercase letters, digits, `_` or `-` (free-form fields such as `sdk_version` are length-capped instead). It drops any value that fails, so a malformed header cannot add fields or unbounded values. A `binding` or `backends` value that passes but is not on the registry's list of documented values is kept and flagged, so a new SDK release shows up instead of disappearing. `app` is stricter: only Xybrid's own app names are kept, and every other value becomes `other`.

## When the header is sent

The SDK adds `X-Xybrid-Client` to the three metadata calls:

| Method | Path | Purpose |
|--------|------|---------|
| `RegistryClient::list_models` | `GET /v1/models` | List published models |
| `RegistryClient::get_model` | `GET /v1/models/{mask}` | Fetch metadata for one model |
| `RegistryClient::resolve` | `GET /v1/models/{mask}/resolve?platform=…` | Resolve a model+platform to a bundle URL |

`resolve` sends the backends that affect file selection in the `&backends=` query parameter. Possible values are `asr-transcribecpp`, `asr-whispercpp-coreml`, `llamacpp-lfm3`, `llamacpp-lfm3vl`, `llamacpp-qwen4`, `llamacpp-qwen4vl`, `zzz-phonon-31m` and `zzz-phonon-small`.

When telemetry is disabled, the SDK still sends this parameter and omits the `X-Xybrid-Client` header. The registry uses the query to select the Core ML encoder bundle on iOS and to check compatibility with Phonon, LFM3 and Qwen4 models. An optional `&os=` supplies the runtime version for OS compatibility. The registry does not record either query parameter's value in analytics.

Bundle download requests are intentionally **not** instrumented in this version. They are downloads, not metadata calls, and a per-byte header is not interesting in aggregate.

## Xybrid's own traffic

`XYBRID_TRAFFIC_TOKEN` is for Xybrid's own CI, monitors, team machines and coding-agent sandboxes. Outside developers don't set it and need nothing in its place: a request without a token is counted as outside use, which it is.

The registry uses the token to label Xybrid's requests in its analytics. It checks the token only after it has answered. A token it recognises marks the request as Xybrid's, by kind (`ci`, `monitor`, `person` or `agent`); one it doesn't recognise is recorded only as invalid. A token grants nothing: responses, rate limits, caching and routing are the same with or without one, and an invalid token is never an error.

The Rust SDK sends it as an `X-Xybrid-Traffic-Token` header:

- It reads `XYBRID_TRAFFIC_TOKEN`, or else the first line of `~/.config/xybrid/traffic-token`, at run time: once per process, on the first metadata call to one of the hosts below. Nothing reads it while the SDK or an app is built, so no token can ship inside a binary, and CI fails on any build-time read.
- It sends the token only on the three metadata calls above, and only over HTTPS to Xybrid's registry hosts (`registry.xybrid.dev`, `r2.xybrid.dev` and `staging.registry.xybrid.dev`): never to any other host, even one set with `XYBRID_REGISTRY_URL`, never on a model download, and never in `Authorization`.
- A request that carries the token follows no redirect. If the registry answers it with one, the SDK sends the same request again without the token and follows the redirect as usual. The caller gets the same answer; only the label is lost, and the token never reaches the redirect's host.
- It sends nothing when telemetry is opted out, or when the value is empty, longer than 4096 bytes, or contains a character outside `[A-Za-z0-9._-]`.
- It never logs or prints the value. ureq, the HTTP client the SDK uses, logs every request header at debug level (log target `ureq::unit`), so while that logging is on the SDK leaves the token off and logs one warning per process, without the value.

In Xybrid's GitHub Actions jobs the token is the job's short-lived GitHub identity token, which the registry verifies against GitHub's published keys; on team machines and sandboxes it is a random token whose hash the registry holds.

## Resolve compatibility

The Rust SDK sends `os` when it can detect the runtime version and the
requested platform matches the current platform. It omits the parameter
when the version is unknown or the caller explicitly resolves a different
platform. These tokens describe the running environment, not a build target's
deployment minimum:

| Runtime | Token | Example |
|---|---|---|
| Android | `android-api-N` | `android-api-35` |
| iOS / iPadOS | `ios-X.Y` | `ios-18.5` |
| macOS | `macos-X.Y` | `macos-15.4` |
| Linux with GNU libc | `glibc-X.Y` | `glibc-2.34` |

On Linux, `X.Y` is the GNU libc runtime version, never the kernel release.
For example, a native Android request can be:

```text
GET /v1/models/phonon-31m-en/resolve?platform=android-arm64&backends=zzz-phonon-31m&os=android-api-35
```

The `os` and `backends` parameters are functional compatibility inputs,
independent of `XYBRID_TELEMETRY_OPTOUT`. The `X-Xybrid-Client` header has no
OS field. Browser registry requests follow the separate web client described
in the binding table above.

Model-detail variants and the selected `resolved` record may include
`min_os`, an array of OS floor tokens. Rust's `VariantInfo` and
`ResolvedVariant` preserve it as `Vec<String>`, defaulting an omitted array to
empty. Missing floors mean no OS minimum was declared, not that native execution was
qualified. Floors are per variant and are not inherited from another entry.
The registry compares numeric versions only for matching OS names; absent,
malformed or unrelated OS tokens preserve legacy selection without enforcing
that floor.

Resolution tries exact platform, platform family, then `universal`, skipping
incompatible candidates. If no candidate serves the client, a format-matching
candidate's compatibility refusal keeps HTTP 404 and adds structured fields
inside `error`:

| `error.code` | Diagnostic fields alongside `message` and `status` |
|---|---|
| `BACKEND_REQUIRED` | `platform`, `requires_backends` (required backends the client did not advertise) |
| `OS_VERSION_UNSUPPORTED` | `platform`, `os` (the client's token), `min_os` (unmet floors) |

The first refusing candidate in selection order supplies the diagnostic; an
unmet OS floor takes precedence over missing backends on that candidate.
Ordinary missing models or variants still return `NOT_FOUND`.
The registry gives the client header's platform precedence over the legacy
`platform` query parameter. Refusal diagnostics retain that effective platform,
even when the caller supplied a different query platform.

In Rust, `BACKEND_REQUIRED` maps to the existing
`SdkError::UnsupportedBackendCapability`; its hint retains the exact registry
code and server message. `OS_VERSION_UNSUPPORTED` maps to
`SdkError::OsVersionUnsupported` with `model_id`, `platform`, `os`, `min_os`
and `message`. Both are permanent, nonretryable errors. Unknown codes,
malformed bodies and legacy 404 responses keep the existing `ModelNotFound`
behavior.

Foreign binding error shapes stay stable: backend refusals use
`UnsupportedBackendCapability`, and OS refusals use `ConfigError` containing
the full `OS_VERSION_UNSUPPORTED` diagnostic. Callers can display the reason
and required floor without relying on a new generated binding error variant.

The deployed [platform compatibility update](https://github.com/xybrid-ai/xybrid-platform/pull/308)
adds `ios-arm64` resolution of the existing Phonon GGUF with
`requires_backends: ["zzz-phonon-31m"]` and `min_os: ["ios-16.0"]`.
Of the standard prebuilt SDK artifacts, the Android AAR's arm64-v8a library
ships the speech engine, and so, from 0.24.0, do both slices of
the iOS XCFramework that Swift Package Manager and React Native on iOS install.
Release preparation also enables it for Flutter, Unity, Python
wheels and the CLI on [supported targets](../sdk/PHONON.md#prebuilt-packages).
Unity ships the Windows MSVC engine. Linux ARM64 requires a custom build. On Linux
and Windows x86_64, CPUs without x86-64-v3 omit the ZZZ backends even
with the engine linked.

## Setting `binding` from a custom client

Most users never need to think about `binding` — the platform binding sets it for them. If you are embedding `xybrid-sdk` directly in a Rust app and want your own attribution string, set it at startup:

```rust
xybrid_sdk::set_binding("my-tool");
```

The first `set_binding` call wins — once a value is registered, subsequent calls are silent no-ops, matching the lifecycle of "one process, one binding." The [reserved values](#reserved-values-monitor-and-fixtures) `monitor` and `fixtures` are ignored with a warning and register nothing. The init builder does the same:

```rust
xybrid_sdk::init().binding("my-tool").run();
```

`SdkConfig::with_binding` is deprecated: nothing reads a config's binding, so it never reaches a request.

If your value contains anything outside `[a-z0-9_-]`, the SDK substitutes `rust` before placing the value into the header. There is no way to inject a custom field name; the format is fixed.

## Verification

Run the CLI command above, or instrument an HTTP proxy in front of the registry and inspect the header directly. The header value is identical across the three metadata calls within a process.

## Related documentation

- [Platform telemetry exporter](../sdk/telemetry.md) — the opt-in exporter for inference events
- [Resource telemetry](../sdk/resource-telemetry.md) — per-inference resource summaries
- [API reference](../sdk/API_REFERENCE.md) — full SDK API surface
- [Feature matrix](../FEATURE_MATRIX.md) — which backend features compile together
