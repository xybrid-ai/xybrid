# Installation

## Quick Install (Recommended)

The install scripts detect your OS and architecture, download the latest release binary, and add it to your PATH.

**macOS / Linux:**

```bash
curl -sSL https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.sh | sh
```

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.ps1 | iex
```

## Download Binary

Pre-built binaries are available on the [Releases](https://github.com/xybrid-ai/xybrid/releases) page for:

| Platform | Architecture | Binary |
|----------|-------------|--------|
| macOS | Apple Silicon (M1+) | `xybrid-v*-macos-arm64` |
| Linux | x86_64 | `xybrid-v*-linux-x86_64` |
| Windows | x86_64 | `xybrid-v*-windows-x86_64.exe` |

Download the binary for your platform, make it executable, and move it to your PATH:

```bash
# Example: macOS Apple Silicon
chmod +x xybrid-v*-macos-arm64
sudo mv xybrid-v*-macos-arm64 /usr/local/bin/xybrid
```

On Linux and Windows, also download [ONNX Runtime](#onnx-runtime-on-linux-and-windows).

## ONNX Runtime on Linux and Windows

ONNX models such as `kokoro-82m` and `kitten-tts-nano-0.8` need ONNX Runtime
1.23 or newer. GGUF and whisper.cpp models do not. The install scripts put it
beside `xybrid`, and the Flutter plugin bundles it with x86-64 apps. The Rust
crate and a CLI built with Cargo do not include it.

To add it yourself, download it from the
[latest release](https://github.com/xybrid-ai/xybrid/releases/latest) and save it
beside the executable under the name on the right:

| Platform | Download | Save as |
|----------|----------|---------|
| Linux x86_64 | `xybrid-v*-linux-x86_64.libonnxruntime.so` | `libonnxruntime.so` |
| Windows x86_64 | `xybrid-v*-windows-x86_64.onnxruntime.dll` | `onnxruntime.dll` |

These are Microsoft's own 1.23.2 builds. For Linux arm64, save
`lib/libonnxruntime.so.1.23.2` from
[Microsoft's archive](https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-linux-aarch64-1.23.2.tgz)
as `libonnxruntime.so`.
On Windows, ONNX Runtime also needs the latest
[Visual C++ Redistributable (x64)](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

Xybrid uses the first of these that applies:

1. The file named by `ORT_DYLIB_PATH`.
2. `libonnxruntime.so` or `onnxruntime.dll` beside the library that contains
   Xybrid, such as a plugin, or else beside the executable. In a Flutter app,
   the copy that the plugin bundles comes first.
3. The system's library search path.

In a Rust project, put the library in the folder that contains `.cargo` and add
this to `.cargo/config.toml`, so that `cargo run` and `cargo test` both find it.
On Windows, use `onnxruntime.dll`:

```toml
[env]
ORT_DYLIB_PATH = { value = "libonnxruntime.so", relative = true }
```

Ship the library beside your application's executable.

## Install from Source

Requires the [Rust toolchain](https://rustup.rs/) (1.75+).

```bash
cargo install --git https://github.com/xybrid-ai/xybrid xybrid-cli
```

### Platform Features

By default, `cargo install` builds without hardware acceleration. For optimal performance, add platform features:

```bash
# macOS — Metal GPU + llama.cpp + whisper.cpp
cargo install --git https://github.com/xybrid-ai/xybrid xybrid-cli --features platform-macos

# Linux / Windows — ONNX + llama.cpp
cargo install --git https://github.com/xybrid-ai/xybrid xybrid-cli --features platform-desktop

# Linux — ONNX + llama.cpp with Vulkan acceleration
XYBRID_LLAMA_CPP_VULKAN=1 cargo install --git https://github.com/xybrid-ai/xybrid xybrid-cli --features platform-desktop
```

Vulkan is a build-time setting, not a Cargo feature, and it is **Linux-only**
today. Install the Vulkan headers and loader before enabling it (`sudo apt-get
install libvulkan-dev`, or the LunarG Vulkan SDK; the build reads
`VULKAN_SDK/lib` when resolving the loader). The build also needs Python 3 and
network access: since llama.cpp v1.2.0, ggml compiles its shaders at run time
with Shaderc, which the build compiles from source after downloading Shaderc,
glslang, SPIRV-Tools and SPIRV-Headers (pinned in llama.cpp's
`ggml/src/ggml-vulkan/cmake/shaderc/sources.json`). Unset
`XYBRID_LLAMA_CPP_VULKAN` (or set it to `0`) for the normal CPU build. Any
non-Linux target fails the build with an explicit error rather than silently
ignoring the variable.

Windows Vulkan is not supported yet. ggml compiles its GLSL shaders with
`vulkan-shaders-gen`, built as a nested CMake project; under cargo's
`target/<profile>/build/<crate>-<hash>/out/` prefix the paths MSBuild's
FileTracker generates for it exceed Windows' 260-character `MAX_PATH`, leaving
about 17 characters for the repository root. It fails from any realistic
checkout location, so it is gated off rather than shipped broken.

Under Bazel the knob is a build flag, not an environment variable — Bazel sets
llama.cpp's cmake defines itself and never reads `XYBRID_LLAMA_CPP_VULKAN`:

```bash
bazel build --config=remote --config=linux-vulkan -c opt //crates/xybrid-cli:xybrid
```

That config needs the Vulkan headers, a host compiler and Python 3 on the
machine driving the build — ggml builds a nested `vulkan-shaders-gen` project
and Shaderc, whose glslang and SPIRV-Tools generate sources with Python — so
`//:llama_vulkan` is pinned to local execution while the rest of the graph still
builds remotely. Bazel downloads Shaderc's sources itself, from the pins in
llama.cpp's `ggml/src/ggml-vulkan/cmake/shaderc/sources.json`, so the nested
build needs no network. Two things to set up first:

```bash
sudo apt-get install libvulkan-dev python3

# //:llama_vulkan reads the Vulkan headers from a fixed path, staged rather
# than used in place so that cmake's `-I` for them cannot shadow the hermetic
# toolchain's libc headers. Use $VULKAN_SDK/include if you have the LunarG SDK.
sudo mkdir -p /opt/xybrid-vulkan-include
for tree in vulkan vk_video; do
  sudo ln -sfn "/usr/include/$tree" "/opt/xybrid-vulkan-include/$tree"
done
```

The loader is not taken from your system at build time: `//bazel/vulkan` builds a
link-time stub carrying the real `libvulkan.so.1` SONAME, so the binary binds to
whatever Vulkan loader the machine running it has.

A Vulkan build links `libvulkan.so.1` dynamically, so the machine that *runs*
it needs a Vulkan loader too, and a driver to reach the GPU.

The prebuilt binaries use the release platform configuration, which is CPU-only
on Linux — no Vulkan asset is published yet. Both Vulkan paths above affect
only binaries you compile yourself.

<details>
<summary>All available feature flags</summary>

| Feature | Description |
|---------|-------------|
| **Platform presets** | |
| `platform-macos` | ONNX download + CoreML + Metal + llama.cpp with vision + whisper.cpp ASR |
| `platform-ios` | ONNX download + CoreML + Metal + llama.cpp with vision + whisper.cpp ASR |
| `platform-android` | ONNX dynamic + llama.cpp with vision + whisper.cpp ASR |
| `platform-desktop` | [ONNX loaded at run time](#onnx-runtime-on-linux-and-windows) + llama.cpp with vision + whisper.cpp ASR |
| **Individual flags** | |
| `ort-download`, `ort-dynamic` | No effect, kept for compatibility. macOS and iOS link ONNX Runtime in; other platforms load it at run time |
| `ort-coreml` | Links ONNX Runtime's Core ML execution provider (the SDK does not select it yet) |
| `candle` | Candle ML backend (Whisper models) |
| `candle-metal` | Metal GPU acceleration for Candle |
| `candle-cuda` | CUDA GPU acceleration for Candle |
| `llm-llamacpp` | llama.cpp LLM runtime backend (recommended) |
| `vision` | Image envelope and preprocessing support |
| `llm-llamacpp-vision` | llama.cpp vision-language support (`mmproj` / `mtmd`) |
| `llm-mistral` | mistral.rs LLM backend (alternative) |

</details>

### Prebuilt llama.cpp (no CMake, no 20-minute build)

Enabling `llm-llamacpp` normally means compiling llama.cpp from source with
CMake — the single most expensive part of a cold build, around twenty minutes.

You do not have to. `xybrid-llama-sys`'s build script looks up your target
triple and feature set in a manifest shipped inside the crate, downloads the
matching prebuilt static archives over HTTPS, verifies their SHA-256, and links
those instead:

```
$ cargo build --release -p xybrid-cli --features platform-desktop
warning: llama.cpp: downloading prebuilt natives for aarch64-apple-darwin (vision) ...
warning: llama.cpp: linked prebuilt natives for aarch64-apple-darwin (vision); skipped the cmake build
```

Nothing to install and nothing to configure. Slices are cached by content
digest under `$CARGO_HOME/xybrid-natives/` and shared across every project on
the machine. If `CARGO_HOME` is not set in your environment the cache falls back
to the build directory, which is per-project and does not survive `cargo clean`
— rustup's `cargo` shim exports it for you, so this mostly affects a cargo
installed from a distro package, Homebrew, or Nix.

Every miss falls back to the source build, so this can only make a build
faster, never break one. It is skipped when no slice is published for your
target, when your local sources differ from what was published (an edited
`wrapper.cpp` or a bumped llama.cpp pin), and when the CRT or glibc would not
match.

Two cases are worth knowing about because they look like the fast path is
broken when it is working as designed:

- **Linux glibc floor.** Published Linux slices record the glibc of the machine
  that built them, and a host on anything older declines the slice rather than
  hitting an unresolved-versioned-symbol link error. Distributions older than
  the publisher's therefore build from source.
- **Cross-compiling.** The glibc check reads the *build host*, so it cannot see
  a foreign sysroot. If you cross-compile to `*-unknown-linux-gnu` (for example
  with `cargo-zigbuild`) against an older glibc than the slice was built for,
  set `XYBRID_NATIVES_FORCE_SOURCE=1`.

Controls:

| Variable | Effect |
|---|---|
| `XYBRID_NATIVES_FORCE_SOURCE=1` | Never download; always build with CMake |
| `CARGO_NET_OFFLINE=true` | Same. Must be exported as an environment variable — cargo does not pass `--offline` or `net.offline` through to build scripts |
| `XYBRID_NATIVES_CACHE_DIR` | Where downloaded slices are unpacked |
| `XYBRID_NATIVES_PREBUILT_DIR` | Link a slice you staged yourself, `<dir>/<target>/{lib,include}` |
| `XYBRID_NATIVES_PKG` | Pull from a different OCI repository |
| `XYBRID_NATIVES_TOKEN` | Bearer token, for a private mirror |

The download replaces the CMake compile, not the whole native build: a C++
compiler is still needed for xybrid's small `wrapper.cpp` shim, and libclang
for bindgen.

### Build from a Local Clone

```bash
git clone https://github.com/xybrid-ai/xybrid.git
cd xybrid
cargo build --release -p xybrid-cli --features platform-macos
# Binary at target/release/xybrid
```

## Verify Installation

```bash
xybrid --help
```

Expected output:

```
Xybrid CLI - Run hybrid cloud-edge AI inference pipelines

Usage: xybrid [OPTIONS] <COMMAND>

Commands:
  init     Generate model_metadata.json by inspecting model files
  models   Manage models from the registry
  run      Run a pipeline, model, or GGUF file
  repl     Interactive REPL mode
  fetch    Pre-download models from the registry
  cache    Manage the local model cache
  ...
```

Check available models:

```bash
xybrid models list
```

## Getting Started

### Text-to-Speech

```bash
xybrid run --model kokoro-82m --input-text "Hello world" --output hello.wav
```

### Speech-to-Text

```bash
xybrid run --model whisper-tiny-ggml --input-audio recording.wav
```

`whisper-tiny-ggml` is the GGML bundle that runs on whisper.cpp, which every
platform preset ships. The older `whisper-tiny` id serves the SafeTensors
bundle and needs a build with `--features candle`.

### Chat with an LLM

```bash
# Interactive chat (keeps model loaded between messages)
xybrid repl --model smollm2-360m --stream

# Single inference
xybrid run --model smollm2-360m --input-text "What is the capital of France?"
```

### Vision-Language Input

Vision-language models need a build with `llm-llamacpp-vision`, plus a model
bundle that includes the vision encoder artifact. Every platform preset already
enables `llm-llamacpp-vision`, so a preset build runs VLMs with no extra
feature:

```bash
cargo build --release -p xybrid-cli --features platform-macos
```

```bash
# Single vision turn
xybrid run --model lfm2-vl-450m \
  --input-text "Describe this image" \
  --input-image photo.jpg

# Interactive vision chat
xybrid repl --model lfm2-vl-450m --stream
/image photo.jpg
What is in this image?
```

### Run Any GGUF from HuggingFace

No registry entry needed — point directly at a HuggingFace repo:

```bash
xybrid run --huggingface "unsloth/SmolLM2-360M-Instruct-GGUF:Q4_K_M" \
  --input-text "Hello!"

# Interactive chat
xybrid repl --huggingface "unsloth/SmolLM2-360M-Instruct-GGUF:Q4_K_M" --stream
```

### Run a Local GGUF File

```bash
xybrid run --model-file ./my-model.gguf --input-text "Hello!"
```

If the file has no `model_metadata.json` beside it, xybrid writes one from the
GGUF header, with the context capped at 4,096 tokens. `run --model-file`
regenerates the metadata on every run, so for a longer context raise
`context_length` in that file and run the directory instead:
`xybrid run --directory . --input-text "Hello!"`.

### Pipelines

Chain models together with a YAML file:

```yaml
# voice-assistant.yaml
name: voice-assistant
stages:
  - model: whisper-tiny-ggml
  - model: smollm2-360m
  - model: kokoro-82m
```

```bash
xybrid run --config voice-assistant.yaml --input-audio question.wav --output response.wav
```

## CLI Reference

### Commands

| Command | Description |
|---------|-------------|
| `xybrid run` | Run inference on a model, pipeline, bundle, or GGUF file |
| `xybrid repl` | Interactive REPL — keeps models loaded for fast repeated inference |
| `xybrid init` | Generate `model_metadata.json` by inspecting a model directory |
| `xybrid models list` | List all models in the registry |
| `xybrid models search <query>` | Search models by name, task, or description |
| `xybrid models info <id>` | Show details about a specific model |
| `xybrid models voices <id>` | List available voices for a TTS model |
| `xybrid fetch --model <id>` | Pre-download a model from the registry |
| `xybrid fetch --huggingface <repo>` | Pre-download a model from HuggingFace |
| `xybrid cache list` | List cached models |
| `xybrid cache status` | Show cache size and statistics |
| `xybrid cache clear [id]` | Clear cached models (all or specific) |
| `xybrid prepare <file>` | Validate a pipeline YAML |
| `xybrid plan <file>` | Show execution plan for a pipeline |
| `xybrid bundle <model>` | Fetch a model and create a `.xyb` bundle |
| `xybrid pack <name>` | Package local model artifacts into a `.xyb` bundle |
| `xybrid trace` | View and analyze telemetry from past sessions |

### Global Flags

| Flag | Description |
|------|-------------|
| `-v`, `-vv` | Increase verbosity |
| `-q`, `--quiet` | Suppress output, show errors only |
| `--api-key` | Cloud API key (or `XYBRID_API_KEY` env); does not enable observability by itself |
| `--platform-url` | Cloud gateway URL (or `XYBRID_PLATFORM_URL` env) |
| `--observability` | Opt into Xybrid trace export; requires an API key |
| `--traces-endpoint` | Full trace URL for `--observability` (default `https://ingest.xybrid.dev/v1/traces`) |

Collector export uses `OTEL_EXPORTER_OTLP_ENDPOINT` or per-signal
`OTEL_EXPORTER_OTLP_*_ENDPOINT` variables and does not require a Xybrid API key.
`OTEL_SDK_DISABLED=true` disables export in either mode. The CLI flushes and
shuts down its exporter when the command ends.
Enabled observability captures prompts and outputs by default. Set
`OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT=no_content` for metadata only.

### `run` Input Sources

The `run` command accepts multiple input sources (mutually exclusive):

| Flag | Description | Example |
|------|-------------|---------|
| `--model <id>` | Registry model | `--model kokoro-82m` |
| `--config <file>` | Pipeline YAML | `--config pipeline.yaml` |
| `--pipeline <name>` | Built-in pipeline | `--pipeline hiiipe` |
| `--bundle <file>` | `.xyb` bundle | `--bundle model.xyb` |
| `--directory <dir>` | Local model dir | `--directory ./my-model/` |
| `--huggingface <repo>` | HuggingFace repo | `--huggingface "org/model:Q4_K_M"` |
| `--model-file <path>` | Local GGUF file | `--model-file model.gguf` |

### `run` Options

| Flag | Description |
|------|-------------|
| `--input-text <text>` | Text input (for TTS, LLM) |
| `--input-audio <file>` | Audio input WAV file (for ASR) |
| `--input-image <file>` | Image input for vision-language models; repeatable |
| `--choice <id>=<text>` | Candidate for a choice-scoring model to score against `--input-text`; repeatable |
| `--voice <id>` | TTS voice ID (e.g., `af_bella`) |
| `--output <file>` | Output file (.wav for audio, .txt for text, .json for choice scores) |
| `--target <format>` | Target format (onnx, coreml, tflite) |
| `--dry-run` | Validate without executing |
| `--trace` | Enable execution tracing |
| `--trace-export <file>` | Export trace to JSON (Chrome trace format) |

### `repl` Options

| Flag | Description |
|------|-------------|
| `--model <id>` | Registry model to load |
| `--huggingface <repo>` | HuggingFace model to load |
| `--model-file <path>` | Local GGUF file to load |
| `--stream` | Stream tokens as generated (LLM) |
| `--system <prompt>` | System prompt for the conversation |
| `--voice <id>` | TTS voice ID |

## Model Cache

Downloaded models are cached at `~/.xybrid/cache/`. Manage with:

```bash
xybrid cache status    # Show cache size
xybrid cache list      # List cached models
xybrid cache clear     # Clear all
xybrid cache clear kokoro-82m  # Clear specific model
```

## Uninstall

**Installed via script:**

```bash
bin=$(which xybrid) && rm -f "$bin" "$bin.NOTICE" "$(dirname "$bin")/libonnxruntime.so"
# Optionally remove cache
rm -rf ~/.xybrid
```

**Installed via cargo:**

```bash
cargo uninstall xybrid-cli
rm -rf ~/.xybrid
```

**Windows:**

```powershell
Remove-Item "$env:USERPROFILE\.xybrid" -Recurse -Force
```
