# 安装

## 快速安装（推荐）

安装脚本会检测你的操作系统与架构，下载最新的发布版二进制文件，并将其添加到 PATH。

**macOS / Linux：**

```bash
curl -sSL https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.sh | sh
```

**Windows（PowerShell）：**

```powershell
irm https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.ps1 | iex
```

## 下载二进制文件

[Releases](https://github.com/xybrid-ai/xybrid/releases) 页面提供以下平台的预编译二进制文件：

| 平台 | 架构 | 二进制文件 |
|----------|-------------|--------|
| macOS | Apple Silicon（M1+） | `xybrid-v*-macos-arm64` |
| Linux | x86_64 | `xybrid-v*-linux-x86_64` |
| Windows | x86_64 | `xybrid-v*-windows-x86_64.exe` |

下载适用于你平台的二进制文件，赋予可执行权限，并将其移动到 PATH 中：

```bash
# 示例：macOS Apple Silicon
chmod +x xybrid-v*-macos-arm64
sudo mv xybrid-v*-macos-arm64 /usr/local/bin/xybrid
```

在 Linux 和 Windows 上，还需要下载 [ONNX Runtime](#linux-和-windows-上的-onnx-runtime)。

## Linux 和 Windows 上的 ONNX Runtime

`kokoro-82m`、`kitten-tts-nano-0.8` 等 ONNX 模型需要 ONNX Runtime 1.23 或更高版本，GGUF 和 whisper.cpp 模型不需要。安装脚本会将它放在 `xybrid` 旁边，Flutter 插件会将它打包到 x86-64 应用中。Rust crate 和用 Cargo 构建的 CLI 不包含它。

如需自行添加，请从[最新发布版本](https://github.com/xybrid-ai/xybrid/releases/latest)下载，并按右栏的文件名保存在可执行文件旁边：

| 平台 | 下载 | 另存为 |
|------|------|--------|
| Linux x86_64 | `xybrid-v*-linux-x86_64.libonnxruntime.so` | `libonnxruntime.so` |
| Windows x86_64 | `xybrid-v*-windows-x86_64.onnxruntime.dll` | `onnxruntime.dll` |

这些是微软构建的 1.23.2 版本。Linux arm64 请将[微软压缩包](https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-linux-aarch64-1.23.2.tgz)中的 `lib/libonnxruntime.so.1.23.2` 另存为 `libonnxruntime.so`。在 Windows 上，ONNX Runtime 还需要最新的 [Visual C++ Redistributable（x64）](https://learn.microsoft.com/zh-cn/cpp/windows/latest-supported-vc-redist)。

Xybrid 使用以下第一个适用的位置：

1. `ORT_DYLIB_PATH` 指定的文件。
2. 包含 Xybrid 的库（例如插件）旁边的 `libonnxruntime.so` 或 `onnxruntime.dll`，否则为可执行文件旁边的同名文件。在 Flutter 应用中，插件自带的副本优先。
3. 系统的库搜索路径。

在 Rust 项目中，请将库文件放在 `.cargo` 所在的文件夹中，并在 `.cargo/config.toml` 中添加以下内容，这样 `cargo run` 和 `cargo test` 都能找到它。在 Windows 上请使用 `onnxruntime.dll`：

```toml
[env]
ORT_DYLIB_PATH = { value = "libonnxruntime.so", relative = true }
```

发布应用时，请将库文件放在可执行文件旁边。

## 从源码安装

需要 [Rust 工具链](https://rustup.rs/)（1.75+）。

```bash
cargo install --git https://github.com/xybrid-ai/xybrid xybrid-cli
```

### 平台特性

默认情况下，`cargo install` 构建时不包含硬件加速。为获得最佳性能，请添加平台特性：

```bash
# macOS — Metal GPU + llama.cpp + whisper.cpp
cargo install --git https://github.com/xybrid-ai/xybrid xybrid-cli --features platform-macos

# Linux / Windows — ONNX + llama.cpp
cargo install --git https://github.com/xybrid-ai/xybrid xybrid-cli --features platform-desktop
```

安装脚本提供的预编译二进制已经为每个平台包含了正确的特性。

<details>
<summary>所有可用的 Feature 标志</summary>

| Feature | 说明 |
|---------|-------------|
| **平台预设** | |
| `platform-macos` | ONNX 下载 + CoreML + Metal + 支持视觉的 llama.cpp + whisper.cpp 语音识别 |
| `platform-ios` | ONNX 下载 + CoreML + Metal + 支持视觉的 llama.cpp + whisper.cpp 语音识别 |
| `platform-android` | ONNX 动态加载 + 支持视觉的 llama.cpp + whisper.cpp 语音识别 |
| `platform-desktop` | [运行时加载 ONNX](#linux-和-windows-上的-onnx-runtime) + 支持视觉的 llama.cpp + whisper.cpp 语音识别 |
| **独立标志** | |
| `ort-download`、`ort-dynamic` | 没有作用，仅为兼容而保留。macOS 和 iOS 直接链接 ONNX Runtime；其他平台在运行时加载 |
| `ort-coreml` | 链接 ONNX Runtime 的 Core ML 执行提供程序（SDK 目前尚未选用） |
| `candle` | Candle ML 后端（Whisper 模型） |
| `candle-metal` | Candle 的 Metal 显卡加速 |
| `candle-cuda` | Candle 的 CUDA 显卡加速 |
| `llm-llamacpp` | llama.cpp 语言模型运行时后端（推荐） |
| `vision` | 图像 Envelope 与预处理支持 |
| `llm-llamacpp-vision` | llama.cpp 视觉语言支持（`mmproj` / `mtmd`） |
| `llm-mistral` | mistral.rs 语言模型后端（备选） |

</details>

### 预编译的 llama.cpp（无需 CMake，省去 20 分钟构建）

启用 `llm-llamacpp` 通常意味着用 CMake 从源码编译 llama.cpp——这是冷构建中最
昂贵的一步，大约需要二十分钟。

其实不必如此。`xybrid-llama-sys` 的构建脚本会在 crate 内置的清单中查找你的目标
三元组与 feature 组合，通过 HTTPS 下载对应的预编译静态库，校验其 SHA-256，然后
直接链接：

```
$ cargo build --release -p xybrid-cli --features platform-desktop
warning: llama.cpp: downloading prebuilt natives for aarch64-apple-darwin (vision) ...
warning: llama.cpp: linked prebuilt natives for aarch64-apple-darwin (vision); skipped the cmake build
```

无需安装、无需配置。切片按内容摘要缓存在 `$CARGO_HOME/xybrid-natives/`，供本机
所有项目共用。若环境中未设置 `CARGO_HOME`，缓存会退回到构建目录——那是按项目
隔离的，且无法在 `cargo clean` 后保留。rustup 的 `cargo` 包装器会自动导出该变量，
因此这一情况主要出现在通过发行版软件包、Homebrew 或 Nix 安装的 cargo 上。

任何一步未命中都会退回源码构建，所以这条路径只会让构建更快，绝不会让构建失败。
以下情况会跳过下载：你的目标平台没有已发布的切片；本地源码与发布时不一致（改动
过 `wrapper.cpp` 或提升了 llama.cpp 的 pin）；以及 CRT 或 glibc 不匹配。

有两种情况看起来像是快速路径失效，其实是设计使然：

- **Linux 的 glibc 下限。** 已发布的 Linux 切片会记录构建机器的 glibc 版本；低于
  该版本的主机会主动放弃该切片，而不是撞上无法解析的符号版本链接错误。因此比
  发布方更旧的发行版会走源码构建。
- **交叉编译。** glibc 检查读取的是*构建主机*，无法感知外部 sysroot。若你交叉
  编译到 `*-unknown-linux-gnu`（例如使用 `cargo-zigbuild`）且目标 glibc 比切片
  构建时更旧，请设置 `XYBRID_NATIVES_FORCE_SOURCE=1`。

控制变量：

| 变量 | 作用 |
|---|---|
| `XYBRID_NATIVES_FORCE_SOURCE=1` | 从不下载，始终用 CMake 构建 |
| `CARGO_NET_OFFLINE=true` | 同上。必须作为环境变量导出——cargo 不会把 `--offline` 或 `net.offline` 传递给构建脚本 |
| `XYBRID_NATIVES_CACHE_DIR` | 下载的切片解压到何处 |
| `XYBRID_NATIVES_PREBUILT_DIR` | 链接你自行准备的切片，路径为 `<dir>/<target>/{lib,include}` |
| `XYBRID_NATIVES_PKG` | 从其他 OCI 仓库拉取 |
| `XYBRID_NATIVES_TOKEN` | Bearer token，用于私有镜像 |

### 从本地克隆构建

```bash
git clone https://github.com/xybrid-ai/xybrid.git
cd xybrid
cargo build --release -p xybrid-cli --features platform-macos
# 二进制文件位于 target/release/xybrid
```

## 验证安装

```bash
xybrid --help
```

预期输出：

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

查看可用模型：

```bash
xybrid models list
```

## 快速开始

### 文字转语音 (TTS)

```bash
xybrid run --model kokoro-82m --input-text "Hello world" --output hello.wav
```

### 语音识别 (STT)

```bash
xybrid run --model whisper-tiny-ggml --input-audio recording.wav
```

`whisper-tiny-ggml` 是运行在 whisper.cpp 上的 GGML 模型包，所有平台预设都已内置。
旧的 `whisper-tiny` 对应 SafeTensors 模型包，需要使用 `--features candle` 重新构建才能运行。

### 与LLM对话

```bash
# 交互式对话（消息之间保持模型加载）
xybrid repl --model smollm2-360m --stream

# 单次推理
xybrid run --model smollm2-360m --input-text "What is the capital of France?"
```

### 视觉模型输入

视觉语言模型需要启用 `llm-llamacpp-vision` 编译的版本，以及包含视觉编码器构件的模型Bundle。每个平台预设都已启用 `llm-llamacpp-vision`，因此直接用预设构建即可运行 VLM，无需额外特性：

```bash
cargo build --release -p xybrid-cli --features platform-macos
```

```bash
# 单次视觉对话
xybrid run --model lfm2-vl-450m \
  --input-text "Describe this image" \
  --input-image photo.jpg

# 交互式视觉对话
xybrid repl --model lfm2-vl-450m --stream
/image photo.jpg
What is in this image?
```

### 运行HuggingFace上任意的GGUF

无需注册表条目 — 直接指向 HuggingFace 仓库：

```bash
xybrid run --huggingface "unsloth/SmolLM2-360M-Instruct-GGUF:Q4_K_M" \
  --input-text "Hello!"

# 交互式对话
xybrid repl --huggingface "unsloth/SmolLM2-360M-Instruct-GGUF:Q4_K_M" --stream
```

### 运行本地 GGUF 文件

```bash
xybrid run --model-file ./my-model.gguf --input-text "Hello!"
```

如果文件旁没有 `model_metadata.json`，xybrid 会根据 GGUF 文件头写入一个，上下文最多 4,096 个 token。`run --model-file` 每次运行都会重新生成元数据，因此如需更长的上下文，请调大该文件中的 `context_length`，然后改为运行该目录：`xybrid run --directory . --input-text "Hello!"`。

### 流水线

使用 YAML 文件将多个模型串联起来：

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

## CLI 参考

### 命令

| 命令 | 说明 |
|---------|-------------|
| `xybrid run` | 使用模型、流水线、Bundle 或 GGUF 文件运行推理 |
| `xybrid repl` | 交互式 REPL — 保持模型加载以快速重复推理 |
| `xybrid init` | 通过检查模型目录生成 `model_metadata.json` |
| `xybrid models list` | 列出注册表中的所有模型 |
| `xybrid models search <query>` | 按名称、任务或描述搜索模型 |
| `xybrid models info <id>` | 显示指定模型的详细信息 |
| `xybrid models voices <id>` | 列出 TTS 模型的可用语音 |
| `xybrid fetch --model <id>` | 从注册表预下载模型 |
| `xybrid fetch --huggingface <repo>` | 从 HuggingFace 预下载模型 |
| `xybrid cache list` | 列出已缓存的模型 |
| `xybrid cache status` | 显示缓存大小与统计信息 |
| `xybrid cache clear [id]` | 清除已缓存的模型（全部或指定） |
| `xybrid prepare <file>` | 校验流水线 YAML |
| `xybrid plan <file>` | 显示流水线的执行计划 |
| `xybrid bundle <model>` | 拉取模型并创建 `.xyb` Bundle |
| `xybrid pack <name>` | 将本地模型构件打包为 `.xyb` Bundle |
| `xybrid trace` | 查看并分析历史会话的遥测数据 |

### 全局标志

| 标志 | 说明 |
|------|-------------|
| `-v`、`-vv` | 提升输出详细程度 |
| `-q`、`--quiet` | 抑制输出，仅显示错误 |
| `--api-key` | 用于遥测的平台 API Key（或使用 `XYBRID_API_KEY` 环境变量） |

### `run` 输入源

`run` 命令接受多种输入源（互斥）：

| 标志 | 说明 | 示例 |
|------|-------------|---------|
| `--model <id>` | 注册表模型 | `--model kokoro-82m` |
| `--config <file>` | 流水线 YAML | `--config pipeline.yaml` |
| `--pipeline <name>` | 内置流水线 | `--pipeline hiiipe` |
| `--bundle <file>` | `.xyb` Bundle | `--bundle model.xyb` |
| `--directory <dir>` | 本地模型目录 | `--directory ./my-model/` |
| `--huggingface <repo>` | HuggingFace 仓库 | `--huggingface "org/model:Q4_K_M"` |
| `--model-file <path>` | 本地 GGUF 文件 | `--model-file model.gguf` |

### `run` 选项

| 标志 | 说明 |
|------|-------------|
| `--input-text <text>` | 文本输入（用于 TTS、LLM） |
| `--input-audio <file>` | 音频输入 WAV 文件（用于 ASR） |
| `--input-image <file>` | 视觉语言模型的图像输入；可重复 |
| `--voice <id>` | TTS 语音 ID（如 `af_bella`） |
| `--output <file>` | 输出文件（音频为 .wav，文本为 .txt） |
| `--target <format>` | 目标格式（onnx、coreml、tflite） |
| `--dry-run` | 仅校验，不执行 |
| `--trace` | 启用执行追踪 |
| `--trace-export <file>` | 将追踪数据导出为 JSON（Chrome trace 格式） |

### `repl` 选项

| 标志 | 说明 |
|------|-------------|
| `--model <id>` | 要加载的注册表模型 |
| `--huggingface <repo>` | 要加载的 HuggingFace 模型 |
| `--model-file <path>` | 要加载的本地 GGUF 文件 |
| `--stream` | 生成时流式输出词元（token）（LLM） |
| `--system <prompt>` | 对话的系统提示词 |
| `--voice <id>` | TTS 语音 ID |

## 模型缓存

下载的模型缓存在 `~/.xybrid/cache/`。管理方式：

```bash
xybrid cache status    # 显示缓存大小
xybrid cache list      # 列出已缓存的模型
xybrid cache clear     # 清除全部
xybrid cache clear kokoro-82m  # 清除指定模型
```

## 卸载

**通过脚本安装：**

```bash
bin=$(which xybrid) && rm -f "$bin" "$bin.NOTICE" "$(dirname "$bin")/libonnxruntime.so"
# （可选）删除缓存
rm -rf ~/.xybrid
```

**通过 cargo 安装：**

```bash
cargo uninstall xybrid-cli
rm -rf ~/.xybrid
```

**Windows：**

```powershell
Remove-Item "$env:USERPROFILE\.xybrid" -Recurse -Force
```
