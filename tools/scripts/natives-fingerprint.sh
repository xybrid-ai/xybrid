#!/usr/bin/env bash
# natives-fingerprint.sh
#
# Computes the content fingerprint that identifies one prebuilt llama.cpp
# native slice (a per-target set of static archives + headers). The SAME
# script is run by the publisher (to TAG the upload) and by the consumer
# pre-step (to PULL by tag) so the two can never drift — a single source of
# truth. See .context/natives-prebuilt-plan.md.
#
# The fingerprint MUST change whenever the compiled bytes would change, or a
# consumer could link a stale/ABI-mismatched archive under a matching tag.
# So it folds in, besides the source identity and our own files, the
# toolchain versions that drive codegen (NDK revision on Android, cc/cmake
# elsewhere). Pilot scope: Android + a generic host path; Apple SDK / Windows
# CRT dimensions are deferred (see the plan doc).
#
# Usage: natives-fingerprint.sh <target-triple> <feature-set>
#   <feature-set>: "base" (llm-llamacpp), "vision" (+ mtmd),
#                  "vulkan" (+ GGML_VULKAN), or "vision-vulkan" (both)
# Prints the hex fingerprint to stdout.
set -euo pipefail

TARGET="${1:?usage: natives-fingerprint.sh <target-triple> <feature-set>}"
FEATURES="${2:-base}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SYS="$ROOT/crates/llama-cpp-sys"

# Portable SHA-256: Linux has `sha256sum`, macOS has `shasum`. Hashes a file
# argument, or stdin when called with none.
sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$@" | cut -d' ' -f1
  else
    echo "natives-fingerprint: no sha256sum/shasum found" >&2
    exit 1
  fi
}

# 1. llama.cpp source identity. CI does not init the submodule, so build.rs's
#    clone-at-const is the source of record; key on that pinned commit.
LLAMA_SHA="$(grep -E 'const LLAMA_CPP_COMMIT' "$SYS/build.rs" | grep -oE '[0-9a-f]{40}')"

# 2. First-party inputs that change the compiled objects / link surface:
#    the wrapper, the build script, and the build definition it reads
#    (native-build.json: CMake options, archives, staging) with its reader.
WRAPPER_CPP="$(sha256 "$SYS/wrapper.cpp")"
WRAPPER_H="$(sha256 "$SYS/wrapper.h")"
BUILD_RS="$(sha256 "$SYS/build.rs")"
NATIVE_BUILD="$(sha256 "$SYS/native-build.json")"
NATIVE_BUILD_RS="$(sha256 "$SYS/native_build.rs")"
NOTICE="$(sha256 "$SYS/NOTICE")"

# 3. Toolchain identity — codegen depends on it, so a slice built by a
#    different toolchain must NOT collide on the same fingerprint.
CMAKE_VER="$(cmake --version 2>/dev/null | head -1 || true)"
CC_VER=""
NDK_REV=""
SDK_VER=""   # Apple: xcrun SDK version + active clang banner (codegen ABI)
CRT=""       # Windows: CRT flavor the -sys slice links (MD = dynamic)
DEPLOY=""    # macOS host: MACOSX_DEPLOYMENT_TARGET (min OS the archives link on)
case "$TARGET" in
  *android*)
    NDK="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
    if [ -n "$NDK" ] && [ -f "$NDK/source.properties" ]; then
      NDK_REV="$(grep -E '^Pkg.Revision' "$NDK/source.properties" | cut -d= -f2 | tr -d ' ')"
    fi
    ;;
  *apple-ios-sim*|*apple-ios*|*apple-darwin*)
    # Mirror build.rs generate_bindings SDK selection: iOS sim -> iphonesimulator,
    # iOS device -> iphoneos, macOS -> macosx. The -sim case MUST be checked
    # before the bare ios case (build.rs checks contains("sim") first); reversing
    # them tags a sim slice with the device SDK.
    case "$TARGET" in
      *apple-ios-sim*) sdk="iphonesimulator" ;;
      *apple-ios*)     sdk="iphoneos" ;;
      *)               sdk="macosx" ;;
    esac
    sdk_v="$(xcrun --sdk "$sdk" --show-sdk-version 2>/dev/null || true)"
    clang_v="$(xcrun clang --version 2>/dev/null | head -1 || true)"
    # Leave SDK_VER empty (no sdk= dim) when xcrun is unavailable, rather than a
    # meaningless literal "/". On the real Apple parity path both publisher and
    # consumer run macOS, so this is populated identically on both sides.
    if [ -n "$sdk_v" ] || [ -n "$clang_v" ]; then
      SDK_VER="${sdk_v}/${clang_v}"
    fi
    # macOS host slices are downloaded by developer laptops, so the publisher
    # pins MACOSX_DEPLOYMENT_TARGET rather than inheriting the runner's. Fold
    # it in so changing it publishes a NEW slice instead of shadowing the old
    # one under the same tag. Darwin only: iOS slices are already published and
    # their payload must stay byte-identical.
    case "$TARGET" in
      *apple-darwin*) DEPLOY="${MACOSX_DEPLOYMENT_TARGET:-}" ;;
    esac
    ;;
  *windows-msvc*)
    # The publisher builds xybrid-llama-sys WITHOUT crt-static, so cc-rs + CMake
    # (forced Release on Windows) both emit /MD; the cdylib consumers (Flutter,
    # Unity) are also /MD. Fold the CRT flavor as a literal — cl.exe has no
    # portable --version, and MSVC toolset drift is ABI-tolerant within one CRT.
    # A future /MT consumer would need its own crt=MT dimension + slice.
    CRT="MD"
    ;;
  *)
    # Generic host (linux gnu, etc). Split CC so a wrapper/args form
    # (e.g. "ccache clang") isn't treated as a single executable name.
    read -r -a cc_cmd <<< "${CC:-cc}"
    CC_VER="$({ "${cc_cmd[0]}" --version 2>/dev/null || true; } | head -1)"
    ;;
esac

# 4. Combine with a record separator (0x1f) so no two values can collide by
#    concatenation. Notice changes also produce a new immutable package; the
#    compiled closure is covered by the native pin, wrapper and build.rs hashes.
US=$'\x1f'
SUFFIX=""
[ -n "$SDK_VER" ] && SUFFIX="${US}sdk=${SDK_VER}"
[ -n "$DEPLOY" ] && SUFFIX="${SUFFIX}${US}deploy=${DEPLOY}"
[ -n "$CRT" ] && SUFFIX="${US}crt=${CRT}"
PAYLOAD="v1${US}llama=${LLAMA_SHA}${US}wrapper_cpp=${WRAPPER_CPP}${US}wrapper_h=${WRAPPER_H}${US}build_rs=${BUILD_RS}${US}native_build=${NATIVE_BUILD}${US}native_build_rs=${NATIVE_BUILD_RS}${US}notice=${NOTICE}${US}target=${TARGET}${US}features=${FEATURES}${US}profile=release${US}cmake=${CMAKE_VER}${US}cc=${CC_VER}${US}ndk=${NDK_REV}${SUFFIX}"
printf '%s' "$PAYLOAD" | sha256
