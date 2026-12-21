#!/usr/bin/env bash
# build-godot.sh
#
# Build the xybrid-godot GDExtension for the host and stage it in the addon at
# `bindings/godot/addons/xybrid/bin/<platform>/<profile>/`, with third-party
# notices and the dynamic ONNX Runtime on Linux and Windows.
#
# This is the contributor build: cargo on purpose, like Flutter's dev path.
# The binding has no Bazel target or release artifact yet.
#
# On macOS the library is packaged as `Xybrid Godot.framework` under
# `bin/macos/<profile>/`, built for the host architecture. Name several targets
# in XYBRID_GODOT_MACOS_TARGETS for a universal binary; x86_64-apple-darwin
# does not build today, because ort-download has no prebuilt ONNX Runtime for
# it.
#
# Requires Python 3 to read Cargo's JSON build output.
# Usage: ./tools/scripts/build-godot.sh [debug|release]   (default: release)
# Optional env overrides:
#   XYBRID_GODOT_FEATURES        Cargo features (default: platform-macos on
#                                macOS, platform-desktop elsewhere)
#   XYBRID_GODOT_MACOS_TARGETS   Space-separated macOS target triples
#                                (default: the host's)
#   XYBRID_GODOT_SKIP_CODESIGN=1 Skip ad-hoc signing of the framework
#   XYBRID_GODOT_BUNDLE_VERSION  Framework bundle version (default: 1.0.0)
set -euo pipefail

PROFILE="${1:-release}"
FEATURES="${XYBRID_GODOT_FEATURES:-}"
FRAMEWORK_NAME="Xybrid Godot.framework"
FRAMEWORK_EXECUTABLE="Xybrid Godot"
ADDON_BIN="bindings/godot/addons/xybrid/bin"

case "$PROFILE" in
  debug)
    CARGO_PROFILE_ARGS=()
    PROFILE_DIR="debug"
    ;;
  release)
    CARGO_PROFILE_ARGS=(--release)
    PROFILE_DIR="release"
    ;;
  *)
    echo "usage: $0 [debug|release]" >&2
    exit 2
    ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# Cargo's target directory can contain both targeted and untargeted builds.
# Only stage the cdylib reported by this invocation, even on a cache hit.
# `${arr[@]+...}` keeps an empty array safe under `set -u` on macOS's Bash 3.2.
build_library() {
  cargo build --locked -p xybrid-godot ${CARGO_PROFILE_ARGS[@]+"${CARGO_PROFILE_ARGS[@]}"} \
    --features "$FEATURES" "$@" --message-format=json-render-diagnostics | python3 -c '
import json, ntpath, sys

name = sys.argv[1]
paths = []
for line in sys.stdin.buffer:
    message = json.loads(line)
    if message["reason"] == "compiler-artifact" and message["target"]["name"] == "xybrid_godot":
        # ntpath.basename accepts both Windows and POSIX separators.
        paths.extend(p for p in message["filenames"] if ntpath.basename(p) == name)
if len(paths) != 1:
    sys.exit(f"Expected one {name} from Cargo, found {len(paths)}")
sys.stdout.buffer.write(paths[0].encode("utf-8"))
' "$LIB_NAME"
}

# Keep the MPL source links in sync with Cargo.lock (test_build_godot.py).
# A Vulkan build (XYBRID_LLAMA_CPP_VULKAN=1) links Shaderc, glslang,
# SPIRV-Tools and SPIRV-Headers, whose licenses the llama.cpp NOTICE only
# points at: append llama.cpp's copy of them, so the export list stays the same.
stage_notices() {
  cat NOTICE LICENSE > "$1/xybrid-NOTICE.txt"
  cp bindings/godot/MPL-2.0-NOTICE.txt "$1/"
  if [ "${XYBRID_LLAMA_CPP_VULKAN:-0}" = 1 ]; then
    {
      cat crates/llama-cpp-sys/NOTICE
      printf '\n%s\n%s\n\n' \
        "==============================================================================" \
        "Shaderc, glslang, SPIRV-Tools and SPIRV-Headers (licenses/LICENSE-shaderc in llama.cpp)"
      cat vendor/llama-cpp/licenses/LICENSE-shaderc
    } > "$1/NOTICE"
  else
    cp crates/llama-cpp-sys/NOTICE "$1/"
  fi
}

write_macos_info_plist() {
  local resources_dir="$1"
  local version="${XYBRID_GODOT_BUNDLE_VERSION:-1.0.0}"

  cat > "$resources_dir/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleExecutable</key>
  <string>$FRAMEWORK_EXECUTABLE</string>
  <key>CFBundleIdentifier</key>
  <string>ai.xybrid.godot</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Xybrid Godot</string>
  <key>CFBundlePackageType</key>
  <string>FMWK</string>
  <key>CFBundleShortVersionString</key>
  <string>$version</string>
  <key>CFBundleSupportedPlatforms</key>
  <array>
    <string>MacOSX</string>
  </array>
  <key>CFBundleSignature</key>
  <string>????</string>
  <key>CFBundleVersion</key>
  <string>$version</string>
  <key>LSMinimumSystemVersion</key>
  <string>11.0</string>
</dict>
</plist>
EOF
}

create_macos_framework() {
  local dest_dir="$1"
  shift
  local framework_dir="$dest_dir/$FRAMEWORK_NAME"
  local version_dir="$framework_dir/Versions/A"
  local resources_dir="$version_dir/Resources"
  local binary_path="$version_dir/$FRAMEWORK_EXECUTABLE"

  rm -rf "$framework_dir"
  mkdir -p "$resources_dir"

  ln -s A "$framework_dir/Versions/Current"
  ln -s "Versions/Current/$FRAMEWORK_EXECUTABLE" "$framework_dir/$FRAMEWORK_EXECUTABLE"
  ln -s "Versions/Current/Resources" "$framework_dir/Resources"

  if [[ "$#" -eq 1 ]]; then
    cp "$1" "$binary_path"
  else
    lipo -create "$@" -output "$binary_path"
  fi
  write_macos_info_plist "$resources_dir"
  # Godot exports the framework itself, without the surrounding bin directory.
  stage_notices "$resources_dir"

  install_name_tool -id "@rpath/$FRAMEWORK_NAME/Versions/A/$FRAMEWORK_EXECUTABLE" "$binary_path"

  if [[ "${XYBRID_GODOT_SKIP_CODESIGN:-0}" != "1" ]] && command -v codesign >/dev/null 2>&1; then
    codesign --force --sign - "$framework_dir"
  fi
}

package_macos_framework() {
  local macos_targets="${XYBRID_GODOT_MACOS_TARGETS:-$(rustc -vV | sed -n 's/^host: //p')}"
  local target_libs=()
  local target library

  for target in $macos_targets; do
    library="$(build_library --target "$target")"
    target_libs+=("$library")
  done

  local dest="$ADDON_BIN/macos/$PROFILE_DIR"
  mkdir -p "$dest"
  create_macos_framework "$dest" "${target_libs[@]}"

  echo "packaged $dest/$FRAMEWORK_NAME"
}

case "$(uname -s)" in
  Darwin)
    LIB_NAME="libxybrid_godot.dylib"
    DEFAULT_FEATURES="platform-macos"
    ;;
  Linux)
    PLATFORM="linux"
    LIB_NAME="libxybrid_godot.so"
    DEFAULT_FEATURES="platform-desktop"
    ;;
  MINGW*|MSYS*|CYGWIN*|Windows_NT)
    PLATFORM="windows"
    LIB_NAME="xybrid_godot.dll"
    DEFAULT_FEATURES="platform-desktop"
    ;;
  *)
    echo "unsupported host platform: $(uname -s)" >&2
    exit 2
    ;;
esac

if [[ -z "$FEATURES" ]]; then
  FEATURES="$DEFAULT_FEATURES"
fi

if [[ "$(uname -s)" == "Darwin" ]]; then
  package_macos_framework
  stage_notices "$ADDON_BIN"
  exit 0
fi

LIBRARY="$(build_library)"
if command -v cygpath >/dev/null 2>&1; then
  LIBRARY="$(cygpath -u "$LIBRARY")"
fi

DEST="$ADDON_BIN/$PLATFORM/$PROFILE_DIR"
# Share the pinned NuGet package across profiles in Cargo's actual target
# directory. Only the host runtime and notices belong in the addon.
TARGET_DIR="$(dirname "$(dirname "$LIBRARY")")"
python3 tools/scripts/stage_unity_desktop_ort.py "$PLATFORM" "$DEST" \
  --godot --cache-dir "$TARGET_DIR/xybrid-godot"
cp "$LIBRARY" "$DEST/$LIB_NAME"
stage_notices "$ADDON_BIN"

echo "packaged $DEST/$LIB_NAME"
