#!/usr/bin/env bash
# Build a Linux app using the committed pub.dev package layout.
# Pass --assets for a staged release, or --linux-library to exercise the
# download, offline cache and corruption paths with a temporary signing key.
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
if [[ $# != 2 || ( "$1" != --assets && "$1" != --linux-library ) ]]; then
  echo "Usage: $0 {--assets <directory>|--linux-library <libxybrid_flutter_ffi.so>}" >&2
  exit 2
fi
input="$(realpath "$2")"
work="$(mktemp -d)"
server=
stop_server() {
  if [[ -n "$server" ]]; then
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    server=
  fi
}
cleanup() {
  stop_server
  rm -rf "$work"
}
trap cleanup EXIT

git -C "$repo" archive HEAD bindings/flutter | tar -x -C "$work"
package="$work/bindings/flutter"
if [[ -n "${XYBRID_SPEECH_ANDROID_ZIP:-}" ]]; then
  python3 "$repo/tools/scripts/zzz_release.py" flutter-notices \
    "$XYBRID_SPEECH_ANDROID_ZIP" "$package/NOTICES"
fi
# pub.dev omits the vendored native payloads and the build tool lockfile.
rm -rf "$package/android/src/main/jniLibs" "$package/ios/Frameworks" "$package/rust/target"
rm -f "$package/cargokit/build_tool/pubspec.lock"
rust="$package/rust"
tool="$package/cargokit/build_tool"
version="$(sed -n 's/^version = "\([^"]*\)".*/\1/p' "$rust/Cargo.toml")"
[[ -n "$version" && ! -e "$work/Cargo.toml" && ! -d "$work/crates" ]]
assets="$work/serve/v$version"
mkdir -p "$work/serve"

if [[ "$1" == --linux-library ]]; then
  [[ "$(basename "$input")" == libxybrid_flutter_ffi.so ]]
  mkdir "$assets"
  stage="$work/prebuilt"
  mkdir "$stage"
  # The complete manifest still describes all nine targets. Only Linux is
  # linked in this test, so the remaining slices use small fixture files.
  for name in libxybrid_flutter_ffi.a libxybrid_flutter_ffi.so xybrid_flutter_ffi.dll xybrid_flutter_ffi.dll.lib; do
    printf 'Test asset %s\n' "$name" > "$stage/$name"
  done
  (
    cd "$tool"
    dart pub get
    keys="$(dart run bin/build_tool.dart gen-key)"
    public_key="$(sed -n 's/^Public Key: //p' <<<"$keys")"
    private_key="$(sed -n 's/^Private Key: //p' <<<"$keys")"
    [[ "$public_key" =~ ^[a-f0-9]{64}$ && "$private_key" =~ ^[a-f0-9]{128}$ ]]
    sed -i "s/^  public_key:.*/  public_key: \"$public_key\"/" "$rust/cargokit.yaml"

    linux=x86_64-unknown-linux-gnu
    args=(--target "$linux" --prebuilt-artifact "$linux=$(dirname "$input")")
    for target in aarch64-apple-darwin aarch64-apple-ios aarch64-apple-ios-sim \
      aarch64-linux-android armv7-linux-androideabi i686-linux-android x86_64-linux-android \
      x86_64-pc-windows-msvc; do
      args+=(--target "$target" --prebuilt-artifact "$target=$stage")
    done
    dart run bin/build_tool.dart stage-binaries --manifest-dir "$rust" \
      --output-dir "$assets" "${args[@]}"
    PRIVATE_KEY="$private_key" dart run bin/build_tool.dart sign-manifest \
      --manifest-dir "$rust" --staged-dir "$assets" --commit "$(git -C "$repo" rev-parse HEAD)" \
      --native-inputs-digest "$(python3 "$repo/tools/scripts/flutter_native_inputs.py" HEAD)"
  )
else
  ln -s "$input" "$assets"
fi
# The mirror also serves ONNX Runtime, from the release the plugin names.
ort_release="$(sed -n 's/^  set(release \(v[^)]*\))$/\1/p' "$package/cmake/onnxruntime.cmake")"
python3 "$repo/tools/scripts/stage_unity_desktop_ort.py" linux "$work/ort"
mkdir -p "$work/serve/$ort_release"
mv "$work/ort/libonnxruntime.so" \
  "$work/serve/$ort_release/xybrid-$ort_release-linux-x86_64.libonnxruntime.so"

start_server() {
  rm -f "$work/port"
  python3 - "$work/serve" "$work/port" > "$work/server.log" 2>&1 <<'PY' &
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

root, port_file = sys.argv[1:]
with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=root)) as server:
    Path(port_file).write_text(str(server.server_port))
    server.serve_forever()
PY
  server=$!
  for ((attempt=0; attempt<100; attempt++)); do
    [[ -s "$work/port" ]] && break
    kill -0 "$server" 2>/dev/null || break
    sleep 0.1
  done
  if [[ ! -s "$work/port" ]]; then
    cat "$work/server.log" >&2
    return 1
  fi
  export XYBRID_PRECOMPILED_URL_PREFIX="http://127.0.0.1:$(cat "$work/port")/"
}

app="$work/app"
flutter create --platforms=linux --project-name xybrid_consumer "$app"
python3 - "$app/pubspec.yaml" "$package" <<'PY'
from pathlib import Path
import json
import sys

pubspec, package = Path(sys.argv[1]), sys.argv[2]
anchor = "dependencies:\n  flutter:\n    sdk: flutter\n"
content = pubspec.read_text()
assert anchor in content, "flutter create emitted an unexpected pubspec"
pubspec.write_text(content.replace(
    anchor, f"{anchor}  xybrid_flutter:\n    path: {json.dumps(package)}\n", 1))
PY

export XYBRID_PRECOMPILED_CACHE_DIR="$work/cache"
cd "$app"

check_build() {
  local result="$1" log="$work/build.log" status=0
  flutter build linux --debug --verbose > "$log" 2>&1 || status=$?
  if grep -Fq 'Building xybrid_flutter for' "$log"; then
    cat "$log" >&2
    echo "Cargokit attempted a source build from the packaged layout." >&2
    return 1
  fi
  if [[ "$result" == damaged ]]; then
    if [[ "$status" -ne 0 ]] && grep -Fq 'size or SHA-256 mismatch' "$log"; then
      echo "Packaged Flutter build refused the damaged library."
      return
    fi
  elif [[ "$status" -eq 0 ]] &&
    grep -F "Using precompiled xybrid_flutter for x86_64-unknown-linux-gnu ($result)" "$log" &&
    [[ -s build/linux/x64/debug/bundle/lib/libxybrid_flutter_ffi.so ]]; then
    return
  fi
  cat "$log" >&2
  echo "Unexpected packaged Flutter build outcome (expected $result, status $status)." >&2
  return 1
}

start_server
check_build downloaded

# Use the libraries installed in the app, including their load paths. No
# native build or checkout dependency is available in this consumer.
export XYBRID_FLUTTER_NATIVE_LIBRARY="$app/build/linux/x64/debug/bundle/lib/libxybrid_flutter_ffi.so"
cp "$package"/test/{onnx,speech}_native_test.dart test/
env -u ORT_DYLIB_PATH XYBRID_CI=1 \
  XYBRID_ONNX_MODEL="$repo/integration-tests/fixtures/tts/fake/with_duration" \
  flutter test test/onnx_native_test.dart

if [[ -n "${XYBRID_SPEECH_ANDROID_ZIP:-}" ]]; then
  # Check what Flutter's LicenseRegistry actually ships in the built app.
  python3 - "$package/NOTICES" build/linux/x64/debug/bundle/data/flutter_assets/NOTICES.Z <<'PY'
import gzip
from pathlib import Path
import sys

licenses, app = map(Path, sys.argv[1:])
if licenses.read_bytes() not in gzip.decompress(app.read_bytes()):
    raise SystemExit("The Flutter app is missing the plugin's native licenses")
PY
  python3 "$repo/tools/scripts/zzz_release.py" check-binary "$XYBRID_FLUTTER_NATIVE_LIBRARY"
  XYBRID_CI=1 XYBRID_SPEECH=1 flutter test test/speech_native_test.dart --timeout 10m
fi

if [[ "$1" == --linux-library ]]; then
  stop_server
  flutter clean
  check_build 'shared cache'

  flutter clean
  export XYBRID_PRECOMPILED_CACHE_DIR=
  # Flip a byte without changing the signed size.
  python3 - "$assets/xybrid-flutter-v$version-x86_64-unknown-linux-gnu.so.gz" <<'PY'
import sys
with open(sys.argv[1], "r+b") as library:
    byte = library.read(1)
    library.seek(0)
    library.write(bytes([byte[0] ^ 1]))
PY
  start_server
  check_build damaged
fi
