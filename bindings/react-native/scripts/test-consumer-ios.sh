#!/usr/bin/env bash
# The same Expo consumer runs against the packed release candidate and npm.
# Both install the pod first. Only the unpublished candidate needs a local zip.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
sim="${1:?expected a booted simulator UDID}"
cd "$root/bindings/react-native/consumer-smoke/ios"
jsi=../node_modules/expo-modules-jsi/apple/scripts/build-xcframework.sh
if [[ -x "$jsi" ]]; then
  PODS_ROOT="$PWD/Pods" RN_ROOT="$PWD/../node_modules/react-native" \
    PLATFORM_NAME=iphonesimulator "$jsi"
fi
derived="${RUNNER_TEMP:-$PWD/build}/consumer-smoke-derived"
xcodebuild build -workspace consumersmoke.xcworkspace -scheme consumersmoke \
  -configuration Release -sdk iphonesimulator -destination "id=$sim" \
  -derivedDataPath "$derived" CODE_SIGNING_ALLOWED=NO
app="$derived/Build/Products/Release-iphonesimulator/consumersmoke.app"
test -d "$app"
package=../node_modules/@xybrid/react-native
notices="$package/ios/Frameworks/XybridFFI.xcframework/Notices"
args=(--app "$app" --udid "$sim")
# Require notices from 0.24.0 even if the complete folder went missing.
version="$(node -p "require('$package/package.json').version")"
IFS=. read -r major minor _ <<< "$version"
if ((major > 0 || minor >= 24)) || [[ -n "${XYBRID_XCFRAMEWORK_PATH:-}" || -d "$notices/zzz" ]]; then
  args+=(--require-speech)
  test -f "$notices/llama/NOTICE"
  test -d "$notices/zzz"
  test "$(find "$notices/zzz" -type f | wc -l)" -eq 14
  bundle="$(find "$app" -type d -name XybridNotices.bundle)"
  test -n "$bundle"
  diff -r "$notices" "$bundle/Notices"
fi
cd "$root"
python3 tools/scripts/rn_consumer_smoke/run_ios.py "${args[@]}" \
  --model-dir integration-tests/fixtures/models/functiongemma-270m-it \
  --out-dir consumer-smoke-ios --timeout 900
