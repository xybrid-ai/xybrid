#!/usr/bin/env bash
# Test the public Swift package on an arm64 simulator. Pass the candidate zip
# before publication. Without it SwiftPM resolves the published checksum pin.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
dest="$work/bindings/apple"
mkdir -p "$dest/scripts"
cp "$root/Package.swift" "$work/"
cp -R "$root/bindings/apple/Sources" "$root/bindings/apple/Tests" "$dest/"
cp "$root/bindings/apple/scripts/set-natives-mode.sh" "$dest/scripts/"
if [[ -n "${1:-}" ]]; then
  mkdir "$dest/XCFrameworks"
  unzip -q "$1" -d "$dest/XCFrameworks"
  test -f "$dest/XCFrameworks/XybridFFI.xcframework/ios-arm64-simulator/XybridFFI.framework/XybridFFI"
  "$dest/scripts/set-natives-mode.sh" --set-local
else
  "$dest/scripts/set-natives-mode.sh" --set-remote
fi

sim="${2:-}"
if [[ -z "$sim" ]]; then
  sim="$("$root/bindings/apple/scripts/boot-ci-simulator.sh" "Xybrid speech")"
fi
# Each run needs fresh markers. A skipped XCTest also exits successfully.
results="$(mktemp -d "${XYBRID_SPEECH_RESULTS:-$work}/speech.XXXXXX")"
# Resolve the caller's directory before switching to the temporary package.
results="$(CDPATH='' cd -- "$results" && pwd -P)"
cd "$work"
TEST_RUNNER_XYBRID_SPEECH=1 TEST_RUNNER_XYBRID_CI=1 \
  TEST_RUNNER_XYBRID_SPEECH_RESULTS="$results" \
  TEST_RUNNER_XYBRID_KITTEN_DIR="${XYBRID_KITTEN_DIR:-}" \
  xcodebuild test -scheme Xybrid -destination "platform=iOS Simulator,id=$sim" \
    -derivedDataPath "$work/DerivedData" -only-testing:XybridTests/SpeechRuntimeTests \
    -skipPackagePluginValidation CODE_SIGNING_ALLOWED=NO

required=(phonon-batch phonon-stream phonon-cancel)
if [[ -n "${XYBRID_KITTEN_DIR:-}" ]]; then
  required+=(kitten-batch)
else
  echo "::notice::Kitten TTS 2 not run. XYBRID_KITTEN_DIR was not supplied."
fi
for name in "${required[@]}"; do
  if [[ ! -s "$results/$name.txt" || ! -s "$results/$name.wav" ]]; then
    echo "::error::SpeechRuntimeTests did not complete $name" >&2
    exit 1
  fi
  echo "$name: $(cat "$results/$name.txt")"
done
