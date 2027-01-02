#!/usr/bin/env bash
# Pack once, install the tarball in Expo, and preserve only a tested tarball.
# With no XYBRID_XCFRAMEWORK_PATH, the pod fetches the published release.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$root/bindings/react-native"
sim="${1:?expected the booted simulator UDID}"
dest="${2:?expected an absolute output directory}"
[[ "$dest" == /* ]] || { echo "Use an absolute output directory" >&2; exit 2; }
version="$(node -p "require('./package.json').version")"
if [[ -n "${XYBRID_XCFRAMEWORK_PATH:-}" ]]; then
  scripts/pin-ios-checksum.sh --check "$XYBRID_XCFRAMEWORK_PATH"
fi
npm ci --no-audit --no-fund
npm test
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
archive="$work/xybrid-react-native-$version.tgz"
if [[ -n "${XYBRID_RN_ARCHIVE_DIR:-}" ]]; then
  original="$XYBRID_RN_ARCHIVE_DIR/$(basename "$archive")"
  cp "$original" "$original.sha256" "$work/"
  (cd "$work" && test "$(shasum -a 256 "$(basename "$archive")")" = "$(cat "$archive.sha256")")
else
  npm pack --pack-destination "$work"
  (cd "$work" && shasum -a 256 "$(basename "$archive")" > "$archive.sha256")
fi
node scripts/check-pack.mjs "$archive"
cd consumer-smoke
npm ci --no-audit --no-fund
npm install --no-save --no-audit --no-fund "$archive"
test "$(node -p "require('@xybrid/react-native/package.json').version")" = "$version"
test "$(node -p "require('@xybrid/react-native/package.json').xybrid.iosXcframeworkSha256")" = \
  "$(node -p "require('../package.json').xybrid.iosXcframeworkSha256")"
npx tsc --noEmit
CI=1 npx expo prebuild --platform ios --no-install
(cd ios && pod install)
../scripts/test-consumer-ios.sh "$sim"
(cd "$work" && shasum -a 256 -c "$(basename "$archive").sha256")
mkdir -p "$dest"
mv "$archive" "$archive.sha256" "$dest/"
