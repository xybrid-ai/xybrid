#!/usr/bin/env bash
# Both release paths have already checked the archive, its native pins and
# Maven Central. Stage just that file and leave approval to an npm maintainer.
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(node -p "require('./package.json').version")" = "$VERSION"
archive="$RUNNER_TEMP/xybrid-react-native-$VERSION.tgz"
test -s "$archive"

# Staging requires an existing package. Fail on a registry lookup error.
public="$(NODE_AUTH_TOKEN= npm view @xybrid/react-native versions --json |
  node -p "[].concat(JSON.parse(require('node:fs').readFileSync(0, 'utf8'))).includes(process.env.VERSION)")"
if [[ "$public" == true ]]; then
  echo "::notice::@xybrid/react-native@$VERSION is already on npm."
else
  tag=latest
  case "$VERSION" in *-*) tag=next ;; esac
  if ! npm stage publish "$archive" --ignore-scripts --provenance --access public --tag "$tag"; then
    echo "::error::Staging failed. For E401, ENEEDAUTH or E403 check the @xybrid/react-native trusted publisher for release-publish.yml (stage permission) or renew its stage-only NPM_REACT_NATIVE_TOKEN. See bindings/react-native/RELEASING.md."
    exit 1
  fi
  echo "Approve @xybrid/react-native@$VERSION on npmjs.com with 2FA." >> "$GITHUB_STEP_SUMMARY"
fi
echo "Check the public install with \`gh workflow run verify-react-native-published.yml -f version=$VERSION\`." >> "$GITHUB_STEP_SUMMARY"
