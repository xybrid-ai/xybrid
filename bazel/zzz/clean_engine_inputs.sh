#!/usr/bin/env bash
# Only for disposable CI runners, after copying the final packages out of Bazel.
set -euo pipefail
[[ -d "${RUNNER_TEMP:?}/zzz-inputs" ]] || exit 0

# The isolated archives live under the output base. Wait for its removal
# before running any other tools. The disk cache in .bazelrc is separate.
# Remove it and the original inputs even if Bazel fails to clean up.
trap 'rm -rf "$RUNNER_TEMP"/zzz-* .context/bazel-disk-cache' EXIT
bazelisk clean --expunge
