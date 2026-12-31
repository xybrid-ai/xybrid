#!/usr/bin/env bash
# Only for disposable CI runners, after copying the final packages out of Bazel.
set -euo pipefail
[[ -d "${RUNNER_TEMP:?}/zzz-inputs" ]] || exit 0

# Expunge can wait for an active build after cancellation. Delete the
# staged inputs first, then remove the output base and its isolated archives.
# The trap retries deletion and clears the disk cache even if Bazel fails.
trap 'rm -rf "$RUNNER_TEMP"/zzz-* .context/bazel-disk-cache' EXIT
rm -rf "$RUNNER_TEMP"/zzz-*
bazelisk clean --expunge
