#!/usr/bin/env bash
# natives-push.sh
#
# Publish one freshly-built llama.cpp native slice to ghcr, tagged by its
# fingerprint. Write-once: if the fingerprint tag already exists it is left
# untouched (never overwrite a published slice — mutable tags are a
# cache-poisoning vector). Run by the publisher workflow only.
#
# Expects the slice already exported by build.rs (XYBRID_NATIVES_EXPORT_DIR),
# i.e. <export>/<target-triple>/{lib,include}.
#
# Usage: natives-push.sh <target-triple> <feature-set> <export-base-dir>
# Requires: oras on PATH, logged in to ghcr with packages:write.
set -euo pipefail

TARGET="${1:?usage: natives-push.sh <target-triple> <feature-set> <export-base-dir>}"
FEATURES="${2:?}"
EXPORT="${3:?}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PKG="${XYBRID_NATIVES_PKG:-ghcr.io/xybrid-ai/llama-natives}"

command -v oras >/dev/null 2>&1 || { echo "natives-push: oras not found" >&2; exit 1; }

FP="$("$ROOT/tools/scripts/natives-fingerprint.sh" "$TARGET" "$FEATURES")"
# `|| true`: the SHA is only a human-readable annotation, so a future reformat
# of the const line should degrade it gracefully rather than abort the publish.
LLAMA_SHA="$(grep -E 'const LLAMA_CPP_COMMIT' "$ROOT/crates/llama-cpp-sys/build.rs" | grep -oE '[0-9a-f]{40}' || true)"
echo "natives-push: target=$TARGET features=$FEATURES fingerprint=$FP"

# Write-once: skip if this fingerprint is already published.
if oras manifest fetch --descriptor "$PKG:$FP" >/dev/null 2>&1; then
  echo "natives-push: $PKG:$FP already published — skip"
  exit 0
fi

SLICE="$EXPORT/$TARGET"
[ -d "$SLICE/include" ] || { echo "natives-push: no headers at $SLICE/include" >&2; exit 1; }

# Never poison the write-once tag with an incomplete slice: every archive the
# target and feature set link, by crates/llama-cpp-sys/native-build.json (the
# definition build.rs resolves too), must be present in lib/ or lib64/ as a
# non-empty static archive. Take the first Python that actually runs: on the
# windows runner `python3` can be a Store alias that only prints a hint.
PYTHON=""
for candidate in python3 python py; do
  if command -v "$candidate" >/dev/null 2>&1 \
      && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 9))' >/dev/null 2>&1; then
    PYTHON="$candidate"
    break
  fi
done
[ -n "$PYTHON" ] || { echo "natives-push: no working Python 3.9+ found" >&2; exit 1; }
"$PYTHON" "$ROOT/tools/scripts/native_build.py" check-slice "$SLICE" "$TARGET" "$FEATURES" || {
  echo "natives-push: refusing to publish incomplete slice $TARGET $FEATURES" >&2
  exit 1
}

# Ship the complete licenses with every published native target, including
# source builds whose install prefix contains only archives and headers.
cp "$ROOT/crates/llama-cpp-sys/NOTICE" "$SLICE/NOTICE"
slice_dirs=(lib include NOTICE)
[ -d "$SLICE/lib64" ] && slice_dirs+=(lib64)

# Everything below runs from INSIDE the slice dir so both tar and oras see
# RELATIVE paths. tar: on the windows runner $SLICE starts with `D:`, which
# GNU tar's -f parses as a remote host ("Cannot connect to D:") — a relative
# archive name sidesteps it. oras: rejects absolute file paths outright, and
# a bare `native.tar.gz` title is exactly what natives-pull.sh expects from
# `oras pull -o <dir>` (it writes <dir>/native.tar.gz).
(
  cd "$SLICE"
  tar -czf native.tar.gz "${slice_dirs[@]}"
  oras push "$PKG:$FP" \
    --artifact-type application/vnd.xybrid.natives.layer.v1+gzip \
    --annotation "org.opencontainers.image.source=https://github.com/xybrid-ai/xybrid" \
    --annotation "dev.xybrid.triple=$TARGET" \
    --annotation "dev.xybrid.features=$FEATURES" \
    --annotation "dev.xybrid.llama-sha=$LLAMA_SHA" \
    "native.tar.gz:application/vnd.xybrid.natives.layer.v1.tar+gzip"
)

echo "natives-push: pushed $PKG:$FP"
