#!/usr/bin/env bash
# godot-smoke.sh
#
# Build the Godot extension (debug) and run the starter's headless smoke
# script against it: `init`, then `load_async` (and `run_async` if the load
# succeeds) on a staged model directory that has metadata and no weights. The
# chain must end with `ok == false` and every task must complete once. Needs
# no network.
#
# Fails when no Godot binary is found, when Godot exits non-zero, when the
# output reports a script or parse error, or when the success line is missing.
#
# Usage: ./tools/scripts/godot-smoke.sh
# Optional env overrides:
#   GODOT_BIN                    Godot 4.5+ executable (default: godot)
#   XYBRID_GODOT_SKIP_BUILD=1    Use the extension already in the addon
set -euo pipefail

GODOT_BIN="${GODOT_BIN:-godot}"
if ! command -v "$GODOT_BIN" >/dev/null 2>&1; then
  echo "godot-smoke: Godot not found at '$GODOT_BIN'; set GODOT_BIN" >&2
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if [[ "${XYBRID_GODOT_SKIP_BUILD:-0}" != "1" ]]; then
  tools/scripts/build-godot.sh debug
fi

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/xybrid-godot-smoke.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
PROJECT="$STAGE/project"
MODEL_DIR="$STAGE/model"

mkdir -p "$PROJECT" "$MODEL_DIR"
cp -R examples/godot/starter/. "$PROJECT/"
# A local checkout may hold an import cache or an older addon copy.
rm -rf "$PROJECT/.godot" "$PROJECT/addons"
mkdir -p "$PROJECT/addons"
cp -R bindings/godot/addons/xybrid "$PROJECT/addons/xybrid"

cat > "$MODEL_DIR/model_metadata.json" <<'EOF'
{
  "model_id": "godot-smoke",
  "version": "1.0",
  "execution_template": {
    "type": "Onnx",
    "model_file": "model.onnx"
  },
  "preprocessing": [],
  "postprocessing": [],
  "files": ["model.onnx"],
  "metadata": {
    "task": "unknown"
  }
}
EOF

# A fresh project learns the extension's classes only after an import.
#
# Godot 4.5.1 and 4.7.2 crash while a headless import that loaded a GDExtension
# shuts down: the extension-doc generation the editor deferred runs after its
# docs are freed. The import has written its caches by then, so the check is
# that the extension was registered, not the exit status.
import_status=0
"$GODOT_BIN" --headless --path "$PROJECT" --import >"$STAGE/import.log" 2>&1 || import_status=$?
if ! grep -qx 'res://addons/xybrid/xybrid.gdextension' "$PROJECT/.godot/extension_list.cfg" 2>/dev/null; then
  cat "$STAGE/import.log"
  echo "godot-smoke: the editor import did not register the extension" >&2
  exit 1
fi
if [[ "$import_status" -ne 0 ]]; then
  echo "godot-smoke: the import registered the extension, then exited with status $import_status while shutting down"
fi

status=0
XYBRID_GODOT_SMOKE_MODEL_DIR="$MODEL_DIR" \
  "$GODOT_BIN" --headless --path "$PROJECT" --script res://scripts/smoke.gd \
  >"$STAGE/smoke.log" 2>&1 || status=$?
cat "$STAGE/smoke.log"

if [[ "$status" -ne 0 ]]; then
  echo "godot-smoke: Godot exited with status $status" >&2
  exit 1
fi
if grep -qE 'SCRIPT ERROR|Parse Error' "$STAGE/smoke.log"; then
  echo "godot-smoke: the output reports a script error" >&2
  exit 1
fi
if ! grep -q 'xybrid godot smoke ok' "$STAGE/smoke.log"; then
  echo "godot-smoke: the success line is missing" >&2
  exit 1
fi
