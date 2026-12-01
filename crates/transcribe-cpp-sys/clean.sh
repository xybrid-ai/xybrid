#!/usr/bin/env bash
# Crate-local Cargo output from builds using --target-dir target.
. "$(dirname "$0")/../../tools/scripts/clean-lib.sh"
clean_paths target
clean_run "$@"
