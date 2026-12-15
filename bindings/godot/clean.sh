#!/usr/bin/env bash
# Godot addon: the native extension build-godot.sh stages into the addon.
. "$(dirname "$0")/../../tools/scripts/clean-lib.sh"
clean_paths 'addons/xybrid/bin'
clean_run "$@"
