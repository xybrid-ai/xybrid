#!/usr/bin/env bash
# Godot starter project: the editor's import cache and the addon copied in.
. "$(dirname "$0")/../../../tools/scripts/clean-lib.sh"
clean_paths '.godot' 'addons' 'scripts/*.gd.uid'
clean_run "$@"
