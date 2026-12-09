#!/bin/bash
# The Mach-O isolation self-test's assertions (check.bzl). Everything here is
# a fake engine, so every name may be printed.
#
#   check_macho.sh NM OBJDUMP RAW ISOLATED LIBRARY API LOCAL UNDEFINED COLLECTED IMPORTS REPORT
#
# RAW and ISOLATED are the fake engine's archive before and after
# //bazel/zzz:isolate.bzl (object_format = "macho"); LIBRARY is a dylib linked
# from host.c and ISOLATED for the Apple-silicon iOS simulator. API, LOCAL,
# UNDEFINED, COLLECTED and IMPORTS are files of C names (no Mach-O
# underscore), one per line.
set -euo pipefail

if [ "$#" -ne 11 ]; then
  echo "usage: check_macho.sh NM OBJDUMP RAW ISOLATED LIBRARY API LOCAL UNDEFINED COLLECTED IMPORTS REPORT" >&2
  exit 2
fi
nm=$1 objdump=$2 raw=$3 isolated=$4 library=$5 api=$6 local_names=$7 undefined=$8 collected=$9
imports=${10} report=${11}

work=$(mktemp -d "${TMPDIR:-/tmp}/zzz-selftest.XXXXXX")
trap 'rm -rf "$work"' EXIT
failures=0
fail() {
  echo "zzz isolation self-test (Mach-O): $*" >&2
  failures=$((failures + 1))
}
names() { LC_ALL=C sort -u "$1"; }
joined() { LC_ALL=C sort -u "$1" | paste -sd " " -; }
# -A puts "archive:member: " before every line (as in isolate_engine_macho.sh);
# symbol names hold no ": ".
symbols() { "$nm" -A "$@" | sed -e 's/^.*: //' | LC_ALL=C sort -u; }

symbols -g --defined-only -j "$raw" > "$work/raw.globals"
symbols -u -j "$raw" > "$work/raw.undefined"
symbols -g --defined-only -j "$isolated" > "$work/globals"
symbols -P --defined-only "$isolated" > "$work/defined"
symbols -g -u -j "$isolated" > "$work/undefined"
"$objdump" -h "$isolated" > "$work/sections"
# Darwin format: "(undefined) external _memcpy (from libSystem)" for an
# import, "(__TEXT,__text) external _name" for an exported definition.
"$nm" -m "$library" > "$work/library"

# The fixture must exercise the property: before isolation it exports what
# the engine's runtime does, and its dead member imports what nothing defines.
for name in $(names "$local_names"); do
  grep -qxF "_$name" "$work/raw.globals" || fail "$name is not an external definition of the raw fake engine"
done
for name in $(names "$collected"); do
  grep -qxF "_$name" "$work/raw.undefined" || fail "$name is not an undefined import of the raw fake engine"
done

# Isolated archive: exactly the API external, the rest non-external, imports kept.
sed -e 's/^/_/' "$api" | LC_ALL=C sort -u > "$work/api"
cmp -s "$work/globals" "$work/api" \
  || fail "external definitions are [$(joined "$work/globals")], expected the API [$(joined "$work/api")]"
for name in $(names "$local_names"); do
  grep -qE "^_$name [a-z] " "$work/defined" || fail "$name is not a non-external definition of the isolated engine"
  if grep -qE "^_$name [A-Z] " "$work/defined"; then fail "$name is still an external definition"; fi
done
for name in $(names "$undefined"); do
  grep -qxF "_$name" "$work/undefined" || fail "$name is no longer an undefined import of the isolated engine"
done
# The thread-local, the constructor and unwind information survive the
# relocatable link.
for section in __thread_vars __mod_init_func __compact_unwind; do
  grep -qE "[[:space:]]${section}[[:space:]]" "$work/sections" \
    || fail "the isolated engine lost its $section section"
done

# Linked dylib: libSystem serves memcpy, strlen, expf and write; nothing of
# the engine's runtime is exported.
# (No grep -q at the end of a pipe: with pipefail an early exit can fail it.)
for name in $(names "$imports"); do
  grep -qE "^[[:space:]]+\(undefined\) external _$name \(from libSystem\)\$" "$work/library" \
    || fail "the library does not import $name from libSystem"
done
for name in $(names "$local_names"); do
  # "external" or "weak external"; an import is "(undefined) external".
  exported=$(grep -E "[[:space:]]external _$name( |\$)" "$work/library" | grep -vF '(undefined)' || true)
  [ -z "$exported" ] || fail "the library exports the engine's $name"
done
# Dead stripping dropped the unreferenced member: a kept one would leave its
# import here (or fail the link).
for name in $(names "$collected"); do
  referenced=$(grep -E "[[:space:]]_$name( |\$)" "$work/library" || true)
  [ -z "$referenced" ] \
    || fail "the library references $name: -dead_strip kept the dead member"
done

if [ "$failures" -ne 0 ]; then
  echo "zzz isolation self-test (Mach-O): $failures failure(s)" >&2
  exit 1
fi
{
  echo "raw fake engine: $(wc -l < "$work/raw.globals" | tr -d ' ') external definition(s): $(joined "$work/raw.globals")"
  echo "isolated: $(wc -l < "$work/globals" | tr -d ' ') external definition(s), the API; now non-external: $(joined "$local_names")"
  echo "isolated: still undefined: $(joined "$undefined"); __thread_vars, __mod_init_func and __compact_unwind kept"
  echo "library: imports $(joined "$imports") from libSystem; exports none of the engine's runtime"
  echo "library: dead member dropped (no reference to $(joined "$collected"))"
} > "$report"
cat "$report"
