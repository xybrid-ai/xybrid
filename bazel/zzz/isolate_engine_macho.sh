#!/bin/bash
# Isolates a static Mach-O engine archive: one relocatable object whose only
# external definitions are the engine's C API (see //bazel/zzz:isolate.bzl).
#
#   isolate_engine_macho.sh LD NM LIBTOOL ARCH PLATFORM MIN_OS SDK ENGINE_ARCHIVE API_LIST OUTPUT_ARCHIVE
#
# LD, NM and LIBTOOL are the Apple C++ toolchain's ld (ld64 / ld-prime), nm
# (Apple's LLVM nm) and libtool (apple_support's wrapper around
# `xcrun libtool`). ARCH is the slice's -arch name (arm64). PLATFORM, MIN_OS
# and SDK are ld's -platform_version (ios or ios-simulator, then two versions):
# given -arch alone, ld takes the platform from the environment
# (IPHONEOS_DEPLOYMENT_TARGET names the device) and refuses the simulator's
# objects. API_LIST holds one C symbol name per line, without Mach-O's leading
# underscore.
#
# The ELF path (isolate_engine.sh) prelinks with ld.lld and localizes with
# llvm-objcopy. Neither works for Mach-O: ld64.lld has no -r and llvm-objcopy
# cannot localize Mach-O symbols. Apple's ld does both in one step:
# `ld -r -exported_symbols_list` keeps the listed names external and marks
# every other definition private extern, and a relocatable link (without
# -keep_private_externs) turns private externs into non-external symbols.
#
# Only counts and the API names (public: crates/zzz-sys/src/api.rs declares
# them) are printed. Tool diagnostics can name private engine symbols, so a
# failing tool is reported by name and line count only, unless
# ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS=1: the rule's public_diagnostics, which only
# the self-test's fake engines set.
set -euo pipefail

if [ "$#" -ne 10 ]; then
  echo "usage: isolate_engine_macho.sh LD NM LIBTOOL ARCH PLATFORM MIN_OS SDK ENGINE_ARCHIVE API_LIST OUTPUT_ARCHIVE" >&2
  exit 2
fi
ld=$1 nm=$2 libtool=$3 arch=$4 platform=$5 min_os=$6 sdk=$7 archive=$8 api=$9 output=${10}

work=$(mktemp -d "${TMPDIR:-/tmp}/zzz-isolate.XXXXXX")
trap 'rm -rf "$work"' EXIT

fail() {
  echo "zzz engine isolation (Mach-O): $*" >&2
  exit 1
}

count() {
  wc -l < "$1" | tr -d ' '
}

# run OUTFILE TOOL ARGS...: TOOL's stdout to OUTFILE; on failure, withhold
# its diagnostics (a fake engine's are printed).
run() {
  local into=$1
  shift
  if ! "$@" > "$into" 2> "$work/diagnostics"; then
    if [ "${ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS:-}" = 1 ]; then
      sed -e 's/^/  | /' "$work/diagnostics" >&2
      fail "$(basename "$1") failed (its diagnostics above: a fake engine's)"
    fi
    fail "$(basename "$1") failed; $(count "$work/diagnostics") line(s) of its diagnostics withheld (they can name private engine symbols)"
  fi
}

# symbols OUTFILE FILE NM_FLAGS...: the sorted, unique symbol names of an
# object or a whole archive. -A puts "file: " (an archive member as
# "archive:member: ") before every name; symbol names hold no ": ".
symbols() {
  local into=$1 file=$2
  shift 2
  run "$work/nm.out" "$nm" -A -j "$@" "$file"
  sed -e 's/^.*: //' "$work/nm.out" | LC_ALL=C sort -u > "$into"
}

# C-level names: Mach-O prefixes every C symbol with "_". Assembler-local
# labels (l/L prefixes) and the names ld synthesizes for anonymous sections
# carry none, and they are not stable across a relocatable link.
c_names() {
  grep -E '^_' "$1" > "$2" || true
}

for tool in "$ld" "$nm" "$libtool"; do
  [ -n "$tool" ] && [ -x "$tool" ] \
    || fail "the Apple C++ toolchain must declare ld, nm and libtool; got '$tool'"
done
case "$arch" in
  arm64 | x86_64) ;;
  *) fail "unsupported -arch '$arch'" ;;
esac
case "$platform" in
  ios | ios-simulator) ;;
  *) fail "unsupported platform '$platform' (not an iOS target?)" ;;
esac
for version in "$min_os" "$sdk"; do
  [[ "$version" =~ ^[0-9]+(\.[0-9]+){0,2}$ ]] \
    || fail "-platform_version $platform needs a minimum OS and an SDK version; got '$min_os' '$sdk'"
done
sed -e 's/^/_/' "$api" | LC_ALL=C sort -u > "$work/api"
[ "$(count "$work/api")" -gt 0 ] || fail "the API list is empty"

# What the archive itself imports: names its members reference (undefined)
# that no member defines externally; and every C-level name it defines.
symbols "$work/archive.globals" "$archive" -g --defined-only
symbols "$work/archive.undefined" "$archive" -u
symbols "$work/archive.defined.all" "$archive" --defined-only
LC_ALL=C comm -23 "$work/archive.undefined" "$work/archive.globals" > "$work/archive.imports"
c_names "$work/archive.defined.all" "$work/archive.defined"

# A common (tentative) symbol would stay common through -r: it never becomes
# a private extern, so the final link could merge it with a same-named one
# outside the engine. nm -P prints its type as C.
run "$work/archive.all" "$nm" -A -P "$archive"
commons=$(grep -c -E ': [^ ]+ C( |$)' "$work/archive.all" || true)
[ "$commons" = 0 ] || fail "$commons common symbol(s); build the engine with -fno-common"

# 1. Every member, prelinked, with only the API left external. -force_load
#    takes every member: a relocatable link pulls none by itself. The output
#    keeps MH_SUBSECTIONS_VIA_SYMBOLS, so the final link's -dead_strip still
#    drops engine code nothing reaches, symbol by symbol.
isolated="$work/zzz_embed_isolated.o"
run "$work/ld.out" "$ld" -r -arch "$arch" -platform_version "$platform" "$min_os" "$sdk" \
  -force_load "$archive" -exported_symbols_list "$work/api" -o "$isolated"

# 2. The checks the link relies on. -g -u lists only external undefined
#    symbols, so an import made local (which no linker could resolve) counts
#    as gone.
symbols "$work/globals.after" "$isolated" -g --defined-only
symbols "$work/undefined.after" "$isolated" -g -u
symbols "$work/defined.after.all" "$isolated" --defined-only
c_names "$work/defined.after.all" "$work/defined.after"
missing=$(LC_ALL=C comm -23 "$work/api" "$work/globals.after" | sed -e 's/^_//' | tr '\n' ' ')
[ -z "$missing" ] || fail "the engine does not define its API: ${missing% }"
if ! cmp -s "$work/globals.after" "$work/api"; then
  fail "$(count "$work/globals.after") external definition(s) left; expected exactly the $(count "$work/api") API symbols"
fi
# Whatever the isolated object imports, the archive imported: no definition
# of the engine's may be left undefined (it would bind outside the engine).
# An import that went would be harmless, so this is a subset check.
LC_ALL=C comm -23 "$work/undefined.after" "$work/archive.imports" > "$work/unexpected"
[ ! -s "$work/unexpected" ] \
  || fail "$(count "$work/unexpected") symbol(s) left undefined by ld -r that the archive does not import"
cmp -s "$work/defined.after" "$work/archive.defined" \
  || fail "the set of defined C symbols changed ($(count "$work/archive.defined") before, $(count "$work/defined.after") after)"
run "$work/all.after" "$nm" -P "$isolated"
commons=$(grep -c -E '^[^ ]+ C( |$)' "$work/all.after" || true)
[ "$commons" = 0 ] || fail "$commons common symbol(s) left after the relocatable link"

# 3. One-member archive; -D: zero timestamps, uids and modes.
rm -f "$output"
run "$work/libtool.out" "$libtool" -static -D -o "$output" "$isolated"

echo "zzz engine isolation (Mach-O, $arch, $platform $min_os): $(count "$work/api") API symbol(s) kept external," \
  "$(( $(count "$work/archive.globals") - $(count "$work/api") )) other external definition(s) made local," \
  "$(count "$work/undefined.after") undefined import(s)"
