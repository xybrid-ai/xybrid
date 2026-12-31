#!/usr/bin/env bash
# llvm-objcopy cannot localize COFF symbols. Rename the engine's definitions and
# all references to them in one pass, including references from other members.
# Never print a symbol table, rename map or private tool diagnostic.
set -euo pipefail
export LC_ALL=C
if [ "$#" -ne 6 ]; then
  echo "usage: isolate_engine_coff.sh OBJCOPY NM READOBJ ENGINE_ARCHIVE API_LIST OUTPUT_ARCHIVE" >&2
  exit 2
fi
objcopy=$1 nm=$2 readobj=$3 archive=$4 api=$5 output=$6
umask 077
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fail() { echo "zzz COFF isolation: $*" >&2; exit 1; }

run() {
  local into=$1
  shift
  if ! "$@" >"$into" 2>"$work/diagnostics"; then
    if [ "${ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS:-}" = 1 ]; then
      cat "$work/diagnostics" >&2
    fi
    fail "$(basename "$1") failed"
  fi
}

inspect() {
  local file=$1 label=$2
  # Keep duplicate COMDATs and the type of every external, including W
  # (weak alias) and U (undefined, possibly satisfied by another member).
  run "$work/nm" "$nm" -A -g -P "$file"
  sed 's/^.*: //' "$work/nm" | awk '
    NF != 4 || $1 !~ /^[a-zA-Z0-9_.$?@]+$/ || $2 !~ /^[ABDRSTUW]$/ { exit 1 }
    { print $1, $2, $3, $4 }
  ' | sort >"$work/$label.symbols" || fail "unsupported $label COFF symbol table"

  # Symbol renaming cannot rewrite linker options in .drectve. Accept only
  # the dynamic CRT and system libraries. Check that section associations
  # and weak fallback indices survive the rewrite. An optional import can
  # also look like a weak definition, but its fallback is absolute zero.
  # Only rename aliases backed by real sections. COFF indices count auxiliary
  # records, restart per member and may refer forward in the symbol table.
  run "$work/objects" "$readobj" --coff-directives --symbols "$file"
  awk -v label="$label" '
    function reject(reason) {
      print "zzz COFF isolation: " label " " reason > "/dev/stderr"
      failed = 1
      exit 1
    }
    /^Format:/ { if ($2 != "COFF-x86-64") reject("is not x64 COFF"); members++; slot = 0; print }
    /^Directive\(s\):/ {
      for (i = 2; i <= NF; i++)
        if (tolower($i) !~ /^[-\/]defaultlib:(msvcrt|oldnames|ntdll|kernel32)(\.lib)?$/)
          reject("has an unsupported linker directive")
      print
    }
    $1 == "Section:" && $NF ~ /^\([1-9][0-9]*\)$/ { defined[members, "(" slot ")"] = 1 }
    $1 == "AuxSymbolCount:" { slot += 1 + $2 }
    $1 == "Linked:" { fallback[members, $NF] = 1 }
    $1 == "Search:" { if ($2 != "Alias") reject("has a non-alias weak external"); print }
    $1 == "Linked:" || $1 == "AssocSection:" { print $1, $NF }
    $1 == "Selection:" { print }
    END {
      if (failed) exit 1
      if (!members) reject("has no COFF members")
      for (target in fallback)
        if (!(target in defined)) reject("weak external fallback has no defining section")
    }
  ' "$work/objects" >"$work/$label.layout"
}

inspect "$archive" input
# Use opaque names so a linker diagnostic cannot reveal a private name.
# All copies of a COMDAT and the corresponding undefined references must
# receive the same name. Imports such as __chkstk and _fltused stay untouched.
awk '
  NR == FNR { api[$1] = 0; next }
  $1 ~ /^__xybrid_zzz_private_/ { exit 1 }
  $2 == "U" { next }
  $1 in api { if ($2 != "T") exit 1; api[$1]++; next }
  !seen[$1]++ { print $1, "__xybrid_zzz_private_" ++n }
  END { for (name in api) if (api[name] != 1) exit 1 }
' "$api" "$work/input.symbols" >"$work/map" || fail "invalid API definitions or reserved symbol collision"
[ -s "$work/map" ] || fail "no private definitions found"

run "$work/out" "$objcopy" --redefine-syms="$work/map" "$archive" "$output"
inspect "$output" output
awk '
  NR == FNR { renamed[$1] = $2; next }
  $1 in renamed { $1 = renamed[$1] }
  { print }
' "$work/map" "$work/input.symbols" | sort >"$work/expected"
cmp -s "$work/expected" "$work/output.symbols" || fail "definitions or references differ after renaming"
cmp -s "$work/input.layout" "$work/output.layout" || fail "COMDAT, weak alias or linker directives changed"
echo "zzz COFF isolation: $(wc -l <"$work/map") private names isolated"
