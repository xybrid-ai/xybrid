#!/usr/bin/env bash
# Exercise the MSVC COFF archive transform and final PE link on a Linux host.
# Use a stub import library so this test needs neither an engine nor a Windows SDK.
set -euo pipefail
export LC_ALL=C
isolate=$1 objcopy=$2 nm=$3 readobj=$4 clang=$5 ar=$6 dlltool=$7 link=$8
shift 8
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
printf '%s\n' "$@" >"$work/api"

compile() {
  "$clang" --target=x86_64-pc-windows-msvc -fms-runtime-lib=dll -fno-builtin \
    -ffunction-sections -x c -c - -o "$work/$1.obj"
}

# A weak runtime alias, duplicate COMDATs, an engine-internal cross-member
# call to memcpy and genuine imports. The host also needs memcpy.
compile runtime <<'EOF'
__declspec(selectany) int count = 1;
__attribute__((weak)) void *memcpy(void *d, const void *s, __SIZE_TYPE__ n) {
  return d;
}
int runtime(void) { return count; }
EOF
{
  cat <<'EOF'
__declspec(selectany) int count = 1;
void *memcpy(void *, const void *, __SIZE_TYPE__);
int runtime(void);
void __chkstk(void);
extern int _fltused;
int zzz_embed_abi_version(void) {
  int x = runtime() + _fltused;
  __chkstk();
  memcpy(&count, &x, sizeof x);
  return count;
}
EOF
  for name in "$@"; do
    if [[ "$name" != zzz_embed_abi_version ]]; then echo "void $name(void) {}"; fi
  done
} | compile api
compile host <<'EOF'
void *memcpy(void *, const void *, __SIZE_TYPE__);
int zzz_embed_abi_version(void);
void __chkstk(void) {}
int _fltused = 0;
__declspec(dllexport) int host(void *d, const void *s, __SIZE_TYPE__ n) {
  memcpy(d, s, n);
  return zzz_embed_abi_version();
}
EOF

"$ar" rcs "$work/raw.lib" "$work/api.obj" "$work/runtime.obj"
"$nm" -g -P "$work/raw.lib" >"$work/raw"
grep -q '^memcpy W ' "$work/raw"
grep -q '^memcpy U ' "$work/raw"
"$isolate" "$objcopy" "$nm" "$readobj" "$work/raw.lib" "$work/api" "$work/isolated.lib"
"$nm" -g -P "$work/isolated.lib" >"$work/isolated"
grep -q '^__chkstk U ' "$work/isolated"
grep -q '^_fltused U ' "$work/isolated"
if grep -q '^memcpy ' "$work/isolated"; then echo 'engine still references public memcpy' >&2; exit 1; fi

printf 'LIBRARY vcruntime140.dll\nEXPORTS\nmemcpy\n' >"$work/crt.def"
"$dlltool" -m i386:x86-64 -d "$work/crt.def" -l "$work/crt.lib"
for kind in raw isolated; do
  "$link" /dll /noentry /nodefaultlib /noimplib "/out:$work/$kind.dll" "$work/host.obj" \
    "/wholearchive:$work/$kind.lib" "$work/crt.lib"
  "$readobj" --coff-imports "$work/$kind.dll" >"$work/$kind.imports"
done
if grep -q 'Symbol: memcpy ' "$work/raw.imports"; then echo 'fixture did not reproduce interposition' >&2; exit 1; fi
grep -q 'Symbol: memcpy ' "$work/isolated.imports"

# Clang represents an optional import as a weak alias to absolute zero.
# Renaming it like the weak memcpy definition would hide a host implementation.
compile optional <<'EOF'
__attribute__((weak)) extern int missing(void);
int call_optional(void) { return missing ? missing() : 0; }
EOF
"$nm" -g -P "$work/optional.obj" >"$work/optional"
grep -q '^missing W ' "$work/optional"
grep -q '^\.weak\.missing\..* A 0 ' "$work/optional"
"$ar" rcs "$work/optional.lib" "$work/api.obj" "$work/runtime.obj" "$work/optional.obj"
if "$isolate" "$objcopy" "$nm" "$readobj" "$work/optional.lib" "$work/api" "$work/bad.lib" 2>"$work/error"; then
  echo "weak import with an absolute fallback accepted" >&2
  exit 1
fi
grep -q 'weak external fallback has no defining section' "$work/error"

# A directive can bind symbols by name outside the COFF symbol table.
compile unsafe <<'EOF'
#pragma comment(linker, "/alternatename:memcpy=other")
int unrelated = 1;
EOF
"$ar" rcs "$work/raw.lib" "$work/unsafe.obj"
if "$isolate" "$objcopy" "$nm" "$readobj" "$work/raw.lib" "$work/api" "$work/bad.lib" 2>"$work/error"; then
  echo "unsafe directive accepted" >&2
  exit 1
fi
grep -q 'linker directive' "$work/error"
echo 'COFF isolation: only the isolated DLL imports memcpy'
