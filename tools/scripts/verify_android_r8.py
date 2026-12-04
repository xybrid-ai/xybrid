#!/usr/bin/env python3
"""Check that a minified consumer APK keeps every Java name the JNI glue resolves.

libxybrid_bolt.so calls back into Java by name: JNI_OnLoad looks up
ai.xybrid.Native and Native.boltffiFutureContinuationCallback(JB)V, a native
error path constructs ai.xybrid.BoltFfiErrorBufferException(byte[]), and every
`external fun` binds to its Java_ai_xybrid_Native_* symbol by name. Nothing in
Java calls the first two, so an app that shrinks with R8 removes them unless
the AAR's keep rules (bindings/kotlin/consumer-rules.pro, shipped as
proguard.txt) say otherwise. JNI_OnLoad then returns JNI_ERR and the SDK cannot
load at all.

The names are read from the generated glue (bindings/kotlin/bazel/jni/jni_glue.c),
not listed here, so a regenerated glue that resolves a new name fails this
check until the keep rules cover it. A lookup form this parser does not know
fails too, rather than going unchecked.

  verify_android_r8.py --dexdump <build-tools>/dexdump --glue jni_glue.c app.apk
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

NATIVE_CLASS = "ai/xybrid/Native"
JNI_PREFIX = "Java_ai_xybrid_Native_"
# Classes the platform provides; R8 never touches them.
PLATFORM_PREFIXES = ("java/", "javax/", "android/", "dalvik/", "kotlin/")
STRING = r'"((?:[^"\\]|\\.)*)"'
CLASS_HELPER = "boltffi_jni_lookup_global_class_with_diagnostic"
STATIC_METHOD_HELPER = "boltffi_jni_lookup_static_method_with_diagnostic"
# Raw JNI calls that resolve a Java name from a string.
JNI_LOOKUPS = ("FindClass", "GetMethodID", "GetStaticMethodID", "GetFieldID",
               "GetStaticFieldID", "RegisterNatives")


@dataclass
class References:
    """Java names the glue resolves at run time."""

    classes: set[str] = field(default_factory=set)
    # (class, method name, JNI descriptor)
    methods: set[tuple[str, str, str]] = field(default_factory=set)
    # Method names of ai.xybrid.Native's `external fun`s.
    natives: set[str] = field(default_factory=set)


def jni_unmangle(mangled: str) -> str:
    """The method name a short-form JNI symbol suffix encodes (JNI spec, "Resolving Native Method Names")."""
    out, index = [], 0
    while index < len(mangled):
        char = mangled[index]
        if char != "_":
            out.append(char)
            index += 1
            continue
        escape = mangled[index + 1:index + 2]
        if escape == "1":
            out.append("_")
            index += 2
        elif escape == "0" and re.fullmatch(r"[0-9a-f]{4}", mangled[index + 2:index + 6]):
            out.append(chr(int(mangled[index + 2:index + 6], 16)))
            index += 6
        elif escape in {"2", "3"}:
            raise ValueError(f"{mangled}: an argument signature in a method name")
        else:
            raise ValueError(f"{mangled}: long-form (overloaded) JNI names are not supported")
    return "".join(out)


def _functions(glue: str) -> list[str]:
    """Top-level C function bodies, split on a closing brace in column 0."""
    return re.split(r"\n}\n", glue)


def _app_class(name: str) -> bool:
    return not name.startswith(PLATFORM_PREFIXES)


def jni_references(glue: str) -> References:
    """Every Java class, method and native entry point the glue resolves by name."""
    refs = References()
    for symbol in re.findall(r"\bJNICALL\s+(" + JNI_PREFIX + r"\w+)\s*\(", glue):
        refs.natives.add(jni_unmangle(symbol[len(JNI_PREFIX):]))
    if not refs.natives:
        raise ValueError("generated JNI source contains no entry points")

    for body in _functions(glue):
        defining = re.search(r"\b(\w+)\s*\([^;{]*\)\s*{", body)
        defining_name = defining.group(1) if defining else ""

        # The generated lookup helpers, called with literal names.
        for match in re.finditer(r"\b(boltffi_jni_lookup_\w+)\s*\(([^;]*)\)", body):
            helper, args = match.group(1), match.group(2)
            if helper == defining_name:
                continue
            literals = re.findall(STRING, args)
            if helper == CLASS_HELPER and len(literals) == 2:
                refs.classes.add(literals[0])
            elif helper == STATIC_METHOD_HELPER and len(literals) == 5:
                cls, name, _, descriptor, _ = literals
                refs.classes.add(cls)
                refs.methods.add((cls, name, descriptor))
            else:
                raise ValueError(f"unrecognized JNI lookup helper {helper}({args.strip()})")

        # Raw JNI lookups with literal names.
        found_classes: list[str] = []
        pending_methods: list[tuple[str, str]] = []
        for match in re.finditer(r"\(\*env\)->(" + "|".join(JNI_LOOKUPS) + r")\s*\(([^;]*)\)", body):
            call, args = match.group(1), match.group(2)
            literals = re.findall(STRING, args)
            if not literals and defining_name in (CLASS_HELPER, STATIC_METHOD_HELPER):
                continue  # inside a known helper: names arrive as parameters
            if call == "FindClass" and len(literals) == 1:
                if _app_class(literals[0]):
                    found_classes.append(literals[0])
            elif call == "GetMethodID" and len(literals) == 2:
                pending_methods.append((literals[0], literals[1]))
            else:
                raise ValueError(f"unrecognized JNI lookup {call}({args.strip()})")
        if pending_methods:
            if len(set(found_classes)) != 1:
                raise ValueError(
                    f"{defining_name or 'a function'}: GetMethodID with "
                    f"{len(set(found_classes))} candidate application classes")
            cls = found_classes[0]
            for name, descriptor in pending_methods:
                refs.methods.add((cls, name, descriptor))
        refs.classes.update(found_classes)

    if NATIVE_CLASS not in refs.classes:
        raise ValueError(f"the glue never resolves {NATIVE_CLASS}; the parser is out of date")
    return refs


@dataclass
class DexMethod:
    name: str
    descriptor: str
    native: bool


def parse_dexdump(text: str) -> dict[str, list[DexMethod]]:
    """Classes (internal names) and their methods from `dexdump` output."""
    classes: dict[str, list[DexMethod]] = {}
    current: list[DexMethod] | None = None
    name: str | None = None
    descriptor: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        cls = re.fullmatch(r"Class descriptor\s*:\s*'L(.+);'", stripped)
        if cls:
            current = classes.setdefault(cls.group(1), [])
            name = descriptor = None
            continue
        if current is None:
            continue
        member = re.fullmatch(r"(name|type|access)\s*:\s*(.*)", stripped)
        if not member:
            continue
        key, value = member.groups()
        if key == "name":
            name, descriptor = value.strip("'"), None
        elif key == "type" and name is not None:
            descriptor = value.strip("'")
        elif key == "access" and name is not None and descriptor is not None:
            # Fields have no parenthesized descriptor; only methods count.
            if descriptor.startswith("("):
                current.append(DexMethod(name, descriptor, "NATIVE" in value.split("(", 1)[-1]))
            name = descriptor = None
    return classes


def verify(refs: References, classes: dict[str, list[DexMethod]]) -> int:
    """Raise unless every referenced name survived; returns the count checked."""
    problems = []
    for cls in sorted(refs.classes):
        if cls not in classes:
            problems.append(f"class {cls.replace('/', '.')} is missing (removed or renamed)")
    for cls, name, descriptor in sorted(refs.methods):
        methods = classes.get(cls)
        if methods is not None and not any(
                m.name == name and m.descriptor == descriptor for m in methods):
            problems.append(f"method {cls.replace('/', '.')}.{name}{descriptor} is missing")
    native = classes.get(NATIVE_CLASS)
    if native is not None:
        kept = {m.name for m in native if m.native}
        missing, renamed = refs.natives - kept, kept - refs.natives
        if missing:
            problems.append(f"{len(missing)} native method(s) missing from "
                            f"{NATIVE_CLASS.replace('/', '.')}, e.g. {sorted(missing)[0]}")
        if renamed:
            problems.append("native methods with no JNI export (renamed?): "
                            + ", ".join(sorted(renamed)))
    if problems:
        raise ValueError("\n".join(problems))
    return len(refs.classes) + len(refs.methods) + len(refs.natives)


def dexdump_apk(dexdump: Path, apk: Path) -> str:
    """dexdump output for every classes*.dex in the APK."""
    with zipfile.ZipFile(apk) as archive, tempfile.TemporaryDirectory() as tmp:
        dex_names = sorted(n for n in archive.namelist()
                           if re.fullmatch(r"classes\d*\.dex", n))
        if not dex_names:
            raise ValueError("no classes*.dex in the APK")
        outputs = []
        for dex_name in dex_names:
            target = Path(tmp) / dex_name
            target.write_bytes(archive.read(dex_name))
            outputs.append(subprocess.run(
                [str(dexdump), str(target)], capture_output=True, text=True, check=True,
            ).stdout)
    return "\n".join(outputs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dexdump", type=Path, required=True)
    parser.add_argument("--glue", type=Path, required=True)
    parser.add_argument("apk", type=Path)
    args = parser.parse_args()
    try:
        refs = jni_references(args.glue.read_text())
        count = verify(refs, parse_dexdump(dexdump_apk(args.dexdump, args.apk)))
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        print(f"error: {args.apk}: {error}", file=sys.stderr)
        print("hint: keep these names in bindings/kotlin/consumer-rules.pro", file=sys.stderr)
        return 1
    print(f"{args.apk}: all {count} JNI-resolved names survived minification "
          f"({len(refs.classes)} classes, {len(refs.methods)} methods, {len(refs.natives)} natives)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
