"""Offline tests for verify_zzz_apple.py, the Apple XCFramework speech gate.

Slice archives are real BSD ar archives, as Xcode's libtool writes them: a
`__.SYMDEF` ranlib table, then object members, every name a `#1/<n>` long
name padded so the contents start 8-byte aligned. A Mach-O member is the arm64 Mach-O magic followed
by the rest of a 64-bit header (filetype MH_OBJECT unless a test says
otherwise) and a JSON symbol spec; a bitcode member starts with LLVM's bitcode
magic. A
fake nm renders them the way Darwin's LLVM nm prints `nm -A -P -g` for a
static archive, including how it treats bitcode: without --no-llvm-bc it reads
the bitcode a Mach-O member embeds (and fails on bitcode newer than its own
LLVM, as Xcode 16.4's does on Rust's compiler_builtins), with it it reads the
Mach-O symbol table and skips a bitcode-only member without a word. The notice
contract is patched with three small fake notices. The Swift package script
runs against a stub xcodebuild. No Xcode required. Python 3.11+ (zzz_pull.py),
standard library only.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import plistlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "verify_zzz_apple_under_test", ROOT / "tools/scripts/verify_zzz_apple.py")
GATE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = GATE
SPEC.loader.exec_module(GATE)

NOTICES = {
    "RUNTIME_TERMS.md": b"runtime terms\n",
    "THIRD_PARTY_NOTICES.md": b"third party\n",
    "LICENSES/Zig-MIT.txt": b"zig mit\n",
}
NOTICE_PINS = {name: hashlib.sha256(data).hexdigest() for name, data in NOTICES.items()}
FRAMEWORK = "XybridFFI.xcframework"
ORT = ROOT / "bindings/kotlin/src/main/assets/xybrid/onnxruntime"
ORT_NOTICES = {name: (ORT / name).read_bytes() for name in ("LICENSE", "ThirdPartyNotices.txt")}
SECRET = "_zzz_private_engine_symbol"
MACHO_ARM64 = b"\xcf\xfa\xed\xfe\x0c\x00\x00\x01"
MACHO_X86_64 = b"\xcf\xfa\xed\xfe\x07\x00\x00\x01"
MH_OBJECT, MH_DYLIB, MH_BUNDLE = 1, 6, 8
BITCODE = b"BC\xc0\xde"
# What Rust's prebuilt std ships for Apple targets: a Mach-O object whose
# __LLVM,__bitcode section holds bitcode from Rust's LLVM.
BUILTINS = "compiler_builtins-5e8a0b3c.compiler_builtins.9f1d-cgu.042.rcgu.o"
NEWER_BITCODE = "Unknown attribute kind (86) (Producer: 'LLVM21.1.3-rust-1.92.0-stable' Reader: 'LLVM 17.0.6')"

FAKE_NM = r'''
import json, sys
args = sys.argv[1:]
flags, rest = args[:-4], args[-4:]
assert rest[:3] == ["-A", "-P", "-g"] and set(flags) <= {"--no-llvm-bc"}, args
object_view = "--no-llvm-bc" in flags
path = rest[3]
data = open(path, "rb").read()
assert data.startswith(b"!<arch>\n"), "not a static archive"
offset, failed = 8, False
while offset < len(data):
    header = data[offset:offset + 60]
    size = int(header[48:58])
    body = data[offset + 60:offset + 60 + size]
    offset += 60 + size + (size & 1)
    name = header[:16].rstrip(b" ")
    if name.startswith(b"#1/"):
        length = int(name[3:])
        name, body = body[:length].rstrip(b"\0"), body[length:]
    member = name.decode()
    if member.startswith("__.SYMDEF"):
        continue
    if body.startswith(b"\xcf\xfa\xed\xfe"):
        spec = json.loads(body[32:].split(b"\n", 1)[0])
    elif body.startswith(b"BC\xc0\xde"):
        if object_view:
            continue  # --no-llvm-bc: a bitcode-only member is skipped silently
        spec = {"symbols": [], "bitcode": json.loads(body[4:].split(b"\n", 1)[0])}
    else:
        sys.stderr.write("%s(%s): The file was not recognized as a valid object file\n" % (path, member))
        failed = True
        continue
    if spec.get("stderr"):
        sys.stderr.write(spec["stderr"].replace("{path}", path))
        failed = True
    symbols = spec["symbols"]
    if spec.get("bitcode") and not object_view:
        if spec["bitcode"].get("newer"):
            sys.stderr.write("%s(%s): %s\n" % (path, member, spec["bitcode"]["newer"]))
            failed = True
            continue
        symbols = spec["bitcode"]["symbols"]
    for name, kind in symbols:
        if kind.isupper():
            print("%s[%s]: %s %s 0 0" % (path, member, name, kind))
    for line in spec.get("extra_lines", []):
        print(line.replace("{path}", path))
sys.exit(1 if failed else 0)
'''


def ar_archive(members, symdef="__.SYMDEF"):
    """A BSD ar archive as Xcode's libtool writes it: members -> {name: bytes}.
    Every name is a "#1/<n>" long name, NUL-padded before the contents so they
    start 8-byte aligned (the real slices' first member is "#1/20" __.SYMDEF)."""
    entries = ([(symdef, b"\0" * 8)] if symdef else []) + list(members.items())
    out = bytearray(b"!<arch>\n")
    for name, body in entries:
        raw = name.encode()
        length = len(raw) + 1 + (-(len(out) + 60 + len(raw) + 1) % 8)
        body = raw.ljust(length, b"\0") + body
        out += (f"#1/{length}".encode().ljust(16) + b"0".ljust(12) + b"0".ljust(6) + b"0".ljust(6)
                + b"100644".ljust(8) + str(len(body)).encode().ljust(10) + b"`\n")
        out += body + (b"\n" if len(body) & 1 else b"")
    return bytes(out)


def macho(symbols, cpu=MACHO_ARM64, filetype=MH_OBJECT, **spec):
    """A Mach-O member: a 32-byte header, then [(name, nm type)] plus fake-nm
    controls (stderr, extra_lines, bitcode)."""
    header = cpu + (0).to_bytes(4, "little") + filetype.to_bytes(4, "little") + bytes(16)
    return header + json.dumps(dict(symbols=symbols, **spec)).encode() + b"\n"


def bitcode(symbols):
    """A bitcode-only member (-flto): nm --no-llvm-bc never reads it."""
    return BITCODE + json.dumps(dict(symbols=symbols)).encode() + b"\n"


def library(members, marker=False):
    """A slice archive: members -> {name: member bytes}; the first one carries
    the tts-zzz runtime's message when marker is set."""
    members = dict(members)
    if marker:
        first = next(iter(members))
        members[first] += GATE.MARKER + b": reason\n"
    return ar_archive(members)


def xybrid_member(engine=False, **spec):
    """xybrid's own code: calls libc and, with speech, the engine's API."""
    symbols = [(name, "U") for name in GATE.LIBC_CANARY]
    symbols += [("_xybrid_run", "T"), ("_rust_begin_unwind", "T")]
    if engine:
        symbols += [(name, "U") for name in GATE.API]
    return macho(symbols, **spec)


def builtins_member():
    """Rust's compiler_builtins: Mach-O with embedded bitcode an older nm
    cannot parse, whose IR lists internal functions the object keeps local."""
    ir = [("___udivti3", "T"), ("__ZN17compiler_builtins3int4udiv10__udivti317h0123456789abcdefE", "T")]
    return macho([("___udivti3", "T")], bitcode=dict(symbols=ir, newer=NEWER_BITCODE))


def engine_member(*extra):
    """The isolated engine: only the API external, imports undefined."""
    return macho([(name, "T") for name in GATE.API] + [("_write", "U"), ("__tlv_bootstrap", "U")] + list(extra))


def speech_library(members=None, marker=True, **xybrid):
    base = {"xybrid_bolt.o": xybrid_member(engine=True, **xybrid), BUILTINS: builtins_member(),
            "zzz_embed_isolated.o": engine_member()}
    return library(dict(base, **(members or {})), marker=marker)


def plain_library(members=None, marker=False, **xybrid):
    base = {"xybrid_bolt.o": xybrid_member(**xybrid), BUILTINS: builtins_member()}
    return library(dict(base, **(members or {})), marker=marker)


def info_plist():
    return plistlib.dumps({"CFBundlePackageType": "XFWK", "AvailableLibraries": [
        {"LibraryIdentifier": "ios-arm64", "LibraryPath": "XybridFFI.framework",
         "SupportedArchitectures": ["arm64"], "SupportedPlatform": "ios"},
        {"LibraryIdentifier": "ios-arm64-simulator", "LibraryPath": "XybridFFI.framework",
         "SupportedArchitectures": ["arm64"], "SupportedPlatform": "ios", "SupportedPlatformVariant": "simulator"},
    ]})


def write_zip(path, libraries, notices=None, ort_notices=ORT_NOTICES):
    files = {f"{FRAMEWORK}/Info.plist": info_plist(), f"{FRAMEWORK}/Notices/llama/NOTICE": b"llama\n"}
    for name, data in ort_notices.items():
        files[f"{FRAMEWORK}/Notices/onnxruntime/{name}"] = data
    for slice_name in GATE.SLICES:
        base = f"{FRAMEWORK}/{slice_name}/XybridFFI.framework/"
        files[base + "XybridFFI"] = libraries[slice_name]
        files[base + "Info.plist"] = b"<plist/>"
        files[base + "Headers/xybrid-bolt.h"] = b"// header\n"
        files[base + "Modules/module.modulemap"] = b"module XybridFFI {}\n"
    for name, data in (notices or {}).items():
        files[f"{FRAMEWORK}/Notices/zzz/{name}"] = data
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        script = self.tmp / "fake_nm.py"
        script.write_text(FAKE_NM)
        self.nm = self.tmp / "nm"
        self.nm.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{script}" "$@"\n')
        self.nm.chmod(0o755)
        patcher = mock.patch.dict(GATE.PACK.PULL.SCHEMA5_NOTICE_FILES, NOTICE_PINS, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.zip = self.tmp / "XybridFFI.xcframework.zip"

    def gate(self, libraries, speech, notices=None, ort_notices=ORT_NOTICES):
        if not isinstance(libraries, dict):
            libraries = {slice_name: libraries for slice_name in GATE.SLICES}
        write_zip(self.zip, libraries, notices, ort_notices)
        stdout, stderr = io.StringIO(), io.StringIO()
        # Descriptors 1 and 2 too: nm writing to an inherited stream would reach
        # the job log without passing through the gate's messages.
        with tempfile.TemporaryFile() as inherited:
            sys.stdout.flush()
            sys.stderr.flush()
            saved = os.dup(1), os.dup(2)
            os.dup2(inherited.fileno(), 1)
            os.dup2(inherited.fileno(), 2)
            try:
                with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                    code = GATE.main(["xcframework", str(self.zip), "--nm", str(self.nm),
                                      "--speech" if speech else "--no-speech"])
            finally:
                for descriptor, original in zip((1, 2), saved):
                    os.dup2(original, descriptor)
                    os.close(original)
            inherited.seek(0)
            self.assertEqual(b"", inherited.read(), "a tool wrote to the gate's own stdout or stderr")
        output = stdout.getvalue() + stderr.getvalue()
        self.assertNotIn(SECRET, output)
        self.assertNotIn(str(self.tmp), output)
        self.assertNotIn("zzz-apple-gate-", output)  # the private extraction directory
        return code, stdout.getvalue(), stderr.getvalue()

    def assertFails(self, result, message):
        code, _, stderr = result
        self.assertEqual(1, code, stderr)
        self.assertIn(message, stderr)

    def test_speech_xcframework_passes(self):
        code, stdout, stderr = self.gate(speech_library(), speech=True, notices=NOTICES)
        self.assertEqual(0, code, stderr)
        self.assertIn(f"{FRAMEWORK}/Notices/zzz/: 3 notices byte-exact", stdout)
        for slice_name in GATE.SLICES:
            self.assertIn(f"{slice_name}/XybridFFI.framework/XybridFFI: speech engine linked "
                          "(8 API functions, nothing else of it external); libc canary OK", stdout)

    def test_speech_free_xcframework_passes(self):
        code, stdout, stderr = self.gate(plain_library(), speech=False)
        self.assertEqual(0, code, stderr)
        self.assertEqual(2, stdout.count("speech-free; libc canary OK"), stdout)

    def test_both_builds_require_the_two_onnxruntime_texts_byte_for_byte(self):
        for speech in (True, False):
            library = speech_library() if speech else plain_library()
            notices = NOTICES if speech else None
            for name in ORT_NOTICES:
                with self.subTest(speech=speech, name=name):
                    changed = dict(ORT_NOTICES)
                    del changed[name]
                    self.assertFails(self.gate(library, speech, notices, changed), "inventory is missing")
                    changed[name] = b"edited"
                    self.assertFails(self.gate(library, speech, notices, changed),
                                     "ONNX Runtime notice differs from the pinned text")

    def test_speech_requires_every_notice_byte_exact(self):
        self.assertFails(self.gate(speech_library(), speech=True),
                         "XCFramework payload or complete notice inventory is missing")
        changed = dict(NOTICES, **{"RUNTIME_TERMS.md": b"edited\n"})
        self.assertFails(self.gate(speech_library(), speech=True, notices=changed),
                         "packaged notice bytes differ from the immutable schema-5 contract")

    def test_speech_free_carries_no_zzz_notices(self):
        self.assertFails(self.gate(plain_library(), speech=False, notices=NOTICES),
                         "the speech-free XCFramework carries zzz notices")

    def test_speech_needs_the_engine_in_both_slices(self):
        result = self.gate({"ios-arm64": speech_library(), "ios-arm64-simulator": plain_library(marker=True)},
                           speech=True, notices=NOTICES)
        self.assertFails(result, "ios-arm64-simulator/XybridFFI.framework/XybridFFI: the speech engine is not "
                                 "linked (missing zzz_embed_abi_version, zzz_embed_supports_model")

    def test_speech_needs_the_runtime_marker(self):
        self.assertFails(self.gate(speech_library(marker=False), speech=True, notices=NOTICES),
                         "ios-arm64/XybridFFI.framework/XybridFFI: built without the tts-zzz runtime")

    def test_an_unisolated_engine_fails_on_its_runtime(self):
        # The raw archive: its memcpy and expf are external definitions.
        members = {"zzz_embed_isolated.o": engine_member(("_memcpy", "T"), ("_expf", "T"), (SECRET, "T"))}
        self.assertFails(self.gate(speech_library(members), speech=True, notices=NOTICES),
                         "ios-arm64/XybridFFI.framework/XybridFFI: defines expf, memcpy externally, which "
                         "would serve the app instead of libSystem")

    def test_a_private_engine_name_left_external_is_counted_not_named(self):
        members = {"zzz_embed_isolated.o": engine_member(("_zzz_embed_private_internal", "T"))}
        self.assertFails(self.gate(speech_library(members), speech=True, notices=NOTICES),
                         "1 external zzz_embed_* definition(s) beyond the 8 API functions (the engine is not "
                         "isolated)")

    def test_an_api_defined_twice_fails(self):
        members = {"second.o": macho([("_zzz_embed_close", "T")])}
        self.assertFails(self.gate(speech_library(members), speech=True, notices=NOTICES),
                         "zzz_embed_close defined by more than one member")

    def test_speech_free_must_not_name_the_engine(self):
        self.assertFails(self.gate(speech_library(), speech=False),
                         "must ship without speech, but it names the engine's API")
        references = {"xybrid_bolt.o": xybrid_member(engine=True)}
        self.assertFails(self.gate(plain_library(references), speech=False),
                         "must ship without speech, but it names the engine's API")
        self.assertFails(self.gate(plain_library(marker=True), speech=False),
                         "must ship without speech, but it carries the tts-zzz runtime")

    def test_the_canary_control_and_runtime_names(self):
        # An archive that no longer references memcpy: the scan proves nothing.
        members = {"xybrid_bolt.o": macho([(name, "U") for name in GATE.LIBC_CANARY if name != "_memcpy"])}
        self.assertFails(self.gate(plain_library(members), speech=False),
                         "the archive no longer references memcpy; the libc canary would prove nothing")
        # Any member defining a runtime name externally fails, speech or not.
        members = {"other.o": macho([("___stack_chk_fail", "T")])}
        self.assertFails(self.gate(plain_library(members), speech=False),
                         "defines __stack_chk_fail externally")

    # --- reading the archive the way the linker does ------------------------

    def test_nm_reads_the_object_not_its_embedded_bitcode(self):
        # The release-prep failure: Xcode 16.4's llvm-nm reads the bitcode Rust's
        # compiler_builtins objects embed by default, and fails on it. Every
        # passing fixture carries such a member; without --no-llvm-bc the same
        # archives fail.
        self.assertEqual("--no-llvm-bc", GATE.NM_ARGUMENTS[0])
        with mock.patch.object(GATE, "NM_ARGUMENTS", ("-A", "-P", "-g")):
            result = self.gate(plain_library(), speech=False)
            self.assertFails(result, "ios-arm64/XybridFFI.framework/XybridFFI: nm failed on the slice archive "
                                     "(exit 1):\n  | ios-arm64/XybridFFI.framework/XybridFFI"
                                     f"({BUILTINS}): {NEWER_BITCODE}")
            self.assertFails(self.gate(speech_library(), speech=True, notices=NOTICES),
                             "nm failed on the slice archive; its output is withheld")

    def test_a_bitcode_only_member_fails_though_nm_would_skip_it(self):
        # nm --no-llvm-bc lists nothing for it and exits 0, so the memcpy it
        # defines would pass unseen; the member check catches it first.
        members = {"lto_runtime.o": bitcode([("_memcpy", "T"), ("_expf", "T")])}
        self.assertFails(self.gate(plain_library(members), speech=False),
                         "ios-arm64/XybridFFI.framework/XybridFFI: 1 member(s) are not arm64 Mach-O objects "
                         "(LLVM bitcode from -flto?), which nm would skip unread; the first is lto_runtime.o")
        members = {SECRET + ".o": bitcode([("_memcpy", "T")]), "other.o": bitcode([])}
        code, _, stderr = self.gate(speech_library(members), speech=True, notices=NOTICES)
        self.assertEqual(1, code, stderr)
        self.assertTrue(stderr.rstrip().endswith("2 member(s) are not arm64 Mach-O objects (LLVM bitcode from "
                                                 "-flto?), which nm would skip unread"), stderr)

    def test_the_first_foreign_member_is_named_bounded(self):
        members = {"a" * 300 + ".o": bitcode([]), "second.o": bitcode([])}
        code, _, stderr = self.gate(plain_library(members), speech=False)
        self.assertEqual(1, code, stderr)
        self.assertIn("2 member(s) are not arm64 Mach-O objects", stderr)
        self.assertTrue(stderr.rstrip().endswith("; the first is " + "a" * 200), stderr)

    def test_members_of_another_architecture_or_format_fail(self):
        foreign = (macho([("_x86_only", "T")], cpu=MACHO_X86_64), macho([("_dylib", "T")], filetype=MH_DYLIB),
                   macho([("_bundle", "T")], filetype=MH_BUNDLE), macho([])[:31], MACHO_ARM64,
                   b"\x7fELF\x02\x01\x01", b"", b"\xcf\xfa")
        for body in foreign:
            with self.subTest(body=body[:8]):
                members = {"foreign.o": body}
                self.assertFails(self.gate(plain_library(members), speech=False),
                                 "1 member(s) are not arm64 Mach-O objects (LLVM bitcode from -flto?), which nm "
                                 "would skip unread; the first is foreign.o")

    def test_a_ranlib_table_counts_only_first(self):
        # The ranlib tables Darwin's ar and libtool write (cctools' <ar.h> and <mach-o/ranlib.h>).
        for table in ("__.SYMDEF", "__.SYMDEF SORTED", "__.SYMDEF_64", "__.SYMDEF_64 SORTED"):
            with self.subTest(table=table):
                archive = ar_archive({"xybrid_bolt.o": xybrid_member(), BUILTINS: builtins_member()}, symdef=table)
                code, _, stderr = self.gate(archive, speech=False)
                self.assertEqual(0, code, stderr)
        # libtool writes one table, first; anywhere else it is a member like any other.
        archive = ar_archive({"xybrid_bolt.o": xybrid_member(), "__.SYMDEF": b"\0" * 8})
        self.assertFails(self.gate(archive, speech=False),
                         "1 member(s) are not arm64 Mach-O objects (LLVM bitcode from -flto?), which nm "
                         "would skip unread; the first is __.SYMDEF")
        code, _, stderr = self.gate(ar_archive({"xybrid_bolt.o": xybrid_member()}, symdef=None), speech=False)
        self.assertEqual(0, code, stderr)

    def test_a_malformed_archive_fails(self):
        good = plain_library()
        size = good.index(b"`\n") - 10  # the first header's size field
        cases = (
            ("the slice is not a static archive", b"\xca\xfe\xba\xbe" + good[4:]),
            ("the archive has no object members", ar_archive({})),
            ("malformed static archive member header", good + b"short"),
            ("malformed static archive member header", good[:size + 10] + b"`X" + good[size + 12:]),
            ("malformed static archive member size", good[:size] + b"-1".ljust(10) + good[size + 10:]),
            ("truncated static archive member", good[:-40]),
            ("malformed static archive member name", good[:8] + b"#1/1x".ljust(16) + good[24:]),
            ("malformed static archive member name", good[:8] + b"#1/99999999".ljust(16) + good[24:]),
        )
        for message, archive in cases:
            with self.subTest(message=message, archive=archive[:16]):
                self.assertFails(self.gate(archive, speech=False), message)

    # --- what the gate prints when nm fails ----------------------------------

    def test_speech_free_nm_failures_print_its_diagnostics_bounded(self):
        # llvm-nm separates its errors with blank lines, which are dropped.
        noise = "".join(f"{{path}}(member{i}.o): diagnostic {i}{'x' * (i * 50)}\n\n" for i in range(25))
        code, _, stderr = self.gate(plain_library(stderr=noise), speech=False)
        self.assertEqual(1, code, stderr)
        self.assertIn("ios-arm64/XybridFFI.framework/XybridFFI: nm failed on the slice archive (exit 1):\n"
                      "  | ios-arm64/XybridFFI.framework/XybridFFI(member0.o): diagnostic 0\n", stderr)
        self.assertIn("(member19.o): diagnostic 19", stderr)
        self.assertNotIn("diagnostic 20", stderr)
        self.assertIn("  | (5 more line(s))", stderr)
        self.assertTrue(all(len(line) <= GATE.MAX_DIAGNOSTIC_LINE + 4 for line in stderr.splitlines()), stderr)

    def test_speech_free_unparsable_output_is_printed(self):
        self.assertFails(self.gate(plain_library(extra_lines=["{path}: unparsable"]), speech=False),
                         "ios-arm64/XybridFFI.framework/XybridFFI: nm printed a line this gate cannot parse:\n"
                         "  | ios-arm64/XybridFFI.framework/XybridFFI: unparsable")

    def test_speech_nm_failures_and_unparsable_output_withhold_it(self):
        self.assertFails(self.gate(speech_library(stderr=f"nm: error naming {SECRET}\n"), speech=True,
                                   notices=NOTICES),
                         "nm failed on the slice archive; its output is withheld")
        self.assertFails(self.gate(speech_library(extra_lines=[SECRET]), speech=True, notices=NOTICES),
                         "nm printed a line this gate cannot parse; its output is withheld")

    def test_a_speech_free_gate_on_an_engine_withholds_too(self):
        # --no-speech on an archive that links the engine by mistake: its tool
        # output and member names could name private engine symbols.
        self.assertFails(self.gate(speech_library(stderr=f"nm: error naming {SECRET}\n"), speech=False),
                         "nm failed on the slice archive; its output is withheld")
        self.assertFails(self.gate(speech_library(extra_lines=[SECRET]), speech=False),
                         "nm printed a line this gate cannot parse; its output is withheld")
        code, _, stderr = self.gate(speech_library({SECRET + ".o": bitcode([])}), speech=False)
        self.assertEqual(1, code, stderr)
        self.assertTrue(stderr.rstrip().endswith("which nm would skip unread"), stderr)

    def test_speech_withholds_even_without_the_engines_name(self):
        # --speech on an archive whose bytes lack zzz_embed_ (an engine drop that
        # renamed its API): still withheld, whatever names the archive holds.
        self.assertFails(self.gate(plain_library(marker=True, stderr=f"nm: error naming {SECRET}\n"), speech=True,
                                   notices=NOTICES),
                         "nm failed on the slice archive; its output is withheld")
        self.assertFails(self.gate(plain_library(marker=True, extra_lines=[SECRET]), speech=True, notices=NOTICES),
                         "nm printed a line this gate cannot parse; its output is withheld")
        code, _, stderr = self.gate(plain_library({SECRET + ".o": bitcode([])}, marker=True), speech=True,
                                    notices=NOTICES)
        self.assertEqual(1, code, stderr)
        self.assertTrue(stderr.rstrip().endswith("which nm would skip unread"), stderr)

    def test_a_missing_nm_or_zip_fails_cleanly(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = GATE.main(["xcframework", str(self.zip), "--nm", str(self.tmp / "absent"), "--no-speech"])
        self.assertEqual((1, True), (code, "nm not found" in stderr.getvalue()))
        with contextlib.redirect_stderr(stderr):
            code = GATE.main(["xcframework", str(self.tmp / "absent.zip"), "--nm", str(self.nm), "--no-speech"])
        self.assertEqual(1, code)


class ContractTests(unittest.TestCase):
    def test_api_is_isolate_bzl_api_with_underscores(self):
        text = (ROOT / "bazel/zzz/isolate.bzl").read_text()
        body = re.search(r"^ZZZ_EMBED_API = \[(.*?)^\]", text, re.MULTILINE | re.DOTALL).group(1)
        self.assertEqual(sorted("_" + name for name in re.findall(r'"([^"]+)"', body)), sorted(GATE.API))

    def test_canary_is_the_android_gates(self):
        android = importlib.util.spec_from_file_location(
            "verify_zzz_android_for_apple", ROOT / "tools/scripts/verify_zzz_android.py")
        module = importlib.util.module_from_spec(android)
        sys.modules[android.name] = module
        android.loader.exec_module(module)
        self.assertEqual(tuple("_" + name for name in module.LIBC_CANARY), GATE.LIBC_CANARY)
        self.assertEqual(module.MARKER, GATE.MARKER)
        self.assertTrue(set(GATE.LIBC_CANARY) <= GATE.RUNTIME_NAMES)



# --- workflow hygiene: test-zzz-apple.yml (string level; no YAML parser) ------
# The helpers mirror test_verify_zzz_android.py's, which hold the Android
# proof lane to the same security model.

WORKFLOWS = ROOT / ".github/workflows"
SPEECH_TESTS = ROOT / "bindings/apple/Tests/XybridTests/SpeechRuntimeTests.swift"
APPLE_RELEASE_TARGETS = ("aarch64-apple-ios", "aarch64-apple-ios-sim", "aarch64-apple-darwin")
PHONON_MARKERS = ("phonon-batch", "phonon-stream", "phonon-cancel")


def repository_pin(action):
    """The one SHA pin build-apple.yml uses for `action`.

    Read, not written down: Dependabot moves every workflow's pin together,
    and this lane must keep the one the others use. One pin per action there,
    or the reference itself is ambiguous.
    """
    pins = set(re.findall(rf"uses: ({re.escape(action)}@[0-9a-f]{{40}})(?:\s|$)",
                          (WORKFLOWS / "build-apple.yml").read_text()))
    if len(pins) != 1:
        raise AssertionError(f"build-apple.yml pins {action} {len(pins)} ways")
    return pins.pop()


CHECKOUT = repository_pin("actions/checkout")
UPLOAD = repository_pin("actions/upload-artifact")
DELETE = "run: bash bazel/zzz/clean_engine_inputs.sh"
# What compiles or runs the package's code, Apple's simulator tooling or a
# third-party action: none of it may run while the staged inputs exist.
AFTER_DELETION = ("xcodebuild", "set-natives-mode", "boot-ci-simulator", "simctl", "swift build",
                  "swift test", "upload-artifact")


def workflow_text(name):
    return (WORKFLOWS / name).read_text()


def workflow_job(text, job_id):
    lines = text.splitlines()
    start = lines.index(f"  {job_id}:")
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if re.match(r"^  [A-Za-z0-9_-]+:\s*$", lines[index]) or re.match(r"^\S", lines[index]):
            end = index
            break
    return "\n".join(lines[start:end])


def job_header(job_text):
    return job_text.split("\n    steps:\n", 1)[0]


def job_steps(job_text):
    """Each step's text, full-line comments dropped."""
    blocks = []
    for line in job_text.split("\n    steps:\n", 1)[1].splitlines():
        if line.startswith("      - "):
            blocks.append([line])
        elif blocks and not line.lstrip().startswith("#"):
            blocks[-1].append(line)
    return ["\n".join(block) for block in blocks]


def first_step(blocks, *needles):
    return min(i for i, block in enumerate(blocks) if any(needle in block for needle in needles))


def without_comments(text):
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


class WorkflowHygieneTests(unittest.TestCase):
    """test-zzz-apple.yml, the master-only iOS speech proof lane."""

    def setUp(self):
        self.text = workflow_text("test-zzz-apple.yml")
        self.job = workflow_job(self.text, "speech-xcframework")
        self.blocks = job_steps(self.job)
        self.delete = first_step(self.blocks, DELETE)

    def test_names_triggers_and_concurrency(self):
        lines = self.text.splitlines()
        self.assertTrue(lines[0].startswith("# Purpose: "))
        self.assertEqual('name: "CI: zzz Apple XCFramework"', lines[1])
        on = self.text.split("\non:\n", 1)[1].split("\nconcurrency:", 1)[0]
        for absent in ("pull_request", "workflow_call", "schedule", "tags:"):
            self.assertNotIn(absent, on)
        self.assertIn("  push:\n    branches: [master]\n", on)
        self.assertIn("\n  workflow_dispatch:", on)
        # A dispatch may run on release-prep.yml's macos-15; a push on macos-26.
        dispatch = on.split("\n  workflow_dispatch:\n", 1)[1]
        for line in ("    inputs:", "      runner:", "        type: choice",
                     "        options: [macos-26, macos-15]", "        default: macos-26"):
            self.assertIn(line + "\n", dispatch)
        for path in ("crates/zzz-sys/**", "bazel/zzz/**", "BUILD.bazel", "MODULE.bazel", ".bazelrc",
                     "Cargo.lock", "Package.swift", "bindings/apple/**", "crates/xybrid-bolt/**",
                     "bindings/kotlin/BUILD.bazel", "bindings/kotlin/src/main/assets/xybrid/onnxruntime/**",
                     "crates/xybrid-core/src/runtime_adapter/zzz/**", "crates/xybrid-core/BUILD.bazel",
                     "crates/xybrid-sdk/BUILD.bazel", "vendor/llama-cpp", "crates/llama-cpp-sys/**",
                     "tools/scripts/verify_zzz_apple.py", ".github/workflows/test-zzz-apple.yml",
                     "tools/scripts/zzz_release.py", "tools/scripts/check_speech.py",
                     "crates/xybrid-cli/**", "bindings/flutter/rust/**", "vendor/ort-macos/**",
                     # What the build steps run: the llama selects, the simulator ORT rule and helpers.
                     "bazel/ggml/**", "bazel/ort_ios_sim.bzl", "tools/scripts/bazel-output.sh",
                     ".github/actions/bazel-repo-cache/**",
                     # What SpeechRuntimeTests asserts: the registry backend, the speech metadata
                     # and the streamed and cancelled synthesis paths.
                     "crates/xybrid-core/src/features.rs", "crates/xybrid-core/src/execution/tts_stream.rs",
                     "crates/xybrid-sdk/src/model.rs", "crates/xybrid-ffi-facade/**"):
            self.assertIn(f"      - '{path}'\n", on)
            self.assertTrue((ROOT / path.removesuffix("/**")).exists(), path)
        paths = re.findall(r"^      - '([^']+)'$", on, re.MULTILINE)
        self.assertEqual("!**.md", paths[-1], "the markdown exclusion must come last")
        self.assertIn("\nconcurrency:\n  group: test-zzz-apple-${{ github.ref }}-${{ inputs.runner || 'macos-26' }}\n"
                      "  cancel-in-progress: true\n", self.text)
        self.assertIn("\npermissions: read-all\n", self.text)

    def test_one_master_only_job_in_the_engine_environment(self):
        jobs = re.findall(r"^  ([A-Za-z0-9_-]+):\s*$", self.text.split("\njobs:\n", 1)[1], re.MULTILINE)
        self.assertEqual(["speech-xcframework"], jobs)
        head = job_header(self.job)
        for line in ("    name: Speech XCFramework (build, gate, SPM simulator test)",
                     "    if: github.ref == 'refs/heads/master' && github.repository == 'xybrid-ai/xybrid'",
                     "    environment: zzz-engine", "    runs-on: ${{ inputs.runner || 'macos-26' }}",
                     "    timeout-minutes: 120",
                     "      staged: ${{ steps.stage.outputs.staged }}"):
            self.assertIn(line + "\n", head + "\n")
        self.assertEqual(1, self.text.count("environment:"))
        self.assertNotIn("zzz-release", without_comments(self.text))

    def test_one_secret_bearing_step_straight_after_checkout(self):
        blocks = self.blocks
        self.assertIn(f"uses: {CHECKOUT}", blocks[0])
        self.assertIn("persist-credentials: false", blocks[0])
        self.assertIn("submodules: true", blocks[0])
        with_secrets = [i for i, block in enumerate(blocks) if "secrets." in block]
        self.assertEqual([1], with_secrets, "only the staging step, straight after checkout, sees secrets")
        stage = blocks[1]
        self.assertIn("id: stage", stage)
        self.assertIn("if: env.ZZZ_CI_ENABLED == 'true'", stage)
        self.assertEqual(1, stage.count("${{ secrets.ZZZ_GITHUB_TOKEN }}"))
        self.assertEqual(1, stage.count("${{ secrets.ZZZ_RELEASE_REPOSITORY }}"))
        self.assertEqual(2, stage.count("secrets."))
        for needle in ("set -euo pipefail", "umask 077", 'inputs="$RUNNER_TEMP/zzz-inputs"',
                       'mkdir -m 0700 "$inputs"', f"for target in {' '.join(APPLE_RELEASE_TARGETS)}; do",
                       'python3 -I tools/scripts/zzz_pull.py --target "$target"',
                       '--cache-dir "$RUNNER_TEMP/zzz-cache" --dest "$RUNNER_TEMP/zzz-staging"',
                       'if [ -e "$inputs/$target" ] || [ -L "$inputs/$target" ]; then',
                       'mv -- "$slice" "$inputs/$target"',
                       'rm -rf "$RUNNER_TEMP/zzz-cache" "$RUNNER_TEMP/zzz-staging"',
                       'echo "staged=true" >> "$GITHUB_OUTPUT"'):
            self.assertIn(needle, stage)
        self.assertEqual(1, stage.count("zzz_pull.py"))
        # BSD mv has no -T: the existence check stands in for it.
        self.assertNotIn("mv -T", stage)
        self.assertLess(stage.index('if [ -e "$inputs/$target" ]'), stage.index('mv -- "$slice"'))
        for forbidden in ("uses:", "bazelisk", "bazel-repo-cache", "brew", "xcodebuild", "XYBRID_ZZZ_PREBUILT_DIR",
                          "actions/cache"):
            self.assertNotIn(forbidden, stage)
        # Job env: a boolean presence flag only; no other secret in the file.
        head = job_header(self.job)
        self.assertIn("      ZZZ_CI_ENABLED: ${{ secrets.ZZZ_GITHUB_TOKEN != '' }}\n", head)
        self.assertEqual(1, head.count("secrets."))
        self.assertEqual(3, without_comments(self.text).count("secrets."))
        self.assertNotIn("set -x", self.text)

    def test_all_apple_release_slices_verified_without_credentials(self):
        named = set(re.findall(r"\b(?:aarch64|x86_64|armv7|i686)-[a-z0-9_-]+", without_comments(self.text)))
        self.assertEqual(set(APPLE_RELEASE_TARGETS), named)
        verify = first_step(self.blocks, "--verify-only")
        self.assertEqual(3, verify, "verification follows the staging step and the notice")
        block = self.blocks[verify]
        self.assertIn("if: steps.stage.outputs.staged == 'true'", block)
        self.assertIn('test "$(stat -f %Lp "$RUNNER_TEMP/zzz-inputs")" = 700', block)
        self.assertIn(f"for target in {' '.join(APPLE_RELEASE_TARGETS)}; do", block)
        self.assertIn('XYBRID_ZZZ_PREBUILT_DIR="$RUNNER_TEMP/zzz-inputs/$target"', block)
        self.assertIn('python3 -I tools/scripts/zzz_pull.py --target "$target" --verify-only', block)

    def test_without_secrets_everything_but_the_deletion_skips(self):
        notice = first_step(self.blocks, "::notice title=zzz Apple lane skipped")
        self.assertEqual(2, notice)
        self.assertIn("if: env.ZZZ_CI_ENABLED != 'true'", self.blocks[notice])
        for index in range(notice + 1, len(self.blocks)):
            if index != self.delete:
                self.assertIn("if: steps.stage.outputs.staged == 'true'", self.blocks[index])

    def test_only_bazel_and_the_gate_run_while_the_inputs_exist(self):
        blocks, delete = self.blocks, self.delete
        self.assertIn("if: always()", blocks[delete])
        sdk = first_step(blocks, "zzz_release.py build apple")
        self.assertLess(first_step(blocks, "verify_zzz_apple.py xcframework"), sdk)
        self.assertEqual(delete, sdk + 1)
        for block in blocks[1:delete]:
            for used in re.findall(r"uses: (\S+)", block):
                self.assertEqual("./.github/actions/bazel-repo-cache", used, block)
            for needle in AFTER_DELETION:
                self.assertNotIn(needle, block)
        for needle in ("check_speech.py --cli", "test-speech.sh", "upload-artifact"):
            uses = [i for i, block in enumerate(blocks) if needle in block]
            self.assertTrue(uses, needle)
            self.assertTrue(all(i > delete for i in uses), needle)
        self.assertFalse(any("zzz-inputs" in block for block in blocks[delete + 1:]))
        cache = blocks[first_step(blocks, "bazel-repo-cache")]
        self.assertIn("macos-sdk-mirror: ${{ vars.MACOS_SDK_MIRROR }}", cache)

    def test_host_tools_are_build_apples_but_never_installed(self):
        # build-apple.yml installs a missing tool with Homebrew; here formula
        # code would run beside the staged inputs, so a missing tool fails.
        apple = job_steps(workflow_job(workflow_text("build-apple.yml"), "build-xcframework"))
        wanted = re.findall(r"which (\S+) >/dev/null \|\| brew install", apple[first_step(apple, "brew install")])
        self.assertEqual(["cmake", "pkg-config", "xz"], wanted)
        tools = first_step(self.blocks, 'command -v "$tool"')
        block = self.blocks[tools]
        self.assertIn(f"for tool in {' '.join(wanted)}; do", block)
        self.assertIn('if ! command -v "$tool" >/dev/null; then', block)
        self.assertIn("::error", block)
        self.assertIn("exit 1", block)
        self.assertLess(first_step(self.blocks, "--verify-only"), tools)
        self.assertLess(tools, first_step(self.blocks, "bazelisk build"))
        for index, step in enumerate(self.blocks):
            self.assertNotRegex(step, r"\bbrew\b", f"step {index} runs Homebrew")

    def test_builds_both_xcframeworks_and_gates_them(self):
        build = self.blocks[first_step(self.blocks, "bazelisk build")]
        order = [build.index(needle) for needle in (
            "bazelisk build --config=ios --config=rust-lto //bindings/apple:XybridFFI\n",
            "tools/scripts/bazel-output.sh //bindings/apple:XybridFFI --config=ios --config=rust-lto)",
            '"$out/default.zip"',
            'bazelisk build --config=ios --config=rust-lto "${zzz[@]}" //bindings/apple:XybridFFI_zzz\n',
            'tools/scripts/bazel-output.sh //bindings/apple:XybridFFI_zzz --config=ios --config=rust-lto "${zzz[@]}")',
            '"$out/speech.zip"')]
        self.assertEqual(sorted(order), order, "each zip is copied right after its own build")
        for flag in ("--//:tts_zzz=true", '"--repo_env=XYBRID_ZZZ_PREBUILT_DIR=$RUNNER_TEMP/zzz-inputs"',
                     '"--repo_env=XYBRID_ZZZ_PYTHON=$(command -v python3)"', "cp -L"):
            self.assertIn(flag, build)
        self.assertEqual(2, build.count("bazelisk build"))
        # bazel-bin follows the last build: only bazel-output.sh resolves each zip.
        self.assertEqual(2, build.count("cp -L"))
        self.assertNotIn("bazel-bin", build)
        self.assertNotIn("--config=remote", self.text)
        gate = self.blocks[first_step(self.blocks, "verify_zzz_apple.py xcframework")]
        self.assertIn('python3 tools/scripts/verify_zzz_apple.py xcframework "$RUNNER_TEMP/xcframeworks/default.zip" '
                      '\\\n            --nm nm --no-speech', gate)
        self.assertIn('python3 tools/scripts/verify_zzz_apple.py xcframework "$RUNNER_TEMP/xcframeworks/speech.zip" '
                      '\\\n            --nm nm --speech', gate)
        self.assertEqual(2, gate.count("verify_zzz_apple.py"))

    def test_the_simulator_runs_the_speech_xcframework_and_every_phonon_test(self):
        blocks, delete = self.blocks, self.delete
        script = "bindings/apple/scripts/test-speech.sh"
        invocation = first_step(blocks, script)
        self.assertLess(delete, invocation)
        self.assertLess(invocation, first_step(blocks, "upload-artifact@"))
        self.assertIn(f'{script} "$RUNNER_TEMP/xcframeworks/speech.zip"', blocks[invocation])
        self.assertIn("timeout-minutes:", blocks[invocation])
        run = (ROOT / script).read_text()
        for needle in ('unzip -q "$1" -d "$dest/XCFrameworks"', 'set-natives-mode.sh" --set-local',
                       "boot-ci-simulator.sh", "TEST_RUNNER_XYBRID_SPEECH=1", "TEST_RUNNER_XYBRID_CI=1",
                       'TEST_RUNNER_XYBRID_SPEECH_RESULTS="$results"', "TEST_RUNNER_XYBRID_KITTEN_DIR",
                       "xcodebuild test -scheme Xybrid", '-destination "platform=iOS Simulator,id=$sim"',
                       '-derivedDataPath "$work/DerivedData"', "-only-testing:XybridTests/SpeechRuntimeTests",
                       "-skipPackagePluginValidation", "CODE_SIGNING_ALLOWED=NO",
                       f"required=({' '.join(PHONON_MARKERS)})", "required+=(kitten-batch)",
                       'for name in "${required[@]}"', '! -s "$results/$name.txt"', '! -s "$results/$name.wav"',
                       "exit 1", "::notice"):
            self.assertIn(needle, run)

    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "needs a POSIX shell")
    def test_speech_results_stay_relative_to_the_caller(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "speech results"
            results.mkdir()
            xcodebuild = root / "xcodebuild"
            xcodebuild.write_text(
                "#!/bin/sh\nset -eu\n"
                'out="$TEST_RUNNER_XYBRID_SPEECH_RESULTS"\n'
                f'for name in {" ".join(PHONON_MARKERS)}; do\n'
                '  echo samples > "$out/$name.txt"\n'
                '  echo audio > "$out/$name.wav"\n'
                "done\n"
            )
            xcodebuild.chmod(0o755)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", XYBRID_KITTEN_DIR="")
            for setting in (results.name, str(results)):
                with self.subTest(setting=setting):
                    before = set(results.iterdir())
                    run = subprocess.run(
                        ["bash", ROOT / "bindings/apple/scripts/test-speech.sh", "", "simulator"],
                        cwd=root, env=dict(env, XYBRID_SPEECH_RESULTS=setting),
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                    fresh, = set(results.iterdir()) - before
                    self.assertTrue((fresh / "phonon-batch.wav").is_file())

    def test_markers_and_gates_match_speech_runtime_tests(self):
        swift = SPEECH_TESTS.read_text()
        self.assertIn("final class SpeechRuntimeTests: XCTestCase", swift)
        self.assertIn("\nimport Xybrid\n", swift)
        self.assertNotRegex(swift, r"(?m)^\s*@testable", "the installed-package test uses the public API only")
        markers = re.findall(r'try saveResult\(\s*"([a-z-]+)"', swift)
        self.assertEqual(sorted(PHONON_MARKERS + ("kitten-batch",)), sorted(markers))
        for needle in ('environmentValue("XYBRID_SPEECH") == "1"', 'environmentValue("XYBRID_KITTEN_DIR")',
                       'environmentValue("XYBRID_SPEECH_RESULTS")', "throw XCTSkip(", '"phonon-31m-en"',
                       "continueAfterFailure = false"):
            self.assertIn(needle, swift)
        # The marker is the last thing a test writes, after its WAV.
        save = swift[swift.index("private func saveResult("):]
        self.assertLess(save.index('name + ".wav"'), save.index('name + ".txt"'))

    def test_upload_only_on_dispatch_for_a_day(self):
        uploads = [block for block in self.blocks if "upload-artifact" in block]
        self.assertEqual(1, len(uploads))
        upload = uploads[0]
        self.assertIn(f"uses: {UPLOAD}", upload)
        self.assertIn("if: steps.stage.outputs.staged == 'true' && github.event_name == 'workflow_dispatch'", upload)
        for needle in ("retention-days: 1", "compression-level: 0", "if-no-files-found: error"):
            self.assertIn(needle, upload)
        path = upload.split("path:", 1)[1].split("\n", 1)[0].strip()
        self.assertEqual("${{ runner.temp }}/xcframeworks/speech.zip", path)

    def test_actions_are_the_repository_pins(self):
        self.assertEqual({CHECKOUT, UPLOAD, "./.github/actions/bazel-repo-cache"},
                         set(re.findall(r"uses: (\S+)", self.text)))
        for name in ("build-apple.yml", "test-zzz-android.yml"):
            other = workflow_text(name)
            self.assertIn(CHECKOUT, other)
            self.assertIn(UPLOAD, other)

    def test_listed_but_outside_the_pull_request_macos_budget(self):
        spec = importlib.util.spec_from_file_location(
            "gen_workflow_index_for_apple", ROOT / "tools/scripts/gen_workflow_index.py")
        index = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = index
        spec.loader.exec_module(index)
        self.assertIn("test-zzz-apple.yml", index.WORKFLOW_FILES)
        self.assertNotIn("test-zzz-apple.yml", index.PULL_REQUEST_FILES)
        # Not called from ci.yml, so no pull request starts its macOS job.
        self.assertFalse([job for job in index.macos_jobs(WORKFLOWS) if job.startswith("test-zzz-apple.yml")])
        self.assertNotIn("test-zzz-apple.yml", workflow_text("ci.yml"))



class ReleasePrepXcframeworkTests(unittest.TestCase):
    """release-prep.yml's build-xcframework: the shipped XCFramework links speech.

    The same security model as the proof lane above and release-prep's
    build-android (test_verify_zzz_android.py): one secret-bearing step straight
    after checkout that fails closed, no Homebrew or third-party action while
    the staged inputs exist, deletion before the gate, attestation and upload.
    """

    def setUp(self):
        self.text = workflow_text("release-prep.yml")
        self.job = workflow_job(self.text, "build-xcframework")
        self.head = job_header(self.job)
        self.blocks = job_steps(self.job)
        self.delete = first_step(self.blocks, DELETE)

    def test_header_binds_the_release_environment_on_the_release_toolchain(self):
        for line in ("    name: Build XCFramework", "    if: needs.check-release-branch.outputs.dry_run != 'true'",
                     "    needs: [check-release-branch]", "    runs-on: macos-15",
                     "    environment: zzz-release",
                     "      ZZZ_RELEASE_ENABLED: ${{ secrets.ZZZ_GITHUB_TOKEN != '' && "
                     "secrets.ZZZ_RELEASE_REPOSITORY != '' }}"):
            self.assertIn(line + "\n", self.head + "\n")
        for line in ("      id-token: write ", "      attestations: write "):
            self.assertIn(line, self.head)
        # The job env only compares the secrets with '', and holds no other
        # secret: every step, Bazel included, would see it. The job reads them
        # four times in all (two comparisons, the staging step's two), never
        # by index or as a whole.
        comparisons = re.findall(r"secrets\.ZZZ_\w+( != '')?", self.head)
        self.assertEqual([" != ''", " != ''"], comparisons)
        self.assertEqual(2, self.head.count("secrets."))
        self.assertEqual(4, without_comments(self.job).count("secrets."))
        for spelling in ("secrets[", "toJSON(secrets"):
            self.assertNotIn(spelling, self.job)
        self.assertNotIn("zzz-engine", without_comments(self.job))
        # Every step blocks: a failed gate must not reach attestation.
        self.assertNotIn("continue-on-error", self.job)

    def test_one_secret_bearing_step_straight_after_checkout_that_fails_closed(self):
        blocks = self.blocks
        self.assertIn(f"uses: {CHECKOUT}", blocks[0])
        self.assertIn("persist-credentials: false", blocks[0])
        self.assertIn("submodules: true", blocks[0])
        with_secrets = [i for i, block in enumerate(blocks) if "secrets." in block]
        self.assertEqual([1], with_secrets, "only the staging step, straight after checkout, sees secrets")
        stage = blocks[1]
        self.assertEqual(1, stage.count("${{ secrets.ZZZ_GITHUB_TOKEN }}"))
        self.assertEqual(1, stage.count("${{ secrets.ZZZ_RELEASE_REPOSITORY }}"))
        self.assertEqual(2, stage.count("secrets."))
        # Fails closed: no `if:`, an ::error:: and exit when the flag is off.
        self.assertNotIn("        if:", stage)
        guard = stage.index('if [ "$ZZZ_RELEASE_ENABLED" != "true" ]; then')
        self.assertLess(guard, stage.index("::error title=Speech engine unavailable::"))
        self.assertLess(guard, stage.index("zzz_pull.py"))
        for needle in ("set -euo pipefail", "umask 077", 'inputs="$RUNNER_TEMP/zzz-inputs"',
                       'mkdir -m 0700 "$inputs"', f"for target in {' '.join(APPLE_RELEASE_TARGETS)}; do",
                       'python3 -I tools/scripts/zzz_pull.py --target "$target"',
                       '--cache-dir "$RUNNER_TEMP/zzz-cache" --dest "$RUNNER_TEMP/zzz-staging"',
                       'if [ -e "$inputs/$target" ] || [ -L "$inputs/$target" ]; then',
                       'mv -- "$slice" "$inputs/$target"',
                       'rm -rf "$RUNNER_TEMP/zzz-cache" "$RUNNER_TEMP/zzz-staging"'):
            self.assertIn(needle, stage)
        self.assertEqual(1, stage.count("zzz_pull.py"))
        self.assertNotIn("mv -T", stage)
        for forbidden in ("uses:", "bazelisk", "bazel-repo-cache", "brew", "xcodebuild", "XYBRID_ZZZ_PREBUILT_DIR",
                          "actions/cache"):
            self.assertNotIn(forbidden, stage)
        self.assertEqual(2, self.job.count("secrets.ZZZ_GITHUB_TOKEN"))
        self.assertNotIn("set -x", self.job)

    def test_the_three_apple_slices_verified_without_credentials(self):
        named = set(re.findall(r"\b(?:aarch64|x86_64|armv7|i686)-[a-z0-9_-]+", without_comments(self.job)))
        self.assertEqual(set(APPLE_RELEASE_TARGETS), named)
        verify = first_step(self.blocks, "--verify-only")
        self.assertEqual(2, verify, "verification follows the staging step")
        block = self.blocks[verify]
        self.assertIn('test "$(stat -f %Lp "$RUNNER_TEMP/zzz-inputs")" = 700', block)
        self.assertIn(f"for target in {' '.join(APPLE_RELEASE_TARGETS)}; do", block)
        self.assertIn('XYBRID_ZZZ_PREBUILT_DIR="$RUNNER_TEMP/zzz-inputs/$target"', block)
        self.assertIn('python3 -I tools/scripts/zzz_pull.py --target "$target" --verify-only', block)

    def test_host_tools_are_required_never_installed(self):
        tools = first_step(self.blocks, 'command -v "$tool"')
        self.assertIn("for tool in cmake pkg-config xz; do", self.blocks[tools])
        self.assertIn("exit 1", self.blocks[tools])
        self.assertLess(first_step(self.blocks, "--verify-only"), tools)
        self.assertLess(tools, first_step(self.blocks, "bazelisk build"))
        for index, step in enumerate(self.blocks):
            self.assertNotRegex(step, r"\bbrew\b", f"step {index} runs Homebrew")

    def test_builds_the_speech_xcframework_under_the_release_asset_name(self):
        build = self.blocks[first_step(self.blocks, "bazelisk build")]
        for needle in ("--//:tts_zzz=true", '"--repo_env=XYBRID_ZZZ_PREBUILT_DIR=$RUNNER_TEMP/zzz-inputs"',
                       '"--repo_env=XYBRID_ZZZ_PYTHON=$(command -v python3)"',
                       'bazelisk build --config=ios --config=rust-lto "${zzz[@]}" //bindings/apple:XybridFFI_zzz\n',
                       'tools/scripts/bazel-output.sh //bindings/apple:XybridFFI_zzz --config=ios --config=rust-lto '
                       '"${zzz[@]}")',
                       'cp -L "$zip" "dist/XybridFFI-${TAG}.xcframework.zip"'):
            self.assertIn(needle, build)
        self.assertEqual(1, build.count("bazelisk build"))
        # bazel-bin follows the last build; and --config=ios is Mac-local, never RBE.
        code = without_comments(self.job)
        self.assertNotIn("bazel-bin", code)
        self.assertNotIn("--config=remote", code)
        self.assertNotIn("buildbuddy", code.lower())
        # The default target is not what ships any more.
        self.assertIsNone(re.search(r"//bindings/apple:XybridFFI\b(?!_zzz)", without_comments(self.job)))

    def test_only_bazel_runs_while_the_inputs_exist(self):
        blocks, delete = self.blocks, self.delete
        self.assertIn("if: always()", blocks[delete])
        self.assertEqual(delete, first_step(blocks, "bazelisk build") + 1,
                         "the build is the last use of the inputs")
        for block in blocks[1:delete]:
            for used in re.findall(r"uses: (\S+)", block):
                self.assertEqual("./.github/actions/bazel-repo-cache", used, block)
            for needle in AFTER_DELETION + ("verify_zzz_apple.py", "attest-build-provenance"):
                self.assertNotIn(needle, block)
        self.assertFalse(any("zzz-inputs" in block for block in blocks[delete + 1:]))
        cache = blocks[first_step(blocks, "bazel-repo-cache")]
        self.assertIn("macos-sdk-mirror: ${{ vars.MACOS_SDK_MIRROR }}", cache)

    def test_gated_with_speech_then_attested_and_uploaded_briefly(self):
        blocks = self.blocks
        order = [first_step(blocks, needle) for needle in (
            DELETE, "verify_zzz_apple.py xcframework", "attest-build-provenance", "upload-artifact@")]
        self.assertEqual(sorted(set(order)), order)
        gate = blocks[order[1]]
        self.assertIn('python3 tools/scripts/verify_zzz_apple.py xcframework \\\n'
                      '            "dist/XybridFFI-${TAG}.xcframework.zip" --nm nm --speech', gate)
        self.assertNotIn("--no-speech", self.text)
        self.assertIn("subject-path: dist/XybridFFI-${{ needs.check-release-branch.outputs.tag }}.xcframework.zip",
                      blocks[order[2]])
        # Only the gated zip and the checked SDK payloads may leave the runner.
        # The Bazel disk cache holds a private isolated archive.
        verify = first_step(blocks, "zzz_release.py verify apple")
        self.assertLess(order[1], verify)
        self.assertLess(verify, order[2])
        self.assertEqual([order[3], order[3] + 1],
                         [i for i, block in enumerate(blocks) if "upload-artifact@" in block])
        for needle in (f"uses: {UPLOAD}", "name: sdks-apple", "path: ${{ runner.temp }}/sdks-apple/",
                       "if-no-files-found: error", "retention-days: 3"):
            self.assertIn(needle, blocks[order[3] + 1])
        upload = blocks[order[3]]
        self.assertIn(f"uses: {UPLOAD}", upload)
        for needle in ("name: xcframework", "path: dist/XybridFFI-*.xcframework.zip",
                       "if-no-files-found: error", "retention-days: 3"):
            self.assertIn(needle, upload)
        # The checksum job pins exactly this artifact.
        patch = job_steps(workflow_job(self.text, "patch-spm-checksum"))
        self.assertIn("name: xcframework", patch[first_step(patch, "actions/download-artifact@")])

    def test_the_draft_refuses_to_exist_without_the_short_lived_zip(self):
        # The artifact expires after three days and the draft's download skips
        # an expired one without failing.
        draft = workflow_job(self.text, "create-draft-release")
        create = job_steps(draft)[first_step(job_steps(draft), "gh release create")]
        check = create.index('for zip in "xybrid-android-${TAG}.zip" "XybridFFI-${TAG}.xcframework.zip"; do\n'
                             '            if [ ! -f "artifacts/$zip" ]; then\n')
        self.assertLess(check, create.index("exit 1"))
        self.assertLess(check, create.index("gh release create"))


class BazelRepoCacheActionTests(unittest.TestCase):
    """The one repository action that runs beside the staged engine inputs.

    release-prep's build-xcframework and build-android and the proof lanes run
    .github/actions/bazel-repo-cache while the private slices sit on the runner.
    Other lanes share it, so an edit made for them changes what runs there.
    """

    def setUp(self):
        self.text = (ROOT / ".github/actions/bazel-repo-cache/action.yml").read_text(encoding="utf-8")
        self.code = without_comments(self.text)

    def test_only_the_pinned_cache_action_runs_inside_it(self):
        used = set(re.findall(r"uses: (\S+)", self.code))
        self.assertEqual({"actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9"}, used)

    def test_it_installs_nothing_and_reads_no_secret(self):
        self.assertNotRegex(self.code, r"\bbrew\b")
        # A downloaded script piped into a shell (`| shasum` is fine).
        self.assertNotRegex(self.code, r"\|\s*(?:sudo\s+)?(?:ba|z)?sh\b")
        for needle in ("secrets", "pip install", "npm install", "gem install"):
            self.assertNotIn(needle, self.code)

    def test_it_caches_no_engine_path(self):
        cached = re.findall(r"^\s+path: (.+)$", self.code, re.M)
        self.assertTrue(cached)
        for path in cached:
            for needle in ("zzz", "RUNNER_TEMP", "bazel-disk-cache", "bazel-out"):
                self.assertNotIn(needle, path)


if __name__ == "__main__":
    unittest.main()
