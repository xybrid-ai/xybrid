#!/usr/bin/env python3
"""Release gate for the Apple XCFramework zip: speech engine, isolation, notices.

    verify_zzz_apple.py xcframework ZIP --nm NM (--speech | --no-speech)

ZIP is XybridFFI.xcframework.zip as Bazel builds it (//bindings/apple:XybridFFI
or :XybridFFI_zzz) and the release publishes it. NM is an nm that reads Mach-O
archives: Xcode's (`nm`, LLVM's) on a Mac, `llvm-nm` anywhere else.

Every check runs on both slices (ios-arm64, ios-arm64-simulator), on
XybridFFI.framework/XybridFFI, the static archive an app links:

  --speech     The engine is linked and isolated:
               - its C API (the eight zzz_embed_* functions of
                 crates/zzz-sys/src/api.rs) is defined externally exactly
                 once, and no other zzz_embed_* name is external;
               - the "zzz engine unavailable" message is compiled in (the
                 tts-zzz feature's runtime);
               - the fourteen schema-5 notices sit byte-exact at
                 XybridFFI.xcframework/Notices/zzz/ (pack_zzz_notices.py).
  --no-speech  No zzz_embed_* definition or reference, no message, no notices.

Both modes also run the libc canary. The engine's bundled runtime defines
memcpy, strlen, expf, __stack_chk_fail and more; an XCFramework is a static
framework, so an external copy in the archive would serve the customer's whole
app instead of libSystem's. No member may define any of RUNTIME_NAMES
externally, and the archive must still reference the LIBC_CANARY names (the
control: xybrid's own code calls them, so an empty or unread scan fails).

Messages print only counts, slice names, the public API and the canary names:
nm output can name private engine symbols. Standard library only; Python 3.11+
(it loads crates/zzz-sys/zzz_pull.py through pack_zzz_notices.py).
"""

import argparse
import contextlib
import importlib.util
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Set, Tuple

ROOT = Path(os.path.abspath(__file__)).parents[2]


def _sibling(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PACK = _sibling("xybrid_zzz_apple_notices", ROOT / "bindings/apple/pack_zzz_notices.py")

SLICES = ("ios-arm64", "ios-arm64-simulator")
LIBRARY = "XybridFFI.framework/XybridFFI"
MARKER = b"zzz engine unavailable"
ENGINE_PREFIX = "_zzz_embed_"
# The engine's C API with Mach-O's leading underscore. bazel/zzz/isolate.bzl's
# ZZZ_EMBED_API holds the same names (test_verify_zzz_apple.py keeps them equal).
API = tuple("_zzz_embed_" + name for name in (
    "abi_version", "supports_model", "default_options", "open", "open_kitten",
    "synthesize", "cancel", "close",
))
# Names xybrid's own Rust and C code calls, so the archive references each
# (undefined) whether or not it links speech: the scan's control.
LIBC_CANARY = ("_memcpy", "_memset", "_memcmp", "_strlen", "___stack_chk_fail")
# Routines the engine's bundled runtime defines (the Android proof lane saw
# each as a GLOBAL or WEAK definition in the engine archive). Libsystem
# serves them to an app; no member of the XCFramework may define one
# externally.
RUNTIME_NAMES = frozenset(LIBC_CANARY + (
    "_memmove", "_cos", "_cosf", "_exp", "_expf", "_log", "_log10", "_log2", "_logf",
    "_sincos", "_sincosf",
))
# Every member of an archive, in Darwin nm's portable (-P) format with -A:
# "<archive>[<member>]: <name> <type> [<value> [<size>]]".
_NM_LINE = re.compile(r"^.*?: (\S+) ([A-Za-z?-])(?: \S+)*$")
MAX_LIBRARY = 1024 * 1024 * 1024
CHUNK = 1024 * 1024


class GateError(ValueError):
    """A fixed message, safe for public logs."""


def require(condition: object, message: str) -> None:
    if not condition:
        raise GateError(message)


@contextlib.contextmanager
def private_directory() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="zzz-apple-gate-"))
    try:
        os.chmod(path, 0o700)
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def symbols(nm: str, library: Path) -> Tuple[Dict[str, int], Set[str]]:
    """External definitions (name -> how many members define it) and the
    undefined names of a static archive."""
    try:
        result = subprocess.run([nm, "-A", "-P", "-g", str(library)], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, check=False)
    except OSError:
        raise GateError("nm could not run") from None
    require(result.returncode == 0, "nm failed on the slice archive; its output is withheld")
    defined: Dict[str, int] = {}
    undefined: Set[str] = set()
    for raw in result.stdout.decode("utf-8", "replace").splitlines():
        line = raw.rstrip()
        if not line or line.endswith(":"):
            continue
        match = _NM_LINE.match(line)
        require(match, "nm printed a line this gate cannot parse; its output is withheld")
        name, kind = match.groups()
        if kind in ("U", "u"):
            undefined.add(name)
        elif kind.isupper() or kind in ("V", "W"):
            defined[name] = defined.get(name, 0) + 1
    return defined, undefined


def check_library(nm: str, slice_name: str, data_path: Path, speech: bool) -> List[str]:
    defined, undefined = symbols(nm, data_path)
    data = data_path.read_bytes()
    label = f"{slice_name}/{LIBRARY}"
    require(defined or undefined, f"{label}: nm listed no symbols")

    missing = [name for name in LIBC_CANARY if name not in undefined]
    require(not missing, f"{label}: the archive no longer references {', '.join(n[1:] for n in missing)}; "
            "the libc canary would prove nothing")
    exported = sorted(name for name in RUNTIME_NAMES if name in defined)
    require(not exported, f"{label}: defines {', '.join(n[1:] for n in exported)} externally, which would "
            "serve the app instead of libSystem (an engine linked without //bazel/zzz:isolate.bzl?)")

    engine = sorted(name for name in defined if name.startswith(ENGINE_PREFIX))
    if speech:
        absent = [name[1:] for name in API if name not in defined]
        require(not absent, f"{label}: the speech engine is not linked (missing {', '.join(absent)})")
        twice = [name[1:] for name in API if defined[name] != 1]
        require(not twice, f"{label}: {', '.join(twice)} defined by more than one member")
        extra = len(engine) - len(API)
        require(extra == 0, f"{label}: {extra} external zzz_embed_* definition(s) beyond the "
                f"{len(API)} API functions (the engine is not isolated)")
        require(MARKER in data, f"{label}: built without the tts-zzz runtime")
        return [f"{label}: speech engine linked ({len(API)} API functions, nothing else of it external); "
                "libc canary OK"]
    require(not engine and not any(name.startswith(ENGINE_PREFIX) for name in undefined),
            f"{label}: must ship without speech, but it names the engine's API")
    require(MARKER not in data, f"{label}: must ship without speech, but it carries the tts-zzz runtime")
    return [f"{label}: speech-free; libc canary OK"]


def verify_xcframework(path: Path, nm: str, speech: bool) -> List[str]:
    PACK.require_host()
    report: List[str] = []
    try:
        with PACK.regular_input(path, PACK.MAX_ZIP) as source:
            count = PACK.envelope(source)
            with zipfile.ZipFile(source) as archive:
                files = PACK.member_index(archive, count, require_notices=speech)
                PACK.validate_plist(archive, files)
                notices = sorted(name for name in files if name.startswith(PACK.NOTICE_ROOT))
                if speech:
                    PACK.validate_notices(archive, files)
                    report.append(f"{PACK.NOTICE_ROOT}: {len(notices)} notices byte-exact")
                else:
                    require(not notices, "the speech-free XCFramework carries zzz notices")
                with private_directory() as work:
                    for slice_name in SLICES:
                        member = files[f"{PACK.FRAMEWORK}/{slice_name}/{LIBRARY}"]
                        require(0 < member.file_size <= MAX_LIBRARY, f"{slice_name}: archive size out of bounds")
                        target = work / f"{slice_name}.a"
                        descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                        with os.fdopen(descriptor, "wb") as stream:
                            PACK.copy_member(archive, member, stream)
                        require(stat.S_ISREG(os.lstat(target).st_mode), f"{slice_name}: extraction failed")
                        report.extend(check_library(nm, slice_name, target, speech))
    except PACK.PackageError as error:
        raise GateError(str(error)) from None
    return report


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # pragma: no cover - argparse exits
        raise GateError(f"invalid arguments: {message}")


def main(argv: Sequence[str] = None) -> int:
    parser = _Parser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    xcframework = commands.add_parser("xcframework", help="gate an XybridFFI.xcframework.zip")
    xcframework.add_argument("zip", type=Path)
    xcframework.add_argument("--nm", required=True, help="an nm that reads Mach-O (nm, llvm-nm)")
    mode = xcframework.add_mutually_exclusive_group(required=True)
    mode.add_argument("--speech", dest="speech", action="store_true")
    mode.add_argument("--no-speech", dest="speech", action="store_false")
    try:
        arguments = parser.parse_args(argv)
        nm = shutil.which(arguments.nm)
        require(nm, f"nm not found: {arguments.nm!r}")
        for line in verify_xcframework(arguments.zip, nm, arguments.speech):
            print(line)
        return 0
    except GateError as error:
        print(f"\nApple XCFramework gate: {error}", file=sys.stderr)
        return 1
    except (OSError, zipfile.BadZipFile):
        print("\nApple XCFramework gate: the XCFramework zip could not be read", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
