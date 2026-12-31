"""Build the additional speech SDKs in the trusted release and master jobs.

Only final native libraries and executables cross the job boundary. Packaging
jobs take the notices from the already gated Android distribution zip. They
never need an engine archive, a receipt, or access to the private repository.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import audit_windows_dll as windows
import verify_zzz_android as android
import verify_zzz_apple as apple

ROOT = Path(__file__).resolve().parents[2]
NOTICES = android.PULL.SCHEMA5_NOTICE_FILES
FLUTTER = "//bindings/flutter/rust:xybrid_flutter_ffi_"
BOLT = "//crates/xybrid-bolt:xybrid_bolt_"
CLI = "//crates/xybrid-cli:xybrid"

# One invocation per configuration. The desktop Bolt library is shared by
# the Unity plug-in and the Python wheels. No AAR-specific ggml modules here.
BUILDS = {
    "apple": (
        ("aarch64-apple-ios", ("--config=ios", "--config=flutter-precompile"),
         (FLUTTER + "staticlib", BOLT + "staticlib")),
        ("aarch64-apple-ios-sim", ("--config=ios-sim", "--config=flutter-precompile"),
         (FLUTTER + "staticlib",)),
        ("aarch64-apple-darwin", ("--config=macos-metal", "-c", "opt"),
         (BOLT + "cdylib", CLI)),
        ("aarch64-apple-darwin", ("--config=macos-metal", "-c", "opt", "--config=flutter-precompile"),
         (FLUTTER + "staticlib",)),
    ),
    # The Windows cdylib also produces an import library. Unity needs only
    # the DLL. Keep this cross-build local, as for private MSVC builds.
    "windows": (
        ("x86_64-pc-windows-msvc", ("--config=windows-msvc", "-c", "opt",
                                    "--remote_executor=", "--remote_cache=", "--disk_cache="),
         (BOLT + "cdylib",)),
    ),
    "elf": (
        ("aarch64-linux-android", ("--config=remote", "--config=android-arm64"),
         (BOLT + "cdylib",)),
        ("aarch64-linux-android", ("--config=remote", "--config=android-arm64", "--config=flutter-precompile"),
         (FLUTTER + "cdylib",)),
        ("x86_64-unknown-linux-gnu", ("--config=remote", "-c", "opt"),
         (BOLT + "cdylib", CLI)),
        ("x86_64-unknown-linux-gnu", ("--config=remote", "-c", "opt", "--config=flutter-precompile"),
         (FLUTTER + "cdylib",)),
    ),
}


def destination(triple: str, label: str) -> Path:
    if label == CLI:
        return Path("cli/xybrid")
    if label.startswith(FLUTTER):
        name = "libxybrid_flutter_ffi.a" if "-apple-" in triple else "libxybrid_flutter_ffi.so"
        return Path("flutter", triple, name)
    if triple.endswith("-windows-msvc"):
        return Path("bolt", triple, "xybrid_bolt.dll")
    suffix = "dylib" if triple.endswith("darwin") else "a" if triple.endswith("-ios") else "so"
    return Path("bolt", triple, f"libxybrid_bolt.{suffix}")


def build(group: str, out: Path) -> None:
    inputs = Path(os.environ["RUNNER_TEMP"]) / "zzz-inputs"
    out.mkdir(mode=0o700)
    for triple, config, targets in BUILDS[group]:
        print(f"Building {triple}: {' '.join(targets)}", flush=True)
        flags = [*config, "--//:tts_zzz=true", f"--repo_env=XYBRID_ZZZ_PREBUILT_DIR={inputs}",
                 f"--repo_env=XYBRID_ZZZ_PYTHON={sys.executable}"]
        subprocess.run(["bazelisk", "build", *flags, *targets], cwd=ROOT, check=True)
        for target in targets:
            # Resolve before the next configuration moves bazel-bin.
            dest = out / destination(triple, target)
            select = ["--ext", "dll"] if dest.suffix == ".dll" else []
            source = subprocess.check_output(
                ["tools/scripts/bazel-output.sh", *select, target, *flags], cwd=ROOT, text=True).strip()
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, dest)


def check_binary(path: Path, speech: bool, *, android_arm64: bool = False) -> None:
    """Check the runtime in the linked result, including stripped binaries."""
    if android_arm64 and path.suffix != ".so":
        raise ValueError("expected an Android arm64 shared library")
    if not path.stat().st_size or android.contains(path, android.MARKER) != speech:
        raise ValueError(f"{path.name}: incorrect tts-zzz runtime for this platform")
    if path.suffix == ".a":
        apple.check_library("nm", path.parent.name, path, speech)
    elif path.suffix == ".so":
        readelf = android.Readelf("readelf")
        dynsym = readelf(path, "--dyn-syms")
        if "zzz_embed_" in dynsym:
            raise ValueError(f"{path.name}: engine API escapes the shared library")
        if android_arm64:
            headers = readelf(path, "-h", "-l", "-d")
            relocations = readelf(path, "-r")
            if (not android.has_tls(headers) or android.has_static_tls_flag(headers)
                    or android.static_tls_relocations(relocations) or android.missing_canary(dynsym)):
                raise ValueError(f"{path.name}: unsafe Android TLS or missing bionic imports")
            if android.ELF.parse_machine(headers) not in android.ELF.ABI_MACHINES[android.SPEECH_ABI]:
                raise ValueError(f"{path.name}: expected Android arm64")
    elif path.suffix == ".dll" and speech:
        windows.check_bolt_crt(path)
    elif path.suffix == ".dylib":
        # As for static archives, nm diagnostics may name private symbols.
        result = subprocess.run(["nm", "-gj", "--no-llvm-bc", path],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if result.returncode:
            raise ValueError(f"{path.name}: nm failed checking exported engine symbols")
        if b"_zzz_embed_" in result.stdout:
            raise ValueError(f"{path.name}: engine API escapes the shared library")


def verify(group: str, out: Path) -> None:
    """Fail on extra files, including staged private inputs or Bazel symlinks."""
    expected = {destination(triple, label)
                for triple, _, labels in BUILDS[group] for label in labels}
    paths = list(out.rglob("*"))
    if (out.is_symlink() or any(p.is_symlink() for p in paths)
            or any(not p.is_file() for p in paths if not p.is_dir())
            or {p.relative_to(out) for p in paths if not p.is_dir()} != expected):
        raise ValueError(f"unexpected file set in {group} SDK output")
    for rel in sorted(expected):
        check_binary(out / rel, True, android_arm64="aarch64-linux-android" in rel.parts)
        print(f"{rel}: speech runtime linked")


def notices(archive: Path, prefix: str) -> dict[str, bytes]:
    """Read only the fourteen pinned paths. Never extract arbitrary ZIP entries."""
    result = {}
    with zipfile.ZipFile(archive) as package:
        entries = [entry for entry in package.infolist()
                   if entry.filename.startswith(prefix) and not entry.is_dir()]
        if len(entries) != len(NOTICES):
            raise ValueError("unexpected speech notice count")
        for entry in entries:
            name = entry.filename[len(prefix):]
            if name not in NOTICES or name in result or entry.file_size > android.MAX_NOTICE:
                raise ValueError("unexpected, duplicate or oversized speech notice")
            data = package.read(entry)
            if hashlib.sha256(data).hexdigest() != NOTICES[name]:
                raise ValueError(f"incorrect speech notice: {name}")
            result[name] = data
    return result


def stage_notices(archive: Path, dest: Path) -> None:
    for name, data in notices(archive, android.NOTICE_ROOT).items():
        output = dest / name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)


def ort_notice() -> bytes:
    """Use the same pinned ONNX Runtime texts as the AAR and Unity bundles."""
    return b"\n\n".join(android.NATIVE_NOTICES[android.ORT_ROOT + name].read_bytes()
                        for name in ("LICENSE", "ThirdPartyNotices.txt"))


def append_ort_notice(dest: Path) -> None:
    dest.write_bytes(dest.read_bytes() + b"\n\n----- ONNX Runtime -----\n\n" + ort_notice())


def combined_notices(archive: Path, dest: Path, *, flutter: bool) -> None:
    """Ship the original SDK licenses together with every engine notice.

    Flutter prefers NOTICES over LICENSE and includes it in the app's
    LicenseRegistry. Keep it as one entry so repeated license texts survive
    Flutter's deduplication. The CLI uses its existing .NOTICE sidecar.
    """
    if flutter:
        package = ROOT / "bindings/flutter"
        original = (package / "LICENSE").read_bytes() + b"\n\n" + (package / "NOTICE").read_bytes()
    else:
        original = (ROOT / "crates/llama-cpp-sys/NOTICE").read_bytes()
    contents = bytearray(original)
    for name, data in sorted(notices(archive, android.NOTICE_ROOT).items()):
        contents.extend(f"\n\n----- zzz/{name} -----\n\n".encode())
        contents.extend(data)
    dest.write_bytes(contents)
    if flutter:
        # The published plugin includes the iOS and macOS static builds.
        append_ort_notice(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for operation in ("build", "verify"):
        cmd = commands.add_parser(operation)
        cmd.add_argument("group", choices=BUILDS)
        cmd.add_argument("out", type=Path)
    for operation in ("notices", "cli-notice", "flutter-notices", "check-notices"):
        cmd = commands.add_parser(operation)
        cmd.add_argument("archive", type=Path)
        if operation != "check-notices":
            cmd.add_argument("dest", type=Path)
        else:
            cmd.add_argument("prefix")
    cmd = commands.add_parser("append-ort-notice")
    cmd.add_argument("dest", type=Path)
    cmd = commands.add_parser("check-binary")
    cmd.add_argument("path", type=Path)
    mode = cmd.add_mutually_exclusive_group()
    mode.add_argument("--without-speech", action="store_true")
    mode.add_argument("--android-arm64", action="store_true",
                      help="Also require native TLS and bionic imports in the Android speech library")
    args = parser.parse_args()
    if args.operation == "build":
        build(args.group, args.out)
    elif args.operation == "verify":
        verify(args.group, args.out)
    elif args.operation == "check-binary":
        check_binary(args.path, not args.without_speech, android_arm64=args.android_arm64)
    elif args.operation == "append-ort-notice":
        append_ort_notice(args.dest)
    elif args.operation in ("cli-notice", "flutter-notices"):
        combined_notices(args.archive, args.dest, flutter=args.operation == "flutter-notices")
    elif args.operation == "notices":
        stage_notices(args.archive, args.dest)
    else:
        notices(args.archive, args.prefix)


if __name__ == "__main__":
    main()
