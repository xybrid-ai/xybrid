"""Build an interpreter-specific SDK wheel around the verified Bazel Bolt library.

Run under Python >=3.11 with the target CPython selected by --python. The C bridge
dlopens the sibling library. Compiling it against the generated C header
avoids a second build that would silently drop the speech engine.

Linux needs Zig on PATH. Run stage_unity_desktop_ort.py linux --with-notices
with the directory containing the Bolt library as its output directory.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

from verify_apple_min_os import library_objects, macho_versions, parse_version
from verify_zzz_apple import MACHO_ARM64
from zzz_release import ROOT, check_binary, notices, ort_notice, stage_notices

MACOS_TARGET = "14.0"
MACOS_PLATFORM = f"macosx-{MACOS_TARGET}-arm64"
GLIBC_TARGET = "2.28"
LINUX_PLATFORM = f"manylinux_{GLIBC_TARGET.replace('.', '_')}_x86_64"
ORT_LIBRARY = "libonnxruntime.so"
ORT_NOTICE = "onnxruntime-NOTICE.txt"


def check_macos_library(path: Path) -> None:
    """The release wheel contains two thin arm64 Mach-O binaries."""
    (_, header), = library_objects(path)
    if not header.startswith(MACHO_ARM64):
        raise ValueError(f"{path.name} is not an arm64 Mach-O binary")
    versions = macho_versions(header)
    if not versions or any(os_name != "macOS" or version > parse_version(MACOS_TARGET)
                           for os_name, version in versions):
        raise ValueError(f"{path.name} requires a different platform than macOS {MACOS_TARGET}")


def check_linux_library(path: Path) -> None:
    """Check the ELF requirements of each file, including both dlopen targets."""
    elf = subprocess.check_output(["readelf", "-WhV", path], text=True, env={**os.environ, "LC_ALL": "C"})
    if not re.search(r"Class:\s+ELF64\b", elf) or not re.search(r"Machine:.*X86-64\b", elf):
        raise ValueError(f"{path.name} is not an x86-64 ELF library")
    versions = re.findall(r"Name: GLIBC_(\S+)", elf)
    if not versions or max(map(parse_version, versions)) > parse_version(GLIBC_TARGET):
        raise ValueError(f"{path.name} is incompatible with glibc {GLIBC_TARGET}: {versions}")


def verify_wheel(wheel: Path, bolt: Path, binaries: tuple[str, str]) -> None:
    distribution, version, tag = wheel.stem.split("-", 2)
    darwin = binaries[0].endswith(".dylib")
    platform = MACOS_PLATFORM.replace("-", "_").replace(".", "_") if darwin else LINUX_PLATFORM
    if not tag.endswith(f"-{platform}"):
        raise ValueError(f"expected a wheel tagged {platform}")
    libraries = binaries if darwin else (*binaries, ORT_LIBRARY)
    check = check_macos_library if darwin else check_linux_library
    for name in libraries:
        check(bolt / name)
    files = {f"xybrid/_bolt/{name}": bolt / name for name in libraries}
    files[f"xybrid/notices/{ORT_NOTICE}"] = bolt.parent / "notices" / ORT_NOTICE
    with zipfile.ZipFile(wheel) as built:
        entries = built.namelist()
        metadata = built.read(f"{distribution}-{version}.dist-info/WHEEL").decode().splitlines()
        if ("Root-Is-Purelib: false" not in metadata or f"Tag: {tag}" not in metadata
                or "xybrid/__init__.py" not in entries or any(".data/purelib/" in name for name in entries)):
            raise ValueError(f"wheel must install in platlib with tag {tag}")
        for entry, path in files.items():
            if entries.count(entry) != 1 or not path.stat().st_size or built.read(entry) != path.read_bytes():
                raise ValueError(f"wheel missing or changed the staged {path.name}")
    notices(wheel, "xybrid/notices/zzz/")


def package(library: Path, android_zip: Path, output: Path, python: str) -> Path:
    darwin = sys.platform == "darwin"
    expected = "libxybrid_bolt.dylib" if darwin else "libxybrid_bolt.so"
    if library.name != expected:
        raise ValueError(f"expected {expected}")
    check_binary(library, True)
    env = os.environ.copy()
    if darwin:
        # A universal2 interpreter can report universal2 to setuptools even
        # with ARCHFLAGS set. Match the platform tag to the two thin binaries.
        env.update(MACOSX_DEPLOYMENT_TARGET=MACOS_TARGET, ARCHFLAGS="-arch arm64",
                   _PYTHON_HOST_PLATFORM=MACOS_PLATFORM)
    else:
        env["_PYTHON_HOST_PLATFORM"] = LINUX_PLATFORM
    with tempfile.TemporaryDirectory() as directory:
        project = Path(directory) / "python"
        shutil.copytree(ROOT / "bindings/python", project, ignore=shutil.ignore_patterns(
            "*.so", "*.dylib", "*.dll", "*.pyd", "*.egg-info", "__pycache__", ".venv",
            ".pytest_cache", "build", "dist", "notices"))
        package_dir = project / "xybrid"
        bolt = package_dir / "_bolt"
        shutil.copyfile(library, bolt / expected)
        stage_notices(android_zip, package_dir / "notices/zzz")
        if darwin:
            # macOS links ONNX Runtime into Bolt. Linux ships it beside Bolt.
            (package_dir / "notices" / ORT_NOTICE).write_bytes(ort_notice())
        else:
            shutil.copyfile(library.with_name(ORT_LIBRARY), bolt / ORT_LIBRARY)
            shutil.copyfile(library.with_name(ORT_NOTICE), package_dir / "notices" / ORT_NOTICE)
        # The checked-in bridge includes "../boltffi.h". The JNI glue
        # consumes the same generated native ABI, checked in binding CI.
        shutil.copyfile(ROOT / "bindings/kotlin/bazel/jni/xybrid_bolt.h", package_dir / "boltffi.h")
        include, ext = subprocess.check_output([
            python, "-c", "import sysconfig as c; print(c.get_path('include')); print(c.get_config_var('EXT_SUFFIX'))"
        ], text=True).splitlines()
        bridge = "_native" + ext
        # The runner's libc binds dlopen to GLIBC_2.34. Use Zig's glibc
        # sysroot so the bridge works on the same systems as the Bolt library.
        compiler = ["cc"] if darwin else ["zig", "cc", "-target", f"x86_64-linux-gnu.{GLIBC_TARGET}", "-g0"]
        link = ["-arch", "arm64", "-bundle", "-undefined", "dynamic_lookup"] if darwin else ["-shared", "-ldl"]
        subprocess.run([*compiler, "-O2", "-fPIC", "-I", include, str(bolt / "_native.c"), *link,
                        "-o", str(bolt / bridge)], check=True, env=env)
        dist = Path(directory) / "wheels"
        subprocess.run([python, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", str(dist), "."],
                       check=True, env=env, cwd=project)
        wheel, = dist.glob("xybrid-*.whl")
        verify_wheel(wheel, bolt, (expected, bridge))
        output.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copyfile(wheel, output / wheel.name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--android-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", default="python")
    args = parser.parse_args()
    print(package(args.library, args.android_zip, args.output, args.python))
