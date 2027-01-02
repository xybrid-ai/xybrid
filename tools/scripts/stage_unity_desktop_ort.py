#!/usr/bin/env python3
"""Stage the pinned desktop ONNX Runtime for Unity, Godot, Python or the CLI."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path


ORT_VERSION = "1.23.2"


@dataclass(frozen=True)
class RuntimeSpec:
    platform: str
    url: str
    sha256: str
    archive_member: str
    runtime_name: str


# Both runtimes come from Microsoft's NuGet package Microsoft.ML.OnnxRuntime,
# the official native CPU distribution. The GitHub release archives this used
# to download are gone: github.com/microsoft/onnxruntime answers 404. The
# SHA-256 is of the .nupkg (a zip); its SHA-512 equals the packageHash that
# nuget.org publishes in the package's catalog entry. The version deliberately
# matches ort-sys 2.0.0-rc.11's ONNX Runtime.
NUPKG_URL = (
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/"
    f"{ORT_VERSION}/microsoft.ml.onnxruntime.{ORT_VERSION}.nupkg"
)
NUPKG_SHA256 = "25fe172f7fcdf34f2b5b02c8b997f6b88abc282956849d4af4335af23d0c4e4a"

RUNTIMES = {
    "linux": RuntimeSpec(
        platform="linux",
        url=NUPKG_URL,
        sha256=NUPKG_SHA256,
        # The real ELF (SONAME libonnxruntime.so.1), installed under the name
        # ort/load-dynamic opens.
        archive_member="runtimes/linux-x64/native/libonnxruntime.so",
        runtime_name="libonnxruntime.so",
    ),
    "windows": RuntimeSpec(
        platform="windows",
        url=NUPKG_URL,
        sha256=NUPKG_SHA256,
        archive_member="runtimes/win-x64/native/onnxruntime.dll",
        runtime_name="onnxruntime.dll",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(spec: RuntimeSpec, destination: Path) -> None:
    request = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "xybrid-desktop-ort-stager/1"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)


def unity_guid(spec: RuntimeSpec) -> str:
    logical_name = f"xybrid-unity:{spec.platform}:{spec.runtime_name}"
    return hashlib.sha256(logical_name.encode()).hexdigest()[:32]


def unity_meta(spec: RuntimeSpec) -> str:
    guid = unity_guid(spec)
    if spec.platform == "windows":
        target_data = """\
        Exclude Linux64: 1
        Exclude OSXUniversal: 1
        Exclude WebGL: 1
        Exclude Win: 0
        Exclude Win64: 0
    Editor:
      enabled: 1
      settings:
        CPU: AnyCPU
        DefaultValueInitialized: true
        OS: Windows
    Win:
      enabled: 1
      settings:
        CPU: x86
    Win64:
      enabled: 1
      settings:
        CPU: x86_64"""
    else:
        target_data = """\
        Exclude Linux64: 0
        Exclude OSXUniversal: 1
        Exclude WebGL: 1
        Exclude Win: 1
        Exclude Win64: 1
    Editor:
      enabled: 1
      settings:
        CPU: AnyCPU
        DefaultValueInitialized: true
        OS: AnyOS
    Linux64:
      enabled: 1
      settings:
        CPU: x86_64"""

    return f"""\
fileFormatVersion: 2
guid: {guid}
PluginImporter:
  externalObjects: {{}}
  serializedVersion: 3
  iconMap: {{}}
  executionOrder: {{}}
  defineConstraints: []
  isPreloaded: 0
  isOverridable: 1
  isExplicitlyReferenced: 0
  validateReferences: 1
  platformData:
    Any:
      enabled: 0
      settings:
        Exclude Editor: 0
{target_data}
  userData:
  assetBundleName:
  assetBundleVariant:
"""


def stage_from_archive(
    spec: RuntimeSpec, archive: Path, output_dir: Path, *, with_notices: bool = False
) -> Path:
    actual_sha = sha256(archive)
    if actual_sha != spec.sha256:
        raise ValueError(
            "ONNX Runtime archive SHA-256 mismatch: "
            f"expected {spec.sha256}, got {actual_sha}"
        )

    try:
        with zipfile.ZipFile(archive) as package:
            runtime = package.read(spec.archive_member)
            if with_notices:
                notices = package.read("LICENSE") + b"\n\n" + package.read("ThirdPartyNotices.txt")
    except (KeyError, zipfile.BadZipFile) as error:
        raise ValueError(
            f"ONNX Runtime archive does not contain the required files: {error}"
        ) from error

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / spec.runtime_name
    temporary = output_dir / f".{spec.runtime_name}.tmp"
    try:
        temporary.write_bytes(runtime)
        temporary.replace(destination)
    finally:
        with suppress(OSError):
            temporary.unlink()
    if with_notices:
        (output_dir / "onnxruntime-NOTICE.txt").write_bytes(notices)
    else:
        destination.with_name(f"{destination.name}.meta").write_text(
            unity_meta(spec), encoding="utf-8"
        )
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=sorted(RUNTIMES))
    parser.add_argument("output_dir", type=Path, help="Platform plugin directory")
    parser.add_argument("--with-notices", "--godot", action="store_true",
                        help="Stage the license and third-party notices instead of Unity metadata")
    parser.add_argument("--cache-dir", type=Path, help="Reuse the verified NuGet package across builds")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    spec = RUNTIMES[args.platform]
    try:
        if args.cache_dir:
            args.cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.cache_dir, prefix="xybrid-ort-") as temp:
            filename = f"onnxruntime-{ORT_VERSION}.nupkg"
            archive = (args.cache_dir or Path(temp)) / filename
            # Verify cache hits too. Only publish a complete, verified download.
            source = archive
            if not archive.exists():
                source = Path(temp) / filename
                print(f"Downloading ONNX Runtime {ORT_VERSION} for {spec.platform}...")
                download(spec, source)
            destination = stage_from_archive(spec, source, args.output_dir, with_notices=args.with_notices)
            if source != archive:
                source.replace(archive)
        print(f"Staged {destination}")
        return 0
    except Exception as error:
        print(f"stage-desktop-ort: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
