#!/usr/bin/env python3
"""Generate, validate, publish and verify the Xybrid Android SDK's Maven artifacts.

Stable releases go to Maven Central: `publish-central` uploads the preserved,
signed bundle through the Central Portal's Publisher API and waits until
Central has published it; `verify --central` checks what Central serves.

The script can also publish to two repositories in one Cloudflare R2 bucket.
Previews are meant for it, and its stable channel is a fallback the release
workflow does not use. Neither is live: maven.xybrid.dev is not provisioned.

  stable  -> releases/  https://maven.xybrid.dev/releases  (signed, immutable)
  preview -> previews/  https://maven.xybrid.dev/previews  (unsigned, 30 days)

Both channels use the same publication machinery. The channel fixes the object
prefix; a preview can never be uploaded to releases/ and a stable release can
never be uploaded to previews/. Versioned objects are immutable:
writes are conditional (If-None-Match: *), identical retries are skipped and
different bytes for an existing path are rejected. Maven's mutable
maven-metadata.xml is merged with the versions already in the bucket, updated
with If-Match and retried on concurrent writers. Previews never publish shared
metadata.

The script's import path and non-network operations (stage/validate, plus
publish's validation and dry-run) need only the standard library. Publishing
to R2 imports boto3 lazily; install the pinned client from
tools/scripts/maven-requirements.txt.

Usage:
    python3 tools/scripts/maven.py stage --channel stable --version 0.25.0
    python3 tools/scripts/maven.py validate --channel stable --version 0.25.0 --repo DIR
    python3 tools/scripts/maven.py publish-central --version V --bundle BUNDLE.zip
    python3 tools/scripts/maven.py verify --channel stable --version V --central
    python3 tools/scripts/maven.py publish --channel preview --version V --staging-dir DIR --dry-run
    python3 tools/scripts/maven.py publish --channel stable --version V --bundle BUNDLE.zip
    python3 tools/scripts/maven.py verify --channel preview --version V --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
KOTLIN_DIR = REPO_ROOT / "bindings" / "kotlin"
DEFAULT_STAGING_DIR = KOTLIN_DIR / "build" / "maven-staging"
DEFAULT_GRADLE_TASK = "publishAllPublicationsToStagingRepository"
# Public keys allowed to sign stable releases. Committed and reviewed, so a
# preserved bundle stays verifiable after workflow artifacts expire and after
# the signing key is rotated (keep retired keys here; add new ones before
# their first release).
TRUSTED_SIGNING_KEYS = REPO_ROOT / "tools" / "scripts" / "maven-signing-keys.asc"

GROUP_ID = "ai.xybrid"
GROUP_PATH = ("ai", "xybrid")
ARTIFACT_ID = "xybrid-kotlin"
COORDINATE_PATH = "/".join((*GROUP_PATH, ARTIFACT_ID))
CHANNEL_PREFIX = {"stable": "releases", "preview": "previews"}
DEFAULT_BASE_URL = "https://maven.xybrid.dev"

# The host Gradle's mavenCentral() reads.
CENTRAL_REPOSITORY = "https://repo.maven.apache.org/maven2"
# https://central.sonatype.org/publish/publish-portal-api/
CENTRAL_API = "https://central.sonatype.com/api/v1/publisher"
CENTRAL_DEPLOYMENTS = "https://central.sonatype.com/publishing/deployments"
CENTRAL_POLL_SECONDS = 15
CENTRAL_UPLOAD_TIMEOUT = 900

WORKSPACE_VERSION = re.compile(r'^version = "([^"]+)"$', re.M)
STABLE_VERSION = re.compile(
    r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?(?:\+[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*)?$"
)
PREVIEW_VERSION = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+-dev\.[0-9a-f]{12}\.[0-9]+$")
COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")
HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")

CHECKSUM_ALGORITHMS: Dict[str, Callable[[bytes], "hashlib._Hash"]] = {
    "md5": hashlib.md5,
    "sha1": hashlib.sha1,
    "sha256": hashlib.sha256,
    "sha512": hashlib.sha512,
}
CHECKSUM_ORDER = ("md5", "sha1", "sha256", "sha512")
# Maven's traditional sidecars; .sha1 is mandatory, the rest are verified when
# present. The stage command writes all four.
REQUIRED_CHECKSUMS = ("sha1",)

STABLE_CACHE_CONTROL = "public, max-age=31536000, immutable"
PREVIEW_CACHE_CONTROL = "public, max-age=300"
METADATA_CACHE_CONTROL = "public, max-age=0, must-revalidate"

CONTENT_TYPES = {
    ".aar": "application/zip",
    ".jar": "application/java-archive",
    ".pom": "application/xml",
    ".xml": "application/xml",
    ".module": "application/json",
    ".asc": "application/pgp-signature",
    ".md5": "text/plain; charset=utf-8",
    ".sha1": "text/plain; charset=utf-8",
    ".sha256": "text/plain; charset=utf-8",
    ".sha512": "text/plain; charset=utf-8",
    ".json": "application/json",
}

MANIFEST_NAME = "maven-manifest.json"
MANIFEST_SIGNATURE = MANIFEST_NAME + ".asc"
METADATA_NAME = "maven-metadata.xml"
METADATA_FILES = {METADATA_NAME, *(METADATA_NAME + "." + algorithm for algorithm in CHECKSUM_ALGORITHMS)}

REQUIRED_BASE_SUFFIXES = (
    ".aar",
    ".pom",
    ".module",
    "-sources.jar",
    "-javadoc.jar",
)
EXPECTED_ANDROID_ABIS = ("arm64-v8a", "armeabi-v7a", "x86_64")
REQUIRED_NATIVE_LIBRARY = "libxybrid_bolt.so"

MAX_METADATA_ATTEMPTS = 8
HTTP_TIMEOUT = 30


class MavenError(Exception):
    """A validation, signing, publication or verification failure."""


class MissingObject(MavenError):
    """A published file the repository does not serve, or not yet."""


class Unreachable(MavenError):
    """A published file that could not be read, for a reason that can pass:
    throttling, a server error or a broken download."""


# ---------------------------------------------------------------------------
# Versions, paths and checksums


def workspace_version(root: Path = REPO_ROOT) -> str:
    """The Cargo workspace version."""
    cargo = (root / "Cargo.toml").read_text(encoding="utf-8")
    match = WORKSPACE_VERSION.search(cargo.split("[workspace.package]", 1)[1])
    if not match:
        raise MavenError(f"could not read the workspace version from {cargo}")
    return match.group(1)


def validate_channel(channel: str) -> str:
    if channel not in CHANNEL_PREFIX:
        raise MavenError(f"unknown channel {channel!r}; expected stable or preview")
    return channel


def validate_version(channel: str, version: str) -> str:
    validate_channel(channel)
    if not isinstance(version, str) or not version or version != version.strip():
        raise MavenError(f"invalid {channel} version {version!r}")
    if channel == "preview":
        if not PREVIEW_VERSION.fullmatch(version):
            raise MavenError(
                "preview versions must match <major>.<minor>.<patch>-dev.<12 lowercase hex commit>.<run-id>, "
                f"got {version!r}"
            )
    else:
        if not STABLE_VERSION.fullmatch(version):
            raise MavenError(f"stable version {version!r} is not a valid Maven version")
        if re.search(r"-dev\.[0-9a-f]{12}\.[0-9]+$", version):
            raise MavenError(f"preview version {version!r} cannot be published to the stable channel")
    return version


def derive_preview_version(version: str, commit: str, run_id: str, channel: str = "preview") -> str:
    """Build the unique preview version for a workflow run."""
    validate_channel(channel)
    if not STABLE_VERSION.fullmatch(version) or re.search(r"-dev\.", version):
        raise MavenError(f"workspace version {version!r} is not a stable base version")
    if not COMMIT_SHA.fullmatch(commit):
        raise MavenError(f"commit {commit!r} is not a full 40-character lowercase hex SHA")
    if not re.fullmatch(r"[0-9]+", str(run_id)):
        raise MavenError(f"run id {run_id!r} is not numeric")
    # A release candidate on master (0.25.0-rc.1) previews as its numeric core.
    core = re.match(r"[0-9]+\.[0-9]+\.[0-9]+", version).group(0)
    preview = f"{core}-dev.{commit[:12]}.{run_id}"
    validate_version("preview", preview)
    return preview


def normalize_relative(path: str) -> str:
    """Validate a Maven-repository-relative path and return its POSIX form."""
    if not path or "\\" in path or "\x00" in path or path.startswith("/"):
        raise MavenError(f"unsafe repository path {path!r}")
    if re.match(r"^[A-Za-z]:", path):
        raise MavenError(f"unsafe repository path {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise MavenError(f"unsafe repository path {path!r}")
    normalized = PurePosixPath(*parts).as_posix()
    if normalized != path:
        raise MavenError(f"unsafe repository path {path!r}")
    return normalized


def expected_segment(channel: str, version: str) -> str:
    validate_version(channel, version)
    return f"{COORDINATE_PATH}/{version}"


def artifact_base_pattern(version: str) -> re.Pattern:
    return re.compile(
        rf"^{re.escape(ARTIFACT_ID)}-{re.escape(version)}(?:-(?:sources|javadoc))?\.(?:aar|pom|module|jar)$"
    )


def split_checksum(name: str) -> Tuple[str, Optional[str]]:
    for algorithm in CHECKSUM_ORDER:
        suffix = "." + algorithm
        if name.endswith(suffix):
            return name[: -len(suffix)], algorithm
    return name, None


def split_signature(name: str) -> Tuple[str, bool]:
    if name.endswith(".asc"):
        return name[:-4], True
    return name, False


def checksum_bytes(data: bytes, algorithm: str) -> str:
    return CHECKSUM_ALGORITHMS[algorithm](data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def walk_repository(root: Path) -> List[str]:
    """Every regular file under root as validated relative paths.

    Symlinks, special files and unsafe names are rejected outright.
    """
    if not root.exists() or not root.is_dir():
        raise MavenError(f"repository directory not found: {root}")
    if root.is_symlink():
        raise MavenError(f"repository directory must not be a symlink: {root}")
    files: List[str] = []
    for current, directories, names in os.walk(root, followlinks=False):
        current_path = Path(current)
        for name in list(directories):
            candidate = current_path / name
            if candidate.is_symlink():
                raise MavenError(f"symlink rejected in Maven repository: {candidate.relative_to(root)}")
        directories.sort()
        for name in sorted(names):
            candidate = current_path / name
            relative = candidate.relative_to(root).as_posix()
            normalized = normalize_relative(relative)
            if candidate.is_symlink():
                raise MavenError(f"symlink rejected in Maven repository: {normalized}")
            if not candidate.is_file():
                raise MavenError(f"not a regular file in Maven repository: {normalized}")
            files.append(normalized)
    return files


def write_checksums(path: Path) -> None:
    """Write all four checksum sidecars for one file."""
    data = path.read_bytes()
    for algorithm in CHECKSUM_ORDER:
        sidecar = path.with_name(path.name + "." + algorithm)
        sidecar.write_text(checksum_bytes(data, algorithm), encoding="utf-8")


def verify_checksum_sidecar(base: Path, algorithm: str) -> None:
    sidecar = base.with_name(base.name + "." + algorithm)
    expected = sidecar.read_text(encoding="utf-8").strip().lower()
    actual = checksum_bytes(base.read_bytes(), algorithm)
    if expected != actual:
        raise MavenError(
            f"checksum mismatch for {base.name}.{algorithm}: expected {expected or '<empty>'}, computed {actual}"
        )


# ---------------------------------------------------------------------------
# GPG signing and verification


def _signing_material() -> Optional[str]:
    for name in ("GPG_PRIVATE_KEY", "ORG_GRADLE_PROJECT_signingInMemoryKey"):
        value = os.environ.get(name)
        if value and value.strip():
            return value
    return None


def _signing_passphrase() -> Optional[str]:
    for name in ("GPG_PASSPHRASE", "ORG_GRADLE_PROJECT_signingInMemoryKeyPassword"):
        if name in os.environ:
            return os.environ[name]
    return None


def _gpg() -> str:
    binary = shutil.which("gpg")
    if not binary:
        raise MavenError("gpg is required to sign or verify stable publications")
    return binary


def _decode_key_material(value: str) -> bytes:
    stripped = value.strip()
    if "-----BEGIN PGP" in stripped:
        return stripped.encode("utf-8")
    # Vanniktech accepts base64-encoded in-memory keys; accept both spellings.
    try:
        decoded = base64.b64decode(stripped, validate=False)
        if b"-----BEGIN PGP" in decoded or decoded.startswith(b"\x99") or decoded.startswith(b"\xc6"):
            return decoded
    except Exception:
        pass
    return stripped.encode("utf-8")


class GpgHome:
    """A temporary, isolated GPG home directory."""

    def __init__(self) -> None:
        self.path = Path(tempfile.mkdtemp(prefix="xybrid-maven-gpg-"))
        os.chmod(self.path, 0o700)
        self.env = {**os.environ, "GNUPGHOME": str(self.path)}

    def close(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)

    def __enter__(self) -> "GpgHome":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def run(self, args: Sequence[str], data: Optional[bytes] = None, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            [_gpg(), "--batch", "--yes", "--quiet", *args],
            env=self.env,
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=check,
        )

    def import_key(self, material: bytes) -> None:
        result = self.run(["--import"], data=material, check=False)
        if result.returncode != 0:
            raise MavenError("could not import the PGP key material (key is invalid or unsupported)")

    def import_file(self, path: Path) -> None:
        if not path.is_file():
            raise MavenError(f"public key file not found: {path}")
        self.import_key(path.read_bytes())

    def import_signing_key(self) -> None:
        material = _signing_material()
        if material is None:
            raise MavenError(
                "stable publication requires signing credentials: set GPG_PRIVATE_KEY (or "
                "ORG_GRADLE_PROJECT_signingInMemoryKey) and GPG_PASSPHRASE"
            )
        self.import_key(_decode_key_material(material))

    def primary_fingerprints(self, *, secret: bool = False) -> set:
        """Fingerprints of the primary keys in this home."""
        listing = "--list-secret-keys" if secret else "--list-keys"
        result = self.run(["--with-colons", "--fingerprint", listing], check=False)
        primary = "sec" if secret else "pub"
        fingerprints = set()
        record = None
        for line in result.stdout.decode("utf-8", "replace").splitlines():
            fields = line.split(":")
            if fields[0] in ("pub", "sec", "sub", "ssb"):
                record = fields[0]
            elif fields[0] == "fpr" and record == primary and len(fields) > 9:
                fingerprints.add(fields[9].upper())
                record = None
        return fingerprints

    def export_public_key(self, output: Path) -> None:
        result = self.run(["--armor", "--export"], check=False)
        if result.returncode != 0 or not result.stdout:
            raise MavenError("could not export the public key for the signing key")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(result.stdout)

    def sign(self, source: Path) -> Path:
        target = source.with_name(source.name + ".asc")
        if target.exists():
            target.unlink()
        passphrase = _signing_passphrase()
        args = ["--armor", "--detach-sign", "--output", str(target)]
        data: Optional[bytes] = None
        if passphrase is not None:
            args = ["--pinentry-mode", "loopback", "--passphrase-fd", "0", *args]
            data = passphrase.encode("utf-8")
            if not data.endswith(b"\n"):
                data += b"\n"
        result = self.run([*args, str(source)], data=data, check=False)
        if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
            detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
            message = detail[-1] if detail else "gpg exited non-zero"
            raise MavenError(f"could not sign {source.name}: {message}")
        return target

    def verify(self, source: Path, signature: Path) -> None:
        if not signature.is_file():
            raise MavenError(f"missing signature {signature.name} for {source.name}")
        result = self.run(["--verify", str(signature), str(source)], check=False)
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
            message = detail[-1] if detail else "gpg verification failed"
            raise MavenError(f"signature verification failed for {source.name}: {message}")


def _verification_home(public_key: Optional[Path] = None) -> GpgHome:
    """An isolated home holding the keys stable signatures must verify against:
    ``public_key``, else ``GPG_PUBLIC_KEY``, else the committed trusted keys."""
    home = GpgHome()
    material = os.environ.get("GPG_PUBLIC_KEY")
    try:
        if public_key is not None:
            home.import_file(public_key)
        elif material and material.strip():
            home.import_key(_decode_key_material(material))
        elif TRUSTED_SIGNING_KEYS.is_file():
            home.import_file(TRUSTED_SIGNING_KEYS)
        # Otherwise the isolated home is empty and verification fails clearly.
    except Exception:
        home.close()
        raise
    return home


def ensure_trusted_signing_key(home: GpgHome, trusted_keys: Optional[Path] = None) -> None:
    """Refuse to sign with a key whose public key is not in ``trusted_keys``.

    Every later verification (publication, public checks, recovery) uses the
    committed keys, so a signature they cannot verify must never be made.
    """
    trusted_keys = trusted_keys or TRUSTED_SIGNING_KEYS
    signing = home.primary_fingerprints(secret=True)
    if not signing:
        raise MavenError("no signing key was imported")
    with GpgHome() as trusted_home:
        trusted_home.import_file(trusted_keys)
        trusted = trusted_home.primary_fingerprints()
    untrusted = sorted(signing - trusted)
    if untrusted:
        raise MavenError(
            f"signing key {', '.join(untrusted)} is not trusted: add its public key to {trusted_keys} "
            "in a reviewed change before signing a release with it"
        )


# ---------------------------------------------------------------------------
# Manifest and bundle helpers


def build_manifest(
    channel: str,
    version: str,
    commit: str,
    source_zip: Path,
    files: Dict[str, str],
) -> dict:
    validate_version(channel, version)
    if not COMMIT_SHA.fullmatch(commit):
        raise MavenError(f"manifest commit {commit!r} is not a full 40-character lowercase hex SHA")
    if channel != "stable":
        raise MavenError("signed publication manifests are only created for stable releases")
    source_digest = sha256_file(source_zip)
    return {
        "schemaVersion": 1,
        "channel": channel,
        "groupId": GROUP_ID,
        "artifactId": ARTIFACT_ID,
        "version": version,
        "commit": commit,
        "sourceZip": {"name": source_zip.name, "sha256": source_digest},
        "files": {path: files[path] for path in sorted(files)},
    }


def manifest_checksums(root: Path, version: str) -> Dict[str, str]:
    segment = expected_segment("stable", version)
    files: Dict[str, str] = {}
    for relative in walk_repository(root):
        if not relative.startswith(segment + "/"):
            continue
        path = root / relative
        files[relative] = sha256_file(path)
    return files


def write_signed_manifest(
    root: Path,
    channel: str,
    version: str,
    commit: str,
    source_zip: Path,
    gpg_home: GpgHome,
) -> dict:
    files = manifest_checksums(root, version)
    manifest = build_manifest(channel, version, commit, source_zip, files)
    manifest_path = root / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    gpg_home.sign(manifest_path)
    return manifest


def validate_manifest(
    root: Path,
    channel: str,
    version: str,
    gpg_home: Optional[GpgHome],
    commit: Optional[str] = None,
    source_zip: Optional[Path] = None,
) -> dict:
    manifest_path = root / MANIFEST_NAME
    signature_path = root / MANIFEST_SIGNATURE
    if not manifest_path.is_file():
        raise MavenError(f"publication manifest {MANIFEST_NAME} is missing")
    if not signature_path.is_file():
        raise MavenError(f"manifest signature {MANIFEST_SIGNATURE} is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as error:
        raise MavenError(f"publication manifest is not valid JSON: {error}") from error
    if not isinstance(manifest, dict):
        raise MavenError("publication manifest must be a JSON object")
    expected = {
        "schemaVersion": 1,
        "channel": "stable",
        "groupId": GROUP_ID,
        "artifactId": ARTIFACT_ID,
        "version": version,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise MavenError(f"manifest {key} is {manifest.get(key)!r}, expected {value!r}")
    if channel != "stable":
        raise MavenError("publication manifests are only valid for the stable channel")
    manifest_commit = manifest.get("commit")
    if not isinstance(manifest_commit, str) or not COMMIT_SHA.fullmatch(manifest_commit):
        raise MavenError("manifest commit must be a full 40-character lowercase hex SHA")
    if commit is not None and manifest_commit != commit:
        raise MavenError(f"manifest commit {manifest_commit} does not match expected commit {commit}")
    source = manifest.get("sourceZip")
    if not isinstance(source, dict) or not isinstance(source.get("name"), str):
        raise MavenError("manifest sourceZip is malformed")
    digest = source.get("sha256")
    if not isinstance(digest, str) or not HEX_SHA256.fullmatch(digest):
        raise MavenError("manifest sourceZip.sha256 is not a SHA-256 digest")
    if source_zip is not None:
        actual = sha256_file(source_zip)
        if actual != digest:
            raise MavenError(
                f"manifest sourceZip digest {digest} does not match {source_zip.name} ({actual})"
            )
    listed = manifest.get("files")
    if not isinstance(listed, dict) or not listed:
        raise MavenError("manifest files must be a non-empty object")
    actual_files = manifest_checksums(root, version)
    for relative, value in listed.items():
        if not isinstance(relative, str) or not isinstance(value, str):
            raise MavenError("manifest files entries must map paths to SHA-256 digests")
        normalize_relative(relative)
        if relative not in actual_files:
            raise MavenError(f"manifest lists a missing file: {relative}")
        if not HEX_SHA256.fullmatch(value):
            raise MavenError(f"manifest digest for {relative} is not a SHA-256 digest")
        if actual_files[relative] != value:
            raise MavenError(f"manifest digest mismatch for {relative}")
    extra = sorted(set(actual_files) - set(listed))
    if extra:
        raise MavenError(f"publication repository holds files not covered by the manifest: {', '.join(extra)}")
    if gpg_home is None:
        raise MavenError("a public key is required to verify the signed manifest and artifacts")
    gpg_home.verify(manifest_path, signature_path)
    return manifest


def create_bundle(bundle_path: Path, repo: Path, version: str, *, manifest: bool = True) -> List[str]:
    """Zip the versioned files, plus the signed manifest unless told otherwise."""
    segment = expected_segment("stable", version)
    members: List[str] = []
    for relative in walk_repository(repo):
        if relative.startswith(segment + "/"):
            members.append(relative)
    if not members:
        raise MavenError(f"no versioned files for {version} in {repo}")
    include = members + ([MANIFEST_NAME, MANIFEST_SIGNATURE] if manifest else [])
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for relative in include:
            source = repo / relative
            if not source.is_file():
                raise MavenError(f"missing file for bundle: {relative}")
            info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o644 & 0xFFFF) << 16
            archive.writestr(info, source.read_bytes())
    return include


def extract_bundle(bundle_path: Path, destination: Path) -> None:
    """Safely extract a publication bundle, rejecting unexpected/traversal entries."""
    if not bundle_path.is_file():
        raise MavenError(f"publication bundle not found: {bundle_path}")
    destination.mkdir(parents=True, exist_ok=True)
    seen: set = set()
    with zipfile.ZipFile(bundle_path) as archive:
        for info in archive.infolist():
            name = info.filename
            if name.endswith("/"):
                continue
            normalized = normalize_relative(name)
            if normalized in seen:
                raise MavenError(f"duplicate entry in publication bundle: {normalized}")
            seen.add(normalized)
            # Reject symlinks and other special modes.
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise MavenError(f"symlink rejected in publication bundle: {normalized}")
            if normalized in METADATA_FILES or "/" + METADATA_NAME in normalized:
                raise MavenError(
                    "publication bundle must not carry mutable repository metadata "
                    f"({normalized})"
                )
            target = destination / normalized
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


# ---------------------------------------------------------------------------
# Validation


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def validate_pom_coordinates(data: bytes, version: str) -> None:
    """Require the POM to declare exactly ai.xybrid:xybrid-kotlin:<version>."""
    try:
        project = ET.fromstring(data)
    except ET.ParseError as error:
        raise MavenError(f"{ARTIFACT_ID} {version} POM is not valid XML: {error}") from error
    if _local_name(project.tag) != "project":
        raise MavenError(f"{ARTIFACT_ID} {version} POM has unexpected root <{_local_name(project.tag)}>")
    # Direct children only: a <parent> or <dependency> names other coordinates.
    fields = {_local_name(child.tag): (child.text or "").strip() for child in project}
    declared = (fields.get("groupId"), fields.get("artifactId"), fields.get("version"))
    if declared != (GROUP_ID, ARTIFACT_ID, version):
        raise MavenError(
            f"POM declares {':'.join(str(part) for part in declared)}, expected {GROUP_ID}:{ARTIFACT_ID}:{version}"
        )


def validate_module_coordinates(data: bytes, version: str, files: Iterable[str] = ()) -> None:
    """Require Gradle module metadata to name ai.xybrid:xybrid-kotlin:<version>.

    When ``files`` is given, every file a variant references must be one of
    them (a publication's own artifacts, by name).
    """
    try:
        module = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise MavenError(f"{ARTIFACT_ID} {version} Gradle module metadata is not valid JSON: {error}") from error
    component = module.get("component") if isinstance(module, dict) else None
    if not isinstance(component, dict):
        raise MavenError(f"{ARTIFACT_ID} {version} Gradle module metadata has no component")
    declared = (component.get("group"), component.get("module"), component.get("version"))
    if declared != (GROUP_ID, ARTIFACT_ID, version):
        raise MavenError(
            "Gradle module metadata declares "
            f"{':'.join(str(part) for part in declared)}, expected {GROUP_ID}:{ARTIFACT_ID}:{version}"
        )
    allowed = set(files)
    if not allowed:
        return
    for variant in module.get("variants") or []:
        for entry in variant.get("files") or []:
            for field in ("name", "url"):
                if entry.get(field) not in allowed:
                    raise MavenError(
                        f"Gradle module variant {variant.get('name')!r} references {entry.get(field)!r}, "
                        f"which is not a {ARTIFACT_ID} {version} artifact"
                    )


def _classify(relative: str, channel: str, version: str) -> str:
    segment = expected_segment(channel, version)
    if relative == MANIFEST_NAME:
        return "manifest"
    if relative == MANIFEST_SIGNATURE:
        return "manifest_signature"
    if relative.startswith(segment + "/"):
        name = relative[len(segment) + 1 :]
        base, _algorithm = split_checksum(name)
        original, is_signature = split_signature(base)
        if not original:
            raise MavenError(f"unexpected path in Maven repository: {relative}")
        if is_signature and channel == "preview":
            raise MavenError(f"preview publications must be unsigned: {relative}")
        if not artifact_base_pattern(version).fullmatch(original):
            raise MavenError(f"unexpected file in {ARTIFACT_ID} {version}: {relative}")
        return "versioned"
    if relative.startswith(COORDINATE_PATH + "/"):
        name = relative[len(COORDINATE_PATH) + 1 :]
        base, _algorithm = split_checksum(name)
        unsigned, is_signature = split_signature(base)
        if unsigned == METADATA_NAME and (base == METADATA_NAME or is_signature):
            return "metadata"
        raise MavenError(f"unexpected file under {COORDINATE_PATH}/: {relative}")
    raise MavenError(f"unexpected path outside {COORDINATE_PATH}/: {relative}")


def validate_repository(
    root: Path,
    channel: str,
    version: str,
    *,
    require_signatures: bool = True,
    public_key: Optional[Path] = None,
    allow_unsigned: bool = False,
    check_manifest: bool = False,
    commit: Optional[str] = None,
    source_zip: Optional[Path] = None,
    gpg_home: Optional[GpgHome] = None,
) -> None:
    """Validate coordinates, layout, checksums, signatures and manifest."""
    validate_channel(channel)
    validate_version(channel, version)
    files = walk_repository(root)
    if not files:
        raise MavenError(f"empty Maven repository: {root}")
    kinds: Dict[str, str] = {}
    for relative in files:
        kinds[relative] = _classify(relative, channel, version)
    segment = expected_segment(channel, version)
    versioned = [path for path, kind in kinds.items() if kind == "versioned"]
    if not versioned:
        raise MavenError(f"no {ARTIFACT_ID} {version} artifacts under {segment}/")

    # Every checksum/signature sidecar needs its base, and every base artifact
    # needed for a complete Maven publication must be present.
    present: set = set()
    for relative in versioned:
        path = root / relative
        name = relative[len(segment) + 1 :]
        base, algorithm = split_checksum(name)
        original, is_signature = split_signature(base)
        if not (root / segment / original).is_file():
            raise MavenError(f"sidecar without its file: {relative}")
        if algorithm or is_signature:
            continue
        present.add(original)
    for suffix in REQUIRED_BASE_SUFFIXES:
        expected_name = f"{ARTIFACT_ID}-{version}{suffix}"
        if expected_name not in present:
            raise MavenError(f"missing required publication artifact: {segment}/{expected_name}")
    # The POM and module must describe these coordinates before anything is
    # signed or uploaded: published bytes are immutable, so a corrected file
    # could never replace one that names another version.
    base_name = f"{ARTIFACT_ID}-{version}"
    validate_pom_coordinates((root / segment / f"{base_name}.pom").read_bytes(), version)
    validate_module_coordinates((root / segment / f"{base_name}.module").read_bytes(), version, present)

    # Validate every checksum sidecar and require .sha1 for each artifact and
    # signature file.
    for relative in files:
        path = root / relative
        name = relative.split("/")[-1]
        _base, algorithm = split_checksum(name)
        if algorithm:
            verify_checksum_sidecar(root / relative[: -len(algorithm) - 1], algorithm)
    for relative in files:
        name = relative.split("/")[-1]
        if name == MANIFEST_NAME or name == MANIFEST_SIGNATURE:
            continue
        _base, algorithm = split_checksum(name)
        if algorithm:
            continue
        for algorithm in REQUIRED_CHECKSUMS:
            sidecar = root / (relative + "." + algorithm)
            if not sidecar.is_file():
                raise MavenError(f"missing {algorithm} checksum sidecar for {relative}")

    if channel == "preview":
        if any(kind in ("manifest", "manifest_signature") for kind in kinds.values()):
            raise MavenError("preview publications cannot carry a stable manifest")
        return

    unsigned = allow_unsigned or not require_signatures
    if unsigned:
        if check_manifest:
            raise MavenError("a publication manifest requires signature verification")
        return

    # Stable: signatures are mandatory for every base artifact; verify them.
    if gpg_home is None:
        gpg_home = _verification_home(public_key)
        owns_gpg = True
    else:
        owns_gpg = False
    try:
        for original in sorted(present):
            source = root / segment / original
            signature = source.with_name(source.name + ".asc")
            if not signature.is_file():
                raise MavenError(f"stable publication is missing signature {segment}/{original}.asc")
            gpg_home.verify(source, signature)
        if check_manifest:
            validate_manifest(root, channel, version, gpg_home, commit=commit, source_zip=source_zip)
        elif (root / MANIFEST_NAME).exists() or (root / MANIFEST_SIGNATURE).exists():
            validate_manifest(root, channel, version, gpg_home, commit=commit, source_zip=source_zip)
    finally:
        if owns_gpg:
            gpg_home.close()


def sign_and_finalize_repository(
    root: Path,
    channel: str,
    version: str,
    *,
    gpg_home: GpgHome,
    bundle_out: Optional[Path] = None,
    commit: Optional[str] = None,
    source_zip: Optional[Path] = None,
    public_key_out: Optional[Path] = None,
) -> Optional[Path]:
    validate_version(channel, version)
    if channel != "stable":
        raise MavenError("only stable publications are signed")
    # Nothing is signed until layout, checksums and coordinates are right.
    validate_repository(root, channel, version, require_signatures=False, allow_unsigned=True)
    segment = expected_segment(channel, version)
    base_files: List[Path] = []
    for relative in walk_repository(root):
        if not relative.startswith(segment + "/"):
            continue
        name = relative.split("/")[-1]
        _base, algorithm = split_checksum(name)
        if algorithm:
            continue
        _orig, is_signature = split_signature(name)
        if is_signature:
            continue
        base_files.append(root / relative)
    if not base_files:
        raise MavenError(f"no versioned artifacts to sign under {root / segment}")
    for source in sorted(base_files):
        gpg_home.sign(source)
    # Signatures get checksum sidecars as well; refresh every sidecar.
    for relative in walk_repository(root):
        if relative.startswith(segment + "/"):
            path = root / relative
            name = relative.split("/")[-1]
            _base, algorithm = split_checksum(name)
            if algorithm:
                continue
            write_checksums(path)
    if public_key_out is not None:
        gpg_home.export_public_key(public_key_out)
    if bundle_out is not None:
        if not commit or not source_zip:
            raise MavenError("stable bundle creation requires --commit and --source-zip")
        write_signed_manifest(root, channel, version, commit, source_zip, gpg_home)
        # Verify what we are about to preserve before writing the bundle.
        validate_repository(
            root,
            channel,
            version,
            require_signatures=True,
            check_manifest=True,
            commit=commit,
            source_zip=source_zip,
            gpg_home=gpg_home,
        )
        create_bundle(bundle_out, root, version)
        with tempfile.TemporaryDirectory(prefix="xybrid-maven-bundle-check-") as temporary:
            extracted = Path(temporary) / "repo"
            extract_bundle(bundle_out, extracted)
            validate_repository(
                extracted,
                channel,
                version,
                require_signatures=True,
                check_manifest=True,
                commit=commit,
                source_zip=source_zip,
                gpg_home=gpg_home,
            )
        return bundle_out
    # Validate the signed staging repository too.
    validate_repository(
        root,
        channel,
        version,
        require_signatures=True,
        check_manifest=(root / MANIFEST_NAME).exists(),
        commit=commit,
        source_zip=source_zip,
        gpg_home=gpg_home,
    )
    return None


# ---------------------------------------------------------------------------
# Maven Central, through the Central Portal's Publisher API


def _central_request(
    url: str,
    token: str,
    *,
    method: str = "POST",
    data: Optional[bytes] = None,
    content_type: Optional[str] = None,
    timeout: float = HTTP_TIMEOUT,
) -> Tuple[int, str]:
    """Send one authenticated Publisher API request; return (status, body)."""
    headers = {"Authorization": f"Bearer {token}", "User-Agent": "maven-central-publish/1"}
    if content_type:
        headers["Content-Type"] = content_type
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        try:
            return error.code, error.read().decode("utf-8", "replace")
        except http.client.HTTPException:  # cut short; the status still counts
            return error.code, ""
    except http.client.HTTPException as error:
        raise OSError(f"broken HTTP response: {error!r}") from error


def _on_central(version: str, repository: str) -> bool:
    """Whether Maven Central already serves this version's POM."""
    url = f"{repository}/{COORDINATE_PATH}/{version}/{ARTIFACT_ID}-{version}.pom"
    try:
        _http_get(url, attempts=6)
    except MissingObject:
        return False
    return True


def _central_reports_published(version: str, token: str, api: str) -> bool:
    """Whether the Portal has published this version, which the repository can
    take a while to serve. Best effort: a wrong "no" only costs an upload that
    Central rejects, because a published version is immutable."""
    query = urllib.parse.urlencode({"namespace": GROUP_ID, "name": ARTIFACT_ID, "version": version})
    try:
        status, body = _central_request(f"{api}/published?{query}", token, method="GET")
        return status == 200 and json.loads(body).get("published") is True
    except (OSError, ValueError, AttributeError):
        return False


def _central_upload(archive: Path, version: str, token: str, api: str) -> str:
    """Upload a deployment that publishes itself once valid; return its id."""
    boundary = uuid.uuid4().hex
    body = b"".join(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="bundle"; filename="{archive.name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n".encode("ascii"),
            archive.read_bytes(),
            f"\r\n--{boundary}--\r\n".encode("ascii"),
        )
    )
    query = urllib.parse.urlencode(
        {"name": f"{GROUP_ID}:{ARTIFACT_ID}:{version}", "publishingType": "AUTOMATIC"}
    )
    # No retry: an upload that failed on our side can still have arrived.
    try:
        status, text = _central_request(
            f"{api}/upload?{query}",
            token,
            data=body,
            content_type=f"multipart/form-data; boundary={boundary}",
            timeout=CENTRAL_UPLOAD_TIMEOUT,
        )
    except OSError as error:
        raise MavenError(
            f"the upload to Maven Central failed: {error}. Check {CENTRAL_DEPLOYMENTS} for a deployment of "
            f"{version} before retrying"
        ) from error
    deployment = text.strip()
    if status != 201 or not re.fullmatch(r"[0-9A-Za-z-]+", deployment):
        raise MavenError(f"Maven Central refused the upload (HTTP {status}): {text.strip()[:2000]}")
    return deployment


def _await_central(deployment: str, token: str, api: str, timeout: float, poll: float) -> None:
    """Wait until Central has published the deployment; raise if it failed."""
    where = f"deployment {deployment} ({CENTRAL_DEPLOYMENTS})"
    deadline = time.monotonic() + timeout
    state = "not reported yet"
    while True:
        try:
            status, body = _central_request(f"{api}/status?id={deployment}", token)
        except OSError as error:
            status, body = 0, str(error)
        if status in (401, 403):
            raise MavenError(f"Maven Central refused the credentials while checking {where}: HTTP {status}")
        reported = None
        if status == 200:
            try:
                reported = json.loads(body)
            except ValueError:
                pass
        if isinstance(reported, dict) and reported.get("deploymentState"):
            if reported["deploymentState"] != state:
                state = reported["deploymentState"]
                print(f"Maven Central {deployment}: {state}", flush=True)
            if state == "PUBLISHED":
                return
            if state == "FAILED":
                errors = json.dumps(reported.get("errors"), indent=2, sort_keys=True)
                raise MavenError(f"Maven Central rejected {where}:\n{errors}")
        else:
            # A server error or a dropped connection: the next poll decides.
            print(f"Maven Central {deployment}: no status (HTTP {status})", flush=True)
        if time.monotonic() >= deadline:
            raise MavenError(
                f"Maven Central had not published {where} after {timeout / 60:.0f} minutes; last state: {state}. "
                "Follow it there, and rerun this job once it is published or dropped"
            )
        time.sleep(poll)


def publish_central(
    bundle: Path,
    version: str,
    *,
    username: str,
    password: str,
    public_key: Optional[Path] = None,
    timeout: float = 3600,
    poll: float = CENTRAL_POLL_SECONDS,
    api: str = CENTRAL_API,
    repository: str = CENTRAL_REPOSITORY,
) -> Dict[str, object]:
    """Publish a preserved stable bundle to Maven Central.

    Central gets the versioned files as they were signed and preserved, without
    the bundle's own manifest, which is not a Maven artifact. A version Central
    already has is left alone: it cannot be replaced, and ``verify --bundle``
    checks that it holds these files.
    """
    validate_version("stable", version)
    if not username or not password:
        raise MavenError("MAVEN_CENTRAL_USERNAME and MAVEN_CENTRAL_PASSWORD must be set (a Central Portal user token)")
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    summary: Dict[str, object] = {"version": version, "repositoryUrl": repository}
    with tempfile.TemporaryDirectory(prefix="xybrid-maven-central-") as temporary:
        root = Path(temporary) / "repo"
        extract_bundle(bundle, root)
        validate_repository(root, "stable", version, public_key=public_key, check_manifest=True)
        if _on_central(version, repository) or _central_reports_published(version, token, api):
            summary["outcome"] = "already published"
            return summary
        archive = Path(temporary) / f"{ARTIFACT_ID}-{version}-central.zip"
        summary["files"] = len(create_bundle(archive, root, version, manifest=False))
        deployment = _central_upload(archive, version, token, api)
    print(f"Uploaded {GROUP_ID}:{ARTIFACT_ID}:{version} to Maven Central as deployment {deployment}", flush=True)
    summary["deployment"] = deployment
    _await_central(deployment, token, api, timeout, poll)
    summary["outcome"] = "published"
    return summary


# ---------------------------------------------------------------------------
# Object store abstraction (R2 through the S3 API)


class PreconditionFailed(Exception):
    """A conditional write lost a race with another writer."""


class S3Store:
    """Minimal S3-compatible store used by publish."""

    def __init__(
        self,
        endpoint: str,
        bucket: str,
        access_key: str,
        secret_key: str,
        client: object = None,
    ) -> None:
        if not endpoint or not bucket:
            raise MavenError("R2_MAVEN_ENDPOINT and R2_MAVEN_BUCKET must be set")
        if not access_key or not secret_key:
            raise MavenError("R2_MAVEN_ACCESS_KEY_ID and R2_MAVEN_SECRET_ACCESS_KEY must be set")
        self.bucket = bucket
        if client is None:
            try:
                import boto3  # type: ignore
                from botocore.config import Config  # type: ignore
            except ImportError as error:
                raise MavenError(
                    "boto3 is required for publishing; install tools/scripts/maven-requirements.txt"
                ) from error
            client = boto3.client(
                "s3",
                endpoint_url=endpoint,
                region_name="auto",
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                config=Config(
                    signature_version="s3v4",
                    retries={"max_attempts": 5, "mode": "standard"},
                    s3={"addressing_style": "path"},
                ),
            )
        self.client = client

    @staticmethod
    def _is_precondition(error: Exception) -> bool:
        response = getattr(error, "response", {}) or {}
        code = str((response.get("Error") or {}).get("Code", ""))
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        return status == 412 or code in ("PreconditionFailed", "ConditionalRequestConflict", "412")

    @staticmethod
    def _is_missing(error: Exception) -> bool:
        response = getattr(error, "response", {}) or {}
        code = str((response.get("Error") or {}).get("Code", ""))
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        return status == 404 or code in ("NoSuchKey", "NotFound", "404")

    def get(self, key: str) -> Optional[Tuple[bytes, str]]:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=key)
            data = response["Body"].read()
            etag = str(response.get("ETag", "")).strip('"')
            return data, etag
        except Exception as error:  # ClientError and fake-client errors
            if self._is_missing(error):
                return None
            raise

    def put(
        self,
        key: str,
        data: bytes,
        headers: Dict[str, str],
        *,
        if_none_match: bool = False,
        if_match: Optional[str] = None,
    ) -> None:
        kwargs: Dict[str, object] = {
            "Bucket": self.bucket,
            "Key": key,
            "Body": data,
            "ContentType": headers["ContentType"],
            "CacheControl": headers["CacheControl"],
        }
        if if_none_match:
            kwargs["IfNoneMatch"] = "*"
        if if_match is not None:
            kwargs["IfMatch"] = f'"{if_match}"'
        try:
            self.client.put_object(**kwargs)
        except Exception as error:
            if self._is_precondition(error):
                raise PreconditionFailed(key) from error
            raise


def object_headers(kind: str, relative: str) -> Dict[str, str]:
    if kind == "metadata":
        cache = METADATA_CACHE_CONTROL
    elif kind == "preview":
        cache = PREVIEW_CACHE_CONTROL
    else:
        cache = STABLE_CACHE_CONTROL
    suffix = PurePosixPath(relative).suffix.lower()
    content_type = CONTENT_TYPES.get(suffix, "application/octet-stream")
    return {"ContentType": content_type, "CacheControl": cache}


# ---------------------------------------------------------------------------
# Maven metadata merging/rendering


def _version_key(version: str) -> Tuple[Tuple[int, ...], int, Tuple[Tuple[int, object], ...]]:
    """Sort key: numeric core, a release after its prereleases, and prerelease
    parts compared like SemVer (numbers numerically, before words), so
    0.25.0-rc.10 sorts after 0.25.0-rc.2."""
    core_split = version.split("+", 1)[0]
    if "-" in core_split:
        core, prerelease = core_split.split("-", 1)
        suffix = 0
    else:
        core, prerelease = core_split, ""
        suffix = 1
    numbers = tuple(int(part) if part.isdigit() else 0 for part in core.split("."))
    parts: Tuple[Tuple[int, object], ...] = tuple(
        (0, int(token)) if token.isdigit() else (1, token.lower())
        for token in re.findall(r"[0-9]+|[A-Za-z]+", prerelease)
    )
    return (numbers, suffix, parts)


def parse_metadata(data: bytes) -> dict:
    try:
        root = ET.fromstring(data)
    except ET.ParseError as error:
        raise MavenError(f"existing maven-metadata.xml is not valid XML: {error}") from error
    if root.tag != "metadata":
        raise MavenError(f"existing maven-metadata.xml has unexpected root <{root.tag}>")
    def text(element: ET.Element, name: str) -> Optional[str]:
        found = element.find(name)
        return found.text if found is not None and found.text is not None else None
    group = text(root, "groupId")
    artifact = text(root, "artifactId")
    if group != GROUP_ID or artifact != ARTIFACT_ID:
        raise MavenError(
            f"existing maven-metadata.xml belongs to {group}:{artifact}, expected {GROUP_ID}:{ARTIFACT_ID}"
        )
    versioning = root.find("versioning")
    versions: List[str] = []
    if versioning is not None:
        versions_element = versioning.find("versions")
        if versions_element is not None:
            versions = [child.text for child in versions_element.findall("version") if child.text]
    return {
        "groupId": group,
        "artifactId": artifact,
        "versions": versions,
        "lastUpdated": text(versioning, "lastUpdated") if versioning is not None else None,
        "latest": text(versioning, "latest") if versioning is not None else None,
        "release": text(versioning, "release") if versioning is not None else None,
    }


def render_metadata(versions: Sequence[str], last_updated: Optional[str] = None) -> bytes:
    ordered = sorted(set(versions), key=_version_key)
    if not ordered:
        raise MavenError("cannot render maven-metadata.xml without versions")
    latest = ordered[-1]
    releases = [version for version in ordered if not re.search(r"-[A-Za-z]", version)]
    release = releases[-1] if releases else None
    root = ET.Element("metadata")
    ET.SubElement(root, "groupId").text = GROUP_ID
    ET.SubElement(root, "artifactId").text = ARTIFACT_ID
    versioning = ET.SubElement(root, "versioning")
    ET.SubElement(versioning, "latest").text = latest
    if release:
        ET.SubElement(versioning, "release").text = release
    versions_element = ET.SubElement(versioning, "versions")
    for version in ordered:
        ET.SubElement(versions_element, "version").text = version
    ET.SubElement(versioning, "lastUpdated").text = last_updated or time.strftime("%Y%m%d%H%M%S", time.gmtime())
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def merge_metadata(existing: Optional[bytes], version: str) -> Tuple[bytes, bool]:
    """Merge version into existing metadata. Returns (bytes, changed)."""
    if existing is None:
        return render_metadata([version]), True
    parsed = parse_metadata(existing)
    if version in parsed["versions"]:
        # Preserve the published bytes (including any additional metadata
        # fields) on retries; only sidecars are reconciled by the caller.
        return existing, False
    versions = [*parsed["versions"], version]
    return render_metadata(versions), True


def metadata_key(prefix: str) -> str:
    return f"{prefix}/{COORDINATE_PATH}/{METADATA_NAME}"


# ---------------------------------------------------------------------------
# Publish


def _store_from_environment(endpoint: Optional[str], bucket: Optional[str]) -> S3Store:
    return S3Store(
        endpoint=(endpoint or os.environ.get("R2_MAVEN_ENDPOINT") or "").strip(),
        bucket=(bucket or os.environ.get("R2_MAVEN_BUCKET") or "").strip(),
        access_key=(os.environ.get("R2_MAVEN_ACCESS_KEY_ID") or "").strip(),
        secret_key=(os.environ.get("R2_MAVEN_SECRET_ACCESS_KEY") or "").strip(),
    )


def _publish_immutable_object(
    store: object,
    key: str,
    data: bytes,
    headers: Dict[str, str],
) -> str:
    """Create key iff absent; return 'uploaded' or 'skipped'."""
    existing = store.get(key)  # type: ignore[attr-defined]
    if existing is not None:
        existing_data, _etag = existing
        if existing_data == data:
            return "skipped"
        raise MavenError(
            f"immutable object conflict at {key}: existing content differs from the staged publication"
        )
    try:
        store.put(key, data, headers, if_none_match=True)  # type: ignore[attr-defined]
        return "uploaded"
    except PreconditionFailed:
        # Another writer created it first; succeed only if the bytes match.
        existing = store.get(key)  # type: ignore[attr-defined]
        if existing is None:
            raise MavenError(f"conditional write for {key} failed but the object is still missing")
        existing_data, _etag = existing
        if existing_data == data:
            return "skipped"
        raise MavenError(
            f"immutable object conflict at {key}: another writer published different content"
        )


def publish_repository(
    root: Path,
    channel: str,
    version: str,
    *,
    bundle: Optional[Path] = None,
    dry_run: bool = False,
    base_url: str = DEFAULT_BASE_URL,
    store: object = None,
    endpoint: Optional[str] = None,
    bucket: Optional[str] = None,
    public_key: Optional[Path] = None,
    allow_unsigned: bool = False,
) -> Dict[str, object]:
    """Validate a staged repository or preserved bundle and publish it to R2."""
    validate_channel(channel)
    validate_version(channel, version)
    if channel == "stable" and allow_unsigned:
        raise MavenError("stable publication cannot bypass signature validation")
    prefix = CHANNEL_PREFIX[channel]
    if bundle is not None:
        temporary = tempfile.TemporaryDirectory(prefix="xybrid-maven-publish-")
        extracted = Path(temporary.name) / "repo"
        extract_bundle(bundle, extracted)
        source_root = extracted
        check_manifest = channel == "stable"
        cleanup = temporary
    else:
        source_root = root
        check_manifest = False
        cleanup = None
    try:
        validate_repository(
            source_root,
            channel,
            version,
            require_signatures=(channel == "stable") and not allow_unsigned,
            public_key=public_key,
            allow_unsigned=allow_unsigned,
            check_manifest=check_manifest,
        )
        segment = expected_segment(channel, version)
        files = [
            relative
            for relative in walk_repository(source_root)
            if relative.startswith(segment + "/")
        ]
        # Mutable metadata is deliberately absent from a stable bundle and is
        # never uploaded for previews.
        files = [
            relative
            for relative in files
            if not PurePosixPath(relative).name.startswith(METADATA_NAME)
        ]
        plan = [
            {
                "key": f"{prefix}/{relative}",
                "cacheControl": object_headers(channel, relative)["CacheControl"],
                "bytes": (source_root / relative).stat().st_size,
            }
            for relative in sorted(files)
        ]
        summary: Dict[str, object] = {
            "channel": channel,
            "version": version,
            "prefix": prefix,
            "repositoryUrl": f"{base_url.rstrip('/')}/{prefix}",
            "dryRun": dry_run,
            "objects": len(plan),
        }
        if dry_run:
            print(f"Dry run: {channel} {version} -> s3://<bucket>/{prefix}/")
            for item in plan:
                print(f"  PUT {item['key']} ({item['bytes']} bytes, Cache-Control: {item['cacheControl']})")
            if channel == "stable":
                print(f"  MERGE-AND-PUT {metadata_key(prefix)} (conditional If-Match/None-Match, last)")
            else:
                print("  (previews publish no shared maven-metadata.xml)")
            summary["plan"] = plan
            return summary

        if store is None:
            store = _store_from_environment(endpoint, bucket)
        uploaded = skipped = 0
        for relative in sorted(files):
            data = (source_root / relative).read_bytes()
            outcome = _publish_immutable_object(
                store,
                f"{prefix}/{relative}",
                data,
                object_headers(channel, relative),
            )
            if outcome == "uploaded":
                uploaded += 1
            else:
                skipped += 1
        summary["uploaded"] = uploaded
        summary["skipped"] = skipped

        if channel == "stable":
            metadata_summary = _publish_metadata(store, prefix, version)
            summary["metadata"] = metadata_summary
        return summary
    finally:
        if cleanup is not None:
            cleanup.cleanup()


def _publish_metadata(store: object, prefix: str, version: str) -> Dict[str, object]:
    key = metadata_key(prefix)
    headers = object_headers("metadata", METADATA_NAME)
    last_error: Optional[Exception] = None
    for attempt in range(1, MAX_METADATA_ATTEMPTS + 1):
        current = store.get(key)  # type: ignore[attr-defined]
        existing_bytes = current[0] if current else None
        existing_etag = current[1] if current else None
        merged, changed = merge_metadata(existing_bytes, version)
        target = merged
        if changed:
            try:
                if existing_bytes is None:
                    store.put(key, merged, headers, if_none_match=True)  # type: ignore[attr-defined]
                else:
                    store.put(key, merged, headers, if_match=existing_etag)  # type: ignore[attr-defined]
            except PreconditionFailed:
                time.sleep(min(0.05 * attempt, 0.5))
                continue
        # Reconcile sidecars for the metadata object that is actually live.
        current = store.get(key)  # type: ignore[attr-defined]
        if current is None:
            continue
        live_bytes, live_etag = current
        if live_bytes != target:
            # Another writer updated metadata between our write and read.
            time.sleep(min(0.05 * attempt, 0.5))
            continue
        try:
            for algorithm in CHECKSUM_ORDER:
                sidecar_key = key + "." + algorithm
                digest = checksum_bytes(live_bytes, algorithm).encode("utf-8")
                store.put(sidecar_key, digest, headers)  # type: ignore[attr-defined]
        except Exception as error:  # noqa: BLE001 - the next attempt rewrites every sidecar
            # A failed write can leave a sidecar describing older metadata;
            # retry so the sidecars end up matching the live bytes.
            last_error = error
            time.sleep(min(0.05 * attempt, 0.5))
            continue
        # Confirm metadata did not change while the sidecars were written.
        confirmed = store.get(key)  # type: ignore[attr-defined]
        if confirmed is None or confirmed[0] != live_bytes:
            time.sleep(min(0.05 * attempt, 0.5))
            continue
        return {
            "key": key,
            "changed": changed,
            "attempts": attempt,
            "versions": parse_metadata(live_bytes)["versions"],
        }
    if last_error is not None:
        raise MavenError(
            f"could not write the checksum sidecars of {key} after {MAX_METADATA_ATTEMPTS} attempts: {last_error}; "
            "re-run the publication to reconcile them"
        ) from last_error
    raise MavenError(
        f"could not update {key} after {MAX_METADATA_ATTEMPTS} attempts because of concurrent writers"
    )


# ---------------------------------------------------------------------------
# Stage / validate CLI helpers


def run_gradle_staging(channel: str, version: str, staging_dir: Path, gradle_task: str) -> None:
    validate_channel(channel)
    validate_version(channel, version)
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    gradlew = KOTLIN_DIR / "gradlew"
    if not gradlew.is_file():
        raise MavenError(f"Gradle wrapper not found: {gradlew}")
    command = [str(gradlew), gradle_task, "--console=plain"]
    if channel == "preview":
        command.append(f"-PxybridPreviewVersion={version}")
    environment = dict(os.environ)
    environment.setdefault("GRADLE_OPTS", "-Dorg.gradle.daemon=false")
    subprocess.run(command, cwd=KOTLIN_DIR, env=environment, check=True)
    # Gradle always writes build/maven-staging; move it to a requested
    # directory elsewhere.
    if staging_dir.resolve() != DEFAULT_STAGING_DIR.resolve():
        if not DEFAULT_STAGING_DIR.is_dir():
            raise MavenError(f"Gradle did not write the staging repository: {DEFAULT_STAGING_DIR}")
        staging_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(DEFAULT_STAGING_DIR), str(staging_dir))


def stage(
    channel: str,
    version: str,
    *,
    staging_dir: Path = DEFAULT_STAGING_DIR,
    no_gradle: bool = False,
    gradle_task: str = DEFAULT_GRADLE_TASK,
    sign: bool = False,
    allow_unsigned: bool = False,
    bundle_out: Optional[Path] = None,
    commit: Optional[str] = None,
    source_zip: Optional[Path] = None,
    public_key_out: Optional[Path] = None,
    trusted_keys: Optional[Path] = None,
) -> Dict[str, object]:
    validate_channel(channel)
    validate_version(channel, version)
    if not no_gradle:
        run_gradle_staging(channel, version, staging_dir, gradle_task)
    if not staging_dir.is_dir():
        raise MavenError(f"staging repository not found: {staging_dir}")

    summary: Dict[str, object] = {
        "channel": channel,
        "version": version,
        "stagingDir": str(staging_dir),
    }
    if channel == "preview":
        if bundle_out is not None:
            raise MavenError("publication bundles are only created for stable releases")
        validate_repository(staging_dir, channel, version, require_signatures=False)
        summary["files"] = [relative for relative in walk_repository(staging_dir)]
        return summary

    # Stable: clean old manifest/signature sidecars before re-signing, so a
    # staging directory cannot mix bytes from two runs.
    for stale in (staging_dir / MANIFEST_NAME, staging_dir / MANIFEST_SIGNATURE):
        if stale.exists():
            stale.unlink()
    # A signature goes together with its checksum sidecars, or validation
    # would find sidecars of a deleted file.
    for relative in walk_repository(staging_dir):
        if not relative.startswith(expected_segment(channel, version) + "/"):
            continue
        base, _algorithm = split_checksum(PurePosixPath(relative).name)
        if base.endswith(".asc"):
            (staging_dir / relative).unlink()

    has_material = _signing_material() is not None
    must_sign = sign or bundle_out is not None or (not allow_unsigned and has_material)
    if must_sign or not allow_unsigned:
        if not has_material:
            raise MavenError(
                "stable staging requires GPG signing credentials "
                "(GPG_PRIVATE_KEY/GPG_PASSPHRASE or ORG_GRADLE_PROJECT_signingInMemoryKey)"
            )
        if bundle_out is not None:
            if commit is None or source_zip is None:
                raise MavenError("stable bundle staging requires --commit and --source-zip")
            if not source_zip.is_file():
                raise MavenError(f"source zip not found: {source_zip}")
        with GpgHome() as home:
            home.import_signing_key()
            ensure_trusted_signing_key(home, trusted_keys)
            if public_key_out is not None:
                home.export_public_key(public_key_out)
            result = sign_and_finalize_repository(
                staging_dir,
                channel,
                version,
                gpg_home=home,
                bundle_out=bundle_out,
                commit=commit,
                source_zip=source_zip,
                public_key_out=None,
            )
        summary["signed"] = True
        if result is not None:
            summary["bundle"] = str(result)
    else:
        validate_repository(
            staging_dir, channel, version, require_signatures=False, allow_unsigned=True
        )
        summary["signed"] = False
    summary["files"] = [
        relative
        for relative in walk_repository(staging_dir)
        if relative.startswith(expected_segment(channel, version) + "/")
    ]
    return summary


# ---------------------------------------------------------------------------
# Post-publication verification


def repository_url(base_url: str, channel: str) -> str:
    validate_channel(channel)
    base = base_url.rstrip("/")
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise MavenError(f"invalid Maven base URL: {base_url!r}")
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" and host not in ("localhost", "127.0.0.1", "::1"):
        raise MavenError("public repository verification requires HTTPS (except for localhost tests)")
    return f"{base}/{CHANNEL_PREFIX[channel]}"


def _http_get(url: str, *, attempts: int = 3) -> bytes:
    last_error: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        # The CDN in front of Maven Central keeps a 404 for up to an hour. A
        # query of its own makes each request read the repository instead, and
        # leaves no cached 404 on the URL that Gradle and later jobs use.
        request = urllib.request.Request(
            f"{url}?{uuid.uuid4().hex}", headers={"User-Agent": "xybrid-maven-verify/1"}
        )
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
                if response.status != 200:
                    raise MavenError(f"HTTP {response.status} for {url}")
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise MissingObject(f"missing published object: {url}") from error
            last_error = error
        except (http.client.HTTPException, OSError) as error:
            last_error = error
        if attempt != attempts:
            time.sleep(0.5 * 2 ** (attempt - 1))
    raise Unreachable(f"could not fetch {url}: {last_error!r}")


def _verify_downloaded_checksums(
    artifacts: Path, relative: str, object_url: str, *, required: Sequence[str]
) -> None:
    path = artifacts / relative
    data = path.read_bytes()
    name = PurePosixPath(relative).name
    fetched = 0
    for algorithm in CHECKSUM_ORDER:
        sidecar_url = f"{object_url.rstrip('/')}/{name}.{algorithm}"
        try:
            sidecar = _http_get(sidecar_url).decode("utf-8").strip().lower()
        except MavenError as error:
            if algorithm in required:
                raise type(error)(f"missing required checksum {relative}.{algorithm}: {error}") from error
            continue
        fetched += 1
        actual = checksum_bytes(data, algorithm)
        if sidecar != actual:
            raise MavenError(f"published checksum mismatch for {relative}.{algorithm}")
    if not fetched:
        raise MavenError(f"no checksum sidecars published for {relative}")


def verify_gradle_resolution(repository: str, version: str, expected_aar: Path) -> None:
    """Resolve ai.xybrid:xybrid-kotlin through a clean Gradle home."""
    gradle = shutil.which("gradle")
    if not gradle:
        wrapper = KOTLIN_DIR / "gradlew"
        if not wrapper.is_file():
            raise MavenError("gradle is required for dependency resolution verification")
        gradle = str(wrapper)
    with tempfile.TemporaryDirectory(prefix="xybrid-maven-resolve-") as temporary:
        project = Path(temporary) / "project"
        project.mkdir()
        (project / "settings.gradle.kts").write_text(
            f'''dependencyResolutionManagement {{
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {{
        maven {{
            url = uri("{repository}")
            content {{ includeGroup("{GROUP_ID}") }}
        }}
        google {{
            content {{ excludeGroup("{GROUP_ID}") }}
        }}
        mavenCentral {{
            content {{ excludeGroup("{GROUP_ID}") }}
        }}
    }}
}}
rootProject.name = "xybrid-maven-verify"
''',
            encoding="utf-8",
        )
        (project / "build.gradle.kts").write_text(
            f'''plugins {{ java }}
val xybrid by configurations.creating {{
    isCanBeConsumed = false
    isCanBeResolved = true
}}
dependencies {{ add("xybrid", "{GROUP_ID}:{ARTIFACT_ID}:{version}") }}
tasks.register("resolveXybrid") {{
    doLast {{
        val resolved = xybrid.resolve()
        val aar = resolved.firstOrNull {{ it.name == "{ARTIFACT_ID}-{version}.aar" }}
            ?: error("ai.xybrid:xybrid-kotlin:{version} did not resolve its AAR")
        println("XYBRID_RESOLVED_AAR=" + aar.absolutePath)
        resolved.forEach {{ println("XYBRID_RESOLVED_FILE=" + it.absolutePath) }}
    }}
}}
''',
            encoding="utf-8",
        )
        gradle_home = Path(temporary) / "gradle-home"
        environment = dict(os.environ)
        environment["GRADLE_USER_HOME"] = str(gradle_home)
        result = subprocess.run(
            [gradle, "--no-daemon", "--console=plain", "resolveXybrid"],
            cwd=project,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode != 0:
            raise MavenError(
                "Gradle resolution of "
                f"{GROUP_ID}:{ARTIFACT_ID}:{version} from {repository} failed:\n{result.stdout[-4000:]}"
            )
        resolved_lines = [
            line.split("XYBRID_RESOLVED_AAR=", 1)[1].strip()
            for line in result.stdout.splitlines()
            if line.startswith("XYBRID_RESOLVED_AAR=")
        ]
        if not resolved_lines:
            raise MavenError("Gradle did not report the resolved Xybrid AAR")
        resolved = Path(resolved_lines[0])
        if not resolved.is_file():
            raise MavenError(f"Gradle reported a missing resolved AAR: {resolved}")
        if sha256_file(resolved) != sha256_file(expected_aar):
            raise MavenError("Gradle resolved different AAR bytes from the published artifact")


def verify_aar(aar: Path, version: str) -> None:
    try:
        with zipfile.ZipFile(aar) as archive:
            names = set(archive.namelist())
    except zipfile.BadZipFile as error:
        raise MavenError(f"published AAR is not a valid zip: {aar.name}") from error
    for abi in EXPECTED_ANDROID_ABIS:
        expected = f"jni/{abi}/{REQUIRED_NATIVE_LIBRARY}"
        if expected not in names:
            raise MavenError(f"published AAR is missing {expected}")
    expected_pom = f"^<!--|{ARTIFACT_ID}"  # not used; POM validated separately
    del expected_pom, version


def verify_repository(
    channel: str,
    version: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
    public_key: Optional[Path] = None,
    resolve: bool = True,
    central: Optional[str] = None,
    bundle: Optional[Path] = None,
) -> Dict[str, object]:
    """Verify a publication the way a consumer downloads it.

    With ``bundle``, the published artifacts must also be the ones preserved in
    it: someone else's upload of the same version can be complete and validly
    signed too.

    ``central`` is the root of Maven Central, checked instead of the Xybrid
    repository under ``base_url``. Central rebuilds maven-metadata.xml on its
    own schedule, after the version resolves, so it is not checked there.
    """
    validate_channel(channel)
    validate_version(channel, version)
    if central is not None and channel != "stable":
        raise MavenError("only stable releases are published to Maven Central")
    repository = central or repository_url(base_url, channel)
    url_base = f"{repository}/{COORDINATE_PATH}/{version}"
    segment = expected_segment(channel, version)
    summary: Dict[str, object] = {
        "channel": channel,
        "version": version,
        "repositoryUrl": repository,
    }
    with tempfile.TemporaryDirectory(prefix="xybrid-maven-verify-") as temporary:
        artifacts = Path(temporary) / "artifacts"
        artifacts.mkdir()
        # Required base artifacts. Sources and Javadoc are part of a complete
        # publication; a missing one fails verification.
        bases = [
            f"{ARTIFACT_ID}-{version}{suffix}" for suffix in REQUIRED_BASE_SUFFIXES
        ]
        for name in bases:
            relative = f"{segment}/{name}"
            data = _http_get(f"{url_base}/{name}")
            target = artifacts / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            _verify_downloaded_checksums(artifacts, relative, url_base, required=REQUIRED_CHECKSUMS)
        if channel == "stable":
            with _verification_home(public_key) as home:
                for name in bases:
                    signature_url = f"{url_base}/{name}.asc"
                    signature = artifacts / segment / (name + ".asc")
                    signature.write_bytes(_http_get(signature_url))
                    relative = f"{segment}/{name}.asc"
                    _verify_downloaded_checksums(
                        artifacts, relative, url_base, required=REQUIRED_CHECKSUMS
                    )
                    home.verify(artifacts / segment / name, signature)
        if bundle is not None:
            preserved = Path(temporary) / "preserved"
            extract_bundle(bundle, preserved)
            for name in bases:
                kept = preserved / segment / name
                if not kept.is_file() or sha256_file(kept) != sha256_file(artifacts / segment / name):
                    raise MavenError(
                        f"the published {name} is not the one in {bundle.name}. A published version cannot be "
                        "replaced, so this needs a new version, not a retry"
                    )
            summary["matchesBundle"] = True
        # POM coordinates, module metadata, and metadata.xml for stable.
        validate_pom_coordinates((artifacts / segment / f"{ARTIFACT_ID}-{version}.pom").read_bytes(), version)
        module_bytes = (artifacts / segment / f"{ARTIFACT_ID}-{version}.module").read_bytes()
        validate_module_coordinates(module_bytes, version)
        module = json.loads(module_bytes.decode("utf-8"))
        aar_for_module = artifacts / segment / f"{ARTIFACT_ID}-{version}.aar"
        for variant in module.get("variants", []):
            for entry in variant.get("files", []):
                if entry.get("name") not in (f"{ARTIFACT_ID}-{version}.aar",):
                    continue
                aar_bytes = aar_for_module.read_bytes()
                for algorithm in CHECKSUM_ORDER:
                    recorded = entry.get(algorithm)
                    if recorded is not None and recorded.lower() != checksum_bytes(aar_bytes, algorithm):
                        raise MavenError(
                            f"published Gradle module metadata has a stale {algorithm} checksum for the AAR"
                        )
        check_metadata = channel == "stable" and central is None
        if check_metadata:
            metadata = _http_get(f"{repository}/{COORDINATE_PATH}/{METADATA_NAME}")
            metadata_path = artifacts / COORDINATE_PATH / METADATA_NAME
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata_path.write_bytes(metadata)
            _verify_downloaded_checksums(
                artifacts,
                f"{COORDINATE_PATH}/{METADATA_NAME}",
                f"{repository}/{COORDINATE_PATH}",
                required=REQUIRED_CHECKSUMS,
            )
            parsed = parse_metadata(metadata)
            if version not in parsed["versions"]:
                raise MavenError(f"maven-metadata.xml does not list {version}")
        aar = artifacts / segment / f"{ARTIFACT_ID}-{version}.aar"
        verify_aar(aar, version)
        summary["verifiedFiles"] = len(bases) + len(bases) + (1 if check_metadata else 0)
        if resolve:
            verify_gradle_resolution(repository, version, aar)
            summary["gradleResolution"] = True
        else:
            summary["gradleResolution"] = False
        return summary


# ---------------------------------------------------------------------------
# CLI


def _default_staging() -> Path:
    return DEFAULT_STAGING_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="maven.py",
        description="Stage, validate, publish and verify the Xybrid Android Maven repository.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    public_key = subparsers.add_parser("public-key", help="export the signing key's public key from the environment")
    public_key.add_argument("--output", type=Path, required=True)

    preview = subparsers.add_parser("preview-version", help="derive a preview version from commit and run id")
    preview.add_argument("--workspace-version", default=None)
    preview.add_argument("--commit", required=True)
    preview.add_argument("--run-id", required=True)

    stage_parser = subparsers.add_parser("stage", help="generate a local staging repository via Gradle")
    stage_parser.add_argument("--channel", choices=tuple(CHANNEL_PREFIX), required=True)
    stage_parser.add_argument("--version", default=None)
    stage_parser.add_argument("--staging-dir", type=Path, default=None)
    stage_parser.add_argument("--no-gradle", action="store_true")
    stage_parser.add_argument("--gradle-task", default=DEFAULT_GRADLE_TASK)
    stage_parser.add_argument("--sign", action="store_true")
    stage_parser.add_argument("--allow-unsigned", action="store_true")
    stage_parser.add_argument("--bundle-out", type=Path, default=None)
    stage_parser.add_argument("--commit", default=None)
    stage_parser.add_argument("--source-zip", type=Path, default=None)
    stage_parser.add_argument("--public-key-out", type=Path, default=None)
    stage_parser.add_argument(
        "--trusted-keys", type=Path, default=None,
        help=f"public keys allowed to sign (default: {TRUSTED_SIGNING_KEYS.relative_to(REPO_ROOT)})",
    )
    stage_parser.add_argument("--commit-for-preview", default=None)
    stage_parser.add_argument("--run-id", default=None)

    validate_parser = subparsers.add_parser("validate", help="validate a staged Maven repository")
    validate_parser.add_argument("--channel", choices=tuple(CHANNEL_PREFIX), required=True)
    validate_parser.add_argument("--version", required=True)
    validate_parser.add_argument("--repo", "--staging-dir", dest="repo", type=Path, default=None)
    validate_parser.add_argument("--allow-unsigned", action="store_true")
    validate_parser.add_argument(
        "--public-key", type=Path, default=None,
        help=f"keys that verify stable signatures (default: GPG_PUBLIC_KEY, else {TRUSTED_SIGNING_KEYS.relative_to(REPO_ROOT)})",
    )
    validate_parser.add_argument("--bundle", action="store_true")
    validate_parser.add_argument("--commit", default=None)
    validate_parser.add_argument("--source-zip", type=Path, default=None)

    central_parser = subparsers.add_parser(
        "publish-central",
        help="publish a preserved stable bundle to Maven Central and wait for it",
        description="Reads a Central Portal user token from MAVEN_CENTRAL_USERNAME and MAVEN_CENTRAL_PASSWORD.",
    )
    central_parser.add_argument("--version", required=True)
    central_parser.add_argument("--bundle", type=Path, required=True)
    central_parser.add_argument(
        "--public-key", type=Path, default=None,
        help=f"keys that verify stable signatures (default: GPG_PUBLIC_KEY, else {TRUSTED_SIGNING_KEYS.relative_to(REPO_ROOT)})",
    )
    central_parser.add_argument("--timeout-minutes", type=float, default=60)

    publish_parser = subparsers.add_parser("publish", help="publish to R2 (or print a dry-run plan)")
    publish_parser.add_argument("--channel", choices=tuple(CHANNEL_PREFIX), required=True)
    publish_parser.add_argument("--version", required=True)
    publish_parser.add_argument("--repo", "--staging-dir", dest="repo", type=Path, default=None)
    publish_parser.add_argument("--bundle", type=Path, default=None)
    publish_parser.add_argument("--dry-run", action="store_true")
    publish_parser.add_argument("--base-url", default=os.environ.get("MAVEN_BASE_URL") or DEFAULT_BASE_URL)
    publish_parser.add_argument(
        "--public-key", type=Path, default=None,
        help=f"keys that verify stable signatures (default: GPG_PUBLIC_KEY, else {TRUSTED_SIGNING_KEYS.relative_to(REPO_ROOT)})",
    )
    publish_parser.add_argument("--allow-unsigned", action="store_true")
    publish_parser.add_argument("--endpoint", default=None)
    publish_parser.add_argument("--bucket", default=None)

    verify_parser = subparsers.add_parser("verify", help="verify the public repository through HTTPS")
    verify_parser.add_argument("--channel", choices=tuple(CHANNEL_PREFIX), required=True)
    verify_parser.add_argument("--version", required=True)
    verify_parser.add_argument("--base-url", default=os.environ.get("MAVEN_BASE_URL") or DEFAULT_BASE_URL)
    verify_parser.add_argument(
        "--public-key", type=Path, default=None,
        help=f"keys that verify stable signatures (default: GPG_PUBLIC_KEY, else {TRUSTED_SIGNING_KEYS.relative_to(REPO_ROOT)})",
    )
    verify_parser.add_argument("--skip-gradle", action="store_true")
    verify_parser.add_argument(
        "--central", action="store_true", help="verify Maven Central instead of the Xybrid repository"
    )
    verify_parser.add_argument(
        "--wait-minutes", type=float, default=0, help="keep retrying this long while files are still missing"
    )
    verify_parser.add_argument(
        "--bundle", type=Path, default=None, help="preserved bundle the published artifacts must match"
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "public-key":
            with GpgHome() as home:
                home.import_signing_key()
                home.export_public_key(args.output)
            print(f"Exported signing public key to {args.output}")
        elif args.command == "preview-version":
            base = args.workspace_version or workspace_version()
            print(derive_preview_version(base, args.commit, args.run_id))
        elif args.command == "stage":
            version = args.version
            if version is None:
                if args.channel == "preview":
                    commit = args.commit_for_preview or args.commit
                    if not commit or not args.run_id:
                        raise MavenError("preview staging requires --commit and --run-id (or --version)")
                    version = derive_preview_version(workspace_version(), commit, args.run_id)
                else:
                    version = workspace_version()
            staging_dir = args.staging_dir or _default_staging()
            summary = stage(
                args.channel,
                version,
                staging_dir=staging_dir,
                no_gradle=args.no_gradle,
                gradle_task=args.gradle_task,
                sign=args.sign,
                allow_unsigned=args.allow_unsigned,
                bundle_out=args.bundle_out,
                commit=args.commit,
                source_zip=args.source_zip,
                public_key_out=args.public_key_out,
                trusted_keys=args.trusted_keys,
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
        elif args.command == "validate":
            repo = args.repo or _default_staging()
            if args.bundle:
                with tempfile.TemporaryDirectory(prefix="xybrid-maven-validate-") as temporary:
                    extracted = Path(temporary) / "repo"
                    extract_bundle(repo, extracted)
                    validate_repository(
                        extracted,
                        args.channel,
                        args.version,
                        require_signatures=True,
                        public_key=args.public_key,
                        check_manifest=True,
                        commit=args.commit,
                        source_zip=args.source_zip,
                    )
            else:
                validate_repository(
                    repo,
                    args.channel,
                    args.version,
                    require_signatures=args.channel == "stable" and not args.allow_unsigned,
                    public_key=args.public_key,
                    allow_unsigned=args.allow_unsigned,
                    check_manifest=False,
                )
            print(f"OK: {args.channel} {args.version} validated at {repo}")
        elif args.command == "publish-central":
            summary = publish_central(
                args.bundle,
                args.version,
                username=os.environ.get("MAVEN_CENTRAL_USERNAME", "").strip(),
                password=os.environ.get("MAVEN_CENTRAL_PASSWORD", "").strip(),
                public_key=args.public_key,
                timeout=args.timeout_minutes * 60,
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
        elif args.command == "publish":
            repo = args.repo or _default_staging()
            summary = publish_repository(
                repo,
                args.channel,
                args.version,
                bundle=args.bundle,
                dry_run=args.dry_run,
                base_url=args.base_url,
                endpoint=args.endpoint,
                bucket=args.bucket,
                public_key=args.public_key,
                allow_unsigned=args.allow_unsigned,
            )
            if args.dry_run:
                if not summary.get("plan"):
                    pass
            else:
                print(json.dumps(summary, indent=2, sort_keys=True))
        elif args.command == "verify":
            deadline = time.monotonic() + args.wait_minutes * 60
            while True:
                try:
                    summary = verify_repository(
                        args.channel,
                        args.version,
                        base_url=args.base_url,
                        public_key=args.public_key,
                        resolve=not args.skip_gradle,
                        central=CENTRAL_REPOSITORY if args.central else None,
                        bundle=args.bundle,
                    )
                    break
                except (MissingObject, Unreachable) as error:
                    if time.monotonic() >= deadline:
                        raise
                    print(f"Not complete yet, checking again in 30 s: {error}", flush=True)
                    time.sleep(30)
            print(json.dumps(summary, indent=2, sort_keys=True))
            print(f"OK: {args.channel} {args.version} verified at {summary['repositoryUrl']}")
    except MavenError as error:
        print(f"maven.py: error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
