"""Tests for tools/scripts/maven.py, the Android Maven publisher.

The network path is exercised against an in-memory S3 store with conditional
write semantics and against localhost HTTP servers, one of which stands in for
Maven Central's Publisher API; signing tests skip when gpg is not installed. No
real R2 or Central account and no production credentials are used.
"""

from __future__ import annotations

import base64
import contextlib
import email
import functools
import hashlib
import http.server
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "scripts"))

import maven  # noqa: E402

STABLE_VERSION = "0.25.0"
PREVIEW_VERSION = "0.25.0-dev.abcdef123456.42"
COMMIT = "abcdef1234567890abcdef1234567890abcdef12"


def make_aar(version: str, extra: bytes = b"") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("AndroidManifest.xml", '<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="ai.xybrid"/>')
        for abi in maven.EXPECTED_ANDROID_ABIS:
            archive.writestr(f"jni/{abi}/libxybrid_bolt.so", b"native-" + abi.encode() + extra)
    return buffer.getvalue()


def make_repo(root: Path, version: str, *, channel: str, metadata_versions=()) -> Path:
    segment = root / maven.COORDINATE_PATH / version
    segment.mkdir(parents=True, exist_ok=True)
    base = maven.ARTIFACT_ID + "-" + version
    (segment / f"{base}.aar").write_bytes(make_aar(version, version.encode()))
    (segment / f"{base}.pom").write_text(
        f"<project><groupId>ai.xybrid</groupId><artifactId>xybrid-kotlin</artifactId>"
        f"<version>{version}</version></project>\n",
        encoding="utf-8",
    )
    (segment / f"{base}.module").write_text(
        json.dumps(
            {
                "formatVersion": "1.1",
                "component": {"group": "ai.xybrid", "module": "xybrid-kotlin", "version": version},
                "variants": [],
            }
        ),
        encoding="utf-8",
    )
    for suffix in ("-sources.jar", "-javadoc.jar"):
        with zipfile.ZipFile(segment / f"{base}{suffix}", "w") as archive:
            archive.writestr("META-INF/MANIFEST.MF", "Manifest-Version: 1.0\n")
    for path in sorted(segment.iterdir()):
        if path.name.endswith((".md5", ".sha1", ".sha256", ".sha512", ".asc")):
            continue
        maven.write_checksums(path)
    if metadata_versions:
        metadata = root / maven.COORDINATE_PATH / maven.METADATA_NAME
        metadata.write_bytes(maven.render_metadata(list(metadata_versions), "20250101000000"))
        maven.write_checksums(metadata)
    return root


def gpg_available() -> bool:
    return shutil.which("gpg") is not None


@functools.lru_cache(maxsize=1)
def test_signing_key():
    """(private armored key, public armored key) from a disposable key."""
    with tempfile.TemporaryDirectory() as directory:
        env = {**os.environ, "GNUPGHOME": directory}
        os.chmod(directory, 0o700)
        subprocess.run(
            [
                "gpg", "--batch", "--passphrase", "", "--quick-generate-key",
                "Xybrid Maven Test <maven-test@example.invalid>", "ed25519", "sign", "1d",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        private = subprocess.run(
            ["gpg", "--batch", "--armor", "--export-secret-keys", "maven-test@example.invalid"],
            env=env, stdout=subprocess.PIPE, check=True,
        ).stdout.decode()
        public = subprocess.run(
            ["gpg", "--batch", "--armor", "--export", "maven-test@example.invalid"],
            env=env, stdout=subprocess.PIPE, check=True,
        ).stdout.decode()
        return private, public


def write_public_key(directory: Path) -> Path:
    path = directory / "public-key.asc"
    path.write_text(test_signing_key()[1], encoding="utf-8")
    return path


def stable_signed_repo(version: str, *, extra: bytes = b"", metadata_versions=()) -> tuple[Path, Path, Path]:
    """A signed stable staging repo, its source zip and its public key path."""
    work = Path(tempfile.mkdtemp(prefix="xybrid-maven-test-"))
    repo = make_repo(work / "repo", version, channel="stable", metadata_versions=metadata_versions)
    source_zip = work / f"xybrid-android-v{version}.zip"
    source_zip.write_bytes(b"source zip " + version.encode())
    public_key = write_public_key(work)
    private, _public = test_signing_key()
    with mock.patch.dict(
        os.environ,
        {"GPG_PRIVATE_KEY": private, "GPG_PASSPHRASE": ""},
        clear=False,
    ):
        maven.stage(
            "stable",
            version,
            staging_dir=repo,
            no_gradle=True,
            bundle_out=work / f"xybrid-maven-v{version}.zip",
            commit=COMMIT,
            source_zip=source_zip,
            public_key_out=public_key,
            trusted_keys=public_key,
        )
    return repo, source_zip, public_key


class FakeStore:
    """In-memory S3 store with conditional-write semantics."""

    def __init__(self) -> None:
        self.objects = {}
        self.etags = {}
        self.calls = []
        self.hooks = []

    def get(self, key):
        if key not in self.objects:
            return None
        return self.objects[key], self.etags[key]

    def put(self, key, data, headers, *, if_none_match=False, if_match=None):
        self.calls.append(
            {
                "key": key,
                "if_none_match": if_none_match,
                "if_match": if_match,
                "headers": dict(headers),
                "data": data,
            }
        )
        for hook in list(self.hooks):
            if hook(self, key, data, headers, if_none_match, if_match):
                return
        if if_none_match and key in self.objects:
            raise maven.PreconditionFailed(key)
        if if_match is not None and self.etags.get(key) != if_match:
            raise maven.PreconditionFailed(key)
        self.objects[key] = data
        self.etags[key] = hashlib.md5(data).hexdigest()
        self.calls[-1]["applied"] = True

    def dump(self, directory: Path, prefix: str = "") -> Path:
        for key, data in self.objects.items():
            if not key.startswith(prefix):
                continue
            target = directory / key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return directory

    def keys(self, prefix: str):
        return sorted(key for key in self.objects if key.startswith(prefix))


class VersionAndPathTests(unittest.TestCase):
    def test_channels_have_fixed_prefixes_and_versions(self):
        self.assertEqual(maven.CHANNEL_PREFIX, {"stable": "releases", "preview": "previews"})
        self.assertEqual(maven.validate_version("stable", "0.25.0"), "0.25.0")
        self.assertEqual(maven.validate_version("stable", "0.25.0-rc.1"), "0.25.0-rc.1")
        self.assertEqual(maven.validate_version("preview", PREVIEW_VERSION), PREVIEW_VERSION)
        with self.assertRaises(maven.MavenError):
            maven.validate_version("nightly", "0.25.0")
        with self.assertRaises(maven.MavenError):
            maven.validate_version("preview", "0.25.0")
        with self.assertRaises(maven.MavenError):
            maven.validate_version("preview", "0.25.0-dev.ABCDEF123456.42")
        with self.assertRaises(maven.MavenError):
            maven.validate_version("stable", "0.25.0-dev.abcdef123456.42")
        with self.assertRaises(maven.MavenError):
            maven.validate_version("stable", "../0.25.0")

    def test_preview_version_is_unique_from_workspace_commit_and_run(self):
        self.assertEqual(
            maven.derive_preview_version("0.25.0", COMMIT, "123456"),
            "0.25.0-dev.abcdef123456.123456",
        )
        self.assertNotEqual(
            maven.derive_preview_version("0.25.0", COMMIT, "1"),
            maven.derive_preview_version("0.25.0", COMMIT, "2"),
        )
        with self.assertRaises(maven.MavenError):
            maven.derive_preview_version("0.25.0", "abc", "1")
        # A release candidate on master previews as its numeric core.
        self.assertEqual(
            maven.derive_preview_version("0.25.0-rc.1", COMMIT, "7"),
            "0.25.0-dev.abcdef123456.7",
        )
        with self.assertRaises(maven.MavenError):
            maven.derive_preview_version("0.25.0-dev.abcdef123456.1", COMMIT, "1")

    def test_repository_paths_reject_traversal_absolute_and_backslashes(self):
        for path in ("../x", "a/../../x", "/abs", "a\\b", "a//b", "a/./b", ""):
            with self.subTest(path=path), self.assertRaises(maven.MavenError):
                maven.normalize_relative(path)

    def test_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
            target = root / maven.COORDINATE_PATH / PREVIEW_VERSION / f"{maven.ARTIFACT_ID}-{PREVIEW_VERSION}.pom"
            link = root / "a-link"
            link.symlink_to(target)
            with self.assertRaisesRegex(maven.MavenError, "symlink"):
                maven.validate_repository(root, "preview", PREVIEW_VERSION, require_signatures=False)

    def test_unknown_paths_and_wrong_version_are_rejected(self):
        # A valid preview version, so validation reaches the path checks
        # instead of stopping at the channel/version check.
        with tempfile.TemporaryDirectory() as directory:
            root = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
            maven.validate_repository(root, "preview", PREVIEW_VERSION, require_signatures=False)
            stray = root / "other" / "file.jar"
            stray.parent.mkdir(parents=True)
            stray.write_bytes(b"x")
            with self.assertRaisesRegex(maven.MavenError, "unexpected path outside"):
                maven.validate_repository(root, "preview", PREVIEW_VERSION, require_signatures=False)
            stray.unlink()
            stray.parent.rmdir()
            wrong = root / maven.COORDINATE_PATH / PREVIEW_VERSION / "xybrid-kotlin-9.9.9.pom"
            wrong.write_bytes(b"x")
            with self.assertRaisesRegex(maven.MavenError, "unexpected file in xybrid-kotlin"):
                maven.validate_repository(root, "preview", PREVIEW_VERSION, require_signatures=False)

    def test_prerelease_versions_sort_numerically(self):
        ordered = [
            "0.24.0",
            "0.25.0-alpha.1",
            "0.25.0-beta.2",
            "0.25.0-rc.1",
            "0.25.0-rc.2",
            "0.25.0-rc.10",
            "0.25.0",
            "0.25.1-rc1",
            "0.25.1-rc2",
            "0.25.1-rc11",
            "0.25.1",
            "0.26.0",
        ]
        shuffled = [ordered[index] for index in (6, 5, 0, 4, 11, 3, 9, 1, 8, 2, 10, 7)]
        self.assertEqual(sorted(shuffled, key=maven._version_key), ordered)
        metadata = maven.parse_metadata(
            maven.render_metadata(["0.25.0-rc.2", "0.25.0-rc.10"], "20250101000000")
        )
        self.assertEqual(metadata["latest"], "0.25.0-rc.10")
        self.assertEqual(metadata["versions"], ["0.25.0-rc.2", "0.25.0-rc.10"])
        self.assertIsNone(metadata["release"])
        with_release = maven.parse_metadata(
            maven.render_metadata(["0.24.0", "0.25.0-rc.10", "0.25.0-rc.2"], "20250101000000")
        )
        self.assertEqual(with_release["latest"], "0.25.0-rc.10")
        self.assertEqual(with_release["release"], "0.24.0")


class ValidationTests(unittest.TestCase):
    def test_preview_rejects_signatures_and_accepts_complete_unsigned_repo(self):
        with tempfile.TemporaryDirectory() as directory:
            root = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
            maven.validate_repository(root, "preview", PREVIEW_VERSION, require_signatures=False)
            signature = root / maven.COORDINATE_PATH / PREVIEW_VERSION / f"{maven.ARTIFACT_ID}-{PREVIEW_VERSION}.pom.asc"
            signature.write_text("signed", encoding="utf-8")
            with self.assertRaisesRegex(maven.MavenError, "unsigned"):
                maven.validate_repository(root, "preview", PREVIEW_VERSION, require_signatures=False)

    def test_missing_artifact_checksum_bad_checksum_and_missing_signature_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = make_repo(Path(directory) / "repo", STABLE_VERSION, channel="stable")
            with self.assertRaises(maven.MavenError):
                maven.validate_repository(root, "stable", STABLE_VERSION)  # unsigned
            segment = root / maven.COORDINATE_PATH / STABLE_VERSION
            pom = segment / f"{maven.ARTIFACT_ID}-{STABLE_VERSION}.pom"
            Path(str(pom) + ".sha1").unlink()
            with self.assertRaisesRegex(maven.MavenError, "missing sha1"):
                maven.validate_repository(root, "stable", STABLE_VERSION, allow_unsigned=True)
            maven.write_checksums(pom)
            Path(str(pom) + ".sha1").write_text("0" * 40, encoding="utf-8")
            with self.assertRaisesRegex(maven.MavenError, "checksum mismatch"):
                maven.validate_repository(root, "stable", STABLE_VERSION, allow_unsigned=True)
            maven.write_checksums(pom)
            pom.unlink()
            with self.assertRaises(maven.MavenError):
                maven.validate_repository(root, "stable", STABLE_VERSION, allow_unsigned=True)

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_stable_signing_manifest_bundle_and_tamper_rejection(self):
        repo, source_zip, public_key = stable_signed_repo(STABLE_VERSION)
        self.addCleanup(shutil.rmtree, repo.parent, ignore_errors=True)
        maven.validate_repository(
            repo,
            "stable",
            STABLE_VERSION,
            public_key=public_key,
            check_manifest=True,
            commit=COMMIT,
            source_zip=source_zip,
        )
        bundle = repo.parent / f"xybrid-maven-v{STABLE_VERSION}.zip"
        with zipfile.ZipFile(bundle) as archive:
            names = archive.namelist()
        self.assertIn(maven.MANIFEST_NAME, names)
        self.assertIn(maven.MANIFEST_SIGNATURE, names)
        self.assertFalse(any("maven-metadata" in name for name in names), "metadata must stay out of bundle")
        manifest = json.loads((repo / maven.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(manifest["version"], STABLE_VERSION)
        self.assertEqual(manifest["commit"], COMMIT)
        self.assertEqual(manifest["sourceZip"]["sha256"], maven.sha256_file(source_zip))
        self.assertEqual(manifest["sourceZip"]["name"], source_zip.name)

        # A substituted source zip is rejected against the manifest digest.
        other_zip = repo.parent / "other.zip"
        other_zip.write_bytes(b"different")
        with self.assertRaisesRegex(maven.MavenError, "sourceZip"):
            maven.validate_repository(
                repo, "stable", STABLE_VERSION, public_key=public_key,
                check_manifest=True, commit=COMMIT, source_zip=other_zip,
            )
        # Tampering with an artifact fails both checksum and manifest/signature.
        aar = repo / maven.COORDINATE_PATH / STABLE_VERSION / f"{maven.ARTIFACT_ID}-{STABLE_VERSION}.aar"
        aar.write_bytes(aar.read_bytes() + b"tampered")
        with self.assertRaises(maven.MavenError):
            maven.validate_repository(
                repo, "stable", STABLE_VERSION, public_key=public_key,
                check_manifest=True, commit=COMMIT, source_zip=source_zip,
            )
        # Wrong public key fails signature verification.
        repo2, _source2, public_key2 = stable_signed_repo(STABLE_VERSION)
        self.addCleanup(shutil.rmtree, repo2.parent, ignore_errors=True)
        wrong_key = repo2.parent / "wrong.asc"
        with tempfile.TemporaryDirectory() as directory:
            env = {**os.environ, "GNUPGHOME": directory}
            os.chmod(directory, 0o700)
            subprocess.run(
                ["gpg", "--batch", "--passphrase", "", "--quick-generate-key",
                 "Wrong <wrong@example.invalid>", "ed25519", "sign", "1d"],
                env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
            )
            wrong_key.write_bytes(
                subprocess.run(["gpg", "--batch", "--armor", "--export", "wrong@example.invalid"],
                               env=env, stdout=subprocess.PIPE, check=True).stdout
            )
        with self.assertRaisesRegex(maven.MavenError, "signature"):
            maven.validate_repository(repo2, "stable", STABLE_VERSION, public_key=wrong_key)

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_substituted_bundle_is_rejected(self):
        _repo, _source, public_key = stable_signed_repo(STABLE_VERSION)
        bundle = _repo.parent / f"xybrid-maven-v{STABLE_VERSION}.zip"
        self.addCleanup(shutil.rmtree, _repo.parent, ignore_errors=True)
        with tempfile.TemporaryDirectory() as directory:
            extracted = Path(directory) / "x"
            maven.extract_bundle(bundle, extracted)
            manifest_path = extracted / maven.MANIFEST_NAME
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["version"] = "9.9.9"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            bad = Path(directory) / "bad.zip"
            with zipfile.ZipFile(bad, "w") as archive:
                for path in extracted.rglob("*"):
                    if path.is_file():
                        archive.write(path, path.relative_to(extracted).as_posix())
            with self.assertRaises(maven.MavenError):
                maven.validate_repository(
                    extracted, "stable", STABLE_VERSION, public_key=public_key,
                    check_manifest=True, commit=COMMIT,
                )


class CoordinateTests(unittest.TestCase):
    def rewrite(self, root: Path, version: str, suffix: str, data: str) -> None:
        path = root / maven.COORDINATE_PATH / version / f"{maven.ARTIFACT_ID}-{version}{suffix}"
        path.write_text(data, encoding="utf-8")
        for sidecar in path.parent.glob(path.name + ".*"):
            sidecar.unlink()
        maven.write_checksums(path)

    def test_pom_and_module_must_name_the_published_coordinates(self):
        bad_poms = {
            "version": f"<project><groupId>ai.xybrid</groupId><artifactId>xybrid-kotlin</artifactId><version>0.24.0</version></project>",
            "group": f"<project><groupId>ai.other</groupId><artifactId>xybrid-kotlin</artifactId><version>{PREVIEW_VERSION}</version></project>",
            "parent only": (
                f"<project><parent><groupId>ai.xybrid</groupId><artifactId>xybrid-kotlin</artifactId>"
                f"<version>{PREVIEW_VERSION}</version></parent></project>"
            ),
            "not xml": "<project>",
        }
        for label, pom in bad_poms.items():
            with self.subTest(pom=label), tempfile.TemporaryDirectory() as directory:
                root = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
                self.rewrite(root, PREVIEW_VERSION, ".pom", pom)
                with self.assertRaisesRegex(maven.MavenError, "POM"):
                    maven.validate_repository(root, "preview", PREVIEW_VERSION, require_signatures=False)
        bad_modules = {
            "version": {"component": {"group": "ai.xybrid", "module": "xybrid-kotlin", "version": "0.24.0"}},
            "module": {"component": {"group": "ai.xybrid", "module": "other", "version": PREVIEW_VERSION}},
            "foreign file": {
                "component": {"group": "ai.xybrid", "module": "xybrid-kotlin", "version": PREVIEW_VERSION},
                "variants": [{"name": "runtime", "files": [{"name": "xybrid-kotlin-0.24.0.aar", "url": "xybrid-kotlin-0.24.0.aar"}]}],
            },
        }
        for label, module in bad_modules.items():
            with self.subTest(module=label), tempfile.TemporaryDirectory() as directory:
                root = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
                self.rewrite(root, PREVIEW_VERSION, ".module", json.dumps(module))
                with self.assertRaisesRegex(maven.MavenError, "Gradle module"):
                    maven.validate_repository(root, "preview", PREVIEW_VERSION, require_signatures=False)
        # A namespaced Gradle-style POM and a module whose variants reference
        # the publication's own files pass.
        with tempfile.TemporaryDirectory() as directory:
            root = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
            self.rewrite(
                root, PREVIEW_VERSION, ".pom",
                '<?xml version="1.0"?><project xmlns="http://maven.apache.org/POM/4.0.0"><modelVersion>4.0.0</modelVersion>'
                f"<groupId>ai.xybrid</groupId><artifactId>xybrid-kotlin</artifactId><version>{PREVIEW_VERSION}</version>"
                "<dependencies><dependency><groupId>org.example</groupId><artifactId>x</artifactId><version>1</version>"
                "</dependency></dependencies></project>",
            )
            aar = f"xybrid-kotlin-{PREVIEW_VERSION}.aar"
            self.rewrite(root, PREVIEW_VERSION, ".module", json.dumps({
                "component": {"group": "ai.xybrid", "module": "xybrid-kotlin", "version": PREVIEW_VERSION},
                "variants": [{"name": "runtime", "files": [{"name": aar, "url": aar}]}],
            }))
            maven.validate_repository(root, "preview", PREVIEW_VERSION, require_signatures=False)

    def test_preview_publish_rejects_wrong_coordinates_before_any_upload(self):
        store = FakeStore()
        with tempfile.TemporaryDirectory() as directory:
            root = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
            self.rewrite(root, PREVIEW_VERSION, ".module", json.dumps(
                {"component": {"group": "ai.xybrid", "module": "xybrid-kotlin", "version": "0.24.0"}}
            ))
            with self.assertRaisesRegex(maven.MavenError, "Gradle module metadata declares"):
                maven.publish_repository(root, "preview", PREVIEW_VERSION, store=store)
        self.assertEqual(store.calls, [])

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_stable_stage_rejects_wrong_coordinates_before_signing(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            root = make_repo(work / "repo", STABLE_VERSION, channel="stable")
            self.rewrite(
                root, STABLE_VERSION, ".pom",
                "<project><groupId>ai.xybrid</groupId><artifactId>xybrid-kotlin</artifactId><version>0.24.0</version></project>",
            )
            source_zip = work / "source.zip"
            source_zip.write_bytes(b"zip")
            private, _public = test_signing_key()
            with mock.patch.dict(os.environ, {"GPG_PRIVATE_KEY": private, "GPG_PASSPHRASE": ""}, clear=False):
                with self.assertRaisesRegex(maven.MavenError, "POM declares"):
                    maven.stage(
                        "stable", STABLE_VERSION, staging_dir=root, no_gradle=True,
                        bundle_out=work / "bundle.zip", commit=COMMIT, source_zip=source_zip,
                        trusted_keys=write_public_key(work),
                    )
            self.assertEqual(list(root.rglob("*.asc")), [])
            self.assertFalse((work / "bundle.zip").exists())


class TrustedKeyTests(unittest.TestCase):
    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_committed_keyring_holds_the_release_key_and_verifies_by_default(self):
        with maven.GpgHome() as home:
            home.import_file(maven.TRUSTED_SIGNING_KEYS)
            self.assertIn("749C65D0D4EE27779688F0D962AE4D697397220F", home.primary_fingerprints())
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GPG_PUBLIC_KEY", None)
            with maven._verification_home() as home:
                self.assertIn("749C65D0D4EE27779688F0D962AE4D697397220F", home.primary_fingerprints())

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_a_signing_key_missing_from_the_trusted_keys_signs_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            root = make_repo(work / "repo", STABLE_VERSION, channel="stable")
            source_zip = work / "source.zip"
            source_zip.write_bytes(b"zip")
            private, _public = test_signing_key()
            with mock.patch.dict(os.environ, {"GPG_PRIVATE_KEY": private, "GPG_PASSPHRASE": ""}, clear=False):
                # The committed keyring does not hold the disposable test key.
                with self.assertRaisesRegex(maven.MavenError, "is not trusted"):
                    maven.stage(
                        "stable", STABLE_VERSION, staging_dir=root, no_gradle=True,
                        bundle_out=work / "bundle.zip", commit=COMMIT, source_zip=source_zip,
                    )
            self.assertEqual(list(root.rglob("*.asc")), [])
            self.assertFalse((work / "bundle.zip").exists())


class RestageTests(unittest.TestCase):
    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_signed_staging_can_be_signed_again(self):
        repo, source_zip, public_key = stable_signed_repo(STABLE_VERSION)
        self.addCleanup(shutil.rmtree, repo.parent, ignore_errors=True)
        segment = repo / maven.COORDINATE_PATH / STABLE_VERSION
        self.assertTrue(list(segment.glob("*.asc.sha1")), "signatures carry checksum sidecars")
        private, _public = test_signing_key()
        bundle = repo.parent / "again.zip"
        with mock.patch.dict(os.environ, {"GPG_PRIVATE_KEY": private, "GPG_PASSPHRASE": ""}, clear=False):
            maven.stage(
                "stable", STABLE_VERSION, staging_dir=repo, no_gradle=True, bundle_out=bundle,
                commit=COMMIT, source_zip=source_zip, trusted_keys=public_key,
            )
        maven.validate_repository(
            repo, "stable", STABLE_VERSION, public_key=public_key, check_manifest=True,
            commit=COMMIT, source_zip=source_zip,
        )
        self.assertTrue(bundle.is_file())


class GradleStagingTests(unittest.TestCase):
    def test_requested_staging_dir_receives_the_gradle_repository(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            kotlin = work / "kotlin"
            kotlin.mkdir()
            (kotlin / "gradlew").write_text("#!/bin/sh\n", encoding="utf-8")
            default = kotlin / "build" / "maven-staging"
            commands = []

            def fake_gradle(command, **kwargs):
                commands.append(command)
                make_repo(default, PREVIEW_VERSION, channel="preview")
                return subprocess.CompletedProcess(command, 0)

            custom = work / "elsewhere" / "staging"
            with mock.patch.object(maven, "KOTLIN_DIR", kotlin), \
                    mock.patch.object(maven, "DEFAULT_STAGING_DIR", default), \
                    mock.patch.object(maven.subprocess, "run", side_effect=fake_gradle):
                summary = maven.stage("preview", PREVIEW_VERSION, staging_dir=custom)
                self.assertEqual(summary["stagingDir"], str(custom))
                self.assertTrue((custom / maven.COORDINATE_PATH / PREVIEW_VERSION).is_dir())
                self.assertFalse(default.exists())
                self.assertIn(f"-PxybridPreviewVersion={PREVIEW_VERSION}", commands[0])
                # The default destination stays where Gradle wrote it.
                maven.stage("preview", PREVIEW_VERSION, staging_dir=default)
                self.assertTrue((default / maven.COORDINATE_PATH / PREVIEW_VERSION).is_dir())


class PublishTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_stable_publish_uploads_immutables_then_merged_metadata(self):
        repo, _source, public_key = stable_signed_repo(STABLE_VERSION, metadata_versions=("0.24.0",))
        self.addCleanup(shutil.rmtree, repo.parent, ignore_errors=True)
        # Remove local metadata; the publisher merges remote metadata.
        metadata = repo / maven.COORDINATE_PATH / maven.METADATA_NAME
        for path in list(repo.parent.glob("**/maven-metadata.xml*")):
            path.unlink()
        existing = maven.render_metadata(["0.23.0"], "20250101000000")
        meta_key = maven.metadata_key("releases")
        self.store.objects[meta_key] = existing
        self.store.etags[meta_key] = "old-etag"

        summary = maven.publish_repository(
            repo, "stable", STABLE_VERSION, store=self.store,
            public_key=public_key, endpoint="https://r2.invalid", bucket="xybrid-maven",
        )
        self.assertEqual(summary["channel"], "stable")
        self.assertGreater(summary["uploaded"], 0)
        keys = self.store.keys("releases/")
        self.assertTrue(keys)
        self.assertFalse(self.store.keys("previews/"))
        self.assertTrue(all(key.startswith("releases/ai/xybrid/xybrid-kotlin/") for key in keys))
        # Every versioned object was written conditionally; metadata last.
        metadata_calls = [call for call in self.store.calls if call["key"] == meta_key]
        self.assertEqual(len(metadata_calls), 1)
        self.assertFalse(metadata_calls[0]["if_none_match"])
        self.assertEqual(metadata_calls[0]["if_match"], "old-etag")
        last_version_call = max(
            index for index, call in enumerate(self.store.calls)
            if call["key"].startswith(f"releases/ai/xybrid/xybrid-kotlin/{STABLE_VERSION}/")
        )
        self.assertGreater(
            next(index for index, call in enumerate(self.store.calls) if call["key"] == meta_key),
            last_version_call,
        )
        for call in self.store.calls:
            if call["key"].startswith(f"releases/ai/xybrid/xybrid-kotlin/{STABLE_VERSION}/"):
                self.assertTrue(call["if_none_match"])
                self.assertEqual(call["headers"]["CacheControl"], maven.STABLE_CACHE_CONTROL)
        merged = maven.parse_metadata(self.store.objects[meta_key])
        self.assertEqual(merged["versions"], ["0.23.0", STABLE_VERSION])
        # Metadata coverage and sidecars match the stored bytes.
        metadata_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, metadata_dir, ignore_errors=True)
        dump = metadata_dir / "maven-metadata.xml"
        dump.write_bytes(self.store.objects[meta_key])
        for algorithm in maven.CHECKSUM_ORDER:
            sidecar = self.store.objects[meta_key + "." + algorithm]
            self.assertEqual(sidecar.decode(), maven.checksum_bytes(self.store.objects[meta_key], algorithm))
        # Cache headers: metadata revalidates, artifacts are immutable.
        for call in self.store.calls:
            if call["key"] == meta_key or call["key"].startswith(meta_key + "."):
                self.assertEqual(call["headers"]["CacheControl"], maven.METADATA_CACHE_CONTROL)

        # An identical retry skips every object and leaves metadata unchanged.
        calls_before = len(self.store.calls)
        retry = maven.publish_repository(
            repo, "stable", STABLE_VERSION, store=self.store, public_key=public_key,
            endpoint="https://r2.invalid", bucket="xybrid-maven",
        )
        self.assertEqual(retry["uploaded"], 0)
        self.assertEqual(retry["skipped"], summary["uploaded"])
        self.assertEqual(self.store.objects[meta_key], maven.render_metadata(
            ["0.23.0", STABLE_VERSION], maven.parse_metadata(self.store.objects[meta_key])["lastUpdated"]
        ))
        # The retry only reconciled metadata sidecars; no versioned object was rewritten.
        version_puts = [
            call for call in self.store.calls[calls_before:]
            if call["key"].startswith(f"releases/ai/xybrid/xybrid-kotlin/{STABLE_VERSION}/")
        ]
        self.assertEqual(version_puts, [])

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_immutable_conflict_and_interrupted_upload_resume(self):
        repo, _source, public_key = stable_signed_repo(STABLE_VERSION)
        self.addCleanup(shutil.rmtree, repo.parent, ignore_errors=True)
        segment = f"releases/ai/xybrid/xybrid-kotlin/{STABLE_VERSION}"
        # Simulate an interrupted publication with only some identical objects.
        all_files = sorted(
            relative for relative in maven.walk_repository(repo)
            if relative.startswith(f"{maven.COORDINATE_PATH}/{STABLE_VERSION}/")
        )
        for relative in all_files[:3]:
            key = f"releases/{relative}"
            self.store.objects[key] = (repo / relative).read_bytes()
            self.store.etags[key] = "existing"
        # One conflicting object fails the whole publication without overwriting it.
        conflicting = f"releases/{all_files[0]}"
        original = self.store.objects[conflicting]
        self.store.objects[conflicting] = b"conflicting bytes"
        with self.assertRaisesRegex(maven.MavenError, "immutable object conflict"):
            maven.publish_repository(
                repo, "stable", STABLE_VERSION, store=self.store, public_key=public_key,
                endpoint="https://r2.invalid", bucket="xybrid-maven",
            )
        self.assertEqual(self.store.objects[conflicting], b"conflicting bytes")
        # Restore the identical object: publication resumes and uploads the rest.
        self.store.objects[conflicting] = original
        self.store.etags[conflicting] = "existing"
        summary = maven.publish_repository(
            repo, "stable", STABLE_VERSION, store=self.store, public_key=public_key,
            endpoint="https://r2.invalid", bucket="xybrid-maven",
        )
        self.assertEqual(summary["skipped"], 3)
        self.assertEqual(summary["uploaded"], len(all_files) - 3)

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_concurrent_metadata_writer_is_retried_without_losing_versions(self):
        repo, _source, public_key = stable_signed_repo(STABLE_VERSION)
        self.addCleanup(shutil.rmtree, repo.parent, ignore_errors=True)
        meta_key = maven.metadata_key("releases")
        self.store.objects[meta_key] = maven.render_metadata(["0.23.0"], "20250101000000")
        self.store.etags[meta_key] = "etag-1"
        injected = {"done": False}

        def race(store, key, data, headers, if_none_match, if_match):
            if key == meta_key and not injected["done"] and if_match == "etag-1":
                injected["done"] = True
                store.objects[meta_key] = maven.render_metadata(["0.23.0", "0.23.5"], "20250201000000")
                store.etags[meta_key] = "etag-2"
                raise maven.PreconditionFailed(key)
            return False

        self.store.hooks.append(race)
        maven.publish_repository(
            repo, "stable", STABLE_VERSION, store=self.store, public_key=public_key,
            endpoint="https://r2.invalid", bucket="xybrid-maven",
        )
        merged = maven.parse_metadata(self.store.objects[meta_key])
        self.assertEqual(merged["versions"], ["0.23.0", "0.23.5", STABLE_VERSION])

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_failed_sidecar_write_is_retried_against_the_live_metadata(self):
        repo, _source, public_key = stable_signed_repo(STABLE_VERSION)
        self.addCleanup(shutil.rmtree, repo.parent, ignore_errors=True)
        meta_key = maven.metadata_key("releases")
        self.store.objects[meta_key] = maven.render_metadata(["0.23.0"], "20250101000000")
        self.store.etags[meta_key] = "etag-1"
        failed = {"done": False}

        def flaky(store, key, data, headers, if_none_match, if_match):
            # The sha1 write fails while another publisher replaces the
            # metadata, leaving md5 written for bytes that are no longer live.
            if key == meta_key + ".sha1" and not failed["done"]:
                failed["done"] = True
                store.objects[meta_key] = maven.render_metadata(
                    ["0.23.0", "0.23.5", STABLE_VERSION], "20250201000000"
                )
                store.etags[meta_key] = "etag-other"
                raise OSError("connection reset")
            return False

        self.store.hooks.append(flaky)
        maven.publish_repository(
            repo, "stable", STABLE_VERSION, store=self.store, public_key=public_key,
            endpoint="https://r2.invalid", bucket="xybrid-maven",
        )
        live = self.store.objects[meta_key]
        self.assertEqual(maven.parse_metadata(live)["versions"], ["0.23.0", "0.23.5", STABLE_VERSION])
        for algorithm in maven.CHECKSUM_ORDER:
            self.assertEqual(
                self.store.objects[f"{meta_key}.{algorithm}"].decode(),
                maven.checksum_bytes(live, algorithm),
                algorithm,
            )

        # A sidecar write that keeps failing names the real error.
        def broken(store, key, data, headers, if_none_match, if_match):
            if key.startswith(meta_key + "."):
                raise OSError("bucket unavailable")
            return False

        self.store.hooks[:] = [broken]
        with mock.patch.object(maven.time, "sleep"), \
                self.assertRaisesRegex(maven.MavenError, "checksum sidecars.*bucket unavailable"):
            maven.publish_repository(
                repo, "stable", STABLE_VERSION, store=self.store, public_key=public_key,
                endpoint="https://r2.invalid", bucket="xybrid-maven",
            )

    def test_preview_publishes_only_to_previews_without_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
            metadata = repo / maven.COORDINATE_PATH / maven.METADATA_NAME
            metadata.write_text("<metadata/>", encoding="utf-8")
            maven.write_checksums(metadata)
            summary = maven.publish_repository(
                repo, "preview", PREVIEW_VERSION, store=self.store,
                endpoint="https://r2.invalid", bucket="xybrid-maven",
            )
            self.assertEqual(summary["channel"], "preview")
            keys = self.store.keys("")
            self.assertTrue(keys)
            self.assertTrue(all(key.startswith("previews/") for key in keys))
            self.assertFalse(any("maven-metadata" in key for key in keys))
            for call in self.store.calls:
                self.assertTrue(call["if_none_match"])
                self.assertEqual(call["headers"]["CacheControl"], maven.PREVIEW_CACHE_CONTROL)
            # Retry is idempotent.
            retry = maven.publish_repository(
                repo, "preview", PREVIEW_VERSION, store=self.store,
                endpoint="https://r2.invalid", bucket="xybrid-maven",
            )
            self.assertEqual(retry["uploaded"], 0)
            self.assertEqual(retry["skipped"], summary["uploaded"])

    def test_preview_version_cannot_publish_to_stable_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
            with self.assertRaises(maven.MavenError):
                maven.publish_repository(
                    repo, "stable", PREVIEW_VERSION, store=self.store, allow_unsigned=True
                )
            self.assertEqual(self.store.calls, [])
            with self.assertRaises(maven.MavenError):
                maven.publish_repository(
                    repo, "preview", "0.25.0", store=self.store, allow_unsigned=True
                )

    def test_dry_run_requires_no_credentials_and_does_not_touch_store(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
            output = io.StringIO()
            with mock.patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(output):
                summary = maven.publish_repository(
                    repo, "preview", PREVIEW_VERSION, dry_run=True, base_url="https://maven.xybrid.dev"
                )
            self.assertTrue(summary["dryRun"])
            self.assertIn("previews/ai/xybrid/xybrid-kotlin/", output.getvalue())
            self.assertNotIn("secret", output.getvalue().lower())
            self.assertEqual(self.store.calls, [])

    def test_metadata_merge_preserves_history_and_rejects_corruption(self):
        existing = maven.render_metadata(["0.1.0", "0.24.0"], "20250101000000")
        merged, changed = maven.merge_metadata(existing, "0.25.0")
        self.assertTrue(changed)
        self.assertEqual(maven.parse_metadata(merged)["versions"], ["0.1.0", "0.24.0", "0.25.0"])
        same, unchanged = maven.merge_metadata(merged, "0.25.0")
        self.assertFalse(unchanged)
        self.assertEqual(same, merged)
        with self.assertRaises(maven.MavenError):
            maven.merge_metadata(b"not xml", "0.25.0")
        with self.assertRaises(maven.MavenError):
            maven.merge_metadata(
                b"<metadata><groupId>evil</groupId><artifactId>xybrid-kotlin</artifactId></metadata>",
                "0.25.0",
            )


class VerifyTests(unittest.TestCase):
    def serve(self, directory: Path):
        class QuietHandler(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *args, **kwargs):
                pass

        handler = functools.partial(QuietHandler, directory=str(directory))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_verify_public_stable_repository_and_detect_tampering(self):
        repo, _source, public_key = stable_signed_repo(STABLE_VERSION)
        self.addCleanup(shutil.rmtree, repo.parent, ignore_errors=True)
        store = FakeStore()
        # Publish to fake store and serve its objects over localhost HTTP.
        served = Path(tempfile.mkdtemp(prefix="xybrid-maven-http-"))
        self.addCleanup(shutil.rmtree, served, ignore_errors=True)
        store.objects[maven.metadata_key("releases")] = maven.render_metadata(["0.23.0"], "20250101000000")
        store.etags[maven.metadata_key("releases")] = "old"
        maven.publish_repository(
            repo, "stable", STABLE_VERSION, store=store, public_key=public_key,
            endpoint="https://r2.invalid", bucket="xybrid-maven",
        )
        store.dump(served)
        base_url = self.serve(served)
        summary = maven.verify_repository(
            "stable", STABLE_VERSION, base_url=base_url, public_key=public_key, resolve=False
        )
        self.assertEqual(summary["gradleResolution"], False)
        self.assertIn("/releases", summary["repositoryUrl"])
        metadata = maven.parse_metadata(store.objects[maven.metadata_key("releases")])
        self.assertIn("0.23.0", metadata["versions"])

        # Tamper with the served AAR: checksum verification fails.
        aar = served / "releases" / maven.COORDINATE_PATH / STABLE_VERSION / f"{maven.ARTIFACT_ID}-{STABLE_VERSION}.aar"
        original = aar.read_bytes()
        aar.write_bytes(original + b"tampered")
        with self.assertRaisesRegex(maven.MavenError, r"checksum mismatch for .*\.aar"):
            maven.verify_repository(
                "stable", STABLE_VERSION, base_url=base_url, public_key=public_key, resolve=False
            )
        # Restore the AAR so the next failure can only come from the missing
        # sources JAR.
        aar.write_bytes(original)
        maven.verify_repository(
            "stable", STABLE_VERSION, base_url=base_url, public_key=public_key, resolve=False
        )
        sources = f"{maven.ARTIFACT_ID}-{STABLE_VERSION}-sources.jar"
        (served / "releases" / maven.COORDINATE_PATH / STABLE_VERSION / sources).unlink()
        with self.assertRaisesRegex(maven.MavenError, rf"missing published object: .*/{sources}$"):
            maven.verify_repository(
                "stable", STABLE_VERSION, base_url=base_url, public_key=public_key, resolve=False
            )

    def test_verify_preview_unsigned_repository_without_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = make_repo(Path(directory) / "repo", PREVIEW_VERSION, channel="preview")
            store = FakeStore()
            maven.publish_repository(
                repo, "preview", PREVIEW_VERSION, store=store,
                endpoint="https://r2.invalid", bucket="xybrid-maven",
            )
            served = Path(tempfile.mkdtemp(prefix="xybrid-maven-http-"))
            self.addCleanup(shutil.rmtree, served, ignore_errors=True)
            store.dump(served)
            base_url = self.serve(served)
            summary = maven.verify_repository(
                "preview", PREVIEW_VERSION, base_url=base_url, resolve=False
            )
            self.assertIn("/previews", summary["repositoryUrl"])
            # A missing directory is a clear failure.
            (served / "previews" / maven.COORDINATE_PATH / PREVIEW_VERSION).rename(
                served / "previews" / maven.COORDINATE_PATH / "gone"
            )
            with self.assertRaisesRegex(maven.MavenError, "missing published object"):
                maven.verify_repository("preview", PREVIEW_VERSION, base_url=base_url, resolve=False)

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_verify_central_reads_its_root_and_ignores_its_metadata(self):
        repo, _source, public_key = stable_signed_repo(STABLE_VERSION)
        self.addCleanup(shutil.rmtree, repo.parent, ignore_errors=True)
        # Central's own maven-metadata.xml can lag behind a release.
        self.assertFalse((repo / maven.COORDINATE_PATH / maven.METADATA_NAME).exists())
        central = self.serve(repo)
        summary = maven.verify_repository(
            "stable", STABLE_VERSION, central=central, public_key=public_key, resolve=False
        )
        self.assertEqual(summary["repositoryUrl"], central)
        with self.assertRaisesRegex(maven.MavenError, "only stable releases"):
            maven.verify_repository("preview", PREVIEW_VERSION, central=central, resolve=False)
        # A file Central does not serve yet can be waited for; a wrong one cannot.
        signature = repo / maven.COORDINATE_PATH / STABLE_VERSION / f"{maven.ARTIFACT_ID}-{STABLE_VERSION}.aar.asc"
        signature.unlink()
        with self.assertRaises(maven.MissingObject):
            maven.verify_repository("stable", STABLE_VERSION, central=central, public_key=public_key, resolve=False)
        # The POM's signature, with matching checksums, so that only gpg can
        # tell that it does not sign the AAR.
        wrong = signature.with_name(signature.name.replace(".aar", ".pom")).read_bytes()
        signature.write_bytes(wrong)
        for algorithm in maven.CHECKSUM_ORDER:
            signature.with_name(f"{signature.name}.{algorithm}").write_text(maven.checksum_bytes(wrong, algorithm))
        with self.assertRaisesRegex(maven.MavenError, r"signature verification failed for .*\.aar") as raised:
            maven.verify_repository("stable", STABLE_VERSION, central=central, public_key=public_key, resolve=False)
        self.assertNotIsInstance(raised.exception, maven.MissingObject)

    @unittest.skipUnless(gpg_available(), "gpg not installed")
    def test_verify_requires_the_preserved_artifacts(self):
        repo, _source, public_key = stable_signed_repo(STABLE_VERSION)
        self.addCleanup(shutil.rmtree, repo.parent, ignore_errors=True)
        central = self.serve(repo)
        bundle = repo.parent / f"xybrid-maven-v{STABLE_VERSION}.zip"

        def verify():
            return maven.verify_repository(
                "stable", STABLE_VERSION, central=central, public_key=public_key, resolve=False, bundle=bundle
            )

        self.assertTrue(verify()["matchesBundle"])
        # The published files are still complete and validly signed, but this
        # release preserved another AAR.
        with zipfile.ZipFile(bundle) as archive:
            preserved = {name: archive.read(name) for name in archive.namelist()}
        with zipfile.ZipFile(bundle, "w") as archive:
            for name, data in preserved.items():
                archive.writestr(name, data + (b"x" if name.endswith(".aar") else b""))
        with self.assertRaisesRegex(maven.MavenError, r"published .*\.aar is not the one in .*new version") as raised:
            verify()
        self.assertNotIsInstance(raised.exception, (maven.MissingObject, maven.Unreachable))

    def test_a_read_skips_cached_misses_and_outlasts_a_busy_repository(self):
        targets = []

        class Repository(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                targets.append(self.path)
                status, body, length = answers.pop(0)
                self.send_response(status)
                self.send_header("Content-Length", str(length))
                self.end_headers()
                self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Repository)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/a.pom"
        with mock.patch.object(maven.time, "sleep"):
            # Throttled, then cut short, then complete.
            answers = [(429, b"", 0), (200, b"<pro", 9), (200, b"<project>", 9)]
            self.assertEqual(maven._http_get(url), b"<project>")
            for answer in ((503, b"", 0), (200, b"<pro", 9)):
                answers = [answer] * 3
                with self.assertRaises(maven.Unreachable):
                    maven._http_get(url)
            answers = [(404, b"", 0)]
            with self.assertRaises(maven.MissingObject):
                maven._http_get(url)
        # A CDN caches a 404 by the whole URL, so no two requests share one,
        # and none uses the plain URL that Gradle requests.
        self.assertEqual({target.split("?")[0] for target in targets}, {"/a.pom"})
        self.assertEqual(len(set(targets)), 10)
        self.assertNotIn("/a.pom", targets)

    def test_verify_waits_only_for_missing_or_unreachable_files(self):
        argv = ["verify", "--channel", "stable", "--version", STABLE_VERSION, "--central", "--wait-minutes", "5"]
        done = {"repositoryUrl": maven.CENTRAL_REPOSITORY}
        with mock.patch.object(maven.time, "sleep") as sleep, contextlib.redirect_stdout(io.StringIO()):
            waits = [maven.MissingObject("pom"), maven.Unreachable("429"), done]
            with mock.patch.object(maven, "verify_repository", side_effect=waits) as verify:
                self.assertEqual(maven.main(argv), 0)
            self.assertEqual(verify.call_args.kwargs["central"], maven.CENTRAL_REPOSITORY)
            self.assertEqual(sleep.call_count, 2)
            with mock.patch.object(maven, "verify_repository", side_effect=maven.MavenError("bad")) as verify, \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(maven.main(argv), 1)
            verify.assert_called_once()

    def test_verify_rejects_insecure_non_local_base_url(self):
        with self.assertRaises(maven.MavenError):
            maven.repository_url("http://maven.xybrid.dev", "stable")


class FakeCentral(http.server.BaseHTTPRequestHandler):
    """The Publisher API's upload, status and published calls, and the public
    repository's POM, driven by the attributes a test sets on the server."""

    def log_message(self, *_args):
        pass

    def reply(self, status, body):
        data = body.encode("utf-8")
        self.send_response(status)
        # These are cut short, like a gateway's that drops the connection.
        self.send_header("Content-Length", str(len(data) + (9 if status in (403, 502) else 0)))
        self.end_headers()
        self.wfile.write(data)

    def handle_request(self):
        server = self.server
        url = urllib.parse.urlparse(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        name = url.path.rsplit("/", 1)[-1]
        server.requests.append(f"{self.command} {name}")
        if name.endswith(".pom"):
            return self.reply(200 if server.public else 404, "")
        if self.headers.get("Authorization") != server.authorization:
            return self.reply(401, "bad token")
        if name == "published":
            return self.reply(200, json.dumps({"published": server.published}))
        if name == "upload":
            server.query = urllib.parse.parse_qs(url.query)
            header = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode("ascii")
            (part,) = email.message_from_bytes(header + body).get_payload()
            server.field = part.get_param("name", header="Content-Disposition")
            with zipfile.ZipFile(io.BytesIO(part.get_payload(decode=True))) as archive:
                server.uploaded = {member: archive.read(member) for member in archive.namelist()}
            return self.reply(*server.upload)
        status, answer = server.statuses.pop(0) if len(server.statuses) > 1 else server.statuses[0]
        return self.reply(status, json.dumps(answer))

    do_GET = do_POST = handle_request


@unittest.skipUnless(gpg_available(), "gpg not installed")
class PublishCentralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo, _source, cls.public_key = stable_signed_repo(STABLE_VERSION)
        cls.addClassCleanup(shutil.rmtree, cls.repo.parent, ignore_errors=True)
        cls.bundle = cls.repo.parent / f"xybrid-maven-v{STABLE_VERSION}.zip"

    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeCentral)
        self.server.requests = []
        self.server.public = self.server.published = False
        self.server.authorization = "Bearer " + base64.b64encode(b"user:secret").decode()
        self.server.upload = (201, "28570f16-da32-4c14-bd2e-c1acc0782365")
        self.server.uploaded = None
        self.server.statuses = [(200, {"deploymentState": "PUBLISHED"})]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def publish(self, *, password="secret", timeout=30.0, bundle=None):
        base = f"http://127.0.0.1:{self.server.server_address[1]}"
        output = io.StringIO()
        try:
            with contextlib.redirect_stdout(output):
                return maven.publish_central(
                    bundle or self.bundle, STABLE_VERSION, username="user", password=password,
                    public_key=self.public_key, timeout=timeout, poll=0.01, api=f"{base}/api", repository=f"{base}/maven2",
                )
        finally:
            self.output = output.getvalue()
            self.assertNotIn("secret", self.output)
            self.assertNotIn(self.server.authorization.split()[1], self.output)

    def test_uploads_the_preserved_files_and_waits_until_published(self):
        states = ("PENDING", "VALIDATING", "PUBLISHING", "PUBLISHED")
        self.server.statuses = [(200, {"deploymentState": state}) for state in states]
        self.server.statuses[2:2] = [(503, {}), (502, {})]  # a failed poll decides nothing
        self.assertEqual(self.publish()["outcome"], "published")
        self.assertEqual(self.server.requests.count("POST status"), 6)
        self.assertEqual(self.server.field, "bundle")
        self.assertEqual(self.server.query["publishingType"], ["AUTOMATIC"])
        # Exactly the signed, preserved files: no manifest, which Central's
        # layout has no place for.
        with zipfile.ZipFile(self.bundle) as archive:
            preserved = {name: archive.read(name) for name in archive.namelist()}
        for name in (maven.MANIFEST_NAME, maven.MANIFEST_SIGNATURE):
            del preserved[name]
        self.assertEqual(self.server.uploaded, preserved)

    def test_a_version_central_has_is_never_uploaded_again(self):
        for public, published in ((True, False), (False, True)):
            with self.subTest(public=public, published=published):
                self.server.public, self.server.published = public, published
                self.assertEqual(self.publish()["outcome"], "already published")
                self.assertNotIn("POST upload", self.server.requests)

    def test_a_rejected_deployment_fails_with_centrals_reasons(self):
        self.server.statuses = [
            (200, {"deploymentState": "VALIDATING"}),
            (200, {"deploymentState": "FAILED", "errors": {"pkg:maven/x@1": ["Publishing limit reached"]}}),
        ]
        with self.assertRaisesRegex(maven.MavenError, "(?s)rejected.*Publishing limit reached"):
            self.publish()

    def test_a_deployment_that_never_publishes_times_out_with_its_id(self):
        self.server.statuses = [(200, {"deploymentState": "PUBLISHING"})]
        with self.assertRaisesRegex(maven.MavenError, r"28570f16-.*last state: PUBLISHING"):
            self.publish(timeout=0.05)

    def test_a_refused_upload_or_token_stops_at_once(self):
        self.server.upload = (400, "namespace not allowed")
        with self.assertRaisesRegex(maven.MavenError, "HTTP 400.*namespace not allowed"):
            self.publish()
        with self.assertRaisesRegex(maven.MavenError, "HTTP 401"):
            self.publish(password="wrong")
        with self.assertRaisesRegex(maven.MavenError, "MAVEN_CENTRAL_USERNAME"):
            self.publish(password="")
        self.assertNotIn("POST status", self.server.requests)
        self.server.upload = (201, "28570f16-da32-4c14-bd2e-c1acc0782365")
        self.server.statuses = [(403, {})]
        with self.assertRaisesRegex(maven.MavenError, "refused the credentials.*HTTP 403"):
            self.publish(timeout=1)
        self.assertEqual(self.server.requests.count("POST status"), 1)

    def test_a_tampered_bundle_never_reaches_central(self):
        tampered = self.repo.parent / "tampered.zip"
        with zipfile.ZipFile(self.bundle) as source, zipfile.ZipFile(tampered, "w") as target:
            for name in source.namelist():
                target.writestr(name, source.read(name) + (b"x" if name.endswith(".aar") else b""))
        with self.assertRaises(maven.MavenError):
            self.publish(bundle=tampered)
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
