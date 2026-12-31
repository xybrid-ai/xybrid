"""Offline tests for zzz_inventory.py, the engine release inventory.

gh never runs: subprocess.run is patched with a fake that serves the release,
its asset list and asset downloads. Pinned archives come from
test_zzz_pull.py's fixtures (make_archive, use_schema5, ...), borrowed without
editing or re-running that file; the unpinned ios-x86_64-simulator archive has
its own builder because zzz_pull.py has no row or tables for it. The schema-5
notice contract is patched with small synthetic notices. Python 3.11+,
standard library only.
"""

import contextlib
import copy
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


INVENTORY = load("zzz_inventory_under_test", ROOT / "tools/scripts/zzz_inventory.py")
PULL = INVENTORY.PULL
# Loaded under a private name and used only for its helpers, so its tests are
# not collected (or run) a second time from this module.
FIXTURES = load("zzz_inventory_pull_fixtures", ROOT / "tools/scripts/tests/test_zzz_pull.py")

TAG = "v0.1.0-rc.9"
REPOSITORY = "example/private-engine-artifacts"
TOKEN = "fake-private-token"
RELEASE_ID = 98765431
FIRST_ASSET_ID = 7340001
PRIVATE_PATH = "/home/private-builder/work"
PRIVATE = (
    REPOSITORY, TOKEN, "private-engine", "private-uploader", "private-label",
    "private release body", "private release name", "private-author", "RA_private",
    PRIVATE_PATH, "private-commit", "private-build-host", str(RELEASE_ID),
    "api.github.com", "https://", "browser_download_url", "upload_url",
)
X86_SIM = "ios-x86_64-simulator"
X86_SIM_ARCHIVE = f"zzz-phonon-kitten-tts2-{X86_SIM}-{TAG}.tar.gz"
# The digest the unverified screenshot attributes to the seventh archive.
SCREENSHOT_DIGEST = "sha256:d7dd5b33084d50c836a325deb07402d55f344f5a8837a77e9cfaf3f0e4780a7f"
CANDIDATE = "  candidate natives-manifest.json row (public by design; adopt only after review):"
WITHHELD_ERROR = "zzz-inventory: --inspect: 1 candidate row(s) withheld; see the failed checks\n"


def digest_of(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def endpoint(call):
    return call[0][-1]


def is_download(call):
    return (re.search(r"/releases/assets/\d+$", endpoint(call)) is not None
            or "Accept: application/octet-stream" in call[0])


def candidate(output):
    start = output.index(CANDIDATE) + len(CANDIDATE)
    row, _ = json.JSONDecoder().raw_decode(output, output.index("{", start))
    return row


class InventoryCase(unittest.TestCase):
    make_archive = FIXTURES.ZzzPullTests.make_archive
    use_schema5 = FIXTURES.ZzzPullTests.use_schema5
    add_future_target_pins = FIXTURES.ZzzPullTests.add_future_target_pins

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # The borrowed fixtures build and select pins with the inventory's own
        # copy of zzz_pull.py, so use_schema5 patches the contract it reads.
        redirect = mock.patch.object(FIXTURES, "zzz", PULL)
        redirect.start()
        self.addCleanup(redirect.stop)
        self.manifest_data = FIXTURES.frozen_schema4_fixture()
        self.manifest = self.root / "manifest.json"
        self.target = "aarch64-apple-darwin"
        self.environment = {"ZZZ_RELEASE_REPOSITORY": REPOSITORY, "ZZZ_GITHUB_TOKEN": TOKEN}
        self.use_schema5()
        self.add_future_target_pins()
        self.archives = {}
        for entry in list(self.manifest_data["archives"]):
            archive, _ = self.make_archive(target=entry["target"])
            self.archives[entry["target"]] = archive
        self.pins = INVENTORY.load_pins(self.manifest)
        self.assertEqual(6, len(self.pins))
        self.next_id = FIRST_ASSET_ID

    # --- release fixtures ---------------------------------------------------

    def asset(self, name, size, digest, **changes):
        identifier, self.next_id = self.next_id, self.next_id + 1
        asset = {
            "url": f"https://api.github.com/repos/{REPOSITORY}/releases/assets/{identifier}",
            "browser_download_url": f"https://github.com/{REPOSITORY}/releases/download/{TAG}/{name}",
            "id": identifier, "node_id": "RA_private", "name": name, "label": "private-label",
            "uploader": {"login": "private-uploader"}, "content_type": "application/gzip",
            "state": "uploaded", "size": size, "digest": digest, "download_count": 3,
        }
        asset.update(changes)
        return asset

    def pinned_assets(self):
        return [self.asset(pin.entry["archive"], self.archives[pin.entry["target"]].stat().st_size,
                           "sha256:" + pin.entry["sha256"]) for pin in self.pins]

    def release(self, **changes):
        release = {
            "id": RELEASE_ID, "tag_name": TAG, "draft": False, "prerelease": True,
            "name": "private release name", "body": "private release body",
            "author": {"login": "private-author"},
            "html_url": f"https://github.com/{REPOSITORY}/releases/tag/{TAG}",
            "upload_url": f"https://uploads.github.com/repos/{REPOSITORY}/releases/{RELEASE_ID}/assets",
            "assets": [],
        }
        release.update(changes)
        return release

    def fake_gh(self, release, assets, downloads):
        calls = []

        def run(command, **kwargs):
            calls.append((command, kwargs))
            path = command[-1]
            if path == f"repos/{REPOSITORY}/releases/tags/{TAG}":
                return subprocess.CompletedProcess(command, 0, json.dumps(release).encode(), b"")
            if path == f"repos/{REPOSITORY}/releases/{release.get('id')}/assets?per_page=100":
                return subprocess.CompletedProcess(command, 0, json.dumps(assets).encode(), b"")
            match = re.fullmatch(rf"repos/{re.escape(REPOSITORY)}/releases/assets/(\d+)", path)
            if match and int(match[1]) in downloads:
                kwargs["stdout"].write(downloads[int(match[1])])
                return subprocess.CompletedProcess(command, 0)
            return subprocess.CompletedProcess(command, 1, b"", f"HTTP 404 {REPOSITORY} {TOKEN}".encode())

        return run, calls

    def run_main(self, argv=(), *, release=None, assets=None, downloads=None, environment=None,
                 manifest=True):
        release = self.release() if release is None else release
        assets = self.pinned_assets() if assets is None else assets
        run, calls = self.fake_gh(release, assets, downloads or {})
        stdout, stderr = io.StringIO(), io.StringIO()
        arguments = (["--manifest", str(self.manifest)] if manifest else []) + list(argv)
        with (
            mock.patch.dict(os.environ, self.environment if environment is None else environment,
                            clear=True),
            mock.patch.object(INVENTORY.subprocess, "run", side_effect=run),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = INVENTORY.main(arguments)
        out, err = stdout.getvalue(), stderr.getvalue()
        for private in (*PRIVATE, str(self.root)):
            self.assertNotIn(private, out + err)
        for identifier in range(FIRST_ASSET_ID, self.next_id):
            self.assertNotIn(str(identifier), out + err)
        self.assertNotIn("Traceback", out + err)
        return code, out, err, calls

    def assert_no_download(self, calls):
        self.assertFalse([call for call in calls if is_download(call)])

    # --- the unpinned archive ------------------------------------------------

    def unpinned_archive(self, slice_name=X86_SIM, *, receipt_update=None, receipt_omit=(),
                         metadata_update=None, payload_update=None, extra=None, omit=None):
        """A schema-5 speech archive for the x86_64 iOS simulator."""
        name = f"zzz-{PULL.PROFILE}-{slice_name}-{TAG}.tar.gz"
        resolved = "x86_64-ios.16.0...18.6-simulator"
        receipt = {
            "schema_version": 5, "release_tag": TAG, "engine_version": TAG[1:], "abi_version": 1,
            "target": "x86_64-ios-simulator", "resolved_target": resolved, "slice": slice_name,
            "profile": PULL.PROFILE, "models": PULL.MODELS, "apis": PULL.APIS,
            "library": "lib/libzzz_embed.a", "headers": PULL.HEADERS, "header": PULL.HEADERS[0],
            "backend": "cpu", "cpu": "baseline", "deployment_minimum": "16.0",
            "position_independent": True,
            "dependencies": {"system_libraries": ["System"], "compiler_runtime": "bundled"},
            "notice_files": dict(PULL.SCHEMA5_NOTICE_FILES),
            # Fields a receipt may carry that the inventory must never print.
            "source_repository": REPOSITORY, "source_commit": "private-commit-0123",
            "builder": PRIVATE_PATH,
        }
        receipt.update(receipt_update or {})
        for key in receipt_omit:
            receipt.pop(key)
        metadata = {
            "apis": PULL.APIS, "models": PULL.MODELS, "headers": PULL.HEADERS, "backend": "cpu",
            "abi_version": 1, "target": resolved, "optimize": "ReleaseFast",
            "build_host": "private-build-host",
        }
        metadata.update(metadata_update or {})
        payload = {
            "RECEIPT.json": json.dumps(receipt).encode(),
            "share/zzz_embed.json": json.dumps(metadata).encode(),
            "lib/libzzz_embed.a": b"!<arch>\nsynthetic-x86_64-simulator-library",
            "include/zzz_embed.h": b"/* synthetic engine header */\n",
            **self.notice_payload,
        }
        payload.update(payload_update or {})
        archive_root = name.removesuffix(".tar.gz")
        path = self.root / "unpinned" / name
        path.parent.mkdir(exist_ok=True)
        with tarfile.open(path, "w:gz") as output:
            for directory in (archive_root, *(f"{archive_root}/{d}" for d in
                                              ("include", "lib", "share", "LICENSES"))):
                member = tarfile.TarInfo(directory)
                member.type = tarfile.DIRTYPE
                output.addfile(member)
            for member_name, contents in payload.items():
                if member_name == omit:
                    continue
                member = tarfile.TarInfo(f"{archive_root}/{member_name}")
                member.size = len(contents)
                output.addfile(member, io.BytesIO(contents))
            if extra is not None:
                member_name, kind = extra
                member = tarfile.TarInfo(member_name.replace("{root}", archive_root))
                member.type = kind
                if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                    member.linkname = "../../outside"
                output.addfile(member, io.BytesIO(b""))
        return path

    def inspect(self, archive, *argv, body=None, cache=True, **changes):
        """Run --inspect on one unpinned archive served beside the six pins.

        changes override the served asset's fields (digest, size, state).
        """
        asset = self.asset(archive.name, archive.stat().st_size, digest_of(archive))
        asset.update(changes)
        self.cache = self.root / "cache"
        arguments = ["--inspect", INVENTORY.speech_archive(TAG).fullmatch(archive.name)["slice"]]
        if cache:
            arguments += ["--cache-dir", str(self.cache)]
        result = self.run_main(
            [*arguments, *argv], assets=self.pinned_assets() + [asset],
            downloads={asset["id"]: archive.read_bytes() if body is None else body},
        )
        if cache and self.cache.exists():
            self.assertEqual([], list(self.cache.iterdir()), "--inspect left files behind")
        return result


class InventoryTests(InventoryCase):
    def test_all_pins_ok_from_digests_with_only_the_listing_calls(self):
        code, out, err, calls = self.run_main(
            environment={**self.environment, "GH_TOKEN": "wrong-token", "GH_HOST": "other-host",
                         "GH_DEBUG": "api", "CI": "true"})
        self.assertEqual(0, code, err)
        self.assertEqual("", err)
        for pin in self.pins:
            self.assertRegex(out, rf"(?m)^  ok\s+{re.escape(pin.entry['target'])}\s+"
                                  rf"{re.escape(pin.entry['archive'])}$")
        self.assertIn(f"zzz-inventory: release {TAG}: 6 asset(s) listed", out)
        self.assertIn("unpinned speech archives (0):", out)
        self.assertIn("other assets (counted, not named): 0", out)
        self.assertIn("result: 6 of 6 pinned archive(s) ok", out)
        self.assertNotIn("notice:", out)
        self.assertNotRegex(out, "(?m)^notice: ")
        self.assertEqual(
            [f"repos/{REPOSITORY}/releases/tags/{TAG}",
             f"repos/{REPOSITORY}/releases/{RELEASE_ID}/assets?per_page=100"],
            [endpoint(call) for call in calls])
        self.assert_no_download(calls)
        # The listing uses github_api's invocation, which only differs in its endpoint.
        self.assertEqual(calls[0][0][:-1], calls[1][0][:-1])
        self.assertIn("Accept: application/vnd.github+json", calls[1][0])
        for command, kwargs in calls:
            self.assertEqual(TOKEN, kwargs["env"]["GH_TOKEN"])
            self.assertNotIn(TOKEN, " ".join(command))
            for name in ("GH_DEBUG", "GH_HOST", "ZZZ_GITHUB_TOKEN", "ZZZ_RELEASE_REPOSITORY"):
                self.assertNotIn(name, kwargs["env"])
            self.assertEqual(subprocess.PIPE, kwargs["stderr"])

    def test_unpinned_x86_64_simulator_archive_is_a_notice_and_fails_under_strict(self):
        size = 3_217_408
        assets = self.pinned_assets() + [self.asset(X86_SIM_ARCHIVE, size, SCREENSHOT_DIGEST)]
        code, out, err, calls = self.run_main(assets=assets)
        self.assertEqual(0, code, err)
        self.assertIn("unpinned speech archives (1):", out)
        self.assertIn(f"  {X86_SIM}  size={size}  digest={SCREENSHOT_DIGEST}  state=uploaded", out)
        self.assertIn(f"notice: 1 unpinned speech archive(s) in {TAG}", out)
        # test-zzz-engine.yml's annotation greps the summary for this line start.
        self.assertEqual(1, len(re.findall("(?m)^notice: ", out)))
        self.assertIn("result: 6 of 6 pinned archive(s) ok", out)
        self.assertNotIn(X86_SIM_ARCHIVE, out)
        self.assert_no_download(calls)
        code, out, err, calls = self.run_main(["--strict"], assets=assets)
        self.assertEqual(1, code)
        self.assertIn("--strict: the release carries unpinned speech archives", err)
        self.assert_no_download(calls)

    def test_unpinned_digests_print_only_when_well_formed(self):
        for digest, shown in ((None, "unavailable"), ("SHA256:" + "a" * 64, "<withheld>"),
                              ("sha1:" + "a" * 40, "<withheld>"), ("private-engine-digest", "<withheld>")):
            with self.subTest(digest=digest):
                assets = self.pinned_assets() + [self.asset(X86_SIM_ARCHIVE, 10, digest, state="starter")]
                code, out, err, _ = self.run_main(assets=assets)
                self.assertEqual(0, code, err)
                self.assertIn(f"  {X86_SIM}  size=10  digest={shown}  state=not-uploaded", out)

    def test_each_pinned_failure_exits_1_without_any_download(self):
        first = self.pins[0]
        sha = first.entry["sha256"]

        def change(**fields):
            def apply(assets):
                assets[0].update(fields)
                return assets
            return apply

        def drop_digest(assets):
            del assets[0]["digest"]
            return assets

        cases = {
            "missing": (lambda assets: assets[1:], "missing"),
            "duplicate": (lambda assets: assets + [dict(assets[0], id=assets[0]["id"] + 1000)],
                          "duplicate"),
            "not uploaded": (change(state="starter"), "not-uploaded"),
            "oversize": (change(size=PULL.MAX_ARCHIVE_BYTES + 1), "invalid-size"),
            "empty": (change(size=0), "invalid-size"),
            "digest mismatch": (change(digest="sha256:" + "0" * 64), "digest-mismatch"),
            "digest None": (change(digest=None), "digest-unavailable"),
            "digest absent": (drop_digest, "digest-unavailable"),
            "uppercase digest": (change(digest="sha256:" + sha.upper()), "digest-mismatch"),
            "SHA256: prefix": (change(digest="SHA256:" + sha), "digest-mismatch"),
            "sha1 digest": (change(digest="sha1:" + sha[:40]), "digest-mismatch"),
            "bare checksum": (change(digest=sha), "digest-mismatch"),
        }
        for label, (mutate, status) in cases.items():
            with self.subTest(case=label):
                code, out, err, calls = self.run_main(assets=mutate(self.pinned_assets()))
                self.assertEqual(1, code)
                self.assertRegex(out, rf"(?m)^  {status}\s+{re.escape(first.entry['target'])}\s")
                for pin in self.pins[1:]:
                    self.assertRegex(out, rf"(?m)^  ok\s+{re.escape(pin.entry['target'])}\s")
                self.assertIn(f"1 pinned archive(s) failed: {status}", err)
                self.assertIn("result: 5 of 6 pinned archive(s) ok", out)
                self.assertEqual(2, len(calls))
                self.assert_no_download(calls)

    def test_release_and_listing_failures_exit_1_without_any_download(self):
        filler = [self.asset(f"checksums-{index}.txt", 64, None) for index in range(94)]
        cases = {
            "draft": (self.release(draft=True), None, "release mismatch: draft"),
            "wrong tag": (self.release(tag_name="v0.1.0-rc.8"), None, "release mismatch: tag_name"),
            "release id zero": (self.release(id=0), None, "invalid release id"),
            "release id string": (self.release(id=str(RELEASE_ID)), None, "invalid release id"),
            "release id bool": (self.release(id=True), None, "invalid release id"),
            "100 assets": (None, self.pinned_assets() + filler, "100 or more assets"),
            "150 assets": (None, self.pinned_assets() + filler + filler[:50], "100 or more assets"),
            "object listing": (None, {"assets": []}, "invalid release asset list"),
        }
        for field, value in (("id", True), ("id", 0), ("size", "12"), ("size", None),
                             ("name", None), ("state", None), ("digest", 12)):
            assets = self.pinned_assets()
            assets[2][field] = value
            cases[f"asset {field}={value!r}"] = (None, assets, "invalid release asset list")
        for label, (release, assets, message) in cases.items():
            with self.subTest(case=label):
                code, out, err, calls = self.run_main(release=release, assets=assets)
                self.assertEqual(1, code)
                self.assertIn(message, err)
                self.assertNotIn("result:", out)
                self.assert_no_download(calls)
        # 99 is one page that is certainly complete.
        code, out, err, _ = self.run_main(assets=self.pinned_assets() + filler[:93])
        self.assertEqual(0, code, err)
        self.assertIn("other assets (counted, not named): 93", out)

    def test_unrecognised_assets_and_private_fields_never_appear(self):
        others = [
            "private-engine-debug-symbols-v0.1.0-rc.9.tar.gz",
            "zzz-combined-macos-arm64-v0.1.0-rc.9.tar.gz",
            "zzz-phonon-kitten-tts2-ios-arm64-v0.1.0-rc.8.tar.gz",
            "zzz-phonon-kitten-tts2-UPPER-v0.1.0-rc.9.tar.gz",
            "zzz-phonon-kitten-tts2-a/b-v0.1.0-rc.9.tar.gz",
            "zzz-phonon-kitten-tts2--v0.1.0-rc.9.tar.gz",
            "SHA256SUMS-private-engine",
        ]
        assets = self.pinned_assets() + [self.asset(name, 5, None) for name in others]
        code, out, err, _ = self.run_main(assets=assets)
        self.assertEqual(0, code, err)
        self.assertIn("other assets (counted, not named): 7", out)
        self.assertIn("unpinned speech archives (0):", out)
        for name in others:
            self.assertNotIn(name, out + err)
        self.assertNotIn("UPPER", out + err)
        self.assertNotIn("combined", out + err)

    def test_classify_is_pure_and_gives_each_pin_exactly_one_status(self):
        assets = INVENTORY.release_assets(self.pinned_assets() + [
            self.asset(X86_SIM_ARCHIVE, 7, SCREENSHOT_DIGEST), self.asset("notes.txt", 1, None)])
        assets[1]["digest"] = None
        with mock.patch.object(INVENTORY.subprocess, "run", side_effect=AssertionError("network")):
            inventory = INVENTORY.classify(self.pins, assets)
        self.assertEqual([pin for pin, _ in inventory.pinned], self.pins)
        self.assertEqual(["ok", "digest-unavailable", "ok", "ok", "ok", "ok"],
                         [status for _, status in inventory.pinned])
        self.assertTrue(all(status in INVENTORY.STATUSES for _, status in inventory.pinned))
        self.assertEqual(["digest-unavailable"], inventory.failures)
        self.assertEqual(1, inventory.other)
        (item,) = inventory.unpinned
        self.assertEqual((X86_SIM, X86_SIM_ARCHIVE, 7, SCREENSHOT_DIGEST.removeprefix("sha256:")),
                         (item.slice, item.name, item.size, item.sha256))
        # The normalised listing carries the five public fields and nothing else.
        self.assertEqual({"name", "id", "size", "state", "digest"}, set(assets[0]))
        with self.assertRaisesRegex(PULL.StageError, "more than one release tag"):
            other = PULL.Pin("v0.1.0-rc.10", self.pins[0].entry)
            INVENTORY.classify([*self.pins, other], assets)

    def test_manifest_is_validated_before_credentials(self):
        valid = json.loads(self.manifest.read_text())

        def variant(change):
            data = copy.deepcopy(valid)
            change(data)
            return json.dumps(data)

        cases = {
            "unsupported target": variant(lambda d: d["archives"].append(
                dict(d["archives"][0], target="x86_64-apple-ios"))),
            "duplicate row": variant(lambda d: d["archives"].append(copy.deepcopy(d["archives"][0]))),
            "other profile row": variant(lambda d: d["archives"].append(
                dict(d["archives"][0], profile="combined"))),
            "bad checksum": variant(lambda d: d["archives"][0].update(sha256="A" * 64)),
            "no rows": variant(lambda d: d.update(archives=[])),
            "frozen tag": variant(lambda d: d.update(release_tag="v0.1.0-rc.8")),
            "extra key": variant(lambda d: d.update(source_repository=REPOSITORY)),
            "not json": "{",
        }
        for label, text in cases.items():
            with self.subTest(case=label):
                self.manifest.write_text(text)
                with mock.patch.object(PULL, "github_environment") as credentials:
                    code, _, err, calls = self.run_main()
                self.assertEqual(1, code)
                self.assertEqual([], calls)
                credentials.assert_not_called()
                self.assertTrue(err.startswith("zzz-inventory: "), err)
        self.manifest.unlink()
        code, _, err, calls = self.run_main()
        self.assertEqual((1, []), (code, calls))
        self.assertEqual("zzz-inventory: unable to read the pins or the engine release\n", err)

    def test_local_gh_auth_is_explicit_and_ci_requires_dedicated_token(self):
        repository_only = {"ZZZ_RELEASE_REPOSITORY": REPOSITORY}
        code, _, err, calls = self.run_main(environment=repository_only)
        self.assertEqual((1, []), (code, calls))
        self.assertIn("set ZZZ_GITHUB_TOKEN; local gh credentials require --use-gh-auth", err)
        code, _, err, calls = self.run_main(["--use-gh-auth"], environment=repository_only)
        self.assertEqual(0, code, err)
        self.assertEqual(2, len(calls))
        for _, kwargs in calls:
            self.assertNotIn("GH_TOKEN", kwargs["env"])
        code, _, err, calls = self.run_main(["--use-gh-auth"],
                                            environment={**repository_only, "CI": "true"})
        self.assertEqual((1, []), (code, calls))
        self.assertIn("ZZZ_GITHUB_TOKEN", err)
        for locator in ("", "owner", "owner/repo/extra", "https://example.com/repo",
                        "owner/repo?token=secret"):
            with self.subTest(locator=locator):
                code, _, err, calls = self.run_main(
                    environment={**self.environment, "ZZZ_RELEASE_REPOSITORY": locator})
                self.assertEqual((1, []), (code, calls))
                self.assertIn("set ZZZ_RELEASE_REPOSITORY to OWNER/REPO", err)

    def test_usage_errors_exit_2_without_echoing_arguments(self):
        for argv in (["--bogus"], ["--inspect"], ["--inspect", "../private/path"],
                     ["--inspect", "IOS-X86_64"], ["--inspect", "a" * 65],
                     ["--inspect", "ios-x86_64-simulator-"], ["--inspect", "ios--sim"],
                     ["--manifest"], ["/private/positional"]):
            with self.subTest(argv=argv):
                stderr = io.StringIO()
                with (
                    mock.patch.object(INVENTORY.subprocess, "run") as run,
                    contextlib.redirect_stderr(stderr),
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaises(SystemExit) as raised,
                ):
                    INVENTORY.main(argv)
                self.assertEqual(2, raised.exception.code)
                self.assertIn("zzz_inventory: invalid arguments", stderr.getvalue())
                self.assertNotIn("private", stderr.getvalue())
                if len(argv) > 1:
                    self.assertNotIn(argv[1], stderr.getvalue())
                run.assert_not_called()
        # A pinned slice is zzz_pull.py's to verify; nothing is requested.
        code, _, err, calls = self.run_main(["--inspect", "ios-arm64-simulator"])
        self.assertEqual((2, []), (code, calls))
        self.assertIn("--inspect takes an unpinned slice", err)

    def test_errors_never_echo_private_stderr_paths_or_tracebacks(self):
        failures = [
            subprocess.CompletedProcess([], 1, REPOSITORY.encode(), f"{TOKEN} {REPOSITORY}".encode()),
            OSError(f"{REPOSITORY} {TOKEN}"),
            subprocess.TimeoutExpired(f"{REPOSITORY} {TOKEN}", 120),
            subprocess.CompletedProcess([], 0, f"{REPOSITORY} {TOKEN}".encode(), b""),
            subprocess.CompletedProcess([], 0, json.dumps([REPOSITORY]).encode(), b""),
        ]
        for failure in failures:
            with self.subTest(failure=failure):
                stdout, stderr = io.StringIO(), io.StringIO()
                with (
                    mock.patch.dict(os.environ, self.environment, clear=True),
                    mock.patch.object(INVENTORY.subprocess, "run",
                                      side_effect=failure if isinstance(failure, Exception) else None,
                                      return_value=failure),
                    contextlib.redirect_stdout(stdout),
                    contextlib.redirect_stderr(stderr),
                ):
                    self.assertEqual(1, INVENTORY.main(["--manifest", str(self.manifest)]))
                output = stdout.getvalue() + stderr.getvalue()
                for private in (REPOSITORY, TOKEN, "Traceback", str(self.root)):
                    self.assertNotIn(private, output)
                self.assertRegex(stderr.getvalue(), r"^zzz-inventory: [a-z]")
        # The release answers, its asset listing fails with private stderr.
        release = self.release()

        def listing_fails(command, **kwargs):
            if command[-1].endswith(f"/releases/tags/{TAG}"):
                return subprocess.CompletedProcess(command, 0, json.dumps(release).encode(), b"")
            return subprocess.CompletedProcess(command, 1, b"", f"{TOKEN} {REPOSITORY}".encode())

        stderr = io.StringIO()
        with (
            mock.patch.dict(os.environ, self.environment, clear=True),
            mock.patch.object(INVENTORY.subprocess, "run", side_effect=listing_fails),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(1, INVENTORY.main(["--manifest", str(self.manifest)]))
        self.assertEqual("zzz-inventory: authenticated release request failed; "
                         "check credentials and release access\n", stderr.getvalue())

    def test_tool_runs_isolated_from_any_directory(self):
        script = ROOT / "tools/scripts/zzz_inventory.py"
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        # A module planted in the working directory must not load under -I.
        (elsewhere / "json.py").write_text("raise SystemExit('planted module imported')\n")
        result = subprocess.run([sys.executable, "-I", str(script), "--help"], cwd=elsewhere,
                                capture_output=True, check=False)
        self.assertEqual(0, result.returncode, result.stderr.decode())
        self.assertIn(b"--inspect SLICE", result.stdout)
        private_manifest = self.root / "private-engine" / "missing.json"
        result = subprocess.run(
            [sys.executable, "-I", str(script), "--manifest", str(private_manifest)],
            cwd=elsewhere, capture_output=True, check=False,
            env={key: value for key, value in os.environ.items() if not key.startswith(("ZZZ_", "GH_"))})
        self.assertEqual(1, result.returncode)
        self.assertEqual(b"zzz-inventory: unable to read the pins or the engine release\n", result.stderr)

    def test_python_version_is_checked_before_zzz_pull_loads(self):
        runner = """
import runpy, sys
script = sys.argv[1]
sys.version_info = (3, 10, 0, 'final', 0)
sys.argv = [script, '--help']
runpy.run_path(script, run_name='__main__')
"""
        result = subprocess.run([sys.executable, "-I", "-c", runner,
                                 str(ROOT / "tools/scripts/zzz_inventory.py")],
                                capture_output=True, check=False)
        self.assertEqual(1, result.returncode)
        self.assertEqual(b"", result.stdout)
        self.assertEqual(b"zzz-inventory: Python 3.11+ is required (found 3.10)\n", result.stderr)


class CommittedManifestTests(unittest.TestCase):
    # No fixture patches here: the real pins and the real notice contract.
    # Counts and the tag come from the file, so an engine bump or an adopted
    # target needs no edit here.
    def test_committed_manifest_pins_every_known_target_on_one_tag(self):
        data = json.loads(PULL.DEFAULT_MANIFEST.read_text())
        tag = data["release_tag"]
        pins = INVENTORY.load_pins(PULL.DEFAULT_MANIFEST)
        self.assertEqual(len(data["archives"]), len(pins))
        self.assertEqual({tag}, {pin.release_tag for pin in pins})
        self.assertEqual(set(PULL.ZIG_TARGETS), {pin.entry["target"] for pin in pins})
        self.assertEqual({PULL.SLICES[pin.entry["target"]] for pin in pins},
                         {pin.entry["slice"] for pin in pins})
        # The x86_64 simulator is pinned exactly when zzz_pull knows its target,
        # and the inventory maps only targets zzz_pull does not know.
        self.assertEqual("x86_64-apple-ios" in PULL.ZIG_TARGETS,
                         X86_SIM in {pin.entry["slice"] for pin in pins})
        self.assertFalse({rust for rust, _ in INVENTORY.EXTRA_TARGETS.values()} & set(PULL.ZIG_TARGETS))
        archive = f"zzz-{PULL.PROFILE}-{X86_SIM}-{tag}.tar.gz"
        self.assertIsNone(INVENTORY.speech_archive(tag).fullmatch(archive[:-7]))
        self.assertEqual(X86_SIM, INVENTORY.speech_archive(tag).fullmatch(archive)["slice"])


class InspectTests(InventoryCase):
    def test_inspect_prints_the_whitelist_and_a_candidate_row_and_keeps_nothing(self):
        archive = self.unpinned_archive()
        code, out, err, calls = self.inspect(archive)
        self.assertEqual(0, code, err)
        self.assertEqual(0o700, stat.S_IMODE(self.cache.stat().st_mode))
        for expected in (
            f"inspect {X86_SIM}: {X86_SIM_ARCHIVE}",
            "  archive: size and sha256 equal the release asset; members follow zzz_pull.py's rules",
            "  schema_version: 5", "  abi_version: 1",
            f'  release_tag: equal to "{TAG}": yes', "  release: not frozen",
            f'  engine_version: equal to "{TAG[1:]}": yes',
            "  target: x86_64-ios-simulator",
            "  resolved_target: x86_64-ios.16.0...18.6-simulator",
            "  slice: equal to the archive name's slice: yes",
            '  profile: equal to "phonon-kitten-tts2": yes',
            '  models: equal to ["phonon", "kitten-tts2"]: yes',
            '  apis: equal to {"zzz_embed": 1}: yes',
            '  library: equal to "lib/libzzz_embed.a": yes',
            '  headers: equal to ["include/zzz_embed.h"]: yes',
            '  header: equal to "include/zzz_embed.h": yes',
            '  backend: equal to "cpu": yes',
            "  cpu: baseline", "  deployment_minimum: 16.0", "  position_independent: true",
            "  dependencies.system_libraries: System", "  dependencies.compiler_runtime: bundled",
            "  notice_files: equal to the schema-5 contract: yes",
            "  notice bytes: match the schema-5 contract: yes",
            "  share/zzz_embed.json target: equal to resolved_target: yes",
            "  share/zzz_embed.json profile: equal to the speech-only profile: yes",
            "  resolved_target shape: agrees with target and deployment_minimum: yes",
            "  rust target: x86_64-apple-ios",
            f"  canonical slice: {X86_SIM} (the archive name's slice: yes)",
            CANDIDATE,
        ):
            self.assertIn(expected + "\n", out)
        self.assertNotIn("android_api", out)
        row = candidate(out)
        self.assertEqual(list(self.pins[0].entry), list(row), "the manifest's field order")
        self.assertEqual({
            "target": "x86_64-apple-ios", "slice": X86_SIM, "profile": "phonon-kitten-tts2",
            "archive": X86_SIM_ARCHIVE, "sha256": digest_of(archive).removeprefix("sha256:"),
            "receipt_schema": 5, "apis": {"zzz_embed": 1}, "models": ["phonon", "kitten-tts2"],
            "library": "lib/libzzz_embed.a", "headers": ["include/zzz_embed.h"], "backend": "cpu",
            "cpu": "baseline", "deployment_minimum": "16.0", "system_libraries": ["System"],
            "notice_files": PULL.SCHEMA5_NOTICE_FILES,
        }, row)
        self.assertEqual(3, len(calls))
        self.assertIn("Accept: application/octet-stream", calls[2][0])
        self.assertIsNotNone(re.fullmatch(rf"repos/{re.escape(REPOSITORY)}/releases/assets/\d+",
                                          endpoint(calls[2])))
        self.assertEqual(TOKEN, calls[2][1]["env"]["GH_TOKEN"])
        # Repeating a slice inspects it once.
        code, _, err, calls = self.inspect(archive, "--inspect", X86_SIM)
        self.assertEqual(0, code, err)
        self.assertEqual(1, sum(is_download(call) for call in calls))

    def test_candidate_row_is_adoptable_once_zzz_pull_knows_the_target(self):
        archive = self.unpinned_archive()
        code, out, err, _ = self.inspect(archive)
        self.assertEqual(0, code, err)
        row = candidate(out)
        adopted_manifest = self.root / "adopted-manifest.json"
        data = json.loads(self.manifest.read_text())
        data["archives"].append(row)
        adopted_manifest.write_text(json.dumps(data, indent=2))
        # Pasting the row alone is inert: the verifier refuses a target it does
        # not know. Pinned to an unregistered table, so this holds after the
        # real zzz_pull.py adopts the target too.
        unregistered = {name: zig for name, zig in PULL.ZIG_TARGETS.items() if name != row["target"]}
        with mock.patch.object(PULL, "ZIG_TARGETS", unregistered), \
             self.assertRaisesRegex(PULL.StageError, "unsupported zzz target"):
            PULL.select_pin(row["target"], adopted_manifest)
        # The adoption edit, made to a copy of zzz_pull.py: the per-target tables.
        source = (ROOT / "crates/zzz-sys/zzz_pull.py").read_text()
        contract = (row["slice"], row["cpu"], row["deployment_minimum"], row["system_libraries"])
        for anchor, addition in (
            ("ZIG_TARGETS = {\n", f'    "{row["target"]}": "x86_64-ios-simulator",\n'),
            ("NEW_TARGET_CONTRACTS = {\n", f'    "{row["target"]}": {contract!r},\n'),
            ("SLICES = {\n", f'    "{row["target"]}": "{row["slice"]}",\n'),
            ("    target_patterns = {\n", f'        "{row["target"]}": '
             'rf"x86_64-ios\\.{minimum}(?:\\.\\.\\.[0-9.]+)?-simulator",\n'),
        ):
            self.assertEqual(1, source.count(anchor), anchor)
            source = source.replace(anchor, anchor + addition)
        copied = self.root / "adopted" / "zzz_pull.py"
        copied.parent.mkdir()
        copied.write_text(source)
        adopted = load(f"zzz_pull_adopted_{id(self)}", copied)
        self.addCleanup(sys.modules.pop, adopted.__name__, None)
        with mock.patch.object(adopted, "SCHEMA5_NOTICE_FILES", PULL.SCHEMA5_NOTICE_FILES):
            pin = adopted.select_pin(row["target"], adopted_manifest)
            self.assertEqual(row, pin.entry)
            # zzz_pull's full receipt validation and staging accept the archive.
            staged = adopted.stage_archive(archive, pin, self.root / "staged")
            self.assertEqual(staged, adopted.verify_staged(staged, pin))
            for existing in self.pins:
                self.assertEqual(existing.entry, adopted.select_pin(existing.entry["target"],
                                                                    adopted_manifest).entry)

    def test_digest_and_size_are_checked_before_the_tar_is_opened(self):
        archive = self.unpinned_archive()
        real = archive.read_bytes()
        for label, body, message in (
            ("short", real[:-1], "unpinned archive size differs from the release asset"),
            ("same size", bytes(len(real)), "unpinned archive checksum differs from the release digest"),
        ):
            with self.subTest(case=label), mock.patch.object(INVENTORY.tarfile, "open") as open_tar:
                code, out, err, calls = self.inspect(archive, body=body)
                self.assertEqual(1, code)
                self.assertEqual(f"zzz-inventory: {message}\n", err)
                open_tar.assert_not_called()
                self.assertEqual(1, sum(is_download(call) for call in calls))
                self.assertNotIn("candidate", out)

    def test_archives_without_a_verifiable_release_asset_are_never_downloaded(self):
        archive = self.unpinned_archive()
        for label, changes, message in (
            ("no digest", {"digest": None}, "no sha256 release digest"),
            ("other algorithm", {"digest": "sha512:" + "a" * 128}, "no sha256 release digest"),
            ("uppercase", {"digest": digest_of(archive).upper()}, "no sha256 release digest"),
            ("not uploaded", {"state": "open"}, "not uploaded"),
            ("oversize", {"size": PULL.MAX_ARCHIVE_BYTES + 1}, "outside the archive limit"),
            ("empty", {"size": 0}, "outside the archive limit"),
        ):
            with self.subTest(case=label):
                code, _, err, calls = self.inspect(archive, **changes)
                self.assertEqual(1, code)
                self.assertIn(message, err)
                self.assert_no_download(calls)
                self.assertFalse(self.cache.exists())
        code, _, err, calls = self.run_main(["--inspect", "macos-x86_64"])
        self.assertEqual(1, code)
        self.assertIn("--inspect names no single unpinned speech archive in the release", err)
        self.assert_no_download(calls)

    def test_private_receipt_fields_and_regex_failing_values_are_withheld(self):
        archive = self.unpinned_archive(
            receipt_update={
                "cpu": "baseline; private-engine",
                "deployment_minimum": "16.0-private-engine",
                "resolved_target": f"x86_64-ios.16.0-simulator {PRIVATE_PATH}",
                "dependencies": {"system_libraries": ["System", f"{PRIVATE_PATH}/libx.a"],
                                 "compiler_runtime": "private-engine-runtime"},
                "profile": "private-engine-profile",
                "schema_version": "private-engine",
                "position_independent": "private-engine",
            },
        )
        code, out, err, _ = self.inspect(archive)
        self.assertEqual(1, code)
        self.assertEqual(WITHHELD_ERROR, err)
        for expected in (
            "  schema_version: <withheld>", "  resolved_target: <withheld>", "  cpu: <withheld>",
            "  deployment_minimum: <withheld>", "  position_independent: <withheld>",
            "  dependencies.system_libraries: System, <withheld>",
            "  dependencies.compiler_runtime: other",
            '  profile: equal to "phonon-kitten-tts2": no',
            "  share/zzz_embed.json target: equal to resolved_target: no",
        ):
            self.assertIn(expected + "\n", out)
        self.assertIn("  candidate row: withheld; failed: schema_version, resolved_target, profile, "
                      "cpu, deployment_minimum, position_independent, dependencies.system_libraries, "
                      "dependencies.compiler_runtime, share/zzz_embed.json target, "
                      "resolved_target shape\n", out)
        self.assertNotIn(CANDIDATE, out)
        for private in ("source_repository", "source_commit", "builder", "build_host", "optimize",
                        "ReleaseFast"):
            self.assertNotIn(private, out)

    def test_each_failed_check_withholds_the_row(self):
        notice = next(iter(self.notice_payload))
        cases = {
            "schema 4": ({"receipt_update": {"schema_version": 4}}, "  schema_version: 4"),
            "abi": ({"receipt_update": {"abi_version": 2}}, "  abi_version: 2"),
            "tag": ({"receipt_update": {"release_tag": "v0.1.0-rc.8"}}, "  release_tag: equal to"),
            "slice": ({"receipt_update": {"slice": "ios-arm64-simulator"}}, "  slice: equal to the archive name's slice: no"),
            "header": ({"receipt_update": {"header": "include/zzz.h"}}, '  header: equal to "include/zzz_embed.h": no'),
            "models": ({"receipt_update": {"models": ["phonon"]}}, "  models: equal to"),
            "not pic": ({"receipt_update": {"position_independent": False}}, "  position_independent: false"),
            "receipt notices": ({"receipt_update": {"notice_files": {}}},
                                "  notice_files: equal to the schema-5 contract: no"),
            "notice bytes": ({"payload_update": {notice: b"altered notice"}},
                             "  notice bytes: match the schema-5 contract: no"),
            "metadata target": ({"metadata_update": {"target": "x86_64-ios.17.0-simulator"}},
                                "  share/zzz_embed.json target: equal to resolved_target: no"),
            "metadata profile": ({"metadata_update": {"models": ["phonon", "cpu-llm"]}},
                                 "  share/zzz_embed.json profile: equal to the speech-only profile: no"),
            "shape": ({"receipt_update": {"resolved_target": "x86_64-ios.17.0...18.6-simulator"},
                       "metadata_update": {"target": "x86_64-ios.17.0...18.6-simulator"}},
                      "  resolved_target shape: agrees with target and deployment_minimum: no"),
            "canonical slice": ({"slice_name": "ios-x86_64-sim"},
                                "  canonical slice: ios-x86_64-simulator "
                                "(the archive name's slice: no)"),
            "already pinned": ({"receipt_update": {"target": "aarch64-ios-simulator"}},
                               "  rust target: aarch64-apple-ios-sim (already pinned)"),
            "unknown target": ({"receipt_update": {"target": "riscv64-ios-simulator"}},
                               "  rust target: unknown (map the engine target after review)"),
            "no libraries": ({"receipt_update": {"dependencies": {"system_libraries": [],
                                                                   "compiler_runtime": "bundled"}}},
                             "  dependencies.system_libraries: <withheld>"),
        }
        for label, (changes, expected) in cases.items():
            with self.subTest(case=label):
                code, out, err, _ = self.inspect(self.unpinned_archive(**changes))
                self.assertEqual(1, code)
                self.assertEqual(WITHHELD_ERROR, err)
                self.assertIn(expected, out)
                self.assertIn("  candidate row: withheld; failed: ", out)
                self.assertNotIn(CANDIDATE, out)

    def test_unsafe_unexpected_and_missing_members_are_rejected(self):
        cases = [
            (("/absolute", tarfile.REGTYPE), None, "unsafe or unexpected archive entry"),
            (("{root}/../outside", tarfile.REGTYPE), None, "unsafe or unexpected archive entry"),
            (("{root}/include/link", tarfile.SYMTYPE), None, "unsafe or unexpected archive entry"),
            (("{root}/include/hardlink", tarfile.LNKTYPE), None, "unsafe or unexpected archive entry"),
            (("{root}/RUNTIME_TERMS.md", tarfile.SYMTYPE), "RUNTIME_TERMS.md",
             "unsafe or unexpected archive entry"),
            (("{root}/lib/device", tarfile.CHRTYPE), None, "unsafe or unexpected archive entry"),
            (("{root}/lib/pipe", tarfile.FIFOTYPE), None, "unsafe or unexpected archive entry"),
            (("{root}/extra", tarfile.REGTYPE), None, "unsafe or unexpected archive entry"),
            (("{root}/lib/libzzz_embed.a", tarfile.REGTYPE), None,
             "duplicate or excessive archive entries"),
            (("other-root", tarfile.DIRTYPE), None, "unexpected archive directory"),
            (("{root}/LICENSES/empty", tarfile.DIRTYPE), None, "unexpected archive directory"),
            (None, "include/zzz_embed.h", "missing archive payload"),
            (None, "LICENSES/Zig-MIT.txt", "missing archive payload"),
        ]
        for extra, omit, message in cases:
            with self.subTest(extra=extra, omit=omit):
                archive = self.unpinned_archive(extra=extra, omit=omit)
                code, out, err, _ = self.inspect(archive)
                self.assertEqual(1, code)
                self.assertEqual(f"zzz-inventory: {message}\n", err[err.index("zzz-inventory: "):])
                self.assertNotIn("candidate", out)
                self.assertNotIn("  target:", out)
        self.assertFalse((self.root / "outside").exists())

    def test_json_and_archive_limits_are_zzz_pulls(self):
        # Large enough for the release and its listing, not for this receipt.
        padded = self.unpinned_archive(receipt_update={"padding": "x" * 20_000})
        with mock.patch.object(PULL, "MAX_JSON_BYTES", 10_000):
            code, _, err, _ = self.inspect(padded)
        self.assertEqual(1, code)
        self.assertEqual("zzz-inventory: metadata exceeds size limit\n", err)
        archive = self.unpinned_archive()
        with mock.patch.object(PULL, "MAX_PAYLOAD_BYTES", 8):
            code, _, err, _ = self.inspect(archive)
        self.assertEqual(1, code)
        self.assertIn("invalid payload size", err)
        with mock.patch.object(PULL, "MAX_ARCHIVE_BYTES", archive.stat().st_size - 1):
            code, _, err, calls = self.inspect(archive)
        self.assertEqual(1, code)
        self.assertIn("outside the archive limit", err)
        self.assert_no_download(calls)

    def test_default_download_directory_is_private_and_removed(self):
        archive = self.unpinned_archive()
        temporary = self.root / "tmp"
        temporary.mkdir(mode=0o700)
        made = []
        mkdtemp = tempfile.mkdtemp

        def recording(*args, **kwargs):
            path = mkdtemp(*args, **kwargs)
            made.append((path, stat.S_IMODE(os.stat(path).st_mode)))
            return path

        for body in (None, b"corrupt"):
            with self.subTest(failure=body is not None), \
                 mock.patch.object(tempfile, "tempdir", str(temporary)), \
                 mock.patch.object(INVENTORY.tempfile, "mkdtemp", side_effect=recording):
                code, _, err, _ = self.inspect(archive, cache=False, body=body)
                self.assertEqual(0 if body is None else 1, code, err)
                self.assertEqual([], list(temporary.iterdir()))
        self.assertTrue(made)
        self.assertTrue(all(mode == 0o700 for _, mode in made))

    def test_a_frozen_release_never_yields_a_schema5_row(self):
        # zzz_pull refuses schema 5 on a frozen tag, so a manifest on one holds
        # only schema-4 pins; an unpinned archive beside them is not adoptable.
        archive = self.unpinned_archive()
        with mock.patch.object(INVENTORY, "load_pins", return_value=self.pins), \
             mock.patch.object(PULL, "FROZEN_RELEASE_TAGS", PULL.FROZEN_RELEASE_TAGS | {TAG}):
            code, out, err, _ = self.inspect(archive)
        self.assertEqual(1, code)
        self.assertEqual(WITHHELD_ERROR, err)
        self.assertIn("  release: frozen: cannot take a schema-5 pin\n", out)
        self.assertIn("  candidate row: withheld; failed: release\n", out)
        self.assertNotIn(CANDIDATE, out)

    def drop_pin(self, target):
        """Serve the release without one known target's pin, as a custom --manifest would."""
        self.manifest_data["archives"] = [entry for entry in self.manifest_data["archives"]
                                          if entry["target"] != target]
        self.manifest.write_text(json.dumps(self.manifest_data))
        self.pins = INVENTORY.load_pins(self.manifest)

    def test_a_known_unpinned_target_needs_zzz_pulls_slice_and_contract(self):
        self.drop_pin("aarch64-unknown-linux-gnu")
        linux = {
            "receipt_update": {"target": "aarch64-linux-gnu",
                               "resolved_target": "aarch64-linux.4.19...6.1-gnu.2.28",
                               "deployment_minimum": "glibc-2.28",
                               "dependencies": {"system_libraries": ["c", "m", "pthread", "dl"],
                                                "compiler_runtime": "bundled"}},
            "metadata_update": {"target": "aarch64-linux.4.19...6.1-gnu.2.28"},
        }
        older = copy.deepcopy(linux)
        older["receipt_update"].update(
            resolved_target="aarch64-linux.4.19...6.1-gnu.2.17", deployment_minimum="glibc-2.17",
            dependencies={"system_libraries": ["c"], "compiler_runtime": "bundled"})
        older["metadata_update"]["target"] = "aarch64-linux.4.19...6.1-gnu.2.17"
        for label, slice_name, changes, expected in (
            ("slice", "linux-arm64-gnu", linux,
             "  canonical slice: linux-arm64 (the archive name's slice: no)"),
            ("contract", "linux-arm64", older,
             "  target contract: cpu, deployment_minimum and system_libraries equal zzz_pull's: no"),
        ):
            with self.subTest(case=label):
                code, out, err, _ = self.inspect(self.unpinned_archive(slice_name, **changes))
                self.assertEqual(1, code)
                self.assertEqual(WITHHELD_ERROR, err)
                self.assertIn(expected + "\n", out)
                self.assertNotIn(CANDIDATE, out)
        # The archive zzz_pull would accept yields the row it accepts.
        archive = self.unpinned_archive("linux-arm64", **linux)
        code, out, err, _ = self.inspect(archive)
        self.assertEqual(0, code, err)
        self.assertIn("  target contract: cpu, deployment_minimum and system_libraries "
                      "equal zzz_pull's: yes\n", out)
        row = candidate(out)
        self.manifest_data["archives"].append(row)
        self.manifest.write_text(json.dumps(self.manifest_data))
        self.assertEqual(row, PULL.select_pin(row["target"], self.manifest).entry)

    def test_android_page_size_alone_withholds_the_row(self):
        # A valid android-arm64 archive, its pin dropped so the target is
        # adoptable: the page size is the only check that can withhold it.
        self.drop_pin("aarch64-linux-android")
        android = {
            "receipt_update": {"target": "aarch64-linux-android",
                               "resolved_target": "aarch64-linux.5.10-android.29",
                               "deployment_minimum": "29", "android_api": 29,
                               "elf_max_page_size": 16384,
                               "dependencies": {"system_libraries": ["c", "m", "dl"],
                                                "compiler_runtime": "bundled"}},
            "metadata_update": {"target": "aarch64-linux.5.10-android.29"},
        }
        code, out, err, _ = self.inspect(self.unpinned_archive("android-arm64", **android))
        self.assertEqual(0, code, err)
        for expected in ("  android_api: equal to deployment_minimum: yes",
                         "  elf_max_page_size: equal to 16384: yes",
                         "  rust target: aarch64-linux-android",
                         "  canonical slice: android-arm64 (the archive name's slice: yes)"):
            self.assertIn(expected + "\n", out)
        row = candidate(out)
        for page_size in (4096, 65536, None):
            with self.subTest(page_size=page_size):
                changed = copy.deepcopy(android)
                changed["receipt_update"]["elf_max_page_size"] = page_size
                code, out, err, _ = self.inspect(self.unpinned_archive("android-arm64", **changed))
                self.assertEqual(1, code)
                self.assertEqual(WITHHELD_ERROR, err)
                self.assertIn("  elf_max_page_size: equal to 16384: no\n", out)
                self.assertIn("  candidate row: withheld; failed: elf_max_page_size\n", out)
        self.manifest_data["archives"].append(row)
        self.manifest.write_text(json.dumps(self.manifest_data))
        self.assertEqual(row, PULL.select_pin(row["target"], self.manifest).entry)

    def test_pins_come_from_one_read_of_the_manifest(self):
        # Two identical rows, replaced by one row after the first read: every
        # row must still be checked against the bytes that were read.
        single = json.loads(self.manifest.read_text())
        doubled = copy.deepcopy(single)
        doubled["archives"].append(copy.deepcopy(doubled["archives"][0]))
        reads = [json.dumps(doubled).encode()]
        read_bytes = Path.read_bytes

        def replaced(path):
            if path == self.manifest:
                return reads.pop(0) if reads else json.dumps(single).encode()
            return read_bytes(path)

        with mock.patch.object(Path, "read_bytes", replaced):
            with self.assertRaisesRegex(PULL.StageError, "missing or duplicate target/profile pin"):
                INVENTORY.load_pins(self.manifest)
        self.assertEqual([], reads)

    def test_resolved_target_shape_follows_the_platform(self):
        for target, resolved, minimum, expected in (
            ("x86_64-ios-simulator", "x86_64-ios.16.0...18.6-simulator", "16.0", True),
            ("aarch64-macos-none", "aarch64-macos.14.0-none", "14.0", True),
            ("x86_64-linux-gnu", "x86_64-linux.4.19...6.1-gnu.2.28", "glibc-2.28", True),
            ("aarch64-linux-android", "aarch64-linux.5.10-android.29", "29", True),
            # Each platform's shape is refused on the other.
            ("aarch64-macos-none", "aarch64-macos-none.14.0", "14.0", False),
            ("x86_64-ios-simulator", "x86_64-ios.4.19-simulator.16.0", "16.0", False),
            ("x86_64-linux-gnu", "x86_64-linux.glibc-2.28-gnu", "glibc-2.28", False),
            ("aarch64-linux-android", "aarch64-linux.29-android", "29", False),
            # A system zzz_pull has no pattern for.
            ("x86_64-windows-gnu", "x86_64-windows.10-gnu", "10", False),
            ("x86_64-windows-gnu", "x86_64-windows-gnu.10", "10", False),
        ):
            with self.subTest(target=target, resolved=resolved):
                self.assertIs(expected, INVENTORY.resolved_consistent(target, resolved, minimum))

    def test_decompression_is_bounded_before_tarfile_reads_a_header(self):
        archive = self.unpinned_archive()
        unpacked = gzip.decompress(archive.read_bytes())
        # Rewrite the same members with a large pax header on the first one:
        # tarfile reads an extended header in full before any member size check.
        padded = self.root / "padded" / archive.name
        padded.parent.mkdir()
        with tarfile.open(archive, "r:gz") as source, \
             tarfile.open(padded, "w:gz", format=tarfile.PAX_FORMAT) as output:
            for index, member in enumerate(source.getmembers()):
                if index == 0:
                    member.pax_headers = {"comment": "x" * 256 * 1024}
                output.addfile(member, source.extractfile(member) if member.isreg() else None)
        limit = len(unpacked) + 64 * 1024
        with mock.patch.object(INVENTORY, "UNPACKED_LIMIT", limit):
            code, out, err, _ = self.inspect(archive)
            self.assertEqual(0, code, err)
            with self.tracked() as reached:
                code, out, err, _ = self.inspect(padded)
        self.assertEqual(1, code)
        self.assertEqual("zzz-inventory: unpacked archive exceeds size limit\n", err)
        self.assertNotIn("  target:", out)
        # Refused before inflating past the limit, not after reading it all.
        self.assertLessEqual(max(reached), limit + 1)
        self.assertEqual(PULL.MAX_PAYLOAD_BYTES + INVENTORY.HEADER_BUDGET, INVENTORY.UNPACKED_LIMIT)

    @contextlib.contextmanager
    def tracked(self):
        """The decompressed stream's position after every read the inventory makes."""
        reached = []
        read = INVENTORY.Bounded.read

        def recording(bounded, size=-1):
            try:
                return read(bounded, size)
            finally:
                reached.append(bounded.raw.tell())

        with mock.patch.object(INVENTORY.Bounded, "read", recording):
            yield reached

    def rewritten(self, archive, label, change):
        """The archive's members written again in PAX format; change(index, member) edits one."""
        path = self.root / label / archive.name
        path.parent.mkdir()
        with tarfile.open(archive, "r:gz") as source, \
             tarfile.open(path, "w:gz", format=tarfile.PAX_FORMAT) as output:
            for index, member in enumerate(source.getmembers()):
                change(index, member)
                output.addfile(member, source.extractfile(member) if member.isreg() else None)
        return path

    def test_headers_have_their_own_budget(self):
        # Within the unpacked limit, but a header larger than all real headers
        # together: tarfile would parse it into memory before yielding a member.
        archive = self.unpinned_archive()

        def pad(index, member):
            if index == 0:
                member.pax_headers = {"comment": "x" * (INVENTORY.HEADER_BUDGET + 4096)}

        padded = self.rewritten(archive, "header-padded", pad)
        with self.tracked() as reached:
            code, out, err, _ = self.inspect(padded)
        self.assertEqual(1, code)
        self.assertEqual("zzz-inventory: archive headers exceed size limit\n", err)
        self.assertNotIn("  target:", out)
        self.assertLessEqual(max(reached), INVENTORY.HEADER_BUDGET + 1)
        # The payload reads after the walk are not charged to the budget: a
        # receipt larger than it still reads.
        large = self.unpinned_archive(receipt_update={"padding": "x" * 64 * 1024})
        with mock.patch.object(INVENTORY, "HEADER_BUDGET", 32 * 1024):
            code, out, err, _ = self.inspect(large)
        self.assertEqual(0, code, err)
        self.assertIn(CANDIDATE, out)

    def test_sparse_members_are_rejected(self):
        archive = self.unpinned_archive()

        def sparse(_, member):
            if member.name.endswith("/RUNTIME_TERMS.md"):
                # GNU sparse 0.1: tarfile reports the member as regular.
                member.pax_headers = {"GNU.sparse.map": f"0,{member.size}"}

        code, out, err, _ = self.inspect(self.rewritten(archive, "sparse", sparse))
        self.assertEqual(1, code)
        self.assertEqual("zzz-inventory: unsafe or unexpected archive entry\n", err)
        self.assertNotIn("candidate", out)

    def test_tarfile_errors_beyond_tar_error_get_a_fixed_message(self):
        # About 600 chained pax headers: 600 KiB, inside the header budget, and
        # deeper than tarfile's recursion through _proc_pax can go.
        archive = self.unpinned_archive()
        record = b"30 comment=" + b"x" * 18 + b"\n"
        header = tarfile.TarInfo("PaxHeader")
        header.type, header.size = tarfile.XHDTYPE, len(record)
        block = header.tobuf(format=tarfile.USTAR_FORMAT) + record.ljust(512, b"\0")
        chained = self.root / "chained" / archive.name
        chained.parent.mkdir()
        chained.write_bytes(gzip.compress(block * 600 + gzip.decompress(archive.read_bytes())))
        cases = [("chained pax headers", chained, None)]
        for error in (IndexError, MemoryError, RecursionError):
            cases.append((error.__name__, archive, error("private /home/private-builder/work")))
        for label, path, error in cases:
            with self.subTest(case=label), \
                 mock.patch.object(INVENTORY.tarfile, "open",
                                   side_effect=error) if error else contextlib.nullcontext():
                code, out, err, _ = self.inspect(path)
                self.assertEqual(1, code)
                self.assertEqual("zzz-inventory: unable to read the unpinned archive\n", err)
                self.assertNotIn("candidate", out)

    def test_a_download_that_cannot_be_deleted_fails_the_run(self):
        archive = self.unpinned_archive()
        temporary = self.root / "tmp"
        temporary.mkdir(mode=0o700)
        rmtree = shutil.rmtree

        def refusing(path, *args, **kwargs):
            raise PermissionError(13, "denied", str(path))

        def refusing_scratch(path, *args, **kwargs):
            if Path(path).name.startswith("zzz-inventory-"):
                refusing(path)
            return rmtree(path, *args, **kwargs)

        calls = []

        def refusing_once(path, *args, **kwargs):
            calls.append(path)
            if len(calls) == 1:
                refusing(path)
            return rmtree(path, *args, **kwargs)

        # Default (scratch) directory: main deletes it again and reports once.
        size_error = "unpinned archive size differs from the release asset"
        for label, side_effect, body, expected, report in (
            ("stays", refusing, None, [INVENTORY.TEMPORARY_CLEANUP_FAILED], True),
            ("stays after an error", refusing, b"corrupt",
             [size_error, INVENTORY.TEMPORARY_CLEANUP_FAILED], False),
            ("only the scratch directory stays", refusing_scratch, None,
             [INVENTORY.TEMPORARY_CLEANUP_FAILED], True),
            ("deleted on the second try", refusing_once, None, [], True),
        ):
            calls.clear()
            with self.subTest(case=label):
                with mock.patch.object(tempfile, "tempdir", str(temporary)), \
                     mock.patch.object(INVENTORY.shutil, "rmtree", side_effect=side_effect):
                    code, out, err, _ = self.inspect(archive, cache=False, body=body)
                self.assertEqual(1 if expected else 0, code, err)
                self.assertEqual("".join(f"zzz-inventory: {line}\n" for line in expected), err)
                self.assertEqual(report, CANDIDATE in out)
                self.assertNotIn(str(temporary), err)
                for leftover in temporary.iterdir():
                    rmtree(leftover)
        # A --cache-dir download that stays is the inspection's own failure.
        cache = self.root / "user-cache"
        cache.mkdir(mode=0o700)
        with mock.patch.object(INVENTORY.shutil, "rmtree", side_effect=refusing):
            code, out, err, _ = self.run_main(
                ["--inspect", X86_SIM, "--cache-dir", str(cache)],
                assets=self.pinned_assets() + [self.asset(archive.name, archive.stat().st_size,
                                                          digest_of(archive))],
                downloads={self.next_id - 1: archive.read_bytes()},
            )
        self.assertEqual(1, code)
        self.assertEqual(f"zzz-inventory: {INVENTORY.INSPECT_CLEANUP_FAILED}\n", err)
        self.assertNotIn(CANDIDATE, out)
        self.assertEqual(1, len(list(cache.iterdir())))
        # A clean run still deletes everything and exits 0.
        with mock.patch.object(tempfile, "tempdir", str(temporary)):
            code, _, err, _ = self.inspect(archive, cache=False)
        self.assertEqual(0, code, err)
        self.assertEqual([], list(temporary.iterdir()))

    def test_cache_dir_must_be_private(self):
        archive = self.unpinned_archive()
        public = self.root / "cache"
        public.mkdir(mode=0o755)
        public.chmod(0o755)
        code, _, err, calls = self.inspect(archive)
        self.assertEqual(1, code)
        self.assertIn("private permissions (0700)", err)
        self.assert_no_download(calls)
        public.rmdir()
        public.symlink_to(self.root / "unpinned")
        # A linked --cache-dir is refused before anything is requested.
        code, _, err, calls = self.run_main(
            ["--inspect", X86_SIM, "--cache-dir", str(public)],
            assets=self.pinned_assets() + [self.asset(archive.name, archive.stat().st_size,
                                                      digest_of(archive))])
        self.assertEqual(1, code)
        self.assertIn("must not be a link", err)
        self.assert_no_download(calls)


# --- workflow hygiene (string level, as test_verify_zzz_android.py) ---------


WORKFLOW = ROOT / ".github/workflows/test-zzz-engine.yml"


def repository_checkout():
    """build-apple.yml's one checkout pin; Dependabot moves every workflow's together."""
    pins = set(re.findall(r"uses: (actions/checkout@[0-9a-f]{40})(?:\s|$)",
                          (ROOT / ".github/workflows/build-apple.yml").read_text()))
    if len(pins) != 1:
        raise AssertionError(f"build-apple.yml pins actions/checkout {len(pins)} ways")
    return "uses: " + pins.pop()


CHECKOUT = repository_checkout()


def job(text, job_id):
    lines = text.splitlines()
    start = lines.index(f"  {job_id}:")
    end = len(lines)
    for index in range(start + 1, len(lines)):
        if re.match(r"^  [A-Za-z0-9_-]+:\s*$", lines[index]) or re.match(r"^\S", lines[index]):
            end = index
            break
    return "\n".join(lines[start:end])


def header(job_text):
    return job_text.split("\n    steps:\n", 1)[0]


def steps(job_text):
    """Each step's text, full-line comments dropped."""
    blocks = []
    for line in job_text.split("\n    steps:\n", 1)[1].splitlines():
        if line.startswith("      - "):
            blocks.append([line])
        elif blocks and not line.lstrip().startswith("#"):
            blocks[-1].append(line)
    return ["\n".join(block) for block in blocks]


class WorkflowHygieneTests(unittest.TestCase):
    def setUp(self):
        self.text = WORKFLOW.read_text()
        self.job = job(self.text, "zzz-inventory")
        self.blocks = steps(self.job)

    def test_job_runs_in_the_master_only_environment_without_tooling(self):
        head = header(self.job)
        for line in ("    name: Engine release inventory\n",
                     "    if: github.ref == 'refs/heads/master' && github.repository == 'xybrid-ai/xybrid'\n",
                     "    environment: zzz-engine\n",
                     "    runs-on: ubuntu-latest\n", "    timeout-minutes: 10\n",
                     "      ZZZ_CI_ENABLED: ${{ secrets.ZZZ_GITHUB_TOKEN != '' }}\n"):
            self.assertIn(line, head + "\n")
        # The guard comes before the environment, so a skipped job never reaches it.
        self.assertLess(head.index("    if: github.ref == 'refs/heads/master'"),
                        head.index("    environment: zzz-engine"))
        # The job env only compares the secrets with ''.
        comparisons = re.findall(r"secrets\.ZZZ_\w+( != '')?", head)
        self.assertTrue(comparisons)
        self.assertTrue(all(comparisons))
        code = "\n".join(line for line in self.job.splitlines() if not line.lstrip().startswith("#"))
        for forbidden in ("upload-artifact", "actions/cache", "rust-toolchain", "rust-cache",
                          "setup-python", "set -x", "--inspect", "zzz-release", "cargo ", "bazel"):
            self.assertNotIn(forbidden, code)
        self.assertEqual([CHECKOUT.removeprefix("uses: ")],
                         re.findall(r"uses: (\S+)", code))

    def test_exactly_one_step_sees_the_secrets_right_after_checkout(self):
        with_secrets = [i for i, block in enumerate(self.blocks) if "secrets.ZZZ_" in block]
        self.assertEqual([1], with_secrets)
        self.assertIn(CHECKOUT, self.blocks[0])
        self.assertIn("persist-credentials: false", self.blocks[0])
        stage = self.blocks[1]
        self.assertEqual(1, stage.count("${{ secrets.ZZZ_GITHUB_TOKEN }}"))
        self.assertEqual(1, stage.count("${{ secrets.ZZZ_RELEASE_REPOSITORY }}"))
        self.assertIn("if: env.ZZZ_CI_ENABLED == 'true'", stage)
        for needle in ("set -euo pipefail", "umask 077",
                       'python3 -I tools/scripts/zzz_inventory.py --cache-dir "$RUNNER_TEMP/zzz-inventory"',
                       'tee -a "$GITHUB_STEP_SUMMARY"', 'rm -rf "$RUNNER_TEMP/zzz-inventory"'):
            self.assertIn(needle, stage)
        self.assertLess(stage.index("set -euo pipefail"), stage.index("python3 -I"))
        self.assertLess(stage.index("umask 077"), stage.index("python3 -I"))
        # Removal is a trap, so it also runs when the inventory fails.
        self.assertRegex(stage, r"trap '[^']*rm -rf \"\$RUNNER_TEMP/zzz-inventory\"[^']*' EXIT")
        self.assertLess(stage.index("trap '"), stage.index("python3 -I"))
        # Unpinned archives annotate a green run; the annotation text is fixed.
        guard = """if grep -q '^notice: ' "$GITHUB_STEP_SUMMARY"; then"""
        self.assertIn(guard, stage)
        self.assertLess(stage.index('tee -a "$GITHUB_STEP_SUMMARY"'), stage.index(guard))
        annotations = [line.strip() for line in stage.splitlines() if "::notice" in line]
        self.assertEqual(1, len(annotations))
        self.assertTrue(annotations[0].startswith('echo "::notice title=zzz engine inventory::'))
        self.assertGreater(stage.index(annotations[0]), stage.index(guard))
        for expansion in ("$", "`"):
            self.assertNotIn(expansion, annotations[0])
        notices = [block for block in self.blocks
                   if "if: env.ZZZ_CI_ENABLED != 'true'" in block and "::notice" in block]
        self.assertEqual(1, len(notices))
        self.assertEqual(3, len(self.blocks))

    def test_every_secret_reference_in_the_file_is_accounted_for(self):
        # Each job: its env flag plus its one credential step; nothing else.
        total = 0
        for job_id in ("test-zzz-engine", "windows-speech", "zzz-inventory"):
            text = job(self.text, job_id)
            blocks = steps(text)
            holders = [block for block in blocks if "secrets.ZZZ_" in block]
            self.assertEqual(1, len(holders), job_id)
            total += header(text).count("secrets.ZZZ_") + holders[0].count("secrets.ZZZ_")
        self.assertEqual(self.text.count("secrets.ZZZ_"), total)

    def test_windows_runs_real_sdk_and_csharp_speech_only_on_trusted_master(self):
        windows = job(self.text, "windows-speech")
        self.assertIn("if: github.ref == 'refs/heads/master' && github.repository == 'xybrid-ai/xybrid'", header(windows))
        self.assertIn("environment: zzz-engine", header(windows))
        self.assertIn("runs-on: windows-2025", header(windows))
        self.assertNotRegex(windows, "upload-artifact|actions/cache|continue-on-error")
        blocks = steps(windows)
        self.assertIn(CHECKOUT, blocks[0])
        self.assertIn("persist-credentials: false", blocks[0])
        self.assertIn("secrets.ZZZ_GITHUB_TOKEN", blocks[1])
        self.assertIn("-I tools/scripts/zzz_pull.py --target x86_64-pc-windows-msvc", blocks[1])
        order = [windows.index(text) for text in (
            "--verify-only", "windows_owner_rights", "xybrid-zzz-sys --features bindings",
            "xybrid_bolt --features tts-zzz", "stage_unity_desktop_ort.py windows",
            "test-unity-windows-speech.ps1 -PluginDir target/debug", "ZZZ_REQUIRE_FIXTURES: '1'",
            "zzz_phonon_31m_offline_dialogue -- --exact", "1 passed")]
        self.assertEqual(order, sorted(order))

    def test_triggers_purpose_and_paths(self):
        lines = self.text.splitlines()
        self.assertTrue(lines[0].startswith("# Purpose: "))
        # The matrix fetches three slices; the inventory compares every pin.
        self.assertIn("# Purpose: Fetch, verify and link the macOS arm64, Linux x86_64 and "
                      "Android arm64 engine slices into Rust tests, ", lines[0])
        self.assertIn("compare every pin with the engine release's assets and digests.", lines[0])
        self.assertNotIn("each pinned target", lines[0])
        self.assertNotIn("the pinned Phonon/Kitten-only engine slices", lines[0])
        self.assertTrue(lines[1].startswith('name: "CI: '))
        on = self.text.split("\non:\n", 1)[1].split("\nconcurrency:", 1)[0]
        self.assertNotIn("pull_request", on)
        self.assertIn("    branches: [master]", on)
        self.assertIn("      - 'tools/scripts/zzz_inventory.py'\n", on)
        self.assertGreater(on.index('"!**.md"'), on.index("'tools/scripts/zzz_inventory.py'"))
        self.assertIn("  group: test-zzz-engine-${{ github.ref }}\n", self.text)


if __name__ == "__main__":
    unittest.main()
