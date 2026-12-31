"""Report validation, timeout handling, and diagnostics for the RN smoke runners."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rn_consumer_smoke import run_android, run_ios
from rn_consumer_smoke.report import (
    REPORT_SCHEMA_VERSION,
    REPORT_FILE_NAME,
    REQUIRED_STEP_IDS,
    ReportError,
    validate_report,
    validate_report_file,
    wait_for_report,
)


def ok_report(**overrides):
    report = {
        "schemaVersion": REPORT_SCHEMA_VERSION,
        "runId": "run-test-1",
        "startedAt": "2026-11-16T10:00:00+00:00",
        "finishedAt": "2026-11-16T10:01:00+00:00",
        "success": True,
        "versions": {
            "npmPackage": "0.18.0",
            "nativeSdk": "0.18.0",
            "expo": "58.0.25",
            "reactNative": "0.88.1",
        },
        "results": [{"id": step_id, "ok": True} for step_id in REQUIRED_STEP_IDS],
    }
    report.update(overrides)
    return report


class ValidateReportTests(unittest.TestCase):
    def test_accepts_a_complete_successful_report(self):
        validate_report(ok_report())

    def test_rejects_missing_steps(self):
        report = ok_report()
        report["results"] = [r for r in report["results"] if r["id"] != "warmup"]
        with self.assertRaisesRegex(ReportError, "incomplete"):
            validate_report(report)

    def test_rejects_failed_steps(self):
        report = ok_report()
        for entry in report["results"]:
            if entry["id"] == "inference":
                entry["ok"] = False
        with self.assertRaisesRegex(ReportError, "failed steps: inference"):
            validate_report(report)

    def test_rejects_version_mismatch(self):
        report = ok_report()
        report["versions"]["nativeSdk"] = "0.19.0"
        with self.assertRaisesRegex(ReportError, "version mismatch"):
            validate_report(report)

    def test_rejects_success_without_release(self):
        report = ok_report()
        for entry in report["results"]:
            if entry["id"] == "release":
                entry["ok"] = False
        report["success"] = True
        with self.assertRaisesRegex(ReportError, "failed steps: release"):
            validate_report(report)

    def test_rejects_stale_run_id(self):
        with self.assertRaisesRegex(ReportError, "stale report"):
            validate_report(ok_report(), expected_run_id="other")

    def test_rejects_missing_file(self):
        with self.assertRaisesRegex(ReportError, "report missing"):
            validate_report_file(Path("/tmp/xybrid-no-such-report.json"))

    def test_rejects_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaisesRegex(ReportError, "not valid JSON"):
                validate_report_file(path)


class WaitForReportTests(unittest.TestCase):
    def test_ignores_previous_device_reports_even_with_a_later_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "report.json"
            reports = iter([ok_report(runId="previous", success=False), ok_report(runId="current")])

            def pull():
                dest.write_text(json.dumps(next(reports)))

            wait_for_report(pull, dest, timeout_s=1, poll_s=0.01, expected_run_id="current")
            validate_report_file(dest, expected_run_id="current")

    def test_returns_when_a_valid_report_appears(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "report.json"

            def pull():
                dest.write_text(json.dumps(ok_report()), encoding="utf-8")

            path = wait_for_report(pull, dest, timeout_s=5, poll_s=0.01)
            self.assertEqual(path, dest)

    def test_timeout_raises_report_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "report.json"

            def pull():
                return None

            with self.assertRaisesRegex(ReportError, "timed out"):
                wait_for_report(pull, dest, timeout_s=0.05, poll_s=0.01)

    def test_retries_empty_and_partially_written_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "report.json"
            complete = json.dumps(ok_report())
            snapshots = iter(("", complete[:-1], complete))

            def pull():
                dest.write_text(next(snapshots), encoding="utf-8")

            self.assertEqual(wait_for_report(pull, dest, timeout_s=5, poll_s=0.01), dest)

    def test_timeout_includes_last_parse_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "report.json"

            def pull():
                dest.write_text("{", encoding="utf-8")

            with self.assertRaisesRegex(ReportError, "timed out.*not valid JSON"):
                wait_for_report(pull, dest, timeout_s=0.05, poll_s=0.01)

    def test_finished_failure_stops_immediately(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "report.json"
            failed = ok_report(success=False)
            for entry in failed["results"]:
                if entry["id"] == "inference":
                    entry["ok"] = False
            pulls = iter((json.dumps(failed),))

            def pull():
                dest.write_text(next(pulls), encoding="utf-8")

            with self.assertRaisesRegex(ReportError, "^qualification failed: failed steps"):
                wait_for_report(pull, dest, timeout_s=5, poll_s=0.01)

    def test_stale_started_at_is_rejected_until_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "report.json"
            stale = ok_report(startedAt="2020-01-01T00:00:00+00:00", success=False)

            def pull():
                dest.write_text(json.dumps(stale), encoding="utf-8")

            with self.assertRaisesRegex(ReportError, "timed out.*stale"):
                wait_for_report(
                    pull,
                    dest,
                    timeout_s=0.05,
                    poll_s=0.01,
                    started_after=1_700_000_000,
                )


class IosSpeechTests(unittest.TestCase):
    def test_legacy_npm_smoke_and_required_speech(self):
        report = ok_report()
        run_ios.check_speech(report, require_kitten=False)
        with self.assertRaisesRegex(ReportError, "phonon"):
            run_ios.check_speech(report, require_kitten=False, require_phonon=True)
        report["versions"]["npmPackage"] = "0.24.0"
        with self.assertRaisesRegex(ReportError, "phonon"):
            run_ios.check_speech(report, require_kitten=False)
        report["results"].append({"id": "phonon", "ok": False})
        with self.assertRaisesRegex(ReportError, "phonon"):
            run_ios.check_speech(report, require_kitten=False)
        report["results"][-1]["ok"] = True
        run_ios.check_speech(report, require_kitten=False)
        with self.assertRaisesRegex(ReportError, "kitten"):
            run_ios.check_speech(report, require_kitten=True)

    def test_phonon_cannot_substitute_for_kitten(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "model_metadata.json").write_text(
                json.dumps({"execution_template": {"type": "ZzzPhonon"}}))
            with self.assertRaisesRegex(ValueError, "Kitten"):
                run_ios.stage_speech(Path(tmp), tmp)

    def test_device_stages_only_requested_weights_and_requires_a_fresh_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, kitten = root / "gemma", root / "kitten"
            model.mkdir()
            (model / "model_metadata.json").write_text("{}")
            (model / "model.gguf").touch()
            kitten.mkdir()
            metadata = (Path(__file__).resolve().parents[3] /
                        "bindings/unity/Samples~/KittenTts/model_metadata.json").read_text()
            (kitten / "model_metadata.json").write_text(metadata)
            files = json.loads(metadata)["files"]
            for name in files + ["unrelated.gguf"]:
                (kitten / name).touch()
            actions = []
            config = {}

            def devicectl(command, *, env, check):
                self.assertEqual(command[:3], ["xcrun", "devicectl", "device"])
                self.assertIn("phone-1", command)
                self.assertEqual(env["DEVICECTL_CHILD_XYBRID_CI"], "1")
                action = " ".join(command[3:5])
                actions.append(action)
                if action.startswith("copy"):
                    self.assertIn("dev.xybrid.custom", command)
                    self.assertIn("appDataContainer", command)
                    source = command[command.index("--source") + 1]
                    dest = command[command.index("--destination") + 1]
                    if action == "copy to":
                        self.assertEqual(dest, "Documents/models")
                        staged = Path(source)
                        self.assertTrue((staged / "functiongemma-270m-it/model.gguf").is_file())
                        self.assertCountEqual([p.name for p in (staged / "kitten-tts-2").iterdir()],
                                              files + ["model_metadata.json"])
                        config.update(json.loads((staged / "speech.json").read_text()))
                        self.assertTrue(config["kitten"])
                    else:
                        self.assertEqual(source, "Documents/" + REPORT_FILE_NAME)
                        report = ok_report(runId=config["runId"])
                        report["results"].extend([{"id": name, "ok": True} for name in ("phonon", "kitten")])
                        Path(dest).write_text(json.dumps(report))

            with (patch.object(run_ios.subprocess, "run", side_effect=devicectl),
                  patch.dict(os.environ, XYBRID_KITTEN_DIR=str(kitten))):
                result = run_ios.main(["--app", tmp, "--device", "phone-1", "--out-dir", tmp,
                                       "--model-dir", str(model), "--bundle-id", "dev.xybrid.custom",
                                       "--timeout", "1"])
            self.assertEqual(result, 0)
            self.assertEqual(actions, ["install app", "copy to", "process launch", "copy from"])
            validate_report_file(root / REPORT_FILE_NAME, expected_run_id=config["runId"])


class RunnerDiagnosticsTests(unittest.TestCase):
    def test_android_install_failure_collects_logcat(self):
        install_error = subprocess.CalledProcessError(1, ["adb", "install"])

        def adb(*args, check=True):
            if args[0] == "install":
                raise install_error
            stdout = "Android diagnostic" if args == ("logcat", "-d") else ""
            return subprocess.CompletedProcess(args, 0, stdout, "")

        with tempfile.TemporaryDirectory() as tmp, patch.object(run_android, "adb", adb):
            out_dir = Path(tmp)
            apk = out_dir / "app.apk"
            apk.touch()
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                run_android.main(
                    ["--apk", str(apk), "--model-dir", tmp, "--out-dir", tmp]
                )
            self.assertIs(caught.exception, install_error)
            self.assertEqual((out_dir / "logcat.txt").read_text(), "Android diagnostic")

    def test_ios_launch_failure_retains_original_error(self):
        launch_error = subprocess.CalledProcessError(1, ["simctl", "launch"])
        for log_error in (None, OSError("log collection failed")):
            with self.subTest(log_error=log_error):
                def simctl(*args, check=True):
                    if args[0] == "launch":
                        raise launch_error
                    if args[0] == "spawn" and log_error is not None:
                        raise log_error
                    stdout = "iOS diagnostic" if args[0] == "spawn" else ""
                    return subprocess.CompletedProcess(args, 0, stdout, "")

                with (
                    tempfile.TemporaryDirectory() as tmp,
                    patch.object(run_ios, "simctl", side_effect=simctl) as simctl_mock,
                    patch.object(run_ios, "stage_ios"),
                    patch.object(run_ios, "stage_speech"),
                ):
                    with self.assertRaises(subprocess.CalledProcessError) as caught:
                        run_ios.main(
                            ["--app", tmp, "--udid", "test", "--model-dir", tmp, "--out-dir", tmp]
                        )
                    self.assertIs(caught.exception, launch_error)
                    self.assertIn("spawn", [call.args[0] for call in simctl_mock.call_args_list])
                    if log_error is None:
                        self.assertEqual(
                            (Path(tmp) / "simctl-spawn-log.txt").read_text(), "iOS diagnostic"
                        )


if __name__ == "__main__":
    unittest.main()
