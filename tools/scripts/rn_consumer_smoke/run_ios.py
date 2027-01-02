#!/usr/bin/env python3
"""Run the installed Expo consumer on an iPhone or an Apple Silicon simulator.

Exit 0 on a valid successful report; 124 on timeout; 1 on failure.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from check_speech import kitten_files  # noqa: E402
from rn_consumer_smoke.report import (  # noqa: E402
    IOS_BUNDLE_ID,
    MODEL_DIR_RELATIVE,
    REPORT_FILE_NAME,
    ReportError,
    validate_report_file,
    wait_for_report,
)
from rn_consumer_smoke.stage_model import require_model_dir, stage_ios  # noqa: E402

DEFAULT_TIMEOUT_S = 600


def check_speech(report: dict, *, require_kitten: bool, require_phonon: bool = False) -> None:
    """Do not let a skipped speech test count as a passing install."""
    version = report["versions"]["npmPackage"]
    try:
        major, minor, _ = version.split(".", 2)
        legacy = (int(major), int(minor)) < (0, 24)
    except ValueError as exc:
        raise ReportError("invalid npm package version") from exc
    if legacy and not require_kitten and not require_phonon:
        return
    for name in ("phonon", "kitten") if require_kitten else ("phonon",):
        result = next((r for r in report["results"] if r["id"] == name), None)
        if result is None or result.get("ok") is not True:
            raise ReportError(f"missing or failed speech test: {name}")
        print(f"{name}: {result.get('detail', 'passed')}", flush=True)


def stage_speech(models: Path, kitten: str | None) -> str:
    """Bind the report to this install, even if the app retained old data."""
    run_id = str(uuid.uuid4())
    if kitten:
        source = Path(kitten)
        for name in kitten_files(source):
            dest = models / "kitten-tts-2" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, dest)
    (models / "speech.json").write_text(json.dumps({"runId": run_id, "kitten": bool(kitten)}))
    return run_id


def run_device(args: argparse.Namespace, report: Path, kitten: str | None) -> None:
    """Install a signed device build, stage fixtures and collect a fresh report."""
    def device(*command: str, check: bool = True) -> None:
        subprocess.run(["xcrun", "devicectl", "device", *command], check=check,
                       env={**os.environ, "DEVICECTL_CHILD_XYBRID_CI": "1"})

    target = ["--device", args.device]
    container = [*target, "--domain-type", "appDataContainer", "--domain-identifier", args.bundle_id]
    device("install", "app", *target, str(args.app))
    with tempfile.TemporaryDirectory() as tmp:
        fixtures = Path(tmp) / "models"
        shutil.copytree(require_model_dir(args.model_dir), Path(tmp) / MODEL_DIR_RELATIVE)
        run_id = stage_speech(fixtures, kitten)
        device("copy", "to", *container, "--source", str(fixtures), "--destination", "Documents/models")

    def pull() -> None:
        device("copy", "from", *container, "--source", f"Documents/{REPORT_FILE_NAME}",
               "--destination", str(report), check=False)

    device("process", "launch", *target, "--terminate-existing", args.bundle_id)
    wait_for_report(pull, report, timeout_s=args.timeout, expected_run_id=run_id)
    check_speech(validate_report_file(report, expected_run_id=run_id),
                 require_kitten=bool(kitten), require_phonon=True)


def simctl(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    command = ["xcrun", "simctl", *args]
    print("+", " ".join(command), flush=True)
    return subprocess.run(command, check=check, text=True, capture_output=True,
                          env={**os.environ, "SIMCTL_CHILD_XYBRID_CI": "1"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True, help="Path to the .app bundle")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--udid", help="Simulator UDID")
    target.add_argument("--device", help="Connected iPhone identifier (requires a signed .app)")
    parser.add_argument("--model-dir", type=Path, required=True, help="FunctionGemma fixture dir")
    parser.add_argument("--out-dir", type=Path, required=True, help="Host directory for report + logs")
    parser.add_argument("--bundle-id", default=IOS_BUNDLE_ID)
    parser.add_argument("--require-speech", action="store_true",
                        help="Reject a simulator build without Phonon, even on older npm versions")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_host = out_dir / REPORT_FILE_NAME

    if not args.app.is_dir():
        print(f"error: .app not found: {args.app}", file=sys.stderr)
        return 1

    def pull() -> None:
        container = simctl("get_app_container", args.udid, args.bundle_id, "data", check=False)
        if container.returncode != 0:
            return
        data_root = Path(container.stdout.strip())
        remote = data_root / "Documents" / REPORT_FILE_NAME
        if remote.is_file():
            report_host.write_bytes(remote.read_bytes())

    kitten = os.environ.get("XYBRID_KITTEN_DIR")
    launched_at = None
    try:
        if args.device:
            run_device(args, report_host, kitten)
            print(f"ok: {report_host}", flush=True)
            return 0
        simctl("uninstall", args.udid, args.bundle_id, check=False)
        simctl("install", args.udid, str(args.app))
        model = stage_ios(args.model_dir, udid=args.udid, bundle_id=args.bundle_id)
        run_id = stage_speech(model.parent, kitten)

        launched_at = time.time()
        simctl("launch", args.udid, args.bundle_id)

        wait_for_report(pull, report_host, timeout_s=args.timeout, started_after=launched_at,
                        expected_run_id=run_id)
        check_speech(validate_report_file(report_host, expected_run_id=run_id),
                     require_kitten=bool(kitten), require_phonon=args.require_speech)
        print(f"ok: {report_host}", flush=True)
        return 0
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 124 if "timed out" in str(exc) else 1
    finally:
        if args.udid:
            try:
                spawned = simctl(
                    "spawn", args.udid, "log", "show", "--last", "5m", "--predicate",
                    'subsystem CONTAINS "react" OR eventMessage CONTAINS "xybrid"',
                    check=False,
                )
                (out_dir / "simctl-spawn-log.txt").write_text(
                    spawned.stdout or spawned.stderr or "", encoding="utf-8"
                )
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"warning: could not collect iOS logs: {exc}", file=sys.stderr)
        if args.udid and launched_at is not None:
            try:
                if not report_host.exists():
                    pull()
                if report_host.exists():
                    print(f"report at {report_host}", flush=True)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"warning: could not collect iOS report: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
