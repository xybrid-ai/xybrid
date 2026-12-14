"""Tests for tools/scripts/bazel-remote-fallback.sh.

The XCFramework builds share action results through BuildBuddy's cache, but
every action runs on the Mac, so BuildBuddy failing must not fail the build.
The script retries Bazel's BuildBuddy exits (34, 39) in place, then builds
once more without the cache; every other exit is the build's own. These
drive it against a stub Bazel (its `$BAZEL` hook) that records each
invocation and exits with a scripted status, and a stub `sleep` that records
the delay instead of waiting. They also check that the lanes using the
cache-only config build through it.
"""

import os
import re
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools/scripts/bazel-remote-fallback.sh"
WORKFLOWS = ROOT / ".github/workflows"
REMOTE = "--config=remote-cache"
TARGET = ["--config=ios", "//bindings/apple:XybridFFI"]
LOCAL_BUILD = ["build", *TARGET]
REMOTE_BUILD = ["build", REMOTE, *TARGET]
# The exits the script retries with $REMOTE before it builds without it.
BUILDBUDDY_EXITS = (34, 39)


class BazelRemoteFallbackTests(unittest.TestCase):
    def run_script(self, statuses, remote=REMOTE, args=("build", *TARGET)):
        """Run the script with a stub Bazel exiting with `statuses`, one per call.

        Returns the result, each call's argv (so an argument that loses its
        boundary, REMOTE glued to the command say, fails the comparison) and
        the delay of each `sleep`. A call past the scripted statuses exits 99.
        """
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "statuses").write_text("".join(f"{status}\n" for status in statuses))
            stub = tmp / "bazel"
            stub.write_text(textwrap.dedent(f"""\
                #!/usr/bin/env bash
                {{ printf '%s\\037' "$@"; printf '\\n'; }} >> "{tmp}/calls"
                status=$(head -n1 "{tmp}/statuses")
                sed -i.bak 1d "{tmp}/statuses"
                exit "${{status:-99}}"
                """))
            stub.chmod(0o755)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            (bin_dir / "sleep").write_text(f'#!/usr/bin/env bash\necho "$*" >> "{tmp}/sleeps"\n')
            (bin_dir / "sleep").chmod(0o755)
            env = {**os.environ, "BAZEL": str(stub), "REMOTE": remote,
                   "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
            result = subprocess.run([str(SCRIPT), *args], env=env, capture_output=True, text=True,
                                    timeout=30)
            lines = (tmp / "calls").read_text().splitlines() if (tmp / "calls").exists() else []
            calls = [line.split("\x1f")[:-1] for line in lines]
            sleeps = (tmp / "sleeps").read_text().split() if (tmp / "sleeps").exists() else []
        return result, calls, sleeps

    def test_without_remote_the_command_runs_once_locally(self):
        for status in (0, 1, 34, 39):
            with self.subTest(status=status):
                result, calls, sleeps = self.run_script([status], remote="")
                self.assertEqual(result.returncode, status)
                self.assertEqual(calls, [LOCAL_BUILD])
                self.assertEqual(sleeps, [])

    def test_the_remote_config_follows_the_command(self):
        result, calls, sleeps = self.run_script([0])
        self.assertEqual(result.returncode, 0)
        self.assertEqual(calls, [REMOTE_BUILD])
        self.assertEqual(sleeps, [])
        self.assertNotIn("::warning::", result.stdout)

    def test_a_buildbuddy_failure_is_retried_with_the_cache(self):
        for failure in BUILDBUDDY_EXITS:
            with self.subTest(failure=failure, passes_on=2):
                result, calls, sleeps = self.run_script([failure, 0])
                self.assertEqual(result.returncode, 0)
                self.assertEqual(calls, [REMOTE_BUILD, REMOTE_BUILD])
                self.assertEqual(sleeps, ["30"])
                self.assertIn(f"::warning::Bazel exited {failure}, a BuildBuddy cache error; "
                              "retrying in 30 s, attempt 2 of 3", result.stdout)
            with self.subTest(failure=failure, passes_on=3):
                result, calls, sleeps = self.run_script([failure, failure, 0])
                self.assertEqual(result.returncode, 0)
                self.assertEqual(calls, [REMOTE_BUILD] * 3)
                self.assertEqual(sleeps, ["30", "30"])
                self.assertIn("attempt 3 of 3", result.stdout)

    def test_three_buildbuddy_failures_build_once_more_without_the_cache(self):
        for failure in BUILDBUDDY_EXITS:
            for local in (0, 1, 34):
                with self.subTest(failure=failure, local=local):
                    result, calls, sleeps = self.run_script([failure] * 3 + [local])
                    self.assertEqual(result.returncode, local)
                    self.assertEqual(calls, [REMOTE_BUILD] * 3 + [LOCAL_BUILD])
                    self.assertEqual(sleeps, ["30", "30"])
                    self.assertIn(f"::warning::Bazel exited {failure}, a BuildBuddy cache error, "
                                  "on all 3 attempts", result.stdout)
        # The two exits count toward the same three attempts.
        result, calls, _ = self.run_script([34, 39, 34, 0])
        self.assertEqual(result.returncode, 0)
        self.assertEqual(calls, [REMOTE_BUILD] * 3 + [LOCAL_BUILD])

    def test_any_other_failure_is_the_builds_own(self):
        # 1 build failure, 2 command line, 8 interrupted, 32 a fetch outside
        # this machine, 36 local environment, 37 Bazel crash, 48 external
        # dependencies. 38 and 45, build-event upload errors, stand in for a
        # build error when the upload fails too, so they are the build's own.
        for status in (1, 2, 8, 32, 36, 37, 38, 45, 48):
            with self.subTest(status=status):
                result, calls, sleeps = self.run_script([status, 0])
                self.assertEqual(result.returncode, status)
                self.assertEqual(calls, [REMOTE_BUILD])
                self.assertEqual(sleeps, [])
                self.assertNotIn("::warning::", result.stdout)

    def test_another_failure_on_a_retry_ends_the_command(self):
        for status in (1, 38):
            with self.subTest(status=status):
                result, calls, sleeps = self.run_script([34, status, 0])
                self.assertEqual(result.returncode, status)
                self.assertEqual(calls, [REMOTE_BUILD, REMOTE_BUILD])
                self.assertEqual(sleeps, ["30"])

    def test_no_command_is_a_usage_error(self):
        result, calls, _ = self.run_script([0], args=())
        self.assertEqual(result.returncode, 2)
        self.assertEqual(calls, [])
        self.assertIn("usage:", result.stderr)

    def test_every_cache_only_build_runs_through_the_fallback(self):
        # The XCFramework builds and the Apple lane's other Bazel builds read
        # BuildBuddy through --config=remote-cache; release-prep.yml builds
        # the shipped XCFramework without BuildBuddy. A step that sets $REMOTE
        # to --config=remote executes remotely, on Linux workers, so a local
        # rerun is no fallback for it: those are listed below.
        lanes = [path for path in sorted(WORKFLOWS.glob("*.yml")) if "remote-cache" in path.read_text()]
        self.assertEqual([path.name for path in lanes], ["build-apple.yml", "build-react-native.yml"])
        bazel_build = re.compile(r"\bbazel(isk)?\s+build\b")
        passes_remote = re.compile(r"\$\{?REMOTE\b")
        remote_execution = re.compile(r"""\bREMOTE=["']?--config=remote["'\s;]""")
        fallback = re.compile(r"tools/scripts/bazel-remote-fallback\.sh build\b")
        passed_on = re.compile(r"""\bREMOTE=("\$\{?REMOTE\}?"|\$\{?REMOTE\}?) \S*tools/scripts/bazel-remote-fallback\.sh\b""")
        remote_executed = []
        for path in lanes:
            with self.subTest(workflow=path.name):
                # One shell command per line: join backslash continuations,
                # collapse runs of blanks, drop comments.
                text = re.sub(r"\\\n\s*", " ", path.read_text())
                lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
                lines = [line for line in lines if not line.startswith("#")]
                xcframework = [line for line in lines
                               if re.search(r"\bbuild\b", line) and "//bindings/apple:XybridFFI" in line]
                self.assertTrue(xcframework, f"{path.name} no longer builds the XCFramework")
                for line in xcframework:
                    self.assertRegex(line, fallback, f"{path.name} builds the XCFramework without the fallback")
                # $REMOTE reaches the script from GITHUB_ENV, which
                # `write-buildbuddy-rc.sh remote-cache` writes, or from the
                # step's own variable, which must be passed on.
                exported = any(re.search(r"write-buildbuddy-rc\.sh remote-cache\b", line) for line in lines)
                steps, step = [], []
                for line in lines:
                    if line.startswith("- name:") and step:
                        steps.append(step)
                        step = []
                    step.append(line)
                steps.append(step)
                for step in steps:
                    execution = any(remote_execution.search(line) for line in step)
                    for line in step:
                        if bazel_build.search(line) and passes_remote.search(line):
                            if execution:
                                remote_executed.append(f"{path.name}: {line}")
                            else:
                                self.fail(f"{path.name} builds with BuildBuddy's cache without the "
                                          f"fallback: {line}")
                        if fallback.search(line):
                            self.assertTrue(exported or passed_on.search(line),
                                            f"{path.name} runs the fallback without passing it $REMOTE: {line}")
        self.assertEqual(remote_executed, [
            "build-react-native.yml: bazelisk build $REMOTE -c opt //bindings/kotlin:xybrid_kotlin_aar",
        ])

if __name__ == "__main__":
    unittest.main()
