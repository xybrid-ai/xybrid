"""Tests for tools/scripts/bazel-remote-fallback.sh.

The XCFramework builds share action results through BuildBuddy's cache, but
every action runs on the Mac, so BuildBuddy failing must not fail the build.
These drive the script against a stub Bazel (its `$BAZEL` hook) that records
each invocation and exits with a scripted status, and check that the lanes
using the cache-only config build through it.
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


class BazelRemoteFallbackTests(unittest.TestCase):
    def run_script(self, statuses, remote=REMOTE, args=("build", *TARGET)):
        """Run the script with a stub Bazel exiting with `statuses`, one per call.

        Returns the result and each call's argv, so an argument that loses
        its boundary (REMOTE glued to the command, say) fails the comparison.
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
                exit "$status"
                """))
            stub.chmod(0o755)
            env = {**os.environ, "BAZEL": str(stub), "REMOTE": remote}
            result = subprocess.run([str(SCRIPT), *args], env=env, capture_output=True, text=True)
            lines = (tmp / "calls").read_text().splitlines() if (tmp / "calls").exists() else []
            calls = [line.split("\x1f")[:-1] for line in lines]
        return result, calls

    def test_without_remote_the_command_runs_once_locally(self):
        for status in (0, 1, 34):
            with self.subTest(status=status):
                result, calls = self.run_script([status], remote="")
                self.assertEqual(result.returncode, status)
                self.assertEqual(calls, [LOCAL_BUILD])

    def test_the_remote_config_follows_the_command(self):
        result, calls = self.run_script([0])
        self.assertEqual(result.returncode, 0)
        self.assertEqual(calls, [REMOTE_BUILD])
        self.assertNotIn("::warning::", result.stdout)

    def test_a_remote_failure_builds_again_without_the_cache(self):
        for remote_failure in (34, 38, 39, 45):
            for retry in (0, 1):
                with self.subTest(remote_failure=remote_failure, retry=retry):
                    result, calls = self.run_script([remote_failure, retry])
                    self.assertEqual(result.returncode, retry)
                    self.assertEqual(calls, [REMOTE_BUILD, LOCAL_BUILD])
                    self.assertIn(f"::warning::BuildBuddy failed (Bazel exit {remote_failure})", result.stdout)

    def test_any_other_failure_is_the_builds_own(self):
        # 1 build failure, 2 command line, 8 interrupted, 32 a fetch outside
        # this machine, 36 local environment, 37 Bazel crash.
        for status in (1, 2, 8, 32, 36, 37):
            with self.subTest(status=status):
                result, calls = self.run_script([status, 0])
                self.assertEqual(result.returncode, status)
                self.assertEqual(calls, [REMOTE_BUILD])

    def test_a_remote_failure_is_retried_once(self):
        result, calls = self.run_script([34, 34])
        self.assertEqual(result.returncode, 34)
        self.assertEqual(calls, [REMOTE_BUILD, LOCAL_BUILD])

    def test_no_command_is_a_usage_error(self):
        result, calls = self.run_script([0], args=())
        self.assertEqual(result.returncode, 2)
        self.assertEqual(calls, [])
        self.assertIn("usage:", result.stderr)

    def test_every_cache_only_build_runs_through_the_fallback(self):
        # The XCFramework builds read BuildBuddy through --config=remote-cache;
        # release-prep.yml builds the shipped one without BuildBuddy. Linux
        # lanes' --config=remote executes remotely, so it is not covered here.
        lanes = [path for path in sorted(WORKFLOWS.glob("*.yml")) if "remote-cache" in path.read_text()]
        self.assertEqual([path.name for path in lanes], ["build-apple.yml", "build-react-native.yml"])
        fallback = re.compile(r"tools/scripts/bazel-remote-fallback\.sh build\b")
        passed_on = re.compile(r"""\bREMOTE=("\$\{?REMOTE\}?"|\$\{?REMOTE\}?) \S*tools/scripts/bazel-remote-fallback\.sh\b""")
        for path in lanes:
            with self.subTest(workflow=path.name):
                # One shell command per line: join backslash continuations,
                # collapse runs of blanks, drop comments.
                text = re.sub(r"\\\n\s*", " ", path.read_text())
                lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
                lines = [line for line in lines if not line.startswith("#")]
                builds = [line for line in lines
                          if re.search(r"\bbuild\b", line) and "//bindings/apple:XybridFFI" in line]
                self.assertTrue(builds, f"{path.name} no longer builds the XCFramework")
                # $REMOTE reaches the script from GITHUB_ENV, which
                # `write-buildbuddy-rc.sh remote-cache` writes, or from the
                # step's own variable, which must be passed on.
                exported = any(re.search(r"write-buildbuddy-rc\.sh remote-cache\b", line) for line in lines)
                for line in builds:
                    self.assertRegex(line, fallback, f"{path.name} builds the XCFramework without the fallback")
                    self.assertTrue(exported or passed_on.search(line),
                                    f"{path.name} runs the fallback without passing it $REMOTE")


if __name__ == "__main__":
    unittest.main()
