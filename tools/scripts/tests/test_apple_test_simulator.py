"""build-apple.yml boots the test simulator during the build, then out of its way.

A fresh simulator's first boot migrates data for one to four minutes, so
"Start the test simulator" requests it before the Bazel build. Left booted,
though, the simulator can hold memory the build's fat-LTO link needs, and that
link then swaps. So a detached watcher shuts the simulator down once its first
boot completes, and "Boot the test simulator again" boots it after the build.
A fully cached build can end before that first boot does, so the two race to
create a claim directory: the watcher shuts the simulator down only if it
claims first, and the second step then waits for that shutdown to finish.

These tests run both steps' shell, as the workflow holds it, against stubs of
`xcrun`, `nohup` and the boot script, and pin the step order the timing relies
on.
"""

import json
import os
import re
import subprocess
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUILD_APPLE = ROOT / ".github/workflows/build-apple.yml"
SIM_ID = "11111111-2222-3333-4444-555555555555"
START = "Start the test simulator"
BUILD = "Build XCFramework (Bazel)"
BOOT_AGAIN = "Boot the test simulator again"
TESTS = "Run Swift unit tests (iOS Simulator)"

# Records each call; `simctl bootstatus` waits for $RELEASE (or for the test's
# directory to go, so a failed test leaves no process behind) and exits with
# $BOOTSTATUS_STATUS; `simctl shutdown` waits while $SHUTDOWN_HOLD exists, then
# exits with $SHUTDOWN_STATUS or reports Shutdown as the state, as the real
# command returns once it is done;
# `simctl list devices --json` reports the next state in $STATES (the last one
# sticks).
XCRUN = textwrap.dedent("""\
    #!/usr/bin/env bash
    echo "$*" >> "$CALLS"
    case "$1 $2" in
      "simctl bootstatus")
        while [ ! -e "$RELEASE" ]; do
          [ -d "${RELEASE%/*}" ] || exit 1
          sleep 0.05
        done
        echo "bootstatus returned" >> "$CALLS"
        exit "${BOOTSTATUS_STATUS:-0}" ;;
      "simctl shutdown")
        while [ -e "$SHUTDOWN_HOLD" ]; do
          [ -d "${RELEASE%/*}" ] || exit 1
          sleep 0.05
        done
        [ "${SHUTDOWN_STATUS:-0}" = 0 ] || exit "$SHUTDOWN_STATUS"
        echo Shutdown > "$STATES"
        echo "shutdown returned" >> "$CALLS" ;;
      "simctl list")
        state="$(head -n 1 "$STATES")"
        if [ "$(wc -l < "$STATES")" -gt 1 ]; then sed -i.bak 1d "$STATES"; fi
        printf '{"devices": {"com.apple.CoreSimulator.SimRuntime.iOS-26-5": [
          {"udid": "AAAAAAAA-0000-0000-0000-000000000000", "state": "Booted"},
          {"udid": "%s", "state": "%s"}]}}\\n' "$SIM_ID" "$state" ;;
    esac
    """)
BOOT_SCRIPT = textwrap.dedent(f"""\
    #!/usr/bin/env bash
    [ "$*" = --start-only ] || {{ echo "expected --start-only, got: $*" >&2; exit 1; }}
    echo {SIM_ID}
    """)
# Runs the watcher like nohup, then records its exit status in $WATCHER_DONE:
# the watcher outlives the step that starts it, so nothing else can wait on it.
NOHUP = textwrap.dedent("""\
    #!/usr/bin/env bash
    trap '' HUP
    "$@"
    echo "$?" > "$WATCHER_DONE"
    """)


def steps():
    """(name, body) of each step of build-apple.yml's job, in order."""
    text = BUILD_APPLE.read_text()
    found = re.split(r"^      - name: (.+)$", text, flags=re.M)
    return list(zip(found[1::2], found[2::2]))


def run_block(name):
    """The `run: |` script of step `name`, dedented as Actions hands it to bash."""
    body = dict(steps())[name]
    block = re.search(r"^        run: \|\n((?:(?:          .*)?\n)+)", body, re.M)
    if block is None:
        raise AssertionError(f"step {name!r} has no run block")
    return textwrap.dedent(block.group(1))


class TestSimulatorStepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.tmp)])
        bin_dir = self.tmp / "bin"
        scripts = self.tmp / "work/bindings/apple/scripts"
        bin_dir.mkdir()
        scripts.mkdir(parents=True)
        for name, text in (("xcrun", XCRUN), ("nohup", NOHUP)):
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        (scripts / "boot-ci-simulator.sh").write_text(BOOT_SCRIPT)
        (scripts / "boot-ci-simulator.sh").chmod(0o755)
        self.runner_temp = self.tmp / "runner"
        self.runner_temp.mkdir()
        self.calls = self.tmp / "calls"
        self.calls.touch()
        self.release = self.tmp / "release"
        self.states = self.tmp / "states"
        self.github_env = self.tmp / "github_env"
        self.watcher_done = self.tmp / "watcher-done"
        self.env = {
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "CALLS": str(self.calls),
            "RELEASE": str(self.release),
            "STATES": str(self.states),
            "SIM_ID": SIM_ID,
            "RUNNER_TEMP": str(self.runner_temp),
            "GITHUB_ENV": str(self.github_env),
            "WATCHER_DONE": str(self.watcher_done),
            "SHUTDOWN_HOLD": str(self.tmp / "shutdown-hold"),
        }
        self.claim = self.runner_temp / "test-simulator-claim"
        self.started = []
        self.addCleanup(self.finish_start)

    def run_step(self, name, **env):
        result = subprocess.run(
            ["bash", "-e", "-c", run_block(name)], cwd=self.tmp / "work",
            env={**self.env, **env}, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def start(self, **env):
        """Runs "Start the test simulator" and returns once its watcher waits.

        The step must end while the first boot is still running: a watcher
        left in the foreground, or holding the step's output, would keep it
        open. SIM_ID is unset, as on the runner: the step defines it.
        """
        env = {key: value for key, value in {**self.env, **env}.items() if key != "SIM_ID"}
        proc = subprocess.Popen(
            ["bash", "-e", "-c", run_block(START)], cwd=self.tmp / "work",
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            _, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            # A watcher holding the step's output keeps its pipes open: end
            # the first boot so it exits, rather than wait on them.
            proc.kill()
            proc.wait()
            self.release.touch()
            proc.stdout.close()
            proc.stderr.close()
            raise AssertionError("the step waited for the first boot: its watcher is not detached")
        self.assertEqual(proc.returncode, 0, stderr)
        self.started.append(proc)
        self.wait_for(lambda: f"simctl bootstatus {SIM_ID}" in self.call_log(),
                      "the watcher never waited on the boot")
        return proc

    def finish_start(self):
        """Lets the first boot complete and returns the watcher's exit status."""
        self.release.touch()
        started, self.started = self.started, []
        if not started:
            return None
        self.wait_for(lambda: self.watcher_done.exists() and self.watcher_done.read_text().strip(),
                      "the watcher never finished")
        return int(self.watcher_done.read_text())

    def wait_for(self, condition, message, timeout=15):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise AssertionError(message)
            time.sleep(0.02)

    def call_log(self):
        return self.calls.read_text().splitlines()

    def test_the_watcher_shuts_the_simulator_down_after_its_first_boot(self):
        self.start()
        self.assertIn(f"SIM_ID={SIM_ID}", self.github_env.read_text())
        self.assertEqual(self.finish_start(), 0)
        self.assertEqual(self.call_log(), [
            f"simctl bootstatus {SIM_ID}", "bootstatus returned",
            f"simctl shutdown {SIM_ID}", "shutdown returned"])
        self.assertTrue((self.claim / "done").exists())

    def test_the_watcher_leaves_a_simulator_whose_boot_failed(self):
        self.start(BOOTSTATUS_STATUS="1")
        self.assertNotEqual(self.finish_start(), 0)
        self.assertNotIn(f"simctl shutdown {SIM_ID}", self.call_log())
        self.assertFalse(self.claim.exists())

    def test_the_simulator_the_watcher_shut_down_is_booted_again(self):
        self.start()
        self.assertEqual(self.finish_start(), 0)
        result = self.run_step(BOOT_AGAIN)
        log = self.call_log()
        self.assertIn(f"simctl boot {SIM_ID}", log)
        self.assertLess(log.index("shutdown returned"), log.index(f"simctl boot {SIM_ID}"))
        self.assertIn("Shutdown", result.stdout)

    def test_a_failed_shutdown_still_releases_the_second_step(self):
        # Otherwise the second step, having lost the claim, would wait out
        # its whole limit for a mark that never comes.
        self.start(SHUTDOWN_STATUS="1")
        self.assertEqual(self.finish_start(), 0)
        self.assertIn(f"simctl shutdown {SIM_ID}", self.call_log())
        self.assertTrue((self.claim / "done").exists())

    def test_a_simulator_left_shut_down_is_booted_again(self):
        # The first boot died and left the simulator shut down, so the
        # watcher never claimed: the second step claims and boots it.
        self.states.write_text("Shutdown\n")
        self.run_step(BOOT_AGAIN)
        self.assertTrue(self.claim.exists())
        self.assertIn(f"simctl boot {SIM_ID}", self.call_log())

    def test_a_build_that_finishes_first_keeps_the_simulator_booted(self):
        # The first boot is still running when the build ends: the second
        # step claims first and leaves the simulator alone, and the watcher
        # must not shut it down once that boot completes.
        self.start()
        self.states.write_text("Booting\n")
        result = self.run_step(BOOT_AGAIN)
        self.assertTrue(self.claim.exists())
        self.assertNotEqual(self.finish_start(), 0)
        self.assertNotIn(f"simctl shutdown {SIM_ID}", self.call_log())
        self.assertNotIn(f"simctl boot {SIM_ID}", self.call_log())
        self.assertIn("Booting", result.stdout)

    def test_a_shutdown_the_watcher_claimed_is_waited_out_then_booted(self):
        # The build ends while the watcher's shutdown runs (15 to 81 s on the
        # runners): the second step must wait for it rather than read the
        # state the shutdown has not changed yet, then boot.
        self.states.write_text("Booted\n")
        hold = Path(self.env["SHUTDOWN_HOLD"])
        hold.touch()
        # Releases a held watcher if an assertion below fails first.
        self.addCleanup(hold.unlink, missing_ok=True)
        self.start()
        self.release.touch()
        self.wait_for(lambda: f"simctl shutdown {SIM_ID}" in self.call_log(),
                      "the watcher never shut the simulator down")
        step = subprocess.Popen(
            ["bash", "-e", "-c", run_block(BOOT_AGAIN)], cwd=self.tmp / "work",
            env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(step.kill)
        time.sleep(1.5)
        self.assertIsNone(step.poll(), "the step did not wait for the watcher's shutdown")
        self.assertFalse(any(line.startswith("simctl list") for line in self.call_log()))
        hold.unlink()
        stdout, stderr = step.communicate(timeout=30)
        self.assertEqual(step.returncode, 0, stderr)
        self.assertEqual(self.finish_start(), 0)
        log = self.call_log()
        self.assertIn(f"simctl boot {SIM_ID}", log)
        self.assertLess(log.index("shutdown returned"), log.index(f"simctl boot {SIM_ID}"))
        self.assertIn("Shutdown", stdout)

    def test_a_booted_simulator_is_left_alone(self):
        self.states.write_text("Booted\n")
        self.run_step(BOOT_AGAIN)
        self.assertTrue(self.claim.exists())
        self.assertNotIn(f"simctl boot {SIM_ID}", self.call_log())

    def test_the_steps_run_in_the_order_the_timing_relies_on(self):
        names = [name for name, _ in steps()]
        order = [names.index(name) for name in (START, BUILD, BOOT_AGAIN, TESTS)]
        self.assertEqual(order, sorted(order), names)
        # Both steps are best effort, and the second one needs a simulator.
        bodies = dict(steps())
        for name in (START, BOOT_AGAIN):
            self.assertRegex(bodies[name], re.compile(r"^        continue-on-error: true$", re.M))
        self.assertRegex(bodies[BOOT_AGAIN], re.compile(r"^        if: env\.SIM_ID != ''$", re.M))
        # The wait for the watcher's shutdown fits in the step's timeout,
        # with time left to read the state and boot.
        timeout = re.search(r"^        timeout-minutes: (\d+)$", bodies[BOOT_AGAIN], re.M)
        wait = re.search(r"for _ in \$\(seq (\d+)\); do\n(.*?)\n *done$",
                         run_block(BOOT_AGAIN), re.M | re.S)
        self.assertIsNotNone(timeout)
        self.assertIsNotNone(wait)
        sleeps = [int(s) for s in re.findall(r"\bsleep (\d+)\b", wait.group(2))]
        self.assertEqual(len(sleeps), 1, wait.group(2))
        self.assertGreaterEqual(int(timeout.group(1)) * 60, int(wait.group(1)) * sleeps[0] + 15)

    def test_the_stub_reports_states_as_simctl_does(self):
        # Guards the stub itself: the JSON shape matches `simctl list
        # devices --json`, which the second step parses.
        self.states.write_text("Shutting Down\n")
        listing = subprocess.run(["xcrun", "simctl", "list", "devices", "--json"],
                                 env=self.env, capture_output=True, text=True, check=True).stdout
        devices = json.loads(listing)["devices"]
        states = {d["udid"]: d["state"] for ds in devices.values() for d in ds}
        self.assertEqual(states[SIM_ID], "Shutting Down")


if __name__ == "__main__":
    unittest.main()
