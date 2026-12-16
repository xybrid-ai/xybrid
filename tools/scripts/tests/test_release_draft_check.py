"""release_draft_check.py: a release PR is queued only on a draft built from its branch head."""

import datetime
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from release_draft_check import CHECKSUM_AUTHOR, CHECKSUM_SUBJECT, DRAFT_JOB, built_heads, draft_problems, read_drift

ROOT = Path(__file__).resolve().parents[3]
PUSH, CHECKSUM, OLD = "a" * 40, "c" * 40, "0" * 40
VERSION = "0.24.0"
BRANCH = f"release/v{VERSION}"


def commit(sha, subject="bump: 0.24.0", author="theGlenn", committer=None, parent=OLD):
    return {
        "sha": sha,
        "commit": {"message": f"{subject}\n\nbody"},
        "author": {"login": author},
        "committer": {"login": committer or author},
        "parents": [{"sha": parent}],
    }


def checksum_head(committer=CHECKSUM_AUTHOR):
    return commit(CHECKSUM, f"{CHECKSUM_SUBJECT} for v{VERSION}", CHECKSUM_AUTHOR, committer, parent=PUSH)


def run(run_id, sha=PUSH, event="push", status="completed", conclusion="success", started="2026-12-14T16:00:00Z"):
    return {"id": run_id, "event": event, "status": status, "conclusion": conclusion, "head_sha": sha, "run_started_at": started}


def job(started, conclusion="success", steps=8, attempt=1, runner=None):
    # As the API reports them: a job that ran had a runner and completed about
    # 30 s after it started; one skipped or cancelled before it started had no
    # runner and "completed" a second before it "started".
    if runner is None and steps:
        runner = "GitHub Actions 1000093442"
    start = datetime.datetime.fromisoformat(started.replace("Z", "+00:00"))
    completed = start + datetime.timedelta(seconds=30 if runner else -1)
    return {
        "name": DRAFT_JOB, "conclusion": conclusion, "started_at": started, "steps": [{}] * steps,
        "completed_at": completed.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_attempt": attempt, "runner_name": runner, "runner_id": 1000093442 if runner else None,
    }


def draft(*uploaded, tag=f"v{VERSION}", is_draft=True, target=BRANCH):
    assets = [{"name": f"asset-{index}.zip", "created_at": time} for index, time in enumerate(uploaded)]
    return {"tag_name": tag, "draft": is_draft, "target_commitish": target, "assets": assets}


GOOD_JOB = job("2026-12-14T17:04:21Z")
GOOD_DRAFT = draft("2026-12-14T17:04:40Z", "2026-12-14T17:06:25Z")  # the job's assets, then Attach SBOM's


class DraftCheckTests(unittest.TestCase):
    def check(self, head, runs, jobs, releases=(GOOD_DRAFT,)):
        return draft_problems(VERSION, head, runs, jobs, list(releases))

    def assertOneProblem(self, problems, *parts):
        self.assertEqual(len(problems), 1, problems)
        for part in parts:
            self.assertIn(part, problems[0])

    # Passing states

    def test_a_draft_from_the_head_passes(self):
        self.assertEqual(self.check(commit(PUSH), [run(1)], {1: [GOOD_JOB]}), [])

    def test_the_checksum_commit_counts_as_the_head_it_pins(self):
        # release-prep pushes it with GITHUB_TOKEN, so no run ever builds it.
        self.assertEqual(built_heads(checksum_head(), [run(1)]), [CHECKSUM, PUSH])
        self.assertEqual(self.check(checksum_head(), [run(1)], {1: [GOOD_JOB]}), [])

    def test_runs_whose_draft_job_never_ran_leave_the_draft_alone(self):
        # A later dry run (skipped job), and a later run on the head that
        # failed before its draft job, did not touch the draft run 1 built.
        runs = [run(1), run(2, event="workflow_dispatch"), run(3, conclusion="failure")]
        jobs = {1: [GOOD_JOB], 2: [job("2026-12-14T18:00:00Z", "skipped", 0)], 3: [job("2026-12-14T18:30:00Z", "cancelled", 0)]}
        self.assertEqual(self.check(commit(PUSH), runs, jobs), [])

    def test_a_failed_attempt_rerun_with_failed_passes(self):
        # Real v0.23.0: attempt 1 skipped the draft job, attempt 2 built it.
        jobs = {1: [job("2026-12-14T17:00:59Z", "skipped", 0, 1), job("2026-12-14T17:04:21Z", attempt=2)]}
        self.assertEqual(self.check(checksum_head(), [run(1)], jobs), [])

    def test_a_job_the_api_lists_without_steps_still_ran(self):
        # Real runs 27092886188 and 31024316495: a successful draft job with
        # a runner but no steps in the API.
        stepless = job("2026-12-14T17:04:21Z", steps=0, runner="GitHub Actions 1000015566")
        self.assertEqual(self.check(commit(PUSH), [run(1)], {1: [stepless]}), [])

    # Which commit the draft must come from

    def test_a_stepless_job_that_rebuilt_the_draft_from_another_commit_fails(self):
        # Ignoring it would leave the head's older job as the last one, and the
        # newer draft's assets would all postdate it.
        runs = [run(2), run(1, sha=OLD)]
        rebuilt = job("2026-12-14T19:00:00Z", steps=0, attempt=2, runner="GitHub Actions 1000035530")
        problems = self.check(commit(PUSH), runs, {2: [GOOD_JOB], 1: [rebuilt]}, [draft("2026-12-14T19:00:30Z")])
        self.assertOneProblem(problems, f"built from {OLD[:12]}", "Run 1, on another commit, recreated the draft")

    def test_only_release_preps_own_checksum_commit_points_at_its_parent(self):
        subject = f"{CHECKSUM_SUBJECT} for v{VERSION}"
        cases = {
            "someone else authored it": commit(CHECKSUM, subject, "someone", parent=PUSH),
            "an amend or rebase kept the bot as author": checksum_head(committer="theGlenn"),
            "another subject": commit(CHECKSUM, "fix: changelog", CHECKSUM_AUTHOR, parent=PUSH),
        }
        for case, head in cases.items():
            with self.subTest(case=case):
                self.assertEqual(built_heads(head, [run(1)]), [CHECKSUM])

    def test_a_push_run_on_the_head_proves_a_person_pushed_it(self):
        self.assertEqual(built_heads(checksum_head(), [run(1), run(2, sha=CHECKSUM)]), [CHECKSUM])

    def test_a_dry_run_on_the_checksum_head_changes_nothing(self):
        # Anyone may dispatch on any commit; the dry run never touched the draft.
        runs = [run(1), run(2, sha=CHECKSUM, event="workflow_dispatch", started="2026-12-14T18:00:00Z")]
        jobs = {1: [GOOD_JOB], 2: [job("2026-12-14T18:10:00Z", "skipped", 0)]}
        self.assertEqual(built_heads(checksum_head(), runs), [CHECKSUM, PUSH])
        self.assertEqual(self.check(checksum_head(), runs, jobs), [])

    def test_a_dry_run_on_the_checksum_head_that_cancelled_the_push_run_names_the_push_run(self):
        # The push run pushed the checksum commit, then a dry run dispatched on
        # it cancelled the push run while Flutter still built.
        runs = [
            run(1, sha=OLD),
            run(2, conclusion="cancelled", started="2026-12-14T10:30:00Z"),
            run(3, sha=CHECKSUM, event="workflow_dispatch", started="2026-12-14T10:50:00Z"),
        ]
        jobs = {1: [GOOD_JOB], 2: [job("2026-12-14T10:55:00Z", "cancelled", 0)], 3: [job("2026-12-14T11:00:00Z", "skipped", 0)]}
        self.assertOneProblem(self.check(checksum_head(), runs, jobs), "Run 2 on the head ended 'cancelled'", "gh run rerun 2 --failed")

    def test_a_cancelled_dry_run_is_never_offered_for_a_re_run(self):
        runs = [
            run(1, sha=OLD),
            run(2, conclusion="cancelled", started="2026-12-14T17:00:00Z"),
            run(3, event="workflow_dispatch", conclusion="cancelled", started="2026-12-14T17:30:00Z"),
        ]
        jobs = {1: [GOOD_JOB], 2: [job("2026-12-14T17:20:00Z", "cancelled", 0)], 3: [job("2026-12-14T17:40:00Z", "cancelled", 0)]}
        problems = self.check(commit(PUSH), runs, jobs)
        self.assertOneProblem(problems, "Run 2 on the head ended 'cancelled'", "gh run rerun 2 --failed")
        self.assertNotIn("gh run rerun 3", problems[0])

    def test_a_draft_from_an_older_commit_fails(self):
        problems = self.check(commit(PUSH), [run(1, sha=OLD)], {1: [GOOD_JOB]})
        self.assertOneProblem(problems, f"built from {OLD[:12]}, but {BRANCH} is at {PUSH[:12]}", "No release-prep run has started")

    def test_an_older_attempt_that_rebuilt_the_draft_still_counts(self):
        # Run 1 (OLD) re-ran with --failed and recreated the draft after run 2
        # (the head) built it; a later full re-run of run 1 skipped its draft
        # job. Every attempt counts, so run 1's second attempt owns the draft.
        runs = [run(2), run(1, sha=OLD)]
        jobs = {2: [GOOD_JOB], 1: [job("2026-12-14T10:00:00Z", "failure", 8, 1), job("2026-12-14T19:00:00Z", attempt=2), job("2026-12-14T20:00:00Z", "skipped", 0, 3)]}
        problems = self.check(commit(PUSH), runs, jobs, [draft("2026-12-14T19:00:30Z")])
        self.assertOneProblem(problems, f"built from {OLD[:12]}", "Run 1, on another commit, recreated the draft after the head's run")

    # Naming the run to recover

    def test_a_head_run_cancelled_during_its_builds_is_named(self):
        # A dry run cancelled the push run long before its draft job started.
        runs = [run(1, sha=OLD), run(2, conclusion="cancelled", started="2026-12-14T17:00:00Z"), run(3, event="workflow_dispatch", started="2026-12-14T17:30:00Z")]
        jobs = {1: [GOOD_JOB], 2: [job("2026-12-14T17:20:00Z", "cancelled", 0)], 3: [job("2026-12-14T17:40:00Z", "skipped", 0)]}
        problems = self.check(commit(PUSH), runs, jobs)
        self.assertOneProblem(problems, "Run 2 on the head ended 'cancelled'", "gh run rerun 2 --failed")

    def test_a_head_run_that_failed_after_its_draft_job_is_not_offered_for_a_re_run(self):
        # Its Open release PR job failed (a re-cut with no checksum commit),
        # then a re-run on an older commit replaced the draft. --failed would
        # repeat only Open release PR, never the draft job.
        runs = [run(2, conclusion="failure"), run(1, sha=OLD)]
        jobs = {2: [GOOD_JOB], 1: [job("2026-12-14T19:00:00Z", attempt=2)]}
        problems = self.check(commit(PUSH), runs, jobs, [draft("2026-12-14T19:00:30Z")])
        self.assertOneProblem(problems, "Run 1, on another commit, recreated the draft", "push a new commit")
        self.assertNotIn("gh run rerun 2", problems[0])

    def test_a_head_push_run_with_no_draft_job_is_not_called_a_dispatch(self):
        problems = self.check(commit(PUSH), [run(1, sha=OLD), run(2)], {1: [GOOD_JOB], 2: []})
        self.assertOneProblem(problems, "Push run 2 on the head shows no 'Create draft release' job that ran")
        self.assertNotIn("Only dispatches", problems[0])

    def test_a_head_run_whose_builds_failed_is_named(self):
        problems = self.check(checksum_head(), [run(1, conclusion="failure")], {1: [job("2026-12-14T17:00:59Z", "skipped", 0)]}, [])
        self.assertIn("built by no run", problems[0])
        self.assertIn("Run 1 on the head ended 'failure'", problems[0])

    def test_a_failed_draft_job_on_the_head_is_named(self):
        problems = self.check(commit(PUSH), [run(1, conclusion="failure")], {1: [job("2026-12-14T17:04:21Z", "failure")]})
        self.assertOneProblem(problems, "run 1, attempt 1) ended 'failure'", "missing or partial", "gh run rerun 1 --failed")

    def test_a_superseded_run_is_never_offered_for_a_re_run(self):
        runs = [run(1, sha=OLD, conclusion="failure"), run(2)]
        jobs = {1: [job("2026-12-14T19:00:00Z", "failure")], 2: [GOOD_JOB]}
        problems = self.check(commit(PUSH), runs, jobs)
        self.assertNotIn("gh run rerun 1", " ".join(problems))
        self.assertIn(f"built from {OLD[:12]}", problems[0])

    def test_only_dry_runs_on_the_head(self):
        runs = [run(1, sha=OLD), run(2, event="workflow_dispatch")]
        jobs = {1: [GOOD_JOB], 2: [job("2026-12-14T18:00:00Z", "skipped", 0)]}
        self.assertOneProblem(self.check(commit(PUSH), runs, jobs), "Only dispatches have run on the head, and none rebuilt the draft")

    def test_a_run_still_going_must_finish_first(self):
        problems = self.check(commit(PUSH), [run(1), run(2, status="in_progress")], {1: [GOOD_JOB]})
        self.assertOneProblem(problems, "run 2 (push) is in_progress")

    # The draft itself

    def test_the_draft_must_exist_once_and_be_release_preps(self):
        jobs = {1: [GOOD_JOB]}
        cases = {
            "No draft v0.24.0": [draft("2026-12-14T17:04:40Z", tag="v0.23.0")],
            "already published": [draft("2026-12-14T17:04:40Z", is_draft=False)],
            "2 drafts carry v0.24.0": [GOOD_DRAFT, GOOD_DRAFT],
            "targets 'release/v0.24.0-rehearsal'": [draft("2026-12-14T17:04:40Z", target="release/v0.24.0-rehearsal")],
            "has no assets": [draft()],
            "uploaded before the last 'Create draft release' job started": [draft("2026-12-14T17:04:40Z", "2026-12-14T09:00:00Z")],
        }
        for expected, releases in cases.items():
            with self.subTest(expected=expected):
                self.assertOneProblem(self.check(commit(PUSH), [run(1)], jobs, releases), expected)

    def test_a_draft_recreated_after_the_last_job_the_check_saw_fails(self):
        # A run the check did not see deleted the draft and created a new
        # one: every asset is newer than the job, none from while it ran.
        problems = self.check(commit(PUSH), [run(1)], {1: [GOOD_JOB]}, [draft("2026-12-14T19:00:00Z", "2026-12-14T19:02:00Z")])
        self.assertOneProblem(problems, "None of the v0.24.0 draft's assets was uploaded by the time", "a run this check did not see")

    # Reading twice

    def test_unchanged_reads_pass(self):
        state = {"head": commit(PUSH), "runs": [run(1)]}
        self.assertEqual(read_drift(state, {"head": commit(PUSH), "runs": [run(1)]}), [])

    def test_a_run_that_changed_between_reads_fails(self):
        before = {"head": commit(PUSH), "runs": [dict(run(1), run_attempt=1), run(2, sha=OLD, conclusion="failure")]}
        cases = {
            "a re-run": [dict(run(1), run_attempt=1), dict(run(2, sha=OLD, status="in_progress", conclusion=None), run_attempt=2)],
            "a new run": [dict(run(1), run_attempt=1), run(2, sha=OLD, conclusion="failure"), run(3, status="queued", conclusion=None)],
        }
        for case, runs in cases.items():
            with self.subTest(case=case):
                problems = read_drift(before, {"head": commit(PUSH), "runs": runs})
                self.assertOneProblem(problems, "release-prep runs changed while the check read them")

    def test_a_branch_that_moved_between_reads_fails(self):
        problems = read_drift({"head": commit(PUSH), "runs": [run(1)]}, {"head": checksum_head(), "runs": [run(1)]})
        self.assertOneProblem(problems, f"moved from {PUSH[:12]} to {CHECKSUM[:12]}")

    # The script follows release-prep and the docs follow the script

    def test_release_prep_matches_what_the_script_assumes(self):
        workflow = (ROOT / ".github/workflows/release-prep.yml").read_text(encoding="utf-8")
        self.assertEqual(re.search(r"\n  create-draft-release:\n    name: (.*)\n", workflow)[1], DRAFT_JOB)
        self.assertEqual(re.search(r"\n  patch-spm-checksum:\n    name: (.*)\n", workflow)[1], "Patch SPM checksum")
        self.assertIn(f'git commit -m "{CHECKSUM_SUBJECT} for ${{TAG}}"', workflow)
        self.assertIn("token: ${{ secrets.GITHUB_TOKEN }}", workflow[workflow.index("  patch-spm-checksum:"):])
        self.assertIn('gh release delete "$TAG" --yes', workflow)
        self.assertIn('--target "$BRANCH"', workflow)
        self.assertNotIn("Re-run all jobs of this workflow", workflow, "a full re-run fails once the checksum commit landed")

    def test_the_release_docs_send_the_coordinator_here(self):
        for doc in (
            "AGENTS.md", ".github/workflows/README.md", ".github/workflows/release-publish.yml",
            "tools/scripts/ci_gate.py", "tools/scripts/flutter_native_inputs.py",
        ):
            with self.subTest(doc=doc):
                self.assertIn("release_draft_check.py", (ROOT / doc).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
