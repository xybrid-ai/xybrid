#!/usr/bin/env python3
"""Check that a release branch's draft was built from the branch head, before its release PR is queued.

release-prep.yml rebuilds every artifact and recreates the draft release on
each push to `release/v<version>`. release-publish compares only the Flutter
manifest and the XCFramework checksum with the merge commit, so the Android
zip and the web and observability archives ship as the draft holds them. The
release PR must therefore land only once the draft comes from the branch's
current tree. The merge queue's release guard (`ci_gate.py release-guard`)
compares trees only; this script checks the draft side. It passes only when:

- no release-prep run on the branch is still running;
- the last `Create draft release` job that ran on the branch (across every
  run and every attempt, ordered by when the job started) succeeded;
- that job's run built the branch head, or the head's parent when the head is
  release-prep's own checksum commit (authored and committed by
  github-actions[bot] and pushed with GITHUB_TOKEN, so no run builds it);
- exactly one draft carries the tag, it targets the branch, none of its
  assets was uploaded before that job started, and at least one was uploaded
  by the time it completed (a draft recreated later has none from then);
- the runs and the head read the same after the draft is read as before.

The check describes the moment it ran: queue the release PR right after it
passes, and re-run nothing on the branch in between.

A dry run skips `Create draft release` and never touches the draft, but it
shares the branch's concurrency group and can cancel the run that would. When
the check fails because the head's own run failed or was cancelled, the
script names that run and how to recover it. The token must have push access
to the repository: GitHub lists draft releases only to such users.

Usage: release_draft_check.py <version> [--repo owner/name]
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from typing import Any, Dict, List, Optional

WORKFLOW = "release-prep.yml"
DRAFT_JOB = "Create draft release"
CHECKSUM_SUBJECT = "chore(release): pin XybridFFI checksum"
CHECKSUM_AUTHOR = "github-actions[bot]"
RECOVERY = (
    "Re-run its failed jobs with `gh run rerun {run_id} --failed` while its build artifacts last (the "
    "Android zip and the XCFramework expire three days after they were built). If that cannot work (the artifacts expired, or "
    "its `Patch SPM checksum` job failed: a re-run pushes from the run's original commit), push a new "
    "commit to the branch (an empty one is enough) to start a fresh run."
)


def _time(value: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))


def _short(sha: str) -> str:
    return sha[:12]


def _login(user: Optional[Dict[str, Any]]) -> Optional[str]:
    return (user or {}).get("login")


def built_heads(head: Dict[str, Any], runs: List[Dict[str, Any]]) -> List[str]:
    """The commits a run may have built for its draft to match `head` (a GET commits/{ref} response).

    The head's parent counts only for release-prep's own checksum commit. An
    amended or rebased copy keeps the bot as author but not as committer, and
    a push by anyone else starts a push run on the head, which GITHUB_TOKEN's
    never does. A dispatch on the head (a dry run) proves nothing: anyone may
    dispatch on any commit.
    """
    heads = [head["sha"]]
    subject = head.get("commit", {}).get("message", "").split("\n", 1)[0]
    parents = head.get("parents") or []
    if (
        subject.startswith(CHECKSUM_SUBJECT)
        and _login(head.get("author")) == CHECKSUM_AUTHOR
        and _login(head.get("committer")) == CHECKSUM_AUTHOR
        and len(parents) == 1
        and not any(run.get("event") == "push" and run.get("head_sha") == head["sha"] for run in runs)
    ):
        heads.append(parents[0]["sha"])
    return heads


def _ran(job: Dict[str, Any]) -> bool:
    """Whether a `Create draft release` job ran, and so may have touched the draft.

    A skipped job (a dry run, or a run whose builds failed) and a job
    cancelled before it started got no runner and completed no later than it
    started. Steps alone do not tell: the API returns none for some jobs that
    ran and succeeded (release-prep runs from June to August 2026).
    """
    if job.get("conclusion") == "skipped" or not job.get("started_at"):
        return False
    if job.get("steps") or job.get("runner_id") or job.get("runner_name"):
        return True
    completed = job.get("completed_at")
    return bool(completed) and _time(completed) > _time(job["started_at"])


def _built(run: Dict[str, Any], draft_jobs: Dict[int, List[Dict[str, Any]]]) -> bool:
    """Whether one of the run's `Create draft release` jobs ran and succeeded."""
    return any(_ran(job) and job.get("conclusion") == "success" for job in draft_jobs.get(run["id"], []))


def draft_problems(
    version: str,
    head: Dict[str, Any],
    runs: List[Dict[str, Any]],
    draft_jobs: Dict[int, List[Dict[str, Any]]],
    releases: List[Dict[str, Any]],
) -> List[str]:
    """Everything that stops release/v<version>'s draft from counting as built from its head.

    `runs` are the branch's release-prep workflow runs, `draft_jobs` maps each
    run's id to its `Create draft release` jobs from every attempt, and
    `releases` is the repository's release list.
    """
    tag = f"v{version}"
    branch = f"release/{tag}"
    problems = [
        f"release-prep run {run['id']} ({run.get('event')}) is {run.get('status')}: wait for it to finish, then check again."
        for run in runs
        if run.get("status") != "completed"
    ]
    if problems:
        return problems

    heads = built_heads(head, runs)
    reached = [
        (_time(job["started_at"]), run, job)
        for run in runs
        for job in draft_jobs.get(run["id"], [])
        if _ran(job)
    ]
    latest = max(reached, key=lambda entry: entry[0]) if reached else None
    started = latest[0] if latest else None
    if latest and latest[1].get("head_sha") in heads:
        _, run, job = latest
        if job.get("conclusion") != "success":
            problems.append(
                f"The last {DRAFT_JOB!r} job (run {run['id']}, attempt {job.get('run_attempt', '?')}) ended "
                f"{job.get('conclusion')!r}, so the draft may be missing or partial. "
                + RECOVERY.format(run_id=run["id"])
            )
    else:
        source = f"was built from {_short(latest[1].get('head_sha') or '?')}" if latest else "was built by no run"
        message = f"The {tag} draft {source}, but {branch} is at {_short(head['sha'])}."
        head_runs = sorted(
            (run for run in runs if run.get("head_sha") in heads),
            key=lambda run: run.get("run_started_at") or run.get("created_at") or "",
        )
        # Only a push run is offered for a re-run: a dispatch carries no
        # dry_run flag in the API, and re-running a dry run never makes a draft.
        pushes = [run for run in head_runs if run.get("event") == "push"]
        # A re-run with --failed repeats only jobs that did not succeed, so it
        # cannot rebuild a draft once the head run's own draft job succeeded.
        failed = [
            run for run in pushes if run.get("conclusion") != "success" and not _built(run, draft_jobs)
        ]
        if latest and any(_built(run, draft_jobs) for run in pushes):
            message += (
                f" Run {latest[1]['id']}, on another commit, recreated the draft after the head's run: push a "
                "new commit to the branch (an empty one is enough) to rebuild it from the head."
            )
        elif failed:
            run = failed[-1]
            message += (
                f" Run {run['id']} on the head ended {run.get('conclusion')!r} without a successful "
                f"{DRAFT_JOB!r} job. " + RECOVERY.format(run_id=run["id"])
            )
        elif pushes:
            message += (
                f" Push run {pushes[-1]['id']} on the head shows no {DRAFT_JOB!r} job that ran: push a new "
                "commit to the branch (an empty one is enough) to start a fresh run."
            )
        elif head_runs:
            message += (
                " Only dispatches have run on the head, and none rebuilt the draft (a dry run never does): "
                "push a new commit to the branch (an empty one is enough) to start a push run."
            )
        else:
            message += (
                " No release-prep run has started on the head: a push starts one within a minute. If none "
                "does, push a new commit to the branch (an empty one is enough)."
            )
        problems.append(message)

    if any(release.get("tag_name") == tag and not release.get("draft") for release in releases):
        problems.append(f"{tag} is already published; there is no draft to check.")
        return problems
    drafts = [release for release in releases if release.get("tag_name") == tag and release.get("draft")]
    if not drafts:
        problems.append(f"No draft {tag} exists, or this token cannot see drafts (it needs push access).")
        return problems
    if len(drafts) > 1:
        problems.append(f"{len(drafts)} drafts carry {tag}: delete all but the one release-prep created last.")
        return problems
    release = drafts[0]
    if release.get("target_commitish") != branch:
        problems.append(
            f"The {tag} draft targets {release.get('target_commitish')!r}, not {branch}: a run on another ref "
            "recreated it."
        )
    assets = release.get("assets") or []
    if not assets:
        problems.append(f"The {tag} draft has no assets.")
    if started is not None:
        stale = sorted(asset["name"] for asset in assets if _time(asset["created_at"]) < started)
        if stale:
            problems.append(
                f"The {tag} draft holds assets uploaded before the last {DRAFT_JOB!r} job started "
                f"({started.isoformat()}), so it is not that job's draft: {', '.join(stale)}."
            )
        # That job uploads the draft's first assets before it completes (5 to
        # 19 s before, v0.20.0 to v0.23.0). A job that recreated the draft
        # later deleted all of them, so none is left from the job's window.
        completed = latest[2].get("completed_at") if latest else None
        if assets and completed and not any(_time(asset["created_at"]) <= _time(completed) for asset in assets):
            problems.append(
                f"None of the {tag} draft's assets was uploaded by the time the last {DRAFT_JOB!r} job "
                f"completed ({completed}): a run this check did not see recreated the draft. Wait until no "
                "release-prep run is going, then check again."
            )
    return problems


def _run_states(runs: List[Dict[str, Any]]) -> Dict[int, tuple]:
    return {run["id"]: (run.get("status"), run.get("conclusion"), run.get("run_attempt")) for run in runs}


def read_drift(before: Dict[str, Any], after: Dict[str, Any]) -> List[str]:
    """What changed between the first and the second read of the runs and the head.

    The draft is read between the two, so a run that started, re-ran or
    finished meanwhile may have replaced the draft the check is judging.
    """
    problems = []
    if before["head"]["sha"] != after["head"]["sha"]:
        problems.append(
            f"The branch moved from {_short(before['head']['sha'])} to {_short(after['head']['sha'])} while the "
            "check read it: check again."
        )
    states, now = _run_states(before["runs"]), _run_states(after["runs"])
    changed = sorted(run_id for run_id in states.keys() | now.keys() if states.get(run_id) != now.get(run_id))
    if changed:
        problems.append(
            "release-prep runs changed while the check read them ("
            + ", ".join(f"run {run_id}: {states.get(run_id)} -> {now.get(run_id)}" for run_id in changed)
            + "): wait until none is going, then check again."
        )
    return problems


def _pages(endpoint: str) -> List[Any]:
    """Every page of a paginated GET, as a list of page bodies."""
    return json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", endpoint], text=True))


def fetch(version: str, repo: str) -> Dict[str, Any]:
    branch = f"release/v{version}"
    runs = [
        run
        for page in _pages(f"repos/{repo}/actions/workflows/{WORKFLOW}/runs?branch={branch}&per_page=100")
        for run in page["workflow_runs"]
    ]
    draft_jobs = {
        run["id"]: [
            job
            for page in _pages(f"repos/{repo}/actions/runs/{run['id']}/jobs?filter=all&per_page=100")
            for job in page["jobs"]
            if job.get("name") == DRAFT_JOB
        ]
        for run in runs
    }
    head = json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/commits/{branch}"], text=True))
    releases = [release for page in _pages(f"repos/{repo}/releases?per_page=100") for release in page]
    return {"head": head, "runs": runs, "draft_jobs": draft_jobs, "releases": releases}


def fetch_runs_and_head(version: str, repo: str) -> Dict[str, Any]:
    """The branch's runs and head alone, read again once the draft has been read."""
    branch = f"release/v{version}"
    runs = [
        run
        for page in _pages(f"repos/{repo}/actions/workflows/{WORKFLOW}/runs?branch={branch}&per_page=100")
        for run in page["workflow_runs"]
    ]
    head = json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/commits/{branch}"], text=True))
    return {"head": head, "runs": runs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", help="the release version, without the v prefix (e.g. 0.24.0)")
    parser.add_argument("--repo", default="xybrid-ai/xybrid", help="owner/name (default: %(default)s)")
    args = parser.parse_args()
    version = args.version.removeprefix("v")
    try:
        state = fetch(version, args.repo)
        again = fetch_runs_and_head(version, args.repo)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as error:
        print(f"release_draft_check: cannot read release/v{version}: {error}", file=sys.stderr)
        return 2
    problems = read_drift(state, again) or draft_problems(
        version, state["head"], state["runs"], state["draft_jobs"], state["releases"]
    )
    if problems:
        for problem in problems:
            print(f"release_draft_check: {problem}", file=sys.stderr)
        return 1
    print(
        f"release/v{version}'s draft was built from the branch head; queue its release PR now, and re-run "
        "nothing on the branch before it lands."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
