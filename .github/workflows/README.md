# GitHub Actions workflows

GitHub reads only top-level files in this directory. `ci.yml` and `bazel.yml`
validate pull requests; everything else is release, artifact, security,
community or manual automation.
This page is the map: what each workflow is for, when it runs, what it can
write, and which ones depend on each other.

## Conventions

[`tools/scripts/gen_workflow_index.py`](../../tools/scripts/gen_workflow_index.py)
`--check` (in CI job `Repo checks`) enforces the first four, and the first two
rules under [Adding CI](#adding-ci). The last two are decisions to keep.

- **Display name** is `"Group: Subject"`, quoted, with a group from the
  inventory below. Groups sort together in the Actions sidebar. A dispatch-only
  workflow ends its Subject with `(manual)`.
- **Purpose**: the line directly above `name:` is `# Purpose: <one sentence>`,
  starting `Manual:` for a dispatch-only workflow. It becomes the Purpose column.
- **Concurrency groups are literal** and start with the file stem:
  `<file-stem>-${{ github.ref }}`, the tag or issue number for event-driven
  workflows, or the bare stem when every run must queue behind the last. Never
  `${{ github.workflow }}`: the display name can then change without changing
  the group.
- **The required-check workflows run in the merge queue.** `ci.yml` and
  `bazel.yml` declare `merge_group` (`MERGE_GROUP_FILES` in
  `gen_workflow_index.py`), and no other file does. See "Merge queue" below.
- **Rename files rarely.** GitHub ties run history and code-scanning
  configurations to the file path (CodeQL is
  `.github/workflows/codeql.yml:analyze`, Scorecard is
  `.github/workflows/scorecard.yml:analysis`), and `release-publish.yml` and the
  docs call `gh workflow run <file>`. Prefer changing `name:`. When a file name
  is genuinely misleading, rename it on purpose and plan for the new history and
  the new code-scanning configuration.
- **Job names are the required checks.** Branch protection on `master` requires
  `CI Success` (`ci.yml`) and
  `Bazel graph + RBE targets` (`bazel.yml`), matched by job name.
  `tools/scripts/llamacpp_update.py` waits on more job names before it cuts a
  llama.cpp release (its `REQUIRED_CHECKS`). A workflow's `name:` can change
  freely; those job names cannot. A lane file's checks are named
  `<caller job name> / <job name>`, so the caller job's `name:` in `ci.yml` is
  part of every check below it.

## Adding CI

CI used to grow one workflow per feature, each with its own triggers, path
list, setup block and runner. `ci.yml` is now the pull-request pipeline, and
new coverage extends it. Rules 1, 2 and 7 fail `Repo checks`; the rest are
how to follow them.

1. **No new workflow file** other than a lane file (rule 6). `WORKFLOW_FILES`
   in `gen_workflow_index.py` lists every file in this directory, and an
   unlisted file fails the check. A new lane file, or a file the repository
   really needs (a release, artifact, security or community workflow), is
   added there by the PR that says why.
2. **Only `ci.yml` and `bazel.yml` validate pull requests.**
   `PULL_REQUEST_FILES` names the files that may declare `pull_request` or
   `pull_request_target`: those two, the security scans, the release dry-run
   and publish, and the community bots. A lane file declares `workflow_call`
   (plus `workflow_dispatch`, plus `schedule` for a nightly), never `push` or a
   pull-request event, and a workflow must call it.
3. **A check that takes seconds and needs no toolchain is a test** under
   `tools/scripts/tests/`, not a job.
4. **A new cargo invocation is a step** in the `ci.yml` job with the same
   runner and feature family.
5. **A new backend or real-model suite is one `ci.yml` job** built from the
   shared actions and gated on its flag, one row in `LANE_PATHS` with its
   `OPTIONAL_JOBS` entry (`tools/scripts/ci_gate.py`), its line in
   `tooling-changes`' outputs, and one entry in `CI Success`'s `needs`.
   `test_ci_gate.py` fails until they agree.
6. **A new binding or platform is a lane file called from `ci.yml`.**
7. **macOS runs 5 jobs at once for the whole organization.** Add steps to an
   existing macOS job; a new one waits behind every other pull request's.
   `MACOS_JOB_BUDGET` in `gen_workflow_index.py` is the number of macOS jobs
   `ci.yml` and its lane files hold, matrix legs counted. A new one raises it
   in the same PR and says why; removing one lowers it.

## Shared setup

Jobs are built from the composite actions in [`../actions/`](../actions), not
from copied setup blocks: `setup-rust` (toolchain and cargo cache),
`install-boltffi` (the pinned boltffi CLI, cached), `fetch-model` (a pinned
test model, cached and checksummed), `free-disk-space`, `setup-vulkan-sdk`,
`bazel-repo-cache`, `empty-registry` (a loopback model registry that lists
nothing, so tests never ask the production one) and `registry-traffic-token`
(a GitHub OIDC token that labels the registry requests of `fetch-model` as
this repository's CI, for jobs that grant `id-token: write`). A change under
`.github/actions/` selects every gated job, in `ci.yml` and in `bazel.yml`.

**Caches.** A cache saved by a pull request is visible to that pull request
alone but counts against the repository's 10 GB, and every pull request used to
save its own Rust caches, evicting master's. `setup-rust`, `install-boltffi` and
`fetch-model` restore on pull requests and save only on `master` pushes. Other
caches still save from pull requests: the release and zzz workflows' own setup
blocks (their tests pin them), `build-flutter.yml`, `build-android.yml`'s NDK,
the conformance lanes' model caches, the `web` job, `bazel-repo-cache` and
`setup-vulkan-sdk`.

Dependabot's `github-actions` entry lists each action directory, because `/`
covers only `.github/workflows/`; `tools/scripts/tests/test_ci_actions.py`
fails when one is missing.

## pull_request_target needs an Actions policy

Since 2026-12-02 GitHub blocks `pull_request_target` in public repositories
unless an Actions event policy allows it. `welcome.yml` and `discord-notify.yml`
need the event: a pull request from a fork gets a read-only token and no
secrets under `pull_request`, so they could neither comment nor post to Discord.
Without the policy, every pull-request run of both ends in `startup_failure`
("GitHub restricts `pull_request_target` on public repositories by default"),
while their `issues` runs still succeed.

The repository policy (Settings, Actions, Policies) targets those two files
only and allows exactly the events they declare. An event rule is an allowlist,
so `issues` must stay in it. A repository administrator creates it once:

```bash
gh api -X POST repos/xybrid-ai/xybrid/actions/policies --input - <<'EOF'
{
  "name": "Community bots: allow pull_request_target",
  "enforcement": "active",
  "conditions": {
    "workflow_path": {
      "include": [
        ".github/workflows/welcome.yml",
        ".github/workflows/discord-notify.yml"
      ],
      "exclude": []
    }
  },
  "rules": [
    {
      "type": "restrict_action_events",
      "parameters": { "allowed_events": ["issues", "pull_request_target"] }
    }
  ]
}
EOF
```

A workflow added to that list, or a new event in either file, changes the
policy too. Both stay safe under the event because they never check out or run
the pull request's code; keep it that way.

## Preserving execution

Display-name and purpose edits must preserve workflow filenames, triggers and
path filters, job IDs and check names, matrices, steps and test commands,
dependencies, permissions, secret references and cancellation settings. The
literal concurrency keys stay stable when a display name changes.

The index check covers this page and the naming conventions. Moving a test
command between jobs or files is a change of its own, made on purpose: the
command keeps its arguments, and the registry keeps the paths that ran it.

## Inventory

<!-- BEGIN GENERATED: workflow inventory (tools/scripts/gen_workflow_index.py) -->

### CI

The pull-request pipeline (ci.yml, bazel.yml) and suites that run only on master.

| File | Name | Triggers | Writes | Purpose |
| --- | --- | --- | --- | --- |
| [`bazel.yml`](bazel.yml) | CI: Bazel | push to `master`, pull_request to `master`, merge_group (checks_requested), workflow_dispatch | none | Bazel graph analysis and remote-execution targets; a required check, on pull requests and the merge queue, that skips when no Bazel input changed. |
| [`test-choice-conformance.yml`](test-choice-conformance.yml) | CI: Choice conformance | called by `ci.yml`, schedule (`23 5 * * *`), workflow_dispatch | none | Regenerate and verify choice-scoring conformance artifacts against pinned sha256s, then score FORMS through core, the Rust SDK and the CLI; daily cold rebuild. |
| [`test-decision-conformance.yml`](test-decision-conformance.yml) | CI: Decision conformance | called by `ci.yml`, schedule (`41 5 * * *`), workflow_dispatch | none | Verify the decision corpus and run isolated preparation, finalization, matched CPU inference and SDK lifecycle checks against pinned d1 weights. |
| [`ci.yml`](ci.yml) | CI: Workspace | push to `master`, pull_request to `master`, merge_group (checks_requested), schedule (`29 2 * * *`), workflow_dispatch | checks, id-token | The pull-request pipeline: repository checks, Rust format, lint, tests and feature matrix, binding drift, API contract, observability, Python and Web SDKs, the backend lanes, and the SDK and conformance lanes it calls. Gates merges and the merge queue, and runs nightly on master. |
| [`test-zzz-android.yml`](test-zzz-android.yml) | CI: zzz Android AAR | push to `master`, workflow_dispatch | none | Gate Android, Linux and Windows speech builds on master, check Gradle packaging, test the AAR on an emulator and run Phonon with the Linux CLI. |
| [`test-zzz-apple.yml`](test-zzz-apple.yml) | CI: zzz Apple XCFramework | push to `master`, workflow_dispatch | none | Gate Apple speech builds on master, then run Phonon with the macOS CLI and the Swift package on the arm64 iOS Simulator. |
| [`test-zzz-engine.yml`](test-zzz-engine.yml) | CI: zzz engine | push to `master`, workflow_dispatch | none | Fetch, verify and link the macOS arm64, Linux x86_64 and Android arm64 engine slices into Rust tests, run Phonon through Rust and Unity C# on Windows x64 and compare every pin with the engine release's assets and digests. |

### SDK

Per-platform SDK builds, wrapper tests and example apps.

| File | Name | Triggers | Writes | Purpose |
| --- | --- | --- | --- | --- |
| [`build-android.yml`](build-android.yml) | SDK: Android | called by `ci.yml`, workflow_dispatch | none | Build the Android .so files for every ABI, test the Kotlin wrapper, and gate dlopen and the observability scenario on an x86_64 emulator. |
| [`build-apple.yml`](build-apple.yml) | SDK: Apple | called by `ci.yml`, workflow_dispatch | none | Build and verify the Apple XCFramework, then unit-test the Swift wrapper and run the observability runtime scenario on an iOS Simulator. |
| [`build-flutter.yml`](build-flutter.yml) | SDK: Flutter | called by `ci.yml`, workflow_dispatch | none | Analyze and test the Dart wrapper, build the native libraries, run the observability runtime scenario, and test signed native downloads from a packaged Linux consumer. |
| [`build-react-native.yml`](build-react-native.yml) | SDK: React Native | called by `ci.yml`, workflow_dispatch | none | Test and npm-pack the JS package; build the iOS and Android example apps. |
| [`trusted-zzz-sdk.yml`](trusted-zzz-sdk.yml) | SDK: Trusted zzz Apple candidate (manual) | workflow_dispatch | none | Manual: Produce a source-verified, notice-bearing Apple SDK candidate from genuine schema-5 engine pins on protected master. |
| [`unity-editor.yml`](unity-editor.yml) | SDK: Unity Editor | called by `ci.yml`, workflow_dispatch | checks | Run a real Unity Editor: EditMode tests against a Bazel-built native, an IL2CPP player smoke, then the observability runtime scenario. |
| [`web-webgpu.yml`](web-webgpu.yml) | SDK: WebGPU inference (manual) | workflow_dispatch | none | Manual: build the Web SDK and run WebGPU generation in Chromium on a self-hosted GPU runner. |

### Artifacts

Publish reusable native artifacts and their download manifests.

| File | Name | Triggers | Writes | Purpose |
| --- | --- | --- | --- | --- |
| [`build-natives.yml`](build-natives.yml) | Artifacts: Publish llama.cpp prebuilts | push to `master`, schedule (`17 6 * * 1`), workflow_dispatch | contents, packages, pull-requests | Publish prebuilt llama.cpp slices to ghcr.io and open the natives-manifest PR that lets plain cargo builds download them. |

### Release

Cut, validate, publish and announce a release.

| File | Name | Triggers | Writes | Purpose |
| --- | --- | --- | --- | --- |
| [`release-notify.yml`](release-notify.yml) | Release: Announce on Discord | release (published) | none | Announce a published release on Discord. |
| [`release-dryrun.yml`](release-dryrun.yml) | Release: Dry-run | push to `release/**`, pull_request to `master`, workflow_dispatch | none | Validate release packages before tagging: version sync, changelog, pub.dev and Kotlin/Maven dry-runs. |
| [`llamacpp-update.yml`](llamacpp-update.yml) | Release: llama.cpp stable update | push to `master`, schedule (`43 7 * * *`), workflow_dispatch | none | Daily: open a PR for each new llama.cpp stable release; once it is validated and its natives are published, push the release branch. |
| [`release-maven-preview.yml`](release-maven-preview.yml) | Release: Maven preview (manual) | workflow_dispatch | none | Manual: build a master-only speech-enabled Kotlin Maven preview and publish it to previews/. |
| [`release-prep.yml`](release-prep.yml) | Release: Prepare | push to `release/v*`, workflow_dispatch | attestations, contents, id-token, pull-requests | Release step 1: build every artifact on a release/v* branch, create the draft release, open the release PR. |
| [`release-publish.yml`](release-publish.yml) | Release: Publish | pull_request (closed) to `master`, workflow_dispatch | contents, id-token | Release step 2: when the release PR merges, publish the release and the language packages. |
| [`verify-react-native-published.yml`](verify-react-native-published.yml) | Release: React Native published-package smoke | schedule (`0 5 * * 1`), workflow_dispatch | none | Qualify a published @xybrid/react-native release on Expo with FunctionGemma, Android arm64 speech packaging and iOS speech synthesis. Runs weekly against npm latest. |
| [`build-unity.yml`](build-unity.yml) | Release: Unity bundles | called by `release-prep.yml`, workflow_dispatch | none | Package all Unity native bundles for the release draft, or rehearse without private engine inputs on a manual run. |

### Security

Static analysis and supply-chain checks.

| File | Name | Triggers | Writes | Purpose |
| --- | --- | --- | --- | --- |
| [`codeql.yml`](codeql.yml) | Security: CodeQL | push to `master`, pull_request to `master`, schedule (`0 4 * * 3`) | security-events | CodeQL analysis of the workflow files themselves (language: actions). |
| [`gradle-wrapper-validation.yml`](gradle-wrapper-validation.yml) | Security: Gradle wrapper | push to `master`, pull_request to `master` | none | Validate every gradle-wrapper.jar against Gradle's published checksums. |
| [`scorecard.yml`](scorecard.yml) | Security: OpenSSF Scorecard | schedule (`0 6 * * 1`), workflow_dispatch | id-token, security-events | Weekly OpenSSF Scorecard run; publishes results and uploads SARIF to code scanning. |

### Maintenance

Manual utilities, run on demand.

| File | Name | Triggers | Writes | Purpose |
| --- | --- | --- | --- | --- |
| [`test-ci.yml`](test-ci.yml) | Maintenance: Packaging tools (manual) | workflow_dispatch | none | Manual: dry-run the speech-free Kotlin packaging. |
| [`unity-activation.yml`](unity-activation.yml) | Maintenance: Unity activation (manual) | workflow_dispatch | none | Manual: emit the Unity license activation request (.alf); re-run when Editor activation starts failing. |

### Community

Contributor-facing automation.

| File | Name | Triggers | Writes | Purpose |
| --- | --- | --- | --- | --- |
| [`discord-notify.yml`](discord-notify.yml) | Community: Contributor activity | pull_request_target (opened), issues (opened) | none | Post newly opened good-first-issue and help-wanted issues, and first-time contributors' pull requests, to Discord. |
| [`star-history.yml`](star-history.yml) | Community: Star history | schedule (`17 3 * * *`), workflow_dispatch | contents | Record the daily star count and redraw the README chart on the star-history branch. |
| [`welcome.yml`](welcome.yml) | Community: Welcome contributors | pull_request_target (opened), issues (opened) | issues, pull-requests | Welcome first-time contributors on their first issue or pull request. |

<!-- END GENERATED: workflow inventory -->

Refresh the table after editing a workflow with
`python3 tools/scripts/gen_workflow_index.py`. Triggers show each event with its
branch, tag and type filters. Writes lists the permission scopes granted `write`
at workflow or job level. `id-token` is the OIDC token for trusted publishing,
not a repository write, and `star-history.yml` writes to the unprotected
`star-history` branch, never `master`.

## How they fit together

**Docs-only changes.** `ci.yml` runs on every change. Its first job classifies
the changed paths with `tools/scripts/ci_gate.py`. When every path is
documentation, the build matrix is skipped. `CI Success` still reports, and it
checks that each skipped job had a recorded reason. `Repo checks` has no path
gate and runs on every change: the workflow index, `version-sync.sh` (the docs
carry the install snippets it keeps on the current release) and every test
under `tools/scripts/tests/`, which take about two minutes and no toolchain.

**Path-gated jobs.** A job whose inputs are a known part of the tree runs only
when one of them changes (`PATH_FILTERS` in `ci_gate.py`): binding drift, the
Python SDK, the ONNX Runtime staging legs, the Web SDK, the observability
contract and the cargo jobs. The cargo jobs (`Format`, both `Clippy` jobs, the
platform and feature checks, `test-llm`) run on `rust`, the Cargo workspace:
its members, `vendor/`, the manifests, lockfile, cargo config, the rustfmt and
clippy configs and the web metadata fixtures `xybrid-core`'s tests read, plus
the Vulkan SDK installer the Vulkan check runs. `Test` runs on `rust_tests`:
the same workspace without that installer, plus the binding sources one of its
tests scans. A job that gains an input gains it there too, or it skips the
change that breaks it. Like the lanes below, every path-gated job also runs on
an edit to the pipeline or the checkout and toolchain config. Only the API
contract check still runs on every change that is not docs-only.

**Lanes.** A lane validates one area (a backend, a binding) and runs only when
that area's paths change. The backend lanes are `ci.yml` jobs: `test-candle`,
`test-whispercpp-integration`, `test-whispercpp-cpu`, `test-transcribecpp-batch`,
`test-policy-routing` and `llamacpp-validate`. The whisper.cpp lane is two jobs
on one flag: the whole suite on Linux, on the CPU, and three of its tests on
macOS, where whisper.cpp runs on Metal over the runner's virtual GPU, slowly.
The SDK lanes are files `ci.yml` calls (`workflow_call`): `build-android.yml`,
`build-apple.yml`, `build-flutter.yml`, `build-react-native.yml` and
`unity-editor.yml`, whose checks read `Android / Build Android .so (all ABIs)`
and so on. The conformance lanes are called files too:
`test-choice-conformance.yml` (when its paths change; its Qwen GGUF job, a macOS
runner, only when the paths that job reads change) and
`test-decision-conformance.yml` (when its paths change). Each
keeps its nightly cold rebuild as its own `schedule`, and `ci.yml`'s nightly
leaves them out.
`tools/scripts/ci_gate.py` holds each lane's paths (`LANE_PATHS`, in GitHub's
`paths:` syntax), and an edit to `ci.yml`, `.github/actions/` or `ci_gate.py`
runs them all. So does an edit to the checkout and toolchain config the jobs
read: `.gitmodules`, any `.gitattributes`, and a root `rust-toolchain` or
`rust-toolchain.toml`. `CI Success` requires every lane a change selects, so one green
check means each of them passed. The exception is a pull request without secrets
(a fork's, or Dependabot's): the Unity Editor lane passes there without running
the Editor, which the master push after the merge does. A lane that turns flaky
goes back to `ADVISORY_JOBS` (out of `CI Success`'s `needs`) while it is fixed.
To run lanes by hand, dispatch a lane file, or dispatch `ci.yml` with `lanes`
(comma-separated; empty runs every lane). On `master`, or a branch whose tip is
master's HEAD, `ci_gate.py` ignores `lanes` and runs every lane: a skipped lane
would put a newer, skipped check on HEAD under a name the llama.cpp release
requires to succeed. To retry one lane there, re-run the push run's failed jobs.

**Nightly.** A push runs only what its diff selects, so a lane can go weeks
without running while something no commit changes breaks it: a runner image, a
toolchain or package release, an upstream download. `ci.yml` therefore also
runs on a schedule (02:29 UTC), on master's HEAD, with every job and lane
selected (`ci_gate.py nightly`) except the conformance lanes, whose own
nightlies already rebuild them cold (`OWN_NIGHTLY_LANES`). Its checks replace
the push run's on HEAD, so the llama.cpp release plan (07:43 UTC) reads them: a
failed nightly holds that release until its failed jobs pass on a re-run or the
next push to master runs again. It also refreshes the master caches the shared
actions save, which a lane that has not run for a week would otherwise lose.

**Bazel.** `bazel.yml` runs on every pull request so its required job can
report; its `changes` job skips the build unless a path in `BAZEL_PATHS`
(`ci_gate.py bazel`) changed. Its push trigger lists the same paths, and
`test_ci_gate.py` keeps the two equal. Its master-only lanes (macOS Metal,
windows-MSVC) run on a push or a dispatch, never on a pull request or a merge
group.

**Merge queue.** A pull request lands through GitHub's merge queue: once its
own checks pass and it is approved, it is queued, and GitHub tests master plus
every pull request queued up to and including it on a temporary
`gh-readonly-queue/master/pr-<n>-<sha>` branch. Both required workflows run
there (`merge_group`), so `CI Success` and `Bazel graph + RBE targets` report
on the commit that actually lands; a branch no longer has to be updated each
time master moves. A group is gated like a push: `ci_gate.py changes
merge_group` and `ci_gate.py bazel merge_group` read the group's diff against
its parent, which is master for the first queued pull request and the group
ahead of it otherwise. Each group therefore runs what its own pull request
needs, and a docs-only one still skips the matrix. That is sound only because
every group must pass on its own: the queue's **Require all queue entries to
pass required checks** setting (**Only merge non-failing pull requests** in
classic branch protection) must stay on, or a failed group could land under a
later one that never ran its jobs. `Detect CI-relevant changes` enforces it
(`ci_gate.py queue-strategy`): every group fails unless the queue's rule on
master has that setting (`grouping_strategy` `ALLGREEN`). `GITHUB_TOKEN` can
read a ruleset but not classic branch protection, so **configure the merge
queue in a repository ruleset that targets master**, and only there; a queue
set in classic branch protection fails every group. Merge limits batch
merges, never builds: each queued pull request still gets its own group and,
with the setting on, lands only if that group passed. Each group's runs share
a concurrency group keyed on its head commit, never on its ref, which repeats
when a pull request is re-queued onto the same base. `setup-rust`, `install-boltffi` and
`fetch-model` save from master only; the other caches listed under Caches
still save from a group on a miss, into its temporary ref's scope, which only a
re-queue onto the same base can read, and they count against the 10 GB.

**Queueing runs the code with the repository's secrets.** A group runs on a
branch of this repository, from the workflow files in the queued commit, so it
gets the secrets a fork's `pull_request` run never sees (BuildBuddy, the Unity
licence) and `id-token: write` where a job grants it, exactly as the push run
after a merge does. A workflow cannot withhold them from a fork's code, because
that code can edit the workflow. Queue a fork's pull request only after
reviewing every file CI executes (workflows, actions, scripts, build files and
tests), and keep the branch settings **Dismiss stale pull request approvals
when new commits are pushed** and **Require approval of the most recent
reviewable push** on, so the reviewed code is the code that is queued.

**A release PR in the queue.** Its group must test exactly the tree of its
release branch (`ci_gate.py release-guard`, in `Detect CI-relevant changes`):
release-prep built the draft's artifacts from the branch, and the queue,
unlike the old up-to-date rule, never updates it. The guard compares trees
only. That the draft was built from the branch head is checked before
queueing, by `python3 tools/scripts/release_draft_check.py <version>` (with a
token that has push access, which GitHub requires to list drafts). It passes
only when no release-prep run on the branch is still going, the last `Create
draft release` job that ran on the branch (any run, any attempt) succeeded on
the branch head (or on the head's parent when the head is release-prep's own
checksum commit, which GITHUB_TOKEN pushes and no run builds), and exactly
one draft carries the tag, targets the branch and holds no asset uploaded
before that job started and at least one uploaded by the time it completed.
It reads the runs and the head again after the draft, and fails if either
changed. A pass describes that moment: queue the release PR right after it,
and re-run nothing on the branch in between. A dry-run dispatch never touches the draft, but it
shares the branch's concurrency group and can cancel the run that would. When
the head's own run failed or was cancelled, the script names it and explains
how to recover. Use `gh run rerun <run-id> --failed` while the artifacts last.
All artifacts linked with the speech engine and the tested npm archive expire
after three days. After that, push a new commit on the branch (an empty one
is enough). A full re-run starts from the run's original commit and its
checksum push is then rejected.

Master moves only through the queue, so the coordinator holds it for a
release: (1) stop queueing and let the queue drain, (2) merge master into
`release/v<version>` and push (if the branch already holds master, there is
nothing to push and no run starts), (3) wait until
`release_draft_check.py <version>` passes, (4) queue the release PR, which is
now alone at the front, (5) resume queueing; pull requests queued behind it
are fine. With **Require all queue entries to pass required checks** on (see
Merge queue), the release PR lands exactly its own group's commit even when
merge limits merge it together with the pull requests behind it, so the guard
on that group covers it. GraphQL `enqueuePullRequest` queues at the back (the
command is in AGENTS.md, "Landing pull requests"; `gh pr merge` cannot queue
here, because it relies on auto-merge, which this repository has off). To put
a pull request at the front of a non-empty queue, add `jump: true` (the UI's
jump option), which rebuilds every group behind it.

**Natives.** `build-natives.yml` compiles the llama.cpp static slices once per
target and feature set and pushes them to `ghcr.io/xybrid-ai/llama-natives`. It
runs on pushes to `master` that touch its inputs (its own file included) and
weekly. The SDK builds (`build-android.yml`, `build-apple.yml`, ...) download the
slices instead of recompiling them. Its `publish-manifest` job opens a PR that
updates `crates/llama-cpp-sys/natives-manifest.txt`, which lets a plain
`cargo build` download a slice too. Its `NDK_VERSION` must equal
`build-android.yml`'s, or every Android slice is invalidated.

**llama.cpp updates.** `llamacpp-update.yml` looks for a new llama.cpp stable
release daily and opens one update PR with `RELEASE_PAT`, so the PR triggers
`ci.yml` (its `llama.cpp stable validation` lane included) and the other
required checks. Once that PR merges and
`build-natives.yml` has published a matching natives manifest, it pushes
`release/v<version>`, which starts the release flow below. Setup and dry runs
are in [docs/development/llamacpp-updates.md](../../docs/development/llamacpp-updates.md).

**Release.** Pushing a `release/v<version>` branch starts two workflows:
`release-prep.yml` (builds every artifact, patches the checksums, creates the
draft release, opens the release PR) and `release-dryrun.yml` (version sync,
changelog, pub.dev and Kotlin dry-runs; it builds no artifacts and does not
exercise prep or publish). Merging the release PR starts `release-publish.yml`,
which publishes the release and the language packages. pub.dev accepts only a
dispatch from the tag, so publish re-runs itself with `flutter_only`. This
needs `RELEASE_PAT`. Without it the job summary prints the command.
Release preparation calls `build-unity.yml` to assemble the five plug-in
bundles and manifest before the draft. Its manual run rehearses packaging
without speech and uploads no release assets. The [React Native npm recovery
mode](../../bindings/react-native/RELEASING.md#retry-react-native-staging)
checks the latest public stable tag from master and only stages npm. `release-notify.yml` announces on the
`release: published` event. The full flow is in [AGENTS.md](../../AGENTS.md),
Releases.

**Android speech.** The Kotlin AAR links the private Phonon/Kitten TTS 2 engine
into its arm64-v8a slice. `release-prep.yml`'s Build Android job binds the
`zzz-release` environment to stage the engine, and fails without it;
`tools/scripts/verify_zzz_android.py` gates the AAR and the
`xybrid-android-<tag>.zip` there, its Verify Android Gradle packaging job
replays the Gradle publish on that zip before the draft exists, and
`release-publish.yml`'s `maven-bundle` job gates both again before the
signed bundle is preserved on the release and published to Maven Central
(`docs/development/maven-distribution.md`). Build Android and
Build XCFramework (see Apple speech) are the only jobs that bind `zzz-release`.
The environment's branch rule admits `release/v*` refs, and GitHub checks only
the run's ref: any workflow on a `release/v*` branch can bind it. Who may push
`release/v*` is therefore what guards the engine credentials; a repository ruleset should
limit it to maintainers and the release automation. `test-zzz-android.yml` proves the same
build, gates and Gradle packaging on `master` with the master-only
`zzz-engine` environment, which `test-zzz-engine.yml`, `test-zzz-apple.yml` and
`trusted-zzz-sdk.yml` also use.

**Windows speech.** On relevant pushes to `master`, `test-zzz-engine.yml`
checks the Windows MSVC archive, Rust SDK and Unity C# API on Windows Server
2025. It requires the public Phonon 31M fixture and uploads nothing.
During release preparation, Build Android also cross-compiles the Windows
Unity DLL locally on Linux. Only that DLL goes to the Unity packaging job.
A Windows runner extracts the resolver ZIP and checks streaming and batch
PCM through C# before the draft can be created. Manual Unity rehearsals
keep speech disabled.

**Apple speech.** The same engine links into both iOS slices of
`//bindings/apple:XybridFFI_zzz` (`--//:tts_zzz=true`), isolated so only its C
API stays external. `release-prep.yml`'s Build XCFramework job builds that
target, so the `XybridFFI-<tag>.xcframework.zip` that Swift Package Manager and
the React Native pod install carries speech on devices and the arm64
simulator. The job binds `zzz-release` to stage the device and simulator
slices, and fails without it. It deletes the staged inputs after the build,
then gates the zip with `tools/scripts/verify_zzz_apple.py --speech` before it
is attested and uploaded (kept three days). The zip carries the engine's
fourteen notices under `XybridFFI.xcframework/Notices/zzz/`, alongside
`Notices/llama/NOTICE` and `Notices/onnxruntime/`. Apps must include the whole tree.
The React Native pod copies the folder into the app as
`XybridNotices.bundle/Notices/`. `build-react-native.yml`'s iOS job fails
unless the example app holds the speech-free framework's `Notices/` tree byte
for byte, including the original llama.cpp and ONNX Runtime texts. Release
preparation compares the full tree including `zzz/` in the installed Expo app and tests
Phonon through SwiftPM and the npm candidate. A Swift package app copies the
folder's contents to `XybridNotices/` with the Run Script phase in
`bindings/apple/README.md`.
Pull requests have no engine: `build-apple.yml` gates the speech-free
`:XybridFFI` with `--no-speech` and proves the isolation on a fake engine.
`test-zzz-apple.yml` is the proof lane on `master`, with the master-only
`zzz-engine` environment. It stages iOS and macOS slices, builds the
default and the speech XCFramework, gates both, deletes the staged inputs, then
runs `SpeechRuntimeTests` (Phonon batch, streaming and cancellation) through
the Swift package on an arm64 iOS Simulator, and fails if a Phonon test was
skipped. Kitten TTS 2 needs private weights and is skipped there with a notice.
A push runs it on `macos-26`; its `runner` dispatch input also offers
`macos-15`, the Xcode 16.4 toolchain release-prep builds with, to prove the
build and the gate under the release toolchain before a release branch is cut.
Dispatching it on `master` uploads the speech XCFramework for on-device testing
(kept one day).

**Other speech packages.** The same two trusted jobs build Flutter and Unity
libraries, the desktop Bolt libraries shared with the Python wheels and
the two desktop CLIs. Packaging jobs run the [installed speech
checks](../../docs/sdk/PHONON.md#check-an-installed-package) before a draft.
They get the notices from the verified Android zip. On `master`, the Android
and Apple speech jobs run the same `zzz_release.py build` and `verify` commands.
These jobs, release preparation and the Maven preview copy out the finished
artifacts, then remove the staged inputs, Bazel output base and local build
cache before running other tools. The master jobs strip the Linux x86_64 and
macOS arm64 CLIs and require non-silent Phonon audio. They keep the additional
libraries and executables on the runner.

**Manual only.** `test-ci.yml` dry-runs the speech-free Kotlin packaging; the
speech publish path is rehearsed by dispatching `test-zzz-android.yml` on
`master`, and `release-prep.yml` precompiles the Flutter binaries. `unity-activation.yml` emits the Unity license activation request; it is
kept for when the license expires or the GameCI image changes.
`web-webgpu.yml` runs WebGPU generation on a self-hosted runner labelled
`webgpu`, because hosted runners have no GPU adapter with `shader-f16`.
