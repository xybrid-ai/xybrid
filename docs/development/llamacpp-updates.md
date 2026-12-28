# llama.cpp stable update automation

The POC checks for an official llama.cpp release once a day at 07:43 UTC.
It follows GraphQL cursors through the upstream release history and selects
the highest published `vX.Y.Z` version, skipping development builds, drafts,
prereleases, and malformed tags. GitHub's `releases/latest` can point at a
`b*` development build, so it does not identify the stable channel reliably.
With no qualifying stable release, discovery succeeds with no update and
release preparation can still run. Annotated tags resolve to immutable commit
SHAs. The committed submodule, Cargo fallback pin, and
`.github/llamacpp-version.json` must agree.
Cursor pagination avoids the REST release list's 10,000-result limit and
stops when `hasNextPage` is false, including when the final page is full.

## Update review

`llamacpp-update.yml` prepares one `chore/llamacpp-vX.Y.Z` PR against master.
It updates the source pins and changelog, compiles the C++ wrapper, and
regenerates the committed vision-capable Rust bindings through the existing
Cargo build script. If the wrapper does not compile, it still opens a draft
PR so a maintainer can adapt it. Binding generation errors remain visible in
the intake workflow log; the validation check also fails until they are fixed.

Before compiling anything, the bot runs the native dependency check (below)
on the new upstream for every Linux feature set, with placeholder Vulkan
files instead of the SDK. When upstream's link model differs from
`native-build.json`, or the check cannot run, the PR opens as a draft whose
description carries the report by feature, with candidate definition entries.
The bot still regenerates the bindings, so one run collects both kinds of
diagnostics, and it never edits the definition: a maintainer reviews the
report, updates `native-build.json` and its published profiles, and CI's
check fails until they match.

The bot never rewrites an existing update branch or a PR under review. Each
upstream version has its own branch, so merged branches do not block future
updates. If you close an update PR to reject it, leave its branch in place to
suppress retries for that version; delete it when you want another attempt.
Re-running discovery without a new upstream commit is a no-op.

The update PR runs `ci.yml` and `bazel.yml`: the Cargo, Bazel, SDK streaming,
policy-routing and Whisper checks. `ci.yml`'s `llama.cpp stable validation`
lane additionally verifies the pins and binding snapshot, runs real
grammar-constrained text generation, and runs the existing LFM2-VL caption test
with both model files present. Missing model files fail validation. Whisper consumes llama.cpp's ggml, so its real-model
suite is a release prerequisite too: the whole suite on the CPU (Linux), and
three of its tests on Metal (macOS).

One update triggers several workflows for platform builds and integration
tests. These are checks on the same PR, not repeated discoveries. The single
`CI Success` check belongs to `ci.yml`; its build matrix is skipped only when
every changed path is documentation. A changelog alongside a native update
still requires the complete matrix.

SDK builds disable llama.cpp's application and CLI tools and enable standalone
mtmd for vision. Static vision builds also stage and link upstream's internal
`vendor-hash` archive. Cargo, Bazel, the native publisher and the decision
conformance stager all take that dependency from `native-build.json`. An
incomplete prebuilt slice falls back to a source build. The native dependency
check below reports a new dependency of that kind before anything compiles.

## Native dependency check

`crates/llama-cpp-sys/native-build.json` records how xybrid builds llama.cpp:
the static archives each feature links, in link order; which of them upstream
installs and which xybrid stages from the build tree itself; the CMake options
every build sets; the system libraries upstream links; and the published
target and feature-set matrix. `tools/scripts/native_build.py` reads and
validates it. Toolchain settings (CPU baselines, the NDK, Xcode, the MSVC CRT,
sysroots) stay in each build system.

The definition reaches every consumer from one edit:

- Cargo's build script (`native_build.rs`) sets the CMake options from it,
  stages the archives upstream does not install, links every archive of the
  build's profile in order with the system libraries, and checks a prebuilt
  slice for exactly those archives. It also publishes the ggml link line as
  `DEP_LLAMA_GGML_LINK_LIBS`, which whisper.cpp's and transcribe.cpp's build
  scripts re-emit after their own archives, so they link the same ggml,
  backend included.
- Bazel loads it into `@llama_native_build` with a watched repository rule.
  `//bazel:llama.bzl` derives the `//:llama*` targets' CMake options, their
  `out_static_libs` (named by each toolchain's rule), the staging script and
  the vision platforms, and `llama_backend()` is the one select by which
  every target that links ggml picks the CPU, Metal, Vulkan or Android
  variant build.
- `natives-push.sh` refuses to publish a slice with an archive missing, empty
  or not a static archive (`native_build.py check-slice`).
- The release readiness check requires a manifest row for every slice the
  definition publishes, and `test_native_build.py` keeps `build-natives.yml`'s
  matrix equal to it.
- The decision conformance stager copies the archives a Linux vision build
  links out of the oracle's build tree.

`crates/llama-cpp-sys/tests/native-build-profiles.json` holds every published
slice's resolved profile. Regenerate it after editing the definition
(`python3 tools/scripts/native_build.py profiles > <that file>`) and review the
diff: the Python tests and Cargo's reader both check it.

`tools/scripts/native_build_drift.py` configures the vendored llama.cpp with
the definition's options and one consumer target, without compiling it, and
reads the link line CMake computes through its File API. It compares that
with the definition, profile by profile: `base`, `vision`, `vulkan` and
`vision-vulkan` on Linux, `base` and `vision` with Metal and Accelerate on
macOS. Each profile takes a few seconds.

```bash
python3 tools/scripts/native_build_drift.py                  # every profile of this host
python3 tools/scripts/native_build_drift.py --profile vision  # one profile
python3 tools/scripts/native_build_drift.py --vulkan-stub     # Linux without the Vulkan SDK
```

CI runs it first in `check llama.cpp Vulkan (linux)` and
`check (platform-macos, macos-latest)`. Any difference fails the job. The
report names the feature each difference belongs to and the review it needs:

| Reported as | Meaning |
|---|---|
| ordinary archive | an upstream static library that upstream installs |
| manually staged archive | one upstream builds but does not install; xybrid copies it out of the build tree |
| imported dependency | an archive linked by path that no upstream target produces, such as one an ExternalProject builds |
| system library | anything else on the link line, compared by name so host paths do not matter |
| external build | an ExternalProject step the linked libraries depend on |
| link order | the archives' relative order changed |

For each addition the report prints the definition entry that would describe
it. Review it before copying it: the entry records what upstream links, while
every build system must still be able to build it. The checker never edits the
definition. `--report-markdown` writes the same report as a PR comment.

The llama.cpp v1.2.0 update shows what it catches: vision gained the
`vendor-wuffs` archive, which upstream does not install, and Vulkan gained
`shaderc_combined`, which an ExternalProject (`ggml-vulkan-shaderc-build`)
builds and upstream installs as `libggml-vulkan-shaderc-combined.a`. Both broke
the Cargo and Bazel links; the Apple job took 55 minutes to report them. The fix
was three entries in `native-build.json`: Cargo, the publisher and the release
check needed no code change. Bazel only had to supply the sources the nested
Shaderc build would otherwise download: `@llama_vulkan_shaderc`
(`bazel/vulkan/shaderc_sources.bzl`) fetches them from the pins upstream keeps
in `ggml/src/ggml-vulkan/cmake/shaderc/sources.json`, and `//:llama_vulkan`
passes the tree as `GGML_VULKAN_SHADERC_SOURCE_DIR`. The observed link models of
v1.1.1 (the previous pin) and v1.2.0 (the current one) are regression fixtures
under `tools/scripts/tests/fixtures/native_build/`;
`test_native_build_drift.py` says how to regenerate them.

The choice-conformance provenance pins the llama.cpp converter as well as the
runtime submodule. An update will report that drift. Review its conversion
recipe and regenerate the derived artifacts deliberately; do not replace
expected digests merely to make the check green.
The Qwen fixture excludes the optional MTP prediction head with `--no-mtp`,
preserving the text trunk covered by the reference goldens. Record new artifact
digests only after rebuilding from the pinned inputs on the CI platform (macOS
arm64) and checking the embedded chat template.

## Release preparation

After the update PR merges, the existing `build-natives.yml` publishes fresh
native slices and opens its generated manifest PR. Review and merge that PR.
The bot waits for the manifest's llama.cpp commit and its source hashes
(`wrapper.cpp`, `wrapper.h`, `build.rs`, `native-build.json`,
`native_build.rs`) to match, and requires a row for every slice
`native-build.json` publishes.
It also verifies that the slices are anonymously reachable before cutting a
release branch.

The daily run checks validation of the exact master commit it will release: CI
Success, Bazel, stable-update validation, policy routing, Whisper on CPU and on
Metal, choice-conformance provenance and decision conformance must all succeed
(`REQUIRED_CHECKS` in `tools/scripts/llamacpp_update.py` names them). The
conformance workflows' nightly runs report their jobs without `ci.yml`'s caller
prefix; the bot counts each as the same check (`CHECK_ALIASES`), so a nightly
success still covers a commit whose push did not select the lane, or replaces a
failed push run. Decision conformance runs on a push only when one of its
inputs changed, and its `ci_gate.py` gate lists every input it reads
(`GATED_CHECKS`). When the commit's push skipped it, the bot takes the newest
run of that check on master's first-parent history instead. That run counts
only if it succeeded and no input of the check changed between its commit and
the release commit, judged by the same gate. A failed or unfinished newest run,
a changed input, a comparison of 300 files or more, or no run in the last 100
commits keeps the bot waiting, and the plan lists the commits it took results
from under `covered_checks`. Bazel, stable-update validation, policy routing,
both Whisper checks and choice provenance are gated on lists of trigger paths that miss
some of what their jobs compile, so each must have run on the release commit
itself. The generated manifest's merge runs them all; a later merge that skips
them keeps the bot waiting. Any other pending or failing check also blocks
preparation. The
intake/preparation jobs themselves are excluded so the bot does not wait on its
own running check.

For a stable `0.x` workspace with a classified patch or minor upstream update,
the default target is the next minor version (currently `0.11.0`). This includes
all unreleased master changes and avoids claiming patch compatibility from
the upstream version alone. The first tracked update is classified as
`bootstrap`: without a previous upstream tag, its compatibility is unknown.
Bootstrap updates, upstream major upgrades, and SDK versions >=1.0 require an
explicit `sdk_version` input.
Automatic patch classification is outside this POC.
A prerelease SDK workspace waits for its current release to finish before
preparing another release branch; upstream discovery can still open an update PR.

Preparation updates internal Cargo path-dependency constraints, runs the
existing package-version sync and Python binding generator, moves the root
and Flutter Unreleased changelogs into the release entry, and sets SPM to
remote natives. It pushes `release/v<version>`; `release-prep.yml` then builds
the SDK artifacts, patches checksums, creates the draft release, and opens
the release PR. A human reviews that PR. Merging it invokes the existing
publishing workflow.

Release branches record the SDK version and exact llama.cpp commit they
include. The normal version-sync script stamps manually prepared release
branches too. A version bump alone never marks an upstream update as shipped;
an older release branch can have been built before that update landed.
Preparation skips when this exact upstream commit is recorded as released,
another release PR or upcoming release branch exists, or the target tag exists.
If master advances during generation, it aborts before pushing and retries
on a later run. A failed release build leaves a reviewable release branch
that a maintainer can repair and push again.

## Setup and rehearsal

Use the existing `RELEASE_PAT` secret with repository contents and pull-request
write access, plus permission to read checks. It must belong to an identity
that can push the bot and release branches. `GITHUB_TOKEN` can perform discovery
but cannot be used to create these branches/PRs: its events do not trigger the
downstream validation and release workflows. The automation refuses those
writes if `RELEASE_PAT` is absent. Scheduled writes run only in `xybrid-ai/xybrid`.

Dispatch **Release: llama.cpp stable update** (`llamacpp-update.yml`) with `dry_run: true` (the default) to
report the upstream candidate and release readiness without creating a branch,
PR, tag, or release. To accelerate preparation after validation finishes,
dispatch it with `dry_run: false`; supply `sdk_version` for the first tracked
update, upstream major upgrades, or SDK versions >=1.0. Both jobs check out
master even if dispatched from another ref. Deployment of the workflows
themselves still requires merging this POC into master.

For a local read-only rehearsal:

```bash
python3 tools/scripts/llamacpp_update.py discover
python3 tools/scripts/llamacpp_update.py release-plan
python3 -m unittest discover -s tools/scripts/tests -p test_llamacpp_update.py
```

Discovery needs an authenticated `gh` and Git access to origin. Binding
regeneration uses Cargo, rustfmt, CMake, and libclang. Release preparation also
needs the pinned BoltFFI CLI; the workflow installs it automatically.
