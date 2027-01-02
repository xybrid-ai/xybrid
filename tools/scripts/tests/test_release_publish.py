"""Check release checksums, package publication order and retries."""

import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import tomllib
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ROOT / ".github/workflows/release-publish.yml"

# The post-publish check every package publish waits for.
GATE = "verify-spm-checksum"
FLUTTER_GATE = "verify-flutter-natives"
# Jobs after publish-release that may run without GATE, and why.
UNGATED = set()
# Parser guard: these publish packages, so the split below must find them.
PUBLISHERS = {
    "publish-crates", "publish-flutter", "publish-kotlin", "publish-npm",
    "publish-web-npm", "publish-observability-npm", "publish-swift-branch",
    "stage-rn-recovery",
}
# Status functions in a job's `if:` replace the implicit success() check,
# so any of them (even `success() || ...`) can run a job after a need failed.
BYPASS = re.compile(r"\b(?:always|cancelled|failure|success)\(\)")
# Turns a failed step or job into a success for everything after it.
IGNORE_FAILURE = re.compile(r"(?m)^\s*continue-on-error:")


def code(text):
    """Drop comment lines, so prose about a command never counts as one."""
    return "".join(line for line in text.splitlines(True) if not line.lstrip().startswith("#"))


def workflow_jobs(path=WORKFLOW):
    """Split the `jobs:` mapping into {job id: body} (CI's python has no YAML)."""
    body = path.read_text().split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([a-z0-9-]+):\n", body, flags=re.MULTILINE)
    return {job: code(text) for job, text in zip(parts[1::2], parts[2::2])}


def needs(job):
    match = re.search(r"^    needs:[ \t]*(.*)\n((?:      - .*\n)*)", job, re.MULTILINE)
    if not match:
        return set()
    if match.group(1).strip():
        return {name.strip() for name in match.group(1).strip("[] ").split(",")}
    return set(re.findall(r"^      - ([a-z0-9-]+)", match.group(2), re.MULTILINE))


def steps(job):
    return re.split(r"^      - ", job.split("\n    steps:\n", 1)[1], flags=re.MULTILINE)[1:]


def step_if(step):
    match = re.search(r"^        if: (.+)$", step, re.MULTILINE)
    return match and match.group(1).strip()


class PublishDependencyOrderTests(unittest.TestCase):
    def test_react_native_stages_after_kotlin_is_public(self):
        job = workflow_jobs()["publish-npm"]
        self.assertIn("verify-kotlin-maven", needs(job))
        publish_steps = steps(job)
        wait = next(
            i for i, step in enumerate(publish_steps)
            if "Wait for the Kotlin SDK on Maven Central" in step
        )
        stage = next(i for i, step in enumerate(publish_steps) if "scripts/stage-npm.sh" in step)
        self.assertLess(wait, stage)
        self.assertIn("maven.py verify --channel stable", publish_steps[wait])
        self.assertIn("--central", publish_steps[wait])
        self.assertIn('exit 1', publish_steps[wait])

    def test_maven_publication_separates_privileges_and_reuses_the_bundle(self):
        jobs = workflow_jobs()
        bundle = jobs["maven-bundle"]
        sign = jobs["maven-sign"]
        preserve = jobs["maven-preserve"]
        publish = jobs["publish-kotlin"]
        verify = jobs["verify-kotlin-maven"]
        # Gradle execution gets no signing or Central credentials.
        self.assertNotIn("environment:", bundle)
        for absent in ("GPG_", "OSSRH_", "ZZZ_"):
            self.assertNotIn(absent, bundle)
        self.assertIn("publishAllPublicationsToStagingRepository", bundle)
        self.assertIn("maven.py validate --channel stable", bundle)
        self.assertIn("xybrid-maven-v${VERSION}.zip", bundle)
        self.assertIn("gh release view", bundle)
        # Signing gets GPG secrets only, not the Central token.
        self.assertIn("GPG_PRIVATE_KEY", sign)
        self.assertIn("GPG_PASSPHRASE", sign)
        self.assertNotIn("OSSRH_", sign)
        self.assertIn("maven.py stage", sign)
        self.assertIn("--bundle-out", sign)
        self.assertIn("needs.maven-bundle.outputs.exists != 'true'", sign)
        # Preserve attaches without --clobber and has contents write only.
        self.assertIn("contents: write", preserve)
        self.assertIn("gh release upload", preserve)
        self.assertNotIn("--clobber", preserve)
        self.assertIn("needs.maven-bundle.outputs.exists != 'true'", preserve)
        # Publication gets the Central token only, never production GPG keys.
        self.assertIn("MAVEN_CENTRAL_USERNAME: ${{ secrets.OSSRH_USERNAME }}", publish)
        self.assertIn("MAVEN_CENTRAL_PASSWORD: ${{ secrets.OSSRH_PASSWORD }}", publish)
        self.assertNotIn("GPG_PRIVATE_KEY", publish)
        self.assertNotIn("GPG_PASSPHRASE", publish)
        self.assertIn("gh release download", publish)
        self.assertIn("maven.py validate --bundle --channel stable", publish)
        self.assertLess(
            publish.index("maven.py validate --bundle --channel stable"),
            publish.index("maven.py publish-central --version"),
        )
        self.assertIn('--bundle "$RUNNER_TEMP/bundle/xybrid-maven-v${VERSION}.zip"', publish)
        # Public verification needs publication and checks the real repository.
        self.assertIn("publish-kotlin", needs(verify))
        self.assertIn("maven.py verify --channel stable", verify)
        self.assertIn("--central --wait-minutes", verify)
        self.assertIn('--bundle "$RUNNER_TEMP/bundle/xybrid-maven-v${VERSION}.zip"', verify)
        self.assertNotIn("OSSRH_", verify)
        self.assertNotIn("GPG_PRIVATE_KEY", verify)
        # It runs the workflow's own maven.py, never code from the tag.
        self.assertIn("ref: ${{ github.workflow_sha }}", verify)
        self.assertIn("persist-credentials: false", verify)
        self.assertNotIn("ref: ${{ needs.publish-release.outputs.tag }}", verify)
        # npm staging depends on successful public verification.
        self.assertIn("verify-kotlin-maven", needs(jobs["publish-npm"]))
        # Signatures verify against the committed trusted keys, never against
        # a workflow artifact that expires or a key exported from the secret.
        self.assertTrue((ROOT / "tools/scripts/maven-signing-keys.asc").is_file())
        self.assertNotRegex(WORKFLOW.read_text(), r"maven-signing-key(?!s)")
        self.assertNotIn("maven.py public-key", WORKFLOW.read_text())
        for job, keys in (
            (publish, "--public-key tools/scripts/maven-signing-keys.asc"),
            (verify, "--public-key tools/scripts/maven-signing-keys.asc"),
            (jobs["publish-npm"], "--public-key ../../tools/scripts/maven-signing-keys.asc"),
        ):
            self.assertIn(keys, job)
        # The signer signs for the exact zip maven-bundle gated.
        self.assertIn("source_sha256: ${{ steps.gate.outputs.source_sha256 }}", bundle)
        self.assertIn("GATED_SHA256: ${{ needs.maven-bundle.outputs.source_sha256 }}", sign)
        self.assertIn('[ "$actual" != "$GATED_SHA256" ]', sign)
        # Nothing in a release needs the R2 repository, which is not live.
        self.assertNotRegex(WORKFLOW.read_text(), r"R2_MAVEN_|maven\.xybrid\.dev")
        # The preview workflow's R2 client is pinned, by version and hash.
        requirements = (ROOT / "tools/scripts/maven-requirements.txt").read_text(encoding="utf-8")
        self.assertRegex(requirements, r"(?m)^boto3==[0-9]+\.[0-9]+\.[0-9]+ \\\n    --hash=sha256:")

    def test_bundle_lookup_failure_never_reads_as_a_missing_bundle(self):
        check = next(step for step in steps(workflow_jobs()["maven-bundle"])
                     if step.startswith("name: Check for a preserved Maven bundle\n"))
        script = textwrap.dedent(check.split("        run: |\n", 1)[1])
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "gh"
            fake.write_text('#!/bin/sh\n[ "$GH_EXIT" = 0 ] || exit "$GH_EXIT"\nprintf "%b" "$GH_ASSETS"\n')
            fake.chmod(0o755)
            for assets, gh_exit, ok, exists in [
                ("xybrid-android-v1.0.0.zip\\nxybrid-maven-v1.0.0.zip\\n", "0", True, "true"),
                ("xybrid-android-v1.0.0.zip\\n", "0", True, "false"),
                ("", "0", True, "false"),
                ("xybrid-maven-v1.0.0.zip\\n", "1", False, None),
            ]:
                with self.subTest(assets=assets, gh_exit=gh_exit):
                    output = Path(directory) / "output"
                    output.write_text("")
                    result = subprocess.run(
                        ["bash", "-c", script], cwd=directory, capture_output=True, text=True,
                        env={"PATH": f"{directory}:/usr/bin:/bin", "TAG": "v1.0.0", "VERSION": "1.0.0",
                             "GITHUB_REPOSITORY": "xybrid-ai/xybrid", "GITHUB_OUTPUT": str(output),
                             "GH_ASSETS": assets, "GH_EXIT": gh_exit},
                    )
                    self.assertEqual(result.returncode == 0, ok, result.stdout + result.stderr)
                    recorded = output.read_text()
                    if exists is None:
                        self.assertNotIn("exists=", recorded)
                    else:
                        self.assertIn(f"exists={exists}\n", recorded)

    def test_preserve_reuses_a_bundle_another_run_attached(self):
        preserve = steps(workflow_jobs()["maven-preserve"])
        recheck = next(step for step in preserve if step.startswith("name: Check the release for a preserved bundle again\n"))
        upload = next(step for step in preserve if step.startswith("name: Attach the bundle without overwriting"))
        for step in preserve:
            if "download-artifact" in step or step is upload:
                self.assertIn("steps.recheck.outputs.present != 'true'", step_if(step))
        # gh fakes: `release view` prints GH_ASSETS (or GH_VIEW_AFTER once an
        # upload was tried); `release upload` exits GH_UPLOAD.
        fake_gh = (
            '#!/bin/sh\n'
            'if [ "$2" = upload ]; then touch "$STATE/uploaded"; exit "$GH_UPLOAD"; fi\n'
            'if [ -f "$STATE/uploaded" ]; then printf "%b" "$GH_VIEW_AFTER"; else printf "%b" "$GH_ASSETS"; fi\n'
        )
        def run(step, **env):
            script = textwrap.dedent(step.split("        run: |\n", 1)[1])
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory) / "gh").write_text(fake_gh)
                (Path(directory) / "gh").chmod(0o755)
                (Path(directory) / "bundle").mkdir()
                (Path(directory) / "bundle" / "xybrid-maven-v1.0.0.zip").write_bytes(b"zip")
                output = Path(directory) / "output"
                output.write_text("")
                result = subprocess.run(
                    ["bash", "-c", script], cwd=directory, capture_output=True, text=True,
                    env={"PATH": f"{directory}:/usr/bin:/bin", "TAG": "v1.0.0", "VERSION": "1.0.0",
                         "GITHUB_REPOSITORY": "xybrid-ai/xybrid", "GITHUB_OUTPUT": str(output),
                         "RUNNER_TEMP": directory, "STATE": directory, "GH_ASSETS": "", "GH_VIEW_AFTER": "",
                         "GH_UPLOAD": "0", **env},
                )
                return result, output.read_text()
        result, out = run(recheck, GH_ASSETS="xybrid-maven-v1.0.0.zip\\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("present=true\n", out)
        result, out = run(recheck, GH_ASSETS="xybrid-android-v1.0.0.zip\\n")
        self.assertIn("present=false\n", out)
        # Upload lost the race to another run: reuse its asset.
        result, _ = run(upload, GH_UPLOAD="1", GH_VIEW_AFTER="xybrid-maven-v1.0.0.zip\\n")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("reusing it", result.stdout)
        # Upload failed and no asset exists: the job fails.
        result, _ = run(upload, GH_UPLOAD="1")
        self.assertNotEqual(result.returncode, 0)

    def test_local_dependencies_publish_before_their_consumers(self):
        workflow = WORKFLOW.read_text()
        order = re.findall(r"^\s+publish_crate ([a-z0-9-]+)\s*$", workflow, re.MULTILINE)
        self.assertTrue(order, "release workflow has no crate publication steps")
        self.assertEqual(len(order), len(set(order)), "duplicate crate publication")

        workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())
        manifests = {}
        for member in workspace["workspace"]["members"]:
            for directory in ROOT.glob(member):
                path = directory / "Cargo.toml"
                manifest = tomllib.loads(path.read_text())
                manifests[manifest["package"]["name"]] = (path, manifest)

        for consumer in order:
            path, manifest = manifests[consumer]
            scopes = [manifest, *manifest.get("target", {}).values()]
            for scope in scopes:
                for kind in ("dependencies", "build-dependencies"):
                    for spec in scope.get(kind, {}).values():
                        if not isinstance(spec, dict) or "path" not in spec:
                            continue
                        dependency_path = path.parent / spec["path"] / "Cargo.toml"
                        dependency = tomllib.loads(dependency_path.read_text())
                        name = dependency["package"]["name"]
                        with self.subTest(consumer=consumer, dependency=name):
                            self.assertIn(name, order, f"publish {name} before {consumer}")
                            self.assertLess(order.index(name), order.index(consumer))


class ChecksumGateTests(unittest.TestCase):
    def setUp(self):
        self.jobs = workflow_jobs()

    def test_every_publisher_needs_the_checksum_gate(self):
        downstream = {job for job, body in self.jobs.items() if "publish-release" in needs(body)}
        self.assertLessEqual(PUBLISHERS | set(UNGATED), downstream)
        for job in sorted(downstream - {GATE, FLUTTER_GATE} - set(UNGATED)):
            with self.subTest(job=job):
                self.assertIn(GATE, needs(self.jobs[job]), f"{job} must need {GATE}")
                preamble = self.jobs[job].split("\n    steps:\n", 1)[0]
                self.assertNotRegex(preamble, BYPASS, f"{job} would run after {GATE} failed")
                self.assertNotRegex(preamble, IGNORE_FAILURE, f"{job} would hide its own failure")

    def test_the_gate_runs_on_every_path_a_publisher_does(self):
        # A skipped need skips the job that needs it, and publish-flutter runs
        # on the flutter_only re-dispatch that every other publisher skips.
        self.assertNotRegex(self.jobs[GATE], r"(?m)^    if:")

    def test_no_failure_in_the_checks_is_ignored(self):
        for job in (GATE, FLUTTER_GATE, "publish-release"):
            with self.subTest(job=job):
                self.assertNotRegex(self.jobs[job], IGNORE_FAILURE)

    def test_publish_release_checks_the_draft_zip_before_publishing(self):
        job = steps(self.jobs["publish-release"])
        publish = [i for i, step in enumerate(job) if re.search(r"gh release edit .*--draft=false", step)]
        check = [i for i, step in enumerate(job) if "sync-spm-checksum.sh --check" in step]
        self.assertEqual(len(publish), 1, "one step publishes the draft")
        self.assertEqual(len(check), 1, "one step checks the draft's zip")
        self.assertLess(check[0], publish[0], "check the zip before --draft=false")

        step = job[check[0]]
        self.assertIn(step_if(step), {None, step_if(job[publish[0]])},
                      "the check may only be skipped when the publish is")
        self.assertIn("XybridFFI-${TAG}.xcframework.zip", step)
        self.assertIn("pin-ios-checksum.sh --check", step)
        self.assertIn("gh release download", step)
        first_check = min(step.index("sync-spm-checksum.sh --check"),
                          step.index("pin-ios-checksum.sh --check"))
        # The draft's zip, judged by the pins the tag will carry (not master's).
        self.assertLess(step.index("gh release download"), first_check)
        merge = re.search(r"git checkout .*\"\$MERGE_SHA\"", step)
        self.assertIsNotNone(merge, "check out the merge commit before the --check scripts")
        self.assertLess(merge.start(), first_check)
        self.assertEqual(len(re.findall(r"\bgit (?:checkout|switch|reset|restore)\b", step)), 1,
                         "nothing may move the tree off the merge commit")
        # Both scripts run so both report; a failure in either must still fail.
        self.assertEqual(re.findall(r"\bok=true\b", step), ["ok=true"], "only the initial ok=true")
        self.assertLess(step.index("ok=true"), first_check)

    def test_each_recovery_path_says_how_to_resume_this_run(self):
        step = next(step for step in steps(self.jobs["publish-release"]) if "id: draft-xcframework" in step)
        script = textwrap.dedent(step.split("        run: |\n", 1)[1])
        # Run the workflow's own lines up to where it records the message.
        script, recorded, _ = script.partition('echo "next=${NEXT}" >> "$GITHUB_OUTPUT"')
        self.assertTrue(recorded, "the Flutter check reads this step's `next` output")
        # A re-run checks the draft against MERGE_SHA, so a re-cut must
        # rebuild it from MERGE_SHA, not from wherever master has moved since.
        recut = "git push origin abc123:refs/heads/release/v1.2.3"
        for branch_exists in (True, False):
            with self.subTest(branch_exists=branch_exists):
                # Stands in for `git ls-remote --exit-code`: 2 is "no such branch".
                probe = f"git() {{ return {0 if branch_exists else 2}; }}\n"
                result = subprocess.run(
                    ["bash", "-c", probe + script + 'printf "%s" "$NEXT"\n'],
                    capture_output=True, text=True,
                    env={"TAG": "v1.2.3", "GITHUB_RUN_ID": "42", "MERGE_SHA": "abc123"},
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(recut in result.stdout, not branch_exists)
                self.assertNotIn("origin/master:", result.stdout)
                # A re-cut that rebuilds the zip MERGE_SHA already pins pushes
                # no commit and opens no release PR: only a re-run resumes it.
                self.assertIn("gh run rerun 42 --failed", result.stdout)
                # Every path that waits on release-prep names the check that
                # says when its run has recreated the draft.
                self.assertIn("python3 tools/scripts/release_draft_check.py 1.2.3 passes", result.stdout)
                if not branch_exists:
                    self.assertIn("merge the Release v1.2.3 PR it opens instead", result.stdout)
                    # Updating that PR with master runs release-prep again; a
                    # merge before it recreates the draft publishes the old one.
                    self.assertIn("queue it only once python3 tools/scripts/release_draft_check.py", result.stdout)

    def test_publish_release_checks_the_flutter_assets_before_publishing(self):
        job = steps(self.jobs["publish-release"])
        xcframework = next(i for i, step in enumerate(job) if "sync-spm-checksum.sh --check" in step)
        flutter = next(i for i, step in enumerate(job)
                       if "verify-binaries" in step and '--dir "$DRAFT"' in step)
        publish = next(i for i, step in enumerate(job) if re.search(r"gh release edit .*--draft=false", step))
        self.assertLess(xcframework, flutter)
        self.assertLess(flutter, publish)
        step = job[flutter]
        self.assertIn(step_if(step), {None, step_if(job[publish])})
        self.assertIn('gh release download "$TAG"', step)
        self.assertIn('--pattern "xybrid-flutter-${TAG}*"', step)
        checkout = step.index('git checkout --quiet --detach "$MERGE_SHA"')
        digest = step.index('flutter_native_inputs.py "$MERGE_SHA"')
        verify = step.index("verify-binaries")
        self.assertLess(checkout, digest)
        self.assertLess(digest, verify)
        self.assertIn('--expect-native-inputs-digest "$DIGEST"', step)
        self.assertIn("exit 1", step[verify:])

    def test_release_metadata_accepts_only_commits_on_master(self):
        job = steps(self.jobs["publish-release"])
        self.assertIn("ref: master", job[0])
        self.assertIn("fetch-depth: 0", job[0])
        meta = next(step for step in job if "id: meta" in step)
        tag = meta.index('git rev-parse --verify --end-of-options "refs/tags/${TAG}^{commit}"')
        ancestor = meta.index('git merge-base --is-ancestor "$MERGE_SHA" HEAD')
        outputs = meta.index('echo "merge_sha=${MERGE_SHA}"')
        self.assertLess(tag, ancestor)
        self.assertLess(ancestor, outputs)
        self.assertIn("exit 1", meta[ancestor:outputs])

    def test_merge_path_takes_the_tag_from_the_merged_manifest(self):
        # Publishers check out this tag and run its code, so it must not be
        # the branch name's text (CodeQL actions/cache-poisoning).
        meta = next(step for step in steps(self.jobs["publish-release"]) if "id: meta" in step)
        self.assertNotIn('TAG="${HEAD_REF', meta)
        command = re.search(r'TAG="v\$\(git show "\$\{MERGE_SHA\}:Cargo\.toml" \|\s*(sed .+)\)"', meta)
        self.assertIsNotNone(command)
        manifest = (ROOT / "Cargo.toml").read_text()
        version = subprocess.run(
            ["bash", "-c", command.group(1)], input=manifest, capture_output=True, text=True, check=True,
        ).stdout.strip()
        self.assertEqual(version, tomllib.loads(manifest)["workspace"]["package"]["version"])
        self.assertIn('if [ "release/${TAG}" != "$HEAD_REF" ]; then', meta)

    def test_flutter_publisher_waits_for_anonymous_verification_on_the_tag(self):
        gate = self.jobs[FLUTTER_GATE]
        self.assertEqual(needs(gate), {"publish-release"})
        self.assertEqual(re.findall(r"(?m)^    if: (.+)$", gate), ["${{ !inputs.react_native_only }}"])
        self.assertIn("!inputs.react_native_only", self.jobs["publish-flutter"])
        self.assertIn("ref: ${{ github.workflow_sha }}", gate)
        self.assertIn("persist-credentials: false", gate)
        self.assertNotIn("ref: ${{ needs.publish-release.outputs.tag }}", gate)
        self.assertNotRegex(gate, r"\bgit (?:checkout|switch|reset|restore)\b")
        self.assertIn('git rev-parse --verify --end-of-options "refs/tags/${TAG}^{commit}"', gate)
        self.assertIn('archive "$MERGE_SHA" bindings/flutter/rust', gate)
        self.assertIn('flutter_native_inputs.py" "$MERGE_SHA"', gate)
        self.assertIn('verify-binaries --manifest-dir "$SNAPSHOT/bindings/flutter/rust"', gate)
        self.assertIn("--expect-native-inputs-digest", gate)
        self.assertNotIn("--dir", gate)
        self.assertNotIn("--target", gate)
        self.assertNotIn("GH_TOKEN", gate)
        self.assertNotIn("secrets.", gate)
        self.assertIn(FLUTTER_GATE, needs(self.jobs["publish-flutter"]))
        self.assertIn(FLUTTER_GATE, needs(self.jobs["dispatch-flutter-publish"]))


class SpeechReleaseTests(unittest.TestCase):
    def setUp(self):
        self.prep = workflow_jobs(WORKFLOW.with_name("release-prep.yml"))
        self.unity = workflow_jobs(WORKFLOW.with_name("build-unity.yml"))
        self.publish = workflow_jobs()

    def test_dry_run_summary_requires_the_cli_checks_despite_skipped_engine_builds(self):
        summary = self.prep["dryrun-summary"]
        checks = {"build-cli-linux", "build-cli-macos", "smoke-cli-windows"}
        self.assertEqual(needs(summary), checks | {"check-release-branch"})
        self.assertIn("build-cli-windows", needs(self.prep["smoke-cli-windows"]))
        condition = summary.split("    if: >-")[1].split("    needs:")[0]
        self.assertEqual({term.strip() for term in condition.split("&&")}, {
            "!cancelled()", "needs.check-release-branch.outputs.dry_run == 'true'",
            *(f"needs.{name}.result == 'success'" for name in checks),
        })

    def test_speech_uploads_expire_after_three_days(self):
        for name in ("build-android", "build-xcframework", "verify-ios-speech", "python-wheels",
                     "precompile-flutter-darwin", "precompile-flutter-linux",
                     "build-cli-macos", "build-cli-linux"):
            uploads = [s for s in steps(self.prep[name]) if "actions/upload-artifact@" in s]
            self.assertTrue(uploads, name)
            for upload in uploads:
                self.assertRegex(upload, r"(?m)^          retention-days: 3$", name)

    def test_only_the_two_trusted_builds_stage_slices(self):
        trusted = {"build-xcframework": "apple", "build-android": "elf"}
        for name, job in self.prep.items():
            if name not in trusted:
                self.assertNotRegex(job, "zzz-release|ZZZ_GITHUB_TOKEN|ZZZ_RELEASE_REPOSITORY|zzz-inputs")
                continue
            group = trusted[name]
            self.assertIn("environment: zzz-release", job)
            self.assertLess(job.index(f"zzz_release.py build {group}"), job.index("Delete the staged"))
            self.assertLess(job.index("Delete the staged"), job.index(f"zzz_release.py verify {group}"))
            self.assertLess(job.index(f"zzz_release.py verify {group}"), job.index("actions/upload-artifact"))
            self.assertIn(f"name: sdks-{group}", job)
            self.assertNotRegex(job, IGNORE_FAILURE)
        for job in self.unity.values():
            self.assertNotRegex(job, "zzz-release|ZZZ_GITHUB_TOKEN|ZZZ_RELEASE_REPOSITORY|zzz-inputs")

    def test_draft_requires_the_installed_packages_and_only_final_assets(self):
        draft = self.prep["create-draft-release"]
        for job in ("verify-ios-speech", "unity-natives", "python-wheels", "verify-flutter-natives",
                    "build-cli-macos", "build-cli-linux"):
            self.assertIn(job, needs(draft))
            self.assertNotRegex(self.prep[job], IGNORE_FAILURE)
        pattern = re.search(r'pattern: "\{([^}]+)\}"', draft).group(1)
        self.assertEqual(set(pattern.split(",")), {
            "android-libs", "xcframework", "cli-*", "flutter-natives-*", "web-npm",
            "observability-npm", "react-native-npm", "unity-native-bundles", "python-wheels-*",
        })
        create = next(step for step in steps(draft) if "gh release create" in step)
        for marker in ('"xybrid-react-native-${TAG#v}.tgz"{,.sha256}', "xybrid-unity-natives-",
                       "missing or ambiguous Python"):
            self.assertLess(create.index(marker), create.index("gh release delete"))
        self.assertNotIn("dispatch-unity-natives", self.publish)

    def test_release_notes_identify_speech_in_each_new_package(self):
        draft = self.prep["create-draft-release"]
        for name in ("Flutter", "Unity", "CLI", "Python"):
            section = draft.split(f'echo "**{name}**"', 1)[1].split('echo "**', 1)[0]
            self.assertIn("Phonon", section, name)
            self.assertIn("Kitten TTS 2", section, name)
            if name == "Python":
                self.assertIn("macOS 14+", section)
                self.assertIn("glibc 2.28+", section)

    def test_linux_and_windows_cli_ship_onnx_runtime(self):
        draft = self.prep["create-draft-release"]
        self.assertIn("windows-x86_64.exe}{,.NOTICE}", draft)
        self.assertIn('xybrid-"$TAG"-{linux-x86_64.libonnxruntime.so,windows-x86_64.onnxruntime.dll}', draft)
        linux, windows = self.prep["build-cli-linux"], self.prep["build-cli-windows"]
        for job, runtime in ((linux, '"$BIN.libonnxruntime.so"'), (windows, '"$RUNTIME"')):
            stage = next(step for step in steps(job) if "stage_unity_desktop_ort.py" in step)
            # A dry run builds both too, and cli-notice rewrites the notice.
            self.assertNotIn("        if:", stage)
            self.assertIn(runtime, stage)
            self.assertIn("zzz_release.py append-ort-notice", stage)
            self.assertLess(job.index(stage), job.index("actions/attest-build-provenance"))
        self.assertLess(linux.index("zzz_release.py cli-notice"), linux.index("append-ort-notice"))
        self.assertLess(linux.index("strip "), linux.index("check_cli_onnx.py"))
        self.assertIn("check_cli_onnx.py", self.prep["smoke-cli-windows"])

    @unittest.skipUnless(shutil.which("pwsh"), "PowerShell required to run the Windows installer")
    def test_windows_installer_handles_failed_replacements_and_cleanup(self):
        # Omit one staged file to fail its move on any host, even without Windows file locks.
        installer = (ROOT / "install.ps1").read_text()
        download = installer[installer.index("# --- Download ---"):installer.index("# --- Add to PATH ---")]
        script = textwrap.dedent("""\
            $ErrorActionPreference = 'Stop'
            $Repo = 'xybrid-ai/xybrid'
            $BinaryName = 'xybrid'
            $Platform = 'windows-x86_64'
            $Version = 'v1.0.0'
            function Invoke-WebRequest($Uri, $OutFile, [switch]$UseBasicParsing) {
                if ([IO.Path]::GetFileName($OutFile) -ne $env:FAIL_STEP) {
                    [IO.File]::WriteAllText($OutFile, "new $(Split-Path -Leaf $Uri)")
                }
            }
            if ($env:FAIL_STEP -eq 'cleanup') {
                function Remove-Item {
                    [CmdletBinding()]
                    param($LiteralPath, [switch]$Recurse, [switch]$Force)
                    Write-Error 'previous.exe is still running'
                }
            }
        """) + download + "\nWrite-Host 'Installation continued'"
        new = {"xybrid.exe": "new xybrid-v1.0.0-windows-x86_64.exe",
               "xybrid.NOTICE": "new xybrid-v1.0.0-windows-x86_64.exe.NOTICE",
               "onnxruntime.dll": "new xybrid-v1.0.0-windows-x86_64.onnxruntime.dll"}
        old = {"xybrid.exe": "old exe", "xybrid.NOTICE": "old notice", "onnxruntime.dll": "old runtime"}
        before_onnx = {name: old[name] for name in ("xybrid.exe", "xybrid.NOTICE")}
        for original, fail in (
            (old, "cleanup"), (old, "xybrid.exe"), (old, "xybrid.NOTICE"), (old, "onnxruntime.dll"),
            (before_onnx, "onnxruntime.dll"), (before_onnx, ""),
            ({"xybrid.exe": "old exe"}, "xybrid.exe"), ({}, "xybrid.exe"), ({}, "onnxruntime.dll"), (old, ""),
        ):
            with self.subTest(original=original, fail=fail), tempfile.TemporaryDirectory() as tmp:
                profile = Path(tmp) / "test profile"
                dest = profile / ".xybrid/bin"
                dest.mkdir(parents=True)
                for name, content in original.items():
                    (dest / name).write_text(content)
                result = subprocess.run(
                    ["pwsh", "-NoProfile", "-NonInteractive", "-Command", script],
                    env={**os.environ, "USERPROFILE": str(profile), "FAIL_STEP": fail},
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode != 0, fail in new, result.stderr)
                expected = original if fail in new else new
                self.assertEqual({p.name: p.read_text() for p in dest.iterdir() if p.is_file()}, expected)
                staging = [p for p in dest.iterdir() if p.is_dir()]
                if fail == "cleanup":
                    self.assertEqual((staging[0] / "previous-xybrid.exe").read_text(), "old exe")
                else:
                    self.assertEqual(staging, [])

    def test_published_android_smoke_checks_the_minified_apk_before_running_it(self):
        published = workflow_jobs(WORKFLOW.with_name("verify-react-native-published.yml"))
        android = published["consumer-smoke-android"]
        self.assertIn("ORG_GRADLE_PROJECT_reactNativeArchitectures: x86_64,arm64-v8a", android)
        self.assertIn("-Pandroid.enableMinifyInReleaseBuilds=true", android)
        assemble = android.index(":app:assembleRelease")
        emulator = android.index("rn_consumer_smoke/run_android.py")
        for check in ('check-notices "$apk" assets/xybrid/zzz/', 'verify_android_api_level.py --api 29 "$arm"',
                      'check-binary --android-arm64 "$arm"',
                      'check-binary --without-speech "$output/lib/x86_64/libxybrid_bolt.so"'):
            self.assertLess(assemble, android.index(check))
            self.assertLess(android.index(check), emulator)

    def test_windows_cli_and_flutter_stay_speech_free(self):
        for job, path in (
            (self.prep["precompile-flutter-windows"], "$DLL"),
            (self.prep["build-cli-windows"], "$EXE"),
        ):
            self.assertIn(f'zzz_release.py check-binary --without-speech "{path}"', job)
            self.assertNotIn("--//:tts_zzz=true", job)

    @unittest.skipUnless(shutil.which("zip") and shutil.which("unzip") and shutil.which("shasum"),
                         "Unity bundle packaging requires zip, unzip and shasum")
    def test_unity_bundles_include_onnxruntime_notices_even_without_speech(self):
        job = self.unity["package-unity"]
        step = next(s for s in steps(job) if "Package Unity native resolver bundles" in s)
        script = textwrap.dedent(step.split("        run: |\n", 1)[1])
        script = script.replace("${{ steps.version.outputs.version }}", "1.2.3")
        source = Path("bindings/kotlin/src/main/assets/xybrid/onnxruntime")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT / source, root / source)
            plugins = root / "bindings/unity/Runtime/Plugins"
            for name in ("Windows/xybrid_bolt.dll", "Linux/libxybrid_bolt.so", "macOS/libxybrid_bolt.dylib",
                         "iOS/libxybrid_bolt.a", "Android/arm64-v8a/libxybrid_bolt.so"):
                (plugins / name).parent.mkdir(parents=True)
                (plugins / name).write_bytes(b"plugin")
            result = subprocess.run(["bash", "-c", script], cwd=root, text=True, capture_output=True,
                                    env={**os.environ, "GITHUB_WORKSPACE": directory, "RELEASE_TAG": ""})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            for platform in ("Windows", "Linux", "macOS", "iOS", "Android"):
                with zipfile.ZipFile(root / "dist" / f"xybrid-unity-native-{platform.lower()}-v1.2.3.zip") as bundle:
                    for name in ("LICENSE", "ThirdPartyNotices.txt"):
                        self.assertEqual(bundle.read(f"{platform}/Notices/onnxruntime/{name}"),
                                         (ROOT / source / name).read_bytes())

    def test_unity_windows_release_requires_the_packaged_dll_on_a_native_runner(self):
        trusted = self.prep["build-android"]
        self.assertEqual(trusted.count("x86_64-pc-windows-msvc; do"), 2)
        order = [trusted.index(text) for text in (
            "zzz_release.py build windows", "Delete the staged", "--require-hashes -r tools/scripts/pefile-requirements.txt",
            "zzz_release.py verify windows",
            "name: unity-windows-bolt", "/sdks-windows/bolt/x86_64-pc-windows-msvc/xybrid_bolt.dll")]
        self.assertEqual(order, sorted(order))
        build = self.unity["build-unity-windows"]
        self.assertIn("if: inputs.release_tag == ''", next(s for s in steps(build) if "bazelisk build" in s))
        self.assertIn("if: inputs.release_tag != ''", next(s for s in steps(build) if "name: unity-windows-bolt" in s))
        self.assertLess(build.index("--require-hashes -r tools/scripts/pefile-requirements.txt"),
                        build.index('check-binary "$PLUGINS/xybrid_bolt.dll"'))
        self.assertIn('check-binary --without-speech "$PLUGINS/xybrid_bolt.dll"', build)
        self.assertNotIn('"$KEY" != windows', self.unity["package-unity"])
        smoke = self.unity["windows-speech"]
        self.assertEqual(needs(smoke), {"package-unity"})
        self.assertIn("if: inputs.release_tag != ''", smoke)
        self.assertIn("runs-on: windows-2025", smoke)
        self.assertIn("name: unity-native-bundles", smoke)
        self.assertIn("xybrid-unity-native-windows-$env:RELEASE_TAG.zip", smoke)
        self.assertIn('test-unity-windows-speech.ps1 -PluginDir "$env:RUNNER_TEMP/consumer/Windows"', smoke)
        self.assertNotRegex(smoke, IGNORE_FAILURE)

    def test_installed_desktop_checks_consume_the_linked_release_binaries(self):
        wheel = self.prep["python-wheels"]
        self.assertIn("unity-natives", needs(wheel))
        self.assertIn('stage_unity_desktop_ort.py linux "$RUNNER_TEMP/Linux" --with-notices', wheel)
        self.assertIn("model: cifar10-resnet", wheel)
        self.assertIn("for minor in 10 11 12 13 14", wheel)
        self.assertIn("manylinux_2_28_x86_64", self.prep["create-draft-release"])
        onnx = wheel.index('env -u ORT_DYLIB_PATH "$envdir/bin/python" -I bindings/python/tests/installed_onnx.py')
        self.assertLess(wheel.index("pip install --no-deps wheels/"), onnx)
        self.assertLess(onnx, wheel.index('python" -I tools/scripts/check_speech.py'))
        self.assertIn("zzz_release.py check-notices", self.unity["package-unity"])
        self.assertIn("dotnet run --project tools/unity-bolt-compile-check", self.unity["package-unity"])
        self.assertIn("-- --speech", self.unity["package-unity"])
        for job in ("build-cli-linux", "build-cli-macos"):
            cli = self.prep[job]
            self.assertLess(cli.index("zzz_release.py cli-notice"), cli.index("check_speech.py --cli"))
            self.assertLess(cli.index("check_speech.py --cli"), cli.index("actions/upload-artifact"))
        mac = self.prep["build-cli-macos"]
        ort = mac.index('zzz_release.py append-ort-notice "$BIN.NOTICE"')
        self.assertLess(mac.index("zzz_release.py cli-notice"), ort)
        self.assertLess(ort, mac.index("actions/upload-artifact"))
        self.assertIn("XYBRID_SPEECH_ANDROID_ZIP", self.prep["verify-flutter-natives"])
        flutter = self.publish["publish-flutter"]
        self.assertLess(flutter.index("zzz_release.py flutter-notices"), flutter.index("dart pub publish"))
        self.assertIn("bindings/flutter/NOTICES", flutter)

    def test_staging_compares_the_whole_ios_tested_archive_with_the_tag(self):
        candidate = self.prep["verify-ios-speech"]
        ordered = ["pin-ios-checksum.sh", "test-speech.sh", "test-candidate-ios.sh", "name: react-native-npm"]
        positions = [candidate.index(needle) for needle in ordered]
        self.assertEqual(positions, sorted(positions))
        script = (ROOT / "bindings/react-native/scripts/test-candidate-ios.sh").read_text()
        ordered = ["npm pack --pack-destination", 'shasum -a 256 "$(basename "$archive")" >',
                   'node scripts/check-pack.mjs "$archive"',
                   'npm install --no-save --no-audit --no-fund "$archive"', "pod install",
                   "test-consumer-ios.sh", "shasum -a 256 -c", 'mv "$archive"']
        positions = [script.index(needle) for needle in ordered]
        self.assertEqual(positions, sorted(positions))
        publish = self.publish["publish-npm"]
        self.assertIn("verify-kotlin-maven", needs(publish))
        self.assertIn("ref: ${{ needs.publish-release.outputs.tag }}", publish)
        archive = '"$RUNNER_TEMP/xybrid-react-native-$VERSION.tgz"'
        self.assertIn('gh release download "$TAG" --pattern "$archive" --pattern "$archive.sha256"', publish)
        check = publish.index("node scripts/check-pack.mjs " + archive)
        self.assertLess(publish.index('test "$(sha256sum "$archive")" = "$(cat "$archive.sha256")"'), check)
        compare = publish.index("python3 ../../tools/scripts/verify_rn_tarball.py " + archive)
        self.assertLess(check, compare)
        self.assertLess(compare, publish.index("run: scripts/stage-npm.sh"))
        self.assertNotIn("npm pack ", publish)

    def test_recovery_cannot_publish_drafts_or_other_packages(self):
        meta = next(s for s in steps(self.publish["publish-release"]) if "id: meta" in s)
        check = textwrap.dedent(meta.split("        run: |\n", 1)[1])
        check = check[check.index('if [[ "$RN_ONLY"'):check.index('echo "tag=')]
        env = dict(RN_ONLY="true", TAG="v0.25.1", GITHUB_REF="refs/heads/master",
                   ALREADY_PUBLISHED="true", FLUTTER_ONLY="false", NPM_ENABLED="true")
        for override in ({}, {"TAG": "v0.24.0"}, {"GITHUB_REF": "refs/heads/work"},
                         {"ALREADY_PUBLISHED": "false"}, {"NPM_ENABLED": "false"},
                         {"FLUTTER_ONLY": "true"}):
            with self.subTest(override=override):
                result = subprocess.run(
                    ["bash", "-ec", 'gh() { echo v0.25.1; }\n' + check],
                    env={**env, **override}, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, int(bool(override)), result.stderr)
        for name in PUBLISHERS - {"stage-rn-recovery"} | {"maven-bundle", "maven-sign", "maven-preserve"}:
            self.assertIn("!inputs.react_native_only", self.publish[name].split("    steps:")[0], name)
        consumer = self.publish["verify-rn-recovery"]
        self.assertIn("if: inputs.react_native_only", consumer)
        # Reject a moved tag before running any code from the checkout.
        checkout, pin = steps(consumer)[:2]
        self.assertIn("ref: ${{ needs.publish-release.outputs.tag }}", checkout)
        self.assertIn("MERGE_SHA: ${{ needs.publish-release.outputs.merge_sha }}", pin)
        self.assertIn('run: test "$(git rev-parse HEAD)" = "$MERGE_SHA"', pin)
        self.assertIsNone(step_if(pin))
        self.assertNotRegex(pin, IGNORE_FAILURE)
        self.assertIn("git cat-file -e HEAD:bindings/react-native/scripts/test-candidate-ios.sh", consumer)
        self.assertIn("XYBRID_RN_ARCHIVE_DIR=", consumer)
        self.assertNotIn("secrets.NPM", consumer)
        self.assertLess(consumer.index('test-candidate-ios.sh "$sim"'), consumer.index("actions/upload-artifact"))
        stage = self.publish["stage-rn-recovery"]
        self.assertIn("verify-rn-recovery", needs(stage))
        ordered = [
            "maven.py validate --bundle", '--commit "$MERGE_SHA"',
            "maven.py verify --channel stable", '--central --wait-minutes 10 --bundle "$bundle"',
            'sha256sum "$archive"', 'git checkout --detach "$MERGE_SHA"',
            'git restore --source="$GITHUB_WORKFLOW_SHA" -- tools/scripts/verify_rn_tarball.py',
            "cd bindings/react-native && npm ci",
            'node bindings/react-native/scripts/check-pack.mjs "$RUNNER_TEMP/$archive"',
            'python3 tools/scripts/verify_rn_tarball.py "$RUNNER_TEMP/$archive"',
            "run: scripts/stage-npm.sh",
        ]
        positions = [stage.index(needle) for needle in ordered]
        self.assertEqual(positions, sorted(positions))
        for job in (stage, self.publish["publish-npm"]):
            self.assertIn("id-token: write", job)
            auth = [s for s in steps(job) if "NODE_AUTH_TOKEN" in s]
            self.assertEqual(len(auth), 1)
            self.assertIn("secrets.NPM_REACT_NATIVE_TOKEN || secrets.NPM_TOKEN", auth[0])
            self.assertIn("run: scripts/stage-npm.sh", auth[0])

    @unittest.skipUnless(shutil.which("node"), "Node.js required to test npm staging")
    def test_npm_retries_stage_the_checked_archive_or_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "scripts/stage-npm.sh"
            script.parent.mkdir()
            shutil.copy(ROOT / "bindings/react-native/scripts/stage-npm.sh", script)
            npm = root / "npm"
            npm.write_text("""#!/bin/bash
set -eu
if [[ "$1" == view ]]; then
  test -z "$NODE_AUTH_TOKEN"
  echo "$VERSIONS"
  exit "$VIEW_STATUS"
fi
echo "$@" > "$RUNNER_TEMP/attempt"
exit "$STAGE_STATUS"
""")
            npm.chmod(0o755)
            for version, published, lookup, stage in [
                ("1.2.3", False, 0, 0), ("1.2.3-rc1", False, 0, 0),
                ("1.2.3", True, 0, 0), ("1.2.3", False, 1, 0), ("1.2.3", False, 0, 1),
            ]:
                with self.subTest(version=version, published=published, lookup=lookup, stage=stage):
                    (root / "package.json").write_text('{"version": "%s"}' % version)
                    archive = root / f"xybrid-react-native-{version}.tgz"
                    archive.write_bytes(b"tested package")
                    attempt = root / "attempt"
                    summary = root / "summary"
                    attempt.unlink(missing_ok=True)
                    summary.unlink(missing_ok=True)
                    result = subprocess.run(
                        [script], capture_output=True, text=True,
                        env=dict(PATH=f"{root}:{os.environ['PATH']}", HOME=str(Path.home()),
                                 RUNNER_TEMP=tmp, VERSION=version,
                                 NODE_AUTH_TOKEN="unused", GITHUB_STEP_SUMMARY=str(summary),
                                 VERSIONS='["1.2.3"]' if published else '["1.2.30"]',
                                 VIEW_STATUS=str(lookup), STAGE_STATUS=str(stage)),
                    )
                    self.assertEqual(result.returncode, lookup or stage, result.stderr)
                    self.assertEqual(attempt.exists(), not published and not lookup)
                    if attempt.exists():
                        tag = "next" if "-" in version else "latest"
                        self.assertEqual(attempt.read_text().strip(),
                                         f"stage publish {archive} --ignore-scripts --provenance --access public --tag {tag}")
                    if stage:
                        self.assertIn("E401", result.stdout)
                    self.assertEqual(summary.exists(), not result.returncode)


class ObservabilityReleaseTests(unittest.TestCase):
    def setUp(self):
        self.jobs = workflow_jobs()
        self.prep = (ROOT / ".github/workflows/release-prep.yml").read_text()

    def test_routine_pr_ci_runs_package_regressions_before_wasm_build(self):
        workflow = (ROOT / ".github/workflows/ci.yml").read_text()
        web = workflow.split("  web:\n", 1)[1].split("\n  # All checks passed", 1)[0]
        self.assertIn("run: pnpm test:release", web)
        self.assertLess(web.index("run: pnpm test:release"), web.index("run: pnpm build"))
        observability = workflow.split("  observability:\n", 1)[1].split("\n  web:\n", 1)[0]
        self.assertIn("pnpm pack:release", observability)
        self.assertNotRegex(observability, r"(?m)^\s+pnpm build$")

    def test_observability_crate_readme_is_packaged(self):
        directory = ROOT / "crates/xybrid-observability"
        manifest = tomllib.loads((directory / "Cargo.toml").read_text())
        self.assertTrue((directory / manifest["package"]["readme"]).is_file())
        self.assertIn("README.md", manifest["package"]["include"])

    def test_prep_gates_draft_on_both_validated_checksummed_archives(self):
        build = self.prep.split("  build-web:\n", 1)[1].split("\n  # ====", 1)[0]
        self.assertIn("working-directory: bindings/observability-js", build)
        self.assertIn("pnpm pack:release", build)
        self.assertIn("XYBRID_OBSERVABILITY_ARCHIVE:", build)
        self.assertIn("name: observability-npm", build)
        self.assertIn('sha256sum "xybrid-observability-${VERSION}.tgz"', build)
        self.assertIn('sha256sum "xybrid-web-${VERSION}.tgz"', build)
        self.assertLess(build.index("Test and pack the Observability SDK"),
                        build.index("Pack and verify the Web SDK"))
        draft = self.prep.split("  create-draft-release:\n", 1)[1].split("\n  # ====", 1)[0]
        self.assertIn("build-web", needs(draft))
        self.assertIn("artifacts/*", draft)

    def test_publishers_validate_then_stage_original_release_archives(self):
        for name in ("observability", "web"):
            job = self.jobs[f"publish-{name}-npm"]
            with self.subTest(package=name):
                archive = f'xybrid-{name}-${{VERSION}}.tgz'
                self.assertIn("gh release download", job)
                self.assertIn(f'sha256sum --check "{archive}.sha256"', job)
                self.assertIn("node scripts/check-pack.mjs", job)
                stage = re.search(r"npm stage publish ([^\n]+)\n([^\n]+)", job)
                self.assertIsNotNone(stage)
                self.assertIn(archive, stage.group(1))
                self.assertIn("--ignore-scripts --provenance --access public", stage.group(2))
                self.assertLess(job.index("sha256sum --check"), job.index("node scripts/check-pack.mjs"))
                self.assertLess(job.index("node scripts/check-pack.mjs"), stage.start())
                self.assertIn(f'npm view "@xybrid/{name}@${{VERSION}}"', job)
                self.assertNotIn("pnpm build", job)
                self.assertIn('case "$VERSION" in *-*) DIST_TAG=next ;; esac', job)

    def test_web_staging_waits_for_public_observability(self):
        dependency = self.jobs["publish-observability-npm"]
        web = self.jobs["publish-web-npm"]
        self.assertIn("vars.NPM_WEB_PUBLISH_ENABLED == 'true'", dependency)
        self.assertIn("publish-observability-npm", needs(web))
        self.assertIn('npm view "@xybrid/observability@${VERSION}" version', web)
        self.assertIn('if [ "$dependency_ready" != true ]; then', web)
        self.assertLess(web.index('if [ "$dependency_ready" != true ]; then'),
                        web.index("npm stage publish"))
        self.assertIn('xybrid-observability-${VERSION}.tgz"', web)


if __name__ == "__main__":
    unittest.main()
