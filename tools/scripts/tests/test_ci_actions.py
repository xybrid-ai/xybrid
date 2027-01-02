"""The shared CI setup actions stay the one definition, and Dependabot sees them.

.github/actions/ holds the composite actions ci.yml's jobs are built from
(setup-rust, install-boltffi, free-disk-space, ...). These tests keep four
things true that nothing else would catch:

  * Dependabot's github-actions entry lists every action directory: "/" scans
    only .github/workflows/, so an unlisted action keeps stale pins forever.
  * The workflows that use the shared actions do not grow inline copies again.
  * install-boltffi installs the boltffi CLI the generators pin and Cargo.lock
    resolves; a skew mis-generates the bindings.
  * Every job that fetches a registry-hosted model may mint the registry
    traffic token (`id-token: write`), so its requests are labelled as this
    repository's CI rather than counted as an unknown caller.

It also pins the Android consumer jobs' Gradle dependency cache and the init
script that resolves their Maven Central modules from Google's mirror, which
keep Central's rate limit away from their builds.
"""

import json
import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ACTIONS = REPO / ".github" / "actions"
WORKFLOWS = REPO / ".github" / "workflows"
MIRROR_FLAG = '--init-script "$GITHUB_WORKSPACE/bindings/kotlin/consumer-smoke/maven-central-mirror.init.gradle.kts"'

# Workflows whose Rust toolchain, cargo cache, boltffi install and disk cleanup
# come from the shared actions. Release and zzz workflows keep their own copies,
# whose text their tests pin.
SHARED_SETUP_WORKFLOWS = (
    "ci.yml",
    "bazel.yml",
    "build-android.yml",
    "unity-editor.yml",
    "test-choice-conformance.yml",
    "test-decision-conformance.yml",
)

INLINE_COPIES = {
    "dtolnay/rust-toolchain": "use ./.github/actions/setup-rust",
    "Swatinem/rust-cache": "use ./.github/actions/setup-rust",
    "cargo install boltffi_cli": "use ./.github/actions/install-boltffi",
    "sudo rm -rf /usr/share/dotnet": "use ./.github/actions/free-disk-space",
}

BOLTFFI_PINS = {
    "tools/scripts/gen_python_bolt.py": r'^PINNED_BOLTFFI = "([^"]+)"$',
    "tools/scripts/gen_kotlin_bolt.py": r'^PINNED_BOLTFFI = "([^"]+)"$',
    "tools/scripts/gen_unity_bolt_csharp.py": r'^PINNED_BOLTFFI = "([^"]+)"$',
    "bindings/apple/scripts/gen-bolt-bindings.sh": r'^PINNED_BOLTFFI="([^"]+)"$',
}


def action_dirs() -> list:
    return sorted(path.parent.name for path in ACTIONS.glob("*/action.yml"))


def dependabot_action_dirs() -> list:
    text = (REPO / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    entry = re.search(r"- package-ecosystem: github-actions\n((?:    .*\n|\s*#.*\n|\n)*)", text)
    if entry is None:
        raise AssertionError("dependabot.yml has no github-actions entry")
    listed = re.search(r"^    directories:\n((?:      - .*\n)+)", entry[1], re.M)
    if listed is None:
        raise AssertionError("the github-actions entry must use `directories:`, one per action")
    return re.findall(r'^      - "([^"]+)"$', listed[1], re.M)


class SharedActionTests(unittest.TestCase):
    def test_dependabot_updates_every_action_directory(self):
        listed = dependabot_action_dirs()
        self.assertIn("/", listed, "keep '/' so the workflows are still scanned")
        expected = [f"/.github/actions/{name}" for name in action_dirs()]
        self.assertEqual(sorted(entry for entry in listed if entry != "/"), expected)

    def test_shared_setup_workflows_have_no_inline_copies(self):
        for workflow in SHARED_SETUP_WORKFLOWS:
            text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
            for needle, fix in INLINE_COPIES.items():
                with self.subTest(workflow=workflow, copy=needle):
                    self.assertNotIn(needle, text, f"{workflow}: {fix}")

    def test_every_action_step_that_runs_a_script_names_its_shell(self):
        # A composite action's `run:` step fails at startup without `shell:`.
        for name in action_dirs():
            text = (ACTIONS / name / "action.yml").read_text(encoding="utf-8")
            steps = re.split(r"(?m)^    - ", text)[1:]
            for step in steps:
                if re.search(r"(?m)^      run:", step):
                    with self.subTest(action=name, step=step.splitlines()[0]):
                        self.assertRegex(step, r"(?m)^      shell: ")

    def test_install_boltffi_matches_the_generators_and_cargo_lock(self):
        action = (ACTIONS / "install-boltffi" / "action.yml").read_text(encoding="utf-8")
        default = re.search(r"^  version:\n(?:    .*\n)*?    default: '([^']+)'$", action, re.M)
        self.assertIsNotNone(default, "install-boltffi must default its version")
        version = default[1]
        for path, pattern in BOLTFFI_PINS.items():
            with self.subTest(pin=path):
                pin = re.search(pattern, (REPO / path).read_text(encoding="utf-8"), re.M)
                self.assertIsNotNone(pin, f"{path} no longer pins boltffi")
                self.assertEqual(pin[1], version)
        lock = (REPO / "Cargo.lock").read_text(encoding="utf-8")
        crate = re.search(r'^name = "boltffi"\nversion = "([^"]+)"$', lock, re.M)
        self.assertIsNotNone(crate, "Cargo.lock no longer resolves the boltffi crate")
        self.assertEqual(crate[1], version, "the boltffi CLI must match the runtime crate")

    def test_install_boltffi_replaces_a_binary_from_the_rust_cache(self):
        action = (ACTIONS / "install-boltffi" / "action.yml").read_text(encoding="utf-8")
        self.assertIn(
            'run: cargo install boltffi_cli --version "$BOLTFFI_VERSION" --locked --force', action
        )

    def test_flutter_codegen_replaces_a_binary_from_the_rust_cache(self):
        workflow = (WORKFLOWS / "build-flutter.yml").read_text(encoding="utf-8")
        self.assertIn(
            "run: cargo install flutter_rust_bridge_codegen@${{ env.FRB_VERSION }} --force", workflow
        )

    def test_setup_rust_saves_the_cache_only_on_master(self):
        action = (ACTIONS / "setup-rust" / "action.yml").read_text(encoding="utf-8")
        self.assertIn("save-if: ${{ github.ref == 'refs/heads/master' }}", action)

    def test_android_consumer_jobs_resolve_from_their_master_cache(self):
        # Maven Central's 429s failed these jobs' Gradle resolution. Each
        # restores its own dependency cache before its first Gradle call and
        # saves it, from master only, after its last.
        body = (WORKFLOWS / "build-android.yml").read_text(encoding="utf-8").split("\njobs:\n", 1)[1]
        parts = re.split(r"^  ([a-z0-9-]+):\n", body, flags=re.MULTILINE)
        jobs = dict(zip(parts[1::2], parts[2::2]))
        gradle_jobs = [job for job, text in jobs.items() if "consumer-smoke" in text and "gradlew" in text]
        self.assertEqual(sorted(gradle_jobs), ["dlopen-gate", "observability-scenario"])
        for job in gradle_jobs:
            with self.subTest(job=job):
                steps = re.split(r"^      - ", jobs[job].split("\n    steps:\n", 1)[1], flags=re.MULTILINE)[1:]
                steps = ["".join(line for line in step.splitlines(True) if not line.lstrip().startswith("#"))
                         for step in steps]
                gradle = [i for i, step in enumerate(steps) if "gradlew" in step]
                restore = [i for i, step in enumerate(steps) if "actions/cache/restore@" in step]
                save = [i for i, step in enumerate(steps) if "actions/cache/save@" in step]
                self.assertEqual(len(restore), 1, "one restore step")
                self.assertEqual(len(save), 1, "one save step")
                self.assertLess(restore[0], gradle[0], "restore before the first Gradle call")
                self.assertGreater(save[0], gradle[-1], "save after the last Gradle call")
                restore, save = steps[restore[0]], steps[save[0]]
                self.assertIn("id: consumer-gradle\n", restore)
                self.assertIn("path: ~/.gradle/caches/modules-2\n", restore)
                # Its own key: the two jobs resolve different sets, and the
                # first save under a shared key would win.
                self.assertIn(f"key: consumer-gradle-${{{{ runner.os }}}}-{job}-${{{{ hashFiles(", restore)
                self.assertIn(f"restore-keys: consumer-gradle-${{{{ runner.os }}}}-{job}-\n", restore)
                self.assertIn("'bindings/kotlin/consumer-smoke/**/*.gradle.kts'", restore)
                self.assertIn("'bindings/kotlin/gradle/wrapper/gradle-wrapper.properties'", restore)
                self.assertIn("if: github.ref == 'refs/heads/master' && "
                              "steps.consumer-gradle.outputs.cache-hit != 'true'\n", save)
                self.assertIn("path: ~/.gradle/caches/modules-2\n", save)
                self.assertIn("key: ${{ steps.consumer-gradle.outputs.cache-primary-key }}\n", save)
                # A cold or evicted cache resolves from Google's mirror of
                # Maven Central. The path is absolute: Gradle resolves a
                # relative one against -p's directory.
                for i in gradle:
                    self.assertEqual(steps[i].count("gradlew"), steps[i].count(MIRROR_FLAG),
                                     f"every Gradle call in {job} passes the mirror init script")

    def test_mirror_init_script_puts_the_mirror_in_centrals_place(self):
        script = (REPO / "bindings/kotlin/consumer-smoke/maven-central-mirror.init.gradle.kts").read_text(encoding="utf-8")
        self.assertIn('"https://maven-central.storage-download.googleapis.com/maven2/"', script)
        self.assertIn('"https://repo.maven.apache.org/maven2/"', script)
        self.assertIn("settingsEvaluated {", script)
        self.assertIn("pluginManagement.repositories, dependencyResolutionManagement.repositories", script)
        self.assertIn("check(index >= 0)", script)
        self.assertIn("repositories.add(index, repository)", script)
        # Only the CI consumer uses it: the committed settings stay a plain
        # Maven consumer's, and the SDK's own build gets no mirror (#855).
        for settings in ("bindings/kotlin/consumer-smoke/settings.gradle.kts", "bindings/kotlin/settings.gradle.kts"):
            self.assertNotIn("googleapis", (REPO / settings).read_text(encoding="utf-8"), settings)
        # And only build-android.yml's emulator jobs, which hold no secrets:
        # bazel.yml's consumer smoke and test-zzz-android.yml stay on Central.
        users = sorted(path.name for path in WORKFLOWS.glob("*.yml")
                       if "maven-central-mirror.init.gradle.kts" in path.read_text(encoding="utf-8"))
        self.assertEqual(users, ["build-android.yml"])


MODELS = REPO / "integration-tests" / "fixtures" / "models" / "models.json"


def workflow_jobs(text: str) -> dict:
    """Job id -> job text, for the jobs under a workflow's top-level `jobs:`."""
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"(?m)^  ([A-Za-z0-9_-]+):[ \t]*\n", body)
    return dict(zip(parts[1::2], parts[2::2]))


def registry_models_fetched(job: str, sources: dict) -> list:
    """Registry-hosted models a job fetches through fetch-model or download.sh."""
    models = []
    for step in re.split(r"(?m)^      - ", job)[1:]:
        if "uses: ./.github/actions/fetch-model" in step:
            model = re.search(r"(?m)^          model: *['\"]?([^'\"\s]+)", step)
            models.append(model[1] if model else "<no model input>")
    models += re.findall(r"integration-tests/download\.sh +([A-Za-z0-9._-]+)", job)
    unknown = [model for model in models if model not in sources]
    if unknown:
        raise AssertionError(f"not in models.json: {unknown}")
    return [model for model in models if sources[model] == "registry"]


class RegistryTrafficTokenTests(unittest.TestCase):
    """CI's registry requests carry a GitHub OIDC token, so the registry can
    tell this repository's CI from anyone else's. The token only labels them."""

    def test_the_action_mints_a_registry_token_and_never_fails(self):
        action = (ACTIONS / "registry-traffic-token" / "action.yml").read_text(encoding="utf-8")
        self.assertIn("&audience=https://registry.xybrid.dev", action)
        self.assertIn('echo "::add-mask::$tok"', action)
        self.assertIn('echo "XYBRID_TRAFFIC_TOKEN=$tok" >> "$GITHUB_ENV"', action)
        self.assertIn('|| tok=""', action, "a failed request must not fail the job")
        self.assertNotIn("continue-on-error", action)

    def test_fetch_model_mints_the_token_before_it_downloads(self):
        action = (ACTIONS / "fetch-model" / "action.yml").read_text(encoding="utf-8")
        mint = action.find("uses: ./.github/actions/registry-traffic-token")
        self.assertGreater(mint, 0)
        self.assertLess(mint, action.find("integration-tests/download.sh"))

    def test_jobs_that_fetch_registry_models_may_mint_it(self):
        # Without id-token the token step does nothing and the request goes
        # out as anonymous CI. A job-level `permissions:` replaces the
        # workflow's, so the job restates contents: read with it.
        sources = {name: entry["source"] for name, entry in json.loads(MODELS.read_text(encoding="utf-8"))["models"].items()}
        fetching = []
        for workflow in sorted(WORKFLOWS.glob("*.yml")):
            for job_id, job in workflow_jobs(workflow.read_text(encoding="utf-8")).items():
                models = registry_models_fetched(job, sources)
                if not models:
                    continue
                fetching.append(job_id)
                with self.subTest(workflow=workflow.name, job=job_id, models=models):
                    permissions = re.search(r"(?m)^    permissions:\n((?:      .*\n|\s*#.*\n)+)", job)
                    self.assertIsNotNone(permissions, "grant id-token: write and contents: read")
                    self.assertRegex(permissions[1], r"(?m)^      id-token: write$")
                    self.assertRegex(permissions[1], r"(?m)^      contents: read$")
        self.assertIn("test-whispercpp-integration", fetching, "the job scan found nothing: is it still parsing?")


if __name__ == "__main__":
    unittest.main()
