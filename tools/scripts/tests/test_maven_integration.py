"""Android/Gradle integration test for the staged Maven repositories.

Enabled with XYBRID_MAVEN_INTEGRATION=1 (build-android.yml's
maven-repository-integration job sets it). The test serves a signed stable
repository and an unsigned preview repository over localhost, resolves
ai.xybrid:xybrid-kotlin exclusively from the channel URL through isolated
Gradle homes, compiles a standalone Android application for both channels and
inspects all three native ABIs in the APK. A missing version must fail
resolution even though google()/mavenCentral() are configured for unrelated
dependencies, because the repository content filter excludes ai.xybrid.

A second case builds the real Gradle publication of bindings/kotlin (stub
native libraries, a disposable signing key), takes it through the stable
signing, bundle and publication path, and runs the release verifier,
including its Gradle resolution, against the served repository.
"""

from __future__ import annotations

import functools
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "scripts"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import maven  # noqa: E402
import test_maven  # noqa: E402

STABLE_VERSION = "0.25.0"
PREVIEW_VERSION = "0.25.0-dev.abcdef123456.42"
COMMIT = "abcdef1234567890abcdef1234567890abcdef12"


def find_java_home() -> str | None:
    candidates = [
        os.environ.get("XYBRID_JAVA_HOME"),
        os.environ.get("JAVA_HOME"),
        "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home",
        "/usr/lib/jvm/java-17-openjdk-amd64",
        "/usr/lib/jvm/temurin-17-jdk-amd64",
    ]
    for candidate in candidates:
        if candidate and (Path(candidate) / "bin" / "java").is_file():
            probe = subprocess.run(
                [str(Path(candidate) / "bin" / "java"), "-version"],
                capture_output=True,
                text=True,
            )
            if probe.returncode == 0 and 'version "17' in probe.stderr:
                return candidate
    return None


def find_android_home() -> Path | None:
    candidates = [
        os.environ.get("ANDROID_HOME"),
        os.environ.get("ANDROID_SDK_ROOT"),
        str(Path.home() / "Library" / "Android" / "sdk"),
        "/usr/local/lib/android/sdk",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_dir() and (
            (Path(candidate) / "platforms").is_dir() or (Path(candidate) / "platform-tools").is_dir()
        ):
            return Path(candidate)
    return None


def find_gradle() -> tuple[list[str], dict[str, str]] | None:
    """Return (command-prefix, extra-env) for the Gradle that runs the test app.

    The app uses the Android Gradle plugin bindings/kotlin pins, so it runs on
    that build's wrapper Gradle. A Gradle on PATH can be a major version the
    plugin does not support (Gradle 9 fails AGP 8.2 builds), so it is only a
    last resort.
    """
    override = os.environ.get("XYBRID_GRADLE_BIN")
    if override:
        return [override], {}
    wrapper = ROOT / "bindings" / "kotlin" / "gradlew"
    if wrapper.is_file():
        return [str(wrapper)], {}
    which = shutil.which("gradle")
    if which:
        return [which], {}
    return None


def kotlin_build_version() -> str:
    text = (ROOT / "bindings" / "kotlin" / "build.gradle.kts").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"$', text, re.M)
    if not match:
        raise AssertionError("bindings/kotlin/build.gradle.kts declares no version")
    return match.group(1)


def serve(directory: Path, requests: list) -> http.server.ThreadingHTTPServer:
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args, **kwargs):
            pass

        def log_request(self, code="-", size="-"):
            requests.append(self.path)

    handler = functools.partial(QuietHandler, directory=str(directory))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def gpg_available() -> bool:
    return shutil.which("gpg") is not None


def make_aar(version: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("AndroidManifest.xml", '<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="ai.xybrid"/>')
        for abi in maven.EXPECTED_ANDROID_ABIS:
            archive.writestr(f"jni/{abi}/libxybrid_bolt.so", b"native-stub-" + abi.encode())
    return buffer.getvalue()


def make_repo(root: Path, version: str) -> Path:
    segment = root / maven.COORDINATE_PATH / version
    segment.mkdir(parents=True, exist_ok=True)
    base = maven.ARTIFACT_ID + "-" + version
    (segment / f"{base}.aar").write_bytes(make_aar(version))
    (segment / f"{base}.pom").write_text(
        f"<project><groupId>ai.xybrid</groupId><artifactId>xybrid-kotlin</artifactId>"
        f"<version>{version}</version><packaging>aar</packaging></project>\n",
        encoding="utf-8",
    )
    (segment / f"{base}.module").write_text(
        json.dumps(
            {
                "formatVersion": "1.1",
                "component": {"group": "ai.xybrid", "module": "xybrid-kotlin", "version": version},
                "variants": [],
            }
        ),
        encoding="utf-8",
    )
    for suffix in ("-sources.jar", "-javadoc.jar"):
        with zipfile.ZipFile(segment / f"{base}{suffix}", "w") as archive:
            archive.writestr("META-INF/MANIFEST.MF", "Manifest-Version: 1.0\n")
    for path in sorted(segment.iterdir()):
        maven.write_checksums(path)
    return root


@unittest.skipUnless(os.environ.get("XYBRID_MAVEN_INTEGRATION") == "1", "set XYBRID_MAVEN_INTEGRATION=1 to run Android integration")
@unittest.skipUnless(gpg_available(), "gpg is required to sign the stable repository")
class MavenGradleIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.java_home = find_java_home()
        cls.android_home = find_android_home()
        gradle = find_gradle()
        if not cls.java_home or not cls.android_home or gradle is None:
            raise unittest.SkipTest("JDK 17, Android SDK and Gradle are required")
        cls.gradle_prefix, _ = gradle
        cls.work = Path(tempfile.mkdtemp(prefix="xybrid-maven-integration-"))
        cls.served = cls.work / "served"
        cls.served.mkdir()
        cls.gradle_home = cls.work / "gradle-home"
        cls.gradle_home.mkdir()
        # Reuse only the wrapper distribution; dependency caches stay isolated.
        real_wrapper_dists = Path.home() / ".gradle" / "wrapper" / "dists"
        if real_wrapper_dists.is_dir():
            (cls.gradle_home / "wrapper").mkdir()
            try:
                os.symlink(real_wrapper_dists, cls.gradle_home / "wrapper" / "dists")
            except OSError:
                pass

        stable_repo = make_repo(cls.work / "stable-staging", STABLE_VERSION)
        source_zip = cls.work / f"xybrid-android-v{STABLE_VERSION}.zip"
        source_zip.write_bytes(b"android source zip")
        public_key = test_maven.write_public_key(cls.work)
        private, _public = test_maven.test_signing_key()
        from unittest import mock

        with mock.patch.dict(os.environ, {"GPG_PRIVATE_KEY": private, "GPG_PASSPHRASE": ""}, clear=False):
            maven.stage(
                "stable",
                STABLE_VERSION,
                staging_dir=stable_repo,
                no_gradle=True,
                bundle_out=cls.work / "bundle.zip",
                commit=COMMIT,
                source_zip=source_zip,
                public_key_out=public_key,
                trusted_keys=public_key,
            )
        store = test_maven.FakeStore()
        # Pre-existing historical version for metadata verification.
        store.objects[maven.metadata_key("releases")] = maven.render_metadata(["0.23.0"], "20250101000000")
        store.etags[maven.metadata_key("releases")] = "x"
        maven.publish_repository(
            stable_repo,
            "stable",
            STABLE_VERSION,
            store=store,
            public_key=public_key,
            endpoint="https://r2.invalid",
            bucket="xybrid-maven",
        )
        preview_repo = make_repo(cls.work / "preview-staging", PREVIEW_VERSION)
        maven.publish_repository(
            preview_repo,
            "preview",
            PREVIEW_VERSION,
            store=store,
            endpoint="https://r2.invalid",
            bucket="xybrid-maven",
        )
        store.dump(cls.served)

        MavenGradleIntegrationTests.requests = []
        cls.server = serve(cls.served, MavenGradleIntegrationTests.requests)
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        server = getattr(cls, "server", None)
        if server is not None:
            server.shutdown()
            server.server_close()
        work = getattr(cls, "work", None)
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)

    def gradle_env(self) -> dict:
        environment = dict(os.environ)
        environment["JAVA_HOME"] = self.java_home
        environment["ANDROID_HOME"] = str(self.android_home)
        environment["ANDROID_SDK_ROOT"] = str(self.android_home)
        environment["GRADLE_USER_HOME"] = str(self.gradle_home)
        environment["PATH"] = f"{Path(self.java_home) / 'bin'}:{environment.get('PATH', '')}"
        return environment

    def android_project(self, channel: str, version: str, base_url: str | None = None, name: str | None = None) -> Path:
        project = self.work / f"app-{name or channel}"
        if project.exists():
            shutil.rmtree(project)
        (project / "app" / "src" / "main").mkdir(parents=True)
        repository_url = f"{base_url or self.base_url}/{maven.CHANNEL_PREFIX[channel]}"
        (project / "settings.gradle").write_text(
            f'''pluginManagement {{
    repositories {{
        google()
        mavenCentral()
        gradlePluginPortal()
    }}
}}
dependencyResolutionManagement {{
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {{
        maven {{
            url = uri("{repository_url}")
            content {{ includeGroup("ai.xybrid") }}
        }}
        google {{ content {{ excludeGroup("ai.xybrid") }} }}
        maven {{
            url = uri("https://maven-central.storage-download.googleapis.com/maven2/")
            content {{ excludeGroup("ai.xybrid") }}
        }}
        mavenCentral {{ content {{ excludeGroup("ai.xybrid") }} }}
    }}
}}
rootProject.name = "xybrid-maven-integration-{channel}"
include(":app")
''',
            encoding="utf-8",
        )
        (project / "build.gradle").write_text(
            '''plugins {
    id 'com.android.application' version '8.2.2' apply false
}
''',
            encoding="utf-8",
        )
        (project / "gradle.properties").write_text(
            "android.useAndroidX=true\norg.gradle.jvmargs=-Xmx2g\n",
            encoding="utf-8",
        )
        (project / "app" / "build.gradle").write_text(
            f'''plugins {{ id 'com.android.application' }}
android {{
    namespace 'ai.xybrid.mavencheck'
    compileSdk 34
    defaultConfig {{
        applicationId 'ai.xybrid.mavencheck'
        minSdk 29
        targetSdk 34
        versionCode 1
        versionName '1.0'
    }}
}}
dependencies {{
    implementation 'ai.xybrid:xybrid-kotlin:{version}'
}}
''',
            encoding="utf-8",
        )
        (project / "app" / "src" / "main" / "AndroidManifest.xml").write_text(
            '<manifest xmlns:android="http://schemas.android.com/apk/res/android">'
            '<application android:label="MavenCheck"/></manifest>\n',
            encoding="utf-8",
        )
        return project

    def assemble(self, project: Path):
        return subprocess.run(
            [*self.gradle_prefix, "--no-daemon", "--console=plain", ":app:assembleDebug"],
            cwd=project,
            env=self.gradle_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def assert_apk_has_all_abis(self, project: Path) -> None:
        apk = project / "app" / "build" / "outputs" / "apk" / "debug" / "app-debug.apk"
        self.assertTrue(apk.is_file(), "assembleDebug did not produce an APK")
        with zipfile.ZipFile(apk) as archive:
            names = set(archive.namelist())
        for abi in maven.EXPECTED_ANDROID_ABIS:
            self.assertIn(f"lib/{abi}/libxybrid_bolt.so", names)

    def test_stable_and_preview_resolve_exclusively_and_missing_artifact_fails(self):
        self.requests.clear()
        stable = self.android_project("stable", STABLE_VERSION)
        result = self.assemble(stable)
        self.assertEqual(result.returncode, 0, result.stdout[-5000:])
        self.assert_apk_has_all_abis(stable)
        stable_requests = [path for path in self.requests if path.startswith("/releases/")]
        self.assertTrue(
            any(path.endswith(f"/xybrid-kotlin-{STABLE_VERSION}.pom") for path in stable_requests),
            f"Gradle did not fetch the stable module metadata: {self.requests[:20]}",
        )
        self.assertFalse(any(path.startswith("/previews/") for path in self.requests))

        self.requests.clear()
        preview = self.android_project("preview", PREVIEW_VERSION)
        result = self.assemble(preview)
        self.assertEqual(result.returncode, 0, result.stdout[-5000:])
        self.assert_apk_has_all_abis(preview)
        preview_requests = [path for path in self.requests if path.startswith("/previews/")]
        self.assertTrue(
            any(path.endswith(f"/xybrid-kotlin-{PREVIEW_VERSION}.pom") for path in preview_requests),
            f"Gradle did not fetch the preview from previews/: {self.requests[:20]}",
        )
        self.assertFalse(any(path.startswith("/releases/") for path in self.requests))

        # A missing version must fail resolution; mavenCentral/google exclude
        # ai.xybrid so they cannot mask a broken Xybrid repository.
        missing = self.android_project("stable", "9.9.9")
        (missing / "app" / "build").mkdir(exist_ok=True)
        result = self.assemble(missing)
        self.assertNotEqual(result.returncode, 0, "missing Xybrid artifact unexpectedly resolved")
        self.assertRegex(
            result.stdout,
            r"Could not (find|resolve) ai\.xybrid:xybrid-kotlin:9\.9\.9|ai\.xybrid:xybrid-kotlin:9\.9\.9",
        )


    def gradle_generated_publication(self) -> tuple[Path, str]:
        """Publish bindings/kotlin's real Gradle repository with stub natives."""
        source = self.work / "kotlin"
        shutil.copytree(
            ROOT / "bindings" / "kotlin",
            source,
            ignore=shutil.ignore_patterns("build", ".gradle", "*.so", "local.properties"),
        )
        for abi in maven.EXPECTED_ANDROID_ABIS:
            library = source / "libs" / abi / maven.REQUIRED_NATIVE_LIBRARY
            library.parent.mkdir(parents=True, exist_ok=True)
            library.write_bytes(b"native-stub-" + abi.encode())
        environment = self.gradle_env()
        # A stable, unsigned staging repository: maven.py signs it.
        for name in ("ORG_GRADLE_PROJECT_signingInMemoryKey", "ORG_GRADLE_PROJECT_signingInMemoryKeyPassword"):
            environment.pop(name, None)
        result = subprocess.run(
            [str(source / "gradlew"), "--no-daemon", "--console=plain", maven.DEFAULT_GRADLE_TASK],
            cwd=source,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout[-5000:])
        return source / "build" / "maven-staging", kotlin_build_version()

    def test_gradle_generated_publication_passes_the_release_verifier(self):
        staging, version = self.gradle_generated_publication()
        segment = staging / maven.COORDINATE_PATH / version
        module = json.loads((segment / f"{maven.ARTIFACT_ID}-{version}.module").read_text(encoding="utf-8"))
        self.assertTrue(module["variants"], "Gradle wrote module metadata without variants")
        source_zip = self.work / f"xybrid-android-v{version}.zip"
        source_zip.write_bytes(b"android source zip " + version.encode())
        (self.work / "real-key").mkdir(exist_ok=True)
        public_key = test_maven.write_public_key(self.work / "real-key")
        private, _public = test_maven.test_signing_key()
        bundle = self.work / f"xybrid-maven-v{version}.zip"
        from unittest import mock

        with mock.patch.dict(os.environ, {"GPG_PRIVATE_KEY": private, "GPG_PASSPHRASE": ""}, clear=False):
            maven.stage(
                "stable", version, staging_dir=staging, no_gradle=True, bundle_out=bundle,
                commit=COMMIT, source_zip=source_zip, trusted_keys=public_key,
            )
        store = test_maven.FakeStore()
        maven.publish_repository(bundle, "stable", version, bundle=bundle, store=store, public_key=public_key)
        served = self.work / "served-real"
        store.dump(served)
        requests: list = []
        server = serve(served, requests)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        # The release gate: checksums, signatures, metadata and a Gradle
        # resolution of the real module metadata through an isolated home.
        summary = maven.verify_repository("stable", version, base_url=base_url, public_key=public_key, resolve=True)
        self.assertTrue(summary["gradleResolution"])
        self.assertTrue(any(path.endswith(f"/xybrid-kotlin-{version}.module") for path in requests), requests[:20])
        # An Android app consumes the same publication.
        app = self.android_project("stable", version, base_url=base_url, name="real")
        result = self.assemble(app)
        self.assertEqual(result.returncode, 0, result.stdout[-5000:])
        self.assert_apk_has_all_abis(app)


    def expo_plugin_build_gradle(self, base_url: str, mode: str) -> str:
        """The root build.gradle the Expo plugin writes for a settings `mode`,
        pointed at the local repository."""
        node = shutil.which("node")
        if not node:
            self.skipTest("node is required to run the Expo config plugin")
        script = (
            "const Module = require('module');"
            "const load = Module._load;"
            "Module._load = function (request, ...rest) {"
            "  if (request === '@expo/config-plugins') return {};"
            "  return load.call(this, request, ...rest);"
            "};"
            "const plugin = require(process.argv[1]);"
            "process.stdout.write(plugin.projectRepositoriesFor('', plugin.normalizeOptions({ includeStable: true }), process.argv[2]));"
        )
        result = subprocess.run(
            [node, "-e", script, str(ROOT / "bindings" / "react-native" / "plugin"), mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        return result.stdout.replace("https://maven.xybrid.dev", base_url)

    def test_prefer_project_with_react_native_project_repositories_resolves(self):
        """React Native's Gradle plugin gives every project repositories, so in
        PREFER_PROJECT mode Gradle ignores the settings repositories; the
        plugin's allprojects block must still serve ai.xybrid."""
        project = self.work / "prefer-project"
        if project.exists():
            shutil.rmtree(project)
        (project / "app").mkdir(parents=True)
        repository = f"{self.base_url}/{maven.CHANNEL_PREFIX['stable']}"
        (project / "settings.gradle").write_text(
            f"""dependencyResolutionManagement {{
    repositories {{
        maven {{
            url = uri("{repository}")
            content {{ includeGroup("ai.xybrid") }}
        }}
    }}
}}
rootProject.name = "prefer-project"
include(":app")
""",
            encoding="utf-8",
        )
        # What DependencyUtils.configureRepositories adds to each project.
        (project / "app" / "build.gradle").write_text(
            f"""plugins {{ id 'java' }}
repositories {{
    mavenCentral {{ content {{ excludeGroup("ai.xybrid") }} }}
}}
configurations {{ xybrid }}
dependencies {{ xybrid 'ai.xybrid:xybrid-kotlin:{STABLE_VERSION}' }}
tasks.register('resolveXybrid') {{
    doLast {{ println('XYBRID_RESOLVED=' + configurations.xybrid.resolve()*.name.join(',')) }}
}}
""",
            encoding="utf-8",
        )

        # Its own Gradle home: a cached ai.xybrid resolution would hide the
        # repository requests the other tests assert on.
        environment = self.gradle_env()
        gradle_home = self.work / "gradle-home-prefer-project"
        (gradle_home / "wrapper").mkdir(parents=True, exist_ok=True)
        dists = Path.home() / ".gradle" / "wrapper" / "dists"
        if dists.is_dir() and not (gradle_home / "wrapper" / "dists").exists():
            os.symlink(dists, gradle_home / "wrapper" / "dists")
        environment["GRADLE_USER_HOME"] = str(gradle_home)

        def resolve(root_build: str):
            (project / "build.gradle").write_text(root_build, encoding="utf-8")
            return subprocess.run(
                [*self.gradle_prefix, "--no-daemon", "--console=plain", ":app:resolveXybrid"],
                cwd=project,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

        # The model holds: with the repository in settings only, the
        # project's own repositories hide it.
        hidden = resolve("")
        self.assertNotEqual(hidden.returncode, 0, "settings repositories unexpectedly served a project with its own")
        build = self.expo_plugin_build_gradle(self.base_url, "project")
        self.assertIn("allprojects", build)
        result = resolve(build)
        self.assertEqual(result.returncode, 0, result.stdout[-5000:])
        self.assertIn(f"XYBRID_RESOLVED=xybrid-kotlin-{STABLE_VERSION}.aar", result.stdout)


if __name__ == "__main__":
    unittest.main()
