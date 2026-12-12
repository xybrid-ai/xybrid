"""Self-test for check_build_time_labels.py: it fails on build-time label reads."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import check_build_time_labels as check

SCRIPT = SCRIPTS / "check_build_time_labels.py"


def names(path, text):
    return [(f.line, f.name) for f in check.scan_text(path, text)]


class RustTests(unittest.TestCase):
    def test_label_and_token_variables_fail(self):
        for read in (
            'option_env!("XYBRID_TRAFFIC_TOKEN")',
            'env!("XYBRID_CI")',
            'option_env!("CI")',
            'option_env ! ( "XYBRID_APP_LABEL" )',
            'env!("XYBRID_BINDING")',
        ):
            with self.subTest(read=read):
                self.assertEqual(len(names("src/lib.rs", f"let x = {read};")), 1)

    def test_any_build_time_read_passed_to_a_label_setter_fails(self):
        self.assertEqual(
            names("src/main.rs", 'xybrid_sdk::init().app_label(env!("PRODUCT"));'),
            [(1, "PRODUCT")],
        )
        self.assertEqual(
            names(
                "src/main.rs",
                'xybrid_sdk::set_binding(\n    option_env!("SDK_NAME").unwrap_or("rust"),\n);',
            ),
            [(2, "SDK_NAME")],
        )

    def test_a_read_after_the_setter_closes_passes(self):
        source = (
            'xybrid_sdk::init().app_label("offlinegpt").run();\n'
            'let version = env!("PRODUCT_VERSION");\n'
        )
        self.assertEqual(names("src/main.rs", source), [])
        self.assertEqual(
            names("src/main.rs", 'client.with_binding("cli"); log(env!("PRODUCT"));'), []
        )

    def test_build_script_rustc_env_fails(self):
        self.assertEqual(
            names("build.rs", 'println!("cargo:rustc-env=XYBRID_CI=1");'), [(1, "XYBRID_CI")]
        )
        self.assertEqual(
            names("build.rs", 'println!("cargo::rustc-env=XYBRID_TRAFFIC_TOKEN={t}");'),
            [(1, "XYBRID_TRAFFIC_TOKEN")],
        )

    def test_unrelated_build_time_reads_pass(self):
        for line in (
            'pub const VERSION: &str = env!("CARGO_PKG_VERSION");',
            'include!(concat!(env!("OUT_DIR"), "/bindings.rs"));',
            'if option_env!("XYBRID_LLAMA_CPP_VULKAN") == Some("1") {}',
            'let key = option_env!("XYBRID_API_KEY");',
            'let dir = env!("BINDINGS_DIR");',
            'let ci = std::env::var("XYBRID_CI");',  # run time
            'let token = std::env::var_os("XYBRID_TRAFFIC_TOKEN");',  # run time
        ):
            with self.subTest(line=line):
                self.assertEqual(names("src/lib.rs", line), [])


class DartTests(unittest.TestCase):
    def test_from_environment_label_reads_fail(self):
        for read in (
            "const String.fromEnvironment('XYBRID_TRAFFIC_TOKEN')",
            'bool.fromEnvironment("XYBRID_CI")',
            "bool.hasEnvironment('XYBRID_CI')",
            "String.fromEnvironment('APP_LABEL', defaultValue: 'offlinegpt')",
        ):
            with self.subTest(read=read):
                self.assertEqual(len(names("lib/main.dart", f"final x = {read};")), 1)

    def test_app_label_from_environment_fails(self):
        source = "await Xybrid.init(\n  appLabel: const String.fromEnvironment('FLAVOR'),\n);"
        self.assertEqual(names("lib/main.dart", source), [(2, "FLAVOR")])

    def test_literal_label_and_api_key_pass(self):
        source = (
            "await Xybrid.init(\n"
            "  appLabel: 'offlinegpt',\n"
            ");\n"
            "final key = const String.fromEnvironment('XYBRID_API_KEY');\n"
        )
        self.assertEqual(names("lib/main.dart", source), [])

    def test_dart_define_in_scripts_fails(self):
        self.assertEqual(
            names("tool/build.sh", "flutter build apk --dart-define=XYBRID_TRAFFIC_TOKEN=$T"),
            [(1, "XYBRID_TRAFFIC_TOKEN")],
        )
        self.assertEqual(
            names(".github/workflows/app.yml", "  run: flutter test --dart-define XYBRID_CI=1"),
            [(1, "XYBRID_CI")],
        )
        self.assertEqual(
            names("tool/build.sh", "flutter build apk --dart-define=XYBRID_API_KEY=$K"), []
        )


class GradleTests(unittest.TestCase):
    def test_build_config_fields_fail(self):
        self.assertEqual(
            names(
                "app/build.gradle.kts",
                'buildConfigField("String", "XYBRID_TRAFFIC_TOKEN", "\\"$t\\"")',
            ),
            [(1, "XYBRID_TRAFFIC_TOKEN")],
        )
        self.assertEqual(
            names("app/build.gradle", "buildConfigField 'String', 'APP_LABEL', '\"x\"'"),
            [(1, "APP_LABEL")],
        )
        self.assertEqual(
            names("app/build.gradle.kts", 'resValue("string", "xybrid_binding", "kotlin")'),
            [(1, "xybrid_binding")],
        )

    def test_build_script_environment_reads_fail(self):
        self.assertEqual(
            names("app/build.gradle.kts", 'val t = System.getenv("XYBRID_TRAFFIC_TOKEN")'),
            [(1, "XYBRID_TRAFFIC_TOKEN")],
        )
        self.assertEqual(
            names(
                "app/build.gradle.kts",
                'val ci = providers.environmentVariable("XYBRID_CI").orNull',
            ),
            [(1, "XYBRID_CI")],
        )

    def test_unrelated_fields_pass(self):
        self.assertEqual(
            names("app/build.gradle.kts", 'buildConfigField("String", "API_URL", "\\"x\\"")'), []
        )

    def test_other_kotlin_files_are_not_build_scripts(self):
        self.assertEqual(names("src/Main.kt", 'System.getenv("XYBRID_CI")'), [])


class ReportTests(unittest.TestCase):
    def test_the_report_never_echoes_the_line(self):
        secret = "xyt_" + "A" * 43
        [finding] = check.scan_text(
            "tool/build.sh", f"flutter build apk --dart-define=XYBRID_TRAFFIC_TOKEN={secret}"
        )
        self.assertNotIn(secret, str(finding))
        self.assertIn("tool/build.sh:1", str(finding))


class CommandTests(unittest.TestCase):
    """The check as CI runs it: a non-zero exit on a sample, zero on clean code."""

    def run_check(self, files):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, text in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(root)], capture_output=True, text=True
            )

    def test_fails_on_a_sample(self):
        result = self.run_check(
            {
                "app/lib/main.dart": "await Xybrid.init(appLabel: const String.fromEnvironment('APP'));\n",
                "sdk/src/token.rs": 'const T: Option<&str> = option_env!("XYBRID_TRAFFIC_TOKEN");\n',
            }
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("main.dart:1", result.stderr)
        self.assertIn("token.rs:1", result.stderr)

    def test_passes_on_run_time_reads(self):
        result = self.run_check(
            {
                "app/lib/main.dart": "await Xybrid.init(appLabel: 'offlinegpt');\n",
                "sdk/src/token.rs": 'let t = std::env::var("XYBRID_TRAFFIC_TOKEN");\n',
            }
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_the_repository_is_clean(self):
        result = subprocess.run(
            [sys.executable, str(SCRIPT)], capture_output=True, text=True, cwd=check.REPO
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
