"""integration-tests/download.sh labels its registry request and nothing else.

The registry counts every resolve in its usage analytics. download.sh fetches
test models, so its resolve request says so (`binding=fixtures`, plus `ci=1`
under CI, by the SDK's rule) and, when XYBRID_TRAFFIC_TOKEN or else
~/.config/xybrid/traffic-token holds a well-formed value, carries it as
`X-Xybrid-Traffic-Token`. These tests source the script (which then defines its
functions without running) and drive the request through a stub curl and a
temporary HOME, so they need no network and never read a real token.
"""

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "integration-tests" / "download.sh"
TOKEN = "fixture.token-" + "Ab9_" * 8  # well-formed, not a real token
FILE_TOKEN = "file.token-" + "Zz8-" * 8  # another fake one, for the token file
CLEAN_ENV = ("CI", "XYBRID_CI", "XYBRID_TELEMETRY_OPTOUT", "XYBRID_TRAFFIC_TOKEN")


class DownloadScriptTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        # Records its arguments and the header lines it reads with `-H @-`.
        stub = self.bin / "curl"
        stub.write_text(
            "#!/usr/bin/env bash\n"
            'printf \'%s\\n\' "$@" > "$CURL_ARGS"\n'
            'cat > "$CURL_STDIN"\n'
            "printf 200\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)
        # Never the real home: its token file would leak into the tests.
        self.home = self.root / "home"
        self.home.mkdir()

    def write_token_file(self, content):
        path = self.home / ".config" / "xybrid" / "traffic-token"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
        return path

    def run_bash(self, command, xtrace=False, **env):
        environment = {key: value for key, value in os.environ.items() if key not in CLEAN_ENV}
        environment["HOME"] = str(self.home)
        environment.pop("XDG_CONFIG_HOME", None)
        environment.update(env)
        environment["PATH"] = f"{self.bin}{os.pathsep}{environment['PATH']}"
        environment["CURL_ARGS"] = str(self.root / "args")
        environment["CURL_STDIN"] = str(self.root / "stdin")
        flags = ["-x"] if xtrace else []
        return subprocess.run(
            ["bash", *flags, "-c", f'source "$1"; {command}', "bash", str(SCRIPT)],
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )

    def headers(self, **env):
        return self.run_bash("registry_request_headers", **env).stdout.splitlines()

    def test_outside_ci_labels_only_the_fixtures_binding(self):
        self.assertEqual(self.headers(), ["X-Xybrid-Client: binding=fixtures"])

    def test_ci_follows_the_sdk_rule(self):
        ci = ["X-Xybrid-Client: binding=fixtures; ci=1"]
        plain = ["X-Xybrid-Client: binding=fixtures"]
        cases = [
            ({"CI": "true"}, ci),
            ({"CI": " TRUE "}, ci),
            ({"CI": "anything"}, ci),
            ({"CI": ""}, plain),
            ({"CI": "0"}, plain),
            ({"CI": "False"}, plain),
            ({"XYBRID_CI": "1"}, ci),
            ({"XYBRID_CI": " True"}, ci),
            ({"CI": "true", "XYBRID_CI": "false"}, plain),
            ({"CI": "true", "XYBRID_CI": "0"}, plain),
            ({"CI": "true", "XYBRID_CI": "yes"}, ci),
            ({"XYBRID_CI": "yes"}, plain),
        ]
        for env, expected in cases:
            with self.subTest(env=env):
                self.assertEqual(self.headers(**env), expected)

    def test_a_well_formed_token_is_sent(self):
        self.assertEqual(
            self.headers(CI="true", XYBRID_TRAFFIC_TOKEN=TOKEN),
            ["X-Xybrid-Client: binding=fixtures; ci=1", f"X-Xybrid-Traffic-Token: {TOKEN}"],
        )
        jwt_shaped = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ4In0.c2ln"
        self.assertIn(f"X-Xybrid-Traffic-Token: {jwt_shaped}", self.headers(XYBRID_TRAFFIC_TOKEN=jwt_shaped))
        self.assertIn(f"X-Xybrid-Traffic-Token: {'a' * 4096}", self.headers(XYBRID_TRAFFIC_TOKEN="a" * 4096))

    def test_a_malformed_token_is_not_sent(self):
        for token in ["", "a" * 4097, "two words", "tok\nX-Evil: 1", "tok;x", "tök", "tok/en", "tok+en", "tok="]:
            with self.subTest(token=token):
                self.assertEqual(self.headers(XYBRID_TRAFFIC_TOKEN=token), ["X-Xybrid-Client: binding=fixtures"])

    def test_opting_out_sends_no_header(self):
        for value in ["1", "true", "YES", " yes "]:
            with self.subTest(value=value):
                self.assertEqual(
                    self.headers(CI="true", XYBRID_TELEMETRY_OPTOUT=value, XYBRID_TRAFFIC_TOKEN=TOKEN), []
                )

    def test_the_token_reaches_curl_on_stdin_and_never_a_log(self):
        result = self.run_bash(
            f'registry_get https://registry.example/resolve "{self.root / "out"}"',
            xtrace=True,
            CI="true",
            XYBRID_TRAFFIC_TOKEN=TOKEN,
        )
        self.assertEqual(result.stdout, "200")
        args = (self.root / "args").read_text(encoding="utf-8")
        self.assertIn("@-", args)
        self.assertNotIn(TOKEN, args, "the token must not be a curl argument (process list)")
        self.assertIn(f"X-Xybrid-Traffic-Token: {TOKEN}", (self.root / "stdin").read_text(encoding="utf-8"))
        self.assertNotIn(TOKEN, result.stderr, "xtrace must not print the token")

    def test_the_token_file_is_used_when_the_variable_is_unset_or_blank(self):
        self.write_token_file(f"  {FILE_TOKEN}  \r\nsecond line\n")
        expected = ["X-Xybrid-Client: binding=fixtures", f"X-Xybrid-Traffic-Token: {FILE_TOKEN}"]
        self.assertEqual(self.headers(), expected)
        for blank in ["", " ", "\t "]:
            with self.subTest(variable=blank):
                self.assertEqual(self.headers(XYBRID_TRAFFIC_TOKEN=blank), expected)
        self.write_token_file(FILE_TOKEN)
        self.assertEqual(self.headers(), expected, "a file without a newline")

    def test_the_variable_wins_over_the_file(self):
        self.write_token_file(FILE_TOKEN + "\n")
        self.assertEqual(
            self.headers(XYBRID_TRAFFIC_TOKEN=TOKEN),
            ["X-Xybrid-Client: binding=fixtures", f"X-Xybrid-Traffic-Token: {TOKEN}"],
        )
        # Like the SDK, a variable set on purpose is never swapped for the
        # file's token, even when it is malformed.
        self.assertEqual(self.headers(XYBRID_TRAFFIC_TOKEN="not a token"), ["X-Xybrid-Client: binding=fixtures"])

    def test_a_malformed_token_file_is_ignored(self):
        for content in ["", "\n", "two words\n", "tok;x\n", "a" * 4097, "tök\n", b"\xff\xfe\n"]:
            with self.subTest(content=content):
                self.write_token_file(content)
                self.assertEqual(self.headers(), ["X-Xybrid-Client: binding=fixtures"])
        # A directory where the file should be is no token either.
        path = self.home / ".config" / "xybrid" / "traffic-token"
        path.unlink()
        path.mkdir()
        self.assertEqual(self.headers(), ["X-Xybrid-Client: binding=fixtures"])

    def test_only_home_dot_config_is_read(self):
        # The SDK reads $HOME/.config, not XDG_CONFIG_HOME; so does the script.
        elsewhere = self.root / "xdg" / "xybrid" / "traffic-token"
        elsewhere.parent.mkdir(parents=True)
        elsewhere.write_text(FILE_TOKEN + "\n", encoding="utf-8")
        self.assertEqual(
            self.headers(XDG_CONFIG_HOME=str(self.root / "xdg")), ["X-Xybrid-Client: binding=fixtures"]
        )

    def test_opting_out_ignores_the_token_file(self):
        self.write_token_file(FILE_TOKEN + "\n")
        for value in ["1", "true", "YES"]:
            with self.subTest(value=value):
                self.assertEqual(self.headers(CI="true", XYBRID_TELEMETRY_OPTOUT=value), [])

    def test_the_file_token_reaches_curl_on_stdin_and_never_a_log(self):
        self.write_token_file(FILE_TOKEN + "\n")
        result = self.run_bash(
            f'registry_get https://registry.example/resolve "{self.root / "out"}"',
            xtrace=True,
        )
        self.assertEqual(result.stdout, "200")
        args = (self.root / "args").read_text(encoding="utf-8")
        self.assertNotIn(FILE_TOKEN, args, "the token must not be a curl argument (process list)")
        self.assertIn(f"X-Xybrid-Traffic-Token: {FILE_TOKEN}", (self.root / "stdin").read_text(encoding="utf-8"))
        self.assertNotIn(FILE_TOKEN, result.stderr, "xtrace must not print the token")

    def test_only_the_resolve_request_carries_headers(self):
        # Model files download from other hosts (Hugging Face, a CDN): no
        # label or token may reach them.
        text = SCRIPT.read_text(encoding="utf-8")
        lines = [line.strip() for line in text.splitlines()]
        calls = [line for line in lines if re.search(r"\bcurl\s", line) and not line.startswith(("#", "if ! command -v"))]
        with_headers = [line for line in calls if re.search(r"\s-H\s", line)]
        self.assertEqual(len(with_headers), 1, with_headers)
        self.assertIn("registry_request_headers |", with_headers[0])
        self.assertEqual(text.count("registry_get "), 1, "registry_get is the resolve request alone")
        self.assertRegex(text, r'http_code=\$\(registry_get "\$resolve_url" ')


if __name__ == "__main__":
    unittest.main()
