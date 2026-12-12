"""No opaque registry traffic token is ever committed.

Xybrid's own machines label their registry requests with an opaque traffic
token: `xyt_` and 43 base64url characters (32 random bytes). A token only
labels traffic, but one that leaks into a public repository labels whoever
copies it as Xybrid, so it must be revoked. This check fails on any tracked
file that holds one, and names the file and line without printing the value.
"""

import base64
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
PATTERN = r"xyt_[A-Za-z0-9_-]{43}"


def tracked_tokens(repo: Path) -> list:
    """`path:line` of every tracked file line that holds a token."""
    result = subprocess.run(
        ["git", "-C", str(repo), "grep", "-n", "-E", "-e", PATTERN],
        env={**os.environ, "LC_ALL": "C"},
        capture_output=True,
        text=True,
    )
    if result.returncode not in (0, 1):
        raise AssertionError(f"git grep failed: {result.stderr.strip()}")
    return [":".join(line.split(":", 2)[:2]) for line in result.stdout.splitlines()]


def new_token() -> str:
    return "xyt_" + base64.urlsafe_b64encode(os.urandom(32)).decode().rstrip("=")


class TrafficTokenLeakTests(unittest.TestCase):
    def test_no_tracked_file_holds_a_traffic_token(self):
        found = tracked_tokens(ROOT)
        self.assertEqual(
            found,
            [],
            "A registry traffic token is committed. Remove it and have it revoked "
            "(it labels whoever holds it as Xybrid's own traffic).",
        )

    def test_the_check_finds_a_token_without_printing_it(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            token = new_token()
            self.assertEqual(len(token), 47)
            (repo / "config.env").write_text(f"# set up\nXYBRID_TRAFFIC_TOKEN={token}\n", encoding="utf-8")
            (repo / "near-miss.txt").write_text(f"{token[:-1]}\nxyt_\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            found = tracked_tokens(repo)
            self.assertEqual(found, ["config.env:2"])
            self.assertNotIn(token, "".join(found))


if __name__ == "__main__":
    unittest.main()
