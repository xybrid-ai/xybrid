"""install.sh puts the CLI, its notice and ONNX Runtime in one folder."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

INSTALLER = Path(__file__).resolve().parents[3] / "install.sh"
RELEASE = "https://github.com/xybrid-ai/xybrid/releases/download/v1.0.0/"

# Writes "new <asset>" for every asset but $MISSING, where it fails.
DOWNLOAD = r"""#!/bin/sh
out= url=
while [ $# -gt 0 ]; do
  case "$1" in
    -o|-qO) out=$2; shift ;;
    http*) url=$1 ;;
  esac
  shift
done
case "$url" in
  https://api.github.com/*) echo '"tag_name": "v1.0.0",'; exit ;;
  "$RELEASE$MISSING") echo partial > "$out"; exit 22 ;;
esac
printf 'new %s' "${url#"$RELEASE"}" > "$out"
"""


@unittest.skipIf(os.name == "nt", "install.sh needs a POSIX shell")
class InstallScriptTests(unittest.TestCase):
    def install(self, system, machine, tool, missing="none", installed=()):
        """Runs install.sh over `installed` and returns it with the files it leaves."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tools, dest, scratch = root / "tools", root / "dest", root / "tmp"
            for path in (tools, dest, scratch):
                path.mkdir()
            # Only these tools, so that the script finds one downloader.
            for name in ("sh", "chmod", "grep", "head", "mkdir", "mktemp", "mv", "rm", "sed"):
                (tools / name).symlink_to(shutil.which(name))
            stubs = {tool: DOWNLOAD, "uname": f'#!/bin/sh\n[ "$1" = -s ] && echo {system} || echo {machine}\n'}
            for name, script in stubs.items():
                (tools / name).write_text(script)
                (tools / name).chmod(0o755)
            for name in installed:
                (dest / name).write_text("old")
            result = subprocess.run(
                [shutil.which("sh"), str(INSTALLER)], capture_output=True, text=True,
                env={"PATH": str(tools), "HOME": str(root), "TMPDIR": str(scratch), "RELEASE": RELEASE,
                     "XYBRID_INSTALL_DIR": str(dest), "MISSING": missing},
            )
            self.assertEqual(list(scratch.iterdir()), [], "left temporary files behind")
            return result, {path.name: path.read_text() for path in dest.iterdir()}

    def test_installs_the_runtime_under_the_name_the_cli_opens(self):
        linux, windows = "xybrid-v1.0.0-linux-x86_64", "xybrid-v1.0.0-windows-x86_64"
        mac = "xybrid-v1.0.0-macos-arm64"
        for system, machine, binary, runtime in (
            ("Linux", "x86_64", linux, {"libonnxruntime.so": f"new {linux}.libonnxruntime.so"}),
            ("MINGW64_NT-10.0", "x86_64", f"{windows}.exe", {"onnxruntime.dll": f"new {windows}.onnxruntime.dll"}),
            ("Darwin", "arm64", mac, {}),
        ):
            for tool in ("curl", "wget"):
                with self.subTest(system=system, tool=tool):
                    result, files = self.install(system, machine, tool)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(files, {"xybrid": f"new {binary}", "xybrid.NOTICE": f"new {binary}.NOTICE", **runtime})

    def test_a_failed_download_keeps_the_previous_installation(self):
        before = {"xybrid": "old", "xybrid.NOTICE": "old", "libonnxruntime.so": "old"}
        for missing in ("", ".NOTICE", ".libonnxruntime.so"):
            for tool in ("curl", "wget"):
                with self.subTest(missing=missing, tool=tool):
                    asset = f"xybrid-v1.0.0-linux-x86_64{missing}"
                    result, files = self.install("Linux", "x86_64", tool, asset, before)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(asset, result.stderr)
                    self.assertEqual(files, before)


if __name__ == "__main__":
    unittest.main()
