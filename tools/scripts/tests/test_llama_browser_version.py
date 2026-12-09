"""The browser build renders llama.cpp's version templates as native CMake does.

llama.cpp v1.1.0 added GGML_VERSION_MAJOR/MINOR/PATCH to ggml-version.h.in and
a static_assert on the major version in ggml.c. The browser headers used to be
written by hand, so the WASM build stopped compiling. Rendering the templates
keeps every macro, and an unknown placeholder fails instead of vanishing.
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "llama_browser_version", ROOT / "tools/scripts/llama_browser_version.py"
)
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)

COMMIT = "171527522610996f5f0acf12334e185156ca8f44"
GGML_CMAKE = "set(GGML_VERSION_MAJOR 1)\nset(GGML_VERSION_MINOR 1)\nset(GGML_VERSION_PATCH 1)\n"
GGML_TEMPLATE = (
    "#pragma once\n\n"
    '#define GGML_VERSION "@GGML_VERSION@"\n'
    '#define GGML_COMMIT  "@GGML_BUILD_COMMIT@"\n\n'
    "#define GGML_VERSION_MAJOR (@GGML_VERSION_MAJOR@)\n"
    "#define GGML_VERSION_MINOR (@GGML_VERSION_MINOR@)\n"
    "#define GGML_VERSION_PATCH (@GGML_VERSION_PATCH@)\n"
)


class RenderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text)
        return path

    def test_ggml_template_gets_every_version_macro(self):
        values = TOOL.template_values("GGML", self.write("CMakeLists.txt", GGML_CMAKE), COMMIT)
        header = TOOL.render(self.write("ggml-version.h.in", GGML_TEMPLATE), values)
        self.assertIn('#define GGML_VERSION "1.1.1"\n', header)
        self.assertIn(f'#define GGML_COMMIT  "{COMMIT}"\n', header)
        self.assertIn("#define GGML_VERSION_MAJOR (1)\n", header)
        self.assertIn("#define GGML_VERSION_MINOR (1)\n", header)
        self.assertIn("#define GGML_VERSION_PATCH (1)\n", header)
        self.assertNotIn("@", header)

    def test_unknown_placeholder_fails(self):
        values = TOOL.template_values("GGML", self.write("CMakeLists.txt", GGML_CMAKE), COMMIT)
        template = self.write("ggml-version.h.in", "#define GGML_BUILD_NUMBER @GGML_BUILD_NUMBER@\n")
        with self.assertRaisesRegex(ValueError, "@GGML_BUILD_NUMBER@"):
            TOOL.render(template, values)

    def test_missing_version_component_fails(self):
        cmake = self.write("CMakeLists.txt", "set(GGML_VERSION_MAJOR 1)\nset(GGML_VERSION_MINOR 1)\n")
        with self.assertRaisesRegex(ValueError, "GGML_VERSION_PATCH"):
            TOOL.template_values("GGML", cmake, COMMIT)

    def test_main_writes_both_headers_from_the_tracked_commit(self):
        llama_cmake = self.write(
            "llama.cmake",
            "set(LLAMA_VERSION_MAJOR 1)\nset(LLAMA_VERSION_MINOR 1)\nset(LLAMA_VERSION_PATCH 0)\n",
        )
        llama_template = self.write(
            "llama-version.h.in",
            '#define LLAMA_VERSION "@LLAMA_VERSION@"\n#define LLAMA_COMMIT  "@LLAMA_BUILD_COMMIT@"\n',
        )
        tracking = self.write("tracking.json", json.dumps({"commit": COMMIT}))
        out = self.dir / "out"
        argv = [
            "llama_browser_version.py", str(llama_cmake), str(llama_template),
            str(self.write("ggml.cmake", GGML_CMAKE)), str(self.write("ggml-version.h.in", GGML_TEMPLATE)),
            str(tracking), str(out),
        ]
        with mock.patch("sys.argv", argv):
            TOOL.main()
        self.assertEqual(
            (out / "llama-version.h").read_text(),
            f'#define LLAMA_VERSION "1.1.0"\n#define LLAMA_COMMIT  "{COMMIT}"\n',
        )
        self.assertIn("#define GGML_VERSION_MAJOR (1)\n", (out / "ggml-version.h").read_text())


if __name__ == "__main__":
    unittest.main()
