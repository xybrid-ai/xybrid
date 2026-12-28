"""native_build_drift.py: upstream link-model drift, found before llama.cpp compiles.

fixtures/native_build/<version>/<host>-<feature set>.json are observed link
models of real upstream trees: v1.2.0 is the pinned release, v1.1.1 the one
before it. v1.2.0 broke the Cargo and Bazel links (#932) after a 55-minute
Apple build; the definition before it shows how the check reports that.
Regenerate one with the tree checked out at that version:

    python3 tools/scripts/native_build_drift.py --source <llama.cpp> \\
        --save-observed tools/scripts/tests/fixtures/native_build/<version>

once on macOS and once on Linux with the Vulkan SDK, for instance in Docker:
an ubuntu:24.04 container with cmake ninja-build g++ libvulkan-dev glslc
spirv-headers installed.
"""

import copy
import io
import json
import shutil
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import native_build  # noqa: E402
import native_build_drift as drift  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures/native_build"


def observed(version: str) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted((FIXTURES / version).glob("*.json"))]


def definition_with(edit) -> native_build.Definition:
    raw = json.loads(native_build.DEFINITION.read_text())
    edit(raw)
    return native_build.parse(json.dumps(raw).encode())


V1_2_0_ENTRIES = {"ggml-vulkan-shaderc-combined", "vendor-wuffs", "ggml-vulkan-shaderc-build"}


def v1_1_1_definition(raw: dict) -> None:
    """The committed definition without what v1.2.0 added: v1.1.1's definition."""
    for key in ("archives", "external_builds"):
        raw[key] = [entry for entry in raw[key] if entry["name"] not in V1_2_0_ENTRIES]


def v1_2_0_definition(raw: dict) -> None:
    """The one edit that describes v1.2.0: the drift report's candidate entries."""
    names = [archive["name"] for archive in raw["archives"]]
    raw["archives"].insert(names.index("ggml-base") + 1, {
        "name": "ggml-vulkan-shaderc-combined", "requires": ["vulkan"], "ggml": True,
        "imported": "shaderc_combined", "build_dir": "vk-shaderc/lib/Release", "install": "upstream"})
    raw["archives"].append({"name": "vendor-wuffs", "requires": ["vision"], "build_dir": "vendor/wuffs",
                            "install": "stage"})
    raw["external_builds"].append({"name": "ggml-vulkan-shaderc-build", "requires": ["vulkan"]})


def without_notes(raw: dict) -> dict:
    return {key: [{k: v for k, v in entry.items() if k != "note"} for entry in value]
            if isinstance(value, list) and value and isinstance(value[0], dict) else value
            for key, value in raw.items()}


def rows(differences) -> list[tuple]:
    return [(row.feature, row.category, row.subject, row.change) for row in differences]


class UpstreamFixtureTests(unittest.TestCase):
    def setUp(self):
        self.definition = native_build.load()

    def test_the_pinned_upstream_matches_the_definition_on_linux_and_macos(self):
        models = observed("v1.2.0")
        self.assertEqual({model["profile"] for model in models}, {
            "linux/base", "linux/vision", "linux/vulkan", "linux/vision-vulkan", "macos/base", "macos/vision"})
        self.assertEqual(drift.check(self.definition, models), [])

    def test_v1_2_0_reports_wuffs_and_shaderc_by_feature(self):
        differences = drift.check(definition_with(v1_1_1_definition), observed("v1.2.0"))
        self.assertEqual(rows(differences), [
            ("vision", "manually staged archive", "vendor-wuffs", "added"),
            ("vulkan", "external build", "ggml-vulkan-shaderc-build", "added"),
            ("vulkan", "imported dependency", "shaderc_combined", "added"),
        ])
        wuffs, external, shaderc = differences
        self.assertEqual(wuffs.review, "Stage and link the additional archive")
        self.assertEqual(wuffs.profiles, ["linux/vision", "linux/vision-vulkan", "macos/vision"])
        self.assertEqual(wuffs.suggestion, {"name": "vendor-wuffs", "requires": ["vision"],
                                            "build_dir": "vendor/wuffs", "install": "stage"})
        self.assertEqual(shaderc.review, "Account for the installed archive name and external build dependency")
        self.assertIn("installed as libggml-vulkan-shaderc-combined.a", shaderc.detail)
        self.assertEqual(shaderc.profiles, ["linux/vision-vulkan", "linux/vulkan"])
        self.assertEqual(external.suggestion, {"name": "ggml-vulkan-shaderc-build", "requires": ["vulkan"]})

    def test_one_definition_edit_resolves_the_v1_2_0_drift(self):
        # The report's candidate entries, applied to v1.1.1's definition, are
        # what the committed definition holds (its notes aside).
        def edit(raw: dict) -> None:
            v1_1_1_definition(raw)
            v1_2_0_definition(raw)
        raw = json.loads(native_build.DEFINITION.read_text())
        edited = copy.deepcopy(raw)
        edit(edited)
        self.assertEqual(without_notes(edited), without_notes(raw))
        self.assertEqual(drift.check(definition_with(edit), observed("v1.2.0")), [])

    def test_the_definition_flags_the_previous_upstream(self):
        differences = drift.check(self.definition, observed("v1.1.1"))
        self.assertEqual({(row.subject, row.change) for row in differences}, {
            ("vendor-wuffs", "no longer linked"),
            ("ggml-vulkan-shaderc-combined", "no longer linked"),
            ("ggml-vulkan-shaderc-build", "no longer run"),
        })

    def test_a_partial_probe_keeps_each_difference_s_feature(self):
        # Probing only the vision feature sets must not read vision as shared
        # by every build, and one macOS profile must not blame Metal.
        for names in (("linux-vision", "linux-vision-vulkan"), ("macos-vision",), ("linux-vision",)):
            with self.subTest(profiles=names):
                models = [json.loads((FIXTURES / "v1.2.0" / f"{name}.json").read_text()) for name in names]
                before = definition_with(v1_1_1_definition)
                wuffs = next(row for row in drift.check(before, models) if row.subject == "vendor-wuffs")
                self.assertEqual(wuffs.feature, "vision")
                self.assertEqual(wuffs.suggestion["requires"], ["vision"])

    def test_an_imported_archive_that_moves_is_reported(self):
        definition = self.definition
        model = json.loads((FIXTURES / "v1.2.0/linux-vulkan.json").read_text())
        item = next(item for item in model["link"] if item["kind"] == "imported")
        item["path"] = "vk-shaderc/lib/RelWithDebInfo/libshaderc_combined.a"
        self.assertEqual(rows(drift.check(definition, [model])),
                         [("vulkan", "imported dependency", "ggml-vulkan-shaderc-combined", "moved output")])

    def test_the_cli_compares_saved_models_and_writes_both_reports(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            before = directory / "native-build.json"
            raw = json.loads(native_build.DEFINITION.read_text())
            v1_1_1_definition(raw)
            before.write_text(json.dumps(raw))
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                status = drift.main(["--definition", str(before),
                                     "--observed", *map(str, sorted((FIXTURES / "v1.2.0").glob("*.json"))),
                                     "--report-json", str(directory / "report.json"),
                                     "--report-markdown", str(directory / "report.md")])
            self.assertEqual(status, 1)
            self.assertIn("3 difference(s)", stdout.getvalue())
            report = json.loads((directory / "report.json").read_text())
            self.assertEqual(len(report["differences"]), 3)
            markdown = (directory / "report.md").read_text()
            self.assertIn("| vision | manually staged archive `vendor-wuffs` added", markdown)
            self.assertIn('{"name": "vendor-wuffs", "requires": ["vision"]', markdown)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(drift.main(["--observed", *map(str, (FIXTURES / "v1.2.0").glob("*.json"))]), 0)


class CompareTests(unittest.TestCase):
    """Each kind of difference, on the pinned Linux vision model.

    One profile cannot tell which feature a difference belongs to, so these
    compare category, subject and change; the fixture tests cover features.
    """

    def setUp(self):
        self.definition = native_build.load()
        self.model = json.loads((FIXTURES / "v1.2.0/linux-vision.json").read_text())

    def differences(self, edit=None, definition=None):
        model = copy.deepcopy(self.model)
        if edit:
            edit(model)
        return [row[1:] for row in rows(drift.check(definition or self.definition, [model]))]

    def item(self, model, target):
        return next(item for item in model["link"] if item.get("target") == target)

    def test_an_unchanged_model_has_no_difference(self):
        self.assertEqual(self.differences(), [])

    def test_a_removed_archive(self):
        self.assertEqual(self.differences(lambda m: m["link"].remove(self.item(m, "vendor-hash"))),
                         [("manually staged archive", "vendor-hash", "no longer linked")])

    def test_a_renamed_and_a_moved_output(self):
        def edit(model):
            self.item(model, "llama").update(file="libllama-core.a", build_dir="src/core")
        self.assertEqual(self.differences(edit), [
            ("ordinary archive", "llama", "moved output"),
            ("ordinary archive", "llama", "renamed output"),
        ])

    def test_an_archive_upstream_stops_installing(self):
        self.assertEqual(self.differences(lambda m: self.item(m, "ggml-cpu").update(install=[])),
                         [("ordinary archive", "ggml-cpu", "missing installation rule")])

    def test_a_staged_archive_upstream_starts_installing(self):
        self.assertEqual(self.differences(lambda m: self.item(m, "vendor-hash").update(install=["lib"])),
                         [("manually staged archive", "vendor-hash", "now installed")])

    def test_a_reordered_link_line(self):
        def edit(model):
            base = self.item(model, "ggml-base")
            model["link"].remove(base)
            model["link"].insert(0, base)
        self.assertEqual(self.differences(edit), [("link order", "archives", "changed")])

    def test_system_libraries_compare_by_name_and_optional_ones_may_be_absent(self):
        self.assertNotIn({"kind": "system", "link": "dylib=pthread"}, self.model["link"])
        self.assertEqual(self.differences(lambda m: m["link"].append({"kind": "system", "link": "dylib=atomic"})),
                         [("system library", "atomic", "added")])
        self.assertEqual(self.differences(lambda m: m["link"].remove({"kind": "system", "link": "dylib=dl"})),
                         [("system library", "dl", "no longer linked")])

    def test_unrecognized_fragments_and_shared_libraries_are_differences(self):
        def edit(model):
            model["link"].append({"kind": "unrecognized", "fragment": "-Wl,--whole-archive"})
            self.item(model, "llama")["kind"] = "shared"
        self.assertEqual(self.differences(edit), [
            ("ordinary archive", "llama", "no longer linked"),
            ("ordinary archive", "llama", "shared library"),
            ("system library", "-Wl,--whole-archive", "unrecognized"),
        ])

    def test_an_external_build_that_no_longer_runs(self):
        model = json.loads((FIXTURES / "v1.2.0/linux-vulkan.json").read_text())
        model["external_builds"].remove("vulkan-shaders-gen")
        self.assertEqual(rows(drift.check(self.definition, [model])),
                         [("vulkan", "external build", "vulkan-shaders-gen", "no longer run")])

    def test_unknown_observed_schemas_are_refused(self):
        with self.assertRaisesRegex(drift.ProbeError, "schema 2"):
            drift.check(self.definition, [dict(self.model, schema=2)])


class NormalizationTests(unittest.TestCase):
    def test_host_paths_and_flags_reduce_to_library_names(self):
        cases = {
            "-lm": "dylib=m",
            "-pthread": "dylib=pthread",
            "/usr/lib/x86_64-linux-gnu/libvulkan.so": "dylib=vulkan",
            "/opt/sdk/lib/libvulkan.so.1": "dylib=vulkan",
            "/usr/lib/libz.a": "dylib=z",
            "-framework Foundation": "framework=Foundation",
            "-Wl,-framework,Metal": "framework=Metal",
            "/Applications/Xcode.app/SDKs/MacOSX.sdk/System/Library/Frameworks/Accelerate.framework":
                "framework=Accelerate",
            "/Library/Frameworks/MetalKit.framework/MetalKit.tbd": "framework=MetalKit",
        }
        for fragment, expected in cases.items():
            with self.subTest(fragment=fragment):
                self.assertEqual(drift.system_library(fragment), expected)
        self.assertIsNone(drift.system_library("-Wl,--as-needed"))
        self.assertTrue(drift.IGNORED_FLAGS.fullmatch("-Wl,-rpath,/opt/vulkan/lib"))


class CollectTests(unittest.TestCase):
    """collect() reads a File API reply, here a minimal hand-written one."""

    def write(self, root: Path, name: str, document: dict) -> str:
        (root / name).write_text(json.dumps(document))
        return name

    def test_targets_imports_installers_and_external_projects(self):
        with tempfile.TemporaryDirectory() as temporary:
            build = Path(temporary).resolve()
            reply = build / ".cmake/api/v1/reply"
            reply.mkdir(parents=True)
            targets = [
                {"name": "xybrid_probe", "type": "EXECUTABLE", "dependencies": [{"id": "llama"}],
                 "link": {"commandFragments": [
                     {"role": "flags", "fragment": "-O3"},
                     {"role": "libraries", "fragment": "src/libllama.a"},
                     {"role": "libraries", "fragment": "-ldl"},
                     {"role": "libraries", "fragment": "-Wl,-rpath,/opt/sdk/lib"},
                     {"role": "libraries", "fragment": f"{build}/deps/lib/libshaderc.a"},
                     {"role": "libraries", "fragment": "src/libllama.a"},
                     {"role": "libraries", "fragment": "-framework Metal"},
                     {"role": "libraries", "fragment": '"/opt/vulkan sdk/lib/libvulkan.so"'},
                     {"role": "libraries", "fragment": f'"{build}/dir with space/libquoted.a"'},
                 ]}},
                {"name": "llama", "type": "STATIC_LIBRARY", "nameOnDisk": "libllama.a",
                 "artifacts": [{"path": "src/libllama.a"}], "dependencies": [{"id": "deps-build"}],
                 "install": {"destinations": [{"path": "lib"}]}},
                {"name": "deps-build", "type": "UTILITY",
                 "sources": [{"path": "deps-prefix/src/deps-build-stamp/deps-build-done"}]},
            ]
            references = []
            for target in targets:
                name = self.write(reply, f"target-{target['name']}.json", target)
                references.append({"id": target["name"], "jsonFile": name})
            directory = self.write(reply, "directory-deps.json", {"installers": [
                {"type": "file", "destination": "lib",
                 "paths": [{"from": f"{build}/deps/lib/libshaderc.a", "to": "libggml-shaderc.a"}]},
                {"type": "file", "destination": "share", "paths": ["README"]},
            ]})
            codemodel = self.write(reply, "codemodel-v2.json", {"configurations": [
                {"targets": references, "directories": [{"jsonFile": directory}]}]})
            self.write(reply, "index-2026.json", {
                "cmake": {"version": {"string": "3.31.0"}},
                "objects": [{"kind": "codemodel", "jsonFile": codemodel}]})
            model = drift.collect(build)
        self.assertEqual(model["cmake"], "3.31.0")
        self.assertEqual(model["external_builds"], ["deps-build"])
        self.assertEqual(model["link"], [
            {"kind": "archive", "target": "llama", "file": "libllama.a", "build_dir": "src", "install": ["lib"]},
            {"kind": "system", "link": "dylib=dl"},
            {"kind": "imported", "file": "libshaderc.a", "path": "deps/lib/libshaderc.a",
             "install": [{"destination": "lib", "file": "libggml-shaderc.a"}]},
            {"kind": "system", "link": "framework=Metal"},
            {"kind": "system", "link": "dylib=vulkan"},
            {"kind": "imported", "file": "libquoted.a", "path": "dir with space/libquoted.a", "install": []},
        ])

    def test_a_reply_without_the_probe_target_is_an_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            build = Path(temporary)
            reply = build / ".cmake/api/v1/reply"
            reply.mkdir(parents=True)
            codemodel = self.write(reply, "codemodel.json", {"configurations": [{"targets": []}]})
            self.write(reply, "index-1.json", {"objects": [{"kind": "codemodel", "jsonFile": codemodel}]})
            with self.assertRaisesRegex(drift.ProbeError, "no probe target"):
                drift.collect(build)


FAKE_UPSTREAM = {
    "CMakeLists.txt": """\
        cmake_minimum_required(VERSION 3.16)
        project("llama.cpp" C CXX)
        option(LLAMA_BUILD_MTMD "mtmd" OFF)
        add_subdirectory(ggml/src)
        add_subdirectory(src)
        if (LLAMA_BUILD_MTMD)
            add_subdirectory(vendor/hash)
            add_subdirectory(tools/mtmd)
        endif()
        """,
    "ggml/src/CMakeLists.txt": """\
        add_library(ggml-base STATIC base.c)
        add_library(ggml-cpu STATIC cpu.c)
        target_link_libraries(ggml-cpu PRIVATE ggml-base)
        add_library(ggml STATIC ggml.c)
        target_link_libraries(ggml PUBLIC ggml-cpu ggml-base)
        install(TARGETS ggml ggml-base ggml-cpu ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
        """,
    "src/CMakeLists.txt": """\
        add_library(llama STATIC llama.c)
        target_link_libraries(llama PUBLIC ggml)
        install(TARGETS llama ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
        """,
    "vendor/hash/CMakeLists.txt": "add_library(vendor-hash STATIC hash.c)\n",
    "tools/mtmd/CMakeLists.txt": """\
        add_library(mtmd STATIC mtmd.c)
        target_link_libraries(mtmd PRIVATE llama vendor-hash)
        install(TARGETS mtmd ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
        """,
}

FAKE_DEFINITION = {
    "schema": 1,
    "features": {"vision": "mtmd"},
    "cmake": [{"name": "CMAKE_INSTALL_LIBDIR", "value": "lib"},
              {"name": "LLAMA_BUILD_MTMD", "feature": "vision"}],
    "archives": [
        {"name": "mtmd", "requires": ["vision"], "build_dir": "tools/mtmd", "install": "upstream"},
        {"name": "llama", "build_dir": "src", "install": "upstream"},
        {"name": "ggml", "ggml": True, "build_dir": "ggml/src", "install": "upstream"},
        {"name": "ggml-cpu", "ggml": True, "build_dir": "ggml/src", "install": "upstream"},
        {"name": "ggml-base", "ggml": True, "build_dir": "ggml/src", "install": "upstream"},
        {"name": "vendor-hash", "requires": ["vision"], "build_dir": "vendor/hash", "install": "stage"},
    ],
    "system_libraries": [],
    "feature_sets": {"base": {"features": []}, "vision": {"features": ["vision"]}},
    "archive_names": {"unix": {"default": "lib{name}.a"}},
    "platforms": {"x86_64-unknown-linux-gnu": {"os": "linux", "publish": ["base", "vision"]}},
}


@unittest.skipUnless(shutil.which("cmake") and drift.host_platform.system() in ("Linux", "Darwin"),
                     "needs cmake on Linux or macOS")
class ProbeTests(unittest.TestCase):
    """The real CMake run: probe injection, File API query and comparison."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "upstream"
        for name, text in FAKE_UPSTREAM.items():
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(text))
        for name in ("ggml/src/base.c", "ggml/src/cpu.c", "ggml/src/ggml.c", "src/llama.c",
                     "vendor/hash/hash.c", "tools/mtmd/mtmd.c"):
            (self.source / name).write_text("int placeholder_%s;\n" % Path(name).stem)
        self.definition = native_build.parse(json.dumps(FAKE_DEFINITION).encode())

    def tearDown(self):
        self.temporary.cleanup()

    def probe(self):
        profiles = drift.profiles_for(self.definition, drift.host_os())
        return [drift.probe(self.definition, profile, self.source, self.root / "work") for profile in profiles]

    def test_a_matching_upstream_has_no_difference(self):
        models = self.probe()
        self.assertEqual([model["feature_set"] for model in models], ["base", "vision"])
        vision = models[1]
        self.assertEqual([item.get("target") for item in vision["link"] if item["kind"] == "archive"],
                         ["mtmd", "llama", "ggml", "ggml-cpu", "ggml-base", "vendor-hash"])
        self.assertEqual(drift.check(self.definition, models), [])

    def test_a_new_archive_upstream_does_not_install_is_reported_for_vision(self):
        (self.source / "vendor/wuffs").mkdir(parents=True)
        (self.source / "vendor/wuffs/wuffs.c").write_text("int wuffs;\n")
        (self.source / "vendor/wuffs/CMakeLists.txt").write_text("add_library(vendor-wuffs STATIC wuffs.c)\n")
        with (self.source / "CMakeLists.txt").open("a") as stream:
            stream.write("if (LLAMA_BUILD_MTMD)\n    add_subdirectory(vendor/wuffs)\n"
                         "    target_link_libraries(mtmd PRIVATE vendor-wuffs)\nendif()\n")
        differences = drift.check(self.definition, self.probe())
        self.assertEqual(rows(differences), [("vision", "manually staged archive", "vendor-wuffs", "added")])
        self.assertEqual(differences[0].suggestion, {"name": "vendor-wuffs", "requires": ["vision"],
                                                     "build_dir": "vendor/wuffs", "install": "stage"})

    def test_a_configure_failure_names_the_profile(self):
        (self.source / "src/CMakeLists.txt").write_text("message(FATAL_ERROR \"upstream broke\")\n")
        with self.assertRaisesRegex(drift.ProbeError, r"/base: CMake could not configure(.|\n)*upstream broke"):
            self.probe()


if __name__ == "__main__":
    unittest.main()
