"""crates/llama-cpp-sys/native-build.json: validation, resolution and the published matrix."""

import contextlib
import copy
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import native_build  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
PUBLISHER = ROOT / ".github/workflows/build-natives.yml"


def archive_bytes(data: bytes = b"\x00" * 5) -> bytes:
    """A static archive holding one member with `data`, padded as ar pads it."""
    header = (b"member.o/".ljust(16) + b"0".ljust(12) + b"0".ljust(6) + b"0".ljust(6)
              + b"644".ljust(8) + str(len(data)).encode().ljust(10) + b"`\n")
    assert len(header) == native_build.MEMBER_HEADER
    return native_build.ARCHIVE_MAGIC + header + data + b"\n" * (len(data) % 2)


def raw_definition() -> dict:
    return json.loads(native_build.DEFINITION.read_text())


def parse(raw: dict) -> native_build.Definition:
    return native_build.parse(json.dumps(raw).encode())


def shipped_archives(target: str, feature_set: str) -> set[str]:
    """The archives each published slice held before native-build.json existed.

    This is build.rs's former required_archives(): the base four, ggml-metal
    on Apple, mtmd and vendor-hash with vision, MSVC naming on Windows. Vision
    gained vendor-wuffs with llama.cpp v1.2.0.
    """
    windows = "windows" in target
    prefix, suffix = ("", ".lib") if windows else ("lib", ".a")
    names = ["llama", "ggml", "ggml-base", "ggml-cpu"]
    if "apple" in target:
        names.append("ggml-metal")
    if feature_set == "vision":
        names += ["mtmd", "vendor-hash", "vendor-wuffs"]
    return {f"{prefix}{name}{suffix}" for name in names}


def workflow_matrix(text: str) -> set[tuple[str, str]]:
    """The (target, feature set) pairs build-natives.yml publishes."""
    matrix = text[text.index("      matrix:\n"):text.index("    steps:\n")]
    features = re.search(r"^\s+feature: \[([^\]]*)\]", matrix, re.M)
    targets = re.search(r"^\s+target:\n((?:\s+- [\w-]+\n)+)", matrix, re.M)
    if features is None or targets is None:
        raise AssertionError("cannot read build-natives.yml's feature x target matrix")
    feature_sets = [item.strip() for item in features[1].split(",")]
    names = re.findall(r"- ([\w-]+)", targets[1])
    return {(target, feature_set) for target in names for feature_set in feature_sets}


class CommittedDefinitionTests(unittest.TestCase):
    def setUp(self):
        self.definition = native_build.load()

    def test_the_committed_definition_is_valid(self):
        self.assertEqual(len(self.definition.sha256), 64)
        self.assertEqual(self.definition.features, ("vision", "metal", "accelerate", "vulkan"))

    def test_every_published_slice_keeps_the_archives_it_shipped_with(self):
        matrix = native_build.publish_matrix(self.definition)
        self.assertEqual(len(matrix), 20)
        for target, feature_set in matrix:
            with self.subTest(target=target, feature_set=feature_set):
                profile = native_build.published_profile(self.definition, target, feature_set)
                self.assertEqual(set(profile.files), shipped_archives(target, feature_set))

    def test_the_publisher_workflow_builds_exactly_the_published_matrix(self):
        self.assertEqual(workflow_matrix(PUBLISHER.read_text()),
                         set(native_build.publish_matrix(self.definition)))

    def test_apple_slices_link_metal_and_accelerate(self):
        profile = native_build.published_profile(self.definition, "aarch64-apple-ios-sim", "base")
        self.assertEqual(profile.features, ("metal", "accelerate"))
        self.assertIn(("GGML_METAL", "ON"), profile.cmake)
        self.assertIn(("GGML_ACCELERATE", "ON"), profile.cmake)
        self.assertIn("framework=MetalKit", profile.ggml_link)

    def test_android_alone_turns_llamafile_off(self):
        android = dict(native_build.published_profile(self.definition, "aarch64-linux-android", "base").cmake)
        linux = dict(native_build.published_profile(self.definition, "x86_64-unknown-linux-gnu", "base").cmake)
        self.assertEqual(android["GGML_LLAMAFILE"], "OFF")
        self.assertNotIn("GGML_LLAMAFILE", linux)

    def test_vision_stages_the_archives_upstream_does_not_install(self):
        profile = native_build.published_profile(self.definition, "x86_64-pc-windows-msvc", "vision")
        self.assertEqual([archive.file for archive in profile.archives if archive.staged],
                         ["vendor-hash.lib", "vendor-wuffs.lib"])
        self.assertEqual(native_build.resolve(self.definition, "linux", ["vision"]).cmake[-1],
                         ("LLAMA_BUILD_MTMD", "ON"))

    def test_mingw_drops_the_prefix_inside_ggml_only(self):
        files = native_build.resolve(self.definition, "windows", ["vision"], "mingw").files
        self.assertEqual(files, ["libmtmd.a", "libllama.a", "ggml.a", "ggml-cpu.a", "ggml-base.a",
                                 "libvendor-hash.a", "libvendor-wuffs.a"])

    def test_shared_ggml_link_is_ordered_archives_then_system_libraries(self):
        profile = native_build.resolve(self.definition, "linux", ["vulkan"])
        self.assertEqual(profile.ggml_link, [
            "static=ggml", "static=ggml-cpu", "static=ggml-vulkan", "static=ggml-base",
            "static=ggml-vulkan-shaderc-combined", "dylib=dl", "dylib=m", "dylib=pthread", "dylib=vulkan",
        ])

    def test_vulkan_feature_sets_are_linux_only(self):
        with self.assertRaisesRegex(native_build.DefinitionError, "not supported on macos"):
            native_build.feature_set_features(self.definition, "macos", "vulkan")

    def test_the_published_profiles_cargo_is_tested_against_are_current(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = native_build.main(["profiles", "--check", str(native_build.PROFILES)])
        self.assertEqual(status, 0, stderr.getvalue())

    def test_an_imported_archive_builds_under_its_stem_and_links_under_its_name(self):
        archives = native_build.resolve(self.definition, "linux", ["vulkan"]).archives
        archive = next(archive for archive in archives if archive.name == "ggml-vulkan-shaderc-combined")
        self.assertEqual((archive.file, archive.build_file),
                         ("libggml-vulkan-shaderc-combined.a", "libshaderc_combined.a"))


class SyntheticArchiveTests(unittest.TestCase):
    """One definition edit reaches every published consumer of the definition."""

    def test_a_new_vision_archive_reaches_every_vision_slice_and_no_other(self):
        raw = raw_definition()
        raw["archives"].append({"name": "vendor-synthetic", "requires": ["vision"],
                                "build_dir": "vendor/synthetic", "install": "stage"})
        definition = parse(raw)
        for target, feature_set in native_build.publish_matrix(definition):
            with self.subTest(target=target, feature_set=feature_set):
                profile = native_build.published_profile(definition, target, feature_set)
                staged = [archive.name for archive in profile.archives if archive.staged]
                if feature_set == "vision":
                    self.assertEqual(staged, ["vendor-hash", "vendor-wuffs", "vendor-synthetic"])
                else:
                    self.assertEqual(staged, [])
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "include").mkdir()
            (directory / "lib").mkdir()
            for name in native_build.published_profile(native_build.load(), "aarch64-apple-darwin", "vision").files:
                (directory / "lib" / name).write_bytes(archive_bytes())
            self.assertEqual(native_build.slice_problems(definition, directory, "aarch64-apple-darwin", "vision"),
                             ["required archive libvendor-synthetic.a is missing"])


class SliceCheckTests(unittest.TestCase):
    def setUp(self):
        self.definition = native_build.load()
        self.temporary = tempfile.TemporaryDirectory()
        self.slice = Path(self.temporary.name)
        (self.slice / "include").mkdir()
        (self.slice / "lib").mkdir()
        self.files = native_build.published_profile(self.definition, "x86_64-unknown-linux-gnu", "vision").files
        for name in self.files:
            (self.slice / "lib" / name).write_bytes(archive_bytes())

    def tearDown(self):
        self.temporary.cleanup()

    def problems(self):
        return native_build.slice_problems(self.definition, self.slice, "x86_64-unknown-linux-gnu", "vision")

    def test_a_complete_slice_passes_from_lib_or_lib64(self):
        self.assertEqual(self.problems(), [])
        (self.slice / "lib64").mkdir()
        (self.slice / "lib/libllama.a").rename(self.slice / "lib64/libllama.a")
        self.assertEqual(self.problems(), [])

    def test_missing_empty_and_non_archive_files_are_named(self):
        (self.slice / "lib/libvendor-hash.a").unlink()
        (self.slice / "lib/libmtmd.a").write_bytes(b"")
        (self.slice / "lib/libllama.a").write_bytes(b"<html>rate limited</html>")
        self.assertEqual(self.problems(), [
            "required archive libmtmd.a is empty",
            "required archive libllama.a is not a static archive",
            "required archive libvendor-hash.a is missing",
        ])

    def test_an_archive_with_no_members_is_named(self):
        (self.slice / "lib/libggml-cpu.a").write_bytes(native_build.ARCHIVE_MAGIC)
        self.assertEqual(self.problems(), ["required archive libggml-cpu.a holds no members"])

    def test_an_archive_whose_first_member_is_not_whole_is_named(self):
        whole = archive_bytes(b"x" * 64)
        broken = {
            "libllama.a": native_build.ARCHIVE_MAGIC + b"garbage that is no member header" * 3,
            "libggml.a": whole[:-10],  # the member runs past the end of the file
            "libggml-cpu.a": whole[:len(native_build.ARCHIVE_MAGIC) + 30],  # the header is cut short
            "libggml-base.a": whole.replace(b"`\n", b"  ", 1),  # the header lost its terminator
        }
        for name, data in broken.items():
            (self.slice / "lib" / name).write_bytes(data)
        self.assertEqual(self.problems(), [f"required archive {name} holds no members"
                                           for name in self.files if name in broken])

    def test_headers_are_required(self):
        (self.slice / "include").rmdir()
        self.assertEqual(self.problems(), ["no include/ directory"])

    def test_the_cli_fails_an_incomplete_slice(self):
        (self.slice / "lib/libggml-base.a").unlink()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = native_build.main(["check-slice", str(self.slice), "x86_64-unknown-linux-gnu", "vision"])
        self.assertEqual(status, 1)
        self.assertIn("required archive libggml-base.a is missing", stderr.getvalue())

    def test_a_feature_set_the_target_cannot_build_is_refused(self):
        with self.assertRaisesRegex(native_build.DefinitionError, "not supported on windows"):
            native_build.slice_problems(self.definition, self.slice, "x86_64-pc-windows-msvc", "vulkan")
        with self.assertRaisesRegex(native_build.DefinitionError, "not a platform"):
            native_build.slice_problems(self.definition, self.slice, "riscv64gc-unknown-linux-gnu", "base")

    def test_an_unpublished_but_supported_slice_is_checked(self):
        self.assertEqual(
            native_build.slice_problems(self.definition, self.slice, "x86_64-unknown-linux-gnu", "vision-vulkan"),
            ["required archive libggml-vulkan.a is missing",
             "required archive libggml-vulkan-shaderc-combined.a is missing"])


# A select arm keyed by a rules_rs platform: its triple and its value, a list
# literal or the name of a list defined in the same file.
PLATFORM_ARM = re.compile(
    r'"@rules_rs//rs/platforms/config:([\w-]+)":\s*(\[[^\]]*\]|[A-Z_][A-Z0-9_]*)')


def platform_arms(build_file: Path) -> dict[str, str]:
    """Each platform arm's value text in a BUILD file, list names resolved."""
    text = build_file.read_text()
    arms = {}
    for triple, value in PLATFORM_ARM.findall(text):
        if not value.startswith("["):
            definition = re.search(rf"^{value} = (\[[^\]]*\])", text, re.M)
            if definition is None:
                raise AssertionError(f"{build_file}: cannot resolve {value}")
            value = definition[1]
        arms.setdefault(triple, "")
        arms[triple] += value
    return arms


class BazelConsumerTests(unittest.TestCase):
    """The Bazel targets that read the definition, or must agree with it."""

    def setUp(self):
        self.vision = {target for target, entry in native_build.load().platforms.items()
                       if entry.bazel is not None and "vision" in entry.bazel}

    def test_the_crates_that_wrap_mtmd_take_their_vision_platforms_from_the_definition(self):
        for path in ("crates/llama-cpp-sys/BUILD.bazel", "crates/xybrid-llama/BUILD.bazel"):
            with self.subTest(path=path):
                text = (ROOT / path).read_text()
                self.assertIn("LLAMA_VISION_PLATFORMS", text)
                self.assertNotRegex(text, r"(?m)^_VISION_PLATFORMS = \[")

    def test_the_sdk_presets_enable_vision_only_where_llama_cpp_builds_it(self):
        # xybrid-core and xybrid-sdk name their shipped presets by hand. Their
        # vision code calls into xybrid_llama's, which exists only on the
        # definition's vision platforms: a preset beyond them fails to compile.
        for path in ("crates/xybrid-core/BUILD.bazel", "crates/xybrid-sdk/BUILD.bazel"):
            with self.subTest(path=path):
                enabled = {triple for triple, value in platform_arms(ROOT / path).items()
                           if '"llm-llamacpp-vision"' in value}
                self.assertGreaterEqual(len(enabled), 8, "the presets' vision arms were not found")
                self.assertLessEqual(enabled, self.vision,
                                     "enable llm-llamacpp-vision only where native-build.json builds vision")


class ValidationTests(unittest.TestCase):
    def assert_rejected(self, edit, message):
        raw = raw_definition()
        edit(raw)
        with self.assertRaisesRegex(native_build.DefinitionError, message):
            parse(raw)

    def test_unknown_keys_are_rejected_not_ignored(self):
        self.assert_rejected(lambda raw: raw["archives"][0].update(instal="stage"), r"unknown keys \['instal'\]")
        self.assert_rejected(lambda raw: raw.update(extra=1), r"unknown keys \['extra'\]")

    def test_names_must_refer_to_defined_features(self):
        self.assert_rejected(lambda raw: raw["archives"][0].update(requires=["vison"]), "unknown values")
        self.assert_rejected(lambda raw: raw["cmake"].append({"name": "GGML_X", "feature": "cuda"}),
                             "unknown feature 'cuda'")

    def test_an_archive_or_option_may_appear_once(self):
        self.assert_rejected(lambda raw: raw["archives"].append(copy.deepcopy(raw["archives"][1])),
                             r"names \['llama'\] more than once")
        self.assert_rejected(lambda raw: raw["cmake"].append({"name": "GGML_NATIVE", "value": "ON"}),
                             r"names \['GGML_NATIVE'\] more than once")

    def test_staging_paths_stay_inside_the_build_tree(self):
        self.assert_rejected(lambda raw: raw["archives"][0].update(build_dir="../outside"), "inside the build tree")
        self.assert_rejected(lambda raw: raw["archives"][0].update(build_dir="/abs"), "inside the build tree")

    def test_a_build_dir_has_one_spelling(self):
        # The drift check compares directories as text, so "src/" would read as a move.
        for spelling in ("tools/mtmd/", "./tools/mtmd", "tools//mtmd", "tools/./mtmd"):
            with self.subTest(spelling=spelling):
                self.assert_rejected(lambda raw: raw["archives"][0].update(build_dir=spelling),
                                     "build_dir must be written 'tools/mtmd'")

    def test_install_must_be_upstream_or_stage(self):
        self.assert_rejected(lambda raw: raw["archives"][0].update(install="copy"), "install must be one of")

    def test_an_option_is_constant_or_follows_a_feature(self):
        self.assert_rejected(lambda raw: raw["cmake"][0].update(feature="vision"), "exactly one of value and feature")
        # A null selector would silently resolve OFF, Metal included.
        self.assert_rejected(lambda raw: raw["cmake"].append({"name": "GGML_X", "feature": None}),
                             r"cmake\[\d+\]\.feature: expected a non-empty string")

    def test_naming_patterns_hold_the_name_once(self):
        self.assert_rejected(lambda raw: raw["archive_names"]["msvc"].update(default="ggml.lib"),
                             "must contain {name} exactly once")

    def test_a_platform_cannot_publish_a_feature_set_its_os_lacks(self):
        self.assert_rejected(lambda raw: raw["platforms"]["aarch64-apple-darwin"].update(publish=["vulkan"]),
                             "which macos does not support")

    def test_a_platform_follows_its_triple_as_cargo_reads_it(self):
        self.assert_rejected(lambda raw: raw["platforms"]["aarch64-apple-ios"].update(os="macos"),
                             "is not the triple's OS, 'ios'")
        self.assert_rejected(lambda raw: raw["platforms"]["x86_64-pc-windows-gnu"].update(archive_names="msvc"),
                             "is not the triple's, 'mingw'")

    def test_only_schema_1_is_understood(self):
        self.assert_rejected(lambda raw: raw.update(schema=2), "understands schema 1")

    def test_notes_are_allowed_on_records(self):
        raw = raw_definition()
        raw["archives"][0]["note"] = "why it is here"
        parse(raw)
        raw["archives"][0]["note"] = 5
        with self.assertRaisesRegex(native_build.DefinitionError, "note"):
            parse(raw)


if __name__ == "__main__":
    unittest.main()
