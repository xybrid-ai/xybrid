"""Offline checks of the speech engine's isolation (bazel/zzz/isolate.bzl).

No Bazel, NDK, Xcode or engine bytes. The API list must match the Rust
declarations, all slices must reach zzz-sys only through the
isolation, the rule's Starlark (a Python-compatible subset) must pick exactly
one static archive, and isolate_engine.sh / isolate_engine_macho.sh run
against fake tools to prove their checks fail closed without printing private
symbol names. The real tools run in the self-tests (bazel/zzz/selftest):
bazel.yml builds the ELF and COFF tests, build-apple.yml the Mach-O one. Python 3.9+,
standard library only.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "bazel/zzz/isolate_engine.sh"
MACHO_SCRIPT = ROOT / "bazel/zzz/isolate_engine_macho.sh"
ANDROID_ENGINE = "//bazel/zzz:android_engine"
# The isolated engines and the raw slice each one takes.
ISOLATED = {
    "android": ("android_engine", "zzz_android"),
    "linux": ("linux_engine", "zzz_linux"),
    "linux_arm64": ("linux_arm64_engine", "zzz_linux_arm64"),
    "macos": ("macos_engine", "zzz_macos"),
    "ios": ("ios_engine", "zzz_ios"),
    "ios_sim": ("ios_sim_engine", "zzz_ios_sim"),
    "windows": ("windows_engine", "zzz_windows"),
}
SECRET = "secret_engine_symbol"
SECRET_HELPER = SECRET + "_helper"


class RuleFailure(Exception):
    pass


def fail(message):
    raise RuleFailure(message)


def isolate_bzl():
    namespace = {
        "load": lambda *a, **kw: None, "fail": fail, "struct": types.SimpleNamespace,
        "rule": lambda **kw: kw, "Label": str, "use_cc_toolchain": lambda: [],
        "attr": types.SimpleNamespace(string_list=lambda **kw: kw, label_list=lambda **kw: kw,
                                      label=lambda **kw: kw,
                                      string=lambda **kw: kw, bool=lambda **kw: kw),
        "CcInfo": "CcInfo",
        "apple_support": types.SimpleNamespace(action_required_attrs=lambda: {"_xcode_config": {}},
                                               platform_constraint_attrs=lambda: {"_ios_constraint": {}}),
        "ACTION_NAMES": types.SimpleNamespace(cpp_link_static_library="c++-link-static-library"),
        "apple_common": types.SimpleNamespace(
            XcodeVersionConfig="XcodeVersionConfig", platform_type=types.SimpleNamespace(ios="ios"),
            platform=types.SimpleNamespace(macos="macos", ios_device="ios_device", ios_simulator="ios_simulator")),
    }
    path = ROOT / "bazel/zzz/isolate.bzl"
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    return namespace


API = isolate_bzl()["ZZZ_EMBED_API"]


def rust_api():
    """The extern "C" functions of static_functions() in crates/zzz-sys/src/api.rs."""
    text = (ROOT / "crates/zzz-sys/src/api.rs").read_text()
    body = text[text.index("fn static_functions() -> Functions {"):]
    block = body[body.index('extern "C" {'):body.index("\n    }\n")]
    return re.findall(r"\bfn (\w+)\(", block)


class Select:
    def __init__(self, arms):
        self.arms = arms

    def __radd__(self, other):
        return list(other) + [self]


def build_calls(relative, **names):
    """Runs a BUILD file; returns {target name: kwargs} of every rule call."""
    calls = {}

    def capture(**kwargs):
        calls[kwargs["name"]] = kwargs

    namespace = {"load": lambda *a, **kw: None, "glob": lambda *a, **kw: [], "select": Select,
                 "exports_files": lambda *a, **kw: None, "alias": capture, "XYBRID_VERSION": "test",
                 "all_crate_deps": lambda **kw: [], "ZZZ_EMBED_API": API,
                 "LINUX_ELF_TOOLS": isolate_bzl()["LINUX_ELF_TOOLS"],
                 "COFF_TOOLS": isolate_bzl()["COFF_TOOLS"],
                 "selects": types.SimpleNamespace(config_setting_group=capture)}
    for rule in ("config_setting", "rust_library", "cc_library", "cc_binary", "zzz_isolated_engine",
                 "isolation_selftest", "macho_isolation_selftest", "genrule"):
        namespace[rule] = capture
    namespace.update(names)
    path = ROOT / relative
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    return calls


class WiringTests(unittest.TestCase):
    def test_api_is_exactly_the_rust_declarations(self):
        self.assertEqual(8, len(API))
        self.assertEqual(len(API), len(set(API)))
        self.assertTrue(all(name.startswith("zzz_embed_") for name in API))
        self.assertEqual(sorted(rust_api()), sorted(API))

    def test_android_engine_isolates_the_pinned_slice(self):
        engine = build_calls("bazel/zzz/BUILD.bazel")["android_engine"]
        self.assertEqual("@zzz_android//:zzz", engine["engine"])
        self.assertIs(API, engine["api"])
        # Wildcard analysis must never reach @zzz_android without a staged slice.
        self.assertEqual(["manual"], engine["tags"])
        # rules_rust also configures zzz-sys's deps in the exec configuration;
        # an incompatible dep there would make the flag-on AAR incompatible.
        self.assertNotIn("target_compatible_with", engine)
        self.assertEqual(["//crates/zzz-sys:__pkg__"], engine["visibility"])

    def test_apple_engines_isolate_the_pinned_slices_as_macho(self):
        calls = build_calls("bazel/zzz/BUILD.bazel")
        for setting in ("ios", "ios_sim", "macos"):
            name, repository = ISOLATED[setting]
            with self.subTest(engine=name):
                engine = calls[name]
                self.assertEqual(f"@{repository}//:zzz", engine["engine"])
                self.assertIs(API, engine["api"])
                self.assertEqual(("macho", "arm64"), (engine["object_format"], engine["arch"]))
                self.assertEqual(["manual"], engine["tags"])
                self.assertNotIn("target_compatible_with", engine)
                self.assertEqual(["//crates/zzz-sys:__pkg__"], engine["visibility"])
        # The Android engine stays ELF (the rule's default format).
        self.assertNotIn("object_format", calls["android_engine"])
        self.assertNotIn("arch", calls["android_engine"])

    def test_only_the_fake_engines_print_tool_diagnostics(self):
        # A real engine's ld/nm/objcopy diagnostics can name its private symbols.
        for name, call in build_calls("bazel/zzz/BUILD.bazel").items():
            self.assertNotIn("public_diagnostics", call, name)
        calls = build_calls("bazel/zzz/selftest/BUILD.bazel")
        for name in ("fake_engine_isolated", "fake_engine_apple_isolated"):
            self.assertIn(calls[name]["engine"], (":fake_engine", ":fake_engine_apple"), name)
            self.assertIs(True, calls[name]["public_diagnostics"], name)
        # Nor may a build setting or a workflow export the variable to every action.
        configs = [ROOT / ".bazelrc", *sorted((ROOT / ".github").rglob("*.yml"))]
        for path in configs:
            self.assertNotIn("ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS", path.read_text(), path)

    def test_desktop_smokes_use_the_release_isolation_tools(self):
        real = build_calls("bazel/zzz/BUILD.bazel")
        smoke = build_calls("bazel/zzz/selftest/BUILD.bazel")
        for name in ("linux_engine", "linux_arm64_engine"):
            tools = real[name]["elf_tools"]
            self.assertEqual(["@llvm//tools:" + tool for tool in
                              ("ld.lld", "llvm-objcopy", "llvm-nm", "llvm-ar")], tools)
            self.assertEqual(tools, smoke["linux_selftest"]["elf_tools"])
        self.assertNotIn("elf_tools", real["android_engine"])
        for arg in ("object_format", "arch", "api"):
            self.assertEqual(real["macos_engine"][arg], smoke["macos_selftest"][arg])
        windows = real["windows_engine"]
        self.assertEqual(("coff", "@zzz_windows//:zzz", API),
                         (windows["object_format"], windows["engine"], windows["api"]))
        self.assertEqual(["manual"], windows["tags"])
        self.assertEqual(["//crates/zzz-sys:__pkg__"], windows["visibility"])
        self.assertEqual(windows["coff_tools"], smoke["windows_selftest"]["tools"][2:5])
        self.assertIn(" ".join(API), smoke["windows_selftest"]["cmd"])

    def test_zzz_sys_isolates_every_archive(self):
        deps = build_calls("crates/zzz-sys/BUILD.bazel")["xybrid_zzz_sys"]["deps"]
        arms = next(part for part in deps if isinstance(part, Select)).arms
        self.assertEqual([ANDROID_ENGINE], arms["//bazel/zzz:android_enabled"])
        for setting, (name, _) in ISOLATED.items():
            self.assertEqual([f"//bazel/zzz:{name}"], arms[f"//bazel/zzz:{setting}_enabled"])
        # Only the isolation rules may link the raw archives.
        tracked = subprocess.run(["git", "ls-files", "-z", "--", "*BUILD.bazel", "*BUILD", "*.bzl"], cwd=ROOT,
                                 capture_output=True, check=True).stdout.decode().split("\0")
        for _, repository in ISOLATED.values():
            raw = [relative for relative in filter(None, tracked)
                   if f'"@{repository}//:zzz"' in (ROOT / relative).read_text(errors="replace")]
            self.assertEqual(["bazel/zzz/BUILD.bazel"], raw, repository)

    def test_selftest_exercises_the_real_api_and_the_canary_names(self):
        calls = build_calls("bazel/zzz/selftest/BUILD.bazel")
        selftest = calls["selftest"]
        self.assertIs(API, selftest["api"])
        self.assertIs(API, calls["fake_engine_isolated"]["api"])
        for name in ("memcpy", "strlen", "expf"):
            self.assertIn(name, selftest["local"])
            self.assertIn(name, selftest["imports"])
        self.assertIn("write", selftest["undefined"])
        source = (ROOT / "bazel/zzz/selftest/fake_engine.c").read_text()
        for name in API + ["memcpy", "strlen", "expf"]:
            self.assertRegex(source, rf"\b{name}\([^;]*\)\s*\{{", name)
        # The dead member: its plain .text would merge with fake_engine.c's
        # live one without ld -r --unique, and its unresolved call would then
        # fail the --gc-sections/--no-undefined link of the library.
        engine = calls["fake_engine"]
        self.assertEqual(["fake_engine.c", "fake_engine_unused.c"], engine["srcs"])
        for flag in ("-fno-function-sections", "-fno-data-sections", "-faddrsig"):
            self.assertIn(flag, engine["copts"])
        for flag in ("-Wl,--gc-sections", "-Wl,--no-undefined"):
            self.assertIn(flag, calls["libselftest.so"]["linkopts"])
        self.assertEqual(["fake_engine_unresolved"], selftest["collected"])
        self.assertIn("fake_engine_unused", selftest["local"])
        unused = (ROOT / "bazel/zzz/selftest/fake_engine_unused.c").read_text()
        self.assertIn("extern void fake_engine_unresolved(void);", unused)
        self.assertIn("void fake_engine_unused(void) { fake_engine_unresolved(); }", unused)
        for other in ("fake_engine.c", "host.c"):
            self.assertNotIn("fake_engine_unresolved", (ROOT / "bazel/zzz/selftest" / other).read_text())
        # Android 10's native TLS only: never in a host or API-28 build.
        for name in ("fake_engine", "fake_engine_isolated", "libselftest.so", "selftest"):
            self.assertIn("//bazel/toolchains/android:api29", calls[name]["target_compatible_with"])

    def test_apple_selftest_runs_the_same_fixture_through_the_macho_isolation(self):
        calls = build_calls("bazel/zzz/selftest/BUILD.bazel")
        selftest, ios = calls["apple_selftest"], calls["selftest"]
        # The same fixture and expectations as the ELF self-test.
        for key in ("api", "collected", "imports", "local", "undefined"):
            self.assertEqual(ios[key], selftest[key], key)
        engine = calls["fake_engine_apple"]
        self.assertEqual(calls["fake_engine"]["srcs"], engine["srcs"])
        self.assertIn("-fno-common", engine["copts"])
        # The real iOS engine's link flags (bazel/zzz/repositories.bzl).
        self.assertEqual(["-lSystem"], engine["linkopts"])
        isolated = calls["fake_engine_apple_isolated"]
        self.assertEqual((":fake_engine_apple", "macho", "arm64"),
                         (isolated["engine"], isolated["object_format"], isolated["arch"]))
        self.assertIs(API, isolated["api"])
        library = calls["libselftest_apple.dylib"]
        self.assertTrue(library["linkshared"])
        self.assertIn("-Wl,-dead_strip", library["linkopts"])
        self.assertEqual([":fake_engine_apple_isolated"], library["deps"])
        self.assertEqual((":fake_engine_apple", ":fake_engine_apple_isolated", ":libselftest_apple.dylib"),
                         (selftest["raw"], selftest["engine"], selftest["library"]))
        # The Apple-silicon simulator only: incompatible everywhere else.
        for name in ("fake_engine_apple", "fake_engine_apple_isolated", "libselftest_apple.dylib",
                     "apple_selftest"):
            self.assertEqual(["@platforms//os:ios", "@platforms//cpu:aarch64",
                              "@build_bazel_apple_support//constraints:simulator"],
                             calls[name]["target_compatible_with"], name)

    def test_build_apple_yml_builds_the_apple_selftest_without_secrets(self):
        text = (ROOT / ".github/workflows/build-apple.yml").read_text()
        steps = text.split("\n      - name: ")
        step = next(block for block in steps if "//bazel/zzz/selftest:apple_selftest" in block)
        # Built through the lane's BuildBuddy fallback, which adds the cache
        # config ($REMOTE, empty without a key) and retries only BuildBuddy's
        # exits, as for the XCFramework; a failed selftest (any other exit)
        # ends the step at once. Check both actual target toolchains.
        self.assertEqual([], re.findall(r"\bbazelisk build\b.*", step))
        builds = re.findall(r"\n +(tools/scripts/bazel-remote-fallback\.sh .*)", step)
        self.assertEqual(["tools/scripts/bazel-remote-fallback.sh build --config=ios-sim "
                          "//bazel/zzz/selftest:apple_selftest",
                          "tools/scripts/bazel-remote-fallback.sh build --config=macos-metal -c opt "
                          "//bazel/zzz/selftest:macos_selftest"], builds)
        for line in ("set -euo pipefail", "cat bazel-bin/bazel/zzz/selftest/apple_selftest.txt"):
            self.assertIn(line, step)
        self.assertLess(step.index("bazel-remote-fallback.sh"), step.index("cat bazel-bin/"))
        # A fake engine: no step sees a secret, and the lane binds no engine
        # environment or credential.
        self.assertNotIn("secrets.", step)
        self.assertNotIn("secrets.ZZZ_", text)
        self.assertNotIn("environment:", text)
        self.assertNotIn("        if:", step)

    def test_scripts_are_executable_in_git(self):
        # Bazel runs these as action executables, so a checkout must keep the bit.
        for relative in ("bazel/zzz/isolate_engine.sh", "bazel/zzz/isolate_engine_macho.sh",
                         "bazel/zzz/isolate_engine_coff.sh", "bazel/zzz/selftest/check_coff.sh",
                         "bazel/zzz/selftest/check.sh", "bazel/zzz/selftest/check_macho.sh"):
            mode = subprocess.run(["git", "ls-files", "-s", "--", relative], cwd=ROOT, capture_output=True,
                                  check=True).stdout.decode().split(" ", 1)[0]
            self.assertEqual("100755", mode, relative)
            self.assertTrue(os.access(ROOT / relative, os.X_OK), relative)

    def test_bazel_yml_builds_the_selftest_without_secrets(self):
        text = (ROOT / ".github/workflows/bazel.yml").read_text()
        steps = text.split("\n      - name: ")
        step = next(block for block in steps if "//bazel/zzz/selftest" in block)
        self.assertIn("tools/scripts/tests/test_zzz_isolation.py", step)
        self.assertIn("//bazel/zzz/selftest:windows_selftest", step)
        # The AAR's arm64 platform (API 29, native TLS), built on the runner:
        # fork PRs have no RBE secret, and the step has no condition on one.
        self.assertIn("\n          bazelisk build --platforms=//bazel/ggml:android_arm64_cpu_variants "
                      "//bazel/zzz/selftest\n", step)
        self.assertNotIn("--config=remote", step)
        self.assertNotIn("        if:", step)
        # (b) proves the arm64 slice reaches the engine through the isolation.
        self.assertIn('"//bazel/zzz:android_engine"', step)
        # The Linux runner must reach the missing macOS slice without resolving Metal.
        configs = re.findall(r"require_engine macos \S+ --config=(\S+)", step)
        self.assertEqual({"macos"}, set(configs))


def library(static=None, pic=None, dynamic=None, interface=None, alwayslink=False):
    return types.SimpleNamespace(static_library=static, pic_static_library=pic, dynamic_library=dynamic,
                                 interface_library=interface, alwayslink=alwayslink)


def linker_input(libraries=(), flags=(), extra=()):
    return types.SimpleNamespace(libraries=list(libraries), user_link_flags=list(flags),
                                 additional_inputs=list(extra))


class EngineLibraryTests(unittest.TestCase):
    pick = staticmethod(isolate_bzl()["zzz_engine_library"])

    def test_cc_import_archive_and_its_link_flags(self):
        # repositories.bzl: cc_import(:archive) under cc_library(:zzz, linkopts).
        engine = self.pick([linker_input(flags=["-lc", "-lm", "-ldl"]),
                            linker_input([library(static="libzzz_embed.a")], extra=["script.ld"])])
        self.assertEqual(("libzzz_embed.a", False, False), (engine.archive, engine.pic, engine.alwayslink))
        self.assertEqual(["-lc", "-lm", "-ldl"], engine.user_link_flags)
        self.assertEqual(["script.ld"], engine.additional_inputs)

    def test_the_pic_archive_wins_and_alwayslink_is_kept(self):
        engine = self.pick([linker_input([library(static="a.a", pic="a.pic.a", alwayslink=True)])])
        self.assertEqual(("a.pic.a", True, True), (engine.archive, engine.pic, engine.alwayslink))

    def test_anything_but_one_static_archive_fails_analysis(self):
        cases = {
            "found 0": [linker_input(flags=["-lc"])],
            "found 2": [linker_input([library(static="a.a")]), linker_input([library(static="b.a")])],
            "not a shared library": [linker_input([library(static="a.a", dynamic="a.so")])],
            "no static archive": [linker_input([library(interface=None)])],
        }
        for message, inputs in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(RuleFailure, message):
                self.pick(inputs)


FAKE_TOOL = r"""
import json, sys

def load(path):
    with open(path) as stream:
        return json.load(stream)

def save(path, obj):
    with open(path, "w") as stream:
        json.dump(obj, stream)

# llvm-nm's letters: U undefined, w weak undefined, upper case a global
# definition (W weak), lower case a local one. "u!" stands for an undefined
# symbol made local, which -u lists and -g does not.
UNDEFINED = ("U", "w", "u!")
# What llvm-nm prints once a definition is local: the section's lowercase
# letter (a weak definition in .text becomes "t", not "w").
LOCAL = {"T": "t", "W": "t", "D": "d", "B": "b", "R": "r", "V": "d"}

def is_global(symbol):
    return symbol["type"] in ("U", "w") or symbol["type"].isupper()

tool, args = sys.argv[1], sys.argv[2:]
if tool == "ld":
    assert args[:4] == ["-r", "--unique", "--fatal-warnings", "--whole-archive"], args
    assert args[5:7] == ["--no-whole-archive", "-o"] and len(args) == 8, args
    archive = load(args[4])
    if "ld_error" in archive:
        sys.stderr.write(archive["ld_error"] + "\n")
        sys.exit(1)
    if "ld_warning" in archive:
        # What -r prints where a final link fails (lld: "relocation refers to
        # a discarded section"); --fatal-warnings makes it an error.
        sys.stderr.write(archive["ld_warning"] + "\n")
        if "--fatal-warnings" in args:
            sys.exit(1)
    # -r resolves one member's reference to another member's global definition.
    defined = {s["name"] for s in archive["symbols"] if s["type"] not in UNDEFINED and is_global(s)}
    symbols = []
    for symbol in archive["symbols"]:
        if symbol["type"] in UNDEFINED and symbol["name"] in defined:
            continue
        if symbol["name"] in archive.get("ld_drops", []):
            continue
        if symbol["name"] in archive.get("ld_undefines", []):
            symbol = {"name": symbol["name"], "type": "U"}
        symbols.append(symbol)
    symbols += [{"name": name, "type": "U"} for name in archive.get("ld_adds", [])]
    save(args[7], dict(archive, symbols=symbols))
elif tool == "objcopy":
    options = [arg for arg in args if arg.startswith("--")]
    source, target = [arg for arg in args if not arg.startswith("--")]
    keep_file = next(arg for arg in options if arg.startswith("--keep-global-symbols=")).split("=", 1)[1]
    keep = set(open(keep_file).read().split())
    obj = load(source)
    removed = {arg.split("=", 1)[1] for arg in options if arg.startswith("--remove-section=")}
    obj["sections"] = [name for name in obj.get("sections", []) if name not in removed]
    for symbol in obj["symbols"]:
        stays = symbol["name"] in keep or symbol["name"] in obj.get("objcopy_misses", [])
        if symbol["type"] in LOCAL and not stays:
            symbol["type"] = LOCAL[symbol["type"]]
        if symbol["name"] in obj.get("objcopy_localizes", []):
            symbol["type"] = "u!"
    obj["symbols"] = [s for s in obj["symbols"] if s["name"] not in obj.get("objcopy_drops", [])]
    save(target, obj)
elif tool == "nm":
    path, flags = args[-1], args[:-1]
    # -A: "file: name", or "archive:member: name" (the fake archive is one member).
    prefix = (path + (":engine.o: " if path.endswith(".a") else ": ")) if "-A" in flags else ""
    for symbol in load(path)["symbols"]:
        undefined = symbol["type"] in UNDEFINED
        if "-u" in flags and not undefined:
            continue
        if "--defined-only" in flags and undefined:
            continue
        if "-g" in flags and not is_global(symbol):
            continue
        print(prefix + (symbol["name"] if "-j" in flags else "%s %s 0 0" % (symbol["name"], symbol["type"])))
elif tool == "ar":
    assert args[0] == "rcsD", args
    save(args[1], load(args[2]))
"""


def engine_symbols():
    """A fake archive: the API, its own runtime and data, imports, and one
    member's reference to another member's definition (SECRET_HELPER)."""
    symbols = [{"name": name, "type": "T"} for name in API]
    symbols += [{"name": "memcpy", "type": "W"}, {"name": "expf", "type": "T"},
                {"name": SECRET, "type": "B"}, {"name": "secret_local", "type": "t"},
                {"name": SECRET_HELPER, "type": "U"}, {"name": SECRET_HELPER, "type": "T"},
                {"name": "write", "type": "U"}, {"name": "pthread_create", "type": "w"}]
    return symbols


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class IsolateScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.scratch = self.tmp / "scratch"
        self.scratch.mkdir()
        (self.tmp / "fake_tool.py").write_text(FAKE_TOOL)
        self.tools = []
        for tool in ("ld", "objcopy", "nm", "ar"):
            path = self.tmp / tool
            path.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{self.tmp / "fake_tool.py"}" {tool} "$@"\n')
            path.chmod(0o755)
            self.tools.append(str(path))
        self.api = self.tmp / "api.txt"
        self.api.write_text("".join(name + "\n" for name in reversed(API)))
        self.output = self.tmp / "out" / "libzzz_embed_isolated.a"
        self.output.parent.mkdir()

    def isolate(self, symbols, tools=None, env=None, **extra):
        archive = self.tmp / "libzzz_embed.a"
        extra.setdefault("sections", [".text", ".tbss", ".init_array", ".eh_frame", ".llvm_addrsig"])
        archive.write_text(json.dumps(dict(symbols=symbols, **extra)))
        environment = {k: v for k, v in os.environ.items() if k != "ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS"}
        result = subprocess.run(["bash", str(SCRIPT), *(tools or self.tools), str(archive), str(self.api),
                                 str(self.output)], capture_output=True, text=True,
                                env=dict(environment, TMPDIR=str(self.scratch), **(env or {})))
        self.assertEqual([], list(self.scratch.iterdir()), "the scratch directory is left behind")
        self.assertNotIn(SECRET, result.stdout + result.stderr)
        return result

    def assertIsolationFails(self, result, message):
        self.assertEqual(1, result.returncode, result.stdout + result.stderr)
        self.assertIn("zzz engine isolation: " + message, result.stderr)
        self.assertFalse(self.output.exists())

    def test_only_the_api_stays_global(self):
        result = self.isolate(engine_symbols())
        self.assertEqual(0, result.returncode, result.stderr)
        # The member-to-member reference is no import: write and pthread_create are.
        self.assertEqual("zzz engine isolation: 8 API symbol(s) kept global, 4 other global or weak "
                         "definition(s) made local, 2 undefined import(s) unchanged\n", result.stdout)
        types_by_name = {s["name"]: s["type"] for s in json.loads(self.output.read_text())["symbols"]}
        self.assertEqual({name: "T" for name in API}, {n: t for n, t in types_by_name.items() if t in "TWDB"})
        self.assertEqual(("t", "t", "b", "t", "U", "w"), tuple(types_by_name[name] for name in (
            "memcpy", "expf", SECRET, SECRET_HELPER, "write", "pthread_create")))
        # ld -r leaves the address-significance table stale: it goes, the rest stays.
        self.assertEqual([".text", ".tbss", ".init_array", ".eh_frame"],
                         json.loads(self.output.read_text())["sections"])

    def test_a_tool_failure_withholds_its_diagnostics(self):
        result = self.isolate(engine_symbols(), ld_error=f"ld.lld: error: duplicate symbol: {SECRET}")
        self.assertIsolationFails(result, "ld failed; 1 line(s) of its diagnostics withheld")

    def test_a_fake_engine_prints_its_diagnostics(self):
        message = "ld.lld: error: duplicate symbol: fake_engine_counter"
        result = self.isolate(engine_symbols(), env={"ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS": "1"}, ld_error=message)
        self.assertIsolationFails(result, "ld failed (its diagnostics above: a fake engine's)")
        self.assertIn("  | " + message + "\n", result.stderr)

    def test_a_prelink_warning_fails_too(self):
        # -r writes R_*_NONE where a final link refuses a relocation into a
        # discarded section, and only warns: the warning must fail the action.
        result = self.isolate(engine_symbols(), ld_warning=(
            f"ld.lld: warning: relocation refers to a discarded section: .text.{SECRET}"))
        self.assertIsolationFails(result, "ld failed; 1 line(s) of its diagnostics withheld")

    def test_common_symbols_are_refused(self):
        result = self.isolate(engine_symbols() + [{"name": SECRET + "_common", "type": "C"}])
        self.assertIsolationFails(result, "1 common symbol(s), which a relocatable link cannot allocate")

    def test_a_missing_api_symbol_is_named(self):
        result = self.isolate([s for s in engine_symbols() if s["name"] != "zzz_embed_close"])
        self.assertIsolationFails(result, "the engine does not define its API: zzz_embed_close")

    def test_the_prelink_may_import_only_what_the_archive_imports(self):
        # A definition of the engine's own left undefined would bind outside it.
        self.assertIsolationFails(self.isolate(engine_symbols(), ld_undefines=[SECRET]),
                                  "1 symbol(s) left undefined by ld -r that the archive does not import")
        self.assertIsolationFails(self.isolate(engine_symbols(), ld_adds=[SECRET + "_new"]),
                                  "1 symbol(s) left undefined by ld -r that the archive does not import")
        # An import that went would be harmless: the check is a subset one.
        result = self.isolate(engine_symbols(), ld_drops=["pthread_create"])
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertTrue(result.stdout.endswith(", 1 undefined import(s) unchanged\n"), result.stdout)

    def test_a_global_left_behind_is_counted_not_named(self):
        result = self.isolate(engine_symbols(), objcopy_misses=[SECRET])
        self.assertIsolationFails(result, "9 global or weak definition(s) left; expected exactly the 8 API symbols")

    def test_changed_imports_or_definitions_fail(self):
        self.assertIsolationFails(self.isolate(engine_symbols(), objcopy_drops=["write"]),
                                  "the undefined imports changed (2 before, 1 after)")
        # An undefined symbol made local is no import any linker resolves.
        self.assertIsolationFails(self.isolate(engine_symbols(), objcopy_localizes=["write"]),
                                  "the undefined imports changed (2 before, 1 after)")
        self.assertIsolationFails(self.isolate(engine_symbols(), objcopy_drops=[SECRET]),
                                  "the set of defined symbols changed (13 before, 12 after)")

    def test_a_toolchain_without_the_tools_fails(self):
        result = self.isolate(engine_symbols(), tools=["", *self.tools[1:]])
        self.assertIsolationFails(result, "the C++ toolchain must declare ld, objcopy, nm and ar; got ''")



FAKE_MACHO_TOOL = r"""
import json, sys

def load(path):
    with open(path) as stream:
        return json.load(stream)

def save(path, obj):
    with open(path, "w") as stream:
        json.dump(obj, stream)

# Darwin nm -P letters: U undefined, upper case an external definition (W a
# weak one), lower case a non-external one.
UNDEFINED = ("U",)
LOCAL = {"T": "t", "W": "t", "D": "d", "B": "b", "S": "s"}

def is_external(symbol):
    return symbol["type"] in UNDEFINED or symbol["type"].isupper()

tool, args = sys.argv[1], sys.argv[2:]
if tool == "ld":
    # ld -r -arch ARCH -platform_version PLATFORM MIN SDK -force_load ARCHIVE
    #    -exported_symbols_list API -o OUT
    assert args[0] == "-r" and args[1] == "-arch" and args[3] == "-platform_version", args
    assert args[7] == "-force_load" and args[9] == "-exported_symbols_list", args
    assert args[11] == "-o" and len(args) == 13, args
    archive = load(args[8])
    exported = set(open(args[10]).read().split())
    if "ld_error" in archive:
        sys.stderr.write(archive["ld_error"] + "\n")
        sys.exit(1)
    # -r resolves one member's reference to another member's definition.
    defined = {s["name"] for s in archive["symbols"] if s["type"] not in UNDEFINED and is_external(s)}
    symbols = []
    for symbol in archive["symbols"]:
        if symbol["type"] in UNDEFINED and symbol["name"] in defined:
            continue
        if symbol["name"] in archive.get("ld_drops", []):
            continue
        if symbol["name"] in archive.get("ld_undefines", []):
            symbol = {"name": symbol["name"], "type": "U"}
        stays = symbol["name"] in exported or symbol["name"] in archive.get("ld_misses", [])
        if symbol["type"] in LOCAL and not stays:
            symbol = dict(symbol, type=LOCAL[symbol["type"]])
        symbols.append(symbol)
    symbols += [{"name": name, "type": "U"} for name in archive.get("ld_adds", [])]
    # A relocatable link names its anonymous sections: no C-level name.
    symbols.append({"name": "EH_Frame1", "type": "s"})
    save(args[12], dict(archive, symbols=symbols, arch=args[2], platform_version=args[4:7]))
elif tool == "nm":
    path, flags = args[-1], args[:-1]
    prefix = (path + (":engine.o: " if path.endswith(".a") else ": ")) if "-A" in flags else ""
    for symbol in load(path)["symbols"]:
        undefined = symbol["type"] in UNDEFINED
        if "-u" in flags and not undefined:
            continue
        if "--defined-only" in flags and undefined:
            continue
        if "-g" in flags and not is_external(symbol):
            continue
        print(prefix + (symbol["name"] if "-j" in flags else "%s %s 0 0" % (symbol["name"], symbol["type"])))
elif tool == "libtool":
    assert args[:4] == ["-static", "-D", "-o", args[3]] and len(args) == 5, args
    save(args[3], load(args[4]))
"""


def macho_engine_symbols():
    """engine_symbols() with Mach-O's leading underscores, plus an
    assembler-local label that a relocatable link renames."""
    symbols = [dict(symbol, name="_" + symbol["name"]) for symbol in engine_symbols()]
    symbols = [dict(symbol, type="U") if symbol["type"] == "w" else symbol for symbol in symbols]
    return symbols + [{"name": "ltmp0", "type": "t"}]


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class IsolateMachoScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.scratch = self.tmp / "scratch"
        self.scratch.mkdir()
        (self.tmp / "fake_tool.py").write_text(FAKE_MACHO_TOOL)
        self.tools = []
        for tool in ("ld", "nm", "libtool"):
            path = self.tmp / tool
            path.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{self.tmp / "fake_tool.py"}" {tool} "$@"\n')
            path.chmod(0o755)
            self.tools.append(str(path))
        self.api = self.tmp / "api.txt"
        self.api.write_text("".join(name + "\n" for name in reversed(API)))
        self.output = self.tmp / "out" / "libzzz_embed_isolated.a"
        self.output.parent.mkdir()

    def isolate(self, symbols, tools=None, arch="arm64", platform=("ios-simulator", "16.0", "26.2"),
                env=None, **extra):
        archive = self.tmp / "libzzz_embed.a"
        archive.write_text(json.dumps(dict(symbols=symbols, **extra)))
        environment = {k: v for k, v in os.environ.items() if k != "ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS"}
        result = subprocess.run(["bash", str(MACHO_SCRIPT), *(tools or self.tools), arch, *platform,
                                 str(archive), str(self.api), str(self.output)], capture_output=True, text=True,
                                env=dict(environment, TMPDIR=str(self.scratch), **(env or {})))
        self.assertEqual([], list(self.scratch.iterdir()), "the scratch directory is left behind")
        self.assertNotIn(SECRET, result.stdout + result.stderr)
        return result

    def assertIsolationFails(self, result, message):
        self.assertEqual(1, result.returncode, result.stdout + result.stderr)
        self.assertIn("zzz engine isolation (Mach-O): " + message, result.stderr)
        self.assertFalse(self.output.exists())

    def test_only_the_api_stays_external(self):
        result = self.isolate(macho_engine_symbols())
        self.assertEqual(0, result.returncode, result.stderr)
        # The member-to-member reference is no import: write and pthread_create are.
        self.assertEqual("zzz engine isolation (Mach-O, arm64, ios-simulator 16.0): 8 API symbol(s) kept "
                         "external, 4 other external definition(s) made local, 2 undefined import(s)\n",
                         result.stdout)
        output = json.loads(self.output.read_text())
        self.assertEqual("arm64", output["arch"])
        # The platform ld builds for, never one it guesses from the environment.
        self.assertEqual(["ios-simulator", "16.0", "26.2"], output["platform_version"])
        types_by_name = {s["name"]: s["type"] for s in output["symbols"]}
        self.assertEqual({"_" + name: "T" for name in API},
                         {n: t for n, t in types_by_name.items() if t in "TWDBS"})
        self.assertEqual(("t", "t", "b", "t", "U", "U"), tuple(types_by_name["_" + name] for name in (
            "memcpy", "expf", SECRET, SECRET_HELPER, "write", "pthread_create")))

    def test_a_tool_failure_withholds_its_diagnostics(self):
        result = self.isolate(macho_engine_symbols(), ld_error=f"ld: duplicate symbol '_{SECRET}'")
        self.assertIsolationFails(result, "ld failed; 1 line(s) of its diagnostics withheld")

    def test_a_fake_engine_prints_its_diagnostics(self):
        message = "ld: building for 'iOS', but linking in object file built for 'iOS-simulator'"
        result = self.isolate(macho_engine_symbols(), env={"ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS": "1"},
                              ld_error=message)
        self.assertIsolationFails(result, "ld failed (its diagnostics above: a fake engine's)")
        self.assertIn("  | " + message + "\n", result.stderr)

    def test_the_platform_version_is_required(self):
        # Outside an iOS target the rule passes empty strings: never run ld so.
        self.assertIsolationFails(self.isolate(macho_engine_symbols(), platform=("", "", "")),
                                  "unsupported platform ''")
        self.assertIsolationFails(self.isolate(macho_engine_symbols(), platform=("tvos", "14.0", "26.2")),
                                  "unsupported platform 'tvos'")
        self.assertIsolationFails(self.isolate(macho_engine_symbols(), platform=("ios", "16.0", "")),
                                  "-platform_version ios needs a minimum OS and an SDK version; got '16.0' ''")
        result = self.isolate(macho_engine_symbols(), platform=("ios", "16.0", "26.2.1"))
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertEqual(["ios", "16.0", "26.2.1"], json.loads(self.output.read_text())["platform_version"])

    def test_common_symbols_are_refused(self):
        result = self.isolate(macho_engine_symbols() + [{"name": "_" + SECRET + "_common", "type": "C"}])
        self.assertIsolationFails(result, "1 common symbol(s); build the engine with -fno-common")

    def test_a_missing_api_symbol_is_named(self):
        result = self.isolate([s for s in macho_engine_symbols() if s["name"] != "_zzz_embed_close"])
        self.assertIsolationFails(result, "the engine does not define its API: zzz_embed_close")

    def test_an_external_left_behind_is_counted_not_named(self):
        result = self.isolate(macho_engine_symbols(), ld_misses=["_" + SECRET])
        self.assertIsolationFails(result, "9 external definition(s) left; expected exactly the 8 API symbols")

    def test_the_prelink_may_import_only_what_the_archive_imports(self):
        # A definition of the engine's own left undefined would bind outside it.
        self.assertIsolationFails(self.isolate(macho_engine_symbols(), ld_undefines=["_" + SECRET]),
                                  "1 symbol(s) left undefined by ld -r that the archive does not import")
        self.assertIsolationFails(self.isolate(macho_engine_symbols(), ld_adds=["_" + SECRET + "_new"]),
                                  "1 symbol(s) left undefined by ld -r that the archive does not import")
        # An import that went would be harmless: the check is a subset one.
        result = self.isolate(macho_engine_symbols(), ld_drops=["_pthread_create"])
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertTrue(result.stdout.endswith(", 1 undefined import(s)\n"), result.stdout)

    def test_a_lost_definition_fails(self):
        # Renamed assembler labels (ltmp0 -> EH_Frame1) are no C-level change.
        self.assertIsolationFails(self.isolate(macho_engine_symbols(), ld_drops=["_" + SECRET]),
                                  "the set of defined C symbols changed (13 before, 12 after)")

    def test_an_unknown_arch_or_a_missing_tool_fails(self):
        self.assertIsolationFails(self.isolate(macho_engine_symbols(), arch="armv7"),
                                  "unsupported -arch 'armv7'")
        self.assertIsolationFails(self.isolate(macho_engine_symbols(), tools=["", *self.tools[1:]]),
                                  "the Apple C++ toolchain must declare ld, nm and libtool; got ''")


class RuleFormatTests(unittest.TestCase):
    """The rule's format switch, run on the real Starlark with fake contexts."""

    def run_rule(self, object_format, arch, os_name="ios", environment="simulator", public_diagnostics=False):
        namespace = isolate_bzl()
        calls = {}

        class Args:
            def __init__(self):
                self.values = []

            def add_all(self, values):
                self.values.extend(values)

        toolchain = types.SimpleNamespace(ld_executable="ld", objcopy_executable="objcopy",
                                          nm_executable="nm", ar_executable="ar", all_files=[])
        engine = types.SimpleNamespace(linking_context=types.SimpleNamespace(linker_inputs=types.SimpleNamespace(
            to_list=lambda: [linker_input([library(static="libzzz_embed.a")], flags=["-lSystem"])])),
            compilation_context="headers")

        def run(**kwargs):
            calls["run"] = kwargs

        def apple_run(actions, xcode_config, apple_fragment, **kwargs):
            # apple_support.run: Xcode's DEVELOPER_DIR/SDKROOT and requirements.
            calls["apple"] = (xcode_config, apple_fragment)
            actions.run(**kwargs)

        def from_constraints(value):
            # apple_support.target_*_from_rule_ctx: None when no constraint
            # matches, never a failure (the exec configuration analyzes it too).
            def resolve(ctx, fail_on_missing_constraint=True):
                assert fail_on_missing_constraint is False
                return value
            return resolve

        # XcodeVersionConfig: --ios_minimum_os and the Xcode's SDK per platform.
        xcode = types.SimpleNamespace(
            minimum_os_for_platform_type=lambda platform_type: {"ios": "16.0"}[platform_type],
            sdk_version_for_platform=lambda platform: {"macos": "15.5", "ios_device": "26.2", "ios_simulator": "26.2.1"}[platform])

        actions = types.SimpleNamespace(
            declare_file=lambda name: name, write=lambda *a, **kw: None, args=Args, run=run)
        ctx = types.SimpleNamespace(
            attr=types.SimpleNamespace(engine={"CcInfo": engine}, api=list(API), object_format=object_format,
                                       arch=arch, public_diagnostics=public_diagnostics,
                                       _xcode_config={"XcodeVersionConfig": xcode}),
            files=types.SimpleNamespace(elf_tools=[], coff_tools=namespace["COFF_TOOLS"]),
            label=types.SimpleNamespace(name="engine"), actions=actions, features=[], disabled_features=[],
            fragments=types.SimpleNamespace(apple="apple-fragment"),
            executable=types.SimpleNamespace(_isolate="isolate_engine.sh", _isolate_macho="isolate_engine_macho.sh",
                                             _isolate_coff="isolate_engine_coff.sh"))
        namespace["find_cc_toolchain"] = lambda ctx: toolchain
        namespace["depset"] = lambda items=None, transitive=None: list(items or [])
        namespace["CC_TOOLCHAIN_TYPE"] = "cc"
        namespace["DefaultInfo"] = lambda **kw: kw
        namespace["CcInfo"] = "CcInfo"
        namespace["apple_support"] = types.SimpleNamespace(
            run=apple_run, target_os_from_rule_ctx=from_constraints(os_name),
            target_environment_from_rule_ctx=from_constraints(environment))
        namespace["cc_common"] = types.SimpleNamespace(
            configure_features=lambda **kw: None, create_library_to_link=lambda **kw: kw,
            create_linker_input=lambda **kw: kw, create_linking_context=lambda **kw: kw,
            get_tool_for_action=lambda feature_configuration, action_name: {
                "c++-link-static-library": "libtool-wrapper"}[action_name])
        impl = namespace["_zzz_isolated_engine_impl"]
        # CcInfo(...) as a callable provider and a dict key: a str key and a constructor.
        namespace["CcInfo"] = type("CcInfo", (), {"__init__": lambda self, **kw: None,
                                                  "__hash__": lambda self: 0})
        ctx.attr.engine = {namespace["CcInfo"]: engine}
        impl.__globals__.update(namespace)
        impl(ctx)
        return dict(calls["run"], apple=calls.get("apple"), xcode=xcode)

    def test_elf_runs_the_objcopy_script_with_four_tools(self):
        run = self.run_rule("elf", "")
        self.assertEqual("isolate_engine.sh", run["executable"])
        self.assertEqual(["ld", "objcopy", "nm", "ar", "libzzz_embed.a", "engine/api.txt",
                          "engine/libzzz_embed_isolated.a"], run["arguments"][0].values)
        # A plain action: the Android NDK needs no Xcode.
        self.assertIsNone(run["apple"])

    def test_coff_runs_the_pinned_tools_on_the_whole_archive(self):
        run = self.run_rule("coff", "")
        tools = ["@llvm//tools:" + name for name in ("llvm-objcopy", "llvm-nm", "llvm-readobj")]
        self.assertEqual("isolate_engine_coff.sh", run["executable"])
        self.assertEqual(tools, run["tools"])
        self.assertEqual(tools + ["libzzz_embed.a", "engine/api.txt", "engine/zzz_embed_isolated.lib"],
                         run["arguments"][0].values)
        self.assertNotIn("env", run)
        self.assertIsNone(run["apple"])

    def test_macho_runs_apple_ld_with_its_arch_under_xcode(self):
        run = self.run_rule("macho", "arm64")
        self.assertEqual("isolate_engine_macho.sh", run["executable"])
        # The static-link action's tool (apple_support's libtool wrapper), not
        # ar_executable, which apple_support does not point at it; then ld's
        # -platform_version, as apple_support's toolchain derives it.
        self.assertEqual(["ld", "nm", "libtool-wrapper", "arm64", "ios-simulator", "16.0", "26.2.1",
                          "libzzz_embed.a", "engine/api.txt", "engine/libzzz_embed_isolated.a"],
                         run["arguments"][0].values)
        self.assertEqual((run["xcode"], "apple-fragment"), run["apple"])
        self.assertEqual(("ZzzIsolateEngine", ["engine/libzzz_embed_isolated.a"]),
                         (run["mnemonic"], run["outputs"]))
        self.assertNotIn("env", run)

    def test_macho_platform_follows_the_target_constraints(self):
        # A device slice: the device SDK. No environment constraint: a device.
        for environment in ("device", None):
            run = self.run_rule("macho", "arm64", environment=environment)
            self.assertEqual(["ios", "16.0", "26.2"], run["arguments"][0].values[4:7], environment)
        run = self.run_rule("macho", "arm64", os_name="macos")
        self.assertEqual(["/usr/bin/ld", "/usr/bin/nm", "/usr/bin/libtool",
                          "arm64", "macos", "13.0", "15.5"], run["arguments"][0].values[:7])
        run = self.run_rule("macho", "arm64", os_name=None)
        self.assertEqual(["", "", ""], run["arguments"][0].values[4:7])

    def test_public_diagnostics_reach_the_script_as_an_env_var(self):
        for object_format, arch in (("elf", ""), ("macho", "arm64"), ("coff", "")):
            run = self.run_rule(object_format, arch, public_diagnostics=True)
            self.assertEqual({"ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS": "1"}, run["env"], object_format)
        self.assertNotIn("env", self.run_rule("elf", ""))

    def test_the_arch_belongs_to_macho_only(self):
        with self.assertRaisesRegex(RuleFailure, "needs its -arch"):
            self.run_rule("macho", "")
        for fmt in ("elf", "coff"):
            with self.assertRaisesRegex(RuleFailure, "Mach-O engines only"):
                self.run_rule(fmt, "arm64")

if __name__ == "__main__":
    unittest.main()
