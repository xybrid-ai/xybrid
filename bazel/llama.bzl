"""llama.cpp's Bazel build, resolved from crates/llama-cpp-sys/native-build.json.

The //:llama targets drive upstream's CMake through rules_foreign_cc. From the
definition (read by //bazel:native_build.bzl) they take the CMake options every
build shares, the archives a feature set links in link order (out_static_libs)
named by each toolchain's rule, the archives upstream builds but does not
install (staged by a postfix script), and the platforms that build vision.
Cargo resolves the same definition (crates/llama-cpp-sys/native_build.rs).
Toolchain settings (CMake system names, sysroots, C++ runtimes, Windows'
staging) stay in BUILD.bazel.
"""

load("@llama_native_build//:defs.bzl", "NATIVE_BUILD")

# rules_rs' config_setting for each Rust target triple.
_CONFIG = "@rules_rs//rs/platforms/config:"

def _enabled(requires, features):
    for feature in requires:
        if feature not in features:
            return False
    return True

def _archives(features):
    return [
        archive
        for archive in NATIVE_BUILD["archives"]
        if _enabled(archive.get("requires", []), features)
    ]

def _file(archive, naming, stem = None):
    rule = NATIVE_BUILD["archive_names"][naming]
    pattern = rule.get("ggml", rule["default"]) if archive.get("ggml", False) else rule["default"]
    return pattern.replace("{name}", stem or archive["name"])

def llama_feature_set(os, feature_set):
    """A feature set's features plus those its OS implies (Metal and Accelerate on Apple)."""
    return NATIVE_BUILD["feature_sets"][feature_set]["features"] + NATIVE_BUILD.get("implied_features", {}).get(os, [])

def llama_cmake_options(os, features):
    """Every shared CMake option for an OS, each feature option ON or OFF, in definition order."""
    options = {}
    for option in NATIVE_BUILD["cmake"]:
        if "os" in option and os not in option["os"]:
            continue
        if "value" in option:
            options[option["name"]] = option["value"]
        else:
            options[option["name"]] = "ON" if option["feature"] in features else "OFF"
    return options

def llama_static_libs(features, naming = "unix"):
    """The archives a feature set links, in link order: rules_foreign_cc's out_static_libs."""
    return [_file(archive, naming) for archive in _archives(features)]

def llama_stage_script(features, naming = "unix"):
    """A postfix_script that copies the archives upstream does not install into lib/."""
    commands = [
        "cp $$BUILD_TMPDIR/%s/%s $$INSTALLDIR/lib/%s" % (
            archive["build_dir"],
            _file(archive, naming, archive.get("imported")),
            _file(archive, naming),
        )
        for archive in _archives(features)
        if archive["install"] == "stage"
    ]
    return " && ".join(["mkdir -p $$INSTALLDIR/lib"] + commands) if commands else ""

# The triples Bazel builds llama.cpp for, and the features //:llama builds there.
LLAMA_PLATFORMS = {
    target: platform
    for target, platform in NATIVE_BUILD["platforms"].items()
    if "bazel" in platform
}

def llama_platform_cmake(target):
    """llama_cmake_options for one of LLAMA_PLATFORMS."""
    platform = LLAMA_PLATFORMS[target]
    return llama_cmake_options(platform["os"], platform["bazel"])

def llama_platform_static_libs(target):
    """llama_static_libs for one of LLAMA_PLATFORMS, named by its toolchain."""
    platform = LLAMA_PLATFORMS[target]
    return llama_static_libs(platform["bazel"], platform.get("archive_names", "unix"))

def llama_platform_stage_script(target):
    """llama_stage_script for one of LLAMA_PLATFORMS."""
    platform = LLAMA_PLATFORMS[target]
    return llama_stage_script(platform["bazel"], platform.get("archive_names", "unix"))

def llama_platform_arms(value, default):
    """select() arms: value(target) for each of LLAMA_PLATFORMS, then default."""
    arms = {_CONFIG + target: value(target) for target in LLAMA_PLATFORMS}
    arms["//conditions:default"] = default
    return arms

# The platform config_settings whose //:llama builds vision (mtmd).
LLAMA_VISION_PLATFORMS = [
    _CONFIG + target
    for target, platform in LLAMA_PLATFORMS.items()
    if "vision" in platform["bazel"]
]

def llama_backend(browser = None):
    """The llama.cpp build a target links, by lane.

    --//:metal=true and --//:vulkan=true pick the GPU builds, the Android arm64
    AAR platform its dynamically loaded CPU variants, and `browser`, when
    given, serves the WebAssembly target. Every target that links llama.cpp
    or ggml selects through this, so a binary never links two ggml copies.
    """
    arms = {}
    if browser:
        arms[_CONFIG + "wasm32-unknown-emscripten"] = [browser]
    arms.update({
        "//:metal_enabled": ["//:llama_metal"],
        "//:vulkan_enabled": ["//:llama_vulkan"],
        "//bazel/ggml:cpu_variants_enabled": ["//:llama_android_dl"],
        "//conditions:default": ["//:llama"],
    })
    return select(arms)
