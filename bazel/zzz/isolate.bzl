"""Isolates the static zzz speech engine from the code it is linked beside.

The engine archive carries its own runtime (string and math routines,
compiler-rt helpers) and defines those names GLOBAL or WEAK: memcpy, memset,
strlen, expf, logf, __stack_chk_fail, __emutls_get_address and more. The
Android arm64 libxybrid_bolt.so takes the whole archive (through the alwayslink
Rust staticlib), so linked as is, xybrid's OWN Rust and C code in that library
resolved those names to the engine's copies instead of bionic's.

`zzz_isolated_engine` takes the engine's one static archive from a CcInfo dep
and, with the target C++ toolchain's own tools, runs isolate_engine.sh:

  1. `ld -r --unique --whole-archive`: prelink every member into one
     relocatable object. The engine's references to its own runtime resolve
     inside it. --unique keeps every input section a section of its own (TLS,
     .init_array and .eh_frame keep their types), so the final link's
     --gc-sections still drops every engine section it dropped from the raw
     archive; merged by name, a dead member's code would stay, and its
     references would have to resolve. --fatal-warnings: -r only warns about
     a relocation into a discarded COMDAT section, which a final link
     refuses, and writes R_*_NONE in its place.
  2. `objcopy --keep-global-symbols`: keep only the C API global (the
     functions crates/zzz-sys/src/api.rs declares, ZZZ_EMBED_API) and make
     every other definition local. Undefined symbols (the engine's libc, libm
     and libdl imports) stay undefined and global. A COMDAT group whose
     signature becomes local stops being a COMDAT group, so the final link
     cannot fold it into a same-named one outside the engine either. The
     .llvm_addrsig tables go: -r leaves their symbol indices stale, and the
     NDK's opt links (--icf=safe) would ignore them with a warning anyway.
  3. Fail the action unless the object defines exactly the API as its
     global/weak symbols, defines every name it did before, and still imports
     (undefined and global) exactly what it did before; and unless step 1
     left nothing undefined that the archive does not import itself (a
     definition of the engine's left undefined would bind outside it).
     Refuse common symbols, which a relocatable link cannot allocate.
  4. `ar` the object into a static archive.

The result is returned as a CcInfo with the dep's link flags and headers, so it
drops in where the raw archive was. Only counts and the public API names are
ever printed: tool diagnostics can name private engine symbols, so the script
withholds them. Only the self-test's fake engines (bazel/zzz/selftest) set
`public_diagnostics`, which prints them: nothing in a fake engine is private.

Apple slices (`object_format = "macho"`) take isolate_engine_macho.sh instead:
ld64.lld has no -r and llvm-objcopy cannot localize a Mach-O symbol, so the
Apple toolchain's own ld does both steps at once. `ld -r -force_load` with
`-exported_symbols_list` (the API, with Mach-O's leading underscore) prelinks
every member and marks every other definition private extern, which a
relocatable link turns non-external. `-platform_version` names the slice's
platform (macOS, iOS or the iOS simulator), minimum OS and SDK, as apple_support's own
toolchain derives them: without it ld takes the platform from the environment,
where --config=ios-sim's IPHONEOS_DEPLOYMENT_TARGET names the device, and
refuses the simulator's objects. The output keeps
MH_SUBSECTIONS_VIA_SYMBOLS, so the final link's -dead_strip still drops dead
engine code symbol by symbol. The same checks follow (exactly the API
external, imports a subset of the archive's, every C-level definition kept, no
common symbol) and the toolchain's libtool archives the object. Its static
library ships inside the XCFramework, so the app that links it is where the
engine's runtime would otherwise interpose on libSystem.

COFF has no equivalent symbol localization. On Windows, isolate_engine_coff.sh
renames every external definition outside the API across the entire archive.
References between members follow the rename, while the host still resolves
its ordinary memory and math calls against the Microsoft runtime.
"""

load("@build_bazel_apple_support//lib:apple_support.bzl", "apple_support")
load("@rules_cc//cc:action_names.bzl", "ACTION_NAMES")
load("@rules_cc//cc:find_cc_toolchain.bzl", "CC_TOOLCHAIN_TYPE", "find_cc_toolchain", "use_cc_toolchain")
load("@rules_cc//cc/common:cc_common.bzl", "cc_common")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")

# The hermetic Linux toolchain leaves the four legacy cc_toolchain paths
# empty. Resolve its pinned LLVM binaries for the execution platform, in the
# argument order isolate_engine.sh takes. Android uses the NDK's tools.
LINUX_ELF_TOOLS = [
    "@llvm//tools:ld.lld",
    "@llvm//tools:llvm-objcopy",
    "@llvm//tools:llvm-nm",
    "@llvm//tools:llvm-ar",
]

COFF_TOOLS = [
    "@llvm//tools:llvm-objcopy",
    "@llvm//tools:llvm-nm",
    "@llvm//tools:llvm-readobj",
]

# The engine's C API, exactly the extern "C" functions of `static_functions`
# in crates/zzz-sys/src/api.rs (tools/scripts/tests/test_zzz_isolation.py
# keeps the two equal). Only this API keeps its original global names.
ZZZ_EMBED_API = [
    "zzz_embed_abi_version",
    "zzz_embed_supports_model",
    "zzz_embed_default_options",
    "zzz_embed_open",
    "zzz_embed_open_kitten",
    "zzz_embed_synthesize",
    "zzz_embed_cancel",
    "zzz_embed_close",
]

def zzz_engine_library(linker_inputs):
    """The engine's single static archive and what its link carries.

    Fails analysis unless the linker inputs hold exactly one library, and that
    library is a static archive only: two archives, or a shared one, are not
    an engine this rule knows how to isolate.

    Args:
      linker_inputs: the dep's `CcInfo.linking_context.linker_inputs`, as a list.

    Returns:
      A struct with `archive` (File; the PIC archive when there is one), `pic`,
      `alwayslink`, `user_link_flags` and `additional_inputs`, the last two in
      link order.
    """
    libraries = []
    user_link_flags = []
    additional_inputs = []
    for linker_input in linker_inputs:
        libraries.extend(linker_input.libraries)
        user_link_flags.extend(linker_input.user_link_flags)
        additional_inputs.extend(linker_input.additional_inputs)
    if len(libraries) != 1:
        fail("zzz_isolated_engine: the engine must provide exactly one library, found %d" % len(libraries))
    library = libraries[0]
    if library.dynamic_library or library.interface_library:
        fail("zzz_isolated_engine: the engine must be a static archive, not a shared library")
    archive = library.pic_static_library or library.static_library
    if not archive:
        fail("zzz_isolated_engine: the engine provides no static archive")
    return struct(
        archive = archive,
        pic = library.pic_static_library != None,
        alwayslink = library.alwayslink,
        user_link_flags = user_link_flags,
        additional_inputs = additional_inputs,
    )

def _apple_platform_version(ctx, xcode_config):
    """ld's `-platform_version` for the target Apple slice: platform, minimum OS, SDK.

    Empty strings outside an Apple target: rules_rust analyzes this rule in the
    exec configuration too (see below), where it is never built. The script
    refuses them, so a build never runs ld without the platform.
    """
    os_name = apple_support.target_os_from_rule_ctx(ctx, fail_on_missing_constraint = False)
    if os_name == "macos":
        # Match the pinned engine's minimum. The complete SDK also links
        # objects built with a higher deployment target.
        return ["macos", "13.0", str(xcode_config.sdk_version_for_platform(apple_common.platform.macos))]
    if os_name != "ios":
        return ["", "", ""]
    environment = apple_support.target_environment_from_rule_ctx(ctx, fail_on_missing_constraint = False)
    simulator = environment == "simulator"
    minimum_os = xcode_config.minimum_os_for_platform_type(apple_common.platform_type.ios)
    sdk_version = xcode_config.sdk_version_for_platform(
        apple_common.platform.ios_simulator if simulator else apple_common.platform.ios_device,
    )
    return [
        "ios-simulator" if simulator else "ios",
        str(minimum_os) if minimum_os else "",
        str(sdk_version) if sdk_version else "",
    ]

def _zzz_isolated_engine_impl(ctx):
    cc_toolchain = find_cc_toolchain(ctx)
    engine_info = ctx.attr.engine[CcInfo]
    engine = zzz_engine_library(engine_info.linking_context.linker_inputs.to_list())
    if len(ctx.attr.api) != len({name: None for name in ctx.attr.api}):
        fail("zzz_isolated_engine: api lists a symbol twice")

    # No analysis-time check that the toolchain declares these tools:
    # rules_rust also configures every dep of a rust_library in the exec
    # configuration (proc_macro_deps), where this target must analyze with the
    # host toolchain but is never built. The script rejects a missing tool.

    api = ctx.actions.declare_file(ctx.label.name + "/api.txt")
    ctx.actions.write(api, "".join([name + "\n" for name in ctx.attr.api]))
    # Named apart from the private input (libzzz_embed.a), so an action graph
    # shows which of the two each link consumes.
    if ctx.attr.object_format == "coff":
        output = ctx.actions.declare_file(ctx.label.name + "/zzz_embed_isolated.lib")
    else:
        output = ctx.actions.declare_file(ctx.label.name + "/libzzz_embed_isolated.a")

    feature_configuration = cc_common.configure_features(
        ctx = ctx,
        cc_toolchain = cc_toolchain,
        requested_features = ctx.features,
        unsupported_features = ctx.disabled_features,
    )
    arguments = ctx.actions.args()
    run = dict(
        arguments = [arguments],
        # all_files: the tools must reach a remote executor as action inputs.
        inputs = depset([engine.archive, api], transitive = [cc_toolchain.all_files]),
        outputs = [output],
        use_default_shell_env = True,
        mnemonic = "ZzzIsolateEngine",
        progress_message = "Isolating the static speech engine %{label}",
        toolchain = CC_TOOLCHAIN_TYPE,
    )
    if ctx.attr.public_diagnostics:
        run["env"] = {"ZZZ_ISOLATE_PUBLIC_DIAGNOSTICS": "1"}
    if ctx.attr.arch and ctx.attr.object_format != "macho":
        fail("zzz_isolated_engine: arch applies to Mach-O engines only")
    if ctx.attr.object_format == "macho":
        if not ctx.attr.arch:
            fail("zzz_isolated_engine: a Mach-O engine needs its -arch (arch = \"arm64\")")

        # apple_support's toolchain: /usr/bin/ld and /usr/bin/nm (xcrun shims)
        # and, for static archives, its libtool wrapper (`xcrun libtool`). Its
        # ar_executable is not that wrapper's usable path, and it declares no
        # objcopy (none is needed). apple_support.run sets DEVELOPER_DIR and
        # SDKROOT, which the wrapper requires, and the Xcode execution
        # requirements, so all three tools come from the build's Xcode.
        libtool = cc_common.get_tool_for_action(
            feature_configuration = feature_configuration,
            action_name = ACTION_NAMES.cpp_link_static_library,
        )
        xcode_config = ctx.attr._xcode_config[apple_common.XcodeVersionConfig]
        platform_version = _apple_platform_version(ctx, xcode_config)
        if platform_version[0] == "macos":
            # hermetic-llvm uses ld64.lld and llvm-ar for macOS. This action
            # needs the Apple tools on the Mac that drives --config=macos-metal.
            arguments.add_all(["/usr/bin/ld", "/usr/bin/nm", "/usr/bin/libtool", ctx.attr.arch])
        else:
            arguments.add_all([cc_toolchain.ld_executable, cc_toolchain.nm_executable, libtool, ctx.attr.arch])
        arguments.add_all(platform_version)
        arguments.add_all([engine.archive, api, output])
        apple_support.run(
            actions = ctx.actions,
            xcode_config = xcode_config,
            apple_fragment = ctx.fragments.apple,
            executable = ctx.executable._isolate_macho,
            **run
        )
    elif ctx.attr.object_format == "coff":
        run["tools"] = ctx.files.coff_tools
        arguments.add_all(ctx.files.coff_tools)
        arguments.add_all([engine.archive, api, output])
        ctx.actions.run(executable = ctx.executable._isolate_coff, **run)
    else:
        if ctx.files.elf_tools:
            run["tools"] = ctx.files.elf_tools
        arguments.add_all(ctx.files.elf_tools or [
            cc_toolchain.ld_executable,
            cc_toolchain.objcopy_executable,
            cc_toolchain.nm_executable,
            cc_toolchain.ar_executable,
        ])
        arguments.add_all([engine.archive, api, output])
        ctx.actions.run(executable = ctx.executable._isolate, **run)

    library = cc_common.create_library_to_link(
        actions = ctx.actions,
        feature_configuration = feature_configuration,
        cc_toolchain = cc_toolchain,
        static_library = output,
        pic_static_library = output if engine.pic else None,
        alwayslink = engine.alwayslink,
    )
    linker_input = cc_common.create_linker_input(
        owner = ctx.label,
        libraries = depset([library]),
        user_link_flags = engine.user_link_flags,
        additional_inputs = depset(engine.additional_inputs),
    )
    return [
        DefaultInfo(files = depset([output])),
        CcInfo(
            compilation_context = engine_info.compilation_context,
            linking_context = cc_common.create_linking_context(linker_inputs = depset([linker_input])),
        ),
    ]

zzz_isolated_engine = rule(
    implementation = _zzz_isolated_engine_impl,
    doc = "A static engine archive with only its C API available under the original names.",
    attrs = {
        "api": attr.string_list(
            doc = "The only symbols to keep under their original global names. Pass ZZZ_EMBED_API.",
            mandatory = True,
            allow_empty = False,
        ),
        "engine": attr.label(
            doc = "A CcInfo target carrying the engine's single static archive (and its link flags).",
            mandatory = True,
            providers = [CcInfo],
        ),
        "elf_tools": attr.label_list(
            doc = "ELF tool overrides in script order (Linux only).",
            allow_files = True,
            cfg = "exec",
        ),
        "object_format": attr.string(
            doc = "ELF or Mach-O localization, or COFF archive symbol renaming.",
            default = "elf",
            values = ["elf", "macho", "coff"],
        ),
        "arch": attr.string(
            doc = "The Mach-O slice's -arch name (arm64); Mach-O only.",
            default = "",
        ),
        "public_diagnostics": attr.bool(
            doc = "Print the tools' diagnostics when one fails. Only for the self-test's fake " +
                  "engines: a real engine's can name its private symbols.",
            default = False,
        ),
        "_isolate": attr.label(
            default = Label("//bazel/zzz:isolate_engine.sh"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "coff_tools": attr.label_list(
            doc = "Pinned LLVM tools in isolate_engine_coff.sh argument order.",
            allow_files = True,
            cfg = "exec",
        ),
        "_isolate_coff": attr.label(
            default = Label("//bazel/zzz:isolate_engine_coff.sh"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
        "_isolate_macho": attr.label(
            default = Label("//bazel/zzz:isolate_engine_macho.sh"),
            allow_single_file = True,
            executable = True,
            cfg = "exec",
        ),
    } | apple_support.action_required_attrs() | apple_support.platform_constraint_attrs(),
    # apple: apple_support.run's Xcode environment for the Mach-O path.
    fragments = ["apple", "cpp"],
    toolchains = use_cc_toolchain(),
    provides = [CcInfo],
)
