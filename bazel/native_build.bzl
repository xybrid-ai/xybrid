"""Expose crates/llama-cpp-sys/native-build.json to Bazel.

native-build.json is the reviewed definition of how xybrid builds llama.cpp:
the CMake options every build sets, the static archives each feature links in
link order, which of them upstream installs and which a build stages, and the
platforms each build system covers. Cargo's build script reads it directly;
this repository rule reads it for Bazel and writes it to
`@llama_native_build//:defs.bzl` as `NATIVE_BUILD`, which //bazel:llama.bzl
resolves. The file is watched, so an edit re-evaluates the rule, the same way
//bazel:cargo_version.bzl follows Cargo.toml's version.
"""

SCHEMA = 1

def _native_build_impl(rctx):
    definition = json.decode(rctx.read(rctx.attr.definition, watch = "yes"))
    if definition.get("schema") != SCHEMA:
        fail("%s: schema %r is not the schema %d this rule reads" % (
            rctx.attr.definition,
            definition.get("schema"),
            SCHEMA,
        ))
    rctx.file("BUILD.bazel", "")
    rctx.file("defs.bzl", '"""Generated from %s by //bazel:native_build.bzl."""\n\nNATIVE_BUILD = %s\n' % (
        rctx.attr.definition,
        repr(definition),
    ))

native_build_repository = repository_rule(
    implementation = _native_build_impl,
    attrs = {
        "definition": attr.label(
            doc = "crates/llama-cpp-sys/native-build.json.",
            mandatory = True,
        ),
    },
    doc = "Writes native-build.json to defs.bzl as NATIVE_BUILD.",
)
