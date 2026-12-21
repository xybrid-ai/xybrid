"""Where //:llama_vulkan finds Shaderc's sources (see shaderc_sources.bzl).

A BUILD file cannot construct a Label, and the nested Shaderc project wants a
directory, so this resolves @llama_vulkan_shaderc's execroot path here.
"""

# The prepared Shaderc tree, as the cmake action's build_data.
SHADERC_SOURCES = Label("@llama_vulkan_shaderc//:srcs")

# That tree's root in the action, for GGML_VULKAN_SHADERC_SOURCE_DIR.
SHADERC_SOURCE_DIR = "$$EXT_BUILD_ROOT/%s/shaderc" % SHADERC_SOURCES.workspace_root
