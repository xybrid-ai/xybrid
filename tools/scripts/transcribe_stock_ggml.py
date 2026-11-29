#!/usr/bin/env python3
"""Rewrite transcribe.cpp's src/transcribe.cpp for stock (llama.cpp) ggml.

Usage: transcribe_stock_ggml.py <in transcribe.cpp> <out transcribe.cpp>

transcribe.cpp vendors ggml with six downstream patches. Two call sites in
src/transcribe.cpp need them: the backend registration filter (patch 0002,
``ggml_backend_set_reg_filter``) and ``ggml_backend_dev_props::device_uuid``
(patch 0006). xybrid compiles transcribe.cpp against llama.cpp's ggml, so the
Bazel build (``//:transcribe``) rewrites those two sites with this tool.

The cargo build applies the same rewrites in
``crates/transcribe-cpp-sys/build.rs`` (``STOCK_GGML_REWRITES``); keep both
equal. Each rewrite must match exactly once, so an upstream change to either
site fails the build instead of compiling something unexpected.
"""

from __future__ import annotations

import sys

REWRITES = [
    (
        "static const bool s_backend_reg_filter_installed = [] {\n"
        "    ggml_backend_set_reg_filter(&backend_reg_filter);\n"
        "    return true;\n"
        "}();\n",
        "// xybrid: stock ggml has no registration filter (transcribe.cpp ggml\n"
        "// patch 0002); the host decides which backends are compiled in.\n"
        "[[maybe_unused]] static const bool s_backend_reg_filter_installed = [] {\n"
        "    (void) &backend_reg_filter;\n"
        "    return false;\n"
        "}();\n",
    ),
    (
        "    staged.device_uuid  = props.device_uuid;\n",
        "    // xybrid: stock ggml has no device_uuid (transcribe.cpp ggml patch 0006).\n"
        "    staged.device_uuid  = nullptr;\n",
    ),
]


def rewrite(text: str) -> str:
    for old, new in REWRITES:
        count = text.count(old)
        if count != 1:
            raise SystemExit(
                f"transcribe_stock_ggml: expected exactly 1 match, found {count}:\n{old}"
                "transcribe.cpp changed a call site that needs its patched ggml."
            )
        text = text.replace(old, new, 1)
    return text


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        raise SystemExit(__doc__)
    with open(argv[1], encoding="utf-8") as src:
        text = src.read()
    with open(argv[2], "w", encoding="utf-8") as dst:
        dst.write(rewrite(text))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
