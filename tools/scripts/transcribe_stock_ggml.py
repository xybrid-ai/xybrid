#!/usr/bin/env python3
"""Rewrite transcribe.cpp's src/transcribe.cpp for stock (llama.cpp) ggml.

Usage: transcribe_stock_ggml.py <in transcribe.cpp> <out transcribe.cpp>

transcribe.cpp vendors ggml with six downstream patches. xybrid shares
llama.cpp's stock ggml, so this tool removes the registration filter
(patch 0002), rejects requests to restrict registration, and substitutes
a null device UUID for the field from patch 0006.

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
        "static transcribe_status set_host_backend_mask(uint32_t mask) {\n",
        "static transcribe_status set_host_backend_mask(uint32_t mask) {\n"
        "    if (effective_backend_mask(mask) != TRANSCRIBE_BACKEND_MASK_ALL) {\n"
        "        transcribe::log_msg(TRANSCRIBE_LOG_LEVEL_ERROR,\n"
        '                            "transcribe_init_backends_ex: shared ggml cannot restrict backend registration");\n'
        "        return TRANSCRIBE_ERR_BACKEND;\n"
        "    }\n",
    ),
    (
        "                           [&] { return effective_backend_mask(host_backend_mask()); });\n",
        "                           [] { return static_cast<uint32_t>(TRANSCRIBE_BACKEND_MASK_ALL); });\n",
    ),
    (
        "    staged.device_uuid  = props.device_uuid;\n",
        "    // xybrid: stock ggml has no device_uuid (transcribe.cpp ggml patch 0006).\n"
        "    staged.device_uuid  = nullptr;\n",
    ),
]


def rewrite(text: str) -> str:
    text = text.replace("\r\n", "\n")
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
    with open(argv[2], "w", encoding="utf-8", newline="\n") as dst:
        dst.write(rewrite(text))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
