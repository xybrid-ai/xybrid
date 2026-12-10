#!/usr/bin/env python3
"""Generate browser version headers from the same sources as native CMake.

Native builds configure ggml/src/ggml-version.h.in and src/llama-version.h.in
with CMake. The browser build renders those same templates here, so a macro
upstream adds to them reaches the browser too, and a placeholder this script
has no value for fails the build instead of leaving the macro undefined.
"""

import argparse
import json
import re
from pathlib import Path

PLACEHOLDER = re.compile(r"@([A-Za-z_][A-Za-z0-9_]*)@")


def cmake_version(path: Path, project: str) -> tuple[str, str, str]:
    source = path.read_text()
    parts = []
    for component in ("MAJOR", "MINOR", "PATCH"):
        match = re.search(rf"set\({project}_VERSION_{component}\s+(\d+)\)", source)
        if match is None:
            raise ValueError(f"{path}: missing {project}_VERSION_{component}")
        parts.append(match[1])
    return parts[0], parts[1], parts[2]


def template_values(project: str, cmake: Path, commit: str) -> dict[str, str]:
    """What CMake substitutes into <project>-version.h.in; the commit is the tracked one."""
    major, minor, patch = cmake_version(cmake, project)
    return {
        f"{project}_VERSION": f"{major}.{minor}.{patch}",
        f"{project}_VERSION_MAJOR": major,
        f"{project}_VERSION_MINOR": minor,
        f"{project}_VERSION_PATCH": patch,
        f"{project}_BUILD_COMMIT": commit,
    }


def render(template: Path, values: dict[str, str]) -> str:
    def substitute(match: re.Match) -> str:
        if match[1] not in values:
            raise ValueError(f"{template}: no browser value for @{match[1]}@")
        return values[match[1]]

    return PLACEHOLDER.sub(substitute, template.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama_cmake", type=Path)
    parser.add_argument("llama_template", type=Path)
    parser.add_argument("ggml_cmake", type=Path)
    parser.add_argument("ggml_template", type=Path)
    parser.add_argument("tracking", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    commit = json.loads(args.tracking.read_text())["commit"]
    if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("Invalid tracked llama.cpp commit")
    args.output.mkdir(parents=True, exist_ok=True)
    for project, cmake, template in (
        ("LLAMA", args.llama_cmake, args.llama_template),
        ("GGML", args.ggml_cmake, args.ggml_template),
    ):
        header = args.output / f"{project.lower()}-version.h"
        header.write_text(render(template, template_values(project, cmake, commit)))


if __name__ == "__main__":
    main()
