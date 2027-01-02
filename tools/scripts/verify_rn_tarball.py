"""Compare the tested npm archive with a fresh pack of the checked-out release."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile
import tempfile


PACKAGE = Path(__file__).resolve().parents[2] / "bindings/react-native"


def contents(path: Path) -> dict[str, tuple[int, bytes]]:
    """Compare file modes and bytes independently of gzip headers and tar order."""
    files = {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            if not member.isfile() or member.name in files:
                raise ValueError(f"unexpected or duplicate npm entry: {member.name!r}")
            with archive.extractfile(member) as source:
                files[member.name] = (member.mode, hashlib.file_digest(source, "sha256").digest())
    return files


def compare(candidate: Path, reference: Path) -> int:
    expected = contents(reference)
    actual = contents(candidate)
    for name in sorted(actual.keys() | expected.keys()):
        if actual.get(name) != expected.get(name):
            raise ValueError(f"tested React Native tarball differs from the tag at {name!r}")
    return len(actual)


def verify(candidate: Path) -> None:
    # Run the tag's prepack script, including TypeScript and the Swift copies.
    # Only the separately preserved simulator-tested candidate can be staged.
    with tempfile.TemporaryDirectory() as temporary:
        subprocess.run(["npm", "pack", "--pack-destination", temporary], cwd=PACKAGE, check=True)
        (reference,) = Path(temporary).glob("*.tgz")
        count = compare(candidate, reference)
    print(f"All {count} React Native files match the tagged sources.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    verify(parser.parse_args().archive)
