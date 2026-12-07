#!/usr/bin/env python3

# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Copy ``mosaic/mosaic_shared`` into every solver directory.

Solvers import the canonical schemas as ``mosaic_shared``. Each solver
directory carries its own copy next to ``tesseract_api.py``, so that it builds
and runs outside this repository. ``package_data`` in ``tesseract_config.yaml``
adds the copy to the image.

Every copy holds the whole package, not just the solver's domain: solvers of
different domains loaded into one process share a single ``mosaic_shared``
module, whichever copy is imported first.

Runs as a pre-commit hook. Rewrites copies that differ from the source,
deletes files the source no longer has, and exits 1 if it changed anything.

Usage:
    python .github/scripts/vendor-mosaic-shared.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("mosaic/mosaic_shared")
SOLVER_ROOTS = (Path("mosaic/tesseracts"), Path("tests/dummy_tesseracts"))
HEADER = (
    "# Copied from {source} by .github/scripts/vendor-mosaic-shared.py.\n"
    "# Edit the source, not this copy.\n"
)


def _source_files() -> dict[Path, str]:
    """Map each file's path relative to the package to its vendored content."""
    files = {}
    for path in sorted((ROOT / SOURCE).rglob("*.py")):
        rel = path.relative_to(ROOT / SOURCE)
        if "__pycache__" in rel.parts:
            continue
        header = HEADER.format(source=(SOURCE / rel).as_posix())
        files[rel] = header + path.read_text(encoding="utf-8")
    return files


def _solver_dirs() -> list[Path]:
    return sorted(
        api.parent
        for root in SOLVER_ROOTS
        for api in (ROOT / root).rglob("tesseract_api.py")
        if SOURCE.name not in api.relative_to(ROOT / root).parts
    )


def _sync(target: Path, files: dict[Path, str]) -> list[Path]:
    """Make ``target`` match ``files``. Returns the paths it changed."""
    changed = []
    for rel, content in files.items():
        path = target / rel
        if path.is_file() and path.read_text(encoding="utf-8") == content:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        changed.append(path)

    for path in sorted(target.rglob("*"), reverse=True):
        rel = path.relative_to(target)
        if "__pycache__" in rel.parts:
            continue
        if path.is_file() and rel not in files:
            path.unlink()
            changed.append(path)
        elif path.is_dir() and not any(
            p for p in path.iterdir() if p.name != "__pycache__"
        ):
            shutil.rmtree(path)
    return changed


def main() -> int:
    files = _source_files()
    changed = [
        path
        for solver_dir in _solver_dirs()
        for path in _sync(solver_dir / SOURCE.name, files)
    ]
    for path in changed:
        print(f"updated {path.relative_to(ROOT)}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
