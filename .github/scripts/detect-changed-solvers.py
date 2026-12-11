#!/usr/bin/env python3

# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Detect changed Tesseract solvers from a git diff.

Reads changed file paths from stdin (one per line) and prints a JSON
matrix of ``[{"domain": "...", "solver": "..."}]`` entries for solvers
whose directories contain changed files.

Prints ``[]`` if nothing changed.

With ``--ignore-vendored``, changes to a solver's vendored ``mosaic_shared/``
copy don't count. A ``mosaic_shared`` change rewrites the copy in every solver
directory, so without the flag it marks every solver as changed.

Usage (in CI):
    git diff --name-only BASE HEAD | python .github/scripts/detect-changed-solvers.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

TESSERACTS_DIR = Path("mosaic/tesseracts")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ignore-vendored",
        action="store_true",
        help="Skip changes under a solver's vendored mosaic_shared/ directory.",
    )
    args = parser.parse_args()

    diff_files = [line.strip() for line in sys.stdin if line.strip()]
    if not diff_files:
        print("[]")
        return

    # Match changed files to solver directories (any dir with
    # tesseract_config.yaml).
    changed: list[dict[str, str]] = []
    for cfg_path in sorted(TESSERACTS_DIR.rglob("tesseract_config.yaml")):
        solver_rel = str(cfg_path.parent.relative_to(TESSERACTS_DIR))
        meta_path = cfg_path.parent / "mosaic.yaml"
        mosaic_meta = {}
        if meta_path.exists():
            with open(meta_path) as f:
                mosaic_meta = yaml.safe_load(f) or {}
        prefix = f"mosaic/tesseracts/{solver_rel}/"
        vendored = f"{prefix}mosaic_shared/"
        if not any(
            f.startswith(prefix)
            and not (args.ignore_vendored and f.startswith(vendored))
            for f in diff_files
        ):
            continue
        parts = solver_rel.split("/", 1)
        entry: dict[str, str]
        if len(parts) == 2:
            entry = {"domain": parts[0], "solver": parts[1]}
        else:
            # Top-level solver (no domain subdirectory)
            entry = {"domain": parts[0], "solver": parts[0]}
        if mosaic_meta.get("name"):
            entry["display_name"] = mosaic_meta["name"]
        changed.append(entry)

    json.dump(changed, sys.stdout)
    print()


if __name__ == "__main__":
    main()
