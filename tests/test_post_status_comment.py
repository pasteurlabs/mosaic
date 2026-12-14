# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for .github/scripts/post-status-comment.sh, with ``gh`` stubbed out."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / ".github" / "scripts" / "post-status-comment.sh"

REPORT = (
    "## Status diff vs base\n\n"
    "- 🔴 `ns-grid` · [`cost/spatial_cost`]"
    "(@DOCS_PREVIEW_URL@/results/ns-2d-periodic.html#suite-cost) · **XLB**\n"
)

# Answers the comment lookup with nothing (so the script creates a comment)
# and writes the body it posts to $BODY_FILE.
GH_STUB = """#!/usr/bin/env bash
for arg in "$@"; do
  case "$arg" in
    body=*) printf '%s' "${arg#body=}" > "$BODY_FILE" ;;
  esac
done
"""


def _posted_body(tmp_path: Path, preview_url: str | None) -> str:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(GH_STUB)
    gh.chmod(0o755)
    report = tmp_path / "report.md"
    report.write_text(REPORT)
    body = tmp_path / "body.md"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "owner/repo",
        "BODY_FILE": str(body),
    }
    env.pop("DOCS_PREVIEW_URL", None)
    if preview_url is not None:
        env["DOCS_PREVIEW_URL"] = preview_url
    subprocess.run(
        ["bash", str(SCRIPT), "42", str(report)],
        env=env,
        check=True,
        capture_output=True,
    )
    return body.read_text()


@pytest.mark.parametrize(
    "preview_url",
    [
        "https://mosaic--42.readthedocs.build/42/",
        "https://mosaic--42.readthedocs.build/42",
    ],
)
def test_chart_links_point_at_the_preview(tmp_path, preview_url):
    body = _posted_body(tmp_path, preview_url)
    assert (
        "[`cost/spatial_cost`]"
        "(https://mosaic--42.readthedocs.build/42/results/ns-2d-periodic.html#suite-cost)"
        in body
    )
    assert "@DOCS_PREVIEW_URL@" not in body


def test_chart_links_are_dropped_without_a_preview(tmp_path):
    body = _posted_body(tmp_path, None)
    assert "- 🔴 `ns-grid` · `cost/spatial_cost` · **XLB**" in body
    assert "@DOCS_PREVIEW_URL@" not in body
