# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Published solver images.

CI pushes every solver's image to GHCR on each commit to ``main``, tagged
``latest``, and tags the images of a release commit with the release version
(see ``.github/workflows/build-tesseracts.yml``).
"""

from __future__ import annotations

import re
import subprocess
from importlib.metadata import PackageNotFoundError, version

import yaml

from mosaic.benchmarks.core.config import TESSERACTS_DIR

REGISTRY = "ghcr.io/pasteurlabs/mosaic"


def _default_tag() -> str:
    """This Mosaic release as ``v<version>``, or ``latest`` for other installs."""
    try:
        installed = version("mosaic-bench")
    except PackageNotFoundError:
        return "latest"
    return f"v{installed}" if re.fullmatch(r"\d+\.\d+\.\d+", installed) else "latest"


def get_solver_image(solver: str, *, tag: str | None = None, pull: bool = True) -> str:
    """Pull a solver's published image from GHCR and return its reference.

    Pass the result to ``Tesseract.from_image``::

        from mosaic import get_solver_image
        from tesseract_core import Tesseract

        with Tesseract.from_image(get_solver_image("exponax")) as t:
            ...

    Args:
        solver: The solver's directory under ``mosaic/tesseracts/``, as
            ``"<domain>/<solver>"`` (for example
            ``"navier-stokes-grid/exponax"``), or as ``"<solver>"`` if no
            other domain has a solver of that name.
        tag: The image tag. Defaults to this Mosaic version (``"v0.4.0"``)
            for a release, and to ``"latest"``, the image of the newest
            ``main`` commit, for a development install.
        pull: Pull the image with ``docker pull`` unless it is present
            locally. An image already present is not updated, so run
            ``docker pull`` yourself to update ``latest``.

    Raises:
        ValueError: If no solver or more than one matches ``solver``.
    """
    pattern = solver if "/" in solver else f"*/{solver}"
    configs = sorted(TESSERACTS_DIR.glob(f"{pattern}/tesseract_config.yaml"))
    if len(configs) != 1:
        known = sorted(
            str(p.parent.relative_to(TESSERACTS_DIR))
            for p in TESSERACTS_DIR.glob("*/*/tesseract_config.yaml")
        )
        problem = "matches more than one solver" if configs else "is not a solver"
        raise ValueError(f"{solver!r} {problem}; choose from: {', '.join(known)}")
    name = yaml.safe_load(configs[0].read_text(encoding="utf-8"))["name"]
    ref = f"{REGISTRY}/{name}:{tag or _default_tag()}"
    if pull:
        present = subprocess.run(
            ["docker", "image", "inspect", ref], capture_output=True, check=False
        )
        if present.returncode != 0:
            subprocess.run(["docker", "pull", ref], check=True)
    return ref
