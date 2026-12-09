#!/usr/bin/env python3

# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the tesseract_config.yaml and mosaic.yaml of every solver.

Checks required fields, value constraints, and basic structure.
Exits non-zero if any errors are found.

Usage (in CI):
    python .github/scripts/validate-tesseract-configs.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

# The GPU memory settings every JAX solver runs with (docs/add-solver.qmd,
# "GPU memory settings"): no preallocation, and the same cap for all.
JAX_GPU_ENV = {
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.95",
}


def expected_image_name(solver: str, domain: str) -> str:
    """``<solver>_<domain>``, not repeating a domain word the solver ends with.

    For example ``exponax_navier_stokes_grid``, and ``fenics_structural_mesh``
    for ``structural-mesh/fenics-structural``.
    """
    first, _, rest = domain.partition("-")
    if solver.endswith(f"-{first}") and rest:
        domain = rest
    return f"{solver}_{domain}".replace("-", "_")


errors: list[str] = []
configs = sorted(Path("mosaic/tesseracts").rglob("tesseract_config.yaml"))

if not configs:
    print("ERROR: no tesseract_config.yaml files found")
    sys.exit(1)

for p in configs:
    try:
        with open(p) as f:
            doc = yaml.safe_load(f)
        if not isinstance(doc, dict):
            errors.append(f"{p}: not a YAML mapping")
            continue
        if "name" not in doc:
            errors.append(f"{p}: missing 'name' field")
        else:
            want = expected_image_name(p.parent.name, p.parent.parent.name)
            if doc["name"] != want:
                errors.append(f"{p}: name={doc['name']!r}, expected {want!r}")
        if "metadata" in doc and "mosaic" in (doc["metadata"] or {}):
            errors.append(f"{p}: move 'metadata.mosaic' to mosaic.yaml")
        m = p.parent / "mosaic.yaml"
        if not m.exists():
            errors.append(f"{m}: missing")
            continue
        with open(m) as f:
            mosaic_meta = yaml.safe_load(f)
        if not isinstance(mosaic_meta, dict):
            errors.append(f"{m}: not a YAML mapping")
            continue
        if not mosaic_meta.get("name"):
            errors.append(f"{m}: name is required")
        if not mosaic_meta.get("backend"):
            errors.append(f"{m}: backend is required")
        ad = mosaic_meta.get("ad_strategy")
        if ad is not None and ad not in ("autodiff", "adjoint", "hybrid", "null"):
            errors.append(
                f"{m}: ad_strategy={ad!r} not in (autodiff, adjoint, hybrid, null)"
            )
        color = mosaic_meta.get("color")
        if color is not None and not re.match(r"^#[0-9a-fA-F]{6}$", color):
            errors.append(f"{m}: color={color!r} is not valid hex (#RRGGBB)")
        for bool_field in ("uses_gpu", "differentiable"):
            val = mosaic_meta.get(bool_field)
            if val is not None and not isinstance(val, bool):
                errors.append(f"{m}: {bool_field}={val!r} must be a boolean")
        if mosaic_meta.get("backend") == "jax" and mosaic_meta.get("uses_gpu", True):
            env = doc.get("env") or {}
            for key, want in JAX_GPU_ENV.items():
                if env.get(key) != want:
                    errors.append(
                        f"{p}: env.{key} must be {want!r} for a JAX GPU solver"
                    )
    except Exception as e:
        errors.append(f"{p}: {e}")

print(f"Checked {len(configs)} tesseract configs")
if errors:
    for e in errors:
        print(f"  ERROR: {e}", file=sys.stderr)
    sys.exit(1)
print("All valid.")
