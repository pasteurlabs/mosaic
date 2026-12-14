# Copyright 2026 Pasteur Labs. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""`mosaic status` and `mosaic compare` — report and diff benchmark status."""

from __future__ import annotations

import os
from pathlib import Path

import typer

from mosaic.benchmarks.cli import app
from mosaic.benchmarks.cli._status_helpers import (
    _status_collect_failures,
    _status_emit_snapshot,
    _status_print_failures,
    _status_print_problem_table,
    _status_print_summary,
)
from mosaic.benchmarks.core.console import print_warn
from mosaic.benchmarks.core.io import RESULTS_DIR_ENV
from mosaic.benchmarks.problems import get_config, problem_names


@app.command()
def status(
    problems: str = typer.Option(
        "all", "--problems", "-p", help="Comma-separated problems or 'all'"
    ),
    suites: str = typer.Option(
        "all", "--suites", help="Comma-separated suites or 'all'"
    ),
    failures: bool = typer.Option(
        False,
        "--failures",
        "-f",
        help="After the table, list every failed (experiment, solver) with its reason.",
    ),
    only_failures: bool = typer.Option(
        False,
        "--only-failures",
        help="Skip the table; print only the failure list.",
    ),
    format: str = typer.Option(
        "rich",
        "--format",
        help="Output format: rich (default terminal), md (GitHub-flavored markdown), json (machine-readable snapshot).",
    ),
    diff_against: str | None = typer.Option(
        None,
        "--diff-against",
        help="Path to a JSON snapshot (produced by --format json). When set with --format md, "
        "prepend a diff section (regressions, improvements, new/removed rows) before the full tables.",
    ),
    run_scope: str | None = typer.Option(
        None,
        "--run-scope",
        help="Path to a run-scope JSON ({label, solvers, problems, is_release_pr}). "
        "With --format md, prepend a coverage banner stating what was actually measured "
        "this run vs. shown from the baseline.",
    ),
    diff_label: str | None = typer.Option(
        None,
        "--diff-label",
        help="Name for the --diff-against comparison point in the diff header "
        "(e.g. a prior release tag like 'v0.1.1'). Defaults to 'base'.",
    ),
    docs_url: str | None = typer.Option(
        None,
        "--docs-url",
        help="Root URL of a rendered docs site. In the --diff-against diff, each "
        "experiment then links to its chart on the site's results pages.",
    ),
    output_dir: Path | None = typer.Option(  # noqa: B008
        None,
        "--output-dir",
        "-o",
        help="Root directory for benchmark results (must match the directory used by 'mosaic run').",
    ),
) -> None:
    """Report per-solver completion status of every experiment on disk.

    Walks ``<results>/<problem>/<suite>/<experiment>/`` and, for each
    solver in the problem config, classifies the cell as:

      [green]ok[/]       solver produced valid data
      [dark_orange]anom[/]     valid but an outlier per the problem's status_checks
      [red]fail[/]      solver was attempted but its entry is empty/invalid/NaN
      [dim]—[/]         no result file, or solver absent from the result
      [dim yellow]perm[/]     excluded (permanent — out of score denominator)
      [yellow]excl[/]     excluded (work-to-do — in score denominator)

    Pass [bold]--failures[/] to list every failed or anomalous cell with its
    reason.  Use [bold]--format md[/] or [bold]--format json[/] to emit a
    PR-friendly snapshot; pair [bold]--format md[/] with
    [bold]--diff-against[/] to render a regression/improvement diff.
    """
    if format not in ("rich", "md", "json"):
        raise typer.BadParameter(
            f"{format!r} is not one of 'rich', 'md', 'json'.", param_hint="'--format'"
        )
    if output_dir is not None:
        os.environ[RESULTS_DIR_ENV] = str(output_dir.resolve())

    from mosaic.benchmarks.core.status import (
        ANOMALY,
        FAILED,
        NOT_RUN,
        SUITES,
        collect_status,
        tally,
    )

    problem_list = (
        problem_names()
        if problems == "all"
        else [p.strip() for p in problems.split(",")]
    )
    suite_list = (
        list(SUITES) if suites == "all" else [s.strip() for s in suites.split(",")]
    )
    unknown_suites = [s for s in suite_list if s not in SUITES]
    if unknown_suites:
        raise typer.BadParameter(
            f"{unknown_suites[0]!r} is not one of {', '.join(map(repr, SUITES))}.",
            param_hint="'--suites'",
        )

    # ── non-rich formats: skip terminal rendering and emit a snapshot ─────
    if format in ("md", "json"):
        _status_emit_snapshot(
            problem_list,
            suite_list,
            format,
            diff_against,
            run_scope,
            diff_label,
            docs_url,
        )
        return

    failure_records: list[
        tuple[str, str, str, str, str, bool]
    ] = []  # (problem, row, solver, status, reason, stale)
    # tuple layout: (problem, ok, anom, fail, missing, excl_work, excl_perm, stale, stale_ok, score, score_n)
    per_problem_tally: list[tuple] = []

    for problem in problem_list:
        try:
            cfg = get_config(problem)
        except Exception as exc:
            print_warn(f"{problem}: {exc}")
            continue
        st = collect_status(cfg, suites=suite_list)
        for row in st.rows:
            for solver, explanation in row.unused_explanations.items():
                print_warn(
                    f"{problem}: {row.label} · {solver} passed every check; "
                    f"remove its explanation ({explanation})"
                )

        t = tally(st)
        score, score_n = t["score"], t["score_n"]
        per_problem_tally.append(
            (
                problem,
                t["fresh_ok"],
                t[ANOMALY],
                t[FAILED],
                t[NOT_RUN],
                t["excl_work"],
                t["excl_perm"],
                t["stale"],
                t["stale_ok"],
                score,
                score_n,
            )
        )

        if not only_failures:
            _status_print_problem_table(problem, st, t, score, score_n)

        failure_records.extend(_status_collect_failures(problem, st))

    if failures or only_failures:
        _status_print_failures(failure_records)

    # ── summary table: per-problem + overall ok-rate ─────────────────────────
    if per_problem_tally:
        _status_print_summary(per_problem_tally)


# ── `mosaic compare` ───────────────────────────────────────────────────────


@app.command("compare")
def compare(
    before: Path = typer.Argument(  # noqa: B008
        ...,
        help="Path to the 'before' JSON snapshot (from `mosaic status --format json`).",
    ),
    after: Path = typer.Argument(  # noqa: B008
        ...,
        help="Path to the 'after' JSON snapshot (from `mosaic status --format json`).",
    ),
    docs_url: str | None = typer.Option(
        None,
        "--docs-url",
        help="Root URL of a rendered docs site. Each experiment in the diff then "
        "links to its chart on the site's results pages.",
    ),
) -> None:
    r"""Compare two status snapshots and print a diff.

    Typical workflow:

        mosaic status --format json > before.json\n
        # … make changes, re-run benchmarks …\n
        mosaic status --format json > after.json\n
        mosaic compare before.json after.json

    The output is a Markdown-formatted summary of regressions,
    improvements, and new/removed rows between the two snapshots.
    """
    import json as _json

    for label, path in [("before", before), ("after", after)]:
        if not path.exists():
            typer.echo(f"Error: {label} file not found: {path}", err=True)
            raise typer.Exit(code=1)

    from mosaic.benchmarks.core.status import diff_snapshots, render_diff_markdown

    try:
        old_snapshot = _json.loads(before.read_text())
        new_snapshot = _json.loads(after.read_text())
    except Exception as exc:
        typer.echo(f"Error reading JSON snapshots: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    diff = diff_snapshots(old_snapshot, new_snapshot)
    typer.echo(render_diff_markdown(diff, docs_url=docs_url))
