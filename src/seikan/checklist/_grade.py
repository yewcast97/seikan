"""grade_summary: one uniform checklist applied to every cell independently."""

from __future__ import annotations

from collections.abc import Mapping

from seikan.checklist._checks_cell import CELL_CHECKS
from seikan.checklist._checks_run import RUN_CHECKS
from seikan.checklist.thresholds import Thresholds
from seikan.types import CellResult, ChecklistSection, JsonValue

#: The checklist version stamped into every report. Bumped whenever a check's SEMANTICS change
#: (new check, changed branch logic, changed default meaning) or the section's emitted shape
#: moves, so two results are comparable only when their checklist versions match. It names the
#: CHECKLIST semantics — ``seikan_version`` names the package and
#: ``analysis.stats.STATISTICS_VERSION`` the estimators the checklist reads.
CHECKLIST_VERSION = 4


def _cell_identity(entry: object, index: int) -> tuple[str, dict[str, JsonValue]]:
    """``(cell_id, params)`` for a summary cell entry, total over drifted input.

    Identity is the params plus the POSITION in the panel; the rendered ``cell_id`` is a label.
    A drifted entry that carries neither still gets a positional label so the caller can align
    ``checklist["cells"][i]`` with ``summary["cells"][i]`` and see exactly which cell was
    unreadable.
    """
    raw_id = entry.get("cell_id") if isinstance(entry, dict) else None
    cell_id = raw_id if isinstance(raw_id, str) else f"<unreadable cell[{index}]>"
    raw_params = entry.get("params") if isinstance(entry, dict) else None
    params = raw_params if isinstance(raw_params, dict) else {}
    return cell_id, params


def grade_summary(
    summary: Mapping[str, object], thresholds: Thresholds | None = None
) -> ChecklistSection:
    """Grade one engine summary → the report's ``checklist`` section
    (:class:`~seikan.types.ChecklistSection`): the three run-level checks once, then every entry of
    ``summary["cells"]`` by the five per-cell checks, in panel order, so ``checklist["cells"][i]``
    aligns with ``summary["cells"][i]``. A cell's ``met`` is the conjunction of its OWN checks and
    all run-level checks; there is no scalar verdict (``contract.CHECKLIST_CONTRACT["contract"]``).

    Nothing short-circuits and nothing is filtered: every check is applied and reported for
    every cell, and the summary itself is never modified. An unreadable ``cells`` panel yields no
    graded cells (``evidence_complete`` is already unmet); a malformed individual entry gets an
    unmet ``cell_evidence`` while its siblings grade normally. Drifted input refuses with a
    detail — this function does not raise on it.

    ``thresholds`` omitted, the thresholds are ``Thresholds()``: the canonical ones, tightened by
    any ``SEIKAN_*`` variable — an unknown or out-of-domain one raises ``pydantic.ValidationError``.
    """
    t = thresholds if thresholds is not None else Thresholds()
    s = summary or {}
    run_checks = [check(s, t) for check in RUN_CHECKS]
    run_all_met = all(c["met"] for c in run_checks)

    raw_cells = s.get("cells")
    cells: list[CellResult] = []
    if isinstance(raw_cells, list):
        for i, entry in enumerate(raw_cells):
            cell_id, params = _cell_identity(entry, i)
            checks = [check(entry, s, t) for check in CELL_CHECKS]
            cells.append(
                {
                    "cell_id": cell_id,
                    "params": params,
                    "met": run_all_met and all(c["met"] for c in checks),
                    "checks": checks,
                }
            )
    return {
        "checklist_version": CHECKLIST_VERSION,
        "n_cells": len(cells),
        "n_met": sum(1 for c in cells if c["met"]),
        "run_checks": run_checks,
        "cells": cells,
    }
