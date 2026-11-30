"""Emitted-shape declarations: the checklist section."""

from __future__ import annotations

from typing import TypedDict

from seikan.types.scalars import (
    JsonValue,
)


class CheckResult(TypedDict):
    """One check's result, as each check function returns it: ``observed`` is what the check
    actually read (a scalar, or a per-target payload), ``threshold`` the limit it held that read to
    (a number for the sealed ceilings, otherwise a line that ends with the key of the check's rule
    in ``seikan schema``), and ``detail`` what held, or every unmet condition joined.

    The two payloads are typed from opposite sides of the trust boundary the checklist sits on:
    ``threshold`` is written BY the checklist, so it is JSON by construction, while ``observed``
    ECHOES what the check found in an untrusted summary — a drifted report may carry anything under
    the key a check looked at, and reporting it as found is how a refusal says what it saw.
    ``serialize.json_safe`` renders it at emission.
    """

    name: str
    met: bool
    observed: object
    threshold: JsonValue
    detail: str


class CellResult(TypedDict):
    """One declared cell's complete checklist result — an entry of the section's ``cells``.
    ``cell_id`` / ``params`` mirror the summary cell being graded, echoed as read: a drifted entry
    may carry neither."""

    cell_id: str
    params: dict[str, JsonValue]
    met: bool
    checks: list[CheckResult]


class ChecklistSection(TypedDict):
    """The report's whole ``checklist`` section and what ``checklist.grade_summary`` returns: one
    declaration."""

    checklist_version: int
    n_cells: int
    n_met: int
    run_checks: list[CheckResult]
    cells: list[CellResult]
