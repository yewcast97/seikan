"""The checklist — grades one engine summary (``EventStudyResult.summary``).

ONE checklist, applied to every declared cell independently: three run-level checks, then five
per-cell checks on each cell, every one applied and reported — no short-circuit, no scalar verdict,
and the summary is never filtered. What a cell's ``met`` claims and does not claim, each check's
rule with its reasons, and which statistics ride as evidence no check reads are stated once, in
``seikan.contract.CHECKLIST_CONTRACT`` (``claim``, ``run_checks``, ``cell_checks``,
``evidence_only``), which ``seikan schema`` emits.

Two properties the code relies on:

- **Fail closed, never crash.** A summary is a document and may have drifted. Every numeric and
  panel read narrows through the strict readers of ``_read``, every check reads the summary on its
  own — none relies on another having run — and a missing, unreadable or impossible value refuses
  with a detail, never raises (:func:`grade_summary`).
- **One stamp selects the rubric.** ``support``, ``concentration`` and ``cell_evidence`` grade under
  the rubric the summary's ``target_mode`` stamp names, ``evidence_complete`` verifies the stamp,
  and it is never defaulted (``_read.target_mode``).

Across the three coverage checks a HOLE in the data can only ever REFUSE. What a file never held is
not a hole — a bar it omits leaves no row to count (the loader warns of a long gap), and history
before a series starts is warmup (``first_available`` reports it) — so the extent the files cover is
stamped, and the caller's to vouch for.

The package is layered: ``_read`` holds the strict readers over drifted input, ``_checks_run`` and
``_checks_cell`` the checks, ``_grade`` the driver and the checklist version, ``thresholds`` the
four thresholds. The result is the emitted section itself (``seikan.types.ChecklistSection``). This
facade is the public surface.
"""

from seikan.checklist._grade import CHECKLIST_VERSION, grade_summary
from seikan.checklist.thresholds import ENV_PREFIX, Thresholds, env_var, env_var_is_set

__all__ = [
    "CHECKLIST_VERSION",
    "ENV_PREFIX",
    "Thresholds",
    "env_var",
    "env_var_is_set",
    "grade_summary",
]
