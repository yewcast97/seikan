"""Strict readers over drifted summary input: every numeric/panel read narrows through these
funnels, refusing rather than crashing.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping
from typing import SupportsFloat, TypeGuard, cast

import pandas as pd

from seikan.timestamps import parse_timestamp
from seikan.types import (
    EXIT_REASONS,
    OUTCOME_KINDS,
    TARGET_MODES,
    ExitReason,
    TargetMode,
)


def as_number(value: object) -> float | None:
    """float(value), with None/NaN/±inf/garbage collapsed to None (a NaN would sail past comparisons
    and an inf would sail THROUGH them; drifted non-finite input must produce a refusal, never a
    crash or a certified impossibility). An integer past the double range is the same class: JSON
    integers are unbounded, and ``float()`` of one raises rather than returning inf."""
    if value is None or isinstance(value, bool):
        return None
    try:
        # The conversion is duck-typed BY DESIGN — the ``except`` below IS the contract for
        # everything that does not convert (a dict, a list, a non-numeric string, an int past the
        # double range), which is why the parameter is an untrusted ``object``. The cast states that
        # intent to the type checker and changes nothing at run time.
        v = float(cast("SupportsFloat", value))
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def as_int(value: object) -> int | None:
    """The integer twin of :func:`as_number` — None on missing/non-finite/garbage/NON-INTEGRAL
    input, else the count EXACTLY: an integer within :func:`as_number`'s range, or a float holding
    one. Integrality is decided before anything rounds (``float()`` would round a string's value, or
    a large integer, first), so a string — or any number type but an integer or a float — is no
    count, and an integer keeps every digit. A fractional count is drifted input: truncating it
    would certify a count the summary never recorded."""
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, numbers.Integral) and as_number(value) is not None:  # a bool is no count
        return int(value)
    return None


def is_count(value: int | None) -> TypeGuard[int]:
    """Whether an :func:`as_int` read is a count: an integer that was readable, and not negative.
    The one definition every "is not a count — drifted input" refusal tests."""
    return value is not None and value >= 0


def as_share(value: object) -> float | None:
    """The share twin of :func:`as_number` — additionally None outside [0, 1]: a mass share beyond
    it is drifted input, not a number to compare."""
    v = as_number(value)
    if v is None or not (0.0 <= v <= 1.0):
        return None
    return v


def as_timestamp(value: object) -> pd.Timestamp | None:
    """A timestamp string as the instant it names, or None where it is no string or breaks the one
    timestamp rule (:mod:`seikan.timestamps`): no format is guessed."""
    if not isinstance(value, str):
        return None
    try:
        return parse_timestamp(value)
    except ValueError:
        return None


def target_list(s: Mapping[str, object]) -> list[str] | None:
    """The summary's target list, or None when it is missing/empty/not all strings.

    Target names index every panel and are ``sorted()`` to build stable ``observed`` payloads and
    set differences, where a non-string name would raise ``TypeError`` — a CRASH, when the contract
    is that drifted input refuses with a detail. Type-checking once, here, keeps every downstream
    sort total."""
    t = s.get("targets")
    if not isinstance(t, (list, tuple)) or not t:
        return None
    if not all(isinstance(x, str) for x in t):
        return None
    return list(t)


def target_mode(s: Mapping[str, object]) -> TargetMode | None:
    """The summary's ``target_mode`` stamp, or None unless it is EXACTLY one of the two rubric
    names.

    A stamp is never defaulted: were a missing or garbage stamp read as an assumed value, stripping
    it would choose how the summary is graded — the stamp-stripping bypass. This one SELECTS the
    rubric (conjunction: the weakest target decides; basket: the pooled panel is graded), so without
    it the question is unanswerable, and every check that dispatches on it refuses."""
    m = s.get("target_mode")
    return m if m in TARGET_MODES else None


def cell_panel(cell: object, key: str) -> dict[str, object]:
    """A string-keyed panel off a cell entry — ``{}`` when the entry is not a dict or the panel
    is missing/non-string-keyed. Every per-cell check reads its panels through this, so a
    malformed panel produces the same refusal in each of them."""
    if not isinstance(cell, dict):
        return {}
    return str_keyed(cell.get(key)) or {}


def target_set_mismatch(name: str, keys: Iterable[str], targets: Iterable[str]) -> str:
    """The refusal of a panel whose keys are not exactly the targets."""
    have, want = set(keys), set(targets)
    return (
        f"{name} does not cover the targets exactly "
        f"(missing={sorted(want - have)}, unexpected={sorted(have - want)})"
    )


def no_target_list(consequence: str) -> str:
    """The refusal of a check that needs the summary's target list and cannot read one."""
    return f"summary lacks a usable target list (non-empty, all strings) — {consequence}"


def int_ledger(
    reasons: dict[str, object],
) -> tuple[dict[str, int] | None, list[ExitReason]]:
    """Parse an exit-reason dict into countable non-negative ints, or ``(None, bad_keys)``.

    The one place the ledger's numeric hygiene is established: past a ``None`` return every
    reason count is a genuine int."""
    counts = {k: as_int(reasons.get(k)) for k in EXIT_REASONS}
    bad = sorted(k for k, v in counts.items() if not is_count(v))
    if bad:
        return None, bad
    return {k: v for k, v in counts.items() if v is not None}, []


def check_detail(ok: str, unmet: list[str], suffix: str = "") -> str:
    """The uniform check detail: the ok sentence when nothing is unmet, else every reason joined
    in APPEND order — the order is emitted text, so helpers that collect ``unmet`` preserve it."""
    return ok if not unmet else "; ".join(unmet) + suffix


def threshold_text(limit: str, rule: str) -> str:
    """A check's ``threshold`` where the limit is no single number: the limit in one line, then the
    key of the check's rule in ``seikan schema``. The rule's home is
    ``contract.CHECKLIST_CONTRACT``, so a report states the limit and points at the rule."""
    return f"{limit}; see checklist_contract.{rule} (seikan schema)"


def as_dict(value: object) -> dict[str, object]:
    """Collapse a maybe-dict read to ``{}`` — a drifted summary can carry anything under a key a
    check reads, and every panel read narrows through this one funnel."""
    return value if isinstance(value, dict) else {}


def str_keyed(value: object) -> dict[str, object] | None:
    """A per-target/per-source panel dict, or None unless every key is a string (same total-order
    discipline as :func:`target_list` — panel keys are sorted just as often)."""
    if not isinstance(value, dict):
        return None
    if not all(isinstance(k, str) for k in value):
        return None
    return value


def incommensurable_pool(s: Mapping[str, object]) -> tuple[bool, str]:
    """``(incommensurable, reason)`` for the summary's pooled CROSS-TARGET mass reads.

    A ``diff`` outcome measures each target in its OWN level units (bp, index points, ratio
    turns), so episode means and |return|-mass shares across several targets compare
    incomparables — a high-scale target dominates every pooled read. pct/log are commensurable.

    Fails CLOSED on an unreadable stamp, which is never defaulted (:func:`target_mode`): the runner
    ALWAYS writes the explicit ``outcome`` dict, so a multi-target summary that arrives without it,
    with ``None``, or with a kind outside the vocabulary is drifted input."""
    targets = s.get("targets")
    multi = isinstance(targets, (list, tuple)) and len(targets) > 1
    if not multi:
        return False, ""
    if "outcome" not in s:
        return True, (
            "summary carries no outcome stamp — the measurement algebra is unrecorded, so "
            "cross-target |return|-mass shares cannot be certified commensurable; drifted input"
        )
    outcome = s.get("outcome")
    kind = outcome.get("kind") if isinstance(outcome, dict) else None
    if kind not in OUTCOME_KINDS:
        return True, (
            f"outcome stamp is unreadable ({outcome!r} — kind not in {list(OUTCOME_KINDS)}); "
            "a null stamp is stripped input, and the measurement algebra "
            "is unverifiable either way; drifted input"
        )
    if kind == "diff":
        return True, (
            "outcome kind='diff' across multiple targets — cross-target |return|-mass shares "
            "mix incomparable level units; run per-target or use a pct/log outcome"
        )
    return False, ""
