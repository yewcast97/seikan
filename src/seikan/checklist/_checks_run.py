"""The three run-level checks: evidence_complete, source_coverage, search_cap."""

from __future__ import annotations

from collections.abc import Mapping

from seikan.analysis.stats import STATISTICS_VERSION
from seikan.checklist._read import (
    as_dict,
    as_int,
    as_number,
    as_timestamp,
    check_detail,
    is_count,
    no_target_list,
    str_keyed,
    target_list,
    target_mode,
    target_set_mismatch,
    threshold_text,
)
from seikan.checklist.thresholds import Thresholds
from seikan.types import OUTCOME_KINDS, TARGET_MODES, CheckResult


def _assignment(params: dict[str, object]) -> tuple[tuple[str, object], ...]:
    """A parameter assignment's identity: its items in key order, each value read as this checklist
    reads every number (:func:`as_number` — ``1``, ``1.0`` and ``"1"`` are one value; the DSL's
    sweep rule holds ``1`` and ``1.0`` to be one and refuses ``"1"``) and otherwise by its repr.
    The keys are unique, so the sort never compares two values. A rendered identity would read one
    assignment spelled two ways as two, and a declared cell copied over another in its other
    spelling would keep the grid looking complete."""
    return tuple(
        sorted((k, n if (n := as_number(v)) is not None else repr(v)) for k, v in params.items())
    )


def _check_evidence_complete(s: Mapping[str, object], t: Thresholds) -> CheckResult:
    """``evidence_complete``: the summary carries the stamps, the geometry and the panels the rest
    of the checklist grades, every refusal collected. The rule and its reasons:
    ``contract.CHECKLIST_CONTRACT["run_checks"]["evidence_complete"]``; an unreadable
    ``target_mode`` stamp refuses as :func:`target_mode` says. An entry with no readable ``params``
    is no part of the duplicate scan: it is ``cell_evidence``'s to refuse, and only its own."""
    targets = target_list(s)
    mode = target_mode(s)
    stats_v = s.get("statistics_version")
    basis = s.get("evidence_basis")
    outcome = s.get("outcome")
    n_declared = as_int(s.get("n_cells_declared"))
    n_bars = as_int(s.get("n_bars"))
    cells = s.get("cells")
    src = str_keyed(s.get("sources"))
    threshold = threshold_text(
        f"a complete summary: statistics_version=={STATISTICS_VERSION}, every stamp and panel, "
        "len(cells)==n_cells_declared",
        "run_checks.evidence_complete",
    )
    unmet: list[str] = []
    if stats_v != STATISTICS_VERSION:
        unmet.append(
            f"statistics_version={stats_v!r} does not match this checklist's expected "
            f"{STATISTICS_VERSION} — the summary was produced by a different estimator revision "
            "and cannot be graded by this checklist; re-run the engine"
        )
    if basis != "full_sample":
        unmet.append(
            f"evidence_basis={basis!r} — every cell is graded on full-sample evidence; a "
            "summary describing any other basis was produced under a different contract"
        )
    if targets is None:
        unmet.append(
            "summary lacks a usable target list — targets must be a non-empty list of strings "
            "(a non-string name indexes no panel and cannot be verified); drifted input"
        )
    if "outcome" not in s:
        unmet.append(
            "summary carries no outcome stamp — the declared measurement algebra is what every "
            "reported claim is denominated in, so an unstamped summary cannot be graded"
        )
    elif (
        not isinstance(outcome, dict)
        or outcome.get("kind") not in OUTCOME_KINDS
        or not isinstance(outcome.get("series"), str)
        or not outcome.get("series")
    ):
        unmet.append(
            f"outcome stamp is unreadable ({s.get('outcome')!r}) — must be the explicit dict "
            "the runner always stamps ({series, kind} with a non-empty string series and kind "
            f"in {list(OUTCOME_KINDS)}); a null or partial stamp is stripped input, and "
            "both refuse; drifted input"
        )
    if mode is None:
        unmet.append(
            f"target_mode stamp missing or unreadable ({s.get('target_mode')!r} — not in "
            f"{list(TARGET_MODES)}) — the stamp SELECTS the rubric (conjunction: the weakest "
            "target decides; basket: the pooled panel is graded), so an unstamped summary "
            "cannot be graded under an assumed mode; drifted input"
        )
    elif mode == "basket":
        if targets is not None and len(targets) < 2:
            unmet.append(
                f"target_mode='basket' with {len(targets)} target(s) — a basket of one is "
                "degenerate and refused at validation; a summary carrying it is drifted input"
            )
        if isinstance(outcome, dict) and outcome.get("kind") == "diff":
            unmet.append(
                "target_mode='basket' with outcome kind='diff' — pooled level-unit returns "
                "have no common unit the engine can certify, and the combination is refused "
                "at validation; a summary carrying it is drifted input"
            )
    # Not collapsed into `elif mode == "conjunction" and s.get(...)` (ruff SIM102): `TargetMode`
    # holds exactly two values, so after the two arms above a type checker proves the mode test
    # always true and reports the collapsed form as a redundant expression. The arm keeps NAMING
    # its mode — an `else` would hand this conjunction-specific refusal to any third mode, the
    # ambient coupling this file refuses.
    elif mode == "conjunction":  # noqa: SIM102
        # The mirror of the basket-side re-refusals: validation admits cross_mean only in basket
        # mode, as it refuses basket+diff, so a conjunction-stamped summary claiming it can only be
        # a restamped basket — and restamping is precisely the one-field tamper that would otherwise
        # swap the pooled rubric for the per-target one it was refused under.
        if s.get("benchmark") == "cross_mean":
            unmet.append(
                "target_mode='conjunction' with benchmark='cross_mean' — the cross-target "
                "mean couples targets in the outcome, which conjunction forbids and "
                "validation refuses; a summary carrying both is a restamped basket; "
                "drifted input"
            )
    if n_declared is None:
        unmet.append(
            "summary carries no countable n_cells_declared — the declared grid size is "
            "unrecorded, so cross-cell multiplicity cannot be priced"
        )
    elif n_declared < 1:
        unmet.append(
            f"n_cells_declared={n_declared} — a run that declared no cell measured "
            "nothing; drifted summary input"
        )
    if n_bars is None:
        unmet.append(
            "summary carries no countable n_bars — the joined index length is the denominator "
            "every coverage read is verified against; drifted input"
        )
    elif n_bars < 1:
        unmet.append(f"n_bars={n_bars} — an empty index measures nothing; drifted summary input")
    sources_raw = s.get("sources")
    if isinstance(sources_raw, dict) and src is None:
        unmet.append(
            "sources is keyed by a non-string target name — it indexes no target; drifted input"
        )
    if not isinstance(sources_raw, dict):
        unmet.append(
            "summary lacks a sources panel — without per-source availability, decision inputs "
            "suppressed at the source cannot be ruled out"
        )
    elif src is not None and targets and set(src) != set(targets):
        unmet.append(target_set_mismatch("sources", src, targets))
    if not isinstance(cells, list):
        unmet.append(
            f"summary carries no cells panel (cells={type(cells).__name__}) — the per-cell "
            "record IS the report under this checklist; drifted input"
        )
    else:
        if n_declared is not None and len(cells) != n_declared:
            unmet.append(
                f"cells holds {len(cells)} entr(ies) but n_cells_declared={n_declared} — every "
                "declared combo × horizon must be on the record, non-firing ones included; a "
                "report missing declared cells has dropped cells from the search burden it "
                "declares"
            )
        first: dict[tuple[tuple[str, object], ...], int] = {}
        for i, cell in enumerate(cells):
            params = str_keyed(as_dict(cell).get("params"))
            if params is None:
                continue
            key = _assignment(params)
            if key in first:
                unmet.append(
                    f"cells[{first[key]}] and cells[{i}] name the same params {params!r} — one "
                    "declared cell on the record twice stands in for one that is missing; "
                    "drifted input"
                )
            else:
                first[key] = i
    observed = {
        "statistics_version": stats_v,
        "evidence_basis": basis,
        "target_mode": s.get("target_mode"),
        "targets": sorted(targets) if targets else None,
        "sources_covered": sorted(src) if src else None,
        "n_cells_declared": n_declared,
        "n_bars": n_bars,
        "n_cells": len(cells) if isinstance(cells, list) else None,
    }
    return CheckResult(
        name="evidence_complete",
        met=not unmet,
        observed=observed,
        threshold=threshold,
        detail=(
            check_detail(
                "stamps match and the summary carries every declared cell with its "
                "geometry and "
                "source panels",
                unmet,
            )
        ),
    )


def _check_source_coverage(s: Mapping[str, object], t: Thresholds) -> CheckResult:
    """``source_coverage``: availability of the RAW decision inputs — the entry tree's leaves, under
    the engine's own labels, which this check reads generically. Run-level because a leaf had data
    on a bar or did not, whichever parameters read it. Counting at the source puts no operator
    between a hole and its count; the holes the per-cell ``decision_coverage`` cannot see, the
    warmup rule and the start a leaf must have are
    ``contract.CHECKLIST_CONTRACT["run_checks"]["source_coverage"]``. ``n_bars`` is pure geometry
    (the joined index length), so ``n_missing <= n_bars`` and "the union cannot outnumber its parts"
    are verifiable arithmetic no property of the data can bend."""
    threshold = threshold_text(
        "per target: sources.n_missing == 0 and a first_available for every source",
        "run_checks.source_coverage",
    )
    targets = target_list(s)
    tset = set(targets) if targets else None
    sources = str_keyed(s.get("sources")) or {}
    run_bars = as_int(s.get("n_bars"))
    unmet: list[str] = []
    if tset is None:
        unmet.append(no_target_list("source coverage cannot be verified"))
    elif not sources:
        unmet.append(
            "summary lacks a sources panel — without per-source availability, firings "
            "suppressed by a hole under the decision inputs cannot be ruled out"
        )
    if run_bars is None:
        unmet.append(
            "summary carries no countable n_bars — the geometry every availability count is "
            "verified against is unrecorded; drifted input"
        )
    start, end = as_timestamp(s.get("index_start")), as_timestamp(s.get("index_end"))
    if start is None or end is None:
        unmet.append(
            "summary carries no readable index_start / index_end — the evaluated interval every "
            "first_available is verified against is unrecorded; drifted input"
        )
    by_target: dict[str, dict[str, object] | None] = {}
    observed: dict[str, object] = {"n_bars": run_bars, "by_target": by_target}
    for tgt in sorted(tset or set(sources)):
        entry = sources.get(tgt)
        entry = entry if isinstance(entry, dict) else None
        if entry is None:
            unmet.append(
                f"{tgt}: no per-source availability entry — decision inputs suppressed at the "
                "source cannot be ruled out for this target"
            )
            by_target[tgt] = None
            continue
        s_bars = as_int(entry.get("n_bars"))
        s_missing = as_int(entry.get("n_missing"))
        by_source = str_keyed(entry.get("by_source"))
        per_by_source: dict[str, dict[str, object]] = {}
        per: dict[str, object] = {
            "n_bars": s_bars,
            "n_missing": s_missing,
            "by_source": per_by_source,
        }
        by_target[tgt] = per
        if by_source is None:
            unmet.append(
                f"{tgt}.sources: by_source is missing or keyed by a non-string source name — "
                "drifted input"
            )
        if not is_count(s_bars) or not is_count(s_missing):
            unmet.append(
                f"{tgt}.sources: uncountable or negative availability counts — drifted input"
            )
            continue
        if run_bars is not None and s_bars != run_bars:
            unmet.append(
                f"{tgt}.sources: n_bars={s_bars} != the summary's n_bars={run_bars} — the "
                "availability panel spans a different interval than the run; drifted input"
            )
        if s_missing > s_bars:
            unmet.append(
                f"{tgt}.sources: n_missing={s_missing} exceeds the interval's n_bars={s_bars} — "
                "drifted input"
            )
        per_source_total = 0
        leaves = by_source or {}
        for label in sorted(leaves):
            leaf = leaves[label]
            leaf = as_dict(leaf)
            n_miss = as_int(leaf.get("n_missing"))
            first = leaf.get("first_available")
            per_by_source[label] = {"n_missing": n_miss, "first_available": first}
            # A missing key, or a start that is no bar of the run, is drifted input; an explicit
            # null is the runner's honest "no bar ever carried this input". Such a leaf decides
            # nothing itself, so it refuses nowhere downstream: this branch is the ONE place it can.
            if "first_available" not in leaf:
                unmet.append(
                    f"{tgt}.sources[{label}]: first_available is absent — whether this input "
                    "ever existed cannot be verified; drifted input"
                )
            elif first is None:
                unmet.append(
                    f"{tgt}: decision input {label} was never available on any bar of the "
                    "evaluated interval (first_available is null) — a never-available input "
                    "decides nothing itself, yet a decisive sibling settles the root over it "
                    "(T∨U = T) and every firing was taken without it; supply the series or "
                    "remove the leaf from the entry"
                )
            elif (available_at := as_timestamp(first)) is None:
                unmet.append(
                    f"{tgt}.sources[{label}]: first_available={first!r} is neither a "
                    "timezone-naive ISO-8601 timestamp nor null — drifted input"
                )
            elif start is not None and end is not None and not start <= available_at <= end:
                unmet.append(
                    f"{tgt}.sources[{label}]: first_available={first!r} lies outside the "
                    f"evaluated interval [{start.isoformat()}, {end.isoformat()}] — the first "
                    "bar an input was available on is a bar of the run; drifted input"
                )
            if not is_count(n_miss) or n_miss > s_bars:
                unmet.append(
                    f"{tgt}.sources[{label}]: n_missing is not a count within 0..{s_bars} — "
                    "drifted input"
                )
                continue
            per_source_total += n_miss
            if n_miss > 0:
                # data.start slices the bars, never a native feed's prints, so it cannot exclude a
                # hole counted before the first bar; data.end can still end the interval before one
                # that arrives inside it (a print after the last bar reaches no decision).
                remedy = (
                    "repair the feed, or end the interval before the hole with data.end — a "
                    "native read consumes every print before the first bar too, which "
                    "data.start cannot exclude"
                    if label.startswith("native:")
                    else "repair the series or exclude the region with data.start / data.end"
                )
                unmet.append(
                    f"{tgt}: decision input {label} is missing on {n_miss} of {s_bars} bar(s) "
                    "of the evaluated interval — a hole under the decision inputs suppresses "
                    "firings (and can survive a decisive sibling or a transform's warmup), "
                    f"so adverse firings may have been deleted; {remedy}"
                )
        if by_source is not None and s_missing > per_source_total:
            unmet.append(
                f"{tgt}.sources: n_missing={s_missing} exceeds the per-source total "
                f"{per_source_total} — the union cannot outnumber its parts; drifted input"
            )
    return CheckResult(
        name="source_coverage",
        met=not unmet,
        observed=observed,
        threshold=threshold,
        detail=(
            check_detail(
                "every raw decision input is available across the evaluated interval "
                "(warmup "
                "excluded), "
                "so no firing was suppressed by a missing input",
                unmet,
            )
        ),
    )


def _check_search_cap(s: Mapping[str, object], t: Thresholds) -> CheckResult:
    """``search_cap``: ``n_cells_declared`` — every declared combo × horizon, whether or not it
    fired — at most ``max_cells``. The rule and its reasons:
    ``contract.CHECKLIST_CONTRACT["run_checks"]["search_cap"]``."""
    cap = int(t.max_cells)
    n_declared = as_int(s.get("n_cells_declared"))
    if not is_count(n_declared):
        return CheckResult(
            name="search_cap",
            met=False,
            observed=n_declared,
            threshold=cap,
            detail=(
                "summary carries no countable n_cells_declared — the declared grid "
                "size "
                "cannot be certified"
            ),
        )
    ok = n_declared <= cap
    return CheckResult(
        name="search_cap",
        met=ok,
        observed=n_declared,
        threshold=cap,
        detail=(
            "declared search grid within the cap"
            if ok
            else f"n_cells_declared={n_declared} exceeds the search cap {cap} — narrow the "
            "declared sweep (the cap is structural: non-firing combos cannot shrink it)"
        ),
    )


RUN_CHECKS = (
    _check_evidence_complete,
    _check_source_coverage,
    _check_search_cap,
)
