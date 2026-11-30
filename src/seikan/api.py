"""The library's two compute entry points over a loaded :class:`MarketData`:
:func:`run_event_study` (the full-grid event study) and :func:`list_firings` (the firing listing);
neither loads. A caller imports them, the loader (:func:`seikan.resolve_data_files`, then
:func:`seikan.load_market_data`) and :func:`seikan.canonical_dsl_hash` from the package root.
Everything here is stateless: no database, no network, no home directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NoReturn, cast

import pandas as pd

from seikan.constants import NEXT_OPEN_OFFSET
from seikan.data import strict_csv
from seikan.data.market_data import MarketData
from seikan.dsl.schema import (
    Constant,
    Thesis,
    fmt_num,
    iter_condition_series,
    iter_param_assignments,
    iter_source_leaves,
    render_series,
    series_source_leaves,
)
from seikan.evaluation import vectorize
from seikan.study.result import EventStudyResult
from seikan.study.runner import event_study
from seikan.types import DataIssue, DataReport, ParamValue

__all__ = ["FiringListing", "list_firings", "run_event_study"]


@dataclass
class FiringListing:
    """What :func:`list_firings` returns — the decision side of a thesis alone, per bar of the
    joined index: no forward returns, no statistics.

    The per-bar evidence is two frames rather than one wide matrix, because they answer two
    questions and the CLI writes each on its own flag: ``root_series`` says WHY a bar did or did not
    fire, ``firing_mask`` WHETHER it did.
    """

    series_end: pd.Timestamp  # last bar of the provided joined index (no freshness claim)
    # Wide per-bar VALUE frame on the joined index: one column per deduplicated root series node ×
    # target — the frame ``seikan run --root-series-out`` writes.
    root_series: pd.DataFrame
    # Wide per-bar 0/1 frame on the joined index: one column per (combo × target) — the frame
    # ``seikan run --firings-out`` writes.
    firing_mask: pd.DataFrame
    # The load's ``data_report`` (``md.data_report``).
    data_report: DataReport | None = None

    def __repr__(self) -> str:
        return (
            f"FiringListing(series_end={self.series_end!s}, "
            f"columns={self.firing_mask.shape[1]}, "
            f"firings={int(self.firing_mask.to_numpy().sum())})"
        )


def _refuse(md: MarketData, issues: list[DataIssue], message: str) -> NoReturn:
    """Refuse a pre-flight guard by AMENDING the loaded report — never rebuilding one, so the
    refusal can never invent a file it never read. A hand-built ``MarketData`` may carry no
    report at all (the loader always attaches one), in which case the payload carries the
    top-level errors alone — a partial report, honestly partial."""
    report = md.data_report
    refused: dict[str, object] = dict(report) if report is not None else {}
    refused["errors"] = [*(report["errors"] if report is not None else []), *issues]
    refused["ok"] = False
    # The no-report branch is a partial DataReport by design; the cast says so.
    raise strict_csv.DataError(cast("DataReport", refused), message)


def _ensure_loaded_for(md: MarketData, thesis: Thesis) -> None:
    """Refuse a ``MarketData`` loaded under another data declaration than ``thesis.data``: its feeds
    are aligned under THAT declaration's lags, window and targets, and so are the memos riding it,
    so a measurement on it would be evidence under a declaration the data was never read under. The
    loader refuses bindings that do not answer the declaration it loads, so ``md.targets`` and the
    loaded feeds are ``md.spec``'s own and comparing declarations compares what was loaded. A
    hand-built ``MarketData`` (no ``spec``) is its builder's own claim."""
    if md.spec is not None and md.spec != thesis.data:
        raise ValueError(
            "the MarketData was loaded under another data declaration than this thesis's "
            "(thesis.data: targets, feeds, lags, window) — load it for this thesis with "
            "load_market_data(thesis.data, files)"
        )


#: Fewer bars than this able to close an observation at the longest horizon warns
#: ``barely_sufficient``.
_MIN_CLOSABLE_BARS = 8


def _sufficiency(n_bars: int, horizons: int | list[int]) -> tuple[list[DataIssue], list[DataIssue]]:
    """The joined index against the longest horizon → ``(errors, warnings)``.

    A closed observation at the longest horizon ``h`` needs ``h + NEXT_OPEN_OFFSET + 1`` bars
    (the firing bar, the entry, ``h`` bars to the exit); below that no observation can ever close
    and the run is refused up front rather than producing an empty summary. A barely-sufficient
    index only warns.
    """
    hs = horizons if isinstance(horizons, (list, tuple)) else [horizons]
    h_max = max(int(h) for h in hs)
    need = h_max + NEXT_OPEN_OFFSET + 1
    closable = n_bars - (h_max + NEXT_OPEN_OFFSET)
    errors: list[DataIssue] = []
    warnings: list[DataIssue] = []
    if n_bars < need:
        errors.append(
            {
                "code": "insufficient_joined_index",
                "message": (
                    f"joined index has {n_bars} bars; the longest horizon ({h_max}) "
                    f"needs at least {need} (horizon + {NEXT_OPEN_OFFSET} + 1) for a single "
                    "closed observation"
                ),
            }
        )
    elif closable < _MIN_CLOSABLE_BARS:
        warnings.append(
            {
                "code": "barely_sufficient",
                "message": (
                    f"only {closable} bars can open a closed observation at the "
                    f"longest horizon ({h_max}) — statistics will be extremely thin"
                ),
            }
        )
    return errors, warnings


def _sufficient_report(md: MarketData, thesis: Thesis) -> DataReport | None:
    """The data_report a result carries — ``md.data_report`` itself, or a copy with this
    thesis's ``barely_sufficient`` join warning — refusing up front when the joined index cannot
    close a single observation at the longest horizon (:class:`~seikan.data.strict_csv.DataError`
    carrying the full data_report).

    ``md.data_report`` describes the load and is never written: the warning describes one thesis's
    horizon, and appended to the shared report it would surface in every result over that ``md``."""
    errors, warnings = _sufficiency(len(md.index), thesis.params.horizon)
    if errors:
        _refuse(md, errors, errors[0]["message"])
    # A hand-built ``MarketData`` may carry no report (the loader always attaches one).
    report = md.data_report
    if report is None or report["join"] is None or not warnings:
        return report
    join = report["join"]
    return {**report, "join": {**join, "warnings": [*join["warnings"], *warnings]}}


def _ensure_volume_available(md: MarketData, thesis: Thesis, *, include_features: bool) -> None:
    """Refuse up front when the thesis reads OHLCV field ``volume`` but the loaded data carries no
    volume column (series-shaped targets synthesize none) — raising
    :class:`~seikan.data.strict_csv.DataError` (CLI exit 2, the missing-input class) rather than
    letting ``MarketData.field`` raise its late ``ValueError`` deep in the runner (exit 4). With
    ``include_features`` the ``params.features`` series are scanned too (``run_event_study`` builds
    them; ``list_firings`` does not)."""
    if md.volume is not None:
        return
    leaves = set(iter_source_leaves(thesis.entry))
    if include_features:
        for node in (thesis.params.features or {}).values():
            leaves.update(series_source_leaves(node))
    if ("field", "volume") not in leaves:
        return
    where = "the entry condition" + (" (or a params.features series)" if include_features else "")
    message = (
        f"{where} reads OHLCV field 'volume' but the loaded data carries no volume column "
        "(series-shaped targets synthesize none)"
    )
    _refuse(md, [{"code": "missing_volume", "message": message}], message)


def _ensure_distinct_members(md: MarketData, thesis: Thesis) -> None:
    """Refuse a basket two of whose members read ONE series — the same file bytes (its sha256) and
    the same column: every cross-section would hold that member twice, the pooled panel count its
    rows twice and ``member_share`` split its |return| mass between two names, a member weight no
    node declares. A conjunction measures its targets side by side, so a series under two names
    moves no read there. Bytes are all the load can compare: a copy edited by a byte is another
    file, and what a name denotes stays the caller's knowledge. A hand-built ``MarketData`` (no
    report, no bound columns) is its builder's own claim."""
    if thesis.target_mode != "basket" or md.data_report is None or md.target_columns is None:
        return
    first: dict[tuple[str | None, str | None], str] = {}
    twice: list[str] = []
    # the load reports its targets first, in declaration order
    for name, entry in zip(md.targets, md.data_report["files"], strict=False):
        series = (entry["sha256"], md.target_columns.get(name))
        if series in first:
            twice.append(f"{name!r} and {first[series]!r} ({entry['path']})")
        else:
            first[series] = name
    if twice:
        message = (
            "basket members read one series — the same file bytes and the same column: "
            + "; ".join(twice)
            + ". A member bound twice enters every cross-section twice, counts its rows twice in "
            "the pooled panel and splits its |return| mass between two names; declare each "
            "series once"
        )
        _refuse(md, [{"code": "duplicate_member", "message": message}], message)


def run_event_study(thesis: Thesis, md: MarketData) -> EventStudyResult:
    """Run a thesis's forward-return event study and return its measured result.

    The caller loads: ``load_market_data(thesis.data, files)`` returns ``md``, the materialized
    market data (the strict-CSV front door, which raises :class:`~seikan.data.strict_csv.DataError`
    with a complete per-file report on any violation). One load serves this function and
    :func:`list_firings`, in either order: the evaluation memos ride it, so each series and
    condition is built at most once and a listing after an event study rebuilds nothing. It must be
    a load of THIS thesis's data declaration — ``ValueError`` otherwise: its feeds are aligned under
    the lags and window it was loaded with.

    The measurement-side guards live HERE, each a ``DataError``: a basket holding one series under
    two members refuses (:func:`_ensure_distinct_members`), an index too short to close one
    observation at the longest horizon refuses, as does a ``volume`` read against volume-less data
    (``params.features`` included). A barely-sufficient index is recorded as a join warning in the
    RESULT's ``data_report`` — a copy of ``md.data_report``, which describes the load alone and is
    never written, so a returned result never changes under a later call over the same ``md``.

    The measurement: the entry firing mask for every target and combo, an overlapping raw
    forward-return observation at each firing bar over every horizon (no exit condition, no position
    state machine), and the summary — one independently measured entry per DECLARED combo × horizon
    cell, non-firing combos included, with overlap-honest per-cell statistics; nothing is selected
    among them (the package docstring states the doctrine). The result carries the recorded
    observations, the summary and the ``data_report`` of everything that was read and checked.
    """
    _ensure_loaded_for(md, thesis)
    _ensure_distinct_members(md, thesis)
    data_report = _sufficient_report(md, thesis)
    _ensure_volume_available(md, thesis, include_features=True)
    result = event_study(thesis, md)
    result.data_report = data_report
    return result


def list_firings(thesis: Thesis, md: MarketData) -> FiringListing:
    """The decision side of the thesis over the provided series — the entry condition's firing
    mask and the root series it thresholds on, per bar — the counterpart to
    :func:`run_event_study` that measures nothing (no forward returns, no statistics, no
    horizon-runway requirement).

    ``md`` is the load :func:`run_event_study` takes, refused the same way when it answers another
    data declaration; of the guards, the basket's distinct members and the ``volume`` one apply,
    and the latter does not scan ``params.features``, which the listing never builds.

    The firing mask is ``vectorize.firing_mask``, built one combo of the swept entry axes at a time,
    so the listed firings are bit-identical to the bars the event study measures at. The measurement
    ``horizon`` does not affect it, so it is not part of the iteration (``iter_param_assignments``
    expands only the entry-tree sweeps). A firing is not an observation: a final-bar firing is
    listed although it has no next bar to enter at — the runner keeps only the firings it can enter,
    so that one has no observations row and no ``outcome_coverage`` count, and ``firing_mask`` is
    the one output it reaches. Whether the provided series is up to date is the caller's business —
    ``series_end`` only reports where the given joined index stops.

    ``root_series`` holds every deduplicated root series node (each threshold operand except bare
    constants — the operands of a Condition embedded in an event node included, since each is a
    decision root of its own — scalarized per combo, off the same memos, so no series is ever built
    twice), in first-appearance order with targets inner. A label that collides with ``datetime`` or
    an earlier column — as the strict reader compares headers, so ``close@A`` and ``close@a``
    collide — takes a ``#N`` suffix (:func:`_claim_column`) and the CSV re-reads; nothing else is
    reserved, so a feed named ``firing`` keeps its name. ``firing_mask`` holds the 0/1 column per
    (combo × target), named by :func:`_firing_mask_frame`.
    """
    _ensure_loaded_for(md, thesis)
    _ensure_distinct_members(md, thesis)
    _ensure_volume_available(md, thesis, include_features=False)
    value_cols: dict[str, tuple[str, pd.DataFrame]] = {}  # node canonical JSON -> (label, values)
    mask_cols: list[tuple[dict[str, ParamValue], pd.DataFrame]] = []  # (combo, its firing mask)
    for combo, entry in iter_param_assignments(thesis.entry, thesis.axes):
        fired = vectorize.firing_mask(entry, md)  # (bars × targets): true, initialized and defined
        for node in iter_condition_series(entry):
            if isinstance(node, Constant):  # a bare threshold cutoff, not a root series
                continue
            key = node.model_dump_json()  # scalarized-node identity == build_series memo key body
            if key not in value_cols:
                value_cols[key] = (render_series(node), vectorize.build_series(node, md)[0])
        mask_cols.append((combo, fired))
    return FiringListing(
        series_end=md.index[-1],
        root_series=_per_target_frame(md, list(value_cols.values())),
        firing_mask=_firing_mask_frame(md, mask_cols),
        data_report=md.data_report,
    )


def _claim_column(name: str, taken: set[str]) -> str:
    """``name``, or ``name#N`` for the smallest ``N ≥ 2`` whose header key
    (:func:`seikan.data.strict_csv.header_key`) no earlier column holds — claimed in ``taken``.
    Deterministic in claim order."""
    claimed, n = name, 1
    while strict_csv.header_key(claimed) in taken:
        n += 1
        claimed = f"{name}#{n}"
    taken.add(strict_csv.header_key(claimed))
    return claimed


def _per_target_frame(md: MarketData, labelled: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """One column per (label × target), labels outer, targets inner, on the bar index: named
    ``label@target`` when several targets run (``label`` alone otherwise), and claimed against
    ``datetime`` and every earlier column by :func:`_claim_column`."""
    multi = len(md.targets) > 1
    taken = {"datetime"}
    columns: dict[str, pd.Series] = {}
    for label, frame in labelled:
        for target in md.targets:
            name = f"{label}@{target}" if multi else label
            columns[_claim_column(name, taken)] = frame[target]
    out = pd.DataFrame(columns, index=md.index)
    out.index.name = "datetime"
    return out


def _firing_mask_frame(
    md: MarketData,
    mask_cols: list[tuple[dict[str, ParamValue], pd.DataFrame]],
) -> pd.DataFrame:
    """Assemble ``FiringListing.firing_mask``: one 0/1 column per (combo × target), in
    combo-iteration × target order, so identical runs on one platform and numeric stack emit
    byte-identical CSVs. Columns are named ``firing`` / ``firing[axis=value,...]`` with the
    ``@<target>`` suffix when several targets run — canonical names, one per combo × target, unique
    save in CASE: the strict reader compares headers case-insensitively, so targets ``A`` and ``a``
    would write ``firing@A`` and ``firing@a`` as one header it refuses, and the second takes a
    ``#N`` suffix (:func:`_claim_column`), as in the root-series frame."""
    labelled = [
        (
            "firing"
            if not combo
            else ("firing[" + ",".join(f"{k}={fmt_num(v)}" for k, v in combo.items()) + "]"),
            fired.astype(int),
        )
        for combo, fired in mask_cols
    ]
    return _per_target_frame(md, labelled)
