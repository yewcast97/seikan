"""Run a thesis through the observer-native forward-return event study → ``EventStudyResult``.

For each combo of the entry sweep (``dsl.schema.iter_param_assignments``) the runner builds the
firing mask, then for each ``horizon`` h records an OVERLAPPING observation at every firing bar:
there is no exit rule and no one-position-at-a-time state machine. An observation's return is the
forward return from its entry to h bars later, signed by ``direction`` — raw, or in excess of the
benchmark ``params.benchmark`` names (``_forward``). A window that did not close is censored
(:func:`_censoring`): its row stays in the observations frame, for charting and for the coverage
ledgers, and every statistic reads the CLOSED rows only.

Every DECLARED cell is measured once over the whole index and reported in ``summary["cells"]``, in
declaration order, a cell that never fired included: :func:`_measure_grid` records the declared grid
and :func:`_cells_panel` walks it. A basket cell (``thesis.target_mode``) carries the pooled
cross-target panel beside its per-target ones. The doctrine this serves — nothing is selected, the
caller prices the declared grid — is the package docstring's (``seikan``), and what each emitted key
means is ``contract.REPORT_FIELDS``'s to say.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import pairwise
from typing import Literal, NamedTuple, NotRequired, TypedDict

import numpy as np
import pandas as pd

from seikan.analysis.stats import (
    STATISTICS_VERSION,
    BarNumerators,
    PoolKey,
    ReliabilityPool,
    ReliabilityRead,
    ReliabilitySummary,
    baseline_summary,
    benchmark_regression,
    cell_conditional_buckets,
    concentration,
    cross_mean_bar_numerators,
    cross_mean_pooled_hac,
    cross_mean_pooled_mean,
    cscv_pbo,
    edge_ratio,
    episode_bootstrap_ci,
    episode_ledger,
    episode_profile,
    episode_stats,
    exact_mass,
    exact_mean,
    feature_outcome_association,
    mae_block,
    mass_share,
    mfe_block,
    pool_moments,
    pool_quantiles,
    pooled_reliability_summary,
    profit_factor,
    reliability_summary,
    subperiod_edges,
    subperiod_means,
    timing_summary,
)
from seikan.constants import DEFAULT_FEATURE_NAMES, NEXT_OPEN_OFFSET, OBSERVATION_COLUMNS
from seikan.data.market_data import MarketData
from seikan.dsl.schema import (
    Change,
    Field,
    RollingAgg,
    Series,
    Thesis,
    fmt_num,
    iter_cross_series,
    iter_param_assignments,
    iter_sweep_axis_names,
    render_series,
)
from seikan.evaluation import kernels, vectorize
from seikan.numeric import log_ratio_array, pct_change
from seikan.study.paths import (
    MeasureFn,
    bars_to_positive_full,
    bars_to_trough_full,
    excursion_extremum,
    shift_down,
    shift_rows,
)
from seikan.study.result import EventStudyResult
from seikan.study.sources import source_availability, source_coverage
from seikan.timestamps import bar_spacing
from seikan.types import (
    EXCLUSION_REASONS,
    EXIT_REASONS,
    BaselineEntry,
    BaselinePool,
    CellDecisionCoverage,
    CellOutcomeCoverage,
    CellPooledPanel,
    CellTargetPanel,
    CrossBreadthEntry,
    ExclusionReason,
    FeatureAssociation,
    OutcomeKind,
    OutcomeUnits,
    ParamValue,
    RunSummary,
    SummaryCell,
)

_NAN = float("nan")

#: One assignment of the swept ENTRY axes as a tuple, in sweep-axis order — the horizon is no
#: part of a combo. The key of the per-combo maps (the undefined-decision masks).
type ComboKey = tuple[ParamValue, ...]

#: A cell's parameter assignment as a tuple, in ``summary["params"]`` order: its combo, then the
#: horizon when it was swept. A pool's key (``analysis.stats.PoolKey``) is this plus its target.
type CellKey = tuple[ParamValue, ...]

#: The human-readable denomination each outcome algebra measures in, stamped beside the algebra so
#: no caller derives what a ``mean_ret`` of 0.03 IS from out-of-band knowledge.
_OUTCOME_UNITS: dict[OutcomeKind, OutcomeUnits] = {
    "pct": "fraction",
    "log": "log",
    "diff": "level_diff",
}


# Default feature snapshots at the firing bar (grouping variables for conditional analysis),
# price-only: short/medium momentum plus realized log-return vol — the most common "edge is actually
# a regime beta" confound. Overridden by `thesis.params.features`.
_FEATURE_NODES: dict[str, Series] = {
    "ret_5": Change(input=Field(column="close"), periods=5),
    "ret_20": Change(input=Field(column="close"), periods=20),
    "vol_14": RollingAgg(
        input=Change(input=Field(column="close"), kind="log"),
        window=14,
        agg="std",
    ),
}
# dsl.schema validates that no sweep axis shadows a default feature name against this same tuple —
# checked with a real raise, not `assert`, so the invariant survives `python -O`.
if tuple(_FEATURE_NODES) != DEFAULT_FEATURE_NAMES:  # pragma: no cover - import-time invariant
    raise RuntimeError(
        f"_FEATURE_NODES keys {tuple(_FEATURE_NODES)} drifted from "
        f"constants.DEFAULT_FEATURE_NAMES {DEFAULT_FEATURE_NAMES}"
    )


def _finite_column(df: pd.DataFrame, name: str) -> np.ndarray:
    """The FINITE values of one column of an observations sub-frame, as a float array. A path column
    (``mae`` / ``mfe``) is NaN on a row whose excursion window held a hole though its ``ret``
    closed, so its pool is a subset of the cell's ``n``: the non-finite entries are dropped before
    any order statistic is taken — not counted, not zero-filled."""
    col: np.ndarray = df[name].to_numpy(dtype=float)
    finite: np.ndarray = col[np.isfinite(col)]
    return finite


class _HorizonFrames(NamedTuple):
    """The combo-independent per-horizon frames — everything the measurement loop and the cells
    panel index at ``[bar, target]``: the (excess) forward return and its outcome-leg
    finiteness, the attribution legs, the pre-entry drift, the two excursion extrema, and the
    two path-timing frames."""

    fwd: np.ndarray
    tgt_finite: np.ndarray
    raw: np.ndarray
    bench: np.ndarray | None
    bwd: np.ndarray
    mae_ext: np.ndarray
    mfe_ext: np.ndarray
    bars_to_positive: np.ndarray
    bars_to_trough: np.ndarray


#: The reliability read of a pool no reliability pass scored (the per-target pass holds only pools
#: that fired with closed rows) — every field at its "no evidence" value. A module-level constant
#: (never mutated) so the panel assembly reads `.get(key, _MISSING_RELIABILITY)` with a TOTAL type.
_MISSING_RELIABILITY: ReliabilityRead = {
    "rot_p": _NAN,
    "rot_n_null": 0,
    "t_hac": _NAN,
    "hac_se": _NAN,
    "n_nonoverlap": 0,
}


def _aligned_column(df: pd.DataFrame, name: str) -> np.ndarray:
    """One column ROW-ALIGNED and unfiltered — the read for the PAIRED readers
    (``edge_ratio``, ``benchmark_regression``), which filter pairs themselves: feeding them
    :func:`_finite_column`'s per-leg finite subsets would silently mis-pair rows under asymmetric
    window holes."""
    col: np.ndarray = df[name].to_numpy(dtype=float)
    return col


def _censoring(tgt_finite: np.ndarray, bars: np.ndarray, h: int, n_bars: int) -> np.ndarray:
    """Why a window opened at each of ``bars`` did not close, the one classifier of the observations
    and the baseline: ``no_benchmark`` where the outcome leg alone was measurable (``tgt_finite`` —
    so the benchmark, or a basket member, was missing over the window), else ``open`` where the
    window runs past the last bar, else ``no_outcome`` (a hole in the measured leg). ``open`` is
    geometry every cell near the index end shows and the ``outcome_coverage`` check allows; a hole
    deleted an outcome and that check refuses it — which is why an in-bounds hole is never labelled
    ``open``. Without a benchmark an unclosed window's leg is never finite, so the first arm is
    empty there; a window past the end has no finite leg, so it reads ``open`` on every path."""
    past_end = bars + NEXT_OPEN_OFFSET + h > n_bars - 1
    return np.where(tgt_finite, "no_benchmark", np.where(past_end, "open", "no_outcome"))


def _baseline_panel(
    frames_by_h: dict[int, _HorizonFrames],
    horizon_values: list[int],
    n_bars: int,
    targets: list[str],
    bench_mode: str | None,
    basket: bool,
) -> list[BaselineEntry]:
    """``summary["baseline"]``: per horizon × target, the cells' own measurement with the entry
    condition removed — every anchor bar opens an observation. Pure reindexing of the per-horizon
    frames, no new measurement; :func:`_censoring` classifies each bar that did not close, so
    ``n_eligible + Σexclusions == n_anchor_bars``. A basket adds the pooled (bar × member) row per
    horizon, its counts the per-target sums (hand-averaging the per-target rows mis-weights under
    holes). NO cell-vs-baseline difference or uplift field is ever derived: the comparison is the
    caller's."""
    anchors = np.arange(max(n_bars - 1, 0))
    baseline_panel: list[BaselineEntry] = []
    for h in horizon_values:
        fwd_h = frames_by_h[h].fwd
        tf_h = frames_by_h[h].tgt_finite
        by_target_base: dict[str, BaselinePool] = {}
        pooled_rets: list[np.ndarray] = []
        pooled_excl: dict[ExclusionReason, int] = dict.fromkeys(EXCLUSION_REASONS, 0)
        for g, tgt in enumerate(targets):
            col = fwd_h[anchors, g]
            eligible = np.isfinite(col)
            reasons = _censoring(tf_h[anchors, g], anchors, h, n_bars)[~eligible]
            excl: dict[ExclusionReason, int] = {
                reason: int((reasons == reason).sum()) for reason in EXCLUSION_REASONS
            }
            rets_b = col[eligible]
            bs = baseline_summary(rets_b)
            # The anchor geometry first, then the statistical fields the return array carries —
            # `n_eligible` named ahead of the spread that re-sets it to the same value, so the row
            # reads counts-then-statistics in the order the arithmetic pin is checked in.
            by_target_base[tgt] = {
                "n_anchor_bars": int(anchors.size),
                "n_eligible": bs["n_eligible"],
                "exclusions": excl,
                **bs,
            }
            if basket:
                pooled_rets.append(rets_b)
                pooled_excl = {k: v + excl[k] for k, v in pooled_excl.items()}
        entry_h: BaselineEntry = {"horizon": h, "by_target": by_target_base}
        if basket:
            bs_p = baseline_summary(np.concatenate(pooled_rets) if pooled_rets else np.empty(0))
            if bench_mode == "cross_mean":
                # Every eligible bar is a FULL cross-section (one member's NaN leg voids the
                # bar's mean, censoring every member), so the pooled excess mean is zero BY
                # CONSTRUCTION — computed from the raw legs, it IS 0.0, never rounding residue.
                bs_p["mean_ret"] = cross_mean_pooled_mean(
                    frames_by_h[h].raw[anchors], np.isfinite(fwd_h[anchors])
                )
            entry_h["pooled"] = {
                "n_anchor_bars": int(anchors.size) * len(targets),
                "n_eligible": bs_p["n_eligible"],
                "exclusions": pooled_excl,
                **bs_p,
            }
        baseline_panel.append(entry_h)
    return baseline_panel


class _RunConfig(NamedTuple):
    """Everything ``event_study`` resolves from (thesis, md) before any measurement: the directional
    sign, the declared mode, the outcome read, the measured base frame and its geometry, the feature
    snapshots, the horizon axis, the sweep axes, and the benchmark column."""

    sign: float
    basket: bool
    outcome_series: str
    outcome_kind: Literal["pct", "log", "diff"]
    custom_outcome: bool
    base_np: np.ndarray
    n_bars: int
    targets: list[str]
    index: pd.DatetimeIndex
    features: dict[str, np.ndarray]
    feature_names: list[str]
    horizon_values: list[int]
    param_axes: list[str]
    sweep_axes: list[str]
    bench_mode: Literal["market", "cross_mean"] | None
    bench_col: np.ndarray | None


def _resolve_run_config(thesis: Thesis, md: MarketData) -> _RunConfig:
    sign = -1.0 if thesis.params.direction == "shortonly" else 1.0
    # The declared target semantics (dsl.schema.Thesis.target_mode). Basket ADDS the pooled
    # cross-target reads without changing any per-target number; conjunction emits none of them.
    basket = thesis.target_mode == "basket"
    # The measured frame (params.outcome): the target's open frame by default (a series target's
    # synthesized open IS its value column), else the outcome feed's as-of values, entered at the
    # same next bar. `_measure` owns the algebra `kind` picks.
    outcome_series = thesis.params.outcome.series
    outcome_kind = thesis.params.outcome.kind
    custom_outcome = outcome_series != "target"
    if custom_outcome:
        base_np = md.external_values(outcome_series)  # (rows × targets) asof feed values
    else:
        base_np = md.open.to_numpy(dtype=float)  # entry-price frame
    n_bars = base_np.shape[0]
    targets = md.targets
    index = md.index

    # Feature snapshots — any scalar-param Series, taken at the firing bar. `is not None`, never
    # truthiness: an explicitly-empty features dict is refused at DSL validation, so the ONLY
    # spelling of "use the defaults" is the omitted field.
    feature_nodes = thesis.params.features if thesis.params.features is not None else _FEATURE_NODES
    features: dict[str, np.ndarray] = {}
    for name, node in feature_nodes.items():
        value, init = vectorize.build_series(node, md)
        # A value the series carries before its init (a `cross_agg` broadcast into a member whose
        # own input has not started, a series computed from one) is no observation of that member,
        # as the decision side reads it: the snapshot is NaN there.
        features[name] = np.where(init.to_numpy(dtype=bool), value.to_numpy(dtype=float), np.nan)
    feature_names = list(feature_nodes)

    # A scalar horizon runs one window; a list sweeps it as its own "horizon" axis.
    hz = thesis.params.horizon
    swept_horizon = isinstance(hz, list)
    horizon_values: list[int] = list(hz) if isinstance(hz, list) else [hz]

    param_axes = iter_sweep_axis_names(thesis.entry, thesis.axes)
    # The entry-tree sweep axes alone — a combo dict's exact key set, BEFORE the horizon axis is
    # appended below. The canonical per-combo lookup key everywhere a combo indexes a dict.
    sweep_axes = list(param_axes)
    if swept_horizon:
        param_axes.append("horizon")

    # The benchmark (params.benchmark): "market" reads the `benchmark` key's open column here,
    # "cross_mean" needs none (the basket's own legs), None keeps the raw path. `_forward` owns the
    # subtraction.
    bench_mode = thesis.params.benchmark
    bench_col: np.ndarray | None = None
    if bench_mode == "market":
        if md.benchmark_open is None:
            raise ValueError(
                "params.benchmark='market' but MarketData has no benchmark_open: bind the "
                "benchmark's file (DataFiles.benchmark, --data benchmark=PATH)"
            )
        bench_col = md.benchmark_open.to_numpy(dtype=float).reshape(-1, 1)
    elif bench_mode == "cross_mean" and len(targets) < 2:
        # A hand-built MarketData can carry fewer members than the basket declares.
        raise ValueError(
            f"params.benchmark='cross_mean' needs >= 2 targets, but MarketData carries {targets}"
        )

    return _RunConfig(
        sign=sign,
        basket=basket,
        outcome_series=outcome_series,
        outcome_kind=outcome_kind,
        custom_outcome=custom_outcome,
        base_np=base_np,
        n_bars=n_bars,
        targets=targets,
        index=index,
        features=features,
        feature_names=feature_names,
        horizon_values=horizon_values,
        param_axes=param_axes,
        sweep_axes=sweep_axes,
        bench_mode=bench_mode,
        bench_col=bench_col,
    )


def _run_summary(
    thesis: Thesis,
    md: MarketData,
    cfg: _RunConfig,
    frames_by_h: dict[int, _HorizonFrames],
    rel: ReliabilitySummary,
    pooled_rel: ReliabilitySummary | None,
    rel_pools: list[ReliabilityPool],
    cross_breadth: list[CrossBreadthEntry],
    n_combos_declared: int,
    cells: list[SummaryCell],
    pooled_bar_numerators: dict[PoolKey, BarNumerators],
) -> RunSummary:
    """THE summary, built as ONE literal IN EMISSION ORDER (dict insertion is the emitted key
    order): the run-level keys, then ``cells``. ``contract.REPORT_FIELDS`` states what each key
    means; the comments here say only how a value is built."""
    # The shift count ANY rotation null in the report was formed over, hence the max: the pooled
    # pass rotates every fired member's mask, closed rows or not, so a basket whose members fired
    # only where no observation closes (the final bar) has no per-target null at all while its
    # pooled nulls rotated every shift.
    n_shifts = max(rel["n_shifts"], pooled_rel["n_shifts"] if pooled_rel is not None else 0)
    # Per-source availability (`sources.source_availability`), built once per run — the leaf SET is
    # a property of the entry tree, not of any combo — and whether or not anything fired: a run
    # whose sources are holed must say so even when the holes suppressed every firing.
    src_avail = source_availability(thesis, md)
    return {
        "params": list(cfg.param_axes),
        "targets": list(cfg.targets),
        "statistics_version": STATISTICS_VERSION,
        "evidence_basis": "full_sample",
        "n_bars": int(cfg.n_bars),
        "index_start": cfg.index[0].isoformat() if cfg.n_bars else None,
        "index_end": cfg.index[-1].isoformat() if cfg.n_bars else None,
        "bar_spacing": bar_spacing(cfg.index),
        # Every combo the sweep declared × every horizon, whether or not it fired.
        "n_cells_declared": n_combos_declared * len(cfg.horizon_values),
        "direction": thesis.params.direction,  # evidence stays self-describing
        "benchmark": cfg.bench_mode,
        "benchmark_path": md.benchmark_path,
        "outcome": {
            "series": cfg.outcome_series,
            "kind": cfg.outcome_kind,
            "units": _OUTCOME_UNITS[cfg.outcome_kind],
        },
        "target_shape": md.target_shape,
        "target_mode": thesis.target_mode,
        "rotation": {
            "n_shifts": n_shifts,
            "p_resolution": (1.0 / (1.0 + n_shifts)) if n_shifts else float("nan"),
        },
        # A GRID-LEVEL block (`cscv_pbo`), attached to no cell and read by no cell's grade.
        # `rel_pools` holds only pools that fired with closed rows, so the declared count is handed
        # in for the block's population ledger; the bar numerators let a split's mean read a
        # `cross_mean` bar at its exact excess sum.
        "pbo": cscv_pbo(
            rel_pools,
            cfg.n_bars,
            cfg.targets,
            mode=thesis.target_mode,
            n_cells_declared=len(cells),
            bar_numerators=pooled_bar_numerators,
        ),
        "sources": {
            tgt: source_coverage(src_avail, cfg.index, g) for g, tgt in enumerate(cfg.targets)
        },
        "cross_breadth": cross_breadth,
        "baseline": _baseline_panel(
            frames_by_h,
            cfg.horizon_values,
            cfg.n_bars,
            cfg.targets,
            cfg.bench_mode,
            cfg.basket,
        ),
        "cells": cells,
    }


class _DeclaredCell(TypedDict):
    """One declared cell, recorded in the measurement loop before anything about firing is known
    and read by the per-cell panel loop.

    ``cell_key`` carries the swept axes in ``param_axes`` order (the horizon included when it was
    swept) and keys the reliability reads and the ``cross_mean`` pooled dicts (the observations
    frame partitions by declared-cell ordinal); ``combo_key`` carries the ENTRY-TREE axes only and
    indexes the undefined-decision masks, which :func:`_measure_grid` keys by combo.
    """

    params: dict[str, ParamValue]
    cell_key: CellKey
    combo_key: ComboKey
    h: int


class _CellIdentity(TypedDict):
    """The head of a :class:`SummaryCell` as the panel loop opens it — identity, the per-target
    panel, and the basket-only ``pooled`` block — so the cell literal below can be completed in
    one expression while keeping ``pooled`` right after ``by_target`` in the emitted order."""

    cell_id: str
    params: dict[str, ParamValue]
    by_target: dict[str, CellTargetPanel]
    pooled: NotRequired[CellPooledPanel]


def _pool_panel(
    closed: pd.DataFrame,
    rc: ReliabilityRead,
    h: int,
    sub_edges: np.ndarray,
    sub_windows: list[tuple[str | None, str | None]],
    *,
    rets_pool: np.ndarray | None = None,
    pool_scale: int = 1,
) -> CellTargetPanel:
    """ONE pool's complete evidence panel over its CLOSED rows — the per-target panel
    ``cells[i].by_target[t]`` and, in basket mode, the pooled cross-target panel are the SAME
    builder over different row sets, so the two mirror each other by construction rather than
    by convention. ``rc`` is the pool's reliability read (or the no-evidence default).

    ``rets_pool`` (row-aligned with ``closed``; default its ``ret``) over ``pool_scale`` is what the
    panel's bar-closed SUMS read — the bootstrap's episode sums and the subperiod means (the HAC is
    mounted from ``rc``; :func:`_cells_panel`, the one caller that hands ``rets_pool`` in, replaces
    it with the exact read off the raw legs). Every row-level read stays on ``ret``.

    A pool with no closed rows still gets a full panel — n=0 and NaN statistics. An OMITTED target
    would read as "not applicable here" where the cell produced no evidence for a target it claims
    to hold across: the conjunction quietly narrowed.
    """
    rets = closed["ret"].to_numpy(dtype=float) if not closed.empty else np.empty(0)
    bars = (
        closed["firing_bar"].to_numpy(dtype=np.int64)
        if not closed.empty
        else np.empty(0, dtype=np.int64)
    )
    moments = pool_moments(rets)
    # The attribution legs: on closed rows both are finite exactly where `ret` is (a NaN in either
    # leg propagated into `ret` upstream), except `ret_bench`, which is all-NaN on an unbenchmarked
    # run and so aggregates to NaN → null.
    raw = _finite_column(closed, "ret_raw")
    bench = _finite_column(closed, "ret_bench")
    mean_raw = exact_mean(raw)
    mean_bench = exact_mean(bench)
    return {
        "n": moments["n"],
        "n_nonoverlap": int(rc["n_nonoverlap"]),
        "mean_ret": moments["mean_ret"],
        "mean_ret_raw": mean_raw,
        "mean_ret_bench": mean_bench,
        "benchmark_regression": benchmark_regression(
            _aligned_column(closed, "ret_raw"), _aligned_column(closed, "ret_bench")
        ),
        "hit_rate": moments["hit_rate"],
        "win_loss_ratio": moments["win_loss_ratio"],
        "profit_factor": profit_factor(rets),
        "std_ret": moments["std_ret"],
        "skewness": moments["skewness"],
        "kurtosis": moments["kurtosis"],
        "tail_ratio": moments["tail_ratio"],
        "cvar_5": moments["cvar_5"],
        "t_hac": rc["t_hac"],
        "hac_se": rc["hac_se"],
        "rot_p": rc["rot_p"],
        "rot_n_null": int(rc["rot_n_null"]),
        "concentration": concentration(rets),
        "boot": episode_bootstrap_ci(rets, bars, h, rets_pool=rets_pool, pool_scale=pool_scale),
        "subperiods": [
            {"start": w[0], "end": w[1], **counts}
            for w, counts in zip(
                sub_windows,
                subperiod_means(rets, bars, sub_edges, rets_pool=rets_pool, pool_scale=pool_scale),
                strict=True,
            )
        ],
        "ret_quantiles": pool_quantiles(rets),
        "worst_ret": float(np.min(rets)) if rets.size else _NAN,
        "best_ret": float(np.max(rets)) if rets.size else _NAN,
        # Each excursion block reads its own finite subset; `edge_ratio` PAIRS its rows itself.
        "mae_quantiles": mae_block(_finite_column(closed, "mae")),
        "mfe_quantiles": mfe_block(_finite_column(closed, "mfe")),
        "edge_ratio": edge_ratio(_aligned_column(closed, "mae"), _aligned_column(closed, "mfe")),
        "timing": timing_summary(
            _finite_column(closed, "bars_to_positive"),
            _finite_column(closed, "bars_to_trough"),
        ),
    }


def _cells_panel(
    cfg: _RunConfig,
    declared_cells: list[_DeclaredCell],
    observations: pd.DataFrame,
    frame_blocks: list[tuple[int, int, int]],
    per_pool: dict[PoolKey, ReliabilityRead],
    pooled_per_cell: dict[PoolKey, ReliabilityRead],
    undef_by_combo: dict[ComboKey, np.ndarray],
    pooled_mean_ret: dict[PoolKey, float],
    pooled_hac: dict[PoolKey, tuple[float, float]],
    pooled_bar_numerators: dict[PoolKey, BarNumerators],
) -> list[SummaryCell]:
    """``summary["cells"]``: ONE entry per DECLARED cell, in declaration order. The loop walks
    ``declared_cells`` (:func:`_measure_grid`'s declared grid), so a cell that never fired still
    gets its entry: no cell can be dropped for having produced nothing."""
    basket = cfg.basket
    feature_names = cfg.feature_names
    index = cfg.index
    n_bars = cfg.n_bars
    targets = cfg.targets
    # A `diff` outcome measures each target in its OWN level units (bp beside index points), so a
    # read that pools several targets' values has no unit there: the episode and bucket builders
    # null it (`commensurable`). Counts, timing and every per-target panel stand.
    commensurable = cfg.outcome_kind != "diff"
    # The cell axes: the swept entry axes with the horizon LAST and ALWAYS present — the
    # observations frame carries every one of them as a column, in the rendered label's order.
    cell_axes = [*cfg.sweep_axes, "horizon"]
    # Partition the observations frame ONCE by DECLARED identity. Each (cell × target) frame
    # `_measure_grid` appended is one contiguous block of it (the concatenation keeps frame order),
    # named by `frame_blocks` as (declared-cell ordinal, target ordinal, rows); a cell's rows are
    # its target blocks in declaration order, ascending. A row belongs to the cell that produced it
    # — never to whichever cell its axis columns' VALUES match: a frame types its columns by the
    # values it holds, and the concatenation reads an int64 column beside a uint64 one as one
    # float64, where two declared values can coincide — a value partition would hand both cells'
    # rows to one of them and none to the other.
    row_groups: dict[int, list[np.ndarray]] = {}
    target_groups: dict[tuple[int, int], np.ndarray] = {}
    start = 0
    for ci, g, n_rows in frame_blocks:
        block = np.arange(start, start + n_rows)
        target_groups[ci, g] = block
        row_groups.setdefault(ci, []).append(block)
        start += n_rows
    empty_rows = observations.iloc[0:0]

    # Subperiod geometry, computed ONCE from the joined index so every cell reads the SAME three
    # subperiods. The window timestamps are run geometry — a cell that never fired still reports the
    # real subperiods with n=0, exactly as it reports the real targets with NaN statistics.
    sub_edges = subperiod_edges(n_bars)
    sub_windows = [
        (index[a].isoformat(), index[b - 1].isoformat()) if b > a else (None, None)
        for a, b in pairwise(sub_edges)
    ]

    cells_panel: list[SummaryCell] = []
    for ci, dc in enumerate(declared_cells):
        cell_key = dc["cell_key"]
        blocks = row_groups.get(ci)
        rows = observations.iloc[np.concatenate(blocks)] if blocks else empty_rows
        # The cell needs BOTH pools: the FULL rows (censored observations included) are the only
        # place an unmeasured observation is visible, and the CLOSED rows are the only ones any
        # statistic may describe.
        rows_closed = rows[~rows["is_censored"]] if not rows.empty else rows
        # What a bar-closed SUM reads per closed row of a `cross_mean` basket: its bar's exact
        # numerator on the bar's first closed row, zeros on the others, over the member count
        # `pool_scale` (`cross_mean_bar_numerators`). None — every read on `ret` — outside
        # `cross_mean`. Valid ONLY over row sets that hold each bar's rows entirely or not at all:
        # the pooled panel's bootstrap draws and subperiods, the cross-target episodes (one bar, one
        # window, one episode), and a bucket over a bar it holds whole — never a per-target panel,
        # which holds one row of the bar.
        rets_pool: np.ndarray | None = None
        pool_scale = 1
        numerators = pooled_bar_numerators.get(cell_key)
        if numerators is not None:
            member = rows_closed["target"].map({t: g for g, t in enumerate(targets)})
            rets_pool = numerators.at(
                rows_closed["firing_bar"].to_numpy(dtype=np.int64), member.to_numpy(dtype=np.int64)
            )
            pool_scale = len(targets)

        undef = undef_by_combo[dc["combo_key"]]

        by_tgt: dict[str, CellTargetPanel] = {}
        cov: dict[str, CellOutcomeCoverage] = {}
        dec: dict[str, CellDecisionCoverage] = {}
        fa: dict[str, dict[str, FeatureAssociation]] = {}
        # Per-member |return|-mass, the raw material of the basket's `member_share` decomposition.
        mass_by_target: dict[str, Fraction] = {}
        for g, tgt in enumerate(targets):
            idx_t = target_groups.get((ci, g))
            rows_t = observations.iloc[idx_t] if idx_t is not None else empty_rows
            closed_t = rows_t[~rows_t["is_censored"]] if not rows_t.empty else rows_t
            rc = per_pool.get((*cell_key, tgt), _MISSING_RELIABILITY)
            by_tgt[tgt] = _pool_panel(closed_t, rc, dc["h"], sub_edges, sub_windows)
            rets_t = closed_t["ret"].to_numpy(dtype=float) if not closed_t.empty else np.empty(0)
            # The censoring ledger, over the pool's FULL rows: every observation lands under exactly
            # one of the four exit reasons, so the counts sum to `n_attempted`.
            counts = rows_t["exit_reason"].value_counts().to_dict() if not rows_t.empty else {}
            cov[tgt] = {
                "n_attempted": len(rows_t),
                "n_closed": int(counts.get("horizon", 0)),
                # ALL FOUR reasons for every target, zeros included, so a reader never has to guess
                # whether an absent key means "none" or "not counted".
                "exit_reasons": {k: int(counts.get(k, 0)) for k in EXIT_REASONS},
            }
            dec[tgt] = {
                "n_bars": int(n_bars),
                "n_undefined": int(undef[:, g].sum()),
            }
            mass_by_target[tgt] = exact_mass(rets_t)
            for fname in feature_names:
                vals = closed_t[fname].to_numpy(dtype=float) if not closed_t.empty else np.empty(0)
                fa.setdefault(fname, {})[tgt] = feature_outcome_association(vals, rets_t)

        head: _CellIdentity = {
            "cell_id": ",".join(f"{axis}={fmt_num(dc['params'][axis])}" for axis in cell_axes),
            "params": dict(dc["params"]),
            "by_target": by_tgt,
        }
        if basket:
            # The basket's POOLED cross-target panel: the SAME builder as `by_target[t]` over all
            # the cell's closed rows, plus the member-mass decomposition. `by_target` rides along as
            # attribution — which members carried the pool — never a per-member verdict.
            prc = pooled_per_cell.get(cell_key, _MISSING_RELIABILITY)
            # The pool's exact |return| mass is its members' (the targets partition the closed
            # rows), and each member's share is `mass_share`'s: NaN where the pool has no shares.
            total_mass = sum(mass_by_target.values(), Fraction(0))
            # A full decomposition over every declared member, NEVER ranked.
            member_share = {tgt: mass_share(mass_by_target[tgt], total_mass) for tgt in targets}
            pooled_panel = _pool_panel(
                rows_closed,
                prc,
                dc["h"],
                sub_edges,
                sub_windows,
                rets_pool=rets_pool,
                pool_scale=pool_scale,
            )
            if cell_key in pooled_mean_ret:
                # `cross_mean`: the exact reads off the raw legs (`_measure_grid`) replace the
                # builder's mean and the reliability pass's HAC over the rounded rows, on every pool
                # — so `t_hac` IS `mean_ret / hac_se`.
                pooled_panel["mean_ret"] = pooled_mean_ret[cell_key]
                t_hac, hac_se = pooled_hac[cell_key]
                pooled_panel["t_hac"] = t_hac
                pooled_panel["hac_se"] = hac_se
            head["pooled"] = {
                **pooled_panel,
                "member_share": {
                    "by_target": member_share,
                    "max_member_share_abs": (
                        max(member_share.values()) if total_mass > 0 else _NAN
                    ),
                },
            }
        # The two panels `cell_conditional_buckets` computes together, mounted below under the names
        # it keys them by; it finds the bars a bucket holds whole itself.
        buckets = cell_conditional_buckets(
            rows_closed,
            feature_names,
            rets_pool=rets_pool,
            pool_scale=pool_scale,
            commensurable=commensurable,
        )
        cell: SummaryCell = {
            **head,
            "episode_stats": episode_stats(rows_closed, commensurable=commensurable),
            "episode_ledger": episode_ledger(
                rows_closed,
                rets_pool=rets_pool,
                pool_scale=pool_scale,
                commensurable=commensurable,
            ),
            "episode_profile": episode_profile(
                rows_closed,
                rets_pool=rets_pool,
                pool_scale=pool_scale,
                commensurable=commensurable,
            ),
            "outcome_coverage": cov,
            "decision_coverage": dec,
            # Per cell only: there is no run-level pooled version — a pooled qcut would re-cut every
            # time a cell joined the grid.
            "conditional_buckets": buckets["conditional_buckets"],
            "bucket_monotonicity": buckets["bucket_monotonicity"],
            "feature_association": fa,
        }
        cells_panel.append(cell)

    return cells_panel


class _GridResult(NamedTuple):
    """Everything the measurement loop produces: the per-observation frames and the declared
    (cell, target) each one measures, the reliability-pass inputs (per-target and pooled), the
    DECLARED grid (recorded before anything about firing is known — the honesty invariant's raw
    material), the per-combo undefined-decision masks, the cross-sectional breadth ledger, the
    attempted combo count, and a `cross_mean` basket's exact pooled mean, pooled HAC and bar
    values per cell."""

    frames: list[pd.DataFrame]
    frame_cells: list[tuple[int, int]]
    rel_pools: list[ReliabilityPool]
    basket_pools: list[ReliabilityPool]
    declared_cells: list[_DeclaredCell]
    n_combos_declared: int
    undef_by_combo: dict[ComboKey, np.ndarray]
    cross_breadth: list[CrossBreadthEntry]
    pooled_mean_ret: dict[PoolKey, float]
    pooled_hac: dict[PoolKey, tuple[float, float]]
    pooled_bar_numerators: dict[PoolKey, BarNumerators]


def _measure_grid(
    thesis: Thesis,
    md: MarketData,
    cfg: _RunConfig,
    frames_by_h: dict[int, _HorizonFrames],
    measure: MeasureFn,
) -> _GridResult:
    """ONE pass over the declared grid: per combo, build the firing mask and its undefined ledger;
    per (combo × horizon × target), record every observation."""
    base_np = cfg.base_np
    basket = cfg.basket
    bench_mode = cfg.bench_mode
    features = cfg.features
    horizon_values = cfg.horizon_values
    index = cfg.index
    n_bars = cfg.n_bars
    param_axes = cfg.param_axes
    sign = cfg.sign
    sweep_axes = cfg.sweep_axes
    targets = cfg.targets
    frames: list[pd.DataFrame] = []
    # Beside each frame, the (declared-cell ordinal, target ordinal) it measures — its rows'
    # cell identity, which `_cells_panel` partitions the observations frame by.
    frame_cells: list[tuple[int, int]] = []
    rel_pools: list[ReliabilityPool] = []
    # The basket's OWN reliability roster, kept SEPARATE from `rel_pools`: the pooled rotation
    # null must rotate every FIRED member's COMPLETE mask — including a member whose every
    # observation is censored (past the data end or by a hole), and one that opened no
    # observation at all (its only firing on the final bar, which has no next open to enter at),
    # neither of which `rel_pools` (closed-rows-only by construction) ever holds — while
    # `rel_pools` feeds the per-target reliability pass AND `cscv_pbo`, whose combo-admissibility
    # reads would move if fired-but-uncloseable members appeared in it.
    basket_pools: list[ReliabilityPool] = []
    # THE DECLARED GRID — one entry per (combo × horizon), recorded as the loop declares it and
    # BEFORE anything about firing is known. `rel_pools` only ever holds cells that fired with
    # closed rows, and the observations frame holds no row for a combo with no observations, so
    # driving the per-cell panel off either would silently DELETE every cell that never fired — the
    # cell whose absence makes a surviving one look inevitable. The panel walks this list instead,
    # which is why `len(summary["cells"]) == n_cells_declared` holds by construction.
    declared_cells: list[_DeclaredCell] = []

    n_combos_declared = 0
    # Post-warmup undefined decision bars per combo — the raw material of each cell's
    # `decision_coverage`. Keyed by COMBO, not by (combo, horizon): the entry condition is what a
    # missing input renders undefined, and the measurement horizon has no say in it. Horizon
    # siblings therefore report the same counts, and nothing is ever summed across them.
    undef_by_combo: dict[ComboKey, np.ndarray] = {}
    # Cross-sectional breadth: per (cross node × combo), the per-bar count k of members the node's
    # kernel REDUCED over (`vectorize.cross_reduced` — memo hits here: the mask build already
    # materialized the node's frames), summarized. Keyed per combo because a swept input moves the
    # warmup: combos that do not move a node's input repeat the same entry, never a sum. ENTRY tree
    # only (features are evidence-side snapshots); cross nodes are legal only in basket mode, so a
    # conjunction run emits the empty panel by construction. Read by no check.
    cross_breadth: list[CrossBreadthEntry] = []
    # A `cross_mean` basket's exact reads per declared cell, from the RAW legs, which `_cells_panel`
    # mounts over the rounded rows' own: the pooled excess mean (`cross_mean_pooled_mean`), the
    # pooled HAC around that mean (`cross_mean_pooled_hac`) and the bar numerators the cell's other
    # bar-closed sums read (`cross_mean_bar_numerators`).
    pooled_mean_ret: dict[PoolKey, float] = {}
    pooled_hac: dict[PoolKey, tuple[float, float]] = {}
    pooled_bar_numerators: dict[PoolKey, BarNumerators] = {}
    exact_pooled_mean = basket and bench_mode == "cross_mean"
    for combo, entry in iter_param_assignments(thesis.entry, thesis.axes):
        n_combos_declared += 1
        # (bars × targets) bool: true, initialized and defined
        mask = vectorize.firing_mask(entry, md).to_numpy()
        combo_key = tuple(combo[axis] for axis in sweep_axes)
        undef_by_combo[combo_key] = vectorize.undefined_mask(entry, md)
        combo_params = {axis: combo[axis] for axis in sweep_axes}
        for cross_node in iter_cross_series(entry):
            k = vectorize.cross_reduced(cross_node, md).sum(axis=1)
            evaluated = k > 0
            k_eval = k[evaluated]
            full = k == len(targets)
            cross_breadth.append(
                {
                    "node": render_series(cross_node),
                    "params": combo_params,
                    "min_valid": cross_node.min_valid,
                    "n_bars": int(n_bars),
                    "n_bars_evaluated": int(evaluated.sum()),
                    "n_bars_below_full": int((evaluated & ~full).sum()),
                    "k_min": int(k_eval.min()) if k_eval.size else None,
                    "k_median": float(np.median(k_eval)) if k_eval.size else None,
                    "k_max": int(k_eval.max()) if k_eval.size else None,
                    "first_full_bar": (
                        index[int(np.argmax(full))].isoformat() if full.any() else None
                    ),
                }
            )
        for h in horizon_values:
            hf = frames_by_h[h]
            fwd = hf.fwd
            bwd = hf.bwd
            # The cell's identity carries the horizon ALWAYS, even when it is a fixed scalar the
            # sweep never varied: a cell that does not name its measurement window is not
            # reproducible from the report. `param_axes` holds "horizon" only when it was SWEPT,
            # so it stays the frame/lookup axis list while `params` stays the full identity.
            params = {**combo, "horizon": h}
            cell_key = tuple(params[axis] for axis in param_axes)
            declared_cells.append(
                {"params": params, "cell_key": cell_key, "combo_key": combo_key, "h": h}
            )
            closed_mask = np.zeros(fwd.shape, dtype=bool) if exact_pooled_mean else None
            for g, target in enumerate(targets):
                fire_all = np.flatnonzero(mask[:, g])
                if basket and fire_all.size:
                    # The roster above takes every FIRED member's COMPLETE mask, closed rows or not,
                    # on an anchor bar or not — hence BEFORE the anchor-bar filter below: the common
                    # shift must preserve the whole cross-sectional firing pattern.
                    basket_pools.append(
                        {
                            "key": (*cell_key, target),
                            "mask_col": mask[:, g],
                            "fwd_col": fwd[:, g],
                            "h": h,
                        }
                    )
                fire = fire_all[
                    fire_all + NEXT_OPEN_OFFSET <= n_bars - 1
                ]  # has a next bar to enter at
                if fire.size == 0:
                    continue
                ret = fwd[fire, g]
                closed = np.isfinite(ret)
                if closed_mask is not None:
                    closed_mask[fire[closed], g] = True
                fe = fire + NEXT_OPEN_OFFSET
                exit_full = fe + h
                exit_capped = np.minimum(exit_full, n_bars - 1)
                exit_idx = np.where(closed, exit_capped, n_bars - 1)
                entry_px = base_np[fe, g]
                exit_px = np.where(closed, base_np[exit_capped, g], np.nan)

                df = pd.DataFrame(
                    {axis: params[axis] for axis in (*sweep_axes, "horizon")},
                    index=range(fire.size),
                )
                df["target"] = target
                df["entry_time"] = index[fe]
                df["exit_time"] = index[exit_idx]
                # The firing BAR index (the basis of `nonoverlap_count` and the rotation cells) —
                # carried so every observations sub-frame can run the event-time HAC on actual bar
                # distances instead of event ordinals.
                df["firing_bar"] = fire
                df["entry_px"] = entry_px
                df["exit_px"] = exit_px
                df["ret"] = ret
                # The excess return's own legs (`_forward`), masked to CLOSED rows like `mae`/`mfe`,
                # never like `pre_ret`: the legs attribute `ret`, so they must cover exactly the
                # pool `ret`'s statistics describe — an unmasked raw leg on a `no_benchmark` row
                # would hand a caller a raw mean over a LARGER pool than the excess mean it
                # explains. Unbenchmarked, `ret_bench` is all-NaN: no benchmark leg, never a zero
                # one.
                df["ret_raw"] = np.where(closed, hf.raw[fire, g], np.nan)
                bench_h = hf.bench
                df["ret_bench"] = (
                    np.where(closed, bench_h[fire, 0], np.nan) if bench_h is not None else np.nan
                )
                df["pre_ret"] = bwd[fire, g]  # raw price drift into the entry (evidence-only)
                # The path columns read their frames at the ENTRY bar, the excursion window's start
                # (`paths.excursion_extremum`): `mae` (≤ 0) and `mfe` (≥ 0) are the window's adverse
                # and favorable extremum measured from the entry price, then the two timings. NaN on
                # an unclosed row.
                ext_at = hf.mae_ext[fe, g]
                mae_raw = sign * measure(ext_at, entry_px)
                df["mae"] = np.where(closed & np.isfinite(mae_raw), mae_raw, np.nan)
                fext_at = hf.mfe_ext[fe, g]
                mfe_raw = sign * measure(fext_at, entry_px)
                df["mfe"] = np.where(closed & np.isfinite(mfe_raw), mfe_raw, np.nan)
                df["bars_to_positive"] = np.where(closed, hf.bars_to_positive[fe, g], np.nan)
                df["bars_to_trough"] = np.where(closed, hf.bars_to_trough[fe, g], np.nan)
                df["exit_reason"] = np.where(
                    closed, "horizon", _censoring(hf.tgt_finite[fire, g], fire, h, n_bars)
                )
                df["is_censored"] = ~closed
                for fname, farr in features.items():
                    df[fname] = farr[fire, g]
                frames.append(df)
                frame_cells.append((len(declared_cells) - 1, g))

                if closed.any():
                    rel_pools.append(
                        {
                            "key": (*cell_key, target),
                            "mask_col": mask[:, g],
                            "fwd_col": fwd[:, g],
                            "h": h,
                        }
                    )
            if closed_mask is not None:
                mean_ret = cross_mean_pooled_mean(hf.raw, closed_mask)
                numerators = cross_mean_bar_numerators(hf.raw, closed_mask)
                pooled_mean_ret[cell_key] = mean_ret
                pooled_hac[cell_key] = cross_mean_pooled_hac(
                    fwd, closed_mask, numerators, mean_ret, h
                )
                pooled_bar_numerators[cell_key] = numerators

    return _GridResult(
        frames=frames,
        frame_cells=frame_cells,
        rel_pools=rel_pools,
        basket_pools=basket_pools,
        declared_cells=declared_cells,
        n_combos_declared=n_combos_declared,
        undef_by_combo=undef_by_combo,
        cross_breadth=cross_breadth,
        pooled_mean_ret=pooled_mean_ret,
        pooled_hac=pooled_hac,
        pooled_bar_numerators=pooled_bar_numerators,
    )


def event_study(thesis: Thesis, md: MarketData) -> EventStudyResult:
    """The forward-return event study of ``thesis`` over ``md``: every declared cell measured once
    over the whole index, as an :class:`EventStudyResult` whose ``data_report`` is unset.
    :func:`seikan.api.run_event_study` is the caller's entry point: it holds the measurement-side
    guards and attaches the report."""
    cfg = _resolve_run_config(thesis, md)
    # Unpacked once: the names the remaining spine (and the _measure/_forward closures) reads.
    sign, basket = cfg.sign, cfg.basket
    outcome_kind = cfg.outcome_kind
    custom_outcome, base_np, n_bars = cfg.custom_outcome, cfg.base_np, cfg.n_bars
    feature_names = cfg.feature_names
    horizon_values = cfg.horizon_values
    bench_mode, bench_col = cfg.bench_mode, cfg.bench_col

    # The measurement algebra (params.outcome.kind): pct = (b − a)/a through `numeric.pct_change`,
    # log = ln(b/a) through `numeric.log_ratio_array` (the leaf states both rules), diff = (b − a).
    # Non-finite (0-division, log of a non-positive ratio) → NaN, censoring the observation like any
    # other unmeasurable window — a pct or diff past the double range included: it has no
    # representable value, so it censors as `no_outcome` (silently: the overflow is expected, hence
    # `over="ignore"`).
    #
    # pct and log additionally require both endpoints STRICTLY POSITIVE. Both are ratio algebras and
    # are meaningless off a positive scale, but neither fails loudly: a percent change through zero
    # or between negative levels returns a FINITE number with an inverted sign, and ln of a
    # negative/negative ratio is finite too — both would be recorded as real returns. Censoring
    # makes them `no_outcome`, which the `outcome_coverage` check then refuses inside a graded pool
    # — the fail-closed direction. `diff` is untouched: signed levels are exactly what it exists to
    # measure. OHLCV targets cannot reach this (the strict reader already refuses non-positive
    # prices); series-shaped targets and feed outcomes can.
    def _measure(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            if outcome_kind == "pct":
                r = np.where((num > 0.0) & (den > 0.0), pct_change(num, den), np.nan)
            elif outcome_kind == "log":
                r = np.where((num > 0.0) & (den > 0.0), log_ratio_array(num, den), np.nan)
            else:  # diff
                r = num - den
        return r

    # Forward-return frame per horizon, indexed at the FIRING bar t (so it lines up with the firing
    # mask for the rotation null): fwd[t] = sign·measure(base[t+1+h], base[t+1]), NaN past the edge.
    # The benchmark is subtracted HERE, before anything is recorded, so every downstream statistic
    # (the rotation null, the HAC, the buckets, PBO) describes EXCESS returns. It returns the four
    # frames (fwd, tgt_finite, raw, bench): tgt_finite marks where the OUTCOME leg alone is
    # measurable, so `_censoring` can tell a benchmark-caused NaN (`no_benchmark`) from the rest;
    # raw is the pre-subtraction signed leg and bench the direction-signed benchmark leg (None when
    # no benchmark is declared) — retained so the observations frame and the panels can ATTRIBUTE
    # each excess observation (`ret ≈ ret_raw − ret_bench`) instead of discarding the legs the
    # subtraction consumed. Unbenchmarked, `raw` aliases `fwd` — no copy: the branches below rebind,
    # they never mutate in place.
    def _forward(h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        den = shift_rows(base_np, NEXT_OPEN_OFFSET)
        num = shift_rows(base_np, NEXT_OPEN_OFFSET + h)
        fwd = sign * _measure(num, den)
        fwd = np.where(np.isfinite(fwd), fwd, np.nan)
        tgt_finite = np.isfinite(fwd)
        raw = fwd
        bench: np.ndarray | None = None
        # A benchmark column is loaded for `params.benchmark == "market"` and for nothing else,
        # so its presence IS that mode.
        if bench_col is not None:
            bden = shift_rows(bench_col, NEXT_OPEN_OFFSET)
            bnum = shift_rows(bench_col, NEXT_OPEN_OFFSET + h)
            # The benchmark leg is measured in the SAME algebra as the outcome: subtracting a
            # PERCENT benchmark return from a LOG outcome would mix units silently; matched, a log
            # outcome yields the true log-excess ln(tgt ratio) − ln(bench ratio). `diff` + benchmark
            # is refused at DSL validation, so only the two ratio algebras arrive here.
            bret = _measure(bnum, bden)  # (rows × 1), broadcast across targets
            bench = sign * bret  # the direction-signed leg the subtraction consumes
            fwd = fwd - bench  # sign·(tgt_ret − bench_ret)
            fwd = np.where(np.isfinite(fwd), fwd, np.nan)
        elif bench_mode == "cross_mean":
            # Excess over the BASKET's own same-window mean (self included), in the outcome's own
            # algebra (`diff` never reaches here — basket refuses it at validation). Fail-closed:
            # any member's leg NaN at a bar voids the whole bar's benchmark leg, censoring every
            # member's firing there as `no_benchmark` — never a partial-basket mean, which would
            # quietly demean the surviving members by a DIFFERENT basket while their rows escape the
            # censoring ledger.
            #
            # The demeaning comes after the sign: `fwd` is already signed, and
            # sign·(tgt − mean(tgt)) ≡ signed − mean(signed), so it is exact for shortonly too —
            # which is also why the bar's mean IS the signed benchmark leg, needing no further sign.
            #
            # Each excess is the member's EXACT deviation from the bar's mean
            # (`kernels.cross_deviations`) and the bench leg the bar's exactly rounded mean
            # (`kernels.cross_means`), so `ret == ret_raw − ret_bench` holds to the bench leg's
            # rounding. A member whose own deviation leaves the double range is NaN alone —
            # silently, as `_measure`'s own overflow is.
            finite = np.isfinite(fwd)
            whole = finite.all(axis=1, keepdims=True)
            mu = kernels.cross_means(np.ascontiguousarray(fwd), finite)[:, None]
            bench = np.where(whole & np.isfinite(mu), mu, np.nan)
            excess = kernels.cross_deviations(np.ascontiguousarray(fwd), finite)
            fwd = np.where(np.isfinite(bench) & np.isfinite(excess), excess, np.nan)
        return fwd, tgt_finite, raw, bench

    # Pre-entry drift frame per horizon, indexed at the FIRING bar t like ``fwd`` so it aligns with
    # the firing mask: bwd[t] = sign·measure(base[t+1], base[t+1-h]) — the RAW move INTO the entry
    # over the same h-bar window as the forward measurement (never benchmark-adjusted: it is a
    # descriptive read of the measured path, not an outcome), sign-aligned with ``fwd``. Firing bars
    # whose pre-window precedes the data start are NaN, mirroring the forward-window censoring.
    def _backward(h: int) -> np.ndarray:
        num = shift_rows(base_np, NEXT_OPEN_OFFSET)  # base[t+1]
        den = shift_down(base_np, h - NEXT_OPEN_OFFSET)  # base[t+1-h]
        bwd = sign * _measure(num, den)
        return np.where(np.isfinite(bwd), bwd, np.nan)

    # Adverse frame for post-entry MAE (RAW path, never benchmark-adjusted — same doctrine as
    # ``pre_ret``). Long → the low frame (worst mark-to-market); short → the high frame. Feed
    # outcomes / series-shaped targets use the measured series itself (synthesized low=high=value).
    if custom_outcome:
        adverse_np = base_np
    elif sign > 0:
        adverse_np = md.low.to_numpy(dtype=float)
    else:
        adverse_np = md.high.to_numpy(dtype=float)
    # The FAVORABLE mirror — same frame selection reflected: long → the high frame (best interim
    # mark), short → the low frame, custom outcomes → the measured series itself. RAW path like the
    # adverse side, never benchmark-adjusted.
    if custom_outcome:
        favorable_np = base_np
    elif sign > 0:
        favorable_np = md.high.to_numpy(dtype=float)
    else:
        favorable_np = md.low.to_numpy(dtype=float)
    # EVERY combo-independent per-horizon frame, built once per horizon in ONE pass and carried as a
    # single record (each entry's arithmetic is independent, so the build order changes no value).
    frames_by_h: dict[int, _HorizonFrames] = {}
    for h in horizon_values:
        fwd_h, tgt_finite_h, raw_h, bench_h = _forward(h)
        frames_by_h[h] = _HorizonFrames(
            fwd=fwd_h,
            tgt_finite=tgt_finite_h,
            raw=raw_h,
            bench=bench_h,
            bwd=_backward(h),
            mae_ext=excursion_extremum(adverse_np, base_np, h, "min" if sign > 0 else "max"),
            mfe_ext=excursion_extremum(favorable_np, base_np, h, "max" if sign > 0 else "min"),
            bars_to_positive=bars_to_positive_full(base_np, h, sign, _measure),
            bars_to_trough=bars_to_trough_full(adverse_np, base_np, h, sign),
        )

    grid = _measure_grid(thesis, md, cfg, frames_by_h, _measure)
    frames = grid.frames
    rel_pools = grid.rel_pools
    basket_pools = grid.basket_pools
    declared_cells = grid.declared_cells
    n_combos_declared = grid.n_combos_declared
    undef_by_combo = grid.undef_by_combo
    cross_breadth = grid.cross_breadth

    # The observations frame's leading columns are a row's CELL identity — the swept entry axes,
    # then the horizon (always), then the target — ahead of the engine's own columns and the feature
    # snapshots.
    columns = [*cfg.sweep_axes, "horizon", "target", *OBSERVATION_COLUMNS, *feature_names]
    observations = (
        pd.concat(frames, ignore_index=True)[columns] if frames else pd.DataFrame(columns=columns)
    )

    # Overlap-aware inference, ONE pass over the whole index (`reliability_summary`): every pool on
    # its OWN firing mask against its OWN circular-shift null, so adding a cell to the grid changes
    # nothing already measured.
    rel = reliability_summary(rel_pools, n_bars)
    # The basket's pooled reliability reads (`pooled_reliability_summary`), off the basket's OWN
    # `basket_pools` roster (see `_measure_grid`) — one pooled entry per combo × horizon.
    # Conjunction runs form no pooled read at all.
    pooled_rel = pooled_reliability_summary(basket_pools, n_bars) if basket else None

    cells = _cells_panel(
        cfg,
        declared_cells,
        observations,
        [(ci, g, len(f)) for (ci, g), f in zip(grid.frame_cells, frames, strict=True)],
        rel["per_pool"],
        pooled_rel["per_pool"] if pooled_rel is not None else {},
        undef_by_combo,
        grid.pooled_mean_ret,
        grid.pooled_hac,
        grid.pooled_bar_numerators,
    )
    summary = _run_summary(
        thesis,
        md,
        cfg,
        frames_by_h,
        rel,
        pooled_rel,
        rel_pools,
        cross_breadth,
        n_combos_declared,
        cells,
        grid.pooled_bar_numerators,
    )

    return EventStudyResult(
        observations=observations,
        summary=summary,
        thesis=thesis,
    )
