"""Emitted-shape declarations: the per-cell panel, ``summary["cells"]`` — assembled by
``study.runner`` and graded entry by entry by the checklist's five per-cell checks."""

from __future__ import annotations

from typing import NotRequired, TypedDict

from seikan.types.pools import (
    BenchmarkRegressionBlock,
    BucketMonotonicity,
    ConcentrationBlock,
    EpisodeBootstrapCI,
    EpisodeLedgerBlock,
    EpisodeProfileBlock,
    EpisodeStatsBlock,
    FeatureAssociation,
    FeatureBucketPanel,
    MaeQuantiles,
    MemberShareBlock,
    MfeQuantiles,
    PoolQuantiles,
    SubperiodEntry,
    TimingBlock,
)
from seikan.types.scalars import (
    ExitReason,
    ParamValue,
)


class CellTargetPanel(TypedDict):
    """ONE (cell × target) evidence panel — ``cells[i].by_target[target]``, built by
    ``study.runner``."""

    n: int
    n_nonoverlap: int
    mean_ret: float | None
    mean_ret_raw: float | None
    mean_ret_bench: float | None
    benchmark_regression: BenchmarkRegressionBlock
    hit_rate: float | None
    win_loss_ratio: float | None
    profit_factor: float | None
    std_ret: float | None
    skewness: float | None
    kurtosis: float | None
    tail_ratio: float | None
    cvar_5: float | None
    t_hac: float | None
    hac_se: float | None
    rot_p: float | None
    rot_n_null: int
    concentration: ConcentrationBlock
    boot: EpisodeBootstrapCI
    subperiods: list[SubperiodEntry]
    ret_quantiles: PoolQuantiles
    worst_ret: float | None
    best_ret: float | None
    mae_quantiles: MaeQuantiles
    mfe_quantiles: MfeQuantiles
    edge_ratio: float | None
    timing: TimingBlock


class CellPooledPanel(CellTargetPanel):
    """A BASKET cell's one cross-target evidence pool — ``cells[i].pooled``, built by
    ``study.runner``: the per-target panel's fields plus the member-mass decomposition."""

    member_share: MemberShareBlock


class CellOutcomeCoverage(TypedDict):
    """One target's censoring ledger over a cell's FULL rows — ``cells[i].outcome_coverage[t]``,
    built by ``study.runner``."""

    n_attempted: int
    n_closed: int
    exit_reasons: dict[ExitReason, int]


class CellDecisionCoverage(TypedDict):
    """One target's decision ledger — ``cells[i].decision_coverage[t]``, built by
    ``study.runner``."""

    n_bars: int
    n_undefined: int


class SummaryCell(TypedDict):
    """ONE declared (param combo × horizon) cell — an entry of ``summary["cells"]``, built by
    ``study.runner``. ``pooled`` is present on a basket cell and ABSENT (not null) on a conjunction
    cell."""

    cell_id: str
    params: dict[str, ParamValue]
    by_target: dict[str, CellTargetPanel]
    pooled: NotRequired[CellPooledPanel]
    episode_stats: EpisodeStatsBlock
    episode_ledger: EpisodeLedgerBlock
    episode_profile: EpisodeProfileBlock
    outcome_coverage: dict[str, CellOutcomeCoverage]
    decision_coverage: dict[str, CellDecisionCoverage]
    conditional_buckets: dict[str, FeatureBucketPanel]
    bucket_monotonicity: dict[str, BucketMonotonicity]
    feature_association: dict[str, dict[str, FeatureAssociation]]
