"""Emitted-shape declarations: the run-level stamps — the combo-independent properties of a run
(geometry, provenance, self-description), the panels the three run-level checks read, and the
summary that carries them."""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from seikan.types.cells import (
    SummaryCell,
)
from seikan.types.pools import (
    PoolQuantiles,
)
from seikan.types.scalars import (
    BenchmarkMode,
    Direction,
    EvidenceBasis,
    ExclusionReason,
    OutcomeKind,
    OutcomeUnits,
    ParamValue,
    TargetMode,
    TargetShape,
)


class BarSpacing(TypedDict):
    """An index's clock geometry — ``timestamps.bar_spacing``, stamped as ``summary["bar_spacing"]``
    and into every ``describe`` profile."""

    min_seconds: int | float | None
    median_seconds: int | float | None
    max_seconds: int | float | None


class OutcomeStamp(TypedDict):
    """What was measured and in which algebra — ``summary["outcome"]``, stamped by
    ``study.runner``."""

    series: str
    kind: OutcomeKind
    units: OutcomeUnits


class RotationStamp(TypedDict):
    """The rotation null's resolution — ``summary["rotation"]``, stamped by ``study.runner``."""

    n_shifts: int
    p_resolution: float | None


class SourceAvailability(TypedDict):
    """ONE raw decision leaf's availability within one target —
    ``summary["sources"][target]["by_source"][label]``, built by ``study.sources.source_coverage``.
    """

    n_missing: int
    first_available: str | None


class SourceCoverage(TypedDict):
    """ONE target's per-source availability ledger — ``summary["sources"][target]``, built by
    ``study.sources.source_coverage``."""

    n_bars: int
    n_missing: int
    by_source: dict[str, SourceAvailability]


class CrossBreadthEntry(TypedDict):
    """One (cross node × combo) effective-universe profile — an entry of
    ``summary["cross_breadth"]``, built by ``study.runner`` over ``k``, each bar's count of the
    members the node reduced over (``evaluation.vectorize.cross_reduced``).
    """

    node: str
    params: dict[str, ParamValue]
    min_valid: int
    n_bars: int
    n_bars_evaluated: int
    n_bars_below_full: int
    k_min: int | None
    k_median: float | None
    k_max: int | None
    first_full_bar: str | None


class BaselineStats(TypedDict):
    """The statistical fields of ONE unconditional baseline pool —
    ``analysis.stats.baseline_summary``."""

    n_eligible: int
    mean_ret: float | None
    std_ret: float | None
    hit_rate: float | None
    ret_quantiles: PoolQuantiles
    worst_ret: float | None
    best_ret: float | None


class BaselinePool(BaselineStats):
    """One baseline ROW — the statistics plus the anchor geometry only ``study.runner`` can supply,
    mounted per (horizon × target) and, in basket mode, once pooled per horizon."""

    n_anchor_bars: int
    exclusions: dict[ExclusionReason, int]


class BaselineEntry(TypedDict):
    """One horizon's unconditional baseline — an entry of ``summary["baseline"]``, built by
    ``study.runner``. ``pooled`` is present exactly in basket mode."""

    horizon: int
    by_target: dict[str, BaselinePool]
    pooled: NotRequired[BaselinePool]


#: The one way the degradation-slope regression declines: no usable spread in the train scores.
type DegradationSlopeReason = Literal["degenerate_train_scores"]


class PboBlock(TypedDict):
    """The grid-level CSCV block — ``analysis.stats.cscv_pbo``, mounted as ``summary["pbo"]``. The
    pairing of a null ``pbo`` with its ``reason`` and the two count ledgers are cross-field
    invariants no ``TypedDict`` states: ``seikan.emitted`` checks them at emission."""

    pbo: float | None
    reason: Literal["single_candidate", "insufficient_data"] | None
    n_splits: int
    n_splits_attempted: int
    n_candidates_min: int
    n_candidates: int
    n_cells_scoreable: int
    n_cells_declared: int
    blocks: int
    lambda_mean: float | None
    oos_degradation_slope: float | None
    oos_degradation_slope_reason: DegradationSlopeReason | None
    prob_oos_loss: float | None


class RunSummary(TypedDict):
    """THE summary — the engine's whole report, built by ``study.runner.event_study``, carried on
    ``EventStudyResult.summary``, graded by ``checklist.grade_summary`` and emitted verbatim by
    ``serialize.serialize_result``.
    """

    params: list[str]
    targets: list[str]
    statistics_version: int
    evidence_basis: EvidenceBasis
    n_bars: int
    index_start: str | None
    index_end: str | None
    bar_spacing: BarSpacing
    n_cells_declared: int
    direction: Direction
    benchmark: BenchmarkMode | None
    benchmark_path: str | None
    outcome: OutcomeStamp
    target_shape: TargetShape
    target_mode: TargetMode
    rotation: RotationStamp
    pbo: PboBlock
    sources: dict[str, SourceCoverage]
    cross_breadth: list[CrossBreadthEntry]
    baseline: list[BaselineEntry]
    cells: list[SummaryCell]
