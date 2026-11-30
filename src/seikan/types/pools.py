"""Emitted-shape declarations: the blocks computed over ONE observation pool, each with one shape
wherever it is mounted — most on a cell's per-target panels and, in a basket, its pooled panel; the
episode, bucket and association blocks once per cell; the member-mass decomposition on the pooled
panel alone. What each field means, and when it is null, is ``contract.REPORT_FIELDS``'s to say.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, NotRequired, TypedDict


class PoolQuantiles(TypedDict):
    """Seven order statistics of one pool — ``analysis.stats.pool_quantiles``: ``ret_quantiles`` on
    a panel, an episode profile and a baseline row, and the base of the two excursion blocks."""

    p05: float | None
    p10: float | None
    p25: float | None
    p50: float | None
    p75: float | None
    p90: float | None
    p95: float | None


class MaeQuantiles(PoolQuantiles):
    """The adverse-excursion block, ``mae_quantiles`` — ``analysis.stats.mae_block`` over a pool's
    finite ``mae`` values: their quantiles beside the block's own ``n``, ``mean`` and ``worst``."""

    n: int
    mean: float | None
    worst: float | None


class MfeQuantiles(PoolQuantiles):
    """The favorable twin of :class:`MaeQuantiles`, ``mfe_quantiles`` — ``analysis.stats.mfe_block``
    over the ``mfe`` values, with ``best`` for ``worst``."""

    n: int
    mean: float | None
    best: float | None


#: Why :func:`~seikan.analysis.stats.benchmark_regression` declined to fit.
type BenchmarkRegressionReason = Literal[
    "no_paired_observations",
    "insufficient_observations",
    "no_benchmark_variation",
    "not_representable",
]


class BenchmarkRegressionBlock(TypedDict):
    """Per-window OLS attribution of the raw leg on the benchmark leg, ``benchmark_regression`` on a
    panel — ``analysis.stats.benchmark_regression`` over one pool's paired ``ret_raw`` /
    ``ret_bench`` rows."""

    n: int
    beta: float | None
    alpha: float | None
    r2: float | None
    reason: BenchmarkRegressionReason | None


class TimingBlock(TypedDict):
    """Path-timing medians of one pool, ``timing`` on a panel — ``analysis.stats.timing_summary``
    over the RAW ``bars_to_positive`` / ``bars_to_trough`` columns, each median beside the count of
    the rows it covers."""

    n_to_positive: int
    median_bars_to_positive: float | None
    n_to_trough: int
    median_bars_to_trough: float | None


class ConcentrationBlock(TypedDict):
    """|return|-mass share of a pool's largest observations, ``concentration`` on a panel —
    ``analysis.stats.concentration``."""

    top_share_abs: float | None
    n_top: int
    top_frac: float


class EpisodeBootstrapCI(TypedDict):
    """Episode-bootstrap percentile CI for a pool's mean, ``boot`` on a panel —
    ``analysis.stats.episode_bootstrap_ci``."""

    method: Literal["episode_percentile"]
    ci_level: float
    n_boot: int
    n_episodes: int
    ci_lo: float | None
    ci_hi: float | None
    boot_se: float | None
    reason: Literal["no_observations", "insufficient_episodes", "not_representable"] | None


class SubperiodCounts(TypedDict):
    """One subperiod's counts alone — what ``analysis.stats.subperiod_means`` returns, knowing no
    calendar; ``study.runner`` mounts them under the window's timestamps as a
    :class:`SubperiodEntry`."""

    n: int
    mean_ret: float | None


class SubperiodEntry(SubperiodCounts):
    """One of the run's three subperiods — an entry of a panel's ``subperiods``: the counts under
    the window's timestamps, which ``study.runner`` supplies."""

    start: str | None
    end: str | None


class EpisodeStatsBlock(TypedDict):
    """One cell's cross-target episode merge, ``episode_stats`` —
    ``analysis.stats.episode_stats``."""

    n: int
    n_episodes: int
    largest_episode_n: int
    largest_episode_share_abs: float | None
    largest_episode_start: str | None
    max_episode_share_abs: float | None
    mass_hhi: float | None
    effective_n_episodes: float | None


class EpisodeRecord(TypedDict):
    """One listed episode of :class:`EpisodeLedgerBlock`."""

    start: str
    end: str
    n: int
    mean_ret: float | None
    share_abs: float | None


class EpisodeLedgerBlock(TypedDict):
    """One cell's time-ordered episode ledger, ``episode_ledger`` —
    ``analysis.stats.episode_ledger``."""

    episodes: list[EpisodeRecord]
    n_total: int
    n_omitted: int
    omitted_share_abs: float | None
    cap: int


class EpisodeProfileBlock(TypedDict):
    """The episode-deduplicated twin of the row-level pool statistics, ``episode_profile`` on a cell
    — ``analysis.stats.episode_profile``."""

    n_episodes: int
    hit_rate: float | None
    mean_ret: float | None
    profit_factor: float | None
    ret_quantiles: PoolQuantiles
    worst_ret: float | None
    best_ret: float | None
    mae_quantiles: MaeQuantiles
    mfe_quantiles: MfeQuantiles
    edge_ratio: float | None
    max_win_streak: int
    max_loss_streak: int


class BucketMemberRecord(TypedDict):
    """One participating target's own rows within a multi-target bucket record — an entry of
    ``BucketRecord.by_target``."""

    n: int
    mean_ret: float | None
    hit_rate: float


class BucketRecord(TypedDict):
    """One quantile bucket of a feature's conditional panel, in ascending feature order.
    ``by_target`` is present exactly on a record that pooled several targets' rows."""

    bucket: str
    n: int
    mean_ret: float | None
    hit_rate: float
    by_target: NotRequired[dict[str, BucketMemberRecord]]


class FeatureBucketPanel(TypedDict):
    """One feature's conditional-bucket view within a cell — an entry of ``conditional_buckets``,
    built by ``analysis.stats.cell_conditional_buckets``. Every requested feature has one: a refusal
    is an empty ``buckets`` list beside its ``reason``, never an absent key."""

    buckets: list[BucketRecord]
    reason: (
        Literal[
            "no_closed_observations", "insufficient_observations", "insufficient_distinct_values"
        ]
        | None
    )


class BucketMonotonicity(TypedDict):
    """Spearman rank correlation between a feature's bucket ORDER and its buckets' ``mean_ret`` — an
    entry of ``bucket_monotonicity``, built by ``analysis.stats.cell_conditional_buckets``."""

    rho: float
    sign: int


class FeatureAssociation(TypedDict):
    """One (cell × feature × target) Spearman between the firing-bar snapshot and the realized
    closed return — ``feature_association[feature][target]``, built by
    ``analysis.stats.feature_outcome_association``."""

    rho: float | None
    n: int
    reason: Literal["insufficient_observations", "no_rank_variation"] | None


class MemberShareBlock(TypedDict):
    """The basket's |return|-mass decomposition over its members, ``member_share`` on the pooled
    panel — built by ``study.runner``. ``by_target`` is a ``Mapping`` rather than a ``dict`` because
    its value type must admit the emitted null while the runner builds a plain ``dict[str, float]``
    (NaN, not None, in memory): only a covariant mapping accepts both."""

    by_target: Mapping[str, float | None]
    max_member_share_abs: float | None
