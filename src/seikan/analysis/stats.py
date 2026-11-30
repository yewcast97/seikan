"""The statistical layer's public surface — the observer-pure forward-return event study's
per-cell evidence, one module per estimator family behind this facade.

Every statistic here is NOMINAL and per-cell: nothing in the layer selects, ranks or crowns a cell
or a target, and no cell's numbers are corrected for the size of the grid the caller declared — the
package root's rule (:mod:`seikan`): the caller prices its own selection against the stamped
``n_cells_declared``.

A docstring here states how its number is computed. What the number means to a reader is
``contract.REPORT_FIELDS`` (the thesis's ``target_mode`` among them: under ``basket`` each cell
carries ONE pooled read, :func:`pooled_reliability_summary`), which fields a check reads is
``contract.METRIC_ROLES``, and what an estimator does not certify is
``contract.METRIC_ROLES_DOC["caveats"]``. The rotation null and the overlap HAC are not calibrated,
and calibrating them under dependent/heteroskedastic nulls is open statistical work, not a refactor.
"""

from seikan.analysis._baseline import baseline_summary, subperiod_edges, subperiod_means
from seikan.analysis._bootstrap import episode_bootstrap_ci
from seikan.analysis._conditioning import (
    ASSOC_MIN_N,
    BUCKET_MIN_N,
    cell_conditional_buckets,
    feature_outcome_association,
)
from seikan.analysis._cscv import cscv_pbo
from seikan.analysis._episodes import (
    EPISODE_LIST_MAX,
    episode_ledger,
    episode_profile,
    episode_stats,
    overlap_episodes,
)
from seikan.analysis._hac import cross_mean_pooled_hac, newey_west_mean, nonoverlap_count
from seikan.analysis._pools import (
    BarNumerators,
    PoolKey,
    ReliabilityPool,
    benchmark_regression,
    concentration,
    cross_mean_bar_numerators,
    cross_mean_pooled_mean,
    edge_ratio,
    exact_mass,
    exact_mean,
    exact_sum,
    mae_block,
    mass_share,
    mfe_block,
    pool_moments,
    pool_quantiles,
    profit_factor,
    timing_summary,
    top_share_count,
)
from seikan.analysis._rotation import (
    ReliabilityRead,
    ReliabilitySummary,
    pooled_reliability_summary,
    reliability_summary,
)

#: The statistical-mechanics version stamped into every engine summary. Bumped whenever a
#: frozen-layer statistic changes MEANING, so two summaries compare only under the same version
#: (``seikan_version`` names the package, ``checklist.CHECKLIST_VERSION`` the checklist semantics —
#: this names the ESTIMATORS). The checklist reads it as a drift detector: ``evidence_complete``
#: refuses a summary stamped with anything but this build's number.
STATISTICS_VERSION = 5

__all__ = [
    "ASSOC_MIN_N",
    "BUCKET_MIN_N",
    "EPISODE_LIST_MAX",
    "STATISTICS_VERSION",
    "BarNumerators",
    "PoolKey",
    "ReliabilityPool",
    "ReliabilityRead",
    "ReliabilitySummary",
    "baseline_summary",
    "benchmark_regression",
    "cell_conditional_buckets",
    "concentration",
    "cross_mean_bar_numerators",
    "cross_mean_pooled_hac",
    "cross_mean_pooled_mean",
    "cscv_pbo",
    "edge_ratio",
    "episode_bootstrap_ci",
    "episode_ledger",
    "episode_profile",
    "episode_stats",
    "exact_mass",
    "exact_mean",
    "exact_sum",
    "feature_outcome_association",
    "mae_block",
    "mass_share",
    "mfe_block",
    "newey_west_mean",
    "nonoverlap_count",
    "overlap_episodes",
    "pool_moments",
    "pool_quantiles",
    "pooled_reliability_summary",
    "profit_factor",
    "reliability_summary",
    "subperiod_edges",
    "subperiod_means",
    "timing_summary",
    "top_share_count",
]
