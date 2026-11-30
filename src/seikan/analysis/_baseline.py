"""The unconditional baseline summary and the equal-bar subperiod panels.

Both read exact means of finite returns (``_pools.exact_mean``): a sum past the double range reads
NaN, never a warning (the ``_pools`` module note).
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from seikan.analysis._pools import exact_mean, pool_quantiles
from seikan.numeric import ddof1_std
from seikan.types import (
    BaselineStats,
    SubperiodCounts,
)

_NAN = float("nan")


def baseline_summary(rets: np.ndarray) -> BaselineStats:
    """Statistical fields of ONE baseline pool, from its eligible forward returns alone.

    THE SEAM (runner integration): a baseline row splits into fields the return ARRAY can carry
    and fields only the anchor bars' GEOMETRY can. This function computes the former —
    ``{n_eligible, mean_ret, std_ret, hit_rate, ret_quantiles, worst_ret, best_ret}`` — from
    the eligible (finite) returns it is handed; the runner supplies ``n_anchor_bars`` and the
    ``exclusions`` breakdown (the exit-reason vocabulary minus ``horizon``) and mounts the row
    as ``{"n_anchor_bars": …, "exclusions": …, **baseline_summary(rets)}``. The arithmetic pin
    ``n_eligible + Σexclusions == n_anchor_bars`` is the RUNNER'S to satisfy — the exclusion
    counts are a property of the panel it reindexed, and this function cannot re-derive what
    was excluded WHY from the survivors it is handed.

    Pool-agnostic on purpose: the same function produces the per-(horizon × target) rows AND a
    basket's pooled row over the concatenated (bar × member) eligible observations — nothing in it
    knows which pool it is describing (under ``cross_mean`` the runner replaces the pooled row's
    ``mean_ret`` with ``cross_mean_pooled_mean``). Non-finite entries are dropped defensively
    (``n_eligible`` counts what was actually described). An EMPTY pool's statistics are null
    (``n_eligible`` 0), NEVER zeros — a zero base rate is a measured outcome, and a pool with no
    observations measured nothing. ``mean_ret`` and ``std_ret`` follow ``pool_moments``' rules
    (``_pools.exact_mean``, ``numeric.ddof1_std``, NaN below two observations), and
    ``ret_quantiles`` rides :func:`pool_quantiles`, so its ``p50`` is the median.
    """
    v = np.asarray(rets, dtype=float)
    v = v[np.isfinite(v)]
    n = int(v.size)
    out: BaselineStats = {
        "n_eligible": n,
        "mean_ret": _NAN,
        "std_ret": _NAN,
        "hit_rate": _NAN,
        "ret_quantiles": pool_quantiles(v),
        "worst_ret": _NAN,
        "best_ret": _NAN,
    }
    if n == 0:
        return out
    out["mean_ret"] = exact_mean(v)
    out["std_ret"] = ddof1_std(v) if n > 1 else _NAN
    out["hit_rate"] = float(np.mean(v > 0))
    out["worst_ret"] = float(np.min(v))
    out["best_ret"] = float(np.max(v))
    return out


def subperiod_edges(length: int, k: int = 3) -> np.ndarray:
    """``k`` contiguous equal-bar-count subperiods' bounds over a ``length``-bar index — the
    subperiods (computed ONCE per run from the shared joined index, so every cell reads the same
    subperiods) and :func:`~seikan.analysis._cscv.cscv_pbo`'s blocks alike."""
    return np.linspace(0, int(length), int(k) + 1).astype(int)


def subperiod_means(
    rets: np.ndarray,
    firing_bars: np.ndarray,
    edges: np.ndarray,
    *,
    rets_pool: np.ndarray | None = None,
    pool_scale: int = 1,
) -> list[SubperiodCounts]:
    """Per subperiod ``{n, mean_ret}`` over a pool's closed observations, assigned by FIRING bar.

    Subperiod VISIBILITY, not a train/test split: there is NO purging — an observation belongs to
    its firing bar's subperiod even when its forward window crosses the boundary. ``mean_ret`` is
    None for an empty subperiod (no evidence, not zero).

    ``rets_pool`` / ``pool_scale`` are what the subperiod mean SUMS (row-aligned with ``rets``;
    default ``rets``): a ``cross_mean`` basket's bar numerators (the bar rule,
    ``_pools.cross_mean_bar_numerators``) — a subperiod holds each firing bar's rows entirely. ``n``
    and the rows a subperiod holds stay on ``rets``; a non-finite pool value (a bar whose sum left
    the double range) nulls its subperiod's mean, never drops the row."""
    rets = np.asarray(rets, dtype=float)
    bars = np.asarray(firing_bars, dtype=np.int64)
    pool = rets if rets_pool is None else np.asarray(rets_pool, dtype=float)
    keep = np.isfinite(rets)
    bars, pool = bars[keep], pool[keep]
    out: list[SubperiodCounts] = []
    for a, b in pairwise(edges):
        rows = pool[(bars >= a) & (bars < b)]
        n = len(rows)
        out.append({"n": n, "mean_ret": exact_mean(rows, pool_scale) if n else None})
    return out
