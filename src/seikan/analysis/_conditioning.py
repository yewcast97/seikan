"""Per-cell conditional buckets, bucket monotonicity, and the per-target feature association."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple, TypedDict

import numpy as np
import pandas as pd
from scipy import stats as sps

from seikan.analysis._pools import exact_mean, scaled_parts
from seikan.types import (
    BucketMemberRecord,
    BucketMonotonicity,
    BucketRecord,
    FeatureAssociation,
    FeatureBucketPanel,
)

_NAN = float("nan")


class CellBucketPanels(TypedDict):
    """The TWO panels ``analysis.stats.cell_conditional_buckets`` returns together — the runner
    mounts them onto the cell in one ``cell.update(...)``, which is why they travel as one dict
    keyed by the two names they mount under rather than as two returns.

    ``conditional_buckets`` carries EVERY requested feature (a refusal is an empty bucket list plus
    its reason, never an absent key); ``bucket_monotonicity`` carries only the features that
    bucketed AND showed a rank ordering (:func:`_bucket_monotonicity`).
    """

    conditional_buckets: dict[str, FeatureBucketPanel]
    bucket_monotonicity: dict[str, BucketMonotonicity]


#: The quantile count of every bucket panel's cut.
BUCKET_Q = 4


def _record(
    rets: np.ndarray, sums: np.ndarray, scale: int, commensurable: bool
) -> BucketMemberRecord:
    """The ONE record arithmetic of every bucket panel, over one record's rows: ``n`` and
    ``hit_rate`` over the rows' own returns, ``mean_ret`` the exactly rounded sum of what the rows
    add (``sums``, :func:`_bucket_sums`) over ``scale`` times ``n`` — NaN under
    ``commensurable=False`` (several targets' level units add to nothing)."""
    return {
        "n": int(rets.size),
        "mean_ret": exact_mean(sums, scale) if commensurable else _NAN,
        "hit_rate": float(np.mean(rets > 0)),
    }


def _records(
    categories: Sequence[object],
    codes: np.ndarray,
    rets: np.ndarray,
    sums: np.ndarray,
    scale: int,
    commensurable: bool,
) -> list[BucketRecord]:
    """One labelled :func:`_record` per populated category, in order. ``codes`` is each row's
    category index (−1 where no bin holds the row)."""
    records: list[BucketRecord] = []
    for i, label in enumerate(categories):
        in_bucket = codes == i
        if in_bucket.any():
            member = _record(rets[in_bucket], sums[in_bucket], scale, commensurable)
            records.append(
                {
                    "bucket": str(label),
                    "n": member["n"],
                    "mean_ret": member["mean_ret"],
                    "hit_rate": member["hit_rate"],
                }
            )
    return records


def _bucket_monotonicity(records: list[BucketRecord]) -> BucketMonotonicity | None:
    """Spearman rank correlation between bucket ORDER and bucket ``mean_ret`` — is the edge monotone
    in the feature? (alphalens' mean-return-by-quantile, reduced to one number.) The records arrive
    in ascending feature order, so ``rho`` > 0 means "higher feature → higher return" and ``sign``
    is its sign; over several targets the means it ranks are the POOLED ones. ``None`` when fewer
    than 3 populated buckets or the means carry no rank ordering (constant), and when a populated
    bucket's mean is not finite — NaN where its exact sum leaves the double range
    (``_pools.exact_mean``), though the true mean of finite returns is finite: its place in the
    ranking is unknown, so the rank ordering is too (dropping it would rank the rest as if it were
    empty)."""
    # NaN in memory, null once emitted: an overflowed mean either way
    means = [_NAN if (m := r.get("mean_ret")) is None else m for r in records if r.get("n", 0) > 0]
    # an overflowed mean → no rank ordering; constant means → none either (undefined rho)
    if not all(math.isfinite(m) for m in means):
        return None
    if len(means) < 3 or min(means) == max(means):
        return None
    order = np.arange(len(means), dtype=float)
    rho, _p = sps.spearmanr(order, means)
    return {"rho": float(rho), "sign": int(np.sign(rho))}


def _qcut_index(values: pd.Series) -> tuple[np.ndarray, np.ndarray | None]:
    """Each row's qcut bin INDEX (float; NaN where no bin holds the row) over one pool's feature
    values, beside pandas' own bin edges — ``None`` where they overflowed and the bins were read
    off the halved pool.

    pandas interpolates a quantile as ``a + (b − a)·t``, and ``b − a`` overflows between two
    adjacent order statistics ``a < 0 < b`` whose spread passes the double range (a feature
    spanning ±1.7e308): the edge reads ``±inf`` or NaN, and the bins cut on it are no bins. So
    the qcut runs under errstate and its edges decide: finite — every pool whose quantiles stay
    in range — and the bins are pandas' own, byte-identical; otherwise the bins are those of the
    pool halved, which ARE the pool's: such ``a`` and ``b`` lie past 2**970 (~1e292) in magnitude,
    and so does every value of the pool, none lying between them — where the halving, the halves'
    interpolation (no term nears the subnormal range) and every comparison are exact, the bins
    unbounded-exponent arithmetic reads. Those edges print as no interval label (the pool's
    extreme edge is past ~9e307). The values are finite: the loader refuses inf and every kernel
    is finite-or-NaN."""
    with np.errstate(over="ignore", invalid="ignore"):  # an overflowed quantile: judged below
        codes, edges = pd.qcut(values, q=BUCKET_Q, labels=False, retbins=True, duplicates="drop")
    if np.isfinite(edges).all():
        return np.asarray(codes, dtype=float), edges
    halved = pd.qcut(values * 0.5, q=BUCKET_Q, labels=False, duplicates="drop")  # exact: see above
    return np.asarray(halved, dtype=float), None


def _qcut_buckets(values: pd.Series) -> pd.Categorical:
    """The kernel's bucket key over one pool's feature values: pandas' interval categorical
    wherever its labels print the bins faithfully, else each populated bin's ordinal ``q1..qk``.

    Membership is the bin INDEX (:func:`_qcut_index`). pandas renders each label by rounding its
    edges through ``x·10**digits``, which leaves the double range for an edge past ~1.8e305 (the
    edge reads ``inf``) or under ~1e-306 in magnitude (NaN — no interval can even be built: a
    qcut ``ValueError``, or no category at all), and the categorical merges the bins whose
    labels collided or drops the rows of an interval it could not build. So the bins are read
    first, as indices, and the labels rendered beside pandas' own edges are kept where they are
    distinct and finite, every ordinary feature (the categorical itself, byte-identical);
    otherwise — and always beside a halved pool's bins — each populated bin takes its ordinal,
    the multi-target arm's label for an interval no string can print."""
    arr = values.to_numpy(dtype=float)
    index, edges = _qcut_index(values)
    if edges is not None:
        try:
            with np.errstate(over="ignore", invalid="ignore"):  # the rendering, judged below
                buckets = pd.qcut(arr, q=BUCKET_Q, duplicates="drop")
            cats = buckets.categories
            breaks = np.append(cats.left.to_numpy()[:1], cats.right.to_numpy())
            if len(cats) == len(edges) - 1 and np.isfinite(breaks).all():
                return buckets
        except ValueError:  # a NaN break: the rendering itself left the range
            pass
    held = np.unique(index[~np.isnan(index)])  # the populated bins, ascending
    ordinal = np.where(np.isnan(index), -1, np.searchsorted(held, index))
    names = [f"q{i + 1}" for i in range(held.size)]
    return pd.Categorical.from_codes(ordinal, categories=names, ordered=True)


#: Minimum valid (feature, ret) rows for a cell's bucket panel to attempt a qcut at all. Below it
#: a q=4 split averages under five rows per bucket — bucket means that are noise wearing a
#: pattern — so the panel refuses with a reason instead.
BUCKET_MIN_N = 20


class _BarPool(NamedTuple):
    """A ``cross_mean`` pool's bar numerators over one feature's valid rows, in those rows' order:
    each row's firing bar (``bars``), its bar's exact numerator ``parts`` (on the bar's first closed
    member, zeros on the others — ``_pools.BarNumerators.at``), ``bar_k`` (the rows every bar holds
    in the cell's WHOLE pool) and the member count ``scale`` the numerators are over."""

    bars: np.ndarray
    parts: np.ndarray
    bar_k: np.ndarray
    scale: int

    def rows(self, order: np.ndarray) -> _BarPool:
        """The same pool over the rows at ``order``, in that order."""
        return self._replace(bars=self.bars[order], parts=self.parts[order])


def _whole_bars(bars: np.ndarray, codes: np.ndarray, bar_k: np.ndarray) -> np.ndarray:
    """The rows (aligned with ``bars`` / ``codes``) of every bar whose rows are ALL here and
    share ONE bucket — ``bar_k[b]`` is the number of rows bar ``b`` holds in the cell's pool.
    Only such a bar's rows enter one record together, where their sum is the bar's exact excess
    sum; no record holds the whole sum of a bar split across buckets, or of one with a row the
    feature left unbucketed, so each of its rows keeps its return."""
    held, inv, n_here = np.unique(bars, return_inverse=True, return_counts=True)
    lo = np.full(held.size, np.iinfo(np.int64).max)
    hi = np.full(held.size, np.iinfo(np.int64).min)
    np.minimum.at(lo, inv, codes)
    np.maximum.at(hi, inv, codes)
    whole: np.ndarray = ((n_here == bar_k[held]) & (lo == hi) & (lo >= 0))[inv]
    return whole


def _bucket_sums(
    rets: np.ndarray, codes: np.ndarray, pool: _BarPool | None
) -> tuple[np.ndarray, int]:
    """What each record's MEAN sums per row, and the scale it is over: the rows' own returns —
    or, where a bar lies whole in a record (:func:`_whole_bars`), every row in numerator units
    over the pool's ``scale``: a whole bar's exact parts (on its first row, zeros on the rest),
    any other row its return times ``scale``, exactly (``_pools.scaled_parts``) — so each mean is
    ONE exactly rounded sum over ``scale`` times its ``n``."""
    if pool is None:
        return rets, 1
    whole = _whole_bars(pool.bars, codes, pool.bar_k)
    if not whole.any():
        return rets, 1
    sums = np.zeros((rets.size, max(pool.parts.shape[1], 2)))
    sums[whole, : pool.parts.shape[1]] = pool.parts[whole]
    sums[~whole, :2] = scaled_parts(rets[~whole], pool.scale)
    return sums, pool.scale


def _aggregate_bucket_ordinals(
    groups: list[pd.DataFrame],
    name: str,
    pool: _BarPool | None,
    *,
    commensurable: bool = True,
) -> list[BucketRecord]:
    """Per-target qcut codes aggregated by bucket ORDINAL — the multi-target arm of
    :func:`cell_conditional_buckets`.

    Each participating target's rows are cut on their OWN quantile edges
    (``qcut(BUCKET_Q, duplicates="drop")``), codes compressed to populated-bucket ordinals, and
    ordinal ``i``'s record pools the union rows (:func:`_records`: ``n`` summed, ``hit_rate``
    over the pooled returns, ``mean_ret`` their exactly rounded mean). Returns ``[]`` — the
    caller's ``insufficient_distinct_values`` refusal — when any participating target forms
    fewer than 2 populated buckets, fails the qcut outright, or forms a DIFFERENT
    populated-bucket count than a sibling: no silent partial pools, ever (a panel that quietly
    dropped a member's rows would move with data quality, not with the thesis). Records are
    labelled ``q1..qk`` — per-target edges make interval strings target-relative and
    unprintable as one label.

    ``pool`` (a ``cross_mean`` pool's bar numerators over the valid rows, which the groups index)
    puts the rows of every bar wholly inside one record into that record's ``mean_ret`` through
    their bar's exact numerator (:func:`_bucket_sums`). ``commensurable=False`` (a ``diff`` outcome:
    each target in its own level units) leaves every record's ``mean_ret`` NaN — a sum across the
    targets' units has none — while ``n`` and ``hit_rate``, a count and a share of signs, stand.

    Every record carries its COMPOSITION as ``by_target``: each participating target's own
    :func:`_record` over its rows of the ordinal, off their own returns — one target's rows hold
    no bar whole, so never the pool values — with its mean standing under
    ``commensurable=False`` (a target is its own unit). Every (target, ordinal) holds rows: the
    ordinals are each target's populated bins, the same count for every target."""
    ordinals: list[np.ndarray] = []
    bucket_counts: set[int] = set()
    for group in groups:
        try:
            # The bin indices alone: nothing reads a label on this path, and pandas' interval
            # labels leave the double range on a feature past ~1.8e305 or under ~1e-306 in
            # magnitude (`_qcut_buckets`). A feature spanning more than the double range reads
            # the bins of its halved pool (`_qcut_index`).
            cut, _edges = _qcut_index(group[name])
        except ValueError:
            return []
        # A row no bin holds (a constant feature's single edge) is NaN here, -1 as a code.
        codes = np.where(np.isnan(cut), -1.0, cut).astype(int)
        uniq, ordinal = np.unique(codes, return_inverse=True)
        if uniq.size < 2:
            return []
        bucket_counts.add(int(uniq.size))
        ordinals.append(ordinal)
    if len(bucket_counts) != 1:
        return []
    k = bucket_counts.pop()
    # The union rows in target-then-row order: a record's rows are the very sequence the
    # per-target concatenation gave, so a mean over them is the same sum, bit for bit.
    order = np.concatenate([group.index.to_numpy() for group in groups])
    codes = np.concatenate(ordinals)
    rets = np.concatenate([group["ret"].to_numpy(dtype=float) for group in groups])
    sums, scale = _bucket_sums(rets, codes, None if pool is None else pool.rows(order))
    records = _records([f"q{i + 1}" for i in range(k)], codes, rets, sums, scale, commensurable)
    members = [
        (str(group["target"].iloc[0]), group["ret"].to_numpy(dtype=float), ordinal)
        for group, ordinal in zip(groups, ordinals, strict=True)
    ]
    for i, record in enumerate(records):
        record["by_target"] = {
            name: _record(r[o == i], r[o == i], 1, True) for name, r, o in members
        }
    return records


def cell_conditional_buckets(
    observations: pd.DataFrame,
    feature_names: list[str],
    *,
    rets_pool: np.ndarray | None = None,
    pool_scale: int = 1,
    commensurable: bool = True,
) -> CellBucketPanels:
    """ONE cell's conditional-bucket view over its CLOSED rows — bucket EDGES per TARGET, records
    aggregated across the cell's targets by bucket ordinal, never across cells — as
    :class:`CellBucketPanels`.

    Each target's valid (feature, ret) rows are cut on their own ascending ``BUCKET_Q``-quantile
    edges (``duplicates="drop"``) and the records aggregate by bucket ORDINAL
    (:func:`_aggregate_bucket_ordinals`, labels ``q1..qk``, each record with its ``by_target``
    composition). With ONE participating target — every single-target cell, and any hand-built pool
    without a ``target`` column — the records carry pandas' interval labels (``q1..qk`` there too
    where pandas cannot print an edge — :func:`_qcut_buckets`) and no composition.

    Refusal reasons, mutually exclusive and checked in order: ``no_closed_observations`` — no row
    carries both the feature snapshot and a closed ``ret`` (a dead cell, or a feature column
    entirely NaN/absent over these rows); ``insufficient_observations`` — fewer than
    ``BUCKET_MIN_N`` valid rows POOLED (the ONE support floor — no per-target floor is added: a
    member too thin to match the common bucket count refuses below, and a second sealed constant
    would be a second checklist in a frozen layer); ``insufficient_distinct_values`` — a target
    forms fewer than 2 populated buckets, fails the qcut, or forms a different populated-bucket
    count than a sibling (the no-silent-partial-pools contract).

    ``rets_pool`` / ``pool_scale`` are a ``cross_mean`` basket's bar numerators, row-aligned with
    ``observations`` (the bar rule, ``_pools.cross_mean_bar_numerators``). Per feature, a record's
    MEAN reads a bar at its exact sum only where the bar's rows ALL land in that record
    (:func:`_whole_bars`, in BOTH arms: with one participating target the only bar the cut can hold
    whole is a one-row bar, the basket's other members' rows sitting unbucketed there); a bar split
    across buckets, or partly unbucketed, keeps each row's own return.

    ``commensurable=False`` (a ``diff`` outcome, each target in its own level units) nulls the
    multi-target arm's ``mean_ret`` (:func:`_aggregate_bucket_ordinals`) — its records pool
    several targets' returns — so no ``bucket_monotonicity`` ranks them; one participating
    target's records keep theirs, as does every ``by_target`` entry.
    """
    buckets_out: dict[str, FeatureBucketPanel] = {}
    mono_out: dict[str, BucketMonotonicity] = {}
    # Per bar, the rows it holds in this pool — a record holds a bar whole when all of them land
    # in it — and the pool values row-aligned with `observations`.
    pool_all: np.ndarray | None = None
    bar_k: np.ndarray | None = None
    if rets_pool is not None and not observations.empty:
        pool_all = np.asarray(rets_pool, dtype=float)
        bar_k = np.bincount(observations["firing_bar"].to_numpy(dtype=np.int64))
    for name in feature_names:
        if observations.empty or name not in observations.columns:
            n_valid = 0
        else:
            is_valid = (observations[name].notna() & observations["ret"].notna()).to_numpy()
            # Positional labels, so each group's labels ARE its rows' positions in `valid`, the
            # positions its pool values ride by (never a frame column, which a feature of the
            # same name would collide with).
            valid = observations[is_valid].reset_index(drop=True)
            n_valid = len(valid)
        if n_valid == 0:
            buckets_out[name] = {"buckets": [], "reason": "no_closed_observations"}
            continue
        if n_valid < BUCKET_MIN_N:
            buckets_out[name] = {"buckets": [], "reason": "insufficient_observations"}
            continue
        pool = (
            None
            if pool_all is None or bar_k is None
            else _BarPool(
                valid["firing_bar"].to_numpy(dtype=np.int64), pool_all[is_valid], bar_k, pool_scale
            )
        )
        groups = (
            [group for _, group in valid.groupby("target", sort=False)]
            if "target" in valid.columns
            else [valid]
        )
        if len(groups) == 1:
            # One participating target: its own cut, interval labels included, over the same
            # record arithmetic as the multi-target arm.
            try:
                cut = _qcut_buckets(valid[name])
            except ValueError:
                records = []  # qcut could not form real bins — same refusal as < 2 buckets
            else:
                # The categories, ascending, and each row's category index (−1: in no bin).
                categories, codes = list(cut.categories), np.asarray(cut.codes, dtype=np.int64)
                rets = valid["ret"].to_numpy(dtype=float)
                sums, scale = _bucket_sums(rets, codes, pool)
                records = _records(categories, codes, rets, sums, scale, True)
        else:
            records = _aggregate_bucket_ordinals(groups, name, pool, commensurable=commensurable)
        if len(records) < 2:
            buckets_out[name] = {"buckets": [], "reason": "insufficient_distinct_values"}
            continue
        buckets_out[name] = {"buckets": records, "reason": None}
        mono = _bucket_monotonicity(records)
        if mono is not None:
            mono_out[name] = mono
    return {"conditional_buckets": buckets_out, "bucket_monotonicity": mono_out}


#: Minimum paired (snapshot, return) observations for a per-(cell × feature × target) Spearman
#: to be reported — rank correlations on single-digit pools are sign noise.
ASSOC_MIN_N = 10


def feature_outcome_association(vals: np.ndarray, rets: np.ndarray) -> FeatureAssociation:
    """Spearman rank correlation between ONE (cell × feature × target) pool's feature
    snapshots at the firing bar and its realized CLOSED returns — ``{"rho", "n", "reason"}``.

    Pairs drop where either side is non-finite (``n`` counts the pairs actually ranked).
    Refusals are explicit: ``insufficient_observations`` below ``ASSOC_MIN_N``;
    ``no_rank_variation`` when either side is constant — Spearman is undefined without ranks to
    correlate, and the reason is reported rather than ``rho = 0``, which would claim a MEASURED
    absence of association.

    Deliberately NO p-value: on overlapping forward-return pools a Spearman p is overlap-inflated,
    and unlike ``t_hac`` there is no honest event-time correction to offer in its place. ``rho`` +
    ``n`` are the whole claim: "associated in this sample", never "predicts".
    """
    v = np.asarray(vals, dtype=float)
    r = np.asarray(rets, dtype=float)
    keep = np.isfinite(v) & np.isfinite(r)
    v, r = v[keep], r[keep]
    n = int(v.size)
    if n < ASSOC_MIN_N:
        return {"rho": None, "n": n, "reason": "insufficient_observations"}
    if float(np.min(v)) == float(np.max(v)) or float(np.min(r)) == float(np.max(r)):
        return {"rho": None, "n": n, "reason": "no_rank_variation"}
    rho, _p = sps.spearmanr(v, r)
    return {"rho": float(rho), "n": n, "reason": None}
