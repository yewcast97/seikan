"""CSCV -> PBO: the combinatorially-symmetric-cross-validation probability of backtest overfitting
over the declared grid."""

from __future__ import annotations

import math
from collections.abc import Container, Mapping, Sequence
from fractions import Fraction
from itertools import combinations
from typing import NamedTuple

import numpy as np

from seikan.analysis._baseline import subperiod_edges
from seikan.analysis._pools import (
    BarNumerators,
    PoolKey,
    ReliabilityPool,
    exact_mean,
    exact_moments,
    near_constant,
    near_constant_range,
)
from seikan.constants import NEXT_OPEN_OFFSET
from seikan.numeric import integer_terms, is_normal
from seikan.types import (
    DegradationSlopeReason,
    ParamValue,
    PboBlock,
    TargetMode,
)

_NAN = float("nan")


#: Minimum scored symmetric splits for a PBO to be reported at all — S=4's full complement
#: C(4,2)=6. A "PBO" over 2-3 dependent splits has support too coarse to describe a search space
#: (it can flip on one split); below the floor the result is ``insufficient_data``.
_PBO_MIN_SPLITS = 6

#: The block counts S ``cscv_pbo`` tries, in order: 8, then the coarser partitions it falls back
#: through when too few splits score (sparse block-local pools typical of rare episodic firings).
_PBO_BLOCKS = (8, 6, 4)


class _Column(NamedTuple):
    """One scored column's per-block reads over its kept rows, one entry per block: ``counts``
    the row counts; ``lo`` / ``hi`` the extrema (``+inf`` / ``-inf`` on an empty block: a split's
    pool is EXACTLY constant iff its chosen blocks' min equals their max); and EXACT integers
    over the column's one power-of-two denominator ``den`` (``numeric.integer_terms``), which
    reads every return as ``P / den`` — ``first[g] = ΣP`` and ``second[g] = ΣP²`` over block
    ``g``'s rows, and ``sums[g]`` the sum of their parts' integers, ``den·scale`` times the rows'
    exact sum. ``known[g]`` is False where a row's parts are not finite (a ``cross_mean`` bar
    whose sum leaves the double range). A split's score is a pure arithmetic reduction of its
    blocks' entries (:func:`_split_score`)."""

    counts: list[int]
    lo: list[float]
    hi: list[float]
    first: list[int]
    second: list[int]
    sums: list[int]
    known: list[bool]
    den: int
    scale: int


class _Score(NamedTuple):
    """A split's per-observation Sharpe (:func:`_split_score`): ``key`` its EXACT rank — the
    Sharpe's square with its sign, a rational of the split's exact moments, strictly increasing
    in the Sharpe, so its sign is the split mean's: the ranks and the loss count read it — and
    ``value`` the Sharpe as a double, the read the degradation fit takes (a tiny negative mean
    over a huge sd rounds it to −0.0)."""

    key: Fraction
    value: float


def _kept_rows(pool: ReliabilityPool, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(t, b)``: a cell's fired rows with a finite forward return whose window closes inside
    their own block (block-local windows are pre-purged), and each one's block."""
    mask = np.asarray(pool["mask_col"]) > 0
    fwd = np.asarray(pool["fwd_col"], dtype=float)
    t = np.flatnonzero(mask & np.isfinite(fwd))
    b = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, edges.shape[0] - 2)
    keep = (t + NEXT_OPEN_OFFSET + int(pool["h"])) < edges[b + 1]
    return t[keep], b[keep]


def _column(b: np.ndarray, r: np.ndarray, parts: np.ndarray, scale: int, s: int) -> _Column:
    """The :class:`_Column` over rows in blocks ``b`` with returns ``r``, whose rows of exact
    ``parts`` sum to ``scale`` times the rows' sum: each row's own return over 1, or on a
    ``cross_mean`` grid the rows' bar numerators over the member count
    (``_pools.BarNumerators.at``). Every read is exact — integers and extrema — so a column's
    blocks carry the same entries whatever order their rows come in."""
    lo = np.full(s, np.inf)
    hi = np.full(s, -np.inf)
    np.minimum.at(lo, b, r)
    np.maximum.at(hi, b, r)
    n, j = parts.shape
    finite = np.isfinite(parts).all(axis=1)
    nums, den = integer_terms(r.tolist() + parts[finite].ravel().tolist())
    first, second, sums = [0] * s, [0] * s, [0] * s
    for g, p in zip(b.tolist(), nums[:n], strict=True):
        first[g] += p
        second[g] += p * p
    for k, g in enumerate(b[finite].tolist()):
        sums[g] += sum(nums[n + k * j : n + (k + 1) * j])
    known = [True] * s
    for g in b[~finite].tolist():
        known[g] = False
    return _Column(
        np.bincount(b, minlength=s).tolist(),
        lo.tolist(),
        hi.tolist(),
        first,
        second,
        sums,
        known,
        den,
        scale,
    )


def _disperses(lo: float, hi: float, mean: float) -> bool:
    """A pool with extrema ``(lo, hi)`` and mean ``mean`` has usable dispersion: it is not exactly
    constant (``hi > lo``) and not near-constant (``_pools.near_constant_range``)."""
    return hi > lo and not near_constant_range(lo, hi, mean)


def _split_score(col: _Column, blocks: Sequence[int]) -> _Score | None:
    """The per-observation Sharpe of ``col``'s rows in the chosen ``blocks``, or None.

    A split's MEAN is its rows' exact sum over their count, rounded once — its blocks' part integers
    over ``den·scale`` times its row count, one quotient of integers — so it has the exact sum's
    sign and is 0.0 exactly where the rows cancel, however they fall across blocks; a shift's mean
    plus the column's, or a float sum over the block sums, would read residue there. On a
    ``cross_mean`` grid the parts are the rows' bar numerators over the member count (the bar rule,
    ``_pools.cross_mean_bar_numerators``): a CSCV block holds whole bars, its purge reading the bar
    and the cell's horizon alone, so a bar's rows land in one block or are all purged.

    A split's VARIANCE is exact arithmetic's, rounded once — ``(n·ΣP² − (ΣP)²) / (den²·n·(n −
    1))``, its blocks' integer moments merged exactly, one quotient of integers — so it is a
    function of the split's exact count, sum and sum of squares alone: at any level, in any row
    order, whatever the held-out blocks hold. Merged from the blocks' centered moments,
    ``Σ m2_b + Σ n_b·(m_b − m)²``, every row's squared deviation would round on its own, and
    candidates with the same count, sum and sum of squares in every block — the same Sharpe on
    every split — would score apart in their last bits. The second moments read the rows' own
    returns — a row's excess is its own, only its bar's SUM is exact — so the Sharpe is the
    exact mean over the rows' sd.

    Candidates RANK by the Sharpe's exact value — the ``key`` ``sign(M)·M²·(n − 1) /
    (scale²·n·(n·ΣP² − (ΣP)²))``, ``M`` the split's part integers, its square with its sign,
    compared as a rational; never the quotient of the rounded mean and the root of the rounded
    variance, which parts equal Sharpes in their last bits (one candidate's returns a positive
    multiple of another's) — so two candidates whose exact Sharpes are equal tie, and any two
    others order as exact arithmetic orders them.

    A split pool with no usable dispersion scores None (:func:`_disperses`): the guard the HAC
    applies to a cell's pool (``_pools.near_constant``), read here off the chosen blocks' extrema,
    so it does not depend on what the column's OTHER blocks hold. A split of fewer than two rows
    scores None, and so does one whose mean leaves the double range (or meets a bar whose sum does)
    or whose variance is not ``numeric.is_normal``: an infinite mean would win every ranking.
    """
    n = m = s1 = s2 = 0
    lo, hi = math.inf, -math.inf
    for g in blocks:
        if not col.known[g]:
            return None
        n += col.counts[g]
        m += col.sums[g]
        s1 += col.first[g]
        s2 += col.second[g]
        lo, hi = min(lo, col.lo[g]), max(hi, col.hi[g])
    if n < 2:
        return None
    ss = n * s2 - s1 * s1
    try:
        mean = m / (col.den * col.scale * n)
        var = ss / (col.den * col.den * n * (n - 1))
    except OverflowError:  # past the double range
        return None
    if not (_disperses(lo, hi, mean) and is_normal(var)):
        return None
    sign = (m > 0) - (m < 0)
    key = Fraction(sign * m * m * (n - 1), col.scale * col.scale * n * ss)
    return _Score(key, mean / math.sqrt(var))


def _split_scores(columns: list[list[_Column]], blocks: Sequence[int]) -> list[_Score | None]:
    """Each candidate's score over the chosen ``blocks`` — the weakest of its scored columns'
    Sharpes (:func:`_split_score`; None where any is): under conjunction a column per target
    (the weakest-target score its caller selects on), under basket ONE column, the members'
    kept rows pooled (:func:`cscv_pbo`)."""
    out: list[_Score | None] = []
    for cols in columns:
        scores = [sc for c in cols if (sc := _split_score(c, blocks)) is not None]
        out.append(min(scores) if len(scores) == len(cols) else None)
    return out


def _degradation_slope(
    tr_a: np.ndarray, te_a: np.ndarray
) -> tuple[float | None, DegradationSlopeReason | None]:
    """OLS slope of the splits' (train-winner, its test score) pairs, or
    ``(None, "degenerate_train_scores")`` when the train scores carry no usable spread.

    The degeneracy test is SCALE-RELATIVE — the pools' zero-dispersion guard
    (``_pools.near_constant``) about the scores' exactly rounded mean — not exact-zero: a grid of
    near-clones passes an exact-zero test into a rank-deficient fit whose min-norm slope is an
    arbitrary number. Nor absolute: a floor at a magnitude of 1 reads tiny but genuinely spread
    train scores as degenerate and nulls a real slope.

    Past the guard the slope is ``cov(tr, te) / var(tr)`` as the EXACT quotient of the pairs' exact
    moments, rounded once (``_pools.exact_moments``, the legs' regression's arithmetic). It is the
    same double on every platform and in every pair order, an exact line reads its exact slope, and
    constant test scores read exactly 0.0; a dot product of deviations about a rounded mean is
    summed in the platform's order and reads residue there. A slope past the double range — train
    scores with no spread beside the test scores' — declines with the same reason."""
    if near_constant(tr_a, exact_mean(tr_a)):
        return None, "degenerate_train_scores"
    # Past the guard the train scores vary, so `var > 0`; Python's true division rounds once and
    # raises past the double range.
    cov, var, _ = exact_moments(tr_a, te_a)
    try:
        return cov / var, None
    except OverflowError:
        return None, "degenerate_train_scores"


def cscv_pbo(
    pools: list[ReliabilityPool],
    length: int,
    targets: list[str],
    *,
    mode: TargetMode = "conjunction",
    n_cells_declared: int,
    bar_numerators: Mapping[PoolKey, BarNumerators] | None = None,
) -> PboBlock:
    """CSCV over the runner's per-cell (mask, fwd) arrays → the ``summary["pbo"]`` block.

    The candidates are the admissible cells, byte-identical ones collapsed to one. The block counts
    of :data:`_PBO_BLOCKS` are tried in order, and the first to score :data:`_PBO_MIN_SPLITS`
    symmetric splits is reported (``blocks``). A split is scored where it SELECTED — its train
    winner the best of at least two train-scored candidates, ranked by midrank among at least two
    test-scored ones (the rules stand at their sites below) — and ``pbo`` counts the scored splits
    whose winner ranks below the test median, λ < 0 strictly.

    Returns ONE dict, the same keys on every path; what each means, the ``reason`` vocabulary and
    the population ledger are ``contract.REPORT_FIELDS``' (``run.pbo``). Here: ``lambda_mean`` is
    the mean rank logit, ``oos_degradation_slope`` is :func:`_degradation_slope` (< 0 flags inverse
    transfer), ``prob_oos_loss`` counts the winners' test losses off their exact rank
    (:class:`_Score`), and the ledger reads the cells alone, so a declined block carries the real
    counts (the runner passes ``n_cells_declared``).

    ``mode`` is the thesis's declared ``target_mode`` and sets the SPLIT SCORE — the score mirrors
    the statistic the caller of that mode selects on, because PBO describes the CALLER'S selection
    (the engine has none). ``"conjunction"`` (default): a cell is admissible only when EVERY target
    has a pool, and its score is its WEAKEST target's per-observation Sharpe. ``"basket"``: the
    members form ONE pool, so a cell is admissible with ≥ 1 member present — an absent member adds
    no rows, exactly a member that never fired — and its score is the per-observation Sharpe of ONE
    column, its members' kept rows pooled (:func:`_column`) before any moment forms, so the score
    does not depend on how equal rows fall across members.

    ``bar_numerators`` (basket only): the runner's per-cell ``cross_mean`` bar numerators over
    ``targets``, keyed by the cell key, which a candidate's split means read (the bar rule,
    ``_pools.cross_mean_bar_numerators``); a candidate it does not key sums its rows' own returns,
    as every other grid — conjunction, a market or unbenchmarked basket — does. What the block does
    not certify is ``contract.METRIC_ROLES_DOC["caveats"]["pbo"]``.
    """
    targets = list(targets)  # one local copy; iterated many times below

    # Admissibility by mode: a conjunction cell missing a target has no weakest member to score.
    quantifier = any if mode == "basket" else all

    def _admits(present: Container[ParamValue | str]) -> bool:
        return quantifier(tg in present for tg in targets)

    # Candidate roster in declaration order (dict insertion), grouped by cell key; the
    # admissibility filter and the duplicate collapse both run HERE, before any block edges
    # exist — presence is a property of the cells, not of a partition, so no per-S re-check can
    # ever disagree with this one.
    by_cell: dict[PoolKey, list[ReliabilityPool]] = {}
    for pool in pools:
        key = tuple(pool["key"])
        by_cell.setdefault(key[:-1], []).append(pool)
    admissible = {
        cell: members
        for cell, members in by_cell.items()
        if _admits({tuple(m["key"])[-1] for m in members})
    }
    n_cells_scoreable = len(admissible)
    # Byte-identical candidates collapse to ONE (declaration-order representative): identity is the
    # full-resolution pool — per-member (target, h, mask, fwd) bytes — so a sweep axis that never
    # moved the mask cannot mint candidates, and no train winner ties its own clones on test.
    seen_fingerprints: set[tuple[tuple[str, int, bytes, bytes], ...]] = set()
    kept_pools: list[ReliabilityPool] = []
    n_distinct = 0
    for members in admissible.values():
        fingerprint = tuple(
            sorted(
                (
                    str(tuple(m["key"])[-1]),
                    int(m["h"]),
                    (np.asarray(m["mask_col"]) > 0).tobytes(),
                    np.asarray(m["fwd_col"], dtype=float).tobytes(),
                )
                for m in members
            )
        )
        if fingerprint in seen_fingerprints:
            continue
        seen_fingerprints.add(fingerprint)
        n_distinct += 1
        kept_pools.extend(members)

    # The declined block carries the population ledger established ABOVE — admissibility and the
    # collapse read the cells alone, never a partition or the sample length — so EVERY declined
    # path (a sample under 4 bars, fewer than two distinct candidates, a sample no block
    # partition fits, too few scored splits at every S) reports the candidate population a
    # scored block over these cells would.
    empty: PboBlock = {
        "pbo": None,
        "reason": "insufficient_data",
        "n_splits": 0,
        "n_splits_attempted": 0,
        "n_candidates_min": 0,
        "n_candidates": n_distinct,
        "n_cells_scoreable": n_cells_scoreable,
        "n_cells_declared": int(n_cells_declared),
        "blocks": _PBO_BLOCKS[0],
        "lambda_mean": _NAN,
        "oos_degradation_slope": _NAN,
        "oos_degradation_slope_reason": None,
        "prob_oos_loss": _NAN,
    }
    if not pools or length < 4:
        return empty
    if n_distinct < 2:
        return {**empty, "reason": "single_candidate"}

    block_candidates = [s for s in _PBO_BLOCKS if length >= 2 * s]
    # The bar-closed sums a `cross_mean` grid's split means read; every other grid has none.
    numerators_by_cell = bar_numerators or {}
    member: dict[ParamValue | str, int] = {tg: g for g, tg in enumerate(targets)}

    last_empty = empty
    for s in block_candidates:
        edges = subperiod_edges(length, s)
        # Each candidate's kept rows per member — blocks, returns and the rows' exact parts: each
        # row's own return or, on a `cross_mean` grid, its bar numerator (`BarNumerators.at`). Per-S
        # by necessity: the purge depends on this partition's edges. Every surviving cell belongs to
        # an admissible, distinct candidate (filtered and collapsed above, S-independently).
        rows_by_cell: dict[PoolKey, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for pool in kept_pools:
            key = tuple(pool["key"])
            t, b = _kept_rows(pool, edges)
            r = np.asarray(pool["fwd_col"], dtype=float)[t]
            numerators = numerators_by_cell.get(key[:-1])
            parts = r[:, None] if numerators is None else numerators.at(t, member[key[-1]])
            rows_by_cell.setdefault(key[:-1], []).append((b, r, parts))
        # The scored columns: a conjunction candidate's per target, a basket candidate's ONE, its
        # members' rows pooled.
        columns = [
            (
                [
                    _column(
                        np.concatenate([b for b, _, _ in rows]),
                        np.concatenate([r for _, r, _ in rows]),
                        np.concatenate([p for _, _, p in rows]),
                        len(targets) if cell in numerators_by_cell else 1,
                        s,
                    )
                ]
                if mode == "basket"
                else [_column(b, r, parts, 1, s) for b, r, parts in rows]
            )
            for cell, rows in rows_by_cell.items()
        ]
        n_candidates = len(columns)

        lambdas: list[float] = []
        pairs: list[tuple[float, float]] = []
        # The per-split candidate population: a candidate with too little block-local data
        # carries no finite test score and drops out of THAT split's ranking (its rank
        # denominator is the finite count), and a split whose train winner has none is skipped
        # outright — as is a split whose train half scores fewer than two candidates, which
        # selected nothing. Canonical CSCV assumes a fixed candidate count, so both thinnings
        # are ledgered — ``n_splits_attempted`` beside ``n_splits``, and the smallest finite
        # candidate count any scored split ranked over — rather than averaged away silently.
        n_splits_attempted = 0
        n_candidates_min = n_candidates
        n_loss = 0
        for train in combinations(range(s), s // 2):
            n_splits_attempted += 1
            tr = {q: sc for q, sc in enumerate(_split_scores(columns, train)) if sc is not None}
            # A train winner is the best of at least TWO train-scored candidates: a lone one
            # was selected over nobody, and its test rank would measure a choice no split made
            # (the grid-level `single_candidate` rule per split; the test side's twin is below).
            if len(tr) < 2:
                continue
            # the exact best, a tie to the first-declared candidate (max keeps the first)
            bi = max(tr, key=lambda q: tr[q].key)
            te = _split_scores(columns, [g for g in range(s) if g not in train])
            te_best = te[bi]
            keys = [sc.key for sc in te if sc is not None]
            if te_best is None or len(keys) < 2:
                continue
            # MIDRANK among the scored test candidates, rank 1 = worst: ties share their
            # average rank, so a full tie — every candidate's exact Sharpe equal on test — lands
            # at (N+1)/2, ω = 0.5, λ = 0: a split that cannot DISTINGUISH candidates is not
            # evidence of overfitting. (Strict `<` + 1 would hand the winner the WORST rank for
            # tying, reading a grid of near-clones as maximal overfitting.) Untied scores
            # reproduce the classic count-strictly-worse + 1 exactly.
            worse = sum(k < te_best.key for k in keys)
            tied = sum(k == te_best.key for k in keys)  # >= 1: te_best itself is scored here
            rank = worse + (tied + 1.0) / 2.0
            n_candidates_min = min(n_candidates_min, len(keys))
            omega = rank / (len(keys) + 1.0)
            lambdas.append(math.log(omega / (1.0 - omega)))
            pairs.append((tr[bi].value, te_best.value))
            n_loss += te_best.key < 0

        if len(lambdas) < _PBO_MIN_SPLITS:
            # `empty` already carries the population ledger (`n_candidates` IS `n_distinct`: every
            # kept cell has its triple, so the roster here is exactly the distinct candidates).
            last_empty = {
                **empty,
                "n_splits": len(lambdas),
                "n_splits_attempted": n_splits_attempted,
                "n_candidates_min": n_candidates_min if lambdas else 0,
                "blocks": s,
            }
            continue
        lam = np.asarray(lambdas)
        tr_a = np.array([p[0] for p in pairs])
        te_a = np.array([p[1] for p in pairs])
        slope, slope_reason = _degradation_slope(tr_a, te_a)
        return {
            "pbo": float(np.mean(lam < 0.0)),
            "reason": None,
            "n_splits": int(lam.shape[0]),
            "n_splits_attempted": n_splits_attempted,
            "n_candidates_min": n_candidates_min,
            "n_candidates": n_candidates,
            "n_cells_scoreable": n_cells_scoreable,
            "n_cells_declared": int(n_cells_declared),
            "blocks": int(s),
            "lambda_mean": float(np.mean(lam)),
            "oos_degradation_slope": slope,
            "oos_degradation_slope_reason": slope_reason,
            "prob_oos_loss": n_loss / len(lambdas),
        }

    return last_empty
