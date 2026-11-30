"""Overlap-episode merging and its three panels: episode_stats, the time-ordered ledger, and
the episode-deduplicated profile.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import NamedTuple

import numpy as np
import pandas as pd

from seikan.analysis._pools import (
    edge_ratio,
    exact_mass,
    exact_mean,
    mae_block,
    mass_share,
    mfe_block,
    pool_quantiles,
    profit_factor,
)
from seikan.types import (
    EpisodeLedgerBlock,
    EpisodeProfileBlock,
    EpisodeStatsBlock,
)

_NAN = float("nan")


def _iso(timestamp: object) -> str:
    """One timestamp vocabulary for the episode panels — the same ``Timestamp.isoformat()``
    ``index_start``, ``index_end`` and ``first_available`` use, whatever numpy/pandas scalar the
    frame's ``to_numpy`` handed over (a raw ``datetime64`` would otherwise print nanoseconds)."""
    return str(pd.Timestamp(timestamp).isoformat())


def overlap_episodes(entry: np.ndarray, exit_: np.ndarray) -> list[list[int]]:
    """Greedy merge of overlapping ``[entry, exit)`` windows (rows MUST be sorted by entry) into
    episodes of row indices — one episode is one contiguous market episode. Half-open tie rule: a
    window starting exactly at the running episode end starts a NEW episode. Chain merges
    transitively (A∩B, B∩C ⇒ one episode even when A∦C), so ``len(episodes)`` is never larger
    than a greedy non-overlapping count over the same windows."""
    episodes: list[list[int]] = []
    cur: list[int] = []
    cur_end = None
    for i in range(len(entry)):
        if cur_end is None or entry[i] >= cur_end:
            if cur:
                episodes.append(cur)
            cur = [i]
            cur_end = exit_[i]
        else:
            cur.append(i)
            if exit_[i] > cur_end:
                cur_end = exit_[i]
    if cur:
        episodes.append(cur)
    return episodes


class _EpisodeView(NamedTuple):
    df: pd.DataFrame
    entry: np.ndarray
    exit_: np.ndarray
    rets: np.ndarray
    #: What an episode MEAN sums per row — ``rets`` unless the caller handed ``rets_pool`` (rows
    #: of exact parts, or values, over the caller's ``pool_scale``).
    rets_pool: np.ndarray
    episodes: list[list[int]]


def _episode_view(
    observations: pd.DataFrame, rets_pool: np.ndarray | None = None
) -> _EpisodeView | None:
    """The ONE episode pipeline — dropna → canonical stable sort → cross-target
    :func:`overlap_episodes` merge — shared by :func:`episode_stats`, :func:`episode_ledger` and
    :func:`episode_profile`, so the three report the very same episodes: ``n_total`` and the
    profile's ``n_episodes`` equal ``episode_stats.n_episodes`` by construction. The rows merge
    ACROSS targets, so an episode is a market episode: one crisis seen through three targets must
    not read as three episodes (and in basket mode the panels are the pooled ones). ``None`` for the
    empty case; each caller keeps its own explicit empty block.

    The sort is STABLE with a ``target`` tie-break where the frame carries one, so same-
    ``entry_time`` rows (basket members on one bar) land in one order whatever order the caller's
    frame held them in: ``(entry_time, target)`` is unique within a cell, so the order is total.
    Every read over the rows is exact, so no value depends on that order.

    ``rets_pool`` (row-aligned with ``observations``, NaN on a bar whose sum leaves the double
    range) follows the rows through the dropna and the sort by POSITION — never as a frame column,
    which a caller's feature snapshot of the same name would collide with.
    """
    if observations.empty:
        return None
    # Positional labels, so the surviving rows' labels ARE their positions in `observations`.
    df = observations.reset_index(drop=True).dropna(subset=["entry_time", "exit_time"])
    df = df[np.isfinite(df["ret"].to_numpy(dtype=float))]
    if df.empty:
        return None
    keys = ["entry_time", "target"] if "target" in df.columns else ["entry_time"]
    df = df.sort_values(keys, kind="stable")
    entry = df["entry_time"].to_numpy()
    exit_ = df["exit_time"].to_numpy()
    rets = df["ret"].to_numpy(dtype=float)
    pool = rets if rets_pool is None else np.asarray(rets_pool, dtype=float)[df.index.to_numpy()]
    return _EpisodeView(df, entry, exit_, rets, pool, overlap_episodes(entry, exit_))


def _mixes_units(df: pd.DataFrame, commensurable: bool) -> bool:
    """The rows pool several targets' values in units that differ — ``commensurable=False``
    (a ``diff`` outcome: each target in its own level units, bp beside index points) over rows
    of more than one target. A read summing or comparing their values across targets has no
    unit, so it is NaN; the counts and the timing stay."""
    return not commensurable and "target" in df.columns and df["target"].nunique() > 1


def _episode_means(pool: np.ndarray, episodes: list[list[int]], scale: int) -> np.ndarray:
    """Each episode's MEAN of its rows' pool values over ``scale`` — the per-episode read the
    ledger lists and the profile aggregates — as the exactly rounded sum over ``scale`` times the
    row count (:func:`exact_mean`): the exact sum's sign, and 0.0 exactly where it is 0, because
    the profile COUNTS those signs (hit rate, streaks). NaN where the rows' sum leaves the double
    range: the true mean of finite returns is finite, but no computed one is, and an overflowed
    sum claims a sign the episode does not have. No value, no sign: NaN → null."""
    return np.array([exact_mean(pool[c], scale) for c in episodes])


def _herfindahl(masses: list[Fraction]) -> tuple[float, float]:
    """``(mass_hhi, effective_n_episodes)`` of the episodes' exact |return| masses —
    ``Σ m² / (Σ m)²`` and its reciprocal, each the correctly rounded value of exact arithmetic,
    so they hold the ranges ``[1/n, 1]`` and ``[1, n]`` the shares imply, which sums over rounded
    shares can leave. Takes a positive total mass (the shares' domain rule)."""
    total = sum(masses, Fraction(0))
    square = sum((m * m for m in masses), Fraction(0))
    return float(square / total**2), float(total**2 / square)


# The three panels' |return| masses and episode means are exact (``_pools.exact_mass``,
# ``exact_mean``): a sum past the double range reads NaN, never a warning.
def episode_stats(observations: pd.DataFrame, *, commensurable: bool = True) -> EpisodeStatsBlock:
    """Merge one cell's CLOSED observations into episodes by overlapping ``[entry, exit)`` windows
    (:func:`_episode_view`).

    The ``largest_episode_*`` triple reads the episode with the most rows, ``max_episode_share_abs``
    the largest |return|-mass share of ANY single episode — the read the ``concentration`` check
    holds to its ceiling — and ``mass_hhi`` / ``effective_n_episodes`` (Σ share² and its reciprocal,
    :func:`_herfindahl`) are that read's SMOOTH companions: a pool that clears the ceiling can still
    be two effective episodes. Every |return| mass is exact and every share is
    ``_pools.mass_share``'s, so the largest is at least ``1/n_episodes``.

    An empty or all-NaN pool — a declared cell that never fired, which is reported and never dropped
    — returns the zero panel with NaN shares; a pool whose total |return| mass leaves the double
    range has NaN shares too (``_pools.mass_share``), and so does one that mixes targets' units
    (:func:`_mixes_units` — the checklist refuses that concentration read by name).
    """
    empty: EpisodeStatsBlock = {
        "n": 0,
        "n_episodes": 0,
        "largest_episode_n": 0,
        "largest_episode_share_abs": _NAN,
        "largest_episode_start": None,
        "max_episode_share_abs": _NAN,
        "mass_hhi": _NAN,
        "effective_n_episodes": _NAN,
    }
    view = _episode_view(observations)
    if view is None:
        return empty
    df, entry, rets, episodes = view.df, view.entry, view.rets, view.episodes

    masses = [exact_mass(rets[c]) for c in episodes]
    total = sum(masses, Fraction(0))  # the episodes partition the rows: the pool's exact mass
    largest = max(range(len(episodes)), key=lambda i: len(episodes[i]))
    # ONE set of episode masses feeds the ceiling read AND its smooth Herfindahl companion.
    if _mixes_units(df, commensurable):
        share = max_share = mass_hhi = effective = _NAN
    else:
        share = mass_share(masses[largest], total)
        max_share = mass_share(max(masses), total)
        mass_hhi, effective = (_NAN, _NAN) if math.isnan(max_share) else _herfindahl(masses)
    start = _iso(entry[episodes[largest][0]])
    return {
        "n": len(df),
        "n_episodes": len(episodes),
        "largest_episode_n": len(episodes[largest]),
        "largest_episode_share_abs": share,
        "largest_episode_start": start,
        "max_episode_share_abs": max_share,
        "mass_hhi": mass_hhi,
        "effective_n_episodes": effective,
    }


#: Ledger cap for the per-cell episode list. 32 episodes is enough for a narrative ("the entire edge
#: is three episodes in 2020") while keeping the report bounded; :func:`episode_ledger` truncates
#: explicitly.
EPISODE_LIST_MAX = 32


def episode_ledger(
    observations: pd.DataFrame,
    cap: int = EPISODE_LIST_MAX,
    *,
    rets_pool: np.ndarray | None = None,
    pool_scale: int = 1,
    commensurable: bool = True,
) -> EpisodeLedgerBlock:
    """TIME-ORDERED per-episode ledger of one cell's CLOSED rows — the narrative companion to
    :func:`episode_stats`, which reports only the extremes — over the same episodes
    (:func:`_episode_view`).

    Entries are EARLIEST FIRST and truncated at ``cap`` in that order — never ranked by share
    (ranking would crown episodes exactly the way the engine refuses to crown cells). Each entry:
    ``start`` / ``end`` (the episode's earliest entry and latest exit — a chain merge can end on an
    interior row's window), ``n``, ``mean_ret`` (:func:`_episode_means`), and ``share_abs`` (the
    episode's |return| mass over the pool total; NaN on a zero-mass pool or one whose total mass
    leaves the double range). Truncation is mass-conserving: ``n_omitted`` counts the episodes past
    the cap and ``omitted_share_abs`` carries their combined share. A dead cell returns the explicit
    empty ledger, never null.

    ``rets_pool`` / ``pool_scale`` are what ``mean_ret`` sums (row-aligned with ``observations``;
    default the rows' ``ret``): a ``cross_mean`` basket's bar numerators (the bar rule,
    ``_pools.cross_mean_bar_numerators``) — an episode holds each bar's rows entirely. The |return|
    shares stay on ``ret``. Over rows that mix targets' units (:func:`_mixes_units`) every
    ``mean_ret``, ``share_abs`` and ``omitted_share_abs`` is NaN; the episodes' extents and counts
    stay.
    """
    empty: EpisodeLedgerBlock = {
        "episodes": [],
        "n_total": 0,
        "n_omitted": 0,
        "omitted_share_abs": 0.0,
        "cap": int(cap),
    }
    view = _episode_view(observations, rets_pool)
    if view is None:
        return empty
    entry, exit_, rets, episodes = view.entry, view.exit_, view.rets, view.episodes
    pool = view.rets_pool
    mixed = _mixes_units(view.df, commensurable)
    masses = [exact_mass(rets[c]) for c in episodes]
    total = sum(masses, Fraction(0))

    def _share(mass: Fraction) -> float:
        # the episode_stats domain rule: no share of a zero, an overflowed or a unitless mass
        return _NAN if mixed else mass_share(mass, total)

    kept = episodes[: max(int(cap), 0)]
    omitted = episodes[len(kept) :]
    means = np.full(len(kept), _NAN) if mixed else _episode_means(pool, kept, pool_scale)
    return {
        "episodes": [
            {
                "start": _iso(entry[c[0]]),  # rows sorted by entry: c[0] opens the episode
                "end": _iso(exit_[c].max()),
                "n": len(c),
                "mean_ret": float(m),
                "share_abs": _share(mass),
            }
            for c, m, mass in zip(kept, means, masses[: len(kept)], strict=True)
        ],
        "n_total": len(episodes),
        "n_omitted": len(omitted),
        # 0.0 when nothing was omitted (exact conservation over an empty remainder), NaN when
        # omitted episodes exist over a zero-mass pool — same domain rule as the entry shares.
        # The share of their combined mass, never a sum of rounded shares that could pass 1.
        "omitted_share_abs": 0.0 if not omitted else _share(sum(masses[len(kept) :], Fraction(0))),
        "cap": int(cap),
    }


def episode_profile(
    observations: pd.DataFrame,
    *,
    rets_pool: np.ndarray | None = None,
    pool_scale: int = 1,
    commensurable: bool = True,
) -> EpisodeProfileBlock:
    """The episode-deduplicated TWIN of the row-level pool statistics — same family, EPISODE units:
    the rows merge into :func:`_episode_view`'s episodes, each episode aggregates once, and the same
    statistics are recomputed over the episodes. A second view, deliberately NOT a reweighting of
    the rows (``contract.METRIC_ROLES_DOC["caveats"]["episode_profile"]``).

    Per-episode aggregates: ``ret`` → the MEAN of the episode's rows (:func:`_episode_means`, summed
    off the same ``rets_pool`` / ``pool_scale`` as :func:`episode_ledger`'s ``mean_ret``; a SUM
    would scale with overlap density), ``mean_ret`` their exactly rounded mean; ``mae`` → the
    episode's most adverse finite excursion (min), ``mfe`` → its most favorable (max), each
    excursion pool covering the episodes that carry a finite path column (subset ``n`` beside it,
    exactly like the row-level blocks) — while ``edge_ratio`` pairs at the EPISODE level, exactly as
    the row-level ratio pairs rows: only episodes carrying BOTH legs feed it. The streak pair is the
    longest run of time-ordered episodes with strictly positive / strictly negative ``ret``, a
    zero-mean episode breaking both — as does one whose mean overflowed, which also nulls every read
    over the episode means.

    Emits ALWAYS — descriptive statistics do not refuse on thinness (the bootstrap's 5-episode floor
    is a resampling impossibility, not a noise threshold). An empty pool is the zero block: zero
    counts and streaks, NaN statistics. Over rows that mix targets' units (:func:`_mixes_units`) no
    episode has a mean or an excursion extreme with a unit: every statistic reads as over unknown
    means, NaN with zero streaks and empty excursion blocks, beside the real ``n_episodes``."""
    view = _episode_view(observations, rets_pool)
    if view is None:
        return {
            "n_episodes": 0,
            "hit_rate": _NAN,
            "mean_ret": _NAN,
            "profit_factor": _NAN,
            "ret_quantiles": pool_quantiles(np.empty(0)),
            "worst_ret": _NAN,
            "best_ret": _NAN,
            "mae_quantiles": mae_block(np.empty(0)),
            "mfe_quantiles": mfe_block(np.empty(0)),
            "edge_ratio": _NAN,
            "max_win_streak": 0,
            "max_loss_streak": 0,
        }
    df, pool, episodes = view.df, view.rets_pool, view.episodes
    n_rows = len(df)
    mae = df["mae"].to_numpy(dtype=float) if "mae" in df.columns else np.full(n_rows, _NAN)
    mfe = df["mfe"].to_numpy(dtype=float) if "mfe" in df.columns else np.full(n_rows, _NAN)

    # Episodes arrive in time order (the greedy chain opens them at strictly increasing starts),
    # so the streak walk below IS the calendar walk.
    mixed = _mixes_units(df, commensurable)
    ret_means = (
        np.full(len(episodes), _NAN) if mixed else _episode_means(pool, episodes, pool_scale)
    )
    # EPISODE-ALIGNED excursion aggregates — one slot per episode, NaN where the episode carries
    # no finite value in that leg (or no unit to compare them in). The quantile blocks below read
    # each leg's own finite subset, while `edge_ratio` reads the ALIGNED pair, so an episode
    # censored on one side feeds its surviving leg's block but never the ratio.
    mae_by_episode = np.full(len(episodes), _NAN)
    mfe_by_episode = np.full(len(episodes), _NAN)
    for i, c in enumerate(episodes):
        finite_mae = mae[c][np.isfinite(mae[c])]
        if finite_mae.size and not mixed:
            mae_by_episode[i] = float(finite_mae.min())
        finite_mfe = mfe[c][np.isfinite(mfe[c])]
        if finite_mfe.size and not mixed:
            mfe_by_episode[i] = float(finite_mfe.max())
    mae_mins = mae_by_episode[np.isfinite(mae_by_episode)]
    mfe_maxes = mfe_by_episode[np.isfinite(mfe_by_episode)]

    # An episode whose mean is not finite — its rows' sum overflowed, though the true mean of
    # finite returns is finite — has no known value or sign: every read over the episode means
    # is NaN (the quantiles and the profit factor would read the pool without it, the extremes
    # and the hit rate off its overflow), and it breaks both streaks like a zero-mean episode.
    known = bool(np.isfinite(ret_means).all())
    win = loss = max_win = max_loss = 0
    for r in ret_means:
        if 0 < r < math.inf:
            win, loss = win + 1, 0
        elif -math.inf < r < 0:
            win, loss = 0, loss + 1
        else:  # a zero-mean episode joins neither side — the same rule as profit_factor's —
            win = loss = 0  # and neither does an overflowed one
        max_win = max(max_win, win)
        max_loss = max(max_loss, loss)

    return {
        "n_episodes": len(episodes),
        "hit_rate": float(np.mean(ret_means > 0)) if known else _NAN,
        "mean_ret": exact_mean(ret_means) if known else _NAN,
        "profit_factor": profit_factor(ret_means) if known else _NAN,
        "ret_quantiles": pool_quantiles(ret_means if known else np.empty(0)),
        "worst_ret": float(np.min(ret_means)) if known else _NAN,
        "best_ret": float(np.max(ret_means)) if known else _NAN,
        "mae_quantiles": mae_block(mae_mins),
        "mfe_quantiles": mfe_block(mfe_maxes),
        "edge_ratio": edge_ratio(mae_by_episode, mfe_by_episode),
        "max_win_streak": int(max_win),
        "max_loss_streak": int(max_loss),
    }
