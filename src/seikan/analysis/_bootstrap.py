"""The per-cell episode bootstrap CI — a percentile interval over resampled overlap episodes. What
it does not certify is ``contract.METRIC_ROLES_DOC["caveats"]["boot"]``."""

from __future__ import annotations

import hashlib
import math
from itertools import pairwise

import numpy as np

from seikan.analysis._episodes import overlap_episodes
from seikan.analysis._pools import PAST_DOUBLE, exact_mean
from seikan.numeric import ddof1_std, integer_terms
from seikan.types import (
    EpisodeBootstrapCI,
)

_NAN = float("nan")


#: Fixed base entropy word for the bootstrap seed — never the clock, never a cell label. Combined
#: with a sha256 of the POOL CONTENT (horizon, then firing bars and returns in their canonical
#: order), so two identical runs draw identically, row order is genuinely irrelevant, and adding a
#: cell to the grid changes no other cell's draws (positional seeding would couple sibling cells'
#: Monte Carlo jitter to grid composition).
_BOOT_SEED = 0x5E1CA10

BOOT_N = 2000

BOOT_CI = 0.95

BOOT_MIN_EPISODES = 5

#: Max (draws × episodes) index elements per RNG call. Purely a memory bound (~32 MB of int64):
#: the chunk row count is a pure function of the episode count, so the RNG call sequence — and
#: hence every drawn value — is deterministic for a given pool.
_BOOT_CHUNK = 1 << 22

#: The limb width a draw's exact sum is carried in: every episode's integer sum splits into
#: base-2**31 limbs (the top one signed), so each limb's sum over a draw's episodes is exact int64
#: arithmetic below 2**32 episodes, and the draw's sum is its limbs' recombination.
_LIMB_BITS = 31


def episode_bootstrap_ci(
    rets: np.ndarray,
    firing_bars: np.ndarray,
    h: int,
    *,
    rets_pool: np.ndarray | None = None,
    pool_scale: int = 1,
) -> EpisodeBootstrapCI:
    """Percentile CI for the pool mean under an episode bootstrap (a cluster bootstrap whose
    clusters are the episodes).

    The pool's closed observations are merged into overlap-connected episodes over their
    ``[firing_bar, firing_bar + h)`` windows (:func:`overlap_episodes` — the frozen half-open greedy
    merge, over this pool's own rows). Each draw resamples ``n_episodes`` episodes with replacement;
    the draw's statistic is the pooled mean over the resampled observations (Σ episode return-sums /
    Σ episode counts), EXACT and rounded once: over the values' ``numeric.integer_terms`` each
    episode's sum is an integer, each draw's the sum of its episodes' and its mean one quotient of
    integers — the rule ``mean_ret`` reads (``_pools.exact_mean``), so a draw whose exact mean is
    the pool's reads ``mean_ret`` itself.

    Same keys always; the null fields and their ``reason`` are ``contract.REPORT_FIELDS``'
    (``by_target.boot``). Fewer than ``BOOT_MIN_EPISODES`` episodes report the honest ``n_episodes``
    and no interval: a dense every-bar pool transitively chains into ONE episode, there is no
    resampling distribution over one exchangeable unit, and the null fields say so rather than
    minting a degenerate interval. A degenerate bootstrap distribution is reported exactly, with
    ``ci_lo == ci_hi`` and ``boot_se`` 0.0, instead of the ulp-scale spread rounding would mint: a
    pool whose summed values are all equal (its interval is that value — their exact mean, the
    pool's ``mean_ret``), and any pool whose resampled means come out bit-identical on every draw
    (every episode's exact mean the same, however its rows vary). A sum past the double range — an
    episode's, a draw's, or an all-equal pool's whose rows are a ``cross_mean`` bar's parts (its
    ``mean_ret`` null beside it) — nulls the interval and ``boot_se`` together, never half an
    interval.

    ``rets_pool`` / ``pool_scale`` are what the episode sums ADD (row-aligned with ``rets``; default
    ``rets`` itself): a ``cross_mean`` basket's bar numerators (the bar rule,
    ``_pools.cross_mean_bar_numerators``) — an episode holds each bar's rows entirely (one bar, one
    window). Everything else stays on ``rets``: the canonical (bar, ret) order, the seed digest (so
    the draw stream is the one ``rets`` alone would give) and the episodes.
    """
    rets = np.asarray(rets, dtype=float)
    bars = np.asarray(firing_bars, dtype=np.int64)
    pool = rets if rets_pool is None else np.asarray(rets_pool, dtype=float)
    keep = np.isfinite(rets)
    rets, bars, pool = rets[keep], bars[keep], pool[keep]
    out: EpisodeBootstrapCI = {
        "method": "episode_percentile",
        "ci_level": BOOT_CI,
        "n_boot": 0,
        "n_episodes": 0,
        "ci_lo": None,
        "ci_hi": None,
        "boot_se": None,
        "reason": None,
    }
    if rets.size == 0:
        out["reason"] = "no_observations"
        return out
    # lexsort, not a stable bars-only sort: the seed digest below is taken over the sorted BYTES, so
    # tied-bar rows (the basket pooled pool) must land in one canonical order or the caller's
    # row order would pick the draw stream. (bar, ret, sign) is canonical: within a bar, rows
    # sort by return, and +0.0 before -0.0, which compare equal in different bytes. `pool` rides
    # the same permutation; rows tied on (bar, ret) may still carry different pool values in the
    # caller's order, which no episode sum sees (each one exact).
    order = np.lexsort((np.signbit(rets), rets, bars))
    bars, rets, pool = bars[order], rets[order], pool[order]
    episodes = overlap_episodes(bars, bars + int(h))
    n_ep = len(episodes)
    out["n_episodes"] = int(n_ep)
    if n_ep < BOOT_MIN_EPISODES:
        out["reason"] = "insufficient_episodes"
        return out
    out["n_boot"] = BOOT_N
    if (pool == pool[0]).all():
        # Every row adds the same value, so every draw's mean is that value — the exact mean
        # (`mean_ret`), never a computed mean an ulp off it; rows of parts whose exact sum has no
        # double have none.
        mean = exact_mean(pool, pool_scale)
        if math.isnan(mean):
            return _not_representable(out)
        out["ci_lo"] = out["ci_hi"] = mean
        out["boot_se"] = 0.0
        return out
    # A NaN pool value (a `cross_mean` bar whose sum left the double range) has no integer to be;
    # it, an episode's sum past the double range and a draw's each null the whole interval and
    # `boot_se` alike — never half an interval — and say why (`_not_representable`).
    if not np.isfinite(pool).all():
        return _not_representable(out)
    # Episodes partition the sorted rows into CONTIGUOUS runs (the greedy merge walks the rows in
    # order), so each episode is one contiguous slice of the sorted pool — `width` parts per row
    # (one, or a `cross_mean` pool's bar parts).
    width = pool.size // rets.size
    nums, den = integer_terms(pool.ravel().tolist())
    starts = np.fromiter((c[0] for c in episodes), dtype=np.int64, count=n_ep)
    ep_counts = np.diff(np.append(starts, rets.size))
    bounds = pairwise([*starts.tolist(), rets.size])
    ep_sums = [sum(nums[a * width : b * width]) for a, b in bounds]
    past = int(PAST_DOUBLE) * den  # a sum (over `den`) this large has no double
    if any(abs(s) >= past for s in ep_sums):
        return _not_representable(out)
    # The episode sums as (limbs × episodes) int64 (`_LIMB_BITS`), so a draw's exact sum is its
    # per-limb int64 sums recombined — numpy-fast where summing the Python ints is not.
    n_limbs = -(-(max(abs(s) for s in ep_sums).bit_length() + 1) // _LIMB_BITS)
    shifts = [_LIMB_BITS * k for k in range(n_limbs)]
    low = (1 << _LIMB_BITS) - 1
    limbs = np.array(
        [[(s >> k) & low for k in shifts[:-1]] + [s >> shifts[-1]] for s in ep_sums],
        dtype=np.int64,
    ).T

    digest = hashlib.sha256(np.int64(h).tobytes() + bars.tobytes() + rets.tobytes()).digest()
    rng = np.random.default_rng([_BOOT_SEED, *np.frombuffer(digest, dtype="<u4").tolist()])

    stats_arr = np.empty(BOOT_N, dtype=float)
    rows_per_chunk = max(1, _BOOT_CHUNK // n_ep)
    done = 0
    while done < BOOT_N:
        rows = min(rows_per_chunk, BOOT_N - done)
        idx = rng.integers(0, n_ep, size=(rows, n_ep))
        sums = sum(
            limb[idx].sum(axis=1).astype(object) << k for limb, k in zip(limbs, shifts, strict=True)
        )
        draws = zip(sums, ep_counts[idx].sum(axis=1).tolist(), strict=True)
        stats_arr[done : done + rows] = [
            s / (den * pool_scale * c) if abs(s) < past else _NAN for s, c in draws
        ]
        done += rows
    if not np.isfinite(stats_arr).all():
        return _not_representable(out)
    alpha = (1.0 - BOOT_CI) / 2.0
    lo, hi = np.percentile(stats_arr, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    out["ci_lo"] = float(lo)
    out["ci_hi"] = float(hi)
    # Exactly 0.0 on bit-identical draws (a degenerate distribution); NaN when the draws'
    # variance is not a normal double — never a 0.0 read off an overflow or an underflow — and
    # then the block names it, as it does the interval's.
    boot_se = ddof1_std(stats_arr)
    out["boot_se"] = boot_se
    if math.isnan(boot_se):
        out["reason"] = "not_representable"
    return out


def _not_representable(out: EpisodeBootstrapCI) -> EpisodeBootstrapCI:
    """``out`` with the interval and ``boot_se`` null together, and the reason a null evidence
    block carries — a read past the double range."""
    out["ci_lo"] = out["ci_hi"] = out["boot_se"] = _NAN
    out["reason"] = "not_representable"
    return out
