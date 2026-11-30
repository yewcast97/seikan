"""The five per-cell checks and their graded sections."""

from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction

from seikan.analysis.stats import top_share_count
from seikan.checklist._read import (
    as_dict,
    as_int,
    as_number,
    as_share,
    cell_panel,
    check_detail,
    incommensurable_pool,
    int_ledger,
    is_count,
    no_target_list,
    str_keyed,
    target_list,
    target_mode,
    target_set_mismatch,
    threshold_text,
)
from seikan.checklist.thresholds import Thresholds
from seikan.constants import NEXT_OPEN_OFFSET
from seikan.types import EXIT_REASONS, CheckResult

#: How far a basket's member shares may sum from 1. Each share is the correctly rounded exact
#: quotient of its member's |return| mass over the pool's — quotients that sum to exactly 1 — and
#: those roundings enter the sum weighted by the shares themselves, so the shares' exact sum is
#: within 2**-53 of 1 whatever the member count; ``math.fsum`` rounds it once more. 2**-50 holds
#: all of it.
_SHARE_SUM_TOLERANCE = 2.0**-50


def _grade_outcome_ledger(
    cov: dict[str, object],
    run_bars: int | None,
    closable: int | None,
    openable: int | None,
    unmet: list[str],
) -> bool:
    """The per-target exit-reason ledger's arithmetic and the index geometry that bounds it
    (``closable``, ``openable``, derived in :func:`_check_cell_evidence`). Shape only — which
    reasons may be NONZERO is ``outcome_coverage``'s read. Appends into ``unmet`` in ledger order;
    returns False when any row was uncountable (the cross-panel total is then unverifiable)."""
    anchor_bars = None if run_bars is None else run_bars - NEXT_OPEN_OFFSET
    readable = True
    for tgt in sorted(cov):
        entry = cov.get(tgt)
        entry = as_dict(entry)
        n_attempted = as_int(entry.get("n_attempted"))
        n_closed = as_int(entry.get("n_closed"))
        reasons = entry.get("exit_reasons")
        reasons = as_dict(reasons)
        ledger, _bad = int_ledger(reasons)
        unknown = sorted((k for k in reasons if k not in EXIT_REASONS), key=str)
        if unknown:
            # An observation parked under an unrecognized reason is one the ledger's arithmetic
            # cannot account for — and its semantics are unknown to every reader downstream.
            unmet.append(
                f"outcome_coverage[{tgt}]: unknown exit reason(s) {unknown} outside "
                f"{list(EXIT_REASONS)} — drifted input"
            )
        if not is_count(n_attempted) or not is_count(n_closed) or ledger is None:
            unmet.append(
                f"outcome_coverage[{tgt}]: uncountable or negative ledger counts — drifted input"
            )
            readable = False
            continue
        if sum(ledger.values()) != n_attempted:
            unmet.append(
                f"outcome_coverage[{tgt}]: exit reasons sum to {sum(ledger.values())} but "
                f"n_attempted={n_attempted} — the ledger does not account for every observation"
            )
        if n_closed != ledger["horizon"]:
            unmet.append(
                f"outcome_coverage[{tgt}]: n_closed={n_closed} != horizon count "
                f"{ledger['horizon']} — inconsistent ledger"
            )
        # Index geometry bounds the OUTCOME side exactly as it bounds the decision side
        # (`decision_coverage`'s n_undefined <= n_bars, `sources`' n_missing <= n_bars). Without
        # it a ledger could claim more observations than the index can hold, or more closed ones
        # than its horizon closes, and still reconcile internally — the counts inflate together,
        # and `n_nonoverlap <= n` only gets easier — so the impossibility would sail past every
        # relative check.
        if anchor_bars is not None and n_attempted > anchor_bars:
            unmet.append(
                f"outcome_coverage[{tgt}]: n_attempted={n_attempted} exceeds {anchor_bars}, the "
                f"firings an index of n_bars={run_bars} can anchor — a target fires at most once "
                "per bar, and the final bar has no next open to enter at; drifted input"
            )
        if closable is not None and n_closed > closable:
            unmet.append(
                f"outcome_coverage[{tgt}]: n_closed={n_closed} exceeds {closable}, the most "
                "observations of the cell's horizon that close inside the index (a firing at bar "
                "t closes at bar t + 1 + horizon); drifted input"
            )
        if openable is not None and ledger["open"] > openable:
            # The complement: only the last `horizon` anchor bars run past the index end, so a
            # ledger parking more observations under `open` — the one reason outcome_coverage allows
            # — relabels deleted outcomes as the calendar.
            unmet.append(
                f"outcome_coverage[{tgt}]: open={ledger['open']} exceeds {openable}, the most "
                "firings whose window of the cell's horizon runs past the index end (a firing is "
                "right-censored only from bar n_bars − 1 − horizon on); drifted input"
            )
    return readable


def _grade_top_share(panel: dict[str, object], n: int, label: str, unmet: list[str]) -> None:
    """A panel's ``concentration.top_share_abs`` must be at least its own count's share of the
    pool it is read off: the largest ``k`` of ``n`` magnitudes carry at least ``k / n`` of their
    total mass, ``k`` the emission's own top count (:func:`top_share_count`). Exact: the share is
    the correctly rounded exact quotient of exact masses, ``k / n`` the correctly rounded
    quotient of its integers, and rounding is monotone. A null share (a massless or overflowed
    pool) is ``concentration``'s to refuse."""
    share = as_share(as_dict(panel.get("concentration")).get("top_share_abs"))
    if share is None or n < 1:
        return
    k = top_share_count(n)
    if share < k / n:
        unmet.append(
            f"{label}: concentration.top_share_abs={share} is below {k}/{n}={k / n}, the least "
            f"share the largest {k} of {n} observations can carry; drifted input"
        )


def _grade_mean_range(panel: dict[str, object], label: str, unmet: list[str]) -> None:
    """A panel's ``mean_ret`` must lie within its pool's extrema, ``[worst_ret, best_ret]``. Exact:
    the mean is the pool's exact sum over its count, rounded once, the extrema are the same
    pool's rows, and rounding is monotone — on a ``cross_mean`` pool too, whose rows are their
    exact excesses rounded once. A null mean is ``support``'s to refuse."""
    mean = as_number(panel.get("mean_ret"))
    if mean is None:
        return
    worst, best = as_number(panel.get("worst_ret")), as_number(panel.get("best_ret"))
    if worst is None or best is None or not worst <= mean <= best:
        unmet.append(
            f"{label}: mean_ret={mean} lies outside [worst_ret, best_ret] = [{worst}, {best}] — "
            "a mean is its pool's exact sum over its count, rounded once, which never leaves the "
            "pool's range; drifted input"
        )


def _grade_pooled_mean(
    pooled: dict[str, object],
    by_tgt: dict[str, object],
    by_target_n: dict[str, int | None],
    cross_mean: bool,
    unmet: list[str],
) -> None:
    """``pooled.mean_ret`` must round from its populated members' (``by_target`` panels with
    ``n > 0``) means weighted by their counts. The pool's rows are theirs, so its exact mean is
    ``Σ n·x / Σ n`` over the members' exact means ``x``, and every mean is its rows' exact sum
    over their count rounded once: each ``x`` lies where its member's mean rounds from
    (:func:`_rounding_interval`), so the exact pooled mean lies in their count-weighted interval,
    and the pooled mean must round from a point of it — exact, and never wider than the members'
    range. Under ``cross_mean`` the pooled mean is the rows' EXACT excess sum while each member
    averages its rows' rounded excesses, every rounding within half an ulp of ``W``, the pool's
    largest |row| (``|worst_ret|`` or ``|best_ret|``): the interval widens by ``ulp(W)/2``.
    Beside a numeric pooled mean a populated member without one refuses (an honest one is a
    member sum past the double range, whose mass ``concentration`` already refuses); a null
    pooled mean is ``support``'s, an unreadable extremum :func:`_grade_mean_range`'s."""
    mean = as_number(pooled.get("mean_ret"))
    if mean is None:
        return
    counts = {t: n for t, n in by_target_n.items() if n}
    means = {t: as_number(as_dict(by_tgt.get(t)).get("mean_ret")) for t in counts}
    unread = sorted(t for t, m in means.items() if m is None)
    if unread:
        unmet.append(
            f"pooled: mean_ret={mean} beside populated member(s) {unread} without a numeric "
            "mean_ret — the pooled mean cannot be reconciled with its members; drifted input"
        )
        return
    terms = [(counts[t], m) for t, m in means.items() if m is not None]
    if not terms:
        return
    total = sum(n for n, _ in terms)
    lo = hi = Fraction(0)
    closed = True
    for n, m in terms:
        m_lo, m_hi, m_closed = _rounding_interval(m)
        lo, hi, closed = lo + n * m_lo, hi + n * m_hi, closed and m_closed
    lo, hi = lo / total, hi / total
    widened = ""
    if cross_mean:
        worst, best = as_number(pooled.get("worst_ret")), as_number(pooled.get("best_ret"))
        if worst is None or best is None:
            return
        w = max(abs(worst), abs(best))
        lo, hi = lo - Fraction(math.ulp(w)) / 2, hi + Fraction(math.ulp(w)) / 2
        widened = f", widened by ulp({w})/2 under cross_mean"
    p_lo, p_hi, p_closed = _rounding_interval(mean)
    # Two intervals meet where each starts before the other ends — at a shared end only where
    # both hold it.
    meets = (p_lo <= hi and lo <= p_hi) if closed and p_closed else (p_lo < hi and lo < p_hi)
    if not meets:
        weighted = float(sum(n * Fraction(m) for n, m in terms) / total)
        unmet.append(
            f"pooled: mean_ret={mean} is not its populated members' mean_ret weighted by their "
            f"n ({weighted}) to within their rounding{widened} — the pool's rows are its "
            "members', so its mean is theirs weighted by their counts; drifted input"
        )


def _rounding_interval(x: float) -> tuple[Fraction, Fraction, bool]:
    """``(lo, hi, closed)``: the reals that round to the double ``x`` — those between the
    midpoints to its neighbours, both midpoints included exactly where ``x``'s significand is even
    (a tie rounds to even). ``±max`` has no outer neighbour; its outer midpoint, where rounding
    overflows, lies half an ulp out."""
    v, ulp = Fraction(x), Fraction(math.ulp(x))
    below, above = math.nextafter(x, -math.inf), math.nextafter(x, math.inf)
    lo = (v + Fraction(below)) / 2 if math.isfinite(below) else v - ulp / 2
    hi = (v + Fraction(above)) / 2 if math.isfinite(above) else v + ulp / 2
    return lo, hi, (v / ulp).numerator % 2 == 0


def _grade_by_target(
    by_tgt: dict[str, object],
    cov: dict[str, object],
    closable: int | None,
    windows: int | None,
    by_target_n: dict[str, int | None],
    unmet: list[str],
) -> tuple[int, bool, list[int] | None]:
    """The per-target support panels' counts, reconciled with the coverage ledger, with the index
    geometry (``closable``, ``windows``, derived in :func:`_check_cell_evidence`) and with each
    panel's own top-share floor and mean range (:func:`_grade_top_share`,
    :func:`_grade_mean_range`). Returns ``(per-target n total, readable, the members' n_nonoverlap
    counts)``, the counts ``None`` where any member's is unreadable."""
    total = 0
    readable = True
    member_windows: list[int] | None = []
    for tgt in sorted(by_tgt):
        st = by_tgt.get(tgt)
        st = as_dict(st)
        n = as_int(st.get("n"))
        n_nonoverlap = as_int(st.get("n_nonoverlap"))
        by_target_n[tgt] = n
        if not is_count(n_nonoverlap):
            member_windows = None
        elif member_windows is not None:
            member_windows.append(n_nonoverlap)
        if not is_count(n):
            unmet.append(f"by_target[{tgt}]: n is not a count — drifted input")
            readable = False
            continue
        if closable is not None and n > closable:
            # The same geometric bound the ledger carries, applied where `support` reads. Graded
            # independently so a cell whose panels disagree still cannot claim impossible support.
            unmet.append(
                f"by_target[{tgt}]: n={n} exceeds {closable}, the most observations of the "
                "cell's horizon that close inside the index; drifted input"
            )
        total += n
        _grade_top_share(st, n, f"by_target[{tgt}]", unmet)
        _grade_mean_range(st, f"by_target[{tgt}]", unmet)
        if not is_count(n_nonoverlap):
            unmet.append(f"by_target[{tgt}]: n_nonoverlap is not a count — drifted input")
        elif n_nonoverlap > n:
            unmet.append(
                f"by_target[{tgt}]: n_nonoverlap={n_nonoverlap} exceeds n={n} — "
                "non-overlapping windows cannot outnumber observations; drifted input"
            )
        elif windows is not None and n_nonoverlap > windows:
            unmet.append(
                f"by_target[{tgt}]: n_nonoverlap={n_nonoverlap} exceeds {windows}, the most "
                "non-overlapping windows of the cell's horizon that close inside the index; "
                "drifted input"
            )
        pool = cov.get(tgt)
        pool = as_dict(pool)
        n_closed = as_int(pool.get("n_closed"))
        if n_closed is not None and n != n_closed:
            unmet.append(
                f"{tgt}: by_target n={n} but its coverage ledger closed {n_closed} observation(s) "
                "— "
                "the panels describe different pools; drifted input"
            )
    return total, readable, member_windows


def _grade_decision_geometry(
    dec: dict[str, object], run_bars: int | None, unmet: list[str]
) -> None:
    """``decision_coverage[t].n_bars`` must equal the run's — the decision ledger spans the whole
    index by construction (pure geometry, never a property of the data)."""
    for tgt in sorted(dec):
        entry = dec.get(tgt)
        entry = as_dict(entry)
        n_bars = as_int(entry.get("n_bars"))
        if not is_count(n_bars):
            unmet.append(f"decision_coverage[{tgt}]: n_bars is not a count — drifted input")
        elif run_bars is None:
            unmet.append(
                f"decision_coverage[{tgt}]: the summary carries no countable n_bars to verify "
                f"n_bars={n_bars} against — drifted input"
            )
        elif n_bars != run_bars:
            unmet.append(
                f"decision_coverage[{tgt}]: n_bars={n_bars} != the summary's n_bars={run_bars} — "
                "the decision ledger spans the whole index by construction; drifted input"
            )


def _too_many_episodes(n_episodes: int, bound: int, what: str) -> str:
    """The refusal of an episode count above ``bound``, the most disjoint windows its pool can
    hold by the count ``what`` names. The greedy merge opens an episode only at or past the end
    of every earlier window, so the episodes' first windows are pairwise disjoint: no pool
    merges into more episodes than it holds disjoint windows."""
    return (
        f"episode_stats.n_episodes={n_episodes} exceeds {bound}, {what} — each episode opens "
        "with a window disjoint from every other episode's; drifted input"
    )


def _grade_episode_stats(
    cell: dict[str, object],
    by_target_n_total: int,
    n_total_readable: bool,
    windows: int | None,
    member_windows: list[int] | None,
    observed: dict[str, object],
    unmet: list[str],
) -> int | None:
    """The episode panel: ``episode_stats.n`` is the per-target total; ``n_episodes`` is a count the
    pool can hold and no more than its disjoint windows (:func:`_too_many_episodes`) — at most
    ``windows`` close inside the index, and at most the targets' total ``n_nonoverlap``
    (``member_windows``), by the splitting argument in :func:`_grade_pooled`; and the ceiling read,
    ``max_episode_share_abs``, is at least ``largest_episode_share_abs`` and at least
    ``1/n_episodes``. Both floors are exact, by :func:`_grade_top_share`'s argument, so neither
    refuses an honest pool. A null maximum (a pool with no mass, an overflowed one, incommensurable
    units) is ``concentration``'s to refuse; the ``episode_ledger``, evidence-only and truncated at
    its cap, is not read. Returns ``n_episodes`` where it is a count, for the pooled bound."""
    ep = cell.get("episode_stats")
    if not isinstance(ep, dict):
        unmet.append(
            "cell lacks an episode_stats panel — the cross-target episode read cannot "
            "be verified; drifted input"
        )
        return None
    ep_n = as_int(ep.get("n"))
    observed["episode_stats_n"] = ep_n
    if not is_count(ep_n):
        unmet.append("episode_stats.n is not a count — drifted input")
    elif n_total_readable and ep_n != by_target_n_total:
        unmet.append(
            f"episode_stats.n={ep_n} != the per-target total {by_target_n_total} — the "
            "concentration panel and the support panel describe different pools; drifted input"
        )
    n_episodes = as_int(ep.get("n_episodes"))
    if not is_count(n_episodes):
        unmet.append(
            f"episode_stats.n_episodes={ep.get('n_episodes')!r} is not a count — drifted input"
        )
        n_episodes = None
    elif is_count(ep_n) and (n_episodes > ep_n or (n_episodes == 0) != (ep_n == 0)):
        unmet.append(
            f"episode_stats.n_episodes={n_episodes} beside n={ep_n} — every closed row lies in "
            "exactly one episode, so a pool of n rows holds between 1 and n episodes (none when "
            "empty); drifted input"
        )
    if n_episodes is not None and windows is not None and n_episodes > windows:
        what = "the most non-overlapping windows of the cell's horizon that close inside the index"
        unmet.append(_too_many_episodes(n_episodes, windows, what))
    if n_episodes is not None and member_windows and n_episodes > sum(member_windows):
        what = "the targets' total n_nonoverlap"
        unmet.append(_too_many_episodes(n_episodes, sum(member_windows), what))
    top = as_share(ep.get("max_episode_share_abs"))
    if top is None:
        return n_episodes
    largest = as_share(ep.get("largest_episode_share_abs"))
    if largest is not None and largest > top:
        unmet.append(
            f"episode_stats.max_episode_share_abs={top} is below largest_episode_share_abs="
            f"{largest} — the largest share held by any episode cannot be below the "
            "largest-by-count episode's; drifted input"
        )
    if n_episodes is not None and n_episodes >= 1 and top < 1.0 / n_episodes:
        unmet.append(
            f"episode_stats.max_episode_share_abs={top} is below 1/n_episodes={1.0 / n_episodes} "
            f"— the largest of {n_episodes} share(s) of one mass is at least their mean (exactly "
            "1 with one episode); drifted input"
        )
    return n_episodes


def _grade_pooled(
    cell: dict[str, object],
    mode: str | None,
    targets: list[str] | None,
    closable: int | None,
    windows: int | None,
    by_target_n: dict[str, int | None],
    by_target_n_total: int,
    n_total_readable: bool,
    member_windows: list[int] | None,
    n_episodes: int | None,
    cross_mean: bool,
    observed: dict[str, object],
    unmet: list[str],
) -> None:
    """The pooled panel, by target mode. A basket cell must carry one that reconciles with the
    member panels — their total ``n``, their means (:func:`_grade_pooled_mean`), their
    ``n_nonoverlap`` counts (``member_windows``) and the mass it attributes to them
    (:func:`_grade_member_share`) — with the bar clock (``closable`` per member, ``windows``) and
    with the episode panel over the same pool, whose ``n_episodes`` the pooled greedy count bounds
    (:func:`_too_many_episodes`). A conjunction cell carrying one refuses."""
    if mode == "conjunction" and "pooled" in cell:
        # The runner writes `pooled` in basket mode only — absent, not null, on a conjunction cell —
        # so this is a restamped basket, the one-field tamper ``evidence_complete`` refuses beside
        # cross_mean, and no honest summary carries one.
        unmet.append(
            "cell carries a pooled panel under a conjunction stamp — the "
            "runner writes pooled only in basket mode (absent, not null, on conjunction "
            "cells), so a conjunction-stamped summary carrying one is a restamped basket; "
            "drifted input"
        )
    if mode == "basket":
        pooled = cell.get("pooled")
        if not isinstance(pooled, dict):
            unmet.append(
                f"cell lacks a pooled panel ({type(pooled).__name__}) — basket cells are "
                "graded on the pooled cross-target block, so a basket cell without one "
                "carries no gradable evidence; drifted input"
            )
        else:
            by_tgt = cell_panel(cell, "by_target")
            p_n = as_int(pooled.get("n"))
            p_nonoverlap = as_int(pooled.get("n_nonoverlap"))
            observed["pooled"] = {"n": p_n, "n_nonoverlap": p_nonoverlap}
            if not is_count(p_n):
                unmet.append("pooled.n is not a count — drifted input")
            else:
                if n_total_readable and p_n != by_target_n_total:
                    unmet.append(
                        f"pooled.n={p_n} != the per-target total {by_target_n_total} — the "
                        "pooled panel and the member panels describe different pools; drifted "
                        "input"
                    )
                if closable is not None and targets and p_n > closable * len(targets):
                    unmet.append(
                        f"pooled.n={p_n} exceeds len(targets) × {closable} = "
                        f"{closable * len(targets)}, the most observations of the cell's horizon "
                        "that close inside the index across the members — each fires at most "
                        "once per bar; drifted input"
                    )
                _grade_top_share(pooled, p_n, "pooled", unmet)
                _grade_mean_range(pooled, "pooled", unmet)
                if n_total_readable:
                    _grade_pooled_mean(pooled, by_tgt, by_target_n, cross_mean, unmet)
            if not is_count(p_nonoverlap):
                unmet.append("pooled.n_nonoverlap is not a count — drifted input")
            else:
                if is_count(p_n) and p_nonoverlap > p_n:
                    unmet.append(
                        f"pooled.n_nonoverlap={p_nonoverlap} exceeds pooled.n={p_n} — "
                        "non-overlapping windows cannot outnumber observations; drifted input"
                    )
                if windows is not None and p_nonoverlap > windows:
                    unmet.append(
                        f"pooled.n_nonoverlap={p_nonoverlap} exceeds {windows}, the most "
                        "non-overlapping "
                        "windows of the cell's horizon that close inside the index — the greedy "
                        "count collapses same-bar cross-member firings, so the bar clock bounds "
                        "it; drifted input"
                    )
                # Greedy earliest-start on equal windows is the largest disjoint set, so the
                # pooled count lies between the members': a member's disjoint windows are a
                # disjoint selection of the pool's, and a disjoint pooled selection splits into
                # disjoint selections within its members.
                if member_windows and p_nonoverlap < max(member_windows):
                    unmet.append(
                        f"pooled.n_nonoverlap={p_nonoverlap} is below {max(member_windows)}, the "
                        "largest "
                        "member's own count — a member's disjoint windows are a disjoint "
                        "selection of the pool's; drifted input"
                    )
                if member_windows and p_nonoverlap > sum(member_windows):
                    unmet.append(
                        f"pooled.n_nonoverlap={p_nonoverlap} exceeds {sum(member_windows)}, the "
                        "members' "
                        "total — a disjoint pooled selection splits into disjoint selections "
                        "within its members, and the greedy count on equal windows is the "
                        "largest; drifted input"
                    )
                if n_episodes is not None and n_episodes > p_nonoverlap:
                    what = "pooled.n_nonoverlap, the greedy count over its pool"
                    unmet.append(_too_many_episodes(n_episodes, p_nonoverlap, what))
            member_share = pooled.get("member_share")
            if isinstance(member_share, dict):
                _grade_member_share(member_share, targets, by_tgt, by_target_n, unmet)


def _grade_member_share(
    member_share: dict[str, object],
    targets: list[str] | None,
    by_tgt: dict[str, object],
    by_target_n: dict[str, int | None],
    unmet: list[str],
) -> None:
    """``pooled.member_share`` reconciled, so the ceiling never grades a one-name read its own
    decomposition contradicts: ``by_target`` is string-keyed over the targets exactly and, where
    ``max_member_share_abs`` is a share, every member's is one, their maximum EQUALS it (the runner
    writes ``max(by_target.values())``), they sum to 1 within :data:`_SHARE_SUM_TOLERANCE` and a
    member whose panel shows no |return| mass (:func:`_massless`) holds exactly 0.0. A missing panel
    or a null maximum (a pool with no mass) is ``concentration``'s to refuse."""
    shares = str_keyed(member_share.get("by_target"))
    if shares is None:
        unmet.append(
            "pooled.member_share.by_target is not a string-keyed dict — the decomposition the "
            "one-name read is taken from is missing; drifted input"
        )
        return
    if targets is not None and set(shares) != set(targets):
        unmet.append(target_set_mismatch("pooled.member_share.by_target", shares, targets))
        return
    top = as_share(member_share.get("max_member_share_abs"))
    if top is None:
        return
    readable = [v for v in map(as_share, shares.values()) if v is not None]
    if not readable or len(readable) != len(shares):
        unmet.append(
            f"pooled.member_share.by_target holds a value that is no share in [0,1] beside "
            f"max_member_share_abs={top} — drifted input"
        )
        return
    if max(readable) != top:
        unmet.append(
            f"pooled.member_share.max_member_share_abs={top} is not the largest by_target share "
            f"({max(readable)}) — the one-name read and its decomposition disagree; drifted input"
        )
    if abs(math.fsum(readable) - 1.0) > _SHARE_SUM_TOLERANCE:
        unmet.append(
            f"pooled.member_share.by_target shares sum to {math.fsum(readable)} — the "
            "decomposition does not conserve the pool's mass (each share is one rounded quotient "
            "of exact masses, so they sum to 1 within rounding); drifted input"
        )
    hollow = sorted(
        t
        for t, v in shares.items()
        if as_share(v) != 0 and _massless(as_dict(by_tgt.get(t)), by_target_n.get(t))
    )
    if hollow:
        unmet.append(
            f"pooled.member_share.by_target gives |return| mass to {hollow}, member(s) holding "
            "none — no closed row (by_target.n == 0) or every row 0 (worst_ret == best_ret == "
            "0); drifted input"
        )


def _massless(panel: dict[str, object], n: int | None) -> bool:
    """Whether a member's panel shows it holds no |return| mass: it closed no row, or its worst
    and best rows are both 0, so every row is. A zero mean alone shows nothing — opposite rows
    cancel in it and still carry mass."""
    return n == 0 or (
        as_number(panel.get("worst_ret")) == 0 and as_number(panel.get("best_ret")) == 0
    )


def _check_cell_evidence(cell: object, s: Mapping[str, object], t: Thresholds) -> CheckResult:
    """``cell_evidence``: the cell carries the panels its own checks grade, and they agree.

    One ``unmet`` list, appended in this order (the order is emitted text —
    :func:`check_detail`): the entry's shape — ``params`` naming a countable horizon, a usable
    target list, a readable ``target_mode`` stamp (:func:`target_mode`), the three per-target panels
    keyed by the targets exactly — then the outcome ledger (:func:`_grade_outcome_ledger`), the
    per-target panels
    (:func:`_grade_by_target`), the decision ledger's geometry (:func:`_grade_decision_geometry`),
    the episode panel (:func:`_grade_episode_stats`) and the pooled panel (:func:`_grade_pooled`).
    Each section says why its inequalities hold; every one of them is stated in
    ``contract.CHECKLIST_CONTRACT["cell_checks"]["cell_evidence"]``."""
    run_bars = as_int(s.get("n_bars"))
    mode = target_mode(s)
    threshold = threshold_text(
        "every panel for every target, all reconciling", "cell_checks.cell_evidence"
    )
    unmet: list[str] = []
    by_target_n: dict[str, int | None] = {}
    observed: dict[str, object] = {
        "params": None,
        "by_target_n": by_target_n,
        "episode_stats_n": None,
    }
    if not isinstance(cell, dict):
        return CheckResult(
            name="cell_evidence",
            met=False,
            observed={"type": type(cell).__name__},
            threshold=threshold,
            detail=(
                f"cell entry is not a dict ({type(cell).__name__}) — the per-cell record is "
                "unreadable; drifted input"
            ),
        )
    params = cell.get("params")
    horizon: int | None = None
    if not isinstance(params, dict):
        unmet.append(
            f"params is not a dict ({type(params).__name__}) — the cell does not name the "
            "parameter assignment it measured; drifted input"
        )
    else:
        observed["params"] = params
        horizon = as_int(params.get("horizon"))
        if horizon is None or horizon < 1:
            unmet.append(
                f"params.horizon={params.get('horizon')!r} is not a count >= 1 — the cell does "
                "not name the window it measured; drifted input"
            )
            horizon = None
    # A firing at bar t enters at the next bar's open and closes `horizon` bars later, so an index
    # of n_bars anchors firings on bars 0 … n_bars − 2 and closes those on bars
    # 0 … n_bars − 2 − horizon: per target at most `closable` closed observations, whose greedy
    # non-overlapping windows sit `horizon` bars apart — at most `windows` of them — and at most
    # `openable` right-censored ones, the anchor bars n_bars − 1 − horizon … n_bars − 2.
    closable: int | None = None
    windows: int | None = None
    openable: int | None = None
    if run_bars is not None and horizon is not None:
        anchor_bars = run_bars - NEXT_OPEN_OFFSET
        closable = max(0, anchor_bars - horizon)
        windows = max(0, (anchor_bars - 1) // horizon)
        openable = anchor_bars - closable
    targets = target_list(s)
    tset = set(targets) if targets else None
    by_tgt, cov, dec = (
        cell_panel(cell, key) for key in ("by_target", "outcome_coverage", "decision_coverage")
    )
    if tset is None:
        unmet.append(no_target_list("the cell's panels cannot be verified against a target set"))
    if mode is None:
        unmet.append(
            "summary carries no readable target_mode stamp — whether this cell's evidence "
            "contract includes a pooled panel is undeterminable, so the cell cannot be "
            "verified against either rubric; drifted input"
        )
    for pname, raw, panel in (
        ("by_target", cell.get("by_target"), by_tgt),
        ("outcome_coverage", cell.get("outcome_coverage"), cov),
        ("decision_coverage", cell.get("decision_coverage"), dec),
    ):
        if not isinstance(raw, dict):
            unmet.append(
                f"cell lacks a {pname} panel ({type(raw).__name__}) — the cell's evidence is "
                "incomplete; drifted input"
            )
            continue
        if str_keyed(raw) is None:
            unmet.append(
                f"{pname} is keyed by a non-string target name — it indexes no target; "
                "drifted input"
            )
            continue
        if tset is not None and set(panel) != tset:
            unmet.append(target_set_mismatch(pname, panel, tset))
    readable_cov = _grade_outcome_ledger(cov, run_bars, closable, openable, unmet)
    by_target_n_total, readable_bt, member_windows = _grade_by_target(
        by_tgt, cov, closable, windows, by_target_n, unmet
    )
    n_total_readable = bool(cov) and bool(by_tgt) and readable_cov and readable_bt
    member_windows = member_windows if n_total_readable else None
    _grade_decision_geometry(dec, run_bars, unmet)
    n_episodes = _grade_episode_stats(
        cell, by_target_n_total, n_total_readable, windows, member_windows, observed, unmet
    )
    _grade_pooled(
        cell,
        mode,
        targets,
        closable,
        windows,
        by_target_n,
        by_target_n_total,
        n_total_readable,
        member_windows,
        n_episodes,
        s.get("benchmark") == "cross_mean",
        observed,
        unmet,
    )
    return CheckResult(
        name="cell_evidence",
        met=not unmet,
        observed=observed,
        threshold=threshold,
        detail=(
            check_detail(
                "the cell carries every panel for every target and they reconcile",
                unmet,
            )
        ),
    )


def _check_cell_outcome_coverage(
    cell: object, s: Mapping[str, object], t: Thresholds
) -> CheckResult:
    """``outcome_coverage``: the cell's per-target exit-reason ledger, where any ``no_outcome`` or
    ``no_benchmark`` observation refuses, ``open`` is allowed (``cell_evidence`` bounds its count)
    and a missing or uncountable ledger refuses. The rule and its reasons:
    ``contract.CHECKLIST_CONTRACT["cell_checks"]["outcome_coverage"]``."""
    threshold = threshold_text(
        "per target: exit_reasons.no_outcome == 0 and exit_reasons.no_benchmark == 0",
        "cell_checks.outcome_coverage",
    )
    targets = target_list(s)
    tset = set(targets) if targets else None
    cov = cell_panel(cell, "outcome_coverage")
    unmet: list[str] = []
    if tset is None:
        unmet.append(no_target_list("outcome coverage cannot be verified"))
    elif not cov:
        unmet.append(
            "cell lacks outcome_coverage — without the censoring ledger, deleted or unmeasured "
            "outcomes cannot be ruled out"
        )
    elif set(cov) != tset:
        unmet.append(target_set_mismatch("outcome_coverage", cov, tset))
    by_target: dict[str, dict[str, int | None]] = {}
    observed: dict[str, object] = {"by_target": by_target}
    for tgt in sorted(tset or set(cov)):
        entry = cov.get(tgt)
        entry = as_dict(entry)
        reasons = entry.get("exit_reasons")
        reasons = as_dict(reasons)
        by_target[tgt] = {k: as_int(reasons.get(k)) for k in EXIT_REASONS}
        ledger, bad = int_ledger(reasons)
        if ledger is None:
            unmet.append(f"{tgt}: uncountable or negative exit-reason counts {bad} — drifted input")
            continue
        if ledger["no_outcome"] > 0:
            unmet.append(
                f"{tgt}: {ledger['no_outcome']} no_outcome observation(s) — an unmeasured outcome "
                "inside a graded cell can hide adverse results (informative missingness); "
                "repair the outcome series"
            )
        if ledger["no_benchmark"] > 0:
            unmet.append(
                f"{tgt}: {ledger['no_benchmark']} no_benchmark observation(s) — a benchmark hole "
                "censors observations inside a graded cell; repair the benchmark series"
            )
    return CheckResult(
        name="outcome_coverage",
        met=not unmet,
        observed=observed,
        threshold=threshold,
        detail=(
            check_detail(
                "every observation is either fully measured or right-censored at the data end",
                unmet,
            )
        ),
    )


def _check_cell_decision_coverage(
    cell: object, s: Mapping[str, object], t: Thresholds
) -> CheckResult:
    """``decision_coverage``: the cell's per-target decision ledger, where any post-warmup undefined
    bar refuses. ``n_bars`` is pure geometry (the joined index length), so ``n_undefined <= n_bars``
    is verifiable arithmetic no property of the data can bend. The ledger is keyed by COMBO
    upstream, so horizon siblings legitimately repeat the same counts — each cell is graded alone
    and nothing is summed across cells. The rule and its reasons:
    ``contract.CHECKLIST_CONTRACT["cell_checks"]["decision_coverage"]``."""
    threshold = threshold_text("per target: n_undefined == 0", "cell_checks.decision_coverage")
    targets = target_list(s)
    tset = set(targets) if targets else None
    dec = cell_panel(cell, "decision_coverage")
    unmet: list[str] = []
    if tset is None:
        unmet.append(no_target_list("decision coverage cannot be verified"))
    elif not dec:
        unmet.append(
            "cell lacks decision_coverage — without the undefined-decision ledger, firings "
            "suppressed by missing inputs cannot be ruled out"
        )
    elif set(dec) != tset:
        unmet.append(target_set_mismatch("decision_coverage", dec, tset))
    by_target: dict[str, dict[str, int | None]] = {}
    observed: dict[str, object] = {"by_target": by_target}
    for tgt in sorted(tset or set(dec)):
        entry = dec.get(tgt)
        entry = as_dict(entry)
        n_bars = as_int(entry.get("n_bars"))
        n_undef = as_int(entry.get("n_undefined"))
        by_target[tgt] = {"n_bars": n_bars, "n_undefined": n_undef}
        if not is_count(n_bars) or not is_count(n_undef):
            unmet.append(f"{tgt}: uncountable or negative decision-coverage counts — drifted input")
            continue
        if n_undef > n_bars:
            unmet.append(f"{tgt}: n_undefined={n_undef} exceeds n_bars={n_bars} — drifted input")
        elif n_undef > 0:
            unmet.append(
                f"{tgt}: {n_undef} undefined decision bar(s) of {n_bars} — a missing or "
                "undefined input (a data hole, x/0, an overflow, a zero-dispersion window) "
                "suppresses firings before any outcome ledger can see them, so adverse firings "
                "may have been deleted; repair the decision series or guard the operation"
            )
    return CheckResult(
        name="decision_coverage",
        met=not unmet,
        observed=observed,
        threshold=threshold,
        detail=(
            check_detail(
                "every decision bar is defined, so no firing was suppressed by a missing input",
                unmet,
            )
        ),
    )


def _support_threshold(t: Thresholds, panel: str | None) -> str:
    """``support``'s threshold: the three sealed floors, named for the panel the rubric reads them
    from — None where an unreadable ``target_mode`` stamp selects no rubric."""
    floors = f"n>={t.min_n} & n_nonoverlap>={t.min_n_nonoverlap} & mean_ret>0"
    return threshold_text(floors if panel is None else f"{panel}: {floors}", "cell_checks.support")


def _support_basket(cell: object, t: Thresholds) -> CheckResult:
    """The basket support rubric: the three sealed floors read from the POOLED panel."""
    threshold = _support_threshold(t, "pooled")
    pooled = cell.get("pooled") if isinstance(cell, dict) else None
    pooled = pooled if isinstance(pooled, dict) else None
    if pooled is None:
        return CheckResult(
            name="support",
            met=False,
            observed=None,
            threshold=threshold,
            detail=(
                "no usable pooled panel to check (pooled missing or not a dict) — "
                "basket "
                "support is a claim about the pool, and a cell without the pooled panel "
                "carries no gradable support"
            ),
        )
    observed, miss = _support_floors("pooled", pooled, t)
    p_observed = {"pooled": observed}
    p_unmet = [] if miss is None else [miss]
    return CheckResult(
        name="support",
        met=not p_unmet,
        observed=p_observed,
        threshold=threshold,
        detail=(check_detail("the pooled panel carries readable support", p_unmet)),
    )


def _support_floors(
    label: str, panel: dict[str, object], t: Thresholds
) -> tuple[dict[str, int | float | None], str | None]:
    """One panel's support read — its ``{n, n_nonoverlap, mean_ret}`` and the first of the three
    sealed floors it misses (labelled), or None: the same floors for a pool and a target."""
    n, n_nonoverlap = as_int(panel.get("n")), as_int(panel.get("n_nonoverlap"))
    mean_ret = as_number(panel.get("mean_ret"))
    observed: dict[str, int | float | None] = {
        "n": n,
        "n_nonoverlap": n_nonoverlap,
        "mean_ret": mean_ret,
    }
    if n is None or n < t.min_n:
        return observed, f"{label}: n={n} (<{t.min_n} observations)"
    if n_nonoverlap is None or n_nonoverlap < t.min_n_nonoverlap:
        return observed, (
            f"{label}: n_nonoverlap={n_nonoverlap} (<{t.min_n_nonoverlap} non-overlapping "
            "observations)"
        )
    if mean_ret is None or mean_ret <= 0:
        return observed, f"{label}: mean_ret={mean_ret} (<=0 or missing)"
    return observed, None


def _support_conjunction(cell: object, s: Mapping[str, object], t: Thresholds) -> CheckResult:
    """The conjunction support rubric: the same floors per target, the weakest deciding."""
    threshold = _support_threshold(t, "per target")
    by_tgt = cell_panel(cell, "by_target")
    if not by_tgt:
        return CheckResult(
            name="support",
            met=False,
            observed=None,
            threshold=threshold,
            detail=(
                "no usable per-target panel to check (by_target missing, empty, or keyed "
                "by a "
                "non-string target name)"
            ),
        )
    unmet: list[str] = []
    observed: dict[str, dict[str, int | float | None]] = {}
    # The TARGETS decide the loop, not the panel that happens to be present: keyed on ``by_target``,
    # a target dropped from the panel would go ungraded under an affirmative detail. Here it reads
    # as an absent entry and goes unmet on an uncountable ``n`` — a deletion can only ever refuse.
    for tgt in sorted(target_list(s) or by_tgt):
        observed[tgt], miss = _support_floors(tgt, as_dict(by_tgt.get(tgt)), t)
        if miss is not None:
            unmet.append(miss)
    return CheckResult(
        name="support",
        met=not unmet,
        observed=observed,
        threshold=threshold,
        detail=check_detail("every target carries readable support", unmet),
    )


def _check_cell_support(cell: object, s: Mapping[str, object], t: Thresholds) -> CheckResult:
    """``support``: the three sealed floors (``min_n``, ``min_n_nonoverlap``, ``mean_ret > 0``)
    under the rubric the ``target_mode`` stamp selects — per target (:func:`_support_conjunction`)
    or on the pooled panel (:func:`_support_basket`); an unreadable stamp refuses
    (:func:`target_mode`). The rule, and why it reads no t-statistic or p-value and certifies no
    positive expected return: ``contract.CHECKLIST_CONTRACT`` (``["cell_checks"]["support"]``,
    ``["claim"]``)."""
    mode = target_mode(s)
    if mode is None:
        return CheckResult(
            name="support",
            met=False,
            observed=None,
            threshold=_support_threshold(t, None),
            detail=(
                f"target_mode stamp missing or unreadable ({s.get('target_mode')!r}) — "
                f"which "
                "support rubric applies is undeterminable, and grading under an assumed "
                "mode "
                "would be the stamp-stripping bypass; drifted input"
            ),
        )
    if mode == "basket":
        return _support_basket(cell, t)
    return _support_conjunction(cell, s, t)


def _grade_episode_ceiling(
    cell: object, s: Mapping[str, object], max_conc: float, unmet: list[str]
) -> float | None:
    """The merged episode ceiling both rubrics share: an incommensurable pool
    (:func:`incommensurable_pool`) refuses it outright — in basket mode too, as defense in depth
    beside ``evidence_complete``'s refusal of basket+diff — otherwise the cell's
    ``episode_stats.max_episode_share_abs`` must be readable and at most ``max_conc``. Returns the
    share read (None when refused or unreadable)."""
    incommensurable, reason = incommensurable_pool(s)
    if incommensurable:
        unmet.append(reason)
        return None
    ep = as_dict(cell.get("episode_stats") if isinstance(cell, dict) else None)
    episode_share = as_share(ep.get("max_episode_share_abs"))
    if episode_share is None:
        unmet.append(
            "episode_stats.max_episode_share_abs missing or out of [0,1] — cross-target "
            "episode concentration cannot be certified"
        )
    elif episode_share > max_conc:
        unmet.append(
            f"max_episode_share_abs={episode_share:.2f} — one merged episode carries the mass"
        )
    return episode_share


def _concentration_basket(cell: object, s: Mapping[str, object], max_conc: float) -> CheckResult:
    """The basket concentration rubric: the pooled top-share read replaces the per-target
    layer, the member-mass ceiling joins it (the one-name-basket detector), and the
    episode ceiling stays."""
    p_unmet: list[str] = []
    p_observed: dict[str, float | None] = {
        "pooled_top_share_abs": None,
        "max_member_share_abs": None,
        "max_episode_share_abs": None,
    }
    pooled = cell.get("pooled") if isinstance(cell, dict) else None
    pooled = as_dict(pooled)
    conc = pooled.get("concentration")
    conc = as_dict(conc)
    share_p = as_share(conc.get("top_share_abs"))
    p_observed["pooled_top_share_abs"] = share_p
    if share_p is None:
        p_unmet.append(
            "pooled concentration missing or out of [0,1] — the basket's one-episode "
            "detector cannot be certified"
        )
    elif share_p > max_conc:
        p_unmet.append(f"pooled top_share_abs={share_p:.2f} — the basket's edge is one episode")
    ms = pooled.get("member_share")
    ms = as_dict(ms)
    m_share = as_share(ms.get("max_member_share_abs"))
    p_observed["max_member_share_abs"] = m_share
    if m_share is None:
        p_unmet.append("member-mass decomposition missing — a one-name basket cannot be ruled out")
    elif m_share > max_conc:
        p_unmet.append(
            f"max_member_share_abs={m_share:.2f} — one member carries the basket's mass; "
            "the basket claim is mostly one name"
        )
    p_observed["max_episode_share_abs"] = _grade_episode_ceiling(cell, s, max_conc, p_unmet)
    return CheckResult(
        name="concentration",
        met=not p_unmet,
        observed=p_observed,
        threshold=max_conc,
        detail=(
            check_detail(
                "return mass spread across observations, members, and episodes",
                p_unmet,
                suffix="; widen universe/history",
            )
        ),
    )


def _concentration_conjunction(
    cell: object, s: Mapping[str, object], max_conc: float
) -> CheckResult:
    """The conjunction concentration rubric, in two layers: every target's top-share read (a
    non-binding target cannot ride one whale event through the conjunction's claim) and the merged
    episode ceiling (a crisis smeared across rows AND targets is still one episode)."""
    unmet: list[str] = []
    by_target: dict[str, float | None] = {}
    observed: dict[str, object] = {"by_target": by_target, "max_episode_share_abs": None}
    by_tgt = cell_panel(cell, "by_target")
    if not by_tgt:
        unmet.append(
            "no usable per-target panel — per-target concentration cannot be certified "
            "(missing, empty, or keyed by a non-string target name)"
        )
    # The targets decide the loop, as in :func:`_support_conjunction`.
    for tgt in sorted(target_list(s) or by_tgt):
        st = by_tgt.get(tgt)
        st = as_dict(st)
        conc = st.get("concentration")
        conc = as_dict(conc)
        share_t = as_share(conc.get("top_share_abs"))
        by_target[tgt] = share_t
        if share_t is None:
            unmet.append(f"{tgt}: per-target concentration missing or out of [0,1]")
        elif share_t > max_conc:
            unmet.append(f"{tgt}: top_share_abs={share_t:.2f} — this target's edge is one episode")
    observed["max_episode_share_abs"] = _grade_episode_ceiling(cell, s, max_conc, unmet)
    return CheckResult(
        name="concentration",
        met=not unmet,
        observed=observed,
        threshold=max_conc,
        detail=(
            check_detail(
                "return mass spread across observations, targets, and episodes",
                unmet,
                suffix="; widen universe/history",
            )
        ),
    )


def _check_cell_concentration(cell: object, s: Mapping[str, object], t: Thresholds) -> CheckResult:
    """``concentration``: the one sealed ceiling (``max_concentration``) under the rubric the
    ``target_mode`` stamp selects (:func:`_concentration_conjunction`,
    :func:`_concentration_basket`); an unreadable stamp refuses (:func:`target_mode`). Any missing
    read refuses too: a cell without its detectors has not been checked for the failure mode that
    matters most on overlapping pools. The rule and its reasons:
    ``contract.CHECKLIST_CONTRACT["cell_checks"]["concentration"]``."""
    max_conc = float(t.max_concentration)
    mode = target_mode(s)
    if mode is None:
        return CheckResult(
            name="concentration",
            met=False,
            observed=None,
            threshold=max_conc,
            detail=(
                f"target_mode stamp missing or unreadable ({s.get('target_mode')!r}) — "
                f"whether "
                "the mass read is per-target (conjunction) or pooled (basket) is "
                "undeterminable; "
                "drifted input"
            ),
        )
    if mode == "basket":
        return _concentration_basket(cell, s, max_conc)
    return _concentration_conjunction(cell, s, max_conc)


CELL_CHECKS = (
    _check_cell_evidence,
    _check_cell_outcome_coverage,
    _check_cell_decision_coverage,  # the two fail-closed data-integrity ledgers sit together
    _check_cell_support,
    _check_cell_concentration,
)
