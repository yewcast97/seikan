"""Vectorized node evaluation: ``build_series`` / ``build_condition`` turn a scalar-param node
into its (rows × targets) channels — a Series its ``(value, init)`` frames, a Condition the
arrays of its THREE channels ``(value, init, defined)``. The parameter grid is expanded before a
node gets here (``dsl.schema.iter_param_assignments`` yields one scalarized entry tree per combo).

- ``value`` — the mechanical boolean (NaN operand → comparison False).
- ``init`` — the warmup latch (once a column first produces a finite value it stays
  initialized), so e.g. ``not <warming threshold>`` does not fire during warmup.
- ``defined`` — three-valued (Kleene) definedness: was the condition DECIDED on this bar, or is its
  truth unknown because an input was missing? A comparison is decided only where both operands are
  finite; ``and``/``or`` recover a decision from a decisive child (F∧U = F, T∨U = T); ``not`` passes
  definedness through (¬U = U).

A condition's firing mask is ``value & init & defined`` (:func:`firing_mask`).

Warmup is **vacuously defined** (``~init ⇒ defined``) — it is no data hole — so ``init & ~defined``
isolates exactly the post-warmup in-data holes. That mask is what the runner's ``decision_coverage``
ledger counts and the checklist refuses: without it a missing decision input would silently become
"no firing" (and ``not`` over a hole silently a FIRING), so deleting adverse inputs could improve a
result unseen. Nor can a still-warming ``or`` branch mark a live bar undefined: ``or``'s init is
any-child, so without this an ordinary multi-branch thesis with staggered warmups would refuse on
its own warmup.

Warmup also contributes **no truth value**: ``~init ⇒ ~value`` at every node, so a still-warming
branch can neither fire an ``or`` its live sibling initialized nor absorb that ``or`` over a live
sibling's hole. Every condition node ends in :func:`_channels`, which holds both invariants.

Because ``or`` initializes on ANY branch (a staggered-warmup disjunction fires from its live branch
— T∨U = T), its False during a branch's warmup is no decision, not a decided False, and negation has
no absorbing element (¬U = U): ``not`` — and ``mask``, its numeric spelling — is initialized only
where EVERY condition under its operand is past warmup (:func:`fully_initialized`). The ``or``'s
True there IS decided and fires, yet ``mask`` stays warmup (NaN) until every branch is live too: a
series carrying only the decided Trues would hand every NaN-skipping reader (an ``ema``, an
expanding aggregate, a cross-section) a value-selected history.

A Series latches where it is built, and each latch states its own rule, the arms that initialize one
with no value yet included: a data leaf on its first finite value; a Series computed from other
Series only where its inputs are initialized (:func:`_derived_latch`), on the bars it reads them
(:func:`_lagged`, :func:`_derived_latch_at`); one that carries state across bars has no value past a
hole in its input (:func:`_transform`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd

from seikan.data.market_data import MarketData, align_feed
from seikan.dsl.schema import (
    EMA,
    AndCondition,
    BarsSinceEvent,
    BarsSinceExtremum,
    BinaryOp,
    Calendar,
    CalendarField,
    Change,
    Condition,
    Constant,
    CrossAgg,
    CrossDemean,
    CrossRank,
    DaysSince,
    Drawdown,
    EventAgg,
    EventValue,
    External,
    Field,
    FirstTrueCondition,
    LagCondition,
    Mask,
    Native,
    NotCondition,
    OrCondition,
    Percentile,
    RollingAgg,
    RollingCondition,
    RollingCorr,
    Runup,
    Series,
    Shift,
    ThresholdCondition,
    UnaryOp,
    ZScore,
    iter_child_conditions,
    iter_child_series,
)
from seikan.evaluation import kernels
from seikan.evaluation import transforms as xf

_OPS = {
    "<": np.less,
    "<=": np.less_equal,
    ">": np.greater,
    ">=": np.greater_equal,
    "==": np.equal,
    "!=": np.not_equal,
}
_ARITH = {
    "+": np.add,
    "-": np.subtract,
    "*": np.multiply,
    "/": np.divide,
    "min": np.minimum,
    "max": np.maximum,
}


# ---- vectorized evaluation -------------------------------------------------


def _df(arr: np.ndarray, md: MarketData) -> pd.DataFrame:
    return pd.DataFrame(arr, index=md.index, columns=md.targets)


#: A Condition as arrays (rows × targets): its value, its warmup latch, and where it is defined.
type _ValueInitDefined = tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.bool_]]


def _channels(
    value: npt.NDArray[np.bool_], init: npt.NDArray[np.bool_], defined: npt.NDArray[np.bool_]
) -> _ValueInitDefined:
    """A condition's three channels under the two warmup invariants of the module docstring, ``~init
    ⇒ ~value`` and ``~init ⇒ defined`` (:func:`_vacuous`) — the one return shape EVERY condition
    node ends in. Without the first a warming node's mechanical value leaks wherever a sibling
    initializes the parent: ``not <warming>`` (``~False``) or a warming ``rolling(any)``.
    """
    return value & init, init, _vacuous(defined, init)


def _kleene_reduce(parts: list[_ValueInitDefined], *, conjunction: bool) -> _ValueInitDefined:
    """The Kleene three-valued reduction ``and``/``or`` share — ``conjunction`` names which dual.

    ``value``/``init`` reduce under the connective itself; ``defined`` is decided where every child
    is, OR where any child is decided at the connective's ABSORBING element (F for ∧, T for ∨),
    whatever the unknown children would have said."""
    vals = [p[0] for p in parts]
    inits = [p[1] for p in parts]
    defs = [p[2] for p in parts]
    connective = np.logical_and if conjunction else np.logical_or
    value = connective.reduce(vals)
    init = connective.reduce(inits)
    absorbed = [d & ~v if conjunction else d & v for d, v in zip(defs, vals, strict=True)]
    defined = np.logical_and.reduce(defs) | np.logical_or.reduce(absorbed)
    return value, init, defined


def _window_counts(flags: npt.NDArray[np.bool_], window: int) -> npt.NDArray[np.int64]:
    """How many of the trailing ``window`` bars are True, per column — and 0 on a bar with fewer
    than ``window`` bars behind it, so no read of the count (``== window``, ``> 0``, ``>=
    min_count``) holds on a window that is not whole. Integer cumulative sums: exact for any
    window, one pass whatever its length."""
    n = flags.shape[0]
    counts = np.zeros(flags.shape, dtype=np.int64)
    if window <= n:
        total = np.cumsum(flags, axis=0, dtype=np.int64)
        counts[window - 1 :] = total[window - 1 :]
        counts[window:] -= total[: n - window]
    return counts


def _rolling_full_window(mask: npt.NDArray[np.bool_], window: int) -> npt.NDArray[np.bool_]:
    """True where EVERY bar of the trailing ``window`` is True — the rolling-all read the
    Rolling case applies to its inner condition's value, init and defined channels alike."""
    full: npt.NDArray[np.bool_] = _window_counts(mask, window) == window
    return full


def _latch_mask(flags: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """The latch: once a column's flag first turns True it stays True."""
    return np.maximum.accumulate(flags.astype(np.int8), axis=0).astype(bool)


def _latch(values: np.ndarray) -> npt.NDArray[np.bool_]:
    """The warmup latch: once a column first produces a finite value it stays initialized.

    ``isfinite``: the kernels sanitize their outputs to finite or NaN, so this is defense-in-depth
    — a ±inf that slipped through must read as warmup/hole, never latch the column initialized."""
    return _latch_mask(np.isfinite(values))


def _pending(value: npt.ArrayLike, init: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """Where an input is initialized and has produced no finite value SINCE its init — the
    pending arm of the derived latches. A value carried before the init counts for nothing: it
    is no value of the input's own (a ``cross_agg`` broadcast into a warming member, snapshotted
    by an ``event_value`` whose latest event later turns unknown)."""
    i = np.asarray(init, dtype=bool)
    return i & ~_latch_mask(np.isfinite(np.asarray(value, dtype=float)) & i)


def _derived_latch(
    arr: np.ndarray, *inputs: tuple[npt.ArrayLike, npt.ArrayLike]
) -> npt.NDArray[np.bool_]:
    """The warmup latch of a Series computed FROM other Series (each input a ``(value, init)``
    pair): it initializes at its first finite value on a bar where every input is itself
    initialized — or on a bar where every input is initialized and one of them has produced no
    value since its own init (:func:`_pending`).

    For an input whose init is its own finiteness latch (every data leaf and everything built
    from them) this IS ``_latch(arr)`` — a causal transform cannot produce a finite value before
    its inputs have one, and such an input is never initialized without one. The first arm
    differs only where an input carries values before its own init — a ``cross_agg``
    broadcasting the group's breadth into a member whose own input has not started — and there
    it keeps the derived series in warmup instead of latching on that value (which would fire
    the member before its own data begins). The second arm covers the converse, an input
    initialized with no value yet: an event node whose latest event became unknown before its
    first event, a mask whose condition is undefined on its first live bar. Its direct readers
    ledger that stretch as a hole; a series computed from it must too, rather than absorb it as
    its own warmup (where a domain NaN would delete firings with no ledger entry)."""
    all_init = np.ones(np.shape(arr), dtype=bool)
    pending = np.zeros(np.shape(arr), dtype=bool)
    for value, init in inputs:
        all_init = all_init & np.asarray(init, dtype=bool)
        pending = pending | _pending(value, init)
    return _latch_mask(np.isfinite(arr) & all_init) | _latch_mask(all_init & pending)


def _latest_event(
    event: Condition, md: MarketData
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """``(s_idx, known)`` of an event condition: the latest bar ``≤ t`` it fired (its firing
    mask, ``value & init & defined``), −1 before its first event or while a hole left it
    unknown, and whether it is known — one linear kernel pass over the condition's
    memoized channels."""
    cv, ci, cd_ = build_condition(event, md)
    out: tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]] = kernels.latest_event_apply(
        cv & ci & cd_, cd_
    )
    return out


def _derived_latch_at(
    arr: np.ndarray,
    s_idx: npt.NDArray[np.int64],
    unknown: npt.NDArray[np.bool_],
    value: pd.DataFrame,
    init: pd.DataFrame,
) -> npt.NDArray[np.bool_]:
    """:func:`_derived_latch` for a node whose value at ``t`` reads its input FROM the event bar
    ``s(t)`` on — ``event_value``'s snapshot ``x[s]``, ``event_agg``'s run ``x[s .. t]``: the
    input's init and pending arm are read AT ``s(t)``, so the node initializes at its first
    finite value whose event bar found the input initialized, or where the input was initialized
    there with no value since its init (:func:`_pending`). Init latches never turn back off, so
    an input initialized at ``s`` is initialized over the whole run.

    Read at ``t`` instead, a snapshot taken during the input's warmup would become usable the
    moment the input initialized, with no new event — a late member firing from its first own bar
    off a ``cross_agg`` broadcast read before it. For an input whose init is its own finiteness
    latch this IS :func:`_derived_latch` (a finite value read at ``s`` means the input was
    initialized there).

    Where ``unknown`` (E initialized, its latest event unknown after a hole) there is no event bar
    to read, so the input's init is read at ``t``: initialized there, some reading of the hole
    found it initialized at the hidden event, and the bar is a hole; still warming, it is warming
    under every reading, and the member stays in warmup."""
    at = s_idx >= 0
    s = np.maximum(s_idx, 0)
    i = init.to_numpy(dtype=bool)
    init_s = np.take_along_axis(i, s, axis=0) & at
    pending_s = np.take_along_axis(_pending(value, init), s, axis=0) & at
    return _latch_mask(np.isfinite(arr) & init_s) | _latch_mask(pending_s | (unknown & i))


def _lagged(mask: npt.NDArray[np.bool_], periods: int, fill: bool = False) -> npt.NDArray[np.bool_]:
    """``mask`` read ``periods`` bars back, ``fill`` on the leading bars that have no such bar.
    An input's init read through a lag (``shift``, ``change``) is initialized only once the bar
    it reads was: reading the current bar alone would latch on a still-warming input's value
    and turn the input's next warmup bar into a ledgered hole."""
    out = np.full(mask.shape, fill, dtype=bool)
    if periods < mask.shape[0]:
        out[periods:] = mask[: mask.shape[0] - periods]
    return out


def _carries_state(node: Series) -> bool:
    """Whether a single-input transform's value reads EVERY input bar since the input's init — a
    recursion (``ema`` below decay 1, the EW ``zscore``) or an expanding extremum
    (``rolling_agg``, ``drawdown``, ``runup``, ``bars_since_extremum`` with ``window`` omitted) —
    rather than a trailing window or a lag. An ``ema`` at decay 1 (``alpha = 1``, ``window = 1``)
    is its input itself (``kernels.ema_1d``), hole for hole."""
    match node:
        case EMA(window=w, alpha=a):
            return kernels.ema_params(xf.scalar(w), xf.scalar(a))[0] < 1.0
        case ZScore(mean_type=mean_type):
            return mean_type == "ema"
        case (
            RollingAgg(window=w)
            | Drawdown(window=w)
            | Runup(window=w)
            | BarsSinceExtremum(window=w)
        ):
            return w is None
        case _:
            return False


#: A Series as arrays: its values and its warmup latch.
type _ValueInit = tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]


def _transform(
    node: Series, value: npt.NDArray[np.float64], init: npt.NDArray[np.bool_]
) -> _ValueInit:
    """``(value, init)`` of a single-input time transform from its input's channels — the one
    rule the bar clock and a feed's native print clock (:func:`_eval_native`) share.

    A trailing window only reads bars at or after the one it latches on (:func:`_derived_latch`); a
    LAGGED read (``shift``, ``change``) reaches back past it, so it is initialized once the bar it
    reads was (:func:`_lagged`).

    A transform that carries state (:func:`_carries_state`) has no value from its input's first
    post-init hole on. Its kernel skips a NaN bar — that is its warmup rule — so carried across a
    hole its state (a peak the hidden bar may have exceeded, a mean it would have moved) would read
    as decided on every later bar, and a domain NaN is no raw leaf's hole for ``sources`` to count.
    So from that bar on it is NaN and initialized: undefined to a threshold (``decision_coverage``),
    a hole to a series computed from it — or, where the hole came before its first value, an input
    with no value since its init (:func:`_pending`).

    Two readings stay as they are: a reader still in its own warmup when its input dies warms on, a
    windowed reader's warmup over a hole made permanent (``rolling_agg(ema(log(z), 5), 20, "max")``
    never initializes over a hole after the ``ema``'s first value and before its own), and a
    ``cross_agg`` broadcast still reaches a member it no longer reduces over (``cross_breadth``'s
    ``k`` records it)."""
    arr = xf.transform_values(node, value)
    if isinstance(node, (Shift, Change)):
        lag = xf.scalar(node.periods)
        return arr, _derived_latch(arr, (kernels.shift_apply(value, lag), _lagged(init, lag)))
    if not _carries_state(node):
        return arr, _derived_latch(arr, (value, init))
    dead = _latch_mask(init & ~np.isfinite(value))
    arr = np.where(dead, np.nan, arr)
    return arr, _derived_latch(arr, (value, init)) | dead


def _combine(node: RollingCorr | BinaryOp, left: _ValueInit, right: _ValueInit) -> _ValueInit:
    """``(value, init)`` of a two-input node from its inputs' (rows × columns) channels — like
    :func:`_transform`, the one rule the bar clock and a feed's native print clock share.

    EVERY ``binary_op`` sanitizes, not just ``/`` (x/0 → inf, 0/0 → nan): finite operands can
    overflow ``+``/``-``/``*`` to ±inf too, and an inf that survived here would latch warmup and
    pass a threshold as a decided True — an overflow must never fire."""
    (a, ai), (b, bi) = left, right
    if isinstance(node, RollingCorr):
        arr = kernels.rolling_corr_apply(a, b, xf.scalar(node.window))
    else:
        with np.errstate(all="ignore"):
            arr = _ARITH[node.op](a, b)
        arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr, _derived_latch(arr, (a, ai), (b, bi))


def _all_true(md: MarketData) -> npt.NDArray[np.bool_]:
    return np.ones((len(md.index), len(md.targets)), dtype=bool)


def _vacuous(defined: npt.NDArray[np.bool_], init: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Warmup is vacuously DEFINED — it is no data hole. Applied at EVERY condition node so the
    invariant ``~init ⇒ defined`` holds throughout the tree (the module docstring says what depends
    on it)."""
    return defined | ~init


def _calendar_values(md: MarketData, field: CalendarField) -> npt.NDArray[np.float64]:
    """Calendar attribute of each bar's timestamp as a float (rows × targets) array. Calendar-day
    arithmetic only — every field is knowable at the bar itself (no session look-ahead)."""
    idx = md.index
    if field == "month":
        col = idx.month
    elif field == "day_of_week":
        col = idx.dayofweek  # 0 = Monday .. 6 = Sunday
    elif field == "day_of_month":
        col = idx.day
    elif field == "days_to_month_end":
        col = idx.days_in_month - idx.day  # calendar days remaining; 0 = last calendar day
    elif field == "hour":
        col = idx.hour  # the timestamp as given — not a bar's open or close
    else:
        col = idx.minute
    return np.repeat(np.asarray(col, dtype=float).reshape(-1, 1), len(md.targets), axis=1)


def _eval_native(expr: Series, prints: npt.NDArray[np.float64]) -> _ValueInit:
    """``(value, init)`` of a ``native`` node's ``expr`` over ONE feed's native print sequence
    (1-D, in print order) — the same kernels and latches the bar-clock path applies, to prints
    instead of bars: the feed leaf latches on its first finite print, a constant is always
    initialized, and every node computed from others initializes as it does on the bar clock.
    ``Native`` validation already confined ``expr`` to the feed leaf, constants, the single-input
    time transforms, ``binary_op`` and ``rolling_corr``; the wildcard is the backstop."""
    match expr:
        case External():
            return prints, _latch(prints)
        case Constant(value=val):
            n = prints.shape[0]
            return np.full(n, float(xf.scalar(val))), np.ones(n, dtype=bool)
        case (
            EMA()
            | ZScore()
            | Percentile()
            | RollingAgg()
            | Drawdown()
            | Runup()
            | BarsSinceExtremum()
            | Change()
            | Shift()
            | UnaryOp()
        ):
            return _transform(expr, *_eval_native(expr.input, prints))
        case RollingCorr(left=lhs, right=rhs) | BinaryOp(left=lhs, right=rhs):
            a, ai = _eval_native(lhs, prints)
            b, bi = _eval_native(rhs, prints)
            # The prints as one column: the kernels take (rows × columns) on both clocks.
            arr, init = _combine(expr, (a[:, None], ai[:, None]), (b[:, None], bi[:, None]))
            return arr[:, 0], init[:, 0]
        case _:
            raise TypeError(f"not evaluable on a feed's native clock: {expr!r}")


def _native_column(expr: Series, native: pd.Series, index: pd.DatetimeIndex) -> _ValueInit:
    """``(value, init)`` of a ``native`` node over ONE feed's prints, aligned onto the bars with
    the ONE asof rule raw feeds use: usable at the first bar timestamped at-or-after the print's
    (post-lag) availability time. The init is the print clock's own (:func:`_eval_native`),
    aligned beside the value: a finite print that a later NaN print supersedes before any bar
    reads it still initialized the node, so the bars after it read a hole, never warmup."""
    out, init = _eval_native(expr, native.to_numpy(dtype=float))
    out = np.where(np.isfinite(out), out, np.nan)

    def align(a: np.ndarray) -> npt.NDArray[np.float64]:
        aligned: npt.NDArray[np.float64] = align_feed(
            pd.Series(a, index=native.index), index
        ).to_numpy(dtype=float)
        return aligned

    return align(out), align(init.astype(float)) == 1.0


def cross_population(
    node: CrossRank | CrossDemean | CrossAgg, md: MarketData
) -> npt.NDArray[np.bool_]:
    """The ONE membership definition of a cross node's population (rows × targets): every member,
    narrowed by ``where`` (eligible = its firing mask; a warming or decided-False member is out; ANY
    member post-warmup undefined voids the WHOLE bar — fail-closed) and by ``group`` (a member whose
    label is NaN or not yet initialized is out: a label series can carry a value before its own init
    — a ``cross_agg`` broadcast into a member whose own input has not started — and that value
    labels nobody yet). Input finiteness is NOT part of it: see :func:`cross_membership`."""
    pop = _all_true(md)
    if node.where is not None:
        v, i, d = build_condition(node.where, md)
        pop &= v & i & d
        voided: npt.NDArray[np.bool_] = np.any(i & ~d, axis=1, keepdims=True)
        pop &= ~voided
    if node.group is not None:
        gv, gi = build_series(node.group, md)
        pop &= np.isfinite(gv.to_numpy(dtype=float)) & gi.to_numpy(dtype=bool)
    return pop


def cross_membership(
    node: CrossRank | CrossDemean | CrossAgg, md: MarketData
) -> npt.NDArray[np.bool_]:
    """The ENTERING members of a cross node per bar — :func:`cross_population` with an input that is
    finite AND initialized: what the kernel sees before applying its floor (see
    :func:`cross_reduced`). A value an input carries before its own init (a ``cross_agg`` broadcast
    into a member whose own input has not started, or a series computed from one) is no observation
    of that member yet; entered, it would rank, demean and average its initialized siblings over a
    member still in warmup. For plain data the two coincide (its init is its finiteness latch)."""
    xv, xi = build_series(node.input, md)
    entering: npt.NDArray[np.bool_] = (
        cross_population(node, md) & np.isfinite(xv.to_numpy(dtype=float)) & xi.to_numpy(dtype=bool)
    )
    return entering


def cross_reduced(
    node: CrossRank | CrossDemean | CrossAgg, md: MarketData
) -> npt.NDArray[np.bool_]:
    """The members a cross node's kernel actually REDUCED over per bar — the ``k`` the runner's
    ``cross_breadth`` panel summarizes: the entering members (:func:`cross_membership`) of every
    population — the whole cross-section, or under ``group`` each label on its bar — whose
    reduction produced a value. Read off the node's own memoized output rather than re-modelling
    the kernels' guards, so it is exact by construction: a population that sat below the floor
    ``min_valid`` (per GROUP, ``kernels.cross_grouped_apply``) or whose reduction
    overflowed emitted nothing and adds nothing, however many members entered; one that emitted
    counts every member it entered with, even one whose own output overflowed (a demeaned value
    past the double range — the mean was still taken over it). A ``cross_agg`` broadcast into a
    population member whose own input is missing or still warming is a value it was not reduced
    over — hence the entering mask."""
    entering = cross_membership(node, md)
    emitted = entering & np.isfinite(build_series(node, md)[0].to_numpy(dtype=float))
    if node.group is None:
        whole: npt.NDArray[np.bool_] = entering & emitted.any(axis=1, keepdims=True)
        return whole
    labels = np.where(entering, build_series(node.group, md)[0].to_numpy(dtype=float), np.nan)
    ranks = kernels.row_group_ranks(labels)  # the kernel's own per-bar groups
    reduced: npt.NDArray[np.bool_] = np.zeros_like(entering)
    for j in range(int(ranks.max(initial=-1)) + 1):
        in_group = ranks == j
        reduced |= in_group & (in_group & emitted).any(axis=1, keepdims=True)
    return reduced


def build_series(node: Series, md: MarketData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(value, init)`` DataFrames (rows × targets) for a scalar-param Series node.

    Every build memoizes through ``md.series_memo`` (keyed by the node's canonical JSON), so a
    sweep grid that revisits the same sub-series across combos (e.g. a constant-threshold sweep
    that leaves the transforms unchanged) computes each only once — and, the memo riding the one
    materialized ``MarketData``, so do the event-study and listing paths of a single run. Returned
    frames — and the arrays derived from them via ``to_numpy`` — are treated as immutable by
    callers, which is what makes sharing them safe.
    """
    return _memoized(md.series_memo, node, lambda: _build_series(node, md))


def _memoized[R](memo: dict[str, R], node: Series | Condition, build: Callable[[], R]) -> R:
    """``memo``'s entry for ``node``, keyed by its canonical JSON — built once by ``build``."""
    key = node.model_dump_json()
    hit = memo.get(key)
    if hit is None:
        hit = memo[key] = build()
    return hit


def _build_series(node: Series, md: MarketData) -> tuple[pd.DataFrame, pd.DataFrame]:
    match node:
        # Data leaves latch like every transform: a LEADING NaN is warmup, a later one is an
        # in-data hole the condition layer must report as undefined. Initializing them
        # unconditionally would make a feed hole indistinguishable from a real value — and
        # `not <threshold over the hole>` would fire on missing data.
        case Field(column=col):
            arr = md.field(col).astype(float)
            return arr, _df(_latch(arr.to_numpy(dtype=float)), md)
        case Constant(value=val):
            # ``xf.scalar``: the grid was expanded before this tree was built, here and at every
            # other cast in this file.
            arr = np.full((len(md.index), len(md.targets)), float(xf.scalar(val)))
            return _df(arr, md), _df(_all_true(md), md)  # always finite
        case External(name=name):
            arr = md.external_values(name)
            return _df(arr, md), _df(_latch(arr), md)
        case Calendar(field=f):
            arr = _calendar_values(md, f)
            return _df(arr, md), _df(_all_true(md), md)
        case DaysSince(name=name):
            arr = md.days_since_values(name)
            return _df(arr, md), _df(_latch(arr), md)
        case CrossRank() | CrossDemean() | CrossAgg():
            # The population model (``dsl.nodes.CrossRank``): the kernel sees the input of the
            # ENTERING members alone (``cross_membership``), every other member masked to NaN, and
            # reduces within the group labels when given. With neither ``where`` nor ``group``, over
            # an input whose init is its finiteness latch, this is exactly the plain path.
            xv, xi = build_series(node.input, md)
            x = xv.to_numpy(dtype=float)
            pop = cross_population(node, md)
            xm = np.where(cross_membership(node, md), x, np.nan)
            labels = None
            group: tuple[pd.DataFrame, pd.DataFrame] | None = None
            if node.group is not None:
                group = build_series(node.group, md)
                labels = np.where(pop, group[0].to_numpy(dtype=float), np.nan)
            arr = xf.transform_values(node, xm, labels=labels)
            if isinstance(node, CrossAgg):
                # The aggregate broadcasts a finite value into EVERY member column wherever the
                # cross-section is thick enough — including a member whose own series has not yet
                # produced a value (a warming member INSIDE the population still sees the group's
                # breadth) — but it stops at the population boundary. Letting a warming column latch
                # ``init`` off the broadcast would FIRE a member before its own data begins (and
                # classify every such firing ``no_outcome``, hard-refusing the cell), so the warmup
                # latch also waits for the member's OWN input: a finite value on a bar where the
                # input is initialized (``_pending``'s rule). Neither alone is the member's own — an
                # init can precede the first value, and a value the init — and latched on either,
                # the member would fire off the broadcast where the hole-free run fires it nowhere.
                arr = np.where(pop, arr, np.nan)
                own = _latch_mask(np.isfinite(x) & xi.to_numpy(dtype=bool))
                return _df(arr, md), _df(_latch(arr) & own, md)
            # A rank or deviation is read off the member's label as well as its input, so the
            # label is a second input of the derived latch (``rolling_corr``'s pair): one with
            # no value since its init ledgers that stretch, as every reader of it does.
            inputs = [(xv, xi)] if group is None else [(xv, xi), group]
            return _df(arr, md), _df(_derived_latch(arr, *inputs), md)
        case (
            EMA()
            | ZScore()
            | Percentile()
            | RollingAgg()
            | Drawdown()
            | Runup()
            | BarsSinceExtremum()
            | Change()
            | Shift()
            | UnaryOp()
        ):
            cv, ci = build_series(node.input, md)
            arr, init = _transform(node, cv.to_numpy(dtype=float), ci.to_numpy(dtype=bool))
            return _df(arr, md), _df(init, md)
        case RollingCorr(left=lhs, right=rhs) | BinaryOp(left=lhs, right=rhs):
            av, ai = build_series(lhs, md)
            bv, bi = build_series(rhs, md)
            arr, init = _combine(
                node,
                (av.to_numpy(dtype=float), ai.to_numpy(dtype=bool)),
                (bv.to_numpy(dtype=float), bi.to_numpy(dtype=bool)),
            )
            return _df(arr, md), _df(init, md)
        # ---- the event family (channel rules; the kernels are in ``kernels``) ----
        # mask:              1.0 / 0.0 where C is decided with every branch live | NaN else;
        #                    init = full(C) — warmup until then, a hole after (ledger)
        # bars_since_event:  warmup / no event yet → NaN, not init | hole in E → NaN, init, until
        #                    the next event | 0 on the event bar | t − s after
        # event_value:       as above, a hole in E init only where x is; x[t] on the event bar (NaN
        #                    input there → NaN until the next event) | x[s] held after (later
        #                    holes in x irrelevant)
        # event_agg:         as above; x[t] on the event bar | agg over [s, t] after; any NaN in
        #                    the window poisons until the next event; overflow → NaN
        case Mask(condition=c):
            cv, _ci, cd_ = build_condition(c, md)
            # init AND values wait for C's FULLY-initialized mask, the guard ``not`` reads (the
            # module docstring: ``mask(C) == 0`` is ``not(C)`` spelled as a number). So the mask is
            # warmup until every branch is live, like any series that has not started: history reads
            # begin there and a cross-section thins the member meanwhile (the cross_breadth k
            # records it). A hole at C's first fully-initialized bar is ledgered rather than
            # absorbed as warmup, by every series computed from the mask too (``_derived_latch``).
            full = fully_initialized(c, md)
            arr = kernels.mask_apply(cv, cd_, full)
            return _df(arr, md), _df(full, md)
        case BarsSinceEvent() | EventValue() | EventAgg():
            ev = node.event
            cv, ci, cd_ = build_condition(ev, md)
            fired = cv & ci & cd_
            s_idx, known = _latest_event(ev, md)
            # The standard latch OR'd with "the latest event became unknown after warmup": a hole in
            # E BEFORE the first event (a domain NaN no raw-leaf panel sees) reads as a hole, never
            # as silent warmup — here and, by ``_derived_latch``'s second arm, in every series
            # computed from the node. A snapshot takes the arm only where its input is initialized
            # (``_derived_latch_at``).
            unknown = ci & ~known
            if isinstance(node, BarsSinceEvent):
                arr = kernels.bars_since_event_apply(s_idx)
                init = _latch(arr) | _latch_mask(unknown)
            else:
                xv, xi = build_series(node.input, md)
                x = xv.to_numpy(dtype=float)
                if isinstance(node, EventValue):
                    arr = kernels.event_value_apply(x, s_idx)
                else:
                    arr = kernels.event_agg_apply(fired, ci, cd_, x, node.agg)
                init = _derived_latch_at(arr, s_idx, unknown, xv, xi)
            return _df(arr, md), _df(init, md)
        case Native(name=name, expr=expr):
            # Evaluate on the feed's own prints, THEN align — a shared feed's result broadcasts
            # to every target, a per-target feed evaluates each member on its own print history.
            native = md.external_native(name)
            if isinstance(native, dict):
                columns = [_native_column(expr, native[t], md.index) for t in md.targets]
            else:
                columns = [_native_column(expr, native, md.index)] * len(md.targets)
            arr = np.column_stack([value for value, _ in columns])
            return _df(arr, md), _df(np.column_stack([init for _, init in columns]), md)
        case _:
            raise TypeError(f"unknown series node: {node!r}")


def build_condition(node: Condition, md: MarketData) -> _ValueInitDefined:
    """``(value, init, defined)`` of a Condition, as boolean arrays (rows × targets) — the module
    docstring says what each channel means.

    Memoized through ``md.condition_memo``, the Condition twin of :func:`build_series`'s memo:
    :func:`firing_mask` and :func:`undefined_mask` read one build back-to-back per combo on both
    compute paths. The arrays are the memo's own — read them, never write into them.
    """
    return _memoized(md.condition_memo, node, lambda: _build_condition(node, md))


def _build_condition(node: Condition, md: MarketData) -> _ValueInitDefined:
    match node:
        case ThresholdCondition(left=lhs, op=op, right=rhs):
            lv, li = build_series(lhs, md)
            rv, ri = build_series(rhs, md)
            a, b = lv.to_numpy(), rv.to_numpy()
            mask = np.isfinite(a) & np.isfinite(b)
            value = np.where(mask, _OPS[op](a, b), False)
            init = li.to_numpy() & ri.to_numpy()
            # The comparison is DECIDED only where both operands are finite — the one place
            # definedness is minted; every other node composes it.
            return _channels(value, init, mask)
        case AndCondition(conditions=cs):
            value, init, defined = _kleene_reduce(
                [build_condition(c, md) for c in cs], conjunction=True
            )
            return _channels(value, init, defined)
        case OrCondition(conditions=cs):
            value, init, defined = _kleene_reduce(
                [build_condition(c, md) for c in cs], conjunction=False
            )
            return _channels(value, init, defined)
        case NotCondition(condition=c):
            cv, _ci, cd_ = build_condition(c, md)
            # Negation preserves definedness (¬U = U). The phantom fire it would otherwise produce —
            # `~False` over a data hole reading as True — dies at the firing mask (`firing_mask`).
            # Its init is its operand's FULL init (the module docstring).
            return _channels(~cv, fully_initialized(c, md), cd_)
        case RollingCondition(window=w, agg=a, min_count=mc, condition=inner):
            wi = xf.scalar(w)  # resolved per combo — see the Constant note in `_build_series`
            cv, ci, cd_ = build_condition(inner, md)
            counts = _window_counts(cv, wi)
            if a == "all":
                value = counts == wi
            elif a == "any":
                value = counts > 0
            else:  # count — "at least min_count of the last window bars" (set: the validator)
                value = counts >= cast("int", mc)
            # Initialized only where the inner condition was initialized across the WHOLE window
            # (rolling-all of its init) — so a rolling over a still-warming inner does not fire, and
            # `not(rolling(...))` stays uninitialized during warmup. This subsumes a w-1 warmup
            # floor.
            init = _rolling_full_window(ci, wi)
            # Conservative: the window counts as decided only when EVERY bar in it was.
            # A per-agg refinement is possible (an `any` is settled by one decided True), but the
            # over-approximation errs only toward undefined — fail-closed and monotone, so hiding
            # a bar can never manufacture definedness.
            defined = _rolling_full_window(cd_, wi)
            return _channels(value, init, defined)
        case FirstTrueCondition(condition=inner, cooldown=cd):
            cv, ci, cd_ = build_condition(inner, md)
            # The firing mask's transitions; undefined exactly where the completions of the child's
            # holes disagree (``kernels.first_true_1d``).
            value, defined = kernels.first_true_apply(cv, ci, cd_, xf.scalar(cd))
            return _channels(value, ci, defined)
        case LagCondition(condition=inner, periods=p):
            k = xf.scalar(p)
            v0, i0, d0 = build_condition(inner, md)
            # All three channels shift back together: the leading k bars are warmup (value False,
            # init False, defined True — vacuous), and a hole moves with the decision it affects.
            return _channels(_lagged(v0, k), _lagged(i0, k), _lagged(d0, k, fill=True))
        case _:
            raise TypeError(f"unknown condition node: {node!r}")


def fully_initialized(node: Condition, md: MarketData) -> npt.NDArray[np.bool_]:
    """Where EVERY condition under ``node`` is past warmup (rows × targets) — the init of
    ``not(node)`` and of ``mask(node)``.

    An initialized ``or`` can still be reading a warming branch's no-decision as False (the module
    docstring). Harmless for a firing (warmup never fires, and T∨U = T), it is not a decided False —
    so whatever NEGATES a condition waits for this mask instead: every threshold's own init (and
    every condition embedded in its operands — ``mask``, the event nodes' ``event``, a cross node's
    ``where`` — fully initialized on the same column, on every bar the operand reads it:
    :func:`_operand_full`), carried through ``rolling`` windows and ``lag`` shifts exactly as each
    node carries its own init. Monotone (a latch) and a subset of ``init`` by construction. Memoized
    through ``md.full_memo``; immutable like the others.
    """
    return _memoized(md.full_memo, node, lambda: _fully_initialized(node, md))


def _fully_initialized(node: Condition, md: MarketData) -> npt.NDArray[np.bool_]:
    match node:
        case ThresholdCondition(left=lhs, right=rhs):
            full: npt.NDArray[np.bool_] = build_condition(node, md)[1].copy()
            for operand in (lhs, rhs):
                full &= _operand_full(operand, md)
            return full
        case AndCondition(conditions=cs) | OrCondition(conditions=cs):
            reduced: npt.NDArray[np.bool_] = np.logical_and.reduce(
                [fully_initialized(c, md) for c in cs]
            )
            return reduced
        case NotCondition(condition=c) | FirstTrueCondition(condition=c):
            return fully_initialized(c, md)
        case RollingCondition(window=w, condition=c):
            return _rolling_full_window(fully_initialized(c, md), xf.scalar(w))
        case LagCondition(condition=c, periods=p):
            return _lagged(fully_initialized(c, md), xf.scalar(p))
        case _:
            raise TypeError(f"unknown condition node: {node!r}")


def _operand_full(node: Series, md: MarketData) -> npt.NDArray[np.bool_]:
    """Where every Condition embedded in a threshold operand is fully initialized ON EVERY BAR THE
    OPERAND READS IT AT (rows × targets) — the operand half of :func:`fully_initialized`.

    It follows the bars each node reads:

    - ``shift`` and ``change`` read their input ``periods`` bars back (:func:`_lagged`), so what is
      embedded in that input must be full THERE;
    - a trailing window reads its inputs on every bar of the window (:func:`_rolling_full_window`,
      the ``rolling`` condition's read);
    - a transform that carries state (:func:`_carries_state`) reads every bar its input has had a
      value on, and a bar read before its embedded conditions were full stays in that state for
      good;
    - ``event_value`` / ``event_agg`` read their input from the event bar ``s(t)`` on
      (:func:`_derived_latch_at`), so its embedded conditions are read at ``s(t)`` — and the event
      condition itself, whose history up to ``t`` places the latest event, at ``t``;
    - ``native`` reads its feed's prints, which embed no condition.

    Every other node reads its children at the current bar (:func:`_children_full`). Read flat at
    the current bar instead, a negation over a lagged or windowed operand would read, through the
    lag or the window, bars where a branch of an embedded ``or`` still warmed and its False was no
    decided claim; read where the operand reads, it waits as the same negation spelled with ``lag``
    or ``rolling`` does.

    A bar whose latest event became unknown (a hole in the event condition) reads its input's mask
    at ``t``: the node is NaN there, a decision over it is undefined, and it must stay ledgered,
    never become warmup."""
    match node:
        case Shift(input=inp, periods=p) | Change(input=inp, periods=p):
            return _lagged(_operand_full(inp, md), xf.scalar(p))
        case EventValue(event=e, input=inp) | EventAgg(event=e, input=inp):
            s_idx, _known = _latest_event(e, md)
            inner = _operand_full(inp, md)
            at_s = np.take_along_axis(inner, np.maximum(s_idx, 0), axis=0)
            event_full: npt.NDArray[np.bool_] = fully_initialized(e, md) & np.where(
                s_idx >= 0, at_s, inner
            )
            return event_full
        case Native():
            return _all_true(md)
        case (
            EMA(input=inp)
            | ZScore(input=inp)
            | RollingAgg(input=inp)
            | Drawdown(input=inp)
            | Runup(input=inp)
            | BarsSinceExtremum(input=inp)
        ) if _carries_state(node):
            inner = _children_full(node, md)
            read = np.isfinite(build_series(inp, md)[0].to_numpy(dtype=float))
            history: npt.NDArray[np.bool_] = inner & np.logical_and.accumulate(
                inner | ~read, axis=0
            )
            return history
        case (
            ZScore(window=w)
            | Percentile(window=w)
            | RollingAgg(window=w)
            | Drawdown(window=w)
            | Runup(window=w)
            | BarsSinceExtremum(window=w)
            | RollingCorr(window=w)
        ) if w is not None:
            return _rolling_full_window(_children_full(node, md), xf.scalar(w))
        case _:
            return _children_full(node, md)


def _children_full(node: Series, md: MarketData) -> npt.NDArray[np.bool_]:
    """Where the Conditions ``node`` embeds, and those its Series children read, are fully
    initialized at the current bar — :func:`_operand_full`'s read of a node's children."""
    full = _all_true(md)
    for cond in iter_child_conditions(node):
        full &= fully_initialized(cond, md)
    for child in iter_child_series(node):
        full &= _operand_full(child, md)
    return full


def firing_mask(node: Condition, md: MarketData) -> pd.DataFrame:
    """A condition's firing mask: ``value & init & defined`` (rows × targets).

    The ONE definition of a firing — the runner and ``api.list_firings`` both read it, so a
    listing is bit-identical to the measured mask by construction. ``defined`` is part of the
    conjunction: an undefined bar is not a firing, so ``not`` over a post-warmup data hole does
    not fire on missing data.
    """
    value, init, defined = build_condition(node, md)
    return _df(value & init & defined, md)


def undefined_mask(node: Condition, md: MarketData) -> npt.NDArray[np.bool_]:
    """Post-warmup undefined decision bars: ``init & ~defined`` (rows × targets).

    Where the thesis could not be evaluated because an input was missing, as opposed to evaluating
    to False. The runner counts these per target into ``summary["decision_coverage"]``.
    """
    _value, init, defined = build_condition(node, md)
    return init & ~defined
