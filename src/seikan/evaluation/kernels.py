"""Transform kernels for the DSL (``evaluation/transforms.py`` dispatches DSL nodes here).

Two implementation styles:

* **Vectorized numpy** for the windowed and elementwise kernels and for the cross-sectional ones
  (axis=1, across the target columns at each bar — the only kernels with no 1-D form: a single
  column has no cross-section and reads all NaN). A windowed kernel reduces ``sliding_window_view``
  in bounded row batches (``_window_batches``); an elementwise one slices by its lag. No Python
  time-loop.
* **Numba** ``@njit`` for the sequential kernels, scalar recurrences that do not vectorize: the EW
  mean and z-score, ``bars_since_extremum``, the ``first_true`` latch, the event family's
  ``latest_event`` and ``event_agg`` (the ``bars_since_event`` / ``event_value`` / ``mask`` reads
  off them are plain numpy), the exact sums with their quotients, and the rolling correlation.

The production surface is the 2-D ``*_apply`` form (rows × columns → rows × columns). For the numpy
kernels it IS the implementation, columnwise by construction along the time axis; only the numba
kernels along it keep a 1-D form (``*_1d``), which their 2-D form loops over per column. The parity
tests (``tests/test_kernels.py`` against the frozen ``tests/_reference_kernels.py``) wrap the 2-D
forms in their own single-column helpers.

The numeric rules the kernels share are stated once, in the header comment below the imports; a
kernel names the rule it applies and states only what is its own. What a node means to a caller —
its bounds, NaN rules and recipes — is the guide's (``reference/dsl-schema.md``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Literal, cast

import numpy as np
import numpy.typing as npt
from numba import njit
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import rankdata

from seikan.numeric import MIN_NORMAL, is_normal, log_ratio_array, midrange, pct_change

# =============================================================================
# The numeric rules of the decision side, each stated here once (the header).
#
# FINITE-WINDOW guard: a windowed output is NaN unless every bar of its trailing window is finite.
# A kernel's input is finite or NaN (the strict reader's values, and every kernel's and operator's
# output: FINITE-OR-NaN below), so the guard tests NaN.
#
# BOUNDED window stacks: the trailing windows are a ``(rows − window + 1, cols, window)`` view, and
# every reduction over it — a moment, a sort, a comparison, even the ``isnan(...).any`` test —
# materializes temporaries of that whole size, so the kernels reduce the view in row batches of at
# most ``_WINDOW_STACK`` values (``_window_batches``). A batch is a basic slice of the view, with
# its strides, so numpy reduces each window in the same order and every output keeps its bits; what
# reads the whole input (the constant windows, the exact sums, the lifted values) is computed once
# per call.
#
# FINITE-OR-NaN: every kernel's output is finite or NaN. Kernels whose arithmetic can overflow from
# finite inputs (sums, ratios with denormal denominators, squared deviations) sanitize their results
# — a non-finite value becomes NaN, so it never latches its series initialized and never fires a
# threshold. Where that NaN lands is the series' warmup latch's call (``vectorize``'s module
# docstring), never the overflow's: once the series has initialized, in the undefined ledger;
# before, it is the series' warmup exactly as a leading ``x / 0`` is, and no ledger records it. A
# latch initializes a series no earlier than its first finite value, save the arms that initialize
# one with no value yet (a ``cross_agg`` broadcast takes none). So a series NaN on every bar — a
# ``zscore`` whose every window's variance overflows, any ``cross_agg`` — never initializes, never
# fires and is counted by no coverage ledger, while one an arm initialized ledgers every overflowed
# bar from there on.
#
# NaN-SKIPPING state: the EW pair and the expanding extrema carry their state across a NaN input,
# skipping it — that is their warmup rule. What a NaN past the input's init makes of the SERIES is
# the builder's rule, not the kernel's (``vectorize``'s module docstring).
#
# POSITIVE-DOMAIN ratios: ``change``'s ``pct`` and ``log``, ``drawdown`` and ``runup`` are ratio
# algebras, meaningless off a positive scale, and none fails loudly there: a percent change through
# zero or between negative levels is a finite number with an INVERTED sign. So a non-positive
# endpoint, peak or trough is NaN, never a sign-flipped number — the rule the runner's outcome
# measurement applies; signed levels belong to ``diff``.
#
# CENTERED variances: a variance is computed centered (two-pass or a Welford/West recurrence), never
# as E[x²] − E[x]², which cancels catastrophically on large-magnitude series. A two-pass variance is
# centered about its values' OWN offset (a window's first value, ``_window_variance``; a
# cross-section's range midpoint, ``cross_centre``), never about the rounded mean of the raw values:
# that mean's rounding is the size of the level's ulp, and a spread near the ulp is lost to it. A
# cross-section's squared deviations are summed exactly (``_row_square_sums``): its members come in
# the order the targets are declared in, the order numpy's pairwise sum follows, and no std or
# z-score may hang on it. A window's bars have one order, time's.
#
# EXACT means: every mean a decision reads — ``rolling_agg``'s, ``cross_agg``'s and ``event_agg``'s
# ``mean`` — and the runner's ``cross_mean`` benchmark leg (``cross_means``) is its window's or
# row's EXACT sum over its count, rounded ONCE (``_expansion_quotient``;
# ``analysis.stats.exact_mean`` is the graded pools' twin). The exactly rounded sum over the count
# rounds twice, which is no rounding of the mean and can land outside the values' range; and numpy
# sums pairwise, where a large term can swallow a small one before its cancelling partner arrives,
# so its mean of an exactly cancelling cross-section can take a sign that hangs on the order the
# targets were declared in. The exact mean has the exact sum's sign, is 0.0 exactly where the sum
# is, in any member order, and never leaves its values' range.
#
# A deviation from a mean that is READ — ``cross_demean``, the ``cross_mean`` excess, the SMA
# z-score's numerator — has its numerator ``k·x − S`` summed exactly and rounded once over ``k``
# (``cross_deviations``, ``_rolling_exact_deviations``), so a value AT its mean reads exactly 0.0
# and every other one has its deviation's sign.
#
# A CORRELATION reads its covariance's sign, so its moments are exact too, each rounded once, in a
# frame per leg and window where nothing leaves the double range (``_rolling_corr_1d``): it has the
# covariance's sign, is 0.0 where that is, and is exactly invariant under power-of-two scaling of
# either leg. The centre a VARIANCE is reduced about is not read, and stays the two-pass form about
# the offset: no threshold compares against it, and a z-score's magnitude is known to the rounding
# of its window's own spread.
#
# The sums are Shewchuk expansions (``_expansion_add``, the ``math.fsum`` algorithm), one sliding
# along a column — O(rows) whatever the window — or one per row. The stated boundaries, each NaN and
# each its kernel's: a window whose running sum leaves the double range on the way
# (``_rolling_exact_1d``); a cross-section whose frame cannot hold a member exactly
# (``_row_expansion``); a correlation window holding a nonzero member below ``2**-880`` of its leg's
# largest (``_CORR_TOP``).
#
# OUT-OF-RANGE variances: sanitizing the RESULT is not enough where an out-of-range intermediate
# yields a FINITE one — ``x / inf`` is 0.0 — so a variance that OVERFLOWED (deviations past
# ~1.3e154) is NaN wherever it is divided by or reported, never a value (``is_normal``).
#
# One that fell BELOW the normal range is no overflow but a precision loss, and ordinary data
# reaches it: an ``ema`` of a change decays geometrically through it over a held stretch. The
# squares of deviations under ~1.5e-154 round to multiples of the smallest subnormal — to 0.0 itself
# under ~1e-162 — reading a z-score past its bound or a varying window's std as the 0.0 an all-equal
# window owns. Such a VARYING window or cross-section is recomputed LIFTED by ``2**_LIFT``
# (``_lifted_windows``), a z-score's numerator with it, so its z-score and std are the values they
# have in an unbounded exponent range (a std under the smallest subnormal floors there: a varying
# window is never zero dispersion).
#
# A correlation needs no lift: its exact moments are framed, and the root of their variance product
# is taken with the exponents moved out (``_sqrt_product``), so ``corr(x, x)`` is exactly 1 at any
# scale. The EW z-score carries its variance in a recurrence, which runs in a lifted frame once that
# variance nears the range (``zscore_ema_1d``, which states the floor past the frame's reach).
#
# EXACT zero dispersion: a window, cross-section or since-event run whose finite values are all
# equal is detected exactly and given its exact answer instead of the arithmetic's: its mean is the
# value itself, its deviations and std are 0.0, and every read that divides by its dispersion (a
# z-score, a correlation) is undefined → NaN. The computed mean of a constant DECIMAL window is not
# the constant (``(0.1 + 0.1 + 0.1) / 3 != 0.1``), and the residual would read as dispersion. The
# recurrences hold the same line (``ema_1d``, ``zscore_ema_1d``, ``event_agg_1d``). "Equal" means
# ``==`` on the doubles (±0 are one value), with no tolerance: arithmetic on decimal levels (a
# spread ``y1 − y2`` moving in lockstep) leaves residue at the operands' scale, which is variation
# as far as any kernel can tell.
#
# CLIPPED bounds: a read with a mathematical bound is clipped to it by the kernel that knows the
# bound, because a value sitting ON it can be carried past by its ratio's last rounding: the SMA and
# cross-sectional z-scores to the population bound ``±√(k−1)`` (Samuelson: no member of ``k`` values
# deviates from their mean by more than that many population stds, and ``k−1`` equal values beside
# one other sit ON it), the EW z-score to ``±√((1−α)/α)``, a correlation to ``[−1, 1]`` (numpy's
# ``corrcoef`` and scipy's ``pearsonr`` rule; exactly ±1 where its window is collinear).
#
# DIRECT forms: every window with any variation whose variance is a normal double is the direct
# two-pass form about its offset, bit for bit (the z-scores over their exact numerators; a
# correlation is its exact moments'). The EW pair state how far theirs holds (``ema_1d``,
# ``zscore_ema_1d``).
# =============================================================================


# =============================================================================
# Vectorized numpy kernels (windowed + elementwise) — no Python time-loop.
# =============================================================================


#: The most values a windowed kernel materializes at once (512 KiB a temporary): see the bounded
#: window stacks note above.
_WINDOW_STACK = 2**16


def _window_batches(shape: tuple[int, ...]) -> Iterator[slice]:
    """Row slices of a ``(rows, cols, window)`` window stack holding at most ``_WINDOW_STACK``
    values each (one row at the least)."""
    step = max(1, _WINDOW_STACK // math.prod(shape[1:]))
    for start in range(0, shape[0], step):
        yield slice(start, min(start + step, shape[0]))


def _constant_windows(a: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.bool_]:
    """``(rows − window + 1, cols)``: the trailing windows (aligned like ``sliding_window_view``)
    whose values are all finite and equal (``==``: ±0 are one value) — a window is constant iff its
    ``window − 1`` adjacent pairs are, counted with one cumulative sum (O(rows × cols), whatever the
    window)."""
    same = np.zeros(a.shape, dtype=np.int64)
    same[1:] = (a[1:] == a[:-1]) & np.isfinite(a[1:])
    pairs = np.cumsum(same, axis=0)
    finite_first = np.isfinite(a[: a.shape[0] - window + 1])
    constant: npt.NDArray[np.bool_] = finite_first & (
        pairs[window - 1 :] - pairs[: a.shape[0] - window + 1] == window - 1
    )
    return constant


#: The power of two a varying window whose variance fell below the normal range is LIFTED by.
#: Down there every value of the window is under ~2**-440 (its deviations are under ~1.5e-154,
#: and a varying window's largest deviation is at least 2**-55 of its largest magnitude) and its
#: largest deviation at least 2**-1075 (distinct doubles differ by a subnormal step at least), so
#: the lifted values stay under 2**160 and the lifted variance is a normal double.
_LIFT = 600


def _window_variance(win: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The centered population variance over the LAST axis (the header), two-pass about the window's
    offset, its first value: ``y = x − x_first`` (exact wherever the window lies within a factor of
    two of that value), then ``y``'s mean and the deviations ``y − mean_y``.

    Shifting commutes with the power-of-two lift (:func:`_lifted_windows`), and a difference that
    overflows (members farther apart than the double range) overflows the variance with it."""
    y = win - win[..., :1]
    dev = y - y.mean(axis=-1)[..., None]
    var: npt.NDArray[np.float64] = (dev**2).mean(axis=-1)
    return var


def _lifted_windows(a: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
    """The trailing windows of ``a · 2**_LIFT`` — exact, as scaling UP by a power of two never
    rounds — in the direct form's own ``sliding_window_view`` layout, so every reduction sums in
    the same order and each lifted moment is the direct one times its power of two, bit for bit
    (a fancy-indexed copy of the few windows that need it would not be: numpy reduces a
    multi-column window view in another order than a contiguous stack). Members past ~2**424
    overflow; no window read off the lift holds one (``_LIFT``). Callers silence the overflow."""
    return sliding_window_view(np.ldexp(a, _LIFT), window, axis=0)


def _midpoint(lo: npt.NDArray[np.float64], hi: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The midpoint of two doubles, elementwise — an even median's middle pair (a ``lo`` that IS
    ``hi`` reads the value itself, an odd median's middle).

    ``(lo + hi) / 2`` — bit for bit numpy's even median, the mean of the pair — wherever that is
    finite; where the SUM overflows (two members past half the double range), the halves' sum ``lo/2
    + hi/2``. That is exact there: an overflowing sum has two operands of one sign, the smaller at
    least half the largest double's ulp (2**970), so halving each never rounds and their sum is the
    correctly rounded midpoint. The direct form stays wherever finite because halving a SUBNORMAL
    loses its last bit."""
    with np.errstate(over="ignore", invalid="ignore"):
        mid = (lo + hi) / 2.0
        out: npt.NDArray[np.float64] = np.where(np.isfinite(mid), mid, lo / 2.0 + hi / 2.0)
    return out


def _sorted_median(s: npt.NDArray[np.float64], k: int) -> npt.NDArray[np.float64]:
    """The median over the last axis of ``s``, sorted along it, whose leading ``k`` entries are
    the values (``k`` ≥ 1): the middle one, or the :func:`_midpoint` of the middle pair."""
    return _midpoint(s[..., (k - 1) // 2], s[..., k // 2])


def _deviation_median(y: npt.NDArray[np.float64], k: int) -> npt.NDArray[np.float64]:
    """The median of ``|y − median(y)|`` over the last axis of ``y``, laid out as for
    :func:`_sorted_median`."""
    dev = np.sort(np.abs(y - _sorted_median(y, k)[..., None]), axis=-1)
    return _sorted_median(dev, k)


def _sorted_mad(s: npt.NDArray[np.float64], k: int) -> npt.NDArray[np.float64]:
    """The median absolute deviation over the last axis of ``s``, laid out as for
    :func:`_sorted_median`: about the SAME values' median, unscaled, the deviations taken in their
    frame about the lower middle value (the median itself when ``k`` is odd) — exact wherever the
    values lie within a factor of two of it. About the ROUNDED median a MAD would carry that
    rounding, and a window and its exact translate would read different MADs.

    An even window whose middle pair lies an ODD multiple of 2**-1074 apart has no double for its
    median in that frame (the gap's half rounds), so it is retaken doubled — where the half is
    exact and every step the direct form's in an unbounded exponent range — and halved once. A
    member the doubling overflows sorts past the middle deviations wherever the MAD is that small;
    where they reach it, the MAD is past 2**1022 and the direct read stands.

    NaN where a value lies farther than the largest double from the lower middle one: that
    deviation overflows, and an infinite one can displace the median of the rest. Callers silence
    the overflow."""
    y = s - s[..., (k - 1) // 2][..., None]
    held = np.isfinite(y[..., 0]) & np.isfinite(y[..., -1])
    v = np.where(held, _deviation_median(y, k), np.nan)
    gap = y[..., k // 2]  # 0 when k is odd: the lower middle value is the median
    half = np.ldexp(gap, -1)
    lift = held & (half + half != gap)
    if lift.any():
        lifted = np.ldexp(_deviation_median(np.ldexp(y[lift], 1), k), -1)
        v[lift] = np.where(np.isfinite(lifted), lifted, v[lift])
    return v


def zscore_sma_apply(arr: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
    """The SMA z-score per column: the current value's exact deviation from its trailing
    ``window``'s mean over the window's population std, clipped to the population bound
    ``±√(window − 1)`` and lifted below the normal range (the header's rules). NaN on a constant
    window and on one holding a NaN."""
    a = np.asarray(arr, dtype=float)
    n = a.shape[0]
    out = np.full(a.shape, np.nan)
    if window < 2 or window > n:
        return out
    win = sliding_window_view(a, window, axis=0)  # (n-window+1, cols, window)
    # A constant window has no dispersion to standardize by: undefined (zero dispersion).
    varies = ~_constant_windows(a, window)
    bound = math.sqrt(window - 1)  # the population bound, clipped to below
    # The numerator: the current bar's exact deviation from its window's exact mean.
    devs = _rolling_exact_deviations(np.ascontiguousarray(a), window)[window - 1 :]
    # the lifted windows and their exact deviations, built on the first batch that needs them
    lifted: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None
    for rows in _window_batches(win.shape):
        w = win[rows]
        finite_all = ~np.isnan(w).any(axis=-1)
        with np.errstate(all="ignore"):
            var = _window_variance(w)
            z = devs[rows] / np.sqrt(var)
            # Lifted (the header) below the normal range: the same z, every rounding scaled.
            lost = finite_all & varies[rows] & (var < MIN_NORMAL)
            if lost.any():
                if lifted is None:
                    up = _rolling_exact_deviations(np.ascontiguousarray(np.ldexp(a, _LIFT)), window)
                    lifted = _lifted_windows(a, window), up[window - 1 :]
                lifted_var = _window_variance(lifted[0][rows])
                z = np.where(lost, lifted[1][rows] / np.sqrt(lifted_var), z)
                var = np.where(lost, lifted_var, var)
        # `is_normal(var)`: an overflowed variance divides to a FINITE 0.0 `isfinite(z)` passes.
        ok = finite_all & varies[rows] & is_normal(var) & np.isfinite(z)
        out[window - 1 :][rows] = np.where(ok, np.clip(z, -bound, bound), np.nan)
    return out


def percentile_apply(arr: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
    """Fraction of the trailing window strictly below the current value: count(v < x) / window."""
    a = np.asarray(arr, dtype=float)
    n = a.shape[0]
    out = np.full(a.shape, np.nan)
    if window < 1 or window > n:
        return out
    win = sliding_window_view(a, window, axis=0)
    x = a[window - 1 :]
    for rows in _window_batches(win.shape):
        w = win[rows]
        finite_all = ~np.isnan(w).any(axis=-1)
        count = (w < x[rows][..., None]).sum(axis=-1)  # NaN < x is False, so NaNs never count
        out[window - 1 :][rows] = np.where(finite_all, count / float(window), np.nan)
    return out


def rolling_agg_apply(
    arr: npt.NDArray[np.float64],
    window: int,
    agg: Literal["max", "min", "mean", "std", "median", "mad"],
) -> npt.NDArray[np.float64]:
    """Trailing-window aggregate (max/min/mean/std/median/mad) along the time axis; the current
    value sits at the window's LAST bar. ``std`` is the population std (ddof=0)."""
    a = np.asarray(arr, dtype=float)
    n = a.shape[0]
    out = np.full(a.shape, np.nan)
    if window < 1 or window > n:
        return out
    win = sliding_window_view(a, window, axis=0)
    # What `mean` and `std` read off the whole input, once per call: the windows of one value, and
    # `mean`'s exact means.
    if agg in ("mean", "std"):
        constant = _constant_windows(a, window)
    if agg == "mean":
        means = _rolling_exact_means(np.ascontiguousarray(a), window)[window - 1 :]
    lifted: npt.NDArray[np.float64] | None = None  # built on the first batch that needs it
    for rows in _window_batches(win.shape):
        w = win[rows]
        finite_all = ~np.isnan(w).any(axis=-1)
        with np.errstate(all="ignore"):
            if agg == "max":
                v = w.max(axis=-1)
            elif agg == "min":
                v = w.min(axis=-1)
            elif agg == "mean":
                # a constant window's mean IS its value (zero dispersion) — one whose sum left the
                # double range included
                v = np.where(constant[rows], w[..., -1], means[rows])
            elif agg == "std":
                var = _window_variance(w)
                v = np.sqrt(var)
                # 0.0 only for a CONSTANT window. A VARYING one below the normal range is lifted
                # (the header): its std exactly, rounded once to the window's scale and floored at
                # the smallest subnormal.
                lost = finite_all & ~constant[rows] & (var < MIN_NORMAL)
                if lost.any():
                    if lifted is None:
                        lifted = _lifted_windows(a, window)
                    lifted_var = _window_variance(lifted[rows])
                    lifted_std = np.ldexp(np.sqrt(lifted_var), -_LIFT)
                    v = np.where(lost, np.maximum(lifted_std, 5e-324), v)
                v = np.where(constant[rows], 0.0, v)
            else:  # median, mad
                # The sorted window's middle (:func:`_midpoint`): a constant window reads its value
                # and a MAD of exactly 0.0, at any level.
                s = np.sort(w, axis=-1)
                if agg == "median":
                    v = _sorted_median(s, window)
                else:
                    # A window wider than the double range overflows the frame and reads its MAD
                    # in its halves, doubled — the midpoint's rule. Its lower middle value is then
                    # at least 2**970 in magnitude, so every deviation is 0 or past 2**800, far
                    # above the one bit halving can drop (a member's below 2**-1021): the doubled
                    # read is the direct form's value in an unbounded exponent range. The direct
                    # frame stays wherever it holds the window.
                    v = _sorted_mad(s, window)
                    wide = finite_all & np.isnan(v)
                    if wide.any():
                        v[wide] = 2.0 * _sorted_mad(s[wide] / 2.0, window)
        # `isfinite(v)`: finite-or-NaN — a finite window's reduction can still overflow.
        out[window - 1 :][rows] = np.where(finite_all & np.isfinite(v), v, np.nan)
    return out


def expanding_agg_apply(
    arr: npt.NDArray[np.float64], agg: Literal["max", "min", "mean", "std", "median", "mad"]
) -> npt.NDArray[np.float64]:
    """Expanding (all-time) max/min along the time axis; NaN-skipping via ``np.fmax``/``fmin``.

    Leading NaNs stay NaN until the first finite bar; thereafter NaN inputs hold the running peak
    (``fmax(peak, nan) == peak``) — the header's NaN-skipping state. ``agg`` is ``rolling_agg``'s,
    whose windowless form takes only ``max``/``min`` (``dsl.nodes.RollingAgg``'s validator).
    """
    a = np.asarray(arr, dtype=float)
    if agg == "max":
        return np.fmax.accumulate(a, axis=0)
    if agg == "min":
        return np.fmin.accumulate(a, axis=0)
    raise ValueError(f"expanding_agg only supports 'max'/'min', got {agg!r}")


def drawdown_apply(
    arr: npt.NDArray[np.float64], window: int | None = None
) -> npt.NDArray[np.float64]:
    """Fractional depth below peak: ``(x − peak) / peak`` (≤ 0) — the percent change
    :func:`seikan.numeric.pct_change`, positive-domain (the header).

    ``window is None`` → expanding (all-time) peak; otherwise trailing ``window``-bar peak
    (``rolling_agg``'s ``max``). Peak ≤ 0 / non-finite → NaN; with ``peak > 0`` the ``≤ 0`` bound
    holds everywhere emitted.
    """
    a = np.asarray(arr, dtype=float)
    peak = expanding_agg_apply(a, "max") if window is None else rolling_agg_apply(a, window, "max")
    dd = pct_change(a, peak)
    return np.where(np.isfinite(a) & np.isfinite(peak) & (peak > 0.0) & np.isfinite(dd), dd, np.nan)


def runup_apply(arr: npt.NDArray[np.float64], window: int | None = None) -> npt.NDArray[np.float64]:
    """Fractional height above trough: ``(x − trough) / trough`` (≥ 0) — the mirror of
    :func:`drawdown_apply`: the same percent change and positive domain, over the expanding or
    trailing trough (``rolling_agg``'s ``min``). Trough ≤ 0 / non-finite → NaN; with ``trough > 0``
    the ``≥ 0`` bound holds everywhere emitted (the running min is ≤ x).
    """
    a = np.asarray(arr, dtype=float)
    trough = (
        expanding_agg_apply(a, "min") if window is None else rolling_agg_apply(a, window, "min")
    )
    ru = pct_change(a, trough)
    return np.where(
        np.isfinite(a) & np.isfinite(trough) & (trough > 0.0) & np.isfinite(ru), ru, np.nan
    )


@njit(cache=True)
def _bars_since_extremum_1d(
    arr: npt.NDArray[np.float64], window: int, is_max: bool
) -> npt.NDArray[np.float64]:
    """Bar count since the most recent attainment of the trailing/expanding max|min. Ties reset to
    the MOST RECENT attaining bar.

    ``window == 0`` means expanding: NaN bars are skipped (the header's NaN-skipping state). The
    trailing form holds the finite-window guard.
    """
    n = arr.shape[0]
    out = np.full(n, np.nan)
    if window == 0:
        # Expanding: track running extremum + its most-recent index.
        has = False
        extremum = 0.0
        idx = -1
        for i in range(n):
            v = arr[i]
            if np.isnan(v):
                # Hold state across a NaN (as expanding_agg's fmax/fmin do); the bar itself emits
                # nothing: the duration is only defined on finite bars.
                continue
            if not has:
                has = True
                extremum = v
                idx = i
                out[i] = 0.0
                continue
            if (is_max and v >= extremum) or ((not is_max) and v <= extremum):
                extremum = v
                idx = i
                out[i] = 0.0
            else:
                out[i] = float(i - idx)
        return out
    # Trailing window: for each i, scan [i-window+1, i] for the most recent argmax/argmin.
    if window < 1 or window > n:
        return out
    for i in range(window - 1, n):
        start = i - window + 1
        if np.isnan(arr[start]):
            continue
        ok = True
        for j in range(start + 1, i + 1):
            if np.isnan(arr[j]):
                ok = False
                break
        if not ok:
            continue
        # Re-scan for the MOST RECENT attaining index (ties → later bar).
        idx = start
        extremum = arr[start]
        for j in range(start + 1, i + 1):
            v = arr[j]
            if (is_max and v >= extremum) or ((not is_max) and v <= extremum):
                extremum = v
                idx = j
        out[i] = float(i - idx)
    return out


def bars_since_extremum_apply(
    arr: npt.NDArray[np.float64],
    extremum: Literal["max", "min"] = "max",
    window: int | None = None,
) -> npt.NDArray[np.float64]:
    """2-D :func:`_bars_since_extremum_1d`, per column (``window`` None: expanding)."""
    a = np.asarray(arr, dtype=float)
    w = 0 if window is None else int(window)
    is_max = extremum == "max"
    out = np.empty_like(a)
    for j in range(a.shape[1]):
        out[:, j] = _bars_since_extremum_1d(a[:, j], w, is_max)
    return out


def rolling_corr_apply(
    left: npt.NDArray[np.float64], right: npt.NDArray[np.float64], window: int
) -> npt.NDArray[np.float64]:
    """Trailing-window Pearson correlation of two (rows × targets) series — exact arithmetic's
    moments, each rounded once (:func:`_rolling_corr_1d`, which states the frame, the clip and the
    collinear window).

    NaN unless the whole window is finite in BOTH inputs and both legs vary — a constant leg is zero
    dispersion: undefined, never ±1 — and on a window its frame cannot hold (the header's stated
    boundary).
    """
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"rolling_corr shape mismatch: {a.shape} vs {b.shape}")
    if window < 3 or window > a.shape[0]:
        return np.full(a.shape, np.nan)
    return _rolling_corr(np.ascontiguousarray(a), np.ascontiguousarray(b), window)


def change_apply(
    arr: npt.NDArray[np.float64], periods: int, kind: Literal["pct", "log", "diff"] = "pct"
) -> npt.NDArray[np.float64]:
    """k-period change: ``pct`` = (cur − prev)/prev, ``log`` = ln(cur/prev), ``diff`` = cur − prev.

    Per-kind NaN guards: ``pct`` and ``log`` require BOTH endpoints strictly positive (the header's
    positive domain); ``diff`` only needs both bars finite (0 is a valid level base). ``pct`` is
    :func:`seikan.numeric.pct_change` and ``log`` the scale-safe, signed
    :func:`seikan.numeric.log_ratio_array` — the runner's outcome rules too, stated in
    ``seikan.numeric``; a ``pct`` or ``diff`` past the range has no representable value and stays
    NaN.
    """
    a = np.asarray(arr, dtype=float)
    n = a.shape[0]
    out = np.full(a.shape, np.nan)
    if periods < 1 or periods >= n:
        return out
    cur, prev = a[periods:], a[:-periods]
    finite = ~np.isnan(prev) & ~np.isnan(cur)
    with np.errstate(all="ignore"):
        if kind == "pct":
            valid = finite & (prev > 0.0) & (cur > 0.0)
            r = pct_change(cur, prev)
        elif kind == "log":
            valid = finite & (prev > 0.0) & (cur > 0.0)
            r = log_ratio_array(cur, prev)
        else:  # diff
            valid = finite
            r = cur - prev
    # `isfinite(r)`: a pct ratio over a denormal-positive denominator or a level-scale
    # subtraction can overflow (the scale-safe log ratio cannot).
    out[periods:] = np.where(valid & np.isfinite(r), r, np.nan)
    return out


def shift_apply(arr: npt.NDArray[np.float64], periods: int) -> npt.NDArray[np.float64]:
    """Backward shift: out[t] = arr[t - periods]; the leading ``periods`` rows are NaN.
    Backward-only (periods >= 1, schema-enforced) so it can never read the future."""
    a = np.asarray(arr, dtype=float)
    out = np.full(a.shape, np.nan)
    if periods < 1 or periods >= a.shape[0]:
        return out
    out[periods:] = a[:-periods]
    return out


def unary_op_apply(
    arr: npt.NDArray[np.float64], op: Literal["abs", "log", "sign", "sqrt", "neg"]
) -> npt.NDArray[np.float64]:
    """Element-wise unary arithmetic; out-of-domain (log of non-positive, sqrt of negative) → NaN,
    which never fires (the NaN guard)."""
    a = np.asarray(arr, dtype=float)
    if op == "abs":
        out = np.abs(a)
    elif op == "neg":
        out = -a
    elif op == "sign":
        out = np.sign(a)  # sign(NaN) = NaN
    elif op == "log":
        ok = a > 0.0
        out = np.where(ok, np.log(np.where(ok, a, 1.0)), np.nan)
    else:  # sqrt
        ok = a >= 0.0
        out = np.where(ok, np.sqrt(np.where(ok, a, 0.0)), np.nan)
    return np.where(np.isfinite(out), out, np.nan)


def _row_range(
    a: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_]
) -> tuple[np.ndarray, np.ndarray]:
    """``(lo, hi)``, each (rows, 1): a row's least and greatest finite member (``+inf`` /
    ``-inf`` on an empty row)."""
    lo = np.where(finite, a, np.inf).min(axis=1, keepdims=True)
    hi = np.where(finite, a, -np.inf).max(axis=1, keepdims=True)
    return lo, hi


def _constant_rows(a: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_]) -> np.ndarray:
    """(rows, 1): the bars whose FINITE members all share one value (False on an empty row)."""
    lo, hi = _row_range(a, finite)
    constant: np.ndarray = hi == lo
    return constant


def _row_offset(a: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_]) -> np.ndarray:
    """(rows, 1): the offset a cross-section's centre and variance are computed around — the
    midpoint of its finite members' range (:func:`seikan.numeric.midrange`; 0.0 on an empty row):
    members farther apart than the double range still have a representable mean and spread, which an
    offset AT a member would overflow. Differences from it are exact wherever the row lies within a
    factor of two of it."""
    lo, hi = _row_range(a, finite)
    with np.errstate(invalid="ignore"):
        mid = midrange(lo, hi)
    offset: np.ndarray = np.where(finite.any(axis=1, keepdims=True), mid, 0.0)
    return offset


def cross_centre(
    a: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_]
) -> tuple[np.ndarray, np.ndarray]:
    """``(offset, mean)``, each (rows, 1): a cross-section's offset (:func:`_row_offset`) and the
    mean of its finite members' differences from it — their exactly rounded sum
    (:func:`_row_exact_sums`) over their count, so it has the exact sum's sign and is 0.0 exactly
    where the differences cancel, in any member order — the centre ``cross_agg``'s std reduces
    about. The differences themselves round (members far from the offset), so ``offset + mean`` is
    no exact mean, and a member's deviation about it, ``(x − offset) − mean``, rounds twice, which
    the std's squares absorb: a mean or deviation that is READ is :func:`cross_means`' or
    :func:`cross_deviations`' instead. NaN mean on an empty row and where an intermediate sum leaves
    the double range (callers silence the 0/0 and test finiteness)."""
    k = finite.sum(axis=1, keepdims=True).astype(float)
    offset = _row_offset(a, finite)
    sums = _row_exact_sums(np.ascontiguousarray(a - offset), np.ascontiguousarray(finite))
    mean: np.ndarray = sums[:, None] / k
    return offset, mean


def cross_rank_apply(arr: npt.NDArray[np.float64], min_valid: int) -> npt.NDArray[np.float64]:
    """Cross-sectional fraction rank ACROSS targets at each bar (axis=1, no time window).

    At bar t with k finite values, column g gets (avg_rank(x_g) - 1) / (k - 1) in [0, 1] (average
    ranks on ties). NaN where x_g is NaN or k < min_valid.
    """
    a = np.asarray(arr, dtype=float)
    out = np.full(a.shape, np.nan)
    if a.ndim != 2 or a.shape[1] < 2:
        return out
    finite = np.isfinite(a)
    k = finite.sum(axis=1, keepdims=True).astype(float)
    # Rank only what the denominator counts: ``nan_policy="omit"`` skips NaN alone, while ``k``
    # counts FINITE values — an unmasked ±inf would be ranked but not counted, pushing finite
    # members' fraction ranks outside [0, 1] and mis-ordering them.
    r = rankdata(np.where(finite, a, np.nan), method="average", axis=1, nan_policy="omit")
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = (r - 1.0) / (k - 1.0)
    ok = finite & (k >= float(min_valid))
    return np.where(ok, frac, np.nan)


def cross_demean_apply(arr: npt.NDArray[np.float64], min_valid: int) -> npt.NDArray[np.float64]:
    """Cross-sectional demean ACROSS targets at each bar (axis=1, no time window).

    Column g gets x_g - mean(finite values at bar t), self included: each member's EXACT deviation,
    rounded once over the count (:func:`cross_deviations`). NaN where x_g is NaN, where its
    deviation leaves the double range, or fewer than min_valid targets are finite.
    """
    a = np.asarray(arr, dtype=float)
    out = np.full(a.shape, np.nan)
    if a.ndim != 2 or a.shape[1] < 2:
        return out
    finite = np.isfinite(a)
    k = finite.sum(axis=1, keepdims=True)
    dev = cross_deviations(np.ascontiguousarray(a), np.ascontiguousarray(finite))
    ok = finite & (k >= min_valid) & np.isfinite(dev)
    return np.where(ok, dev, np.nan)


def _row_var(
    a: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_], k: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """``(rows, 1)``: each row's population variance over its ``k`` finite members, two-pass
    (centered) about the row's offset (:func:`cross_centre`) — ``cross_agg`` std's direct form. The
    squared deviations are summed exactly and rounded once (:func:`_row_square_sums`), so the
    variance — and the std and the z-score over it — is one value in any member order: numpy sums
    a row pairwise, in the order the targets are declared in. NaN where that sum leaves the double
    range."""
    offset, mean = cross_centre(a, finite)
    dev = np.where(finite, (a - offset) - mean, 0.0)
    squares = _row_square_sums(np.ascontiguousarray(dev), np.ascontiguousarray(finite))
    var: npt.NDArray[np.float64] = squares[:, None] / k
    return var


def cross_agg_apply(
    arr: npt.NDArray[np.float64],
    agg: Literal["mean", "median", "std", "frac_positive"],
    min_valid: int,
) -> npt.NDArray[np.float64]:
    """Cross-sectional AGGREGATE across targets at each bar, broadcast to every column (axis=1, no
    time window). Unlike ``cross_rank``/``cross_demean`` the value is a property of the
    cross-section itself, so every column carries it wherever at least ``min_valid`` targets are
    finite — a column whose own value is NaN still sees the group's aggregate. ``mean`` is the exact
    mean, the ``cross_mean`` benchmark leg's (:func:`cross_means`); ``std`` is the population std
    (ddof=0, matching ``rolling_agg``; :func:`_row_var`); ``frac_positive`` is the fraction of
    finite values > 0. Every aggregate is one value in any member order."""
    a = np.asarray(arr, dtype=float)
    out = np.full(a.shape, np.nan)
    if a.ndim != 2 or a.shape[1] < 2:
        return out
    finite = np.isfinite(a)
    k = finite.sum(axis=1, keepdims=True).astype(float)
    # A cross-section whose members all share one value: zero dispersion.
    constant = _constant_rows(a, finite)
    with np.errstate(all="ignore"):
        if agg == "mean":
            v = cross_means(np.ascontiguousarray(a), np.ascontiguousarray(finite))[:, None]
        elif agg == "median":
            # NaN sorts last, so each row's k finite members lead its sorted copy; the middle
            # pair meets at the overflow-safe midpoint (``np.nanmedian`` bit for bit wherever
            # finite — it sums even an odd row's middle with itself, which overflows at 1e308).
            s = np.sort(np.where(finite, a, np.nan), axis=1)
            v = np.full((a.shape[0], 1), np.nan)
            rows = np.flatnonzero(k.reshape(-1) > 0)
            kr = k.reshape(-1)[rows].astype(np.int64)
            v[rows, 0] = _midpoint(s[rows, (kr - 1) // 2], s[rows, kr // 2])
        elif agg == "std":
            var = _row_var(a, finite, k)
            v = np.sqrt(var)
            # 0.0 only for a CONSTANT row; a VARYING one below the normal range is lifted and
            # floored (the ``rolling_agg`` std rule).
            lost = ~constant & (var < MIN_NORMAL)
            if lost.any():
                lifted_std = np.ldexp(np.sqrt(_row_var(np.ldexp(a, _LIFT), finite, k)), -_LIFT)
                v = np.where(lost, np.maximum(lifted_std, 5e-324), v)
            v = np.where(constant, 0.0, v)
        else:  # frac_positive
            v = (finite & (a > 0.0)).sum(axis=1, keepdims=True) / k
    # `isfinite(v)`: the row sums and squared deviations can overflow from finite members.
    ok = (k >= float(min_valid)) & np.isfinite(v)
    # (n, 1) aggregate → all columns
    return np.broadcast_to(np.where(ok, v, np.nan), a.shape).copy()


def cross_zscore_apply(arr: npt.NDArray[np.float64], min_valid: int) -> npt.NDArray[np.float64]:
    """Cross-sectional z-score ACROSS targets at each bar — ``cross_demean(x, scale="std")``: each
    member's exact deviation (:func:`cross_demean_apply`) over the cross-section's population std
    (``cross_agg``'s, :func:`_row_var`).

    Clipped to the population bound ``±√(k−1)`` of the row's ``k`` finite members — a group's, under
    ``group`` (:func:`cross_grouped_apply`). A VARYING row whose variance fell below the normal
    range is lifted (the header), deviation and variance alike: in the input frame such a row's
    deviations round too. NaN where the deviation is (the ``min_valid`` floor), on a zero-dispersion
    row, and where the variance overflowed."""
    a = np.asarray(arr, dtype=float)
    out = np.full(a.shape, np.nan)
    if a.ndim != 2 or a.shape[1] < 2:
        return out
    finite = np.isfinite(a)
    k = finite.sum(axis=1, keepdims=True).astype(float)
    constant = _constant_rows(a, finite)
    dev = cross_demean_apply(a, min_valid)
    with np.errstate(all="ignore"):
        var = _row_var(a, finite, k)
        lost = np.flatnonzero(~constant[:, 0] & (var[:, 0] < MIN_NORMAL))
        if lost.size:
            up = np.ldexp(a[lost], _LIFT)
            dev[lost] = cross_demean_apply(up, min_valid)
            var[lost] = _row_var(up, finite[lost], k[lost])
        z = dev / np.sqrt(var)
        bound = np.sqrt(k - 1.0)
    ok = ~constant & is_normal(var) & np.isfinite(z)
    return np.where(ok, np.clip(z, -bound, bound), np.nan)


def row_group_ranks(labels: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """``(rows × members)``: each finite label's rank among its OWN ROW's distinct finite labels
    (0 for the row's smallest), −1 for a NaN (non-finite) label — the members of row ``r`` that
    share rank ``j`` are exactly one group of that bar. Labels compare like ``==`` (``-0.0`` and
    ``0.0`` are one group). One stable sort per row, so O(rows × members · log members) however
    many distinct labels the whole history holds."""
    lab = np.asarray(labels, dtype=float)
    key = np.where(np.isfinite(lab), lab, np.nan)  # NaN sorts last
    order = np.argsort(key, axis=1, kind="stable")
    srt = np.take_along_axis(key, order, axis=1)
    step = np.ones(srt.shape, dtype=np.int64)
    step[:, 1:] = srt[:, 1:] != srt[:, :-1]
    ranked = np.where(np.isnan(srt), -1, np.cumsum(step, axis=1) - 1)
    ranks = np.empty(lab.shape, dtype=np.int64)
    np.put_along_axis(ranks, order, ranked, axis=1)
    return ranks


def cross_grouped_apply(
    kernel: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    arr: npt.NDArray[np.float64],
    labels: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Apply a cross-sectional kernel WITHIN each distinct finite label at each bar.

    Grouping wraps the existing kernel rather than re-deriving it: pass ``j`` hands the kernel the
    (rows × targets) input with every member masked to NaN but those holding their row's ``j``-th
    distinct label (:func:`row_group_ranks`), and keeps only those members' outputs. Every
    property the ungrouped kernel has — the per-group ``min_valid`` floor,
    ``rankdata(method="average")`` ties, the overflow sanitization, ``cross_agg``'s broadcast (to
    the group's members only) — is inherited unchanged, and ONE label reproduces the ungrouped
    result bit-exactly (a pandas ``groupby.transform`` is NOT bit-exact — summation order).
    Labels are point-in-time: a member's label may change from bar to bar. A NaN label excludes
    the member.

    Every kernel is row-wise, so a pass per ROW-rank is bit-exact with a pass per distinct label
    (each row's masked member set is the same) and costs at most ``targets`` passes, never one
    per label the history holds — under a fresh label each bar (a date code, a running count),
    one per bar."""
    a = np.asarray(arr, dtype=float)
    lab = np.asarray(labels, dtype=float)
    if a.shape != lab.shape:
        raise ValueError(f"cross_grouped shape mismatch: {a.shape} vs {lab.shape}")
    out = np.full(a.shape, np.nan)
    ranks = row_group_ranks(lab)
    for j in range(int(ranks.max(initial=-1)) + 1):
        in_group = ranks == j
        res = kernel(np.where(in_group, a, np.nan))
        out[in_group] = res[in_group]
    return out


# =============================================================================
# Numba kernels (sequential recurrences / state machine) — scalar loops, compiled.
# =============================================================================


def ema_params(window: int | None, alpha: float | None) -> tuple[float, int]:
    """The ``(alpha, warmup)`` pair the EW kernels take, from the one DSL form that is set.

    ``window`` → ``(2/(window+1), window)`` — the classic span form. ``alpha`` → ``(alpha, max(1,
    ceil(2/alpha − 1)))`` — the equivalent span, rounded to 9 places before the ceiling so ``alpha =
    2/(w+1)`` reproduces warmup ``w`` exactly for every ``w`` below 5,935,198; past that the
    reciprocal's error outgrows the rounding and the alpha form can warm ONE bar later (the same
    ``alpha``, so the same values wherever both emit). The span never passes the bar-count ceiling:
    the DSL bounds both forms (``dsl.nodes.MIN_EW_ALPHA``).
    """
    if window is not None:
        return 2.0 / (window + 1.0), window
    a = cast("float", alpha)
    return a, max(1, math.ceil(round(2.0 / a - 1.0, 9)))


#: The EW z-score's recurrence (``zscore_ema_1d``) runs in a FRAME lifted by ``2**_LIFT`` — at most
#: twice, which takes every nonzero double past ``2**126`` — once its variance is under
#: ``2**-600`` while the input, the mean and the deviation are all under ``2**-300``: lifted, the
#: variance stays under ``2**600`` and the values under ``2**300``, and as one step shrinks a
#: variance by ``1 − α`` (``2**-53`` at the least) none leaves the normal range before the frame
#: moves. It lowers again once an input passes ``2**400`` in it — the gap keeps a series that
#: hovers from toggling.
_EW_LIFT_VAR = 2.0**-600
_EW_LIFT_AT = 2.0**-300
_EW_LOWER_AT = 2.0**400
_EW_MAX_LIFT = 2 * _LIFT


@njit(cache=True)
def zscore_ema_1d(
    arr: npt.NDArray[np.float64], alpha: float, warmup: int
) -> npt.NDArray[np.float64]:
    """EW z-score via the West variance recurrence: ``d = x − μ; μ += α·d; s = (1−α)(s + α·d²)``
    and ``z = (x − μ) / √s``.

    Algebraically identical (in exact arithmetic) to the one-pass EW[x²] − EW[x]² pair, but computed
    on centered quantities (the header), so it is translation-invariant in floating point. Seeded at
    the first finite value (μ = x, s = 0); NaN-skipping warmup of ``warmup`` observations
    (``ema_params``); emits only where ``s > 0``.

    The mean is COMPENSATED: μ is held as the unevaluated sum ``mu + lo`` of two doubles, each
    update ``μ + α·d`` taken with TwoSum (Knuth), so ``lo`` keeps exactly the part of it ``mu``
    cannot represent, and every deviation is read ``(x − mu) − lo``. The mean is then known to the
    rounding of its STEPS, not of its level, where a plain update rounds — the z is the plain West
    recurrence's value to its rounding, not bit for bit.

    On a HELD input (the same value again) exact arithmetic moves the deviation to ``(1−α)·(x − μ)``
    every bar — it decays and keeps its sign — and so does the compensated one: ``mu`` settles on
    the held value and the deviation decays in ``lo``; a step of a few ulps whose update rounds
    ``mu`` ONTO the new value keeps its gap in ``lo``, and an input that moves exactly onto the
    computed mean ``mu + lo`` reads a decided 0.0 for as long as it holds.

    The stated boundary: the sign through a hold is exact arithmetic's wherever the exact mean sits
    off the held value by more than its steps' rounding (``t = lo + α·d`` rounds once a step); a
    held value the exact mean lands on within that rounding reads the sign the rounding left —
    ``[0.1, 0.3, −0.09999999999999999]`` then 0.05 at α 0.5 has exact z 0 on every held bar, and
    reads 5.9e-17. The z is clipped to ``±√((1−α)/α)``: the exact z never exceeds that bound, and a
    step off a flat stretch sits ON it.

    Out of range (the header): an input that DECAYS geometrically gets there with a z exact
    arithmetic keeps constant, so the recurrence runs in a frame lifted by ``2**_LIFT`` once its
    variance nears the range (``_EW_LIFT_VAR``), lowered once the input returns. Scaling by a power
    of two never rounds, so every step in the frame is the plain step times its power of two: the z
    is the recurrence's value in an unbounded exponent range, and a series whose recurrence stays in
    the normal range keeps every bit.

    Out of the frame's reach is only a HELD input's decay (the deviation decaying in ``lo`` at
    ordinary levels, or a mean decaying onto a held 0.0), whose z exact arithmetic sends to 0 like
    ``(1−α)**(t/2)``: under ``2**-158/α`` (~5e-47 at RiskMetrics' 0.06; ~1e-140 on a hold at
    ordinary levels) once ``s`` leaves the normal range in the frame.

    Below ``α = 1`` exact arithmetic keeps ``s`` positive once the input has moved, and a moved
    step's deviation ``(1−α)·d`` nonzero: an ``s`` that rounds to 0.0 while it, or the step's
    deviation, is nonzero, and a deviation that rounds to 0.0 (``mu`` on the input, nothing left in
    ``lo``) after a nonzero step, are floored at the smallest subnormal — the deviation with that
    step's sign — so the z stays decided, imprecise in magnitude. An ``s`` that OVERFLOWED is
    carried forward: undefined from there on. At ``α = 1`` (the DSL refuses it) the mean is the last
    value and ``s`` IS 0: undefined throughout.
    """
    n = arr.shape[0]
    out = np.full(n, np.nan)
    if warmup < 1 or not (0.0 < alpha <= 1.0):
        return out
    bound = math.sqrt((1.0 - alpha) / alpha)
    seeded = False
    mu = 0.0
    lo = 0.0  # the part of the mean ``mu`` cannot represent: μ = mu + lo, exactly
    s = 0.0
    seen = 0
    lift = 0  # the frame's exponent: mu, lo, s (twice over) and x are held times 2**lift
    for i in range(n):
        raw = arr[i]
        if np.isnan(raw):
            continue
        x = raw
        if lift > 0:
            # the input is back in range: lower the frame (exact wherever the state is normal
            # there; what rounds is a decayed remnant the input's own deviation swamps)
            while lift > 0 and abs(raw) > math.ldexp(_EW_LOWER_AT, -lift):
                lift -= _LIFT
                mu = math.ldexp(mu, -_LIFT)
                lo = math.ldexp(lo, -_LIFT)
                s = math.ldexp(s, -2 * _LIFT)
            x = math.ldexp(raw, lift)
        if not seeded:
            seeded = True
            mu = x
            dev = 0.0
        else:
            d = (x - mu) - lo
            s_next = (1.0 - alpha) * (s + alpha * d * d)
            # exact arithmetic keeps s > 0 below alpha 1 once the input has moved: floored where
            # it rounds to 0.0 (round-to-nearest already holds it at a subnormal below alpha 0.5)
            if s_next == 0.0 and alpha < 1.0 and (s > 0.0 or d != 0.0):
                s_next = 5e-324
            s = s_next
            # TwoSum: mu + lo after the step is mu + (lo + alpha·d) before it, exactly
            t = lo + alpha * d
            hi = mu + t
            b = hi - mu
            lo = (mu - (hi - b)) + (t - b)
            mu = hi
            # the step's exact deviation (1 − alpha)·d is nonzero: floored where it rounded to 0.0
            if mu == x and lo == 0.0 and d != 0.0 and alpha < 1.0:
                lo = -5e-324 if d > 0.0 else 5e-324
            dev = (x - mu) - lo
        seen += 1
        # the variance nears the subnormal range with every value it is built from small: lift
        if (
            lift < _EW_MAX_LIFT
            and s < _EW_LIFT_VAR
            and max(abs(x), abs(mu), abs(dev)) < _EW_LIFT_AT
        ):
            lift += _LIFT
            mu = math.ldexp(mu, _LIFT)
            lo = math.ldexp(lo, _LIFT)
            s = math.ldexp(s, 2 * _LIFT)
            dev = math.ldexp(dev, _LIFT)
        if seen < warmup:
            continue
        if s <= 0.0 or not np.isfinite(s):
            continue
        z = dev / np.sqrt(s)
        if np.isfinite(z):
            out[i] = min(max(z, -bound), bound)
    return out


@njit(cache=True)
def ema_1d(arr: npt.NDArray[np.float64], alpha: float, warmup: int) -> npt.NDArray[np.float64]:
    """EMA with decay ``alpha`` (``ema_params``): seeded at the first finite value, NaN-skipping
    (the header's NaN-skipping state; at decay 1 every update is the input itself), NaN until
    ``warmup`` observations — the same warmup convention as the EMA inside ``zscore_ema``.

    The update is a convex combination, so its exact value lies between ``e`` and ``x`` — strictly,
    for ``alpha < 1``: it never reaches ``x``. The rounded one is held there, one ulp short of ``x``
    at the closest. Unguarded, rounding can leave the interval: a constant input drifts a few ulps
    off itself, and a held stretch can settle on the wrong side of the held value or ON it. The
    guard binds only where the rounded update leaves the open interval — every other step is
    bit-identical. The stated boundary: the side of a held value the EMA keeps is the one its
    rounded updates left it on — exact arithmetic's wherever the exact mean sits off the value by
    more than that rounding, the rounding's within it (``[0.1, 0.3, −0.09999999999999999]`` then
    0.05 at α 0.5: exactly 0.05 from bar 2, computed one ulp above, so ``x < ema(x)`` on every held
    bar)."""
    n = arr.shape[0]
    out = np.full(n, np.nan)
    if warmup < 1 or not (0.0 < alpha <= 1.0):
        return out
    e = np.nan
    seen = 0
    for i in range(n):
        x = arr[i]
        if np.isnan(x):
            continue
        if np.isnan(e):
            e = x
        else:
            v = alpha * x + (1.0 - alpha) * e
            lo = min(e, x)
            hi = max(e, x)
            v = lo if v < lo else (hi if v > hi else v)
            # The exact update never reaches x (alpha < 1): a rounded landing on x keeps the nearest
            # value on e's side instead.
            if v == x and e != x and alpha < 1.0:
                v = np.nextafter(x, e)
            e = v
        seen += 1
        if seen >= warmup:
            out[i] = e
    return out


@njit(cache=True)
def first_true_1d(
    value: npt.NDArray[np.bool_],
    init: npt.NDArray[np.bool_],
    defined: npt.NDArray[np.bool_],
    cooldown: int,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """False→true transitions of a child's firing mask, warmup-safe. Returns
    ``(out, defined_out)``.

    Operates on the child's ``value`` and ``init``: only initialized bars participate. The first
    True after warmup does NOT fire — ``seen_false`` must latch on an initialized False first.
    ``cooldown`` suppresses re-fires for that many bars after a fire (0 = every eligible
    transition).

    ``defined`` marks bars where the child's truth is KNOWN. A hole (``init & ~defined``) could have
    been either value, and whether a later True is a false→true edge — or falls inside a cooldown
    the hole may have armed — can depend on it for as long as the completions' machines stay apart.
    So the kernel carries EVERY completion forward: the set of machine states ``(prev, seen_false,
    cool_left)`` some completion of the holes so far is in, each advanced under the known value on a
    defined bar and under both values on a hole.

    ``out`` is True where every world fires; ``defined_out`` is True exactly where every world
    agrees on fire/no-fire — however far from the hole that is (a hole that may have shifted an
    alternating child's cooldown phase leaves the worlds disagreeing on every other bar for good:
    genuinely unknowable, and the ledger then refuses — the fail-closed direction).

    The set re-converges wherever the completions' machines meet (e.g. after a run of
    ``max(1, cooldown)`` defined Falses); a fire every world agrees on follows that, never causes it
    — every world fires only when every world is in the one ARMED state ``(F, T, 0)``. Warmup resets
    it to the one warmup state (warmup wins over a hole: it is vacuously defined). A hole-free
    series is a single world, i.e. the deterministic machine, bit for bit.

    A hole bar is therefore decided (False) where no world could fire on it — every world cooling
    down, already True, or not yet past its first False — and at ``cooldown == 0`` a bar right after
    a hole is undefined only if it is True. A hole whose worlds agree on every bar — the hole bar
    included — until they re-converge is ABSORBED, as Kleene ``F∧U = F`` absorbs an operand's.
    Deciding the hole bar is not enough for that: a hole no world could fire on is absorbed where
    every world's cooldown runs on past it (the later cooldown bars overwrite the ``prev`` it wrote)
    or a decided False follows it (every free world then lands on ``(F, T)``); otherwise a True
    right after it is an edge in exactly the hole's False completion.

    Representation (exact; O(1) amortized per bar): a COOLING world ignores ``prev`` (every
    cooldown bar overwrites it before it is read) and has ``seen_false`` set (it fired), so its
    fire bar alone identifies it. Every world that fires on a bar lands in that one state, so a
    bar pushes at most one fire bar — in bar order: the cooling worlds form a FIFO — and pops at
    most one, the world whose cooldown ends on it (``i - fire == cooldown``, which cannot
    overflow), free from the next bar with this bar's value as ``prev``. The FIFO is a growable
    ring buffer; the FREE worlds are a 4-bit set over ``(prev, seen_false)``. The live set holds
    at most ``4 + cooldown`` worlds and the buffer at most ``min(cooldown, bars)`` fire bars —
    nothing is sized by ``cooldown`` up front.
    """
    n = value.shape[0]
    out = np.zeros(n, dtype=np.bool_)
    defined_out = np.ones(n, dtype=np.bool_)
    # Free worlds: bit ``1 << (2*prev + seen_false)`` — 1 is the warmup state (F, F), 2 the one
    # ARMED state (F, T) a True fires, 4 is (T, F) and 8 is (T, T).
    free = 1
    fires = np.empty(8, dtype=np.int64)  # cooling worlds' fire bars, ascending from `head`
    head = 0
    size = 0
    for i in range(n):
        if not init[i]:
            # Warmup: do not arm a transition from pre-init False, and forget every world.
            # Vacuously defined — the caller's `init` mask already excludes these bars.
            free = 1
            head = 0
            size = 0
            continue
        known = defined[i]
        may_true = value[i] or not known
        may_false = not value[i] or not known
        armed = (free & 2) != 0
        some_fire = armed and may_true
        all_fire = some_fire and known and free == 2 and size == 0
        out[i] = all_fire
        defined_out[i] = all_fire or not some_fire
        nxt = 0
        if may_false and free != 0:
            nxt |= 2  # a False latches seen_false, whatever the free world
        if may_true:
            if free & 5:
                nxt |= 4  # (F, F) and (T, F) cannot fire on a True: they move to (T, F)
            if free & 8:
                nxt |= 8
        if size > 0 and i - fires[head] == cooldown:
            # The oldest cooling world takes its last cooldown step on this bar and is free from
            # the next, with this bar's value as prev.
            head = (head + 1) % fires.shape[0]
            size -= 1
            if may_false:
                nxt |= 2
            if may_true:
                nxt |= 8
        if some_fire:
            if cooldown <= 0:
                nxt |= 8
            else:
                if size == fires.shape[0]:
                    grown = np.empty(2 * size, dtype=np.int64)
                    for k in range(size):
                        grown[k] = fires[(head + k) % size]
                    fires = grown
                    head = 0
                fires[(head + size) % fires.shape[0]] = i
                size += 1
        free = nxt
    return out, defined_out


# =============================================================================
# The event family — Series reads off a Condition's firing mask.
#
# Shared definition (``dsl.nodes``): the EVENT is the firing mask ``value & init & defined``;
# ``s(t)`` is the latest bar <= t at which it fired, the current bar INCLUDED; latest wins. Before
# the first event there is none, which is warmup (``s = -1`` while ``known``); after a post-warmup
# HOLE in the condition (``init & ~defined``) the latest event is UNKNOWN (``s = -1``, ``~known``)
# until the next defined event — the callers turn that into "initialized but NaN", the ledgered
# form, never silent warmup. Every kernel is a causal function of the inputs through ``t``.
# =============================================================================


@njit(cache=True)
def latest_event_1d(
    fired: npt.NDArray[np.bool_], defined: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """``(s_idx, known)`` per bar: the latest event index (−1 when there is none or it is
    unknown) and whether it is KNOWN (False only after a post-warmup hole, until the
    next defined event).

    ``fired`` is the condition's firing mask, ``defined`` its own channel. Warmup needs no branch of
    its own: it is a prefix (init is a latch) where the mask is False and every bar defined, so it
    reads "no event yet", known. A defined non-event bar after a hole stays unknown — whether an
    event fell inside the hole is exactly what cannot be known."""
    n = fired.shape[0]
    s_idx = np.full(n, -1, dtype=np.int64)
    known_out = np.ones(n, dtype=np.bool_)
    s = -1
    known = True
    for t in range(n):
        if not defined[t]:
            known = False
        elif fired[t]:
            s = t
            known = True
        s_idx[t] = s if known else -1
        known_out[t] = known
    return s_idx, known_out


@njit(cache=True)
def latest_event_apply(
    fired: npt.NDArray[np.bool_], defined: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """2-D :func:`latest_event_1d`, per column."""
    rows, cols = fired.shape
    s_idx = np.empty((rows, cols), dtype=np.int64)
    known = np.empty((rows, cols), dtype=np.bool_)
    for j in range(cols):
        s_idx[:, j], known[:, j] = latest_event_1d(fired[:, j], defined[:, j])
    return s_idx, known


def bars_since_event_apply(s_idx: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
    """``t − s(t)`` where the latest event is known and exists (0 on the event bar); NaN
    otherwise."""
    s = np.asarray(s_idx, dtype=np.int64)
    t = np.arange(s.shape[0], dtype=np.int64).reshape(-1, *([1] * (s.ndim - 1)))
    return np.where(s >= 0, (t - s).astype(float), np.nan)


def event_value_apply(
    arr: npt.NDArray[np.float64], s_idx: npt.NDArray[np.int64]
) -> npt.NDArray[np.float64]:
    """``x[s(t)]`` — the input's value AT the latest event, held until the next one; NaN where there
    is no known latest event or the input was NaN on the event bar (a later hole in the input is
    irrelevant: the snapshot was taken)."""
    x = np.asarray(arr, dtype=float)
    s = np.asarray(s_idx, dtype=np.int64)
    if x.shape != s.shape:
        raise ValueError(f"event_value shape mismatch: {x.shape} vs {s.shape}")
    taken = np.take_along_axis(x, np.maximum(s, 0), axis=0)
    return np.where((s >= 0) & np.isfinite(taken), taken, np.nan)


@njit(cache=True)
def _expansion_add(
    p: npt.NDArray[np.float64], m: int, x: float
) -> tuple[npt.NDArray[np.float64], int, bool]:
    """Add ``x`` into the non-overlapping partials ``p[:m]`` of an exact running sum — Shewchuk's
    grow-expansion, the ``math.fsum`` algorithm: the sum of the partials is the sum of every
    value added, with no bit lost. Returns the partials (grown when full), their count, and
    whether an intermediate sum left the double range (the running sum then has no value)."""
    i = 0
    for k in range(m):
        y = p[k]
        if abs(x) < abs(y):
            x, y = y, x
        hi = x + y
        if not np.isfinite(hi):
            return p, m, True
        lo = y - (hi - x)
        if lo != 0.0:
            p[i] = lo
            i += 1
        x = hi
    if x != 0.0:
        if i == p.shape[0]:
            grown = np.empty(2 * p.shape[0])
            grown[:i] = p[:i]
            p = grown
        p[i] = x
        i += 1
    return p, i, False


@njit(cache=True)
def _expansion_value(p: npt.NDArray[np.float64], m: int) -> float:
    """The correctly rounded value of the partials ``p[:m]`` (:func:`_expansion_add`) —
    ``math.fsum``'s final step, its half-even correction across partials included."""
    if m == 0:
        return 0.0
    n = m - 1
    hi = float(p[n])
    lo = 0.0
    while n > 0:
        x = hi
        n -= 1
        y = p[n]
        hi = x + y
        lo = y - (hi - x)
        if lo != 0.0:
            break
    if n > 0 and ((lo < 0.0 and p[n - 1] < 0.0) or (lo > 0.0 and p[n - 1] > 0.0)):
        y = lo * 2.0
        x = hi + y
        if y == x - hi:
            hi = x
    return hi


@njit(cache=True)
def _even(q: float) -> bool:
    """Whether the double ``q`` has an even significand — the neighbour a tie rounds to."""
    fr, e = math.frexp(q)
    return int(math.ldexp(abs(fr), min(53, e + 1074))) % 2 == 0


@njit(cache=True)
def _two_product(a: float, b: float) -> tuple[float, float]:
    """``(p, e)``: ``p = fl(a·b)`` and its error ``e``, ``a·b = p + e`` EXACTLY — Dekker's
    product of the factors' Veltkamp halves (:data:`_SPLITTER`). Exact wherever neither factor
    reaches :data:`_SPLIT_MAX` (whose split can overflow), ``p`` is finite, and the factors'
    lowest bits multiply to no less than the smallest subnormal, so no partial product loses
    one: a count times any double (:func:`_expansion_quotient`, :func:`_rolling_exact_1d`), and
    every product in the correlation frame (:data:`_CORR_TOP`)."""
    p = a * b
    t = a * _SPLITTER
    ah = t - (t - a)
    al = a - ah
    t = b * _SPLITTER
    bh = t - (t - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@njit(cache=True)
def _expansion_quotient(p: npt.NDArray[np.float64], m: int, k: int) -> float:
    """``Σp[:m] / k`` correctly rounded — the partials' exact sum over a count ``k`` (an integer in
    ``1 .. 2**53``), rounded ONCE: the header's exact mean. ``fl(fl(S) / k)``, the rounded sum over
    the count, is within 1.5 ulp of the mean yet not always one of its two neighbours.

    ``q = fl(fl(S) / k)`` is corrected off the EXACT residual ``R = S − k·q``: the mean is
    ``q + R/k``, so it rounds to the neighbour of ``q`` toward ``R`` wherever ``|R|`` passes ``k``
    times half the gap to it, to the even one of the two exactly there, and to ``q`` otherwise —
    stepped until that holds (one step in every case tried; a binade boundary could take two).

    ``R`` is ``(S − fl(S)) + d``: the sum's own residue, an expansion like ``p``, plus
    ``d = fl(S) − k·q``, ONE double (a multiple of ``ulp(q)`` under ``k·ulp(q)/2``) read off
    Dekker's product of ``q``'s Veltkamp halves and ``k``'s in a frame scaled by :data:`_SPLIT_DOWN`
    from ``|fl(S)| ≥`` :data:`_SPLIT_MAX`, where the splitter's product — and ``k·q`` itself — can
    leave the double range while the mean has one: a residual formed in the input frame would then
    read the sum itself and step toward it for good.

    The residual is carried doubled, against ``k`` times the gap, wherever twice the sum cannot
    overflow, and plain against ``k`` times the exact half-gap past that (``q`` is normal there);
    nothing added to it leaves the range — ``fl(S)`` against partials below its half-ulp, then ``d``
    and the half-gaps. Non-finite where ``fl(S)`` is. ``p`` is left as it was."""
    hi = _expansion_value(p, m)
    q = hi / k
    if k == 1 or not np.isfinite(q):
        return q
    s = 1.0 if abs(hi) < _SPLIT_MAX else _SPLIT_DOWN
    kq, err = _two_product(q * s, float(k))  # k·q·s = kq + err exactly
    d = ((hi * s - kq) - err) / s  # fl(S) − k·q, a double: every step exact
    c = 2.0 if abs(hi) < 2.0**1022 else 1.0
    r = np.empty(m + 3)
    for i in range(m):
        r[i] = c * p[i]
    r, n, _ = _expansion_add(r, m, -c * hi)
    r, n, _ = _expansion_add(r, n, c * d)
    rv = _expansion_value(r, n)  # the residual's sign, exact
    if rv == 0.0:
        return q
    toward = np.inf if rv > 0.0 else -np.inf
    while True:
        nb = np.nextafter(q, toward)
        half_gap = k * ((nb - q) * (c / 2.0))  # a power of two times k: exact
        r, n, _ = _expansion_add(r, n, -half_gap)
        d = _expansion_value(r, n)
        if d == 0.0:
            return q if _even(q) else nb
        if (d > 0.0) != (rv > 0.0):
            return q
        q = nb
        r, n, _ = _expansion_add(r, n, -half_gap)


@njit(cache=True)
def _rolling_exact_1d(
    a: npt.NDArray[np.float64], window: int, deviation: bool
) -> npt.NDArray[np.float64]:
    """Per trailing ``window`` of ``a``, at its last bar ``x``: the correctly rounded MEAN — the
    window's exact sum ``S`` over ``window``, rounded once (:func:`_expansion_quotient`) — or, with
    ``deviation``, ``x``'s correctly rounded deviation from it, ``x − S/window``: the numerator
    ``window·x − S`` summed exactly (``window·x`` as :func:`_two_product`'s two doubles) and rounded
    once over ``window``. NaN unless the window holds ``window`` finite values, and a deviation
    where ``|x|`` reaches :data:`_SPLIT_MAX` or ``window·x`` is not finite — a VARYING window there
    has deviations past the variance's range anyway.

    One SLIDING expansion (:func:`_expansion_add`): each bar takes back the value leaving the
    window and adds its own, so the partials hold the window's exact sum — O(rows) whatever the
    window, where a fresh ``math.fsum`` per window would be O(rows × window). An intermediate
    sum that leaves the double range (members near it) leaves the partials without a value: they
    are rebuilt from the window on its next full bar, and the window is NaN while that rebuild
    overflows too (``math.fsum`` raises there)."""
    n = a.shape[0]
    out = np.full(n, np.nan)
    p = np.empty(8)  # the window's partials, exact while not stale
    q = np.empty(10)  # a deviation's numerator: −p plus window·x's two parts
    m = 0
    n_finite = 0
    stale = False
    for i in range(n):
        if i >= window:
            leaving = a[i - window]
            if np.isfinite(leaving):
                n_finite -= 1
                if not stale:
                    p, m, stale = _expansion_add(p, m, -leaving)
        x = a[i]
        if np.isfinite(x):
            n_finite += 1
            if not stale:
                p, m, stale = _expansion_add(p, m, x)
        if n_finite < window:
            continue
        if stale:
            m = 0
            stale = False
            for j in range(i - window + 1, i + 1):
                p, m, stale = _expansion_add(p, m, a[j])
                if stale:
                    break
        if stale:
            continue
        if not deviation:
            out[i] = _expansion_quotient(p, m, window)
            continue
        if abs(x) >= _SPLIT_MAX or not np.isfinite(window * x):
            continue
        if q.shape[0] < m + 2:
            q = np.empty(m + 2)
        for c in range(m):
            q[c] = -p[c]
        hi, lo = _two_product(float(window), x)
        q, nq, over = _expansion_add(q, m, hi)
        if not over:
            q, nq, over = _expansion_add(q, nq, lo)
        if not over:
            out[i] = _expansion_quotient(q, nq, window)
    return out


@njit(cache=True)
def _rolling_exact_means(a: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
    """2-D :func:`_rolling_exact_1d` means, per column."""
    out = np.empty_like(a)
    for j in range(a.shape[1]):
        out[:, j] = _rolling_exact_1d(a[:, j], window, False)
    return out


@njit(cache=True)
def _rolling_exact_deviations(a: npt.NDArray[np.float64], window: int) -> npt.NDArray[np.float64]:
    """2-D :func:`_rolling_exact_1d` deviations, per column."""
    out = np.empty_like(a)
    for j in range(a.shape[1]):
        out[:, j] = _rolling_exact_1d(a[:, j], window, True)
    return out


#: The frame an exact correlation's moments are summed in, per leg and window
#: (:func:`_rolling_corr_1d`): the window's largest magnitude scaled by a power of two into
#: ``[2**399, 2**400)``. Members at or above :data:`_CORR_FLOOR` there are multiples of
#: ``2**-532``, so every product of them, or of the sums' partials, lies on a ``2**-1064`` grid and
#: :func:`_two_product` holds it exactly; no sum, square or moment passes ``2**863`` at any window
#: up to the bar-count ceiling, so no expansion addition overflows. A nonzero member below the
#: floor — ``2**-880`` of its window's largest — has no exact square there: the window is NaN.
_CORR_TOP = 400
_CORR_FLOOR = 2.0**-480
#: Past this magnitude a correlation may be an exactly collinear window's ±1 read through the
#: roundings of its three moments and of the ratio, which miss it by under five half-ulps of 1:
#: a ratio between it and ±1 has its window tested for collinearity (:func:`_collinear`) and
#: reads exactly ±1 if every pair lies on one line — a ratio at or past ±1 reads it already,
#: through the clip.
_CORR_UNIT_BAND = 1.0 - 2.0**-48


@njit(cache=True)
def _add_product(
    p: npt.NDArray[np.float64], m: int, u: float, v: float
) -> tuple[npt.NDArray[np.float64], int]:
    """``u·v`` added into the partials ``p[:m]`` exactly, as :func:`_two_product`'s two doubles
    (inside the correlation frame, where no addition can overflow)."""
    hi, lo = _two_product(u, v)
    p, m, _ = _expansion_add(p, m, hi)
    p, m, _ = _expansion_add(p, m, lo)
    return p, m


@njit(cache=True)
def _framed_moment(
    k: int,
    x: npt.NDArray[np.float64],
    mx: int,
    y: npt.NDArray[np.float64],
    my: int,
    z: npt.NDArray[np.float64],
    mz: int,
    acc: npt.NDArray[np.float64],
) -> tuple[float, npt.NDArray[np.float64]]:
    """``k·X − Y·Z`` rounded once, for the exact sums the partials ``x[:mx]``, ``y[:my]`` and
    ``z[:mz]`` hold: every product of partials exact (:func:`_add_product`), all of them summed
    into the one expansion ``acc`` (scratch, returned grown) and rounded by
    :func:`_expansion_value`."""
    n = 0
    for i in range(mx):
        acc, n = _add_product(acc, n, float(k), x[i])
    for i in range(my):
        for j in range(mz):
            acc, n = _add_product(acc, n, -y[i], z[j])
    return _expansion_value(acc, n), acc


@njit(cache=True)
def _two_difference(x: float, y: float) -> tuple[float, float]:
    """``(d, e)``: ``d = fl(x − y)`` and its error ``e``, ``x − y = d + e`` EXACTLY — Knuth's
    two-sum."""
    d = x - y
    t = d - x
    return d, (x - (d - t)) - (y + t)


@njit(cache=True)
def _collinear(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    first: int,
    last: int,
    fa: int,
    fb: int,
) -> bool:
    """Whether every pair of the window ``[first, last]`` lies on one line, EXACTLY — the one window
    whose correlation is ±1, the case of equality in Cauchy–Schwarz (:func:`_rolling_corr_1d`: every
    pair finite and framed as ``ldexp(x, f)`` with no member below :data:`_CORR_FLOOR`, the ``a``
    leg varying). The pairs lie on the line through the first pair and the first ``r`` whose ``a``
    differs from it iff ``(b_j − b_0)·(a_r − a_0) = (b_r − b_0)·(a_j − a_0)`` at every ``j``. Each
    difference is exact as two doubles (:func:`_two_difference`) and every product of them exact
    (the framed members are multiples of ``2**-532``, :data:`_CORR_TOP`): where all four differences
    are single doubles the two sides are equal iff their :func:`_two_product` pairs are, and
    otherwise iff the expansion of their difference holds no partial — :func:`_expansion_add` stores
    none that is zero. O(window)."""
    xa0 = math.ldexp(a[first], fa)
    xb0 = math.ldexp(b[first], fb)
    r = first + 1
    while a[r] == a[first]:
        r += 1
    da, da_e = _two_difference(math.ldexp(a[r], fa), xa0)
    db, db_e = _two_difference(math.ldexp(b[r], fb), xb0)
    acc = np.empty(16)
    for j in range(first + 1, last + 1):
        ea, ea_e = _two_difference(math.ldexp(a[j], fa), xa0)
        eb, eb_e = _two_difference(math.ldexp(b[j], fb), xb0)
        if da_e == 0.0 and db_e == 0.0 and ea_e == 0.0 and eb_e == 0.0:
            p, e = _two_product(eb, da)
            q, f = _two_product(db, ea)
            if p != q or e != f:
                return False
            continue
        n = 0
        for u in (eb, eb_e):
            for v in (da, da_e):
                acc, n = _add_product(acc, n, u, v)
        for u in (db, db_e):
            for v in (ea, ea_e):
                acc, n = _add_product(acc, n, -u, v)
        if n > 0:
            return False
    return True


@njit(cache=True)
def _corr_frame(v: float) -> int:
    """The power of two scaling ``|v|`` into ``[2**(_CORR_TOP − 1), 2**_CORR_TOP)`` — 0 for 0."""
    return 0 if v == 0.0 else _CORR_TOP - math.frexp(v)[1]


@njit(cache=True)
def _sqrt_product(a: float, b: float) -> float:
    """``sqrt(a·b)`` of two positive NORMAL doubles — two variances — overflow- and
    underflow-safe: the direct ``sqrt(a·b)`` wherever the product is a normal double, bit for
    bit; elsewhere it overflowed or fell below the normal range (to 0.0 or a subnormal, a
    precision loss neither factor has), so each factor's exponent is taken out first (``frexp``,
    made even so the root halves it exactly) and put back after the root (``ldexp``). Power-of-two
    scaling of a normal factor never rounds, so the result is EXACTLY the direct form's value in
    an unbounded exponent range — not ``sqrt(a)·sqrt(b)``, which rounds twice and puts
    ``corr(x, x)`` one ulp off 1.0 on about half of all scales."""
    p = a * b
    if MIN_NORMAL <= p < math.inf:
        return math.sqrt(p)
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    ma, ea = math.ldexp(ma, ea & 1), ea - (ea & 1)
    mb, eb = math.ldexp(mb, eb & 1), eb - (eb & 1)
    return math.ldexp(math.sqrt(ma * mb), (ea + eb) // 2)


@njit(cache=True)
def _rolling_corr_1d(
    a: npt.NDArray[np.float64],
    b: npt.NDArray[np.float64],
    window: int,
    out: npt.NDArray[np.float64],
) -> None:
    """At the last bar of each trailing ``window`` of the pair ``(a, b)``, into ``out`` (left as
    given elsewhere): the correlation ``cov / sqrt(va·vb)`` (:func:`_sqrt_product`) clipped to
    ``[−1, 1]`` — exactly ±1 where the window is collinear (:func:`_collinear`, tested past
    :data:`_CORR_UNIT_BAND`) — its moments ``va = k·Σa² − (Σa)²``, ``vb = k·Σb² − (Σb)²`` and ``cov
    = k·Σab − ΣaΣb`` (``k²`` times the population variances and covariance) those of the legs scaled
    into their frames (:data:`_CORR_TOP`), each EXACT and rounded once (:func:`_framed_moment`) —
    wherever the window holds ``window`` finite pairs, no nonzero member below :data:`_CORR_FLOOR`
    in its frame, and two varying legs (a nonzero variance there is at least ``2**692``: normal).

    Five SLIDING expansions — Σa, Σb, Σa², Σb², Σab, every product as :func:`_two_product`'s two
    doubles — take back the pair leaving the window and add the one entering, O(rows) whatever
    the window. Each leg's frame follows its window's largest magnitude, the head of a monotonic
    deque of the finite pairs' bars; where either frame moves (that magnitude changed binade) the
    five expansions are rebuilt from the window in the new frames, O(window), and the members
    below the floor recounted, so every window's moments are its own whatever came before it."""
    n = a.shape[0]
    sa = np.empty(8)
    sb = np.empty(8)
    qa = np.empty(8)
    qb = np.empty(8)
    ab = np.empty(8)
    acc = np.empty(16)
    msa = msb = mqa = mqb = mab = 0
    dqa = np.empty(n, dtype=np.int64)  # bars of the window's finite pairs, |a| strictly falling
    dqb = np.empty(n, dtype=np.int64)
    ha = ta = hb = tb = 0
    fa = fb = 0  # the legs' frames: a member enters the sums as ldexp(x, f)
    pairs = 0  # finite pairs in the window
    tiny = 0  # nonzero members below the floor in their frames (scaled down to 0.0 included)
    for i in range(n):
        first = i - window + 1
        if first > 0:
            j = first - 1  # the pair leaving the window
            if np.isfinite(a[j]) and np.isfinite(b[j]):
                pairs -= 1
                xa = math.ldexp(a[j], fa)
                xb = math.ldexp(b[j], fb)
                if a[j] != 0.0 and abs(xa) < _CORR_FLOOR:
                    tiny -= 1
                if b[j] != 0.0 and abs(xb) < _CORR_FLOOR:
                    tiny -= 1
                sa, msa, _ = _expansion_add(sa, msa, -xa)
                sb, msb, _ = _expansion_add(sb, msb, -xb)
                qa, mqa = _add_product(qa, mqa, -xa, xa)
                qb, mqb = _add_product(qb, mqb, -xb, xb)
                ab, mab = _add_product(ab, mab, -xa, xb)
        if np.isfinite(a[i]) and np.isfinite(b[i]):
            pairs += 1
            while ta > ha and abs(a[dqa[ta - 1]]) <= abs(a[i]):
                ta -= 1
            dqa[ta] = i
            ta += 1
            while tb > hb and abs(b[dqb[tb - 1]]) <= abs(b[i]):
                tb -= 1
            dqb[tb] = i
            tb += 1
        while ha < ta and dqa[ha] < first:
            ha += 1
        while hb < tb and dqb[hb] < first:
            hb += 1
        ga = _corr_frame(a[dqa[ha]]) if ha < ta else 0
        gb = _corr_frame(b[dqb[hb]]) if hb < tb else 0
        start = i  # add the entering pair — or, the frame moved, the whole window afresh
        if ga != fa or gb != fb:
            fa, fb = ga, gb
            msa = msb = mqa = mqb = mab = 0
            tiny = 0
            start = max(first, 0)
        for j in range(start, i + 1):
            if np.isfinite(a[j]) and np.isfinite(b[j]):
                xa = math.ldexp(a[j], fa)
                xb = math.ldexp(b[j], fb)
                if a[j] != 0.0 and abs(xa) < _CORR_FLOOR:
                    tiny += 1
                if b[j] != 0.0 and abs(xb) < _CORR_FLOOR:
                    tiny += 1
                sa, msa, _ = _expansion_add(sa, msa, xa)
                sb, msb, _ = _expansion_add(sb, msb, xb)
                qa, mqa = _add_product(qa, mqa, xa, xa)
                qb, mqb = _add_product(qb, mqb, xb, xb)
                ab, mab = _add_product(ab, mab, xa, xb)
        if first < 0 or pairs < window or tiny > 0:
            continue
        va, acc = _framed_moment(window, qa, mqa, sa, msa, sa, msa, acc)
        vb, acc = _framed_moment(window, qb, mqb, sb, msb, sb, msb, acc)
        if va > 0.0 and vb > 0.0:
            cov, acc = _framed_moment(window, ab, mab, sa, msa, sb, msb, acc)
            corr = cov / _sqrt_product(va, vb)
            if _CORR_UNIT_BAND < abs(corr) < 1.0 and _collinear(a, b, first, i, fa, fb):
                corr = math.copysign(1.0, cov)
            out[i] = min(max(corr, -1.0), 1.0)


@njit(cache=True)
def _rolling_corr(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64], window: int
) -> npt.NDArray[np.float64]:
    """2-D :func:`_rolling_corr_1d` per column pair, NaN where a window has no correlation."""
    out = np.full(a.shape, np.nan)
    for j in range(a.shape[1]):
        _rolling_corr_1d(a[:, j], b[:, j], window, out[:, j])
    return out


#: Veltkamp's splitter for a double's 53 bits, ``2**27 + 1``: ``x = hi + lo`` with each half at
#: most 26 significant bits, so its product with a member count below ``2**26`` is exact.
_SPLITTER = 134217729.0
#: From this magnitude a row's sum can leave the double range on the way, and a member's — or a
#: rounded sum's quotient's — split or product with the count can overflow: such a row is summed,
#: and such a quotient's residual read, in a frame scaled by :data:`_SPLIT_DOWN`
#: (:func:`_row_expansion`, :func:`_expansion_quotient`).
_SPLIT_MAX = 2.0**996
_SPLIT_DOWN = 2.0**-28


@njit(cache=True)
def _row_expansion(
    v: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_], p: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], int, float, bool]:
    """The exact sum of the row ``v``'s ``finite`` members as partials (:func:`_expansion_add`) in
    the row's frame: ``(p, m, scale, over)``. A row whose largest member reaches ``2**996`` is
    summed times ``scale = 2**-28`` — a frame read off the members' magnitudes, so the same in any
    member order, where a direct sum leaves the double range on the way in one order and not in
    another. ``over`` where a member marked finite is not (a value lifted past the range), or where
    the frame cannot hold a member exactly (``x · 2**-28`` rounds below ``2**-1046``): no sum, mean
    or deviation over the row is read off a rounded member."""
    scale = 1.0
    for c in range(v.shape[0]):
        if finite[c] and abs(v[c]) >= _SPLIT_MAX:
            scale = _SPLIT_DOWN
    m = 0
    for c in range(v.shape[0]):
        if finite[c]:
            x = v[c] * scale
            if not np.isfinite(x) or x / scale != v[c]:
                return p, m, scale, True
            p, m, over = _expansion_add(p, m, x)
            if over:
                return p, m, scale, True
    return p, m, scale, False


@njit(cache=True)
def _frame_quotient(p: npt.NDArray[np.float64], m: int, k: int, scale: float) -> float:
    """``Σp[:m] / k`` correctly rounded in the INPUT frame (:func:`_expansion_quotient`), the
    partials holding the sum in the frame ``scale`` (:func:`_row_expansion`): scaled back
    (exactly, in place) wherever the rounded sum is representable there, so the quotient rounds
    once at the input frame's grid — divided inside the frame, a quotient below ``2**-994`` would
    round at the frame's subnormal grid; divided inside the frame and scaled back where it is not
    (a mean, or a deviation, whose numerator is past the range: the quotient there is far above
    the subnormal range, so scaling commutes with its rounding)."""
    if np.isfinite(_expansion_value(p, m) / scale):
        for i in range(m):
            p[i] /= scale
        return _expansion_quotient(p, m, k)
    return _expansion_quotient(p, m, k) / scale


@njit(cache=True)
def _row_exact_sums(
    a: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    """``(rows,)``: the correctly rounded sum of each row's ``finite`` members — one expansion per
    row (:func:`_row_expansion`), in any member order — 0.0 on an empty row; NaN where the exact
    sum leaves the double range, a member marked finite is not, or the row's frame cannot hold a
    member exactly."""
    rows = a.shape[0]
    out = np.full(rows, np.nan)
    p = np.empty(8)
    for r in range(rows):
        p, m, scale, over = _row_expansion(a[r], finite[r], p)
        if not over:
            s = _expansion_value(p, m) / scale
            if np.isfinite(s):
                out[r] = s
    return out


@njit(cache=True)
def _row_square_sums(
    dev: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    """``(rows,)``: the correctly rounded sum of each row's ``finite`` members' rounded squares
    ``fl(dev²)`` — one expansion per row (:func:`_expansion_add`), in any member order. The terms
    are non-negative, so a running sum leaves the double range only where the sum does and the row
    needs no frame (:func:`_row_expansion`'s cannot hold a square below its grid beside one past
    ``2**996``). 0.0 on an empty row; NaN where a square or the sum is not finite."""
    rows, cols = dev.shape
    out = np.full(rows, np.nan)
    p = np.empty(8)
    for r in range(rows):
        m = 0
        over = False
        for c in range(cols):
            if finite[r, c]:
                x = dev[r, c] * dev[r, c]
                if not np.isfinite(x):
                    over = True
                    break
                p, m, over = _expansion_add(p, m, x)
                if over:
                    break
        if not over:
            out[r] = _expansion_value(p, m)
    return out


@njit(cache=True)
def cross_deviations(
    a: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    """``(rows × members)``: each ``finite`` member's deviation from its row's mean, ``x − S/k`` for
    the exact sum ``S`` of the row's ``k`` finite members — the numerator ``k·x − S`` summed EXACTLY
    (:func:`_expansion_add`, with ``k·x`` the products of ``x``'s two Veltkamp halves, each an exact
    double) and rounded once over ``k`` (:func:`_frame_quotient`): ``cross_demean``'s values and the
    runner's ``cross_mean`` excesses. Every deviation is the exact one correctly rounded, whatever
    the members' order or magnitudes: a row whose largest member reaches ``2**996`` (where the split
    or ``k·x`` can overflow) is computed in :func:`_row_expansion`'s frame and divided back in the
    input frame; a deviation past the double range is ``±inf`` there, for the caller to test. NaN
    off the finite members, on every member of a row whose frame cannot hold one of them exactly,
    and on a row whose exact numerator leaves the double range (none can at fewer than ``2**26``
    members)."""
    rows, cols = a.shape
    out = np.full((rows, cols), np.nan)
    p = np.empty(8)
    q = np.empty(8)
    for r in range(rows):
        k = 0
        for c in range(cols):
            if finite[r, c]:
                k += 1
        p, m, scale, over = _row_expansion(a[r], finite[r], p)
        if over:
            continue
        if q.shape[0] < p.shape[0]:
            q = np.empty(p.shape[0])
        for c in range(cols):
            if not finite[r, c]:
                continue
            for i in range(m):
                q[i] = -p[i]
            x = a[r, c] * scale
            t = x * _SPLITTER
            hi = t - (t - x)
            q, n, over = _expansion_add(q, m, k * hi)
            if not over:
                q, n, over = _expansion_add(q, n, k * (x - hi))
            if not over:
                out[r, c] = _frame_quotient(q, n, k, scale)
    return out


@njit(cache=True)
def cross_means(
    a: npt.NDArray[np.float64], finite: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    """``(rows,)``: each row's exact mean over its ``finite`` members — ``cross_agg``'s ``mean`` and
    the runner's ``cross_mean`` benchmark leg — a row whose members all share one value reading that
    value. A row whose largest member reaches ``2**996`` is summed in :func:`_row_expansion`'s frame
    and divided back in the input frame (:func:`_frame_quotient`), so a row of finite members never
    loses its mean to a sum past the double range. NaN on an empty row and on one whose frame cannot
    hold a member exactly."""
    rows, cols = a.shape
    out = np.full(rows, np.nan)
    p = np.empty(8)
    for r in range(rows):
        k = 0
        lo = np.inf
        hi = -np.inf
        for c in range(cols):
            if finite[r, c]:
                k += 1
                lo = min(lo, a[r, c])
                hi = max(hi, a[r, c])
        if k == 0:
            continue
        if lo == hi:
            out[r] = hi
            continue
        p, m, scale, over = _row_expansion(a[r], finite[r], p)
        if not over:
            out[r] = _frame_quotient(p, m, k, scale)
    return out


@njit(cache=True)
def event_agg_1d(
    fired: npt.NDArray[np.bool_],
    init: npt.NDArray[np.bool_],
    defined: npt.NDArray[np.bool_],
    x: npt.NDArray[np.float64],
    mode: int,
) -> npt.NDArray[np.float64]:
    """``agg(x[s(t) .. t])`` — the running aggregate since the latest event, reset AT each event
    (the event bar included). ``mode`` 0 = sum, 1 = max, 2 = min, 3 = mean (sum / (t − s + 1)).

    The running sum is EXACT: it is kept as non-overlapping partials (:func:`_expansion_add`) and
    read correctly rounded on every bar — ``math.fsum`` of ``x[s .. t]`` — as is the mean, that
    exact sum over the count rounded once (:func:`_expansion_quotient`). A plain ``acc += v`` loses
    a term a larger one swallows and never gets it back when that term cancels.

    STRICT finite guard, the ``rolling_agg`` rule: one NaN input bar inside ``[s, t]`` POISONS the
    aggregate until the next event. A warmup bar carries no state; a hole bar makes the latest event
    unknown (nothing is emitted until the next defined event, and the hole bar itself never
    contributes). Only finite results are emitted: a sum whose running partials leave the double
    range reads NaN until the next event (as does a mean that is not of an all-equal run)."""
    n = fired.shape[0]
    out = np.full(n, np.nan)
    running = False
    acc = np.empty(8)  # the running sum's partials, exact
    n_acc = 0
    overflowed = False
    mx = 0.0
    mn = 0.0
    cnt = 0
    poisoned = False
    for t in range(n):
        if not init[t]:
            running = False
            continue
        if not defined[t]:
            running = False
            continue
        if fired[t]:
            running = True
            n_acc = 0
            overflowed = False
            mx = -np.inf
            mn = np.inf
            cnt = 0
            poisoned = False
        if not running or poisoned:
            continue
        v = x[t]
        if not np.isfinite(v):
            poisoned = True
            continue
        cnt += 1
        if (mode == 0 or mode == 3) and not overflowed:
            acc, n_acc, overflowed = _expansion_add(acc, n_acc, v)
        if v > mx:
            mx = v
        if v < mn:
            mn = v
        if mode == 0:
            r = np.nan if overflowed else _expansion_value(acc, n_acc)
        elif mode == 1:
            r = mx
        elif mode == 2:
            r = mn
        elif mx == mn:
            # an all-equal stretch's mean IS its value (zero dispersion)
            r = mx
        else:
            r = np.nan if overflowed else _expansion_quotient(acc, n_acc, cnt)
        if np.isfinite(r):
            out[t] = r
    return out


@njit(cache=True)
def _event_agg_columns(
    fired: npt.NDArray[np.bool_],
    init: npt.NDArray[np.bool_],
    defined: npt.NDArray[np.bool_],
    x: npt.NDArray[np.float64],
    mode: int,
) -> npt.NDArray[np.float64]:
    out = np.empty_like(x)
    for j in range(x.shape[1]):
        out[:, j] = event_agg_1d(fired[:, j], init[:, j], defined[:, j], x[:, j], mode)
    return out


_EVENT_AGG_MODES = {"sum": 0, "max": 1, "min": 2, "mean": 3}


def event_agg_apply(
    fired: npt.NDArray[np.bool_],
    init: npt.NDArray[np.bool_],
    defined: npt.NDArray[np.bool_],
    arr: npt.NDArray[np.float64],
    agg: Literal["sum", "max", "min", "mean"],
) -> npt.NDArray[np.float64]:
    """2-D ``event_agg_1d`` per column, one ``_EVENT_AGG_MODES`` mode per ``agg``."""
    mode = _EVENT_AGG_MODES[agg]
    x = np.asarray(arr, dtype=float)
    if not (x.shape == fired.shape == init.shape == defined.shape):
        raise ValueError(f"event_agg shape mismatch: {x.shape} vs {fired.shape}")
    return _event_agg_columns(
        np.ascontiguousarray(fired, dtype=np.bool_),
        np.ascontiguousarray(init, dtype=np.bool_),
        np.ascontiguousarray(defined, dtype=np.bool_),
        np.ascontiguousarray(x),
        mode,
    )


def mask_apply(
    value: npt.NDArray[np.bool_], defined: npt.NDArray[np.bool_], full: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    """The condition as a number where it was decided with every condition under it past warmup
    (``full & defined`` — ``full`` lies within the condition's init): 1.0 where its value holds, 0.0
    where it does not. NaN while ANY branch warms (``vectorize``'s module docstring says why) or
    where it is undefined."""
    return np.where(full & defined, np.where(value, 1.0, 0.0), np.nan)


# =============================================================================
# 2D apply wrappers for the numba kernels (rows × cols → rows × cols, column-wise).
# =============================================================================


@njit(cache=True)
def zscore_ema_apply(
    arr: npt.NDArray[np.float64], alpha: float, warmup: int
) -> npt.NDArray[np.float64]:
    """2-D :func:`zscore_ema_1d`, per column."""
    out = np.empty_like(arr)
    for j in range(arr.shape[1]):
        out[:, j] = zscore_ema_1d(arr[:, j], alpha, warmup)
    return out


@njit(cache=True)
def ema_apply(arr: npt.NDArray[np.float64], alpha: float, warmup: int) -> npt.NDArray[np.float64]:
    """2-D :func:`ema_1d`, per column."""
    out = np.empty_like(arr)
    for j in range(arr.shape[1]):
        out[:, j] = ema_1d(arr[:, j], alpha, warmup)
    return out


@njit(cache=True)
def first_true_apply(
    value: npt.NDArray[np.bool_],
    init: npt.NDArray[np.bool_],
    defined: npt.NDArray[np.bool_],
    cooldown: int,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """2-D :func:`first_true_1d`, per column."""
    rows, cols = value.shape
    out = np.empty((rows, cols), dtype=np.bool_)
    defined_out = np.empty((rows, cols), dtype=np.bool_)
    for j in range(cols):
        out[:, j], defined_out[:, j] = first_true_1d(
            value[:, j], init[:, j], defined[:, j], cooldown
        )
    return out, defined_out
