"""Path kernels for the runner: window shifts, excursion-window extrema, and the
bars-to-positive / bars-to-trough timing frames — numpy, save the one sequential scan (numba)
the excursion extrema and the trough index are read off.

Every function here is a leaf — plain (rows × targets) array in, array out, no seikan imports —
computed once per horizon for EVERY row as a window start (combo-independent, so per-cell
computation would repeat identical work up to grid-size times over), in memory linear in the frame:
no kernel stacks its (rows × targets × h) windows.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from numba import njit

#: The runner's measurement-algebra closure: (numerator frame, denominator frame) → returns.
type MeasureFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def shift_rows(arr: np.ndarray, k: int) -> np.ndarray:
    """Pull each row up by ``k`` (``out[t] = arr[t+k]``), filling the trailing ``k`` rows with
    NaN."""
    out = np.full_like(arr, np.nan)
    if 0 <= k < arr.shape[0]:
        out[: arr.shape[0] - k] = arr[k:]
    return out


def shift_down(arr: np.ndarray, k: int) -> np.ndarray:
    """Push each row down by ``k`` (``out[t] = arr[t-k]``), filling the leading ``k`` rows with
    NaN — the mirror of :func:`shift_rows` for a BACKWARD look (the pre-entry drift window)."""
    out = np.full_like(arr, np.nan)
    if 0 <= k < arr.shape[0]:
        out[k:] = arr[: arr.shape[0] - k]
    return out


@njit(cache=True)
def _first_extremum_1d(
    a: npt.NDArray[np.float64], h: int, is_min: bool
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Per row ``t``: the offset in ``[0, h)`` of the FIRST bar of ``a[t .. t+h-1]`` attaining
    the window's minimum (``is_min``) or maximum, and that extremum — ``-1`` / NaN where the
    window holds a non-finite value or runs past the end.

    One monotonic-deque scan, O(n) whatever ``h``: the deque holds the window's candidate bars in
    index order, each strictly better than every later one — a new value evicts only the
    candidates it strictly beats, so an equal earlier bar stays in front and the first attainment
    wins a tie (``argmin``'s rule). A non-finite value empties the deque and marks every window
    holding it."""
    n = a.shape[0]
    offset = np.full(n, -1, dtype=np.int64)
    ext = np.full(n, np.nan)
    dq = np.empty(n, dtype=np.int64)
    head = 0
    tail = 0
    last_bad = -1
    for e in range(n):
        v = a[e]
        if not np.isfinite(v):
            last_bad = e
            head = 0
            tail = 0
            continue
        while tail > head and (a[dq[tail - 1]] > v if is_min else a[dq[tail - 1]] < v):
            tail -= 1
        dq[tail] = e
        tail += 1
        t = e - h + 1
        if t < 0:
            continue
        while dq[head] < t:
            head += 1
        if last_bad < t:
            offset[t] = dq[head] - t
            ext[t] = a[dq[head]]
    return offset, ext


@njit(cache=True)
def _first_extrema(
    a: npt.NDArray[np.float64], h: int, is_min: bool
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """2-D :func:`_first_extremum_1d` per column."""
    offset = np.empty(a.shape, dtype=np.int64)
    ext = np.empty(a.shape)
    for j in range(a.shape[1]):
        offset[:, j], ext[:, j] = _first_extremum_1d(a[:, j], h, is_min)
    return offset, ext


def excursion_extremum(frame: np.ndarray, base: np.ndarray, h: int, which: str) -> np.ndarray:
    """The extremum of the excursion window starting at ``t``: full high/low over
    ``[t, t+h-1]`` plus ONLY the exit price ``base[t+h]`` — the mark the ``h``-bar return closes at.

    The exit bar's own high/low occur AFTER the exit, outside the observation's window: including
    them (an inclusive window ``[t, t+h]``) would let post-exit prices alter the reported path.
    ``h=1`` degenerates to the entry bar's own extremum plus the exit price, and the brackets
    ``mae <= 0 <= mfe`` (the entry bar's H/L straddle the entry open) and ``mae <= ret <= mfe`` (the
    exit price is a member of the extremum set) hold by construction.

    The H/L part is the extremum of the scan :func:`bars_to_trough_full` takes its trough index from
    (:func:`_first_extremum_1d`), so the two share ONE member set: a non-finite value anywhere in
    the H/L part invalidates, and a window the hole is not in keeps its own extremum. A non-finite
    exit price invalidates too, but such a row's ``ret`` is already NaN (unclosed), so no emitted
    number rides that leg.

    Right-censoring falls out of the joint mask: the H/L part censors ``t+h-1 >= n`` and the shifted
    exit price censors ``t > n-1-h``. On a custom-outcome frame (``frame is base`` — feed outcomes,
    series-shaped targets) the split is IDENTICAL to the inclusive window ``[t, t+h]`` on every
    closed row: the exit price is the measured series itself.
    """
    _, hl = _first_extrema(np.ascontiguousarray(frame, dtype=float), h, which == "min")
    exit_px = shift_rows(base, h)
    ext = np.minimum(hl, exit_px) if which == "min" else np.maximum(hl, exit_px)
    return np.where(np.isfinite(hl) & np.isfinite(exit_px), ext, np.nan)


def bars_to_positive_full(
    base_np: np.ndarray, h: int, sign: float, measure_fn: MeasureFn
) -> np.ndarray:
    """Recovery timing for every row as an entry, (rows × targets): ``out[t, g]`` = first
    j ∈ {1..h} where ``sign·measure(base[t+j, g], base[t, g]) >= 0``; NaN if never.

    j=0 is the entry itself (measure ≡ 0) and is skipped — recovery means returning to/above entry
    after at least one forward bar. A non-finite step before recovery, a non-finite entry, and a
    right-censored row (window past end) all yield NaN. The equivalent per-row scan is a state
    machine over j = 1..h (non-finite → stop as NaN; first ``sign·v >= 0`` → j; exhaustion → NaN);
    the ``pending`` latch below reproduces each transition on the same per-element floats, so the
    recorded counts are bit-identical.
    """
    n = base_np.shape[0]
    out = np.full(base_np.shape, np.nan)
    pending = np.ones(base_np.shape, dtype=bool)
    for j in range(1, h + 1):
        v = sign * measure_fn(shift_rows(base_np, j), base_np)
        finite = np.isfinite(v)
        recover = finite & (v >= 0.0)
        out[pending & recover] = float(j)
        pending &= finite & ~recover
    # The per-row scan skips (→ NaN) rows with a non-finite entry and rows whose window
    # runs past the data end; ``measure_fn`` alone does not imply either (a ±inf entry can still
    # measure finite under pct), so both skips are applied explicitly.
    out[~np.isfinite(base_np)] = np.nan
    out[max(n - h, 0) :] = np.nan
    return out


def bars_to_trough_full(
    adverse_np: np.ndarray, base_np: np.ndarray, h: int, sign: float
) -> np.ndarray:
    """Trough timing for every row as an entry, (rows × targets): ``out[t, g]`` = first j ∈ {0..h}
    at which the excursion path attains its extremum (the MAE trough) — ``j < h`` indexes the H/L
    path over ``[t, t+h-1]``, ``j = h`` means the trough was attained at the exit price
    ``base[t+h]``.

    Long → the first minimum of the low path; short → the first maximum of the high path (first
    attainment on ties, argmin/argmax's rule), and a path-vs-exit-price tie resolves to the EARLIER
    (path) index — the strict inequality below. Validity = finite H/L part + finite exit price, the
    SAME member set as the mae extremum (:func:`excursion_extremum`), so the trough index always
    points into the window the mae was taken over; right-censored rows are NaN. The index comes off
    the scan itself (:func:`_first_extremum_1d`), NOT from the extremum frame + equality matching,
    which would mis-rank a window containing ±inf.
    """
    n = adverse_np.shape[0]
    out = np.full(adverse_np.shape, np.nan)
    if h + 1 > n:
        return out
    idx, hl_ext = _first_extrema(np.ascontiguousarray(adverse_np, dtype=float), h, sign > 0)
    idx, hl_ext = idx[: n - h], hl_ext[: n - h]  # H/L windows [t, t+h-1], t in 0..n-h-1
    exit_px = base_np[h:]  # base[t+h] for rows t in 0..n-h-1
    valid = (idx >= 0) & np.isfinite(exit_px)
    exit_wins = (exit_px < hl_ext) if sign > 0 else (exit_px > hl_ext)
    out[: n - h] = np.where(valid, np.where(exit_wins, float(h), idx.astype(float)), np.nan)
    return out
