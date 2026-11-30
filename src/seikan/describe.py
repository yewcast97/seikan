"""Pure data profiling — the engine behind ``seikan describe``.

What the document claims and what it does not is ``contract.DESCRIBE_ROLES``; what each field means,
and the refusal vocabulary of ``reason`` and ``ratio_reason``, is ``contract.DESCRIBE_FIELDS``. The
docstrings here say how each block is computed.

Containment, by construction:

- plain numpy/pandas only — no numba, no RNG, and NOTHING imported from ``evaluation/``, ``study/``,
  ``analysis/`` or ``checklist/``: what it shares with the engine lives in leaves — the clock
  geometry stamp (:func:`seikan.timestamps.bar_spacing`), so the run summary and a profile emit it
  in one vocabulary, and the numeric rules (:mod:`seikan.numeric`: the ``pct`` algebra's percent
  change, the ``log`` algebra's log ratio, where the normal range begins and the exact integer terms
  its volume mean is summed in);
- admission is :func:`seikan.data.strict_csv.read_strict_csv` — the SAME strict reader
  ``check-data`` runs, called identically, so the ``data_report`` this module builds is byte-equal
  to ``check-data``'s over the same files, and a refused file gets a stub profile rather than a
  guess;
- refuse-never-repair: every refusal is an explicit ``reason`` or ``ratio_reason`` in the block it
  refuses — present, never omitted: on a block that did not refuse, ``diff`` is never null and a
  null ratio read carries its ``ratio_reason``; its other reads — an extremum, ``percentile_rank``,
  a volume ``mean`` — are finite by construction;
- BOUNDED OUTPUT: no per-bar array ever rides the document — its size is independent of ``n_bars``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TypedDict

import numpy as np
import pandas as pd

from seikan.data.strict_csv import FileReport, build_data_report, read_strict_csv
from seikan.numeric import (
    ddof1_std,
    integer_terms,
    log_ratio,
    log_ratio_array,
    midrange,
    pct_change,
)
from seikan.timestamps import bar_spacing
from seikan.types import (
    ChangeBlock,
    DataReport,
    FileProfile,
    FullSampleBlock,
    LastBarBlock,
    MissingnessBlock,
    RangeDistance,
    RangePositionBlock,
    RatioReason,
    RefusalStub,
    SeriesProfile,
    VolumeBlock,
    VolumeWindow,
)

#: Default trailing windows, in BARS (roughly: bar, week, month, quarter, half, year on a daily
#: clock — but the engine never interprets cadence; ``bar_spacing`` states the clock).
DEFAULT_WINDOWS = (1, 5, 21, 63, 126, 252)


def _change_block(x: np.ndarray, w: int) -> ChangeBlock:
    """``changes[w]``: the w-bar change of the last level against the level w bars earlier, in the
    three algebras — ``diff``, and on strictly positive endpoints alone
    :func:`~seikan.numeric.pct_change` and the scale-safe :func:`~seikan.numeric.log_ratio` (RATIO
    algebras: off a positive scale a percent change through zero returns a finite number with an
    inverted sign, so the domain refusal is the honest output). A file shorter than w + 1 bars
    refuses as ``insufficient_bars``; ``contract.DESCRIBE_FIELDS`` states the other refusals."""
    out = _empty_change_block()
    if len(x) < w + 1:
        out["reason"] = "insufficient_bars"
        return out
    a, b = float(x[-1 - w]), float(x[-1])
    if not (math.isfinite(a) and math.isfinite(b)):
        out["reason"] = "endpoint_missing"
        return out
    diff = b - a
    if not math.isfinite(diff):
        # Levels of opposite sign farther apart than the double range: the change has no double to
        # be, and ``diff`` rides every block that did not refuse, so the block refuses whole rather
        # than carry a reasonless null — its ratio reads cross zero and refuse on the domain anyway.
        out["reason"] = "not_representable"
        return out
    out["diff"] = diff
    if a > 0 and b > 0:
        pct = float(pct_change(b, a))
        if math.isfinite(pct):
            out["pct"] = pct
        else:
            out["ratio_reason"] = "not_representable"
        out["log"] = log_ratio(b, a)
    else:
        out["ratio_reason"] = "non_positive_endpoint"
    return out


def _ratio(last: float, base: float) -> tuple[float | None, RatioReason | None]:
    """``(pct_change(last, base), None)`` on a strictly positive pair — the one positive-domain
    ratio read the range-position and full-sample blocks share — else ``(None, tag)`` naming why
    it refused: a non-positive leg, or a change that left the double range (its quotient
    overflowing; an underflow reads −1.0, exact to rounding). The caller states the tag as its
    block's ``ratio_reason``."""
    if not (last > 0 and base > 0):
        return None, "non_positive_endpoint"
    r = float(pct_change(last, base))
    return (r, None) if math.isfinite(r) else (None, "not_representable")


def _empty_change_block() -> ChangeBlock:
    """The all-null change/dispersion skeleton both per-window blocks start from — one
    declaration of the key order."""
    return {"diff": None, "pct": None, "log": None, "reason": None, "ratio_reason": None}


# Under ``errstate`` as a whole: a 1-bar change or ratio may leave the double range here, and
# each such read refuses BY NAME below — an overflow is an expected input, never a warning (an
# error under ``-W error``); squared deviations past it are :func:`_std`'s to rescale.
@np.errstate(over="ignore", invalid="ignore")
def _dispersion_block(x: np.ndarray, w: int) -> ChangeBlock:
    """``dispersion[w]``: the ddof=1 std (:func:`_std`) of the w trailing 1-bar changes — the same
    w+1 trailing levels ``changes[w]`` reads, so a shorter file refuses as ``insufficient_bars`` —
    one value per algebra, under the guards and the other refusals ``contract.DESCRIBE_FIELDS``
    states. Finite changes whose squares leave the double range keep their std, so
    ``not_representable`` names only a CHANGE with no double to be (or, for ``diff`` alone, the std
    itself)."""
    out = _empty_change_block()
    if w < 2 or len(x) < w + 1:
        out["reason"] = "insufficient_bars"
        return out
    tail = np.asarray(x[-(w + 1) :], dtype=float)
    if not np.isfinite(tail).all():
        out["reason"] = "endpoint_missing"
        return out
    out["diff"] = _std(np.diff(tail))
    if (tail > 0).all():
        # Only a 1-bar ratio past the double range leaves the pct std non-finite, and it refuses
        # as ``not_representable``: squared pct deviations past it are rescaled like diff's, and
        # the std of finite pct changes — each ≥ −1 — stays under ~0.71·DBL_MAX. The log
        # changes are scale-safe (|change| < 1455), so their std is finite here.
        pct = _std(pct_change(tail[1:], tail[:-1]))
        if math.isfinite(pct):
            out["pct"] = pct
        else:
            out["ratio_reason"] = "not_representable"
        out["log"] = _std(log_ratio_array(tail[1:], tail[:-1]))
    else:
        out["ratio_reason"] = "non_positive_endpoint"
    # ``diff`` rides every block that did not refuse, so where ITS std has no double to be — a
    # 1-bar change of two finite levels past the double range, or a std past it (changes of
    # ±1.7e308) — the block refuses whole by name, the ratio reads with it: never a reasonless
    # null beside reads that rode.
    if out["diff"] is None or not math.isfinite(out["diff"]):
        refused = _empty_change_block()
        refused["reason"] = "not_representable"
        return refused
    return out


def _most_recent_extremum(tail: np.ndarray, kind: str) -> int:
    """Position of the max/min within ``tail``; ties resolve to the MOST RECENT bar — the
    ``bars_since_extremum`` rule, one tie convention engine-wide."""
    rev = tail[::-1]
    pos = int(np.argmax(rev)) if kind == "max" else int(np.argmin(rev))
    return len(tail) - 1 - pos


def _range_position_block(x: np.ndarray, index: pd.DatetimeIndex, w: int) -> RangePositionBlock:
    """``range_position[w]``: the trailing high and low over EXACTLY the last w bars, the last
    level's distance from each, and its right-continuous percentile rank within the window. A hole
    inside the window refuses the block: the extremum — or the rank — could be hiding in it
    (``contract.DESCRIBE_FIELDS`` states every refusal)."""
    out: RangePositionBlock = {
        "high": None,
        "low": None,
        "from_high": None,
        "from_low": None,
        "percentile_rank": None,
        "reason": None,
        "ratio_reason": None,
    }
    if len(x) < w:
        out["reason"] = "insufficient_bars"
        return out
    tail = np.asarray(x[-w:], dtype=float)
    if not np.isfinite(tail).all():
        out["reason"] = "endpoint_missing"
        return out
    ts = index[-w:]
    hi_pos = _most_recent_extremum(tail, "max")
    lo_pos = _most_recent_extremum(tail, "min")
    hi, lo, last = float(tail[hi_pos]), float(tail[lo_pos]), float(tail[-1])
    to_high, to_low = last - hi, last - lo
    if not (math.isfinite(to_high) and math.isfinite(to_low)):
        # A window spanning both signs farther apart than the double range: the last level's
        # distance from an extremum has no double to be, and a range distance's ``diff`` is
        # never null — so the block refuses whole, by name, like any other refusal of it.
        out["reason"] = "not_representable"
        return out
    out["high"] = {"value": hi, "timestamp": ts[hi_pos].isoformat()}
    out["low"] = {"value": lo, "timestamp": ts[lo_pos].isoformat()}
    from_high: RangeDistance = {"diff": to_high, "pct": None}
    from_low: RangeDistance = {"diff": to_low, "pct": None}
    # The two refusals cannot disagree: ``last <= hi`` keeps from_high in range, and a
    # non-positive ``hi`` or ``last`` refuses both legs on the domain.
    from_high["pct"], high_refusal = _ratio(last, hi)
    from_low["pct"], low_refusal = _ratio(last, lo)
    out["from_high"], out["from_low"] = from_high, from_low
    out["ratio_reason"] = high_refusal or low_refusal
    out["percentile_rank"] = float(np.count_nonzero(tail <= last)) / w
    return out


def _full_sample_block(x: np.ndarray, index: pd.DatetimeIndex) -> FullSampleBlock:
    """``full_sample``: the whole-file extremes (over the OBSERVED finite levels, most-recent tie
    rule) and the drawdown and runup off them, against the ACTUAL last level. A refusal
    (``contract.DESCRIBE_FIELDS``) nulls the distance reads alone: the extremes are observed facts
    and stay, the missingness block beside them stating the holes."""
    out: FullSampleBlock = {
        "high": None,
        "low": None,
        "drawdown_diff": None,
        "drawdown_pct": None,
        "runup_diff": None,
        "runup_pct": None,
        "reason": None,
        "ratio_reason": None,
    }
    vals = np.asarray(x, dtype=float)
    finite = np.isfinite(vals)
    hi_pos = _most_recent_extremum(np.where(finite, vals, -np.inf), "max")
    lo_pos = _most_recent_extremum(np.where(finite, vals, np.inf), "min")
    hi, lo = float(vals[hi_pos]), float(vals[lo_pos])
    out["high"] = {"value": hi, "timestamp": index[hi_pos].isoformat()}
    out["low"] = {"value": lo, "timestamp": index[lo_pos].isoformat()}
    last = float(vals[-1])
    if not math.isfinite(last):
        out["reason"] = "endpoint_missing"
        return out
    drawdown, runup = last - hi, last - lo
    if not (math.isfinite(drawdown) and math.isfinite(runup)):
        # As in the range-position block: a distance past the double range refuses the
        # distance reads by name, never a reasonless null diff beside them.
        out["reason"] = "not_representable"
        return out
    out["drawdown_diff"] = drawdown
    out["runup_diff"] = runup
    # As in the range-position block, the two ratio refusals cannot disagree.
    out["drawdown_pct"], drawdown_refusal = _ratio(last, hi)
    out["runup_pct"], runup_refusal = _ratio(last, lo)
    out["ratio_reason"] = drawdown_refusal or runup_refusal
    return out


def _missingness_block(s: pd.Series) -> MissingnessBlock:
    """Pure counts — total NaN, interior NaN (between the first and last valid bar), and the
    valid extent. Threshold-flavored warnings stay in the loader's ``data_report``."""
    n_missing = int(s.isna().sum())
    first_valid = s.first_valid_index()
    last_valid = s.last_valid_index()
    return {
        "n_missing": n_missing,
        "n_interior_missing": int(s.loc[first_valid:last_valid].isna().sum()),
        "first_valid": first_valid.isoformat(),
        "last_valid": last_valid.isoformat(),
    }


def _mean(vals: np.ndarray) -> float:
    """The arithmetic mean of finite values — their EXACT sum over the count, rounded once: the
    values are integers over one power-of-two denominator (:func:`~seikan.numeric.integer_terms`),
    and Python's true division rounds the quotient of two integers correctly. The mean of finite
    values lies between their extremes, so, rounding being monotone, this read never leaves them:
    an all-equal window reads its value (a held volume's ``last_to_mean`` is exactly 1) and no
    sum overflows. A sum rounded before its division can read past the largest value, and an
    overflowed one would null the mean beside a FINITE ``last_to_mean`` of 0.0."""
    nums, den = integer_terms(vals.tolist())
    return sum(nums) / (den * len(nums))


def _std(vals: np.ndarray) -> float:
    """The ddof=1 std of n ≥ 2 values — every dispersion read's, one rule for the three algebras —
    scale-safe. Wherever :func:`~seikan.numeric.ddof1_std` reads a number it is that one: exactly
    ``0.0`` on an all-equal window, the std about the range midpoint (the engine pools' offset)
    where the variance is a normal double.

    Elsewhere the squared deviations leave the double range — past it the direct std reads ``inf``;
    below it a VARYING series reads the 0.0 an all-equal one owns, or a std off a subnormal
    variance's lost bits — so the deviations are scaled by the power of two that brings the largest
    into ``[0.5, 1)`` and the std is scaled back: exact on the way up (scaling up by a power of two
    never rounds), to rounding on the way down, floored at the smallest subnormal as the kernels'
    lifted std is (``evaluation.kernels``) — a series that varies never reads zero dispersion.

    A REPORTED number, never a divisor, so it is computed rather than refused. Non-finite only where
    a value or the std itself leaves the double range — NaN off a non-finite change (a 1-bar change
    of two finite levels, or a 1-bar ratio, past it), ``inf`` off a std past DBL_MAX (a diff std
    only — pct changes, each ≥ −1, keep theirs under ~0.71·DBL_MAX) — and :func:`_dispersion_block`
    refuses either by name: a ``pct`` std under its ``ratio_reason``, a ``diff`` std its whole
    block."""
    lo, hi = float(vals.min()), float(vals.max())
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return math.nan
    std = ddof1_std(vals)  # 0.0 on an all-equal window; NaN where the variance is not normal
    if not math.isnan(std):
        return std
    y = vals - midrange(lo, hi)
    e = math.frexp(float(np.max(np.abs(y))))[1]
    with np.errstate(over="ignore"):  # a std past DBL_MAX is unrepresentable: inf, refused
        return max(float(np.ldexp(np.std(np.ldexp(y, -e), ddof=1), e)), 5e-324)


def _volume_block(v: np.ndarray, windows: Sequence[int]) -> VolumeBlock:
    """``volume``: the last volume and, per window, the trailing mean and ``last_to_mean``. A
    non-positive trailing mean refuses the ratio (``non_positive_endpoint`` — the denominator is an
    endpoint of the ratio), never divides through zero; the mean is exact (:func:`_mean`), so the
    ratio is never read off an overflowed sum."""
    vals = np.asarray(v, dtype=float)
    last = float(vals[-1]) if math.isfinite(float(vals[-1])) else None
    by_window: dict[str, VolumeWindow] = {}
    for w in windows:
        entry: VolumeWindow = {
            "mean": None,
            "last_to_mean": None,
            "reason": None,
            "ratio_reason": None,
        }
        if len(vals) < w:
            entry["reason"] = "insufficient_bars"
        else:
            tail = vals[-w:]
            if not np.isfinite(tail).all():
                entry["reason"] = "endpoint_missing"
            else:
                mean = _mean(tail)
                entry["mean"] = mean
                if last is not None and mean > 0:
                    entry["last_to_mean"] = last / mean
                else:
                    entry["ratio_reason"] = "non_positive_endpoint"
        by_window[str(w)] = entry
    return {"last": last, "windows": by_window}


def _last_bar_block(df: pd.DataFrame) -> LastBarBlock:
    """The final row verbatim — every column, NaN as null, never back-filled."""
    row = df.iloc[-1]
    return {
        "timestamp": df.index[-1].isoformat(),
        "values": {
            c: (float(row[c]) if math.isfinite(float(row[c])) else None) for c in df.columns
        },
    }


def _series_blocks(s: pd.Series, index: pd.DatetimeIndex, windows: Sequence[int]) -> SeriesProfile:
    x = s.to_numpy(dtype=float)
    return {
        "changes": {str(w): _change_block(x, w) for w in windows},
        "dispersion": {str(w): _dispersion_block(x, w) for w in windows},
        "range_position": {str(w): _range_position_block(x, index, w) for w in windows},
        "full_sample": _full_sample_block(x, index),
        "missingness": _missingness_block(s),
    }


def _refusal_stub(report: FileReport) -> RefusalStub:
    """The profile a REFUSED file carries: identity plus the reason, nothing invented. The
    full diagnosis lives in the ``data_report`` entry the reason codes point into."""
    codes = ", ".join(dict.fromkeys(e["code"] for e in report.errors)) or "refused"
    return {"path": report.path, "sha256": report.sha256, "ok": False, "reason": codes}


def profile_file(df: pd.DataFrame, report: FileReport, windows: Sequence[int]) -> FileProfile:
    """Profile ONE admitted file: the header in run-summary vocabulary, the last bar, the
    per-series blocks, and (OHLCV with volume only) the volume block.

    An OHLCV file profiles ``close`` — the full bar rides ``last_bar``; a series-shaped file
    profiles every value column in file order (``describe`` takes no column flag).
    """
    columns = ["close"] if report.shape == "ohlcv" else list(df.columns)
    profile: FileProfile = {
        "path": report.path,
        "sha256": report.sha256,
        "ok": True,
        "shape": report.shape,
        "n_bars": len(df),
        "index_start": df.index[0].isoformat(),
        "index_end": df.index[-1].isoformat(),
        "bar_spacing": bar_spacing(df.index),
        "last_bar": _last_bar_block(df),
        "series": {c: _series_blocks(df[c], df.index, windows) for c in columns},
        "volume": (
            _volume_block(df["volume"].to_numpy(dtype=float), windows)
            if report.shape == "ohlcv" and "volume" in df.columns
            else None
        ),
    }
    return profile


class DescribeResult(TypedDict):
    """:func:`describe_files`'s return — the strict read's result plus one profile per file in
    ARGUMENT order. The CLI splits it into the describe document's two sections."""

    data_report: DataReport
    profiles: list[FileProfile | RefusalStub]


def describe_files(
    paths: list[str], shape: str | None = None, windows: Sequence[int] = DEFAULT_WINDOWS
) -> DescribeResult:
    """Profile ``paths`` in ARGUMENT ORDER — never sorted: the argument list is the caller's
    declaration — and return ``{data_report, profiles}``.

    Each file passes through the SAME strict read ``check-data`` performs (the module note). An
    admitted file gets a full :func:`profile_file`, a refused file its :func:`_refusal_stub` — the
    document is complete either way, and ``data_report["ok"]`` says which exit code the CLI owes (0
    all admitted, 2 any refused).
    """
    reports: list[FileReport] = []
    profiles: list[FileProfile | RefusalStub] = []
    for path in paths:
        df, rep = read_strict_csv(path, expected_shape=shape)
        reports.append(rep)
        profiles.append(_refusal_stub(rep) if df is None else profile_file(df, rep, windows))
    return {"data_report": build_data_report(reports), "profiles": profiles}
