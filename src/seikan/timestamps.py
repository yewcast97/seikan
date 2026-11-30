"""Timestamps under one rule: how an instant is read, and how a clock's instants are differenced.

**Reading.** Strict ISO-8601, timezone-naive, at most nanosecond resolution: the DSL (which holds
``data.start`` / ``data.end`` to the rule before any data is read), the strict CSV reader (its
index column), the loader (the window it slices) and the checklist (the timestamps a summary
carries) all read ONE rule, in two forms — :func:`parse_timestamp` for one string and
:func:`parse_timestamp_column` for a column of them.

The rule is ``pandas.to_datetime(..., format="ISO8601")`` and nothing looser. No format is ever
guessed, so ``01/02/2024`` is no timestamp; the instant must exist (no ``NaT``) and carry no
timezone; and no nonzero digit may sit past the nanosecond — the clock is nanosecond resolution
and pandas TRUNCATES the rest, so such a timestamp reads as another instant
(``…T00:00:00.0000000001`` as midnight). Zeros past the ninth digit name the same instant and
are admitted.

**Differencing.** An index's instants are read as Python integers in the index's OWN resolution and
differenced exactly (:func:`tick_spacings`) — never cast to int64 nanoseconds, which overflow
wherever two bars lie more than ~292 years apart, a span an ``[s]``/``[us]`` index holds without
complaint. :func:`bar_spacing` is the clock-geometry stamp the run summary and every ``describe``
profile carry.

A leaf: the standard library and ``pandas`` at runtime, nothing from the package (the
``BarSpacing`` annotation rides ``TYPE_CHECKING``).
"""

from __future__ import annotations

import itertools
import re
from fractions import Fraction
from typing import TYPE_CHECKING, NamedTuple

import pandas as pd

if TYPE_CHECKING:  # the annotation only — nothing from the package is imported at runtime
    from seikan.types import BarSpacing

#: A seconds fraction with a nonzero digit past the ninth (the module note says why it refuses).
PAST_NANOSECOND_FRACTION = r"\.\d{9}\d*[1-9]"


def parse_timestamp(text: str) -> pd.Timestamp:
    """The instant ``text`` names under the rule. A refusal raises ``ValueError`` whose message
    is the REASON alone — not ISO-8601, no instant, a timezone, digits past the nanosecond, in
    that order — for the caller to prefix with what it was reading."""
    try:
        ts = pd.to_datetime(text, format="ISO8601")
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "is not a strict ISO-8601 timestamp "
            f"(e.g. '2024-01-31' or '2024-01-31T09:30:00'): {exc}"
        ) from exc
    if pd.isna(ts):
        raise ValueError("parses to NaT")
    if ts.tzinfo is not None:
        raise ValueError("carries a timezone; the data contract is timezone-naive timestamps only")
    if re.search(PAST_NANOSECOND_FRACTION, text):
        raise ValueError(
            "carries fractional seconds past the nanosecond — the clock is nanosecond "
            "resolution, and the rest would be truncated into another instant "
            f"({ts.isoformat()}); round it (zeros past the ninth digit are admitted)"
        )
    return ts


class TimestampColumn(NamedTuple):
    """A column read under the rule: the parsed instants and, per field, which part of the rule
    it breaks — the reader reports each as its own error."""

    #: The instants, ``NaT`` where a field is not ISO-8601.
    parsed: pd.Series
    #: The fields that are not ISO-8601 (or name no instant).
    not_iso: pd.Series
    #: The parsed fields that write a nonzero digit past the nanosecond.
    past_nanosecond: pd.Series

    @property
    def tz_aware(self) -> bool:
        """Whether the column carries a timezone (a property of the whole column)."""
        return getattr(self.parsed.dt, "tz", None) is not None


def parse_timestamp_column(fields: pd.Series) -> TimestampColumn:
    """The column twin of :func:`parse_timestamp`: one vectorized parse of a column of strings.
    Raises ``ValueError`` where the column cannot be read as one clock at all (mixed timezone
    offsets)."""
    parsed = pd.to_datetime(fields, format="ISO8601", errors="coerce")
    not_iso = parsed.isna()
    past = ~not_iso & fields.str.contains(PAST_NANOSECOND_FRACTION, regex=True, na=False)
    return TimestampColumn(parsed, not_iso, past)


#: Ticks per second of each resolution a ``DatetimeIndex`` carries (pandas 3 keeps the parsed
#: one: a second-timestamped file builds a ``[us]`` index, a nanosecond-timestamped one ``[ns]``).
_TICKS_PER_SECOND = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}


def ticks_per_second(index: pd.DatetimeIndex) -> int:
    """How many of the index's own ticks (``asi8``) make one second — its resolution."""
    return _TICKS_PER_SECOND[index.unit]


def tick_spacings(index: pd.DatetimeIndex) -> list[int]:
    """The spacings between consecutive bars in the index's OWN ticks, as Python integers in index
    order — exact at any span (the module note)."""
    ticks: list[int] = index.asi8.tolist()
    return [b - a for a, b in itertools.pairwise(ticks)]


def median_ticks(spacings: list[int]) -> Fraction:
    """The exact median of tick spacings — an even count's is the midpoint of its two middle
    ones (non-empty input)."""
    d = sorted(spacings)
    mid = len(d) // 2
    return Fraction(d[mid]) if len(d) % 2 else Fraction(d[mid - 1] + d[mid], 2)


def ticks_as_seconds(ticks: Fraction, per_second: int) -> int | float:
    """A tick count in seconds: an integer where it is a whole second, else the exact quotient
    correctly rounded to a float."""
    q = ticks / per_second
    return q.numerator if q.denominator == 1 else float(q)


def bar_spacing(index: pd.DatetimeIndex) -> BarSpacing:
    """{min,median,max}_seconds between consecutive bars of an index — the clock geometry every
    horizon-in-bars is denominated in, stamped by the run summary and by every ``describe`` profile
    in one vocabulary. Pure self-description: integers where the spacing is a whole second, floats
    otherwise (the exact spacing, correctly rounded), None below two bars. The engine still never
    interprets cadence — translation into "trading days" stays the caller's. Exact in the index's
    OWN resolution (the module note), the median included (:func:`median_ticks`)."""
    if len(index) < 2:
        return {"min_seconds": None, "median_seconds": None, "max_seconds": None}
    per_second = ticks_per_second(index)
    d = tick_spacings(index)
    return {
        "min_seconds": ticks_as_seconds(Fraction(min(d)), per_second),
        "median_seconds": ticks_as_seconds(median_ticks(d), per_second),
        "max_seconds": ticks_as_seconds(Fraction(max(d)), per_second),
    }
