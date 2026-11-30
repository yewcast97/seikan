"""Emitted-shape declarations: the profiles of the ``describe`` document, built by
``describe.describe_files``; ``contract.DESCRIBE_FIELDS`` says what each field means."""

from __future__ import annotations

from typing import Literal, TypedDict

from seikan.types.run import (
    BarSpacing,
)

#: Why a block refused WHOLE.
type BlockReason = Literal["insufficient_bars", "endpoint_missing", "not_representable"]

#: Why a block's ratio reads refused while ``diff`` lives.
type RatioReason = Literal["non_positive_endpoint", "not_representable"]


class ChangeBlock(TypedDict):
    """One window's change, or one window's per-bar dispersion, one value per algebra — a series
    profile's ``changes[N]`` and ``dispersion[N]`` share this shape exactly."""

    diff: float | None
    pct: float | None
    log: float | None
    reason: BlockReason | None
    ratio_reason: RatioReason | None


class ExtremumPoint(TypedDict):
    """A trailing or full-sample extremum: its value and the bar it was attained at."""

    value: float
    timestamp: str


class RangeDistance(TypedDict):
    """The last level's distance from a window extremum — a range-position block's ``from_high`` and
    ``from_low``."""

    diff: float
    pct: float | None


class RangePositionBlock(TypedDict):
    """One window's range position — a series profile's ``range_position[N]``."""

    high: ExtremumPoint | None
    low: ExtremumPoint | None
    from_high: RangeDistance | None
    from_low: RangeDistance | None
    percentile_rank: float | None
    reason: BlockReason | None
    ratio_reason: RatioReason | None


class FullSampleBlock(TypedDict):
    """The whole file's extremes and the drawdown/runup off them — a series profile's
    ``full_sample``."""

    high: ExtremumPoint | None
    low: ExtremumPoint | None
    drawdown_diff: float | None
    drawdown_pct: float | None
    runup_diff: float | None
    runup_pct: float | None
    reason: BlockReason | None
    ratio_reason: RatioReason | None


class MissingnessBlock(TypedDict):
    """Pure hole counts for one series — a series profile's ``missingness``."""

    n_missing: int
    n_interior_missing: int
    first_valid: str | None
    last_valid: str | None


class SeriesProfile(TypedDict):
    """One value column's complete profile — an entry of a file profile's ``series``. The
    window-keyed maps are keyed by the window's BAR COUNT rendered as a string."""

    changes: dict[str, ChangeBlock]
    dispersion: dict[str, ChangeBlock]
    range_position: dict[str, RangePositionBlock]
    full_sample: FullSampleBlock
    missingness: MissingnessBlock


class VolumeWindow(TypedDict):
    """One window's volume read — an entry of a volume block's ``windows``."""

    mean: float | None
    last_to_mean: float | None
    reason: Literal["insufficient_bars", "endpoint_missing"] | None
    ratio_reason: Literal["non_positive_endpoint"] | None


class VolumeBlock(TypedDict):
    """The volume panel of an OHLCV file that carries a volume column — a file profile's
    ``volume``."""

    last: float | None
    windows: dict[str, VolumeWindow]


class LastBarBlock(TypedDict):
    """The file's final row verbatim — a file profile's ``last_bar``."""

    timestamp: str
    values: dict[str, float | None]


class FileProfile(TypedDict):
    """One ADMITTED file's profile — ``describe.profile_file``, an entry of the describe document's
    ``profiles``. ``ok`` is always True (a refused file gets a :class:`RefusalStub`)."""

    path: str
    sha256: str | None
    ok: Literal[True]
    shape: Literal["ohlcv", "series"] | None
    n_bars: int
    index_start: str
    index_end: str
    bar_spacing: BarSpacing
    last_bar: LastBarBlock
    series: dict[str, SeriesProfile]
    volume: VolumeBlock | None


class RefusalStub(TypedDict):
    """A REFUSED file's profile — its identity plus the ``data_report`` error codes. ``ok`` is
    always False, which is what distinguishes it from a :class:`FileProfile`."""

    path: str
    sha256: str | None
    ok: Literal[False]
    reason: str
