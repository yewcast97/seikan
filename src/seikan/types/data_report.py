"""Emitted-shape declarations: the data report — the strict read's result on everything a command
read: per-file results, the cross-file join, and any top-level error. Carried on
``MarketData.data_report`` and on both result types, and emitted by ``run``, ``check-data`` and
``describe`` — on refusal too, in the exit-2 error document."""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

#: Every machine-readable issue code the strict loader, the join and the API pre-flight can emit — a
#: closed vocabulary, so a mistyped code refuses at emission.
type DataIssueCode = Literal[
    "bad_timestamp",
    "barely_sufficient",
    "benchmark_coverage",
    "calendar_gap",
    "duplicate_column",
    "duplicate_member",
    "duplicate_timestamp",
    "empty_file",
    "external_coverage",
    "field_count_mismatch",
    "file_missing",
    "header_only",
    "insufficient_joined_index",
    "integrity",
    "large_move",
    "missing_volume",
    "mixed_target_shapes",
    "nan_fraction",
    "no_value_columns",
    "non_numeric_value",
    "shape_mismatch",
    "spec_data_mismatch",
    "target_index_mismatch",
    "tz_aware_timestamp",
    "unnamed_column",
    "unreadable",
    "unsorted_timestamp",
]


class IssueExample(TypedDict):
    """One offending row or record named by a ``data.strict_csv`` issue — ``csv_line`` the 1-based
    physical line the record starts on (blank lines skipped, a quoted line break spanning one record
    over several) and, where the check has one, the raw field value as read.
    ``field_count_mismatch``'s ``value`` is that record's field count."""

    csv_line: int
    value: NotRequired[str]


class DataIssue(TypedDict):
    """One error or warning record — produced by ``data.strict_csv.FileReport.error`` / ``warn``,
    ``data.market_data``'s join checks and ``api``'s pre-flight guards. The three optional fields
    are the per-check extras: the offending rows, the column a column-scoped check names, and the
    measured value a threshold-flavored warning reports."""

    code: DataIssueCode
    message: str
    examples: NotRequired[list[IssueExample]]
    column: NotRequired[str]
    value: NotRequired[float]


class FileReportEntry(TypedDict):
    """One file's strict-read result — ``data.strict_csv.FileReport.to_dict``, an entry of the
    report's ``files``.

    ``ok`` is exactly "no errors"; ``sha256`` is None only when the file could not be read at all,
    and the descriptive fields stay None for a file that never reached them.
    """

    path: str
    role: str
    ok: bool
    shape: Literal["ohlcv", "series"] | None
    n_rows: int | None
    start: str | None
    end: str | None
    sha256: str | None
    errors: list[DataIssue]
    warnings: list[DataIssue]


class JoinInfo(TypedDict):
    """The cross-file join — the report's ``join``, built by ``data.market_data.load_market_data``.

    ``n_bars`` is the joined index's length — the summary's ``n_bars`` on a run; the warnings are
    coverage facts (a sparse external feed, an incompletely covering benchmark), never refusals, and
    a result's own copy adds a barely-sufficient index to them (``api.run_event_study``).
    """

    n_bars: int
    start: str
    end: str
    warnings: list[DataIssue]


class DataReport(TypedDict):
    """Everything a command read and checked — ``data.strict_csv.build_data_report``. ``ok`` is the
    conjunction of "no top-level error" and every file's own ``ok``; ``join`` is None for a read
    that joined nothing (``check-data``, ``describe``)."""

    ok: bool
    files: list[FileReportEntry]
    join: JoinInfo | None
    errors: list[DataIssue]
