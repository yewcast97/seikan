"""Emitted-shape declarations: document sections outside the summary — the run report's identity and
outputs, the schema document's threshold rows, the error envelope. The document roots live in
:mod:`seikan.emitted`, beside their validation."""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

from seikan.types.scalars import (
    JsonValue,
)


class ThresholdsSnapshot(TypedDict):
    """The four thresholds actually used — ``checklist.thresholds.Thresholds.snapshot``, the run
    report's ``identity.thresholds``."""

    min_n: int
    min_n_nonoverlap: int
    max_concentration: float
    max_cells: int


class DataDigest(TypedDict):
    """One bound data key's provenance — an entry of the run report's ``identity.data_digests``,
    built by the CLI."""

    path: str
    column: str | None
    sha256: str | None


#: Where a threshold's value came from — the SOURCE, never the value.
type ThresholdProvenance = Literal["default", "env", "cli"]


class ReportIdentity(TypedDict):
    """WHICH thesis ran on WHICH inputs under WHICH thresholds — the run report's ``identity``
    section, built by the CLI."""

    name: str
    dsl_hash: str
    data_digests: dict[str, DataDigest]
    thresholds: ThresholdsSnapshot
    thresholds_canonical: bool
    thresholds_provenance: dict[str, ThresholdProvenance]
    environment: dict[str, str]


class OutputEntry(TypedDict):
    """One file a run wrote — an entry of the run report's ``outputs``, keyed in NOMINATION order.
    ``rows_written`` rides every CSV output; the report's own entry carries the path alone."""

    path: str
    rows_written: NotRequired[int]


class ThresholdDoc(TypedDict):
    """One threshold's documentation row — an entry of the schema document's ``thresholds``,
    rendered by the CLI."""

    field: str
    default: JsonValue
    env_var: str
    cli_flag: str


class ValidationRecord(TypedDict):
    """One pydantic validation failure, JSON-safe — an entry of an error envelope's ``errors``,
    built by the CLI."""

    loc: list[str | int]
    msg: str
    type: str


class ErrorEnvelope(TypedDict):
    """The machine-readable error a failing command emits on stdout — the ``error`` section of
    ``emitted.ErrorDocument``. ``type`` names the class the exit code reflects; ``errors`` rides
    only the two pydantic-backed classes, which have structured records to carry."""

    type: Literal["usage", "data_invalid", "dsl_invalid", "thresholds_invalid", "internal"]
    message: str
    errors: NotRequired[list[ValidationRecord]]
