"""Runtime validation of the EMITTED documents — the contract in ``seikan.types``, with teeth.

One root per document the CLI writes. The four success roots are validated by the CLI's one
serializer against the exact ``json_safe``'d payload about to be serialized — the bytes on disk are
the bytes that validated — and ``@with_config(extra="forbid")`` on a validated root propagates to
every nested config-less TypedDict, so an undeclared key ANYWHERE in the tree refuses: that is the
drift detector. Validation is ``strict``: numeric strings and bools do not coerce into numbers (lax
coercion is exactly how drift hides), while an ``int`` into a ``float`` field remains valid. The
builders write each root as one literal, so the type checker holds a builder to its root too.

Shape is not the whole contract: the CSCV ``summary.pbo`` block's pbo/reason pairing and ledgers
(:func:`_check_pbo`), which no ``TypedDict`` can state, ride the run root's summary as an
``AfterValidator`` and refuse through the same ``ValidationError`` path.

Not validated: the ``schema`` document (static contract prose — validating "JSON is JSON"
asserts nothing) and the error envelopes (a validation raise inside an error handler would
destroy the envelope, the exit code and the diagnosis at once — the failure ``json_safe``'s
totality doctrine exists to prevent). Their roots type the builders and carry no config.

A refusal raises :class:`DocumentContractError`: emitting the document anyway would put an artifact
no caller can trust on disk with a clean exit code.
"""

from __future__ import annotations

from typing import Annotated, Literal, NotRequired, TypedDict

from pydantic import AfterValidator, ConfigDict, TypeAdapter, ValidationError, with_config

from seikan.types import (
    ChecklistSection,
    DataReport,
    ErrorEnvelope,
    FileProfile,
    JsonValue,
    OutputEntry,
    RefusalStub,
    ReportIdentity,
    RunSummary,
    ThresholdDoc,
)


class DocumentContractError(RuntimeError):
    """An emitted document violated the contract ``seikan.types`` declares — a seikan bug.

    Deliberately a ``RuntimeError`` so it rides the CLI's catch-all to the exit-4 ``internal``
    envelope; re-raising the pydantic ``ValidationError`` would be mis-caught as the exit-3
    ``dsl_invalid`` class, which blames the caller's thesis for seikan's own drift.
    """


def _check_pbo(summary: RunSummary) -> RunSummary:
    """The CSCV block's cross-field invariants — what a ``TypedDict`` cannot state: the pbo/reason
    pairing (``pbo`` is null exactly when ``reason`` is set — a declined block says why, a scored
    one names no reason), the population ledger ``0 <= n_candidates <= n_cells_scoreable <=
    n_cells_declared``, closed by ``pbo.n_cells_declared == summary.n_cells_declared`` (the
    runner hands CSCV the declared cell count, one per declared combo × horizon, so the block's
    top rung IS the summary's declared grid), and the per-split ledger ``0 <= n_splits <=
    n_splits_attempted``, ``0 <= n_candidates_min <= n_candidates``.

    Runs AFTER the strict shape validation (every count is an ``int`` by then; none is nullable) on
    the ``run`` document's summary, and holds on EVERY path ``cscv_pbo`` returns — scored (``pbo`` a
    fraction over at least six scored splits: never NaN, so never a reasonless null) or declined, a
    declined block carrying the population it established before declining. A violation raises
    ``ValueError``, which pydantic folds into the ``ValidationError`` :func:`validate_emitted`
    re-raises as :class:`DocumentContractError`.
    """
    pbo = summary["pbo"]
    if (pbo["pbo"] is None) != (pbo["reason"] is not None):
        raise ValueError(
            "summary.pbo pbo/reason pairing (pbo is null exactly when reason is set) is violated: "
            f"pbo {pbo['pbo']!r} beside reason {pbo['reason']!r}"
        )
    population = (
        pbo["n_candidates"],
        pbo["n_cells_scoreable"],
        pbo["n_cells_declared"],
        summary["n_cells_declared"],
    )
    n_candidates, n_scoreable, n_declared, n_grid = population
    if not 0 <= n_candidates <= n_scoreable <= n_declared == n_grid:
        raise ValueError(
            "summary.pbo population ledger 0 <= n_candidates <= n_cells_scoreable <= "
            "pbo.n_cells_declared == summary.n_cells_declared is violated: "
            + " / ".join(map(str, population))
        )
    if not (
        0 <= pbo["n_splits"] <= pbo["n_splits_attempted"]
        and 0 <= pbo["n_candidates_min"] <= n_candidates
    ):
        raise ValueError(
            "summary.pbo per-split ledger 0 <= n_splits <= n_splits_attempted, 0 <= "
            f"n_candidates_min <= n_candidates is violated: {pbo['n_splits']} / "
            f"{pbo['n_splits_attempted']}, {pbo['n_candidates_min']} / {n_candidates}"
        )
    return summary


@with_config(ConfigDict(extra="forbid"))
class RunReportDocument(TypedDict):
    """The ``--report-out`` document, sections required, in the fixed layer order."""

    seikan_version: str
    report_schema_version: int
    command: Literal["run"]
    identity: ReportIdentity
    data_report: DataReport
    outputs: dict[str, OutputEntry]
    summary: Annotated[RunSummary, AfterValidator(_check_pbo)]
    checklist: ChecklistSection
    metric_roles: dict[str, JsonValue]


@with_config(ConfigDict(extra="forbid"))
class HashDocument(TypedDict):
    """The ``seikan hash`` stdout document: canonical identity plus the exact data-key set."""

    seikan_version: str
    report_schema_version: int
    command: Literal["hash"]
    name: str
    dsl_hash: str
    data_keys: list[str]


@with_config(ConfigDict(extra="forbid"))
class CheckDataDocument(TypedDict):
    """The ``seikan check-data`` stdout document — emitted at exit 0 AND at exit 2, so the exit-2
    emission validates too: that refusal document IS the command's document."""

    seikan_version: str
    report_schema_version: int
    command: Literal["check-data"]
    data_report: DataReport


@with_config(ConfigDict(extra="forbid"))
class DescribeDocument(TypedDict):
    """The ``seikan describe`` stdout document — like ``check-data``, emitted at both exit
    tiers."""

    seikan_version: str
    report_schema_version: int
    command: Literal["describe"]
    data_report: DataReport
    profiles: list[FileProfile | RefusalStub]
    describe_roles: dict[str, JsonValue]


class SchemaDocument(TypedDict):
    """The ``seikan schema`` stdout document: the static contract sections, in emitted order —
    the DSL's JSON Schema, the thresholds, the checklist contract, the output field
    dictionaries and the CSV contracts, the exit codes, and the compact role maps the run and
    describe documents stamp."""

    seikan_version: str
    report_schema_version: int
    command: Literal["schema"]
    dsl_json_schema: dict[str, JsonValue]
    thresholds: list[ThresholdDoc]
    checklist_contract: dict[str, JsonValue]
    report_fields: dict[str, JsonValue]
    describe_fields: dict[str, JsonValue]
    csv_format: dict[str, JsonValue]
    observations_csv: dict[str, JsonValue]
    root_series_csv: dict[str, JsonValue]
    firings_csv: dict[str, JsonValue]
    exit_codes: dict[str, JsonValue]
    metric_roles: dict[str, JsonValue]
    describe_roles: dict[str, JsonValue]


class ErrorDocument(TypedDict):
    """Every failing command's stdout document: the header, the ``error`` envelope and — on the
    exit-2 data class — the ``data_report`` that diagnoses it. ``command`` is None for a usage
    error raised before a subcommand resolved (bare ``seikan``, an unknown subcommand)."""

    seikan_version: str
    report_schema_version: int
    command: str | None
    error: ErrorEnvelope
    data_report: NotRequired[DataReport]


#: Every document the CLI writes.
type Document = (
    RunReportDocument
    | HashDocument
    | CheckDataDocument
    | DescribeDocument
    | SchemaDocument
    | ErrorDocument
)


# One adapter per document kind, built once at import — validation cost is a few milliseconds
# against an O(grid × length) run. Keyed by the document's ``command``.
_ADAPTERS: dict[str, TypeAdapter[object]] = {
    "run": TypeAdapter(RunReportDocument),
    "hash": TypeAdapter(HashDocument),
    "check-data": TypeAdapter(CheckDataDocument),
    "describe": TypeAdapter(DescribeDocument),
}


def validate_emitted(command: str, safe_doc: object) -> None:
    """Refuse an emitted document that violates its declared contract; return nothing.

    ``safe_doc`` must already be ``json_safe``'d — this validates the exact payload about to be
    serialized, where every NaN has become null and every Timestamp a string. The adapter's
    return value is DISCARDED on purpose: strict mode still accepts an ``int`` into a ``float``
    field by constructing a new float, and writing the validator's copy back would silently
    rewrite emitted bytes (``20`` → ``20.0``). The original document is what gets written.
    """
    try:
        _ADAPTERS[command].validate_python(safe_doc, strict=True)
    except ValidationError as exc:
        raise DocumentContractError(
            f"the {command!r} document violates the emitted contract declared in "
            f"seikan.types/seikan.emitted — this is a seikan bug, not an input problem: {exc}"
        ) from exc
