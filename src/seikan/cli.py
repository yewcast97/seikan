"""The seikan CLI — a stateless statistical reporter for callers.

Five subcommands behind one parser: ``run`` (measure a thesis and write the outputs the caller
nominates, one flag each), ``hash`` (a thesis's canonical identity and the data keys a run must
bind), ``check-data`` (the strict-CSV read of data files alone), ``describe`` (profile data files;
it measures nothing) and ``schema`` (the DSL JSON Schema and the contract reference; ``--markdown``
the DSL guide).

What a caller meets — the flags, what each exit code says and which refusal carries it, the silence
of a successful ``run``, the report's layer order — is stated by CONTRACT.md ("the CLI contract"),
by ``contract.EXIT_CODES`` and by the guide's section on reading the result. The comments here keep
each mechanism and its reason.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import traceback
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
from typing import Any, NoReturn, TypedDict, cast

from pydantic import ValidationError

import seikan
from seikan.api import list_firings, run_event_study
from seikan.checklist import ENV_PREFIX, Thresholds, env_var, env_var_is_set, grade_summary
from seikan.contract import (
    CHECKLIST_CONTRACT,
    CSV_FORMAT,
    DESCRIBE_FIELDS,
    DESCRIBE_ROLES,
    EXIT_CODES,
    EXIT_DATA,
    EXIT_INTERNAL,
    EXIT_OK,
    EXIT_REQUEST,
    FIRINGS_CSV,
    METRIC_ROLES,
    OBSERVATIONS_CSV,
    REPORT_FIELDS,
    ROOT_SERIES_CSV,
)
from seikan.data.market_data import DataFiles, MarketData, load_market_data, resolve_data_files
from seikan.data.strict_csv import DataError, build_data_report, header_key, read_strict_csv
from seikan.describe import DEFAULT_WINDOWS, describe_files
from seikan.dsl.schema import DslDocument, Thesis, canonical_dsl_hash
from seikan.emitted import (
    CheckDataDocument,
    DescribeDocument,
    Document,
    ErrorDocument,
    HashDocument,
    RunReportDocument,
    SchemaDocument,
    validate_emitted,
)
from seikan.serialize import (
    json_safe,
    staged_outputs,
    write_indexed_csv,
    write_observations_csv,
)
from seikan.study.result import EventStudyResult
from seikan.types import (
    DataReport,
    ErrorEnvelope,
    OutputEntry,
    ReportIdentity,
    ThresholdProvenance,
    ValidationRecord,
)

#: The shape version every document's header stamps — the documents' keys and their nesting, the run
#: report's layer order, the error envelope — so a reader-visible shape change bumps it. Orthogonal
#: to ``statistics_version`` (the estimators) and ``checklist.checklist_version`` (the checklist's
#: semantics).
REPORT_SCHEMA_VERSION = 6


#: Ceiling on the ``--windows`` list. A cap, not a setting: past it the request is a usage error,
#: because an unbounded window list is the one way a caller could push the describe document's
#: size toward a per-bar payload — and the bounded-output invariant is not negotiable.
MAX_DESCRIBE_WINDOWS = 16


#: Each threshold's argparse type, by ``Thresholds`` field name — the one name its flag
#: (:func:`_threshold_flag`) and its ``SEIKAN_*`` variable derive from; ``checklist.thresholds``
#: says which overrides which. ``seikan schema`` renders this map, so the flags, the env-var listing
#: and the docs follow the settings model.
_THRESHOLD_TYPES: dict[str, type] = {
    name: cast("type", info.annotation) for name, info in Thresholds.model_fields.items()
}


def _threshold_flag(field: str) -> str:
    """The CLI flag that overrides a ``Thresholds`` field."""
    return f"--{field.replace('_', '-')}"


def _dumps(doc: Document, pretty: bool = False, validate_as: str | None = None) -> str:
    # The ONE serializer of every JSON document seikan produces, the report FILE and the stdout
    # error envelopes alike. ``allow_nan=False`` is a hard backstop: ``json_safe`` already maps
    # every non-finite float to null, and if that ever regressed, raising here — inside an error
    # handler, mid-write of a report file — beats writing ``NaN``/``Infinity`` tokens no strict JSON
    # parser can read back. Do not "fix" this by dropping the flag.
    #
    # ``validate_as`` names the success document to hold to its root; the error envelopes and the
    # static ``schema`` dump pass nothing. ``emitted.py`` says what is validated, what is not, and
    # why a violation is exit 4.
    safe = json_safe(doc)
    if validate_as is not None:
        validate_emitted(validate_as, safe)
    return (
        json.dumps(
            safe,
            sort_keys=False,
            allow_nan=False,
            indent=2 if pretty else None,
            separators=None if pretty else (",", ":"),
        )
        + "\n"
    )


def _emit(doc: Document, pretty: bool = False, validate_as: str | None = None) -> None:
    sys.stdout.write(_dumps(doc, pretty, validate_as))


class _Header(TypedDict):
    seikan_version: str
    report_schema_version: int


def _header() -> _Header:
    # What every JSON document opens with, before its ``command`` — every success document and every
    # error envelope — so a caller reads the versions the same way whatever the outcome.
    return {"seikan_version": seikan.__version__, "report_schema_version": REPORT_SCHEMA_VERSION}


class _UsageError(Exception):
    """A usage error — argparse's own, or a ``run`` request refused before any data is read (its
    bindings, its nominated outputs) — captured for the exit-3 ``usage`` envelope. ``command`` is
    the failing subcommand, or None for a pre-subcommand error (bare ``seikan``, an unknown
    subcommand choice)."""

    def __init__(self, message: str, command: str | None = None) -> None:
        super().__init__(message)
        self.command = command


def _validation_records(exc: ValidationError) -> list[ValidationRecord]:
    """JSON-safe error records from a pydantic ``ValidationError``. ``include_context=False`` drops
    the ``ctx``, which can carry the ORIGINAL (non-serializable) exception a custom validator
    raised — emitting it would crash the envelope handler with ``TypeError``; the human text
    already lives in each error's ``msg``."""
    return [
        {"loc": list(e.get("loc", ())), "msg": e.get("msg"), "type": e.get("type")}
        for e in exc.errors(include_url=False, include_context=False)
    ]


class _ThresholdsInvalidError(ValueError):
    """Invalid threshold configuration — an out-of-domain CLI flag or ``SEIKAN_*`` env var,
    or (under ``extra="forbid"``) an unknown ``SEIKAN_*``-prefixed var. Kept distinct so it maps
    to its own exit-3 envelope (``type: "thresholds_invalid"``): ``Thesis`` validation raises the
    same pydantic ``ValidationError`` type, so the DSL branch cannot discriminate by class. The
    structured pydantic records ride ``.records``."""

    def __init__(self, message: str, records: list[ValidationRecord]) -> None:
        super().__init__(message)
        self.records = records


def _thresholds_invalid(exc: ValidationError) -> _ThresholdsInvalidError:
    """Shape a thresholds ``ValidationError`` into the exit-3 ``thresholds_invalid`` envelope: a
    short summary message plus the structured ``errors`` records (an unknown ``SEIKAN_*`` var's
    name lands in a record's ``msg``)."""
    records = _validation_records(exc)
    n = len(records)
    return _ThresholdsInvalidError(f"{n} invalid threshold setting{'' if n == 1 else 's'}", records)


def _thresholds(args: argparse.Namespace) -> Thresholds:
    overrides = {}
    for field in _THRESHOLD_TYPES:
        value = getattr(args, field)
        if value is not None:
            overrides[field] = value
    try:
        return Thresholds(**overrides)
    except ValidationError as exc:
        raise _thresholds_invalid(exc) from exc


def _thresholds_provenance(args: argparse.Namespace) -> dict[str, ThresholdProvenance]:
    """Per threshold: ``"cli"`` (a flag was passed), ``"env"`` (a ``SEIKAN_*`` var is set), else
    ``"default"`` — the SOURCE, not the value, which ``identity.thresholds`` alone cannot say: a var
    set to the canonical default still reads ``"env"``, the report being a function of the ambient
    ``SEIKAN_*`` environment too."""
    prov: dict[str, ThresholdProvenance] = {}
    for field in _THRESHOLD_TYPES:
        if getattr(args, field) is not None:
            prov[field] = "cli"
        elif env_var_is_set(field):
            prov[field] = "env"
        else:
            prov[field] = "default"
    return prov


def _parse_pairs(
    raw: list[str] | None,
    *,
    flag: str,
    value_word: str,
    lower_value: bool,
    msg_not_pair: str,
    msg_dupe: str,
) -> dict[str, str]:
    """The ``KEY=VALUE`` pair parser behind ``--data`` and ``--column``, which address one flat key
    namespace.

    Split on the FIRST ``=`` only: a key may not contain one (the DSL refuses it) while a path or a
    column header can, so the separator is never ambiguous. Refuses a non-pair, an empty key, an
    empty value and a duplicate key — two pairs naming one key would make the run choose which file
    or column it read. ``lower_value`` reads the value as the strict reader compares headers
    (``strict_csv.header_key``), ONCE, here: a column matches case-insensitively, and the one
    spelling that reaches the loader is the one the report's ``data_digests`` stamps. The refusal
    MESSAGES are each flag's own, passed in verbatim.
    """
    pairs: dict[str, str] = {}
    for item in raw or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise _UsageError(f"{flag} {item!r} {msg_not_pair}", "run")
        key = key.strip()
        value = header_key(value) if lower_value else value.strip()
        if not key or not value:
            raise _UsageError(
                f"{flag} {item!r} needs both a key and a {value_word}, got "
                f"{'an empty key' if not key else f'an empty {value_word}'}",
                "run",
            )
        if key in pairs:
            raise _UsageError(
                f"{flag} names {key!r} twice ({pairs[key]!r} and {value!r}) — {msg_dupe}",
                "run",
            )
        pairs[key] = value
    return pairs


def _user_path(raw: str) -> str:
    """A path argument as the caller means it: a leading ``~`` (or ``~user``) is that home
    directory, expanded ONCE where the command line is parsed — every path argument and every
    ``--data`` path — so the loader, the collision checks, the writes and the report's
    ``data_digests`` / ``outputs`` paths all read one spelling: checks that expanded it alone would
    protect another file than the one the run reads. Nothing else is respelled (``""`` stays the
    empty path its own refusal names)."""
    return os.path.expanduser(raw)


def _parse_data_pairs(raw: list[str] | None) -> dict[str, str]:
    """``--data KEY=PATH`` pairs → ``{key: path}`` (each path through :func:`_user_path`), or a
    usage refusal."""
    pairs = _parse_pairs(
        raw,
        flag="--data",
        value_word="path",
        lower_value=False,
        msg_not_pair=(
            "is not a KEY=PATH pair (the key names a series the thesis "
            "declares; the path is the CSV behind it)"
        ),
        msg_dupe=(
            "one key answers one series, and a run must not have to choose which file it read"
        ),
    )
    return {key: _user_path(path) for key, path in pairs.items()}


def _parse_column_pairs(raw: list[str] | None) -> dict[str, str]:
    """``--column KEY=COL`` pairs → ``{key: column}`` (column lowercased once, at the door), or a
    usage refusal."""
    return _parse_pairs(
        raw,
        flag="--column",
        value_word="column",
        lower_value=True,
        msg_not_pair=(
            "is not a KEY=COL pair (the key names a series the thesis "
            "declares; COL is the column of that key's CSV to read)"
        ),
        msg_dupe=(
            "one key reads one column, and a run must not have to choose which one it measured"
        ),
    )


def _declared_input_paths(thesis_path: str, resolution: dict[str, str]) -> dict[Path, str]:
    """Every file this run READS, resolved, mapped to the name a refusal quotes it by: every bound
    CSV and the thesis file itself — the input ``identity.dsl_hash`` is computed over, and the
    easiest collision to type by accident, ``--report-out`` sitting one argument away from it. Read
    off the path mapping rather than the loader's ``data_report``: the refusal this feeds lands
    before a byte is read."""
    found: dict[Path, str] = {Path(thesis_path).resolve(): "the thesis file"}
    for key, path in resolution.items():
        # setdefault: one file may answer two keys (a target that is also the benchmark); the
        # FIRST key is the one a refusal message quotes, and either is equally true.
        found.setdefault(Path(path).resolve(), f"--data {key}")
    return found


def _preflight_outputs(
    nominated: list[tuple[str, str]], thesis_path: str, resolution: dict[str, str]
) -> None:
    """Refuse a set of output nominations that cannot ALL be honored — before any compute, each
    an exit-3 ``usage`` refusal, since nothing about the data can make such a request
    answerable:

    - an EMPTY path: argparse did receive the flag, so reading it as "not nominated" would exit 0
      having skipped an output the caller asked for;
    - an unwritable path (a missing directory, no permission, a directory itself);
    - TWO flags naming one file: the writes are sequential overwrites, so the later output would
      destroy the earlier one while the report enumerated both;
    - an output naming one of the run's own INPUTS (:func:`_declared_input_paths`): the run would
      overwrite the evidence it measures and stamp an identity for it.

    "One file" is the FILESYSTEM's answer, never a spelling's: a case-insensitive volume — the
    default on macOS and Windows — opens ``OUT.json`` as ``out.json``, and a hard link, a symlink or
    a name the volume normalizes (Unicode forms) is the same file under another spelling. So every
    nomination is opened for APPEND in flag order (an existing file is left untouched), and two
    paths are one file when the filesystem reports one (device, inode) for both
    (``os.path.samestat``).

    Non-destructive: every file the probe had to create is removed again, on every exit — for a
    dangling symlink that is the file created at its target, the link itself left in place. Only the
    obvious cases are preflighted: a write failure during the run still surfaces as exit 4, every
    nominated file as it was (``serialize.staged_outputs``)."""
    for flag, raw in nominated:
        if not raw.strip():
            raise _UsageError(f"{flag} needs a file path, got an empty string", "run")
    inputs: list[tuple[Path, str, os.stat_result]] = []
    for path, field in _declared_input_paths(thesis_path, resolution).items():
        try:
            inputs.append((path, field, path.stat()))
        except OSError:
            continue  # a missing input is the loader's refusal, not an output collision
    created: list[Path] = []
    try:
        probed: list[tuple[str, str, os.stat_result]] = []
        for flag, raw in nominated:
            p = Path(raw)
            existed = p.exists()
            try:
                with p.open("a"):
                    pass
                st = p.stat()
            except OSError as exc:
                raise _UsageError(f"output path {raw!r} is not writable: {exc}", "run") from exc
            if not existed:
                created.append(p.resolve())  # a dangling link's TARGET, never the link itself
            for other_flag, other_raw, other_st in probed:
                if os.path.samestat(st, other_st):
                    named = (
                        f"both name {raw!r}"
                        if p.resolve() == Path(other_raw).resolve()
                        else f"name one file ({raw!r} and {other_raw!r}: the filesystem resolves "
                        "both spellings to the same file)"
                    )
                    raise _UsageError(
                        f"{flag} and {other_flag} {named} — each output needs its own path, or "
                        "the later write silently destroys the earlier one",
                        "run",
                    )
            for path, field, ist in inputs:
                if os.path.samestat(st, ist):
                    named = (
                        repr(raw)
                        if p.resolve() == path
                        else f"{raw!r}: the filesystem resolves both spellings to the same file"
                    )
                    raise _UsageError(
                        f"{flag} would overwrite {field} ({named}) — a run never writes over its "
                        "own input",
                        "run",
                    )
            probed.append((flag, raw, st))
    finally:
        for p in created:
            p.unlink(missing_ok=True)


class _ThesisUnreadableError(ValueError):
    """A thesis that cannot be read as a document → exit 3, the ordinary ``dsl_invalid`` envelope
    (an invalid request, never an internal error): a path that names no readable file (missing, a
    directory, no permission), bytes that are not UTF-8, or text that is not strict JSON —
    malformed, a ``NaN``/``Infinity`` literal, an object key given twice, an integer past Python's
    digit limit, nesting past the recursion limit."""


def _reject_non_finite(literal: str) -> NoReturn:
    # JSON proper has no NaN/Infinity; Python's decoder accepts them as an extension, which would
    # admit a threshold that makes every comparison undefined and a ``dsl_hash`` computed over a
    # token no strict parser can read back.
    raise _ThesisUnreadableError(
        f"thesis contains the non-standard JSON literal {literal!r} — numeric values must be "
        "finite (JSON has no NaN/Infinity; a non-finite threshold decides nothing)"
    )


def _refuse_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # Python's decoder silently keeps the LAST occurrence of a key, so ``extra="forbid"`` never sees
    # the shadowed spelling and the hash names a document whose earlier key the author may have
    # believed was in force.
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise _ThesisUnreadableError(
                f"thesis contains the JSON object key {key!r} more than once — a repeated key "
                "silently discards its earlier value (last-key-wins), so which claim the "
                "document makes would depend on the parser"
            )
        obj[key] = value
    return obj


def _parse_thesis(data: bytes) -> tuple[DslDocument, Thesis]:
    """The ONE thesis parse: UTF-8 bytes, strict JSON (no non-finite literals, no duplicate
    object keys at any depth), then DSL validation — shared by the file and stdin paths so the
    two cannot drift. Everything short of a JSON document is a :class:`_ThesisUnreadableError`
    (a ``UnicodeDecodeError`` is a ``ValueError`` too)."""
    try:
        raw = json.loads(
            data.decode("utf-8"),
            parse_constant=_reject_non_finite,
            object_pairs_hook=_refuse_duplicate_keys,
        )
    except (ValueError, RecursionError) as exc:
        raise _ThesisUnreadableError(str(exc)) from exc
    return raw, Thesis.model_validate(raw)


def _load_thesis(path: str) -> tuple[DslDocument, Thesis]:
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise _ThesisUnreadableError(str(exc)) from exc
    return _parse_thesis(data)


def _add_threshold_flags(p: argparse.ArgumentParser) -> None:
    group = p.add_argument_group(f"checklist thresholds (override {ENV_PREFIX}* env vars)")
    for field, kind in _THRESHOLD_TYPES.items():
        group.add_argument(
            _threshold_flag(field),
            type=kind,
            default=None,
            dest=field,
            help=f"override {field} (env {env_var(field)})",
        )


def _environment() -> dict[str, str]:
    """The numeric stack for ``identity.environment``: interpreter + the four numeric libraries.

    Installed-distribution versions via ``importlib.metadata`` — the same source the top-level
    ``seikan_version`` uses — so the stamp says what actually ran, not what a lockfile intended."""
    from importlib.metadata import version

    return {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "pandas": version("pandas"),
        "scipy": version("scipy"),
        "numba": version("numba"),
    }


def _nominated_outputs(args: argparse.Namespace) -> list[tuple[str, str]]:
    """The run's nominated ``(flag, path)`` pairs in flag order; a request that nominates none is
    refused here, before the thesis file is read."""
    # PRESENCE decides nomination, never truthiness: argparse hands back None for a flag never
    # passed and "" for one passed empty, and the second asked for an output and named it unusably.
    # :func:`_preflight_outputs` refuses it, where truthiness would let ``--report-out ""`` exit 0
    # having written no report at all.
    nominated = [
        (flag, path)
        for flag, path in (
            ("--report-out", args.report_out),
            ("--observations-out", args.observations_out),
            ("--root-series-out", args.root_series_out),
            ("--firings-out", args.firings_out),
        )
        if path is not None
    ]
    # Malformed whatever the thesis says, so refused before a single file is read: a zero-flag run
    # against a nonexistent thesis path is ``usage``, never ``dsl_invalid``.
    if not nominated:
        raise _UsageError(
            "at least one of --report-out, --observations-out, --root-series-out, "
            "--firings-out "
            "is required",
            "run",
        )
    return nominated


def _validate_request(
    args: argparse.Namespace,
    thesis: Thesis,
    mapping: dict[str, str],
    columns: dict[str, str],
    nominated: list[tuple[str, str]],
) -> tuple[DataFiles, Thresholds]:
    """Everything exit-3 refusable about the request, in the documented order: key resolution →
    thresholds → the output-set checks → per-path writability and filesystem aliasing. All
    before a byte of data."""
    # What a binding must answer is :func:`resolve_data_files`'s rule; its refusal is a ``usage``
    # one here, before any file is touched.
    try:
        files = resolve_data_files(thesis, mapping, columns)
    except ValueError as exc:
        raise _UsageError(str(exc), "run") from exc
    # Thresholds are built ALWAYS, even when no report will be written: the ``SEIKAN_*`` namespace
    # is owned, and whether a flag or env var is legal cannot depend on which outputs were
    # nominated. Nomination governs COMPUTE, never request validation.
    thresholds = _thresholds(args)
    # BEFORE the O(grid × length) run, not after it.
    _preflight_outputs(nominated, args.thesis, mapping)

    return files, thresholds


def _write_lazy_outputs(
    args: argparse.Namespace, thesis: Thesis, md: MarketData, stage: Callable[[str], str]
) -> tuple[EventStudyResult | None, dict[str, OutputEntry]]:
    """Compute follows nomination: the event study for the report or the observations, ONE listing
    call for the two per-bar CSVs, each CSV written to its ``stage``d temporary. Returns the result
    (None where no event study ran) and ``outputs``, keyed in nomination order. ``md`` is the run's
    ONE materialized ``MarketData``: both entry points take it and never load, and the evaluation
    memos ride it, so every series and condition is built at most once, whichever path asks first.
    """
    # NOMINATION order — report, observations, root_series, firings — so the report's own entry is
    # inserted first even though its file is staged last (:func:`_cmd_run`).
    outputs: dict[str, OutputEntry] = {}
    if args.report_out is not None:
        outputs["report"] = {"path": args.report_out}

    result = None
    if args.report_out is not None or args.observations_out is not None:
        result = run_event_study(thesis, md)  # sufficiency/volume guards: DataError → exit 2
        if args.observations_out is not None:
            outputs["observations"] = {
                "path": args.observations_out,
                "rows_written": write_observations_csv(result, stage(args.observations_out)),
            }
    if args.root_series_out is not None or args.firings_out is not None:
        # ONE listing call serves BOTH per-bar outputs, two frames of the same ``FiringListing``.
        # When both kinds of output are nominated the event study runs FIRST, so every ``DataError``
        # surfaces from the strict path: its guards are a superset of the listing's (horizon
        # sufficiency, the features in the volume guard).
        listing = list_firings(thesis, md)
        # root_series first, so `outputs` keeps its declared key order whichever flags were passed.
        if args.root_series_out is not None:
            outputs["root_series"] = {
                "path": args.root_series_out,
                "rows_written": write_indexed_csv(listing.root_series, stage(args.root_series_out)),
            }
        if args.firings_out is not None:
            outputs["firings"] = {
                "path": args.firings_out,
                "rows_written": write_indexed_csv(listing.firing_mask, stage(args.firings_out)),
            }

    return result, outputs


def _report_text(
    args: argparse.Namespace,
    raw: DslDocument,
    result: EventStudyResult | None,
    outputs: dict[str, OutputEntry],
    mapping: dict[str, str],
    columns: dict[str, str],
    thresholds: Thresholds,
) -> str:
    """The ``run`` document for ``--report-out``, serialized and contract-validated."""
    # Nominating ``--report-out`` ran the study, and the load's ``data_report`` rides its result, so
    # both are present here BY CONSTRUCTION. Checked with a real raise (never ``assert``, which
    # ``python -O`` strips): if the lazy-compute branches are ever rearranged, this is the exit-4
    # internal envelope instead of a report with a hole where its identity should be.
    if result is None or result.data_report is None:
        raise RuntimeError("--report-out nominated but the event study did not run")
    # The identity layer — WHICH thesis ran on WHICH inputs under WHICH thresholds: a changed rule
    # set (``dsl_hash``), data byte (``data_digests``), threshold (``thresholds``) or threshold
    # PROVENANCE is a visibly distinct run. What each field says is
    # ``contract.REPORT_FIELDS["identity"]``; ``thresholds_canonical`` lives here (an identity
    # fact), not in the checklist. A digest entry is keyed by the LOGICAL key, what two runs are
    # compared on, so a re-run over re-pulled data is a legible diff rather than a renamed row; its
    # ``column`` is ALWAYS present, null where the key bound none: a stamp that appears only
    # sometimes reads as a different document rather than as a different answer. The sha256 is
    # looked up BY PATH — it is a property of the file's bytes, so two keys answered by one file
    # share one digest while keeping their own column — and the loader reads each distinct path once
    # (``strict_csv.StrictCsvReader``), so every key bound to it measured the bytes that digest
    # names.
    digest_by_path = {f["path"]: f["sha256"] for f in result.data_report["files"]}
    identity: ReportIdentity = {
        "name": result.thesis.name,
        "dsl_hash": canonical_dsl_hash(raw),
        "data_digests": {
            key: {
                "path": path,
                "column": columns.get(key),
                "sha256": digest_by_path.get(path),
            }
            for key, path in mapping.items()
        },
        "thresholds": thresholds.snapshot(),
        "thresholds_canonical": thresholds.is_canonical(),
        "thresholds_provenance": _thresholds_provenance(args),
        "environment": _environment(),
    }
    doc: RunReportDocument = {
        **_header(),
        "command": "run",
        "identity": identity,
        "data_report": result.data_report,
        "outputs": outputs,
        # HONESTY INVARIANT: the engine summary is embedded VERBATIM before the checklist runs — the
        # checklist renders a per-cell result ABOUT it and can never filter a cell out of it,
        # non-firing and unmet cells included. It cannot change the exit code either: ``_cmd_run``
        # returns ``EXIT_OK`` unconditionally, so the only thing a checklist result moves is the
        # content of ``checklist``.
        "summary": result.summary,
        "checklist": grade_summary(result.summary, thresholds),
        "metric_roles": METRIC_ROLES,
    }
    return _dumps(doc, args.pretty, validate_as="run")


def _cmd_run(args: argparse.Namespace) -> int:
    nominated = _nominated_outputs(args)
    raw, thesis = _load_thesis(args.thesis)  # unreadable or invalid → exit 3 in main()
    mapping = _parse_data_pairs(args.data)
    columns = _parse_column_pairs(args.column)
    files, thresholds = _validate_request(args, thesis, mapping, columns, nominated)
    # The market data is loaded exactly ONCE, here, and both compute paths share it: after every
    # exit-3 refusal and before any O(grid × length) compute, so a strict-CSV violation is exit 2
    # ahead of all measurement work.
    md = load_market_data(thesis.data, files)  # DataError → exit 2 in main()
    # Every nominated file is STAGED and published only once the last of them, the report, is
    # written (``serialize.staged_outputs``, which states the one window the renames leave open): a
    # failure before that — a refused run included — leaves every target as it was. The report is
    # staged LAST and so renamed last: it ENUMERATES the other outputs, so it never vouches for a
    # file that did not land.
    with staged_outputs() as stage:
        result, outputs = _write_lazy_outputs(args, thesis, md, stage)
        if args.report_out is not None:
            text = _report_text(args, raw, result, outputs, mapping, columns, thresholds)
            Path(stage(args.report_out)).write_text(text, encoding="utf-8")

    # Every nominated output was written and nothing went to stdout; no per-cell result reaches the
    # exit code (the honesty invariant, :func:`_report_text`).
    return EXIT_OK


def _cmd_hash(args: argparse.Namespace) -> int:
    # The identity a library caller computes with ``seikan.canonical_dsl_hash``, plus ``data_keys``,
    # the exact key set a ``run``'s ``--data`` must answer — the whole invocation from one document,
    # without Python. ``-`` reads the thesis from stdin, so a candidate document needs no scratch
    # file. Nothing here touches a data file or writes anything.
    if args.thesis == "-":
        # Read the BYTES, which ``_parse_thesis`` decodes as UTF-8 exactly as it does a file's:
        # ``sys.stdin.read()`` would decode with the locale (surrogateescape, never raising), so the
        # same thesis piped under a C/ASCII locale would hash to a DIFFERENT identity than its file
        # — two identities for one document, both exit 0.
        raw, thesis = _parse_thesis(sys.stdin.buffer.read())
    else:
        raw, thesis = _load_thesis(args.thesis)
    doc: HashDocument = {
        **_header(),
        "command": "hash",
        "name": thesis.name,
        "dsl_hash": canonical_dsl_hash(raw),
        "data_keys": thesis.data_keys(),
    }
    _emit(doc, args.pretty, validate_as="hash")
    return EXIT_OK


def _cmd_check_data(args: argparse.Namespace) -> int:
    reports = [read_strict_csv(path, expected_shape=args.shape)[1] for path in args.files]
    data_report = build_data_report(reports)
    doc: CheckDataDocument = {**_header(), "command": "check-data", "data_report": data_report}
    # Validated at BOTH exit tiers: the exit-2 emission is still this command's own document.
    _emit(doc, args.pretty, validate_as="check-data")
    return EXIT_OK if data_report["ok"] else EXIT_DATA


def _windows_arg(value: str) -> list[int]:
    """Parse ``--windows`` ("21,63,126") into an ordered list of BAR counts, or refuse: integers
    only, each >= 1, no duplicates (one would mint a duplicate JSON key), at most
    ``MAX_DESCRIBE_WINDOWS``. Order is PRESERVED — the document emits the windows as given. argparse
    funnels the ``ArgumentTypeError`` through ``error()``, the exit-3 ``usage`` envelope."""
    windows: list[int] = []
    for part in value.split(","):
        text = part.strip()
        if not text:
            raise argparse.ArgumentTypeError(
                f"empty window in {value!r} — one comma-separated list of bar counts"
            )
        try:
            w = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"window {text!r} is not an integer bar count"
            ) from None
        if w < 1:
            raise argparse.ArgumentTypeError(f"window {w} must be >= 1 (windows are BAR counts)")
        if w in windows:
            raise argparse.ArgumentTypeError(
                f"window {w} appears more than once — each window is profiled once, in the "
                "given order"
            )
        windows.append(w)
    if len(windows) > MAX_DESCRIBE_WINDOWS:
        raise argparse.ArgumentTypeError(
            f"{len(windows)} windows exceeds the cap of {MAX_DESCRIBE_WINDOWS}"
        )
    return windows


def _cmd_describe(args: argparse.Namespace) -> int:
    # The profiling twin of check-data: the same strict read admits or refuses each file, and the
    # document is emitted EITHER WAY, at check-data's exit tiers.
    body = describe_files(args.files, shape=args.shape, windows=args.windows)
    doc: DescribeDocument = {
        **_header(),
        "command": "describe",
        "data_report": body["data_report"],
        "profiles": body["profiles"],
        "describe_roles": DESCRIBE_ROLES,
    }
    _emit(doc, args.pretty, validate_as="describe")
    return EXIT_OK if body["data_report"]["ok"] else EXIT_DATA


def _cmd_schema(args: argparse.Namespace) -> int:
    if args.markdown:
        # A package resource, not a path beside this file: an install that is not a plain
        # directory tree (a zipped package) answers too. A wheel without it still raises
        # FileNotFoundError — the packaging omission pyproject's package-data comment describes.
        ref = files("seikan") / "reference" / "dsl-schema.md"
        sys.stdout.write(ref.read_text(encoding="utf-8"))
        return EXIT_OK
    # Class defaults straight from model_fields — never a live instance, which would read (and
    # crash on, or silently reflect) the ambient SEIKAN_* environment as if it were the default.
    fields = Thresholds.model_fields
    # Insertion order IS the document's key order (``emitted.SchemaDocument``): ``report_fields``
    # right after the contract that grades those fields, the describe dictionary beside it, the
    # output CSVs in nomination order, and ``metric_roles`` / ``describe_roles`` — the IDENTICAL
    # compact maps the run and describe documents stamp.
    doc: SchemaDocument = {
        **_header(),
        "command": "schema",
        "dsl_json_schema": Thesis.model_json_schema(),
        "thresholds": [
            {
                "field": field,
                "default": fields[field].default,
                "env_var": env_var(field),
                "cli_flag": _threshold_flag(field),
            }
            for field in _THRESHOLD_TYPES
        ],
        "checklist_contract": CHECKLIST_CONTRACT,
        "report_fields": REPORT_FIELDS,
        "describe_fields": DESCRIBE_FIELDS,
        "csv_format": CSV_FORMAT,
        "observations_csv": OBSERVATIONS_CSV,
        "root_series_csv": ROOT_SERIES_CSV,
        "firings_csv": FIRINGS_CSV,
        "exit_codes": EXIT_CODES,
        "metric_roles": METRIC_ROLES,
        "describe_roles": DESCRIBE_ROLES,
    }
    _emit(doc, args.pretty)
    return EXIT_OK


class _Parser(argparse.ArgumentParser):
    """An ``ArgumentParser`` that raises ``_UsageError`` instead of printing usage and calling
    ``sys.exit(2)``. argparse funnels EVERY usage error (unknown flag, missing/invalid positional,
    invalid subcommand choice, missing required subcommand) through ``error()`` and nothing else
    through it; ``--help``/``--version`` call ``exit()`` directly, so overriding only ``error()``
    leaves them conventional (``SystemExit(0)``). ``add_subparsers`` defaults ``parser_class`` to
    ``type(self)``, so the subparsers are ``_Parser`` too.

    A flag is its full name (``allow_abbrev=False``, on every subparser too): argparse would
    otherwise read an unambiguous prefix as the flag it begins — ``--min-n-non 12`` as
    ``--min-n-nonoverlap 12`` — and a guessed flag is another request than the one written.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    # ``error`` is argparse's own hook name, so the override cannot be spelled anything else.
    def error(self, message: str) -> NoReturn:
        prog = self.prog.split()
        raise _UsageError(message, command=prog[1] if len(prog) > 1 else None)


def _add_pretty(p: argparse.ArgumentParser, help_text: str) -> None:
    p.add_argument("--pretty", action="store_true", help=help_text)


def _add_shape(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--shape",
        choices=["ohlcv", "series"],
        default=None,
        help="require a specific shape (default: accept either)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="seikan",
        description=(
            "Stateless statistical reporter: observer-pure forward-return event studies over "
            "every declared parameter x horizon cell, over strict CSV data. Outputs are FILES the "
            "caller nominates by flag and success is SILENT — only errors print JSON on stdout. "
            "Every cell is measured and reported independently (seikan never selects a winner). "
            "Exit codes describe the RUN, not the evidence: 0 run completed / 2 data invalid / "
            "3 invalid request / 4 internal."
        ),
    )
    parser.add_argument("--version", action="version", version=f"seikan {seikan.__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser(
        "run",
        help="measure a thesis and write the nominated outputs (silent on success)",
    )
    p.add_argument("thesis", type=_user_path, help="path to the thesis JSON")
    p.add_argument(
        "--data",
        action="append",
        default=None,
        metavar="KEY=PATH",
        help="locate one series the thesis declares: KEY is a target name, an external "
        "feed name (or FEED@TARGET for a per-target feed), or 'benchmark'; repeat "
        "once per key. The set must answer the thesis exactly",
    )
    p.add_argument(
        "--column",
        action="append",
        default=None,
        metavar="KEY=COL",
        help="read one series out of a named CSV column: KEY is a target or external "
        "feed key (FEED@TARGET for one member of a per-target feed), never "
        "'benchmark'; COL is matched case-insensitively. Needed only when that "
        "key's file holds several numeric columns — a file with one value column "
        "names itself; repeat once per key",
    )
    p.add_argument(
        "--report-out",
        type=_user_path,
        default=None,
        help="write the full JSON report to this file (always overwritten)",
    )
    p.add_argument(
        "--observations-out",
        type=_user_path,
        default=None,
        help="write the observations to this CSV",
    )
    p.add_argument(
        "--root-series-out",
        type=_user_path,
        default=None,
        help="write the per-bar root-series values to this CSV (no firing flags)",
    )
    p.add_argument(
        "--firings-out",
        type=_user_path,
        default=None,
        help="write the per-bar 0/1 firing mask to this CSV (the output that "
        "carries a final-bar firing)",
    )
    _add_pretty(p, "indent the report file and any JSON error envelope")
    _add_threshold_flags(p)
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser(
        "hash",
        help="validate a thesis DSL and emit its canonical identity (dsl_hash + the data keys "
        "a run must bind); '-' reads the thesis from stdin",
    )
    p.add_argument("thesis", type=_user_path, help="path to the thesis JSON, or '-' for stdin")
    _add_pretty(p, "indent the JSON output")
    p.set_defaults(func=_cmd_hash)

    p = sub.add_parser("check-data", help="pre-flight CSV files against the strict data contract")
    p.add_argument("files", nargs="+", type=_user_path, help="CSV files to check")
    _add_shape(p)
    _add_pretty(p, "indent the JSON output")
    p.set_defaults(func=_cmd_check_data)

    p = sub.add_parser(
        "describe",
        help="profile data files — pure description (changes, dispersion, range position, "
        "missingness); measures nothing, supports no thesis",
    )
    p.add_argument(
        "files", nargs="+", type=_user_path, help="CSV files to profile, in argument order"
    )
    _add_shape(p)
    p.add_argument(
        "--windows",
        type=_windows_arg,
        default=DEFAULT_WINDOWS,
        help="comma-separated trailing windows in BARS, emitted in the given order "
        f"(default {','.join(str(w) for w in DEFAULT_WINDOWS)}; "
        f"at most {MAX_DESCRIBE_WINDOWS})",
    )
    _add_pretty(p, "indent the JSON output")
    p.set_defaults(func=_cmd_describe)

    p = sub.add_parser(
        "schema",
        help="emit the DSL JSON Schema + thresholds + checklist contract + CSV contract",
    )
    p.add_argument("--markdown", action="store_true", help="emit the DSL guide as markdown instead")
    _add_pretty(p, "indent the JSON output")
    p.set_defaults(func=_cmd_schema)
    return parser


def _fail(
    command: str | None,
    error: ErrorEnvelope,
    code: int,
    stderr: str,
    *,
    pretty: bool = False,
    data_report: DataReport | None = None,
) -> int:
    """Emit one error envelope (stdout JSON + one stderr line) and return its exit code — the
    single body behind every arm of ``main``'s exception ladder. ``data_report`` rides only the
    exit-2 arm; the ``errors`` key, when a type carries one, arrives inside ``error``."""
    # The header written out: mypy places no NotRequired key (``data_report``) beside a ``**``.
    doc: ErrorDocument = {
        "seikan_version": seikan.__version__,
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "command": command,
        "error": error,
    }
    if data_report is not None:
        doc["data_report"] = data_report
    _emit(doc, pretty)
    sys.stderr.write(stderr)
    return code


def main(argv: list[str] | None = None) -> int:
    """Run the ``seikan`` command line over ``argv`` (``sys.argv[1:]`` when None) and return its
    exit code (``contract.EXIT_CODES``); ``--help`` and ``--version`` exit through argparse's
    ``SystemExit`` instead."""
    # Parse OUTSIDE the internal-error try: ``--help``/``--version`` raise ``SystemExit(0)``, which
    # must propagate untouched (conventional non-JSON output), never be swallowed into an exit-4
    # envelope.
    try:
        args = _build_parser().parse_args(argv)
    except _UsageError as exc:
        return _fail(
            exc.command,
            {"type": "usage", "message": str(exc)},
            EXIT_REQUEST,
            f"seikan: {exc}\n",
        )
    command: str = args.cmd
    try:
        # `set_defaults(func=...)` hangs each subcommand's handler off the namespace, where argparse
        # types it as Any; naming the one shape they all have keeps the exit code an int all the way
        # out of main().
        handler: Callable[[argparse.Namespace], int] = args.func
        return handler(args)
    except DataError as exc:  # before ValidationError/ValueError — DataError subclasses ValueError
        return _fail(
            command,
            {"type": "data_invalid", "message": str(exc)},
            EXIT_DATA,
            f"seikan: input data failed strict validation ({exc})\n",
            pretty=args.pretty,
            data_report=exc.data_report,
        )
    except _UsageError as exc:  # an output-path preflight refusal from inside a command
        return _fail(
            command,
            {"type": "usage", "message": str(exc)},
            EXIT_REQUEST,
            f"seikan: {exc}\n",
            pretty=args.pretty,
        )
    except _ThresholdsInvalidError as exc:
        return _fail(
            command,
            {"type": "thresholds_invalid", "message": str(exc), "errors": exc.records},
            EXIT_REQUEST,
            f"seikan: invalid thresholds ({exc})\n",
            pretty=args.pretty,
        )
    except (ValidationError, _ThesisUnreadableError) as exc:
        error: ErrorEnvelope
        if isinstance(exc, ValidationError):
            # A multi-line pydantic message is noisy as the envelope `message`; take the first line
            # (the "N validation errors for Thesis" header) and put the specifics in `errors`.
            error = {
                "type": "dsl_invalid",
                "message": str(exc).splitlines()[0] or str(exc),
                "errors": _validation_records(exc),
            }
        else:
            error = {"type": "dsl_invalid", "message": str(exc)}
        return _fail(
            command,
            error,
            EXIT_REQUEST,
            f"seikan: invalid thesis DSL ({str(exc).splitlines()[0]})\n",
            pretty=args.pretty,
        )
    except Exception as exc:  # the catch-all for genuine bugs
        traceback.print_exc(file=sys.stderr)
        return _fail(
            command,
            {"type": "internal", "message": str(exc)},
            EXIT_INTERNAL,
            "",
            pretty=args.pretty,
        )
