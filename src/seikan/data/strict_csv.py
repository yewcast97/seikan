"""Strict CSV ingestion — the engine's front door for untrusted external data.

What a file must look like, and which violations refuse or only warn, is the caller's contract:
``contract.CSV_FORMAT``. This module is the mechanism: :func:`read_strict_csv` reads a file ONCE and
decides it in nine stages, each a function that owns its rule and the reason for it.

1. :func:`_read_blob` — the one byte read: the digest and every later stage use that buffer.
2. :func:`_header_columns` — the header's names, before pandas can rename one.
3. :func:`_record_shape` — one field per header column, before pandas can pad or shift a record.
4. :func:`_parse_frame` — pandas' read, every field a string, held to the header of stage 2.
5. :func:`_tokenizer_parity` — pandas' records against the scan's, where the two can part.
6. :func:`_parse_timestamps` — the timestamp column as instants.
7. :func:`_parse_value_columns` — the value columns as doubles.
8. :func:`_shape_and_integrity` — the file's shape and the :func:`check_frame` invariants.
9. :func:`_descriptive_warnings` — an admitted file's facts, and the anomalies that only warn.

Stages 2 to 5 run under one pinned field limit (:func:`_pinned_field_limit`), and a
:class:`StrictCsvReader` keeps stage 1's bytes for every binding of a path. All violations for a
file are accumulated — never fail-fast — in the ``data_report`` the CLI emits even on refusal, so
the caller can fix its data without guesswork. Two stops bound that: a refusal in stages 1 to 5 ends
the read, since past a structural defect no field can be placed under a column; and a timestamp or
value-field error ends it before stage 8 — the fields' own errors are all reported, but a frame
built from refused fields is examined no further.
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import io
import re
import threading
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Literal, NotRequired, TypedDict, Unpack

import numpy as np
import pandas as pd

from seikan.timestamps import (
    TimestampColumn,
    median_ticks,
    parse_timestamp_column,
    tick_spacings,
    ticks_as_seconds,
    ticks_per_second,
)
from seikan.types import (
    DataIssue,
    DataIssueCode,
    DataReport,
    FileReportEntry,
    IssueExample,
    JoinInfo,
)

#: The four price columns that make a file OHLCV-shaped: the shape detection and the OHLC
#: invariants here, and the loader's target frames.
OHLC_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")
#: |1-bar close return| beyond this warns of a possible unadjusted split (never refuses).
_LARGE_MOVE = 0.5
#: An index gap larger than this multiple of the median spacing warns (never refuses).
_GAP_FACTOR = 10
#: How many offending rows an error message names before truncating.
MAX_EXAMPLES = 5
#: The longest field, in characters, the record scan (:func:`_records`) reads — a longer one refuses
#: as ``unreadable``. It is the stdlib's default ``csv.field_size_limit()``, PINNED for the read
#: rather than taken from the process (:func:`_pinned_field_limit`).
_CSV_FIELD_LIMIT = 131072
#: Held from a strict read's pin to its restore (:func:`_pinned_field_limit`).
_FIELD_LIMIT_TURN = threading.Lock()
#: Two of the four places where :func:`_tokenizer_parity` holds pandas' frame to the record scan: a
#: carriage return that is not half of a ``\r\n``, and a line led by spaces or tabs and then a
#: quote. That line is matched after a ``\n`` only: past a lone ``\r`` the comparison runs anyway,
#: and the first line, which opens the first 256 KiB read buffer, could put its quote at the next
#: one only behind ~262k leading spaces — a field past ``_CSV_FIELD_LIMIT``, which stage 2 refuses.
_LONE_CR = re.compile(rb"\r(?!\n)")
_SPACED_QUOTE = re.compile(rb'\n[ \t]+"')
#: The value-field grammar, ASCII only: a signed decimal with an optional exponent, or a signed
#: ``inf``/``infinity`` in any case (non-finite, refused later by :func:`check_frame`). It guards
#: ``float()``, which alone would also read underscores and non-ASCII digits. No two of its
#: repetitions can match the same characters — the point opens the fraction's digits, the mark the
#: exponent's — so a field it refuses is rejected in time linear in its length.
_NUMBER = r"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|(?i:inf|infinity))"


class DataError(ValueError):
    """Input data failed strict validation — maps to CLI exit 2. Carries the structured
    ``data_report``."""

    def __init__(
        self, data_report: DataReport, message: str = "input data failed strict validation"
    ) -> None:
        self.data_report = data_report
        super().__init__(message)


class _IssueExtras(TypedDict):
    """The keyword tail of :class:`DataIssue` on its own — the ``**extra`` that
    ``strict_csv.FileReport.error``/``warn`` collect beside the ``code``/``message`` every record
    carries. Same three keys with the same meanings; declared separately so those two methods can
    state which extras a check may attach (``Unpack``) instead of accepting anything at all."""

    examples: NotRequired[list[IssueExample]]
    column: NotRequired[str]
    value: NotRequired[float]


@dataclass
class FileReport:
    """Per-file result of the strict read: every error and warning, machine-readable."""

    path: str
    role: str = "file"
    shape: Literal["ohlcv", "series"] | None = None
    n_rows: int | None = None
    start: str | None = None
    end: str | None = None
    #: sha256 of the file's raw bytes — the report's data identity (a changed byte is a
    #: different run). Computed before content validation, so even a refused file carries
    #: its digest; None only when the file itself could not be read.
    sha256: str | None = None
    errors: list[DataIssue] = dc_field(default_factory=list)
    warnings: list[DataIssue] = dc_field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def error(self, code: DataIssueCode, message: str, **extra: Unpack[_IssueExtras]) -> None:
        self.errors.append({"code": code, "message": message, **extra})

    def warn(self, code: DataIssueCode, message: str, **extra: Unpack[_IssueExtras]) -> None:
        self.warnings.append({"code": code, "message": message, **extra})

    def to_dict(self) -> FileReportEntry:
        return {
            "path": self.path,
            "role": self.role,
            "ok": self.ok,
            "shape": self.shape,
            "n_rows": self.n_rows,
            "start": self.start,
            "end": self.end,
            "sha256": self.sha256,
            "errors": self.errors,
            "warnings": self.warnings,
        }


def build_data_report(
    files: list[FileReport],
    join: JoinInfo | None = None,
    errors: list[DataIssue] | None = None,
) -> DataReport:
    """Aggregate per-file reports (+ optional cross-file join info and top-level errors)."""
    errors = list(errors or [])
    return {
        "ok": not errors and all(f.ok for f in files),
        "files": [f.to_dict() for f in files],
        "join": join,
        "errors": errors,
    }


def check_frame(df: pd.DataFrame, *, shape: str) -> list[str]:
    """Every integrity violation of a frame the strict read built (a sorted, unique, non-empty
    ``DatetimeIndex`` over float value columns) — empty when it is clean.

    ``shape`` is ``"ohlcv"`` or ``"series"``. Interior NaN holes are tolerated (the engine censors
    them as ``no_outcome``); all-NaN columns and non-finite (inf) values are not.
    """
    v: list[str] = []
    for c in df.columns:
        col = df[c].to_numpy(dtype=float)
        if np.isnan(col).all():
            v.append(f"column {c!r} is entirely NaN")
        elif np.isinf(col).any():
            v.append(f"column {c!r} has non-finite (inf) values")

    # --- shape ambiguity ------------------------------------------------------------------
    if shape != "ohlcv":
        # A series read of a frame carrying two or more of the four OHLC names is ambiguous
        # (``contract.CSV_FORMAT``, "series_shape"): one column would fill all four price slots
        # while every OHLC invariant below is skipped — a full OHLCV file demanded as a series too.
        present = [c for c in OHLC_COLUMNS if c in df.columns]
        if len(present) >= 2:
            v.append(
                f"series-shaped read of a frame carrying {len(present)} of the four OHLC "
                f"column names ({present}) — ambiguous shape; rename the columns, or provide "
                f"and read the complete open/high/low/close set as OHLCV"
            )

    # --- OHLCV invariants -----------------------------------------------------------------
    if shape == "ohlcv":
        missing = [c for c in OHLC_COLUMNS if c not in df.columns]
        if missing:
            v.append(f"ohlcv frame missing columns {missing}")
        else:
            o, h, lo, c = df["open"], df["high"], df["low"], df["close"]
            if (h < lo).any():
                v.append("ohlcv has bars where high < low")
            if (h < o).any() or (h < c).any():
                v.append("ohlcv has bars where high < open/close")
            if (lo > o).any() or (lo > c).any():
                v.append("ohlcv has bars where low > open/close")
            if (df[list(OHLC_COLUMNS)] <= 0).to_numpy().any():
                v.append("ohlcv has non-positive prices")
            if "volume" in df.columns and (df["volume"] < 0).any():
                v.append("ohlcv has negative volume")
    return v


def header_key(name: str) -> str:
    """A column name as the strict read compares headers — stripped and lower-cased: two names
    equal under it are ONE header (``duplicate_column``), and a column binding matches the header
    it equals under it."""
    return name.strip().lower()


def _examples(mask: pd.Series, lines: list[int], raw: pd.Series) -> list[IssueExample]:
    """First offending rows as ``{csv_line, value}`` records: each row's csv line, the physical
    line its record starts on (``lines``, :func:`_record_shape`), and its raw field."""
    return [
        {"csv_line": lines[int(pos)], "value": str(raw.iloc[int(pos)])}
        for pos in np.flatnonzero(mask.to_numpy())[:MAX_EXAMPLES]
    ]


def read_strict_csv(
    path: str, *, expected_shape: str | None = None
) -> tuple[pd.DataFrame | None, FileReport]:
    """Read one CSV under the strict contract → ``(canonical frame | None, FileReport)``.

    The canonical frame: a tz-naive, sorted, unique ``DatetimeIndex`` named ``datetime`` (from a
    column named ``datetime``, case-insensitive, or else the first column), every value column
    float64, column names lowercased. Each violation of the contract (``contract.CSV_FORMAT``) is a
    machine-readable error of the report, and the frame is then None; the anomalies that only warn
    ride the report beside an admitted frame. ``expected_shape`` demands a shape (``"ohlcv"`` or
    ``"series"``) instead of detecting it. The module note maps the stages of the read.
    """
    return StrictCsvReader().read(path, expected_shape=expected_shape)


@dataclass(frozen=True)
class _Snapshot:
    """Stage 1's result for one path: its bytes and their sha256, or the failure to read them."""

    blob: bytes | None
    sha256: str | None
    errors: tuple[DataIssue, ...]


class StrictCsvReader:
    """Strict reads (:func:`read_strict_csv`) that measure ONE snapshot of each distinct path.

    A load can bind one file under several keys — two targets, a target and the benchmark, every
    member of a per-target feed. Read once per binding, a file rewritten between two of those reads
    would be measured as two different files under one path, and the report's data identity (one
    sha256 per path) would name only the last: a digest of bytes the other binding never parsed. A
    reader built with the paths a load will read (``paths``, one entry per binding) reads each
    distinct path once — its bytes, or the failure to read them — and every binding of it parses
    those same bytes under its own role and expected shape, so all of them carry the one digest by
    construction. A snapshot is held only until its path's last planned read, so a load holds no
    more file bytes than one read per binding would; a path read beyond its plan (or by a reader
    built with none, as :func:`read_strict_csv` is) is read afresh.
    """

    def __init__(self, paths: Iterable[str] = ()) -> None:
        self._pending = Counter(str(p) for p in paths)  # planned reads still to come, per path
        self._snapshots: dict[str, _Snapshot] = {}

    def _snapshot(self, path: str) -> _Snapshot:
        snap = self._snapshots.pop(path, None)
        if snap is None:
            scratch = FileReport(path=path)
            blob = _read_blob(path, scratch)
            digest = hashlib.sha256(blob).hexdigest() if blob is not None else None
            snap = _Snapshot(blob, digest, tuple(scratch.errors))
        self._pending[path] -= 1
        if self._pending[path] > 0:
            self._snapshots[path] = snap
        return snap

    def read(
        self, path: str, *, role: str = "file", expected_shape: str | None = None
    ) -> tuple[pd.DataFrame | None, FileReport]:
        """:func:`read_strict_csv` over this reader's snapshot of ``path``."""
        rep = FileReport(path=str(path), role=role)
        snap = self._snapshot(rep.path)
        rep.errors.extend(issue.copy() for issue in snap.errors)
        blob = snap.blob
        if blob is None:
            return None, rep
        rep.sha256 = snap.sha256
        # here, never in the _records generator, whose cleanup waits on garbage collection
        with _pinned_field_limit():
            header = _header_columns(path, blob, rep)
            lines = None if header is None else _record_shape(path, blob, len(header[1]), rep)
            if header is None or lines is None:
                return None, rep
            raw = _parse_frame(path, blob, header, rep)
            if raw is None or not _tokenizer_parity(path, blob, raw, rep):
                return None, rep
        ts_col = "datetime" if "datetime" in raw.columns else raw.columns[0]
        ts = _parse_timestamps(path, raw, ts_col, lines, rep)
        data = _parse_value_columns(path, raw, ts_col, lines, rep)
        if rep.errors or ts is None:  # rep.errors is the read `rep.ok` derives from
            return None, rep
        df = pd.DataFrame(data, index=pd.DatetimeIndex(ts, name="datetime"))
        detected = _shape_and_integrity(path, df, expected_shape, rep)
        if rep.errors:
            return None, rep
        _descriptive_warnings(path, df, detected, lines, rep)
        return df, rep


@contextmanager
def _pinned_field_limit() -> Iterator[None]:
    """``csv.field_size_limit()`` at ``_CSV_FIELD_LIMIT`` for the block — stages 2 to 5, the scans
    and the parse between them — and the limit it replaced handed back on every exit: admitted,
    refused or raised through. The limit is interpreter-global, so unpinned, whatever else in the
    process set it would decide whether the same bytes refuse or load.

    The pin is a set-and-restore of process state, so strict reads take turns at it
    (``_FIELD_LIMIT_TURN``): each restores the limit it found, never another read's pin. The stdlib
    keeps one limit per interpreter, so other code that sets it from another thread while a read is
    inside the block is the exception: that read scans on under the limit it set, and the restore
    overwrites it."""
    with _FIELD_LIMIT_TURN:
        ambient = csv.field_size_limit(_CSV_FIELD_LIMIT)  # set, returning the limit it replaces
        try:
            yield
        finally:
            csv.field_size_limit(ambient)


def _read_blob(path: str, rep: FileReport) -> bytes | None:
    """Stage 1: the single byte read — one buffer feeds the digest and every later stage, so the
    reported sha256 describes exactly the bytes the engine measured: a rewrite between stages cannot
    split the identity from the evidence parsed. The whole file is held in memory — pandas
    materializes it anyway.

    Every ``OSError`` here is a fact about the path, never an engine fault: the file is unreadable
    and the batch keeps its report."""
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except FileNotFoundError:
        rep.error("file_missing", f"{path}: file not found")
        return None
    except OSError as exc:
        rep.error("unreadable", f"{path}: {exc}")
        return None


class _RecordError(csv.Error):
    """A ``csv.Error`` (in practice a field past ``_CSV_FIELD_LIMIT``) tagged with the csv line its
    record starts on, so the refusal can name where to look."""

    def __init__(self, csv_line: int, exc: csv.Error) -> None:
        self.csv_line = csv_line
        super().__init__(f"the record starting at csv line {csv_line}: {exc}")


def _records(blob: bytes) -> Iterator[tuple[int, list[str]]]:
    """Every record pandas' C tokenizer reads from ``blob``, in order, as ``(csv_line, fields)``.

    ``csv.reader`` over the same decoding (``utf-8-sig``) and line handling (``newline=""``:
    ``\\n``, ``\\r\\n`` and a lone ``\\r`` each end a line, exactly as each ends one for the
    tokenizer), in the dialect :func:`_parse_frame` reads with — the shared default of both: ``,``
    delimits, ``"`` quotes, a doubled ``""`` inside quotes is a literal quote, no escape
    character, no initial-space skipping, and a quote that does not open a field is a literal
    character. A quoted delimiter or line break is therefore ONE field to both. ``csv_line`` is the
    1-based physical line the record STARTS on (a quoted line break spans one record over several).
    A BOM the codec leaves behind (a doubled one) the tokenizer drops itself, and so does this.

    Blank lines drop with ``skip_blank_lines`` parity (pandas' default, which :func:`_parse_frame`
    keeps): the tokenizer drops a line holding nothing but spaces and tabs — before the header as
    well as after it, so the header is the first record that survives — while a quoted blank
    (``""``, ``"  "``) is a record to it. ``csv.reader`` reads a whitespace line and a quoted blank
    alike, as one blank field, so the RAW line decides, never the fields.

    Parity is exact on ``\\n`` and ``\\r\\n`` files without a NUL byte, record for record and field
    for field, but for two seams where the tokenizer starts a new 256 KiB read buffer;
    :func:`_tokenizer_parity` says where the two readings part, and holds pandas' frame to these
    records there. A ``csv.Error`` re-raises as :class:`_RecordError` naming the line its record
    starts on. The reader obeys whatever ``csv.field_size_limit()`` holds while it runs, which every
    stage that calls this holds pinned (:func:`_pinned_field_limit`).
    """
    text = io.TextIOWrapper(io.BytesIO(blob), encoding="utf-8-sig", newline="")
    raw = ""

    def lines() -> Iterator[str]:
        nonlocal raw
        for n, line in enumerate(text):
            raw = line[1:] if n == 0 and line.startswith("\ufeff") else line
            yield raw

    reader = csv.reader(lines())
    start = 1
    try:
        for fields in reader:
            # the reader pulls lines only until its record closes: `raw` is the record's last line
            if reader.line_num > start or raw.strip(" \t\r\n"):
                yield start, fields
            start = reader.line_num + 1
    except csv.Error as exc:
        raise _RecordError(start, exc) from exc


def _refuse_undecodable(path: str, blob: bytes, exc: UnicodeDecodeError, rep: FileReport) -> None:
    """Bytes that are not UTF-8: unreadable, named by their offset in the file and the csv line
    they sit on. The streaming decoder that met them counts its position from the start of its
    8 KiB read chunk (and from past a BOM), so the blob is decoded whole once more, on this
    failure path only: plain ``utf-8`` reads a BOM as U+FEFF, so ``start`` is the file offset."""
    try:
        blob.decode("utf-8")
    except UnicodeDecodeError as whole:
        exc = whole
    head = blob[: exc.start]  # a line ends at \n, \r\n or a lone \r, as for the record scan
    line = head.count(b"\n") + len(_LONE_CR.findall(head)) + 1
    rep.error("unreadable", f"{path}: {exc}", examples=[{"csv_line": line}])


def _refuse_unparsable(path: str, exc: _RecordError, rep: FileReport) -> None:
    """A record ``csv.reader`` cannot read: unreadable, named by the line the record starts on.
    With ``strict`` off the reader closes an unterminated quote at EOF, so a quote that never
    closes swallows the rest of the file — past the field limit, this error."""
    rep.error(
        "unreadable",
        f"{path}: could not be parsed as CSV ({exc}) — usually a quote that never closes, "
        "reading the rest of the file into one field",
        examples=[{"csv_line": exc.csv_line}],
    )


def _header_columns(path: str, blob: bytes, rep: FileReport) -> tuple[int, list[str]] | None:
    """Stage 2: header inspection BEFORE pandas renames a column → ``(csv_line, names)``. An empty
    file, an undecodable one, an unnamed value column or a duplicate name refuses here. The header
    is the first record :func:`_records` yields (the one pandas reads, leading blank lines skipped),
    and a name is read stripped and lower-cased (:func:`header_key`), as every later stage reads it.
    pandas names an EMPTY one ``Unnamed: N`` and a repeated one ``col.1``, names the file never
    wrote, and an invented name can collide with a written one. The one name that may be empty is
    the timestamp column's — the first column, where none is named ``datetime`` (the index pandas
    writes unnamed) — because no stage reads it by name."""
    try:
        first = next(_records(blob), None)
    except UnicodeDecodeError as exc:  # decoding is lazy — it surfaces at the first read
        _refuse_undecodable(path, blob, exc, rep)
        return None
    except _RecordError as exc:
        _refuse_unparsable(path, exc, rep)
        return None
    if first is None:  # no header, which pandas reads as "No columns to parse from file"
        bare = not blob.removeprefix(codecs.BOM_UTF8)
        rep.error(
            "empty_file",
            f"{path}: file is empty" if bare else f"{path}: file holds only blank lines, no header",
        )
        return None
    line, cols = first[0], [header_key(str(c)) for c in first[1]]
    ts_at = cols.index("datetime") if "datetime" in cols else 0
    unnamed = [i + 1 for i, c in enumerate(cols) if not c and i != ts_at]
    if unnamed:
        rep.error(
            "unnamed_column",
            f"{path}: header field(s) {unnamed} carry no name — every value column must be "
            "named (pandas would invent 'Unnamed: N', a name the file never wrote); only the "
            "timestamp column may go unnamed",
            examples=[{"csv_line": line}],
        )
    dups = sorted({c for c in cols if c and cols.count(c) > 1})
    if dups:
        rep.error(
            "duplicate_column",
            f"{path}: duplicate column name(s) {dups} — every column must be uniquely named",
        )
    return None if unnamed or dups else (line, cols)


def _record_shape(path: str, blob: bytes, n_fields: int, rep: FileReport) -> list[int] | None:
    """Stage 3: every record carries exactly the header's ``n_fields`` fields — more OR fewer
    refuses, every offender counted, before pandas reads a byte. pandas repairs both in silence: a
    short record pads with empty fields (a legal missing marker — a hole the file never had), and
    when EVERY record carries one field too many (a trailing delimiter is one) it reads the first
    field as an implicit index, so each header name reads the field one place to its right — a file
    that loads clean and wrong. ``index_col=False`` is no cure: it warns and drops the extra field.
    Past this stage the inference has nothing to trigger on, so :func:`_parse_frame` keeps pandas'
    defaults.

    Returns the csv line each data record starts on — row for row the frame's, which
    :func:`_tokenizer_parity` holds pandas to — so a later stage names an offending row by the
    line it sits on, past skipped blank lines and quoted line breaks; None on a refusal.
    """
    n_bad = 0
    counts: set[int] = set()
    examples: list[IssueExample] = []
    lines: list[int] = []
    try:
        records = _records(blob)
        next(records)  # the header stage 2 read
        for line, fields in records:
            lines.append(line)
            if len(fields) != n_fields:
                n_bad += 1
                counts.add(len(fields))
                if len(examples) < MAX_EXAMPLES:
                    examples.append({"csv_line": line, "value": str(len(fields))})
    except UnicodeDecodeError as exc:  # a byte past the header's chunk first decodes here
        _refuse_undecodable(path, blob, exc, rep)
        return None
    except _RecordError as exc:
        _refuse_unparsable(path, exc, rep)
        return None
    if n_bad:
        found = ", ".join(str(n) for n in sorted(counts)[:MAX_EXAMPLES])
        if len(counts) > MAX_EXAMPLES:
            found += ", …"
        rep.error(
            "field_count_mismatch",
            f"{path}: {n_bad} record(s) do not carry the header's {n_fields} field(s) (found "
            f"{found}) — every record needs exactly one field per header column (a trailing "
            "delimiter is one more, empty field)",
            examples=examples,
        )
        return None
    return lines


def _parse_frame(
    path: str, blob: bytes, header: tuple[int, list[str]], rep: FileReport
) -> pd.DataFrame | None:
    """Stage 4: the full read, everything as strings — no type guessing anywhere — under the header
    stage 2 read (``header``, its csv line and names). pandas must read every name that scan did, or
    the frame places fields under names the file does not give them: it refuses as ``unreadable``
    (:func:`_tokenizer_parity` says where the tokenizer parts from the scan). The frame then carries
    the scan's names, so an unnamed timestamp column keeps its empty name rather than pandas'
    ``Unnamed: 0``. A header with no data rows refuses here."""
    line, cols = header
    try:
        raw = pd.read_csv(io.BytesIO(blob), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except Exception as exc:
        rep.error("unreadable", f"{path}: could not be parsed as CSV ({exc})")
        return None
    read = [header_key(str(c)) for c in raw.columns]
    if len(read) != len(cols) or any(c and r != c for r, c in zip(read, cols, strict=True)):
        rep.error(
            "unreadable",
            f"{path}: pandas' CSV tokenizer read the header differently from the strict record "
            "scan — it cuts a name at a NUL byte, and at its 256 KiB read-buffer edge can drop a "
            "byte-order mark from an over-long header; re-save the file with no NUL bytes and no "
            "byte-order mark past its start",
            examples=[{"csv_line": line}],
        )
        return None
    raw.columns = cols
    if len(raw) == 0:
        rep.error("header_only", f"{path}: has a header but no data rows")
        return None
    return raw


def _tokenizer_parity(path: str, blob: bytes, raw: pd.DataFrame, rep: FileReport) -> bool:
    """Stage 5: pandas read exactly the records stage 3 counted. Parity with :func:`_records` is not
    established in four places, where the tokenizer can part from a scan that cleared stage 3 and
    load the file clean and wrong. A NUL byte ends its field. After a blank line ended by a LONE
    ``\\r`` it swallows the delimiter that opens the next record and pads the record's end, and
    after any lone ``\\r`` a space-led line can re-read earlier text. A quote behind a line's
    leading spaces opens a QUOTED field where it opens a new 256 KiB read buffer; the scan, and the
    tokenizer anywhere else in the file, reads a literal quote. And while its first line is still
    open (a quoted line break does not close it, a leading blank line does) the tokenizer drops a
    BOM that opens a buffer, so two names of an over-long header, distinct at stage 2, reach pandas
    as one — stage 4 refuses that header itself.

    Wherever a NUL byte, a lone ``\\r``, a space-led quote or a BOM past the file's start occurs,
    the frame's records are compared with the scan's field by field, each field stripped as every
    later stage reads it, and a disagreement refuses as ``unreadable``, naming the csv line where
    the two readings part. Every other file is not re-read.
    """
    if not (
        b"\x00" in blob
        or _LONE_CR.search(blob)
        or _SPACED_QUOTE.search(blob)
        or blob.find(codecs.BOM_UTF8, 1) >= 0  # any BOM but the leading one the codec drops
    ):
        return True
    records = _records(blob)
    line, _header = next(records)  # stage 4 held pandas' header to it
    agree = isinstance(raw.index, pd.RangeIndex)
    rows = raw.itertuples(index=False, name=None)
    if agree:
        for at, fields in records:
            line, row = at, next(rows, None)
            if row is None or [f.strip() for f in fields] != [str(v).strip() for v in row]:
                agree = False
                break
        else:
            agree = next(rows, None) is None  # else pandas read a row the file does not hold
    if not agree:
        rep.error(
            "unreadable",
            f"{path}: pandas' CSV tokenizer read csv line {line} differently from the strict "
            "record scan — it misreads a record after a bare carriage-return line ending, cuts a "
            "field at a NUL byte, and at its 256 KiB read-buffer edge can open a quote that "
            "follows a line's leading spaces; re-save the file with \\n or \\r\\n line "
            "endings, no NUL bytes and no quote after leading spaces",
            examples=[{"csv_line": line}],
        )
    return agree


def _parse_timestamps(
    path: str, raw: pd.DataFrame, ts_col: str, lines: list[int], rep: FileReport
) -> pd.Series | None:
    """Stage 6: the timestamp column under the one timestamp rule (:mod:`seikan.timestamps`), then
    unique and ascending — violations accumulate as machine-readable errors."""
    ts_raw = raw[ts_col].str.strip()
    ts: pd.Series | None = None
    column: TimestampColumn | None = None
    try:
        column = parse_timestamp_column(ts_raw)
    except (ValueError, TypeError) as exc:  # e.g. mixed timezone offsets
        rep.error(
            "bad_timestamp",
            f"{path}: timestamp column {ts_col!r} failed strict ISO-8601 parsing ({exc})",
        )
    if column is not None:
        ts, bad, past_ns = column.parsed, column.not_iso, column.past_nanosecond
        if bad.any():
            rep.error(
                "bad_timestamp",
                f"{path}: {int(bad.sum())} timestamp(s) in column {ts_col!r} are not "
                "ISO-8601 (expected YYYY-MM-DD or an ISO timestamp; no other format is accepted)",
                examples=_examples(bad, lines, ts_raw),
            )
            ts = None
        elif column.tz_aware:
            rep.error(
                "tz_aware_timestamp",
                f"{path}: timestamps carry a timezone offset — provide timezone-naive "
                "ISO-8601 timestamps (drop the offset at export time)",
            )
            ts = None
        if past_ns.any():
            rep.error(
                "bad_timestamp",
                f"{path}: {int(past_ns.sum())} timestamp(s) in column {ts_col!r} carry "
                "fractional seconds past the nanosecond — the clock is nanosecond resolution "
                "and the rest would be truncated, reading another instant "
                "('…00:00:00.0000000001' as midnight); round them at export (zeros past the "
                "ninth digit are admitted)",
                examples=_examples(past_ns, lines, ts_raw),
            )
            ts = None
    if ts is not None:
        dup = ts.duplicated()
        if dup.any():
            rep.error(
                "duplicate_timestamp",
                f"{path}: {int(dup.sum())} duplicate timestamp(s)",
                examples=_examples(dup, lines, ts_raw),
            )
        unsorted = ts < ts.shift(1)
        if unsorted.any():
            rep.error(
                "unsorted_timestamp",
                f"{path}: timestamps are not sorted ascending",
                examples=_examples(unsorted, lines, ts_raw),
            )
    return ts


def _parse_value_columns(
    path: str, raw: pd.DataFrame, ts_col: str, lines: list[int], rep: FileReport
) -> dict[str, np.ndarray]:
    """Stage 7: forced-float value columns; an empty field and ``nan`` are the ONLY missing markers,
    and anything else outside the numeric grammar (:data:`_NUMBER`) refuses, named per column. A
    number is read CORRECTLY ROUNDED — the double nearest the decimal the file writes, which is what
    ``float()`` returns. Never ``pd.to_numeric``, which is not correctly rounded."""
    value_cols = [c for c in raw.columns if c != ts_col]
    if not value_cols:
        rep.error("no_value_columns", f"{path}: no value columns besides the timestamp")
    data: dict[str, np.ndarray] = {}
    for c in value_cols:
        s = raw[c].str.strip()
        is_number = s.str.fullmatch(_NUMBER).to_numpy(dtype=bool)
        is_missing = ((s == "") | (s.str.lower() == "nan")).to_numpy(dtype=bool)
        bad = ~(is_number | is_missing)
        if bad.any():
            rep.error(
                "non_numeric_value",
                f"{path}: column {c!r} has {int(bad.sum())} non-numeric value(s)",
                column=c,
                examples=_examples(pd.Series(bad), lines, s),
            )
        vals = np.full(len(s), np.nan)  # positional values; the frame gets the ts index
        fields = s.to_numpy(dtype=object)[is_number]
        vals[is_number] = [float(x) for x in fields]
        data[c] = vals
    return data


def _shape_and_integrity(
    path: str, df: pd.DataFrame, expected_shape: str | None, rep: FileReport
) -> Literal["ohlcv", "series"]:
    """Stage 8: shape detection/mismatch + the :func:`check_frame` integrity invariants.
    Returns the DETECTED shape (also stamped on the report), whatever was expected."""
    detected: Literal["ohlcv", "series"] = (
        "ohlcv" if all(c in df.columns for c in OHLC_COLUMNS) else "series"
    )
    if expected_shape is not None and detected != expected_shape:
        rep.error(
            "shape_mismatch",
            f"{path}: expected a {expected_shape}-shaped file but found {detected} "
            f"(columns: {list(df.columns)})",
        )
    shape = expected_shape or detected
    rep.shape = detected
    for violation in check_frame(df, shape=shape):
        rep.error("integrity", f"{path}: {violation}")
    return detected


def _descriptive_warnings(
    path: str, df: pd.DataFrame, detected: str, lines: list[int], rep: FileReport
) -> None:
    """Stage 9: descriptive facts + admit-with-warning anomalies (NaN fractions, crash-sized
    moves, calendar gaps) — market-shaped, the research subject, never dirt."""
    rep.n_rows = len(df)
    rep.start = df.index[0].isoformat()
    rep.end = df.index[-1].isoformat()
    for c in df.columns:
        frac = float(df[c].isna().mean())
        if frac > 0:
            rep.warn(
                "nan_fraction",
                f"{path}: column {c!r} is {frac:.1%} NaN (holes censor observations)",
                column=c,
                value=round(frac, 4),
            )
    if detected == "ohlcv" and len(df) > 1:
        # ffill first: a bar after a hole is still measured against the last pre-hole close (the
        # hole itself stays NaN → no flag).
        move = df["close"].ffill().pct_change().abs()
        big = move > _LARGE_MOVE
        if big.any():
            rep.warn(
                "large_move",
                f"{path}: {int(big.sum())} bar(s) move more than {_LARGE_MOVE:.0%} close-to-close "
                "— verify the series is split/dividend-adjusted",
                examples=_examples(big, lines, df["close"].astype(str)),
            )
    if len(df) > 2:
        # Exact tick arithmetic, as `bar_spacing` reads the clock (`seikan.timestamps`).
        spacings = tick_spacings(df.index)
        median = median_ticks(spacings)
        n_gaps = sum(1 for d in spacings if d > _GAP_FACTOR * median)
        if n_gaps:
            seconds = ticks_as_seconds(median, ticks_per_second(df.index))
            rep.warn(
                "calendar_gap",
                f"{path}: {n_gaps} gap(s) larger than {_GAP_FACTOR}× the median bar spacing "
                f"({seconds} s)",
            )
