"""Emitted-shape declarations: the scalar vocabularies the dict shapes are built out of. The Literal
ones mirror the DSL's own Literal fields (``dsl.schema``), so a stamp written from a validated
thesis type-checks against the summary it is written into."""

from __future__ import annotations

from typing import Literal, get_args

#: One swept axis's assigned value — a transform window/period, a swept ``Constant`` cutoff, or the
#: measurement horizon. Ints and floats only: the sweep axes are numeric by construction
#: (``dsl.schema.iter_sweep_axes``), and a target NAME is never a parameter.
type ParamValue = int | float

#: Any value that survives ``serialize.json_safe`` — the type of a payload this package carries
#: without interpreting: a check's ``threshold``, a static contract document, the parsed thesis DSL.
#: Recursive on purpose: it says "JSON", not "anything".
type JsonValue = str | int | float | bool | list[JsonValue] | dict[str, JsonValue] | None

#: The measurement algebra (``params.outcome.kind``) every reported number is denominated in.
type OutcomeKind = Literal["pct", "log", "diff"]

#: The human-readable denomination each algebra measures in (``summary["outcome"]["units"]``).
type OutcomeUnits = Literal["fraction", "log", "level_diff"]

#: The declared target semantics — the stamp the checklist dispatches its rubric on.
type TargetMode = Literal["conjunction", "basket"]

#: The sign convention of every measured return (``params.direction``).
type Direction = Literal["longonly", "shortonly"]

#: The excess-return adjustment, when one was declared (``params.benchmark``).
type BenchmarkMode = Literal["market", "cross_mean"]

#: The complete exit-reason vocabulary of the censoring ledger: ``horizon`` is a closed observation,
#: the other three are censorings.
type ExitReason = Literal["horizon", "open", "no_outcome", "no_benchmark"]

#: The baseline panel's exclusion vocabulary — the exit reasons MINUS ``horizon``, since a baseline
#: row has nothing to close.
type ExclusionReason = Literal["open", "no_outcome", "no_benchmark"]

#: The same vocabularies as runtime tuples, derived from the Literals above so the type and the
#: value can never disagree — the runner's ledgers and the checklist's readers iterate these.
EXIT_REASONS: tuple[ExitReason, ...] = get_args(ExitReason.__value__)
EXCLUSION_REASONS: tuple[ExclusionReason, ...] = get_args(ExclusionReason.__value__)
OUTCOME_KINDS: tuple[OutcomeKind, ...] = get_args(OutcomeKind.__value__)
TARGET_MODES: tuple[TargetMode, ...] = get_args(TargetMode.__value__)

#: The evidence basis — there is exactly one: no holdout exists.
type EvidenceBasis = Literal["full_sample"]

#: A target's shape (``data.market_data``): OHLCV prices, or one value column synthesized into OHLC.
type TargetShape = Literal["ohlcv", "series"]
