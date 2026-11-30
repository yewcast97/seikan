"""The node vocabulary — the DSL's two node kinds and their unions.

Series: the swept numeric param aliases, the strict base model, the data leaves, every transform,
the cross-sectional trio, the operator pair, the event family and ``native``. Condition:
threshold, the boolean combinators, ``rolling``, ``first_true`` and ``lag``.

A comment here states what the MODEL ENFORCES: which fields, which combinations refuse, why a bound
exists. What a node means to a caller — what it returns, its NaN rules, its recipes — belongs to the
guide (``reference/dsl-schema.md``), and its arithmetic to ``evaluation.kernels``
(``evaluation.transforms`` maps a transform node to its kernel).

The two are mutually recursive (a threshold reads Series operands; the event family and a
cross node's ``where`` read a Condition), so every annotation is a string and the loop at the
bottom of the module rebuilds each member once both unions exist: a model is complete when this
module's import returns.
"""

from __future__ import annotations

from typing import Annotated, Literal, get_args

from pydantic import AfterValidator, BaseModel, ConfigDict, model_validator
from pydantic import Field as PField

from seikan.constants import MAX_DECLARED_GRID


def _distinct_sweep[T](values: list[T]) -> list[T]:
    """Reject a repeated value inside one sweep axis.

    A sweep axis enumerates DISTINCT cells. A repeated value declares the same cell twice: two cells
    naming the same ``params``, which a cell's identity cannot tell apart (the checklist refuses
    such a panel as drifted input), and one more cell counted against the search cap with none
    added.
    """
    seen: list[T] = []
    dupes: list[T] = []
    for v in values:
        if v in seen:
            if v not in dupes:
                dupes.append(v)
        else:
            seen.append(v)
    if dupes:
        raise ValueError(
            f"sweep axis repeats the value(s) {dupes} — a swept list enumerates DISTINCT "
            "cells, and a repeated value multiplies that cell's reported observation count "
            "without adding evidence; list each value once"
        )
    return values


#: A swept list: bounded length, and every value distinct.
_Sweep = (PField(min_length=1, max_length=MAX_DECLARED_GRID), AfterValidator(_distinct_sweep))


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class AxisRef(StrictModel):
    """``{"axis": "N"}`` in any sweepable ENTRY param: read this param's values from the
    top-level ``Thesis.axes["N"]`` list, so several params sweep TOGETHER as ONE sweep axis.

    Three ``[20, 60]`` lists inside a rolling-beta expression declare three independent axes and
    eight cells where the thesis meant two; one shared axis ``N`` referenced three times is two
    cells, recorded once in ``summary.params`` / ``cells[].params`` / the observations CSV and
    counted once toward the 64-cell cap. Never ``params.horizon`` (the horizon is its own axis) and
    never inside ``params.features`` (features are scalar); every reference must name a declared
    axis, every declared axis must be referenced, and every axis value must fit every param that
    reads it, all checked at parse."""

    axis: str

    @model_validator(mode="after")
    def _check_name(self) -> AxisRef:
        if not self.axis or self.axis != self.axis.strip():
            raise ValueError(
                f"an axis reference must name a shared axis (non-empty, no surrounding "
                f"whitespace); got {self.axis!r}"
            )
        return self


#: The ceiling on every BAR-COUNT parameter a thesis declares — a transform ``window`` /
#: ``periods``, ``rolling.window`` / ``min_count``, ``first_true.cooldown``, ``lag.periods`` and
#: ``params.horizon`` — enforced at PARSE time (exit 3) by the integer aliases below, shared axes
#: included (``Thesis`` re-validates every axis value through them). A cross node's ``min_valid``
#: carries it too, only because it shares the ``Ge2Int`` alias: it is a MEMBER count, and its own
#: floor (no more than the declared targets) binds long before. The schema's domain is the
#: EXECUTABLE domain: unbounded, a count no machine integer holds would reach a numba kernel and die
#: in the compiler (exit 4 — the internal-bug class — from caller input). ``2**31 − 1`` fits every
#: integer type the kernels and pandas windows compile for (int32 included) with the index
#: arithmetic the engine adds to it (``t + 1 + h``) still far inside int64. A STRUCTURAL bound like
#: ``MAX_DECLARED_GRID``: a parameter within it but longer than the sample is legal and keeps its
#: ordinary outcome (the guide says which).
MAX_BAR_COUNT_PARAM = 2**31 - 1

#: The smallest EW decay ``alpha`` the DSL admits (``ema`` / ``zscore``), ``2**-30`` exactly: the
#: equivalent span ``ceil(2/alpha − 1)`` an alpha warms over (``evaluation.kernels.ema_params``) is
#: then at most ``MAX_BAR_COUNT_PARAM``, and the floor itself is the window form at that ceiling,
#: bit for bit. Below it the span passes the ceiling, and far enough below it no machine integer
#: holds the span.
MIN_EW_ALPHA = 2.0 / (MAX_BAR_COUNT_PARAM + 1)

# The bar-count aliases, each capped at ``MAX_BAR_COUNT_PARAM`` (which says why).
PosInt = Annotated[int, PField(gt=0, le=MAX_BAR_COUNT_PARAM)]

PosIntParam = PosInt | Annotated[list[PosInt], *_Sweep] | AxisRef

Ge2Int = Annotated[int, PField(ge=2, le=MAX_BAR_COUNT_PARAM)]

Ge2IntParam = Ge2Int | Annotated[list[Ge2Int], *_Sweep] | AxisRef

Ge3Int = Annotated[int, PField(ge=3, le=MAX_BAR_COUNT_PARAM)]

Ge3IntParam = Ge3Int | Annotated[list[Ge3Int], *_Sweep] | AxisRef

NonNegInt = Annotated[int, PField(ge=0, le=MAX_BAR_COUNT_PARAM)]

NonNegIntParam = NonNegInt | Annotated[list[NonNegInt], *_Sweep] | AxisRef

#: ``EventStudyParams.horizon``: a scalar or a list, NEVER a shared axis — the horizon is the
#: measurement window, its own result axis by construction, and no entry param shares it.
HorizonParam = PosInt | Annotated[list[PosInt], *_Sweep]

# A threshold constant refuses NON-FINITE values: JSON has no NaN/Infinity, but Python's ``json``
# accepts the non-standard literals and pydantic floats admit them by default. A NaN threshold
# silently makes every comparison undefined, and ``canonical_dsl_hash`` would hash a token no strict
# JSON parser can read back — so the identity of such a thesis is unrecoverable.
FiniteFloat = Annotated[float, PField(allow_inf_nan=False)]

FloatParam = FiniteFloat | Annotated[list[FiniteFloat], *_Sweep] | AxisRef

#: An EW decay factor stated directly — the ``ema`` / ``zscore`` ``alpha`` and nothing else:
#: ``MIN_EW_ALPHA <= alpha <= 1``.
UnitFloat = Annotated[float, PField(ge=MIN_EW_ALPHA, le=1, allow_inf_nan=False)]

UnitFloatParam = UnitFloat | Annotated[list[UnitFloat], *_Sweep] | AxisRef

#: The values a shared axis declares: an int list or a float list (distinct, bounded like every
#: sweep). Unconstrained on the int side — ``Thesis`` checks the constraints where the axis is READ,
#: against each referencing param's own field type, the bar-count ceiling included: an int axis may
#: also feed a ``constant.value``, where a value past it is an ordinary threshold.
AxisValues = Annotated[list[int], *_Sweep] | Annotated[list[FiniteFloat], *_Sweep]

#: The plain shape the constrained param aliases above erase to: a numeric node param as ``render``
#: receives it — the scalar form, the list form that sweeps it (a
#: ``window``/``periods``/``cooldown`` is int-valued, a ``constant.value`` float-valued), or a
#: shared-axis reference. It carries no constraint metadata and is never a field annotation; the
#: models declare the constrained aliases.
NumericParam = int | float | list[int] | list[float] | AxisRef


class Field(StrictModel):
    type: Literal["field"] = "field"
    column: Literal["open", "high", "low", "close", "volume"] = "close"


class Constant(StrictModel):
    type: Literal["constant"] = "constant"
    value: FloatParam
    # ``name`` labels the sweep axis of a list ``value`` and is required (non-empty) then. A scalar
    # or axis-referencing constant refuses one: execution ignores it, so it would be a hash-visible
    # field with no output — two identities for one measurement.
    name: str | None = None

    @model_validator(mode="after")
    def _require_name_when_swept(self) -> Constant:
        if isinstance(self.value, list) and not (self.name or "").strip():
            raise ValueError(
                "a swept constant (list 'value') requires a non-empty 'name' to label its "
                "sweep axis"
            )
        if not isinstance(self.value, list) and self.name is not None:
            raise ValueError(
                "a scalar or axis-referencing constant takes no 'name' — the name labels a "
                "sweep axis and exists only when 'value' is a list; a shared axis is already "
                "labelled by its declared name"
            )
        return self


class External(StrictModel):
    type: Literal["external"] = "external"
    name: str


#: The bar-timestamp attributes a ``calendar`` node reads.
CalendarField = Literal[
    "month", "day_of_week", "day_of_month", "days_to_month_end", "hour", "minute"
]


class Calendar(StrictModel):
    # A calendar attribute of the bar's timestamp, read AS THE CSV GIVES IT. CALENDAR-DAY arithmetic
    # only, every field knowable at the bar itself: a "trading bars to month end" field would need
    # the future session calendar and is deliberately absent (look-ahead).
    type: Literal["calendar"] = "calendar"
    field: CalendarField


class DaysSince(StrictModel):
    # The feed must be declared in ``data.external``, like an ``External`` reference's. What it
    # reads, and why there is no ``days_until``, is the guide's.
    type: Literal["days_since"] = "days_since"
    name: str


class EMA(StrictModel):
    # EXACTLY ONE of ``window`` / ``alpha``: the span form or the decay stated directly, which
    # ``evaluation.kernels.ema_params`` turns into the kernel's decay and warmup.
    type: Literal["ema"] = "ema"
    input: Series
    window: PosIntParam | None = None
    alpha: UnitFloatParam | None = None

    @model_validator(mode="after")
    def _check_window_xor_alpha(self) -> EMA:
        _require_window_xor_alpha("ema", self.window, self.alpha)
        return self


def _require_window_xor_alpha(kind: str, window: object, alpha: object) -> None:
    if (window is None) == (alpha is None):
        got = "both" if window is not None else "neither"
        raise ValueError(
            f"{kind} takes exactly one of 'window' or 'alpha'; got {got} — 'window' sets "
            "alpha = 2/(window+1) with a window-bar warmup, 'alpha' states the decay directly "
            "(2**-30 <= alpha <= 1, e.g. RiskMetrics 0.06) with warmup = ceil(2/alpha − 1) "
            "bars; both are seeded at the first finite value"
        )


class ZScore(StrictModel):
    # EXACTLY ONE of ``window`` / ``alpha``, the EMA's own two forms. ``alpha`` is only valid with
    # ``mean_type="ema"`` and must be < 1: ``alpha = 1`` leaves zero EW variance, so the z-score
    # could never be defined.
    type: Literal["zscore"] = "zscore"
    input: Series
    window: Ge2IntParam | None = None
    alpha: UnitFloatParam | None = None
    mean_type: Literal["sma", "ema"] = "sma"

    @model_validator(mode="after")
    def _check_window_xor_alpha(self) -> ZScore:
        _require_window_xor_alpha("zscore", self.window, self.alpha)
        if self.alpha is not None:
            if self.mean_type != "ema":
                raise ValueError("zscore 'alpha' is only valid with mean_type='ema'")
            if isinstance(self.alpha, AxisRef):
                # Checked per axis value: ``Thesis`` re-runs this validator with each one.
                return self
            alphas = self.alpha if isinstance(self.alpha, list) else [self.alpha]
            if any(a >= 1.0 for a in alphas):
                raise ValueError(
                    "zscore alpha must be < 1: alpha=1 leaves zero EW variance, so the z-score "
                    "could never be defined"
                )
        return self


class Percentile(StrictModel):
    type: Literal["percentile"] = "percentile"
    input: Series
    window: Ge2IntParam


class RollingAgg(StrictModel):
    # ``window`` omitted is the EXPANDING form, ``max`` / ``min`` only: an expanding ``mean`` or
    # ``std`` is a silent regime-drift trap, and ``median`` / ``mad`` are trailing-window only.
    # ``std`` needs ``window`` >= 2, so a set ``window`` is ``Ge2IntParam`` like sibling transforms.
    type: Literal["rolling_agg"] = "rolling_agg"
    input: Series
    window: Ge2IntParam | None = None
    agg: Literal["max", "min", "mean", "std", "median", "mad"]

    @model_validator(mode="after")
    def _check_expanding(self) -> RollingAgg:
        if self.window is None and self.agg not in ("max", "min"):
            raise ValueError(
                "expanding rolling_agg (window omitted) only supports agg='max' or 'min'; "
                f"got agg={self.agg!r}"
            )
        return self


class Drawdown(StrictModel):
    # ``input`` defaults to the target's close; ``window`` omitted is the EXPANDING (all-time) peak.
    type: Literal["drawdown"] = "drawdown"
    input: Series = PField(default_factory=Field)
    window: PosIntParam | None = None


class Runup(StrictModel):
    # ``input`` and ``window`` as ``drawdown``'s, over a trough.
    type: Literal["runup"] = "runup"
    input: Series = PField(default_factory=Field)
    window: PosIntParam | None = None


class BarsSinceExtremum(StrictModel):
    # ``input`` and ``window`` as ``drawdown``'s, over the extremum.
    type: Literal["bars_since_extremum"] = "bars_since_extremum"
    extremum: Literal["max", "min"]
    input: Series = PField(default_factory=Field)
    window: PosIntParam | None = None


class Change(StrictModel):
    # ``kind`` mirrors ``Outcome.kind``.
    type: Literal["change"] = "change"
    input: Series
    periods: PosIntParam = 1
    kind: Literal["pct", "log", "diff"] = "pct"


class Shift(StrictModel):
    # Backward-only (``periods >= 1``), so it can never read the future.
    type: Literal["shift"] = "shift"
    input: Series
    periods: PosIntParam = 1


class RollingCorr(StrictModel):
    # ``window >= 3``: the correlation of two points is always ±1 — degenerate. The kernel is
    # ``evaluation.kernels.rolling_corr_apply``.
    type: Literal["rolling_corr"] = "rolling_corr"
    left: Series
    right: Series
    window: Ge3IntParam


class CrossRank(StrictModel):
    type: Literal["cross_rank"] = "cross_rank"
    input: Series
    min_valid: Ge2Int = 2
    # ``where`` and ``group`` are the population model the three cross nodes share, the guide's;
    # ``evaluation.vectorize.cross_population`` is the one membership definition. Nested cross
    # nodes inside either are legal.
    where: Condition | None = None
    group: Series | None = None


class CrossDemean(StrictModel):
    # ``scale="std"`` makes it the cross-sectional Z-SCORE.
    type: Literal["cross_demean"] = "cross_demean"
    input: Series
    min_valid: Ge2Int = 2
    scale: Literal["std"] | None = None
    where: Condition | None = None  # see ``CrossRank`` for the population model
    group: Series | None = None


class CrossAgg(StrictModel):
    type: Literal["cross_agg"] = "cross_agg"
    input: Series
    agg: Literal["mean", "median", "std", "frac_positive"]
    min_valid: Ge2Int = 2
    where: Condition | None = None  # see ``CrossRank`` for the population model
    group: Series | None = None


class BinaryOp(StrictModel):
    # ``min`` / ``max`` return one operand exactly (NaN where either side is); the four arithmetic
    # ops are rounded once.
    type: Literal["binary_op"] = "binary_op"
    left: Series
    right: Series
    op: Literal["+", "-", "*", "/", "min", "max"]


class UnaryOp(StrictModel):
    type: Literal["unary_op"] = "unary_op"
    input: Series
    op: Literal["abs", "log", "sign", "sqrt", "neg"]


# ---- the event family: Series nodes that embed a Condition --------------------------
#
# What each node reads, and its warmup and hole rules, are the guide's ("Event algebra");
# ``evaluation.kernels`` (the event section) holds the kernels, and ``evaluation.vectorize`` states
# the channel rules per node.
#
# The embedded Condition is a DECISION, not a transform level: ``traverse.series_depth`` does not
# count it, and its own threshold operands are ROOTS of their own
# (``traverse.iter_condition_series``).


class Mask(StrictModel):
    type: Literal["mask"] = "mask"
    condition: Condition


class BarsSinceEvent(StrictModel):
    type: Literal["bars_since_event"] = "bars_since_event"
    event: Condition


class EventValue(StrictModel):
    type: Literal["event_value"] = "event_value"
    event: Condition
    input: Series


class EventAgg(StrictModel):
    type: Literal["event_agg"] = "event_agg"
    event: Condition
    input: Series
    agg: Literal["sum", "max", "min", "mean"]


class Native(StrictModel):
    # ``expr`` reads exactly one feed — ``external(name)`` with THIS node's name — and constants,
    # through the single-input time transforms, ``binary_op`` and ``rolling_corr``; everything that
    # reads the bar clock (a target field, a calendar attribute, a feed age, a cross-section, an
    # embedded Condition) or another feed is refused, as is a nested ``native``. What it computes,
    # on the feed's own clock, is the guide's ("Native-clock transforms").
    type: Literal["native"] = "native"
    name: str
    expr: Series

    @model_validator(mode="after")
    def _check_expr_reads_one_feed_clock(self) -> Native:
        # A local pre-order walk (this module cannot import ``traverse``): every node under
        # ``expr`` must be evaluable on the feed's print sequence alone.
        allowed = (
            f"allowed inside a native expr: external({self.name!r}), constant, the single-input "
            "time transforms (ema/zscore/percentile/rolling_agg/drawdown/runup/"
            "bars_since_extremum/change/shift/unary_op), binary_op, rolling_corr"
        )
        reads_feed = False
        stack: list[Series] = [self.expr]
        while stack:
            node = stack.pop()
            reason: str | None = None
            if isinstance(node, Field):
                reason = (
                    "a target field reads the BAR clock — and drawdown/runup/bars_since_extremum "
                    "default 'input' to close: pass 'input' explicitly"
                )
            elif isinstance(node, External):
                if node.name != self.name:
                    reason = "a native expr reads exactly one feed, on that feed's own clock"
                else:
                    reads_feed = True
            elif isinstance(node, (Calendar, DaysSince)):
                reason = "properties of the bar index"
            elif isinstance(node, (CrossRank, CrossDemean, CrossAgg)):
                reason = "ranks across the targets at a bar"
            elif isinstance(node, (Mask, BarsSinceEvent, EventValue, EventAgg)):
                reason = "embeds a Condition decided on the bar clock"
            elif isinstance(node, Native):
                reason = "does not nest"
            if reason is not None:
                raise ValueError(
                    f"native({self.name!r}) expr contains {node.type!r}: {reason}; {allowed}"
                )
            for attr in ("input", "left", "right"):
                child = getattr(node, attr, None)
                if child is not None:
                    stack.append(child)
        if not reads_feed:
            raise ValueError(
                f"native({self.name!r}) expr never reads the feed: it must contain "
                f"external({self.name!r}) — a native transform of nothing is a constant"
            )
        return self


Series = Annotated[
    Field
    | Constant
    | External
    | Calendar
    | DaysSince
    | EMA
    | ZScore
    | Percentile
    | RollingAgg
    | Drawdown
    | Runup
    | BarsSinceExtremum
    | Change
    | Shift
    | RollingCorr
    | CrossRank
    | CrossDemean
    | CrossAgg
    | BinaryOp
    | UnaryOp
    | Mask
    | BarsSinceEvent
    | EventValue
    | EventAgg
    | Native,
    PField(discriminator="type"),
]


# ---- the Condition nodes ---------------------------------------------------------------------


class ThresholdCondition(StrictModel):
    type: Literal["threshold"] = "threshold"
    left: Series
    op: Literal["<", "<=", ">", ">=", "==", "!="]
    right: Series


class AndCondition(StrictModel):
    type: Literal["and"] = "and"
    conditions: list[Condition] = PField(min_length=2)


class OrCondition(StrictModel):
    type: Literal["or"] = "or"
    conditions: list[Condition] = PField(min_length=2)


class NotCondition(StrictModel):
    type: Literal["not"] = "not"
    condition: Condition


class RollingCondition(StrictModel):
    type: Literal["rolling"] = "rolling"
    window: PosIntParam
    agg: Literal["all", "any", "count"]
    # The K of ``count``'s "at least K of N": required for — and only valid with — ``count``, at
    # most the window, and scalar (the window already sweeps).
    min_count: PosInt | None = None
    condition: Condition

    @model_validator(mode="after")
    def _check_min_count(self) -> RollingCondition:
        if self.agg == "count":
            if self.min_count is None:
                raise ValueError(
                    "rolling agg='count' requires 'min_count' (the K of 'at least K of N')"
                )
            if isinstance(self.window, AxisRef):
                # Checked per axis value: ``Thesis`` re-runs this validator with each one.
                return self
            floor = min(self.window) if isinstance(self.window, list) else self.window
            if self.min_count > floor:
                raise ValueError(
                    f"rolling 'min_count' ({self.min_count}) exceeds the window ({floor}); the "
                    f"count condition could never fire"
                )
        elif self.min_count is not None:
            raise ValueError("rolling 'min_count' is only valid with agg='count'")
        return self


class FirstTrueCondition(StrictModel):
    # What it fires on, and the crossover recipe, are the guide's; the kernel is
    # ``evaluation.kernels.first_true_1d``.
    type: Literal["first_true"] = "first_true"
    condition: Condition
    cooldown: NonNegIntParam = 0


class LagCondition(StrictModel):
    # The child's decision ``periods`` bars ago. Backward-only (``periods >= 1``), so it can never
    # read the future. A ``periods`` at or beyond the index length never initializes (not refusable
    # at parse — the index is unknown there).
    type: Literal["lag"] = "lag"
    condition: Condition
    periods: PosIntParam = 1


Condition = Annotated[
    ThresholdCondition
    | AndCondition
    | OrCondition
    | NotCondition
    | RollingCondition
    | FirstTrueCondition
    | LagCondition,
    PField(discriminator="type"),
]


# Both unions exist: complete every member, each resolving ``Series`` and ``Condition`` from this
# module's globals.
for _union in (Series, Condition):
    for _model in get_args(get_args(_union)[0]):  # Annotated[A | B | ..., discriminator]
        _model.model_rebuild()
