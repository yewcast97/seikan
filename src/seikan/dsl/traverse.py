"""Tree walks over the node/condition vocabulary: sweep discovery and axis naming, nesting depth,
external/source/cross discovery, and the declared grid size.

Two vocabularies, one tree. A Condition reads Series operands at its thresholds, and a Series can
embed a Condition (the event family — ``mask``, ``bars_since_event``, ``event_value``,
``event_agg`` — and a cross node's ``where``), so the walks come in two layers:

* the DIRECT layer — :func:`iter_child_series` (a Series node's own Series children) and
  :func:`iter_child_conditions` (its own embedded Conditions), :func:`_iter_threshold_operands`
  (a Condition tree's own threshold operands, never crossing into an embedded Condition);
* the CROSSING layer — :func:`_iter_series_tree` (every Series node under a Series, crossing into
  embedded Conditions through their operands) and the public :func:`iter_condition_series` (every
  threshold operand under a Condition, embedded ones included, each yielded as a ROOT).

Every node is reached by exactly one path in each crossing walk (its parent's direct child, or
its embedding threshold), so nothing is yielded twice.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product
from typing import Literal, NamedTuple, Protocol, cast

from seikan.dsl.nodes import (
    EMA,
    AndCondition,
    AxisRef,
    BarsSinceEvent,
    BarsSinceExtremum,
    BinaryOp,
    Calendar,
    Change,
    Condition,
    Constant,
    CrossAgg,
    CrossDemean,
    CrossRank,
    DaysSince,
    Drawdown,
    EventAgg,
    EventValue,
    External,
    Field,
    FirstTrueCondition,
    LagCondition,
    Mask,
    Native,
    NotCondition,
    OrCondition,
    Percentile,
    RollingAgg,
    RollingCondition,
    RollingCorr,
    Runup,
    Series,
    Shift,
    ThresholdCondition,
    UnaryOp,
    ZScore,
)
from seikan.types import ParamValue

_SERIES_INPUT_NODES = (
    EMA,
    ZScore,
    Percentile,
    RollingAgg,
    Drawdown,
    Runup,
    BarsSinceExtremum,
    Change,
    Shift,
    UnaryOp,
    EventValue,
    EventAgg,
)

#: The event nodes: each reads the Condition in its ``event`` field (``mask`` and a cross node's
#: ``where`` embed a Condition too).
_EVENT_NODES = (BarsSinceEvent, EventValue, EventAgg)
#: The cross-sectional trio — ``input`` plus the optional ``where`` (a Condition) / ``group``.
_CROSS_NODES = (CrossRank, CrossDemean, CrossAgg)


# ---- the direct layer ---------------------------------------------------------------------


def iter_child_series(node: Series) -> Iterator[Series]:
    """A Series node's DIRECT Series children (never its embedded Conditions' operands)."""
    if isinstance(node, _SERIES_INPUT_NODES):
        yield node.input
    elif isinstance(node, _CROSS_NODES):
        yield node.input
        if node.group is not None:
            yield node.group
    elif isinstance(node, (BinaryOp, RollingCorr)):
        yield node.left
        yield node.right
    elif isinstance(node, Native):
        yield node.expr


def iter_child_conditions(node: Series) -> Iterator[Condition]:
    """A Series node's DIRECT embedded Conditions: ``mask``'s, an event node's ``event``, a cross
    node's ``where``."""
    if isinstance(node, Mask):
        yield node.condition
    elif isinstance(node, _EVENT_NODES):
        yield node.event
    elif isinstance(node, _CROSS_NODES) and node.where is not None:
        yield node.where


def _iter_threshold_operands(node: Condition) -> Iterator[Series]:
    """The threshold operands of a Condition tree — the condition-tree walk ONLY, never crossing
    into a Condition embedded in one of those operands."""
    match node:
        case ThresholdCondition(left=left, right=right):
            yield left
            yield right
        case AndCondition(conditions=conditions) | OrCondition(conditions=conditions):
            for child in conditions:
                yield from _iter_threshold_operands(child)
        case (
            NotCondition(condition=child)
            | RollingCondition(condition=child)
            | FirstTrueCondition(condition=child)
            | LagCondition(condition=child)
        ):
            yield from _iter_threshold_operands(child)


# ---- the crossing layer -------------------------------------------------------------------


def iter_embedded_conditions(node: Series) -> Iterator[Condition]:
    """Every Condition embedded anywhere in a Series subtree, pre-order — reached through the
    Series' own children only (never crossing into a Condition already yielded: what those
    embed is reached through :func:`iter_condition_series` on the yielded Condition)."""
    yield from iter_child_conditions(node)
    for child in iter_child_series(node):
        yield from iter_embedded_conditions(child)


def _iter_series_tree(node: Series) -> Iterator[Series]:
    """Every Series node under ``node`` (itself included), pre-order, CROSSING into embedded
    Conditions through their threshold operands — the walk the external/source/cross discovery
    runs over."""
    yield node
    for cond in iter_child_conditions(node):
        for operand in _iter_threshold_operands(cond):
            yield from _iter_series_tree(operand)
    for child in iter_child_series(node):
        yield from _iter_series_tree(child)


def iter_condition_series(node: Condition) -> Iterator[Series]:
    """Yield every threshold operand Series anywhere under a condition tree — the outer
    thresholds' operands AND the operands of every Condition embedded in them (pre-order: an
    outer operand, then its embedded conditions' operands). Each is a ROOT in its own right:
    depth-checked on its own, listed by ``--root-series-out``."""
    for operand in _iter_threshold_operands(node):
        yield operand
        for inner in iter_embedded_conditions(operand):
            yield from iter_condition_series(inner)


def iter_series_depth_roots(node: Series) -> Iterator[Series]:
    """``node`` itself plus every threshold operand of every Condition embedded under it — the roots
    the nesting-depth check measures for a ``params.features`` series (:func:`series_depth` says why
    an embedded Condition's operands are roots)."""
    yield node
    for cond in iter_embedded_conditions(node):
        yield from iter_condition_series(cond)


# ---- discovery ----------------------------------------------------------------------------


def series_external_names(node: Series) -> Iterator[str]:
    """Yield the name of every feed a Series reads — each ``external``, ``days_since`` and
    ``native`` under it, embedded conditions included (a name may repeat)."""
    for s in _iter_series_tree(node):
        if isinstance(s, (External, DaysSince, Native)):
            yield s.name


def series_cross_nodes(node: Series) -> Iterator[CrossRank | CrossDemean | CrossAgg]:
    """Yield every cross-sectional node (CrossRank/CrossDemean/CrossAgg) anywhere under a Series
    tree, embedded conditions included."""
    for s in _iter_series_tree(node):
        if isinstance(s, (CrossRank, CrossDemean, CrossAgg)):
            yield s


#: The kinds of raw data leaf a series reads (:func:`series_source_leaves`).
SourceKind = Literal["field", "external", "days_since", "native"]


def series_source_leaves(node: Series) -> Iterator[tuple[SourceKind, str]]:
    """Yield ``(kind, name)`` for every RAW DATA leaf under a Series node, embedded conditions
    included. The three bar-clock kinds (``field``/``external``/``days_since``) are the raw
    leaves; an event node reads its input and its event condition's operands, never a source of
    its own. A ``native`` node additionally yields ``("native", feed)``: it reads the feed's
    PRINTS, every one of them, so its availability also covers a print the bar-clock
    ``external`` leaf never sees (one absorbed between two bars) — the ``external`` leaf under
    its ``expr`` still yields as well."""
    for s in _iter_series_tree(node):
        if isinstance(s, Field):
            yield ("field", s.column)
        elif isinstance(s, External):
            yield ("external", s.name)
        elif isinstance(s, DaysSince):
            yield ("days_since", s.name)
        elif isinstance(s, Native):
            yield ("native", s.name)


# ---- sweeps -------------------------------------------------------------------------------
#
# ONE walk reads every sweepable param, in one order, through one callback. Run with a recorder it
# names the grid's axes — for the parse-time refusals and the engine's grid alike; run with an
# assigner it scalarizes the tree for one combo, reading the recorded sites back in the same
# order. So the occurrence counter that names an auto-named axis exists once.


class SweepSite(NamedTuple):
    """One occurrence of a swept param: the axis it sweeps under (by name), the values, whether
    it reads a SHARED axis, and where it sits (``kind.param`` on ``node``)."""

    axis: str
    values: list[int] | list[float]  # empty only for an unresolved ref (a non-strict scan)
    shared: bool
    kind: str
    param: str
    node: Series | Condition


class _Visit(Protocol):
    """The callback the walk hands every sweepable param to — ``value`` in, the value the rebuilt
    node carries out. Typed ``T → T``: what comes back fits the field it came from (a recorder
    returns the value itself; an assigner one of that param's own values)."""

    def __call__[T](
        self, node: Series | Condition, kind: str, param: str, value: T, name: str | None = None
    ) -> T: ...


def _walk_series(node: Series, visit: _Visit) -> Series:
    """``node`` rebuilt with every sweepable param under it passed through ``visit``, operands
    BEFORE the node's own param (an event node's condition, then its input; a cross node's input,
    then its ``where``, then its ``group``; left, then right) — the order that numbers an auto-named
    axis's occurrences."""
    match node:
        case Field() | External() | Calendar() | DaysSince():
            return node
        case Constant(value=val, name=nm):
            v = visit(node, "constant", "value", val, name=nm)
            # The name labels a list's sweep axis and nothing else: a scalarized constant drops
            # it (the DSL refuses one, and keeping it would split the evaluation memo into one
            # slot per axis spelling of the same value).
            return Constant(value=v, name=nm if isinstance(v, list) else None)
        case EMA(input=inp, window=w, alpha=a):
            inp_t = _walk_series(inp, visit)
            # Named by WHICH field is set (exactly one is): ``ema_window`` or ``ema_alpha``.
            if w is not None:
                return EMA(input=inp_t, window=visit(node, "ema", "window", w))
            return EMA(input=inp_t, alpha=visit(node, "ema", "alpha", a))
        case ZScore(input=inp, window=w, alpha=a, mean_type=mt):
            inp_t = _walk_series(inp, visit)
            if w is not None:
                return ZScore(input=inp_t, window=visit(node, "zscore", "window", w), mean_type=mt)
            return ZScore(input=inp_t, alpha=visit(node, "zscore", "alpha", a), mean_type=mt)
        case Percentile(input=inp, window=w):
            return Percentile(
                input=_walk_series(inp, visit), window=visit(node, "percentile", "window", w)
            )
        case RollingAgg(input=inp, window=w, agg=agg):
            return RollingAgg(
                input=_walk_series(inp, visit),
                window=visit(node, "rolling_agg", "window", w),
                agg=agg,
            )
        case Drawdown(input=inp, window=w):
            return Drawdown(
                input=_walk_series(inp, visit), window=visit(node, "drawdown", "window", w)
            )
        case Runup(input=inp, window=w):
            return Runup(input=_walk_series(inp, visit), window=visit(node, "runup", "window", w))
        case BarsSinceExtremum(input=inp, window=w, extremum=ext):
            return BarsSinceExtremum(
                input=_walk_series(inp, visit),
                window=visit(node, "bars_since_extremum", "window", w),
                extremum=ext,
            )
        case Change(input=inp, periods=p, kind=k):
            return Change(
                input=_walk_series(inp, visit), periods=visit(node, "change", "periods", p), kind=k
            )
        case Shift(input=inp, periods=p):
            return Shift(input=_walk_series(inp, visit), periods=visit(node, "shift", "periods", p))
        case UnaryOp(input=inp, op=op):
            return UnaryOp(input=_walk_series(inp, visit), op=op)
        case RollingCorr(left=lhs, right=rhs, window=w):
            return RollingCorr(
                left=_walk_series(lhs, visit),
                right=_walk_series(rhs, visit),
                window=visit(node, "rolling_corr", "window", w),
            )
        case CrossRank() | CrossDemean() | CrossAgg():
            # No swept params of their own (``min_valid`` is a plain int); the sweeps under
            # input → where → group are read in that order.
            inp_t = _walk_series(node.input, visit)
            wh_t = None if node.where is None else _walk_condition(node.where, visit)
            gr_t = None if node.group is None else _walk_series(node.group, visit)
            if isinstance(node, CrossAgg):
                return CrossAgg(
                    input=inp_t, agg=node.agg, min_valid=node.min_valid, where=wh_t, group=gr_t
                )
            if isinstance(node, CrossDemean):
                return CrossDemean(
                    input=inp_t, min_valid=node.min_valid, scale=node.scale, where=wh_t, group=gr_t
                )
            return CrossRank(input=inp_t, min_valid=node.min_valid, where=wh_t, group=gr_t)
        case BinaryOp(left=lhs, right=rhs, op=op):
            return BinaryOp(left=_walk_series(lhs, visit), right=_walk_series(rhs, visit), op=op)
        # The event family: the embedded condition BEFORE the input.
        case Mask(condition=c):
            return Mask(condition=_walk_condition(c, visit))
        case BarsSinceEvent(event=e):
            return BarsSinceEvent(event=_walk_condition(e, visit))
        case EventValue(event=e, input=inp):
            e_t = _walk_condition(e, visit)
            return EventValue(event=e_t, input=_walk_series(inp, visit))
        case EventAgg(event=e, input=inp, agg=agg):
            e_t = _walk_condition(e, visit)
            return EventAgg(event=e_t, input=_walk_series(inp, visit), agg=agg)
        case Native(name=name, expr=e):
            return Native(name=name, expr=_walk_series(e, visit))
        case _:
            raise TypeError(f"unknown series node: {node!r}")


def _walk_condition(node: Condition, visit: _Visit) -> Condition:
    """The Condition half of :func:`_walk_series`: for ``rolling`` / ``first_true`` / ``lag`` the
    INNER condition is read before the node's own window / cooldown / periods."""
    match node:
        case ThresholdCondition(left=lhs, op=op, right=rhs):
            return ThresholdCondition(
                left=_walk_series(lhs, visit), op=op, right=_walk_series(rhs, visit)
            )
        case AndCondition(conditions=cs):
            return AndCondition(conditions=[_walk_condition(c, visit) for c in cs])
        case OrCondition(conditions=cs):
            return OrCondition(conditions=[_walk_condition(c, visit) for c in cs])
        case NotCondition(condition=c):
            return NotCondition(condition=_walk_condition(c, visit))
        case RollingCondition(window=w, agg=a, min_count=mc, condition=inner):
            inner_t = _walk_condition(inner, visit)
            return RollingCondition(
                window=visit(node, "rolling", "window", w), agg=a, min_count=mc, condition=inner_t
            )
        case FirstTrueCondition(condition=inner, cooldown=cd):
            inner_t = _walk_condition(inner, visit)
            return FirstTrueCondition(
                condition=inner_t, cooldown=visit(node, "first_true", "cooldown", cd)
            )
        case LagCondition(condition=inner, periods=p):
            inner_t = _walk_condition(inner, visit)
            return LagCondition(condition=inner_t, periods=visit(node, "lag", "periods", p))
        case _:
            raise TypeError(f"unknown condition node: {node!r}")


class _SiteRecorder:
    """The walk's recording callback: every swept site in walk order, each param handed back
    unchanged. An ``AxisRef`` records the declared axis (its values, ``shared=True``) and never
    touches the occurrence counter; a list records its explicitly named or auto-named axis
    (``{kind}_{param}``, numbered by occurrence); a scalar or an unset param records nothing."""

    def __init__(self, axes: Axes | None, *, strict: bool) -> None:
        self.axes = axes
        self.strict = strict  # refuse a reference to an undeclared axis (else record it raw)
        self.counts: dict[str, int] = {}
        self.sites: list[SweepSite] = []

    def __call__[T](
        self, node: Series | Condition, kind: str, param: str, value: T, name: str | None = None
    ) -> T:
        if isinstance(value, AxisRef):
            if self.axes is None or value.axis not in self.axes:
                if self.strict:
                    raise ValueError(
                        f"{kind}.{param} references shared axis {value.axis!r}, which is not "
                        f"declared under 'axes' (declared: {sorted(self.axes or {})})"
                    )
                self.sites.append(SweepSite(value.axis, [], True, kind, param, node))
            else:
                values = self.axes[value.axis]
                self.sites.append(SweepSite(value.axis, list(values), True, kind, param, node))
        elif isinstance(value, list):
            if name is not None:
                axis = name
            else:
                base = f"{kind}_{param}"
                self.counts[base] = self.counts.get(base, 0) + 1
                axis = base if self.counts[base] == 1 else f"{base}_{self.counts[base]}"
            self.sites.append(SweepSite(axis, list(value), False, kind, param, node))
        return value


#: The shared axes a thesis declares (``Thesis.axes``): name → values.
Axes = dict[str, list[int] | list[float]]

_CONDITION_TYPES = (
    ThresholdCondition,
    AndCondition,
    OrCondition,
    NotCondition,
    RollingCondition,
    FirstTrueCondition,
    LagCondition,
)


def iter_sweep_sites(
    root: Condition | Series, axes: Axes | None = None, *, strict: bool = True
) -> list[SweepSite]:
    """EVERY swept-param occurrence under ``root`` (a Condition tree or a Series), raw and in
    walk order — a shared axis referenced three times yields three sites (the type-fit check
    needs each). ``strict`` refuses a reference to an undeclared axis; off, the site is recorded
    with no values (what ``series_has_sweep`` needs of a feature)."""
    record = _SiteRecorder(axes, strict=strict)
    if isinstance(root, _CONDITION_TYPES):
        _walk_condition(root, record)
    else:
        _walk_series(root, record)
    return record.sites


def _fold_sites(sites: list[SweepSite]) -> list[tuple[str, list[int] | list[float]]]:
    """The dedupe rule: fold left to right; a shared site whose axis was already recorded as
    shared is dropped; every other site is appended. An axis then appearing twice is a duplicate
    (list↔list, list↔axis and constant-name↔axis alike) — ``Thesis`` refuses it at parse; the
    first occurrence fixes the axis position."""
    out: list[tuple[str, list[int] | list[float]]] = []
    shared_seen: set[str] = set()
    for site in sites:
        if site.shared:
            if site.axis in shared_seen:
                continue
            shared_seen.add(site.axis)
        out.append((site.axis, site.values))
    return out


def iter_sweep_axes(
    entry: Condition, axes: Axes | None = None
) -> list[tuple[str, list[int] | list[float]]]:
    """Ordered ``[(axis name, values)]`` for every sweep axis across the entry tree — a list-valued
    param under its auto/explicit name, a shared axis ONCE under its declared name at its first
    reference: the grid :func:`iter_param_assignments` expands. Raises ``ValueError`` on a
    reference to an axis ``axes`` does not declare."""
    return _fold_sites(iter_sweep_sites(entry, axes))


def iter_param_assignments(
    entry: Condition, axes: Axes | None = None
) -> Iterator[tuple[dict[str, ParamValue], Condition]]:
    """Yield ``(combo, entry)`` for each point of the swept-param Cartesian product.

    ``combo`` maps axis name → chosen scalar, in :func:`iter_sweep_axes` order (empty when nothing
    is swept). ``entry`` is a fresh scalarized condition tree: every list or axis reference replaced
    by ``combo``'s value for the axis its site was recorded under. The signature takes ``entry`` and
    ``axes`` rather than a thesis: the grid does not depend on the document spine, and a reference
    to an axis ``axes`` lacks refuses in the scan."""
    sites = iter_sweep_sites(entry, axes)
    sweeps = _fold_sites(sites)
    names = [name for name, _ in sweeps]
    for point in product(*(values for _, values in sweeps)):
        combo: dict[str, ParamValue] = dict(zip(names, point, strict=True))
        yield combo, _scalarized(entry, combo, sites)


def _scalarized(
    entry: Condition, combo: dict[str, ParamValue], sites: list[SweepSite]
) -> Condition:
    """``entry`` with each swept site holding ``combo``'s value for its axis: the walk again,
    reading the recorded sites back in the order it recorded them."""
    axis = (site.axis for site in sites)

    def assign[T](
        node: Series | Condition, kind: str, param: str, value: T, name: str | None = None
    ) -> T:
        if isinstance(value, (list, AxisRef)):
            # One of the site's own values (an int param an int, a float param a float; a shared
            # int axis feeding a float param was re-validated at parse and the model coerces it).
            return cast("T", combo[next(axis)])
        return value

    return _walk_condition(entry, assign)


def iter_sweep_axis_names(entry: Condition, axes: Axes | None = None) -> list[str]:
    """The axis names of :func:`iter_sweep_axes`, in order — what the ``Thesis`` validator
    checks for reserved, duplicate and column-colliding names at parse time."""
    return [name for name, _ in iter_sweep_axes(entry, axes)]


def series_has_sweep(node: Series) -> bool:
    """True if any param anywhere under a Series node sweeps — a list, or a shared-axis
    reference — inside an embedded Condition included, so a feature carrying a swept
    ``rolling.window`` in its event node is refused like one carrying a swept transform window."""
    return bool(iter_sweep_sites(node, None, strict=False))


def declared_grid_size(entry: Condition, horizon: int | list[int], axes: Axes | None = None) -> int:
    """The DECLARED cell count: the Cartesian product of every swept entry axis
    (:func:`iter_sweep_axes`) times the number of horizons — the same quantity the runner records as
    ``n_cells_declared``, computed structurally so it is knowable BEFORE any data is read.
    Non-firing combos cannot shrink it."""
    size = len(horizon) if isinstance(horizon, list) else 1
    for _name, values in iter_sweep_axes(entry, axes):
        size *= len(values)
    return size


# ---- depth --------------------------------------------------------------------------------


def series_depth(node: Series) -> int:
    """Operator-nesting depth. Leaves are 0; ``BinaryOp``/``UnaryOp``/``Shift``/``Mask`` are
    transparent (arithmetic/plumbing — they pass through the max child depth); every other
    operator adds one level over its Series children (``bars_since_event`` has none, so it is
    exactly one; ``event_value``/``event_agg`` count one over their ``input``; ``native`` one
    over its ``expr``; a cross node one over the deeper of ``input`` and ``group``, like
    ``rolling_corr``'s two children — ``where`` adds nothing, its operands being roots). An embedded
    Condition is invisible here by construction — it is a decision, not a transform level — and
    its operands are depth-checked as roots of their own (:func:`iter_condition_series`,
    :func:`iter_series_depth_roots`)."""
    child_max = max((series_depth(c) for c in iter_child_series(node)), default=0)
    if isinstance(node, (Field, Constant, External, Calendar, DaysSince)):
        return 0
    if isinstance(node, (BinaryOp, UnaryOp, Shift, Mask)):
        return child_max
    return 1 + child_max


# ---- condition-level discovery ------------------------------------------------------------


def iter_external_names(node: Condition) -> Iterator[str]:
    """Yield every external feed name referenced anywhere under a condition tree (embedded
    conditions included; a name may repeat)."""
    for series in _iter_threshold_operands(node):
        yield from series_external_names(series)


def iter_source_leaves(node: Condition) -> Iterator[tuple[SourceKind, str]]:
    """Deduplicated ``(kind, name)`` raw decision inputs a condition tree reads — the leaves whose
    AVAILABILITY ``study.sources`` counts at the SOURCE, where no operator can absorb a hole.

    ``Constant`` and ``Calendar`` are excluded — both are total by construction (a constant is
    finite by validation, a calendar attribute is a property of the index itself)."""
    seen: set[tuple[SourceKind, str]] = set()
    for series in _iter_threshold_operands(node):
        for leaf in series_source_leaves(series):
            if leaf not in seen:
                seen.add(leaf)
                yield leaf


def iter_cross_series(node: Condition) -> Iterator[CrossRank | CrossDemean | CrossAgg]:
    """Deduplicated cross-sectional nodes (``CrossRank``/``CrossDemean``/``CrossAgg``) a
    condition tree reads, first-seen pre-order.

    The breadth companion of :func:`iter_source_leaves`: the runner walks these nodes per scalarized
    combo to emit ``summary["cross_breadth"]``, the count ``k`` of members each cross read stood on
    (``evaluation.vectorize.cross_reduced``). Deduplicated by canonical JSON: two identical nodes
    share one memoized frame and one breadth profile, and the JSON carries ``where``/``group``, so
    the same input under two populations stays two nodes with two profiles."""
    seen: set[str] = set()
    for series in _iter_threshold_operands(node):
        for cross in series_cross_nodes(series):
            key = cross.model_dump_json()
            if key not in seen:
                seen.add(key)
                yield cross
