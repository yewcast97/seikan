"""The document spine: the reserved data keys, ``ExternalFeed``, ``DataSpec``, ``Outcome``,
``EventStudyParams`` and ``Thesis`` with its cross-field validators.

A comment here states what the document REFUSES and why. What a field means to a caller is the
guide's (``reference/dsl-schema.md``).
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Literal

import pandas as pd
from pydantic import Field as PField
from pydantic import ValidationError, model_validator

from seikan.constants import DEFAULT_FEATURE_NAMES, MAX_DECLARED_GRID, OBSERVATION_COLUMNS
from seikan.dsl.nodes import (
    AxisValues,
    Condition,
    HorizonParam,
    Series,
    StrictModel,
)
from seikan.dsl.traverse import (
    declared_grid_size,
    iter_condition_series,
    iter_external_names,
    iter_series_depth_roots,
    iter_sweep_axis_names,
    iter_sweep_sites,
    series_cross_nodes,
    series_depth,
    series_external_names,
    series_has_sweep,
)
from seikan.timestamps import parse_timestamp

#: The names the engine writes beside a combo's axis values in the observations frame and the
#: cell params: ``target`` (the target column) and ``horizon`` (the measurement axis). A swept
#: constant or shared axis may not claim one — the row would overwrite its value.
RESERVED_AXIS_NAMES: frozenset[str] = frozenset({"target", "horizon"})

#: Names a ``params.features`` key may not take: ``target``, ``horizon`` and every observations
#: column. Features are written into the observations frame beside the engine's own columns, so a
#: collision either overwrites evidence or duplicates a column name (a duplicate makes
#: ``observations["ret"]`` a DataFrame and the statistics read a 2-D array).
RESERVED_FEATURE_NAMES: frozenset[str] = frozenset({"target", "horizon", *OBSERVATION_COLUMNS})

#: The ceiling on Series operator-nesting depth (``traverse.series_depth`` says what counts as a
#: level), enforced by ``Thesis`` at PARSE time (exit 3) on both the entry tree and
#: ``params.features``. A STRUCTURAL bound like ``MAX_DECLARED_GRID`` — it bounds what the language
#: can say (and what a reader must audit), never what any reported number means.
MAX_SERIES_NESTING = 5

#: The data key naming the excess-return source ``params.benchmark = "market"`` measures against. A
#: DEDICATED slot, not an external feed: external feeds are as-of aligned, lagged *decision* inputs,
#: while the benchmark is *outcome measurement*, sampled at exactly the observation's entry and exit
#: bars. The run's key namespace is flat, so no target or feed may take this name.
BENCHMARK_KEY = "benchmark"

_NS_PER_MINUTE = 60 * 10**9
_NS_PER_HOUR = 60 * _NS_PER_MINUTE
_NS_PER_DAY = 24 * _NS_PER_HOUR
#: The nanoseconds in one unit of a string ``lag`` — the unit spellings pandas' own Timedelta
#: parser accepts, read here exactly. A multi-letter unit is matched in any case (as pandas
#: does); a single letter only as listed, so ``M`` — which pandas refuses, a month being no fixed
#: duration — is no minute here either.
_LAG_WORD_UNITS: dict[str, int] = {
    **dict.fromkeys(("ns", "nano", "nanos", "nanosecond", "nanoseconds"), 1),
    **dict.fromkeys(("us", "µs", "micro", "micros", "microsecond", "microseconds"), 10**3),
    **dict.fromkeys(("ms", "milli", "millis", "millisecond", "milliseconds"), 10**6),
    **dict.fromkeys(("sec", "second", "seconds"), 10**9),
    **dict.fromkeys(("min", "minute", "minutes"), _NS_PER_MINUTE),
    **dict.fromkeys(("hr", "hour", "hours"), _NS_PER_HOUR),
    **dict.fromkeys(("day", "days"), _NS_PER_DAY),
}
_LAG_LETTER_UNITS: dict[str, int] = {
    **dict.fromkeys("sS", 10**9),
    "m": _NS_PER_MINUTE,
    **dict.fromkeys("hH", _NS_PER_HOUR),
    **dict.fromkeys("dD", _NS_PER_DAY),
    **dict.fromkeys("wW", 7 * _NS_PER_DAY),
}
#: One ``<number><unit>`` term of a string ``lag``: ASCII digits with an optional decimal point
#: (``1.5``, ``1.``; no sign, exponent, separator or leading point), ASCII spaces around it.
_LAG_TERM = re.compile(r" *([0-9]+(?:\.[0-9]*)?) *([A-Za-zµ]+)")


def _lag_unit_ns(unit: str) -> int | None:
    """The nanoseconds in one ``unit`` of a string ``lag``, ``None`` for a spelling outside the
    table."""
    if len(unit) == 1:
        return _LAG_LETTER_UNITS.get(unit)
    return _LAG_WORD_UNITS.get(unit.lower())


#: The longest lag the clock holds: pandas' ``Timedelta.max``, the int64 nanosecond count.
_MAX_LAG_NS = 2**63 - 1


def _string_lag_ns(lag: str) -> int:
    """A string ``lag`` in whole nanoseconds, summed EXACTLY over its ``<number><unit>`` terms
    (:data:`_LAG_TERM`, :func:`_lag_unit_ns`).

    pandas' own string parser is not exact and not strict, so it is not used: it TRUNCATES past the
    nanosecond, reads a bare number as NANOSECONDS, drops a comma, mis-reads ISO-8601 durations,
    returns NaT for ``"nan"`` — a declared delay read as none, the look-ahead direction — and warns
    on some unit spellings, an exception under ``-W error``. A lag that is not a whole number of
    nanoseconds names a shift the nanosecond clock cannot hold, and is refused like a timestamp past
    the nanosecond (``seikan.timestamps``); clock, ISO-8601 and bare-number forms are refused, so a
    lag reads one way."""
    text = lag.strip(" ")
    if text.startswith("-"):
        raise ValueError(f"external feed lag must be >= 0, got {lag!r}")
    text = text.removeprefix("+")
    total, pos = Fraction(0), 0
    while True:
        term = _LAG_TERM.match(text, pos)
        unit_ns = _lag_unit_ns(term.group(2)) if term else None
        if term is None or unit_ns is None:
            raise ValueError(
                f"external feed lag {lag!r} is not a duration: a string lag is one or more "
                "<number><unit> terms — '36h', '1h30m', '1.5 days' (units ns, us, ms, s/sec, "
                "m/min, h/hr, D/day, W; '1m' is one minute) — and an integer lag is days; "
                "clock ('01:30:00'), ISO-8601 ('PT1H') and bare-number forms are refused"
            )
        total += Fraction(term.group(1)) * unit_ns
        pos = term.end()
        if pos == len(text):
            break
    # The range first: the fraction's message below formats ``float(total)``, which raises
    # OverflowError past the double range.
    if total > _MAX_LAG_NS:
        raise ValueError(
            f"external feed lag {lag!r} is past the clock's range (at most {_MAX_LAG_NS} ns, "
            "~292 years)"
        )
    if total.denominator != 1:
        raise ValueError(
            f"external feed lag {lag!r} is not a whole number of nanoseconds "
            f"({float(total)!r} ns): the clock is nanosecond resolution, and the rest would be "
            f"truncated into another lag ({int(total)} ns) — round it"
        )
    return int(total)


class ExternalFeed(StrictModel):
    # A feed is a logical KEY, never a file: an entry configures the SEMANTIC read — what the series
    # MEANS to this thesis, the only thing the document is entitled to fix — and the CSV and the
    # column read out of it are named at invocation (``DataSpec``). ``per_target`` gives each target
    # its own series (the invocation then answers one path per target under the derived keys
    # ``<feed>@<target>``) where the default broadcasts ONE series across every target. Feed
    # timestamps are treated as AVAILABILITY times: ``lag`` shifts them forward by the publication
    # delay before the as-of alignment (an int is days; ``_string_lag_ns`` reads a string), or a
    # value timestamped at the period it describes leaks into bars that predate its release.

    per_target: bool = False
    lag: str | int = 0

    @model_validator(mode="after")
    def _check_lag(self) -> ExternalFeed:
        _ = self.lag_timedelta  # parse now so a bad lag fails at model_validate time
        return self

    @property
    def lag_timedelta(self) -> pd.Timedelta:
        if isinstance(self.lag, int):
            if self.lag < 0:
                raise ValueError(f"external feed lag must be >= 0, got {self.lag!r}")
            return pd.Timedelta(days=self.lag)
        return pd.Timedelta(_string_lag_ns(self.lag), unit="ns")


class DataSpec(StrictModel):
    # WHICH series this thesis measures, NAMED but not located: ``targets`` lists the logical keys
    # to measure together, and the CSV behind every key — and WHICH column of that CSV answers it —
    # is supplied at invocation. A path or a column name inside the document would make the same
    # thesis over re-pulled or re-shaped data a DIFFERENT document: ``dsl_hash`` would move for a
    # reason that has nothing to do with what is being asked (``CONTRACT.md``'s CLI contract; the
    # guide's "DataSpec", which also says what shape of file answers a target).
    targets: list[str]
    start: str | None = None
    end: str | None = None
    external: dict[str, ExternalFeed] = PField(default_factory=dict)

    @model_validator(mode="after")
    def _check_key_namespace(self) -> DataSpec:
        # The run's data keys live in ONE flat namespace, the one ``--data`` and ``--column``
        # address: a target key, a feed key, a derived ``<feed>@<target>`` key and the reserved
        # ``benchmark`` key all compete for the same slot. Two declarations answering to one key
        # would let a single ``--data`` pair silently stand in for both (and misdirect its
        # ``--column``), so the collision is refused here rather than resolved by precedence.
        if not self.targets:
            raise ValueError("data.targets must name at least one target series")
        seen: dict[str, str] = {}
        groups = (("target", self.targets), ("external feed", list(self.external)))
        for kind, names in groups:
            for name in names:
                if not name or name != name.strip():
                    raise ValueError(
                        f"{kind} name {name!r} must be a non-empty string with no surrounding "
                        "whitespace — it is typed as a --data key"
                    )
                if "=" in name or "@" in name:
                    raise ValueError(
                        f"{kind} name {name!r} may not contain '=' or '@': '=' separates a "
                        "--data KEY=PATH pair and '@' derives a per-target feed key"
                    )
                if name == BENCHMARK_KEY:
                    raise ValueError(
                        f"{kind} name {name!r} is reserved: the '{name}' key names the "
                        "excess-return source params.benchmark='market' asks for"
                    )
                if name in seen:
                    raise ValueError(
                        f"{kind} name {name!r} is already declared as a {seen[name]} — one data "
                        "key answers one series"
                    )
                seen[name] = kind
        return self

    @model_validator(mode="after")
    def _check_start_end(self) -> DataSpec:
        # The evaluated interval is part of what a report certifies, so its bounds obey the one
        # timestamp rule the CSV index obeys (``seikan.timestamps``). Handed to pandas label slicing
        # verbatim, an ambiguous bound would be silently INTERPRETED and an unparseable one would
        # escape as an uncaught exception (exit 4) instead of a DSL refusal (exit 3).
        bounds: dict[str, pd.Timestamp] = {}
        for field in ("start", "end"):
            raw = getattr(self, field)
            if raw is None:
                continue
            if not raw.strip():
                raise ValueError(f"data.{field} must be a non-empty ISO-8601 timestamp string")
            try:
                bounds[field] = parse_timestamp(raw)
            except ValueError as exc:
                raise ValueError(f"data.{field}={raw!r} {exc}") from exc
        if len(bounds) == 2 and bounds["start"] >= bounds["end"]:
            raise ValueError(
                f"data.start ({self.start!r}) must be strictly before data.end ({self.end!r})"
            )
        return self

    def feed_keys(self) -> dict[str, list[str]]:
        """{feed name → the data key(s) that answer it}. A per-target feed derives one key per
        target (``<feed>@<target>``, in target-declaration order); a shared feed answers to its own
        name. Per-target cover is by construction here — there is no mapping to check against the
        targets, because the keys ARE derived from them."""
        return {
            name: ([f"{name}@{t}" for t in self.targets] if feed.per_target else [name])
            for name, feed in self.external.items()
        }


class Outcome(StrictModel):
    # WHAT a firing measures (the observation's outcome): ``series`` picks the measured series —
    # ``"target"``, or a declared external feed's name for that feed's forward evolution — and
    # ``kind`` the measurement algebra.

    series: str = "target"
    kind: Literal["pct", "log", "diff"] = "pct"


class EventStudyParams(StrictModel):
    # How every firing is measured (the guide's "EventStudyParams" says what each field means to a
    # caller). There is no exit condition, no fee/slippage model and no equity curve, and there is
    # no sampling parameter of any kind here: every declared parameter × horizon cell is measured
    # over the WHOLE index and reported independently, so the DSL cannot express a partition of the
    # data that some cells see and others do not.
    direction: Literal["longonly", "shortonly"] = "longonly"
    # A scalar or a list, never a shared-axis reference (``HorizonParam`` says why).
    horizon: HorizonParam = PField(default=1)
    features: dict[str, Series] | None = PField(default=None)
    benchmark: Literal["market", "cross_mean"] | None = None
    # Non-optional with a default factory, so the field has ONE canonical spelling per meaning:
    # omitted and ``{}`` both validate to the defaults-filled object and hash identically, and an
    # explicit ``null`` refuses (it would be a second spelling of the same default, splitting one
    # thesis into two identities).
    outcome: Outcome = PField(default_factory=Outcome)

    @model_validator(mode="after")
    def _check_features_scalar(self) -> EventStudyParams:
        for name, node in (self.features or {}).items():
            if series_has_sweep(node):
                raise ValueError(
                    f"feature {name!r} must use scalar params (no list sweeps and no "
                    f'{{"axis": …}} references); features are grouping variables for '
                    f"conditional analysis, not swept result axes"
                )
        return self

    @model_validator(mode="after")
    def _check_feature_names(self) -> EventStudyParams:
        # A name colliding with the observations frame's own columns refuses here
        # (``RESERVED_FEATURE_NAMES`` says why): the runner cannot catch it, since by the time it
        # sees the name the collision has already happened. An EMPTY dict is refused rather than
        # aliased: ``{}`` behaves exactly like the omitted field (the built-in snapshots), so
        # admitting it would give one meaning two identities.
        if self.features is not None and not self.features:
            raise ValueError(
                "params.features, when given, must be non-empty — omit the field entirely for "
                "the default momentum/volatility snapshots"
            )
        for name in self.features or {}:
            if not name.strip():
                raise ValueError("feature names must be non-empty strings")
            if name in RESERVED_FEATURE_NAMES:
                raise ValueError(
                    f"feature name {name!r} collides with a reserved result column "
                    f"(the observations frame's own columns plus 'target'/'horizon'); rename the "
                    f"feature. Reserved: {sorted(RESERVED_FEATURE_NAMES)}"
                )
        return self


class Thesis(StrictModel):
    # An observer-native event-study thesis: ``entry`` is the firing condition, and there is no exit
    # condition (``EventStudyParams``).
    name: str
    description: str | None = None
    # How the targets relate (the guide's "Target modes"). ``conjunction`` (the default): the
    # targets are ONE JOINT CLAIM. ``basket`` declares the targets ONE cross-section per bar: the
    # cross nodes and ``benchmark: "cross_mean"`` become legal. The default is the only legal value
    # below 2 targets (a basket of one is degenerate).
    target_mode: Literal["conjunction", "basket"] = "conjunction"
    data: DataSpec
    # SHARED sweep axes, read via ``{"axis": "N"}`` (``nodes.AxisRef``). Omit the field when nothing
    # is shared (an empty dict refuses, like ``params.features``).
    axes: dict[str, AxisValues] | None = None
    entry: Condition
    params: EventStudyParams = PField(default_factory=EventStudyParams)

    @model_validator(mode="after")
    def _check_external_feeds_declared(self) -> Thesis:
        used = set(iter_external_names(self.entry))
        for node in (self.params.features or {}).values():
            used |= set(series_external_names(node))
        missing = sorted(used - self.data.external.keys())
        if missing:
            raise ValueError(
                f"conditions reference external feed(s) {missing} not declared in "
                f"data.external (declared: {sorted(self.data.external)})"
            )
        # The converse refuses too: a declared feed nothing reads still demands a file at
        # invocation, is loaded, digested and stamped into the identity — moving the dsl_hash
        # without changing the measurement. ``outcome.series`` counts as a use only when it names
        # a DECLARED feed: the spelling "target" always means the target itself, never a feed
        # that happens to carry that name.
        outcome_series = self.params.outcome.series
        if outcome_series != "target" and outcome_series in self.data.external:
            used.add(outcome_series)
        unused = sorted(self.data.external.keys() - used)
        if unused:
            raise ValueError(
                f"external feed(s) {unused} are declared in data.external but never referenced "
                f"by the entry condition, params.features, or params.outcome.series — remove the "
                f"declaration or reference the feed"
            )
        return self

    def data_keys(self) -> list[str]:
        """Every logical data key this thesis needs a CSV for, in resolution order: each target,
        then each external feed (its own name, or ``<feed>@<target>`` per target when the feed is
        per-target), then ``benchmark`` when ``params.benchmark`` asks for a market source.

        This list IS the run's request: ``seikan run --data KEY=PATH`` must answer it exactly."""
        keys = list(self.data.targets)
        for derived in self.data.feed_keys().values():
            keys.extend(derived)
        if self.params.benchmark == "market":
            keys.append(BENCHMARK_KEY)
        return keys

    @model_validator(mode="after")
    def _check_target_mode(self) -> Thesis:
        # basket pools the targets into ONE cross-section per bar, so it needs a cross-section to
        # pool. The converse is NOT required: a basket thesis need not carry a cross node — the mode
        # alone changes the statistical read (pooled per-cell block, pooled floors), so declaring it
        # over plain per-target conditions is meaningful.
        if self.target_mode == "basket" and len(self.data.targets) < 2:
            raise ValueError(
                f"target_mode='basket' requires >= 2 targets (data.targets); got "
                f"{len(self.data.targets)} — a basket of one is degenerate; use "
                f"target_mode='conjunction'"
            )
        return self

    @model_validator(mode="after")
    def _check_cross_nodes_mode(self) -> Thesis:
        # A cross-sectional transform ranks/demeans/aggregates ACROSS targets at each bar — exactly
        # the coupling conjunction declares the targets do NOT have — so cross nodes require
        # target_mode='basket' (which _check_target_mode already holds to >= 2 targets) and a
        # satisfiable min_valid. Features are scanned too: a cross-sectional feature snapshot
        # couples the targets the same way an entry operand does. The walk crosses into embedded
        # conditions, so a cross node nested inside another's ``where``/``group`` is found and held
        # to the same mode and floor.
        series_iter = list(iter_condition_series(self.entry))
        series_iter.extend((self.params.features or {}).values())
        cross_nodes = [n for s in series_iter for n in series_cross_nodes(s)]
        if not cross_nodes:
            return self
        if self.target_mode != "basket":
            kinds = sorted({n.type for n in cross_nodes})
            raise ValueError(
                f"cross-sectional node(s) {kinds} require target_mode='basket' — conjunction "
                "declares the targets one joint claim, each measured on its own, and forms no "
                "cross-target "
                "statistic; declare target_mode='basket' to rank within the group"
            )
        n_targets = len(self.data.targets)
        for node in cross_nodes:
            if node.min_valid > n_targets:
                raise ValueError(
                    f"cross-sectional node {node.type!r} has min_valid={node.min_valid} but only "
                    f"{n_targets} targets are declared; it could never be defined"
                )
        return self

    @model_validator(mode="after")
    def _check_outcome_consistency(self) -> Thesis:
        outcome = self.params.outcome
        if outcome.series != "target" and outcome.series not in self.data.external:
            raise ValueError(
                f"params.outcome.series {outcome.series!r} is not a declared external feed "
                f"(declared: {sorted(self.data.external)}); use 'target' or declare the feed in "
                f"data.external"
            )
        if self.params.benchmark == "market" and outcome.kind == "diff":
            raise ValueError(
                "params.benchmark='market' cannot be combined with outcome kind 'diff': a diff "
                "outcome is in the target's own LEVEL units (bp, index points, ratio turns) and "
                "subtracting a benchmark RETURN from it is incommensurable by construction; "
                "drop the benchmark or use outcome kind 'pct'/'log'"
            )
        if self.target_mode == "basket" and outcome.kind == "diff":
            raise ValueError(
                "target_mode='basket' cannot be combined with outcome kind 'diff': the pooled "
                "cross-target statistics average returns across members, which needs a common "
                "unit the engine cannot certify for level changes (bp, index points, ratio "
                "turns); pct/log are scale-free — use one of those or target_mode='conjunction'"
            )
        return self

    @model_validator(mode="after")
    def _check_benchmark_consistency(self) -> Thesis:
        # ``params.benchmark='market'`` needs no matching source FIELD to agree with: it simply
        # adds the reserved ``benchmark`` key to ``data_keys()``, and an invocation that does not
        # answer that key is refused at resolution. There is no stale-source refusal ("declared
        # but unused") to make either — an unused declaration is not expressible.
        if self.params.benchmark == "cross_mean" and self.target_mode != "basket":
            raise ValueError(
                "params.benchmark='cross_mean' requires target_mode='basket': it demeans each "
                "member's forward return by the basket mean, coupling the targets in the "
                "OUTCOME exactly as cross nodes couple them in the entry condition — which "
                "conjunction "
                "forbids"
            )
        return self

    @model_validator(mode="after")
    def _check_shared_axes(self) -> Thesis:
        # Defined BEFORE ``_check_declared_grid`` / ``_check_sweep_axis_names``: after-validators
        # run in definition order, and both of those fold the shared axes this one certifies.
        axes = self.axes
        if axes is not None and not axes:
            raise ValueError(
                "axes, when given, must be non-empty — omit the field entirely when no "
                "parameter is shared"
            )
        for name in axes or {}:
            if not name or name != name.strip():
                raise ValueError(
                    f"shared axis name {name!r} must be a non-empty string with no surrounding "
                    "whitespace — it labels a result column"
                )
        # Every reference must name a declared axis (the scan refuses otherwise, naming the
        # site and the declared set).
        sites = iter_sweep_sites(self.entry, axes)
        referenced = {site.axis for site in sites if site.shared}
        unreferenced = sorted((axes or {}).keys() - referenced)
        if unreferenced:
            raise ValueError(
                f"shared axis(es) {unreferenced} are declared under 'axes' but never referenced "
                f'by the entry condition ({{"axis": "<name>"}}) — an unreferenced axis moves '
                "the dsl_hash without changing the measurement; remove it or reference it"
            )
        # Type-fit by SHALLOW re-validation, per shared site, per axis value: re-runs the field
        # constraint (the bar-count ceiling and the EW alpha floor included, so an axis value no
        # kernel can take refuses here exactly as the same literal would in the param itself) AND
        # the node's own model validators (so ``rolling``'s min_count floor is checked against every
        # value) while reusing the child instances by identity. Cost O(ref sites × axis length),
        # bounded by the search cap.
        for site in sites:
            if not site.shared:
                continue
            for value in site.values:
                try:
                    fitted = type(site.node).model_validate({**dict(site.node), site.param: value})
                except ValidationError as exc:
                    first = exc.errors()[0]
                    raise ValueError(
                        f"shared axis {site.axis!r} value {value!r} does not fit "
                        f"{site.kind}.{site.param}: {first['msg']}"
                    ) from None
                # The param holds what the kernel executes: an int axis value read by a float param
                # is a double, and one past 2**53 can round — so the cell reported as one value
                # would measure another, and two cells one threshold.
                executed = getattr(fitted, site.param)
                if executed != value:
                    raise ValueError(
                        f"shared axis {site.axis!r} value {value!r} is not exactly "
                        f"representable by {site.kind}.{site.param}, which would execute "
                        f"{executed!r} — declare a value the param holds exactly"
                    )
        return self

    @model_validator(mode="after")
    def _check_declared_grid(self) -> Thesis:
        # The checklist's search cap is structural: a declared grid above it leaves the search cap
        # unmet in EVERY cell under any legal thresholds (`checklist.thresholds` admits no looser
        # ceiling), so the engine owes it no report. Enforcing it here — before a single CSV is read
        # — makes that refusal cost nothing, where otherwise the runner prices the entire grid first
        # (rotation nulls and per-cell panels over every combo × horizon × target).
        size = declared_grid_size(self.entry, self.params.horizon, self.axes)
        if size > MAX_DECLARED_GRID:
            raise ValueError(
                f"declared grid is {size} (swept entry params × horizons) but the "
                f"sealed search cap is {MAX_DECLARED_GRID} — a grid this wide leaves the search "
                "cap unmet in every cell under any legal thresholds; narrow the sweep"
            )
        return self

    @model_validator(mode="after")
    def _check_sweep_axis_names(self) -> Thesis:
        # A reserved (``RESERVED_AXIS_NAMES``), duplicate or observation/feature-column axis name
        # would silently overwrite a result column or miscount the grid; the names checked are the
        # ones the engine assigns. Shared axes are in the folded list under their declared names
        # (once each), so the scans below cover them too.
        names = iter_sweep_axis_names(self.entry, self.axes)
        seen: set[str] = set()
        for axis in names:
            if axis in RESERVED_AXIS_NAMES:
                raise ValueError(
                    f"sweep axis name {axis!r} is reserved (the engine names the target and "
                    "horizon "
                    f"axes itself); rename the swept constant's 'name' or the shared axis"
                )
            if axis in seen:
                raise ValueError(
                    f"duplicate sweep axis name {axis!r}; each swept constant 'name' and shared "
                    f"axis must be unique and must not collide with a transform axis (e.g. "
                    f"'ema_window')"
                )
            seen.add(axis)
        features = (
            set(self.params.features)
            if self.params.features is not None
            else set(DEFAULT_FEATURE_NAMES)
        )
        collisions = sorted(seen & (set(OBSERVATION_COLUMNS) | features))
        if collisions:
            raise ValueError(
                f"sweep axis name(s) {collisions} collide with reserved observation/feature "
                "columns (the observations frame's own columns plus the feature snapshots); "
                "rename the swept constant's 'name' or the shared axis"
            )
        return self

    @model_validator(mode="after")
    def _check_series_nesting_depth(self) -> Thesis:
        # No root may nest deeper than ``MAX_SERIES_NESTING`` (``series_depth`` says what counts as
        # a level). The roots are the entry's threshold operands, embedded ones included
        # (``iter_condition_series``), and each feature with the operands of the conditions it
        # embeds (``iter_series_depth_roots``).
        tail = (
            f"the maximum is {MAX_SERIES_NESTING} (each transform counts one level; "
            "binary_op/unary_op/shift/mask are free; a condition embedded in an event node is "
            "checked as its own root). Flatten or split the expression."
        )
        for series in iter_condition_series(self.entry):
            depth = series_depth(series)
            if depth > MAX_SERIES_NESTING:
                raise ValueError(
                    f"series {series.type!r} nests {depth} operator levels deep; {tail}"
                )
        for name, node in (self.params.features or {}).items():
            for root in iter_series_depth_roots(node):
                depth = series_depth(root)
                if depth > MAX_SERIES_NESTING:
                    raise ValueError(
                        f"feature {name!r} series {root.type!r} nests {depth} operator levels "
                        f"deep; {tail}"
                    )
        return self
