"""Vectorized builder parity + parameter-sweep tests.

``build_series``/``build_condition`` (value component) must reproduce an independent reference
oracle (``_ref_series``/``_ref_cond``) built on the frozen reference kernels.
``iter_sweep_axes``/``iter_param_assignments`` expand the param grid. There is no
technical-indicator family (no RSI/ROC/ATR/ADX/OBV/VWAP/Rank) and no dedicated ``CrossCondition``
state machine: ``Change``
spells the percent, log and diff readings of one series in a single node, and the crossover recipe
is ``first_true(threshold(fast, ">", slow))``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from seikan.data.market_data import MarketData
from seikan.dsl.schema import (
    EMA,
    AndCondition,
    BarsSinceEvent,
    BarsSinceExtremum,
    BinaryOp,
    Calendar,
    Change,
    Constant,
    CrossAgg,
    CrossDemean,
    CrossRank,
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
    Shift,
    ThresholdCondition,
    UnaryOp,
    ZScore,
    iter_param_assignments,
    iter_sweep_axes,
)
from seikan.evaluation import vectorize as vz

from . import _reference_kernels as ref

_OPS = {
    "<": np.less,
    "<=": np.less_equal,
    ">": np.greater,
    ">=": np.greater_equal,
    "==": np.equal,
    "!=": np.not_equal,
}


@pytest.fixture()
def ohlcv() -> pd.DataFrame:
    rng = np.random.RandomState(0)
    idx = pd.date_range("2020-01-01", periods=300, freq="1D")
    close = pd.Series(100 + rng.randn(len(idx)).cumsum(), index=idx)
    return pd.DataFrame(
        {
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.randint(1_000, 10_000, len(idx)).astype(float),
        },
        index=idx,
    )


def _md(df: pd.DataFrame, externals=(), natives=None) -> MarketData:
    """Single-target MarketData from a fixture DataFrame (``_ext_<name>`` columns become feeds;
    ``natives`` — ``{feed: Series on its own timestamps}`` — become the retained native prints)."""

    def frame(col):
        return pd.DataFrame({"t": df[col]})

    ext = {name: df[f"_ext_{name}"] for name in externals}
    return MarketData(
        close=frame("close"),
        open=frame("open"),
        high=frame("high"),
        low=frame("low"),
        volume=frame("volume") if "volume" in df else None,
        externals=ext,
        targets=["t"],
        externals_native=dict(natives) if natives else None,
    )


def _c(df, name):
    return df[name].to_numpy(dtype=float)


# ---- independent reference oracle -------------------------------------------
#
# ``_ref_series``/``_ref_cond`` are frozen, independently-authored implementations (not delegating
# to ``evaluation/kernels.py``) that the vectorized builder's output must reproduce exactly.
# ``_ref_init``/
# ``_ref_cond_init`` mirror the builder's warmup-latch semantics (``vectorize._latch``:
# once a value first turns finite, "initialized" stays true) so ``first_true`` — which fires on a
# false→true transition of the child's (value & init) firing mask — can be checked the same way
# ``build_condition`` computes it. Two warmup rules hold at EVERY condition node: a warming node
# has no truth value (``_ref_cond`` is masked by ``_ref_cond_init``), and whatever negates a
# condition — ``not``, ``mask`` — is initialized only where every condition under it is
# (``_ref_full``), since ``or`` initializes on ANY branch. A transform carrying state across
# bars has no value past a hole in its input (``_ref_dead``), whatever its NaN-skipping kernel
# would carry on.


def _ref_unary(arr: np.ndarray, op: str) -> np.ndarray:
    if op == "abs":
        out = np.abs(arr)
    elif op == "neg":
        out = -arr
    elif op == "sign":
        out = np.sign(arr)
    elif op == "log":
        ok = arr > 0.0
        out = np.where(ok, np.log(np.where(ok, arr, 1.0)), np.nan)
    elif op == "sqrt":
        ok = arr >= 0.0
        out = np.where(ok, np.sqrt(np.where(ok, arr, 0.0)), np.nan)
    else:
        raise ValueError(f"unknown unary op: {op!r}")
    return np.where(np.isfinite(out), out, np.nan)


def _ref_series(node, df) -> np.ndarray:
    out = _ref_series_raw(node, df)
    if _ref_stateful(node):
        out = np.where(_ref_dead(node, df), np.nan, out)
    return out


def _ref_stateful(node) -> bool:
    """The transforms whose value reads every input bar since the input's init: the EW
    recursions below decay 1 (at ``alpha = 1`` / ``window = 1`` the update is the input) and the
    expanding extrema (``window`` omitted)."""
    if node.type == "ema":
        return node.alpha != 1.0 and node.window != 1
    if node.type == "zscore":
        return node.mean_type == "ema"
    expanding = ("rolling_agg", "drawdown", "runup", "bars_since_extremum")
    return node.type in expanding and node.window is None


def _ref_dead(node, df) -> np.ndarray:
    """A stateful node's bars from its input's first post-init hole on."""
    hole = _ref_init(node.input, df) & np.isnan(_ref_series(node.input, df))
    return np.maximum.accumulate(hole.astype(np.int8)).astype(bool)


def _ref_series_raw(node, df) -> np.ndarray:
    t = node.type
    if t == "field":
        return _c(df, node.column)
    if t == "constant":
        return np.full(len(df), float(node.value))
    if t == "external":
        return _c(df, f"_ext_{node.name}")
    if t == "ema":
        src = _ref_series(node.input, df)
        if node.window is not None:
            return ref.ema(src, node.window)
        return ref.ema_alpha(src, node.alpha, _warmup_of(node.alpha))
    if t == "zscore":
        src = _ref_series(node.input, df)
        if node.mean_type == "sma":
            return ref.zscore_sma(src, node.window)
        if node.window is not None:
            return ref.zscore_ema(src, node.window)
        return ref.zscore_ema_alpha(src, node.alpha, _warmup_of(node.alpha))
    if t == "percentile":
        return ref.percentile(_ref_series(node.input, df), node.window)
    if t == "rolling_agg":
        src = _ref_series(node.input, df)
        if node.window is None:
            return ref.expanding(src, node.agg)
        if node.agg == "median":
            return ref.rolling_median(src, node.window)
        if node.agg == "mad":
            return ref.rolling_mad(src, node.window)
        return ref.rolling_agg(src, node.window, node.agg)
    if t == "drawdown":
        return ref.drawdown(_ref_series(node.input, df), node.window)
    if t == "runup":
        return ref.runup(_ref_series(node.input, df), node.window)
    if t == "bars_since_extremum":
        return ref.bars_since_extremum(_ref_series(node.input, df), node.extremum, node.window)
    if t == "change":
        return ref.change(_ref_series(node.input, df), node.periods, node.kind)
    if t == "shift":
        return ref.shift_ref(_ref_series(node.input, df), node.periods)
    if t == "unary_op":
        return _ref_unary(_ref_series(node.input, df), node.op)
    if t == "rolling_corr":
        return ref.rolling_corr_ref(
            _ref_series(node.left, df), _ref_series(node.right, df), node.window
        )
    if t == "binary_op":
        a, b = _ref_series(node.left, df), _ref_series(node.right, df)
        if node.op in ("min", "max"):
            pick_a = a <= b if node.op == "min" else a >= b
            return np.where(np.isnan(a) | np.isnan(b), np.nan, np.where(pick_a, a, b))
        fn = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}[node.op]
        with np.errstate(all="ignore"):
            out = fn(a, b)
        return np.where(np.isfinite(out), out, np.nan)  # every op sanitizes, like production
    if t == "mask":
        value, init, defined = _ref_cond_channels(node.condition, df)
        return ref.mask_values(value, init, defined, _ref_full(node.condition, df))
    if t in _EVENT_NODES:
        v, i, d = _ref_cond_channels(node.event, df)
        s_idx, _known = ref.latest_event(v & i & d, i, d)
        if t == "bars_since_event":
            return ref.bars_since_event(s_idx)
        if t == "event_value":
            return ref.event_value(_ref_series(node.input, df), s_idx)
        return ref.event_agg(v & i & d, i, d, _ref_series(node.input, df), node.agg)
    raise NotImplementedError(t)


_EVENT_NODES = ("bars_since_event", "event_value", "event_agg")


def _warmup_of(alpha: float) -> int:
    """The alpha form's warmup, spelled independently of ``kernels.ema_params``."""
    return max(1, math.ceil(round(2.0 / alpha - 1.0, 9)))


def _ref_cond_channels(node, df) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _ref_cond(node, df), _ref_cond_init(node, df), _ref_cond_defined(node, df)


#: Only always-finite leaves are unconditionally initialized: data leaves —
#: ``field``/``external`` — latch on their first finite value like every transform, so a LEADING
#: NaN is warmup and a later one is an in-data hole.
_LEAF_ALWAYS_INIT = ("constant", "calendar")


def _ref_init(node, df) -> np.ndarray:
    """Latch-based init mask matching ``vectorize._latch``: always-finite leaves are always
    initialized; every other Series node is initialized once (and forever after) its value first
    turns finite on a bar where every Series it is computed from is initialized. ``mask`` carries
    its condition's FULLY-initialized mask; an event node additionally latches where its latest
    event became unknown after warmup (a post-warmup hole in the event condition before the first
    event is a hole, not warmup), a snapshot only where its input is initialized too. A Series
    computed from others also initializes where every input is initialized and one of them has
    had no value since its init — that stretch is the input's hole, ledgered by its readers
    rather than absorbed as their warmup. A stateful node (:func:`_ref_stateful`) is NaN and
    initialized from its input's first post-init hole on (:func:`_ref_dead`)."""
    if node.type in _LEAF_ALWAYS_INIT:
        return np.ones(len(df), dtype=bool)
    if node.type == "mask":
        return _ref_full(node.condition, df)

    def lagged(a, lag, fill):
        return np.r_[np.full(min(lag, len(a)), fill), a][: len(a)]

    def ever(a):
        return np.maximum.accumulate(a.astype(np.int8)).astype(bool)

    values = _ref_series(node, df)
    live = ~np.isnan(values)
    lag = int(node.periods) if node.type in ("shift", "change") else 0
    all_init = np.ones(len(df), dtype=bool)
    pending = np.zeros(len(df), dtype=bool)
    for attr in ("input", "left", "right"):
        child = getattr(node, attr, None)
        if child is not None:
            child_init = _ref_init(child, df)
            child_seen = ever(~np.isnan(_ref_series(child, df)) & child_init)
            if lag:  # a lagged read needs the bar it reads initialized
                child_init = lagged(child_init, lag, False)
                child_seen = lagged(child_seen, lag, False)
            all_init = all_init & child_init
            pending = pending | (child_init & ~child_seen)
    latch = ever(live & all_init) | ever(all_init & pending)
    if _ref_stateful(node):
        latch |= _ref_dead(node, df)
    if node.type in _EVENT_NODES:
        v, i, d = _ref_cond_channels(node.event, df)
        _s, known = ref.latest_event(v & i & d, i, d)
        latch |= ever(i & ~known & all_init)
    return latch


def _ref_cond(node, df) -> np.ndarray:
    """The condition's value channel: the mechanical boolean, and False wherever the node itself
    is still warming (warmup contributes no truth value)."""
    return _ref_cond_raw(node, df) & _ref_cond_init(node, df)


def _ref_cond_raw(node, df) -> np.ndarray:
    t = node.type
    n = len(df)
    if t == "threshold":
        a, b = _ref_series(node.left, df), _ref_series(node.right, df)
        out = np.zeros(n, dtype=bool)
        mask = ~(np.isnan(a) | np.isnan(b))
        out[mask] = _OPS[node.op](a[mask], b[mask])
        return out
    if t == "and":
        return np.logical_and.reduce([_ref_cond(c, df) for c in node.conditions])
    if t == "or":
        return np.logical_or.reduce([_ref_cond(c, df) for c in node.conditions])
    if t == "not":
        return ~_ref_cond(node.condition, df)
    if t == "rolling":
        inner = _ref_cond(node.condition, df)
        return (
            ref.rolling_all(inner, node.window)
            if node.agg == "all"
            else ref.rolling_any(inner, node.window)
        )
    if t == "first_true":
        val = _ref_cond(node.condition, df)
        init = _ref_cond_init(node.condition, df)
        defined = _ref_cond_defined(node.condition, df)
        return ref.first_true(val, init, defined, int(node.cooldown))[0]
    if t == "lag":
        return ref.lag_channels(*_ref_cond_channels(node.condition, df), int(node.periods))[0]
    raise NotImplementedError(t)


def _ref_cond_init(node, df) -> np.ndarray:
    t = node.type
    if t == "threshold":
        return _ref_init(node.left, df) & _ref_init(node.right, df)
    if t == "and":
        return np.logical_and.reduce([_ref_cond_init(c, df) for c in node.conditions])
    if t == "or":
        return np.logical_or.reduce([_ref_cond_init(c, df) for c in node.conditions])
    if t == "not":
        return _ref_full(node.condition, df)
    if t == "rolling":
        inner_init = _ref_cond_init(node.condition, df)
        return ref.rolling_all(inner_init, node.window)
    if t == "first_true":
        return _ref_cond_init(node.condition, df)
    if t == "lag":
        return ref.lag_channels(*_ref_cond_channels(node.condition, df), int(node.periods))[1]
    raise NotImplementedError(t)


def _ref_operand_full(series, df) -> np.ndarray:
    """Where every condition embedded in a Series tree (``mask``'s condition, an event node's
    event) is fully initialized AT EVERY BAR THE TREE READS IT ON: a ``shift``/``change`` reads its
    input ``periods`` bars back, a trailing window every bar of its window, a stateful transform
    (:func:`_ref_stateful`) every bar its input has had a value on, an
    ``event_value``/``event_agg`` its input from the event bar ``s(t)`` on (at ``t`` while the
    latest event is unknown) and its event through ``t``, every other node its children through the
    current bar."""
    t = series.type
    n = len(df)
    if t in ("shift", "change"):
        inner = _ref_operand_full(series.input, df)
        out = np.zeros(n, dtype=bool)
        k = int(series.periods)
        if k < n:
            out[k:] = inner[: n - k]
        return out
    out = np.ones(n, dtype=bool)
    if t == "mask":
        out = out & _ref_full(series.condition, df)
    if t in _EVENT_NODES:
        out = out & _ref_full(series.event, df)
    if t in ("event_value", "event_agg"):
        v, i, d = _ref_cond_channels(series.event, df)
        s_idx, _known = ref.latest_event(v & i & d, i, d)
        inner = _ref_operand_full(series.input, df)
        return out & np.array([inner[s] if s >= 0 else inner[j] for j, s in enumerate(s_idx)])
    for attr in ("input", "left", "right"):
        child = getattr(series, attr, None)
        if child is not None:
            out = out & _ref_operand_full(child, df)
    if _ref_stateful(series):
        seen = ~np.isnan(_ref_series(series.input, df))
        held = True
        for j in range(n):
            held = held and (out[j] or not seen[j])
            out[j] = out[j] and held
        return out
    if t in _REF_TRAILING:
        return ref.rolling_all(out, int(series.window))
    return out


#: The transforms that read their inputs over a trailing ``window`` wherever they hold no state.
_REF_TRAILING = (
    "zscore",
    "percentile",
    "rolling_agg",
    "drawdown",
    "runup",
    "bars_since_extremum",
    "rolling_corr",
)


def _ref_full(node, df) -> np.ndarray:
    """Where EVERY condition under ``node`` is initialized: each threshold's own init and the full
    mask of every condition embedded in its operands, read on the bars the operands read it
    (:func:`_ref_operand_full`), AND-ed across ``and``/``or`` (whatever the connective's own
    init), passed through ``not``/``first_true``, and carried through ``rolling`` windows /
    ``lag`` shifts like each node's own init."""
    t = node.type
    if t == "threshold":
        return (
            _ref_cond_init(node, df)
            & _ref_operand_full(node.left, df)
            & _ref_operand_full(node.right, df)
        )
    if t in ("and", "or"):
        return np.logical_and.reduce([_ref_full(c, df) for c in node.conditions])
    if t in ("not", "first_true"):
        return _ref_full(node.condition, df)
    if t == "rolling":
        return ref.rolling_all(_ref_full(node.condition, df), node.window)
    if t == "lag":
        full = _ref_full(node.condition, df)
        out = np.zeros_like(full)
        k = int(node.periods)
        if k < len(full):
            out[k:] = full[: len(full) - k]
        return out
    raise NotImplementedError(t)


def _ref_cond_defined(node, df) -> np.ndarray:
    """Kleene definedness, independently authored against ``vectorize``'s spec:
    a comparison is decided where both operands are finite, ``and``/``or`` recover a decision
    from a decisive child (F∧U=F, T∨U=T), ``not`` passes through, ``rolling`` needs the whole
    window decided, ``first_true`` is decided where every completion of its child's holes agrees
    (``ref.first_true``) — and warmup is vacuously defined at every node."""
    t = node.type
    init = _ref_cond_init(node, df)
    if t == "threshold":
        a, b = _ref_series(node.left, df), _ref_series(node.right, df)
        out = ~(np.isnan(a) | np.isnan(b))
    elif t in ("and", "or"):
        vals = [_ref_cond(c, df) for c in node.conditions]
        defs = [_ref_cond_defined(c, df) for c in node.conditions]
        decisive = [d & (v if t == "or" else ~v) for d, v in zip(defs, vals, strict=True)]
        out = np.logical_and.reduce(defs) | np.logical_or.reduce(decisive)
    elif t == "not":
        out = _ref_cond_defined(node.condition, df)
    elif t == "rolling":
        out = ref.rolling_all(_ref_cond_defined(node.condition, df), node.window)
    elif t == "first_true":
        val = _ref_cond(node.condition, df)
        inner_init = _ref_cond_init(node.condition, df)
        inner_def = _ref_cond_defined(node.condition, df)
        out = ref.first_true(val, inner_init, inner_def, int(node.cooldown))[1]
    elif t == "lag":
        out = ref.lag_channels(*_ref_cond_channels(node.condition, df), int(node.periods))[2]
    else:
        raise NotImplementedError(t)
    return out | ~init


def _series_val(node, df, externals=()):
    return vz.build_series(node, _md(df, externals))[0]["t"].to_numpy(dtype=float)


def _cond_val(node, df, externals=()):
    return vz.build_condition(node, _md(df, externals))[0][:, 0]


def _assert_series(node, df, **kw):
    np.testing.assert_allclose(
        _series_val(node, df, **kw), _ref_series(node, df), rtol=1e-9, atol=1e-9, equal_nan=True
    )


def _assert_cond(node, df, **kw):
    got = [channel[:, 0] for channel in vz.build_condition(node, _md(df, **kw))]
    for name, g, w in zip(
        ("value", "init", "defined"), got, _ref_cond_channels(node, df), strict=True
    ):
        np.testing.assert_array_equal(g, w, err_msg=name)


# ---- series parity ---------------------------------------------------------


def test_field_and_constant(ohlcv):
    _assert_series(Field(column="close"), ohlcv)
    _assert_series(Constant(value=42.0), ohlcv)


def test_ema_field_parity(ohlcv):
    _assert_series(EMA(input=Field(column="close"), window=10), ohlcv)
    _assert_series(EMA(input=Field(column="volume"), window=10), ohlcv)


def test_rolling_agg_trailing_and_expanding_parity(ohlcv):
    _assert_series(RollingAgg(input=Field(column="close"), window=15, agg="mean"), ohlcv)
    _assert_series(RollingAgg(input=Field(column="close"), window=15, agg="std"), ohlcv)
    _assert_series(RollingAgg(input=Field(column="close"), window=None, agg="max"), ohlcv)
    _assert_series(RollingAgg(input=Field(column="close"), window=None, agg="min"), ohlcv)


def test_drawdown_runup_bars_since_extremum_parity(ohlcv):
    _assert_series(Drawdown(window=20), ohlcv)
    _assert_series(Drawdown(window=None), ohlcv)
    _assert_series(Runup(window=20), ohlcv)
    _assert_series(Runup(window=None), ohlcv)
    _assert_series(BarsSinceExtremum(extremum="max", window=20), ohlcv)
    _assert_series(BarsSinceExtremum(extremum="min", window=None), ohlcv)


def test_change_pct_log_diff_parity(ohlcv):
    for kind in ("pct", "log", "diff"):
        _assert_series(Change(input=Field(column="close"), periods=5, kind=kind), ohlcv)


def test_drawdown_input_matches_close_reading_default(ohlcv):
    # Drawdown(input unset) must be bit-identical to the explicit close-reading form (input fills
    # to close) — the "default-input-close" short form, which Drawdown is the node that offers.
    default = _series_val(Drawdown(window=20), ohlcv)
    general = _series_val(Drawdown(window=20, input=Field(column="close")), ohlcv)
    np.testing.assert_array_equal(general, default)


# ---- transforms over an external feed --------------------------------------


@pytest.fixture()
def ohlcv_ext(ohlcv) -> pd.DataFrame:
    df = ohlcv.copy()
    df["_ext_rate"] = np.random.RandomState(11).randn(len(df)).cumsum()
    return df


@pytest.mark.parametrize("mt", ["sma", "ema"])
def test_zscore_external(ohlcv_ext, mt):
    _assert_series(
        ZScore(input=External(name="rate"), window=20, mean_type=mt), ohlcv_ext, externals={"rate"}
    )


def test_percentile_external(ohlcv_ext):
    _assert_series(
        Percentile(input=External(name="rate"), window=30), ohlcv_ext, externals={"rate"}
    )


def test_ema_external_parity(ohlcv_ext):
    _assert_series(EMA(input=External(name="rate"), window=15), ohlcv_ext, externals={"rate"})


def test_change_external_parity(ohlcv):
    df = ohlcv.copy()
    df["_ext_px"] = np.cumsum(np.abs(np.random.RandomState(7).randn(len(df)))) + 100.0
    _assert_series(Change(input=External(name="px"), periods=5, kind="pct"), df, externals={"px"})
    _assert_series(Change(input=External(name="px"), periods=1, kind="log"), df, externals={"px"})
    _assert_series(Change(input=External(name="px"), periods=3, kind="diff"), df, externals={"px"})


# ---- nested inputs / binary_op (bounded pipelining) ------------------------


def test_ema_over_change_parity(ohlcv):
    # EMA of change (depth 2): a transform applied to another transform's output.
    _assert_series(
        EMA(input=Change(input=Field(column="close"), periods=1, kind="pct"), window=10), ohlcv
    )


def test_transform_over_transform_parity(ohlcv):
    # ZScore of change: transform applied to another transform's output (depth 2) matches the
    # oracle.
    _assert_series(
        ZScore(
            input=Change(input=Field(column="close"), periods=10, kind="pct"),
            window=20,
            mean_type="sma",
        ),
        ohlcv,
    )


def test_binary_op_parity(ohlcv):
    _assert_series(BinaryOp(left=Field(column="close"), right=Constant(value=2.0), op="*"), ohlcv)
    _assert_series(BinaryOp(left=Field(column="high"), right=Field(column="low"), op="-"), ohlcv)
    for op in ("min", "max"):
        _assert_series(
            BinaryOp(
                left=Field(column="close"), right=EMA(input=Field(column="open"), window=5), op=op
            ),
            ohlcv,
        )
    _assert_series(
        BinaryOp(
            left=Change(input=Field(column="close"), periods=10, kind="pct"),
            right=Constant(value=100.0),
            op="/",
        ),
        ohlcv,
    )


def test_binary_op_division_by_zero_is_nan(ohlcv):
    df = ohlcv.copy()
    den = np.ones(len(df))
    den[:10] = 0.0
    df["_ext_den"] = den
    df["_ext_num"] = np.arange(1.0, len(df) + 1.0)
    node = BinaryOp(left=External(name="num"), right=External(name="den"), op="/")
    _assert_series(node, df, externals={"num", "den"})
    out = _series_val(node, df, externals={"num", "den"})
    assert np.isnan(out[:10]).all() and np.isfinite(out[10:]).all()


def test_binary_op_min_max_return_one_operand_exactly(ohlcv):
    # (a + b - |a - b|) / 2 rounds twice: it reads min(0.1, 0.2) above 0.1 and min(1, 1e-20) and
    # min(1e16, 1) as 0. The ops return the operand itself, NaN where either side is.
    df = ohlcv.iloc[:6].copy()
    df["_ext_a"] = [0.1, 1.0, 1e16, np.nan, 2.0, -0.5]
    df["_ext_b"] = [0.2, 1e-20, 1.0, 3.0, np.nan, -0.25]
    a, b = External(name="a"), External(name="b")
    ext = {"a", "b"}
    lo = _series_val(BinaryOp(left=a, right=b, op="min"), df, externals=ext)
    hi = _series_val(BinaryOp(left=a, right=b, op="max"), df, externals=ext)
    np.testing.assert_array_equal(lo, [0.1, 1e-20, 1.0, np.nan, np.nan, -0.5])
    np.testing.assert_array_equal(hi, [0.2, 1.0, 1e16, np.nan, np.nan, -0.25])
    above = ThresholdCondition(left=BinaryOp(left=a, right=b, op="min"), op=">", right=a)
    assert not _cond_val(above, df, externals=ext).any()


def test_binary_op_min_latches_like_subtraction(ohlcv):
    # the derived latch is the op table's, whatever the op: a warming operand keeps min warming,
    # a later hole on either side leaves it initialized and NaN
    df = ohlcv.copy()
    feed = np.arange(len(df), dtype=float)
    feed[:7] = np.nan
    feed[40:45] = np.nan
    df["_ext_f"] = feed
    md = _md(df, externals=("f",))
    close, f = Field(column="close"), External(name="f")
    lo_value, lo_init = vz.build_series(BinaryOp(left=close, right=f, op="min"), md)
    _, sub_init = vz.build_series(BinaryOp(left=close, right=f, op="-"), md)
    pd.testing.assert_frame_equal(lo_init, sub_init)
    assert np.isnan(lo_value["t"].to_numpy()[np.isnan(feed)]).all()


def test_unary_abs_of_change_parity(ohlcv):
    _assert_series(
        UnaryOp(input=Change(input=Field(column="close"), periods=1, kind="pct"), op="abs"), ohlcv
    )


# ---- condition parity ------------------------------------------------------


def test_threshold_external(ohlcv_ext):
    _assert_cond(
        ThresholdCondition(
            left=ZScore(input=External(name="rate"), window=20, mean_type="sma"),
            op="<",
            right=Constant(value=-1.0),
        ),
        ohlcv_ext,
        externals={"rate"},
    )


def test_first_true_cross_recipe_matches_reference(ohlcv_ext):
    # There is no dedicated CrossCondition state machine; the crossover recipe is
    # first_true(threshold(fast, ">", slow)) — fires only on the false→true transition, not every
    # bar the threshold holds.
    fast = ZScore(input=External(name="rate"), window=20, mean_type="sma")
    inner = ThresholdCondition(left=fast, op=">", right=Constant(value=0.0))
    _assert_cond(FirstTrueCondition(condition=inner), ohlcv_ext, externals={"rate"})


@pytest.mark.parametrize("cooldown", [0, 3])
def test_first_true_cooldown_matches_reference(ohlcv_ext, cooldown):
    fast = ZScore(input=External(name="rate"), window=20, mean_type="sma")
    inner = ThresholdCondition(left=fast, op="<", right=Constant(value=-0.5))
    _assert_cond(
        FirstTrueCondition(condition=inner, cooldown=cooldown), ohlcv_ext, externals={"rate"}
    )


def test_first_true_warmup_and_cooldown_semantics():
    # Direct unit-level check of the false→true latch's documented edge cases (independent of any
    # particular transform's warmup shape): a regime already true when the child warms up must not
    # phantom-fire, and a cooldown must suppress re-fires for exactly that many bars.
    from seikan.evaluation import kernels

    def _run(value, init, cooldown):
        defined = np.ones((value.shape[0], 1), dtype=bool)
        return kernels.first_true_apply(
            value.reshape(-1, 1), init.reshape(-1, 1), defined, cooldown
        )

    value = np.array([False, False, True, True, True])
    init = np.array([False, False, True, True, True])
    out, _ = _run(value, init, 0)
    assert not out.any()

    value2 = np.array([False, False, False, True, True, False, True])
    init2 = np.array([False, True, True, True, True, True, True])
    out2, _ = _run(value2, init2, 0)
    np.testing.assert_array_equal(out2.reshape(-1), [False, False, False, True, False, False, True])

    out3, _ = _run(value2, init2, 5)
    np.testing.assert_array_equal(
        out3.reshape(-1), [False, False, False, True, False, False, False]
    )


def test_and_or_not_rolling_mixed(ohlcv_ext):
    t1 = ThresholdCondition(
        left=ZScore(input=External(name="rate"), window=20, mean_type="sma"),
        op="<",
        right=Constant(value=0.0),
    )
    t2 = ThresholdCondition(left=Field(column="close"), op=">", right=Field(column="open"))
    kw = {"externals": {"rate"}}
    _assert_cond(AndCondition(conditions=[t1, t2]), ohlcv_ext, **kw)
    _assert_cond(OrCondition(conditions=[t1, t2]), ohlcv_ext, **kw)
    _assert_cond(NotCondition(condition=t1), ohlcv_ext, **kw)
    _assert_cond(RollingCondition(window=5, agg="all", condition=t1), ohlcv_ext, **kw)
    _assert_cond(RollingCondition(window=5, agg="any", condition=t2), ohlcv_ext, **kw)


# ---- per-md build memo (grid memoization) ----------------------------------


def test_build_memo_is_correctness_preserving(ohlcv):
    # A condition that references the same transform twice; the memo riding md must build the
    # sub-series once and return a result bit-identical to a full rebuild over a SECOND, freshly
    # constructed MarketData with a fresh memo (the memo only memoizes, never alters).
    ema = EMA(input=Field(column="close"), window=20)
    cond = AndCondition(
        conditions=[
            ThresholdCondition(left=ema, op=">", right=Field(column="open")),
            ThresholdCondition(left=ema, op=">", right=Field(column="low")),
        ]
    )
    md = _md(ohlcv)
    first = vz.firing_mask(cond, md).to_numpy()
    fresh = vz.firing_mask(cond, _md(ohlcv)).to_numpy()  # new md ⇒ new memo ⇒ full rebuild
    np.testing.assert_array_equal(first, fresh)
    # the shared EMA sub-series was memoized under its canonical node key (so the two thresholds
    # reuse it), and the root condition under its own
    assert ema.model_dump_json() in md.series_memo
    assert cond.model_dump_json() in md.condition_memo
    # a repeat build over the same md is a pure memo read
    np.testing.assert_array_equal(vz.firing_mask(cond, md).to_numpy(), first)


# ---- multi-target: each column matches its own 1D reference ----------------


def test_multi_target_columns_independent():
    rng = np.random.RandomState(0)
    idx = pd.date_range("2020-01-01", periods=120, freq="1D")
    a = pd.Series(100 + rng.randn(120).cumsum(), index=idx)
    b = pd.Series(50 + rng.randn(120).cumsum(), index=idx)

    def frame(sa, sb):
        return pd.DataFrame({"A": sa, "B": sb})

    md = MarketData(
        close=frame(a, b),
        open=frame(a, b),
        high=frame(a * 1.01, b * 1.01),
        low=frame(a * 0.99, b * 0.99),
        volume=None,
        externals={},
        targets=["A", "B"],
    )
    node = Change(input=Field(column="close"), periods=10, kind="pct")
    val = vz.build_series(node, md)[0]
    np.testing.assert_allclose(
        val["A"].to_numpy(), ref.change(a.to_numpy(), 10, "pct"), rtol=1e-9, equal_nan=True
    )
    np.testing.assert_allclose(
        val["B"].to_numpy(), ref.change(b.to_numpy(), 10, "pct"), rtol=1e-9, equal_nan=True
    )


# ---- per-target external feeds (DataFrame externals) ------------------------


def _md2(externals) -> tuple[MarketData, pd.Series, pd.Series]:
    rng = np.random.RandomState(0)
    idx = pd.date_range("2020-01-01", periods=120, freq="1D")
    a = pd.Series(100 + rng.randn(120).cumsum(), index=idx)
    b = pd.Series(50 + rng.randn(120).cumsum(), index=idx)

    def frame(sa, sb):
        return pd.DataFrame({"A": sa, "B": sb})

    md = MarketData(
        close=frame(a, b),
        open=frame(a, b),
        high=frame(a * 1.01, b * 1.01),
        low=frame(a * 0.99, b * 0.99),
        volume=None,
        externals=externals,
        targets=["A", "B"],
    )
    return md, a, b


def test_per_target_external_keeps_columns():
    rng = np.random.RandomState(5)
    idx = pd.date_range("2020-01-01", periods=120, freq="1D")
    fa = pd.Series(rng.randn(120).cumsum(), index=idx)
    fb = pd.Series(rng.randn(120).cumsum() + 10, index=idx)
    md, _, _ = _md2({"iv": pd.DataFrame({"A": fa, "B": fb})})

    val = vz.build_series(External(name="iv"), md)[0]
    np.testing.assert_allclose(val["A"].to_numpy(), fa.to_numpy())
    np.testing.assert_allclose(val["B"].to_numpy(), fb.to_numpy())


def test_per_target_transform_matches_per_column_reference():
    rng = np.random.RandomState(6)
    idx = pd.date_range("2020-01-01", periods=120, freq="1D")
    fa = pd.Series(rng.randn(120).cumsum(), index=idx)
    fb = pd.Series(rng.randn(120).cumsum() + 10, index=idx)
    md, _, _ = _md2({"iv": pd.DataFrame({"A": fa, "B": fb})})

    val = vz.build_series(ZScore(input=External(name="iv"), window=20, mean_type="sma"), md)[0]
    np.testing.assert_allclose(
        val["A"].to_numpy(), ref.zscore_sma(fa.to_numpy(), 20), rtol=1e-9, equal_nan=True
    )
    np.testing.assert_allclose(
        val["B"].to_numpy(), ref.zscore_sma(fb.to_numpy(), 20), rtol=1e-9, equal_nan=True
    )


def test_shared_series_equivalent_to_replicated_dataframe():
    rng = np.random.RandomState(7)
    idx = pd.date_range("2020-01-01", periods=120, freq="1D")
    feed = pd.Series(rng.randn(120).cumsum(), index=idx)
    md_series, _, _ = _md2({"f": feed})
    md_frame, _, _ = _md2({"f": pd.DataFrame({"A": feed, "B": feed})})

    node = Percentile(input=External(name="f"), window=15)
    v1 = vz.build_series(node, md_series)[0]
    v2 = vz.build_series(node, md_frame)[0]
    pd.testing.assert_frame_equal(v1, v2)


# ---- cross-sectional transforms (CrossRank / CrossDemean / CrossAgg) --------
#
# These operate ACROSS targets at each bar (axis=1) — the pandas row-wise rank/mean is the oracle.


def _md3() -> MarketData:
    rng = np.random.RandomState(11)
    idx = pd.date_range("2020-01-01", periods=120, freq="1D")
    cols = {name: pd.Series(100 + rng.randn(120).cumsum(), index=idx) for name in ("A", "B", "C")}

    def frame(scale=1.0):
        return pd.DataFrame({n: s * scale for n, s in cols.items()})

    return MarketData(
        close=frame(),
        open=frame(),
        high=frame(1.01),
        low=frame(0.99),
        volume=None,
        externals={},
        targets=["A", "B", "C"],
    )


def _row_rank_ref(frame: pd.DataFrame, min_valid: int = 2) -> pd.DataFrame:
    k = frame.notna().sum(axis=1).to_numpy()
    frac = (frame.rank(axis=1, method="average") - 1).div(np.maximum(k - 1, 1), axis=0)
    ok = frame.notna().to_numpy() & (k >= max(min_valid, 2))[:, None]
    return frac.where(ok)


def test_cross_rank_matches_row_rank_reference():
    md = _md3()
    val = vz.build_series(CrossRank(input=Field(column="close")), md)[0]
    pd.testing.assert_frame_equal(val, _row_rank_ref(md.close), check_names=False)


def test_cross_demean_matches_row_mean_reference():
    md = _md3()
    val = vz.build_series(CrossDemean(input=Field(column="close")), md)[0]
    want = md.close.sub(md.close.mean(axis=1), axis=0)
    pd.testing.assert_frame_equal(val, want, check_names=False)


def test_cross_demean_member_at_the_mean_never_reads_above_it():
    # Five per-target feeds whose every bar is [0, 1, 1, −1 − 2**-52, −1 + 2**-52] — the
    # cross-section sums to exactly 0, so the member at 0 sits AT its mean. Its exact deviation is
    # 0.0, and `x == 0 AND cross_demean(x) > 0` fires nowhere; demeaned about a rounded centre it
    # would read 2.2e-17 and fire on every bar.
    e = 2.0**-52
    idx = pd.date_range("2020-01-01", periods=40, freq="1D")
    members = dict(zip("ABCDE", [0.0, 1.0, 1.0, -1.0 - e, -1.0 + e], strict=True))
    feed = pd.DataFrame({t: np.full(40, v) for t, v in members.items()}, index=idx)
    px = pd.DataFrame({t: np.full(40, 100.0) for t in members}, index=idx)
    md = MarketData(
        close=px, open=px, high=px, low=px, volume=None, externals={"x": feed}, targets=[*members]
    )
    x = External(name="x")
    assert (vz.build_series(CrossDemean(input=x), md)[0]["A"] == 0.0).all()
    entry = AndCondition(
        conditions=[
            ThresholdCondition(left=x, op="==", right=Constant(value=0.0)),
            ThresholdCondition(left=CrossDemean(input=x), op=">", right=Constant(value=0.0)),
        ]
    )
    assert not vz.firing_mask(entry, md).to_numpy().any()


def test_cross_rank_of_warming_input_stays_warming():
    # zscore needs `window` bars per column; before that the cross-section has k < min_valid=3
    # finite columns, so the cross value is NaN and init stays unlatched — the condition cannot
    # fire.
    md = _md3()
    node = CrossRank(
        input=ZScore(input=Field(column="close"), window=20, mean_type="sma"), min_valid=3
    )
    value, init = vz.build_series(node, md)
    assert value.iloc[:19].isna().all().all()
    assert not init.iloc[:19].any().any()
    assert init.iloc[19:].all().all()  # all three columns z-score-finite from bar 19 on

    fired = vz.firing_mask(ThresholdCondition(left=node, op=">=", right=Constant(value=0.0)), md)
    assert not fired.iloc[:19].any().any()
    assert fired.iloc[19:].any().any()


def test_cross_rank_inner_sweep_registers_no_new_axis():
    entry = ThresholdCondition(
        left=CrossRank(input=Change(input=Field(column="close"), periods=[5, 10])),
        op="<=",
        right=Constant(value=0.34),
    )
    sweeps = iter_sweep_axes(entry)
    assert [name for name, _ in sweeps] == [
        "change_periods"
    ]  # the cross node adds no axis of its own
    combos = list(iter_param_assignments(entry))
    assert [c for c, _ in combos] == [{"change_periods": 5}, {"change_periods": 10}]
    for combo, scalar_entry in combos:
        assert scalar_entry.left.type == "cross_rank"
        assert scalar_entry.left.input.periods == combo["change_periods"]
        assert scalar_entry.left.min_valid == 2  # preserved through scalarization


def test_cross_agg_multi_target_breadth():
    idx = pd.date_range("2020-01-01", periods=4, freq="D")
    close = pd.DataFrame(
        {"a": [1, 2, 3, 4], "b": [2, 1, 3, 5], "c": [3, 3, 3, 3]}, index=idx, dtype=float
    )
    md = MarketData(
        close=close,
        open=close,
        high=close,
        low=close,
        volume=None,
        externals={},
        targets=["a", "b", "c"],
    )
    node = CrossAgg(input=Field(column="close"), agg="mean", min_valid=2)
    got = vz.build_series(node, md)[0].to_numpy()
    want = close.mean(axis=1).to_numpy().reshape(-1, 1).repeat(3, axis=1)
    np.testing.assert_allclose(got, want)


def test_cross_agg_init_waits_for_the_members_own_input():
    # The staggered-listing seam, at the unit level. CrossAgg broadcasts a finite aggregate into
    # EVERY column wherever k >= min_valid — including a column whose own series has not yet
    # produced a value — and that broadcast is the SANCTIONED value semantics (breadth is a property
    # of the cross-section, deliberately visible to a still-listing member). But the warmup latch
    # must NOT ride it: `_latch(arr)` alone would initialize the late column at bar 0 and let it
    # FIRE before its own data begins, so init is `_latch(arr) & _latch(x)` — it also waits for the
    # member's OWN input. Value and init deliberately disagree over the leading stretch.
    K = 15
    rng = np.random.RandomState(13)
    idx = pd.date_range("2020-01-01", periods=60, freq="1D")
    close = pd.DataFrame(
        {name: 100 + rng.randn(60).cumsum() for name in ("A", "B", "C")}, index=idx
    )
    close.iloc[:K, close.columns.get_loc("C")] = np.nan  # C lists K bars late
    md = MarketData(
        close=close,
        open=close,
        high=close,
        low=close,
        volume=None,
        externals={},
        targets=["A", "B", "C"],
    )
    value, init = vz.build_series(
        CrossAgg(input=Field(column="close"), agg="mean", min_valid=2), md
    )
    # VALUE: C sees the group's aggregate from bar 0 — A and B keep k = 2 >= min_valid, and the
    # broadcast is over the FINITE members (C absent until it lists, present after).
    k_early = close.iloc[:K][["A", "B"]].mean(axis=1).to_numpy()
    k_late = close.iloc[K:].mean(axis=1).to_numpy()
    np.testing.assert_allclose(value.iloc[:K]["C"].to_numpy(), k_early)
    np.testing.assert_allclose(value.iloc[K:]["C"].to_numpy(), k_late)
    # INIT: C stays un-initialized until its OWN first finite row, then latches — while its
    # siblings, whose own series exist from bar 0, are initialized throughout.
    assert not init.iloc[:K]["C"].any()
    assert init.iloc[K:]["C"].all()
    assert init[["A", "B"]].all().all()


def test_weighted_cross_mean_averages_both_aggregates_over_one_population():
    # The guide's weighted mean, cross_agg(x·w, mean) / cross_agg(w + 0·x, mean): each cross_agg
    # averages over its own entering members, so the denominator must enter exactly the members
    # whose product did — 0·x is NaN wherever x is. With the plain cross_agg(w, mean) a member
    # whose weight exists before its x does dilutes every sibling's reading.
    K = 5
    idx = pd.date_range("2020-01-01", periods=12, freq="1D")
    close = pd.DataFrame({"A": 10.0, "B": 20.0, "C": 30.0, "D": 40.0}, index=idx)
    close.iloc[:K, close.columns.get_loc("D")] = np.nan  # D's x starts K bars late
    w = pd.DataFrame({"A": 1.0, "B": 1.0, "C": 1.0, "D": 100.0}, index=idx)
    md = MarketData(
        close=close,
        open=close,
        high=close,
        low=close,
        volume=None,
        externals={"w": w},
        targets=["A", "B", "C", "D"],
    )
    x, wt = Field(column="close"), External(name="w")
    num = CrossAgg(input=BinaryOp(left=x, right=wt, op="*"), agg="mean")

    def ratio(denominator_input):
        den = CrossAgg(input=denominator_input, agg="mean")
        return vz.build_series(BinaryOp(left=num, right=den, op="/"), md)

    pinned, pinned_init = ratio(
        BinaryOp(left=wt, right=BinaryOp(left=Constant(value=0.0), right=x, op="*"), op="+")
    )
    plain, plain_init = ratio(wt)
    # warmup: A, B, C are live and read the weighted mean of 10/20/30 at unit weights
    assert (pinned.iloc[:K][["A", "B", "C"]] == 20.0).all().all()
    assert (plain.iloc[:K][["A", "B", "C"]] < 10.0).all().all()  # below every available x
    # once D lists, both populations are the four members
    assert (pinned.iloc[K:] == (60 + 4000) / 103).all().all()
    pd.testing.assert_frame_equal(pinned.iloc[K:], plain.iloc[K:])
    pd.testing.assert_frame_equal(pinned_init, plain_init)
    assert pinned_init[["A", "B", "C"]].all().all()
    assert not pinned_init.iloc[:K]["D"].any()


# ---- parameter sweeps ------------------------------------------------------


def test_sweep_axes_orders_and_names():
    # All sweeps live in the entry tree (there is no exit); an AndCondition walks left-to-right.
    entry = AndCondition(
        conditions=[
            ThresholdCondition(
                left=EMA(input=Field(column="close"), window=[10, 20]),
                op=">",
                right=Constant(value=0.0),
            ),
            ThresholdCondition(
                left=Percentile(input=Field(column="close"), window=[14, 21, 28]),
                op=">",
                right=Constant(value=0.7),
            ),
        ]
    )
    sweeps = iter_sweep_axes(entry)
    assert [name for name, _ in sweeps] == ["ema_window", "percentile_window"]
    assert [vals for _, vals in sweeps] == [[10, 20], [14, 21, 28]]


def test_iter_param_assignments_cartesian():
    entry = AndCondition(
        conditions=[
            ThresholdCondition(
                left=EMA(input=Field(column="close"), window=[10, 20]),
                op=">",
                right=Constant(value=0.0),
            ),
            ThresholdCondition(
                left=Percentile(input=Field(column="close"), window=[14, 21]),
                op=">",
                right=Constant(value=0.7),
            ),
        ]
    )
    combos = [combo for combo, _ in iter_param_assignments(entry)]
    assert len(combos) == 4
    assert {(c["ema_window"], c["percentile_window"]) for c in combos} == {
        (10, 14),
        (10, 21),
        (20, 14),
        (20, 21),
    }
    # scalarized trees carry the chosen scalar
    _, e2 = next(iter_param_assignments(entry))
    assert isinstance(e2.conditions[0].left.window, int)


def test_sweep_axes_through_nested_input():
    # A swept window inside a nested input registers before the outer node's own param.
    entry = ThresholdCondition(
        left=ZScore(input=EMA(input=Field(column="close"), window=[10, 20]), window=[30, 60]),
        op=">",
        right=Constant(value=0.0),
    )
    assert [name for name, _ in iter_sweep_axes(entry)] == ["ema_window", "zscore_window"]


def test_binary_op_child_sweeps_collected():
    entry = ThresholdCondition(
        left=BinaryOp(
            left=EMA(input=Field(column="close"), window=[5, 10]),
            right=Percentile(input=Field(column="close"), window=[14, 21]),
            op="-",
        ),
        op=">",
        right=Constant(value=0.0),
    )
    sweeps = iter_sweep_axes(entry)
    assert [name for name, _ in sweeps] == ["ema_window", "percentile_window"]
    assert [vals for _, vals in sweeps] == [[5, 10], [14, 21]]


def test_no_sweep_yields_single_assignment():
    entry = ThresholdCondition(
        left=Percentile(input=Field(column="close"), window=14), op="<", right=Constant(value=0.3)
    )
    combos = list(iter_param_assignments(entry))
    assert len(combos) == 1 and combos[0][0] == {}


def test_sweep_axes_named_constant_axis():
    # A swept constant becomes its own axis labelled by `name`, ordered after entry-tree transforms.
    entry = ThresholdCondition(
        left=Percentile(input=Field(column="close"), window=[14, 21]),
        op=">",
        right=Constant(value=[0.55, 0.6, 0.65], name="percentile_thresh"),
    )
    sweeps = iter_sweep_axes(entry)
    assert [name for name, _ in sweeps] == ["percentile_window", "percentile_thresh"]
    assert [vals for _, vals in sweeps] == [[14, 21], [0.55, 0.6, 0.65]]


def test_scalar_constant_is_not_a_sweep_axis():
    entry = ThresholdCondition(
        left=Percentile(input=Field(column="close"), window=[14, 21]),
        op=">",
        right=Constant(value=0.6),
    )
    assert [name for name, _ in iter_sweep_axes(entry)] == ["percentile_window"]


def test_iter_param_assignments_includes_constant_axis():
    entry = ThresholdCondition(
        left=Percentile(input=Field(column="close"), window=[14, 21]),
        op=">",
        right=Constant(value=[0.55, 0.6, 0.65], name="percentile_thresh"),
    )
    combos = [combo for combo, _ in iter_param_assignments(entry)]
    assert len(combos) == 6  # 2 windows × 3 thresholds
    assert {(c["percentile_window"], c["percentile_thresh"]) for c in combos} == {
        (w, t) for w in (14, 21) for t in (0.55, 0.6, 0.65)
    }
    # the scalarized tree carries the chosen float constant, never the list
    combo, e2 = next(iter_param_assignments(entry))
    assert e2.right.value == combo["percentile_thresh"] and isinstance(e2.right.value, float)


def _nodes_by_path(node, path=()):
    """Every model in a thesis tree keyed by its field path — a walk independent of both sweep
    walks."""
    yield path, node
    for field in type(node).model_fields:
        value = getattr(node, field)
        for i, child in enumerate(value if isinstance(value, list) else [value]):
            if isinstance(child, BaseModel):
                yield from _nodes_by_path(child, (*path, field, i))


def _assert_every_site_reads_its_own_value(entry, axes=None):
    from seikan.dsl.traverse import iter_sweep_sites

    entry = type(entry).model_validate(entry.model_dump())  # no node object at two paths
    sweeps = iter_sweep_axes(entry, axes)
    sites = iter_sweep_sites(entry, axes)
    path_of = {id(node): path for path, node in _nodes_by_path(entry)}
    combos = list(iter_param_assignments(entry, axes))
    assert len(combos) == math.prod(len(values) for _, values in sweeps)
    for combo, tree in combos:
        assert list(combo) == [name for name, _ in sweeps]
        at = dict(_nodes_by_path(tree))
        for site in sites:
            assert getattr(at[path_of[id(site.node)]], site.param) == combo[site.axis], site


def test_every_sweep_site_reads_its_own_value():
    # The assignment pass reads each site's value under the axis the scan recorded it under —
    # one walk, one occurrence counter, shared references off the counter — or a site would read
    # another site's value under a correct-looking combo. Checked through a second, field-order
    # walk: in every combo's scalarized tree each swept param holds its own value.
    from seikan.dsl import schema as sc

    def c(col):
        return sc.Field(column=col)

    trees = [
        sc.ThresholdCondition(
            left=sc.Percentile(window=14, input=c("close")),
            op="<",
            right=sc.Constant(value=[0.3, 0.35], name="cut"),
        ),
        sc.ThresholdCondition(
            left=sc.EMA(input=sc.EMA(input=c("close"), window=[5, 10]), window=[20, 30]),
            op=">",
            right=sc.Constant(value=[1.0, 2.0], name="k"),
        ),
        sc.RollingCondition(
            window=[3, 5],
            agg="count",
            min_count=2,
            condition=sc.ThresholdCondition(
                left=sc.ZScore(window=[10, 20], input=c("close")),
                op=">",
                right=sc.Constant(value=1.0),
            ),
        ),
        sc.FirstTrueCondition(
            cooldown=[1, 2],
            condition=sc.ThresholdCondition(
                left=sc.Drawdown(input=c("close"), window=[10, 20]),
                op="<",
                right=sc.Constant(value=[-0.1, -0.2], name="depth"),
            ),
        ),
        sc.AndCondition(
            conditions=[
                sc.ThresholdCondition(
                    left=sc.RollingCorr(left=c("close"), right=c("open"), window=[5, 10]),
                    op=">",
                    right=sc.Constant(value=0.5),
                ),
                sc.ThresholdCondition(
                    left=sc.Change(input=c("close"), periods=[3, 5]),
                    op="<",
                    right=sc.Constant(value=[0.0, 0.1], name="chg"),
                ),
            ]
        ),
        sc.ThresholdCondition(
            left=sc.BinaryOp(
                left=sc.Shift(input=c("close"), periods=[1, 2]),
                op="-",
                right=sc.UnaryOp(input=sc.Percentile(window=[7, 14], input=c("high")), op="abs"),
            ),
            op=">",
            right=sc.Constant(value=0.0),
        ),
        sc.ThresholdCondition(
            left=sc.RollingAgg(
                input=sc.Change(input=c("close"), periods=[2, 4]), window=None, agg="max"
            ),
            op=">",
            right=sc.Constant(value=[1.0, 2.0], name="lvl"),
        ),
        sc.OrCondition(
            conditions=[
                sc.ThresholdCondition(
                    left=sc.Runup(input=c("close"), window=[3, 6]),
                    op=">",
                    right=sc.Constant(value=0.05),
                ),
                sc.NotCondition(
                    condition=sc.ThresholdCondition(
                        left=sc.BarsSinceExtremum(
                            input=c("close"), window=[10, 20], extremum="max"
                        ),
                        op=">=",
                        right=sc.Constant(value=[5, 10], name="n"),
                    )
                ),
            ]
        ),
        # Cross nodes recurse their input without an axis of their own — the exact case the
        # schema walker would silently skip if it fell through to the wildcard.
        sc.ThresholdCondition(
            left=sc.CrossRank(input=sc.Change(input=c("close"), periods=[5, 10]), min_valid=3),
            op=">=",
            right=sc.Constant(value=[0.6, 0.8], name="q"),
        ),
        sc.ThresholdCondition(
            left=sc.BinaryOp(
                left=sc.CrossDemean(input=sc.Change(input=c("close"), periods=[3, 5])),
                op="/",
                right=sc.CrossAgg(input=sc.Change(input=c("close"), periods=[3, 5]), agg="std"),
            ),
            op=">",
            right=sc.Constant(value=1.0),
        ),
        # The event family: the embedded condition's sweeps register BEFORE the input's,
        # and a lag's periods after its inner condition — in engine order.
        sc.ThresholdCondition(
            left=sc.EventValue(
                event=sc.FirstTrueCondition(
                    cooldown=[2, 4],
                    condition=sc.ThresholdCondition(
                        left=sc.Percentile(window=[10, 20], input=c("close")),
                        op=">",
                        right=sc.Constant(value=[0.8, 0.9], name="hi"),
                    ),
                ),
                input=sc.Shift(input=c("high"), periods=[1, 2]),
            ),
            op=">",
            right=c("close"),
        ),
        sc.AndCondition(
            conditions=[
                sc.ThresholdCondition(
                    left=sc.BarsSinceEvent(
                        event=sc.LagCondition(
                            periods=[1, 3],
                            condition=sc.ThresholdCondition(
                                left=sc.EMA(input=c("close"), window=[5, 8]),
                                op=">",
                                right=c("close"),
                            ),
                        )
                    ),
                    op=">=",
                    right=sc.Constant(value=[1.0, 2.0], name="age"),
                ),
                sc.ThresholdCondition(
                    left=sc.EventAgg(
                        event=sc.RollingCondition(
                            window=[3, 4],
                            agg="any",
                            condition=sc.ThresholdCondition(
                                left=sc.Mask(
                                    condition=sc.ThresholdCondition(
                                        left=sc.Change(input=c("close"), periods=[2, 3]),
                                        op="<",
                                        right=sc.Constant(value=0.0),
                                    )
                                ),
                                op=">",
                                right=sc.Constant(value=0.5),
                            ),
                        ),
                        input=sc.ZScore(input=c("close"), window=[10, 15]),
                        agg="max",
                    ),
                    op=">",
                    right=sc.Constant(value=[1.0, 1.5], name="zmax"),
                ),
            ]
        ),
        # ema_alpha / zscore_alpha are their own axes; a window-swept EMA beside an alpha-swept
        # one keeps two independent occurrence counters.
        sc.ThresholdCondition(
            left=sc.BinaryOp(
                left=sc.EMA(input=c("close"), alpha=[0.05, 0.1]),
                op="-",
                right=sc.EMA(input=sc.EMA(input=c("close"), window=[5, 10]), alpha=[0.2, 0.3]),
            ),
            op=">",
            right=sc.ZScore(input=c("close"), alpha=[0.06, 0.1], mean_type="ema"),
        ),
        # A cross node's sweeps register input → where → group, in that order.
        sc.ThresholdCondition(
            left=sc.CrossRank(
                input=sc.Change(input=c("close"), periods=[5, 10]),
                where=sc.ThresholdCondition(
                    left=sc.RollingAgg(input=c("volume"), window=[20, 40], agg="mean"),
                    op=">",
                    right=sc.Constant(value=[1.0, 2.0], name="liq"),
                ),
                group=sc.Shift(input=sc.External(name="sector"), periods=[1, 2]),
            ),
            op=">=",
            right=sc.Constant(value=[0.6, 0.8], name="q"),
        ),
        # A native-clock expr: its sweeps register through the recursion like any input's.
        sc.ThresholdCondition(
            left=sc.Native(
                name="eps",
                expr=sc.BinaryOp(
                    left=sc.Change(input=sc.External(name="eps"), periods=[4, 8], kind="diff"),
                    op="/",
                    right=sc.RollingAgg(
                        input=sc.Change(input=sc.External(name="eps"), periods=[4, 8], kind="diff"),
                        window=[8, 12],
                        agg="std",
                    ),
                ),
            ),
            op=">",
            right=sc.Constant(value=[1.0, 2.0], name="sue"),
        ),
    ]
    for entry in trees:
        _assert_every_site_reads_its_own_value(entry)
    # ... and with SHARED axes: the full (axis name, values) lists, dedupe rule included.
    N = sc.AxisRef(axis="N")
    K = sc.AxisRef(axis="K")
    axes = {"N": [20, 60], "K": [0, 3]}
    dc = sc.Change(input=c("close"), kind="diff")
    dv = sc.Change(input=c("volume"), kind="diff")
    shared_trees = [
        # the rolling beta: three sites, one axis
        sc.ThresholdCondition(
            left=sc.BinaryOp(
                left=sc.BinaryOp(
                    left=sc.RollingCorr(left=dc, right=dv, window=N),
                    op="*",
                    right=sc.RollingAgg(input=dc, window=N, agg="std"),
                ),
                op="/",
                right=sc.RollingAgg(input=dv, window=N, agg="std"),
            ),
            op=">",
            right=sc.Constant(value=0.5),
        ),
        # a ref beside two list-swept emas: the ref keeps its name, the counter is untouched
        sc.ThresholdCondition(
            left=sc.EMA(input=sc.EMA(input=c("close"), window=[5, 10]), window=N),
            op=">",
            right=sc.EMA(input=c("close"), window=[3, 4]),
        ),
        # refs across rolling.window / first_true.cooldown / a constant in two `and` branches
        sc.AndCondition(
            conditions=[
                sc.RollingCondition(
                    window=N,
                    agg="any",
                    condition=sc.FirstTrueCondition(
                        cooldown=K,
                        condition=sc.ThresholdCondition(
                            left=c("close"), op=">", right=sc.Constant(value=N)
                        ),
                    ),
                ),
                sc.ThresholdCondition(
                    left=sc.Percentile(input=c("close"), window=N),
                    op="<",
                    right=sc.Constant(value=N),
                ),
            ]
        ),
    ]
    for entry in shared_trees:
        _assert_every_site_reads_its_own_value(entry, axes)


# ---- rolling-condition window sweep ----------------------------------------


def test_sweep_axes_rolling_window_axis():
    # A list `window` on a rolling condition becomes its own auto-named `rolling_window` axis.
    inner = ThresholdCondition(
        left=Percentile(input=Field(column="close"), window=14), op=">", right=Constant(value=0.5)
    )
    sweeps = iter_sweep_axes(RollingCondition(window=[3, 5], agg="all", condition=inner))
    assert [name for name, _ in sweeps] == ["rolling_window"]
    assert [vals for _, vals in sweeps] == [[3, 5]]


def test_sweep_axes_rolling_window_orders_after_inner_sweep():
    # The inner condition's swept transform registers before the rolling's own window (inner-first).
    inner = ThresholdCondition(
        left=Percentile(input=Field(column="close"), window=[14, 21]),
        op=">",
        right=Constant(value=0.5),
    )
    entry = RollingCondition(window=[3, 5], agg="all", condition=inner)
    assert [name for name, _ in iter_sweep_axes(entry)] == ["percentile_window", "rolling_window"]


def test_sweep_axes_two_rolling_windows_use_occurrence_counter():
    # Two swept rolling windows disambiguate via the occurrence counter, like repeated transforms.
    c1 = ThresholdCondition(left=Field(column="close"), op=">", right=Field(column="open"))
    c2 = ThresholdCondition(left=Field(column="close"), op="<", right=Field(column="high"))
    entry = AndCondition(
        conditions=[
            RollingCondition(window=[3, 5], agg="all", condition=c1),
            RollingCondition(window=[2, 4], agg="any", condition=c2),
        ]
    )
    assert [name for name, _ in iter_sweep_axes(entry)] == ["rolling_window", "rolling_window_2"]


def test_iter_param_assignments_rolling_window_scalarized():
    inner = ThresholdCondition(
        left=Percentile(input=Field(column="close"), window=[14, 21]),
        op=">",
        right=Constant(value=0.5),
    )
    entry = RollingCondition(window=[3, 5], agg="all", condition=inner)
    combos = [combo for combo, _ in iter_param_assignments(entry)]
    assert len(combos) == 4  # 2 percentile windows × 2 rolling windows
    assert {(c["percentile_window"], c["rolling_window"]) for c in combos} == {
        (w, rw) for w in (14, 21) for rw in (3, 5)
    }
    # the scalarized tree carries the chosen scalar window, never the list
    combo, e2 = next(iter_param_assignments(entry))
    assert e2.window == combo["rolling_window"] and isinstance(e2.window, int)


def test_rolling_window_sweep_parity(ohlcv_ext):
    # Each scalarized rolling-window value reproduces the reference oracle for that scalar window.
    t1 = ThresholdCondition(
        left=ZScore(input=External(name="rate"), window=20, mean_type="sma"),
        op="<",
        right=Constant(value=0.0),
    )
    entry = RollingCondition(window=[3, 5, 8], agg="all", condition=t1)
    for combo, scalarized in iter_param_assignments(entry):
        assert scalarized.window == combo["rolling_window"]
        _assert_cond(scalarized, ohlcv_ext, externals={"rate"})


def test_sweep_axes_change_periods_axis(ohlcv):
    entry = ThresholdCondition(
        left=Change(input=Field(column="close"), periods=[1, 5], kind="pct"),
        op=">",
        right=Constant(value=0.0),
    )
    sweeps = iter_sweep_axes(entry)
    assert sweeps == [("change_periods", [1, 5])]
    combos = [c for c, _ in iter_param_assignments(entry)]
    assert combos == [{"change_periods": 1}, {"change_periods": 5}]


def test_sweep_axes_percentile_input_child(ohlcv_ext):
    # sweeps inside a Percentile's input register through the recursive walk
    entry = ThresholdCondition(
        left=Percentile(window=[10, 14], input=Change(input=External(name="rate"), periods=[1, 2])),
        op="<",
        right=Constant(value=0.3),
    )
    sweeps = dict(iter_sweep_axes(entry))
    assert sweeps == {"change_periods": [1, 2], "percentile_window": [10, 14]}


def test_sweep_axes_shift_periods_axis(ohlcv):
    from seikan.dsl.schema import Shift

    entry = ThresholdCondition(
        left=Shift(input=Field(column="close"), periods=[1, 5]),
        op=">",
        right=Constant(value=0.0),
    )
    sweeps = iter_sweep_axes(entry)
    assert sweeps == [("shift_periods", [1, 5])]
    combos = [c for c, _ in iter_param_assignments(entry)]
    assert combos == [{"shift_periods": 1}, {"shift_periods": 5}]


# ---- external feed validation ----------------------------------------------


def test_undeclared_external_raises(ohlcv):
    with pytest.raises(ValueError, match="external feed"):
        vz.build_series(External(name="missing"), _md(ohlcv))
    with pytest.raises(ValueError, match="external feed"):
        vz.build_series(ZScore(input=External(name="missing"), window=5), _md(ohlcv))


# ---- rolling_corr (trailing-window Pearson correlation of two series) ------


def test_rolling_corr_matches_reference_of_two_fields(ohlcv):
    from seikan.dsl.schema import RollingCorr

    node = RollingCorr(left=Field(column="close"), right=Field(column="volume"), window=20)
    got = _series_val(node, ohlcv)
    want = ref.rolling_corr_ref(_c(ohlcv, "close"), _c(ohlcv, "volume"), 20)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, equal_nan=True)


def test_rolling_corr_is_nan_through_warmup(ohlcv_ext):
    from seikan.dsl.schema import RollingCorr

    node = RollingCorr(left=Field(column="close"), right=External(name="rate"), window=15)
    value, init = vz.build_series(node, _md(ohlcv_ext, {"rate"}))
    assert value["t"].iloc[:14].isna().all()
    assert not init["t"].iloc[:14].any()
    assert init["t"].iloc[14:].all()
    got = value["t"].to_numpy(dtype=float)
    want = ref.rolling_corr_ref(_c(ohlcv_ext, "close"), _c(ohlcv_ext, "_ext_rate"), 15)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, equal_nan=True)


def test_rolling_corr_sweep_registers_rolling_corr_window():
    from seikan.dsl.schema import RollingCorr

    entry = ThresholdCondition(
        left=RollingCorr(left=Field(column="close"), right=Field(column="volume"), window=[10, 20]),
        op=">",
        right=Constant(value=0.0),
    )
    sweeps = iter_sweep_axes(entry)
    assert sweeps == [("rolling_corr_window", [10, 20])]
    combos = [c for c, _ in iter_param_assignments(entry)]
    assert combos == [{"rolling_corr_window": 10}, {"rolling_corr_window": 20}]


# ---- algebra nodes through the builder ------------------------------------


def test_shift_parity(ohlcv):
    from seikan.dsl.schema import Shift

    _assert_series(Shift(input=Field(column="close"), periods=5), ohlcv)


def test_ema_percentile_change_warmup_guards(ohlcv):
    # The NaN warmup boundary of the ema / percentile / change transforms, checked via the
    # `init` mask.
    _ema_val, ema_init = vz.build_series(EMA(input=Field(column="close"), window=10), _md(ohlcv))
    assert not ema_init["t"].iloc[:9].any() and ema_init["t"].iloc[9:].all()

    _pct_val, pct_init = vz.build_series(
        Percentile(input=Field(column="close"), window=20), _md(ohlcv)
    )
    assert not pct_init["t"].iloc[:19].any() and pct_init["t"].iloc[19:].all()

    _chg_val, chg_init = vz.build_series(
        Change(input=Field(column="close"), periods=5, kind="pct"), _md(ohlcv)
    )
    assert not chg_init["t"].iloc[:5].any() and chg_init["t"].iloc[5:].all()


def test_calendar_values(ohlcv):
    from seikan.dsl.schema import Calendar

    idx = ohlcv.index
    cases = {
        "month": idx.month,
        "day_of_week": idx.dayofweek,
        "day_of_month": idx.day,
        "days_to_month_end": idx.days_in_month - idx.day,
    }
    for field, want in cases.items():
        got = _series_val(Calendar(field=field), ohlcv)
        np.testing.assert_allclose(got, np.asarray(want, dtype=float))
    # calendar is always-initialized: a threshold on it fires from bar 0
    cond = ThresholdCondition(
        left=Calendar(field="day_of_month"), op=">=", right=Constant(value=1.0)
    )
    assert vz.firing_mask(cond, _md(ohlcv)).to_numpy().all()


def test_days_since_through_load_market_data(tmp_path):
    from seikan.data.market_data import DataFiles, load_market_data
    from seikan.dsl.schema import DataSpec, DaysSince, ExternalFeed

    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    px = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1.0}, index=idx
    )
    px_path = tmp_path / "px.csv"
    px.to_csv(px_path)
    ev = pd.DataFrame({"v": [1.0, 2.0]}, index=pd.DatetimeIndex(["2024-01-03", "2024-01-08"]))
    ev_path = tmp_path / "ev.csv"
    ev.to_csv(ev_path)

    # the spec NAMES its series; the files are the invocation's own answer
    files = DataFiles(targets={"target": str(px_path)}, feeds={"ev": str(ev_path)})
    md = load_market_data(DataSpec(targets=["target"], external={"ev": ExternalFeed()}), files)
    got = vz.build_series(DaysSince(name="ev"), md)[0]["target"].to_numpy()
    want = np.array([np.nan, np.nan, 0, 1, 2, 3, 4, 0, 1, 2], dtype=float)
    np.testing.assert_allclose(got, want, equal_nan=True)

    # a publication lag shifts availability: with lag=1d the first timestamp lands on 01-04
    md_lag = load_market_data(
        DataSpec(targets=["target"], external={"ev": ExternalFeed(lag=1)}), files
    )
    got_lag = vz.build_series(DaysSince(name="ev"), md_lag)[0]["target"].to_numpy()
    want_lag = np.array([np.nan, np.nan, np.nan, 0, 1, 2, 3, 4, 0, 1], dtype=float)
    np.testing.assert_allclose(got_lag, want_lag, equal_nan=True)


# ---- three-valued (Kleene) decision evaluation -------------------------------


def _hole_md(values, close=100.0):
    """Single-target MarketData whose external feed ``x`` is ``values`` (NaN = a data hole)."""
    idx = pd.date_range("2021-01-01", periods=len(values), freq="1D")
    df = pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1.0,
            "_ext_x": pd.Series(values, index=idx, dtype=float),
        },
        index=idx,
    )
    return _md(df, externals={"x"})


def _chan(node, md):
    v, i, d = vz.build_condition(node, md)
    return (v.ravel(), i.ravel(), d.ravel())


def _x_gt(v):
    return ThresholdCondition(left=External(name="x"), op=">", right=Constant(value=v))


def test_threshold_defined_only_where_operands_are_finite():
    md = _hole_md([1.0, np.nan, 3.0])
    value, init, defined = _chan(_x_gt(2.0), md)
    np.testing.assert_array_equal(value, [False, False, True])
    np.testing.assert_array_equal(init, [True, True, True])
    # the middle bar's comparison is UNDEFINED, not an ordinary False
    np.testing.assert_array_equal(defined, [True, False, True])
    np.testing.assert_array_equal(vz.undefined_mask(_x_gt(2.0), md).ravel(), [False, True, False])


def test_leading_nan_leaf_is_warmup_not_a_hole():
    # A feed that simply starts late is warmup (init False), never an undefined decision: the
    # ledger must not refuse a thesis for its own warmup.
    md = _hole_md([np.nan, np.nan, 3.0, 4.0])
    _value, init, defined = _chan(_x_gt(2.0), md)
    np.testing.assert_array_equal(init, [False, False, True, True])
    assert defined.all()  # warmup is vacuously defined
    assert not vz.undefined_mask(_x_gt(2.0), md).any()


def test_not_over_a_hole_does_not_fire():
    # The phantom fire two-valued logic would manufacture: NaN → comparison False → `not` negates
    # it to True → a FIRING out of missing data. The firing mask requires `defined`.
    md = _hole_md([1.0, np.nan, 3.0])
    node = NotCondition(condition=_x_gt(2.0))
    value, _init, defined = _chan(node, md)
    np.testing.assert_array_equal(value, [True, True, False])  # value channel unchanged
    np.testing.assert_array_equal(defined, [True, False, True])
    np.testing.assert_array_equal(vz.firing_mask(node, md).to_numpy().ravel(), [True, False, False])


def test_and_kleene_false_dominates():
    # F∧U = F: a decided-False child settles the conjunction whatever the unknown one was.
    md = _hole_md([1.0, np.nan, np.nan])
    #                       x>0 :  T   U   U        (undefined where x is NaN)
    #        close < 1 (always False) :  F   F   F
    decisive_false = ThresholdCondition(
        left=Field(column="close"), op="<", right=Constant(value=1.0)
    )
    node = AndCondition(conditions=[_x_gt(0.0), decisive_false])
    _value, _init, defined = _chan(node, md)
    assert defined.all(), "a decided-False conjunct settles the AND — nothing is unknown"
    # …but with a True partner the unknown propagates.
    decisive_true = ThresholdCondition(
        left=Field(column="close"), op=">", right=Constant(value=1.0)
    )
    _v2, _i2, d2 = _chan(AndCondition(conditions=[_x_gt(0.0), decisive_true]), md)
    np.testing.assert_array_equal(d2, [True, False, False])


def test_or_kleene_true_dominates():
    # T∨U = T; F∨U = U.
    md = _hole_md([1.0, np.nan, np.nan])
    always_true = ThresholdCondition(left=Field(column="close"), op=">", right=Constant(value=1.0))
    _v, _i, d = _chan(OrCondition(conditions=[_x_gt(0.0), always_true]), md)
    assert d.all()
    always_false = ThresholdCondition(left=Field(column="close"), op="<", right=Constant(value=1.0))
    _v2, _i2, d2 = _chan(OrCondition(conditions=[_x_gt(0.0), always_false]), md)
    np.testing.assert_array_equal(d2, [True, False, False])


def test_or_with_a_warming_branch_is_warmup_not_undefined():
    # `or`'s init is ANY child, so without the warmup-vacuous convention a still-warming branch
    # would mark every early bar of an ordinary multi-branch thesis undefined — and refuse it.
    md = _hole_md([1.0, 2.0, 3.0, 4.0, 5.0])
    warming = ThresholdCondition(  # a 3-bar SMA z-score: bars 0..1 are warmup
        left=ZScore(input=Field(column="close"), window=3, mean_type="sma"),
        op=">",
        right=Constant(value=0.0),
    )
    node = OrCondition(conditions=[_x_gt(0.0), warming])
    assert not vz.undefined_mask(node, md).any()


def test_rolling_defined_requires_the_whole_window_decided():
    md = _hole_md([1.0, 1.0, np.nan, 1.0, 1.0, 1.0])
    node = RollingCondition(window=3, agg="all", condition=_x_gt(0.0))
    _v, _i, defined = _chan(node, md)
    # every window containing the hole (bars 2,3,4) is undefined; bar 5's window is clean again
    np.testing.assert_array_equal(defined[2:], [False, False, False, True])


def test_first_true_is_undefined_where_the_completions_of_a_hole_disagree():
    # A hole could have been either value: had it been True it was itself a false→true EDGE, and
    # bar 2's True is an edge only if it was False — neither can be reported as decided. Bar 3
    # is no edge in either completion.
    node = FirstTrueCondition(condition=_x_gt(0.0))
    _v, _i, defined = _chan(node, _hole_md([-1.0, np.nan, 1.0, 1.0]))
    np.testing.assert_array_equal(defined, [True, False, False, True])
    # A False right after the hole fires in no completion, so it is decided (a fixed "taint the
    # next bar" rule would call it undefined), and the True after it is an edge in every completion.
    value, _i, defined = _chan(node, _hole_md([-1.0, np.nan, -1.0, 1.0]))
    np.testing.assert_array_equal(defined, [True, False, True, True])
    np.testing.assert_array_equal(value, [False, False, False, True])


def test_defined_channel_parity_with_reference_on_holed_feed(ohlcv_ext):
    # The composed Kleene tables must match the independently-authored oracle, holes included.
    df = ohlcv_ext.copy()
    df.loc[df.index[50], "_ext_rate"] = np.nan
    df.loc[df.index[120], "_ext_rate"] = np.nan
    inner = ThresholdCondition(
        left=ZScore(input=External(name="rate"), window=20, mean_type="sma"),
        op="<",
        right=Constant(value=-0.5),
    )
    other = ThresholdCondition(left=Field(column="close"), op=">", right=Field(column="open"))
    for node in (
        inner,
        NotCondition(condition=inner),
        AndCondition(conditions=[inner, other]),
        OrCondition(conditions=[inner, other]),
        RollingCondition(window=5, agg="all", condition=inner),
        FirstTrueCondition(condition=inner, cooldown=3),
    ):
        got = vz.build_condition(node, _md(df, externals={"rate"}))[2][:, 0]
        np.testing.assert_array_equal(got, _ref_cond_defined(node, df), err_msg=repr(node.type))


def test_firing_mask_is_unchanged_on_fully_finite_inputs(ohlcv_ext):
    # `defined` narrows the mask ONLY where a decision is undefined; with no holes anywhere the
    # firing mask must be bit-identical to plain value & init.
    md = _md(ohlcv_ext, externals={"rate"})
    inner = ThresholdCondition(
        left=ZScore(input=External(name="rate"), window=20, mean_type="sma"),
        op="<",
        right=Constant(value=-0.5),
    )
    for node in (
        inner,
        NotCondition(condition=inner),
        RollingCondition(window=5, agg="any", condition=inner),
        FirstTrueCondition(condition=inner, cooldown=2),
    ):
        value, init, _defined = vz.build_condition(node, md)
        np.testing.assert_array_equal(vz.firing_mask(node, md).to_numpy(), value & init)


@pytest.mark.parametrize(
    ("op", "feed_value", "left", "right"),
    [
        ("+", 1.5e308, External(name="x"), External(name="x")),
        ("-", 1.5e308, External(name="x"), Constant(value=-1.5e308)),
        ("*", 1e200, External(name="x"), External(name="x")),
        ("/", 1e-320, Constant(value=1.0), External(name="x")),
    ],
)
def test_binary_op_overflow_is_undefined_never_a_firing(op, feed_value, left, right):
    # A finite feed value whose arithmetic overflows (or a denormal denominator) must land in
    # the undefined ledger — guards against sanitizing division alone, under which 1e308·2
    # fires [True, True, True] with full definedness.
    md = _hole_md([1.0, feed_value, 1.0])
    node = ThresholdCondition(
        left=BinaryOp(left=left, op=op, right=right),
        op=">",
        right=Constant(value=0.0),
    )
    value, init, defined = _chan(node, md)
    assert not value[1]  # the overflow bar never reads True
    np.testing.assert_array_equal(init, [True, True, True])
    np.testing.assert_array_equal(defined, [True, False, True])
    np.testing.assert_array_equal(vz.undefined_mask(node, md).ravel(), [False, True, False])
    assert not vz.firing_mask(node, md).to_numpy().ravel()[1]


def test_threshold_with_inf_operand_is_undefined():
    # A hand-built md can carry the inf a strict CSV never could: definedness is minted from
    # FINITENESS, so an inf operand is an undefined bar, never a decided True — and a LEADING
    # inf is warmup, not initialization.
    md = _hole_md([1.0, np.inf, 3.0])
    value, _init, defined = _chan(_x_gt(2.0), md)
    np.testing.assert_array_equal(value, [False, False, True])
    np.testing.assert_array_equal(defined, [True, False, True])
    md2 = _hole_md([np.inf, 1.0, 3.0])
    _v, init2, _d = _chan(_x_gt(2.0), md2)
    np.testing.assert_array_equal(init2, [False, True, True])


# ---- a stateful transform has no value past a hole in its input ----------------------------


_EXPANDING_MAX_OF_MASK = ThresholdCondition(
    left=RollingAgg(
        input=Mask(
            condition=ThresholdCondition(
                left=UnaryOp(input=External(name="x"), op="log"), op=">", right=Constant(value=0.0)
            )
        ),
        window=None,
        agg="max",
    ),
    op="<",
    right=Constant(value=0.5),
)


def test_a_domain_hole_under_an_expanding_max_is_undefined_from_there_on():
    # `expanding_max(mask(log(x) > 0)) < 0.5` over x = 1 but on bar 100. A 1 reads mask 0 there
    # and fires on all 160 bars; a 2 lifts the running max to 1 and stops it. A −1 is log's domain
    # NaN — no raw leaf's hole — and the completions disagree from bar 100 on, so those bars are
    # undefined, never a firing (an expanding max carrying its 0.0 across it fires on all 160).
    bars = np.arange(160)

    def run(z):
        x = np.ones(160)
        x[100] = z
        md = _hole_md(x)
        return (
            vz.firing_mask(_EXPANDING_MAX_OF_MASK, md).to_numpy().ravel(),
            vz.undefined_mask(_EXPANDING_MAX_OF_MASK, md).ravel(),
        )

    fired, undefined = run(1.0)
    assert fired.all() and not undefined.any()
    fired, undefined = run(2.0)
    np.testing.assert_array_equal(fired, bars < 100)
    assert not undefined.any()
    fired, undefined = run(-1.0)
    np.testing.assert_array_equal(fired, bars < 100)
    np.testing.assert_array_equal(undefined, bars >= 100)


def test_stateful_transforms_parity_with_reference_over_holes(ohlcv):
    # The oracle's hole rule (`_ref_dead`) against the builder for every stateful kind, and a
    # windowed reader of one: a feed that starts late (warmup, no hole) and holes on bars 60 and
    # 140 — each kernel skips them and reads finite after.
    df = ohlcv.copy()
    px = 100.0 + np.random.RandomState(5).randn(len(df)).cumsum()
    px[:4] = np.nan
    px[[60, 140]] = np.nan
    df["_ext_px"] = px
    x = External(name="px")
    md = _md(df, externals={"px"})
    for node in (
        EMA(input=x, window=10),
        EMA(input=x, alpha=0.3),
        ZScore(input=x, window=8, mean_type="ema"),
        RollingAgg(input=x, window=None, agg="max"),
        Drawdown(input=x, window=None),
        Runup(input=x, window=None),
        BarsSinceExtremum(input=x, window=None, extremum="min"),
        RollingAgg(input=EMA(input=x, window=5), window=3, agg="mean"),
    ):
        v, i = (f["t"].to_numpy() for f in vz.build_series(node, md))
        np.testing.assert_allclose(v, _ref_series(node, df), rtol=1e-9, atol=1e-9, equal_nan=True)
        np.testing.assert_array_equal(i, _ref_init(node, df), err_msg=node.type)
        assert np.isnan(v[60:]).all() and i[60:].all()
        _assert_cond(
            ThresholdCondition(left=node, op=">", right=Constant(value=0.0)), df, externals={"px"}
        )


def test_a_hole_in_a_stateful_transforms_warmup_is_ledgered_not_warmup():
    # `ema(x, 20)` over a hole on bar 5: the NaN-skipping kernel warms on to bar 20, so the hole
    # would stretch its warmup unseen and the value it then emits would carry its state across
    # the hole. The node is initialized with no value from the hole on: a threshold over it is
    # undefined there, and so is one over a series computed from it (an input with no value since
    # its init).
    x = np.arange(1.0, 41.0)
    x[5] = np.nan
    md = _hole_md(x)
    bars = np.arange(40)
    node = EMA(input=External(name="x"), window=20)
    v, i = (f.to_numpy().ravel() for f in vz.build_series(node, md))
    assert np.isnan(v).all()
    np.testing.assert_array_equal(i, bars >= 5)
    for series in (node, RollingAgg(input=node, window=3, agg="max")):
        cond = ThresholdCondition(left=series, op=">", right=Constant(value=0.0))
        np.testing.assert_array_equal(vz.undefined_mask(cond, md).ravel(), bars >= 5)


def test_a_windowed_or_lagged_transform_is_decided_again_past_a_hole():
    # A trailing window or a lag reads a bounded stretch of its input: only the bars that read the
    # hole are undefined.
    x = np.arange(1.0, 13.0)
    x[5] = np.nan
    md = _hole_md(x)
    bars = np.arange(12)
    for series, holed in (
        (RollingAgg(input=External(name="x"), window=3, agg="max"), [5, 6, 7]),
        (BarsSinceExtremum(input=External(name="x"), window=3, extremum="max"), [5, 6, 7]),
        (Change(input=External(name="x"), periods=2, kind="diff"), [5, 7]),
    ):
        cond = ThresholdCondition(left=series, op=">", right=Constant(value=-1.0))
        np.testing.assert_array_equal(vz.undefined_mask(cond, md).ravel(), np.isin(bars, holed))


def test_an_ema_at_decay_one_is_its_input_hole_for_hole():
    # At alpha 1 (window 1) every EW update is the input itself, so there is no state to carry
    # across a hole: `ema(log(x), alpha=1)` over x = 2 but a −1 on bar 20 is `log(x)` bit for bit,
    # undefined on bar 20 alone and firing on the other 99 — not undefined from bar 20 on, where
    # `log(x) > 0` decides. Alpha 0.9 carries state, so it has no value from the hole on.
    x = np.full(100, 2.0)
    x[20] = -1.0
    md = _hole_md(x)
    bars = np.arange(100)
    log_x = UnaryOp(input=External(name="x"), op="log")
    want = [f.to_numpy().ravel() for f in vz.build_series(log_x, md)]
    for node in (EMA(input=log_x, alpha=1.0), EMA(input=log_x, window=1)):
        got = [f.to_numpy().ravel() for f in vz.build_series(node, md)]
        np.testing.assert_array_equal(got[0], want[0])
        np.testing.assert_array_equal(got[1], want[1])
        cond = ThresholdCondition(left=node, op=">", right=Constant(value=0.0))
        np.testing.assert_array_equal(vz.undefined_mask(cond, md).ravel(), bars == 20)
        assert int(vz.firing_mask(cond, md).to_numpy().sum()) == 99
    decaying = EMA(input=log_x, alpha=0.9)
    cond = ThresholdCondition(left=decaying, op=">", right=Constant(value=0.0))
    np.testing.assert_array_equal(vz.undefined_mask(cond, md).ravel(), bars >= 20)


# ---- warmup has no truth value; negation waits for its whole operand -----------------------


def _rising_md(n=70):
    """Single-target md over ``n`` strictly rising closes, no holes: ``ema(close, 40) > 0`` warms
    for 39 bars and holds after; ``close < 0`` is live and decided False on every bar."""
    idx = pd.date_range("2021-01-01", periods=n, freq="1D")
    close = pd.Series(np.linspace(100.0, 170.0, n), index=idx)
    df = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0}, index=idx
    )
    return _md(df)


_WARM40 = ThresholdCondition(
    left=EMA(input=Field(column="close"), window=40), op=">", right=Constant(value=0.0)
)
_LIVE_FALSE = ThresholdCondition(left=Field(column="close"), op="<", right=Constant(value=0.0))


def test_negated_warming_branch_does_not_fire_through_or():
    # `or(not(ema(close, 40) > 0), close < 0)` on 70 rising bars. Warmup has no truth value: a
    # `not` reading the warming threshold as `~False` lets `or` initialize on its live sibling and
    # fire 39 times out of decisions never evaluated.
    md = _rising_md()
    node = OrCondition(conditions=[NotCondition(condition=_WARM40), _LIVE_FALSE])
    assert not vz.firing_mask(node, md).to_numpy().any()
    assert not vz.undefined_mask(node, md).any()
    value, init, _defined = _chan(NotCondition(condition=_WARM40), md)
    assert not (value & ~init).any()


def test_not_of_a_partially_warm_or_is_warmup():
    # "None of these flags": `not(or(A, B))` while A warms. The `or` is initialized (B is live)
    # and False — but only because A's warmup is the doctrinal no-decision, not a decided False
    # (F∨U = U). Negation has no absorbing element, so `not` waits for the WHOLE operand.
    md = _rising_md()
    disjunction = OrCondition(conditions=[_WARM40, _LIVE_FALSE])
    assert vz.build_condition(disjunction, md)[1].all()  # live from bar 0
    node = NotCondition(condition=disjunction)
    value, init, defined = _chan(node, md)
    np.testing.assert_array_equal(init, np.arange(70) >= 39)
    np.testing.assert_array_equal(init, vz.fully_initialized(disjunction, md)[:, 0])
    assert defined.all() and not (value & ~init).any()
    assert not vz.firing_mask(node, md).to_numpy().any()  # after warmup A holds, so `not` is False


def test_rolling_warmup_contributes_nothing_to_an_or():
    # A rolling node's OWN warmup is no truth value either: `rolling(any, A, 5)` reads True from
    # A's first live bar (39) but its window is fully initialized only from bar 43.
    md = _rising_md()
    node = OrCondition(
        conditions=[RollingCondition(window=5, agg="any", condition=_WARM40), _LIVE_FALSE]
    )
    np.testing.assert_array_equal(vz.firing_mask(node, md).to_numpy().ravel(), np.arange(70) >= 43)


def test_warming_negation_cannot_absorb_an_or_over_a_live_hole():
    # T∨U = T only for a DECIDED True. A warming `not` read as True would settle the `or` over
    # its live sibling's hole — a firing out of missing data that the ledger never sees.
    values = np.ones(70)
    values[10] = np.nan
    md = _hole_md(values)
    node = OrCondition(conditions=[NotCondition(condition=_WARM40), _x_gt(2.0)])
    assert not vz.firing_mask(node, md).to_numpy().any()
    np.testing.assert_array_equal(vz.undefined_mask(node, md).ravel(), np.arange(70) == 10)


def test_mask_zero_of_a_partially_warm_or_does_not_fire():
    # `mask(C) == 0` is `not(C)` spelled as a number, so it carries the same guard.
    md = _rising_md()
    cond = OrCondition(conditions=[_WARM40, _LIVE_FALSE])
    v, i = _series3(Mask(condition=cond), md)
    np.testing.assert_array_equal(i, np.arange(70) >= 39)
    assert np.isnan(v[:39]).all() and (v[39:] == 1.0).all()
    zero = ThresholdCondition(left=Mask(condition=cond), op="==", right=Constant(value=0.0))
    assert not vz.firing_mask(zero, md).to_numpy().any()
    assert not vz.undefined_mask(zero, md).any()


def test_not_waits_for_a_condition_embedded_in_its_operand():
    # The guard reaches through a Series into the Condition it embeds: `not` over a threshold on
    # `bars_since_event(or(A, B))` waits for A as well, though the event series itself reads B's
    # events (the event doctrine) from bar 0.
    md = _rising_md()
    since = BarsSinceEvent(
        event=OrCondition(
            conditions=[
                _WARM40,
                ThresholdCondition(left=Field(column="close"), op=">", right=Constant(value=0.0)),
            ]
        )
    )
    node = NotCondition(condition=ThresholdCondition(left=since, op=">", right=Constant(value=5.0)))
    assert vz.build_series(since, md)[1].to_numpy().all()
    np.testing.assert_array_equal(_chan(node, md)[1], np.arange(70) >= 39)


def _late_or(e2=(), hole=None, n=80):
    """``(df, md)`` over 80 rising bars: feed ``a`` starts at bar 40 (0 after), ``b`` is 1 on bar
    0 only, ``e2`` is 1 on the given bars only (NaN at ``hole``) — so ``or(a > 0, b > 0)`` fires
    once, at bar 0, while ``a`` still warms."""
    idx = pd.date_range("2021-01-01", periods=n, freq="1D")
    close = pd.Series(np.linspace(100.0, 180.0, n), index=idx)
    e2v = np.isin(np.arange(n), list(e2)).astype(float)
    if hole is not None:
        e2v[hole] = np.nan
    df = pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1.0,
            "_ext_a": np.r_[np.full(40, np.nan), np.zeros(n - 40)],
            "_ext_b": np.r_[1.0, np.zeros(n - 1)],
            "_ext_e2": e2v,
        },
        index=idx,
    )
    return df, _md(df, externals=("a", "b", "e2"))


def _gt_feed(name, v=0.5):
    return ThresholdCondition(left=External(name=name), op=">", right=Constant(value=v))


_SINCE_AB = BarsSinceEvent(event=OrCondition(conditions=[_gt_feed("a", 0.0), _gt_feed("b", 0.0)]))
_BIG = Constant(value=1000.0)


def _first_true_bar(node, md):
    fired = np.flatnonzero(vz.firing_mask(node, md).to_numpy().ravel())
    return int(fired[0]) if fired.size else None


def test_negation_waits_for_the_bars_a_lagged_operand_reads():
    # E = or(a > 0, b > 0) with `a` starting at bar 40 and `b` firing once at bar 0; S =
    # bars_since_event(E). `not(S > 1000)` waits for `a` (bar 40) and its lag by 20 for bar 60.
    # The guard follows the bars the operand reads: shift and change wait for bar 60 too (reading
    # E's full-init on the CURRENT bar, `not(shift(S, 20) > 1000)` would fire from bar 40, through
    # the shift a bar where `a` still warms).
    df, md = _late_or()
    lagged = LagCondition(
        condition=NotCondition(condition=ThresholdCondition(left=_SINCE_AB, op=">", right=_BIG)),
        periods=20,
    )
    shifted = NotCondition(
        condition=ThresholdCondition(left=Shift(input=_SINCE_AB, periods=20), op=">", right=_BIG)
    )
    changed = NotCondition(
        condition=ThresholdCondition(
            left=Change(input=_SINCE_AB, periods=20, kind="diff"), op=">", right=_BIG
        )
    )
    for node in (lagged, shifted, changed):
        assert _first_true_bar(node, md) == 60, node.type
        assert not vz.undefined_mask(node, md).any(), node.type
        inner = node.condition
        np.testing.assert_array_equal(vz.fully_initialized(inner, md)[:, 0], _ref_full(inner, df))


def _min_over_shifts(series, window):
    """``min(S, shift(S, 1), …, shift(S, window − 1))`` — a trailing minimum spelled as lags."""
    out = series
    for k in range(1, window):
        out = BinaryOp(left=out, op="min", right=Shift(input=series, periods=k))
    return out


@pytest.mark.parametrize("window", [2, 3, 8, 40])
def test_negation_waits_for_the_window_an_operand_reads(window):
    # S = bars_since_event(or(a > 0, b > 0)) reads b's bar-0 event while `a` warms to bar 40, so
    # S[t] = t, and a trailing window over S reads bars where "no event" was no decided claim
    # until the whole window lies from bar 40 on, at bar 39 + window. The window aggregate, the
    # rolling condition and the same minimum spelled through shifts wait alike, and none fires:
    # the window's minimum is 40 from there on.
    df, md = _late_or()
    cut = Constant(value=39.0)
    live = np.arange(80) >= 39 + window
    for inner in (
        ThresholdCondition(
            left=RollingAgg(input=_SINCE_AB, window=window, agg="min"), op=">", right=cut
        ),
        RollingCondition(
            window=window,
            agg="all",
            condition=ThresholdCondition(left=_SINCE_AB, op=">", right=cut),
        ),
        ThresholdCondition(left=_min_over_shifts(_SINCE_AB, window), op=">", right=cut),
    ):
        node = NotCondition(condition=inner)
        np.testing.assert_array_equal(_chan(node, md)[1], live, err_msg=inner.type)
        assert _first_true_bar(node, md) is None
        np.testing.assert_array_equal(_series3(Mask(condition=inner), md)[1], live)
        np.testing.assert_array_equal(vz.fully_initialized(inner, md)[:, 0], _ref_full(inner, df))


@pytest.mark.parametrize(
    "operand",
    [
        ZScore(input=_SINCE_AB, window=5, mean_type="sma"),
        Percentile(input=_SINCE_AB, window=5),
        RollingAgg(input=_SINCE_AB, window=5, agg="mean"),
        Drawdown(input=_SINCE_AB, window=5),
        Runup(input=_SINCE_AB, window=5),
        BarsSinceExtremum(input=_SINCE_AB, extremum="max", window=5),
        RollingCorr(left=_SINCE_AB, right=Field(column="close"), window=5),
    ],
    ids=lambda node: node.type,
)
def test_negation_waits_for_every_bar_a_trailing_window_reads(operand):
    # Every trailing window over S reads S on each bar of its window: its negation starts once
    # the window lies from bar 40 on, at bar 44.
    df, md = _late_or()
    inner = ThresholdCondition(left=operand, op=">", right=_BIG)
    assert _first_true_bar(NotCondition(condition=inner), md) == 44
    np.testing.assert_array_equal(vz.fully_initialized(inner, md)[:, 0], _ref_full(inner, df))


def test_negation_waits_for_every_bar_a_stateful_operand_has_read():
    # A transform carrying state reads every bar its input has had a value on: S's values from bar
    # 0, read while `a` warmed, stay in an expanding minimum or an ema for good, so a negation over
    # either never initializes — nor over the expanding minimum's exact identity through a window
    # and a shift. A state that starts reading after the warmup is untouched: mask(E) is NaN until
    # bar 40, and an ema over it is negated from its own first value, at bar 44.
    df, md = _late_or()
    expanding = RollingAgg(input=_SINCE_AB, agg="min")
    identity = BinaryOp(
        left=RollingAgg(input=_SINCE_AB, window=40, agg="min"),
        op="min",
        right=Shift(input=expanding, periods=40),
    )
    for operand in (expanding, identity, EMA(input=_SINCE_AB, window=5)):
        inner = ThresholdCondition(left=operand, op=">", right=Constant(value=39.0))
        assert not _chan(NotCondition(condition=inner), md)[1].any(), operand.type
        np.testing.assert_array_equal(vz.fully_initialized(inner, md)[:, 0], _ref_full(inner, df))
    after = ThresholdCondition(
        left=EMA(input=Mask(condition=_SINCE_AB.event), window=5), op=">", right=_BIG
    )
    assert _first_true_bar(NotCondition(condition=after), md) == 44
    np.testing.assert_array_equal(vz.fully_initialized(after, md)[:, 0], _ref_full(after, df))


def test_negation_over_a_native_window_reads_the_feeds_prints(ohlcv):
    # A native expr's window runs over its feed's prints, which embed no condition: six prints
    # before the first bar make the windowed value live from bar 0, and its negation with it.
    timestamps = (ohlcv.index[0] - pd.to_timedelta(np.arange(6, 0, -1), unit="D")).append(
        ohlcv.index[10:20]
    )
    md = _md(ohlcv, natives={"eps": _native_prints(timestamps, np.arange(16.0) + 1.0)})
    native = Native(name="eps", expr=RollingAgg(input=External(name="eps"), window=5, agg="max"))
    node = NotCondition(condition=ThresholdCondition(left=native, op=">", right=_BIG))
    assert _first_true_bar(node, md) == 0


@pytest.mark.parametrize("snapshot", [EventValue, EventAgg])
def test_negation_waits_for_the_event_bar_a_snapshot_reads(snapshot):
    # A snapshot of S taken at an event bar where `a` still warms carries a "no event" claim that
    # is never decided: read on E's full-init at the current bar, `not(event_value(E2, S) > 1000)`
    # would fire from bar 40 off the bar-10 snapshot. Read at the event bar it waits for an event
    # after bar 40 — here bar 50. (`event_agg` reads the run from the same bar.)
    kw = {"agg": "max"} if snapshot is EventAgg else {}
    left = snapshot(event=_gt_feed("e2"), input=_SINCE_AB, **kw)
    node = NotCondition(condition=ThresholdCondition(left=left, op=">", right=_BIG))
    assert _first_true_bar(node, _late_or(e2=(10,))[1]) is None
    df, md = _late_or(e2=(10, 50))
    assert _first_true_bar(node, md) == 50
    np.testing.assert_array_equal(
        vz.fully_initialized(node.condition, md)[:, 0], _ref_full(node.condition, df)
    )


def test_negation_keeps_an_unknown_latest_event_ledgered():
    # After a hole in the event condition the latest event is unknown: the snapshot is NaN and the
    # decision over it undefined — and its negation must stay ledgered there, never turn into
    # warmup because no event bar can be read.
    df, md = _late_or(e2=(50,), hole=60)
    node = NotCondition(
        condition=ThresholdCondition(
            left=EventValue(event=_gt_feed("e2"), input=_SINCE_AB), op=">", right=_BIG
        )
    )
    undefined = vz.undefined_mask(node, md)[:, 0]
    assert undefined[60:].all() and not undefined[:60].any()
    np.testing.assert_array_equal(
        vz.fully_initialized(node.condition, md)[:, 0], _ref_full(node.condition, df)
    )


def test_de_morgan_agreement_under_staggered_warmup(ohlcv_ext):
    # not(or(not A, B)) ≡ and(A, not B), firings and ledger alike, with A warming 19 bars longer
    # than B and two holes in A's feed. Masking warmup's value without holding `not` to the WHOLE
    # operand would break it: the inner `or` reads B alone while A warms, so the left side would
    # fire on ~B through A's warmup.
    df = ohlcv_ext.copy()
    df.loc[df.index[[50, 120]], "_ext_rate"] = np.nan
    md = _md(df, externals={"rate"})
    a = ThresholdCondition(
        left=ZScore(input=External(name="rate"), window=20, mean_type="sma"),
        op="<",
        right=Constant(value=-0.5),
    )
    b = ThresholdCondition(left=Field(column="close"), op=">", right=Field(column="open"))
    lhs = NotCondition(condition=OrCondition(conditions=[NotCondition(condition=a), b]))
    rhs = AndCondition(conditions=[a, NotCondition(condition=b)])
    np.testing.assert_array_equal(
        vz.firing_mask(lhs, md).to_numpy(), vz.firing_mask(rhs, md).to_numpy()
    )
    np.testing.assert_array_equal(vz.undefined_mask(lhs, md), vz.undefined_mask(rhs, md))
    assert vz.firing_mask(rhs, md).to_numpy().any() and vz.undefined_mask(rhs, md).any()
    # while A warms (bars 0..18) `not A` has no truth value: the inner `or` is B alone (T∨U = T)
    inner = OrCondition(conditions=[NotCondition(condition=a), b])
    np.testing.assert_array_equal(
        vz.firing_mask(inner, md).to_numpy()[:19], vz.firing_mask(b, md).to_numpy()[:19]
    )


_WARM40_FALSE = ThresholdCondition(  # warms 39 bars on _rising_md, then decided False
    left=EMA(input=Field(column="close"), window=40), op="<", right=Constant(value=0.0)
)
_BOTH_FALSE = OrCondition(conditions=[_WARM40_FALSE, _LIVE_FALSE])  # init from 0, full from 39


def test_not_and_mask_wait_through_rolling_lag_and_first_true():
    # The full-init guard is carried through every condition that wraps the partially warm `or`:
    # a rolling window (its whole window), a lag (shifted), first_true (its child's).
    md = _rising_md()
    for inner, start in (
        (RollingCondition(window=5, agg="any", condition=_BOTH_FALSE), 43),
        (LagCondition(condition=_BOTH_FALSE, periods=3), 42),
        (FirstTrueCondition(condition=_BOTH_FALSE), 39),
    ):
        node = NotCondition(condition=inner)
        live = np.arange(70) >= start
        np.testing.assert_array_equal(_chan(node, md)[1], live, err_msg=inner.type)
        np.testing.assert_array_equal(vz.firing_mask(node, md).to_numpy().ravel(), live)
        np.testing.assert_array_equal(_series3(Mask(condition=inner), md)[1], live)


def test_not_waits_for_a_condition_embedded_in_its_right_operand():
    md = _rising_md()
    since = BarsSinceEvent(
        event=OrCondition(
            conditions=[
                _WARM40,
                ThresholdCondition(left=Field(column="close"), op=">", right=Constant(value=0.0)),
            ]
        )
    )
    node = NotCondition(condition=ThresholdCondition(left=Constant(value=5.0), op="<", right=since))
    np.testing.assert_array_equal(_chan(node, md)[1], np.arange(70) >= 39)
    assert not vz.firing_mask(node, md).to_numpy()[:39].any()


def _mdk(n, **feeds) -> MarketData:
    """Four flat-priced targets T0..T3; each keyword is a per-target feed ``[v_T0, …, v_T3]``
    (a constant or an array over the ``n`` bars per member)."""
    idx = pd.date_range("2022-01-01", periods=n, freq="1D")
    targets = ["T0", "T1", "T2", "T3"]
    close = pd.DataFrame(dict.fromkeys(targets, 100.0), index=idx)
    ext = {
        name: pd.DataFrame(
            {
                t: np.broadcast_to(np.asarray(v, float), (n,)).copy()
                for t, v in zip(targets, vals, strict=True)
            },
            index=idx,
        )
        for name, vals in feeds.items()
    }
    return MarketData(
        close=close, open=close, high=close, low=close, volume=None, externals=ext, targets=targets
    )


_LATE10 = np.r_[np.full(10, np.nan), np.zeros(20)]  # a member's branch that warms 10 bars


def test_not_guard_is_per_column_on_a_basket():
    # Each member's `not` waits for ITS OWN operand: T1's `a` warms 10 bars, nobody else's.
    md = _mdk(30, a=[0, _LATE10, 0, 0], b=[0, 0, 0, 0])
    node = NotCondition(condition=OrCondition(conditions=[_e("a", ">", 0.5), _e("b", ">", 0.5)]))
    fired = vz.firing_mask(node, md).to_numpy()
    assert fired[:, [0, 2, 3]].all()
    np.testing.assert_array_equal(fired[:, 1], np.arange(30) >= 10)


def test_not_waits_for_a_cross_where_on_the_members_own_column():
    # The eligibility of every member is decided True by `b` throughout, but T1's `a` branch
    # warms 10 bars: T1's `not` over its rank waits for its own `where` to be fully live.
    where = OrCondition(conditions=[_e("a", ">", 0.5), _e("b", ">", 0.5)])
    md = _mdk(30, x=[100, 90, 80, 70], a=[0, _LATE10, 0, 0], b=[1, 1, 1, 1])
    node = NotCondition(
        condition=ThresholdCondition(
            left=CrossRank(input=_X, where=where), op="<", right=Constant(value=-1.0)
        )
    )
    fired = vz.firing_mask(node, md).to_numpy()
    assert fired[:, [0, 2, 3]].all()
    np.testing.assert_array_equal(fired[:, 1], np.arange(30) >= 10)


def test_a_late_members_broadcast_breadth_cannot_fire_through_an_or():
    # cross_agg broadcasts the group's value into a member whose own input has not started — a
    # value while its init is False. A bare threshold cannot fire on it, and neither can an `or`
    # a live sibling initializes: the warming threshold has no truth value.
    late = np.r_[np.full(6, np.nan), np.ones(14)]
    md = _mdk(20, x=[1, 1, 1, late])
    never = ThresholdCondition(
        left=Calendar(field="day_of_week"), op="<", right=Constant(value=0.0)
    )
    breadth = ThresholdCondition(
        left=CrossAgg(input=_X, agg="mean"), op=">", right=Constant(value=0.0)
    )
    fired = vz.firing_mask(OrCondition(conditions=[breadth, never]), md).to_numpy()
    np.testing.assert_array_equal(fired[:, 3], np.arange(20) >= 6)
    assert fired[:, :3].all()


def test_a_series_computed_from_a_broadcast_waits_for_the_members_own_input():
    # The same guard one Series level up: a transform of cross_agg initializes only where the
    # member's own input has — guards against latching on the broadcast and firing the late
    # member first.
    late = np.r_[np.full(6, np.nan), np.ones(14)]
    md = _mdk(20, x=[1, 1, 1, late])
    smoothed = EMA(input=CrossAgg(input=_X, agg="mean"), window=2)
    v, i = vz.build_series(smoothed, md)
    assert np.isfinite(v.to_numpy()[1:6, 3]).all()  # the value is there …
    np.testing.assert_array_equal(i.to_numpy()[:, 3], np.arange(20) >= 6)  # … the init is not
    node = ThresholdCondition(left=smoothed, op=">", right=Constant(value=0.0))
    np.testing.assert_array_equal(vz.firing_mask(node, md).to_numpy()[:, 3], np.arange(20) >= 6)


def _staggered_or_md(b_values, n=30):
    """One member whose ``a`` warms 12 bars (then 0) and whose ``b`` is ``b_values``."""
    a = np.r_[np.full(12, np.nan), np.zeros(n - 12)]
    zeros = np.zeros(n)
    return _mdk(n, a=[a, zeros, zeros, zeros], b=[np.asarray(b_values, float), zeros, zeros, zeros])


def _staggered_c():
    """C = or(a > 0.5, b > 0.5) over :func:`_staggered_or_md`'s feeds."""
    return OrCondition(conditions=[_e("a", ">", 0.5), _e("b", ">", 0.5)])


def test_a_partially_warm_mask_is_warmup_even_where_c_fires():
    # T0's C fires on bars 0..3 through `b` while `a` warms (T∨U = T) — the condition tree keeps
    # those firings. The mask does not: its Trues alone, with the Falses still unknown, would be a
    # value-selected series, so it is warmup (NaN, not init) until every branch is live, and a
    # history read over it begins there ("C has not held since the mask started").
    b = np.r_[np.ones(4), np.zeros(26)]
    md = _staggered_or_md(b)
    v, i = (f.to_numpy()[:, 0] for f in vz.build_series(Mask(condition=_staggered_c()), md))
    assert np.isnan(v[:12]).all() and (v[12:] == 0.0).all()
    np.testing.assert_array_equal(i, np.arange(30) >= 12)
    assert vz.firing_mask(_staggered_c(), md).to_numpy()[:4, 0].all()
    not_since_start = ThresholdCondition(
        left=RollingAgg(input=Mask(condition=_staggered_c()), window=None, agg="max"),
        op="<",
        right=Constant(value=0.5),
    )
    np.testing.assert_array_equal(
        vz.firing_mask(not_since_start, md).to_numpy()[:, 0], np.arange(30) >= 12
    )
    # The condition-level read counts the live-branch firings: C held within the last 12 bars.
    held_lately = vz.firing_mask(
        RollingCondition(window=12, agg="any", condition=_staggered_c()), md
    )
    assert held_lately.to_numpy()[11:15, 0].all()


def test_a_nan_skipping_reader_of_a_partially_warm_mask_reads_no_selected_history():
    # C holds on bars 0..11 only through `b` while `a` warms, and is decided False from bar 12.
    # An ema over a mask that carried those Trues alone (its unknown bars skipped) would start at
    # 1.0 and read "C held lately" at bar 12 — a firing bought by how long `a` warms.
    b = np.r_[np.ones(12), np.zeros(18)]
    md = _staggered_or_md(b)
    lately = ThresholdCondition(
        left=EMA(input=Mask(condition=_staggered_c()), window=3), op=">", right=Constant(value=0.25)
    )
    assert not vz.firing_mask(lately, md).to_numpy()[:, 0].any()
    assert not vz.undefined_mask(lately, md).any()


def test_a_windowed_reader_of_a_partially_warm_mask_has_no_false_holes():
    # Decided Trues on bars 0..3 and 8..11 around unknown bars 4..7, all before every branch is
    # live: a 3-bar mean over the mask must neither read those Trues nor latch on them (the
    # unknown bars would then be ledgered holes, refusing the thesis on its own warmup) — it
    # begins once three bars of the live mask exist.
    b = np.r_[np.ones(4), np.zeros(4), np.ones(4), np.zeros(18)]
    md = _staggered_or_md(b)
    avg = RollingAgg(input=Mask(condition=_staggered_c()), window=3, agg="mean")
    v, i = (f.to_numpy()[:, 0] for f in vz.build_series(avg, md))
    assert np.isnan(v[:14]).all() and not i[:14].any() and i[14:].all()
    node = ThresholdCondition(left=avg, op=">", right=Constant(value=0.5))
    assert not vz.undefined_mask(node, md).any()


@pytest.mark.parametrize("periods", [2, 3])
def test_a_lagged_read_of_a_partially_warm_mask_has_no_false_holes(periods):
    # The mask is warmup until bar 12, its decided True two bars earlier included: a shift / change
    # reading back `periods` bars initializes once the bar it reads is live — no early latch, so
    # the unknown bar after the True is never a ledgered hole. (The lag rule itself is pinned on
    # a broadcast, which does carry values before its init.)
    b = np.zeros(30)
    b[12 - periods] = 1.0
    md = _staggered_or_md(b)
    for node in (
        Shift(input=Mask(condition=_staggered_c()), periods=periods),
        Change(input=Mask(condition=_staggered_c()), periods=periods, kind="diff"),
    ):
        thr = ThresholdCondition(left=node, op=">", right=Constant(value=-1.0))
        assert not vz.undefined_mask(thr, md)[:, 0].any(), node.type
        init = vz.build_series(node, md)[1].to_numpy()[:, 0]
        np.testing.assert_array_equal(init, np.arange(30) >= 12 + periods)


def test_basket_breadth_thins_a_member_while_its_mask_warms():
    # T0's C holds on bars 0..5 through `b` while T0's `a` warms; T1..T3's C is decided False
    # from bar 0. T0's mask is warmup until bar 12, so the breadth thins T0 out of the
    # cross-section — as it thins a late-listed member, and cross_reduced (the cross_breadth k)
    # records it — and "no member has C" reads the three live members. Counting T0 only on the
    # bars its C holds would select the members by their value.
    b = np.r_[np.ones(6), np.zeros(24)]
    md = _staggered_or_md(b)
    breadth = CrossAgg(input=Mask(condition=_staggered_c()), agg="mean")
    none_have_c = NotCondition(
        condition=ThresholdCondition(left=breadth, op=">", right=Constant(value=0.0))
    )
    fired = vz.firing_mask(none_have_c, md).to_numpy()
    assert fired[:, 1:].all()
    assert not fired[:12, 0].any() and fired[12:, 0].all()
    mask_v = vz.build_series(Mask(condition=_staggered_c()), md)[0].to_numpy()
    assert np.isnan(mask_v[:12, 0]).all() and np.isfinite(mask_v[:, 1:]).all()
    np.testing.assert_array_equal(vz.build_series(breadth, md)[0].to_numpy()[:12, 1:], 0.0)
    assert not vz.undefined_mask(none_have_c, md).any()


def test_a_broadcast_cannot_fire_a_member_whose_event_input_has_no_value_yet():
    # bars_since_event initializes on a post-warmup hole BEFORE its first event (a domain NaN —
    # log(-1) — is a hole, not warmup), so its init can precede its first value. The cross_agg
    # broadcast must still wait for the member's own first value: T1's first event is bar 25.
    n = 40
    z_early = np.r_[np.ones(2), 2.0, np.ones(n - 3)]  # first event at bar 2
    z_late = np.ones(n)
    z_late[5] = -1.0
    z_late[25] = 2.0
    md = _mdk(n, z=[z_early, z_late, z_early, z_early])
    bse = BarsSinceEvent(
        event=ThresholdCondition(
            left=UnaryOp(input=External(name="z"), op="log"), op=">", right=Constant(value=0.4)
        )
    )
    node = ThresholdCondition(
        left=CrossAgg(input=bse, agg="mean"), op=">", right=Constant(value=-1.0)
    )
    fired = vz.firing_mask(node, md).to_numpy()
    np.testing.assert_array_equal(fired[:, 1], np.arange(n) >= 25)
    assert fired[2:, [0, 2, 3]].all()


_EARLY_TRUE = np.r_[np.ones(4), np.zeros(26)]  # T0's C: decided True 0..3, unknown 4..11, False 12+


@pytest.mark.parametrize("reader", ["cross_agg", "cross_rank", "cross_demean"])
def test_a_cross_section_of_a_partially_warm_mask_has_no_false_holes(reader):
    # With the whole basket required (min_valid=4), T0's mask warming until bar 12 keeps every
    # sibling's cross output from forming — it must not latch on a cross-section T0 joins and
    # leaves, ledgering T0's warmup as the siblings' holes (decision_coverage would refuse).
    md = _staggered_or_md(_EARLY_TRUE)
    m = Mask(condition=_staggered_c())
    series = {
        "cross_agg": CrossAgg(input=m, agg="mean", min_valid=4),
        "cross_rank": CrossRank(input=m, min_valid=4),
        "cross_demean": CrossDemean(input=m, min_valid=4),
    }[reader]
    node = ThresholdCondition(left=series, op=">", right=Constant(value=-9.0))
    assert not vz.undefined_mask(node, md).any()


def test_at_least_k_of_masks_over_a_partially_warm_or_waits_and_has_no_false_holes():
    # The documented counting recipe (`mask(A) + mask(B) >= K`) over a partially warm `or`: the sum
    # is warmup until every mask is live — no value, no init, no ledgered hole before bar 12.
    md = _staggered_or_md(_EARLY_TRUE)
    total = BinaryOp(
        left=Mask(condition=_staggered_c()), right=Mask(condition=_e("b", ">", 0.5)), op="+"
    )
    v, i = (f.to_numpy()[:, 0] for f in vz.build_series(total, md))
    assert np.isnan(v[:12]).all()
    np.testing.assert_array_equal(i, np.arange(30) >= 12)
    node = ThresholdCondition(left=total, op=">=", right=Constant(value=1.0))
    assert not vz.undefined_mask(node, md).any()


def test_count_since_over_a_partially_warm_mask_has_no_false_holes():
    # event_agg(S, mask(C), sum) — "count of C since S" — started before the mask is live reads
    # its warmup (NaN poisons the run until the next event): warmup, never a ledgered hole.
    md = _staggered_or_md(_EARLY_TRUE)
    since = EventAgg(event=_e("b", ">", 0.5), input=Mask(condition=_staggered_c()), agg="sum")
    node = ThresholdCondition(left=since, op=">=", right=Constant(value=0.0))
    assert not vz.undefined_mask(node, md).any()


@pytest.mark.parametrize("cls", [CrossAgg, CrossRank])
def test_a_cross_read_of_a_partially_warm_mask_waits_for_the_members_own_full_init(cls):
    # T0's own cross output initializes only once T0's mask does.
    md = _staggered_or_md(_EARLY_TRUE)
    m = Mask(condition=_staggered_c())
    node = cls(input=m, agg="mean") if cls is CrossAgg else cls(input=m)
    i = vz.build_series(node, md)[1].to_numpy()
    np.testing.assert_array_equal(i[:, 0], np.arange(30) >= 12)
    assert i[:, 1:].all()


def _late_broadcast_md(seed=0):
    """T3's own input starts at bar 6; every member's `y` is live from bar 0."""
    rng = np.random.default_rng(seed)
    late = np.r_[np.full(6, np.nan), rng.normal(size=14)]
    return _mdk(
        20,
        x=[rng.normal(size=20), rng.normal(size=20), rng.normal(size=20), late],
        y=[rng.normal(size=20) for _ in range(4)],
    )


def test_a_correlation_with_a_broadcast_waits_for_the_members_own_input():
    # rolling_corr's derived latch: a late member's correlation with the basket breadth carries a
    # value before its own input starts, but no init (else it fires before its data begins).
    md = _late_broadcast_md()
    corr = RollingCorr(left=CrossAgg(input=_X, agg="mean"), right=External(name="y"), window=3)
    v, i = (f.to_numpy()[:, 3] for f in vz.build_series(corr, md))
    assert np.isfinite(v[2:6]).all()
    np.testing.assert_array_equal(i, np.arange(20) >= 6)


def test_every_series_reader_of_a_broadcast_waits_for_the_members_own_input():
    # The same derived latch on every branch that composes Series: a binary_op and an
    # event_value over the broadcast carry values for the late member T3 from bar 0 and
    # initialize only where T3's own input starts. A cross_rank over it does not rank T3 there
    # at all: a value carried before its input's init is no observation of T3, so T3 does not
    # enter, and its siblings rank among themselves.
    md = _late_broadcast_md()
    spread = BinaryOp(left=CrossAgg(input=_X, agg="mean"), right=External(name="y"), op="-")
    for node in (
        spread,
        EventValue(event=_e("y", ">", -9.0), input=CrossAgg(input=_X, agg="mean")),
    ):
        v, i = (f.to_numpy()[:, 3] for f in vz.build_series(node, md))
        assert np.isfinite(v[:6]).all(), node.type
        np.testing.assert_array_equal(i, np.arange(20) >= 6, err_msg=node.type)
    v, i = (f.to_numpy() for f in vz.build_series(CrossRank(input=spread), md))
    assert np.isnan(v[:6, 3]).all() and np.isfinite(v[6:, 3]).all()
    np.testing.assert_array_equal(i[:, 3], np.arange(20) >= 6)
    np.testing.assert_array_equal(np.sort(v[:6, :3], axis=1), np.tile([0.0, 0.5, 1.0], (6, 1)))


def test_a_broadcast_of_a_broadcast_waits_for_the_members_own_init():
    # The `xi` half of the cross_agg latch: T3's own input to the OUTER cross_agg (the inner
    # breadth minus its live `y`) has a VALUE from bar 0 but is initialized only where T3's `x`
    # starts (bar 6). Latching on that value alone fires T3 off the outer broadcast six bars
    # before its own data begins.
    late = np.r_[np.full(6, np.nan), np.ones(14)]
    md = _mdk(20, x=[1, 1, 1, late], y=[0.5, 0.5, 0.5, 0.5])
    spread = BinaryOp(left=CrossAgg(input=_X, agg="mean"), right=External(name="y"), op="-")
    v, i = (f.to_numpy()[:, 3] for f in vz.build_series(spread, md))
    assert np.isfinite(v).all() and not i[:6].any()  # a value before its own init
    node = ThresholdCondition(
        left=CrossAgg(input=spread, agg="mean"), op=">", right=Constant(value=0.0)
    )
    np.testing.assert_array_equal(vz.firing_mask(node, md).to_numpy()[:, 3], np.arange(20) >= 6)


def test_an_event_snapshot_of_a_broadcast_initializes_where_its_event_bar_was():
    # Four members, two (T2, T3) whose own input starts at bar 40; the only event is bar 0, where
    # the breadth broadcast into T2/T3 already reads 2.0 — a value carried while their own input
    # warms. The snapshot's init is read at the event bar, so it never initializes for them — as
    # the same predicate captured AT the event never fires:
    # `event_value(E, mask(cross_agg(X, mean) > 0)) > 0.5`. Read on the CURRENT bar, the
    # warmup-time 2.0 would turn usable from bar 40 without a new event.
    n = 80
    late = np.r_[np.full(40, np.nan), np.full(40, 3.0)]
    ev = np.r_[1.0, np.zeros(n - 1)]
    md = _mdk(n, x=[1.0, 3.0, late, late], ev=[ev, ev, ev, ev])
    breadth = CrossAgg(input=_X, agg="mean")
    snap = EventValue(event=_e("ev", ">", 0.5), input=breadth)
    v, i = (f.to_numpy() for f in vz.build_series(snap, md))
    assert (v[:, 2:] == 2.0).all() and not i[:, 2:].any()
    np.testing.assert_array_equal(i[:, :2], np.ones((n, 2), dtype=bool))
    fired = vz.firing_mask(ThresholdCondition(left=snap, op=">", right=Constant(value=0.0)), md)
    captured = EventValue(
        event=_e("ev", ">", 0.5),
        input=Mask(condition=ThresholdCondition(left=breadth, op=">", right=Constant(value=0.0))),
    )
    sig_mask = vz.firing_mask(
        ThresholdCondition(left=captured, op=">", right=Constant(value=0.5)), md
    )
    np.testing.assert_array_equal(fired.to_numpy(), sig_mask.to_numpy())
    assert fired.to_numpy()[:, :2].all() and not fired.to_numpy()[:, 2:].any()
    # the run since the event reads the same bars from the same start
    run = EventAgg(event=_e("ev", ">", 0.5), input=breadth, agg="max")
    assert not vz.build_series(run, md)[1].to_numpy()[:, 2:].any()
    # a later event, after their input started, initializes them there
    ev2 = ev.copy()
    ev2[50] = 1.0
    md2 = _mdk(n, x=[1.0, 3.0, late, late], ev=[ev2, ev2, ev2, ev2])
    i2 = vz.build_series(snap, md2)[1].to_numpy()
    np.testing.assert_array_equal(i2[:, 2], np.arange(n) >= 50)


def test_a_snapshot_whose_latest_event_turns_unknown_cannot_fire_a_members_broadcast():
    # The twin above with a domain NaN — log(−1) — in T2/T3's event condition on bar 45, after
    # the only event (bar 0) and after their own input started (bar 40). Their snapshot of the
    # breadth, taken while their input warmed, holds a VALUE through bar 44 and is then, its
    # latest event unknown, initialized with no value. The member's own input must have a finite
    # value SINCE its init: an outer cross_agg latch reading "has had a finite value" and "is
    # initialized" on different bars latches T2/T3 at 45, and the broadcast fires them where the
    # hole-free run fires them nowhere — a hole minting firings.
    n = 80
    late = np.r_[np.full(40, np.nan), np.full(40, 3.0)]
    e = np.r_[2.0, np.ones(n - 1)]  # log(2) > 0.4: the one event, bar 0
    holed = e.copy()
    holed[45] = -1.0
    event = ThresholdCondition(
        left=UnaryOp(input=External(name="e"), op="log"), op=">", right=Constant(value=0.4)
    )
    snap = EventValue(event=event, input=CrossAgg(input=_X, agg="mean"))
    node = ThresholdCondition(
        left=CrossAgg(input=snap, agg="mean"), op=">", right=Constant(value=0.0)
    )
    for e_late in (e, holed):
        md = _mdk(n, x=[1.0, 3.0, late, late], e=[e, e, e_late, e_late])
        fired = vz.firing_mask(node, md).to_numpy()
        assert fired[:, :2].all() and not fired[:, 2:].any()
        assert not vz.build_series(node.left, md)[1].to_numpy()[:, 2:].any()


@pytest.mark.parametrize("snapshot", [EventValue, EventAgg])
def test_an_unknown_latest_event_cannot_initialize_a_snapshot_whose_input_has_not_started(snapshot):
    # E = log(e) > 0.4 fires on bar 10, and a domain NaN on bar 5 (log(-1)) leaves its latest event
    # unknown over 5..9. T2/T3's own input starts at bar 40, so the bar-10 snapshot of the breadth
    # broadcast into them is taken during their warmup. Under every reading of the hole their input
    # still warms, so they stay in warmup — an unknown-latest-event arm initializing them from bar 5
    # would fire them where the hole-free run never does; T0/T1, whose input is live, ledger the
    # stretch.
    n = 80
    bars = np.arange(n)
    late = np.r_[np.full(40, np.nan), np.full(40, 3.0)]
    e = np.ones(n)
    e[10] = 2.0
    holed = e.copy()
    holed[5] = -1.0
    event = ThresholdCondition(
        left=UnaryOp(input=External(name="e"), op="log"), op=">", right=Constant(value=0.4)
    )
    kw = {"agg": "max"} if snapshot is EventAgg else {}
    node = snapshot(event=event, input=CrossAgg(input=_X, agg="mean"), **kw)
    cond = ThresholdCondition(left=node, op=">", right=Constant(value=0.0))

    def run(feed):
        md = _mdk(n, x=[1.0, 3.0, late, late], e=[feed] * 4)
        init = vz.build_series(node, md)[1].to_numpy()
        return init, vz.firing_mask(cond, md).to_numpy(), vz.undefined_mask(cond, md)

    init, fired, undefined = run(holed)
    np.testing.assert_array_equal(fired[:, 2:], run(e)[1][:, 2:])
    assert not (fired[:, 2:].any() or init[:, 2:].any() or undefined[:, 2:].any())
    for t in (0, 1):
        np.testing.assert_array_equal(init[:, t], bars >= 5)
        np.testing.assert_array_equal(undefined[:, t], (bars >= 5) & (bars < 10))
        np.testing.assert_array_equal(fired[:, t], bars >= 10)
    # an event after their input started initializes them there
    holed[50] = 2.0
    init, fired, undefined = run(holed)
    np.testing.assert_array_equal(init[:, 2], bars >= 50)
    np.testing.assert_array_equal(fired[:, 2], bars >= 50)
    assert not undefined[:, 2].any()


def test_a_series_reader_ledgers_a_snapshot_initialized_with_no_value_since_its_init():
    # The only event (bar 0) snapshots the breadth broadcast into T2/T3 while their own input
    # warms (it starts at bar 40); a domain NaN in E at bar 45 then leaves the latest event unknown
    # with their input live, so the snapshot initializes there with no value: 35 holes. A series
    # computed from it ledgers them too; counting the 2.0 carried BEFORE that init as the
    # snapshot having produced a value would leave its pending arm unarmed, `snap + 0 > 0` in
    # vacuous warmup and the 35 holes off the ledger with identical firings.
    n = 80
    bars = np.arange(n)
    late = np.r_[np.full(40, np.nan), np.full(40, 3.0)]
    e = np.ones(n)
    e[0], e[45] = 2.0, -1.0
    md = _mdk(n, x=[1.0, 3.0, late, late], e=[e] * 4)
    event = ThresholdCondition(
        left=UnaryOp(input=External(name="e"), op="log"), op=">", right=Constant(value=0.4)
    )
    snap = EventValue(event=event, input=CrossAgg(input=_X, agg="mean"))
    v, i = (f.to_numpy() for f in vz.build_series(snap, md))
    assert (v[:45] == 2.0).all() and np.isnan(v[45:]).all()
    np.testing.assert_array_equal(i[:, 2:], np.repeat((bars >= 45)[:, None], 2, axis=1))
    cond = ThresholdCondition(left=snap, op=">", right=Constant(value=0.0))
    undefined = vz.undefined_mask(cond, md)
    np.testing.assert_array_equal(undefined, np.repeat((bars >= 45)[:, None], 4, axis=1))
    fired = vz.firing_mask(cond, md).to_numpy()
    for wrapped in (
        BinaryOp(left=snap, op="+", right=Constant(value=0.0)),
        BinaryOp(left=snap, op="*", right=Constant(value=1.0)),
        UnaryOp(input=snap, op="abs"),
    ):
        np.testing.assert_array_equal(vz.build_series(wrapped, md)[1].to_numpy(), i)
        reader = ThresholdCondition(left=wrapped, op=">", right=Constant(value=0.0))
        np.testing.assert_array_equal(vz.undefined_mask(reader, md), undefined)
        np.testing.assert_array_equal(vz.firing_mask(reader, md).to_numpy(), fired)


def test_a_lagged_read_of_a_broadcast_waits_for_the_bar_it_reads():
    # `_lagged`: T3's own `x` starts at bar 6 and T3 is decided ineligible at bar 5, so the
    # breadth broadcast into T3 is 2.0 on bars 0..4 and NaN on bar 5 — all before T3's init. A
    # 2-bar shift / change initialized on the CURRENT bar's init latches at bar 6 (reading bar 4)
    # and then reads bar 5's gap at bar 7 as a ledgered hole: T3 refused on its own warmup.
    late = np.r_[np.full(6, np.nan), np.ones(10)]
    w3 = np.ones(16)
    w3[5] = 0.0
    md = _mdk(16, x=[1, 2, 3, late], w=[1, 1, 1, w3])
    breadth = CrossAgg(input=_X, agg="mean", where=_e("w", ">", 0.5))
    for node in (Shift(input=breadth, periods=2), Change(input=breadth, periods=2, kind="diff")):
        init = vz.build_series(node, md)[1].to_numpy()[:, 3]
        np.testing.assert_array_equal(init, np.arange(16) >= 8, err_msg=node.type)
        thr = ThresholdCondition(left=node, op=">", right=Constant(value=-99.0))
        assert not vz.undefined_mask(thr, md)[:, 3].any(), node.type


def test_a_series_reader_keeps_an_event_nodes_unknown_latest_event_ledgered():
    # A domain NaN in E before its first event (log(-1) at bar 5) leaves bars_since_event
    # initialized with no value until the next event (bar 20): a hole its direct readers ledger.
    # A series computed from it must ledger the same stretch rather than absorb it as its own
    # warmup, where the decided E's firings would vanish with no decision_coverage entry.
    z = np.ones(30)
    z[5], z[20] = -1.0, 2.0
    md = _ev_md(z)
    bse = BarsSinceEvent(
        event=ThresholdCondition(
            left=UnaryOp(input=External(name="z"), op="log"), op=">", right=Constant(value=0.4)
        )
    )
    unknown = (np.arange(30) >= 5) & (np.arange(30) < 20)
    for left in (bse, BinaryOp(left=bse, right=Constant(value=0.0), op="+")):
        node = ThresholdCondition(left=left, op=">=", right=Constant(value=3.0))
        np.testing.assert_array_equal(vz.undefined_mask(node, md)[:, 0], unknown, left.type)
    # an ema bridges nothing it never saw: the stretch, then its first live bar's warmup step
    ema = ThresholdCondition(left=EMA(input=bse, window=2), op=">=", right=Constant(value=3.0))
    assert vz.undefined_mask(ema, md)[:, 0][unknown].all()
    # a one-bar shift reads the stretch one bar later
    shifted = ThresholdCondition(
        left=Shift(input=bse, periods=1), op=">=", right=Constant(value=3.0)
    )
    np.testing.assert_array_equal(
        vz.undefined_mask(shifted, md)[:, 0], (np.arange(30) >= 6) & (np.arange(30) < 21)
    )


def test_a_series_reader_ledgers_a_masks_undefined_first_live_bar():
    # C = or(z > 1, close > 1000): `z` warms until bar 3, `close` is live from bar 0 with a hole
    # on bar 3 — so C is fully live from bar 3 and UNDEFINED there (F ∨ U). The mask's hole on its
    # first live bar is ledgered by a direct threshold, and a series computed from it (`1 −
    # mask(C)`, the numeric negation) ledgers it too instead of starting its warmup a bar later.
    md = _ev_md(
        [np.nan, np.nan, np.nan, 0.0, 2.0, 0.0],
        close=[100.0, 100.0, 100.0, np.nan, 100.0, 100.0],
    )
    c = OrCondition(
        conditions=[
            ThresholdCondition(left=External(name="z"), op=">", right=Constant(value=1.0)),
            ThresholdCondition(left=Field(column="close"), op=">", right=Constant(value=1e3)),
        ]
    )
    neg = BinaryOp(left=Constant(value=1.0), right=Mask(condition=c), op="-")
    for left in (Mask(condition=c), neg):
        node = ThresholdCondition(left=left, op=">", right=Constant(value=0.5))
        np.testing.assert_array_equal(
            vz.undefined_mask(node, md)[:, 0], [False, False, False, True, False, False]
        )


def test_a_persistence_read_of_a_partially_warm_mask_fires_nothing_full_knowledge_would_not():
    # While the slow branch warms, or(slow, B) is decided only when TRUE (T|U = T, F|U = U). An
    # EMA that read only those Trues would start at 1.0 and read "C persists" at the mask's first
    # live bar; it must fire nothing the full-knowledge reading (the slow branch live from bar 0,
    # at the value it takes once warm) does not.
    n = 60
    idx = pd.date_range("2021-01-01", periods=n, freq="1D")
    close = pd.DataFrame({"t": np.linspace(100.0, 160.0, n)}, index=idx)
    b = np.tile([1.0, 0.0], n // 2)
    b[38:42] = 1.0
    md = MarketData(
        close=close,
        open=close,
        high=close,
        low=close,
        volume=None,
        externals={"b": pd.Series(b, index=idx)},
        targets=["t"],
    )
    b_true = ThresholdCondition(left=External(name="b"), op=">", right=Constant(value=0.5))
    slow_warming = ThresholdCondition(
        left=EMA(input=Field(column="close"), window=40), op="<", right=Constant(value=0.0)
    )
    slow_live = ThresholdCondition(left=Field(column="close"), op="<", right=Constant(value=0.0))

    def persistent(slow):
        m = Mask(condition=OrCondition(conditions=[slow, b_true]))
        node = ThresholdCondition(left=EMA(input=m, window=5), op=">", right=Constant(value=0.9))
        return vz.firing_mask(node, md).to_numpy()[:, 0]

    extra = persistent(slow_warming) & ~persistent(slow_live)
    assert not extra.any(), np.flatnonzero(extra).tolist()


def test_mask_of_a_mask_waits_for_the_inner_operand():
    md = _rising_md()
    inner = Mask(condition=OrCondition(conditions=[_WARM40, _LIVE_FALSE]))
    outer = Mask(condition=ThresholdCondition(left=inner, op="==", right=Constant(value=0.0)))
    np.testing.assert_array_equal(_series3(outer, md)[1], np.arange(70) >= 39)
    one = ThresholdCondition(left=outer, op="==", right=Constant(value=1.0))
    assert not vz.firing_mask(one, md).to_numpy().any()


def test_clear_memo_releases_every_memo():
    import dataclasses

    md = _rising_md()
    vz.firing_mask(NotCondition(condition=OrCondition(conditions=[_WARM40, _LIVE_FALSE])), md)
    memos = [f.name for f in dataclasses.fields(md) if f.name.endswith("_memo")]
    assert "full_memo" in memos and all(getattr(md, m) for m in memos)
    md.clear_memo()
    assert not any(getattr(md, m) for m in memos)


_FEEDS = ("x1", "x2", "x3")


def _warm_md(prefixes, n=60, seed=0):
    """Three hole-free random-walk feeds, feed ``i`` NaN (warming) on its first ``prefixes[i]``
    bars — the same values for every ``prefixes``."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="1D")
    cols: dict[str, object] = {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}
    for name, k in zip(_FEEDS, prefixes, strict=True):
        x = rng.standard_normal(n).cumsum()
        x[:k] = np.nan
        cols[f"_ext_{name}"] = x
    return _md(pd.DataFrame(cols, index=idx), externals=set(_FEEDS))


def _random_condition(rng, depth):
    """A random tree over the warmup-monotone vocabulary: thresholds on the raw feeds (and on a
    ``mask`` of a subtree), ``and``/``or``/``not``, ``rolling`` and ``lag``. ``first_true`` and
    the event nodes are left out: they read the firing MASK, whose transitions a longer
    warmup can move (the documented firing-mask reading)."""
    kind = int(rng.integers(0, 7)) if depth > 0 else 0
    if kind == 0:
        return ThresholdCondition(
            left=External(name=_FEEDS[int(rng.integers(0, 3))]),
            op=str(rng.choice(["<", ">"])),
            right=Constant(value=round(float(rng.normal(0.0, 2.0)), 3)),
        )
    if kind in (1, 2):
        children = [_random_condition(rng, depth - 1) for _ in range(int(rng.integers(2, 4)))]
        return (AndCondition if kind == 1 else OrCondition)(conditions=children)
    if kind == 3:
        return NotCondition(condition=_random_condition(rng, depth - 1))
    if kind == 4:
        window = int(rng.integers(2, 5))
        agg = str(rng.choice(["any", "all", "count"]))
        return RollingCondition(
            window=window,
            agg=agg,
            min_count=int(rng.integers(1, window + 1)) if agg == "count" else None,
            condition=_random_condition(rng, depth - 1),
        )
    if kind == 5:
        return LagCondition(
            condition=_random_condition(rng, depth - 1), periods=int(rng.integers(1, 4))
        )
    return ThresholdCondition(
        left=Mask(condition=_random_condition(rng, depth - 1)),
        op=str(rng.choice(["<", ">"])),
        right=Constant(value=0.5),
    )


@pytest.mark.parametrize("seed", range(4))
def test_lengthening_a_warmup_never_adds_a_firing(seed):
    # As a property: on hole-free feeds, NaN-ing a longer prefix of ONE feed (extending its
    # warmup) may only REMOVE firings. A firing a longer warmup creates is one manufactured out
    # of warmup.
    rng = np.random.default_rng(1000 + seed)
    fired = 0
    for _ in range(60):
        node = _random_condition(rng, depth=3)
        base = [int(k) for k in rng.integers(0, 12, size=3)]
        short = vz.firing_mask(node, _warm_md(base, seed=seed)).to_numpy()
        fired += int(short.sum())
        for i in range(3):
            longer = list(base)
            longer[i] += int(rng.integers(1, 15))
            extra = vz.firing_mask(node, _warm_md(longer, seed=seed)).to_numpy() & ~short
            assert not extra.any(), (node.model_dump_json(), base, longer)
    assert fired > 0


# ---- the event algebra: mask / lag / bars_since_event / event_value / event_agg ----------


def _ev_fixture(seed: int = 5, n: int = 200, hole_at=()) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="1D")
    close = pd.Series(100 + rng.randn(n).cumsum(), index=idx)
    z = pd.Series(rng.randn(n), index=idx)
    for h in hole_at:
        z.iloc[h] = np.nan
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1000.0,
            "_ext_z": z,
        },
        index=idx,
    )


def _z_gt(v):
    return ThresholdCondition(left=External(name="z"), op=">", right=Constant(value=v))


def _c_gt(v):
    return ThresholdCondition(left=Field(column="close"), op=">", right=Constant(value=v))


_EVENT = FirstTrueCondition(condition=_z_gt(1.0))


def test_mask_parity():
    df = _ev_fixture()
    _assert_series(Mask(condition=_z_gt(0.0)), df, externals=("z",))
    _assert_series(Mask(condition=_EVENT), df, externals=("z",))


def test_lag_parity():
    df = _ev_fixture(hole_at=(50, 51, 120))
    for k in (1, 3):
        _assert_cond(LagCondition(condition=_z_gt(0.0), periods=k), df, externals=("z",))
        _assert_cond(
            AndCondition(
                conditions=[
                    RollingCondition(
                        window=4, agg="any", condition=LagCondition(condition=_z_gt(0.5))
                    ),
                    _c_gt(90.0),
                ]
            ),
            df,
            externals=("z",),
        )


def test_bars_since_event_parity():
    df = _ev_fixture(hole_at=(70, 130))
    _assert_series(BarsSinceEvent(event=_EVENT), df, externals=("z",))
    _assert_series(BarsSinceEvent(event=_z_gt(1.5)), df, externals=("z",))


def test_event_value_parity():
    df = _ev_fixture(hole_at=(30,))
    node = EventValue(
        event=_EVENT, input=Shift(input=RollingAgg(input=Field(column="high"), window=5, agg="max"))
    )
    _assert_series(node, df, externals=("z",))


@pytest.mark.parametrize("agg", ["sum", "max", "min", "mean"])
def test_event_agg_parity(agg):
    df = _ev_fixture(hole_at=(30, 90))
    node = EventAgg(event=_EVENT, input=Change(input=Field(column="close"), kind="diff"), agg=agg)
    _assert_series(node, df, externals=("z",))
    _assert_series(
        EventAgg(event=_z_gt(1.0), input=Mask(condition=_z_gt(0.0)), agg=agg), df, externals=("z",)
    )


def test_event_node_init_channel_parity():
    # The reference init (the standard latch OR "the latest event became unknown post-warmup", for a
    # snapshot where its input is initialized, and the condition's full init for mask) must match
    # the builder's init frame, hole cases included.
    df = _ev_fixture(hole_at=(3, 4, 60))
    md = _md(df, externals=("z",))
    for node in (
        Mask(condition=_z_gt(0.0)),
        BarsSinceEvent(event=_z_gt(1.5)),
        EventValue(event=_z_gt(1.5), input=Field(column="close")),
        EventAgg(event=_z_gt(1.5), input=Field(column="close"), agg="sum"),
    ):
        got = vz.build_series(node, md)[1]["t"].to_numpy()
        np.testing.assert_array_equal(got, _ref_init(node, df))


def _ev_md(z, close=None):
    n = len(z)
    idx = pd.date_range("2021-01-01", periods=n, freq="1D")
    c = pd.Series(np.asarray(close if close is not None else [100.0] * n, float), index=idx)
    df = pd.DataFrame(
        {"open": c, "high": c, "low": c, "close": c, "_ext_z": np.asarray(z, float)}, index=idx
    )
    return _md(df, externals=("z",))


def _series3(node, md):
    v, i = vz.build_series(node, md)
    return v["t"].to_numpy(), i["t"].to_numpy()


def test_mask_channels_warmup_hole_false_true():
    md = _ev_md([np.nan, np.nan, 0.0, 2.0, np.nan, 0.0, 3.0])
    v, i = _series3(Mask(condition=_z_gt(1.0)), md)
    # warmup → NaN/not init; decided False → 0.0; decided True → 1.0; a post-warmup hole → NaN
    # while INITIALIZED (so a threshold over it is undefined → the ledger)
    np.testing.assert_array_equal(v, [np.nan, np.nan, 0.0, 1.0, np.nan, 0.0, 1.0])
    np.testing.assert_array_equal(i, [False, False, True, True, True, True, True])
    cond = ThresholdCondition(left=Mask(condition=_z_gt(1.0)), op=">", right=Constant(value=0.5))
    np.testing.assert_array_equal(
        vz.undefined_mask(cond, md)[:, 0], [False, False, False, False, True, False, False]
    )


def test_mask_init_is_the_conditions_full_init():
    # An `or` initializes when ANY branch does — it fires from its live branch on bar 0 (T∨U = T)
    # — but the mask is warmup (NaN, not init) until EVERY branch is live, like `not`: a 0.0
    # claims a decided False, and a series of the partial Trues alone would be value-selected.
    md = _ev_md([np.nan, 1.0, 1.0], close=[100.0, 100.0, 100.0])
    cond = OrCondition(conditions=[_z_gt(0.5), _c_gt(50.0)])
    v, i = _series3(Mask(condition=cond), md)
    np.testing.assert_array_equal(vz.build_condition(cond, md)[1][:, 0], [1, 1, 1])
    np.testing.assert_array_equal(i, vz.fully_initialized(cond, md)[:, 0])
    np.testing.assert_array_equal(i, [False, True, True])
    np.testing.assert_array_equal(v, [np.nan, 1.0, 1.0])


def test_lag_shifts_all_three_channels_and_leading_bars_are_warmup():
    md = _ev_md([np.nan, 2.0, 0.0, np.nan, 2.0, 0.0])
    v, i, d = (
        channel[:, 0]
        for channel in vz.build_condition(LagCondition(condition=_z_gt(1.0), periods=2), md)
    )
    np.testing.assert_array_equal(v, [False, False, False, True, False, False])
    np.testing.assert_array_equal(i, [False, False, False, True, True, True])
    # the hole at bar 3 moves with the decision it affects → undefined at bar 5
    np.testing.assert_array_equal(d, [True, True, True, True, True, False])


def test_lag_periods_beyond_length_never_initializes():
    md = _ev_md([2.0, 2.0, 2.0])
    _v, i, d = (
        channel[:, 0]
        for channel in vz.build_condition(LagCondition(condition=_z_gt(1.0), periods=3), md)
    )
    assert not i.any() and d.all()
    assert not vz.firing_mask(LagCondition(condition=_z_gt(1.0), periods=3), md).to_numpy().any()


def test_bars_since_event_is_warmup_before_first_event_and_undefined_after_a_hole():
    md = _ev_md([0.0, 0.0, 5.0, 0.0, np.nan, 0.0, 5.0, 0.0])
    v, i = _series3(BarsSinceEvent(event=_z_gt(1.0)), md)
    np.testing.assert_array_equal(v, [np.nan, np.nan, 0, 1, np.nan, np.nan, 0, 1])
    np.testing.assert_array_equal(i, [False, False, True, True, True, True, True, True])
    cond = ThresholdCondition(
        left=BarsSinceEvent(event=_z_gt(1.0)), op=">=", right=Constant(value=0.0)
    )
    np.testing.assert_array_equal(vz.undefined_mask(cond, md)[:, 0], [0, 0, 0, 0, 1, 1, 0, 0])


def test_event_hole_before_first_event_is_ledgered_not_warmup():
    # A post-warmup hole in E before E ever fired: the plain value latch would read every bar as
    # warmup and absorb the hole; the init channel latches on the unknown latest event instead.
    md = _ev_md([0.0, np.nan, 0.0, 0.0])
    v, i = _series3(BarsSinceEvent(event=_z_gt(1.0)), md)
    assert np.isnan(v).all()
    np.testing.assert_array_equal(i, [False, True, True, True])


def test_event_value_nan_input_at_event_stays_nan_until_next_event():
    md = _ev_md([5.0, 0.0, 5.0, 0.0], close=[np.nan, 1.0, 2.0, 3.0])
    v, _i = _series3(EventValue(event=_z_gt(1.0), input=Field(column="close")), md)
    np.testing.assert_array_equal(v, [np.nan, np.nan, 2.0, 2.0])


def test_event_agg_poisons_until_next_event():
    md = _ev_md([5.0, 0.0, 0.0, 0.0, 5.0, 0.0], close=[1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    v, _i = _series3(EventAgg(event=_z_gt(1.0), input=Field(column="close"), agg="sum"), md)
    np.testing.assert_array_equal(v, [1.0, 3.0, np.nan, np.nan, 5.0, 11.0])


def test_event_agg_sum_keeps_a_swallowed_term_through_its_cancellation():
    # One event at bar 0 over the feed [2**54, 1, −2**54, 0, …]: from bar 2 on the exact sum is
    # 1, so `event_agg(E, X, sum) == 0` is false on every bar. The running sum is exact; a plain
    # `acc += v` loses the 1 inside 2**54 and reads 0.
    n = 80
    z = np.zeros(n)
    z[0] = 5.0
    md = _ev_md(z, close=np.r_[2.0**54, 1.0, -(2.0**54), np.zeros(n - 3)] + 1000.0)
    x = BinaryOp(left=Field(column="close"), op="-", right=Constant(value=1000.0))
    total = EventAgg(event=_z_gt(1.0), input=x, agg="sum")
    v, _i = _series3(total, md)
    assert (v[:2] == 2.0**54).all() and (v[2:] == 1.0).all()
    cond = ThresholdCondition(left=total, op="==", right=Constant(value=0.0))
    assert not vz.firing_mask(cond, md).to_numpy().any()


def test_event_agg_mask_recipes():
    # any / all / count of C since S — the three counting recipes over mask(C)
    md = _ev_md([5.0, 0.0, 0.0, 5.0, 0.0, 0.0], close=[1.0, 9.0, 1.0, 9.0, 9.0, 1.0])
    S = _z_gt(1.0)
    C = _c_gt(5.0)
    any_since = EventAgg(event=S, input=Mask(condition=C), agg="max")
    all_since = EventAgg(event=S, input=Mask(condition=C), agg="min")
    count_since = EventAgg(event=S, input=Mask(condition=C), agg="sum")
    np.testing.assert_array_equal(_series3(any_since, md)[0], [0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(_series3(all_since, md)[0], [0, 0, 0, 1, 1, 0])
    np.testing.assert_array_equal(_series3(count_since, md)[0], [0, 1, 1, 1, 2, 2])


def test_event_and_input_at_the_same_bar():
    # event and input both at t: the snapshot IS x[t] and bars_since_event is 0 — the current
    # bar is included by definition (the exclusive forms are shift/lag).
    md = _ev_md([0.0, 5.0, 0.0], close=[1.0, 7.0, 3.0])
    assert _series3(EventValue(event=_z_gt(1.0), input=Field(column="close")), md)[0][1] == 7.0
    assert _series3(BarsSinceEvent(event=_z_gt(1.0)), md)[0][1] == 0.0
    assert (
        _series3(EventAgg(event=_z_gt(1.0), input=Field(column="close"), agg="sum"), md)[0][1]
        == 7.0
    )


def test_strict_ordering_recipe():
    # A synthetic case: A and B first turn true TOGETHER at bar 2. `rolling(any, A, N)` includes
    # the current bar and fires there; `rolling(any, lag(A, 1), N)` needs A on a PRIOR bar and
    # does not.
    md = _ev_md([0, 0, 1, 0, 0, 0, 1], close=[0, 0, 1, 1, 0, 1, 0])
    A = _c_gt(0.5)
    B = _z_gt(0.5)
    loose = AndCondition(conditions=[RollingCondition(window=3, agg="any", condition=A), B])
    strict = AndCondition(
        conditions=[
            RollingCondition(window=3, agg="any", condition=LagCondition(condition=A, periods=1)),
            B,
        ]
    )
    np.testing.assert_array_equal(
        np.flatnonzero(vz.firing_mask(loose, md).to_numpy()[:, 0]), [2, 6]
    )
    np.testing.assert_array_equal(np.flatnonzero(vz.firing_mask(strict, md).to_numpy()[:, 0]), [6])


def test_event_condition_shared_by_several_nodes_is_built_once():
    # Memo keys are the canonical JSON (nested conditions included), so an event condition shared
    # by several nodes is built once and both nodes read the same channels.
    md = _md(_ev_fixture(), externals=("z",))
    ev = FirstTrueCondition(condition=_z_gt(0.5))
    entry = AndCondition(
        conditions=[
            ThresholdCondition(left=BarsSinceEvent(event=ev), op=">=", right=Constant(value=1.0)),
            ThresholdCondition(
                left=EventValue(event=ev, input=Field(column="close")),
                op="<",
                right=Field(column="close"),
            ),
        ]
    )
    calls: list[str] = []
    real = vz._build_condition

    def spy(node, md_):
        calls.append(node.model_dump_json())
        return real(node, md_)

    vz._build_condition = spy
    try:
        vz.firing_mask(entry, md)
    finally:
        vz._build_condition = real
    assert calls.count(ev.model_dump_json()) == 1


def test_sweep_axes_lag_periods_axis():
    entry = AndCondition(
        conditions=[
            RollingCondition(
                window=3, agg="any", condition=LagCondition(condition=_c_gt(1.0), periods=[1, 2])
            ),
            _c_gt(2.0),
        ]
    )
    assert iter_sweep_axes(entry) == [("lag_periods", [1, 2])]
    combos = [combo for combo, _ in iter_param_assignments(entry)]
    assert combos == [{"lag_periods": 1}, {"lag_periods": 2}]


def test_embedded_condition_sweeps_count_once_in_declared_grid():
    from seikan.dsl.schema import declared_grid_size

    # A swept cooldown inside the event condition and a swept input window are two axes, named
    # in engine order (embedded condition first) and each counted ONCE by the grid-size walk —
    # the embedded condition's sweeps are delegated to the condition walk, never double-counted.
    ev = FirstTrueCondition(condition=_c_gt(1.0), cooldown=[0, 3])
    single = ThresholdCondition(
        left=EventValue(event=ev, input=EMA(input=Field(column="close"), window=[5, 10])),
        op="<",
        right=Field(column="close"),
    )
    assert iter_sweep_axes(single) == [("first_true_cooldown", [0, 3]), ("ema_window", [5, 10])]
    assert declared_grid_size(single, 1) == 4
    # The SAME event condition written into two nodes is two OCCURRENCES of a swept param — two
    # independent axes (`first_true_cooldown`, `first_true_cooldown_2`), exactly as two swept
    # transform windows are; a shared axis is what ties them (see the `axes` field).
    entry = AndCondition(
        conditions=[
            ThresholdCondition(left=BarsSinceEvent(event=ev), op=">=", right=Constant(value=1.0)),
            single,
        ]
    )
    assert [name for name, _ in iter_sweep_axes(entry)] == [
        "first_true_cooldown",
        "first_true_cooldown_2",
        "ema_window",
    ]
    assert declared_grid_size(entry, 1) == 8


# ---- native-clock transforms ---------------------------------------------------------------


def _native_prints(timestamps, values) -> pd.Series:
    return pd.Series(np.asarray(values, float), index=pd.DatetimeIndex(timestamps))


def _ref_native(expr, prints: np.ndarray) -> np.ndarray:
    """The reference evaluation of a native expr over the print sequence: the frozen oracles of
    ``_ref_series`` applied to a one-column frame whose ``_ext_<feed>`` column is the prints."""
    frame = pd.DataFrame({"_ext_eps": prints})
    return _ref_series(expr, frame)


def _ref_align(
    out: np.ndarray, timestamps: pd.DatetimeIndex, index: pd.DatetimeIndex
) -> np.ndarray:
    """Backward asof by hand: each bar takes the latest print timestamped at-or-before it."""
    res = np.full(len(index), np.nan)
    for i, ts in enumerate(index):
        j = np.searchsorted(timestamps.to_numpy(), np.datetime64(ts), side="right") - 1
        if j >= 0:
            res[i] = out[j]
    return res


def test_native_parity_with_native_clock_reference(ohlcv):
    rng = np.random.RandomState(9)
    # ~3 prints a week, some inside one bar's day, over the bar index's span
    timestamps = pd.DatetimeIndex(
        sorted(set(ohlcv.index[0] + pd.to_timedelta(rng.randint(0, 299 * 24, 140), unit="h")))
    )
    prints = _native_prints(timestamps, rng.randn(len(timestamps)).cumsum() + 50)
    md = _md(ohlcv, natives={"eps": prints})
    eps = External(name="eps")
    exprs = [
        RollingAgg(input=eps, window=5, agg="mean"),
        EMA(input=eps, window=10),
        BinaryOp(
            left=Change(input=eps, periods=4, kind="diff"),
            op="/",
            right=RollingAgg(input=Change(input=eps, periods=4, kind="diff"), window=8, agg="std"),
        ),
        ZScore(input=eps, window=12, mean_type="ema"),
        Percentile(input=Shift(input=eps, periods=2), window=6),
        UnaryOp(input=Drawdown(input=eps, window=7), op="abs"),
        BinaryOp(left=eps, op="min", right=RollingAgg(input=eps, window=5, agg="mean")),
    ]
    for expr in exprs:
        got = vz.build_series(Native(name="eps", expr=expr), md)[0]["t"].to_numpy()
        want = _ref_align(_ref_native(expr, prints.to_numpy()), timestamps, ohlcv.index)
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-9, equal_nan=True)


def test_native_windows_count_native_prints_not_bars(ohlcv):
    # A weekly print on daily bars: rolling_agg(external, 3) needs three BARS of the ffilled feed
    # (defined from the third bar after the first print), native(rolling_agg(eps, 3)) needs three
    # PRINTS (defined from the third print's bar).
    timestamps = ohlcv.index[::7][:10]
    prints = _native_prints(timestamps, np.arange(10, dtype=float))
    df = ohlcv.copy()
    df["_ext_eps"] = prints.reindex(ohlcv.index, method="ffill")
    md = _md(df, externals=("eps",), natives={"eps": prints})
    eps = External(name="eps")
    bar = vz.build_series(RollingAgg(input=eps, window=3, agg="mean"), md)[0]["t"].to_numpy()
    nat = vz.build_series(Native(name="eps", expr=RollingAgg(input=eps, window=3, agg="mean")), md)[
        0
    ]["t"].to_numpy()
    assert int(np.argmax(np.isfinite(bar))) == 2
    assert int(np.argmax(np.isfinite(nat))) == 14
    assert nat[14] == pytest.approx(1.0) and bar[2] == pytest.approx(0.0)


def test_native_per_target_feed_evaluates_each_member_on_its_own_clock():
    idx = pd.date_range("2022-01-01", periods=12, freq="1D")
    close = pd.DataFrame({"a": 100.0, "b": 100.0}, index=idx)
    pa = _native_prints(["2022-01-02", "2022-01-05", "2022-01-09"], [1.0, 3.0, 5.0])
    pb = _native_prints(
        ["2022-01-01", "2022-01-03", "2022-01-04", "2022-01-11"], [10.0, 30.0, 50.0, 70.0]
    )
    md = MarketData(
        close=close,
        open=close,
        high=close,
        low=close,
        volume=None,
        externals={},
        targets=["a", "b"],
        externals_native={"eps": {"a": pa, "b": pb}},
    )
    got = vz.build_series(
        Native(name="eps", expr=RollingAgg(input=External(name="eps"), window=2, agg="mean")), md
    )[0]
    want_a = _ref_align(ref.rolling_agg(pa.to_numpy(), 2, "mean"), pa.index, idx)
    want_b = _ref_align(ref.rolling_agg(pb.to_numpy(), 2, "mean"), pb.index, idx)
    np.testing.assert_allclose(got["a"].to_numpy(), want_a, equal_nan=True)
    np.testing.assert_allclose(got["b"].to_numpy(), want_b, equal_nan=True)
    assert got["a"].to_numpy()[4] == pytest.approx(2.0) and got["b"].to_numpy()[3] == pytest.approx(
        40.0
    )


def test_native_hand_built_md_without_native_prints_raises_naming_the_feed(ohlcv_ext):
    md = _md(ohlcv_ext, externals=("rate",))
    with pytest.raises(ValueError, match="external feed 'rate' has no retained native prints"):
        vz.build_series(Native(name="rate", expr=EMA(input=External(name="rate"), window=3)), md)


def test_native_explicit_nan_print_is_a_hole_on_the_native_clock(ohlcv):
    timestamps = ohlcv.index[[0, 3, 6, 9, 12, 15]]
    prints = _native_prints(timestamps, [1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    md = _md(ohlcv, natives={"eps": prints})
    got = vz.build_series(
        Native(name="eps", expr=RollingAgg(input=External(name="eps"), window=2, agg="mean")), md
    )[0]["t"].to_numpy()
    # the NaN print poisons the two windows it sits in (prints 2 and 3), and stays NaN on the
    # bars those prints cover — a hole on the native clock is a hole on every bar it is aligned onto
    assert np.isnan(got[6:12]).all()
    assert got[3] == pytest.approx(1.5) and got[12] == pytest.approx(4.5)
    assert vz.build_series(
        Native(name="eps", expr=RollingAgg(input=External(name="eps"), window=2, agg="mean")), md
    )[1]["t"].to_numpy()[6]


@pytest.mark.parametrize("per_target", [False, True])
def test_native_init_latches_on_the_print_clock(ohlcv, per_target):
    # Day 0 prints -1, 1 and -1 at 00:00, 01:00 and 02:00: log's one finite print (0.0 at 01:00)
    # is superseded before any bar reads it. Days 1..9 print -1, days 10..19 print 2. Latched on
    # the ALIGNED values, the node would initialize only at bar 10, and the domain NaNs on bars
    # 1..9 would read as warmup, unledgered, though the feed's own clock has produced a value.
    # Latched on the print clock, it is initialized from bar 1 and those bars are holes; the
    # firings are the same.
    bars = np.arange(len(ohlcv))
    t0 = ohlcv.index[0]
    timestamps = [t0, t0 + pd.Timedelta(hours=1), t0 + pd.Timedelta(hours=2), *ohlcv.index[1:20]]
    prints = _native_prints(timestamps, [-1.0, 1.0, -1.0, *[-1.0] * 9, *[2.0] * 10])
    md = _md(ohlcv, natives={"x": {"t": prints} if per_target else prints})
    node = Native(name="x", expr=UnaryOp(input=External(name="x"), op="log"))
    v, i = (f["t"].to_numpy() for f in vz.build_series(node, md))
    assert np.isnan(v[:10]).all() and (v[10:] == np.log(2.0)).all()
    np.testing.assert_array_equal(i, bars >= 1)
    cond = ThresholdCondition(left=node, op=">", right=Constant(value=0.0))
    np.testing.assert_array_equal(vz.undefined_mask(cond, md)[:, 0], (bars >= 1) & (bars < 10))
    np.testing.assert_array_equal(vz.firing_mask(cond, md)["t"].to_numpy(), bars >= 10)


def test_native_stateful_transform_has_no_value_past_a_domain_hole(ohlcv):
    # `ema(log(eps), 3)` on the print clock over one negative print: the kernel skips log's NaN
    # and reads finite after it, but the node has no value from that print on, initialized, so
    # the bars it is aligned onto are holes; the bars before it are unchanged.
    values = np.arange(1.0, 21.0)
    values[10] = -1.0
    md = _md(ohlcv, natives={"eps": _native_prints(ohlcv.index[:20], values)})
    expr = EMA(input=UnaryOp(input=External(name="eps"), op="log"), window=3)
    v, i = (f["t"].to_numpy() for f in vz.build_series(Native(name="eps", expr=expr), md))
    np.testing.assert_allclose(v[:10], ref.ema(np.log(values[:10]), 3), rtol=1e-9, equal_nan=True)
    assert np.isnan(v[10:]).all()
    np.testing.assert_array_equal(i, np.arange(len(ohlcv)) >= 2)


# ---- the cross-sectional population model: where / group ---------------------------------


def _md4(x, elig=None, sector=None, n=8) -> MarketData:
    """Four flat-priced targets with per-target feeds ``x`` (constant per member), optional
    ``elig`` and ``sector`` (constant per member, or a per-member array over the bars)."""
    idx = pd.date_range("2022-01-01", periods=n, freq="1D")
    targets = ["T0", "T1", "T2", "T3"]
    close = pd.DataFrame(dict.fromkeys(targets, 100.0), index=idx)

    def feed(values):
        return pd.DataFrame(
            {
                t: np.broadcast_to(np.asarray(v, float), (n,))
                for t, v in zip(targets, values, strict=True)
            },
            index=idx,
        )

    ext = {"x": feed(x)}
    if elig is not None:
        ext["elig"] = feed(elig)
    if sector is not None:
        ext["sector"] = feed(sector)
    return MarketData(
        close=close, open=close, high=close, low=close, volume=None, externals=ext, targets=targets
    )


def _e(name, op=">=", v=1.0):
    return ThresholdCondition(left=External(name=name), op=op, right=Constant(value=v))


_X = External(name="x")
_ELIG = _e("elig")


def test_cross_membership_without_where_or_group_is_input_finiteness():
    md = _md3()
    node = CrossRank(input=ZScore(input=Field(column="close"), window=20))
    x = vz.build_series(node.input, md)[0].to_numpy(dtype=float)
    np.testing.assert_array_equal(vz.cross_membership(node, md), np.isfinite(x))
    assert vz.cross_population(node, md).all()


def test_cross_rank_where_ranks_within_the_eligible_population():
    # Values [100, 90, 80, 70], the last two eligible → ranks within {80, 70} are
    # [nan, nan, 1.0, 0.0], and the kernel sees k = 2.
    md = _md4(x=[100, 90, 80, 70], elig=[0, 0, 1, 1])
    v, i = vz.build_series(CrossRank(input=_X, where=_ELIG), md)
    np.testing.assert_array_equal(v.iloc[-1].to_numpy(), [np.nan, np.nan, 1.0, 0.0])
    np.testing.assert_array_equal(i.iloc[-1].to_numpy(), [False, False, True, True])
    assert (vz.cross_membership(CrossRank(input=_X, where=_ELIG), md).sum(axis=1) == 2).all()
    # without `where` the global ranks put 80 in the bottom half
    np.testing.assert_allclose(
        vz.build_series(CrossRank(input=_X), md)[0].iloc[-1].to_numpy(), [1.0, 2 / 3, 1 / 3, 0.0]
    )


def test_cross_rank_where_late_eligibility_feed_is_warmup_not_a_hole():
    # T0's eligibility feed starts late (leading NaN): warmup, so T0 is simply out of the
    # population there — no bar is voided and nothing is undefined.
    elig0 = np.array([np.nan, np.nan, np.nan, 1, 1, 1, 1, 1])
    md = _md4(x=[100, 90, 80, 70], elig=[elig0, 1, 1, 1])
    node = CrossRank(input=_X, where=_ELIG)
    cond = ThresholdCondition(left=node, op=">=", right=Constant(value=0.0))
    assert not vz.undefined_mask(cond, md).any()
    k = vz.cross_membership(node, md).sum(axis=1)
    np.testing.assert_array_equal(k, [3, 3, 3, 4, 4, 4, 4, 4])


def test_cross_rank_where_undefined_member_voids_the_whole_bar():
    # A post-warmup hole in ONE member's eligibility voids the bar for EVERY member (fail-closed
    # population): eligible, initialized members read undefined there. And the outer guard does
    # NOT absorb an undefined eligibility of its own (U ∧ U = U) — that hole is ledgered too.
    elig0 = np.array([1, 1, 1, np.nan, 1, 1, 1, 1])
    md = _md4(x=[100, 90, 80, 70], elig=[elig0, 0, 1, 1])
    node = CrossRank(input=_X, where=_ELIG)
    guarded = AndCondition(
        conditions=[_ELIG, ThresholdCondition(left=node, op=">=", right=Constant(value=0.8))]
    )
    undef = vz.undefined_mask(guarded, md)
    np.testing.assert_array_equal(undef[3], [True, False, True, True])
    assert undef.sum() == 3
    assert vz.cross_membership(node, md).sum(axis=1)[3] == 0
    np.testing.assert_array_equal(vz.firing_mask(guarded, md).to_numpy()[3], [False] * 4)


def test_cross_rank_where_outer_guard_makes_ineligible_decidedly_false():
    # The canonical idiom: a once-eligible member that turns ineligible reads post-init NaN from
    # the node (a bare threshold would be undefined); `and(E, …)` absorbs it as False (F ∧ U = F).
    elig3 = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    md = _md4(x=[100, 90, 80, 70], elig=[1, 1, 1, elig3])
    node = CrossRank(input=_X, where=_ELIG)
    bare = ThresholdCondition(left=node, op=">=", right=Constant(value=0.0))
    guarded = AndCondition(conditions=[_ELIG, bare])
    assert vz.undefined_mask(bare, md)[4:, 3].all()
    assert not vz.undefined_mask(guarded, md).any()
    assert not vz.firing_mask(guarded, md).to_numpy()[4:, 3].any()
    assert vz.firing_mask(guarded, md).to_numpy()[:4, 3].all()


def test_cross_rank_where_bare_threshold_leaves_a_previously_eligible_member_undefined():
    elig3 = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    md = _md4(x=[100, 90, 80, 70], elig=[1, 1, 1, elig3])
    bare = ThresholdCondition(
        left=CrossRank(input=_X, where=_ELIG), op=">=", right=Constant(value=0.0)
    )
    u = vz.undefined_mask(bare, md)
    assert u[4:, 3].all() and not u[:4].any() and not u[:, :3].any()


def test_cross_agg_where_excluded_member_reads_no_aggregate_and_inits_on_its_own_input():
    md = _md4(x=[100, 90, 80, 70], elig=[0, 1, 1, 1])
    v, i = vz.build_series(CrossAgg(input=_X, agg="mean", where=_ELIG), md)
    np.testing.assert_array_equal(v.iloc[-1].to_numpy(), [np.nan, 80.0, 80.0, 80.0])
    np.testing.assert_array_equal(i.iloc[-1].to_numpy(), [False, True, True, True])
    # a warming member INSIDE the population still sees the group's value, but cannot fire off it
    x1 = np.array([np.nan, np.nan, 90, 90, 90, 90, 90, 90])
    md = _md4(x=[100, x1, 80, 70], elig=[1, 1, 1, 1])
    v, i = vz.build_series(CrossAgg(input=_X, agg="mean", where=_ELIG), md)
    assert v.iloc[0, 1] == pytest.approx((100 + 80 + 70) / 3) and not i.iloc[0, 1]
    assert i.iloc[2, 1]


def test_cross_group_constant_label_is_bit_exact_with_ungrouped():
    md = _md3()
    for plain, grouped in (
        (
            CrossRank(input=Field(column="close")),
            CrossRank(input=Field(column="close"), group=Constant(value=7.0)),
        ),
        (
            CrossDemean(input=Field(column="close"), min_valid=3),
            CrossDemean(input=Field(column="close"), min_valid=3, group=Constant(value=1.0)),
        ),
        (
            CrossAgg(input=ZScore(input=Field(column="close"), window=10), agg="std"),
            CrossAgg(
                input=ZScore(input=Field(column="close"), window=10),
                agg="std",
                group=Constant(value=0.0),
            ),
        ),
    ):
        pv, pi = vz.build_series(plain, md)
        gv, gi = vz.build_series(grouped, md)
        assert np.array_equal(pv.to_numpy(), gv.to_numpy(), equal_nan=True)
        assert np.array_equal(pi.to_numpy(), gi.to_numpy())


def test_cross_rank_group_ranks_within_sector():
    md = _md4(x=[100, 90, 80, 70], sector=[1, 1, 2, 2])
    v = vz.build_series(CrossRank(input=_X, group=External(name="sector")), md)[0]
    np.testing.assert_array_equal(v.iloc[-1].to_numpy(), [1.0, 0.0, 1.0, 0.0])
    a = vz.build_series(CrossAgg(input=_X, agg="mean", group=External(name="sector")), md)[0]
    np.testing.assert_array_equal(a.iloc[-1].to_numpy(), [95.0, 95.0, 75.0, 75.0])


def test_cross_rank_group_nan_label_is_excluded():
    md = _md4(x=[100, 90, 80, 70], sector=[1, 1, 1, np.nan])
    node = CrossRank(input=_X, group=External(name="sector"))
    v, i = vz.build_series(node, md)
    np.testing.assert_array_equal(v.iloc[-1].to_numpy(), [1.0, 0.5, 0.0, np.nan])
    assert not i.iloc[-1, 3]
    np.testing.assert_array_equal(vz.cross_membership(node, md)[-1], [True, True, True, False])


def test_cross_rank_group_label_changes_over_time():
    sector0 = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    md = _md4(x=[100, 90, 80, 70], sector=[sector0, 1, 2, 2])
    v = vz.build_series(CrossRank(input=_X, group=External(name="sector")), md)[0].to_numpy()
    np.testing.assert_array_equal(v[0], [1.0, 0.0, 1.0, 0.0])
    np.testing.assert_array_equal(v[-1], [1.0, np.nan, 0.5, 0.0])  # T1 alone in sector 1


def test_cross_reduced_is_the_members_whose_group_cleared_the_floor_per_bar():
    # Point-in-time labels: on the first four bars T0 shares sector 1 with T1 (two members, below
    # min_valid=3) while T2/T3 sit in sector 2; from bar 4 T0 joins sector 2 (three members). The
    # kernel's finite outputs are exactly the members cross_reduced names, bar by bar.
    sector0 = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    md = _md4(x=[100, 90, 80, 70], sector=[sector0, 1, 2, 2])
    node = CrossRank(input=_X, group=External(name="sector"), min_valid=3)
    reduced = vz.cross_reduced(node, md)
    np.testing.assert_array_equal(reduced[0], [False, False, False, False])
    np.testing.assert_array_equal(reduced[-1], [True, False, True, True])
    v = vz.build_series(node, md)[0].to_numpy()
    np.testing.assert_array_equal(np.isfinite(v), reduced)
    assert vz.cross_membership(node, md).all()  # every member ENTERED on every bar


def test_cross_reduced_for_cross_agg_is_not_its_broadcast():
    # cross_agg broadcasts a cleared group's aggregate into every member of its population,
    # including one whose own input is still warming: that member carries a value it was not
    # reduced over, and k does not count it.
    x2 = np.array([np.nan] * 4 + [80.0] * 4)
    md = _md4(x=[100, 90, x2, 70], sector=[1, 1, 1, 2])
    node = CrossAgg(input=_X, agg="mean", group=External(name="sector"))
    v = vz.build_series(node, md)[0].to_numpy()
    reduced = vz.cross_reduced(node, md)
    assert np.isfinite(v[:4, 2]).all() and not reduced[:4, 2].any()
    np.testing.assert_array_equal(reduced.sum(axis=1), [2, 2, 2, 2, 3, 3, 3, 3])


def test_cross_reduced_records_a_member_thinned_while_its_mask_warms():
    # The breadth panel makes the thinning visible: T0's mask is warmup until bar 12, so the
    # cross_agg breadth reduces over T1..T3 alone until then.
    md = _staggered_or_md(np.r_[np.ones(6), np.zeros(24)])
    breadth = CrossAgg(input=Mask(condition=_staggered_c()), agg="mean")
    k = vz.cross_reduced(breadth, md).sum(axis=1)
    np.testing.assert_array_equal(k, np.where(np.arange(30) < 12, 3, 4))


def test_cross_reduced_drops_a_population_whose_reduction_overflowed():
    # A population above the floor whose std overflows emits nothing: it was not evaluated.
    md = _md4(x=[1.7e308, 1.6e308, 1.0, 2.0], sector=[1, 1, 2, 2])
    node = CrossAgg(input=_X, agg="std", group=External(name="sector"))
    v = vz.build_series(node, md)[0].to_numpy()
    reduced = vz.cross_reduced(node, md)
    np.testing.assert_array_equal(reduced, np.isfinite(v))
    np.testing.assert_array_equal(reduced[-1], [False, False, True, True])
    # Its mean is representable — only its direct sum is not — and is emitted, so it counts.
    node = CrossAgg(input=_X, agg="mean", group=External(name="sector"))
    v = vz.build_series(node, md)[0].to_numpy()
    np.testing.assert_array_equal(v[-1], [1.7e308 / 2 + 1.6e308 / 2] * 2 + [1.5, 1.5])
    np.testing.assert_array_equal(vz.cross_reduced(node, md)[-1], [True, True, True, True])
    # The demean of the same population does not overflow: it is taken about the group's own
    # offset, so its deviations (±(1.7e308 − 1.6e308)/2) are emitted, and the population counts.
    node = CrossDemean(input=_X, group=External(name="sector"))
    v = vz.build_series(node, md)[0].to_numpy()
    assert v[-1, 0] == -v[-1, 1] == pytest.approx((1.7e308 - 1.6e308) / 2.0, rel=1e-15)
    np.testing.assert_array_equal(v[-1, 2:], [-0.5, 0.5])
    np.testing.assert_array_equal(vz.cross_reduced(node, md)[-1], [True, True, True, True])


def test_cross_reduced_counts_a_demean_member_whose_own_deviation_overflowed():
    # The row mean is finite — all three entering members were reduced over — but T0's x − mean
    # overflows and the kernel NaNs T0 alone: k counts the population, never below the floor on
    # a bar the node evaluated.
    md = _md4(x=[1.79e308, -1.79e308, -1.79e308, np.nan])
    node = CrossDemean(input=_X, min_valid=3)
    v = vz.build_series(node, md)[0].to_numpy()
    assert np.isnan(v[0, 0]) and np.isfinite(v[0, 1:3]).all()
    np.testing.assert_array_equal(vz.cross_reduced(node, md)[0], [True, True, True, False])


def test_cross_rank_group_of_size_one_is_nan():
    md = _md4(x=[100, 90, 80, 70], sector=[1, 2, 2, 2])
    v = vz.build_series(CrossRank(input=_X, group=External(name="sector")), md)[0]
    assert np.isnan(v.iloc[-1, 0])


def _rotating_x(n):
    """Each bar one member reads 2, the next 1, the third 0 — so every member tops the
    cross-section on a third of the bars."""
    x = np.zeros((n, 3))
    for t in range(n):
        x[t, t % 3], x[t, (t + 1) % 3] = 2.0, 1.0
    return x


def _md_abc(n, **feeds) -> MarketData:
    idx = pd.date_range("2022-01-01", periods=n, freq="1D")
    targets = ["A", "B", "C"]
    close = pd.DataFrame(dict.fromkeys(targets, 100.0), index=idx)
    ext = {
        name: pd.DataFrame(dict(zip(targets, np.asarray(v, float).T, strict=True)), index=idx)
        for name, v in feeds.items()
    }
    return MarketData(
        close=close, open=close, high=close, low=close, volume=None, externals=ext, targets=targets
    )


def test_a_label_carried_before_its_init_labels_nobody_yet():
    # The label is a cross_agg broadcast, which carries the group's value into C from bar 0 while
    # C's own label feed starts at bar 60. A label C does not have yet must not rank C: C stays
    # out of the population on its 60 warmup bars and fires on none of them.
    n = 120
    g = np.ones((n, 3))
    g[:60, 2] = np.nan
    md = _md_abc(n, x=_rotating_x(n), g=g)
    node = CrossRank(input=External(name="x"), group=CrossAgg(input=External(name="g"), agg="mean"))
    gv, gi = (f.to_numpy() for f in vz.build_series(node.group, md))
    assert (gv[:60, 2] == 1.0).all() and not gi[:60, 2].any()  # a value before its own init
    pop = vz.cross_population(node, md)
    np.testing.assert_array_equal(pop[:, 2], np.arange(n) >= 60)
    assert pop[:, :2].all()
    v, i = (f.to_numpy() for f in vz.build_series(node, md))
    assert np.isnan(v[:60, 2]).all() and not i[:60, 2].any() and i[60:].all()
    # A and B rank between themselves until C's label starts
    np.testing.assert_array_equal(np.sort(v[:60, :2], axis=1), np.tile([0.0, 1.0], (60, 1)))
    np.testing.assert_array_equal(
        vz.cross_reduced(node, md).sum(axis=1), np.where(np.arange(n) < 60, 2, 3)
    )
    top = ThresholdCondition(left=node, op="==", right=Constant(value=1.0))
    fired = vz.firing_mask(top, md).to_numpy()
    assert not fired[:60, 2].any() and fired[60:, 2].sum() == 20
    assert not vz.undefined_mask(top, md).any()


def test_an_input_carried_before_its_init_does_not_enter_the_cross_section():
    # A nested case: C's x starts at bar 60, so the inner cross_agg broadcast + z carries a
    # finite value into C from bar 0 with no init. The outer rank does not enter it: A and B rank
    # between themselves, as the inner node's own k says, and `== 0.5` fires on none of the 60
    # warmup bars (entering C would rank them over three members, one in warmup).
    n = 120
    x_c = np.r_[np.full(60, np.nan), np.ones(60)]
    z_a = np.where(np.arange(n) % 2 == 0, 0.0, 1.0)
    md = _md_abc(n, x=np.c_[np.ones(n), np.ones(n), x_c], z=np.c_[z_a, 1.0 - z_a, np.full(n, 2.0)])
    inner = BinaryOp(
        left=CrossAgg(input=External(name="x"), agg="mean"), right=External(name="z"), op="+"
    )
    outer = CrossRank(input=inner)
    iv, ii = (f.to_numpy() for f in vz.build_series(inner, md))
    assert np.isfinite(iv[:60, 2]).all() and not ii[:60, 2].any()
    v, i = (f.to_numpy() for f in vz.build_series(outer, md))
    np.testing.assert_array_equal(v[0], [0.0, 1.0, np.nan])
    np.testing.assert_array_equal(i[0], [True, True, False])
    np.testing.assert_array_equal(v[61], [0.5, 0.0, 1.0])
    np.testing.assert_array_equal(vz.cross_reduced(outer, md), vz.cross_reduced(inner.left, md))
    fired = vz.firing_mask(ThresholdCondition(left=outer, op="==", right=Constant(value=0.5)), md)
    assert not fired.to_numpy()[:60].any() and fired.to_numpy()[60:].sum() == 60


def test_a_group_label_initialized_with_no_value_yet_is_ledgered_by_the_rank():
    # The label is a second input of the rank's derived latch. T1's label reads a
    # bars_since_event that a domain NaN (log(-1) at bar 5) left initialized with no value until
    # its first event at bar 20: T1 sits in no group there, and its rank ledgers that stretch as
    # undefined, as every other reader of the label does — never its own warmup.
    n = 30
    z1 = np.ones(n)
    z1[5], z1[20] = -1.0, 2.0
    md = _mdk(n, x=[4.0, 3.0, 2.0, 1.0], z=[2.0, z1, 2.0, 2.0])
    since = BarsSinceEvent(
        event=ThresholdCondition(
            left=UnaryOp(input=External(name="z"), op="log"), op=">", right=Constant(value=0.4)
        )
    )
    label = BinaryOp(left=since, right=since, op="-")  # 0.0 wherever the latest event is known
    gv, gi = (f.to_numpy()[:, 1] for f in vz.build_series(label, md))
    assert np.isnan(gv[:20]).all() and (gv[20:] == 0.0).all()
    np.testing.assert_array_equal(gi, np.arange(n) >= 5)
    thr = ThresholdCondition(
        left=CrossRank(input=_X, group=label), op=">=", right=Constant(value=0.0)
    )
    undefined = vz.undefined_mask(thr, md)
    np.testing.assert_array_equal(undefined[:, 1], (np.arange(n) >= 5) & (np.arange(n) < 20))
    assert not undefined[:, [0, 2, 3]].any()


def test_sweep_axes_cross_where_and_group_order_is_input_where_group():
    entry = ThresholdCondition(
        left=CrossRank(
            input=Change(input=Field(column="close"), periods=[5, 10]),
            where=RollingCondition(window=[3, 5], agg="any", condition=_e("elig")),
            group=Shift(input=External(name="sector"), periods=[1, 2]),
        ),
        op=">=",
        right=Constant(value=0.8),
    )
    assert [name for name, _ in iter_sweep_axes(entry)] == [
        "change_periods",
        "rolling_window",
        "shift_periods",
    ]


def test_iter_param_assignments_scalarizes_where_and_group():
    entry = ThresholdCondition(
        left=CrossAgg(
            input=_X,
            agg="mean",
            where=RollingCondition(window=[3, 5], agg="any", condition=_e("elig")),
            group=Shift(input=External(name="sector"), periods=[1, 2]),
        ),
        op=">",
        right=Constant(value=0.0),
    )
    combos = list(iter_param_assignments(entry))
    assert len(combos) == 4
    for combo, tree in combos:
        assert tree.left.where.window == combo["rolling_window"]
        assert tree.left.group.periods == combo["shift_periods"]


# ---- explicit-decay EW forms, robust window statistics, intraday calendar fields -----------


def test_ema_and_zscore_alpha_parity(ohlcv):
    _assert_series(EMA(input=Field(column="close"), alpha=0.06), ohlcv)
    _assert_series(EMA(input=Field(column="close"), alpha=1.0), ohlcv)
    _assert_series(ZScore(input=Field(column="close"), alpha=0.1, mean_type="ema"), ohlcv)
    # alpha = 2/(w+1) is the window form, bit for bit
    a = vz.build_series(EMA(input=Field(column="close"), alpha=2.0 / 21.0), _md(ohlcv))[0]
    w = vz.build_series(EMA(input=Field(column="close"), window=20), _md(ohlcv))[0]
    assert np.array_equal(a.to_numpy(), w.to_numpy(), equal_nan=True)


@pytest.mark.parametrize("agg", ["median", "mad"])
def test_rolling_median_and_mad_parity(ohlcv, agg):
    _assert_series(RollingAgg(input=Field(column="close"), window=9, agg=agg), ohlcv)
    _assert_series(RollingAgg(input=Change(input=Field(column="close")), window=5, agg=agg), ohlcv)


def test_a_median_of_a_level_near_the_ceiling_reads_the_level():
    # Through the evaluator: a feed held at 1e308 reads the level as its even-window median and
    # its cross-sectional median, as its mean does, and a MAD of exactly 0.0, initialized — so a
    # threshold over them is decided (a median or MAD of NaN would leave it undefined).
    md = _mdk(6, x=[1e308] * 4)
    for node, want, warm in (
        (RollingAgg(input=_X, window=2, agg="median"), 1e308, 1),
        (RollingAgg(input=_X, window=2, agg="mad"), 0.0, 1),
        (CrossAgg(input=_X, agg="median"), 1e308, 0),
    ):
        v, i = (f.to_numpy() for f in vz.build_series(node, md))
        assert (v[warm:] == want).all() and i[warm:].all(), node.type
        thr = ThresholdCondition(left=node, op=">=", right=Constant(value=0.0))
        assert (
            vz.firing_mask(thr, md).to_numpy()[warm:].all() and not vz.undefined_mask(thr, md).any()
        )


def test_robust_zscore_recipe_matches_hand_computation():
    # (x − median_N) / (1.4826 · mad_N): a flat window (mad = 0) divides by zero → NaN, no firing.
    idx = pd.date_range("2020-01-01", periods=8, freq="1D")
    close = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0, 5.0, 5.0, 5.0], index=idx)
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close}, index=idx)
    x = Field(column="close")
    med = RollingAgg(input=x, window=3, agg="median")
    mad = RollingAgg(input=x, window=3, agg="mad")
    rz = BinaryOp(
        left=BinaryOp(left=x, op="-", right=med),
        op="/",
        right=BinaryOp(left=Constant(value=1.4826), op="*", right=mad),
    )
    got = vz.build_series(rz, _md(df))[0]["t"].to_numpy()
    # bar 4: window [3, 4, 100] → median 4, |dev| [1, 0, 96] → mad 1 → (100 − 4) / 1.4826
    assert got[4] == pytest.approx(96.0 / 1.4826)
    # bar 7: window [5, 5, 5] → mad 0 → NaN (never fires)
    assert np.isnan(got[7])
    fired = vz.firing_mask(ThresholdCondition(left=rz, op=">", right=Constant(value=3.0)), _md(df))
    np.testing.assert_array_equal(fired["t"].to_numpy(), [0, 0, 0, 0, 1, 0, 0, 0])


def test_calendar_hour_minute_on_intraday_bars():
    idx = pd.date_range("2020-01-01 09:30", periods=6, freq="30min")
    close = pd.Series(100.0, index=idx)
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close}, index=idx)
    md = _md(df)
    from seikan.dsl.schema import Calendar

    np.testing.assert_array_equal(
        vz.build_series(Calendar(field="hour"), md)[0]["t"].to_numpy(), [9, 10, 10, 11, 11, 12]
    )
    np.testing.assert_array_equal(
        vz.build_series(Calendar(field="minute"), md)[0]["t"].to_numpy(), [30, 0, 30, 0, 30, 0]
    )


# ---- shared sweep axes ---------------------------------------------------------------------


def _beta_tree(n):
    from seikan.dsl.schema import AxisRef, RollingCorr

    dc = Change(input=Field(column="close"), kind="diff")
    dv = Change(input=Field(column="volume"), kind="diff")
    if isinstance(n, str):
        n = AxisRef(axis=n)
    return ThresholdCondition(
        left=BinaryOp(
            left=BinaryOp(
                left=RollingCorr(left=dc, right=dv, window=n),
                op="*",
                right=RollingAgg(input=dc, window=n, agg="std"),
            ),
            op="/",
            right=RollingAgg(input=dv, window=n, agg="std"),
        ),
        op=">",
        right=Constant(value=0.5),
    )


def test_sweep_axes_shared_axis_recorded_once_rolling_beta():
    # Three [20, 60] lists are three axes and eight cells; one shared N is one axis, two combos,
    # and every window in each scalarized tree reads combo["N"].
    entry = _beta_tree("N")
    assert iter_sweep_axes(entry, {"N": [20, 60]}) == [("N", [20, 60])]
    combos = list(iter_param_assignments(entry, {"N": [20, 60]}))
    assert [c for c, _ in combos] == [{"N": 20}, {"N": 60}]
    for combo, tree in combos:
        assert tree.left.left.left.window == combo["N"]
        assert tree.left.left.right.window == combo["N"]
        assert tree.left.right.window == combo["N"]
    # the listed form, for contrast: 8 cells
    listed = _beta_tree([20, 60])
    assert len(list(iter_param_assignments(listed))) == 8


def test_sweep_axes_shared_axis_does_not_advance_occurrence_counter():
    from seikan.dsl.schema import AxisRef

    entry = ThresholdCondition(
        left=EMA(input=EMA(input=Field(column="close"), window=[5, 10]), window=AxisRef(axis="N")),
        op=">",
        right=EMA(input=Field(column="close"), window=[3, 4]),
    )
    assert iter_sweep_axes(entry, {"N": [20, 60]}) == [
        ("ema_window", [5, 10]),
        ("N", [20, 60]),
        ("ema_window_2", [3, 4]),
    ]


def test_sweep_axes_refuse_an_axis_ref_without_axes():
    with pytest.raises(
        ValueError,
        match=r"rolling_corr.window references shared axis 'N', .*\(declared: \[\]\)",
    ):
        iter_sweep_axes(_beta_tree("N"))
    with pytest.raises(ValueError, match=r"declared: \['M'\]"):
        iter_sweep_axes(_beta_tree("N"), {"M": [20, 60]})


def test_iter_param_assignments_shared_axis_serves_constant_and_window():
    from seikan.dsl.schema import AxisRef

    entry = AndCondition(
        conditions=[
            ThresholdCondition(
                left=EMA(input=Field(column="close"), window=AxisRef(axis="N")),
                op=">",
                right=Field(column="close"),
            ),
            ThresholdCondition(
                left=Field(column="close"), op=">", right=Constant(value=AxisRef(axis="N"))
            ),
        ]
    )
    combos = list(iter_param_assignments(entry, {"N": [20, 60]}))
    assert [c for c, _ in combos] == [{"N": 20}, {"N": 60}]
    for combo, tree in combos:
        assert tree.conditions[0].left.window == combo["N"]
        assert tree.conditions[1].right.value == float(combo["N"])
        assert tree.conditions[1].right.name is None
