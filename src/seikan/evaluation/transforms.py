"""Transform dispatch layer (pure numpy + numba kernels in ``evaluation/kernels.py``).

Maps a scalar-param DSL transform node to its kernel and returns a plain 2D ``np.ndarray`` shaped
like the input (rows × targets); ``vectorize.py`` wraps those back into target-columned DataFrames.
The kernel ``*_apply`` functions already accept and return (rows × targets), so there is no
per-call fan-out here — and for the cross-sectional family (``cross_rank``/``cross_demean``/
``cross_agg``, axis=1 across the target columns) the 2-D shape is load-bearing rather than a
batching convenience: those are the kernels with no 1-D form. Params are already scalar at this
point (:func:`scalar`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np

from seikan.dsl.schema import (
    EMA,
    AxisRef,
    BarsSinceExtremum,
    Change,
    CrossAgg,
    CrossDemean,
    CrossRank,
    Drawdown,
    Percentile,
    RollingAgg,
    Runup,
    Series,
    Shift,
    UnaryOp,
    ZScore,
)
from seikan.evaluation import kernels


def _2d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr.reshape(-1, 1) if arr.ndim == 1 else arr


def scalar[T](param: T | Sequence[T] | AxisRef) -> T:
    """The scalar a sweepable param holds by the time evaluation reads it.

    Params are DECLARED ``scalar | list | AxisRef`` because the DSL lets any of them SWEEP (as a
    list, or by reading a shared axis), but ``dsl.schema.iter_param_assignments`` expands that
    grid and scalarizes every node before a kernel is ever reached. This states that the
    expansion has happened, which the declared type cannot. An optional param keeps its ``None``:
    an omitted ``window`` selects the kernel's EXPANDING form (or, on the EW nodes, the ``alpha``
    form), not a missing one.
    """
    return cast("T", param)


def transform_values(
    node: Series, values: np.ndarray, *, labels: np.ndarray | None = None
) -> np.ndarray:
    """Compute a transform over its input: (rows,) or (rows × targets) in → same shape out.

    Every transform takes a precomputed input array (built by ``vectorize.build_series`` from the
    node's ``input`` Series). ``labels`` — point-in-time group labels shaped like ``values`` — are
    legal for the cross nodes only, and reduce each cross-section within its labels
    (``kernels.cross_grouped_apply``).
    """
    raw = np.asarray(values, dtype=float)
    x = _2d(raw)
    match node:
        case EMA(window=w, alpha=a):
            out = kernels.ema_apply(x, *kernels.ema_params(scalar(w), scalar(a)))
        case ZScore(window=w, alpha=a, mean_type=mt):
            if mt == "sma":  # the SMA form always carries a window (``ZScore``'s validator)
                out = kernels.zscore_sma_apply(x, cast("int", w))
            else:
                out = kernels.zscore_ema_apply(x, *kernels.ema_params(scalar(w), scalar(a)))
        case Percentile(window=w):
            out = kernels.percentile_apply(x, scalar(w))
        case RollingAgg(window=w, agg=agg):
            out = (
                kernels.expanding_agg_apply(x, agg)
                if w is None
                else kernels.rolling_agg_apply(x, scalar(w), agg)
            )
        case Drawdown(window=w):
            out = kernels.drawdown_apply(x, scalar(w))
        case Runup(window=w):
            out = kernels.runup_apply(x, scalar(w))
        case BarsSinceExtremum(window=w, extremum=ext):
            out = kernels.bars_since_extremum_apply(x, extremum=ext, window=scalar(w))
        case Change(periods=p, kind=k):
            out = kernels.change_apply(x, scalar(p), k)
        case Shift(periods=p):
            out = kernels.shift_apply(x, scalar(p))
        case UnaryOp(op=op):
            out = kernels.unary_op_apply(x, op)
        case CrossRank(min_valid=mv) | CrossDemean(min_valid=mv) | CrossAgg(min_valid=mv):
            # Cross-sectional: ranks/demeans/aggregates ACROSS the target columns at each bar, so a
            # single-column input has no cross-section (the Thesis validator requires basket mode
            # with >= 2 targets; a hand-built MarketData can still carry one).
            if x.shape[1] < 2:
                raise ValueError(
                    f"cross-sectional transform {node.type!r} requires >= 2 targets; "
                    f"got {x.shape[1]}"
                )
            if isinstance(node, CrossAgg):
                cross_agg = node.agg

                def kernel(a: np.ndarray) -> np.ndarray:
                    return kernels.cross_agg_apply(a, cross_agg, mv)

            else:
                if isinstance(node, CrossRank):
                    fn = kernels.cross_rank_apply
                elif node.scale == "std":  # the cross-sectional z-score
                    fn = kernels.cross_zscore_apply
                else:
                    fn = kernels.cross_demean_apply

                def kernel(a: np.ndarray) -> np.ndarray:
                    return fn(a, mv)

            out = (
                kernel(x) if labels is None else kernels.cross_grouped_apply(kernel, x, _2d(labels))
            )
        case _:
            raise TypeError(f"not a transform: {node!r}")
    out = _2d(np.asarray(out, dtype=float))
    return out.reshape(-1) if raw.ndim == 1 else out
