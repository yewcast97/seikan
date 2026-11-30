"""Scale-safe numeric rules shared across the layers.

A leaf module by design: it imports ``math`` and ``numpy`` and nothing from the package, so
``describe.py`` (which may import nothing from ``evaluation/``, ``study/``, ``analysis/`` or
``checklist/``) and the engine's kernels, outcome algebra and pool statistics can share ONE rule
without a dependency between them. No numba either: no ``@njit`` kernel forms a log ratio or a
percent change, and ``describe`` must stay numba-free.

**The normal range.** :data:`MIN_NORMAL` is where it begins and :func:`is_normal` the one test
of it: the kernels' variance tests and lifted windows, the pool statistics, the CSCV split
moments and ``describe``'s std all read them, so no layer can drift from another on which
variance still carries its bits. :func:`ddof1_std` is the pools' and ``describe``'s one std.

**The log ratio.** ``ln(num/den)`` of two strictly positive finite levels is always a representable
double (its magnitude never exceeds 1455), and it is read SIGNED: the log of the larger level ``hi``
over the smaller ``lo``, negated where ``num < den``, so ``ln(a/b)`` is ``−ln(b/a)`` bit for bit and
a move and its reverse (100 → 110 → 100) sum to exactly 0 — read in its own direction each quotient
rounds on its own, and the cycle sums to a positive mean log return the support floor grades and a
rolling-mean sign predicate fires on. A longer cycle (100 → 110 → 120 → 100) cancels only to
rounding, as any sum of rounded terms does.

The log is ``log1p`` of the larger level's relative EXCESS over the smaller, ``(hi − lo) / lo`` —
the percent change's own read (below), the correctly rounded quotient wherever ``hi ≤ 2·lo`` — and
``log1p`` of a non-negative argument passes at most its relative rounding through (condition number
≤ 1), so the log carries a RELATIVE rounding however small the move (measured within 1.4 ulps of
exact across every binade), where ``ln(fl(hi/lo))`` rounds the quotient at the ulp of 1 first: an
ABSOLUTE rounding of up to 2**-53 under every move, enough to read a small move's log above its own
percent change (``ln(1 + r) ≤ r`` wherever ``r`` exceeds −1).

The excess is 0 or at least 2**-53, so it never underflows; past the double range it overflows to
``inf`` exactly where the quotient does (``1e200`` over ``1e-200``: there ``hi − lo`` is ``hi``),
and there the difference of logs ``ln(hi) − ln(lo)``, which never leaves the range, stands in: the
excess's log, non-finite, would censor an outcome whose true value is finite. Neither the quotient's
log nor the difference of logs may stand in anywhere else: each reads other bits on almost every
ordinary pair.

Each twin keeps its callers' log implementations (``math.log1p`` and ``math.log`` for the scalar
reads, ``np.log1p`` and ``np.log`` for the array reads), which need not agree to the last bit: numpy
picks its kernel by CPU, and its AVX-512 Linux build reads Intel's SVML ``log1p``, an ulp off the C
library's on some pairs. Tests pin each twin to the rule in its own library, bit for bit, and the
twins to within an ulp of each other.

**The percent change.** :func:`pct_change` forms ``(num − den) / den``, never ``num/den − 1``, which
rounds the quotient at the ulp of 1 before the exact subtraction — an ABSOLUTE rounding of up to
2**-53 on a change under +100% however small it is, so a rise and the mirror fall off one base would
average to a positive mean the support floor grades and a rolling-mean sign predicate fires on. The
difference is exact wherever ``den/2 ≤ num ≤ 2·den`` (Sterbenz — every move from −50% to +100%), so
there the change is the correctly rounded quotient and the rise and its mirror fall cancel exactly;
beyond it, two roundings of RELATIVE size. Three moves off one base whose exact changes cancel
(+10%, +20%, −30%) cancel only to rounding, as any sum of rounded terms does. On positive levels the
difference cannot overflow, and the quotient leaves the double range exactly where ``num/den`` does
(an underflow reads −1.0).

Positive finite levels are the CALLERS' guard (both ratio algebras are positive-domain, and each
caller already refuses or masks a non-positive endpoint); on them the log ratio is always finite,
and the percent change wherever its quotient is.
"""

from __future__ import annotations

import math
from typing import overload

import numpy as np
import numpy.typing as npt

#: The smallest positive NORMAL double, ``2**-1022`` (2.2250738585072014e-308): a value at or
#: above it keeps all 53 significant bits, one below it fewer — a variance there is no longer an
#: estimate of any dispersion. The one definition every layer reads (see the module note).
MIN_NORMAL: float = float(np.finfo(np.float64).tiny)


@overload
def is_normal(x: float) -> bool: ...
@overload
def is_normal(x: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]: ...
def is_normal(x: float | npt.NDArray[np.float64]) -> bool | npt.NDArray[np.bool_]:
    """``x`` is a positive NORMAL double (elementwise on an array) — a variance, or a power or
    product of variances, that carries its full precision: False on 0.0, a subnormal, ``inf`` and
    NaN. Past the range it is ``inf``, and every quotient by it a FINITE 0.0; below it the squared
    deviations it sums (deviations under ~1.5e-154) round to multiples of the smallest subnormal or
    to 0.0, so it has lost its significant bits — no estimate of a dispersion, and a varying pool's
    0.0 is not zero dispersion either. The pools read a statistic off such a variance as NaN → null
    on both sides. The kernels do so past the range and LIFT a window back into it from below
    (``evaluation.kernels``): the series they read are derived and decay there from ordinary data
    (an ``ema`` of a change over a held stretch), where a pool reads measured returns, which reach
    it only off input data at that scale."""
    return (x >= MIN_NORMAL) & (x < math.inf)


@overload
def midrange(lo: float, hi: float) -> float: ...
@overload
def midrange(
    lo: npt.NDArray[np.float64], hi: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]: ...
def midrange(
    lo: float | npt.NDArray[np.float64], hi: float | npt.NDArray[np.float64]
) -> float | npt.NDArray[np.float64]:
    """The midpoint of ``[lo, hi]``, each end halved BEFORE the sum, so it is finite for any two
    finite ends and no value between them lies farther from it than the double range holds.

    The OFFSET a dispersion is computed about — :func:`ddof1_std`, and row by row (the array form)
    the kernels' cross-sections. A value's deviation from it is exact wherever the values lie within
    a factor of two of it, so a spread at the level's ulp keeps its bits, where one about the
    ROUNDED raw mean carries that mean's rounding."""
    return hi / 2.0 + lo / 2.0


def ddof1_std(v: np.ndarray) -> float:
    """The ddof=1 std of n ≥ 2 finite values, exactly 0.0 when every one is equal — the computed
    mean of a constant DECIMAL pool is not the constant, and ``np.std`` would read its rounding
    residue (~1e-17) as dispersion. 0.0 is reserved for that pool: a VARYING pool whose variance is
    not a normal double (:func:`is_normal` — deviations below ~1.5e-154 or past ~1.3e154) has no
    representable dispersion here: NaN, never a zero or an infinite dispersion (``describe``
    rescales that pool instead of refusing it).

    The variance is the two-pass form about the pool's OWN offset, its range midpoint: ``np.var`` of
    ``v − c`` (:func:`midrange` says why)."""
    lo, hi = float(np.min(v)), float(np.max(v))
    if hi == lo:
        return 0.0
    # Deviations past ~1.3e154 overflow the variance (a sum past the range, its mean first):
    # `is_normal` decides that read, so the overflow is an expected input here, never a warning.
    with np.errstate(over="ignore", invalid="ignore"):
        var = float(np.var(v - midrange(lo, hi), ddof=1))
    return math.sqrt(var) if is_normal(var) else math.nan


def integer_terms(values: list[float]) -> tuple[list[int], int]:
    """``(nums, den)``: each finite double ``values[i]`` as the integer ``nums[i]`` over ONE
    power-of-two denominator ``den`` — ``float.as_integer_ratio`` reads every double as ``p/q``
    with ``q`` a power of two, and ``den`` is the largest ``q`` (1 on no values). Sums, squares
    and products of the values are then integer arithmetic, exact at any magnitude, and a
    quotient of two such integers is correctly rounded by Python's true division, which raises
    ``OverflowError`` past the double range — the exact moments the HAC's per-bar deviation sums,
    CSCV's split variances, the bootstrap's draw means and the legs' regression read
    (``analysis``), and ``describe``'s volume mean."""
    ratios = [v.as_integer_ratio() for v in values]
    den = max((q for _, q in ratios), default=1)
    return [p * (den // q) for p, q in ratios], den


def log_ratio(num: float, den: float) -> float:
    """The log ratio ``ln(num/den)`` of the module note, by ``math.log1p`` and ``math.log``: signed,
    so ``log_ratio(a, b) == −log_ratio(b, a)`` bit for bit. ``num``/``den`` strictly positive and
    finite (the caller's guard); never raises or warns on them, numpy scalars included: both are
    read as Python floats (an exact conversion), whose division overflows to ``inf`` silently where
    ``np.float64``'s warns."""
    num, den = float(num), float(den)
    hi, lo = max(num, den), min(num, den)
    r = (hi - lo) / lo
    v = math.log1p(r) if r < math.inf else math.log(hi) - math.log(lo)
    return -v if num < den else v


def log_ratio_array(
    num: npt.NDArray[np.float64], den: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """The elementwise twin of :func:`log_ratio` by ``np.log1p`` and ``np.log`` — the same rule
    per element, under numpy broadcasting (0-d operands included: the result is always an array).
    Never warns: an element off the positive domain (a non-positive or NaN level) comes back as an
    unspecified value — NaN, ±inf, or a finite number where two negative levels make a positive
    quotient — for the caller's own positivity mask to discard."""
    n, d = np.broadcast_arrays(np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64))
    down = n < d
    hi, lo = np.where(down, d, n), np.where(down, n, d)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        r = (hi - lo) / lo
        # `asarray`: a no-op on the array ``np.log1p`` returns for array operands (same object,
        # same bits), a writable 0-d array for the numpy scalar it returns for 0-d ones — so the
        # fallback below can always assign into it.
        v: npt.NDArray[np.float64] = np.asarray(np.log1p(r))
        past = ~(r < np.inf)
        if past.any():
            v[past] = np.log(hi[past]) - np.log(lo[past])
    out: npt.NDArray[np.float64] = np.where(down, -v, v)
    return out


def pct_change(num: npt.ArrayLike, den: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """The percent change ``(num − den) / den`` (the module note says why it is formed so),
    elementwise under numpy broadcasting — scalar operands included, whose result is a 0-d
    array. Never warns: an element off the positive domain, or a quotient past the double range,
    comes back as whatever IEEE arithmetic makes of it, for the caller's own positivity and
    finiteness masks to discard."""
    n = np.asarray(num, dtype=np.float64)
    d = np.asarray(den, dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        out: npt.NDArray[np.float64] = np.asarray((n - d) / d)
    return out
