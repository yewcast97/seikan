"""The circular-shift rotation null and the two reliability passes composed on it."""

from __future__ import annotations

import math
from typing import TypedDict

import numpy as np

from seikan.analysis._hac import newey_west_mean, nonoverlap_count
from seikan.analysis._pools import EPS, PoolKey, ReliabilityPool

_NAN = float("nan")


class ReliabilityRead(TypedDict):
    """One pool's overlap-aware inference — the per-pool value of
    ``reliability_summary``/``pooled_reliability_summary``, merged into each cell's per-target (or
    pooled) panel by ``study.runner``. ``rot_n_null`` is the number of DEFINED shifts the pool's
    null was formed over, the mask's geometry (:func:`_tail_p`).
    """

    rot_p: float
    rot_n_null: int
    t_hac: float
    hac_se: float
    n_nonoverlap: int


class ReliabilitySummary(TypedDict):
    """The reliability pass's return — ``analysis.stats.reliability_summary`` (one read per
    target's pool, keyed by the cell key and the target) and ``pooled_reliability_summary`` (one
    read per basket cell's pooled pool, keyed by the cell key alone): a ``PoolKey`` either way.
    A pool that never fired has NO entry: the runner tracks the DECLARED grid separately, so a
    missing key reads as "no firings", never as "dropped". ``n_shifts`` is the rotation null's
    shift count, which the runner stamps as ``summary["rotation"]`` — the smallest attainable
    ``rot_p`` is ``1/(1 + n_shifts)``.
    """

    per_pool: dict[PoolKey, ReliabilityRead]
    n_shifts: int


#: The constant of the rotation null's tie band. Each FFT-computed cross-correlation value
#: ``num[tau]`` carries a rounding error of order ``ε · log2(T) · ‖f‖₂ · √k`` (``f`` the
#: zero-filled forward column, ``k`` the mask's firing count — Higham's forward-error envelope for
#: an FFT convolution: two forward transforms, a product, an inverse; the inverse term is an
#: estimate that assumes the rounding errors spread across the outputs, not a rigorous
#: per-element bound). Measured per-value errors stay below ~3x that unscaled envelope in every
#: configuration tried (constant, dense-mask columns — the ones the band exists for — are the
#: worst case), so ``C = 16`` keeps a margin of at least ~5x. The band is ABSOLUTE and scales with
#: the column's 2-norm — the transform's own error does — which on return columns is ~1e-13 to
#: 1e-11 of the return scale, far below the O(σ/√k) spacing of any null with real dispersion. It
#: is formed, like the transform, in the column's unit frame (:func:`_ffts_for`).
_FFT_TIE_C = 16.0

#: One forward column's rotation inputs, in its UNIT FRAME (:func:`_ffts_for`): the two spectra
#: of :func:`_fwd_ffts`, the framed column's 2-norm, and the frame's exponent ``e`` (the column
#: is ``fwd · 2**-e``).
type _Spectra = tuple[np.ndarray, np.ndarray, float, int]


def _fft_tie_band(n: int, f_norm: float, n_fire: int) -> float:
    """The absolute error envelope of one member's FFT-computed ``num[tau]`` (any ``tau``), for a
    column of 2-norm ``f_norm`` — a unit-frame column's, at most ``√n``."""
    return _FFT_TIE_C * EPS * math.log2(n) * f_norm * math.sqrt(n_fire)


def _fwd_ffts(fwd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(rfft(zero-filled fwd), rfft(finite indicator))`` — the two forward-side spectra of the
    circular cross-correlations in :func:`_rotation_num_den`.

    A function of the forward column ALONE, so pools sharing a (horizon, target) share it
    (:func:`_ffts_for` keeps one per distinct column).
    """
    fwd = np.asarray(fwd, dtype=float)
    finite = np.isfinite(fwd)
    f = np.where(finite, fwd, 0.0)
    valid = finite.astype(float)
    return np.fft.rfft(f), np.fft.rfft(valid)


def _rotation_num_den(
    mask: np.ndarray, f_fft: np.ndarray, valid_fft: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """The two circular cross-correlation channels of one firing mask against precomputed
    forward-side spectra — the pair ``num[tau] = Σ_t roll(mask, tau)[t] · zerofilled(fwd)[t]`` and
    ``den[tau] = Σ_t roll(mask, tau)[t] · finite(fwd)[t]``, every shift at once: the circular
    cross-correlation ``r[tau] = sum_t s[(t-tau) mod T] * x[t]`` (== ``sum(roll(s, tau) * x)``) is
    ``irfft(rfft(x) * conj(rfft(s)))``. ``means[tau] = num[tau] / den[tau]`` is the conditional mean
    under shifting the mask by ``tau`` (``tau = 0`` the observed, no-shift value), the denominator
    recomputed per shift so NaN forward bars are handled correctly. Kept as the two raw channels so
    the POOLED null (:func:`pooled_reliability_summary`) can sum ``num``/``den`` ACROSS members
    before the one division — the same FFT code either way, never duplicated. ``den`` counts
    coincidences, an integer the transform only approximates (residue ~1e-13), so it is returned
    ROUNDED — exact, like the count it is."""
    s = (np.asarray(mask) > 0).astype(float)
    s_conj = np.conj(np.fft.rfft(s))
    num = np.fft.irfft(f_fft * s_conj, n=n)
    den = np.rint(np.fft.irfft(valid_fft * s_conj, n=n))
    return num, den


def _ffts_for(fwd: np.ndarray, by_column: dict[bytes, _Spectra]) -> _Spectra:
    """The content-keyed FFT lookup both reliability passes share: one transform per DISTINCT
    forward series, keyed by its bytes (immune to synthetic inputs whose nominal key fields do
    not determine the column; the O(T) key is cheap beside the FFT it saves).

    The transform runs in the column's UNIT FRAME: ``fwd · 2**-e``, ``e`` the ``frexp`` exponent
    of its largest finite magnitude (0 for a column of zeros), so that magnitude lies in
    ``[0.5, 1)``. The FFT is bit-exactly equivariant under a power-of-two scaling that leaves its
    arithmetic in range, so every column the raw transform could carry reads the same comparisons
    in the frame, and the rest stay in range: raw, a column near the double ceiling overflows its
    partial sums, and a SUBNORMAL one runs the transform on values of a few bits, its ties read
    as rounding noise. Scaling up never rounds; scaling down drops only bits far inside the
    transform's own error. Returns the two spectra of the framed column, its 2-norm (the scale of
    their rounding error: the root of its squares' correctly rounded sum, one double in any bar
    order) and ``e``."""
    fkey = fwd.tobytes()
    ffts = by_column.get(fkey)
    if ffts is None:
        finite = np.isfinite(fwd)
        e = math.frexp(float(np.max(np.abs(fwd[finite]), initial=0.0)))[1]
        framed = np.ldexp(fwd, -e)
        x = np.where(finite, framed, 0.0)
        f_norm = math.sqrt(math.fsum((x * x).tolist()))
        ffts = by_column[fkey] = (*_fwd_ffts(framed), f_norm, e)
    return ffts


def _tail_p(
    observed: float,
    null: np.ndarray,
    tol_obs: float = 0.0,
    tol_null: np.ndarray | None = None,
) -> tuple[float, int]:
    """One-sided right-tail p with the (1+·)/(1+·) small-sample correction, and the number of
    DEFINED null values it was formed over. NaN-safe: an undefined shift (the rotated mask lands on
    no finite forward bar) drops out of the null, so the p's own floor is ``1/(1 + n_null)`` — the
    pool's ``rot_n_null``. An observed mean past the double range (its sum overflowed) is no
    observation either: NaN, never the p floor an ``inf`` would claim above every finite null value.

    ``tol_obs`` / ``tol_null`` are the absolute error tolerances of the observed and of each null
    value (estimated envelopes — see ``_FFT_TIE_C`` — not rigorous bounds): a null value within
    their sum below the observed one is a TIE the arithmetic cannot resolve, and ties count as
    ``>=`` — conservative by construction (a band can only raise p). Zero by default, the exact
    comparison."""
    null = np.asarray(null, dtype=float)
    keep = np.isfinite(null)
    band = tol_obs + (0.0 if tol_null is None else np.asarray(tol_null, dtype=float)[keep])
    null = null[keep]
    n_null = int(null.shape[0])
    if n_null == 0 or not math.isfinite(observed):
        return _NAN, n_null
    return float((1.0 + np.sum(null >= observed - band)) / (1.0 + n_null)), n_null


def _reliability_read(
    members: list[ReliabilityPool],
    length: int,
    shifts: np.ndarray,
    spectra_by_column: dict[bytes, _Spectra],
) -> ReliabilityRead:
    """ONE overlap-aware read over a member list — the shared kernel of both reliability passes.

    The per-target pass hands in a single pool (G = 1, where the accumulate-then-divide rotation
    arithmetic reduces exactly to the direct division: ``0.0 + x`` is ``x`` in IEEE-754 for every
    finite ``x``, and the ``> 0.5`` denominator guard covers the rest); the pooled pass hands in a
    cell's members, whose rotation numerators/denominators SUM across the group (the common-shift
    null) and whose closed rows concatenate into one pooled pool.

    The rotation means live in ONE frame, the largest member's unit frame (:func:`_ffts_for`;
    a member of zeros sets none): each member's numerator and tie band come into it by an exact
    power of two, the counts ``den`` are scale-free, and so is the p — nothing is scaled back.
    No mean in the frame can leave the double range (each member's column is bounded by 1).

    Ties are judged within the transform's rounding: each member's ``num`` carries an error well
    inside :func:`_fft_tie_band` at every shift (an estimated envelope with a safety factor, see
    ``_FFT_TIE_C``), the bands add across members, and the exact (rounded) ``den`` divides the
    sum — so a forward series of identical returns, whose every shift ties the observed mean
    exactly, reads ``rot_p == 1`` at any scale, not the coin flips of its rounding residue.
    """
    h = int(members[0]["h"])  # shared across the group: a swept horizon rides the key prefix
    fwds = [np.asarray(pool["fwd_col"], dtype=float) for pool in members]
    spectra = [_ffts_for(fwd, spectra_by_column) for fwd in fwds]
    frame = max((e for _, _, f_norm, e in spectra if f_norm > 0.0), default=0)
    num_sum = np.zeros(length)
    den_sum = np.zeros(length)
    tol_num = 0.0
    bars_parts: list[np.ndarray] = []
    rets_parts: list[np.ndarray] = []
    for pool, fwd, (f_fft, valid_fft, f_norm, e) in zip(members, fwds, spectra, strict=True):
        mask = np.asarray(pool["mask_col"])
        num, den = _rotation_num_den(mask, f_fft, valid_fft, length)
        num_sum += np.ldexp(num, e - frame)
        den_sum += den
        band = _fft_tie_band(length, f_norm, int(np.count_nonzero(mask > 0)))
        tol_num += math.ldexp(band, e - frame)
        t_closed = np.flatnonzero((mask > 0) & np.isfinite(fwd))
        bars_parts.append(t_closed)
        rets_parts.append(fwd[t_closed])
    defined = den_sum > 0.5
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(defined, num_sum / den_sum, _NAN)
        tol = np.where(defined, tol_num / den_sum, _NAN)
    # Every DEFINED shift's mean is finite in the frame (each member's column is bounded by 1
    # there, and a defined `den` is at least 1), so the null's size is the count of defined
    # shifts — the mask's geometry, off the exact, rounded `den`.
    rot_p, rot_n_null = _tail_p(float(means[0]), means[shifts], float(tol[0]), tol[shifts])
    bars = np.concatenate(bars_parts)
    rets = np.concatenate(rets_parts)
    n_nonoverlap = nonoverlap_count(bars, h)
    t_hac, hac_se = newey_west_mean(rets, bars, h)
    return {
        "rot_p": rot_p,
        "rot_n_null": rot_n_null,
        "t_hac": t_hac,
        "hac_se": hac_se,
        "n_nonoverlap": int(n_nonoverlap),
    }


def reliability_summary(pools: list[ReliabilityPool], length: int) -> ReliabilitySummary:
    """Per-pool overlap-aware inference over the declared grid — one independent descriptive read
    per (param combo × horizon × target), as a :class:`ReliabilitySummary`. Not a selector: nothing
    here compares cells.

    Every entry of ``pools`` (a :class:`ReliabilityPool`) is measured on its OWN firing mask against
    its OWN circular-shift null, so adding a cell to the grid changes no other cell's numbers, and
    no cross-target statistic is formed here. ``rot_p`` is the one-sided right-tail p of the
    observed conditional mean against that null, where the forward-return series is FIXED and only
    the firing mask rotates, preserving the firing count, the temporal clustering AND the overlap
    structure exactly; ``rot_n_null`` counts the shifts DEFINED for this mask (a shift whose rotated
    mask lands on no finite forward bar contributes nothing); ``t_hac``/``hac_se`` and
    ``n_nonoverlap`` are :func:`newey_west_mean` and :func:`nonoverlap_count` over the pool's closed
    rows.

    The null uses ALL ``length − 1`` non-identity circular shifts: the FFT in
    :func:`_rotation_num_den` computes every shift anyway, and a deterministic evenly-spaced
    subsample suffers residue aliasing (on periodic masks whole shift phases go missing from the
    null). What these estimators do not certify is ``contract.METRIC_ROLES_DOC["caveats"]``
    (``rot_p``, ``t_hac``).

    Memory: one pair of spectra is kept per distinct forward column (per horizon × target), and one
    ``(length,)`` null array is live at a time (each pool's shifts collapse to a tail probability
    immediately).
    """
    empty: ReliabilitySummary = {"per_pool": {}, "n_shifts": 0}
    if not pools or length < 3:
        return empty
    shifts = np.arange(1, length, dtype=int)
    n_shifts = shifts.shape[0]

    per_pool: dict[PoolKey, ReliabilityRead] = {}
    # One transform per distinct forward series (`_ffts_for`'s content key): combo siblings
    # sharing a (horizon, target) pass in identical `fwd_col` content.
    spectra_by_column: dict[bytes, _Spectra] = {}
    for pool in pools:
        per_pool[tuple(pool["key"])] = _reliability_read([pool], length, shifts, spectra_by_column)

    return {
        "per_pool": per_pool,
        "n_shifts": int(n_shifts),  # shifts actually used — min achievable p = 1/(1+n_shifts)
    }


def pooled_reliability_summary(pools: list[ReliabilityPool], length: int) -> ReliabilitySummary:
    """Basket-mode sibling of :func:`reliability_summary`: ONE pooled overlap-aware read per
    (param combo × horizon), over the union of that cell's member (target) pools.

    Consumes the SAME entries, grouped by ``key[:-1]`` — the cell key — in first-seen order; a
    group's members share one ``h`` by construction (a swept horizon rides the prefix). The runner
    hands it the basket's own roster — every FIRED member's complete mask, closed rows or not, a
    superset of the per-target pass's closed-only pools — so a member with no closed row (every
    firing censored — past the data end or by a hole — or its only firing on the final bar) still
    rotates with the block while adding nothing to the rows.

    ``rot_p`` — the COMMON-SHIFT rotation null: one shift ``tau`` rotates EVERY member's mask as a
    block, which keeps the per-bar cross-sectional firing pattern independent per-member shifts
    would scramble. Computed as ``pooled_means[tau] = Σ_g num_g[tau] / Σ_g den_g[tau]`` from the
    same per-member FFT spectra as the per-target null (:func:`_rotation_num_den`; the spectra are
    kept by ``fwd`` content, so members sharing a forward column share its transforms), defined
    where the POOLED denominator clears the same ``> 0.5`` guard; same shift set ``1..length−1``,
    same :func:`_tail_p`.

    ``t_hac`` / ``hac_se`` — :func:`newey_west_mean` over the CONCATENATED member rows (closed
    bars/returns appended in cells-list order, which the runner fixes as target-declaration order),
    whose same-bar rows are one cluster there; under ``cross_mean`` the runner replaces the pair
    with :func:`~seikan.analysis._hac.cross_mean_pooled_hac`. ``n_nonoverlap`` —
    :func:`nonoverlap_count` over the concatenated firing bars: the SAME greedy non-overlapping
    kernel as everywhere else in the engine, deliberately NOT the episode count, so ``n_nonoverlap``
    keeps one meaning (a duplicate bar adds nothing to a greedy non-overlap count).

    Returns a :class:`ReliabilitySummary` keyed by the cell key; the empty/too-short guard mirrors
    :func:`reliability_summary`. Grouping is structural, so adding a cell to the grid changes no
    other cell's pooled numbers: the same independence invariant as the per-target pass.
    """
    empty: ReliabilitySummary = {"per_pool": {}, "n_shifts": 0}
    if not pools or length < 3:
        return empty
    shifts = np.arange(1, length, dtype=int)

    groups: dict[PoolKey, list[ReliabilityPool]] = {}
    for pool in pools:
        groups.setdefault(tuple(pool["key"])[:-1], []).append(pool)

    per_pool: dict[PoolKey, ReliabilityRead] = {}
    spectra_by_column: dict[bytes, _Spectra] = {}
    for cell_key, members in groups.items():
        per_pool[cell_key] = _reliability_read(members, length, shifts, spectra_by_column)

    return {
        "per_pool": per_pool,
        "n_shifts": int(shifts.shape[0]),  # same resolution read as the per-target pass
    }
