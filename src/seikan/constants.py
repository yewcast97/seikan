"""Structural names and bounds that more than one package reads.

The observations frame's columns and the default feature names (the runner writes them, the DSL
refuses a colliding name), the entry's offset from its firing bar (the runner, CSCV's purge, the
sufficiency floor) and the declared-grid ceiling (the DSL, the checklist's thresholds). A leaf:
it imports nothing from the package, so those packages agree on one definition without a cycle.
A name only one package reads lives in that package. Never a checklist threshold: those live in
:mod:`seikan.checklist.thresholds`.
"""

from __future__ import annotations

#: The columns ``study.runner`` writes into the observations frame. A caller-chosen name colliding
#: with one of these (a swept constant's ``name``, or a ``params.features`` key) would overwrite
#: the engine's own record — silently destroying ``ret`` or crashing the ``is_censored`` boolean
#: index — so both namespaces are validated against this tuple.
OBSERVATION_COLUMNS: tuple[str, ...] = (
    "entry_time",
    "exit_time",
    "firing_bar",
    "entry_px",
    "exit_px",
    "ret",
    "ret_raw",
    "ret_bench",
    "pre_ret",
    "mae",
    "mfe",
    "bars_to_positive",
    "bars_to_trough",
    "exit_reason",
    "is_censored",
)

#: A firing bar ``t`` enters at the NEXT bar's open, ``t + NEXT_OPEN_OFFSET`` — the one entry: a
#: same-bar ``close[t] → close[t+h]`` measurement would read from a price the decision itself
#: consumed. Every forward window, its censoring, the sufficiency floor and CSCV's purge count
#: from it.
NEXT_OPEN_OFFSET = 1

#: The names of the default feature snapshots the runner builds when ``params.features`` is unset
#: (short/medium momentum + realized vol). Declared here so ``dsl.schema`` can refuse a sweep axis
#: that would shadow one at VALIDATION time; the runner asserts its own nodes' keys still equal this
#: tuple.
DEFAULT_FEATURE_NAMES: tuple[str, ...] = ("ret_5", "ret_20", "vol_14")

#: The sealed ceiling on the DECLARED grid (combos × horizons). This is the structural search cap in
#: its two enforcement sites: ``checklist.thresholds.Thresholds.max_cells`` cannot be constructed
#: above it, and ``dsl.schema.Thesis`` refuses a grid larger than it BEFORE any data is read — an
#: over-cap grid leaves the search cap unmet in EVERY cell under any legal thresholds, so the engine
#: owes it no report (and no CPU).
MAX_DECLARED_GRID = 64
