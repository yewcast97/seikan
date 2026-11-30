"""The event study — firings turned into observations, and observations into the per-cell summary.

:mod:`seikan.study.runner` measures every declared cell once over the whole index (it evaluates
the entry condition through :mod:`seikan.evaluation` and reads its statistics from
:mod:`seikan.analysis`); :mod:`seikan.study.paths` holds the excursion and timing kernels,
:mod:`seikan.study.sources` the per-source availability ledger, and :mod:`seikan.study.result`
the result the runner returns.
"""
