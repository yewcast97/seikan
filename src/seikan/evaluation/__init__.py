"""Evaluation — Series and Condition nodes turned into per-bar arrays over a ``MarketData``.

:mod:`seikan.evaluation.vectorize` builds each scalar-param node once (the evaluation memo rides
the ``MarketData``); :mod:`seikan.evaluation.transforms` dispatches a transform node to its
kernel; :mod:`seikan.evaluation.kernels` holds the array kernels. Nothing here measures an
outcome.
"""
