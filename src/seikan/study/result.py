"""The result the event study returns (:class:`EventStudyResult`)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from seikan.dsl.schema import Thesis
from seikan.types import DataReport, RunSummary


@dataclass
class EventStudyResult:
    """The output of running a thesis through the forward-return event study: the observations
    frame, the run summary (``types.RunSummary``) and the thesis they measure.

    The summary carries NO pooled headline scalar — there is no selected cell to describe, the
    doctrine the package docstring states (``seikan``); ``contract.REPORT_FIELDS`` says what each
    summary key means.
    """

    # One row per observation, closed and censored alike (the censored ones flagged via
    # ``is_censored`` / ``exit_reason``).
    observations: pd.DataFrame
    summary: RunSummary
    thesis: Thesis
    # The strict-CSV data_report for everything the run read and checked (per-file results + join
    # info + coverage warnings) — attached by ``api.run_event_study``, surfaced by the CLI.
    data_report: DataReport | None = None

    def __repr__(self) -> str:
        """GRID FACTS ONLY — how much was declared, how much was measured, how much is censored.

        There is no headline effect size to print: one number here would name a cell the engine
        never selected. Every read is defensive (``.get`` with a fallback, column-presence checks)
        because ``repr`` is a debugging affordance — it must survive a partially-built or drifted
        summary rather than raise inside a traceback someone is trying to read.
        """
        s = self.summary
        n_censored = (
            int(self.observations["is_censored"].sum())
            if not self.observations.empty and "is_censored" in self.observations.columns
            else 0
        )
        return (
            f"EventStudyResult(name={self.thesis.name!r}, "
            f"cells_declared={s.get('n_cells_declared', 0)}, "
            f"observations={len(self.observations)}, censored={n_censored})"
        )
