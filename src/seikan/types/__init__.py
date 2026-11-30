"""The shapes of the documents seikan emits — the emitted contract, stated once.

Every number travels between the modules as a plain dict: the runner assembles the per-cell panel,
``analysis.stats`` builds the blocks that hang off it, the checklist READS those blocks by key, and
``serialize`` / ``cli`` emit the result as one JSON document. A renamed key silently deletes a
check, so that contract is written down here as ``TypedDict`` declarations — one module per report
section behind this facade: ``scalars``, ``cells``, ``pools``, ``run``, ``data_report``,
``describe``, ``documents`` and ``checklist_section``.

A LEAF, exactly like :mod:`seikan.constants`: it imports nothing from the rest of the package
(stdlib typing machinery only at runtime), so any module can import it without a cycle.

Four reading rules, so an annotation here is never mistaken for a claim the engine does not make:

- **A declaration states the shape and names the document that carries it.** What a field means,
  when it is null and what a check requires of it belong to ``seikan.contract`` (``REPORT_FIELDS``,
  ``DESCRIBE_FIELDS``, ``CHECKLIST_CONTRACT``) — a docstring here states such a rule only where that
  contract does not — and how a value is computed to the builder the docstring names.
- **The unions state the EMITTED contract.** These shapes are validated at the emission seam
  (``seikan.emitted``) over the ``json_safe``'d document, where every non-finite float has become
  ``null`` — so a field that can be NaN in memory is typed ``T | None``, and the same TypedDict
  still types the in-memory builder literals (a ``float`` write is compatible with that union). The
  type does not distinguish "declined to compute" (a ``reason``-paired field) from "computed as
  undefined" (an empty pool's NaN).
- **These describe the emitted dicts.** A type no document carries — a pass's roster, a function's
  working return — lives with the code that builds it.
- **Optional means optional.** ``NotRequired`` marks a key that is genuinely absent in some legal
  runs — ``pooled`` on a conjunction cell, ``rows_written`` on the report's own output entry — never
  a key that merely might be missing from drifted input: the checklist treats a missing REQUIRED key
  as drifted input and refuses.
"""

from seikan.types.cells import (
    CellDecisionCoverage,
    CellOutcomeCoverage,
    CellPooledPanel,
    CellTargetPanel,
    SummaryCell,
)
from seikan.types.checklist_section import (
    CellResult,
    ChecklistSection,
    CheckResult,
)
from seikan.types.data_report import (
    DataIssue,
    DataIssueCode,
    DataReport,
    FileReportEntry,
    IssueExample,
    JoinInfo,
)
from seikan.types.describe import (
    BlockReason,
    ChangeBlock,
    ExtremumPoint,
    FileProfile,
    FullSampleBlock,
    LastBarBlock,
    MissingnessBlock,
    RangeDistance,
    RangePositionBlock,
    RatioReason,
    RefusalStub,
    SeriesProfile,
    VolumeBlock,
    VolumeWindow,
)
from seikan.types.documents import (
    DataDigest,
    ErrorEnvelope,
    OutputEntry,
    ReportIdentity,
    ThresholdDoc,
    ThresholdProvenance,
    ThresholdsSnapshot,
    ValidationRecord,
)
from seikan.types.pools import (
    BenchmarkRegressionBlock,
    BenchmarkRegressionReason,
    BucketMemberRecord,
    BucketMonotonicity,
    BucketRecord,
    ConcentrationBlock,
    EpisodeBootstrapCI,
    EpisodeLedgerBlock,
    EpisodeProfileBlock,
    EpisodeRecord,
    EpisodeStatsBlock,
    FeatureAssociation,
    FeatureBucketPanel,
    MaeQuantiles,
    MemberShareBlock,
    MfeQuantiles,
    PoolQuantiles,
    SubperiodCounts,
    SubperiodEntry,
    TimingBlock,
)
from seikan.types.run import (
    BarSpacing,
    BaselineEntry,
    BaselinePool,
    BaselineStats,
    CrossBreadthEntry,
    DegradationSlopeReason,
    OutcomeStamp,
    PboBlock,
    RotationStamp,
    RunSummary,
    SourceAvailability,
    SourceCoverage,
)
from seikan.types.scalars import (
    EXCLUSION_REASONS,
    EXIT_REASONS,
    OUTCOME_KINDS,
    TARGET_MODES,
    BenchmarkMode,
    Direction,
    EvidenceBasis,
    ExclusionReason,
    ExitReason,
    JsonValue,
    OutcomeKind,
    OutcomeUnits,
    ParamValue,
    TargetMode,
    TargetShape,
)

__all__ = [
    "EXCLUSION_REASONS",
    "EXIT_REASONS",
    "OUTCOME_KINDS",
    "TARGET_MODES",
    "BarSpacing",
    "BaselineEntry",
    "BaselinePool",
    "BaselineStats",
    "BenchmarkMode",
    "BenchmarkRegressionBlock",
    "BenchmarkRegressionReason",
    "BlockReason",
    "BucketMemberRecord",
    "BucketMonotonicity",
    "BucketRecord",
    "CellDecisionCoverage",
    "CellOutcomeCoverage",
    "CellPooledPanel",
    "CellResult",
    "CellTargetPanel",
    "ChangeBlock",
    "CheckResult",
    "ChecklistSection",
    "ConcentrationBlock",
    "CrossBreadthEntry",
    "DataDigest",
    "DataIssue",
    "DataIssueCode",
    "DataReport",
    "DegradationSlopeReason",
    "Direction",
    "EpisodeBootstrapCI",
    "EpisodeLedgerBlock",
    "EpisodeProfileBlock",
    "EpisodeRecord",
    "EpisodeStatsBlock",
    "ErrorEnvelope",
    "EvidenceBasis",
    "ExclusionReason",
    "ExitReason",
    "ExtremumPoint",
    "FeatureAssociation",
    "FeatureBucketPanel",
    "FileProfile",
    "FileReportEntry",
    "FullSampleBlock",
    "IssueExample",
    "JoinInfo",
    "JsonValue",
    "LastBarBlock",
    "MaeQuantiles",
    "MemberShareBlock",
    "MfeQuantiles",
    "MissingnessBlock",
    "OutcomeKind",
    "OutcomeStamp",
    "OutcomeUnits",
    "OutputEntry",
    "ParamValue",
    "PboBlock",
    "PoolQuantiles",
    "RangeDistance",
    "RangePositionBlock",
    "RatioReason",
    "RefusalStub",
    "ReportIdentity",
    "RotationStamp",
    "RunSummary",
    "SeriesProfile",
    "SourceAvailability",
    "SourceCoverage",
    "SubperiodCounts",
    "SubperiodEntry",
    "SummaryCell",
    "TargetMode",
    "TargetShape",
    "ThresholdDoc",
    "ThresholdProvenance",
    "ThresholdsSnapshot",
    "TimingBlock",
    "ValidationRecord",
    "VolumeBlock",
    "VolumeWindow",
]
