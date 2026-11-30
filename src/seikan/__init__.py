"""seikan — a stateless CLI statistical reporter for observer-pure thesis measurement.

Thesis JSON + strict CSV time series in, a complete JSON report FILE out, with a separate per-cell
checklist section. No persistence, no network, no hidden state.

The doctrine every layer serves: every DECLARED cell — one per combo × horizon, a combo that never
fired included — is measured on full-sample evidence and reported independently, with its own
nominal statistics. Nothing is selected, ranked or crowned — there is no best cell, no binding
target, no headline scalar, no verdict — and no statistic is corrected for the size of the grid.
Selection across cells, and across the runs, theses and data windows a single stateless run cannot
see, belongs to the caller, who prices it against ``n_cells_declared`` — the declared grid, which
non-firing combos cannot shrink.
"""

from importlib.metadata import PackageNotFoundError, version

from seikan.api import FiringListing, list_firings, run_event_study
from seikan.data.market_data import DataFiles, MarketData, load_market_data, resolve_data_files
from seikan.dsl.schema import Thesis, canonical_dsl_hash
from seikan.serialize import serialize_result
from seikan.study.result import EventStudyResult

try:
    __version__ = version("seikan")
except PackageNotFoundError:  # a source tree that was never installed: say so, never guess
    __version__ = "0+unknown"

__all__ = [
    "DataFiles",
    "EventStudyResult",
    "FiringListing",
    "MarketData",
    "Thesis",
    "__version__",
    "canonical_dsl_hash",
    "list_firings",
    "load_market_data",
    "resolve_data_files",
    "run_event_study",
    "serialize_result",
]
