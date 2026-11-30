# seikan — glossary

One word per thing: the same name in code, on the wire and in the documents, and each name means
one thing. Before naming something, look here; if the thing is new, add its row in the same
change.

A never-use word written in `backticks` is enforced by `tests/test_glossary.py`: no identifier
defined in `src/` or `tests/` (a function, class, parameter, assigned name or field — so every
emitted key) and no identifier-like string literal in `src/` (a key or a dotted key path, a CSV
column, a flag) may carry it as a token, in its plural, `-ed` or `-ing` form either. The other
never-use entries are kept by review: phrases, and words that stay right for another thing (a
price *level*, a row's *position*, the DSL *hash*, a document *stamp*).

## Inputs

| Term | Meaning | Never use |
|---|---|---|
| thesis | The JSON document a caller writes in the DSL: an entry condition, the parameters it sweeps, the horizons to measure, the data it names. | `strategy`, `exam`, "a DSL" |
| DSL | The language a thesis is written in. `dsl_hash` is a thesis's canonical identity. | |
| target | A series named in `data.targets`; what is measured. | `instrument`, `ticker` |
| member | A target as one element of a basket's per-bar cross-section. | |
| feed | A series declared under `data.external`, aligned as-of onto the bars: a bar reads the latest print at or before it. | anchored |
| benchmark | The excess-return source: `market` or `cross_mean`. | |
| data key | The name a thesis gives a series. A *binding* is the invocation's assignment of a file (`--data`) or a column (`--column`) to it. | |
| joined index | The clock every target shares, of length `n_bars`. | common index |
| bar | One timestamp of the joined index. | |
| print | One row of a feed, on the feed's own clock. | |
| field | One value of a CSV record. With a qualifier, two other things: a *target field* is the `field` node's read of one target column (`field:<column>` in `sources`); a *document field* is a named member of a document or model. | cell |
| timestamp | An instant: strict ISO-8601, timezone-naive, at most nanosecond resolution. | stamp |
| caller | Whoever invokes seikan; selection among cells is the caller's. | `host`, `consumer`, calling agent |
| regime | A market state. | regime (for a thesis's targets) |

## Decision side

| Term | Meaning | Never use |
|---|---|---|
| entry condition | The Condition under `thesis.entry`. | |
| Series node, Condition node | The DSL's two node kinds. A *threshold condition* is the node that compares two Series. | |
| event node | A Series node that reads a Condition's firings as events: `bars_since_event`, `event_value`, `event_agg` (with `mask`, the *event family*). The *latest event* is the last bar at or before t on which the Condition fired; after a hole in the Condition it is unknown until the next event. | anchor, event-anchor |
| root series | A Series operand of a threshold condition, bare constants excepted; `--root-series-out` writes them. | |
| sweep axis | A parameter declared with several values: a list, or a shared axis under `thesis.axes`. An axis has a name and values. | level (for an axis) |
| combo | One value for every swept entry axis. The horizon is no part of a combo. | |
| decision | The evaluation of a condition on a bar. | `signal`, verdict |
| warmup | The bars on which a series or condition is not yet initialized. It has no truth value. | |
| undefined | A decision with no truth value after warmup, because an input was missing (`n_undefined`). | `undecidable`, `undecided`, `decidable` (for defined) |
| firing | A bar on which a condition is true, initialized and defined for a target. For the entry condition it is the *firing bar*, bar t (`firing_bar`). | `signal`, `trigger`, entry (for bar t) |
| firing mask | A condition's firings as a per-bar 0/1 matrix (`value & init & defined`). The entry condition's has one column per combo × target; `--firings-out` writes it. | `signal`, entry flags |
| hole | A missing value on a bar the file holds. A *gap* is a bar the file omits. | |
| source | A raw input leaf the entry condition reads: a target field, a feed, a feed's native prints. | |
| anchor bar | A bar that has a next bar, so a firing on it starts an observation (`n_anchor_bars`). | anchor (for bar t+1, a feed's alignment, an event node's latest event), enterable bar |

## Measurement

| Term | Meaning | Never use |
|---|---|---|
| entry | The start of an observation: the open of the bar after the firing bar, t+1 (`entry_time`, `entry_px`). | anchor, fill (for bar t+1) |
| exit | The end of an observation, `horizon` bars after its entry, at its exit price (`exit_time`, `exit_px`). There is no exit rule. | exit print, entry print (a print is a feed's row) |
| horizon | The number of bars an observation spans. | holding period |
| observation | One firing × target × horizon forward-return measurement; a row of the observations CSV. | `trade`, position |
| closed | An observation whose outcome was measured. Statistics read closed observations only. | |
| censored | An observation that is not closed (`is_censored`): *open* (its window runs past the data's end), or holed (`no_outcome`, `no_benchmark`). | |
| outcome | What an observation measures, stamped `{series, kind, units}`; its algebra is pct, log or diff. | |
| cell | One declared combo × horizon: the unit measured, reported and graded. | `hypothesis`, `hypotheses`, combo (for a cell) |
| grid | All declared cells (`n_cells_declared`). | |
| event study | The full-grid measurement `seikan run` performs. | `backtest`, compile (a thesis) |
| listing | The decision side alone: the root series and the firing mask (`list_firings`). | |
| baseline | The same measurement with the entry condition removed, over every anchor bar. | |
| feature | A Series snapshotted at the firing bar of each observation (`params.features`); the conditional buckets group on it. | entry-time |

"Probability of backtest overfitting" is the statistic's published name and keeps it.

## Statistics

| Term | Meaning | Never use |
|---|---|---|
| pool | The observations of one cell for one target, or of a basket cell across its members. | |
| panel | The statistics of one pool: `by_target[t]`, or `pooled`. | |
| episode | Within one pool, a maximal run of overlapping observation windows. | `cluster` |
| subperiod | One of three equal-bar slices of the joined index. | `era`, `segment` |
| candidate | A cell that enters CSCV: scoreable and distinct (`n_candidates`). | |
| evidence | A statistic no check reads. | |
| ledger | Counts that reconcile to a total: `outcome_coverage`, `decision_coverage`, `source_coverage`, `episode_ledger`. | |

A statistical cluster is another thing and keeps the word in prose: volatility clustering, the
HAC's cluster-robust correction (same-bar rows are one cluster), a cluster bootstrap.

## Checklist

| Term | Meaning | Never use |
|---|---|---|
| checklist | The three run-level and five per-cell checks applied to every cell. | `gate`, `exam`, `policy`, `verifier` |
| check | One item of the checklist: `{name, met, observed, threshold, detail}`. | |
| met, unmet | A check's result, and a cell's. | pass, fail |
| grade | To apply the checklist to a summary (`grade_summary`). | evaluate (a summary) |
| threshold | The limit a check holds an observed value to. Four are configurable: `min_n`, `min_n_nonoverlap`, `max_concentration`, `max_cells`. | `knob` |
| target mode | `conjunction` (the targets are one joint claim) or `basket` (the targets are one cross-section). The *rubric* is the checklist as it reads a cell under one target mode. | |

The DSL's *threshold condition* is another thing; where the two meet, write "threshold condition"
and "checklist threshold". A *guard* is a condition a value must pass before it is read — a
finite-window guard, the zero-dispersion guard, a `std > 0` guard written into a thesis. It is no
part of the checklist, and it is never called a gate. The strict reader's tests of a file are its
*invariants*; `check_frame` and `check-data` keep their names.

## Documents

| Term | Meaning | Never use |
|---|---|---|
| report | The JSON file `--report-out` writes. | |
| document | Any JSON seikan emits. | |
| error envelope | The `error` section of an error document. | |
| summary, identity, data report | Sections of the report. | |
| digest | The sha256 of a file's bytes. | hash (that word is the thesis's: its DSL hash) |
| stamp | A value written into a document to say what produced it: a version, a mode. | stamp (for an instant) |
| profile | What `seikan describe` states about a file. | |
| memo | A value kept on `MarketData` so a node is evaluated once per run. | `cache` (numba's is another thing) |
