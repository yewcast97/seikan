## seikan

A **stateless CLI forward-return event-study engine and per-cell reporter**, consumed by other
callers (e.g. an AI coding agent): thesis JSON + strict CSV time series in → the outputs the caller
NOMINATES, one flag each, written as FILES. It measures a thesis as an **observer-pure
forward-return event study** (entry condition + horizon; no exit, no portfolio simulation), measures
EVERY declared parameter × horizon cell over the full sample, applies ONE uniform checklist to EACH
CELL INDEPENDENTLY, and reports each cell's result beside its complete statistics in ONE complete
JSON report; the per-bar series the entry tree thresholds on ride their own CSV, so a caller can see
why a bar did or did not fire, and the per-bar firing mask itself rides another. A thesis declares
one of two **target modes** — `conjunction` (the default: the targets are one joint claim, measured
side by side with the weakest deciding) or `basket` (the targets form ONE cross-section per bar:
cross-sectional nodes and the `cross_mean` benchmark become legal, and each cell is graded on a
pooled cross-target panel instead of per-member floors). No database, no home directory, no network,
no persistence — a run is fully described by its inputs, and two identical runs on one platform and
numeric stack emit byte-identical reports. Observer purity here is COMPUTATIONAL and CONDITIONAL on
point-in-time inputs: the engine enforces the as-of convention it declares (feed timestamps are
availability times; `lag` models publication delay), and cannot verify that a file's timestamps are
availability times, true vintages, or a survivorship-free universe — that honesty arrives with the
data and stays the caller's.

**Seikan does not select, rank, or crown a winner.** There is no best cell, no headline scalar, no
verdict, and no search-adjusted statistic. Every declared cell — including combos that never fired —
is measured and reported with its own nominal numbers. Choosing among the cells, and pricing the
multiplicity of having looked at `n_cells_declared` of them (across runs, theses and data windows,
which a single stateless run cannot see at all), is the CALLER's work. Deployment judgment is
likewise the caller's. The exit code is NOT a verdict: it reports how far the RUN got.

The vocabulary this contract is written in — each term, its meaning, and the words never to use for
it — is [`GLOSSARY.md`](GLOSSARY.md); `tests/test_glossary.py` holds identifiers to it.

### where each rule is stated

Each rule is stated once, by its home; every other place names the home or says nothing. This file
is the engine's contract for maintainers and is not shipped in the wheel, so nothing a caller needs
lives only here: a caller reads `seikan schema` and the guide it emits with `--markdown`
(`src/seikan/reference/dsl-schema.md`).

| Rule | Home |
|---|---|
| DSL node semantics, validation refusals, data binding, recipes, absent features with their workaround | the guide |
| what a caller sees of the numerics: when a thesis fires, what is undefined, what is bounded | the guide's transform contract, under "Series nodes" |
| the report's layout (header, layer order, `outputs`), the error envelope, how to read a report | the guide's "Reading the report (you do the selecting)" |
| field meanings, null and unit conventions, reason vocabularies | `report_fields` (`contract.REPORT_FIELDS`) |
| check rules, their reconciliation inequalities and reasons | `checklist_contract` (`contract.CHECKLIST_CONTRACT`) |
| the claim; each caveat in one line; each caveat's rationale | `metric_roles.claim`; `metric_roles.caveats`; `checklist_contract.metric_roles_rationale.caveats` |
| CSV input rules; the output CSVs; exit codes; `describe` | `csv_format`; `observations_csv`, `root_series_csv`, `firings_csv`; `exit_codes`; `describe_fields`, `describe_roles` |
| engineering invariants, the stated boundaries, the module map | this file; a module's docstring states its mechanism |
| the dev loop | [`README.md`](README.md) |
| history | commit bodies and tests |

### the CLI contract

```
seikan run <thesis.json>         full-grid event study + the per-cell checklist, written to
    --data KEY=PATH ...          the files the caller NOMINATES. The thesis NAMES its series;
    [--column KEY=COL ...]       this invocation LOCATES and SHAPES them. At least ONE output
                                 flag is required (none → exit 3 `usage`); each path is ALWAYS
                                 overwritten. SILENT on success: exit 0 prints NOTHING on
                                 stdout, and only an error ever puts JSON there.
  --data KEY=PATH                LOCATES one declared series: KEY is a target name, an external
                                 feed name (`FEED@TARGET` for one member of a per-target feed),
                                 or the reserved `benchmark`; repeat once per key. The set must
                                 answer the thesis's declared keys EXACTLY.
  --column KEY=COL               SHAPES it: WHICH column of that key's CSV the key reads, over
                                 the SAME flat key namespace, matched case-insensitively.
                                 OPTIONAL per key — only a file holding several numeric columns
                                 needs one — and REFUSED for `benchmark`, which always reads
                                 its file's `open`. The members of one per-target feed may bind
                                 DIFFERENT columns.
  --report-out <path>            the complete statistical report; no time series ride it.
  --observations-out <path>      one row per observation — firing × target × horizon — with
                                 the post-entry path columns (the RAW-path mae/mfe and the
                                 timing pair).
  --root-series-out <path>       per-bar VALUES of the root series the entry condition
                                 thresholds on — WHY a bar did or did not fire. NO 0/1 flags
                                 ride it.
  --firings-out <path>           the per-bar 0/1 firing mask, ONE integer column per combo ×
                                 target, bit-identical to the event study's mask. The ONLY
                                 output that can carry a FINAL-BAR firing, which opens no
                                 observation and so has no observations row.
  --min-n N --min-n-nonoverlap N   the four thresholds, stricter-only (canonical-as-
  --max-concentration X          floor). Each flag is its Thresholds field in
  --max-cells N                  --kebab-case (min_n → --min-n); env twin: SEIKAN_<FIELD>
                                 (SEIKAN_MIN_N). A flag is its full name: a prefix
                                 (--min-n-non) is a usage error, never a guess.
seikan hash <thesis.json|->      validate the thesis DSL and emit its canonical identity on
                                 stdout: `{name, dsl_hash, data_keys}` after the standard
                                 header. `dsl_hash` is `canonical_dsl_hash`, the identity a
                                 run report stamps; `data_keys` is the EXACT key set a `run`'s
                                 --data must answer, `benchmark` included when
                                 `params.benchmark == "market"` — so a caller can assemble
                                 the whole invocation from this one document, no Python
                                 required. `-` reads the thesis from stdin. Touches no
                                 data file; an unreadable or invalid document is the
                                 ordinary exit 3 `dsl_invalid` envelope.
seikan check-data <files...>     pre-flight CSVs against the strict data contract. Exit 0/2
                                 (3 on a usage error).
                                 `--shape ohlcv|series` demands a shape instead of detecting
                                 it; `--pretty` indents the document (every subcommand takes
                                 it, `run` applying it to the report file and the envelopes).
seikan describe <files...>       pure data profiling for market-context prose: per-file levels,
                                 changes (all three algebras, domain-nulled), dispersion, range
                                 position, whole-file extremes, missingness, volume — bounded
                                 output, no per-bar arrays, and it MEASURES NOTHING (no entry
                                 condition, no forward observation, no checklist; describing is
                                 not evidence). Files profiled in argument order; `--windows`
                                 is trailing BAR counts (default 1,5,21,63,126,252, at most 16);
                                 `--shape` and `--pretty` as for check-data.
                                 One JSON document on stdout; exit 0 all admitted / 2 any
                                 refused (document still emitted, check-data parity) / 3 usage.
seikan schema [--markdown]       the machine-readable contract: DSL JSON Schema + thresholds +
                                 `checklist_contract` + the field dictionaries (`report_fields`,
                                 `describe_fields`) + the input CSV contract (`csv_format`) and
                                 the three output-CSV contracts (`observations_csv`,
                                 `root_series_csv`, `firings_csv`) + `exit_codes` + the role
                                 maps the documents carry (`metric_roles`, `describe_roles`).
                                 `--markdown` emits the guide instead.
```

**The thesis names its series; the invocation locates and shapes them.** `data.targets` and
`data.external` declare logical keys and nothing else, and `--data` / `--column` answer those keys
over ONE flat namespace. Which CSV answers a key, and which of that CSV's columns the key reads, are
properties of whatever file happens to answer the key, never of the question: inside the document, a
re-pulled file or a renamed header would move a `dsl_hash` that nothing about the thesis had moved.
So a feed entry fixes only the semantic read (`per_target`, `lag`), a thesis that names a path or a
column is exit 3 `dsl_invalid` under `extra="forbid"`, and the run's binding is stamped into
`identity.data_digests` as `key → {path, column, sha256}`. A key's name is opaque to the engine the
same way: `NVDA` is a label, not a ticker, and what a name denotes, and whether the bound bytes are
that thing, is the caller's knowledge.

**What can be refused on sight is exit 3 `usage`, before a byte of data is read; what only the bytes
answer is exit 2.** The path mapping must answer the declared keys exactly: a missing key would load
nothing where a series was declared, an unknown key is a caller holding another thesis, and a
duplicated one would make the run choose which file it read. A column binding is optional, so on
sight it refuses only where it could not mean anything: a key the thesis never declares, and
`benchmark`. Whether the bound name answers these particular bytes refuses one tier down, under the
issue code `spec_data_mismatch`: a binding aimed at an OHLCV target, which measures its open-to-open
prices and has no column to choose, a name no column carries, and a multi-column file with no
binding, each refusal naming the columns the file holds. The same code refuses a `lag` that moves a
feed's timestamps past the datetime range its clock represents. A basket two of whose members read
the same file bytes and the same column refuses in the same tier (`duplicate_member`,
`api._ensure_distinct_members`; the guide's "Target modes" states it to a caller). COL is lowercased at parse, as the
strict reader lowercases every header it admits, so the one spelling that reaches the loader is also
the one the report stamps. `check-data` and `describe` take no column flag: they profile files, not
bindings.

**Success is silent because the outputs are the files.** A report on stdout would make every caller
buffer and re-parse a document it was going to write down anyway, and would force a result and an
error envelope to share one channel; a `run` puts an error envelope there or nothing, so a caller
branches on the exit code and then reads the paths it named. The silence is `run`'s: `hash`,
`check-data`, `describe` and `schema` emit their document on stdout at exit 0.

**A nomination that cannot be honored as given is exit 3 `usage`.** A run that nominates no output
is refused before the thesis file is read: it can produce nothing whatever the thesis says, so its
`usage` type never depends on a file seikan has not looked at. Refused before any data is read: an
empty path, an unwritable one, two flags naming one file (the writes are sequential, so the later
would destroy the earlier while the report enumerated both), and an output aimed at one of the run's
own inputs, the thesis document or any CSV a `--data` pair bound. That last is the loader's
refuse-never-mutate rule on the write side: the run would overwrite the evidence it measures and
stamp a `data_digests` sha256 for bytes it deleted. "One file" is the filesystem's answer, one
device and inode for both paths, so neither another spelling (`..`, a symlink), a case-insensitive
volume nor a hard link gets past it. Every path on the command line takes a leading `~` as the
caller's home, expanded once as the line is parsed, so the loader, these checks, the writes and the
report's `data_digests` / `outputs` paths all read the one file it names (`./~` is a directory
literally named `~`).

**Compute follows nomination.** `--report-out` or `--observations-out` runs the full-grid event
study; a run asking only for the listing outputs (`--root-series-out`, `--firings-out`) takes the
cheaper listing path: no event study, and no requirement that the index be long enough to close one
observation at the longest horizon, since no forward window touches a listing. When both kinds are
nominated the event study runs first, so every data refusal surfaces from the strict path, whose
checks are a superset of the listing's. The market data is loaded exactly once per run, after
request validation, and the one materialized `MarketData` serves both paths; it carries the run's
one evaluation memo (its `*_memo` fields), so every series and condition is built at most once per
run, whichever path asks first.

**Exit codes say how far the run got, never how the evidence looked**, and nothing a checklist
reports can move one (`exit_codes` states each): **0** run completed, every nominated output written
· **2** input data failed strict validation, a column binding these particular bytes cannot honor
included · **3** invalid request (a usage error, an unreadable or invalid thesis or threshold set,
an unusable nominated output path), decided before the O(grid × length) work rather than after it ·
**4** internal error. An error is one JSON envelope on stdout, except that `check-data` and
`describe` answer a refused file at exit 2 with their own document; the envelope's shape, the stderr
line, `--help` / `--version` and SIGINT are stated in the guide's "Reading the report (you do the
selecting)".

**Every JSON document opens with one header**, `{seikan_version, report_schema_version, command}`,
every error envelope included. The `run` report has ONE fixed layer order with no variants, so a
reader never has to discover which keys an invocation happened to produce: the guide's "Reading the
report (you do the selecting)" states the layers, `report_fields` every field. `metric_roles` is the
same compact object in the report and in `seikan schema`, so a caveat rides beside the number it
qualifies; the prose behind its classes and caveats is emitted by `seikan schema` alone, under
`checklist_contract.metric_roles_rationale`. `identity.data_digests` is keyed by the logical key and
never by path: the key is what the thesis declares and what two runs can be compared on, the path
only where this invocation found the bytes, so a re-pull is a legible diff instead of a renamed row.
Its `column` is always present, and null when the key bound none: a stamp that appears only
sometimes reads as a different document rather than as a different answer. The sha256 is a property
of the file's bytes, so two keys that one CSV answers share it; the load reads each distinct path
once and every key bound to it parses that one snapshot, so the shared digest names the bytes each
of those keys measured. `outputs` holds only the outputs this run nominated, in nomination order
(each its `path`, each CSV its `rows_written` too), and always `report`, which is published last
("Staged outputs", below), so a report enumerating files that never appeared is not a state this CLI
can reach. There is no top-level `n`: a scalar observation count would have to be some cell's, and
naming one cell is the selection this engine does not perform.

### the report and the checklist

**Three stamps version a report**, each named for what it versions, and none moves silently (the
first invariant says when each is bumped). `report_schema_version`, in every document's header,
names the shape of every document, its keys and their nesting (`cli.REPORT_SCHEMA_VERSION`).
`summary.statistics_version` names the estimator revision that produced every number
(`analysis.stats.STATISTICS_VERSION`), and `checklist.checklist_version` the checklist's semantics
and its section's shape (`checklist.CHECKLIST_VERSION`): two reports, or two cell results, compare
only under the same one.

**The summary is a grid, not a headline.** `summary.cells` holds one entry per declared combo ×
horizon, in declaration order, those that never fired included (an explicit record of zeros and
nulls); the run-level keys are geometry and provenance only, with no rollup, no breakdown table and
no pooled headline, because a mean of per-cell means over different horizons is a number in no unit
that moves with grid composition. `len(summary.cells) == n_cells_declared` holds by construction:
the panel is driven off the DECLARED grid recorded before anything about firing is known, never off
the observations frame, because a non-firing cell is precisely the one whose absence makes a
surviving cell look inevitable. The summary is embedded in the report verbatim ("The checklist never
filters the summary", below), and `checklist.cells[i]` grades `summary.cells[i]` by position.
`report_fields` states every field: its meaning, its null and unit conventions, its reasons.

**One checklist, applied to every cell independently**: three run-level checks reported once in
`run_checks` and five per-cell checks in every `cells[i].checks`, each
`{name, met, observed, threshold, detail}`. `checklist_contract` states each check's rule with its
reasons, and `metric_roles.claim` what a met cell claims and does not. A cell's `met` is the
conjunction of its own five checks and all three run-level checks, so a caller reading
`cells[i].met` never has to AND the sections, and `n_met` counts on that definition. Nothing
short-circuits, and there is no verdict key and no pass/fail vocabulary: `met` states that a
threshold comparison held, and the judgement stays the caller's.

**One stamp selects between two rubrics.** The summary's `target_mode` names the target semantics
every cross-target read is graded under: conjunction (per-target floors and ceilings, the weakest
target deciding) or basket (the members form one evidence pool: `support` reads the pooled floors,
`concentration` the pooled ceilings with the member-mass ceiling, and `cell_evidence` reconciles the
pooled panel against the member panels). A missing or unreadable stamp refuses wherever it would
have dispatched: grading under an assumed mode is the stamp-stripping bypass one field over.

**Three fail-closed ledgers, each seeing what the others cannot.** `outcome_coverage` counts the
outcomes a data hole deleted, and can only account for bars that fired. `decision_coverage` counts
the bars on which the entry condition was undefined, where a missing input suppresses the firing
itself; it cannot see a hole every completion of which decides the node the same way (absorption),
nor a hole inside a windowed transform's warmup, which only delays the first value.
`source_coverage` counts the raw decision inputs themselves, once per run because it is
combo-independent, and catches both. All three stay per target in both modes: a hole in one basket
member corrupts every member's cross-sectional reads. `open` is geometry, never a hole: with no
holdout there is no embargo and no tail, so a window running past the last bar is structural
right-censoring, which `outcome_coverage` allows at any count and `cell_evidence` holds to the
`min(horizon, n_bars − 1)` anchor bars the calendar can censor.

**The checklist grades a document, so it re-refuses and never crashes.** A summary may have drifted:
every read narrows through the strict readers, a missing, unreadable or impossible value leaves its
check unmet with a detail, and what DSL validation refuses upstream (a basket of one target, a
basket over a `diff` outcome, `cross_mean` under a conjunction stamp) is refused again rather than
trusted. An unreadable `cells` panel grades no cell, and the run still exits 0. The `concentration`
check keeps its `diff`-outcome guard in basket mode as defense in depth, although
`evidence_complete` already refuses that combination.

**No check reads an estimator.** `rot_p`, `t_hac` / `hac_se`, `boot` and `pbo` are uncalibrated and
ride the summary as evidence beside the descriptive panels and the run-level `baseline`;
`metric_roles` classes every metric and carries each caveat in the report itself. There is no
search-adjusted statistic: a correction computed inside one run only ever sees that run's grid and
understates a caller who searched across runs, so the multiplicity belongs to the caller, priced
against the stamped `n_cells_declared`, and the identity layer (`dsl_hash`, `data_digests`,
`summary.index_start` / `index_end`) makes every distinct run visible. Nothing is reweighted for
overlap either, since choosing the exchangeable unit is the caller's modeling judgment: every
row-level read has a stated episode-level counterpart, in the table of the guide's "Reading the
report (you do the selecting)".

**The canonical checklist is the floor.** Every threshold constructs only at its default or
stricter, so a loosened checklist is exit 3 `thresholds_invalid`, the same as a nonsense value, and
a cell reported met always means at-least-canonical rigor. The `SEIKAN_*` environment namespace is
owned: a variable naming no threshold refuses the run, in any letter case, as the thresholds
themselves are read (`seikan_min_n` sets `min_n`). One name serves every surface (the synopsis), and
the `thresholds` listing of `seikan schema` states field, default, env var and flag for each.

### non-negotiable invariants

- **The engine's statistical mechanics are frozen** (`evaluation/`, `study/` and `analysis/` — the
  EVENT-TIME HAC t (Bartlett on actual firing-bar distances, df=n_nonoverlap−1), the circular-shift
  rotation null, `n_nonoverlap`, CSCV PBO, episode merging and |return|-mass concentration, the
  descriptive panels). Any change here changes what a report MEANS — two reports compare only under
  the same `statistics_version`. Repackage, never rewrite; a correctness fix must bump
  `analysis.stats.STATISTICS_VERSION` (+ `checklist.CHECKLIST_VERSION` when the checklist's meaning
  or its emitted shape moves), and a reader-visible change to any emitted document's shape or key
  vocabulary bumps `cli.REPORT_SCHEMA_VERSION` — never land silently. Those constants are where the
  numbers are defined. What each estimator does not certify is stated by
  `contract.METRIC_ROLES_DOC["caveats"]` (emitted as
  `checklist_contract.metric_roles_rationale.caveats`; the one-line forms are
  `metric_roles.caveats`); the `analysis/` docstrings state the algorithm only. Note what the
  checklist deliberately does NOT have: a false-activation rate. It makes no inferential claim, so
  there is nothing to calibrate — a null run's cells can and sometimes will come out met, and `met`
  is not significance. Calibrating the evidence-only ESTIMATORS (`rot_p`, `t_hac`) under
  dependent/heteroskedastic nulls remains open statistical work.
- **The checklist never filters the summary.** The engine summary is embedded in the report VERBATIM
  — the complete parameter × horizon grid (`cells` with every declared cell including non-firing
  ones, each with every per-target panel and reliability read) — whatever any cell's result is. The
  per-cell results are a separate `checklist` section in which EVERY check is reported for EVERY
  cell (no short-circuit), and they cannot move the exit code. See `checklist/` and the honesty
  invariant comment in `cli.py`.
- **Strict CSV is never relaxed.** The reader refuses and never repairs: no date format is guessed,
  no OHLC violation is clamped (the loader never mutates evidence), no record is padded or
  re-indexed, and every value is read correctly rounded, the double nearest the decimal written.
  `csv_format` states the rules: record shape, timestamps, values, the two file shapes, and the
  market-shaped anomalies (NaN holes, crash bars, gaps) that warn but admit, crashes being the
  research subject. `data/strict_csv.py` holds the mechanism: its own scan of every record before
  pandas reads the file, and a field-by-field cross-check of pandas' frame wherever its tokenizer
  can read a record differently. `data.start` / `data.end` obey the same strict timestamp parse
  (`timestamps.py`), so a malformed bound is exit 3 rather than a silently reinterpreted window.
  **Multi-target runs require ONE bar clock**: unequal target indices refuse (exit 2, naming what is
  missing where) instead of being intersected — an intersection deletes a bar from EVERY target
  before any coverage ledger exists, so trimming rows under adverse firings would shrink the graded
  pool invisibly. Basket mode leans on that clock DOUBLY: a bar's cross-section — the thing
  `cross_rank` ranks and `cross_mean` averages — only exists because every member has the same bar
  timestamps, so the union-and-refuse rule is the basket's precondition, not merely its hygiene.
- **Refuse invalid input early and cheaply.** Non-finite numeric literals (`NaN`/`Infinity` —
  Python's JSON decoder accepts them, JSON proper has none) refuse at parse; a `params.features` key
  colliding with an observations column (`ret`, `is_censored`, `target`, …) refuses at validation
  instead of silently overwriting the engine's own evidence or crashing a boolean index; and a
  DECLARED grid above the sealed search cap refuses at validation, BEFORE any data is read — such a
  grid can never meet `search_cap` under any legal thresholds, so the engine owes it neither a
  report nor the O(grid × length) work of producing one.
- **Hash discipline**: `canonical_dsl_hash` fills defaults, drops every `null`-valued optional field
  and sorts keys, so omitted-default, explicit-default and explicit-`null` theses share one
  identity. New node types and `None`-defaulted optional fields are hash-safe (they appear only when
  used); a non-`None` default still moves every stored hash, and callers keeping reports must
  re-validate rather than assume a stored hash still names the same thesis. `target_mode` remains
  the discipline's one DELIBERATE exception: a mode is a property of the whole thesis, not of any
  node, so it has to be a non-`None`-defaulted field, and that cost is paid openly instead of being
  smuggled in. REMOVING a field moves every stored hash the same way (the normalization fills
  defaults over whatever the model still declares).
- **Statelessness**: no SQLite, no `$SEIKAN_HOME`, no config file. Thresholds come from `SEIKAN_*`
  env vars overridden by CLI flags, and the snapshot used is stamped into every report. The one
  on-disk artifact is numba's JIT cache (`NUMBA_CACHE_DIR`, below): a compilation cache, never run
  state, and its presence, absence or location changes no number in any report.
- **Warmup is no evidence.** The three-valued evaluation, in `evaluation/vectorize.py`; the guide
  states what a caller sees of it, node by node.
  - `~init ⇒ ~value`, beside `~init ⇒ defined`: a condition node that is still warming has no truth
    value, so it can neither fire an `or` that a live sibling initialized nor absorb it over the
    sibling's hole.
  - Negation (`not`, and the `mask`, its numeric spelling) is initialized only where EVERY condition
    under its operand is past warmup, on every bar the operand reads. An `or`'s False while a branch
    warms is no decision, and a series of its decided Trues alone (T∨U = T) would hand every reader
    that skips NaN a value-selected history.
  - A Series computed from other Series initializes only at a finite value on a bar where every
    input is initialized, or where every input is initialized and one has produced no value since
    its own init: a hole it then ledgers, never its own warmup.
  - A transform that carries state across bars (`ema` below `alpha = 1`, `zscore` over an EW mean,
    an expanding aggregate) has no value from its input's first post-init hole on: the state it
    carried across the hole would read as decided on every later bar.
  - A cross node enters a member only with an initialized input and groups it only by an initialized
    label, and a feature snapshot reads the same channel: a value carried before its own init enters
    no cross-section, association or bucket.
  - Over thresholds on window-local operands, `and`/`or`/`not`/`mask`, `rolling` and `lag`,
    lengthening a hole-free warmup can only remove firings (a path-dependent transform — `ema`, an
    expanding aggregate, a cross-section — reads a different history when its input starts later,
    which is no claim about warmup).
  - Some nodes (`first_true`, the event nodes, a cross node's `where`) read the firing mask itself,
    for which a warming branch is simply not firing: `bars_since_event(or(A, B))` counts B's events
    while A warms, where `not(rolling(any, or(A, B), N))` waits for A. A `not` / `mask` over a
    partially warm operand is warmup — it neither fires nor ledgers there (the raw leaves stay under
    `source_coverage`).
- **The numerics**, N1–N12. Each names the module that owns its mechanism; what a caller sees of
  them is the guide's transform contract (under "Series nodes") and `report_fields`.
  - **N1 — Finite or NaN, intermediates included.** Every series value is finite or NaN, and none is
    read off an intermediate that left the double range (`x / inf` is a finite 0.0), so an overflow
    never latches warmup and never fires: undefined after its series initialized, warmup before.
    `evaluation/kernels.py`, `evaluation/vectorize.py`.
  - **N2 — Below the normal range is a precision loss: kernels lift, pools null.** A varying window
    whose variance falls below the normal range is recomputed lifted by `2**600` (exact), so
    `std > 0` holds on every varying window; a pool statistic read off a variance outside the normal
    range, or off an overflowed sum, is null. `evaluation/kernels.py`; `numeric.is_normal`
    (`MIN_NORMAL`).
  - **N3 — Zero dispersion is exact.** A constant decimal series' rounding residue must never read
    as dispersion: an all-equal (bit-identical) window, cross-section or pool has a std of 0.0 and
    an undefined z-score or correlation, and the pool reads that divide by dispersion stand down
    where the spread is within rounding — the HAC nulls (largest deviation within ~10 ulps of the
    mean, the skewness/kurtosis guard), the benchmark regression declines a (near-)constant bench
    leg, and a CSCV split scores NaN when its pool is exactly constant or within the HAC's ~10 ulps.
    `evaluation/kernels.py`; `analysis/_pools.near_constant`.
  - **N4 — One rounding per mean.** A mean is its terms' exact sum over its count, rounded once (a
    window's, a cross-section's, an event run's, a pool's, a leg's, a subperiod's, the baseline's,
    an episode's, a bucket's, a CSCV split's; each draw's mean is its episodes' exact sum over its
    row count, rounded once), so it has the exact sum's sign and zero, which the support floor
    grades. `analysis/_pools.exact_mean`; `kernels.cross_means`.
  - **N5 — What a sign or an order is read from is exact.** Read deviations (`cross_demean`, the
    `cross_mean` excess, the SMA `zscore` numerator), covariance signs (a `rolling_corr`, the
    regression's `beta`), CSCV Sharpe ranks, the HAC's bar sums and the |return|-mass shares are
    exact arithmetic's, rounded once. A variance is the two-pass form about its own offset — a
    window's first value, a cross-section's or a pool's range midpoint (`numeric.midrange`: the
    pools' `std_ret`, `boot_se` and baseline std) — and skewness/kurtosis are otherwise taken about
    the pool's offset. A cross-section's squared deviations are summed exactly, so no
    cross-sectional read hangs on the order the targets are declared in.
    `kernels.cross_deviations`, `kernels._row_square_sums`; `numeric.integer_terms`.
  - **N6 — A bounded read is clipped at the site that knows its bound** (a correlation to `[−1, 1]`,
    an SMA z-score to `±√(w−1)`, a cross-sectional one to `±√(k−1)`): a ratio's rounding must not
    pass a bound a threshold may sit on. `evaluation/kernels.py`.
  - **N7 — One rule per algebra, in `numeric.py`**, for decisions, outcomes and `describe` alike.
    The percent change is `(b − a)/a`, correctly rounded wherever the difference is exact
    (`a/2 ≤ b ≤ 2a`), so a rise and the equal fall off one base cancel exactly; the log ratio is
    `log1p` of the larger level's relative excess over the smaller, signed, so `ln(a/b)` is
    `−ln(b/a)` bit for bit, and reads `ln hi − ln lo` exactly where the excess overflowed. The
    observation is that double, and every pool read is exact arithmetic over the observations, never
    re-derived from the levels.
  - **N8 — `cross_mean` identities are exact for bar-closed reads.** The pooled mean and every read
    that sums whole bars read each bar at its exact excess sum, from the raw legs: 0 on a full bar,
    in any declaration order. A row-level read keeps each row's own rounded excess.
    `analysis/_pools.cross_mean_bar_numerators`; `report_fields.cells.pooled` states it to a caller.
  - **N9 — Clock arithmetic in exact ticks, a feed age rounded once** from them: integer arithmetic
    in the index's own resolution, since pandas' int64 nanoseconds do not hold the range.
    `timestamps.py`; `data/market_data.py`.
  - **N10 — Row order and platform move no number.** The HAC and the episode panels take one
    canonical tie order and the bootstrap's content-keyed seed digests the same canonical order, so
    tied-bar row order is irrelevant; the regression's moments are exact, beta and `r2` their
    quotients rounded once — the same double on every platform. The shape reads `std_ret`,
    `skewness` and `kurtosis` reduce a pool in its row order, and a basket's pooled rows follow
    the declaration: declared in another member order — another thesis, another `dsl_hash` — the
    pool can read them a last bit apart. No check reads them. `analysis/`.
  - **N11 — No pool read warns.** A pool read decides an operand past the double range by
    finiteness. None of these reads warns: an overflow there is an expected input, never a warning
    (an exception under `python -W error`). `analysis/_pools.py`.
  - **N12 — The stated boundaries**: what is deliberately not guaranteed, each stated to a caller
    where its pointer says.
    - "Equal" means bit-identical: a spread built from decimal levels moving in lockstep carries
      residue at the operands' scale, which no kernel can tell from variation (the transform
      contract).
    - On a hold an `ema` keeps its own side of the held value and an EW z-score its sign, and both
      are exact arithmetic's wherever the exact mean sits off the held value by more than the
      rounding of its steps; within it they are the rounding's (the transform contract).
    - A z-score's sign and zero are exact, its magnitude carries the rounding of the window's
      variance — a value on its bound can read a double under it, the clip being no landing; out
      of the lifted frame's reach a held input's EW decay is floored at the smallest
      subnormal, sign kept (the transform contract).
    - Three or more moves whose exact changes cancel do so only to rounding, and so does a log cycle
      through three or more levels (the guide's "Outcome").
    - The exact frames have limits: a cross-section holding a member below `2**-1046` beside one
      past `2**996`, and a `rolling_corr` window holding a nonzero member below `2**-880` of its
      leg's largest, are NaN; a window's running sum is NaN where it leaves the range on the way, in
      the order its bars arrived (the transform contract).
    - A `mad`'s deviations are exact wherever the window lies within a factor of two of its lower
      middle value, and the quotient `cross_demean(x) / cross_agg(x, "std")` is no bounded read (the
      guide's `rolling_agg` and `cross_demean`).
    - A series that overflows on every bar never initializes, so no ledger counts it, and a NaN
      computed inside an expression is no raw leaf's hole (the transform contract;
      `checklist_contract.run_checks.source_coverage`).
    - `rot_p` counts a tie only inside its FFT band, so a `cross_mean` zero-excess identity and a
      `diff` of decimal-quoted levels tie only there
      (`checklist_contract.metric_roles_rationale.caveats.rot_p`).
    - Under `cross_mean` the observations CSV reproduces a bar-closed read exactly on full bars and
      to rounding elsewhere (`observations_csv.derived_views`).
    - The estimators are uncalibrated (`metric_roles.caveats`); calibrating them is the open work
      the first invariant names.
- **Strict, frozen DSL.** Types are strict (no str/bool/float coerces to an int, no str to a bool;
  int stays legal for a float field — JSON has one number type), instances are frozen
  (`model_copy(update=...)` is the derive path), a duplicate JSON object key at any depth refuses at
  parse, and a string feed `lag` is read by seikan's own exact grammar, never pandas' parser (the
  guide's "DataSpec" states the grammar). The engine trusts the validated model: a `model_construct`
  or mutated thesis is outside the contract. The schema's domain is the EXECUTABLE domain: every
  bar-count parameter (windows, periods, `cooldown`, `min_count`, `horizon`, shared-axis values read
  by them — and `min_valid`, a member count sharing their integer type) is at most
  `MAX_BAR_COUNT_PARAM` = 2^31 − 1 and an EW `alpha` at least `MIN_EW_ALPHA` = 2^-30 (its warmup
  span is then within the same ceiling), so a parameter past either refuses at parse (exit 3)
  instead of crashing a numba kernel (exit 4). A shared int axis value read by a float param
  (`constant.value`) must be one a double holds exactly: the param executes the double, so it would
  run another value's threshold under its own label.
- **One spelling per meaning (canonical identity).** `params.outcome` is non-optional with a default
  factory (omitted ≡ `{}` ≡ the spelled-out default — one identity; explicit `null` refuses);
  `params.features` refuses the empty dict; a scalar constant refuses a `name` (the name labels a
  sweep axis and exists only for a list value); and a declared external feed nothing references —
  entry tree, features, or `outcome.series` — refuses at validation, since it demanded a file and
  moved the identity without changing the measurement.
- **Staged outputs.** Every nominated output is written to a temp file in its target's own
  directory, and a run's files are published together — each by one `os.replace`, the report last —
  only once the last of them is written: a crash, ENOSPC or contract-validation failure anywhere
  before that leaves every target as it was (a previous run's report is never left beside this run's
  CSVs), and no truncated file ever wears a nominated name. The renames themselves are the one
  window staging cannot close: one failing leaves the files renamed before it beside the previous
  report — never a report vouching for a file that did not land. A symlinked nomination is written
  through — the file it names takes the output (created where the link dangles) and the link stays.

### module map (`src/seikan/`)

Each folder groups code by one rule and is named for it; a module at the package root is a unit of
its own. Dependencies point one way: `cli` → everything; `api` → `study`, `evaluation`, `data`,
`dsl`; `study` → `evaluation`, `analysis`, `data`, `dsl`; `evaluation` → `data`, `dsl`; `data` →
`dsl`; `checklist` → `analysis` (the statistics version and the top-share count); `describe` →
`data`; `serialize` → `study` (the result it writes); `emitted` imports `types/` alone; `analysis`
and `dsl` import only the leaves. Every unit may import the leaves and `types/`. An entry below says
what its module owns; a module's own docstring states the mechanism.

**Entry points**

- `__init__.py` — the public surface a library caller imports (`run_event_study`, `list_firings`,
  `resolve_data_files`, `load_market_data`, `canonical_dsl_hash`, `serialize_result` and the types
  they take and return), and the doctrine every layer serves: every declared cell is measured,
  nothing is selected, and no statistic is corrected for the grid.
- `cli.py` / `__main__.py` — the argparse CLI: the five subcommands (`run`, `hash`, `check-data`,
  `describe`, `schema`), the tiered exit codes, request validation in its documented order (key
  resolution, thresholds, then `_preflight_outputs`, which refuses an unusable path, and two
  nominations — or a nomination and an input — the filesystem resolves to one file, before the run),
  the report assembly and `REPORT_SCHEMA_VERSION`. The honesty invariant lives here: the summary is
  embedded before the checklist runs, and `_cmd_run` returns `EXIT_OK` unconditionally, so the only
  thing a checklist result moves is the content of `checklist`. It may import every other unit, and
  it alone imports `contract.py` and `emitted.py`.
- `api.py` — the two compute entry points over a loaded `MarketData`; neither loads. The caller
  binds the thesis's declared keys (`resolve_data_files(thesis, {key: path}, {key: column})` → a
  `DataFiles`), loads ONCE (`load_market_data(thesis.data, files)`) and calls
  `run_event_study(thesis, md)` and/or `list_firings(thesis, md)`; both refuse (`ValueError`) a load
  made under another `thesis.data`, its feeds aligned under other lags and window. `run_event_study`
  applies the sufficiency floor (`api._sufficiency`: an index too short to close one observation at
  the longest horizon refuses up front) and the volume guard, then calls `event_study`; its result's
  `data_report` is the load's, or a copy carrying this horizon's `barely_sufficient` warning
  (`md.data_report` is never written). `list_firings` returns two per-bar frames, one per CLI flag:
  `root_series` (the deduplicated root-series values, labelled by `render_series`) and `firing_mask`
  (the 0/1 column per combo × target, bit-identical to the mask the event study measures at, and the
  ONE output that can express a final-bar firing), their column names unique as the strict reader
  compares headers (a collision takes a `#N` suffix); `series_end` makes no freshness claim. Imports
  `study`, `evaluation`, `data`, `dsl`.

**Leaves** — they import nothing from the package but `types/`

- `constants.py` — the structural names and bounds more than one package reads, shared without a
  cycle: `OBSERVATION_COLUMNS`, `DEFAULT_FEATURE_NAMES`, `NEXT_OPEN_OFFSET`, `MAX_DECLARED_GRID`
  (the sealed search cap's validation-side twin). A name one package reads lives in that package.
- `numeric.py` — the scale-safe numeric rules shared across the layers (the standard library and
  `numpy`, no numba, so `describe.py` shares them with `evaluation/`, `study/` and `analysis/`):
  `log_ratio` / `log_ratio_array` and `pct_change`, the one log-ratio and the one percent-change
  rule of the decision side, the outcome algebra and `describe`; `midrange`, the offset a dispersion
  is taken about, and `ddof1_std`, the pools' and `describe`'s one std about it; `integer_terms`,
  finite doubles as integers over one power-of-two denominator, the form the exact moments are
  summed in; `MIN_NORMAL` with `is_normal`, the one edge of the normal range and the one test of it.
- `timestamps.py` — the one timestamp rule (strict ISO-8601, timezone-naive, at most nanosecond
  resolution) as a scalar parse and its column twin: the CSV index, the DSL's `data.start` /
  `data.end`, the loader's window and the checklist's read of a summary's timestamps all go through
  it — and exact clock arithmetic over an index's own ticks (`ticks_per_second`, `tick_spacings`,
  `bar_spacing`, the stamp the run summary and `describe` share).

**What is emitted** — the shapes, the static prose, the writers

- `types/` — the emitted-shape declarations (TypedDicts), one module per report section behind the
  package facade. A declaration states the shape and names the document that carries it; what a
  field means is `contract.py`'s, and a type no document carries lives with the code that builds it.
  Imports nothing outside itself.
- `emitted.py` — one root per document. It validates every success document against its root at
  emission, so the bytes written are the bytes that type-checked, and checks what no TypedDict can
  state of the `summary.pbo` block: the pbo/reason pairing, both ledgers, and
  `pbo.n_cells_declared == summary.n_cells_declared`. A violation is a seikan bug (exit 4). Imports
  `types/` alone.
- `contract.py` — the static contract payloads, data only, the prose `seikan schema` emits and the
  homes "where each rule is stated" names: `METRIC_ROLES` (compact, with its `caveats` map, stamped
  into every report), `METRIC_ROLES_DOC` (the rationale: what each estimator does not certify),
  `CHECKLIST_CONTRACT`, `REPORT_FIELDS` (the output-side twin of the DSL JSON schema),
  `DESCRIBE_ROLES` / `DESCRIBE_FIELDS`, `CSV_FORMAT`, `OBSERVATIONS_CSV` / `ROOT_SERIES_CSV` /
  `FIRINGS_CSV` and `EXIT_CODES`. Imports nothing at runtime.
- `serialize.py` — JSON-safe views (`serialize_result` returns the summary verbatim, never the
  observations), the caller-nominated CSV writers (`write_observations_csv` for
  `--observations-out`, `write_indexed_csv` for `--root-series-out` and `--firings-out`) and
  `staged_outputs`, the stage-then-publish every `run` output goes through; nothing it produces
  rides stdout. Imports `study` (the result it writes).

**`dsl/`** — what a thesis may say (pydantic, `extra="forbid"`, strict, frozen); the package imports
the leaves alone, and every other unit reads it through the `schema.py` facade

- `nodes.py` — both node kinds and their unions, mutually recursive and completed by the one rebuild
  at the module's end. Series: the data leaves, the time transforms, the cross-sectional trio with
  its `where`/`group` population selectors, the operator pair, the event family (`mask`,
  `bars_since_event`, `event_value`, `event_agg`) that embeds a Condition, `native` for feed-clock
  transforms, and the `AxisRef` shared-axis reference. Condition: threshold, the combinators,
  `rolling`, `first_true`, `lag`. Also the bar-count and EW-alpha bounds (`MAX_BAR_COUNT_PARAM`,
  `MIN_EW_ALPHA`).
- `thesis_model.py` — feed/data/outcome/params/`axes`/`Thesis`, the reserved axis and feature names,
  the nesting ceiling. A `DataSpec` NAMES series and locates none of them, and `EventStudyParams`
  carries no sampling parameter of any kind, so the DSL can express neither where its data lives nor
  a partition of it that some cells see and others do not.
- `traverse.py` — the tree walks, in a direct layer and a crossing layer that reaches into embedded
  conditions, and the one sweep walk, `iter_param_assignments`, which names the grid's axes and
  scalarizes the entry for each combo.
- `render.py` — presentation-only labels for Series and Conditions.
- `identity.py` — `canonical_dsl_hash`, re-exported by the package root, the supported import site;
  the `seikan hash` subcommand is the same identity without Python.

**`data/`** — everything between the caller's files and the in-memory `MarketData`; imports `dsl`,
`timestamps.py` and `types/`

- `strict_csv.py` — the strict-CSV front door: `read_strict_csv` accumulates every violation into a
  machine-readable `FileReport` (carrying the file's raw-byte `sha256`, the report's data identity),
  save past a structural refusal, where no field can be placed under a column, and past a timestamp
  or value-field error, which stops the frame-level checks; `check_frame`, the integrity invariants;
  `OHLC_COLUMNS`; `DataError` → exit 2.
- `market_data.py` — the binding and the load. `resolve_data_files` is where the invocation's
  `--data` / `--column` pairs meet the thesis's declared keys, and the loader re-checks the path
  bindings against the declaration it loads. `load_market_data` reads each distinct path once, every
  key bound to it parsing that snapshot, holds the targets to one bar clock, aligns each feed as-of
  in exact ticks, and returns frames over READ-ONLY buffers: a tripwire for the in-place value
  write, which raises instead of serving stale memo results (pandas cannot freeze a frame against a
  replaced column, a breach of the no-mutation contract that `MarketData.clear_memo()` resets). It
  retains each feed's native post-lag prints as `MarketData.externals_native` for the `native` node,
  and the `MarketData` carries the run's evaluation memo.

**`evaluation/`** — Series and Condition nodes turned into per-bar arrays over a `MarketData`;
nothing here measures an outcome

- `vectorize.py` — builds each scalar-param node once: a Series as (value, init) frames, a
  Condition's three channels (value, init, defined) as one array memo, and `firing_mask`, the mask
  both compute paths read. It owns the three-valued rules ("Warmup is no evidence") and reads the
  DSL through its facade alone. Imports `data`, `dsl`.
- `transforms.py` — dispatches a transform node to its kernel.
- `kernels.py` — the numpy/numba array kernels and their numeric invariants (N1–N6). Imports
  `numeric.py` alone.

**`study/`** — the event study: firings → observations → the per-cell summary

- `runner.py` — measures every declared cell once over the whole index and builds the per-cell panel
  off the DECLARED grid. Imports `evaluation`, `analysis`, `data`, `dsl`.
- `paths.py` — the excursion and timing kernels, a pure leaf: arrays in, arrays out, no seikan
  import.
- `sources.py` — the per-source availability ledger, read off the loaded `MarketData` and the entry
  tree's source leaves (`data.market_data`, `dsl.schema`).
- `result.py` — `EventStudyResult`.

**`analysis/`** — estimators over observation pools; imports only the leaves and `types/`

- `stats.py` — the facade, and `STATISTICS_VERSION`. Behind it, one module per estimator family:
  `_pools` (the exact-arithmetic core every pool read stands on, the per-pool descriptive blocks and
  the reliability passes' working types), `_conditioning`, `_hac`, `_cscv`, `_episodes`,
  `_bootstrap`, `_baseline`, `_rotation`. Every statistic is NOMINAL and per-cell. A docstring here
  states how its number is computed: what the number means is `REPORT_FIELDS`, which fields a check
  reads is `METRIC_ROLES`, and what an estimator does not certify is `METRIC_ROLES_DOC`.

**`checklist/`** — grades a summary; imports `analysis` (through `stats.py`) and the leaves

- A package behind one facade (`from seikan.checklist import …`): `_read`, the strict readers over
  drifted input; `_checks_run` / `_checks_cell`, the three run-level and the five per-cell checks;
  `_grade`, `grade_summary` and `CHECKLIST_VERSION`. `grade_summary` returns the report's section
  itself, `{checklist_version, n_cells, n_met, run_checks, cells}`, and rebuilds nothing: the
  thresholds handed in are the checklist that runs. The code holds two properties: it fails closed
  and never raises on drifted input (an integer past the double range, which JSON admits and
  `float()` raises on, included), and the `target_mode` stamp is never defaulted. What each check
  claims is `CHECKLIST_CONTRACT`'s to state.
- `thresholds.py` — `Thresholds` (pydantic-settings, FROZEN, `SEIKAN_` env prefix; FOUR thresholds:
  `min_n`, `min_n_nonoverlap`, `max_concentration`, `max_cells` — no optional thresholds, no profile
  field, no alpha). It seals itself at construction: every threshold's domain admits only its
  default or stricter, and an unknown `SEIKAN_*` variable refuses (the known set is derived from
  `model_fields`, so a deleted threshold's variable is enforced for free). `is_canonical()` feeds
  the report's `identity.thresholds_canonical` stamp.

**`describe.py`** — `seikan describe`

- `describe.py` — pure data profiling: plain numpy/pandas, no numba, no RNG, and nothing imported
  from `evaluation/`, `study/`, `analysis/` or `checklist/`. What it shares with the engine lives in
  leaves: the clock-geometry stamp is `timestamps.bar_spacing`, and the log-ratio and percent-change
  rules, the normal-range edge and the exact integer terms are `numeric.py`'s. Admission is the SAME
  strict read `check-data` performs; refusals get stub profiles, never guesses; bounded output — no
  per-bar array ever rides the document. Imports `data` (the strict reader).

**`reference/`**

- `reference/dsl-schema.md` — the caller-facing guide (`seikan schema --markdown`), shipped in the
  wheel.

### build and runtime

The dev loop is the README's ("Development"): formatting, lint, strict mypy over the whole package,
and the WHOLE test suite, which always runs with zero skips. CI runs it and then builds the wheel,
the distribution a caller installs (`uv build --wheel`). The runtime dependencies are numpy, numba,
scipy, pandas and pydantic only: no services.

The first `seikan run` on a machine pays numba's JIT compile (seconds); kernels are `cache=True`, so
later runs reuse the on-disk cache. By default numba writes that cache next to the kernel sources
(`src/seikan/evaluation/__pycache__/` and `src/seikan/study/__pycache__/`; inside a bundle, next to
the shipped sources). A read-only install has nowhere writable to put it, so it needs
`NUMBA_CACHE_DIR`, the ONE environment requirement the engine imposes outside the `SEIKAN_*`
namespace: the README's "Install" states it to a caller.

There is no blessed bundler spec in this repo. A caller freezing the CLI (e.g. with PyInstaller)
owes three things: ONEDIR, not onefile — a caller's service invokes the CLI repeatedly and onefile
would re-extract numpy/scipy/numba on every call; the `seikan` package shipped as plain `.py` source
(PyInstaller's `module_collection_mode`), because numba's `cache=True` kernels need a real source
file to locate and validate their on-disk cache entries; and a writable cache location
(`NUMBA_CACHE_DIR`).

### absent by decision

Each of these is absent on purpose, not by oversight. Where a caller can work around one, the guide
states how, under the heading named.

- **Thesis lifecycle (draft/active/dormant), data acquisition, source credibility, scheduling,
  report visualization.** They belong to the caller, as does selection among the reported cells and
  the multiplicity that selection carries: a stateless reporter keeps nothing to manage them with.
- **A separate evaluation window.** `data.start` / `data.end` are materialization bounds, so nothing
  warms a series on pre-window history or closes the final windows on post-window data. Separating
  the two windows would re-derive every geometry (the rotation null, the PBO blocks, the baseline,
  the coverage ledgers); what a bounded study loses today is ledgered, as warmup and as `open`. The
  guide's "DataSpec".
- **An age bound on an outcome feed.** A feed is aligned as-of with no age bound, the right design
  for sparse timestamping, so a dead feed serving as `params.outcome.series` closes at 0.0 instead
  of censoring. Whether an outcome feed is alive over the measured window is the caller's data
  honesty, exactly like vintages; a per-feed `max_age`, censoring stale values fail-closed, is the
  shape a bound would take. The guide's "Outcome".
- **Target-clock resampling.** `native(feed, expr)` evaluates on a feed's own clock, but the engine
  has no session calendar, so resampling the target's own bars needs a feed the caller consolidated.
  The guide's "Native-clock transforms".
- **Applicability versus missing data.** A basket member that leaves the universe and stops trading
  is still a raw-source hole to `source_coverage`: telling "inapplicable" from "missing" is a
  versioned ledger-contract change, and until then its hole is reported, never absorbed. The guide's
  population model (`where`).
- **Reference universes and member weights.** A cross-section is always the declared targets; a rank
  against an outside universe and a weighted mean are compositions of existing nodes, so neither
  earns a node. The guide's population model and "Compositions".
