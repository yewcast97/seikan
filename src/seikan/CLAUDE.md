## Working rules for the engine (`src/seikan/`)

What to hold to when changing the engine, and nothing else. The vocabulary is
[`GLOSSARY.md`](../../GLOSSARY.md); the contract — what the CLI promises, the invariants, the
module map — is [`CONTRACT.md`](../../CONTRACT.md); what a caller reads is `seikan schema` and the
guide (`reference/dsl-schema.md`); a function's own rule is its docstring. A rule lives here only
if none of those states it. History lives in commit bodies.

### Changing a number

- **The statistical mechanics are frozen.** A refactor moves no emitted number, key or text. A
  change to an estimator, a check rule or a document's shape is a correction, and it moves a
  stamp.
- **Three stamps, each with its pins.** `STATISTICS_VERSION` (`analysis/stats.py`) versions what
  every estimator means; `REPORT_SCHEMA_VERSION` (`cli.py`) the shape of the emitted documents;
  `CHECKLIST_VERSION` (`checklist/_grade.py`) the checklist's rules. Moving one moves its
  literals in `tests/test_stats.py`, `test_cli.py`, `test_adversarial_e2e.py`,
  `test_checklist_end_to_end.py`, `test_checklist.py`, `test_runner.py` and `test_describe.py`,
  and the guide's two version lines. While a stamp is unreleased, a further change folds into it.
  A text-only commit moves no stamp.
- **Prove a refactor three ways**, each against the PARENT commit: the CLI sweep (every command
  over fixed fixtures — byte-identical artifacts, or only the string leaves the commit names);
  the suite manifest (the digest of every entry-point call each test makes — equal outside the
  tests the commit edits); a two-tree fuzz of the functions the commit touches (`git archive
  <parent> src` beside the tree, random inputs at ordinary and extreme scales, bytes compared).
  State the three results in the commit body.
- **A new test fails on the parent tree**: `git archive <parent> src | tar -x -C <dir>`, then
  `PYTHONPATH=<dir>/src uv run pytest <node>`.
- **Prototype numerics in Python against `fractions.Fraction`** before porting to numba, and keep
  the oracle as the test.
- **Exactness is bought at a measured cost**: state the kernel time before and after in the
  commit.

### Text

- A comment states a rule and its reason, in the present tense. No history, no "was", no
  anecdote of the defect that prompted it.
- One home per rule (root `CLAUDE.md` names the homes). Before writing a sentence, look for the
  place that already says it, and point there.
- `contract.py` is emitted text: `METRIC_ROLES` rides every run report, the rest is `seikan
  schema`. Keys never change without a schema stamp; every compact caveat is one line under 300
  characters (count it); source lines stay within 100 columns.
- A pydantic model's class docstring is emitted by `seikan schema` (`AxisRef`'s is the only one):
  adding or rewording one changes a document.
- The guide is test-bound: every fenced thesis example validates, and the `summary.cells`
  section names every `SummaryCell`, `CellTargetPanel` and `CellPooledPanel` field. A new field
  lands in `REPORT_FIELDS` and the guide in the same commit.
- A name another module of the engine imports is public (no leading underscore); a test may
  import a private name to pin it.
- Wording that has been wrong before, and the form that is right:
  - the fail-closed claim is about HOLES — "a hole in the data can leave a cell unmet, never turn
    it met". A bar a file omits and history before a series starts are not holes;
  - the percent change is `(b − a)/a`, never `b/a − 1`, in prose too;
  - "byte-identical" is scoped to one platform and numeric stack;
  - never "less anti-conservative than `t_hac`" for the bootstrap, "near one half" for `pbo` over
    an odd candidate count, or "understates exactly as n overstates n_nonoverlap" for `std_ret`.

### Code

- **Trust the validated `Thesis`.** Every rule `Thesis.model_validate` enforces holds downstream:
  no `model_construct` backstop in the runner, the kernels, the loader or the API. Only the
  checklist re-refuses, because it reads a document, not a model.
- **One sweep walk** (`dsl/traverse.py`) names the grid's axes and scalarizes the entry. A new
  sweepable param is added to that walk and nowhere else.
- **A new bar-count field takes the bounded aliases** (`PosInt`, `Ge2Int`, `Ge3Int`,
  `NonNegInt`), never a bare `int`: the schema's domain is the executable domain.
- **Kernels skip NaN; hole and state rules live in `vectorize._transform`.**
  `tests/_reference_kernels.py` freezes the kernels' NaN behaviour, so a rule about what a hole
  does to a stateful transform is never moved into a kernel.
- **A node added to `fully_initialized`** keeps every `_operand_full` read a latch, and keeps the
  `native` case (its expression reads prints, never the bar clock).
- **Feed alignment goes through the one exact-tick as-of read** (`market_data._asof`). pandas'
  reindex and union promote a coarser clock to int64 nanoseconds and fail past 2262.
- **Clip a bounded read at the site that knows its bound** — a z-score at its population bound, a
  correlation at ±1. A quotient of two reads has no site that knows.
- **Under `cross_mean`, never divide a bar by N before an aggregate sums bars**: carry the bar's
  exact numerator (`BarNumerators`). `rets_pool` is valid only over rows that hold each bar whole
  or not at all — never a `by_target` panel.
- **No stack-sized temporary outside `kernels._window_batches`**, and one lifted view per call: a
  view rebuilt from a sub-array can change numpy's reduction order.
- **`np.ldexp` flushes a scaled-down value to 0.0**: test the ORIGINAL member for zero, never the
  framed one.
- **No BLAS-backed sum under a reported statistic** (`np.cov`, `@`, `np.dot`): its order is the
  platform's. Exact integer moments (`numeric.integer_terms`) or `math.fsum`.
- **Never reduce a cross-section with `.sum(axis=1)`**: numpy sums a row pairwise, in the order
  the targets are declared in. Sum a row's terms exactly (`kernels._row_exact_sums`; non-negative
  terms need no frame, `kernels._row_square_sums`).
- **The CSV number grammar stays unambiguous**: no two repetitions of `strict_csv._NUMBER` may
  match the same characters (a backtracking grammar is quadratic on a long digit run).
- **numpy's `log1p` and libm's differ by an ulp on some CPUs** (AVX-512 builds): pin each twin in
  its own library, the twins within an ulp of each other.
- **Warnings are errors.** `errstate(over, invalid)` sits on the numpy arithmetic that can leave
  the range where finiteness decides the read, and nowhere else: Python arithmetic (ints,
  `Fraction`, `math.fsum`, float operators) raises or reads `inf`, never warns. A test wraps only
  its own premise arithmetic in `errstate`, never an engine call.
- **A null-data test asserts mechanics** (panels present and reconciling, ledgers balanced),
  never a met rate: the checklist makes no inferential claim, so a null cell can be met.
- **describe's refusal rules are a builder invariant**, held by `tests/test_describe.py`, not an
  emission check.
- **A temporary is never named by extending its target's name** (`serialize.staged_outputs`): a
  target near `NAME_MAX` would overflow.

### Open

- The series-init twin: a trailing window or stateful transform over a late member's `cross_agg`
  broadcast initializes at the member's own init with pre-init broadcast values in its window.
  `_transform` reads the input's init at `t` only.
- A temporary's absolute path past `PATH_MAX` beside a target named shorter than 19 bytes needs
  `dir_fd`-relative writes.
- Recalibrating `rot_p` and `t_hac` under dependent or heteroskedastic nulls is statistical work,
  not a refactor.
