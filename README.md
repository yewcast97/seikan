<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/seikan-lockup-white.svg">
    <img src="assets/seikan-lockup.svg" alt="seikan" width="320">
  </picture>
</p>

seikan is a stateless command-line engine for forward-return event studies of trading and
investment theses, built to be driven by callers. A thesis (JSON) declares an entry
condition, the parameters it sweeps and the horizons to measure — no exit rule, no portfolio
simulation; seikan measures every declared cell over strict CSV data and writes one JSON report.

## Key features

### Every cell, always

Every declared parameter × horizon cell is measured on the full sample and reported, combos that
never fired included: `len(summary.cells) == n_cells_declared` holds by construction.

### No winner

seikan selects, ranks and crowns nothing — no headline scalar, no verdict. Choosing among the
cells, and pricing the multiplicity of having declared them, stays with the caller, against the
stamped grid size.

### A checklist, not a test

Each cell gets a completeness, support and concentration checklist. It makes no significance claim
and certifies no positive expected return.

### Observer-pure measurement

A firing enters at the next bar's open; feed timestamps are availability times, and `lag` models
publication delay. What the engine cannot verify — that timestamps, vintages and universes are
honest — arrives with the data and stays the caller's.

### Fail-closed ledgers

A missing outcome, an undefined decision bar and an unavailable raw input are each counted, and
each refuses the cell: a hole in the data can leave a cell unmet, never turn it met. What a file
never held is not a hole — a bar it omits (a long gap draws a warning), history before a series
starts (warmup) — so each file's extent is stamped in the report and stays the caller's to vouch
for.

### Overlap-honest evidence

An event-time HAC, a rotation null, an episode bootstrap and an episode-deduplicated profile ride
every cell, and CSCV PBO the grid, as evidence — each classed in the report's `metric_roles` beside
its caveat; no check reads any of them.

### Deterministic and stateless

No database, no network, no home directory: identical inputs produce byte-identical reports on
one platform and numeric stack, which the report stamps.

## Install

```bash
uv sync            # or: uv tool install .   (Python >= 3.13)
```

The first `seikan run` on a machine pays numba's JIT compile (seconds); later runs reuse numba's
on-disk cache. Under a read-only install — a wheel installed read-only, a sandboxed venv — numba
refuses to compile a cacheable kernel with nowhere writable to put it, so point `NUMBA_CACHE_DIR`
at a writable directory: the one environment requirement seikan imposes outside its own
`SEIKAN_*` namespace. The cache is a compilation artifact, never run state: its presence, absence
or location changes no number in any report.

## Quick start

```bash
seikan schema                      # the whole contract, machine-readable
seikan hash thesis.json            # canonical identity + the data keys a run must bind
seikan check-data px.csv           # pre-flight a CSV against the strict data contract
seikan describe px.csv             # profile data files; measures nothing
seikan run thesis.json --data PX=px.csv --report-out report.json
```

A minimal thesis:

```json
{
  "name": "deep-drawdown-rebound",
  "data": { "targets": ["PX"] },
  "entry": {
    "type": "first_true",
    "condition": {
      "type": "and",
      "conditions": [
        { "type": "threshold", "left": { "type": "drawdown" }, "op": "<",
          "right": { "type": "constant", "value": -0.4 } },
        { "type": "threshold", "left": { "type": "bars_since_extremum", "extremum": "min" },
          "op": ">=", "right": { "type": "constant", "value": 20 } }
      ]
    }
  },
  "params": { "horizon": [21, 63], "benchmark": "market" }
}
```

Its two horizons make two cells, each graded on its own. It names two data keys — the target `PX`
and the `benchmark` that `"market"` asks for — and the invocation binds them to files, so the
paths are stamped into the report rather than written into the thesis:

```bash
seikan run thesis.json --data PX=px.csv --data benchmark=spy.csv --report-out report.json
```

Exit codes describe how far the run got, never how the evidence looked:

| code | meaning |
|---|---|
| 0 | completed — for `run`, every nominated output was written; per-cell results live in `checklist.cells` |
| 2 | input data failed strict validation (see `data_report`) |
| 3 | invalid request — a usage error, an invalid thesis or threshold set, or an unusable output path |
| 4 | internal error |

## Development

```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy
uv run pytest
```

CI (`.github/workflows/ci.yml`) runs these on every push to `main` and every pull request, then
builds the wheel and checks it ships its package data. `pre-commit install` runs the ruff checks at
commit time.

## Documentation

Each part of the contract is written in one place:

- `seikan schema` — what a caller reads, machine-readable: the DSL JSON Schema, the thresholds, the
  field dictionary, the checklist's rules, the CSV contracts and the exit codes.
- `seikan schema --markdown` — the guide: the DSL, and how to read a report.
- [`CONTRACT.md`](CONTRACT.md) — the engine's contract for maintainers: the CLI contract, the
  invariants with their stated boundaries, and the module map. It is not shipped in the wheel.
- [`GLOSSARY.md`](GLOSSARY.md) — the vocabulary: each term, its meaning, and the words never to
  use for it.
