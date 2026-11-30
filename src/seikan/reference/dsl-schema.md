# seikan thesis DSL — schema reference

A `Thesis` is a pydantic model (run it with `seikan run <thesis.json> --report-out <report.json>
--data KEY=PATH [--column KEY=COL] …`; the machine-readable JSON Schema is `seikan schema`). Time
series are referenced by **logical key** — a name the thesis declares — and the invocation supplies
both facts the document deliberately withholds: `--data` names the CSV behind each key, and
`--column` names which column of that CSV the key reads, needed only where the file holds more than
one numeric series. Every file must satisfy the strict data contract (`seikan schema` →
`csv_format`; pre-flight with `seikan check-data`). A target is an **OHLCV** file (a price) or a
**series** file (a value column — a yield, spread, valuation multiple, strategy index; see
DataSpec); an external feed is one numeric **column** of a CSV, and WHICH column that is arrives
with the run, never with the thesis.

seikan is a **pure observer**: a thesis is an `entry` firing condition + a measurement `horizon`.
There is **no exit condition** — every bar `entry` fires opens an independent, overlapping
forward observation measured over `horizon` bars (sign set by `direction`; WHAT is measured is set
by `params.outcome` — the target's pct return by default). No stop-loss / take-profit / position
state machine.

It is also a **per-cell reporter**: every parameter × horizon cell your sweep declares is
measured over the whole sample and reported independently, including combos that never fired.
seikan does not select, rank, or crown a winner, and no statistic it emits is corrected for the
size of your grid — **you** choose among the cells and own the multiplicity of having looked at
`n_cells_declared` of them. See "Reading the report" below before you act on any number.

## Top level

```jsonc
{
  "name": "iv-mean-reversion",
  "description": "optional, free text",
  "target_mode": "conjunction",  // or "basket" — how multiple targets relate; defaults to conjunction
  "data":   { /* DataSpec */ },
  "axes":   { "N": [20, 60] },   // optional: SHARED sweep axes, read by {"axis": "N"} (see below)
  "entry":  { /* Condition — where the thesis fires */ },
  "params": { /* EventStudyParams — horizon defaults to 1; set it explicitly */ }
}
```

`target_mode` declares how a multi-target thesis's targets relate — `"conjunction"` (the
default: the targets are one joint claim, each measured on its own) or `"basket"` (the
targets form one cross-section per bar, graded as one pool). See "Target modes — conjunction vs
basket" below before declaring a basket.

**The document is STRICT, on purpose.** Unknown keys refuse (`extra="forbid"`), and so do lax
type spellings: `"window": "3"`, `"window": true` and `"window": 3.0` all refuse rather than
coerce to `3` (an integer literal in a float position stays legal — JSON has one number type),
`"per_target": "false"` refuses rather than becoming `false`, and a repeated JSON object key at
ANY depth refuses at parse (Python's last-key-wins would make the effective document depend on
the parser). So do the non-finite literals `NaN` and `Infinity`: Python's JSON decoder accepts
them, JSON proper has none. Validated documents are also frozen: field assignment after
validation raises.

## DataSpec

Series are **named here and located at invocation**. The DSL declares logical keys; `seikan run`
binds each key to a CSV with a repeated `--data KEY=PATH` (relative paths resolve against the
working directory of the invocation), and to a column of that CSV with a repeated `--column
KEY=COL` wherever the file holds several numeric series. A path inside the document would make the
same thesis over re-pulled data a *different* document — `dsl_hash` would move for a reason that has
nothing to do with what is being asked — and a column NAME is that same fact one level in: it is a
property of the file that happens to answer a key (this vendor ships three yields in one CSV under
its own headers, that one ships each in a file of its own), never a property of the question, so a
column in the document would let a renamed header or a split file move a hash the thesis never
moved. So the thesis says WHICH series it measures, and the run says where they are and which
column of each to read.

- `targets`: [str] — the target keys, measured together (one column each). At least one.
- `start` / `end`: optional ISO date strings to clip the window — strict ISO-8601, timezone-naive,
  at most nanosecond resolution (a nonzero fractional digit past the ninth refuses: it would be
  truncated into another instant). They are MATERIALIZATION bounds: the bars are sliced before
  any transform or forward outcome is built, so a bounded study loses its left edge to
  decision-side warmup (warmup, never a hole) and right-censors its final horizons (`open`, which
  the checklist allows). Nothing warms a series on pre-window history or closes the final windows
  on post-window data: give more history and accept measurement from the start bound, or trim the
  CSVs yourself.
- **Target shape, and the one binding a target may need** (no DSL field of its own — the shape is
  read off the file, and the column is bound at invocation). A file WITHOUT open/high/low/close
  columns loads as a **series** target: its value column is measured directly
  (open=high=low=close=value synthesized so the close-reading algebra applies; no volume, so
  `field:"volume"` is unavailable). A series file holding ONE numeric column names itself and needs
  nothing. One holding several says nothing about which of them the target IS, so the run must:
  `--column <target>=<col>`. Leave it out and the load refuses (exit 2) naming the columns the file
  actually holds; misspell it and it refuses the same way, listing them again rather than guessing
  at which one you meant. An **OHLCV** target takes no binding at all — a price target always
  measures its open-to-open prices, so there is no column for one to choose — and a binding on an
  OHLCV file is an error rather than a no-op, because a caller who typed it meant something the
  file cannot do. All targets of one thesis must share one shape (never mix a price with a yield —
  their measurements aren't commensurable).
- `external`: {feed_name: ExternalFeed} — alternative-data feeds (numeric). Reference a feed in a
  condition with `{"type": "external", "name": "<feed_name>"}`. Each entry configures only the
  SEMANTIC read — what the series MEANS to this thesis, which is the only thing the document is
  entitled to fix; the file and the column both arrive with the invocation, like every other
  locating fact:
  - `{}` — one series shared by (broadcast to) every target, answering to the feed's own key.
  - `{"lag": L}` — the same shared series, carrying a publication lag (below).
  - `{"per_target": true, "lag": L}` — **per-target** series (e.g. each target's own IV). It
    answers to one derived key per target, `<feed>@<target>`; cover is by construction, so there is
    nothing to keep in sync with the target list. `lag` is optional here too.

  A feed whose CSV holds several numeric columns says which one it reads at INVOCATION: `--column
  <feed>=<col>` for a shared feed, `--column <feed>@<target>=<col>` for one member of a per-target
  feed — and the members may name DIFFERENT columns, which one DSL field could not say
  (per-target files sourced from different vendors rarely agree on a header). A single-column file
  needs no binding; a multi-column one without a binding refuses at load (exit 2) naming the
  columns it holds, and so does a name no column of the file answers. Matching is
  case-insensitive.

  `lag` (default 0) shifts the feed's timestamps forward before it is aligned onto the bar index, so a
  value is not usable before its real release date. An **int is calendar days**; a string is one or
  more `<number><unit>` terms — `"36h"`, `"1h30m"`, `"1 h 30 min"`, `"1.5 days"` — over the units
  `ns`, `us`, `ms`, `s`/`sec`/`second(s)`, `m`/`min`/`minute(s)`, `h`/`hr`/`hour(s)`,
  `D`/`d`/`day(s)` and `W`/`w` (careful: `"1m"` is one *minute*; `M`, a month, is no duration),
  summed exactly. A lag that is not a whole number of nanoseconds refuses (`"0.5ns"`,
  `"1.0000000001s"` — the clock is nanosecond resolution, and truncating would shift by another
  lag), and so do clock (`"01:30:00"`), ISO-8601 (`"PT1H"`), bare-number (`"5"`) and negative
  forms, and `"nan"`/`"NaT"` (a lag read as NaT would behave as zero, the look-ahead
  direction). A lag that moves a feed's timestamps past the datetime range its clock represents (a
  nanosecond timestamp at `2262-04-11T23:47:16.854775807`, or a coarser timestamp past 2262 under a
  sub-microsecond lag) refuses at load (exit 2, `spec_data_mismatch`). Macro prints publish with a
  delay — model it, e.g. CPI `"lag": 14`.

**Every feed name referenced by the entry condition must be a key of `data.external`** — validation
fails upfront (naming the missing feeds) otherwise. The CONVERSE holds too: a declared feed that
nothing references (entry tree, `params.features`, or `params.outcome.series`) refuses — an unused
declaration still demands a file at invocation and moves the `dsl_hash` without changing the
measurement.

### Data keys

The run's keys live in ONE flat namespace, because that is the namespace you type on a command line
— and it is the namespace BOTH invocation flags address: one key names the file that answers it
(`--data KEY=PATH`) and the column read out of that file (`--column KEY=COL`), so learning the keys
once is learning both flags. In resolution order they are: every target name; then per feed, its own
name (shared) or `<feed>@<target>` for each target (per-target); then `benchmark` when
`params.benchmark` is `"market"` — a reserved key naming the **OHLCV** series excess returns are
measured against. Unlike an external feed the benchmark is *outcome measurement*, not a decision
input: its open price is sampled at exactly the observation's entry and exit bars (never
forward-filled, no lag) — bars where it is missing censor the observation
(`exit_reason="no_benchmark"`). It therefore takes a path like every other key and a column NEVER:
there is nothing for one to select when the answer is always that file's `open`, so `--column
benchmark=…` is refused (exit 3) rather than quietly ignored.

Validation refuses a target or feed name that is empty, carries surrounding whitespace, contains
`=` or `@` (the pair separator and the per-target derivation), is the reserved word `benchmark`, or
is claimed by both a target and a feed. And `seikan run` refuses a `--data` set that does not answer
the declared keys **exactly** — a missing key would measure a thesis you do not have, an unknown one
means you believe this thesis reads something it never mentions, and a key bound twice would make
the run choose which file it read (each is exit 3, before a byte of data is read). `--column` is
judged by the same standard held the other way round: it is OPTIONAL per key (most files name
their own single value column), but a binding that could never be read is refused on sight (exit
3) — a key this thesis does not declare, or `benchmark`. Whether the NAME you bound exists in the
file takes bytes to answer, so that refusal comes from the loader instead (exit 2, listing the
file's columns).

```
seikan run thesis.json --report-out report.json \
  --data NVDA=data/nvda_ohlcv.csv \
  --data AMD=data/amd_ohlcv.csv \
  --data iv30@NVDA=data/nvda_options.csv --column iv30@NVDA=iv30 \
  --data iv30@AMD=data/amd_options.csv   --column iv30@AMD=iv_30d \
  --data benchmark=data/spy_ohlcv.csv
```

Read that run line as two answers rather than one: five keys the thesis declared, five files that
answer them, and two column bindings for the only two files that needed one — the option panels
come from different sources and spell the same quantity differently, which is a fact about those
files and about nothing else. The price targets and the benchmark bind no column at all: an OHLCV
file holds nothing for a binding to choose between.

### The CSV files you reference (the strict data contract)

seikan reads **untrusted external data** strictly: every referenced file is checked before the
engine sees a number, and a violation exits 2 with a machine-readable `data_report` naming file /
column / csv line. The rules are `seikan schema` → `csv_format`: `encoding`, `record_shape`,
`timestamp_column`, `timestamp_format`, `value_columns`, `ohlcv_shape`, `series_shape`,
`warnings_never_refuse`. To prepare a file: name every value column, once (a price file's are
`open`, `high`, `low`, `close` and optionally `volume`; any other file is a series file); write
timestamps as strict ISO-8601 (`YYYY-MM-DD` or a full timestamp), timezone-naive, unique and
ascending, in a column named `datetime` or the first one; write plain decimal numbers (what `repr`
or pandas' `to_csv` emits reads back bit for bit) and leave a missing value empty or `nan`; save
with `\n` or `\r\n` line endings; then pre-flight with `seikan check-data <files…>`. Holes, a
1-bar move above 50% (check your split adjustment) and calendar gaps are warned and admitted:
crashes are the research subject, not dirt.

Macro series are usually indexed by their *period* date, not their release date — add a `lag` to the
external entry (e.g. CPI ≈ 14 days) to avoid lookahead bias. The thesis core forward-fills external
feeds onto the target's bar index, so mixing cadences (a daily target with a monthly feed) is fine.

For a multi-target thesis whose conditions use a per-target feed, declare it per-target and answer
one `--data iv30@<target>=…` per target:

```jsonc
"external": { "iv30": { "per_target": true } }
```

A feed that lives in a multi-column CSV is declared exactly like one that does not (`"skew": {}` —
the entry says nothing about the shape of the file), and the run says which column it reads:

```
seikan run thesis.json --report-out report.json \
  --data SPY=data/spy_ohlcv.csv \
  --data skew=data/options_panel.csv --column skew=iv_skew
```

The thesis is the same document whether the vendor ships one column or twenty, and stays the same
document when they re-head the file next quarter: only the invocation changes.

## Target modes — conjunction vs basket

`target_mode` routes two different questions. **Conjunction** (the default) answers "does this
claim hold for EACH of these?": the targets are one joint claim, measured side by side with
the weakest deciding — a mode a single-target thesis is always in, and the one that forms no
cross-target statistic at all. **Basket** answers "does position WITHIN
this group predict what follows?": the targets form ONE cross-section per bar, the
cross-sectional Series nodes (`cross_rank` / `cross_demean` / `cross_agg`) and
`benchmark: "cross_mean"` become legal, and every cell gains a **pooled** cross-target
statistics block which the checklist grades instead of per-member floors. A basket thesis is
about the RANKING RULE, not its current top name — "the top momentum quintile of this group
outperforms the group", never "buy whichever member ranks first today". The engine still selects
among members never: `by_target` stays in the report as attribution, graded by no check —
`cell_evidence` reads it only to reconcile the pooled block with its members.

In NEITHER mode are the targets a search axis. Under conjunction, wherever a per-cell rule applies
(`support`, `concentration`), one target short of the rule leaves the cell unmet: drop or replace
the target, don't cherry-pick the winners. Under basket, `by_target` is attribution, not a
per-member verdict ("strong in NVDA, weak in AMD" is not a sentence a basket run can support), and
a re-run with a reshuffled member set is a NEW thesis you must count against your own search
budget, not a tuning parameter. In this guide "basket" is exclusively the mode's name.

Both modes stand on the same ONE-bar-clock rule: multi-target runs refuse unequal target indices
(exit 2, naming what is missing where) rather than intersecting them — and basket leans on that
clock doubly, because a bar's cross-section only exists where every member has the same bar timestamps.

A basket's members are distinct series: two members that read the same file bytes and the same
column refuse at load (exit 2, `duplicate_member`, naming both). A member bound twice would enter
every cross-section twice, count its rows twice in the pooled block and split its |return| mass
between two names — a member weight, which no node declares. Bytes are all the load can compare:
a copy edited by a byte, a rescaled series or the same asset from another vendor is a different
file, and that two names denote two things stays yours to vouch for (`identity.data_digests`
records each key's sha256). Conjunction admits a series under two names: it forms no cross-target
statistic for the repeat to move.

What validation refuses (exit 3, `dsl_invalid`), with the exact messages:

- basket below two targets — "target_mode='basket' requires >= 2 targets (data.targets); got N — a
  basket of one is degenerate; use target_mode='conjunction'".
- a cross node outside basket — "cross-sectional node(s) [...] require target_mode='basket' —
  conjunction declares the targets one joint claim, each measured on its own, and forms no cross-target statistic;
  declare target_mode='basket' to rank within the group". `params.features` are scanned too: a
  cross-sectional feature snapshot couples the targets the same way an entry operand does.
- an unsatisfiable definedness floor — "cross-sectional node '<type>' has min_valid=M but only N
  targets are declared; it could never be defined".
- basket + `outcome.kind: "diff"` — "target_mode='basket' cannot be combined with outcome kind
  'diff': the pooled cross-target statistics average returns across members, which needs a
  common unit the engine cannot certify for level changes (bp, index points, ratio turns);
  pct/log are scale-free — use one of those or target_mode='conjunction'".
- `cross_mean` outside basket — "params.benchmark='cross_mean' requires target_mode='basket': it
  demeans each member's forward return by the basket mean, coupling the targets in the OUTCOME
  exactly as cross nodes couple them in the entry condition — which conjunction forbids".

The converse is NOT required: a basket thesis need not carry a cross node — the mode alone
changes the statistical read (the pooled per-cell block, the pooled floors) — and
`benchmark: "market"` stays legal in basket.

**Dense always-on basket conditions: wrap the rank threshold in `first_true`.** A bare
`cross_rank(x) >= 0.8` entry fires (for some member) on nearly EVERY bar — SOME member is always
in the top quintile — so every overlapping observation window chains into ONE transitively
merged episode, `episode_stats.max_episode_share_abs` reads 1.0, and the `concentration`
check refuses every cell. That is the checklist working, not a bug: an always-on condition measures
membership churn smeared into one endless episode, not a decision anyone could time — the same
property any dense conjunction condition has, with the same doctrine answer. The
episode-entry primitive `first_true` (fire on ENTERING the quintile, optional `cooldown`) is
both the honest measurement and the sparse form the episode machinery is built for — see the
third worked example below.

## Series nodes (the operands of conditions)

Leaves:
- `{"type": "field", "column": "open|high|low|close|volume"}` (default `close`)
- `{"type": "constant", "value": 1.23}` — `value` may also be a **list** to sweep the threshold as
  its own axis (like a transform-window sweep); then `name` is **required** to label it, e.g.
  `{"type": "constant", "value": [-0.20, -0.30, -0.40], "name": "dd_thresh"}`. The `name` must be
  unique and not `target`/`horizon` (the engine's own names)/an observation-or-feature column. Or
  `{"axis": "<name>"}` to read a shared axis (no `name` then — the axis is already labelled). A
  SCALAR or axis-referencing `value` refuses a `name`: execution never reads it, so it would move
  the hash without moving the measurement.
- `{"type": "external", "name": "<feed_name>"}`
- `{"type": "calendar", "field": "month|day_of_week|day_of_month|days_to_month_end|hour|minute"}`
  — the bar timestamp's calendar attribute (month 1-12; day_of_week 0=Mon..6=Sun;
  days_to_month_end = calendar days left in the month, 0 = last calendar day; hour 0-23 and
  minute 0-59 read the timestamp AS THE CSV GIVES IT — the engine does not interpret whether a timestamp
  is a bar's open or close). The seasonality primitive: turn-of-month =
  `or(day_of_month >= 25, day_of_month <= 3)`; an opening-range filter on 30-minute bars =
  `and(calendar(hour) == 9, calendar(minute) < 45)`. Calendar-day arithmetic only. The FIRST
  trading day of a month is `change(calendar(month), 1, diff) != 0`; the LAST needs a schedule
  feed (it would read the future session calendar).
- `{"type": "days_since", "name": "<feed_name>"}` — calendar days since the feed's most recent
  NATIVE observation (its real timestamps + `lag`, not the forward-filled values); NaN before the
  first timestamp. The event-distance primitive: PEAD window = `days_since(earnings) <= 3`; also a
  staleness guard on any feed. For SCHEDULED future events (FOMC), feed a user-computed
  days-until-next-event series instead, availability-honest because the schedule is public in
  advance — a `days_until` over timestamps would read the future.

Transforms (the ONE operator family — `window`/`periods`/`alpha` may be a **list** to sweep a
grid, or `{"axis": "<name>"}` to read a shared axis).
There is **no Indicator family** (no RSI/ADX/ATR/OBV/VWAP/ROC); compose what you need from these
primitives. Classic technical indicators are deliberately absent — too widely used to be
informative once everyone already trades them.

A HOLE — a NaN after the input has initialized: a missing value, a domain NaN like `log` of a
non-positive value, an overflow — reaches each transform through what it reads. A trailing window
or a lag is NaN only while it reads the hole and decided again after (a hole inside its warmup
only delays its first value). A transform that carries state across bars — `ema` below
`alpha = 1`, `zscore` with `mean_type: "ema"`, and `rolling_agg` / `drawdown` / `runup` /
`bars_since_extremum` with `window` omitted — has NO value from its input's first hole on: its state after the hole depends on what
the hole hid (a peak it may have set, a mean it would have moved), so it is NaN and initialized
from there, and every decision over it is undefined (`decision_coverage`), a hole before its first
value included. A leading NaN, the input still warming, is warmup as everywhere.

**The transform contract** (T1–T13) — what a decision reads from the arithmetic of every windowed,
cross-sectional and since-event transform: when a thesis fires, what is undefined, what is bounded.

- **T1** A window (a bar's cross-section, an `event_agg` run) of bit-identical values has its mean
  equal to that value, a `std` / `mad` / `cross_demean` of exactly `0.0`, and an undefined (NaN)
  `zscore`, `cross_demean` z-score (`scale: "std"`) and `rolling_corr`. Decimal levels that move in
  lockstep (`y1 − y2`) carry residue at the operands' scale, which is variation.
- **T2** A zero-dispersion bar after the series has initialized is UNDEFINED, like `x / 0`: it
  lands in `decision_coverage` and leaves the cell unmet. Guard a z-score of a series that can sit
  flat (a rate pinned at its floor) with `and(rolling_agg(x, N, "std") > 0, …)`: `std > 0` holds
  on every varying window, exactly where its SMA z-score is defined.
- **T3** `ema` of a constant is exactly the constant and approaches a held value strictly from its
  own side, so `x > ema(x)` reads the same through the whole hold. `zscore` with
  `mean_type: "ema"` decays on a held stretch with its sign kept, however long, reads a decided
  0.0 for as long as its input sits exactly on the computed mean, and never passes its bound
  `√((1−α)/α)`.
- **T4** The boundary of T3: both read exact arithmetic's side of a held value wherever their
  exact mean sits off it by more than the rounding of its steps; a mean landing on the held value
  within that rounding reads the side the rounding left it on.
- **T5** Every mean a decision reads (`rolling_agg`'s, `cross_agg`'s and `event_agg`'s `mean`, the
  `cross_mean` bench leg) is the window's or the bar's exact sum over its count, rounded once: the
  exact sum's sign, exactly 0.0 where that sum is 0, never outside the window's range, whatever
  order the bars or the targets come in.
- **T6** `cross_demean`, the `cross_mean` excess and the SMA `zscore`'s numerator are exact
  deviations from that mean, rounded once: a member, or a bar, at its mean reads exactly 0.0. A
  z-score's magnitude carries its variance's rounding, never its sign. A cross-sectional `std`
  and z-score are one value whatever order the targets come in.
- **T7** `rolling_corr` has its exact covariance's sign (0.0 where that is 0), is exactly ±1 on a
  collinear window, and is exactly invariant under scaling either leg by a power of two.
- **T8** Every z-score and correlation is clipped to its bound, so none reads past it: T3's for
  the EW z-score, and for the others the bound its node's bullet states below. The clip is no
  landing: a z-score whose exact value IS its bound reads the bound or a double just under it
  (T6), so `>=` AT the bound can miss it — put a cutoff below the bound.
- **T9** A value or an intermediate past the double range is NaN: a window variance that overflows
  (deviations past ~1.3e154) in a `std` and an SMA `zscore`, a window's mean whose running sum
  leaves the range. That NaN is undefined on a bar after the series has initialized, its warmup
  before.
- **T10** A series initializes no earlier than its first finite value, so one whose every window
  overflows never initializes: it never fires, an `or` holding it decides on its other branches
  alone, and no ledger counts it. The exception is a series initialized before any value — an
  event node whose latest event a hole in `E` made unknown before its first event (see "Event
  algebra"), a `mask` undefined on its first live bar, a stateful transform whose input holes
  before its first value (see "Transforms"), and a series computed from such an input: it
  initializes there, finite or not, and every overflowed bar after it is undefined. A `cross_agg`
  is never one: its broadcast waits for its own first finite value as well as for the member's
  own first finite value since its init.
- **T11** A varying window whose variance falls below the normal double range (deviations under
  ~1.5e-154, which an `ema` of a change reaches over a held stretch) reads the value the direct
  form has in an unbounded exponent range: a `std` under the smallest subnormal floors there, and
  the EW `zscore`, past its warmup (save an overflow carried forward), is defined at its value on
  every window `std > 0` admits and through a hold, however long. Only a held input's decay is
  out of reach, a z exact arithmetic has sent under `2**-158/α` by then: its variance and
  deviation floor at the smallest subnormal, sign kept (decided, imprecise in magnitude).
- **T12** The limits of the exact frames: a cross-section with a member past `2**996` is summed in
  a frame that cannot hold one below `2**-1046` — its mean and deviations are NaN (undefined) only
  where it holds both — and a `rolling_corr` window holding a nonzero member below `2**-880` of
  its leg's largest has no exact square in its frame, so it is NaN.
- **T13** Every window whose variance is a normal double reads the direct two-pass form about its
  own offset — its first value; a cross-section's range midpoint, its squared deviations summed
  exactly — bit for bit. `ema` differs
  from its plain recurrence only on the steps where a rounded update left its exact interval, and
  an EW z-score whose recurrence stays in the normal range reads that recurrence's value to its
  rounding.

- `ema` (input, exactly one of `window` / `alpha`) — exponentially weighted mean of any Series,
  seeded at the first finite value, with no value from a hole in its input on below `alpha = 1`
  (above). `window` sets `alpha = 2/(window+1)` with a `window`-observation warmup (the classic
  span form); `alpha` states the decay directly
  (`2^-30 ≤ alpha ≤ 1`, e.g. RiskMetrics `0.06`) with warmup `ceil(2/alpha − 1)` observations, so
  the two forms agree bit-exactly where `alpha = 2/(window+1)` for every window below 5,935,198
  bars (past it the float reciprocal's error can warm the alpha form one bar later, same values).
  The floor `2^-30` (`9.313225746154785e-10`) is the bar-count ceiling restated — a power of two,
  its warmup is exactly `2^31 − 1` bars, the longest any window may declare (see "All windows …
  are bar counts" below) — and a smaller alpha refuses at parse (exit 3). Wilder's 1/N smoother is
  `alpha = 1/N` with THIS seed (not an SMA seed); `alpha = 1` (`window = 1`) is the input itself,
  hole for hole — undefined on the hole's bar only, like the input. A list sweeps as `ema_window`
  / `ema_alpha` by which field is set. Rendered `ema(x,20)` / `ema(x,a=0.06)`.
- `zscore` (input, exactly one of `window` / `alpha`, mean_type `"sma"|"ema"` default `"sma"`)
  — `(x − mean) / std`: `sma` uses two-pass population moments over the last `window` bars,
  about the window's first value (so a spread at the level's ulp keeps its z), clipped to the
  population bound `±√(window − 1)` — two points read at most ±1, and `window − 1` equal values
  beside one other sit on the bound in exact arithmetic (T8);
  `ema` uses the West EW recurrence with the EMA's own two forms. `alpha` is only valid with
  `mean_type: "ema"` and must be `< 1` (`alpha = 1` leaves zero EW variance). Sweeps as
  `zscore_window` / `zscore_alpha`.
- `percentile` (input, window) — fraction of the window strictly below the current value
  `count(value < current)/window` in `[0, (window−1)/window]` (the current bar sits in its own
  window, so exactly 1 is unattainable).
- `change` (input, periods=1, kind `"pct"|"log"|"diff"` default `"pct"`) — k-period change,
  mirroring `Outcome.kind`: `pct` = (cur − prev)/prev, `log` = ln(cur/prev), `diff` = cur − prev
  (level change — the honest form for rates/spreads/multiples). `pct` and `log` require BOTH
  endpoints strictly positive and are NaN otherwise (ratio algebras invert silently on a signed
  scale — the same rule the forward outcome applies); signed series belong to `diff`. `pct` is
  the difference over its base, so a rise and the mirror fall off one base cancel exactly
  (100 → 110 is 0.1, 100 → 90 is −0.1). `log` is
  scale-safe — finite for every positive pair, even where the quotient leaves the double range
  (1e200 → 1e-200 is −921.03…) — and signed: a move's reverse reads its exact negation, so the
  log changes of 100 → 110 → 100 sum to exactly 0. A `pct` or `diff` past the range is NaN. A list
  `periods` sweeps as `change_periods`. Prefer `change(kind:"diff")` over composing
  `binary_op(x, shift(x), "-")`.
- `shift` (periods=1) — the input `periods` bars ago (backward-only; leading bars NaN). Prefer
  `change` for k-period pct/log/diff; `shift` remains for level comparisons
  (`close > shift(high, 1)`). Free for the nesting limit, like `binary_op`.
- `rolling_agg` (window, `agg`: `"max"|"min"|"mean"|"std"|"median"|"mad"`) — trailing-window
  aggregate when `window` is set (std is population, ddof=0; NaN until the window is full and
  finite). **Omit `window`** for an EXPANDING (all-time) `max`/`min` only — expanding
  `mean`/`std`/`median`/`mad` are rejected. Prefer the dedicated `drawdown` node for
  depth-below-peak; the composed form `binary_op(close ÷ rolling_agg(close, N, "max"))` remains
  valid. A **simple moving average** is `agg:"mean"` (the window's exact sum over `N`, rounded
  once); **realized vol** is
  `rolling_agg(change(close, kind="log"), N, "std")`. `median` and `mad` are the robust pair:
  `mad` is the median absolute deviation about the SAME window's median, UNSCALED (multiply by
  1.4826 for the normal-consistent sigma), so the **robust z-score** is
  `(x − rolling_agg(x, N, median)) / (1.4826 · rolling_agg(x, N, mad))` — a zero-dispersion
  window has `mad = 0` and divides to NaN (never fires). A rolling median of
  `|x − rolling_median(x)|` is NOT the MAD: each bar's deviation would be taken about a
  different window's median. An even window's median is the midpoint of its middle pair, taken
  so it never overflows (numpy's `(lo + hi) / 2` wherever finite, else the halves' sum, exact):
  levels past half the double range read their median, and a constant window its value with a
  `mad` of exactly 0.0 — the same rule as `cross_agg`'s `median`. The `mad`'s deviations are
  taken in the window's frame about its lower middle value (the median itself on an odd
  window), exact wherever the window lies within a factor of two of it. A window wider than the
  double range (a member more than the largest double from that value) reads its `mad` in its
  halves, doubled, and an even window whose middle pair lies an odd multiple of `2**-1074` apart
  (the half of that gap rounds in the frame) reads it doubled and halved once.
- `drawdown` (optional `input` defaulting to close, optional `window`) — fractional depth below a
  peak: `(input − peak) / peak` (≤ 0; 80 under a peak of 100 is exactly −0.2). POSITIVE-scale
  domain: a non-positive peak → NaN (the ratio inverts on a negative scale; signed series compose
  level reads with `change(kind:"diff")` instead). Omit `input` to read the target's close.
  `window` set → trailing
  N-bar peak; omit `window` → expanding (all-time) peak. "In a ≥30% drawdown" is
  `{"type": "threshold", "left": {"type": "drawdown"}, "op": "<", "right": {"type": "constant", "value": -0.30}}`.
  Counts as one operator level (recovers nesting budget vs composing `binary_op` + `rolling_agg`).
- `runup` (optional `input` defaulting to close, optional `window`) — fractional height above a
  trough: `(input − trough) / trough` (≥ 0), the exact mirror of `drawdown` — positive-scale domain
  included (a non-positive trough → NaN). Reads both ways: recovery/
  stabilization after a trough (`runup >= 0.05`) or extension/overheat near a peak.
- `bars_since_extremum` (`extremum`: `"max"|"min"`, optional `input` defaulting to close, optional
  `window`) — bar count since the most recent bar attaining the trailing/expanding max|min. Ties
  reset to the **most recent** attaining bar. `extremum:"max"` = drawdown duration (bars since the
  peak); `extremum:"min"` = stabilization ("no new low in K bars"). Trailing form NaNs until the
  window is full and finite. Example duration condition:
  `{"type": "threshold", "left": {"type": "bars_since_extremum", "extremum": "max"}, "op": ">=", "right": {"type": "constant", "value": 60}}`.
- `rolling_corr` (`left`, `right`, `window` ≥ 3) — trailing-window Pearson correlation of two
  Series. Per-target TIME-axis only (ranking across the targets at a bar is `cross_rank`, basket
  mode). NaN unless the whole window
  is finite in BOTH inputs AND both legs vary (a constant leg → NaN, never ±1). Exact: its
  moments are summed exactly in a frame per leg and window and rounded once (T7, T12), so it has
  the exact covariance's sign, reads 0.0 where that is 0, and `rolling_corr(x, x)` is exactly 1
  at any scale, 1e300 and subnormal values included; a window holding a nonzero member below
  `2**-880` of its leg's largest is NaN. The value is clipped to `[−1, 1]` (numpy's `corrcoef`
  rule) and is exactly ±1 on a collinear window — every pair on one line, tested in exact
  arithmetic. Counts as one operator level with two children. Recipe for "corr(stock daily return,
  Δ option EOD IV30)": declare the IV feed in `data.external`, then
  `rolling_corr(change(close), change(iv30, kind="diff"), window)`.
  A list `window` sweeps as `rolling_corr_window`.

Cross-sectional transforms (**basket mode ONLY** — see "Target modes" above; using one under
conjunction is exit 3). Unlike the trailing transforms, which operate along each target's own
TIME axis, these operate ACROSS the targets at each bar — the primitives for relative-value
statements ("the cheapest tier within the group outperforms"). A bar's cross-section is defined
only where at least `min_valid` (default 2) targets hold finite values; elsewhere the node is NaN
and the bar simply doesn't fire. `min_valid` is deliberately NOT sweepable — a swept definedness
floor sweeps the SAMPLE, not the thesis. Each node counts as one operator level.

- `cross_rank` (input, min_valid=2) — ascending fraction-rank of the target's value among all
  targets' finite values at the bar: `(avg_rank − 1)/(k − 1)` in `[0, 1]`, average ranks on ties;
  NaN where the target's own value is NaN or fewer than `min_valid` targets are finite.
  `cross_rank(x) >= 0.8` IS top-quintile membership — the quantile primitive; there is no
  separate quantile node.
- `cross_demean` (input, min_valid=2, scale) — the target's value minus the cross-target mean of
  the finite values at the bar (self included), its exact deviation rounded once — a member at the
  mean reads exactly 0.0; same NaN guard. `"scale": "std"` makes it the cross-sectional ZSCORE:
  that deviation over the cross-section's population std (`cross_agg`'s), clipped to the
  population bound `±√(k − 1)` of the `k` members it reduced over (per group under `group`) —
  `k − 1` equal values beside one other sit on it in exact arithmetic (T8) — computed lifted like
  the SMA `zscore` where the cross-section's variance falls below the normal range, and NaN on a
  zero-dispersion bar (never fires). Rendered `cross_demean(x,scale=std)`; the same nesting cost
  as plain `cross_demean`. The quotient `binary_op(cross_demean(x), "/", cross_agg(x, "std"))`
  is legal arithmetic but no bounded z: its roundings can carry it past the bound.
- `cross_agg` (input, `agg`: `"mean"|"median"|"std"|"frac_positive"`, min_valid=2) — a
  cross-target AGGREGATE at each bar, broadcast back to every target column — the breadth /
  dispersion primitive ("70% of the group above its 200d SMA" via `frac_positive` of
  `binary_op(close - rolling_agg(close, 200, "mean"))`; a cross-sectional-vol regime via `std`).
  Unlike the other two, the value is a property of the CROSS-SECTION, not of the individual
  target, so a bar carries the VALUE (for every column) wherever `min_valid` targets are finite
  even when the target's own value is still warming up — intentional, do not "fix". The FIRING
  latch is stricter: a member cannot fire off the broadcast before its own series has
  produced a finite value since its init (its warmup latch also waits for its own input — a value the
  input carried before its init, a broadcast snapshotted in warmup, counts for nothing), so a
  staggered-start basket measures each member only over the history it actually has. `mean` is the finite members'
  exact sum over their count, rounded once; `std` is the population std (ddof=0, matching
  `rolling_agg`); `frac_positive` is the fraction of finite values > 0, in `[0, 1]`.

**The population model** — two optional selectors on every cross node say WHO is in the
cross-section, so a rank is the rank within the population the thesis means, not the global rank
with a filter bolted on afterwards:
- `"where": <Condition>` — ELIGIBILITY. Member g enters the cross-section at bar t iff the
  condition's firing mask holds for g there. A warming (not yet initialized) or decided-False
  member is EXCLUDED: its input is NaN to the kernel and its own output is NaN. ANY member whose
  eligibility is post-warmup UNDEFINED (a hole in its eligibility feed) voids the WHOLE bar's
  cross-section — NaN for every member, fail-closed: a population whose membership is unknowable
  is not a population. **The canonical idiom is `and(E, cross_rank(x, where=E) >= q)`**: a
  once-eligible member that turns ineligible reads post-init NaN from the node, so a bare
  threshold over it is undefined (→ `decision_coverage`), and the outer `and(E, …)` absorbs that
  as a decided False (Kleene F ∧ U = F). The guard does NOT absorb an undefined E of its own
  (U ∧ U = U) — intended; `source_coverage` reports that feed hole too.
- `"group": <Series>` — point-in-time LABELS (typically a `per_target` feed of integer codes; a
  `Constant` is legal and is no grouping). The node reduces WITHIN each distinct finite label at
  each bar; a NaN label excludes the member, and so does a label not yet initialized (a value its
  series carries during its own warmup — a `cross_agg` broadcast into a member whose own data has
  not started — labels nobody yet); `min_valid` applies PER GROUP (a group of one is
  NaN); `cross_agg` broadcasts each group's aggregate to that group's members only. Labels
  compare by exact float equality — use integer codes. A member's label may change over time.
- A member ENTERS the kernel only with a finite, INITIALIZED input: a value its input carries
  before its own init — a `cross_agg` broadcast into a member whose own data has not started, or
  any series computed from one — is no observation of that member yet, so it is neither ranked,
  demeaned nor averaged against its siblings there; the late member thins the cross-section as a
  late-listed one does. A rank or deviation reads its member's label as a second input: a label
  initialized with no value since its init (an event node whose latest event a hole made unknown) is
  undefined for that member, ledgered as every reader of the label ledgers it.
- Nested cross nodes inside `where`/`group` are legal — a liquidity screen selecting the ranking
  population is `where = cross_rank(dollar_volume) >= 0.5` — and each carries its own
  `cross_breadth` entry. `where` operands are decision roots (depth-checked on their own, listed
  by `--root-series-out`); `group` counts as a second child like `rolling_corr`'s. Sweeps inside
  either register in the order input → where → group. Rendered as
  `cross_rank(close,3,where=(elig>=1),group=sector)`.
- `cross_breadth.k` counts the members the kernel REDUCED over — ENTERING (a finite, initialized
  input, and eligible with a finite, initialized label) in a population that cleared `min_valid`
  and whose reduction produced a value (one that overflowed counts nothing), which under `group`
  is each group on its own, summed across groups; a bar voided by an undefined eligibility, or
  whose every group sat below the floor, has `k = 0` and is not evaluated.
- Deferred, by decision: a reference universe OUTSIDE the targets (supply the breakpoints as a
  feed and threshold against them), member weights (the weighted mean is a composition, below),
  and "applicability vs missing data" — a member that leaves the universe and stops trading is
  still a raw-source hole, and telling the two apart is a versioned ledger change.

Combinators:
- `{"type": "binary_op", "left": <Series>, "right": <Series>, "op": "+|-|*|/|min|max"}` —
  element-wise arithmetic of two series (e.g. a fast−slow EMA spread, or a normalized ratio).
  Division by zero yields NaN (the bar simply doesn't fire). `min` / `max` return the smaller /
  larger operand exactly, NaN where either side is; the identity `(a + b − |a − b|) / 2` rounds
  twice and can read above `a` (`min(0.1, 0.2)` → 0.10000000000000002). Rendered `(a-b)`, or
  `min(a,b)` / `max(a,b)`. `binary_op` is "free" for the nesting limit below.
- `{"type": "unary_op", "input": <Series>, "op": "abs|log|sign|sqrt|neg"}` — element-wise unary
  arithmetic; out-of-domain (log of a non-positive, sqrt of a negative) → NaN. `abs` unlocks the
  magnitude classics (Amihud illiquidity `|ret|/dollar-volume`, |surprise| conditioning); for a
  two-sided *condition* prefer `or(z > 2, z < -2)`. Also free for the nesting limit.

### Event algebra (Series nodes that embed a Condition)

The four nodes below turn a **Condition** into a Series by reading its *events*. They close
the substitution trap the plain transforms leave open: a "retest of the breakout level" is a
retest of the level that WAS broken (recorded at the breakout), not of the moving 5-bar high;
"any confirmation since the setup" counts from the setup bar, not from a fixed lookback.

Definitions shared by every node:
- The **event** of a Condition `E` is its firing mask (`value & init & defined` — the same
  firing rule the entry itself uses). `s(t)` is the latest bar `≤ t` at which `E` fired, the
  **current bar included** (`input[t]` is knowable at `t`; for the exclusive forms wrap the input
  in `shift(·, 1)` or the event in `lag(E, 1)`). A new event **replaces** the old one (latest wins).
- Before the first event the node is **warmup** (NaN, not initialized): a thesis whose event never
  fires has no event, which is not a data hole and fires nothing.
- After a post-warmup **hole** in `E` (a bar `E` could not decide — a missing decision input) the
  latest event is UNKNOWN until the next defined event: the node reads NaN while initialized, a threshold
  over it is undefined, and the bars land in the cell's `decision_coverage` ledger (which the
  checklist refuses) — never a silent False. A snapshot (`event_value`, `event_agg`) whose input
  is still in warmup stays in warmup: under every reading of the hole its input had not started.
- Every node is a deterministic, causal function of `E`'s history and the input through `t` —
  the same class of decision-side state `first_true`, `ema` and the expanding extrema carry. No
  fill, no P&L, no position, no future bar: observer purity is untouched.

The nodes:
- `{"type": "mask", "condition": <Condition>}` — the condition as a number: `1.0` where it holds,
  `0.0` where it was decided False, NaN while warming or undefined. It waits like `not` does
  (below): until EVERY condition under it is past warmup — an `or` whose live branch is False
  while another branch still warms has decided nothing, and although its True there is decided
  (T∨U = T, the `or` fires), a series of those Trues alone would be value-selected for every
  reader that skips NaN (an `ema` reading "C held on every bar"). So the mask is NaN, and warmup,
  until every branch is live: a threshold on it, every series computed from it and every history
  read over it (an expanding `max` reads "C has not held since every branch went live") begin
  there, and the `cross_agg` breadth thins the member meanwhile, as it thins a late-listed one
  (`cross_breadth` records the `k`). The condition-level reads (`rolling`, `first_true`, the
  event nodes) still count the live branch's firings. Depth-transparent (like `shift`). The
  bridge for every counting recipe: "at least 2 of A/B/C" is
  `mask(A) + mask(B) + mask(C) >= 2`; breadth of a condition across a basket is
  `cross_agg(mask(C), "mean")`.
- `{"type": "bars_since_event", "event": <Condition>}` — `t − s(t)` (0 on the event bar). Streak
  length is `bars_since_event(not(C))`. Counts one level (no Series child).
- `{"type": "event_value", "event": <Condition>, "input": <Series>}` — `input[s(t)]`: the input's
  value AT the latest event, held until the next one. A NaN input on the event bar reads NaN until
  the next event; later holes in the input are irrelevant (the snapshot was taken). The snapshot
  is warmup unless the input was initialized ON the event bar: a value an input carries during its
  own warmup (a `cross_agg` broadcast into a member whose own data has not started) never becomes
  usable without a new event. Counts one level over `input`.
- `{"type": "event_agg", "event": <Condition>, "input": <Series>, "agg": "sum|max|min|mean"}` —
  the input aggregated over `[s(t), t]`, a resettable running aggregate (`mean` divides by
  `t − s + 1`). Strict finite guard like `rolling_agg`: one NaN input bar inside the window poisons
  the aggregate until the next event; an overflow reads NaN. Counts one level over `input`.

An embedded Condition is a **decision, not a transform level**: it adds nothing to the embedding
node's depth, and its own threshold operands are depth-checked as roots of their own — and
listed by `--root-series-out` beside the entry's outer operands, since each is a reason a bar did
or did not fire. A swept parameter inside an embedded condition (`rolling.window`,
`first_true.cooldown`, `lag.periods`, a transform window, a named constant) is a grid axis like
any other, registered once, in engine order (the embedded condition before the node's `input`).
The same event condition written into several nodes is built once (the evaluation memo keys on
the canonical JSON), but each occurrence of a swept parameter in it is a separate axis — tie them
with a shared axis (see "Shared sweep axes") when they are one parameter.

Recipes (JSON shorthand: `S`, `C`, `E` are Conditions, `x` a Series):
- **Breakout, then retest of the recorded level** — the full document. `S` (the breakout: first
  close above the prior 5-bar high) and `L` (THAT high, recorded at `S`) are spelled out in full
  each time they appear — there are no references in the DSL, and the evaluation memo makes the
  repetition free:
  ```jsonc
  {
    "name": "breakout-retest",
    "data": { "targets": ["px"] },
    "entry": {
      "type": "first_true",
      "condition": { "type": "and", "conditions": [
        { "type": "threshold", "op": ">=",
          "left": { "type": "bars_since_event", "event": {
            "type": "first_true", "condition": { "type": "threshold", "op": ">",
              "left": { "type": "field", "column": "close" },
              "right": { "type": "shift", "periods": 1, "input": { "type": "rolling_agg",
                "input": { "type": "field", "column": "high" }, "window": 5, "agg": "max" } } } } },
          "right": { "type": "constant", "value": 1 } },
        { "type": "threshold", "op": "<=",
          "left": { "type": "field", "column": "low" },
          "right": { "type": "event_value",
            "event": { "type": "first_true", "condition": { "type": "threshold", "op": ">",
              "left": { "type": "field", "column": "close" },
              "right": { "type": "shift", "periods": 1, "input": { "type": "rolling_agg",
                "input": { "type": "field", "column": "high" }, "window": 5, "agg": "max" } } } },
            "input": { "type": "shift", "periods": 1, "input": { "type": "rolling_agg",
              "input": { "type": "field", "column": "high" }, "window": 5, "agg": "max" } } } },
        { "type": "threshold", "op": ">=",
          "left": { "type": "field", "column": "close" },
          "right": { "type": "event_value",
            "event": { "type": "first_true", "condition": { "type": "threshold", "op": ">",
              "left": { "type": "field", "column": "close" },
              "right": { "type": "shift", "periods": 1, "input": { "type": "rolling_agg",
                "input": { "type": "field", "column": "high" }, "window": 5, "agg": "max" } } } },
            "input": { "type": "shift", "periods": 1, "input": { "type": "rolling_agg",
              "input": { "type": "field", "column": "high" }, "window": 5, "agg": "max" } } } }
      ] }
    },
    "params": { "horizon": [5, 10] }
  }
  ```
  On a fixture where bars 0-5 sit at 100, bar 6 breaks to 110, bars 7-8 run higher and bar 9 dips
  to a low of 99.5 and closes at 101, this fires at bar 9 and nowhere else — the retest is of the
  recorded 100, not of the moving 5-bar high (113 by then).
- **Setup → confirm → invalidate**:
  `first_true(and(confirm, event_agg(setup, mask(retest), max) > 0, not(event_agg(setup, mask(invalid), max) > 0)))`
  — "since the setup, a retest has happened and no invalidation has".
- **Any / all / at-least-K of `C` since `S`**: `event_agg(S, mask(C), max) > 0` /
  `event_agg(S, mask(C), min) > 0` / `event_agg(S, mask(C), sum) >= K` (current bar included).
- **Re-arm, not re-cross** — "first recovery above −1 after a FRESH excursion below −2":
  `and(z > -1, shift(event_agg(first_true(z < -2), mask(z > -1), max), 1) < 0.5)` — the `shift`
  reads "`z > -1` has not held on any bar since the arm, before this one". A bare
  `first_true(z > -1)` fires on every re-crossing instead.
- **Streak length**: `bars_since_event(not(C))` is the number of consecutive bars `C` has held.
- **Previous swing high**: `event_value(E, shift(event_value(E, x), 1))` — the value recorded at
  the event before the latest one.
- **VWAP since an event**: `event_agg(E, close * volume, sum) / event_agg(E, volume, sum)`.
- **Strict ordering** — "A held on a PRIOR bar, then B now": `and(rolling(any, lag(A, 1), N), B)`.
  `rolling(any, A, N)` includes the current bar and fires when A and B first turn true together.
- **Session window on intraday bars**: `session_open = change(calendar(day_of_month), 1, diff) != 0`
  marks each day's first bar; `bars_since_event(session_open)` is the bar-of-session clock;
  the opening range is `event_agg(session_open, high, max)` / `event_agg(session_open, low, min)`.
- **Breadth of a condition** across a basket: `cross_agg(mask(C), mean)`.

Not adopted, by decision: a `quorum` node (`mask(A) + mask(B) + mask(C) >= K` is the exact
spelling), named sub-expression references (the memo makes a repeated subtree free, and a shared
axis carries the identity that matters), and a looser `rolling(any)` over undefined bars
(fail-closed by doctrine).

**Compositions, no node needed** — each of these is a `binary_op` away and gets no operator of
its own: a rolling SUM is `N · rolling_agg(x, N, mean)`, the exactly rounded mean times N (which
can miss the sum's own double by an ulp: `3 · mean(0.1, 0.2, 0.3)` reads 0.6000000000000001); a
value-valued QUANTILE is not needed because `percentile(x, N) >= q` already answers "is x above
its own trailing q-quantile"; a weighted cross-sectional mean is
`cross_agg(x · w, mean) / cross_agg(w + 0 · x, mean)` — `0 · x` is NaN exactly where `x` is, so
both means average over the same members (a plain `cross_agg(w, mean)` also counts a member
whose `x` has not started, and reads below every available `x`), each mean exactly rounded and
the quotient rounded once more; a rolling beta is
`rolling_corr(a, b, N) · rolling_agg(a, N, std) / rolling_agg(b, N, std)` (tie the three windows
with a shared axis, see below).

### Native-clock transforms

- `{"type": "native", "name": "<feed>", "expr": <Series>}` — evaluate `expr` on the feed's OWN
  clock (over its native prints, in print order), then align the RESULT onto the bars with the
  same backward-asof rule a raw feed uses. The sampling clock of a transform is otherwise the bar
  clock: `rolling_agg(external(eps), 8, std)` counts eight BARS of the forward-filled feed — eight
  days of the same quarterly print — while `native(eps, rolling_agg(eps, 8, std))` counts eight
  RELEASES. And every print between two bars is seen: three prints inside one day collapse to the
  last one under as-of alignment, so no bar-clock expression can tell `[10, 20, 30]` from
  `[99, 20, 30]`; their native three-print means (20 vs 49.67) differ.
- Availability-honest by construction: the value at print `i` is computed from prints `≤ i` and
  becomes usable at the first bar timestamped at-or-after print `i`'s (post-`lag`) availability time.
  A `lag` on the feed shifts every print BEFORE the native evaluation; pair with
  `days_since(feed) <= N` for a freshness guard on the same timestamps.
- `expr` reads exactly ONE feed — `external(name)` with this node's `name` — plus constants,
  through the single-input time transforms (`ema`/`zscore`/`percentile`/`rolling_agg`/
  `drawdown`/`runup`/`bars_since_extremum`/`change`/`shift`/`unary_op`), `binary_op` and
  `rolling_corr`. Refused, each naming the offending node: a target `field` (the bar clock —
  note `drawdown`/`runup`/`bars_since_extremum` default `input` to close, so pass `input`
  explicitly), another feed, `calendar`/`days_since` (properties of the bar index), a cross node
  (ranks across the targets at a bar), an event node or `mask` (a Condition decided on the bar
  clock), a nested `native`, and an `expr` that never reads the feed.
- Counts one level over `expr`. The feed is evaluated over its WHOLE print history (feeds are not
  sliced by `data.start`/`end`; the bars they are aligned onto are) — causal on print order. An explicit
  NaN print is a hole on the native clock, and the `sources` panel ledgers it under its
  own `native:<feed>` leaf at the bar it arrives at (and on every later bar it stays the feed's
  latest print, like the `external` leaf) — including a NaN print absorbed BETWEEN two
  bars, which the as-of aligned `external:<feed>` leaf never sees (a bar keeps only its interval's
  last print) while the native evaluation reads every print. The leaf starts at the bar
  the feed's first finite print arrives at (its `first_available`; leading NaN prints are
  warmup), and since a native read consumes the WHOLE print history, a NaN print timestamped before
  the first bar (after the feed's first finite one) counts on the first bar: `data.start` slices
  the bars, never the prints, so it cannot clear that hole — repair the feed, or trim its history
  before the hole — while `data.end` can end the interval before a hole that arrives inside it.
  The ledger counts every print the read consumes without modelling how far back the expression
  reaches, as every leaf is counted whichever parameters read it. A NaN produced INSIDE the
  expression (`log` of a non-positive print, `x/0`) is a domain NaN, not a missing print: like any
  domain NaN it is no `sources` hole, and past the node's init it is undefined like any series'
  NaN (under an `ema` or an expanding extremum, from that print on). That init is the expression's
  first finite value on the PRINT
  clock, carried onto the bars beside the value: a finite print that a later print supersedes
  inside one bar interval initializes the node all the same, so a domain NaN on the bars after it
  is a hole, never warmup.
- Recipes: **SUE** (standardized unexpected earnings over eight releases) =
  `native(eps, change(eps, 4, diff) / rolling_agg(change(eps, 4, diff), 8, std))`; a true
  **10-week EMA** = a caller-consolidated weekly close timestamped at week completion +
  `native(weekly, ema(weekly, 10))`. Deferred: resampling the TARGET's own bars (weekly from
  daily) still needs a caller-consolidated feed timestamped at period completion — the engine has no
  session calendar.

### Shared sweep axes

The defect: a rolling beta `rolling_corr(Δp, Δm, N) · std(Δp, N) / std(Δm, N)` spelled with
three `[20, 60]` lists declares THREE independent axes (`rolling_corr_window`,
`rolling_agg_window`, `rolling_agg_window_2`) and eight cells — six of which mix windows the
thesis never meant — where the thesis has ONE parameter `N` and two cells. The rule:

- Declare the axis once at the top level, `"axes": {"N": [20, 60]}` (an int list or a float
  list, distinct values, at most 64), and reference it from any sweepable ENTRY param with
  `{"axis": "N"}` — a transform `window`/`periods`/`alpha`, a `constant.value`, a
  `rolling.window`, a `first_true.cooldown`, a `lag.periods`.
- A shared axis is recorded ONCE — in `summary.params`, in every `cells[].params`, as one observations
  CSV column — under its declared name, at the position of its first reference, and counts once
  toward the 64-cell cap however many params read it. Every reference site resolves to the same
  value in each cell.
- Refused at parse (exit 3), before any data is read: a reference to an undeclared axis; a
  declared axis nothing references (it would move the `dsl_hash` without changing the
  measurement); `"axes": {}` (omit the field instead; `null` ≡ omitted); an axis value that does
  not fit a param that reads it (`[0.5, 1.5]` into an integer window, `2` into
  `rolling_corr`'s ≥ 3 window, a `rolling(count)` window below its `min_count` — every value is
  re-validated against every referencing param — or that the param cannot hold exactly: an int
  read by a float param past 2**53 can round, and `[2**63 − 1, 2**63]` into `constant.value` would
  run one threshold under two labels); an axis named `target`/`horizon`, an observations or
  feature column, an auto-named axis present in the tree (`ema_window`), or a swept constant's
  `name`; a reference inside `params.features` (features are scalar); and `params.horizon`
  never reads a shared axis (it is its own axis by construction). An axis of length one is
  legal (a one-value sweep that keeps `N` visible as a named parameter); an axis named like a
  feed or target is legal (separate namespaces).
- An int axis may serve a float param (`Constant.value` stores `20.0` where `EMA.window`
  stores `20`; `cells[].params["N"]` is `20`) wherever a double holds the value exactly.

The rolling beta, correctly:
```jsonc
{
  "name": "beta-regime",
  "data": { "targets": ["px"] },
  "axes": { "N": [20, 60] },
  "entry": {
    "type": "threshold", "op": ">",
    "left": { "type": "binary_op", "op": "/",
      "left": { "type": "binary_op", "op": "*",
        "left": { "type": "rolling_corr", "window": { "axis": "N" },
          "left":  { "type": "change", "kind": "diff", "input": { "type": "field", "column": "close" } },
          "right": { "type": "change", "kind": "diff", "input": { "type": "field", "column": "volume" } } },
        "right": { "type": "rolling_agg", "window": { "axis": "N" }, "agg": "std",
          "input": { "type": "change", "kind": "diff", "input": { "type": "field", "column": "close" } } } },
      "right": { "type": "rolling_agg", "window": { "axis": "N" }, "agg": "std",
        "input": { "type": "change", "kind": "diff", "input": { "type": "field", "column": "volume" } } } },
    "right": { "type": "constant", "value": 0.0 }
  },
  "params": { "horizon": [5, 10, 21] }
}
```
`summary.params == ["N", "horizon"]`, six cells, each observations row carrying its `N`.

**Nesting limit:** operators may nest at most **five levels** deep. Each transform (`ema`,
`zscore`, `percentile`, `rolling_agg`, `drawdown`, `runup`, `bars_since_extremum`, `change`,
`rolling_corr`, the cross-sectional nodes, and the event nodes `bars_since_event` /
`event_value` / `event_agg`) counts one level, so a five-stage pipeline like
`zscore(ema(percentile(change(rolling_agg(...)))))` is the deepest shape allowed and a sixth
wrap is rejected at validation; `native` counts one level over its `expr`. `binary_op` /
`unary_op` / `shift` / `mask` are transparent (they
don't count as a level), so `binary_op(ema(x), ema(y))` costs one level, not two; `rolling_corr`
counts one level over its deeper child. A Condition embedded in an event node is invisible to the
count of the node that embeds it — its own operands are checked as roots. Depth is a budget, not a
goal — every extra level is another window a reader must audit, so prefer the shallowest
expression that says the thesis.

## Condition nodes

- `{"type": "threshold", "left": <Series>, "op": "<|<=|>|>=|==|!=", "right": <Series>}`
- `{"type": "and|or", "conditions": [<Condition>, <Condition>, ...]}`  (min 2)
- `{"type": "not", "condition": <Condition>}` — three-valued negation: a hole stays undefined
  (`¬U = U`), and warmup stays warmup. Every condition node has no truth value while it warms,
  and `not` is initialized only where EVERY condition under its operand is past warmup — not
  merely where the operand itself is. The difference is `or`, which initializes on ANY branch so a
  staggered-warmup disjunction fires from its live branch (T∨U = T): its False while a branch
  still warms is no-decision, not a decided False, so `not(or(A, B))` ("none of these") waits for
  A and B both. The same holds through `rolling`/`lag` (their windows/shifts) and into conditions
  embedded in the operand's series (`mask`, the event nodes, a cross node's `where`), on each
  member's own column — on every bar the operand reads them: through a `shift` / `change` the
  bar it reads back to, through a trailing window every bar of the window, through a transform
  that carries state (`ema`, the EW `zscore`, an expanding aggregate) every bar it has read (one
  read while a branch still warmed stays in the state, so the negation stays warmup for good),
  through an `event_value` / `event_agg` the event bar its input was read on
  (`not(shift(bars_since_event(or(A, B)), 20) > 1000)` waits for A twenty bars longer, exactly
  as `lag(not(bars_since_event(or(A, B)) > 1000), 20)` does, and
  `not(rolling_agg(bars_since_event(or(A, B)), 40, "min") > 39)` 39 bars longer, as
  `not(rolling(all, bars_since_event(or(A, B)) > 39, 40))` does). The nodes that read the firing mask differ by
  design: an event, a `first_true` edge and
  a `where` population read the FIRING MASK, for which a warming branch is simply not firing —
  `bars_since_event(or(A, B)) > 5` counts B's events while A warms, where
  `not(rolling(any, or(A, B), 6))` waits for A. Spell "none of these lately" with the `not` form
  when every branch's warmup must be over.
- `{"type": "rolling", "window": N, "agg": "all|any|count", "condition": <Condition>}` — fires when
  the inner condition held on every (`all`) / at least one (`any`) / at least `min_count` (`count`)
  bar of the trailing window. `count` **requires** `min_count` (the K of "at least K of N", e.g. `>= 3
  of the last 5 bars closed down" = `{"agg": "count", "window": 5, "min_count": 3, "condition":
  <close-down>}`) — a sustained-regime condition `all`/`any` can't state. `window` may also be a **list** to
  sweep the trailing-window length as its own `rolling_window` axis (like a transform-window sweep),
  e.g. `"window": [3, 5, 10]` — or `{"axis": "<name>"}` to read a shared axis; keep `min_count`
  scalar. Prefer `bars_since_extremum(max) >= N` for
  true duration-since-peak; `rolling` + `agg:"all"` over a drawdown threshold remains valid as
  "sustained depth for ≥ M bars".
- `{"type": "first_true", "condition": <Condition>, "cooldown": K}` — **episode entry**: fires only
  on a false→true transition of the child's firing mask. The first True after warmup does NOT
  count (must have seen an initialized False first): a regime already true when the child warms up
  does not fire. Optional `cooldown`
  (default 0) suppresses re-fires for K bars after a fire; a list sweeps as `first_true_cooldown`
  (or `{"axis": "<name>"}` reads a shared axis). A hole in the child (a bar it could not decide)
  could have been either value, and `first_true` carries every completion forward: a bar is
  undefined (→ `decision_coverage`) exactly where the completions disagree on whether it fires,
  however far from the hole — a cooldown whose phase the hole may have shifted can keep them apart
  for good — and decided wherever they agree, the hole bar itself included when no completion could
  fire on it (all cooling down, the bar before it True, or the child not yet past its first False).
  A hole whose completions re-converge before they disagree on any fire is absorbed like
  `F ∧ U = F`: it leaves `decision_coverage` clean, and a raw-leaf hole there is refused by
  `source_coverage` instead. A hole bar no completion could fire on is absorbed when the cooldown
  runs on past it (a cooldown bar other than the cooldown's last: the later cooldown bars overwrite
  what it wrote) or a decided False follows it; otherwise a True right after it is an edge in
  exactly the hole's False completion, and so undefined.
  The episode-entry primitive: measure forward return from the bar a regime is first entered
  (deep drawdown, end-of-bull risk alarm, …), not every bar inside it. Also the **crossover recipe**:
  `first_true(threshold(fast > slow))` (there is no dedicated crossover condition). Sparse episodes
  legitimately leave the per-cell `support` floors unmet (`n >= min_n`, `n_nonoverlap >=
  min_n_nonoverlap`: 30 and 8 unless set stricter — per target in conjunction, on the pooled panel
  in basket) — that is
  the checklist working, not a bug: the pool is too thin to carry a support claim, there is no
  alternate rare-event checklist, and nothing is lost by it because the cell's complete
  statistics (episodes, concentration, `rot_p`, `t_hac`, its coverage ledgers) are reported
  either way for you to read.
- `{"type": "lag", "condition": <Condition>, "periods": k}` — the child's decision `k` bars ago
  (default 1), all three channels shifted back together: value, init and defined read `[t − k]`,
  so a hole moves with the decision it affects, and the leading `k` bars are warmup. Backward-only
  (`k ≥ 1`); a list sweeps as `lag_periods`; a `k` at or beyond the index length never
  initializes. The typed temporal primitive — strict ordering ("A on a PRIOR bar, then B now") is
  `and(rolling(any, lag(A, 1), N), B)`, where `rolling(any, A, N)` alone fires when A and B first
  turn true together. Pair it with the event algebra above (`lag(E, 1)` is the exclusive event).

### Thesis recipes (archetype-neutral engine)

The engine validates **any** observer-pure thesis (entry + horizon; no exit) — per-target
time-series under conjunction, cross-sectional under `target_mode: "basket"`. Four recipes
here, (a) to (d); (a), (b) and (c) are each worked in full as an example at the bottom of this
guide:

#### (a) Deep-drawdown rebound / mean-reversion

Observer-native pattern for "stock endured a material drawdown, looks cheap, then rebounds":

1. **Depth** — `drawdown` (trailing N-bar or expanding) `< -(X)` e.g. `-0.30`.
2. **Duration** — `bars_since_extremum` with `extremum:"max"` `>= N` (bars since the peak), or
   wrap depth with `rolling` `agg:"all"` over M bars (sustained depth).
3. **Recovery / stabilization guard** (optional but recommended) — `runup >= r` (bounced off the
   trough) and/or `bars_since_extremum` with `extremum:"min"` `>= K` (no new low for K bars).
4. **Episode entry** — wrap with `first_true` so each drawdown episode contributes one observation.
5. **Valuation** (optional) — `and` with a `threshold` on an `external` PE/PB feed (CSV; set
   publication `lag`). No built-in valuation ratios.
6. **Horizon** — long forward window in **bars** (e.g. ~21×months on daily); convert calendar
   months yourself — windows are bar-indexed.
7. **Benchmark** — `params.benchmark: "market"` + a `benchmark` data key so long-horizon results are
   excess-of-market, not beta. Direction defaults to `longonly`.

Post-entry path evidence rides the observations CSV (`--observations-out`) as `mae` / `mfe` (the
RAW-path worst adverse and best favorable interim marks), `bars_to_positive` and `bars_to_trough`
— read them for your own deployment judgment — and per cell × target as `mae_quantiles` /
`mfe_quantiles`, so the path read does not require the CSV. There is no aggregate path-risk panel
and no cost model: those would be winner-only summaries, and there is no winner to summarize. The
decision side has two files, split by the question they answer: `--root-series-out` writes the
per-bar VALUES of every root series (the *why* a bar did or did not fire), `--firings-out` the
per-bar 0/1 firing mask of every parameter combo × target (the *whether*). A firing on the
**final bar** appears in the firings CSV alone: it has no next open to enter at, so it opens no
observation, and only the rotation nulls still read it (`pooled.rot_p` / `pooled.rot_n_null` can
move for a member with no row). To ask "is my thesis firing right now?", read that file's last row
(the library equivalent is `api.list_firings`, whose `firing_mask` reports raw firings), never an
empty observations tail. `seikan schema` → `root_series_csv`, `firings_csv` state both files'
contracts.

#### (b) End-of-bull / exit risk-alarm

Observer-native pattern for "synthetic warning features fire → leave before the peak":

1. **Feeds** — declare each warning feature in `data.external` (e.g. reverse IV skew, long leverage,
   opinion heat) with honest publication `lag`. Normalize via `zscore` / `percentile` / `change`.
2. **Composite** — either an `and` of thresholds, or a weighted sum via transparent `binary_op`
   (stays within the 5-level nesting cap) then threshold the score.
3. **Episode entry** — wrap with `first_true` so each alarm episode contributes one observation.
4. **Direction** — `params.direction: "shortonly"` so the measured edge is positive when price
   falls / underperforms after the alarm (the checklist requires a positive edge).
5. **Horizon** — sweep the forward window as a response curve (e.g. `[5, 21, 63]`).
6. **Benchmark** (optional) — `params.benchmark: "market"` (+ `--data benchmark=…`) to strip beta from the excess underperformance.

#### (c) Cross-sectional rank entry (basket)

The basket archetype — "entering the top momentum quintile of this group precedes outperformance
of the group" — worked in full as the third example at the bottom of this guide ("multi-factor
basket"):

1. **Mode** — `target_mode: "basket"`: the targets are ONE cross-section, graded on the `pooled`
   panel.
2. **Rank** — `cross_rank(change(close, 21)) >= 0.8`, the member's rank among the basket at the
   bar.
3. **Episode entry** — wrap with `first_true` (+ `cooldown`): SOME member is always in the top
   quintile, so the bare rank is an always-on condition that merges into one episode.
4. **Benchmark** — `params.benchmark: "cross_mean"`, so each return is the excess over the
   basket's own same-window mean.

#### (d) Population-relative rank (basket)

"Top quintile of 21-day momentum AMONG the liquid, investable names" — not the global rank with
an eligibility filter bolted on (which fires nobody when every top-ranked name is ineligible):

1. **Eligibility** — a `per_target` feed `elig` (1/0, or any condition over feeds: a liquidity
   screen `cross_rank(dollar_volume) >= 0.5` nests legally inside `where`).
2. **Rank within the population** — `cross_rank(change(close, 21), where=E)` with
   `E = elig >= 1`.
3. **The outer guard** — `first_true(and(E, cross_rank(...) >= 0.8))`: `and(E, …)` turns a
   member's post-eligibility NaN into a decided False, `first_true` fires on ENTERING the
   quintile (the dense-condition doctrine). `cross_breadth.k` then counts the eligible members per
   bar, and any member whose eligibility is unknowable on a bar voids that bar for everyone —
   ledgered in `decision_coverage`, refused by the checklist.
4. **Sector-relative** instead: `group: sector` (a `per_target` feed of integer codes) ranks
   within each sector at each bar; `where` and `group` compose.

All windows (`horizon`, `rolling.window`, transform windows) are **bar counts**, not calendar
months. Every bar-count parameter — a transform `window`/`periods`, `rolling.window`/`min_count`,
`first_true.cooldown`, `lag.periods`, `params.horizon`, and every shared-axis value one of them
reads — is at most `2^31 − 1` (`2147483647`, the JSON Schema's `maximum`); a larger one refuses
at parse (exit 3) whatever the data — no series approaches it, and far enough past it no machine
integer a kernel takes can hold it. A cross node's `min_valid` carries the same `maximum`
because it shares the integer type, but it is a member count, refused long before by its own
floor (no more than the declared targets). Within the ceiling a parameter longer than the data
is legal and keeps its ordinary outcome: a window, `periods` or lag is all warmup and never
emits, a `cooldown` fires its first edge and holds every later one, and a horizon the joined
index cannot close refuses a measuring run as insufficient data (exit 2). Alternative-data feeds
are external CSV files, not DSL builtins.

## EventStudyParams (set `horizon` explicitly)

`horizon` (**defaults to 1 — set it explicitly**; the default is only a neutral fallback for the
immediate next-period return. The forward measurement window in bars; a **list** sweeps it as its own
`horizon` axis → a return response curve, e.g. `[1, 5, 10, 20]`), `direction`
(`longonly`|`shortonly`, default `longonly` — the sign of the measured return), `outcome`
(what a firing measures — see below; omitted = the target's pct return), `benchmark`
(`"market"`|`"cross_mean"` (basket only)|omitted — see below), `features` (see below). That is the
whole model. Returns are raw
`(exit − entry)/entry` unless a `benchmark` makes them excess returns.

**The declared grid is capped at 64 cells.** The grid is the product of every swept entry axis's
values and the horizons, and a thesis declaring more than 64 cells refuses at validation (exit 3,
`dsl_invalid`) before any data is read — whatever `max_cells` is set to: that threshold can only
lower the ceiling the report's `search_cap` check holds a run to.

**There is no sampling parameter of any kind.** Every declared parameter × horizon cell is measured over
the WHOLE index and reported independently, so the DSL cannot express a partition of the data that
some cells see and others do not. The circular-shift rotation null likewise always uses every
non-identity shift, so its resolution is a property of the series length, never a choice.

**Keys that do not exist — a thesis carrying any of them is rejected (exit 3, `dsl_invalid`)**,
because `extra="forbid"` applies to every DSL model:

- `oos_fraction` / `selection_mode` — there is no in-sample/out-of-sample split: no
  holdout, no embargo, no cut timestamp, no tail and no sign test. Every cell is graded on
  full-sample evidence, and nothing seikan reports is an out-of-sample confirmation. There is no
  replacement key, because the thing they would parameterize — selecting a winner in-sample and
  confirming it on a reserved tail — is not something this engine does.
- `n_rotations` — the rotation null uses every non-identity shift; there is no cap to set, so its
  resolution is a property of the series length rather than a choice.
- `exit`, `fill_timing`, `init_cash`, `fees`, `slippage` — observer purity: no exit rule, one
  entry (the next bar's open), no portfolio simulation, no cost model.

**Outcome (`params.outcome`)** — WHAT each firing measures:
- `{"series": "target" (default) | "<declared feed name>", "kind": "pct" (default) | "log" | "diff"}`.
  Omitting the field and writing `{}` are the SAME document (both canonicalize to the filled
  default and hash identically); an explicit `"outcome": null` refuses — it would be a second
  spelling of the same default, splitting one thesis into two identities.
- `kind: "diff"` measures the level CHANGE `b − a` in the series' own units — the honest form for
  yields/spreads/multiples, where a percent of a near-zero or sign-crossing level is meaningless
  ("the 10y falls 50bp" is `direction: "shortonly"` + `outcome: {"kind": "diff"}` on a yield
  target; `mean_ret` is then in level units, not a percent).
- `series: "<feed>"` measures a FEED's forward evolution instead of the target's price — "when the
  target dips, implied vol rises over the next 5 bars" is `outcome: {"series": "iv", "kind":
  "diff"}`. The feed must be declared in `data.external`; a window the feed can't cover censors as
  `exit_reason="no_outcome"`. A feed is aligned as-of with NO age bound (the right design for
  sparse timestamping), so a DEAD outcome feed — no new prints — yields equal endpoints, which
  measure as finite 0.0 returns and close as `horizon`, never `no_outcome`. A decision-side feed
  can be held fresh (`days_since(feed) <= N`); the outcome side has no such bound, so whether an
  outcome feed is alive over the measured window is yours to vouch for.
- `pct` and `log` are RATIO algebras and require **both endpoints strictly positive**: off a
  positive scale neither fails loudly (a percent change through zero returns a finite number with
  an INVERTED sign; `ln` of a negative/negative ratio is finite too), so a non-positive endpoint
  censors the observation as `exit_reason="no_outcome"` instead of minting a garbage return — which
  the per-cell `outcome_coverage` check then refuses. `diff` is untouched (a yield crossing zero is
  a real move, not a domain error). OHLCV targets cannot reach this; series targets and feed
  outcomes can. `pct` = (b − a)/a and `log` = ln(b/a) are the decision side's rules (see `change`;
  `describe` reads both, `drawdown`/`runup` the first): under `pct` a rise and the mirror fall off
  one base cancel exactly, under `log` a move and its reverse, never a rounding residue the support
  floor could grade (three or more moves only to rounding, as any floating-point sum: +10%, +20%
  and −30% read 0.1, 0.2 and −0.3, whose doubles sum exactly to `2**-55`). A `pct` or `diff` past
  the range has no representable value and censors as `no_outcome`.
- The entry is always the next bar (`t+1 → t+1+h`) — no same-bar look-ahead, whatever the outcome.
  `benchmark: "market"` works with `pct` and `log` (the benchmark leg is measured in the OUTCOME'S
  OWN algebra, so a `log` outcome yields the true log-excess `ln(tgt ratio) − ln(bench ratio)`) but
  is **refused with `kind: "diff"`** at validation: a diff outcome is in the target's own level
  units and subtracting a benchmark RETURN from it is incommensurable however it is computed. The
  summary self-describes via `outcome` / `target_shape`.

**Benchmark (excess returns)** — at horizons of ~20+ bars a raw forward return mostly reflects
whether the MARKET went up, not the thesis; long-horizon theses should set `benchmark`:
- `"market"` — each observation becomes the EXCESS over the same-window return of the
  `benchmark` series:
  `(tgt[t+1+h] − tgt[t+1])/tgt[t+1] − (bench[t+1+h] − bench[t+1])/bench[t+1]` (sign
  applied last; under `shortonly` you profit when the target *underperforms* the benchmark).
- `"cross_mean"` (**basket mode ONLY** — validation refuses it under conjunction) — each member's
  observation becomes the EXCESS over the basket's own same-window mean forward return, all
  declared members, self included, measured in the outcome's own algebra — the relative-value
  read "did this member beat the basket?". It takes no `benchmark` key (supplying one
  beside it is an error), and it works under `pct` and `log` (`diff` never reaches it — basket
  refuses `diff` outright). Each excess is the member's EXACT deviation from the bar's mean, and
  the bench leg the bar's exactly rounded mean (the transform contract's T6 and T5: a member at the
  mean reads exactly 0.0); legs whose plain sum overflows are summed in a scaled frame, so a bar
  of finite legs has its mean. Its missingness is FAIL-CLOSED at whole-bar granularity: any member's
  leg non-finite at a bar censors the WHOLE bar's benchmark leg, so every member's firing there
  exits as `no_benchmark` — never a partial-basket mean, which would quietly demean the surviving
  members by a DIFFERENT basket while their rows escape the censoring ledger. Note the identity
  it implies — and its boundary: under `cross_mean` the POOLED BASELINE mean is exactly 0 by
  construction (every member enters every eligible bar, and complete cross-sections demean to
  zero — an identity, not a finding), while the pooled CELL mean is NOT that identity: it holds
  only the members that FIRED, so it reads the firing subset's cross-sectional selection tilt.
When set, EVERY reported statistic (mean / hit rate / HAC / rotation null / buckets / PBO) is an
excess-return statistic, and the summary records `benchmark` / `benchmark_path`.

**Measurement** — every bar `entry` fires opens an OVERLAPPING observation; its return is the forward
return over `horizon` bars. Firing bars whose horizon runs past the data end are right-censored
(`exit_reason="open"`, `is_censored=true`, excluded from the stats). There is no exit condition.

**Entry timing** — a firing bar `t`'s observation always enters at `open[t+1]`→`open[t+1+h]`
(the next bar's open — the one entry a decision at bar `t` can still reach; there is no
same-bar-close mode).

**Conditional features** — `features`: `{name: <Series>}` snapshots an extra series at the firing bar of each
observation (any **scalar-param** Series, including `external` feeds — declare them in `data.external`)
so each cell buckets its returns by it (the per-cell `conditional_buckets`),
testing whether the edge is regime-conditional. A firing on a bar where the feature's series has
not initialized snapshots NaN — a `cross_agg` broadcast into a member whose own input has not
started is no observation of that member — and enters no bucket or association. Defaults to built-in momentum (`ret_5`, `ret_20`)
+ realized-vol (`vol_14` = `rolling_agg(change(close, kind="log"), 14, "std")`) snapshots when
unset. When given, the dict must be NON-EMPTY — `{}` would behave exactly like the omitted field
while hashing differently, so omit the field entirely for the defaults. Features are scanned by the cross-node mode rule exactly as the entry is: a
cross-sectional feature snapshot requires `target_mode: "basket"`. A feature named `target`,
`horizon` or after an observations column (`ret`, `is_censored`, …) refuses at validation: it
would overwrite the engine's own column.

## Reading the report (you do the selecting)

`seikan run` measures **every declared parameter × horizon cell** on the full sample and
reports each one independently. It does **not** select, rank, or crown a winner: there is no best
cell, no headline scalar, no verdict, and no search-adjusted statistic anywhere in the report.
Choosing among the cells — and pricing the multiplicity of having looked at
`n_cells_declared` of them, across this run and every other run you made — is **your** job as
the caller. A stateless reporter cannot see your other runs, so it does not pretend to
correct for them.

### The document

The report is a FILE you nominate: `--report-out <path>` (always overwritten). A successful run
prints **nothing** on stdout — only an error ever emits a JSON envelope there — so read the report
off disk, not off the pipe. It is `report_schema_version` **6**, in ONE fixed layer order:
`seikan_version` / `report_schema_version` / `command` (the header every seikan JSON document
opens with, `command` = `"run"`) → `identity` → `data_report` → `outputs` → `summary` (verbatim)
→ `checklist` → `metric_roles`. `outputs` names every file this run wrote, keyed in nomination
order `report` → `observations` → `root_series` → `firings` and holding only the ones you asked
for: `{"path": …}` for the report (a report always holds its own entry),
`{"path": …, "rows_written": N}` for each CSV.

**The exit code is not a verdict.** Exit 0 means the run finished and every nominated output was
written, whatever every cell says. 2 = data invalid, 3 = invalid request (a usage error, a run
that nominates no output, an unreadable or invalid thesis or threshold set, an unusable output
path — nominate DISTINCT paths, none of them a file the run reads), 4 = internal. `seikan schema`
→ `exit_codes` states each.

**An error is one JSON envelope on stdout**: the same header, then `error: {type, message,
errors?}` with `type` one of `usage`, `data_invalid`, `dsl_invalid`, `thresholds_invalid`,
`internal` (`errors`, where present, carries the structured validation records of a `dsl_invalid`
or `thresholds_invalid` refusal; a `data_invalid` envelope carries the `data_report` beside it),
and a line for a human on stderr (an `internal` error prints its traceback there). `check-data`
and `describe` answer a refused file at exit 2 with their own document, not an envelope. `--help`
and `--version` are conventional non-JSON output at exit 0, and an interrupt (SIGINT) is Python's
default — no envelope.

### Where each thing is defined

`seikan schema` is the dictionary; this section is the reading guide and the index.

- What a field means, its nulls, units and reason vocabulary — `report_fields` (`identity`,
  `conventions`, `run`, `cells`).
- What a check requires, and why — `checklist_contract` (`run_checks`, `cell_checks`,
  `thresholds`).
- What a `met` cell claims, and one caveat per number a reader is likely to over-trust —
  `metric_roles` (`claim`, `caveats`), which rides in every report; the mechanics behind each
  caveat — `checklist_contract.metric_roles_rationale.caveats`.
- The CSV outputs — `observations_csv`, `root_series_csv`, `firings_csv`; the exit codes —
  `exit_codes`.

### Field index

Names only; each group names the `seikan schema` key that defines its fields.

- **`identity`** (`report_fields.identity`) — `name`, `dsl_hash`, `data_digests`, `thresholds`,
  `thresholds_canonical`, `thresholds_provenance`, `environment`.
- **`summary`**, run level (`report_fields.run`) — `statistics_version`, `evidence_basis`,
  `target_mode`, `outcome`, `direction`, `benchmark`, `benchmark_path`, `target_shape`,
  `targets`, `params`, `n_bars`, `index_start`, `index_end`, `bar_spacing`
  (`{min,median,max}_seconds`), `n_cells_declared`, `baseline`, `rotation`, `sources`,
  `cross_breadth` (basket only; `[]` elsewhere) and `pbo`: ONE nested block `{pbo, reason,
  n_splits, n_splits_attempted, n_candidates_min, n_candidates, n_cells_scoreable,
  n_cells_declared, blocks, lambda_mean, oos_degradation_slope, oos_degradation_slope_reason,
  prob_oos_loss}`.
- **`summary.cells`** (`report_fields.cells`) — ONE entry per declared combo × horizon, in
  declaration order, the ones that never fired included: `len(summary.cells) ==
  summary.n_cells_declared`, always. Each entry:
  - `cell_id` — a rendered label (`"zscore_window=20,horizon=21"`; swept axes first, horizon last).
    A cell's identity is its `params` plus its position in the list: never key off the label.
  - `params` — the parameter assignment, `horizon` always present.
  - `by_target` — per target: `n`, `n_nonoverlap`, `mean_ret`, `mean_ret_raw`, `mean_ret_bench`,
    `benchmark_regression` (`{n, beta, alpha, r2, reason}`), `hit_rate`, `win_loss_ratio`,
    `profit_factor`, `std_ret`, `skewness`, `kurtosis`, `tail_ratio`, `cvar_5`, `t_hac`, `hac_se`,
    `rot_p`, `rot_n_null`, `concentration`, `boot`, `subperiods` (`{start, end, n, mean_ret}`),
    `ret_quantiles` (`{p05, p10, p25, p50, p75, p90, p95}`: `p50` the median, `p05` the historical
    VaR(5%)), `worst_ret`, `best_ret`, `mae_quantiles`, `mfe_quantiles` (each with its own `n`,
    `mean` and `worst` / `best`), `edge_ratio`, `timing`. A target with no closed rows still has
    its entry: `n = 0`, null statistics. In basket mode it is attribution.
  - `pooled` — basket cells only (absent, not null, on conjunction cells), the panel the checklist
    grades there: `n`, `n_nonoverlap`, `mean_ret`, `mean_ret_raw`, `mean_ret_bench`,
    `benchmark_regression`, `hit_rate`, `win_loss_ratio`, `profit_factor`, `std_ret`, `skewness`,
    `kurtosis`, `tail_ratio`, `cvar_5`, `t_hac`, `hac_se`, `rot_p`, `rot_n_null`, `concentration`,
    `boot`, `subperiods`, `ret_quantiles`, `worst_ret`, `best_ret`, `mae_quantiles`,
    `mfe_quantiles`, `edge_ratio`, `timing`, and `member_share` (`by_target`,
    `max_member_share_abs`).
  - `episode_stats` — the cell's closed rows merged into episodes across targets: `n`,
    `n_episodes`, `max_episode_share_abs`, `largest_episode_n`, `largest_episode_share_abs`,
    `largest_episode_start`, `mass_hhi`, `effective_n_episodes`.
  - `episode_ledger` — the same episodes, earliest first: `episodes`
    (`{start, end, n, mean_ret, share_abs}`), `n_total`, `n_omitted`, `omitted_share_abs`, `cap`.
  - `episode_profile` — the row-level statistics again, one aggregate per episode: `n_episodes`,
    `hit_rate`, `mean_ret`, `profit_factor`, `ret_quantiles`, `worst_ret`, `best_ret`,
    `mae_quantiles`, `mfe_quantiles`, `edge_ratio`, `max_win_streak`, `max_loss_streak`.
  - `conditional_buckets` / `bucket_monotonicity` — per feature, over the cell's own closed rows:
    `buckets` (`bucket`, `n`, `mean_ret`, `hit_rate`, `by_target`) and `reason`; `rho`, `sign`.
  - `feature_association` — per feature × target: `rho`, `n`, `reason`.
  - `outcome_coverage` — per target: `n_attempted`, `n_closed`, `exit_reasons` (`horizon`, `open`,
    `no_outcome`, `no_benchmark`).
  - `decision_coverage` — per target: `n_bars`, `n_undefined`.
- **`checklist.cells`** (`checklist_contract.contract`) — index-aligned with `summary.cells`
  (`checklist.cells[i]` grades `summary.cells[i]`): `cell_id`, `params`, `met` and `checks`, five
  `{name, met, observed, threshold, detail}` records, always all five. Beside it:
  `checklist.checklist_version` (4), `checklist.n_cells`, `checklist.n_met` and
  `checklist.run_checks`, the three run-level records.

### What `met` means, and what it does not

A cell's `met` already includes the run-level checks — an unmet run-level check leaves every cell
unmet — so you read `checklist.cells[i].met` and never AND the sections yourself. A `met` cell
asserts three things, the second and third read from the panel the `target_mode` stamp selects
(`by_target` under conjunction, the weakest target deciding; `pooled` under basket):

1. **Completeness** — every firing is accounted for, every decision bar was defined, and every
   raw decision input was available. Per target in BOTH modes.
2. **Support** — `n >= min_n` closed observations, `n_nonoverlap >= min_n_nonoverlap` (30 and 8
   unless set stricter: a threshold only tightens), and a positive realized `mean_ret`.
3. **Non-concentration** — no top share of the return mass and no single merged episode above
   `max_concentration` (0.6 unless set lower); under basket, no single member either.

**It is NOT an inferential claim.** No significance is asserted, no positive expected return is
certified, and nothing in the checklist is a statistical test — `mean_ret > 0` is a sign read on
the realized sample. There is no holdout, so no cell's `met` can be quoted as an out-of-sample
confirmation. Treat `met` as "this cell's evidence is complete and substantial enough to be worth
your attention", never as "this edge is real". The claim is `metric_roles.claim`; each check's
rule is `checklist_contract.run_checks` / `checklist_contract.cell_checks`.

Correspondingly, **an unmet cell is not a rejected thesis** — read its `detail` strings. An unmet
`support` on a sparse `first_true` pool means the pool is thin, which you already knew and which is
honest, not a defect. An unmet `outcome_coverage` or `decision_coverage` means your DATA has a hole
under the firings and the numbers cannot be trusted until you repair it. Either way the cell's
complete statistics are still in `summary.cells[i]` — a checklist result never filters the summary.
The other checks, unmet:

- `source_coverage` (run level) — a raw decision input is missing on some bar, a hole the decision
  absorbed included; a feed that merely starts late is warmup, not a hole.
- `concentration` — too much of the return mass sits in the top 5% of observations, in one merged
  episode or, under basket, in one member. A dense always-on condition merges into one episode
  (see "Target modes"); a `diff` outcome over several targets has no common mass to read.
- `cell_evidence`, `evidence_complete` (run level) — the document does not reconcile with itself
  or with this build's stamps: drifted input, nothing to grade.
- `search_cap` (run level) — `n_cells_declared` exceeds `max_cells` (64 unless set lower).

### A reading order

Every statistic is NOMINAL and per-cell: none is corrected for the size of your grid, and no check
reads an estimator. Overlapping forward returns are autocorrelated, so no classical iid t-test is
emitted at all. `metric_roles.caveats` travels in the report: read a number's caveat before you
quote it.

1. **The run** — `summary.outcome` (its `units` denominate every return-valued number),
   `target_mode`, `direction`, `benchmark`, `n_bars`, `index_start` / `index_end`, `bar_spacing`
   and `n_cells_declared`, with `identity.dsl_hash` and `identity.data_digests`. This bookkeeping
   makes your own multiplicity discipline possible — counting the theses you tried,
   pre-registration, a family-level correction: every distinct run is visible, so you can count
   how many you ran over the same data before you believe any of them.
2. **The search space** — `summary.pbo`, before you select: a property of the grid, attached to no
   cell. Read it against its own no-skill level (`metric_roles.caveats.pbo`).
3. **The base rate** — `summary.baseline`, the number every conditional mean is read against:
   "+0.9% on firing bars vs +0.4% on all bars" is a finding; "+0.9%" alone is the market wearing a
   costume.
4. **A cell** — its `met` and `detail` strings; `n` beside `n_nonoverlap`; `mean_ret` against
   `ret_quantiles.p50` (a positive mean over a negative median is a pool a few spikes carried) and
   against its legs `mean_ret_raw` / `mean_ret_bench`; then `hit_rate`, `win_loss_ratio` and
   `skewness` for how few observations carry the mean.
5. **Rows beside episodes** — the table below.
6. **Across cells** — whether an effect is a plateau across a swept axis or a lone spike is yours
   to read from `cells[*].params` against `cells[*].by_target[t].mean_ret`, PER HORIZON.
7. **The uncalibrated estimators last** — `rot_p`, `t_hac` / `hac_se`, `boot`: directionally
   informative, never significance. A `rot_p` at its floor `1/(1 + rot_n_null)` means "no shift
   beat the observation", not "p ≈ 0".

Read every row-level statistic beside its episode-level counterpart. Overlapping observations mean
one market episode enters every row-level statistic up to ~h times (× members in basket): one
crisis can be the whole tail of `mae_quantiles`, most of `hit_rate`, and `profit_factor`'s loss
mass. Nothing is reweighted — choosing the exchangeable unit is your modeling judgment — but every
row-level read has a stated dependence-aware counterpart, and the divergence between the two IS the
diagnostic:

| row-level read | how one episode inflates it | the honest counterpart |
|---|---|---|
| `n`, `hit_rate`, `mean_ret`, `profit_factor`, `win_loss_ratio` | one move enters ~h× (× members) | `episode_profile`'s counts/hit/PF/mean; `n_nonoverlap` |
| `ret_quantiles`/`worst_ret`/`best_ret`, `skewness`/`kurtosis`, `tail_ratio`, `cvar_5`, `std_ret` | the "tail" is one smeared move | `episode_profile.ret_quantiles`/worst/best; the shape caveats (no episode moments — too few episodes to support them) |
| `mae_quantiles`/`mfe_quantiles`, `edge_ratio` | overlapping windows share one trough/peak | `episode_profile`'s per-episode extremes and its own `edge_ratio` |
| row-level streaks | consecutive rows ≈ one episode | never emitted — `episode_profile.max_win_streak`/`max_loss_streak` are the honest form |
| `feature_association`, `conditional_buckets`/`bucket_monotonicity` | ~h rows per episode share one outcome | caveat only: features VARY within an episode, so a per-episode aggregate would manufacture a snapshot nobody observed |
| `benchmark_regression`, `timing` | the same smearing on the fit / the medians | caveat only (a per-episode regression over few episodes is noise — stated, not computed) |
| `concentration`, `episode_stats`, `boot`, `pbo` | — | already the dependence-aware layer |

### Absent by design

Do not look for these, and do not reconstruct them client-side from the per-cell numbers.

- **No search-adjusted statistic** — no family-wise, false-discovery or step-down p-value, no
  deflated mean, no probabilistic or deflated Sharpe ratio. A search correction computed inside one
  run only sees that run's grid and understates a caller who searched across runs; the
  multiplicity is yours, priced against `n_cells_declared`.
- **No winner** — no best cell, no binding target, no ranking of cells or of basket members.
- **No holdout** — no in-sample / out-of-sample split, cut time or tail. `oos_degradation_slope`
  and `prob_oos_loss`, inside `summary.pbo`, name CSCV's own block splits.
- **No rollup** — no pooled top-level headline and no grid breakdown table: a mean of per-cell
  means over different horizons is a number in no unit that moves with grid composition.
  Conditioning is per cell for the same reason: a qcut pooled across cells re-enters the same bar
  once per combo × horizon, so adding a cell would change every other cell's numbers. Pooled views
  stay rebuildable from `--observations-out`, by you, on your own responsibility.
- **No uplift field** — the cell-against-baseline comparison is yours.
- **No classical iid t-statistic or p-value** — invalid by construction on overlapping pools.
- **No stability, path-risk, cost, lag-sensitivity or pre-entry-drift panel** — each would
  summarize a winner, and there is none.
- **Derivable, so not emitted** — a per-observation Sharpe is `mean_ret/std_ret`, a firing rate
  `n_attempted/n_bars` (off `outcome_coverage`), the median `ret_quantiles.p50`.

### The CSV outputs

`--observations-out` writes one row per recorded observation — firing bar × target × declared
horizon, the whole grid in one file. Regroup rows on the leading param columns, `horizon` and
`target` (there is no `cell_id` column). `seikan schema` → `observations_csv` states its columns,
the join rule and the views derivable from it:

- Join it to the firings CSV on `firing_bar`, that file's row position — never on timestamps:
  `entry_time` is the entry, one bar after the firing.
- Each cell's `episode_ledger` and `episode_stats` are deterministic functions of this CSV, which
  never truncates, so there is no `--episodes-out`: rebuild episodes past the ledger's cap from
  here (`observations_csv.derived_views` gives the merge, and the adjustment a `cross_mean` basket
  needs).

What `--root-series-out` and `--firings-out` answer is under recipe (a) above; their contracts are
`root_series_csv` and `firings_csv`.

### Caller discipline

Two pieces of caller discipline: a report is a FILE artifact — reference it by path and identity
(`dsl_hash`, `data_digests`), never by re-typing its numbers, because a transcription is a fork of
the evidence; and whether an unavailable engine is fatal to you or you go on without measurement
is your choice — seikan promises only its exit codes and the one error envelope.

## Example — deep-drawdown rebound with valuation cheapness, forward-return response curve

```jsonc
{
  "name": "deep-dd-cheap-pe-rebound",
  "data": {
    "targets": ["NVDA"],
    "external": { "pe": { "lag": 1 } }
  },
  "entry": {
    "type": "first_true",
    "condition": {
      "type": "and",
      "conditions": [
        { "type": "threshold",
          "left":  { "type": "drawdown" },
          "op": "<",
          "right": { "type": "constant", "value": -0.30 } },
        { "type": "threshold",
          "left":  { "type": "bars_since_extremum", "extremum": "max" },
          "op": ">=",
          "right": { "type": "constant", "value": 60 } },
        { "type": "threshold",
          "left":  { "type": "runup" },
          "op": ">=",
          "right": { "type": "constant", "value": 0.05 } },
        { "type": "threshold",
          "left":  { "type": "percentile",
                     "input": { "type": "external", "name": "pe" },
                     "window": 252 },
          "op": "<=",
          "right": { "type": "constant", "value": 0.20 } }
      ]
    }
  },
  "params": {
    "direction": "longonly",
    "horizon": [21, 63, 126],
    "benchmark": "market",
    "features": { "pe_level": { "type": "external", "name": "pe" } }
  }
}
```

Three keys — `NVDA`, `pe`, and the `benchmark` that `"benchmark": "market"` conscripts — so three
`--data` pairs, plus one `--column` because the fundamentals vendor ships every ratio in one file:

```
seikan run deep-dd.json --report-out report.json \
  --data NVDA=data/nvda_ohlcv.csv \
  --data pe=data/nvda_fundamentals.csv --column pe=pe_ratio \
  --data benchmark=data/spy_ohlcv.csv
```

## Example — end-of-bull risk alarm (shortonly, synthetic external-feed composite)

```jsonc
{
  "name": "eob-iv-skew-leverage-heat-alarm",
  "data": {
    "targets": ["SPY"],
    "external": {
      "iv_skew": { "lag": 0 },
      "leverage": { "lag": 1 },
      "heat": { "lag": 0 }
    }
  },
  "entry": {
    "type": "first_true",
    "condition": {
      "type": "threshold",
      "left": {
        "type": "binary_op",
        "op": "+",
        "left": {
          "type": "binary_op",
          "op": "+",
          "left": {
            "type": "zscore",
            "input": { "type": "external", "name": "iv_skew" },
            "window": 63
          },
          "right": {
            "type": "zscore",
            "input": { "type": "external", "name": "leverage" },
            "window": 63
          }
        },
        "right": {
          "type": "zscore",
          "input": { "type": "external", "name": "heat" },
          "window": 63
        }
      },
      "op": ">",
      "right": { "type": "constant", "value": 3.0 }
    }
  },
  "params": {
    "direction": "shortonly",
    "horizon": [5, 21, 63],
    "benchmark": "market"
  }
}
```

Here all three warning feeds live in ONE sentiment panel under three headers — the multi-column
case, stated where the file is named:

```
seikan run eob-alarm.json --report-out report.json \
  --data SPY=data/spy_ohlcv.csv \
  --data iv_skew=data/sentiment_panel.csv  --column iv_skew=reverse_iv_skew \
  --data leverage=data/sentiment_panel.csv --column leverage=long_leverage \
  --data heat=data/sentiment_panel.csv     --column heat=opinion_heat \
  --data benchmark=data/acwi_ohlcv.csv
```

Three keys answered by one file, each reading its own column: the digests panel records all three
with the same `path` and `sha256` and three different `column` values, which is exactly what
happened. Note the benchmark is a BROADER index than the target — benchmarking SPY against SPY
would make every excess return identically zero.

## Example — multi-factor basket: top momentum quintile vs the basket mean

A basket thesis about the RANKING RULE: "entering the top 21-bar-momentum quintile of this group
precedes outperformance of the group". Note the `first_true` wrap — a bare `cross_rank(...) >=
0.8` fires on nearly every bar, because SOME member is always in the top quintile, and an
always-on basket condition chains into one merged episode that leaves `concentration` unmet
in every cell (see "Target modes" above). Firing on ENTERING the quintile, with a cooldown, is the
honest measurement.

```jsonc
{
  "name": "semis-21d-momentum-top-quintile",
  "target_mode": "basket",
  "data": { "targets": ["NVDA", "AMD", "AVGO", "TSM", "MU"] },
  "entry": {
    "type": "first_true",
    "cooldown": 10,
    "condition": {
      "type": "threshold",
      "left": {
        "type": "cross_rank",
        "input": { "type": "change", "input": { "type": "field" }, "periods": 21 }
      },
      "op": ">=",
      "right": { "type": "constant", "value": 0.8 }
    }
  },
  "params": {
    "direction": "longonly",
    "horizon": [5, 21],
    "benchmark": "cross_mean"
  }
}
```

This declares a two-cell grid (one combo × two horizons). Each cell carries the graded `pooled`
block beside the per-member `by_target` attribution; `benchmark: "cross_mean"` makes every
return "excess over the basket", so the POOLED baseline mean is exactly 0 by construction and the
per-target baseline rows show which members carried the group. Read the pooled `n_nonoverlap` against
the pooled `n` — five members firing on the same bar are one market event, not five.

## `seikan describe` — market context without a thesis

`seikan describe <files...> [--shape {ohlcv,series}] [--windows N,N,...] [--pretty]` profiles
data files and **measures nothing**: it is a pure observer of FILES the way `run` is of THESES.
Use it to source a market-context paragraph or a daily note — where the price sits in its range,
what realized dispersion has done, how deep the drawdown from the file's high runs — without
hand-computing context (a quality hazard) and without opening a single forward observation. It
runs no entry condition, grades no checklist, supports no thesis and clears nothing.

**The moment a question pairs today's description with what FOLLOWED, it is a thesis, and theses
go through `seikan run`** — in basket mode when the question is cross-sectional. A description
answers to no thesis, so it has no keys to bind and no column flag (`check-data` has none either):
both profile the FILE, never a binding.

The document is `seikan schema` → `describe_fields`: its `document` key states the layers, the
exit codes and `--windows`; `profile` and `blocks` state each entry of `profiles` — a file's
`shape`, its `last_bar` and, per series, `changes`, `dispersion`, `range_position`, `full_sample`
and `missingness`, plus `volume` on an OHLCV file that has one — and the stub a refused file
gets. What the document
claims, and one caveat per number a reader is likely to over-trust, is `describe_roles` (`claim`,
`caveats`, `scope_boundary`), which travels in the document. It describes what IS; a measurement
states what FOLLOWED.
