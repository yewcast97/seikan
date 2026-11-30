"""The CLI's static contract payloads — data only, no logic.

Everything ``seikan schema`` emits about the contract lives here: the compact ``METRIC_ROLES``
map (stamped identically into every run report), its prose rationale, the checklist-contract and
CSV-contract references, and the exit-code meanings. A leaf module like ``constants.py``: it
imports nothing from the package, and only ``cli.py`` imports it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:  # annotations only — nothing here is imported at runtime, leaf module intact
    from seikan.types import JsonValue

#: The compact role map stamped into every run report: exactly what a met cell claims
#: (and what the exit code does NOT claim), which summary fields each check consumes, and what is
#: evidence-only — so a caller never mistakes an uncalibrated evidence panel for an
#: inferential result, and never reads the exit code as a verdict. One line each; the full prose
#: rationale lives in ``seikan schema`` (``METRIC_ROLES_DOC``).
METRIC_ROLES: dict[str, JsonValue] = {
    "claim": (
        "exit 0 certifies ONLY that the run finished and every nominated output was written (this "
        "report, being one of them, is complete) — it is not a "
        "verdict and says nothing about any cell. Per-cell `met` is a completeness / support / "
        "concentration checklist over full-sample evidence, with NO significance claim and NO "
        "positive-expected-return certification: it asserts that the cell's evidence is fully "
        "measured (every observation accounted for, every decision bar defined, every raw "
        "decision "
        "input available), that it clears the raw support floors, and that its return mass is not "
        "one episode. Nothing here is a test. Selection among cells and cross-cell multiplicity "
        "are the CALLER's, priced against n_cells_declared"
    ),
    "run_checks": {
        "evidence_complete": [
            "statistics_version",
            "evidence_basis",
            "targets",
            "outcome.{series,kind}",
            "target_mode",
            "benchmark ('cross_mean' under a conjunction stamp refuses)",
            "n_cells_declared",
            "n_bars",
            "cells (its length) + cells[*].params",
            "sources (its target keys)",
        ],
        "source_coverage": [
            "sources[*].{n_bars,n_missing}",
            "sources[*].by_source[*].{n_missing,first_available}",
            "n_bars",
            "index_start + index_end",
        ],
        "search_cap": [
            "n_cells_declared",
        ],
    },
    "cell_checks": {
        "cell_evidence": [
            "cells[*].params.horizon",
            "cells[*].by_target[*].{n,n_nonoverlap,mean_ret,worst_ret,best_ret,"
            "concentration.top_share_abs}",
            "cells[*].outcome_coverage[*].{n_attempted,n_closed,exit_reasons}",
            "cells[*].decision_coverage[*].n_bars",
            "cells[*].episode_stats.{n,n_episodes,largest_episode_share_abs,max_episode_share_abs}",
            "basket: cells[*].pooled.{n,n_nonoverlap,mean_ret,worst_ret,best_ret,"
            "concentration.top_share_abs} (a pooled key on a conjunction cell refuses)",
            "basket: cells[*].pooled.member_share.{by_target,max_member_share_abs}",
            "targets + n_bars + target_mode + benchmark",
            "the reconciliations these fields are held to: "
            "checklist_contract.cell_checks.cell_evidence (seikan schema)",
        ],
        "outcome_coverage": [
            "cells[*].outcome_coverage[*].exit_reasons.{no_outcome,no_benchmark} (per-target in "
            "both modes; open is allowed)",
        ],
        "decision_coverage": [
            "cells[*].decision_coverage[*].{n_bars,n_undefined} (per-target in both modes)",
        ],
        "support": [
            "conjunction: cells[*].by_target[*].{n,n_nonoverlap,mean_ret}",
            "basket: cells[*].pooled.{n,n_nonoverlap,mean_ret}",
        ],
        "concentration": [
            "conjunction: cells[*].by_target[*].concentration.top_share_abs",
            "basket: cells[*].pooled.concentration.top_share_abs + "
            "cells[*].pooled.member_share.max_member_share_abs",
            "both modes: cells[*].episode_stats.max_episode_share_abs",
            "outcome.kind + targets",
        ],
    },
    "evidence_only": [
        "rot_p, summary.rotation — the circular-shift null, anti-conservative under "
        "firing-aligned volatility regimes; see caveats.rot_p",
        "t_hac / hac_se — event-time overlap HAC, understates the SE on overlapping pools; see "
        "caveats.t_hac",
        "summary.pbo — CSCV over the scoreable grid, attached to no cell; see caveats.pbo",
        "hit_rate, win_loss_ratio, std_ret, skewness, kurtosis, tail_ratio, cvar_5 — shape reads; "
        "see caveats.win_loss_ratio, std_ret, skewness, tail_ratio, cvar_5",
        "profit_factor — gross win mass over gross loss mass; see caveats.profit_factor",
        "mean_ret_raw / mean_ret_bench — the excess mean's own legs, attribution; see "
        "caveats.mean_ret_raw",
        "benchmark_regression — per-window OLS of the raw leg on the bench leg; see "
        "caveats.benchmark_regression",
        "boot — episode-bootstrap percentile interval for the pool mean, uncalibrated; see "
        "caveats.boot",
        "subperiods — three equal-bar slices of the joined index; nothing selects on them",
        "ret_quantiles, worst_ret, best_ret — closed-return order statistics; cell_evidence reads "
        "the two extremes only to reconcile; see caveats.ret_quantiles",
        "mae_quantiles / mfe_quantiles — RAW post-entry excursions; see caveats.mae_quantiles, "
        "caveats.mfe_quantiles",
        "edge_ratio — mean RAW MFE over |mean RAW MAE|, the one sanctioned excursion ratio; see "
        "caveats.edge_ratio",
        "timing — medians of the RAW timing pair, censored at h; see caveats.timing",
        "episode_profile — the pool statistics recomputed over episodes; see "
        "caveats.episode_profile",
        "summary.bar_spacing — the index's clock geometry",
        "summary.cross_breadth — the count k of members each cross node reduced over per bar; see "
        "caveats.cross_breadth",
        "episode_stats beyond n and max_episode_share_abs — cell_evidence reads n_episodes and "
        "largest_episode_share_abs only to reconcile",
        "summary.baseline — unconditional base rates per horizon × target; the comparison is the "
        "caller's; see caveats.baseline",
        "episode_ledger — the time-ordered episodes under episode_stats, bounded at its cap; see "
        "caveats.episode_ledger",
        "conditional_buckets / bucket_monotonicity — conditioning over the cell's own rows; see "
        "caveats.conditional_buckets",
        "feature_association — Spearman rho per feature × target, no p-value; see "
        "caveats.feature_association",
        "pooled beyond n, n_nonoverlap, mean_ret, concentration.top_share_abs and "
        "member_share.max_member_share_abs — the by_target reads, pooled; see caveats.pooled",
        "pooled.member_share.by_target — attribution; cell_evidence reads it only to reconcile "
        "max_member_share_abs and the members' masses; see caveats.member_share",
    ],
    # ONE machine-readable class per reported metric; the three classes and their rules (a block
    # classes as a whole, the class is orthogonal to whether a check reads the field) are stated
    # once, in ``METRIC_ROLES_DOC["metric_classes"]``. By those rules the rotation null's resolution
    # stamp and a cell's `rot_n_null` are integrity, not inference, and so are `n` / `n_nonoverlap`
    # — counts whose JOB is visibility: `n_nonoverlap`, the greedy non-overlapping count, keeps the
    # overlap inflation from hiding and is NOT an inferential estimate, though the reliability layer
    # sets its df from it. The one dotted override is `episode_stats.n`, the reconciliation count
    # `cell_evidence` re-checks, while `episode_stats` itself (the episode profile) stays
    # descriptive.
    "metric_classes": {
        # inference — uncalibrated inferential estimators (see each one's caveat)
        "rot_p": "inference",
        "t_hac": "inference",
        "hac_se": "inference",
        "boot": "inference",
        "pbo": "inference",
        # integrity — accounting and reconciliation ledgers
        "n": "integrity",
        "n_nonoverlap": "integrity",
        "rot_n_null": "integrity",
        "rotation": "integrity",
        "exit_reasons": "integrity",
        "outcome_coverage": "integrity",
        "decision_coverage": "integrity",
        "sources": "integrity",
        "cross_breadth": "integrity",
        "episode_stats.n": "integrity",
        "data_digests": "integrity",
        "n_cells_declared": "integrity",
        "n_bars": "integrity",
        # descriptive — realized-sample description, certifying nothing
        "mean_ret": "descriptive",
        "mean_ret_raw": "descriptive",
        "mean_ret_bench": "descriptive",
        "std_ret": "descriptive",
        "hit_rate": "descriptive",
        "win_loss_ratio": "descriptive",
        "profit_factor": "descriptive",
        "skewness": "descriptive",
        "kurtosis": "descriptive",
        "tail_ratio": "descriptive",
        "cvar_5": "descriptive",
        "worst_ret": "descriptive",
        "best_ret": "descriptive",
        "ret_quantiles": "descriptive",
        "mae_quantiles": "descriptive",
        "mfe_quantiles": "descriptive",
        "edge_ratio": "descriptive",
        "concentration": "descriptive",
        "member_share": "descriptive",
        "episode_stats": "descriptive",
        "episode_ledger": "descriptive",
        "subperiods": "descriptive",
        "baseline": "descriptive",
        "conditional_buckets": "descriptive",
        "bucket_monotonicity": "descriptive",
        "feature_association": "descriptive",
        "bar_spacing": "descriptive",
        "pooled": "descriptive",
        "benchmark_regression": "descriptive",
        "episode_profile": "descriptive",
        "timing": "descriptive",
    },
    # One honest sentence per number a reader is likely to over-trust, TRAVELLING WITH the
    # report: the compact roles say WHETHER a check reads a field (none of these); the caveats say
    # WHY quoting it as certification would mislead. The long mechanics live in
    # ``METRIC_ROLES_DOC`` (schema-only).
    "caveats": {
        "rot_p": (
            "assumes shift-exchangeability: over-certifies when volatility clusters where the "
            "entry fires, or firings sit in the censored tail (shifts keep firings, not closed "
            "rows); one-sided (ties within FFT rounding count), floor 1/(1+rot_n_null); pooled: "
            "COMMON-SHIFT null, same caveats; never significance"
        ),
        "t_hac": (
            "(and hac_se) the Bartlett taper understates the SE on overlapping pools — "
            "anti-conservative, ~10-12% rejection at nominal 5% under an iid-innovation null"
        ),
        "boot": (
            "a percentile interval over resampled episodes: assumes episode INDEPENDENCE "
            "(adjacent episodes still co-move through volatility regimes) and undercovers on few "
            "(iid null: ~16% of 95% intervals miss the mean at 5 episodes, ~6% at 30); not "
            "calibrated, no ordering vs t_hac either way"
        ),
        "pbo": (
            "CSCV over the SCOREABLE grid — only cells that fired with a closed pool enter "
            "(see the population ledger); in-block Sharpes are overlap-inflated, S can fall to "
            "6 dependent splits, the per-split candidate count N thins (n_candidates_min); no "
            "skill reads 1/2 on an even N, (N−1)/(2N) on an odd one"
        ),
        "cross_breadth": (
            "k counts the members a cross kernel reduced over per bar (entering, in a "
            "population that cleared min_valid and produced a value) — member warmup or a screen "
            "legally thins it (a late start "
            "is warmup, not a hole), so k_min < len(targets) states coverage, not a defect"
        ),
        "mean_ret": (
            "in-sample full-sample descriptive, gross of costs — no holdout and no deflation; "
            "read it against ret_quantiles.p50, because a positive mean over a negative median "
            "is a pool a few spikes carried, not a typical outcome"
        ),
        "concentration": (
            "top-5% |return|-mass share with k = max(1, ceil(n/20)); at n <= 20 the top set "
            "is a single observation, so thin pools read structurally elevated"
        ),
        "ret_quantiles": (
            "linear-interpolated order statistics of the closed pool — below n≈20 the outer "
            "percentiles rest on one or two observations, and overlap smears one market move "
            "across ~h rows, so these are not independent-draw estimates"
        ),
        "mae_quantiles": (
            "RAW-path excursions incl. the block's mean, never benchmark-adjusted (unlike ret "
            "when benchmarked); overlapping windows share one trough, so a single crash sets the "
            "mae of ~h neighbouring rows and the tail percentiles are not independent events"
        ),
        "mfe_quantiles": (
            "RAW-path interim marks incl. the block's mean, never benchmark-adjusted and never "
            "attainable exits (this engine has no exit rule); overlapping windows share one "
            "peak, so the tail percentiles are not independent events"
        ),
        "mean_ret_raw": (
            "(and mean_ret_bench) the excess mean's own legs, direction-signed, over the same "
            "closed pool — attribution, not two extra claims; unbenchmarked: mean_ret_raw "
            "equals mean_ret and mean_ret_bench is null ('no benchmark', never zero); "
            "in-sample, gross of costs like mean_ret"
        ),
        "edge_ratio": (
            "mean RAW MFE over |mean RAW MAE|, over PAIRED rows (both legs finite — so under "
            "asymmetric holes it need not equal the quantile blocks' means' ratio); "
            "UNNORMALIZED, so never compare it across targets; MFE is a mark, not an "
            "attainable exit"
        ),
        "profit_factor": (
            "Σwins/|Σlosses| over closed OVERLAPPING returns — one move enters the sums ~h "
            "times and no equity curve exists, so this is not a realizable P&L ratio; zero "
            "rows join neither side; null (never infinity) when either side is empty; "
            "≈ (n_wins/n_losses) × win_loss_ratio, derivable"
        ),
        "baseline": (
            "in-sample base rates over every anchor bar in the cells' own algebra/benchmark/"
            "direction — quote a conditional mean AGAINST it; uplift is never derived; under "
            "'cross_mean' the pooled BASELINE mean is exactly 0 by construction (unlike the "
            "pooled CELL mean, firing rows only: the selection tilt)"
        ),
        "episode_ledger": (
            "time-ordered, never ranked by share, and BOUNDED: past the cap the ledger "
            "truncates visibly (n_omitted, omitted_share_abs), so any count read off it is a "
            "floor, not a total — reconcile against episode_stats.n_episodes"
        ),
        "conditional_buckets": (
            "per-cell, edges per TARGET (pooled edges would conflate member levels with time "
            "variation); a pooled record weights members by their rows in it, so read by_target "
            "before a pooled trend; overlap-inflated rows: 'associated in this sample', never "
            "'predicts'; never pool across cells (grid-dependent)"
        ),
        "feature_association": (
            "Spearman rho over overlapping rows, no p-value on purpose (an overlap-inflated p "
            "is the over-trustable number); per-target in BOTH modes — a pooled rho would "
            "conflate member levels with time variation; ~h rows per episode share one "
            "outcome, so a rank pattern can be a few episodes wearing many rows"
        ),
        "pooled": (
            "(bar × member) rows — one market move smears across members AS WELL AS across ~h "
            "overlapping horizons, so pooled n overstates the independent information TWICE; "
            "read pooled.n_nonoverlap and the episode share before quoting any pooled count"
        ),
        "member_share": (
            "a full decomposition of the pooled |return| mass, never a ranking — by_target is "
            "attribution, not a verdict about any member; a 2-member basket reads "
            "structurally elevated (its larger member always carries >= 0.5)"
        ),
        "win_loss_ratio": (
            "average win over average loss — the payoff asymmetry beside hit_rate's frequency; "
            "zero returns join neither side (hit_rate counts them as non-hits), null (never "
            "infinity) when either side is empty, and overlap smears one move into both sides "
            "of the ratio"
        ),
        "std_ret": (
            "dispersion (ddof=1) of the closed rows — overlap keeps each row's spread and makes "
            "the rows dependent, so std_ret/√n is no standard error (read hac_se) and few "
            "episodes read it low; a description of this pool, never a risk estimate"
        ),
        "skewness": (
            "(and kurtosis — Pearson, normal = 3) scipy's POPULATION moments (bias=True, not "
            "pandas' unbiased G1/G2) over an overlapping pool: one smeared move manufactures "
            "apparent tail weight, so read both as directional, not exact"
        ),
        "tail_ratio": (
            "≡ |p95/p05| of ret_quantiles — derivable, unstable when p05 sits near zero, and a "
            "spread ratio rather than a tail read unless p05 < 0 < p95; on thin pools both "
            "tails rest on one or two rows"
        ),
        "cvar_5": (
            "mean of the worst ⌈n/20⌉ observations (the expected shortfall beside its "
            "historical-VaR partner ret_quantiles.p05, never diluted by ties at p05), in whole "
            "rows — 5% of the pool where 20 divides n, up to a row more elsewhere (two of 21); "
            "overlap makes tail rows the same market move"
        ),
        "benchmark_regression": (
            "per-window OLS attribution of the raw leg on the bench leg — beta unitless, alpha "
            "in outcome units per h-bar window, NEVER annualized; overlapping rows inflate the "
            "fit; null fields + reason when unbenchmarked, thin or degenerate; a one-regressor "
            "attribution, not a factor model"
        ),
        "episode_profile": (
            "the same statistic family in EPISODE units (per-episode mean ret, extreme "
            "excursions) — divergence from the row-level twin IS the overlap diagnostic, "
            "reported never corrected; quantiles and streaks over few episodes rest on one or "
            "two of them, so read every field beside n_episodes"
        ),
        "timing": (
            "RAW-path medians censored at h; bars_to_positive covers only rows that ever "
            "touched positive (its n scopes it) — a survivors-only read, never a recovery "
            "probability"
        ),
    },
    "scope_boundary": (
        "the checklist prices ONE cell of ONE run — it takes no cross-cell correction, and "
        "cross-RUN search (thesis variants, re-submissions over the same data) is invisible to a "
        "stateless reporter and belongs to the caller; the identity layer (dsl_hash, "
        "data_digests, summary.index_start/index_end, and identity.environment — the "
        "python/numpy/pandas/scipy/numba stack the numbers were computed under) exists so the "
        "caller CAN enforce it"
    ),
}

#: The long prose behind ``METRIC_ROLES``' metric classes and caveats — emitted by ``seikan
#: schema`` only, under ``checklist_contract.metric_roles_rationale`` (the run report carries the
#: compact map above; repeating static prose in every report buys nothing). The checklist itself
#: is stated once, in ``CHECKLIST_CONTRACT``.
METRIC_ROLES_DOC: dict[str, JsonValue] = {
    "metric_classes": (
        "the compact metric_roles carries ONE machine-readable class per reported metric, so a "
        "caller can tell STRUCTURALLY what kind of number it is holding instead of "
        "parsing this prose: `descriptive` describes the realized sample and certifies nothing; "
        "`inference` is an uncalibrated inferential estimator (rot_p, t_hac, boot, pbo — "
        "directionally informative, never significance); `integrity` is an accounting or "
        "reconciliation ledger whose job is to make missing or tampered evidence visible "
        "(coverage panels, counts, digests, the rotation null's resolution). The vocabulary is "
        "FIXED at those three values and the class is orthogonal to whether a check reads the "
        "field: what a "
        "check reads is stated in run_checks/cell_checks, and a descriptive quantity does not "
        "become 'integrity' because a check happens to read it. A block classes as a whole; the "
        "one dotted override is episode_stats.n, the reconciliation count cell_evidence "
        "re-checks, while episode_stats itself stays descriptive. (Adapted from the metric-"
        "registry tagging idea in portfolio libraries, reduced to a closed vocabulary: free-form "
        "tags invite drift, three sealed classes answer the one question a caller actually has — "
        "'may I treat this number as evidence, and of what kind?')"
    ),
    # The long mechanics behind the compact ``metric_roles.caveats`` map every report carries.
    "caveats": {
        "rot_p": (
            "The rotation null fixes the forward-return series and rotates only the firing "
            "mask, so it is valid exactly when the series looks the same wherever the mask "
            "lands (shift-exchangeability). Volatility clusters in the same stretches most "
            "firings land — crises, earnings seasons, regime breaks — so rotated masks land in "
            "calm periods, the null distribution is too narrow, and rot_p over-certifies. So "
            "it does where firings sit in the censored tail: a rotation preserves the mask's "
            "firing COUNT, not its CLOSED count — the last horizon + 1 bars hold no outcome, so "
            "a mask firing there is observed over fewer rows than nearly every rotated copy of "
            "it, and its mean spreads wider than the null's. Under iid bar returns (1000 bars) "
            "a run of firings ending on the final bar, a third to half of them censored, "
            "rejects 8-11% at nominal 5%; the same run mid-sample, 5%. It is "
            "also one-sided (right tail) and floored at the cell's own 1/(1 + rot_n_null) — the "
            "count of DEFINED shifts, which a sparse mask lifts above the run-level "
            "rotation.p_resolution. The pooled rot_p is a COMMON-SHIFT null: one shift rotates "
            "EVERY member's COMPLETE mask as a block, preserving per-member firing counts and the "
            "per-bar cross-sectional pattern a rank condition fixes — rotating members "
            "independently "
            "would destroy exactly the structure a basket thesis is about. A member that fired "
            "but closed no row (every observation censored — past the data end or by a hole — or "
            "its "
            "only firing on the final bar, which opens no observation) still rotates with the "
            "block, so the pooled rot_p can differ from a lone row-bearing member's by_target "
            "rot_p. With a single fired member, one that closed rows, it reduces to that "
            "member's per-target null, and it inherits every caveat above. Ties count as reaching "
            "the observation and are judged within the FFT's rounding error — an absolute band, "
            "16·ε·log2(T)·‖f‖₂·√k over the shift's count (T bars, f the forward column, k firings; "
            "~1e-13 to 1e-11 of the return scale): a forward series of identical returns reads "
            "exactly 1, an outcome of exactly representable values (a count, a diff on a "
            "binary-exact tick such as 0.25) counts its ties exactly, and a diff of decimal-quoted "
            "levels, each carrying representation residue at its level's scale, counts its "
            "tick-level ties only where that residue sits inside the band — its rot_p can move "
            "with the quote level at the margin. Under cross_mean the zero-excess identities tie "
            "only where the demeaning's residue (~ε·|raw|) sits inside that band: a basket-wide "
            "entry on ordinary dispersed legs reads 1, while legs equal but for their last bits "
            "(one series in two quote units) still read a coin flip."
        ),
        "t_hac": (
            "The event-time HAC's Bartlett taper downweights exactly the lags that carry the "
            "overlap covariance, so hac_se understates the long-run variance: the SE ratio "
            "approaches sqrt(2/3) ≈ 0.82 on heavily overlapping pools and Monte Carlo under an "
            "iid-innovation null rejects ~10-12% at nominal 5%. The df = n_nonoverlap − 1 "
            "reference "
            "fixes the tail's shape, not the SE's scale — and at one non-overlapping window it "
            "is df = 0, no reference distribution at all: a t_hac there is a ratio to read, "
            "never to convert. On a pool with no overlap — firing bars at least h bars apart — "
            "every cross term drops and hac_se is exactly the iid SE, std(ddof=1)/√n."
        ),
        "boot": (
            "The episode bootstrap is a percentile interval over overlap-connected episodes "
            "resampled as exchangeable units: honest about within-episode dependence, it "
            "assumes independence BETWEEN episodes — adjacent episodes still co-move through "
            "slow volatility regimes — and, like any percentile interval, undercovers on few "
            "of them: under an iid null at horizon 1, ~16% of its 95% intervals exclude the "
            "true mean at 5 episodes, ~11% at 8 and ~6% at 30, where the HAC t at "
            "df = n − 1 reads ~5%. It is not calibrated and has no ordering against t_hac "
            "either way: on an overlapping pool of many episodes it sits nearer nominal than "
            "t_hac, on few episodes further from it. Below 5 episodes there is no resampling "
            "distribution worth reporting and the block says so with a reason — as it does "
            "past the double range (not_representable)."
        ),
        "pbo": (
            "CSCV describes the SCOREABLE grid, never one cell, and cannot see thesis variants "
            "tried across runs: only cells that fired with at least one closed observation "
            "enter, byte-identical clones collapse to one candidate, and the ledger n_candidates "
            "<= n_cells_scoreable <= n_cells_declared says how far short of the declared "
            "grid the scored population fell — a PBO over survivors understates the search the "
            "caller actually ran. Its block scores are per-observation Sharpes computed on "
            "overlapping in-block pools (only block-boundary crossings are purged), so the "
            "ranking it is built on inherits overlap inflation; sparse grids fall back to S = 6 "
            "or 4 blocks, where the whole number can flip on one split (the reported `blocks` "
            "says which S was used). A split's score is the statistic a caller of the declared "
            "mode selects on: under conjunction a candidate's weakest target's per-observation "
            "Sharpe, under basket the per-observation Sharpe of ONE column, the members' kept rows "
            "pooled. A split's mean and variance are exact arithmetic's, each rounded once, and "
            "candidates rank by their exact Sharpes, so equal Sharpes tie — the same returns in "
            "every block, or one candidate's a positive multiple of another's — and prob_oos_loss "
            "reads a winner's test loss off that exact rank, whose sign is the split mean's. A "
            "split is scored only where it selected: its train winner is the best of at least two "
            "train-scored candidates, ranked among at least two test-scored ones — two populations "
            "that need not coincide (n_candidates_min). Test ranks are midranks (ties share their "
            "average rank), so a full tie is λ = 0. pbo is the share of scored splits whose train "
            "winner ranks strictly below the test median (λ < 0); a winner AT the median (λ = 0) "
            "is not counted, so with no skill anywhere it reads 1/2 only over an even number N of "
            "test-scored candidates and (N − 1)/(2N) over an odd one — 1/3 at three, 0.4 at five "
            "(iid grids measure 0.34, 0.40, 0.43 and 0.44 at N = 3, 5, 7, 9, and 0.50 at every "
            "even N): read a small odd grid's pbo against that level, never against one half. "
            "Under a cross_mean basket a split's MEAN is a bar-closed sum (see "
            "report_fields.cells.pooled) — a block holds whole bars — while its sd stays the rows' "
            "own; so on a grid whose cells are all full every scored split is a full tie (λ = 0) "
            "and the block reads pbo, lambda_mean and prob_oos_loss 0.0 whenever it scores — every "
            "candidate's exact pooled excess is 0, so there is no selection to overfit. Its tied "
            "train winner is the first-declared candidate (a train tie breaks by declaration "
            "order), and a split whose winner holds no test pool is skipped, so a sparse such grid "
            "can score fewer splits, fall back to a coarser S or decline insufficient_data (pbo "
            "null), in any target order alike."
        ),
        "cross_breadth": (
            "k counts the members a cross node's kernel REDUCED over per bar — entering "
            "(a finite, initialized input, and under where/group eligible with a finite, "
            "initialized label) in a population that cleared min_valid and whose reduction "
            "produced a value: the whole cross-section, or each group on its "
            "own, so a bar whose groups all sat below the floor counts nothing — recomputed off "
            "the node's own memoized frames. Member warmup or a screen legally thins it (a late "
            "start is warmup, not a hole; "
            "post-warmup holes refuse via source_coverage), so k_min < len(targets) states "
            "COVERAGE, not a defect: what it makes visible is the effective universe drifting "
            "through time — early bars ranked among fewer members than late ones. Entries "
            "repeat across combos that do not move the node's input; they are never summed."
        ),
        "mean_ret": (
            "A full-sample in-sample descriptive: no holdout, no deflation, no cost model. The "
            "support check reads only its SIGN, and a positive sign on the realized sample is "
            "not an expected-return claim. It is also the number most easily mistaken for a "
            "typical outcome: a +3% mean can sit on a NEGATIVE p50 when two spikes carry the "
            "mass, and the concentration check does not catch it — that check reads |return| "
            "mass in one EPISODE, while a mild right skew spreads its mass thinly and still "
            "drags the mean off the median. Read mean_ret and ret_quantiles.p50 together; when "
            "they disagree in sign, the median is the honest headline and the mean is a "
            "statement about the tail."
        ),
        "concentration": (
            "top_share_abs is the |return|-mass share of the top 5% of observations with "
            "k = max(1, ceil(n/20)) — for n <= 20 that is the single largest observation, so "
            "thin pools read structurally elevated (n_top says what k was), and no pool reads "
            "below k/n (cell_evidence holds the share to that floor)."
        ),
        "ret_quantiles": (
            "Order statistics of the cell's own closed returns under numpy's default linear "
            "interpolation (so p05 is the VaR(5%) beside cvar_5's shortfall, on the same "
            "pool). Two limits. Below n≈20 the outer points are "
            "interpolations between the extreme observations — p05 and p95 then describe one "
            "or two rows, not a tail — and even at the support floor of 30 an outer 5% point "
            "rests on ~2 observations. And the observations are OVERLAPPING: one market move "
            "is smeared across ~h rows, so these are observation-weighted descriptions of what "
            "the pool held, not independent-draw quantile estimates. Under a benchmark they "
            "are EXCESS returns, like ret itself."
        ),
        "mae_quantiles": (
            "The distribution of the per-observation maximum adverse excursion over the full H/L "
            "of "
            "[entry, entry+h-1] plus the exit price — "
            "how far the path ran against the observation before the horizon closed — plus the "
            "subset's mean beside the n that scopes it. RAW path always: under a benchmark, ret "
            "becomes excess while mae does NOT, so differences between the two are "
            "unit-mismatched and no ratio of ret against an excursion is meaningful (edge_ratio "
            "divides the two RAW excursion means by each other, which is why it alone is "
            "sanctioned). Overlapping windows share the same trough, so one crash sets the mae "
            "of ~h neighbouring rows and the lower tail has atoms rather than independent "
            "events. The block's own n can be BELOW the cell's n: a hole anywhere in the "
            "excursion window censors mae on a row whose ret still closed. Custom-outcome and "
            "series-shaped targets have no true intrabar range (open=high=low=close), so their "
            "excursions understate."
        ),
        "mfe_quantiles": (
            "The favorable mirror of mae_quantiles — the best interim mark over the same window "
            "— carrying every one of its caveats (RAW path, shared peaks across overlapping "
            "windows, its own n and mean, synthesized ranges on series targets). One more, and "
            "it is the one that misleads: an MFE is a MARK, never an exit. This engine has no "
            "exit rule, so 'the observation was up 8% at one point' describes the path the horizon "
            "measurement sat through, and reading it as a foregone gain silently assumes an "
            "exit rule no part of this report measured."
        ),
        "mean_ret_raw": (
            "(and mean_ret_bench) The excess mean's own legs, each the mean of a per-observation "
            "direction-signed column over the SAME closed pool as mean_ret, so mean_ret ≈ "
            "mean_ret_raw − mean_ret_bench holds by construction (the runner subtracts the legs "
            "per observation and the mean is linear). They are ATTRIBUTION, not two extra "
            "claims: '+0.8% excess because the target made +3.2% against a +2.4% market' "
            "and '+0.8% because the target lost less than a falling market' are different "
            "stories about the same excess mean, and without the legs a reader cannot tell "
            "them apart. On an unbenchmarked run mean_ret_raw equals mean_ret and "
            "mean_ret_bench is null — no benchmark leg existed, which null states and zero "
            "would falsify. In-sample, gross of costs, uncorrected — every mean_ret caveat "
            "applies to each leg."
        ),
        "edge_ratio": (
            "mean RAW MFE over |mean RAW MAE| for one cell's own excursion pools — the measured "
            "answer to 'did the typical interim gain outrun the typical interim pain?', which is "
            "the evidence a stop-loss debate actually needs. Both legs are RAW path, so the "
            "ratio survives a benchmark unchanged; it is deliberately UNNORMALIZED (vectorbt's "
            "edge ratio scales each excursion by a volatility estimate at entry first), so it "
            "compares nothing across targets and no cross-cell league table may be built "
            "from it. The MFE leg is a mark, never an attainable exit; overlap smears one move "
            "across ~h rows on both legs; and the ratio is formed over PAIRED rows — both "
            "legs finite — while the quantile blocks keep their own per-leg subsets, so under "
            "asymmetric holes it need not equal their means' ratio. Null when no pair survives "
            "or the paired adverse mean is exactly zero — an unbounded ratio is refused, never "
            "emitted."
        ),
        "profit_factor": (
            "Gross win mass over gross loss mass, Σwins/|Σlosses|, over the pool's closed "
            "returns — which OVERLAP: one market move enters both sums up to ~h times, and no "
            "equity curve or position book exists, so this is never a realizable P&L ratio, "
            "only the pool's mass asymmetry. It is the MASS-weighted read beside "
            "win_loss_ratio's AVERAGE-weighted one, and the two are algebraically joined: "
            "profit_factor ≈ (n_wins/n_losses) × win_loss_ratio, to rounding, with or without "
            "zero-return rows — a convenience read, never independent evidence. Zero returns "
            "join neither side, so n_wins/n_losses is hit_rate/(1 − hit_rate) only where no "
            "row is zero. When either side is empty the field is null, never an infinity: "
            "'no losses in sample' is hit_rate's fact to state, and an unbounded ratio invites "
            "exactly the certainty-shaped reading this report refuses everywhere else."
        ),
        "baseline": (
            "The unconditional base rate is measured in EXACTLY the cells' own algebra — same "
            "outcome, same benchmark leg, same direction sign — so a conditional mean quoted "
            "without it is the market wearing a costume. It is in-sample, over every "
            "anchor bar, and the exclusions ledger (open / no_outcome / no_benchmark) is its "
            "honesty channel: n_eligible + sum(exclusions) == n_anchor_bars is re-checkable "
            "arithmetic. There is deliberately NO uplift or difference field — computing the "
            "comparison is the caller's act. Under benchmark 'cross_mean' the basket's pooled "
            "BASELINE mean is exactly 0 BY CONSTRUCTION: every member enters every eligible bar, "
            "each member's excess is taken against the members' own cross-sectional mean, and "
            "complete cross-sections sum to zero — an identity, not a market fact. The pooled "
            "CELL mean is NOT that identity: its pool holds only the members that FIRED (see "
            "report_fields.cells.pooled)."
        ),
        "episode_ledger": (
            "The ledger lists overlap-merged episodes EARLIEST FIRST — it is never ranked by "
            "share, so 'the biggest episode' requires reading all of it. It is bounded at its "
            "stated cap: past it, episodes fall off the list but never off the ledger's "
            "arithmetic (n_omitted and omitted_share_abs conserve the mass), so a count read "
            "off a truncated list is a floor, not a total. n_total == episode_stats.n_episodes "
            "always — a mismatch is drifted input."
        ),
        "conditional_buckets": (
            "Per-cell, per-feature qcut buckets over the cell's own closed rows — edges per "
            "TARGET, aggregated by ordinal: one pooled qcut over raw levels would let the top "
            "bucket simply BE the high-level member, a Simpson's inversion wearing a "
            "conditioning read's clothes. Per-target edges do not close it: an ordinal's pooled "
            "mean weights the targets by the rows each puts there, and equal per-target bin "
            "counts do not equalize those proportions — with tied feature values two members "
            "fill their ordinals 50/25/25 and 25/25/50, and the pooled means fall (rho −1) "
            "while both members' own rise. Every multi-target record therefore carries "
            "by_target, each participating member's own n / mean_ret / hit_rate over its rows "
            "of the ordinal (each row's own return; its mean stands under a diff outcome): "
            "read the composition before the pooled trend. The rows are OVERLAPPING, so bucket "
            "means inherit the same smearing as every pooled read: 'associated in this sample', "
            "never 'predicts'. Do "
            "not rebuild a pooled cross-cell version yourself — the same bar enters once per "
            "combo × horizon, which makes every bucket boundary depend on grid composition "
            "(dishonest conditioning, not redundancy). Under a cross_mean basket a bucket's mean "
            "over a bar it holds whole is a bar-closed sum (see report_fields.cells.pooled): "
            "bucketed by a basket-wide feature (a calendar field, a shared external feed), a pool "
            "whose every bar is full reads every bucket mean 0.0 and no bucket_monotonicity, in "
            "any declaration order."
        ),
        "feature_association": (
            "Spearman between the feature snapshot at the firing bar and the realized closed ret, "
            "per cell × feature × target. It carries NO p-value on purpose: overlap inflates any p "
            "into exactly the over-trustable number the doctrine forbids. It stays per-target "
            "in BOTH modes, because a pooled cross-member rank correlation would conflate "
            "LEVEL differences between members with variation through TIME — a basket's "
            "pooled evidence lives in the pooled panel, not here."
        ),
        "pooled": (
            "The pooled panel's rows are (bar × member) observations: one market move smears "
            "across the basket's members AS WELL AS across ~h overlapping horizons, so "
            "pooled.n overstates the independent information TWICE. pooled.n_nonoverlap is the "
            "same "
            "greedy non-overlapping kernel as everywhere else — same-bar firings across "
            "members collapse to ONE non-overlapping window — and it, with the "
            "episode share, is the honest size of the pool. by_target attribution never "
            "grades: 'strong in NVDA, weak in AMD' is not a statement a basket run can make."
        ),
        "member_share": (
            "A FULL decomposition of the pooled |return| mass across members, never a ranking "
            "and never a verdict about any member. Structure matters: a 2-member basket's "
            "larger member always carries >= 0.5, so small baskets read structurally elevated "
            "against the same sealed ceiling — exactly as thin pools do under concentration. "
            "Only max_member_share_abs is read by a check — cell_evidence refuses one that is not "
            "the "
            "largest by_target share, a by_target whose shares do not sum to 1, and a share on "
            "a member with no |return| mass (no closed row, or every row 0); by_target is "
            "attribution."
        ),
        "win_loss_ratio": (
            "Average win over average |loss| — the payoff-asymmetry partner of hit_rate's "
            "frequency: a 40% hit rate with a 3:1 payoff and a 70% hit rate with 1:2 describe "
            "opposite edges the mean alone conflates. Null, never an infinity, when either "
            "side is empty ('no losses in sample' is hit_rate's fact to state, not an unbounded "
            "ratio's), and overlap smears one market move into BOTH sides of the ratio, so it "
            "is a description of this pool, not an estimate of a payoff distribution."
        ),
        "std_ret": (
            "Sample dispersion (ddof=1) of the closed rows — the realized spread of one h-bar "
            "outcome. Overlap does not narrow it: ~h rows share each move, and each carries the "
            "move's full size. What overlap changes is the rows' DEPENDENCE, which widens the "
            "uncertainty of their MEAN — std_ret/√n is no standard error on an overlapping pool "
            "(hac_se is the overlap-aware read) — and leaves a pool of few episodes reading its "
            "spread low, taken about a mean that shares their moves: the expected variance falls "
            "short by about the mean's own variance — on a contiguous pool of several episodes, "
            "roughly 1/n_nonoverlap of the variance. A description of the realized pool, never "
            "a risk estimate, and never annualized."
        ),
        "skewness": (
            "(and kurtosis — PEARSON kurtosis, normal = 3, not excess) The shape moments that "
            "say when the mean is a poor description of the pool: heavy right skew means the "
            "mean rides a few spikes, fat tails mean the typical observation is calmer than "
            "the moments suggest. Over an overlapping pool one smeared move manufactures "
            "apparent tail weight — a single crash entering ~h rows reads as a tail, not an "
            "outlier — so both are directional reads, not estimated population moments."
        ),
        "tail_ratio": (
            "|p95 / p05| of the closed pool — the tail-asymmetry convenience read, exactly "
            "derivable from ret_quantiles and carried like profit_factor is: a convenience, "
            "never independent evidence. Unstable when p05 sits near zero (the denominator is "
            "an order statistic, not a scale), and on thin pools both tails rest on one or two "
            "rows the overlap made siblings of one move."
        ),
        "cvar_5": (
            "The mean of the worst ⌈n/20⌉ observations — historical expected shortfall beside "
            "its VaR partner ret_quantiles.p05, adding what the quantile alone cannot say: how "
            "bad the tail is INSIDE the 5% cut. A count, never a threshold, so ties at p05 "
            "never dilute it: 99 zeros beside one −0.5 read −0.1, where the mean of every "
            "observation at or below p05 read −0.005. The count is whole rows, so the tail it "
            "averages is ⌈n/20⌉/n of the pool — 5% only where 20 divides n, up to one row more "
            "elsewhere (a single observation through n = 20, two of 21) — and on a small pool "
            "that is a wider tail than the exact 5% expected shortfall's, which counts its "
            "boundary row only for the share of it inside 5%: one −0.8 among 20 zeros reads "
            "−0.4, that shortfall −0.76, and the read steps as n crosses a multiple of 20. "
            "In-sample and gross of costs; overlap makes tail rows the same market move, so this "
            "describes the realized worst stretch, never a loss distribution."
        ),
        "benchmark_regression": (
            "Per-window OLS of the raw leg on the bench leg over PAIRED closed rows — the "
            "attribution the two leg means cannot give: beta says how much of the raw outcome "
            "rode the benchmark (unitless), alpha what remained per h-bar window (outcome "
            "units, NEVER annualized — this engine has no calendar-return framing), r2 how "
            "much of the row variance the one regressor explains. alpha + beta·mean_bench == "
            "mean_ret_raw holds on the exactly rounded leg means to the rounding of one product "
            "and one difference, an identity to re-check. Overlapping rows inflate the fit "
            "precisely as they inflate every row-level statistic (no HAC correction is applied "
            "to the regression — it is attribution, not inference), so r2 and beta are "
            "descriptions of this pool, never factor loadings; null fields with n and a reason "
            "when unbenchmarked, below three pairs, over a (near-)constant bench leg, or when "
            "beta or alpha leaves the double range (not_representable); over a constant raw leg "
            "beta is exactly 0.0, alpha the raw leg's mean and r2 null (nothing to explain). "
            "beta and r2 are the exact quotients of the legs' exact moments, rounded once — an "
            "exact line reads its exact slope and r2 1, at any scale. A raw leg that varies is "
            "fitted however small its spread."
        ),
        "episode_profile": (
            "The episode-deduplicated TWIN of the row-level statistics: the same frozen "
            "cross-target overlap merge as episode_stats merges the rows into market episodes, "
            "each episode contributes ONE aggregate (the mean of its rows' ret, their exactly "
            "rounded sum over the row count, so an episode whose rows cancel exactly is no win — "
            "under cross_mean a bar-closed sum, see report_fields.cells.pooled — the ledger's own "
            "per-episode read; a sum would scale with overlap density and re-import the inflation "
            "— and its extreme mae/mfe), and the same statistic family is recomputed over the "
            "episodes, streaks included (their one honest home: over overlapping rows "
            "'consecutive' is an overlap artifact). Read it AGAINST the row-level twin — hit_rate "
            "vs hit_rate, mean vs mean, tail vs tail: divergence is the overlap diagnostic, and "
            "nothing is corrected or reweighted, because choosing the exchangeable unit is the "
            "caller's modeling judgment, not this reporter's. Emits always; quantiles and streaks "
            "over few episodes rest on one or two of them (n_episodes says so), and n_episodes == "
            "episode_stats.n_episodes by construction."
        ),
        "timing": (
            "Medians of the RAW timing pair (bars_to_positive, bars_to_trough), each over its "
            "own finite subset with the count that scopes it. Both durations are right-censored "
            "at h — a path still under water at the horizon reports no bars_to_positive at all "
            "— so these are medians only (a mean of censored durations misleads), and "
            "bars_to_positive's median is a SURVIVORS-ONLY conditional read: 'the paths that "
            "recovered did so by bar K', never 'paths recover with probability'. The ratio "
            "n_to_positive / n is the caller's to form and interpret."
        ),
    },
}

#: The report/summary field dictionary — the OUTPUT-side twin of ``dsl_json_schema``. Emitted by
#: ``seikan schema`` only: a caller caches the schema once and holds every definition, while the
#: report stays lean (the same split as ``METRIC_ROLES_DOC``). Inner keys are summary-relative
#: field paths; values are one-line definitions.
REPORT_FIELDS: dict[str, JsonValue] = {
    "identity": {
        "name": "the thesis's own declared name, echoed verbatim",
        "dsl_hash": (
            "canonical_dsl_hash of the normalized document (defaults filled, null-valued optional "
            "fields dropped, keys sorted) — the identity two runs compare on; paths and column "
            "names live OUTSIDE it"
        ),
        "data_digests": (
            "per declared data key: {path, column, sha256} — where THIS invocation found the "
            "bytes, which column answered the key (null when the file named its own), and the "
            "file's raw-byte digest; keyed by the LOGICAL key, never by path"
        ),
        "thresholds": "the threshold snapshot actually used (canonical-as-floor)",
        "thresholds_canonical": "true iff every threshold equals its class default",
        "thresholds_provenance": (
            "per threshold: default|env|cli — the SOURCE, so an auditor tells a stricter-via-flag "
            "run from a stricter-via-env one"
        ),
        "environment": (
            "the numeric stack the numbers were computed under — python/numpy/pandas/scipy/"
            "numba versions; floating-point results are a property of (inputs, code, "
            "libraries), and a report reproducible only against an unstated stack is not fully "
            "reconstructible"
        ),
    },
    "conventions": {
        "alignment": (
            "summary.cells[i] and checklist.cells[i] are POSITIONALLY aligned; cell_id is a "
            "rendered "
            "label, never a key — identity is params + position"
        ),
        "nulls": (
            "every non-finite number serializes as null; a target with no closed rows carries "
            "n=0 and null statistics BY CONSTRUCTION — null means 'no evidence', never 'zero' "
            "(the evidence blocks additionally carry a `reason` string when null — "
            "`not_representable` where boot nulls a read past the double range or "
            "benchmark_regression declines one); no statistic is a finite number read off a "
            "sum, mean, quantile or variance that overflowed, nor off a variance (or the power "
            "of one a moment divides by) below the normal double range — x/inf is not 0, and a "
            "subnormal variance has lost its bits: such a share, ratio, std, t, "
            "shape moment, Sharpe, quantile, tail mean or rank read is null too, and so is an "
            "episode or bucket mean whose finite returns sum past the range (its true value is "
            "finite, the computed one not even sign-safe)"
        ),
        "units": (
            "every return-valued field (mean_ret, ret, mae, mfe, pre_ret, ci_lo/ci_hi, cvar_5, "
            "ret_quantiles, ...) is denominated per summary.outcome.units — 'fraction' (pct), "
            "'log', or 'level_diff' (the measured series' own level units); benchmarked runs are "
            "EXCESS returns in the same algebra, and direction signs every measurement. ret_raw / "
            "ret_bench (and mean_ret_raw / mean_ret_bench) are the excess return's own "
            "direction-signed legs in that same algebra — ret == ret_raw − ret_bench per "
            "observation (under cross_mean to the bench leg's one rounding: ret is the member's "
            "exact deviation from the bar's mean, rounded once). ONE exemption: the RAW-path "
            "fields (mae, mfe, pre_ret, the mae_quantiles / mfe_quantiles blocks incl. their "
            "means) are never benchmark-adjusted, so under a benchmark they are not commensurable "
            "with ret and no difference between them means anything — edge_ratio divides the two "
            "RAW excursion means by each other, which is why it alone is sanctioned"
        ),
        "grid": (
            "the summary is a GRID: it carries no rollup, no breakdown table and no pooled "
            "headline, because a mean of per-cell means over different horizons is a number in "
            "no unit that moves with grid composition. Read a sweep axis off cells[*].params "
            "against cells[*].by_target[t] per horizon; a cell that never fired is on the "
            "record with n = 0"
        ),
        "caveats": (
            "metric_roles.caveats (in this same report) carries one honest sentence per "
            "over-trustable number — read it before quoting rot_p, t_hac, boot, pbo or "
            "mean_ret — and metric_roles.metric_classes tags every metric "
            "descriptive | inference | integrity, so what KIND of number a field is can be "
            "read structurally"
        ),
    },
    "run": {
        "statistics_version": "the estimator revision that produced every number",
        "evidence_basis": "'full_sample' — no holdout exists; every cell is measured once",
        "target_mode": (
            "'conjunction' | 'basket' — which target semantics produced every cross-target "
            "read; always stamped. The checklist dispatches on it (a missing stamp refuses): "
            "conjunction grades targets as one joint claim, weakest target deciding; "
            "basket grades each cell's pooled cross-target panel"
        ),
        "baseline": (
            "run-level unconditional base rates, one entry per horizon in declaration order: "
            "by_target[t] = {n_anchor_bars, n_eligible, exclusions, mean_ret, std_ret, "
            "hit_rate, ret_quantiles, worst_ret, best_ret} over EVERY anchor bar, "
            "same algebra/benchmark/direction as the cells; basket entries additionally carry "
            "a pooled row summing the per-target counts; n_eligible + sum(exclusions) == "
            "n_anchor_bars is re-checkable; empty pools are null, never zero; no median_ret key — "
            "ret_quantiles.p50 is the median; NO uplift field — the conditional-vs-base-rate "
            "comparison is the caller's (evidence-only)"
        ),
        "n_bars / index_start / index_end": (
            "geometry and extent of the evaluated joined index; index_start / index_end are null "
            "only on an empty index"
        ),
        "bar_spacing": (
            "{min,median,max}_seconds between consecutive bars — the clock geometry a "
            "horizon-in-bars is denominated in; exact in the index's own resolution (an "
            "integer for a whole second, the exact spacing correctly rounded otherwise; an even "
            "count's median the exact midpoint of its two middle spacings)"
        ),
        "n_cells_declared": (
            "the DECLARED combo × horizon grid, non-firing combos included — the ONLY "
            "multiplicity input in the report; nothing is corrected for it"
        ),
        "outcome": (
            "{series, kind, units} — ALWAYS explicit (never null): the "
            "measurement algebra every reported number is denominated in"
        ),
        "direction / benchmark / benchmark_path / target_shape": (
            "self-description: the sign convention, whether returns are excess, against what, "
            "and the target's data shape (ohlcv | series); benchmark is null on an unbenchmarked "
            "run, benchmark_path unless a benchmark file was loaded"
        ),
        "rotation": (
            "{n_shifts, p_resolution}: n_shifts is the shift count any rotation null in the "
            "summary was formed over (a basket's pooled nulls included, which rotate a fired "
            "member's mask even where none of its firings closed), so every rot_n_null is at "
            "most it; p_resolution is 1/(1 + n_shifts), null when no shift ran; a rot_p AT "
            "p_resolution means 'no shift beat the observation', not p ≈ 0"
        ),
        "pbo": (
            "the grid-level CSCV block {pbo, reason, n_splits, n_splits_attempted, "
            "n_candidates_min, n_candidates, n_cells_scoreable, n_cells_declared, blocks, "
            "lambda_mean, oos_degradation_slope, oos_degradation_slope_reason, prob_oos_loss} "
            "— a property of the search space's SCOREABLE cells, attached to no cell; the "
            "ledger n_candidates <= n_cells_scoreable <= n_cells_declared says how far short of "
            "the declared grid the scored population fell (n_candidates: the DISTINCT candidates "
            "entering CSCV, the population a scored block ranks over; the ledger reads the "
            "cells alone, so a declined block, whatever its reason, carries the real counts, "
            "never placeholder zeros — a sample under the 8 bars CSCV needs for its coarsest S = 4 "
            "partition among them), and n_splits <= n_splits_attempted with n_candidates_min <= "
            "n_candidates how far the block-local thinning departed from the fixed candidate count "
            "canonical CSCV assumes (n_splits_attempted is the C(S, S/2) splits the partition "
            "offered, n_candidates_min the fewest candidates any scored split ranked); in a "
            "cross_mean basket a split's mean is a bar-closed sum (see "
            "report_fields.cells.pooled); pbo is null exactly when reason is set — "
            "single_candidate (fewer than two distinct candidates) or insufficient_data (too "
            "little block-local data even at S = 4) — and that pairing and both ledgers are "
            "re-checked at emission (a violation is a seikan bug, exit 4); "
            "oos_degradation_slope_reason is degenerate_train_scores where a scored block's slope "
            "is null (train scores with no usable spread), else null"
        ),
        "sources": (
            "per-target per-decision-leaf availability (n_missing, first_available) — the raw "
            "inputs under source_coverage, labelled field:/external:/days_since:/native: (the "
            "last a feed read on its own clock: every print, so a NaN print between two bars "
            "is a hole); a native: source's first_available is the bar its feed's first finite "
            "print arrives at, which can itself be missing; the first bar's interval is every "
            "earlier print"
        ),
        "cross_breadth": (
            "per (cross node × combo): {node, params, min_valid, n_bars, n_bars_evaluated, "
            "n_bars_below_full, k_min, k_median, k_max, first_full_bar} — the effective-"
            "universe ledger over the count k of members the cross kernels reduced over "
            "(entering, in a population that cleared min_valid and produced a value — per group "
            "under group); "
            "always present, [] outside basket; n_bars_evaluated counts the bars with k > 0, k_min "
            "/ k_median / k_max cover them (null when there is none), n_bars_below_full counts "
            "those with k < len(targets), and first_full_bar is the first bar with k == "
            "len(targets) (null if none); evidence-only"
        ),
        "params / targets": (
            "the two grid labels: the swept ENTRY axes (horizon only when it was swept) every "
            "cell's params is keyed by, and the targets — the reference every per-target panel "
            "is verified against"
        ),
    },
    "cells": {
        "by_target.n": "closed observations in this target's pool",
        "by_target.n_nonoverlap": (
            "greedy NON-OVERLAPPING observation count — the overlap-honest sample size, "
            "and NOT an independence claim: non-overlap is not independence; "
            "every df in the layer derives from it"
        ),
        "by_target.mean_ret": (
            "mean closed return, units per summary.outcome, gross of costs, in-sample"
        ),
        "by_target.mean_ret_raw / mean_ret_bench": (
            "the excess mean's own direction-signed legs over the SAME closed pool — mean_ret "
            "≈ mean_ret_raw − mean_ret_bench; attribution, not two extra claims "
            "(evidence-only). Unbenchmarked runs: mean_ret_raw == mean_ret and mean_ret_bench "
            "is null — 'no benchmark leg', never zero"
        ),
        "by_target.hit_rate": "share of closed returns > 0",
        "by_target.benchmark_regression": (
            "{n, beta, alpha, r2, reason} — per-window OLS attribution of the raw leg on the "
            "bench leg over PAIRED rows: alpha + beta·mean_ret_bench == mean_ret_raw to the "
            "rounding of one product and one difference (alpha reads the exactly rounded leg "
            "means); "
            "alpha in outcome units per h-bar window, never annualized; null fields + reason "
            "when unbenchmarked (no_paired_observations), below 3 pairs "
            "(insufficient_observations), over a (near-)constant bench leg "
            "(no_benchmark_variation), or past the double range (not_representable); beta 0.0 and "
            "r2 null over a constant raw leg (evidence-only)"
        ),
        "by_target.win_loss_ratio / std_ret / skewness / kurtosis / tail_ratio / cvar_5": (
            "the summarize shape/dispersion reads over the SAME closed pool, mounted per cell: "
            "payoff asymmetry (null when a side is empty), ddof=1 dispersion, the two shape "
            "moments (kurtosis is Pearson, normal = 3), tail_ratio ≡ |p95/p05| of "
            "ret_quantiles (derivable), and the mean of the worst ⌈n/20⌉ observations — the "
            "expected shortfall beside p05 (all evidence-only)"
        ),
        "by_target.profit_factor": (
            "gross win mass / gross loss mass (Σwins/|Σlosses|) over the closed pool — the "
            "mass-weighted asymmetry beside win_loss_ratio, derivable from it; null (never "
            "infinity) when either side is empty (evidence-only)"
        ),
        "by_target.t_hac / hac_se": (
            "event-time overlap-HAC t and SE (no p is emitted — re-derive it at "
            "df = n_nonoverlap - 1, knowing the caveat; at n_nonoverlap = 1 that is df 0, no "
            "reference distribution); one estimate — both null on a (near-)constant pool, a "
            "long-run variance that is no normal double, or a t past the double range"
        ),
        "by_target.rot_p / rot_n_null": (
            "one-sided right-tail circular-rotation p, and the number of DEFINED shifts its "
            "null was formed over — the cell's own resolution floor is 1/(1 + rot_n_null), "
            ">= summary.rotation.p_resolution. The count is the mask's geometry: every defined "
            "shift, the null's size in exact arithmetic. The transform runs in each forward "
            "column's unit frame (scaled by a power of two), so rot_p is never null for scale "
            "and reads alike at every scale a column is exact at — near the ceiling and below "
            "the normal range, the tie-aware p it reads at unit scale"
        ),
        "by_target.concentration": (
            "{top_share_abs, n_top, top_frac}: |return|-mass share of the top 5% observations"
        ),
        "by_target.boot": (
            "{method, ci_level, n_boot, n_episodes, ci_lo, ci_hi, boot_se, reason} — "
            "episode-bootstrap percentile CI for the pool mean (evidence-only); null fields name "
            "their reason: no_observations, insufficient_episodes (below 5), or "
            "not_representable — an episode sum or draw past the double range nulls the "
            "interval and boot_se together, a draws' variance outside the normal range boot_se "
            "alone; a constant pool's interval is its arithmetic mean — the value itself where "
            "that mean's sum overflowed — with boot_se exactly 0.0 (under cross_mean a pool of "
            "equal bar sums whose total has no double is not_representable); deterministic — "
            "seeded by a sha256 of the pool's content in one canonical order, so the order of rows "
            "sharing a bar moves nothing"
        ),
        "by_target.subperiods": (
            "three equal-bar slices [{start, end, n, mean_ret}] of the joined index, assigned by "
            "firing bar with no purging, start / end null only for a subperiod that holds no bar — "
            "subperiod visibility (evidence-only)"
        ),
        "by_target.ret_quantiles": (
            "{p05, p10, p25, p50, p75, p90, p95} of this pool's closed returns, "
            "linear-interpolated order statistics in summary.outcome units (EXCESS when "
            "benchmarked) — the typical-observation read, p05 doubling as the historical "
            "VaR(5%) beside cvar_5's shortfall (evidence-only). No n of its own: the pool is "
            "by_target.n. Null at every point on an empty pool"
        ),
        "by_target.worst_ret / best_ret": (
            "the single worst and best closed observations of this pool, same units as "
            "mean_ret (evidence-only; cell_evidence reads them only to reconcile); null on an "
            "empty pool"
        ),
        "by_target.mae_quantiles / mfe_quantiles": (
            "{n, mean, p05, p10, p25, p50, p75, p90, p95, worst | best} over the per-observation "
            "post-entry excursions on the full H/L of [entry, entry+h-1] plus the exit price — "
            "mae <= 0, mfe >= 0, both RAW path and "
            "NEVER benchmark-adjusted (evidence-only). Their own n may be BELOW by_target.n: a "
            "hole in the excursion window censors mae/mfe on a row whose ret closed, and each "
            "block's mean covers exactly that same subset. Null at every point when n is 0"
        ),
        "by_target.edge_ratio": (
            "mean RAW MFE / |mean RAW MAE| over the PAIRED rows, those carrying both excursions — "
            "the one sanctioned excursion ratio (both legs RAW, so it survives a benchmark); "
            "deliberately unnormalized, never comparable across targets; null when no pair "
            "survives or the paired adverse mean is zero (evidence-only)"
        ),
        "by_target.timing": (
            "{n_to_positive, median_bars_to_positive, n_to_trough, median_bars_to_trough} — "
            "medians of the RAW timing pair, each over its own finite subset; censored at h, "
            "survivors-only (evidence-only)"
        ),
        "episode_stats": (
            "cross-target merged episodes over the cell's closed rows: {n, n_episodes, "
            "largest_episode_n, largest_episode_share_abs, largest_episode_start, "
            "max_episode_share_abs, mass_hhi, effective_n_episodes} — max_episode_share_abs is the "
            "largest |return|-mass share of any one episode, the largest_episode_* triple the "
            "largest episode BY ROW COUNT (its rows, mass share and earliest entry, "
            "largest_episode_start null on a cell with no closed row); the checklist grades only n "
            "and max_episode_share_abs (cell_evidence reads n_episodes and "
            "largest_episode_share_abs only to reconcile); the hhi pair (mass_hhi is Σ share² over "
            "the episodes' |return|-mass shares, effective_n_episodes its reciprocal) is the "
            "smooth evidence-only companion, exact arithmetic's values rounded once "
            "(effective_n_episodes within [1, n_episodes]); every |return|-mass share in the "
            "report (these, the ledger's, top_share_abs, member_share) is the correctly rounded "
            "quotient of exact masses, so none passes 1; every share is null over a diff outcome's "
            "rows of several targets, each in its own level units, and over a pool with no "
            "|return| mass (no closed row, or every row 0); the hhi pair is null wherever the "
            "shares are"
        ),
        "episode_ledger": (
            "the time-ordered episode LEDGER under episode_stats: {episodes: [{start, end, n, "
            "mean_ret, share_abs}], n_total, n_omitted, omitted_share_abs, cap} — earliest first, "
            "never ranked (start / end are an episode's earliest entry and latest exit); "
            "truncation past the cap, 32 episodes, is explicit and mass-conserving; n_total == "
            "episode_stats.n_episodes; an episode's mean_ret is the exactly rounded sum of its "
            "rows over their count — in a cross_mean basket a bar-closed sum (see "
            "report_fields.cells.pooled) — while share_abs stays each row's own |ret|; an "
            "episode's mean_ret is null where its rows' sum left the double range, and every "
            "mean_ret / share_abs / omitted_share_abs is null over a diff outcome's rows of "
            "several targets (level units that do not add) — omitted_share_abs stays 0.0 wherever "
            "no episode was omitted, a pool with no mass included (evidence-only)"
        ),
        "episode_profile": (
            "the episode-deduplicated TWIN of the row-level pool statistics: {n_episodes, "
            "hit_rate, mean_ret, profit_factor, ret_quantiles, worst_ret, best_ret, "
            "mae_quantiles, mfe_quantiles, edge_ratio, max_win_streak, max_loss_streak} over "
            "per-episode aggregates (mean ret; extreme excursions) under the SAME cross-target "
            "merge as episode_stats — n_episodes == episode_stats.n_episodes by construction; "
            "a zero-mean episode is no win and breaks both streaks (the longest runs of winning / "
            "losing episodes in time order), as does one whose mean left the double range, which "
            "also nulls every read over the episode means; an excursion block's own n counts the "
            "episodes carrying that excursion (it may sit below n_episodes), and edge_ratio pairs "
            "episodes — only those carrying both feed it; row-vs-episode divergence is the overlap "
            "diagnostic, reported never corrected; emits always; in basket it doubles as the "
            "pooled episode read, its episode means summed like the episode ledger's; over a diff "
            "outcome's rows of several targets no episode mean or excursion extreme has a unit, so "
            "every statistic is null, the streaks 0 and the excursion blocks empty beside the real "
            "n_episodes (evidence-only)"
        ),
        "conditional_buckets / bucket_monotonicity": (
            "PER-CELL feature conditioning over the cell's own closed rows, pooled across its "
            "targets (a q = 4 qcut per target, records aggregated by ordinal): per feature "
            "{buckets: [{bucket, n, mean_ret, hit_rate, by_target?}], reason} with explicit "
            "refusal reasons (no_closed_observations, insufficient_observations — below 20 valid "
            "rows — or insufficient_distinct_values), plus a per-feature Spearman {rho, sign} over "
            "the pooled means, present only over at least 3 populated buckets whose means are not "
            "all equal; a refused feature keeps its entry, an empty buckets list beside its "
            "reason; bucket is an ordinal q1..qk on a multi-target record and an interval on one "
            "target's (q1..qk there too where an edge is past what an interval label prints, "
            "~1.8e305 or under ~1e-306 in magnitude), and a feature spanning more than the double "
            "range is bucketed off its halved values, exactly; each mean_ret is the bucket's exact "
            "sum over its n, rounded once; by_target ({target: {n, mean_ret, hit_rate}} — each "
            "participating member's own rows of the record, off their own returns, its mean_ret "
            "standing under a diff outcome) is present exactly on a record pooling several "
            "targets' rows, absent on one target's — there is no run-level pooled pair; in a "
            "cross_mean basket a bucket's mean_ret reads a bar whose rows land wholly in it as a "
            "bar-closed sum (see report_fields.cells.pooled; a one-row bar included, whichever "
            "member's rows the feature bucketed), while a bar split across buckets, or partly "
            "unbucketed, keeps each row's own ret, as n and hit_rate always do; a bucket's "
            "mean_ret is null where its returns' sum left the double range, or where it pools a "
            "diff outcome's rows of several targets (level units that do not add), and that "
            "feature then carries no {rho, sign} (evidence-only)"
        ),
        "feature_association": (
            "per feature × target {rho, n, reason} — Spearman between the feature snapshot at the "
            "firing bar and the realized closed ret within one target's time axis, its reason "
            "insufficient_observations (below 10 pairs) or no_rank_variation (a constant side); "
            "per-target in BOTH modes; no p-value, deliberately (evidence-only)"
        ),
        "pooled": (
            "BASKET CELLS ONLY (absent — not null — on conjunction cells): the cell's one "
            "cross-target evidence pool over the concatenated (bar × member) closed rows in "
            "target-declaration order — every read but rot_p / rot_n_null, whose common-shift "
            "null rotates every FIRED member's complete mask, closed rows or not (see "
            "pooled.rot_p) — the panel the basket rubric grades instead of per-member floors. "
            "Under cross_mean every bar-closed sum reads each bar at its closed members' EXACT "
            "excess sum, from the raw legs — 0 on a full bar (every member closed) and wherever "
            "the selected excesses cancel — never at the rounded rows' residue: the pooled "
            "mean_ret, the HAC's per-bar deviation sums, boot's episode sums, the subperiods' "
            "means, the episode means of episode_ledger and episode_profile, a conditional_buckets "
            "mean over a bar the bucket holds whole, and the CSCV split means behind summary.pbo. "
            "The pooled mean_ret is therefore the FIRING subset's cross-sectional selection tilt "
            "(the full cross-section demeans to zero, the firing subset need not): exactly 0 "
            "wherever the selected excesses cancel, always when firings are basket-wide or every "
            "member's leg is the same value. A pool whose every bar's excess sum is 0 reads t_hac "
            "/ hac_se null, boot a zero-width interval at 0 and no winning episode. Every "
            "row-level read keeps each row's own rounding, and rot_p meets these identities only "
            "within its tie band (metric_roles_rationale.caveats.rot_p). Under cross_mean over "
            "identical legs (a shared or duplicated outcome feed) every per-row excess is exactly "
            "0 and every read takes its exact value: means, quantiles and std 0.0, rot_p 1.0, and "
            "t_hac / hac_se, skewness / kurtosis, the concentration share and the member shares "
            "null"
        ),
        "pooled.n / n_nonoverlap": (
            "closed pooled observations, and the greedy NON-OVERLAPPING count over them — the "
            "same n_nonoverlap kernel as by_target (one meaning engine-wide), so same-bar firings "
            "across members collapse to ONE non-overlapping window; the checklist "
            "reconciles both and grades them against the support floors"
        ),
        "pooled.mean_ret / hit_rate": (
            "pooled-panel twins of the by_target pair, same units; mean_ret is read by support"
        ),
        "pooled.t_hac / hac_se": (
            "event-time overlap HAC over the pooled rows, df = pooled.n_nonoverlap - 1 — same-bar "
            "cross-member pairs enter at full Bartlett weight and the small-sample factor counts "
            "bars, not rows (cluster-robust: members repeating one another add no precision), same "
            "anti-conservative caveat. The long-run variance reads the rows only through their "
            "per-bar deviation sums, and is computed that way: each bar's deviation sum about the "
            "pool's exact mean, exact and rounded once, then the weighted quadratic form over "
            "bars, so members whose deviations cancel on a bar keep their combined variance; a "
            "pool whose bars all sit exactly at its mean (every row on one bar among them) reads "
            "both null, like a (near-)constant pool. Under cross_mean each bar's deviation sum is "
            "a bar-closed sum (see report_fields.cells.pooled) around the exact pooled mean_ret, "
            "on every pool: t_hac is mean_ret / hac_se, and a pool whose every bar's excess sum is "
            "exactly 0 reads both null — no long-run variance (evidence-only)"
        ),
        "pooled.rot_p": (
            "COMMON-SHIFT rotation null — one shift rotates every FIRED member's COMPLETE mask "
            "as a block, preserving the per-bar cross-sectional pattern; the one pooled pair "
            "(with its rot_n_null, the defined-shift count) NOT read over the closed rows: a "
            "member whose every observation was censored, or whose only firing is the final bar, "
            "adds no row yet still rotates with the block; see caveats.rot_p (evidence-only)"
        ),
        "pooled.concentration": (
            "{top_share_abs, n_top, top_frac} over the POOLED rows — the top-share read basket "
            "concentration grades INSTEAD of the per-target layer"
        ),
        "pooled.member_share": (
            "{by_target, max_member_share_abs} — each member's share of the pooled |return| "
            "mass; the checklist grades ONLY max_member_share_abs (the one-name-basket "
            "detector), which cell_evidence reconciles with by_target; by_target is attribution "
            "and never a ranking"
        ),
        "pooled.mean_ret_raw / mean_ret_bench / benchmark_regression / win_loss_ratio / "
        "profit_factor / std_ret / skewness / kurtosis / tail_ratio / cvar_5 / boot / "
        "subperiods / ret_quantiles / worst_ret / best_ret / mae_quantiles / mfe_quantiles / "
        "edge_ratio / timing": (
            "pooled twins of the by_target evidence riders (boot resamples cross-member-merged "
            "episodes; every by_target caveat carries over), evidence-only — under cross_mean "
            "boot's episode sums and the subperiods' means are bar-closed sums (see "
            "report_fields.cells.pooled; same draws), and the legs still attribute: mean_ret_bench "
            "≈ mean_ret_raw is the basket's own realized drift"
        ),
        "outcome_coverage": (
            "per target {n_attempted, n_closed, exit_reasons} — the censoring ledger over the "
            "cell's FULL rows, with all four exit reasons (horizon / open / no_outcome / "
            "no_benchmark) reported, zeros included, so sum(exit_reasons) == n_attempted is "
            "re-checkable; open is end-of-data right-censoring, no_outcome / no_benchmark are data "
            "holes (read by outcome_coverage and cell_evidence)"
        ),
        "decision_coverage": (
            "per target {n_bars, n_undefined} — post-warmup bars where the entry condition was "
            "UNDEFINED (read by decision_coverage). n_bars == summary.n_bars always (pure "
            "geometry). Keyed by combo, so horizon siblings repeat the same counts — never sum "
            "across cells"
        ),
    },
}

CSV_FORMAT: dict[str, JsonValue] = {
    "encoding": (
        "UTF-8 (BOM tolerated); a byte that is not UTF-8 refuses as unreadable, naming its byte "
        "offset in the file and the csv line it sits on"
    ),
    "record_shape": (
        "comma-delimited, '\"'-quoted (a quoted comma or line break stays inside ONE field; '\"\"' "
        "is a literal quote); the first non-blank line is the header — every value column named, "
        "uniquely (an empty name refuses as unnamed_column, a repeated one as duplicate_column; "
        "only the timestamp column may go unnamed) — and every record after it "
        "carries exactly one field per header column — any record with more (a trailing "
        "delimiter is one more) or fewer refuses as field_count_mismatch, counting every "
        "offender and naming the first csv lines; never read as an index, never padded. Lines of "
        "only spaces/tabs are blank and skipped. Where pandas' tokenizer can read a record "
        "differently from that scan (after a bare carriage-return line ending, at a NUL byte, at "
        "a quote after a line's leading spaces, at a byte-order mark past the file's start) its "
        "read is cross-checked field by field, and a disagreement refuses as unreadable naming the "
        "csv line"
    ),
    "timestamp_column": "a column named 'datetime' (case-insensitive), else the first column",
    "timestamp_format": (
        "strict ISO-8601 (YYYY-MM-DD or full timestamp), timezone-NAIVE, unique, sorted "
        "ascending, at most nanosecond resolution (a nonzero fractional digit past the ninth "
        "refuses as bad_timestamp — the parser would truncate it into another instant; zeros "
        "past it admit); no other date format is ever guessed"
    ),
    "value_columns": (
        "plain ASCII decimal numbers — an optional sign, digits with an optional fraction and "
        "exponent (1, 1., .5, -2.5e-3) — or a signed inf/infinity in any case (refused later "
        "as non-finite), each read CORRECTLY ROUNDED: the double nearest the decimal written, "
        "so every repr a writer emits reads back bit for bit; the only missing-value markers "
        "are an empty field or 'nan'; no thousands separators, underscores, non-ASCII digits or "
        "currency symbols"
    ),
    "ohlcv_shape": (
        "columns open,high,low,close (+optional volume, others): high>=max(open,close), "
        "low<=min(open,close), prices>0, volume>=0 — violations refuse, never clamp"
    ),
    "series_shape": (
        "one or more named numeric columns (a yield, a P/E, an index …), at most ONE of them "
        "named open/high/low/close: a series read of a file carrying two or more of those names "
        "refuses as ambiguous (it would fill all four price slots with every OHLC invariant "
        "skipped); a lone close column is an ordinary series, the full set an OHLCV file"
    ),
    "warnings_never_refuse": (
        "NaN holes, crash-sized moves (an OHLCV close moving more than 50% in one bar — check the "
        "split adjustment), calendar gaps (warned, admitted)"
    ),
}

#: The checklist contract (``seikan schema`` self-description). ONE checklist — two rubrics,
#: selected per run by the summary's stamped ``target_mode``, applied identically to every declared
#: cell — no profiles, no per-cell exemptions, nothing the caller can select into.
#: ``checklist_version`` (stamped into ``checklist``) names the checklist semantics; two cells'
#: results are comparable only under the same version.
CHECKLIST_CONTRACT: dict[str, JsonValue] = {
    "contract": (
        "one checklist, applied to EVERY declared parameter × horizon cell independently "
        "(the summary's target_mode stamp selects the rubric cross-target reads "
        "are graded under, and a missing stamp refuses): three run-level checks reported once "
        "in run_checks, five per-cell checks "
        "in every cells[i].checks, each {name, met, observed, threshold, detail} — threshold "
        "the limit the check held its read to: a number, or a line ending in the key of the "
        "check's rule here (run_checks.<name>, cell_checks.<name>). "
        "No short-circuit — every check is always applied and always reported — and no "
        "verdict: the checklist section is {checklist_version, n_cells, n_met, run_checks, cells}, "
        "index-aligned with summary.cells (each cells[i] is {cell_id, params, met, checks}). A "
        "cell's `met` is the conjunction of its own five checks AND all three run-level checks, so "
        "an unmet run-level check leaves every cell unmet and a caller reading cells[i].met gets "
        "the complete answer without ANDing sections itself. It fails closed and never crashes: an "
        "unreadable cells panel leaves evidence_complete unmet and grades no cell (n_cells 0, "
        "n_met 0, cells []), a malformed cell entry leaves its own cell_evidence unmet while its "
        "siblings grade, and every read is strict — NaN, ±inf and non-integral counts refuse, a "
        "count being an integer or a float holding one, never a string"
    ),
    "claim": (
        "stated once, in metric_roles.claim: exit 0 is not a verdict, and a cell's `met` is a "
        "checklist with NO significance claim and NO positive-expected-return certification. What "
        "the checklist does not price — selection among cells, search across runs — is "
        "metric_roles.scope_boundary"
    ),
    "evidence_basis": (
        "FULL SAMPLE, uniformly: every cell is graded on its own rows over the whole index "
        "(evidence_basis == 'full_sample', verified as a drift detector). There is no "
        "holdout, no embargo, no tail and no split — so there is nothing to shop and nothing to "
        "reserve, and equally no out-of-sample confirmation to claim. The engine measures every "
        "declared cell and reports each one; it does not select, rank, or crown a winner"
    ),
    "thresholds": (
        "canonical-as-floor: every threshold constructs only at its default or STRICTER (exit 3 "
        "thresholds_invalid otherwise), so a cell reported as met always means "
        "at-least-canonical rigor and the party being graded cannot bend the checklist it is "
        "graded by. Four thresholds, no optional ones: min_n, min_n_nonoverlap, max_concentration, "
        "max_cells — the two floors (defaults 30 and 8) only rise, the two ceilings (0.6 and 64) "
        "only fall. A declared grid above 64 refuses at DSL validation (exit 3), before any data "
        "is read, whatever max_cells is. The SEIKAN_* environment namespace is owned: a variable "
        "naming no threshold refuses the run, in any letter case"
    ),
    "run_checks": {
        "evidence_complete": (
            "statistics_version matches this build and evidence_basis == full_sample (a "
            "summary from another estimator revision refuses ungraded rather than being graded "
            "by the wrong rubric); targets is a non-empty list of STRINGS; the outcome stamp "
            "(the measurement algebra every reported number is denominated in) is the explicit "
            "{series, kind} dict the runner always stamps, a non-empty string series and a kind "
            "in {pct, log, diff} — a null or partial stamp refuses as "
            "drifted input; the target_mode stamp is 'conjunction' or 'basket' — "
            "it SELECTS the rubric every cross-target read is graded under, so a missing or "
            "garbage stamp refuses fail-closed, and a basket stamp over fewer than two targets "
            "or a diff outcome refuses as drifted input, as does a conjunction stamp beside "
            "benchmark 'cross_mean', which only a basket may declare — a restamped basket "
            "(validation refuses all three upstream; the checklist re-refuses, never trusts); "
            "n_cells_declared and n_bars are countable and >= 1; the sources "
            "panel is string-keyed and covers the target set EXACTLY; and cells is a list "
            "holding EXACTLY n_cells_declared entries, no two naming the same params (values "
            "compared as the checklist reads numbers: 1, 1.0 and '1' are one value) — every "
            "declared combo × horizon on the record once, non-firing ones included, because a "
            "report missing declared cells (or holding one twice in another's place) has dropped "
            "cells from the search burden it declares. NaN/±inf/non-integral reads refuse"
        ),
        "source_coverage": (
            "fail-closed availability contract over the RAW decision inputs, run-level because "
            "it is combo-independent: per target sources.n_missing == 0 — every leaf the entry "
            "tree reads (Field/External/DaysSince, and native:<feed> for a feed a native node "
            "reads on its own clock) available on every bar of the evaluated interval from its "
            "own first_available on — with sources.n_bars == summary.n_bars, "
            "every per-source count in 0..n_bars, and the union no larger than the sum of parts. "
            "This is the layer the per-cell three-valued decision_coverage ledger structurally "
            "cannot see: a hole every completion of which decides the node the same way (an "
            "operand absorbed by a decisive sibling — Kleene F and U = F leaves the root DEFINED — "
            "or a first_true hole whose completions re-converge before they disagree on any fire, "
            "e.g. one on a cooldown bar other than the cooldown's last) and a hole inside a "
            "windowed transform's warmup, which only delays its first value, both leave no "
            "undefined bar while data is missing. A NaN computed INSIDE the expression (log of a "
            "non-positive value, x/0) is no raw leaf's: absorbed, it moves no decision; inside a "
            "warmup, it only delays the first value — ledgered nowhere either way. A source that "
            "merely STARTS LATE is warmup, not a hole — its first_available is reported as "
            "evidence — but warmup requires a start to exist: a null first_available, an input "
            "that never became available at all, refuses, and a start is the first bar the input "
            "was available on, a timezone-naive ISO-8601 timestamp within [index_start, "
            "index_end]. An external feed is read as aligned onto the bars, so ordinary sparse "
            "timestamping (a weekly feed on daily bars) is available on every bar after its first "
            "print. Unconditional, with no threshold"
        ),
        "search_cap": (
            "n_cells_declared (the DECLARED grid — non-firing combos cannot shrink it) is "
            "countable, non-negative and <= max_cells. The only multiplicity input this checklist "
            "carries: cells are graded independently and no cross-cell correction is taken, so "
            "the cap bounds how wide a search one run may declare and the caller prices its own "
            "selection against the stamped number"
        ),
    },
    "cell_checks": {
        "cell_evidence": (
            "the cell entry is a dict with a dict params (its identity — the axes plus the "
            "horizon, always present, a countable horizon >= 1); by_target, outcome_coverage "
            "and decision_coverage are "
            "string-keyed and cover the target set EXACTLY (a silently dropped target leaves "
            "this check unmet rather than escaping notice by absence); every count is countable "
            "and non-negative; the "
            "ledger arithmetic holds per target (sum(exit_reasons) == n_attempted, n_closed == "
            "exit_reasons.horizon, and the next-open geometry — a firing enters at the next bar's "
            "open and closes horizon bars later: n_attempted <= n_bars − 1, n_closed <= max(0, "
            "n_bars − 1 − horizon), exit_reasons.open <= min(horizon, n_bars − 1)); and the panels "
            "RECONCILE — by_target.n == outcome_coverage.n_closed (held to the same closed "
            "ceiling), n_nonoverlap <= n, n_nonoverlap <= max(0, (n_bars − 2) // horizon) (the "
            "greedy count's windows sit horizon bars apart), concentration.top_share_abs >= k/n "
            "for k = max(1, ceil(n/20)) (the largest k of n observations carry at least k/n of the "
            "mass), worst_ret <= mean_ret <= best_ret for a numeric mean_ret (a mean is its pool's "
            "exact sum over its count, rounded once), episode_stats.n == the per-target total, "
            "episode_stats.n_episodes a count in 0..n (0 iff n == 0) and at most max(0, (n_bars − "
            "2) // horizon) and sum(by_target.n_nonoverlap) (each episode opens with a window "
            "disjoint from every other episode's), episode_stats.max_episode_share_abs >= "
            "largest_episode_share_abs and >= 1/n_episodes (== 1 with one episode), "
            "decision_coverage.n_bars == summary.n_bars. Basket cells additionally carry the "
            "pooled dict their rubric grades, reconciling with the member panels (pooled.n == the "
            "per-target total, pooled.n_nonoverlap <= pooled.n, pooled.n_nonoverlap <= max(0, "
            "(n_bars − 2) // horizon), max(by_target.n_nonoverlap) <= pooled.n_nonoverlap <= "
            "sum(by_target.n_nonoverlap) (greedy earliest-start on equal windows is the largest "
            "disjoint set), episode_stats.n_episodes <= pooled.n_nonoverlap, pooled.n <= "
            "len(targets) × max(0, n_bars − 1 − horizon) (each member fires at most once per bar), "
            "pooled.concentration.top_share_abs >= k/pooled.n, pooled.worst_ret <= pooled.mean_ret "
            "<= pooled.best_ret, pooled.mean_ret its populated members' by_target.mean_ret "
            "weighted by their n, to within their rounding (the pool's rows are theirs, so its "
            "exact mean is theirs weighted by their counts — ulp/2 of its largest |ret| wider "
            "under cross_mean, whose pooled mean is the rows' exact excess sum), and a "
            "max_member_share_abs that is a share is the largest of member_share.by_target's "
            "shares, string-keyed over the targets exactly, each in [0, 1], summing to 1 within "
            "rounding (2**-50) "
            "and 0 on a member with no |return| mass (by_target.n == 0, or worst_ret == best_ret "
            "== 0: every row 0; a zero mean alone is not massless — opposite rows cancel in it)); "
            "a pooled key on a conjunction cell REFUSES as a restamped basket (the runner writes "
            "pooled only in basket mode), and a missing target_mode stamp refuses. An internally "
            "impossible summary is drifted input, not something to grade"
        ),
        "outcome_coverage": (
            "fail-closed missingness contract: per target, exit_reasons.no_outcome == 0 and "
            "exit_reasons.no_benchmark == 0 — a data hole that deletes outcomes can hide adverse "
            "results, and missing-at-random is never assumed. exit_reasons.open is ALLOWED at "
            "any count the next-open geometry admits (cell_evidence holds it there): with no "
            "holdout there is no embargo and no tail, so a forward window "
            "running past the last bar is structural end-of-data right-censoring, not a data "
            "hole. A window that closes within the data and reads a NaN leg is never 'open' — it "
            "classifies as no_outcome/no_benchmark upstream and refuses here; one running past "
            "the last bar is 'open' even on a NaN entry price, as no outcome of it was ever "
            "measurable for a hole to delete"
        ),
        "decision_coverage": (
            "fail-closed DECISION-side contract, the twin of outcome_coverage: per target "
            "n_undefined == 0 (no post-warmup undefined decision bar — init & ~defined under "
            "the engine's three-valued evaluation) and n_undefined <= n_bars. The outcome ledger "
            "only accounts for bars that FIRED, so a missing input that suppresses a firing "
            "leaves no trace there; without this check, deleting the inputs under adverse "
            "firings would improve a cell unseen. The raw inputs underneath are graded once, "
            "run-level, by source_coverage. Both coverage checks, like source_coverage, stay "
            "PER-TARGET in BOTH modes: a hole in one basket member corrupts every member's "
            "cross-sectional reads. Unconditional, with no threshold"
        ),
        "support": (
            "the SAME sealed floors under the rubric target_mode selects: n >= "
            "min_n AND n_nonoverlap >= min_n_nonoverlap AND mean_ret > 0. "
            "Conjunction — "
            "per target over the cell's own full-sample rows, the weakest target decides "
            "(targets are one joint claim). Basket — the members form ONE evidence pool: "
            "the pooled block clears the floors and no member is examined alone, so a thin "
            "member does not sink a basket cell; a basket cell without a usable pooled panel "
            "carries no gradable support and is unmet. A missing target_mode stamp refuses. "
            "Evidence floors, deliberately NOT an inferential claim — no check reads a t-statistic "
            "or p-value, because the rotation rot_p and the overlap-HAC t are known "
            "anti-conservative and stay evidence-only"
        ),
        "concentration": (
            "one universal ceiling (max_concentration), dispatched by target_mode. "
            "Conjunction: every target's concentration.top_share_abs AND the cell's "
            "episode_stats.max_episode_share_abs (the largest merged cross-target "
            "episode's mass) — a one-episode edge refuses. Basket: "
            "pooled.concentration.top_share_abs REPLACES the per-target layer, the "
            "episode ceiling stays ('not one crisis'), and "
            "pooled.member_share.max_member_share_abs joins them ('not one name' — the "
            "one-name-basket detector; a missing member-mass decomposition refuses). A missing "
            "target_mode stamp refuses; a diff-outcome multi-target run refuses the "
            "cross-target mass read as incommensurable, and so does a missing, null, or "
            "unreadable outcome stamp. A null share — an empty, massless or overflowed pool's — "
            "leaves the check unmet, never met on 0.0"
        ),
    },
    "evidence_only": (
        "listed once, in metric_roles.evidence_only: every field no check reads, with the reads "
        "cell_evidence makes of an evidence field only to reconcile; metric_roles.caveats and the "
        "rationale below say why each stays evidence"
    ),
    # The prose rationale behind the compact ``metric_roles`` map (which the run report and
    # ``seikan schema`` both stamp identically). It lives HERE, under its own key, so
    # ``metric_roles`` itself is never a dict in one command and a list-of-prose in another.
    "metric_roles_rationale": METRIC_ROLES_DOC,
}

#: The codes describe how far the RUN got, never how the evidence looked: a completed run is exit
#: 0 whatever its cells report, and 2/3/4 mean the run could not produce a report at all.
#: ``EXIT_REQUEST`` (3) is "invalid request": an argparse usage error, an invalid thesis DSL or
#: threshold set, or an unusable nominated output path.
EXIT_OK: Final = 0
EXIT_DATA: Final = 2
EXIT_REQUEST: Final = 3
EXIT_INTERNAL: Final = 4

#: What each exit code MEANS, keyed by the code.
EXIT_CODES: dict[str, JsonValue] = {
    str(EXIT_OK): (
        "the command completed. For `run`: every nominated output was written and stdout stayed "
        "empty (the report, when one was nominated, is complete; per-cell results are inside "
        "checklist.cells; the exit code is NOT a verdict and says nothing about any cell). The "
        "silence "
        "belongs to `run`, whose outputs are files — `hash`, `check-data`, `describe` and "
        "`schema` emit their own document on stdout at this same code"
    ),
    str(EXIT_DATA): "input data failed strict validation (see data_report)",
    str(EXIT_REQUEST): (
        "invalid request — an argparse usage error (including a run that nominates no output), an "
        "unreadable or invalid thesis (a path naming no readable file, bytes that are not strict "
        "UTF-8 JSON, a document the DSL refuses) or threshold set, or an unusable nominated "
        "output path: one that is empty, unwritable, named by two flags at once, or names one of "
        "the run's own inputs — the thesis file or a bound CSV (usage / dsl_invalid / "
        "thresholds_invalid envelope)"
    ),
    str(EXIT_INTERNAL): "internal error",
}

#: The ``--observations-out`` CSV contract, column by column (nothing on stdout on success — the
#: file is the whole output; errors still emit the JSON envelope).
OBSERVATIONS_CSV: dict[str, JsonValue] = {
    "command": (
        "seikan run <thesis.json> --observations-out <out.csv> (always overwrites; silent on "
        "success)"
    ),
    "rows": (
        "one per recorded OBSERVATION — firing bar × target × declared horizon, the WHOLE grid "
        "in one file (regroup on the leading param columns + target; there is no cell_id "
        "column). Censored observations ride along flagged by is_censored/exit_reason and are "
        "excluded "
        "from every statistic. A firing on the FINAL bar opens no observation and has NO row "
        "here — it rides --firings-out"
    ),
    "columns": {
        "<swept axes>": (
            "one leading column per swept ENTRY axis, in summary.params order; absent when "
            "nothing is swept"
        ),
        "horizon": (
            "the cell's declared measurement horizon h — ALWAYS present, right after the swept "
            "axes and before target, so a row names its window whether or not the horizon was "
            "swept; with the swept axes it is the row's cell identity"
        ),
        "target": "the target the row belongs to (conjunction member or basket member)",
        "entry_time": (
            "ISO-8601 timestamp of the next-open ENTRY bar t+1 — the firing bar is t; see join"
        ),
        "exit_time": (
            "ISO-8601 timestamp of the exit bar (clamped to the final bar when censored)"
        ),
        "firing_bar": (
            "the FIRING bar's integer position on the joined index — the firings CSV's row "
            "position, the join key (never timestamps: see join)"
        ),
        "entry_px": (
            "the measured value at the entry (the target's open, or the outcome feed's value)"
        ),
        "exit_px": "the measured value at the exit bar; empty when censored",
        "ret": (
            "the signed forward outcome over [t+1, t+1+h], denominated per summary.outcome "
            "(excess when benchmarked, direction-signed); empty on censored rows"
        ),
        "ret_raw": (
            "the signed RAW outcome leg over the same window — equals ret when no benchmark is "
            "declared; ret == ret_raw - ret_bench per row under market, and to the bench leg's "
            "one rounding under cross_mean (ret is the member's exact deviation from the bar's "
            "mean); empty on censored rows"
        ),
        "ret_bench": (
            "the signed benchmark leg the excess subtraction consumed (the market series' "
            "same-window return, or the bar's basket mean under cross_mean); empty when "
            "unbenchmarked or censored"
        ),
        "pre_ret": (
            "RAW drift INTO the entry over the same h-bar window, sign-aligned — negative means "
            "the series moved AGAINST the observation's direction; the leakage canary"
        ),
        "mae": (
            "worst interim adverse mark over the full H/L of [entry, entry+h-1] plus the exit "
            "price, RAW path (never benchmark-adjusted), <= 0; empty when censored"
        ),
        "mfe": (
            "best interim favorable mark over the same window, RAW path (never "
            "benchmark-adjusted), >= 0; empty when censored. A MARK, not an attainable exit — "
            "this engine has no exit rule"
        ),
        "bars_to_positive": (
            "first forward bar the measured path is back >= entry; empty if never, or censored"
        ),
        "bars_to_trough": "bars from entry to the MAE extremum; empty when censored",
        "exit_reason": (
            "horizon (closed) | open (end-of-data right-censoring — structural, the checklist "
            "allows it) | no_outcome / no_benchmark (in-bounds data holes — the checklist "
            "refuses them)"
        ),
        "is_censored": (
            "True iff censored (any non-horizon exit_reason); censored rows carry no statistics"
        ),
        "<features>": (
            "one trailing column per feature snapshot, taken at the FIRING bar "
            "(defaults: ret_5, ret_20, vol_14); empty where the feature's series has not "
            "initialized on that bar"
        ),
    },
    "join": (
        "join to --firings-out ON firing_bar == that file's row position (the 0-based bar "
        "index of the joined index), NEVER on timestamps — that file is indexed by the firing bar "
        "t and entry_time is the entry, bar t+1, so a timestamp join is off by one bar. There are "
        "no epoch-ns entry_ts/exit_ts twins; the ISO times are the record, and an int64 nanosecond "
        "count silently rounds in an IEEE-754 reader"
    ),
    "derived_views": (
        "cells[*].episode_ledger (and episode_stats) are DETERMINISTIC, DERIVABLE functions of "
        "this "
        "CSV — which is why there is no --episodes-out flag: take one cell's rows (regroup on "
        "the leading swept-axis columns; the horizon is a cell axis like any other), keep the "
        "CLOSED ones (is_censored false), and greedily merge overlapping half-open "
        "[entry_time, exit_time) windows ACROSS targets — the SAME frozen overlap merge "
        "episode_stats runs, over rows ordered by (entry_time, target). An episode's mean_ret "
        "averages its rows' ret, save under a cross_mean basket, whose report reads each bar's "
        "rows at their EXACT excess sum: there the rows of a FULL bar (a firing_bar on which "
        "every member in summary.targets has a closed row in the cell) enter at 0.0 each — "
        "their excesses sum to exactly 0, which their rounded ret values miss by residue — so "
        "zero those rows before averaging; any other bar's exact sum needs the legs of members "
        "with no row here, so its rows' ret matches the report to rounding. share_abs stays on "
        "every row's own |ret|: the episode's EXACT |ret| mass over the cell's, the quotient "
        "rounded once (sum the |ret| values as exact rationals — fractions.Fraction — and round "
        "the quotient; a quotient of two math.fsum sums sits an ulp off on most pools), and "
        "omitted_share_abs is the omitted episodes' combined mass over the cell's. "
        "That reproduces the in-report ledger — exactly outside cross_mean, and under it "
        "wherever an episode's bars are all full — including past its cap: the report's episodes "
        "list truncates "
        "VISIBLY at `cap` episodes (n_omitted / omitted_share_abs conserve the mass), while this "
        "CSV never truncates — rebuild the ledger from here when you need the episodes past "
        "the cap"
    ),
}

#: The ``--root-series-out`` CSV contract (nothing on stdout on success — the file is the whole
#: output; errors still emit the JSON envelope).
ROOT_SERIES_CSV: dict[str, JsonValue] = {
    "command": (
        "seikan run <thesis.json> --root-series-out <out.csv> (always overwrites; silent on "
        "success)"
    ),
    "rows": "one per bar of the joined index; ISO-8601 'datetime' index column",
    "value_columns": (
        "one per deduplicated root series node — every Series operand of a threshold condition "
        "except bare constants, scalarized per param combo and rendered as an expression, e.g. "
        "percentile(iv30,80); '@<target>' suffix when several targets; '#N' suffix on a name "
        "collision, names compared as the strict reader compares headers (stripped, "
        "case-insensitive — targets 'A' and 'a' are one header to it), so the file re-reads "
        "(only the 'datetime' index name is reserved in this namespace)"
    ),
    "no_firing_flags": (
        "this CSV carries NO 0/1 firing-flag columns — it is the per-bar DECISION INPUT view, the "
        "evidence a caller reads to see why a bar did or did not fire. A bar that fired becomes a "
        "row of the --observations-out CSV instead, in observation shape; the 0/1 flags themselves "
        "ride "
        "the --firings-out CSV, which is also the one output carrying a firing on the FINAL "
        "bar (it opens no observation, so nothing in observation shape can represent it). "
        "Nominate all three flags and every view is on disk: decision inputs, observations, and "
        "the raw firing mask"
    ),
    "warmup": "transform warmup bars are empty fields (NaN)",
    "roundtrip": (
        "re-reads as a series-shaped strict CSV, unless a value column is entirely NaN (a window "
        "longer than the data) or the thesis has no root series at all (every threshold operand a "
        "bare constant, leaving a datetime-only CSV) — the strict reader refuses both"
    ),
}

#: The ``--firings-out`` CSV contract (nothing on stdout on success — the file is the whole
#: output; errors still emit the JSON envelope). The DECISION-side twin of ``ROOT_SERIES_CSV``:
#: that file says what the entry tree SAW on each bar, this one says what it DECIDED.
FIRINGS_CSV: dict[str, JsonValue] = {
    "command": (
        "seikan run <thesis.json> --firings-out <out.csv> (always overwrites; silent on success)"
    ),
    "rows": "one per bar of the joined index; ISO-8601 'datetime' index column",
    "flag_columns": (
        "one 0/1 INTEGER column per (param combo × target), in combo-iteration × target order: "
        "'firing' for a thesis with no swept entry axis, else 'firing[axis=value,...]' naming the "
        "combo, with an '@<target>' suffix only when several targets run. These names are "
        "canonical — one column per declared combo × target and no two combos are equal — and "
        "unique save in CASE: the strict reader compares headers case-insensitively, so of "
        "targets 'A' and 'a' the second takes a '#N' suffix ('firing@a#2'), as a colliding "
        "root-series label does"
    ),
    "relation_to_observations": (
        "bit-identical to the firing mask the event study measures at (both read "
        "vectorize.firing_mask), "
        "but the two files are ONE-TO-MANY, not row-for-row: one flagged bar × target opens one "
        "--observations-out row PER DECLARED HORIZON, so a horizon sweep multiplies the "
        "observations "
        "rows "
        "against a firing mask that does not change shape. EXCEPTION: a firing on the FINAL bar "
        "has no next open to enter at — it opens no observation, has no observations row at any "
        "horizon and is counted in no outcome_coverage ledger (only the rotation nulls, which "
        "rotate a member's COMPLETE mask, still see it — so a basket's pooled rot_p / "
        "rot_n_null can move for a member with no row; see "
        "checklist_contract.metric_roles_rationale.caveats.rot_p). "
        "This file is where that firing "
        "appears, and it is what answers 'is my thesis firing NOW?'. Join the two files as "
        "observations_csv.join says, never on the timestamp. (The bar-for-bar twin is the "
        "--root-series-out CSV, which carries the identical index.) Note also that a root-series "
        "column may legally be named 'firing' (an external feed the caller named that), so a "
        "same-named column ACROSS the two files is a different thing — a value there, a 0/1 "
        "decision here"
    ),
    "roundtrip": (
        "always re-reads as a series-shaped strict CSV: integer 0/1 throughout, no NaN (the "
        "firing mask is defined on every bar — warmup and undefined bars are simply 0), and "
        "at least ONE value column whatever it is named, since a thesis declares at least one "
        "combo and at least one target (see flag_columns for the naming — a multi-target run has "
        "no column called plain 'firing' at all). The two degenerate shapes that can defeat the "
        "root-series CSV — an all-NaN value column, a datetime-only frame — cannot arise here"
    ),
}

#: The role map stamped into every ``seikan describe`` document (and emitted identically by
#: ``seikan schema``): exactly what the document claims — pure data profiling, nothing more —
#: with one honest sentence per number a reader is likely to over-trust, so a market-context
#: figure never quietly hardens into a thesis. The field-by-field dictionary is
#: ``DESCRIBE_FIELDS`` (schema-side only, the ``REPORT_FIELDS`` split).
DESCRIBE_ROLES: dict[str, JsonValue] = {
    "claim": (
        "pure data profiling: `describe` states what the FILES contain — levels, changes, "
        "dispersion, range position, missingness — and MEASURES NOTHING. It runs no entry "
        "condition, opens no observation, grades no checklist and supports no thesis: nothing "
        "it emits says a series is attractive or stretched in any sense beyond its own "
        "trailing range, and no field is a recommendation of any kind. Exit 0 means every "
        "file was admitted; exit 2 means at least one was refused — the document is still "
        "emitted, with a stub profile per refused file and check-data's own data_report "
        "naming why"
    ),
    "caveats": {
        "percentile_rank": (
            "position within the trailing window's OWN range — NOT valuation: a trending "
            "series sits at its extreme by construction, so 1.0 (the window high) or 1/N (its "
            "low) reads 'at the window extreme', never 'over- or under-priced'"
        ),
        "dispersion": (
            "ddof=1 std of 1-bar changes, PER BAR and never annualized — any sqrt-time "
            "scaling is the caller's assumption about a cadence this engine does not "
            "interpret"
        ),
        "volume": (
            "last_to_mean is a plain ratio and carries NO 'unusual' flag — what counts as "
            "elevated is the caller's judgment, not a property of the file"
        ),
        "drawdown": (
            "measured from the highest bar THIS FILE contains (runup from its lowest) — "
            "extend or trim the file and the number moves; a property of the file's extent, "
            "not of the instrument"
        ),
        "windows": (
            "BARS, never days — bar_spacing states the clock ({min,median,max}_seconds "
            "between consecutive bars), and translating '21 bars' into calendar language is "
            "the caller's act"
        ),
    },
    "scope_boundary": (
        "`describe` is a pure observer of FILES the way `run` is of THESES: it profiles the "
        "bytes it was handed as of their last bar, refuses what fails the strict contract, "
        "and never repairs, ranks, selects or forecasts. Nothing it emits clears any "
        "checklist or supports any thesis; a figure quoted from it should name the file and "
        "be dated to index_end. The moment a question pairs today's description with what "
        "FOLLOWED — position paired with subsequent returns — it is a thesis, and a thesis "
        "is measured by `seikan run` or it is not measured at all"
    ),
}

#: The ``describe`` document's field dictionary — the output-side reference for the profiling
#: subcommand, exactly as ``REPORT_FIELDS`` is for ``run``. Emitted by ``seikan schema`` only;
#: the describe document itself stays lean and carries the compact ``DESCRIBE_ROLES`` above.
DESCRIBE_FIELDS: dict[str, JsonValue] = {
    "document": {
        "command": (
            "seikan describe <files...> [--shape {ohlcv,series}] [--windows N,N,...] "
            "[--pretty] — one JSON document on stdout"
        ),
        "layers": (
            "seikan_version -> report_schema_version -> command -> data_report -> profiles "
            "-> describe_roles, in this FIXED order"
        ),
        "exit_codes": (
            "0 every file admitted / 2 any file refused (the document is STILL emitted — "
            "refused files carry stub profiles) / 3 usage (bad --windows, no files) / 4 "
            "internal. check-data parity: data_report is byte-equal to what `seikan "
            "check-data` would emit over the same files and --shape, because it comes from "
            "the same strict read"
        ),
        "order": (
            "profiles[i] describes the i-th file of the ARGUMENT LIST — argument order, "
            "never sorted; data_report.files aligns with it"
        ),
        "windows": (
            "one comma-separated list of BAR counts, default 1,5,21,63,126,252, at most 16, "
            "emitted in the GIVEN order under every windowed block; windows are bars, never "
            "days (bar_spacing states the clock)"
        ),
        "bounded_output": (
            "no per-bar array ever rides the document — its size is independent of n_bars; "
            "the per-bar views belong to the files themselves"
        ),
    },
    "profile": {
        "path / sha256 / ok": (
            "the file, its raw-byte digest (the same identity data_report carries), and "
            "whether it was admitted. A refused file's whole profile is the stub {path, "
            "sha256, ok: false, reason} with reason = the data_report error codes — nothing "
            "about a refused file is ever invented"
        ),
        "shape": "'ohlcv' | 'series', as detected — --shape only refuses, never converts",
        "n_bars / index_start / index_end": (
            "geometry and extent, in the run summary's vocabulary"
        ),
        "bar_spacing": (
            "{min,median,max}_seconds between consecutive bars — the run summary's own "
            "clock-geometry stamp, null below two bars"
        ),
        "last_bar": (
            "{timestamp, values: {column: value | null}} — the final row VERBATIM, every "
            "column, NaN as null and never back-filled"
        ),
        "series": (
            "the per-column profile blocks {changes, dispersion, range_position, "
            "full_sample, missingness}. An OHLCV file profiles `close` only (the full bar "
            "rides last_bar); a series-shaped file profiles EVERY value column, in file "
            "order — describe profiles the FILE, so it never asks which column you meant "
            "and has no column flag at all. Choosing the column a RUN reads is the "
            "invocation's act, and it has its own spelling there: `seikan run --column "
            "KEY=COL`"
        ),
        "volume": (
            "OHLCV files with a volume column only, else null: {last, windows: {N: {mean, "
            "last_to_mean, reason, ratio_reason}}} — the last volume, the trailing mean per "
            "window, and their plain ratio (refused with ratio_reason when the mean is not "
            "positive); the mean is the window's exact sum over its count, rounded once, so "
            "last_to_mean is never x/inf; no 'unusual' flag exists"
        ),
    },
    "blocks": {
        "changes[N]": (
            "{diff, pct, log, reason, ratio_reason} — the N-bar change of the last level "
            "against the level N bars earlier. diff whenever both endpoints are finite; "
            "pct/log ONLY when both are strictly positive (the positivity "
            "rule — ratio algebras through zero mint garbage, so they refuse with "
            "ratio_reason 'non_positive_endpoint' while diff lives). pct = (last - base)/base, "
            "the difference over its base (the run's own pct algebra, one rule: a rise and the "
            "equal fall off one base cancel exactly); log = ln(last/base) is "
            "scale-safe — finite for EVERY positive pair, 1e200 -> 1e-200 included — and signed, "
            "ln(a/b) being -ln(b/a) bit for bit (the run's own log algebra, one rule); a pct "
            "whose ratio leaves the double range has no "
            "number to be and refuses alone, ratio_reason 'not_representable', while log and "
            "diff live. A NaN endpoint refuses "
            "as 'endpoint_missing' and is NEVER repaired by skipping to the previous finite "
            "value; endpoints of opposite sign farther apart than the double range leave diff "
            "no number to be, and the block refuses whole as 'not_representable'. All three "
            "algebras ride with domain-nulls because choosing one would be "
            "the engine deciding what a series IS"
        ),
        "dispersion[N]": (
            "{diff, pct, log, reason, ratio_reason} — ddof=1 std of the N trailing 1-bar "
            "changes (the same N+1 trailing levels changes[N] reads), one per algebra under "
            "the same domain guards (a pct std refuses as 'not_representable' only where a "
            "1-bar ratio leaves the double range: every std is computed scale-safe, squared "
            "deviations past the range rescaled by a power of two rather than refused; N equal "
            "changes read exactly 0.0 and changes that vary never do), PER BAR and never "
            "annualized. N=1 holds a single change and cannot carry a ddof=1 std "
            "(insufficient_bars); a hole in the window is a change with a missing endpoint "
            "(endpoint_missing), never skipped; a diff std with no double to be (a 1-bar change, "
            "or the std itself, past the double range) refuses the block whole as "
            "'not_representable'"
        ),
        "range_position[N]": (
            "{high: {value, timestamp}, low: {value, timestamp}, from_high: {diff, pct}, "
            "from_low: {diff, pct}, percentile_rank, reason, ratio_reason} — trailing "
            "extremes over EXACTLY the last N bars: a shorter file refuses as "
            "insufficient_bars (the window is never silently shortened), a hole inside "
            "the window refuses as endpoint_missing (the extremum could be hiding in it), and "
            "a distance from an extremum past the double range (a window spanning both signs "
            "more than ~1.8e308 apart) as not_representable — every refusal nulls the whole "
            "block. "
            "Ties resolve to the MOST RECENT bar (the bars_since_extremum rule). "
            "from_*.pct = (last - extremum)/extremum under the changes[N] pct guards (ratio_reason "
            "'non_positive_endpoint' / 'not_representable', the diff twins always riding). "
            "percentile_rank is the right-continuous empirical CDF of the last level within "
            "the window — the share of window levels <= it, in (0, 1]"
        ),
        "full_sample": (
            "{high, low, drawdown_diff, drawdown_pct, runup_diff, runup_pct, reason, "
            "ratio_reason} — whole-file extremes over the OBSERVED (finite) levels, "
            "most-recent tie rule, with the missingness block beside them stating the "
            "holes; drawdown_pct = (last - high)/high and runup_pct = (last - low)/low (diff twins "
            "beside them; the pct reads under the changes[N] pct guards), both against the "
            "ACTUAL last level — a NaN last level refuses "
            "them (endpoint_missing) rather than substituting the previous finite value, and "
            "a distance past the double range refuses them as not_representable; the "
            "extremes stay either way"
        ),
        "missingness": (
            "{n_missing, n_interior_missing, first_valid, last_valid} — pure counts and the "
            "valid extent (n_interior_missing counts the holes between first_valid and "
            "last_valid); threshold-flavored warnings stay in the loader's data_report"
        ),
        "reasons": (
            "refusals are EXPLICIT and PRESENT, never omitted: every windowed block carries "
            "its entry for every requested window, with reason in {insufficient_bars, "
            "endpoint_missing, not_representable} when the block refuses whole, and "
            "ratio_reason in {non_positive_endpoint, not_representable} when only a ratio read "
            "refuses while diff lives — on a block that did not refuse whole diff is NEVER "
            "null, the extremes, percentile_rank and a volume mean are finite, and a null ratio "
            "read ALWAYS carries its ratio_reason"
        ),
    },
}
