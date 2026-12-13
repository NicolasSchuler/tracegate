# Analyze evaluation results

For a baseline followed by an additional pass on failures, start with the
[two-pass summary](new-experiment.md#compare-the-runs). For the published
study, use the [archived analysis](replication.md) and
[archive diagnostics](archive-notes.md). The comparisons below
require their own case sets and measurement assumptions.

## Summarize a run

```bash
just eval-summary <run_id>

# Equivalent direct CLI:
uv run python -m evals.eval_summary <run_id>
```

This summary command reads `evals/results/<run_id>.jsonl` and enforces strict
schema validation (`schema_version=7`; `schema_version=6` and legacy
`schema_version=5` records are still accepted).

```bash
uv run python -m evals.analyze_results evals/results/*.jsonl --out evals/results/summary.json

# Optional: tighten/relax DR support requirements while keeping IPS/SNIPS unchanged.
uv run python -m evals.analyze_results \
  evals/results/*.jsonl \
  --adaptive-ope-min-action-support 2 \
  --adaptive-ope-propensity-floor 0.005 \
  --out evals/results/summary.json
```

`evals.analyze_results` now enforces strict schema validation for current
`schema_version=7` records and still accepts `schema_version=6` and legacy
`schema_version=5` outputs (the pre-xxhash digest format). Older harness versions remain
unsupported and should be regenerated with the current harness before analysis.

## Record schema versions

- **Schema 7** includes changes to evidence handling and scoring from October 2026.
  Baselines no longer receive case descriptions or labels
  (`patch_meta.case_info_policy = "neutral_v1"`, ATT-02/BAS-07); success is judged against
  the pristine test surface and pytest's JUnit counts, so patches that edit tests or add
  `conftest.py` hooks no longer count (ATT-01); the patch verifier runs for every condition by
  default (ATT-14); `--force-patch-attempt` defaults to off and a forced marker recovery stays
  `patch_apply_failed` (ATT-07); `patch_apply_mode` distinguishes strict from relaxed patch
  application (ATT-10); adaptive evidence follows the policy: no fallback or seed bundle for
  restricted actions, and the full snapshot only when the action grants it (ATT-03, ATT-04,
  ATT-06; new `seed_bundle_chars`, `evidence_chars_by_type`, `adaptive_snapshot_requested`,
  `stage_b_snapshot_in_prompt`); runs with both adaptive conditions train separate budget
  controllers with derived seeds (POL-05, POL-23); baseline rows with
  `baseline_supported=False` are excluded from that baseline's rates and paired tests (BAS-01).
  A unit that raises writes a terminal `unit_runtime_error` failure record (ATT-08); a retry-gate
  block is a non-scored `infra_event` and the attempt is retried once (ATT-05). A completion
  cut off at `max_tokens` is recorded as `note="truncated_response"` (patcher error
  `truncated_response`) instead of being repaired into a patch or recorded as
  `no_patch_proposed` (LLM-02), and model diffs are taken from fenced and unfenced sections in
  response order with reasoning stripped, the last diff per file winning (LLM-01, LLM-04). Run
  metadata records
  `llmdebug_snapshot_schema_version`, the debug-session schema the pytest plugin wrote for
  snapshot-based conditions, and the settings fingerprint includes it, so resuming a run
  across a snapshot-format change counts as settings drift.
  Later changes to schema 7 also affect parsing and configuration.
  Diff extraction keeps hunk lines after consecutive blank context lines, does not absorb trailing
  prose bullets (including lowercase ones) as diff lines, and a `/dev/null` creation or deletion
  keeps a real top-level `a/`/`b/` directory when a `diff --git` header declares it (LLM-03,
  LLM-07, LLM-23). Truncation is terminal wherever it is detectable: a length-limited answer
  without content, a truncated reasoning-only answer, and truncated Stage-A `request_context` /
  `compact_context` answers all record `truncated_response`, and no recovery call follows
  (LLM-02). Edit payloads with CRLF replacements keep single carriage returns, fuzzy block
  recovery is skipped above 4,000 characters (LLM-09, LLM-12), a `Retry-After` is honoured above
  the backoff cap (`transport_retry_stop_reason`, LLM-22), and patch cleanup keeps `.orig`/`.rej`
  files the diff itself names (ATT-16).
  `evidence_chars_by_type` counts the evidence as delivered (deduplicated across the seed bundle
  and Stage-A requests, filtered to the new items on a delta retry, and scaled by what survived
  compaction and the prompt budget), and `adaptive_snapshot_included` /
  `stage_b_snapshot_in_prompt` are derived from the final prompt sections. A restricted helper
  action whose request list is emptied keeps `context_protocol = "staged"` and receives no
  monolithic project-file context (ATT-03). Native records carry a `patch_meta.case_information`
  manifest (`prompt_files`, `test_source_exposure`, with a new `"none"` value) like the baselines'
  (BAS-07).
  Attempt usage includes every served LLM call: TEP equilibrium re-plans, transport-recovery
  replays and the full-TEP learning pass, which `timing_breakdown.tep_learning_llm_sec` reports as
  part of `llm_total_sec`; the attempt's wall clock closes after it. A retry-gate block's paid
  work is carried into the next scored row (`retry_gate_carried_llm_call_count`,
  `retry_gate_carried_tokens_total`). `token_usage_available` may be true when the patch call
  reported no usage; `token_usage_partial` and `token_usage_missing_segments` then mark the
  unknown segment. A terminal `unit_runtime_error` is numbered after the last scored attempt, so a
  unit that crashes after an infra event stays in the denominator (ATT-05, ATT-08, POL-02).
  Adaptive policy (Phase 3): `policy_defaults_version: 2` defaults (per-arm decay 1.0, random
  greedy tie-breaking, widened feature family); escalation is charged only its incremental cost
  (POL-08); the delayed rescue bonus requires the helper's evidence to survive into the successful
  prompt (POL-11); BwK pacing penalizes scores by `λ·ĉ_k/target` (POL-04); TEP acceptance is a
  paired critic comparison and unparsed critiques are excluded (POL-17); Thompson draws are keyed
  per decision (POL-05). Decision-model runs (`--adaptive-decision-model-role`) carry
  `adaptive_online_dm_*` attempt fields and helper-event schema v5's `decision_model` block; with
  `--adaptive-reveal-mode full` the default `--adaptive-lite-snapshot-mode replace` makes the lite
  snapshot sections replace the full snapshot in the patch prompt; shadow-mode helper rows carry
  behaviour propensity 1.0 (analysis corrects older shadow rows at read time).
  Baseline runs report the effective generation values in `patch_meta.baseline_generation`,
  including baseline-specific overrides (`overrides`);
  `patch_meta.baseline_repo_state.tree_patch_sha256` also covers untracked upstream file contents;
  one wall-clock deadline bounds every blocking adapter step (`error="deadline_exceeded"` for
  INTERVENOR, λ-RLM and RLM); TraceCoder prompts keep the full test source and the retry context;
  and `--seed` affects baseline sampling only together with `--deterministic` (BAS-02, BAS-03,
  BAS-04, BAS-07, BAS-08, BAS-11, BAS-14, BAS-19).
  Run metadata and its fingerprints distinguish v7 configurations whose behaviour differs even
  when every CLI flag matches: `patcher_config` records `policy_defaults_version`,
  `evidence_policy_revision`, `attempt_accounting_version`, `retry_gate_max_consecutive_blocks`,
  `oracle_policy` (the effective test-oracle policy: version, pristine test-surface restoration,
  JUnit-counted verdict and the test-surface rule sets), `llmdebug_snapshot_schema_version`
  (resolved from the executor that runs pytest; `container:<image>` for an unmounted container),
  and, for baseline runs, the resolved generation contract (`baseline_generation`,
  `baseline_api_timeout_sec`, `baseline_process_timeout_sec`, `baseline_max_iterations`,
  `baseline_extra`). With a decision model, `patcher_config.adaptive_decision_model_serving`
  records the model id, revision, device, dtype, quantization and context limit the sidecar
  served. Resuming a results file whose records use an older `schema_version` is refused.
  Later review fixes extend this list.
- **6**: xxh3_128 prompt/evidence hash fields.
- **5**: legacy digest fields; still readable.
Current runs may also contain non-scoring telemetry rows with
`record_type="infra_event"` and `note="infra_transport_failure"`. These stay in the main
results JSONL for outage diagnostics, but resume logic, selection tools, and analysis ignore
them for attempt counting, terminal-row choice, and success-rate computation. Baseline-backed
infra interruptions also carry `infra_resume_eligible=true` plus normalized
`infra_failure_kind` / `infra_source` metadata so the unit can be resumed fairly instead of
counting as an ordinary failed attempt.
Runtime accounting now records canonical per-attempt wall-clock time as
`attempt_wall_clock_sec` (non-negative number) in each JSONL row. The analyzer
prefers this field when present across all attempts for a case-condition unit and
falls back to legacy cumulative/before/after duration fields for backward compatibility.
When resumed runs append duplicate attempt rows for the same
`(run_id, case_id, condition, attempt)`, every reader resolves them through the one
resolver in `evals/case_outcome.py` (`resolve_duplicate_attempt`): a real outcome beats a
resume-eligible `unit_runtime_error` row, and otherwise **last-write-wins**. Input
diagnostics report `duplicate_attempt_rows_seen`, `duplicate_attempt_rows_resolved` and
`duplicate_attempt_rows_conflicting` — equal-priority rows that disagree about `success`,
where no recorded field says which superseded the other. Those are warned about and
`--strict-input` rejects them.
Input diagnostics also list `record_schema_versions`, every schema version the analysis
read. Older records stay readable, but `analyze_results`, `eval_summary`,
`report_run_metrics` and `baselines.compare_results` all warn when one cohort mixes
versions, and all four now report `records_schema_invalid` so a schema-invalid row cannot
shrink the cohort silently.
For adaptive OPE, DR reward models are fit separately per
`*_feature_scaling_profile`; mixed-profile buckets still report IPS/SNIPS on the pooled
samples and now expose the contributing `feature_scaling_profiles` in the summary.
Adaptive OPE now also reports the analysis-only propensity floor used for IPS/SNIPS/DR,
the raw/trimmed minimum propensities, trimmed-sample counts, and the maximum resulting
importance weight.
Adaptive reward telemetry now uses `helper_credit_v2` / `budget_credit_v2` scopes while
remaining backward-compatible with legacy `*_local_v1` runs during analysis. Attempt
records also expose `adaptive_progress_score`, per-component
`adaptive_progress_component_*` fields, parsed pytest failure totals, pipeline-stage
labels/ordinals, and helper delayed-credit resolution metadata such as
`adaptive_online_reward_delayed_rescue_bonus` and
`adaptive_online_reward_credit_horizon_attempts`.
Aggregate adaptive summaries now include reward-distribution diagnostics
(`*_reward_std`, `*_reward_min`, `*_reward_p50`, `*_reward_p90`, `*_reward_max`)
for both the online and budget policies.
For adaptive budget policy, `increase_budget` now means “move to a broader control
profile,” not only “raise propose time.” Applied tiers can also widen OpenAI
`max_tokens`, helper-call allowance, Stage-A request/char budgets, retry-history
budget, compaction allowance, and, on the highest OpenAI tier, `response_mode`.
Attempts record the selected/applied/default control dicts via
`adaptive_budget_*_control_values`, per-control change flags, partial-override
telemetry, and flat `adaptive_budget_effective_*` values.

The analyzer reports:
- overall metrics,
- per-category metrics,
- per-difficulty metrics,
- per-snapshot-dependency metrics,
- per-bug-source metrics,
- per-contamination-risk metrics,
- explicit `uplift_success_rate = layered_adaptive_llm - base_repair`,
- `uplift_structured_vs_snapshot`,
- `uplift_structured_vs_traceback`,
- pairwise condition uplift matrix (`pairwise_uplifts`) across all discovered conditions,
- `retry_gate_block_rate`,
- prompt-size metrics including `mean_prompt_chars_stage_b` and per-condition means,
- retry/evidence packaging telemetry (`retry_prompt_mode`, evidence-ID counts, prompt-budget fields),
- attempt-efficiency telemetry (`mean_attempts_budget`, `mean_attempt_ratio_when_successful`,
  `solve_on_attempt_distribution`, `mean_attempts_when_failed` where failed
  cases now use observed executed attempts rather than configured budget),
- token telemetry (`mean_tokens_prompt`, `mean_tokens_completion`, `mean_tokens_total`,
  `mean_tokens_reasoning`, `mean_tokens_per_attempt`, `mean_reasoning_tokens_per_attempt`,
  `mean_llm_calls_per_case`, plus `reasoning_token_covered_cases` /
  `reasoning_token_coverage_rate` for covered-only reasoning-token reporting),
- baseline-only telemetry for external baseline conditions (`ldb`,
  `intervenor`, `tracecoder`, `lambda_rlm`, `rlm`) including timing/flow/feedback
  summaries; sparse
  baseline rates are reported over covered cases with explicit coverage counts,
  and external baseline token/call means can understate true cost when provider
  usage is missing. This is especially relevant for timeout-backed TraceCoder rows:
  if the adapter times out before a parseable CSV usage report is written, the
  terminal row is recorded with missing usage and aggregate token means become a
  lower bound rather than a full accounting,
- adaptive helper telemetry (`helper_invocation_case_rate`, `helper_success_when_invoked`,
  `helper_rescue_rate`, `helper_need_more_true_rate`, budget/saturation guard rates),
- adaptive online-policy telemetry (`adaptive_online_decisions`,
  `adaptive_online_selected_invoke_rate`, `adaptive_online_applied_invoke_rate`,
  per-action selected/applied/behavior count dictionaries,
  `adaptive_online_update_rate`, `adaptive_online_mean_reward`,
  `adaptive_online_mean_propensity`, `adaptive_online_mean_progress_score`,
  delayed-rescue bonus counts/means, and dominant `adaptive_online_progress_reason_counts`),
- adaptive budget-policy telemetry (`adaptive_budget_mean_reward`,
  `adaptive_budget_mean_propensity`, `adaptive_budget_mean_progress_score`,
  request-budget-exceeded rates, per-control change rates, partial-override rates,
  and mean effective control values),
- adaptive off-policy estimators (`adaptive_online_ope`, `adaptive_budget_ope`) with
  IPS/SNIPS/DR targets and effective sample size diagnostics,
- analyzer reproducibility metadata (`analysis_config.adaptive_ope_min_action_support`),
- retry-history telemetry (`mean_retry_history_chars`, `mean_retry_history_turns`,
  `retry_history_budget_applied_rate`, `retry_history_truncation_rate`).

Export online-policy logs to a flat training dataset:

```bash
uv run python -m evals.export_policy_dataset \
  --events "evals/results/*.adaptive_policy.jsonl" \
  --output-csv evals/results/adaptive_policy_dataset.csv
```

`evals.export_policy_dataset` enforces strict adaptive policy event schema validation: helper
events must be `schema_version` 4 or 5 and budget events 4. Older artifacts are intentionally
unsupported and should be regenerated with the current harness before CSV export. Version 5
helper events add decision-model columns (`dm_role`, `dm_status`, `dm_top_action`,
`dm_top_prob`, `dm_margin`, `dm_entropy`, `dm_atomic_action`, `dm_traceback_sufficient`,
`dm_fix_confidence`, `dm_latency_ms`, `dm_prior_beta`, ... plus `dm_p_<action>` and
`dm_missing_<option>`); events without a decision-model block leave them empty.

When rows carry decision-model advice, `analyze_results` OPE also reports
`decision_model_greedy`, `decision_model_stochastic` and `decision_model_atomic` targets (the
atomic target re-applies the `evidence_atomic_v1` thresholds to logged aux answers when the run
used another profile), and `shadow_corrected_samples` counts old shadow-mode rows whose behavior
propensity was corrected to 1.0 at read time. Those per-sample targets additionally report the
behavior support of their probability mass (`behavior_supported_target_mass`,
`unsupported_target_mass`, `unsupported_mass_samples`, `deterministic_behavior_samples`,
`estimates_identifiable`) and set `support_warning="unsupported_target_mass"` when target mass
sits on actions the behavior policy never could have taken; see
[policy design](adaptive_online_policy_design.md). Bootstrap intervals are suppressed for estimators
without behavior support (`ope_ci.ips`/`ope_ci.snips` are `null` rather than `[0, 0]`).

## Offline decision-model probe

`python -m evals.decision_model.probe` measures how well the decision model judges our failures
without any repair-model budget. For each case it runs the failing test once with snapshot
capture, builds the attempt-1 decision state exactly like the live harness (redacted, no case
metadata), queries the sidecar, and scores the diagnostic answers against the `case.json`
labels, next to the heuristic pregate on the same cases:

```bash
uv run python -m evals.decision_model.probe --executor local --split dev --jobs 4 --report
uv run python -m evals.decision_model.probe --executor local --dry-run --limit 20 --report  # no sidecar
```

- Cases are split deterministically by case family (the id without `_easy|_medium|_hard`):
  about 1 in 5 families is `test`. Tune profile wording and thresholds on `dev` only.
- `--rename-option-keys` checks option-order bias by renaming the action option ids on the wire.
- The default executor follows `--executor` (default `testcontainers`), so pass
  `--executor local` for local runs, as with `validate_cases`.
- Output: one JSONL record per case under `evals/artifacts/decision_model_probe/` plus a JSON
  report (AUROC against `snapshot_dependency`, Spearman of `fix_confidence` vs difficulty,
  action mix per category, calibration bins, latency).

By default (`--patch-verifier-scope all`), every condition runs the same pre-apply patch
verifier, so it can't favour one condition family (ATT-14, D7); `adaptive_only` restricts it to
the adaptive conditions and is reported as an ablation. Low-relevance patches are rejected
before apply with note
`patch_verifier_rejected` and corresponding
`patch_verifier_*` telemetry in `attempt_metadata` / `patch_meta`. When the rejected patch is
still substantive, adaptive runs now make one cheap same-attempt verifier-repair proposal before
giving up. The recovery result is logged via additive `patch_verifier_recovery_*` fields without
changing the record schema.

## Statistical analysis

Use `--stats` for paired comparisons on matched cases. Keep this analysis
separate from the cumulative result of an extra pass on failures.

```bash
uv run python -m evals.analyze_results evals/results/*.jsonl --stats --out evals/results/summary.json

# Evaluate structured packaging directly against traceback-only:
uv run python -m evals.analyze_results \
  evals/results/*.jsonl \
  --stats \
  --stats-pair-a base_repair \
  --stats-pair-b layered_adaptive_llm
```

The `--stats` flag adds:
- **McNemar's test**: Exact paired binary significance test (binomial on the discordant pairs at any sample size).
- **Cohen's h**: Effect size for proportions (small >= 0.2, medium >= 0.5, large >= 0.8).
- **Bootstrap CI**: 95% percentile interval for uplift via paired bootstrap (10k resamples), seeded with `--bootstrap-seed` (default 42) and recorded in `analysis_config`.
- **Holm-Bonferroni**: Multiple comparison correction for per-category p-values.
- **Power report** gives a post-hoc calculation under the model assumptions.
- **Pairwise condition matrix**: always reports pairwise A/B summaries for all conditions in the input.

For multi-run (k>1) analysis, use `--aggregation`. The case is the unit: each case gives one
paired observation, and the default `per_run` refuses input with several runs of a case
instead of counting them as independent pairs (STA-02).

```bash
# Majority vote: case succeeds if >50% of runs succeed; an exact tie leaves the case out
uv run python -m evals.analyze_results evals/results/*.jsonl --stats --aggregation majority_vote

# Any success: case succeeds if any run succeeds
uv run python -m evals.analyze_results evals/results/*.jsonl --stats --aggregation any_success
```

## Re-analysis audit of existing results

Results written before the 2026-10-04 review fixes can be checked without re-running anything:

```bash
uv run python -m evals.reanalysis_audit evals/results/<run>*.jsonl \
  --a base_repair --b layered_adaptive_llm \
  [--swebench-run-dir evals/swebench_runs/<id>] [--json audit.json] [--strict-input]
```

It prints the headline metrics computed with the corrected analysis next to the same metrics
under the pre-review semantics (unmatched uplift, missing tokens as 0, run-level pairing,
chi-square McNemar, the old power formula, run-level pairwise significance). The corrected
metrics exclude `baseline_supported=False` cases and audit the validated, deduplicated
attempts the headline is computed from; the legacy metrics keep counting every raw row.
Unreadable files, malformed lines, schema-invalid records and conflicting duplicate rows are
reported as a partial-input warning, and `--strict-input` rejects such input instead of
auditing the readable subset. For a pre-fix SWE-Bench run that recorded no `prompt_policy`,
the snapshot-directory status is `unknown_legacy_run` and needs external configuration
evidence rather than counting as a missing snapshot directory. The tool checks for
successes that touched tests or pytest config, whole-file fallbacks and seed bundles on
restricted actions, full-reveal runs with adaptive attempts, policy decay below 1.0, OPE propensity problems,
pre-fix deterministic runs, repeated runs, unmatched case sets, missing token usage, LDB case
counts, retry-gate blocks scored as attempts, forced patches recorded as test failures, record
schema versions, and per SWE-Bench run: `--snapshot-dir`, hints/test IDs in prompts and empty
patches. It only reads the files.

## Paper-ready plain-text report

Use `evals.report_run_metrics` for a narrative, paper-facing summary with
primary endpoint, secondary slices, efficiency, and failure diagnostics:

```bash
uv run python -m evals.report_run_metrics \
  --jsonl "evals/results/*.jsonl" \
  --eval-log results/<run_id>/eval-<run_id>.out
```

Useful report flags:
- `--fixed-budget-token-thresholds 10000,25000,50000`: report fixed-budget
  success rates on matched A/B pairs at explicit total-token thresholds.
- when `tiktoken` is installed via the `evals` extra, report output also
  includes prompt-token estimate coverage/correlation diagnostics and records
  exact token estimates for pre-call prompt size and TOON snapshot savings.
  Without `tiktoken`, these fields degrade to `*_available=false` plus an
  explanatory error string; runs do not fail.

Baseline diagnostics in both `eval_summary` and `report_run_metrics` are now
restricted to the external baseline conditions (`ldb`, `intervenor`,
`tracecoder`, `lambda_rlm`, `rlm`). Coverage-sensitive baseline rates are printed as
covered-case rates with explicit `coverage x/y` counts.

Failure diagnostics metric glossary:
- `http_error_attempts`: attempt-incident counter where
  `patch_meta.error == "http_error"`; retries are included, so this is not a
  terminal failure count by itself.
- `context_overflow_attempts`: subset of attempts where the HTTP response body
  indicates context-size overflow.
- `context_overflow_cases`: case-level count (grouped by `run_id`, `case_id`,
  `condition`) where at least one attempt overflowed.
- `context_overflow_case_successes` / `context_overflow_case_failures`: among
  overflowed cases, whether any attempt eventually succeeded.

## Interpret a comparison

Report the number of cases each condition attempted, how many were matched,
how many pairs disagreed and the uncertainty around the estimated difference.
A small sample with few disagreements can leave a wide range of plausible
effects. Choose the size of a new study using the smallest change you care
about and an estimate of how often the conditions disagree.

Interpret the `snapshot_dependency` groups in light of the
[case suite limits](../evals/README.md#case-suite). A difference within
a group alone cannot isolate the contribution of snapshots.
