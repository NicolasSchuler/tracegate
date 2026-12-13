# Read the archived results carefully

The [replication guide](replication.md) follows the notebook's counting
rules. The current harness can also audit the older records. These checks
answer two questions. Can we recover the recorded numbers? What do those
numbers establish about a repair?

The observations below concern the **30 main result files** in the
[April 2026 release](https://doi.org/10.5281/zenodo.19678467). They exclude
the policy event files, auxiliary models, ablations and superseded logs.

## Ten successes changed a test file

In the CoT baseline, six 4B and four 9B successes have
`patch_touches_tests=true`. In all ten rows the only listed patch path is
`test_buggy.py`. The historical analysis counts these rows as successes.
They cannot establish a repair to the implementation.

These cases never entered the original residual pool. Subtracting ten from
the baseline would leave their second-pass outcomes unknown. Keep the
historical counts when reproducing the table and state the limitation when
interpreting them. Today's harness applies a
[different test verification policy](analyze-results.md#record-schema-versions).

## Three repeated attempts disagree

The current loader finds **60,420** result rows, including **212**
infrastructure events and **19** repeated attempt rows. That leaves
**60,189** distinct scored attempts. Three repeated attempts disagree
about success. All three are attempt 1, each with a failure followed by
a success in file order.

| File under `analysis/data/` | Case | Lines |
| --- | --- | ---: |
| `qwen35-4b-fd-intervenor-layered-adaptive-llm.jsonl` | `cd_abc353_a_55035442_easy` | 633 and 658 |
| `final-lambda-rlm-9B.jsonl` | `cd_abc229_a_46233112_easy` | 91 and 92 |
| `final-tracecoder-35b.jsonl` | `cd_abc276_a_45247098_easy` | 556 and 558 |

The notebook counts a case once if **any** eligible record reports success.
The current loader ordinarily keeps the later row for an equal-priority
duplicate. Both rules give the same Solved@1 and Solved@2 counts on these
files. The strict loader rejects the conflicts. They do not explain the
[two differences from Table III](replication.md#paper-results).

## What the policy logs tell us

The 15 adaptive runs use result schema 6 and `adaptive_reveal_mode=full`.
At that time the prompt could include a full snapshot in addition to a
lighter action. The recorded action and `materialized` flag tell us
what the helper constructed. They cannot establish that the model saw
only those fields. Inspect the [policy changes](adaptive_online_policy_design.md)
when comparing newer runs.

The current data audit also flags 230 attempts without recorded token usage.
A missing measurement is different from a zero-cost call. Keep the notebook's
original aggregation for comparison with the paper and report measurement
coverage when performing a new cost analysis.

## Check the records yourself

Run `python3 analysis/reproduce.py` to see the file-level notices alongside
the counts. For a closer look, [extract the logs](replication.md#extract-the-logs)
and run the current audit on one pair from the repository root.

```bash
uv run --locked --group dev python -m evals.reanalysis_audit \
  analysis/data/final-cot-repair-4b.jsonl \
  analysis/data/qwen35-4b-fd-cot-repair-layered-adaptive-llm.jsonl \
  --a cot_repair --b layered_adaptive_llm --strict-input
```

Look under `successes_touching_tests_or_config` for the six cases. The
audit's matched comparison uses the cases both arms attempted. For the
published residual denominator, use the [two-pass calculation](replication.md#why-some-reports-say-319).

This optional check reads one pair at a time and shows the diagnostics
for all 15 settings. It uses the audit's default duplicate handling so all
three conflicts are visible in the report. To see the strict rejection,
add `strict_input=True` to `build_report`.

```bash
uv run --locked --group dev python - <<'PY'
from collections import Counter
from analysis.reproduce import MAIN_RUNS
from evals.reanalysis_audit import build_report

totals = Counter()
for pair in MAIN_RUNS:
    report = build_report(
        [f"analysis/data/{run}.jsonl" for run in (pair.baseline, pair.adaptive)],
        condition_a=pair.backend.replace("-", "_"),
        condition_b="layered_adaptive_llm",
        swebench_dirs=[],
    )
    errors = report["input_errors"]
    checks = report["audits"]
    counts = Counter(
        rows=report["records"],
        attempts=report["records_audited"],
        infrastructure=errors["infra_event_rows_seen"],
        duplicates=errors["duplicate_attempt_rows_seen"],
        conflicts=errors["duplicate_attempt_rows_conflicting"],
        test_changes=checks["successes_touching_tests_or_config"]["count"],
        missing_tokens=checks["attempts_without_token_usage"]["count"],
    )
    print(pair.model, pair.backend, dict(counts))
    totals.update(counts)
print(dict(totals))
PY
```

The diagnostics depend on the version of the analysis code. Record your
checkout revision with the [data DOI and paper citation](publications.md).
