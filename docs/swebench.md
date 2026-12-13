# Evaluate on SWE-bench

Use these workflows for repository-level tasks. They are separate from the
[Python suite in the ISSRE study](study-protocol.md). Start in a source
checkout with the [local and Docker setup](local_docker_eval_runbook.md).

## SWE-bench Lite

The Lite integration in `evals/swebench/` uses a local generation step
followed by Docker scoring.

1. Generate paired predictions for `baseline` and `llmdebug`. The runner
   stores the output in `evals/swebench_runs/<run_id>/`.
2. Run the official SWE-bench evaluator on both sets of predictions.
   The raw outputs appear in `official_eval/`.

```bash
# Generation against a local OpenAI-compatible endpoint
python -m evals.swebench.cli generate-lite \
  --run-id <id> \
  --conditions baseline,llmdebug \
  --snapshot-dir <dir_with_instance_snapshots> \
  --max-instances <n|0> \
  --instance-ids-file <optional> \
  --openai-base-url http://localhost:<port> \
  --openai-model <model_alias> \
  --openai-http2 \
  --openai-async \
  --jobs <workers> \
  --max-request-errors 25 \
  --max-request-error-rate 0.5

# Run-directory validation (writes handoff metadata used by the scoring flow)
python -m evals.swebench.cli prepare-handoff --run-id <id>

# Official scoring on a Docker-capable machine
python -m evals.swebench.cli score-official \
  --run-dir /path/to/evals/swebench_runs/<id> \
  --conditions baseline,llmdebug \
  --workers <n> \
  --cache-level <none|base|env|instance>

# Build a tiny paired scoring subset for smoke checks
python -m evals.swebench.cli prepare-scoring-smoke \
  --run-dir /path/to/evals/swebench_runs/<id> \
  --max-instances 2
```

`--snapshot-dir` is required whenever the `llmdebug` condition is requested: it
holds one `<instance_id>.txt|.md|.json` llmdebug artifact per instance, and
generation fails fast without it. `run_metadata.json` records
`prompt_policy`, `prompt_policy_fingerprint` and `snapshot_coverage` (hits, misses,
missing instance IDs). `--resume` refuses a run whose stored `prompt_policy` differs
from the requested flags (and refuses metadata without a recorded policy), because the
resumed predictions were generated under the stored policy.
Prompts carry only the issue text by default; `--include-hints` (Lite) and
`--include-test-ids` add `hints_text` and the FAIL_TO_PASS/PASS_TO_PASS test IDs,
which are not part of the official task. A request that fails is not saved
as an empty patch: the instance stays missing, `prepare-handoff` refuses the unequal paired
sets, and `--resume` retries it. That covers both a raised error and the transport
outages the patcher reports by *returning* an empty result with a `request_failed` /
`http_error` meta; a deterministic model-side refusal (context limit, reasoning-only answer)
stays an empty prediction.

Local Docker convenience wrapper:

```bash
./scripts/score_swebench_lite_official.sh --run-dir /path/to/evals/swebench_runs/<id>

# Smoke-check official scoring on tiny paired subset
./scripts/smoke_swebench_lite_official.sh --run-dir /path/to/evals/swebench_runs/<id> --max-instances 2
```

Run directory contract:

`evals/swebench_runs/<run_id>/`

- `baseline/predictions.jsonl`
- `llmdebug/predictions.jsonl`
- `<condition>/generation_meta.jsonl`: one line per proposal with `finish_reason`,
  `truncated`, `patcher_error` and `request_error`; on resume the last line for an instance
  describes its prediction
- `instance_ids.txt`
- `run_metadata.json`
- `run_index.json` (written by `prepare-handoff`)
- `COPY_INSTRUCTIONS.txt` (written by `prepare-handoff`)
- `official_eval/` (written during scoring)

Policy notes:

- `baseline` + `llmdebug` are mandatory paired conditions for generation, handoff,
  and scoring (`--conditions` must include both).
- generation fails fast when patch-request errors indicate likely systemic failure
  (all requests failing, absolute error threshold, or high error-rate threshold).
- generation fails fast when the selected SWE-Bench split contains duplicate
  `instance_id` values.

Each prediction row in `predictions.jsonl`:

- `instance_id` (string)
- `model_patch` (string, unified diff)
- `model_name_or_path` (string)

Lite and Pro generation default to `--openai-max-tokens 4096` (it was 2048, which cut off
multi-file patches). A truncated answer yields an empty patch and
`truncated: true` in `generation_meta.jsonl`.

## SWE-bench Pro

The Pro integration supports tasks across Python, JavaScript/TypeScript,
Java, Go, Rust and C++ repositories.

- Dataset: [`ScaleAI/SWE-bench_Pro`](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro) on HuggingFace
- Module: `evals/swebench_pro/`
- Run artifacts: `evals/swebench_pro_runs/<run_id>/`
- Cached assets: `evals/swebench_pro_assets/`

Key differences from SWE-Bench Lite:

| Aspect | Lite | Pro |
|--------|------|-----|
| Language | Python only | Multi-language (Python, JS/TS, Java, Go, Rust, C++) |
| Scoring | `swebench.harness` | Docker-based (`docker run` against pre-built images) |
| Images | Built locally | Pre-built on DockerHub |
| Contamination | Possible (pre-2024 data) | Contamination-free (recent commits) |

Primary CLI:

```bash
# Generation against a local OpenAI-compatible endpoint
python -m evals.swebench_pro.cli generate-pro \
  --run-id <id> \
  --conditions baseline,llmdebug \
  --snapshot-dir <dir_with_instance_snapshots> \
  --max-instances <n|0> \
  --openai-base-url http://localhost:<port> \
  --openai-model <model_alias> \
  --jobs <workers>

# Handoff preparation (validates predictions + writes handoff metadata)
python -m evals.swebench_pro.cli prepare-handoff --run-id <id>

# Docker-based scoring on Docker host
./scripts/score_swebench_pro_official.sh \
  --run-dir /path/to/evals/swebench_pro_runs/<id> \
  --conditions baseline,llmdebug

# Equivalent Python CLI
python -m evals.swebench_pro.cli score-docker \
  --run-dir /path/to/evals/swebench_pro_runs/<id> \
  --conditions baseline,llmdebug \
  --workers <n>

# Build a tiny paired scoring subset for smoke checks
python -m evals.swebench_pro.cli prepare-scoring-smoke \
  --run-dir /path/to/evals/swebench_pro_runs/<id> \
  --max-instances 2

# Fetch run scripts for a given instance
python -m evals.swebench_pro.cli fetch-run-scripts --instance-id <id>
```

Available subcommands:

- `generate-pro` — Produce paired predictions for each condition
- `prepare-handoff` — Validate predictions and write handoff metadata
- `score-docker` — Score predictions using pre-built DockerHub images and fail
  the command when Docker/scorer infrastructure errors occur. It re-validates the paired
  predictions against the run's `instance_ids.txt` when present, so a population reduced
  in both arms (e.g. the same instance failed in both) can't be reported as a complete
  comparison. A container that exits
  non-zero for any reason other than a patch that doesn't apply, a missing `output.json`,
  a wait timeout and an empty `fail_to_pass` list are infrastructure errors.
  A patch that fails the official sequence (`git apply --verbose`,
  then `--reject`, then `patch --fuzz=5`) counts as a model failure. Classification uses
  only *this* execution's receipts: the workspace's `apply_status`, `run_status`,
  `output.json` and logs are deleted before the container starts, `patch_apply_failed`
  needs an `apply_status=failed` receipt (exit code 3 alone can come from a setup
  command), a `run_status` of 126/127 or a signal exit means the test runner never ran,
  and an unreadable or malformed `output.json` is an infrastructure error rather than a
  wrong patch. `docker_eval/<condition>/eval_results_detail.json` keeps `error` and
  `infrastructure_error` per instance and is written before the command fails. Cached
  outputs are reused only for the identical patch (`*_output.patch_sha256`), and
  dataset values are shell-quoted in the container entry script.
- `prepare-scoring-smoke` — Build a tiny paired subset for quick scoring checks
- `fetch-run-scripts` — Retrieve run/test scripts for a specific instance

Quick-start example:

```bash
# 5-instance smoke gate
python -m evals.swebench_pro.cli generate-pro \
  --run-id pro-smoke-$(date +%Y%m%dT%H%M%S) \
  --max-instances 5 \
  --openai-base-url http://localhost:8080 \
  --openai-model qwen3coder30ba3b

# Score results via Docker
python -m evals.swebench_pro.cli score-docker \
  --run-dir evals/swebench_pro_runs/<run_id> \
  --conditions baseline,llmdebug
```

> **Note:** llmdebug snapshot capture relies on the Python `pytest` plugin.
> For non-Python repositories in the Pro benchmark, snapshots are not available
> and the `llmdebug` condition falls back to traceback-only evidence.
