# Run a new paired experiment

This example uses INTERVENOR on **five cases** to check the workflow before
you spend time on a full study. It uses today's code and templates. Use the
[archive](replication.md) to check a published result and the
[study protocol](study-protocol.md) to design a comparable experiment.

Run the commands in order in one Bash session at the repository root.
They run in the foreground on a local workstation so you can inspect each
result before starting the next pass. For long runs on a shared server,
queue the individual commands with `pueue add --` and check `pueue status`.

## Prepare the environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
Docker. The first build downloads dependencies. The baseline image also
fetches the [external implementations](../baselines/README.md) and prepares
their environments. Review third-party terms before redistributing any of
those files.

```bash
uv sync --locked --group dev
bash evals/docker/run_eval_docker.sh \
  --run-id "smoke-$(date +%Y%m%dT%H%M%S)" \
  --patcher null --conditions base_repair --max-cases 1 --k 1
```

The null patcher exercises the runner without calling a model. Look for a
result file under `evals/results/`. An unresolved test is expected.

Start a local [OpenAI-compatible endpoint](eval_quickstart.md#1-start-a-local-openai-compatible-endpoint)
and check its model list. Set `MODEL` to the exact ID returned by your server.
For a different server, check the [Docker networking guide](local_docker_eval_runbook.md)
before sending code, prompts or captured values to it.

```bash
ENDPOINT=http://127.0.0.1:12000/v1
curl -fsS "$ENDPOINT/models"
MODEL=Qwen3.5-9B-UD-Q6_K_XL
CONFIG=evals/configs/baseline_intervenor.template.toml
BASE="intervenor-$(date +%Y%m%dT%H%M%S)"
ADAPTIVE="$BASE-adaptive"
```

## Run the baseline

Keep model, backend, concurrency and attempt limits fixed between passes.
For a full study, replace `--max-cases 5` with a frozen `--case-list-file`,
and save the exact list with the results.

```bash
bash evals/docker/run_eval_docker.sh \
  --config "$CONFIG" --baseline intervenor --conditions intervenor \
  --run-id "$BASE" --jobs 1 --k 2 --max-cases 5 \
  --openai-base-url "$ENDPOINT" --openai-model "$MODEL"
```

Check the log for transport errors before interpreting test failures. Then
write the residual case IDs to a file.

```bash
RESIDUAL="evals/results/$BASE.failed.txt"
uv run --locked python -m evals.select_cases \
  --results-jsonl "evals/results/$BASE.jsonl" \
  --condition intervenor --mode failed --out "$RESIDUAL"
wc -l "$RESIDUAL"
```

**If the list is empty, stop here.** There are no cases to recover.
For a larger sample, start again with a fresh run ID. Keep the original
output intact.

## Run the additional pass

Both policies are active. A single worker keeps decisions in sequence.
The model endpoint and case order can still affect outcomes.

```bash
bash evals/docker/run_eval_docker.sh \
  --config "$CONFIG" --baseline intervenor \
  --conditions layered_adaptive_llm --run-id "$ADAPTIVE" \
  --case-list-file "$RESIDUAL" --jobs 1 --k 2 \
  --openai-base-url "$ENDPOINT" --openai-model "$MODEL" \
  --adaptive-max-helper-calls 1 --adaptive-budget-topup-max-calls 1 \
  --adaptive-online-policy-mode on --adaptive-budget-policy-mode on
```

## Compare the runs

```bash
uv run --locked python -m evals.eval_two_pass_summary \
  "$BASE" "$ADAPTIVE" --baseline-condition intervenor
```

Check **Coverage Diagnostics** for missing cases or cases outside the
residual list. Report both attempted and full-pool recovery and the costs of
both passes. Five cases can reveal a broken setup. They cannot establish
a general performance claim.

Keep the following together for each run.

- The Git revision, exact model and serving options, container and backend
  revisions, and resolved configuration.
- The ordered case list, run IDs, seed or absence of one, policy starting
  state, number of workers and attempt limits.
- Both result files and the `.adaptive_policy.jsonl` and
  `.adaptive_budget_policy.jsonl` event logs. Review any prompts, source,
  local values and paths before sharing.

For native backends, fixed-evidence controls or SWE-bench scoring, see the
[configuration catalog](../evals/configs/README.md), [harness reference](../evals/README.md)
and [SWE-bench guide](swebench.md). For new analyses, see the
[reporting guide](analyze-results.md).
