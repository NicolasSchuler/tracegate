# Run the ASE demonstration

[Watch the screencast](https://youtu.be/Gcr6A7tVBis) ·
[Archived recording](https://doi.org/10.5281/zenodo.22826462) ·
[ASE tool paper](https://doi.org/10.1145/3832783.3834596)

The demonstration follows **ten selected failures** from INTERVENOR with
Qwen3.5-9B. It initializes the two policies from earlier decisions so you
can inspect evidence selection, the generated patch and the test result
in a short run.

For a tour without Docker or inference, [follow one recorded repair](../../docs/worked-example.md).
To check the research paper's aggregate results, [use the archive](../../docs/replication.md).
The demo uses a selected sample and previously learned state. Its success
rate cannot estimate the study's recovery rate.

## Before you start

Work from the repository root with uv, Docker and a local OpenAI-compatible
server. The [experiment guide](../../docs/new-experiment.md#prepare-the-environment)
covers the Docker setup. The wrapper builds a baseline image that includes
INTERVENOR. Check that the server lists `Qwen3.5-9B-UD-Q6_K_XL`, or set
`OPENAI_MODEL` to the model you actually serve.

```bash
uv sync --locked --group dev
curl -fsS http://127.0.0.1:12000/v1/models
```

[Download and verify data.zip](../../docs/replication.md#get-the-data).
If you only need the demo, extract these two files.

```bash
unzip -n analysis/data.zip \
  'data/final-intervenor-adaptive-repair-9b.adaptive_policy.jsonl' \
  'data/final-intervenor-adaptive-repair-9b.adaptive_budget_policy.jsonl' \
  -d analysis
```

The notebook needs the [full inventory](../../docs/replication.md#extract-the-logs).
The demo can start with just the two logs.

## Run the ten cases

The foreground command below lets you watch the local dashboard. The runner
keeps working directories and records full prompts and evidence by default.
Use only inputs you are comfortable sending to the configured endpoint.
Review artifacts before sharing them.

```bash
RUN_ID="ase-demo-$(date +%Y%m%dT%H%M%S)"
RUN_ID="$RUN_ID" demo/ase2026/run_demo.sh
```

The [runner](https://github.com/NicolasSchuler/tracegate/blob/main/demo/ase2026/run_demo.sh)
builds initial policy states from **808 helper** and **862 budget** events.
On this checkout, `case_label_features_dropped` means the bootstrap removed
case-label features from the older records. It can still initialize the policy.
The script reuses these initial state files on subsequent runs.

For this demo, warm-up decisions and both exploration probabilities are
zero. The policies stay active with one worker and at most two attempts per
case. The model can produce different patches on another run.

| To change the run | Set before the command |
| --- | --- |
| Use plain logs | `ENABLE_TUI=0` |
| Serve a different model or port | `OPENAI_MODEL` and `OPENAI_BASE_URL` |
| Rebuild the Docker image | `LLMDEBUG_EVAL_BUILD=1` |
| Use a provisioned local INTERVENOR environment | `RUNNER=local` |
| Change policy history | Set `SOURCE_RUN_PREFIX` or both `ONLINE_EVENTS` and `BUDGET_EVENTS`, then `REBUILD_WARMUP=1` |
| Change exploration | `HELPER_EPSILON` and `BUDGET_EPSILON` |

If you want to keep the previous initial states when switching histories,
point `ONLINE_INIT_STATE` and `BUDGET_INIT_STATE` to new paths.

## Inspect the outcome

```bash
demo/ase2026/inspect_run.sh "$RUN_ID"
uv run --locked python demo/ase2026/summarize_demo.py --run-id "$RUN_ID"
```

The inspector prefers a passing attempt with materialized evidence. You can
also select an ID from the [ten cases](https://github.com/NicolasSchuler/tracegate/blob/main/demo/ase2026/cases.txt)
and an attempt number that appears in your timeline.

```bash
demo/ase2026/inspect_run.sh "$RUN_ID" cd_abc353_a_55035442_easy 2
```

1. Read the timeline and compare the selected action with the executed one.
2. Open `evals/artifacts/<run-id>/contexts/<case-id>/layered_adaptive_llm/attempt_*/`.
   Compare `snapshot.json` with `evidence.json` and `prompt.txt` to see what
   was captured and what reached the backend.
3. When a patch was produced, read `patch.diff` and the test outcome in
   `pytest_after_combined.txt`. An early exit can leave some artifacts absent.
4. Match the attempt to the results and both policy logs under `evals/results/`.
   The final policy states are under `evals/artifacts/policies/`.

For the differences between this demonstration and the original evaluation,
see the [study protocol](../../docs/study-protocol.md).
