# Reconstruct the study protocol

The [ISSRE research paper](https://doi.org/10.5445/IR/1000195694) asks what
a repair system can recover **after its usual attempts have failed**. A fair
reconstruction starts with the same cases, backend and model for both passes.
If you only need to verify published counts, [read the archived results](replication.md)
directly.

## What ran

Each of the 15 main settings pairs one repair backend with one Qwen3.5 model.
The original suite has 1,828 Python cases per setting.

| Benchmark | Cases | Label in the logs |
| --- | ---: | --- |
| ConDefects | 1,267 | `condefects` |
| DebugBench | 328 | `debugbench` |
| HumanEvalPack | 164 | `humanevalpack` |
| Hand-crafted | 69 | Missing or empty source is grouped as `hand_crafted` |

| Paper label | Baseline condition |
| --- | --- |
| Simple | `base_repair` |
| CoT | `cot_repair` |
| INTERVENOR | `intervenor` |
| LambdaRLM | `lambda_rlm` |
| TraceCoder | `tracecoder` |

The paper reports a Threadripper 9970X workstation with an RTX PRO 6000
(96 GB VRAM), containerized model serving and benchmark execution, local
llama.cpp inference, six-bit weights and reasoning mode disabled. The logs
identify the models as `Qwen3.5-4B-UD-Q6_K_XL`, `Qwen3.5-9B-UD-Q6_K_XL`
and `Qwen3.5-35B-A3B-UD-Q6_K_XL`. Some model names include the `.gguf`
extension. These names alone cannot identify exact weight files or server builds.

## How to pair the passes

1. **Establish the baseline.** Run each backend on the whole suite, with at
   most two repair attempts per case. The initial test run exposes the failure.
   It consumes no repair attempt.
2. **Freeze the residual set.** Collect every case without a recorded success
   after the baseline pass. Match on benchmark and case ID. Each backend and
   model leaves its own set, so keep each list with its originating run.
3. **Run the additional pass.** Use the same backend and model with
   `layered_adaptive_llm` on that set. Give it up to two new repair attempts.
   Start the online policies fresh for each run. Keep the case order and
   decision history. Learning from earlier cases makes order relevant.
4. **Report both costs.** Compare recovery and tokens on matching residual
   cases. For the cost of the entire procedure, add the first pass on the
   full suite and the additional pass on residual cases. Keep transport
   failures visible in the denominator.

The archive has one result file per pass and one helper and one budget event
file per adaptive run. The [registry](https://github.com/NicolasSchuler/tracegate/blob/main/analysis/reproduce.py)
lists the exact run IDs. It resolves differences in spelling and capitalization
across runs. Joining policy events by line number can pair unrelated decisions.
Use the run, case and attempt identifiers.

## Settings recorded in April 2026

These values come from `run_metadata.patcher_config` in the released runs.
They describe this study. For the current implementation, consult the
[adaptive policy reference](ADAPTIVE_POLICY_QUICK_REFERENCE.md).

The baseline has both policies off. In the additional pass, both policies
use LinUCB with L2 regularization of 1.0 and decay of 0.95. The helper has
50 warm-up decisions and the budget policy has 20. The adaptive pass allows
one helper call and one budget top-up call. The recorded reveal mode is
`full` and the optional traceback informativeness check is disabled.

| Adaptive parameter | 4B and 9B | 35B |
| --- | --- | --- |
| Helper α / ε | 0.6 / 0.10 | 0.8 / 0.15 |
| Budget α / ε | 0.4 / 0.05 | 0.6 / 0.08 |
| Score bias for search / frame | −1.00 / −0.50 | −0.50 / −0.25 |
| Budget multipliers | 1, 1.1, 1.2, 1.35, 1.5 | 1, 1.1, 1.2, 1.35, 1.5, 1.75, 2 |
| Maximum tier increases per case | 1 | 2 |

Here α scales the exploration bonus and ε controls random exploration.
The budget policy chooses whether to keep the current tier or move up.
A higher limit need not be fully consumed.

To check the settings yourself, run this after [extracting the ZIP](replication.md#extract-the-logs).
It reads only the first result row of each adaptive run.

```bash
python3 - <<'PY'
import json
from pathlib import Path
from analysis.reproduce import MAIN_RUNS

for pair in MAIN_RUNS:
    with Path("analysis/data", pair.adaptive + ".jsonl").open() as stream:
        row = json.loads(next(stream))
    run = row["run_metadata"]
    cfg = run["patcher_config"]
    print(pair.model, pair.backend, run["llmdebug_version"],
          cfg["adaptive_online_alpha"], cfg["adaptive_online_epsilon"],
          cfg["adaptive_budget_policy_tiers"])
PY
```

## What a fresh run can establish

The original baseline logs record `llmdebug` 2.27.0 and Python 3.12.13.
The additional passes record `llmdebug` 3.0.0, with Python 3.12.12 for 4B
and 3.12.13 for the other models. The logs have `deterministic=false`
and no fixed seed. Configuration fingerprints and paths in the records
describe the original environment. The ZIP does not supply a complete set
of matching executable environments.

The [camera-ready source](https://doi.org/10.5281/zenodo.21649732) is
preserved as [tag v0.1](https://github.com/NicolasSchuler/tracegate/tree/06a5eb5be11172d72849d33bcaeb6f7ec422ac8c).
The code has evolved since the experiments. For example, both controllers
now default to decay 1.0, and current templates can enable reasoning.
In addition, the current helper score bias limit is ±0.1. The larger
historical biases in the table cannot be passed directly to today's policy.
Read the [archive notes](archive-notes.md) for changes to how evidence
and test results are recorded. Check the resolved configuration and the
server's actual behavior before interpreting fresh results.

A run with new samples tests whether a pattern persists under the reported
conditions. Report its own residual set, order, model files, backend revisions,
cost and uncertainty. The [warm-started ASE demo](../demo/ase2026/README.md)
and [three-arm hybrid study](baseline_hybrid_study_runbook.md) answer
different questions. To start a new paired run, use the
[experiment guide](new-experiment.md).
