# Follow one repair

A program reads a row of heights. It should print the **position** of the
first height greater than the first one, counting from 1. For the input
below, the first taller entry is 5.

```text
4
3 2 5 2
```

The [failing program](https://github.com/NicolasSchuler/tracegate/blob/main/evals/cases/cd_abc353_a_55035442_easy/buggy.py)
includes this loop.

```python
height = l[0]
for i in range(N):
    if height < l[i]:
        print(i)
        # The program exits here.
```

The loop finds the right entry. Python gives it index `2`, which is what
the program prints. The [test](https://github.com/NicolasSchuler/tracegate/blob/main/evals/cases/cd_abc353_a_55035442_easy/test_buggy.py)
expects `3`. This is a useful failure to inspect because you can understand
the symptom before looking at any policy decision.

## What changed between attempts?

The INTERVENOR baseline with Qwen3.5-9B left this ConDefects case unresolved
after two attempts. It became one of 507 inputs to the additional pass.

![First adaptive attempt, crash frame and locals, tests fail. Second attempt, a wider snapshot, tests pass. Both attempts keep the same budget multiplier.](assets/attempts.svg)

| Adaptive attempt | Action selected and executed | Budget | Reported tokens | Outcome |
| --- | --- | --- | ---: | --- |
| 1 | `frame_locals_lite` | ×1.0 | 38,940 | Tests still failing |
| 2 | `snapshot_full_lite` | ×1.0 | 14,243 | Tests pass |

The helper policy first chose the crash frame and local values. On the next
attempt it chose a view spanning several frames. Both actions were
`materialized`, meaning the harness actually constructed the requested
evidence. The records do not include the full prompt, so the action name
alone cannot tell us [every field the backend saw](archive-notes.md#what-the-policy-logs-tell-us).
The budget policy chose `keep_budget` twice. The budget sets
a limit, so actual token use can differ between attempts.

This trace shows which decisions preceded a passing test. It cannot tell
us whether repeating the first action would also have worked.

## Inspect the original records

After [extracting the logs](replication.md#extract-the-logs), run this
command from the repository root. The inspector uses the recorded events
and makes no model calls.

```bash
python3 demo/ase2026/inspect_run.py \
  --results-dir analysis/data \
  --run-id final-intervenor-adaptive-repair-9b \
  --case cd_abc353_a_55035442_easy \
  --attempt 2 --preview-lines 0
```

Under **Selected Attempt**, look for these fields.

```text
success:         True
note:            success
helper:          snapshot_full_lite -> snapshot_full_lite / materialized
budget:          keep_budget x1.0
tokens:          14243
```

The inspector lists `[missing]` for local artifacts such as `prompt.txt`,
`snapshot.json` and `patch.diff`. The ZIP provides results and policy
events. Those local files belong to a live run. In particular, the passing
test does not tell us the exact patch that the model wrote.

To see the baseline and both adaptive attempts side by side, read the matching
result rows directly.

```bash
python3 - <<'PY'
import json
from pathlib import Path

for run in ("final-intervenor-9b", "final-intervenor-adaptive-repair-9b"):
    with Path("analysis/data", run + ".jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["case_id"] == "cd_abc353_a_55035442_easy":
                print(run, row["attempt"], row["success"], row["note"])
PY
```

[Check all 507 residual cases](replication.md#check-the-counts) or
[run the ten-case ASE demonstration](../demo/ase2026/README.md) to
record new prompts, patches and test output.
