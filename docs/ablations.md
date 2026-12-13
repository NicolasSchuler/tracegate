# Check the ablations

How often does the same backend solve different cases on a second run?
What changes when the evidence is fixed? The [ISSRE preprint](https://doi.org/10.5445/IR/1000195694)
examines these questions in Section VII.D. The released results support
several of those checks.

After [verifying the ZIP](replication.md#get-the-data), run this command
from the repository root. It uses Python 3.10 or later and reads the
compressed logs directly.

```bash
python3 analysis/reproduce.py --ablations
```

## Four runs of the same baseline

The four `ablation-intervenor-order-base*.jsonl` files record INTERVENOR
with Qwen3.5-9B on the same **203 cases**. The checker compares case IDs
and benchmarks across runs. The sample matches Table II with 64 ConDefects,
56 DebugBench, 48 HumanEvalPack and 35 hand-crafted cases.

In filename order the baseline solved **168, 167, 162 and 167** cases.
The mean solve rate was **81.8%** with a sample standard deviation of
**1.3 percentage points**.

A stable total can hide changes in which cases pass. To check that, choose
one run as the starting point and another as the comparison. Count the cases
that failed in the first and passed in the second, then divide by 203.
Each of the four runs has three possible comparisons. Across all **12 ordered
pairs**, the mean was **5.7%** with a sample standard deviation of **1.4
percentage points**. This calculation recovers the reported values.

## Fixed evidence on the 203 cases

`ablation-fixed-final.jsonl` covers exactly the same sample. The fixed
variant solved **163 of 203 cases** and spent **2,994,881 tokens**.

The preprint compares this run with five adaptive runs in randomized case
orders. The four baseline records identify their condition as `intervenor`.
They cannot supply the adaptive action histories needed to check the
ordering analysis. The release does not identify a complete set of five
such histories. The checker therefore leaves the reported adaptive mean
and action agreement unverified.

## Fixed and adaptive evidence on the other models

For Gemma and GLM the comparison uses the [Table V](replication.md#table-v-and-the-ablations)
residual sets. The checker pairs each adaptive log with its corresponding
`ablation-gemma-fixed.jsonl` or `ablation-glm-fixed.jsonl` and verifies
that they cover the same cases. It counts successes by case and sums
`attempt_metadata.tokens_total` across the recorded attempts.

| Model | Evidence | Solved | Tokens |
| --- | --- | ---: | ---: |
| Gemma 4 31B | Adaptive | 90 / 323 | 9,348,592 |
| Gemma 4 31B | Fixed | 84 / 323 | 11,158,725 |
| GLM-4.7-Flash | Adaptive | 161 / 780 | 17,128,613 |
| GLM-4.7-Flash | Fixed | 166 / 780 | 20,052,495 |

Adaptive evidence used fewer tokens on both models. It recovered six more
Gemma cases and five fewer GLM cases. The direction of the GLM difference
matters when interpreting the discussion following Table V.

### Which percentage should I report?

Divide the difference in tokens by the cost of the comparison method.

| Question | Gemma | GLM |
| --- | ---: | ---: |
| How much more did fixed evidence cost, relative to adaptive? | 19.36% | 17.07% |
| How much did adaptive evidence save, relative to fixed? | 16.22% | 14.58% |

The preprint quotes 19.4% for Gemma and 14.58% for GLM together. The
first percentage uses the adaptive total as its denominator. The second
uses the fixed total. For a comparison across models, use a single row
of the table and specify which cost you used as the denominator.

[Return to the main results](replication.md#paper-results) ·
[Inspect the archived records](archive-notes.md)
