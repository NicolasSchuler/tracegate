# Reproduce the published results

**Start with one number.** In the INTERVENOR run with Qwen3.5-9B, 507 cases
still failed after the baseline pass. The additional pass recovered **161**.
You can check that result with Python and the public data alone.

| What you want to check | What you need |
| --- | --- |
| [One setting or all the counts](#check-the-counts) | Python 3.10+ and the 596 MB ZIP |
| [Individual attempts](worked-example.md) | Two result logs and two policy logs from the ZIP |
| [The plots and policy table](#run-the-notebook) | The extracted logs, uv, Jupyter dependencies and TeX |
| [The original experiment settings](study-protocol.md) | The recorded configuration and the research paper |
| [A new experiment](new-experiment.md) | A model endpoint, test environment and additional compute |

The table and figure numbers here refer to the
[KIT preprint of the ISSRE research paper](https://doi.org/10.5445/IR/1000195694).
For the ASE tool paper, follow the [recorded demonstration](../demo/ase2026/README.md).

## Get the data

Run the commands below from the root of a **current source checkout**.
The [camera-ready release](https://doi.org/10.5281/zenodo.21649732) preserves
the historical code. It predates the ZIP checker and the notebook fix for the
complete release. Record the revision you use alongside the data DOI.

```bash
git clone https://github.com/NicolasSchuler/tracegate.git
cd tracegate
git rev-parse HEAD
```

Download [data.zip from Zenodo](https://zenodo.org/records/19678467)
once. Save it as `analysis/data.zip`. If you already have that file, skip
the download.

```bash
curl -fL --retry 3 https://zenodo.org/records/19678467/files/data.zip \
  -o analysis/data.zip
```

Compare the download with the record's MD5 checksum. On Linux, run
`md5sum analysis/data.zip`. On macOS, run `md5 -q analysis/data.zip`.

```text
20a28e49ac3b593e52dfd934c89e0677
```

The file is **596,195,629 bytes**. If the digest differs, stop and check the
download before continuing. A filename check alone cannot detect altered data.

## Check the counts

These commands read directly from the ZIP. They require no package installation,
model, Docker container or GPU. Pass a different archive path as the first
argument if you keep the download elsewhere.

```bash
python3 analysis/reproduce.py --inventory
python3 analysis/reproduce.py --example
```

The first command checks the 79 JSONL names. The second reads the results for
one pair of runs. Find these lines at the end of the report.

```text
  1321/1828 baseline, 161/507 residual
Residual recovery: 161/507 (31.8%)
```

![Of 1,828 cases, 1,321 passed in the first pass. The additional pass recovered 161 of the 507 remaining cases, leaving 346 unresolved.](assets/two-pass.svg)

Run the full check to read all 15 main settings and the two additional models.

```bash
python3 analysis/reproduce.py
```

Look for `Residual recovery: 2207/10749 (20.5%)` just before Table V.
Across 15 settings there are 27,420 case–setting pairs. Of these, 16,671
passed in the baseline and 10,749 remained. The pooled rate weights settings
by the number of cases remaining. Giving each setting equal weight produces
a different mean, **22.1%**.

The checker also prints notices about **three conflicting attempts** and
**ten baseline successes that touched tests**. The [archive notes](archive-notes.md)
explain how the original analysis handles them and how to inspect each flag.

**What counts as a recovery?** The recorded tests passed in the additional
pass on a case left unresolved by the baseline. This pass has its own budget.
The combined count measures the outcome of spending that additional budget.
It cannot establish an equal-cost advantage or prove semantic correctness.
In particular, the [ConDefects cases](../evals/README.md#case-suite)
use a small set of visible input and output examples.

## Extract the logs

Skip this step if you only need the counts. Allow roughly **5 GB** of
additional disk space for the JSONL files. Use a fresh `analysis/data/`
directory. Keep your own runs in `evals/results/` so the notebook can
detect missing, extra or mixed inputs.

```bash
unzip -n analysis/data.zip 'data/*.jsonl' -d analysis
```

The archive already contains a `data/` directory. The file
`analysis/data/final-intervenor-9b.jsonl` should now exist. The `-n` flag
keeps existing files. If you suspect stale data, repeat the extraction in a
fresh checkout. The notebook reads 60 main-study files and checks the names
of all 19 other files, including the GLM logs.

### Why some reports say 31.9%

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed,
run the harness summary on the extracted logs.

```bash
uv run --locked --group dev python -m evals.eval_two_pass_summary \
  final-intervenor-9b final-intervenor-adaptive-repair-9b \
  --baseline-condition intervenor --results-dir analysis/data
```

| Denominator | Result | Interpretation |
| --- | ---: | --- |
| All baseline failures | 161 / 507 = 31.8% | Recovery across the full residual set |
| Cases with a repair attempt | 161 / 504 = 31.9% | Three cases have only infrastructure events |
| All original cases | 1,482 / 1,828 = 81.1% | Cumulative success after both passes |

The three unattempted cases stay in the full denominator. The remaining
346 cases include those three. [Follow one of the 161 recoveries](worked-example.md)
to see the evidence decisions behind the count.

## Run the notebook

Use the repository's Python 3.13 environment and lockfile. The `analysis` extra
provides the plotting dependencies. The development group adds the kernel and
notebook runner. For the policy table, install `pdflatex` with `standalone`,
`varwidth`, `xcolor`, `array` and `booktabs`. Poppler's `pdftoppm` adds a PNG
preview. The ZIP checker works without these tools.

```bash
uv sync --locked --group dev --extra analysis
mkdir -p build/analysis
uv run --locked --group dev --extra analysis jupyter nbconvert \
  --execute --to notebook analysis/analysis.ipynb \
  --ExecutePreprocessor.timeout=900 \
  --output-dir build/analysis --output replayed.ipynb
```

Open `build/analysis/replayed.ipynb` to inspect the executed copy.
For interactive use, open the
[analysis notebook](https://github.com/NicolasSchuler/tracegate/blob/main/analysis/analysis.ipynb)
with the same environment, restart the kernel and run all cells in order.
The notebook locates the checkout from the working directory. Running it
replaces plots of the same name under `analysis/figures/`.

A complete run produces 15 PDFs including the policy table, its TeX source
and, with Poppler, a PNG preview. Some plots are alternatives. Compare the
values and groupings first. Font rendering, panel layout and labels can
differ from the paper.

## Paper results

### Table III · Repairs by benchmark

Read the four numeric columns of `analysis/reproduce.py` in order.
`Base1` and `Gain1` count successes on attempt 1 in the baseline and
additional pass respectively. `Base2` and `Gain2` count cases with a
success by attempt 2 in each pass. The second pass starts from the cases
still unresolved after **both** baseline attempts. Its attempt numbering
starts over. Never add `Gain1` to `Gain2`.

The [run registry and checker](https://github.com/NicolasSchuler/tracegate/blob/main/analysis/reproduce.py)
pair results by benchmark and case ID and check the residual set. For the
35B LambdaRLM baseline the analysis uses `final-lambda-rlm-35B2.jsonl`.
The earlier `final-lambda-rlm-35B.jsonl` is also in the ZIP.

**Two values differ from Table III on page 8 of the
[KIT preprint](https://publikationen.bibliothek.kit.edu/1000195694/185981060).**
The other 238 of 240 count cells agree. Both the checker and notebook
use the recorded values below.

| Setting | Additional successes | Preprint | Archive |
| --- | --- | ---: | ---: |
| INTERVENOR · 9B · ConDefects | Solved@1 | +131 | +113 |
| Simple · 35B · Hand-crafted | Solved@2 | +2 | +1 |

The [conflicting duplicate records](archive-notes.md#three-repeated-attempts-disagree)
do not account for either discrepancy. The cause remains unknown.

The notebook counts a successful `no_patch_needed` row at attempt zero
toward Solved@2 only. The main runs contain three such baseline successes
and four in the additional pass. A recorded success need not imply a new patch.

### Figures 4 and 5 · Recovery and token use

In `analysis/figures/`, open the following notebook exports.

| Figure | File | What to compare |
| --- | --- | --- |
| 4 | `adaptive_residual_tradeoff_boxplot_pooled_baselines.pdf` | Token change and recovery grouped by benchmark and backend, pooling model sizes |
| 5 | `adaptive_residual_tradeoff_joint_kde.pdf` | The same trade-off by model size, with marginal densities |

For each group, the notebook compares mean tokens per case in the additional
pass with mean baseline tokens **on the same residual cases**. A negative
change means the additional pass used fewer tokens on those cases than
the baseline had spent on them. Both costs still contribute to the total.

### Table IV and Figure 6 · Policy decisions

Open `policy_action_enrichment_table.pdf` for Table IV and
`policy_action_mix_overlay_by_model.pdf` for Figure 6. The notebook
uses the selected actions recorded in the helper and budget event logs.
For each model size, subtract an action's share across all events from its
share among successful events. The difference is in **percentage points**.
For example, the 9B `invoke` row is +2.5. This association alone does
not tell us what would have happened with another action.

### Table V and the ablations

The full ZIP check ends with two additional INTERVENOR settings. These
are separate from the pooled Qwen result.

| Model | Base1 | Gain1 | Base2 | Gain2 |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 31B | 1,450 | +73 | 1,505 | +90 |
| GLM-4.7-Flash | 902 | +127 | 1,048 | +161 |

Run `python3 analysis/reproduce.py --ablations` to check baseline stability
on 203 cases and the fixed-evidence comparisons. The [ablation guide](ablations.md)
explains the two token denominators, the direction of the GLM result
and which randomized reruns remain unverified.

For the historical model and policy settings, see the
[study protocol](study-protocol.md). To generate new results, follow the
[new experiment guide](new-experiment.md).
