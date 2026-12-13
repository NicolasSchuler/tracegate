<h1 align="center">
  <img src="docs/assets/tracegate.svg" width="345" alt="TraceGate">
</h1>

<p align="center">
  <strong>Which parts of a failure should a repair model see?</strong>
</p>

<p align="center">
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/replication.md">Reproduce results</a> ·
  <a href="https://youtu.be/Gcr6A7tVBis">Watch the demo</a> ·
  <a href="docs/publications.md">Cite TraceGate</a>
</p>

TraceGate captures what a Python program was doing when it failed. A repair
backend might need just the traceback, the value of one variable, or a wider
view of the call stack. TraceGate uses a policy to decide which evidence to
share and how much budget to allow for an attempt. The backend proposes a
patch, and the test result informs the next decision.

<p align="center">
  <picture>
    <source media="(max-width: 560px)" srcset="docs/assets/disclosure-small.svg">
    <img src="docs/assets/disclosure.svg" width="730" alt="TraceGate selects failure evidence and budget. The backend proposes a patch and the harness tests it.">
  </picture>
</p>

This repository accompanies two papers accepted in 2026.

| Paper | Artifact |
| --- | --- |
| [**ASE 2026** · A framework for policy-controlled failure evidence in LLM-assisted program repair](https://doi.org/10.1145/3832783.3834596) | [Ten-case demonstration](demo/ase2026/README.md) |
| [**ISSRE 2026** · Policy-based disclosure of structured crash evidence for LLM-assisted debugging](https://doi.org/10.5445/IR/1000195694) | [Study protocol](docs/study-protocol.md) and [results](docs/replication.md#paper-results) |

## Start with one repair

A program prints `2` where the test expects `3`. The policy selects the
crash frame and local variables on the first attempt. On the second it
selects a wider view, and the tests pass. [Follow the recorded decisions](docs/worked-example.md)
to see the evidence, token counts and outcomes without running a model.

Two parts of the repository support that workflow.

- **`llmdebug`** is the Python package, command-line tool and MCP server.
  You can capture and inspect failures in your own project.
- **[The evaluation harness](evals/README.md)** connects evidence and budget
  policies to repair backends, runs tests and records attempts for analysis.

## Check the research results

Download [`data.zip` from Zenodo](https://zenodo.org/records/19678467)
(596 MB) to `analysis/data.zip` and [verify its checksum](docs/replication.md#get-the-data).
From this checkout, use Python 3.10 or later to inspect the compressed
results. No extraction, GPU or model endpoint is required.

```bash
python3 analysis/reproduce.py --example
```

For INTERVENOR with Qwen3.5-9B, **1,321 of 1,828** cases passed in the
baseline. Of the 507 cases left unresolved, **161** passed in the
additional pass.

```bash
python3 analysis/reproduce.py
```

Across 15 settings, the additional pass recovered **2,207 of 10,749**
remaining case–setting pairs (20.5%). Each setting had its own residual set
and extra repair budget. A passing test is the recorded success criterion.

The [replication guide](docs/replication.md) maps logs to tables and figures
and identifies [two counts that differ from the ISSRE preprint](docs/replication.md#paper-results).
The [archive notes](docs/archive-notes.md) explain conflicting attempts and
ten baseline successes that changed only a test file. For a fresh model run,
use the [paired experiment guide](docs/new-experiment.md).

## Try a snapshot

From a current checkout with [uv](https://docs.astral.sh/uv/getting-started/installation/),
run the offline example. The first invocation installs the locked dependencies.

```bash
uv run --locked --no-dev --extra cli llmdebug quickstart --dir .llmdebug/example
uv run --locked --no-dev --extra cli llmdebug show --dir .llmdebug/example
```

The deliberate `ZeroDivisionError` is the example working. The snapshot shows
`total_latency_ms = 120` and `completed_requests = 0` beside the division.
The example uses a separate directory to preserve your latest failure.

[Capture your own failure](docs/first-snapshot.md) ·
[Connect an MCP client](docs/first-snapshot.md#connect-an-mcp-client) ·
[Read the CLI reference](docs/cli-reference.md)

## Research materials

| Resource | Permanent record |
| --- | --- |
| Camera-ready source | [Zenodo · 10.5281/zenodo.21649732](https://doi.org/10.5281/zenodo.21649732) |
| Results and policy logs | [Zenodo · 10.5281/zenodo.19678467](https://doi.org/10.5281/zenodo.19678467) |
| ASE screencast | [Zenodo · 10.5281/zenodo.22826462](https://doi.org/10.5281/zenodo.22826462) |

The archived source preserves the camera-ready release. The current checkout
includes the ZIP checker and an updated notebook. Record your Git revision
along with the data DOI when reporting a reproduction.

## Credit and reuse

TraceGate is the work of Nicolas Schuler, Balint Mate, Vincenzo Scotti and
Raffaela Mirandola. See the [author lists and citations](docs/publications.md)
for each paper, [BibTeX](docs/tracegate.bib) and the [software citation](CITATION.cff).

The code is available under the [MIT license](LICENSE). The evaluation data
are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) ·
[Guidance for language models](llm.txt)
