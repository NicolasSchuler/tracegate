# TraceGate documentation

TraceGate records the state of a failing Python program and controls how much
of that evidence reaches a repair model. You can examine a real repair,
check the results of the ISSRE study or use the snapshot tools independently.

**[Follow one repair](worked-example.md)** ·
**[Reproduce the results](replication.md)** ·
**[Try the Python package](first-snapshot.md)**

![The policy selects evidence and sets a budget. A repair backend proposes the patch, and test feedback informs the next decision.](assets/disclosure.svg)

## Explore the research

| I want to… | Start here |
| --- | --- |
| Understand why one failing test matters | [Follow an indexing error through two attempts](worked-example.md) |
| Check a published number | [Verify the ZIP and reproduce the tables](replication.md) |
| Examine the ablations | [Compare repeated runs and fixed evidence](ablations.md) |
| Check data quality | [Inspect conflicting attempts and test changes](archive-notes.md) |
| Recreate the evaluation conditions | [Inspect the original study protocol](study-protocol.md) |
| See the tool in action | [Watch or run the ASE demo](../demo/ase2026/README.md) |
| Cite the study, tool or data | [Find the papers and archived materials](publications.md) |

## Use the Python package

The package, command and integration names remain `llmdebug`.
[Capture your first snapshot](first-snapshot.md), then use the
[CLI](cli-reference.md) to inspect a frame or compare failures. For a coding
assistant, [connect an MCP client](first-snapshot.md#connect-an-mcp-client)
and follow the [evidence-first workflow](evidence_first_protocol.md).

- [Configuration and capture](configuration.md) covers pytest, decorators,
  Jupyter, middleware, output formats and redaction.
- [MCP tools](mcp-reference.md), [root cause analysis API](rca-api-reference.md)
  and [prompt contract](rca_prompt_contract.md) describe the agent interfaces.
- [Troubleshooting](troubleshooting.md) and the [glossary](glossary.md)
  explain common failures and terminology.

## Run or extend an experiment

[Run a small paired experiment](new-experiment.md) before scaling up.
The [evaluation quickstart](eval_quickstart.md) covers native and external
backends. The [local and Docker runbook](local_docker_eval_runbook.md)
covers model serving and [SWE-bench scoring](swebench.md).

| Topic | References |
| --- | --- |
| Conditions, cases and results | [Evaluation harness](../evals/README.md) · [Configuration templates](../evals/configs/README.md) |
| Scoring, costs and diagnostics | [Analyze evaluation results](analyze-results.md) |
| Evidence and budget decisions | [Policy reference](ADAPTIVE_POLICY_QUICK_REFERENCE.md) · [Policy design](adaptive_online_policy_design.md) |
| External repair systems | [Baseline setup](../baselines/README.md) · [Adapters](baseline-adapters.md) · [Contracts](baseline_contracts.md) |
| Control flow and alternative studies | [Backend routing](eval_baseline_callgraph.md) · [Three-arm hybrid study](baseline_hybrid_study_runbook.md) |

## Contribute

Read the [architecture](architecture.md) and [contributor guide](../CONTRIBUTING.md)
for the code and [documentation workflow](publishing.md). The [command index](runbook.md),
[testing guide](testing-guide.md) and [quality map](quality-map.md) cover local checks.
For earlier experiments and superseded descriptions, see the [research notes](history.md).

[Project README](../README.md) · [TraceGate artwork](../logo/README.md) ·
[LLM guidance](../llm.txt) ·
[Report a security issue](../SECURITY.md)
