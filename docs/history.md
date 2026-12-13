# Research notes and earlier designs

These records explain how the evaluation harness evolved. Their case counts,
source line numbers and policy settings describe the versions their authors
were working with. For the accepted study, start with the
[recorded protocol](study-protocol.md) and [replication guide](replication.md).
For the current implementation, use the [harness reference](../evals/README.md).

## Design background

- [Architecture sketches](architecture-diagrams.md) show early capture,
  analysis and controller layouts. See [architecture](architecture.md)
  for today's package boundaries.
- [Hierarchical bandits](boad_architecture.md) describes the motivation for
  layering policy decisions. The [policy reference](ADAPTIVE_POLICY_QUICK_REFERENCE.md)
  documents the available actions.

## Evaluation notes

- [Early evaluation index](README_EVAL_FRAMEWORK.md) and
  [implementation walkthrough](EVAL_FRAMEWORK_GUIDE.md) explain the early
  organization of the harness.
- [Measurement analysis](EVAL_FRAMEWORK_ANALYSIS.md) and
  [metrics inventory](METRICS_QUICK_REFERENCE.md) record earlier instrumentation
  and field names. Check a current result before relying on an old location.
- [Experiment log](https://github.com/NicolasSchuler/tracegate/blob/main/evals/EXPERIMENTS.md)
  records exploratory runs. Many local outputs referenced there were never
  part of the [public dataset](https://doi.org/10.5281/zenodo.19678467).
- [Cross-baseline comparison](https://github.com/NicolasSchuler/tracegate/blob/main/baselines/EXPERIMENTS.md)
  describes an earlier comparison design. The accepted research study
  measured additional recovery on the failures left by each backend.
