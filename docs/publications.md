# Publications and citation

TraceGate accompanies two papers. Cite the work you used and include the
version of the software or data behind your results.

[Download BibTeX](tracegate.bib) · [Software citation](../CITATION.cff)

## ASE 2026 · Tools and Datasets

**[TraceGate: A Framework for Policy-Controlled Failure Evidence in LLM-Assisted Program Repair](https://doi.org/10.1145/3832783.3834596)**

Nicolas Schuler, Vincenzo Scotti and Raffaela Mirandola.
Proceedings of the 41st IEEE/ACM International Conference on Automated
Software Engineering, pp. 3369–3372, ACM, 2026.

Use this paper for the framework, its interfaces and the demonstration.
[Watch the screencast](https://youtu.be/Gcr6A7tVBis) or
[run the demonstration](../demo/ase2026/README.md).

## ISSRE 2026 · Research Track

**[TraceGate: Policy-Based Disclosure of Structured Crash Evidence for LLM-Assisted Debugging](https://doi.org/10.5445/IR/1000195694)**

Nicolas Schuler, Balint Mate, Vincenzo Scotti and Raffaela Mirandola.
Accepted at the 37th IEEE International Symposium on Software Reliability
Engineering, [ISSRE 2026](https://cyprusconferences.org/issre2026/program/).

Use this paper for the evaluation design, recovery results and analysis of
policy decisions. The DOI and BibTeX identify the **KIT preprint**. The
[replication guide](replication.md#paper-results) uses this edition for
table numbers and comparisons.

## Archived materials

| Material | Persistent record | What it preserves |
| --- | --- | --- |
| Software | [10.5281/zenodo.21649732](https://doi.org/10.5281/zenodo.21649732) | Camera-ready [source tag v0.1](https://github.com/NicolasSchuler/tracegate/tree/v0.1), released 28 July 2026 |
| Data | [10.5281/zenodo.19678467](https://doi.org/10.5281/zenodo.19678467) | April 2026 results and policy logs for [reanalysis](replication.md) |
| Screencast | [10.5281/zenodo.22826462](https://doi.org/10.5281/zenodo.22826462) | The recorded ASE demonstration |

The [software citation](../CITATION.cff) follows the creator and version
listed by Zenodo for the archived release. When using the current source,
also record the output of `git rev-parse HEAD`. The Python package's version
number and the archive tag refer to different releases.

The repository uses the [MIT license](../LICENSE). The data record specifies
[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
Follow the original citation and licensing terms for any external benchmarks,
models and repair backends you reuse.
