# Contributing to TraceGate

Code, tests, documentation, and benchmark improvements are all welcome.
This guide covers local setup, repository quality gates, and the contribution
expectations used during review. If you're new to the project, start with the
[README](README.md) for shipped behavior and interfaces, then use this document
for the development workflow.

For documentation changes, follow the [site workflow](docs/publishing.md).
Run `just docs-check` for generated sections and `just docs-build` for the
site, local links and anchors. Preview the result with `just docs-serve`.

## First-time setup

Install [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).
Clone the repository and run these commands from its root.

```bash
uv sync --locked --group dev
uv run --locked python -m pytest -q tests/test_quickstart.py \
  tests/test_documentation.py tests/test_study_reproduction.py
just --list
```

These tests exercise the offline example, documentation and study analysis.
The [full quality checks](docs/quality-map.md#local-baseline-files) also
expect files under `quality/` that are absent from a fresh clone.

The [runbook](docs/runbook.md) lists commands for setup, quality checks,
evaluation and analysis. When adding or removing a `just` recipe, update
the commands and the `Last verified` date there.

## Local quality checks

For most changes, run the quick pass before you open a PR. Use the full suite
when you touch tooling, generated docs, release paths, or operational scripts.

### Quick (pre-commit essentials)

```bash
just check    # lint + typecheck + tests with coverage
```

Default test recipes skip `@pytest.mark.integration` so the fast local loop
stays deterministic. Run heavier infrastructure-facing tests separately:

```bash
just test-integration
just test-baseline-runtime
```

Use `just test-integration` for the blocking integration lane and
`just test-baseline-runtime` for provisioned baseline repo/env/runtime checks
that only make sense after `baselines/setup_repos.sh` and
`baselines/setup_envs.sh` complete.

GitHub Actions runs both in the single-version 3.13 quality job: the blocking
`just test-integration` lane after provisioning, followed by a non-blocking
`just test-baseline-runtime` lane for provisioned baseline runtime coverage.

### Full suite

```bash
just quality  # blocking local quality contract
just ci       # exact alias for just quality
just baseline-boundary-coverage  # focused 4-module seam coverage gate for baseline patching
just lint-evals  # blocking eval-harness lint/format check used by just quality
```

The shared GitHub action runs `just quality`, adds `just diff-coverage` on pull
requests, and runs `just test-evals-cov` followed by
`just eval-coverage-no-regression` as an informational step. The workflow then
runs the blocking integration lane and the separate informational
baseline-runtime and eval-typing lanes.

`just audit` runs `pip-audit` with a narrow temporary ignore for
`GHSA-5239-wwwm-4pmq` / `CVE-2026-4539` because PyPI/OSV do not yet publish a
fixed `Pygments` release. Remove that ignore as soon as upstream ships a fix.

### Individual commands

```bash
uv run ruff check src tests                  # Lint
uv run ruff format --check src tests         # Format check
uv run ruff check evals                      # Eval harness lint
uv run ruff format --check evals             # Eval harness format check
uv run pyright                               # Type checking (strict mode)
uv run pytest -x -q -m "not integration"     # Tests (fail-fast, default lane)
uv run pytest --cov=src/llmdebug --cov-report=term-missing --cov-fail-under=95  # Coverage
uv run pyright -p pyrightconfig.evals.json   # Staged eval typing pass
uv run python scripts/quality/check_type_coverage.py --strict  # Public type coverage gate
just baseline-boundary-coverage              # Baseline patch seam coverage gate
just type-coverage                           # Informational verifytypes snapshot
just type-coverage-strict                    # Enforced verifytypes no-regression gate
```

If you touch eval tooling or case metadata, also run:

```bash
uv run python -m evals.validate_cases --schema-only
just typecheck-evals
just test-evals-cov              # generate evals/ coverage measurement
just eval-coverage-no-regression # compare with the informational ratchet
just test-combined-cov           # src + evals combined coverage report
```

For a concise map of which checks are blocking for `src/llmdebug` versus staged
for `evals/`, see [docs/quality-map.md](docs/quality-map.md).

## Quality gates

`.github/actions/run-quality-contract/action.yml` is a reusable composite action
that encapsulates `just quality` for CI, so quality gate changes need only one edit.

These checks are part of the normal review contract, not optional extras:

- **Line coverage floor**: `--cov-fail-under=95` (src/llmdebug)
- **Line and branch coverage no-regression** against `quality/coverage_baseline.json`
- **Eval harness lint/format** via `just lint-evals`
- **Evals coverage no-regression** against `quality/coverage_evals_baseline.json` (98.2% line / 95.7% branch)
- **Public type-completeness no-regression** against `quality/type_coverage_baseline.json`
- **Baseline patch seam coverage** via `just baseline-boundary-coverage`
- **Diff coverage floor**: `diff-cover --fail-under=80` on changed lines
- **Complexity gate**: `xenon --max-absolute C --max-modules C --max-average B`
- **Type checking**: pyright strict mode, zero errors
- **Security**: bandit with zero unsuppressed findings
- **Dead code**: vulture at `--min-confidence 90`
- **Dependency hygiene**: deptry on `src/llmdebug`

The staged eval typing pass is tracked separately:

- `just typecheck-evals` checks all of `evals/` and `baselines/` except generated trees and a
  short, shrink-only list of holdouts (see `pyrightconfig.evals.json`)
- it uses `pyrightconfig.evals.json`
- it is surfaced in CI as informational during the rollout

Evals coverage is also tracked separately:

- `just test-evals-cov` runs evals tests and writes `coverage-evals.json`
- `just eval-coverage-no-regression` compares that report with the committed ratchet
- `just test-combined-cov` reports combined src + evals coverage
- Baseline is `quality/coverage_evals_baseline.json` (98.2% line / 95.7% branch)
- The evals coverage gate is informational in CI (`continue-on-error: true`); promotion to blocking is planned once the eval harness type adoption reaches basic-mode clean (tracked via `just typecheck-evals`)

To intentionally ratchet the package line and branch coverage baseline after
improvements:

```bash
uv run pytest --cov=src/llmdebug --cov-branch --cov-report=json --cov-report=xml --cov-fail-under=95
```

Then update `quality/coverage_baseline.json` with both percentages from
`coverage.json` totals and the current UTC timestamp in `updated_at_utc`:

```json
{
  "line_percent": 99.2,
  "branch_percent": 98.2,
  "source": "main",
  "updated_at_utc": "2026-03-26T12:50:58Z"
}
```

To assess or ratchet eval coverage, run `just test-evals-cov` followed by
`just eval-coverage-no-regression`; only update
`quality/coverage_evals_baseline.json` after an intentional, evidence-backed
ratchet decision.

## Benchmarking

Run capture-overhead microbenchmarks (local, non-gating):

```bash
just bench-capture
```

To compare against a local baseline:

```bash
cp .benchmarks/capture-overhead-current.json .benchmarks/capture-overhead-baseline.json
# ... make changes ...
just bench-capture
just bench-capture-compare
```

`just bench-capture-compare` prints per-benchmark median deltas for quick trend review.

## Coding guidelines

- Target Python 3.10+.
- Use 4-space indentation, max line length 100.
- Keep changes focused and minimal.
- Add regression tests for bug fixes and behavior changes.
- Prefer clear, typed APIs for new or changed code paths.
- Write docstrings in Google style (`Args:`, `Returns:`, `Raises:`, `Attributes:`); Ruff's
  `D` rules enforce the format, and `src/llmdebug` requires a docstring on every public API.
- Use `@pytest.mark.integration` for heavy infra/container/stub-server tests.
- Use `@pytest.mark.baseline_runtime` together with `@pytest.mark.integration`
  when a test requires provisioned baseline repos or `baselines/envs/*` runtimes.

## Commit and PR guidelines

- Prefer Conventional Commits:
  - `feat: ...`
  - `fix: ...`
  - `perf: ...`
  - `docs: ...`
  - `test: ...`
  - `chore: ...`
- Include a concise summary of problem and solution.
- Link related issues when applicable.
- Include evidence (test output or command output) for behavior changes.
- Update the relevant README/docs entry in the same PR when user-visible
  behavior or workflow guidance changes.

## Release notes

Keep changelog entries concise and user-facing. Automated package publishing is
not configured in this repository.
