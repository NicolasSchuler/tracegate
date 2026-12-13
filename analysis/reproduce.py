"""Recompute the ISSRE study counts from the published TraceGate ZIP using only Python."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from zipfile import BadZipFile, ZipFile

BACKENDS = ("base-repair", "cot-repair", "intervenor", "lambda-rlm", "tracecoder")
BENCHMARKS = ("condefects", "debugbench", "humanevalpack", "hand_crafted")
POLICY_SUFFIXES = (".adaptive_policy.jsonl", ".adaptive_budget_policy.jsonl")


@dataclass(frozen=True)
class RunPair:
    """Identify a baseline and its matching additional pass on residual cases."""

    backend: str
    model: str
    baseline: str
    adaptive: str


def _qwen_pair(backend: str, size: int) -> RunPair:
    suffix = f"{size}b"
    if backend == "lambda-rlm":
        # The release superseded the first 35B result file with 35B2.
        suffix = "35B2" if size == 35 else f"{size}B"
    if size == 4:
        adaptive = f"qwen35-4b-fd-{backend}-layered-adaptive-llm"
    elif size == 9 and backend in ("base-repair", "cot-repair"):
        adaptive = f"final-{backend}-adaptive-9b"
    else:
        adaptive = f"final-{backend}-adaptive-repair-{size}b"
    return RunPair(backend, f"{size}B", f"final-{backend}-{suffix}", adaptive)


MAIN_RUNS = tuple(_qwen_pair(backend, size) for size in (4, 9, 35) for backend in BACKENDS)
OTHER_MODELS = (
    RunPair(
        "intervenor", "Gemma-4-31B", "ablation-gemma-4-all", "ablation-gemma-4-all-failed-final"
    ),
    RunPair("intervenor", "GLM-4.7-Flash", "ablation-glm", "ablation-glm-adaptive-failed"),
)
STABILITY_RUNS = tuple("ablation-intervenor-order-base" + suffix for suffix in ("", "2", "3", "4"))
FIXED_SAMPLE = "ablation-fixed-final"
FIXED_RESIDUAL = {"Gemma-4-31B": "ablation-gemma-fixed", "GLM-4.7-Flash": "ablation-glm-fixed"}
# These files belong in the download, but none enters the main Qwen comparison.
OTHER_LOGS = {
    "final-lambda-rlm-35B.jsonl",
    "ablation-gemma-4-all-failed.jsonl",
    "ablation-gemma-4-all-failed.adaptive_policy.jsonl",
    "ablation-gemma-4-all-failed.adaptive_budget_policy.jsonl",
}


def expected_logs() -> set[str]:
    """Return all JSONL names in the April 2026 Zenodo data release."""
    names = OTHER_LOGS.copy()
    for stem in (*STABILITY_RUNS, FIXED_SAMPLE, *FIXED_RESIDUAL.values()):
        names.add(f"{stem}.jsonl")
    for pair in (*MAIN_RUNS, *OTHER_MODELS):
        names.add(f"{pair.baseline}.jsonl")
        names.add(f"{pair.adaptive}.jsonl")
        names.update(pair.adaptive + suffix for suffix in POLICY_SUFFIXES)
    return names


def check_inventory(names: list[str]) -> None:
    """Require the exact released inventory and identify differences by filename."""
    expected = expected_logs()
    actual = set(names)
    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    if actual != expected or repeated:
        raise ValueError(
            f"Expected the data/ directory from Zenodo 19678467. "
            f"Missing: {sorted(expected - actual)}. Unexpected: {sorted(actual - expected)}. "
            f"Repeated: {repeated}."
        )


Case = tuple[str, str]  # Benchmark and case ID.


@dataclass(frozen=True)
class RunResults:
    """Keep the original denominator, successful attempts and recorded token cost."""

    cases: dict[Case, set[int]]
    tokens: int | None

    @property
    def solved(self) -> set[Case]:
        """Return the cases with at least one successful attempt."""
        return {case for case, attempts in self.cases.items() if attempts}


def _read_run(archive: ZipFile, stem: str) -> RunResults:
    """Read one result log, leaving cost unknown when a token count is missing."""
    name = f"data/{stem}.jsonl"
    cases: dict[Case, set[int]] = {}
    seen: dict[tuple[Case, int], bool] = {}
    test_changes = 0
    tokens: int | None = 0
    with archive.open(name) as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                case = (row.get("bug_source") or "hand_crafted", row["case_id"])
                attempt = row["attempt"]
                success = row["success"]
                if not case[1] or case[0] not in BENCHMARKS or not isinstance(success, bool):
                    raise ValueError("invalid case or success indicator")
                if type(attempt) is not int or attempt not in (0, 1, 2):
                    raise ValueError("invalid attempt")
                metadata: dict[str, object] = row.get("attempt_metadata") or {}
                cost = metadata.get("tokens_total")
                if type(cost) is int and cost >= 0 and tokens is not None:
                    tokens += cost
                else:
                    tokens = None
                solved = cases.setdefault(case, set())
                if row.get("record_type") != "infra_event":
                    key = (case, attempt)
                    if key in seen and seen[key] != success:
                        print(
                            f"Note: {name}, line {index}: conflicting success for "
                            f"{case[1]}, attempt {attempt}. Counting any recorded success "
                            "as in the notebook. See docs/archive-notes.md.",
                            file=sys.stderr,
                        )
                    seen[key] = success
                if success and row.get("patch_touches_tests"):
                    test_changes += 1
                # As in the notebook, attempt zero counts at <= 2 but not at == 1.
                if success:
                    solved.add(attempt)
            except (KeyError, AttributeError, TypeError, ValueError) as exc:
                raise ValueError(f"{name}, line {index}: invalid study record ({exc})") from exc
    if test_changes:
        print(
            f"Note: {name}: recorded successes that touched tests: {test_changes}. "
            "Included as in the notebook. See docs/archive-notes.md.",
            file=sys.stderr,
        )
    return RunResults(cases, tokens)


def report_pair(archive: ZipFile, pair: RunPair, *, by_benchmark: bool) -> tuple[int, int]:
    """Print counts in paper column order and return recovered and residual case counts."""
    base = _read_run(archive, pair.baseline).cases
    adaptive = _read_run(archive, pair.adaptive).cases
    residual = {case for case, solved in base.items() if not solved}
    if len(base) != 1828 or not residual or residual != adaptive.keys():
        raise ValueError(
            f"{pair.model} {pair.backend}: expected 1828 cases with a nonempty residual set, "
            f"found {len(base)} cases and {len(residual)} failures. "
            f"Residual cases missing: {len(residual - adaptive.keys())}. "
            f"Unexpected cases: {len(adaptive.keys() - residual)}."
        )
    for source in BENCHMARKS if by_benchmark else ("all",):
        first = [s for (b, _), s in base.items() if source == "all" or b == source]
        second = [s for (b, _), s in adaptive.items() if source == "all" or b == source]
        print(
            f"{pair.model:14} {pair.backend:12} {source:14} "
            f"{sum(1 in s for s in first):5} {sum(1 in s for s in second):+6} "
            f"{sum(map(bool, first)):5} {sum(map(bool, second)):+6}"
        )
    recovered = sum(map(bool, adaptive.values()))
    print(
        f"  {len(base) - len(residual)}/{len(base)} baseline, {recovered}/{len(residual)} residual"
    )
    return recovered, len(residual)


def report_ablations(archive: ZipFile) -> None:
    """Check baseline stability and the fixed-evidence comparisons in the release."""
    fixed = _read_run(archive, FIXED_SAMPLE)
    if len(fixed.cases) != 203 or fixed.tokens is None:
        raise ValueError(f"{FIXED_SAMPLE}: expected 203 cases with recorded token costs.")
    runs = [_read_run(archive, stem) for stem in STABILITY_RUNS]
    if any(run.cases.keys() != fixed.cases.keys() for run in runs):
        raise ValueError("The four baseline runs and fixed run must cover the same 203 cases.")
    print("Ablation sample:", dict(Counter(source for source, _ in fixed.cases)))
    solved = [run.solved for run in runs]
    print("INTERVENOR baseline successes:", [len(s) for s in solved])
    rates = [100 * len(s) / 203 for s in solved]
    changes = [100 * len(b - a) / 203 for a, b in permutations(solved, 2)]
    for label, values in (("Solved", rates), ("Unsolved to solved", changes)):
        print(
            f"{label}: {statistics.mean(values):.1f}% (sample SD {statistics.stdev(values):.1f} pp)"
        )
    print(f"Qwen 9B fixed: {len(fixed.solved)}/203, {fixed.tokens} tokens")
    print("The five randomized adaptive runs are not identified in this release.")
    for pair in OTHER_MODELS:
        adaptive = _read_run(archive, pair.adaptive)
        static = _read_run(archive, FIXED_RESIDUAL[pair.model])
        if not adaptive.cases or adaptive.cases.keys() != static.cases.keys():
            raise ValueError(f"{pair.model}: fixed and adaptive case sets differ or are empty.")
        if not static.tokens or not adaptive.tokens:
            raise ValueError(f"{pair.model}: expected complete, positive token totals.")
        print(f"{pair.model}, {len(adaptive.cases)} residual cases")
        print(f"  Adaptive: {len(adaptive.solved)} successes, {adaptive.tokens} tokens")
        print(f"  Fixed: {len(static.solved)} successes, {static.tokens} tokens")
        delta = static.tokens - adaptive.tokens
        print(f"  Extra cost of fixed evidence over adaptive: {delta / adaptive.tokens:.2%}")
        print(f"  Savings of adaptive over fixed evidence: {delta / static.tokens:.2%}")


def main() -> None:
    """Check the release inventory and print the study results without extracting files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", nargs="?", type=Path, default=Path(__file__).with_name("data.zip")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true", help="Check JSONL filenames only.")
    mode.add_argument("--example", action="store_true", help="Read only the INTERVENOR 9B pair.")
    mode.add_argument(
        "--ablations", action="store_true", help="Check stability and fixed evidence."
    )
    args = parser.parse_args()
    try:
        with ZipFile(args.archive) as archive:
            names = [
                Path(p).name
                for p in archive.namelist()
                if Path(p).parent == Path("data") and p.endswith(".jsonl")
            ]
            check_inventory(names)
            print(f"Validated {len(names)} JSONL names (60 main study, 19 other).", flush=True)
            if args.inventory:
                return
            if args.ablations:
                report_ablations(archive)
                return
            print("Table III      Backend      Benchmark      Base1  Gain1 Base2  Gain2")
            successes = failures = 0
            for pair in MAIN_RUNS:
                if args.example and (pair.backend, pair.model) != ("intervenor", "9B"):
                    continue
                gained, remaining = report_pair(archive, pair, by_benchmark=True)
                successes += gained
                failures += remaining
            print(f"Residual recovery: {successes}/{failures} ({successes / failures:.1%})")
            if not args.example:
                print("Table V        Backend      Benchmark      Base1  Gain1 Base2  Gain2")
                for pair in OTHER_MODELS:
                    report_pair(archive, pair, by_benchmark=False)
    except (OSError, BadZipFile, KeyError, ValueError) as exc:
        parser.error(f"{exc} Check data.zip from https://doi.org/10.5281/zenodo.19678467")


if __name__ == "__main__":
    main()
