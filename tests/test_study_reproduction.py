"""Protect the archive contract without downloading research data in CI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

from analysis import reproduce

ROOT = Path(__file__).resolve().parents[1]


def test_inventory_distinguishes_main_runs_from_ablations() -> None:
    names = reproduce.expected_logs()
    assert len(names) == 79
    assert len(reproduce.MAIN_RUNS) == 15
    assert {"ablation-glm-fixed.jsonl", "ablation-glm-adaptive-failed.jsonl"} <= names
    assert {"ablation-glm-adaptive-failed" + s for s in reproduce.POLICY_SUFFIXES} <= names
    assert "final-lambda-rlm-35B2" in {run.baseline for run in reproduce.MAIN_RUNS}
    assert "final-lambda-rlm-35B" not in {run.baseline for run in reproduce.MAIN_RUNS}
    missing = "final-intervenor-9b.jsonl"
    with pytest.raises(
        ValueError, match=r"Missing: .*final-intervenor-9b.*Unexpected: .*new.jsonl"
    ):
        reproduce.check_inventory([*sorted(names - {missing}), "new.jsonl"])
    with pytest.raises(ValueError, match=r"Repeated: .*final-intervenor-9b"):
        reproduce.check_inventory([*sorted(names), missing])


def test_notebook_registry_reads_the_complete_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "analysis" / "data"
    data.mkdir(parents=True)
    (tmp_path / "evals").mkdir()
    (tmp_path / "pyproject.toml").touch()
    record = dict.fromkeys(
        ["case_id", "success", "selected_action", "selected_family", "tier_index_before"]
    )
    for name in reproduce.expected_logs():
        (data / name).write_text(json.dumps(record) + "\n")
    book = json.loads((ROOT / "analysis/analysis.ipynb").read_text())
    cell = next(cell for cell in book["cells"] if cell["id"] == "simple-registry-build")
    monkeypatch.chdir(data.parent)
    monkeypatch.syspath_prepend(str(data.parent))
    monkeypatch.setitem(sys.modules, "reproduce", reproduce)
    scope: dict[str, Any] = {}
    exec("".join(cell["source"]), scope)
    assert scope["summary"]["type_counts"] == {
        "results": 30,
        "adaptive_policy": 15,
        "adaptive_budget_policy": 15,
    }
    assert not any("ablation" in dp.path for dp in scope["datapoints"])


def test_paper_counts_include_zero_and_preserve_residual_denominator(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def line(case: int, attempt: int, success: bool, **extra: object) -> str:
        row = {"case_id": str(case), "attempt": attempt, "success": success, **extra}
        return json.dumps(row) + "\n"

    pair = reproduce.MAIN_RUNS[0]
    with ZipFile(tmp_path / "data.zip", "w") as archive:
        archive.writestr(
            f"data/{pair.baseline}.jsonl",
            "".join(line(i, 1, i >= 3) for i in range(1828)),
        )
        archive.writestr(
            f"data/{pair.adaptive}.jsonl",
            line(0, 0, True, note="no_patch_needed")
            + line(1, 1, False, record_type="infra_event")
            + line(2, 1, False)
            + line(2, 2, True, patch_touches_tests=True)
            + line(2, 2, False),
        )
        assert reproduce.report_pair(archive, pair, by_benchmark=False) == (2, 3)
        report = capsys.readouterr()
        assert report.out.splitlines()[0].split()[-4:] == ["1825", "+0", "1825", "+2"]
        assert "conflicting success for 2, attempt 2" in report.err
        assert "recorded successes that touched tests: 1" in report.err
        archive.writestr("data/different.jsonl", line(0, 1, True) + line(100, 1, True))
        wrong = reproduce.RunPair(pair.backend, pair.model, pair.baseline, "different")
        with pytest.raises(ValueError, match=r"missing: 2.*Unexpected cases: 1"):
            reproduce.report_pair(archive, wrong, by_benchmark=False)


def test_archive_cli_checks_inventory_before_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "data.zip"
    with ZipFile(path, "w") as archive:
        for name in reproduce.expected_logs():
            archive.writestr(f"data/{name}", "{}\n")
    monkeypatch.setattr(sys, "argv", ["reproduce.py", str(path), "--inventory"])
    reproduce.main()
    assert "Validated 79 JSONL names" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["reproduce.py", str(path), "--example"])
    with pytest.raises(SystemExit) as exc:
        reproduce.main()
    assert exc.value.code == 2
    assert "final-intervenor-9b.jsonl, line 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("none", None),
        ("missing cost", "expected complete, positive token totals"),
        ("different fixed cases", "fixed and adaptive case sets differ"),
        ("different baseline cases", "must cover the same 203 cases"),
    ],
)
def test_ablations_compare_matching_cases_and_both_cost_denominators(
    fault: str, error: str | None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def run(size: int, wins: int, cost: int | None, *, start: int = 0) -> str:
        rows = [
            {
                "case_id": str(i + start),
                "attempt": 1,
                "success": i < wins,
                "attempt_metadata": {"tokens_total": cost},
            }
            for i in range(size)
        ]
        return "".join(json.dumps(row) + "\n" for row in rows)

    with ZipFile(tmp_path / "data.zip", "w") as archive:
        archive.writestr(f"data/{reproduce.FIXED_SAMPLE}.jsonl", run(203, 163, 10))
        for wins, name in enumerate(reproduce.STABILITY_RUNS, 1):
            start = int(wins == 1 and fault == "different baseline cases")
            archive.writestr(f"data/{name}.jsonl", run(203, wins, 1, start=start))
        for pair in reproduce.OTHER_MODELS:
            fixed = reproduce.FIXED_RESIDUAL[pair.model]
            cost = None if fault == "missing cost" else 4
            start = int(fault == "different fixed cases")
            archive.writestr(f"data/{pair.adaptive}.jsonl", run(2, 1, cost))
            archive.writestr(f"data/{fixed}.jsonl", run(2, 2, 5, start=start))
        if error:
            with pytest.raises(ValueError, match=error):
                reproduce.report_ablations(archive)
            return
        reproduce.report_ablations(archive)
        out = capsys.readouterr().out
        assert "INTERVENOR baseline successes: [1, 2, 3, 4]" in out
        assert "Unsolved to solved: 0.4%" in out
        assert "163/203, 2030 tokens" in out
        assert "Extra cost of fixed evidence over adaptive: 25.00%" in out
        assert "Savings of adaptive over fixed evidence: 20.00%" in out
