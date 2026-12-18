"""Offline timing and aggregate profiling use synthetic data and mock requests."""
import json
import runpy
from pathlib import Path

import pytest
from test_pipeline import StubRunner, build_fixture

from finetune_data_lab.storage import read_json, write_json

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
profile = runpy.run_path(str(SCRIPTS / "profile_pipeline.py"))["profile"]
benchmark = runpy.run_path(str(SCRIPTS / "benchmark_offline.py"))["benchmark"]


class EvidenceVeto(StubRunner):
    def structured(self, role, *args, **kwargs):
        output = super().structured(role, *args, **kwargs)
        return output.model_copy(update={"evidence_supported": False}) if role == "evidence_judge" else output


def test_aggregates_separate_observed_skips_and_historical_opportunities(tmp_path):
    roots = [tmp_path / label for label in ("default", "early", "passing")]
    build_fixture(roots[0], EvidenceVeto())
    build_fixture(roots[1], EvidenceVeto(), evidence_first=True)
    build_fixture(roots[2])
    aggregate = profile(roots)
    assert aggregate["accepted_rows"] == 1
    assert aggregate["run_statuses"] == {"partial": 2, "complete": 1}
    assert aggregate["runs_reporting_stage"] == dict.fromkeys(
        ("collection", "normalization_grouping", "record_processing", "delivery"), 3)
    assert aggregate["finished_requests_by_role"] == {
        "planner": 3, "generator": 3, "evidence_judge": 3, "visual_judge": 2}
    assert aggregate["completed_pairs_with_both_reviews"] == 2
    assert aggregate["conclusive_evidence_rejections_in_pairs"] == 1
    assert aggregate["observed_visual_skips"] == 1
    assert aggregate["unfinished_requests"] == 0
    output = json.dumps(aggregate)
    assert all(s not in output for s in [str(tmp_path), "fixture-square", "blue square", "evidence_quote"])
    with pytest.raises(ValueError, match="distinct"):
        profile([roots[0], roots[0]])


@pytest.mark.parametrize("change", ["tail", "negative", "duplicate", "missing"])
def test_profile_refuses_inconsistent_events_without_journal_recovery(tmp_path, change):
    build_fixture(tmp_path)
    path = tmp_path / "inference_events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if change == "tail":
        path.write_bytes(path.read_bytes() + b'{"unfinished"')
    else:
        if change == "negative":
            events[1]["elapsed_seconds"] = -1
        elif change == "duplicate":
            events.extend(events[:2])
        else:
            events = events[:-2]
        path.write_text("".join(json.dumps(event) + "\n" for event in events))
    original = path.read_bytes()
    with pytest.raises(ValueError):
        profile([tmp_path])
    assert path.read_bytes() == original


def test_profile_ignores_revision_veto_opportunities_and_reports_missing_timing(tmp_path):
    build_fixture(tmp_path, EvidenceVeto())
    invocation = read_json(tmp_path / "invocation.json")
    invocation["settings"]["generation_policy"] = "conservative-revision-1"
    write_json(tmp_path / "invocation.json", invocation)
    path = tmp_path / "pipeline_events.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    result = profile([tmp_path])
    assert result["runs_reporting_stage"] == {"collection": 1}
    assert result["non_revision_runs"] == result["conclusive_evidence_rejections_in_pairs"] == 0


def test_benchmark_measures_only_after_warmup_and_verifies_every_output(tmp_path):
    result = benchmark(tmp_path, count=10, side=16, repeat=2)
    assert len(result["seconds"]) == 2 and result["warmups"] == 1
    assert result["verification"]["counts"] == {"train": 8, "validation": 1, "test": 1}
    assert result["verification"]["images_loaded"] == 10 and result["verification"]["audit_verified"]
    assert set(result["median_seconds"]) == {"build", "verify", "mock_get"}
    assert min(result["median_seconds"].values()) > 0
    assert len(result["artifacts_sha256"]) == len(result["transfer_sha256"]) == 64


def test_archived_synthetic_quartiles_can_be_recomputed_without_local_runs():
    from statistics import quantiles

    snapshot = read_json(SCRIPTS.parent / "validation/offline-benchmark.json")
    blocks = snapshot["blocks"]
    assert [block["revision"] for block in blocks] == ["base", "updated", "updated", "base"]
    assert all(len(b["seconds"]) == 5 for b in blocks)
    for revision in ("base", "updated"):
        selected = [block for block in blocks if block["revision"] == revision]
        assert len({b["card_sha256"] for b in selected}) == 1
        for metric in ("build", "verify", "mock_get"):
            samples = [trial[metric] for b in selected for trial in b["seconds"]]
            quartiles = quantiles(samples, n=4, method="inclusive")
            assert all(t > 0 for t in samples)
            assert [round(q, 6) for q in quartiles] == snapshot["seconds_q1_median_q3_inclusive"][revision][metric]


def test_review_table_reports_the_measured_quartiles_and_relative_change():
    from statistics import quantiles

    snapshot = read_json(SCRIPTS.parent / "validation/offline-benchmark.json")
    report = (SCRIPTS.parent / "docs/archive/evaluation/INDEPENDENT_REVIEW_2026_12.md").read_text()
    for metric, name in (("build", "QA 构建"), ("verify", "显式验包"), ("mock_get", "模拟 GET")):
        medians, cells = [], []
        for version in ("base", "updated"):
            values = [row[metric] for block in snapshot["blocks"] if block["revision"] == version
                      for row in block["seconds"]]
            low, middle, high = quantiles(values, n=4, method="inclusive")
            medians.append(middle)
            cells.append(f"{middle:.4f} [{low:.4f}, {high:.4f}]")
        change = 100 * (1 - medians[1] / medians[0])
        assert f"| {name} | {cells[0]} | {cells[1]} | {change:.1f}% |" in report
