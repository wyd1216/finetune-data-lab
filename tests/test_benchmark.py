"""Synthetic fixtures only: these tests make no medical correctness claim."""
import json
from pathlib import Path

from PIL import Image
import pytest

from finetune_data_lab.ai import BudgetExceeded
from finetune_data_lab.benchmark import (
    COMPARE_PROMPT, INDEPENDENT_PROMPT, IndependentAnswer, TextComparison, EVALUATION_VERSION,
    _comparison_decision, _fetch, _metrics,
    _select_cases, _source_file, evaluate_benchmark, negative_answer,
    prepare_reference_rows, prepare_vqarad,
)
from finetune_data_lab.models import Judgment, Settings
from finetune_data_lab.storage import read_json, write_json


def make_prepared(tmp_path, extra_rows=None):
    source = tmp_path / "original"
    source.mkdir()
    Image.new("RGB", (12, 12), "blue").save(source / "synthetic.png")
    rows = [{"qid": "fixture", "image_name": "synthetic.png", "image_organ": "CHEST",
             "question": "Is the square red?", "answer": "No", "answer_type": "CLOSED",
             "question_type": "PRES", "evaluation": "evaluated"}]
    rows.extend(extra_rows or [])
    prepared = tmp_path / "prepared"
    report = prepare_reference_rows(rows, source, prepared,
                                    provenance={"status": "synthetic_fixture"})
    split = next(iter(report["images_by_split"]))
    return prepared, report, split


def verdict(accepted):
    return Judgment(evidence_supported=accepted, visually_answerable=True,
                    answer_consistent=accepted, task_relevant=True,
                    question_quality=5, reason="Synthetic fixture decision")


class FixtureRunner:
    def __init__(self, stop_after=None):
        self.calls = []
        self.stop_after = stop_after

    @property
    def stats(self):
        return {"model_calls": len(self.calls), "total_tokens": len(self.calls) * 5,
                "backend": "fixture", "judge_model": "fixture-only"}

    def structured(self, role, system, user, schema, images=None):
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise BudgetExceeded("Synthetic call cap")
        self.calls.append((role, system, json.loads(user), images))
        assert role == "visual_judge"
        assert "reference_answer" not in user and "expected_accept" not in user
        if system == INDEPENDENT_PROMPT:
            assert "answer" not in json.loads(user)
            return IndependentAnswer(answerable=True, answer="No", reason="The synthetic square is blue")
        if system == COMPARE_PROMPT:
            assert not images
            assert schema is TextComparison
            return TextComparison(agreement=json.loads(user)["answer"] == "No", task_relevant=True,
                                  question_quality=5, reason="Synthetic text-only comparison")
        assert images
        return verdict(True)  # Deliberate acceptance bias; metrics must expose it.


def test_preparation_retains_gold_and_deterministically_partitions_by_image(tmp_path):
    prepared, report, split = make_prepared(tmp_path)
    references = read_json(prepared / "references.json")
    cases = read_json(prepared / "cases.json")
    manifest = read_json(prepared / "identity_manifest.json")
    assert references[0]["original"]["answer"] == "No"
    assert {c["candidate_answer"] for c in cases} == {"No", "Yes"}
    assert {c["split"] for c in cases} == {split}
    assert manifest["purpose"] == "evaluation_only"
    assert len(manifest["images"][0]["pixel_sha256"]) == 64
    again = prepare_reference_rows([r["original"] for r in references], tmp_path / "original",
                                    prepared, provenance={"status": "synthetic_fixture"})
    assert again == report


def _asset_snapshot(directory):
    return {str(p.relative_to(directory)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in directory.rglob("*") if p.is_file()}


def test_reusing_published_reference_set_does_not_write_or_lock(tmp_path, monkeypatch):
    import finetune_data_lab.benchmark as benchmark
    prepared, report, _ = make_prepared(tmp_path)
    rows = [r["original"] for r in read_json(prepared / "references.json")]
    before = _asset_snapshot(prepared)
    monkeypatch.setattr(benchmark, "RunLock", lambda *args: pytest.fail("Must not open a published asset lock"))
    assert prepare_reference_rows(rows, tmp_path / "original", prepared,
                                  provenance={"status": "synthetic_fixture"}) == report
    assert _asset_snapshot(prepared) == before


@pytest.mark.parametrize("change", ["seed", "version", "references", "provenance", "image"])
def test_published_reference_changes_require_new_output_without_rewrites(tmp_path, monkeypatch, change):
    import finetune_data_lab.benchmark as benchmark
    prepared, _, _ = make_prepared(tmp_path)
    rows = [r["original"] for r in read_json(prepared / "references.json")]
    provenance = {"status": "synthetic_fixture"}
    seed = 42
    if change == "seed":
        seed = 7
    elif change == "version":
        monkeypatch.setattr(benchmark, "VERSION", "new-version")
    elif change == "references":
        rows[0]["answer"] = "Yes"
    elif change == "provenance":
        provenance = {"status": "different_source"}
    else:
        Image.new("RGB", (12, 12), "red").save(prepared / "images" / "synthetic.png")
    before = _asset_snapshot(prepared)
    with pytest.raises(ValueError):
        prepare_reference_rows(rows, tmp_path / "original", prepared, provenance=provenance, seed=seed)
    assert _asset_snapshot(prepared) == before


def test_prepared_original_fast_path_never_downloads_or_opens_lock(tmp_path, monkeypatch):
    import finetune_data_lab.benchmark as benchmark
    prepared, _, _ = make_prepared(tmp_path)
    preparation = read_json(prepared / "preparation.json")
    manifest = read_json(prepared / "identity_manifest.json")
    source = prepared / "source"
    source.mkdir()
    original = b"clearly synthetic source bytes for reuse guard testing"
    (source / "annotations.json").write_bytes(original)
    import hashlib
    checksum = hashlib.sha256(original).hexdigest()
    provenance = {"status": "original_osf_verified", "annotation_sha256": checksum,
                  "downloaded_files_sha256": {"annotations.json": checksum}}
    preparation["provenance"] = manifest["provenance"] = provenance
    from finetune_data_lab.storage import digest
    preparation["manifest_digest"] = digest(manifest)
    write_json(prepared / "identity_manifest.json", manifest)
    write_json(prepared / "preparation.json", preparation)
    monkeypatch.setattr(benchmark, "ANNOTATION_SHA256", checksum)
    monkeypatch.setattr(benchmark, "_fetch", lambda *args: pytest.fail("Must not download published assets"))
    monkeypatch.setattr(benchmark, "RunLock", lambda *args: pytest.fail("Must not lock published assets"))
    before = _asset_snapshot(prepared)
    assert prepare_vqarad(prepared) == preparation
    assert _asset_snapshot(prepared) == before
    with pytest.raises(ValueError, match="new --output"):
        prepare_vqarad(prepared, seed=7)
    assert _asset_snapshot(prepared) == before


def test_equal_pixels_never_cross_benchmark_splits(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    Image.new("RGB", (4, 4), "blue").save(original / "first.png", compress_level=0)
    Image.new("RGB", (4, 4), "blue").save(original / "second.png", compress_level=9)
    rows = [{"qid": i, "image_name": name, "image_organ": "CHEST", "question": "Is it red?",
             "answer": "No", "answer_type": "CLOSED", "evaluation": "evaluated"}
            for i, name in enumerate(("first.png", "second.png"))]
    destination = tmp_path / "prepared"
    prepare_reference_rows(rows, original, destination, provenance={"status": "synthetic_fixture"})
    images = read_json(destination / "identity_manifest.json")["images"]
    assert images[0]["sha256"] != images[1]["sha256"]
    assert images[0]["pixel_sha256"] == images[1]["pixel_sha256"]
    assert images[0]["split"] == images[1]["split"]


def test_conflicting_references_across_equal_pixel_aliases_are_excluded(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    Image.new("RGB", (4, 4), "blue").save(original / "first.png", compress_level=0)
    Image.new("RGB", (4, 4), "blue").save(original / "second.png", compress_level=9)
    rows = [{"qid": i, "image_name": name, "image_organ": "CHEST", "question": "Is it red?",
             "answer": answer, "answer_type": "CLOSED", "evaluation": "evaluated"}
            for i, (name, answer) in enumerate((("first.png", "No"), ("second.png", "Yes")))]
    report = prepare_reference_rows(rows, original, tmp_path / "prepared",
                                    provenance={"status": "synthetic_fixture"})
    assert report["cases"] == 0
    assert report["skipped_references"]["conflicting_references"] == 2


@pytest.mark.parametrize("answer,answer_type,question,kind,expected", [
    ("YES", "CLOSED ", "Is there a dot?", "PRES", ("No", "negation")),
    ("No", "OPEN", "What is visible?", "OTHER", None),
    ("Left", "OPEN", "Which side contains the dot?", "POS", ("right", "laterality")),
    ("right sided opacity", "OPEN", "Which side?", "POS", None),
    ("bilateral", "OPEN", "Which side?", "POS", None),
    ("left", "OPEN", "What remains?", "OTHER", None),
    ("PA", "OPEN", "What projection?", "PLANE", ("AP", "view_conflict")),
    ("PA", "OPEN", "What shape?", "OTHER", None),
    ("pneumonia", "CLOSED", "What diagnosis?", "ABN", None),
])
def test_negatives_require_defensible_closed_reference(answer, answer_type, question, kind, expected):
    assert negative_answer({"answer": answer, "answer_type": answer_type,
                            "question": question, "question_type": kind}) == expected


def test_conflicting_and_unreviewed_references_are_not_truth(tmp_path):
    extra = [
        {"qid": "conflict", "image_name": "synthetic.png", "image_organ": "CHEST",
         "question": "Is the square red?", "answer": "Yes", "answer_type": "CLOSED", "evaluation": "evaluated"},
        {"qid": "unreviewed", "image_name": "synthetic.png", "image_organ": "CHEST",
         "question": "Is it blue?", "answer": "Yes", "answer_type": "CLOSED", "evaluation": "not evaluated"},
    ]
    prepared, report, _ = make_prepared(tmp_path, extra)
    assert report["reference_rows"] == 3
    assert report["cases"] == 0
    assert report["skipped_references"] == {"conflicting_references": 2, "reference_not_marked_evaluated": 1}
    assert len(read_json(prepared / "identity_manifest.json")["images"]) == 1


def test_actual_far_frr_and_hidden_gold_with_resume(tmp_path):
    prepared, _, split = make_prepared(tmp_path)
    runner = FixtureRunner()
    result = evaluate_benchmark(prepared, tmp_path / "run", Settings(cleaner="builtin"),
                                 runner=runner, max_cases=2, split=split)
    assert result["status"] == "complete"
    assert result["validation_mode"] == "fixture"
    assert result["metrics"]["candidate_visible"]["false_acceptance_rate"] == 1
    assert result["metrics"]["candidate_visible"]["false_rejection_rate"] == 0
    assert result["metrics"]["answer_then_compare"]["false_acceptance_rate"] == 0
    assert result["metrics"]["answer_then_compare"]["by_type"]["negation"]["samples"] == 2
    assert result["evaluation_version"] == EVALUATION_VERSION
    events = [json.loads(line) for line in (tmp_path / "run/evaluations.jsonl").read_text().splitlines()]
    for event in events:
        assert event["evaluation_contract_sha256"] == result["evaluation_contract_sha256"]
        if event["method"] == "answer_then_compare":
            assert event["judgment"] is None
            assert set(event["comparison"]) == {"agreement", "task_relevant", "question_quality", "reason"}
            assert event["derived_decision"]["comparison_verified_image"] is False
            assert event["derived_decision"]["visual_answerability_source"] == "independent_answer.answerable"
            assert event["accepted"] == event["derived_decision"]["accepted"]
        else:
            assert event["comparison"] is None and event["derived_decision"] is None
    calls = len(runner.calls)
    evaluate_benchmark(prepared, tmp_path / "run", Settings(cleaner="builtin"),
                        runner=runner, max_cases=2, split=split)
    assert len(runner.calls) == calls


@pytest.mark.parametrize("answerable,agreement,relevant,quality,accepted", [
    (True, True, True, 5, True),
    (False, True, True, 5, False),
    (True, False, True, 5, False),
    (True, True, False, 5, False),
    (True, True, True, 3, False),
])
def test_text_comparison_combines_real_image_answerability_without_fake_visual_judgment(
        answerable, agreement, relevant, quality, accepted):
    independent = IndependentAnswer(answerable=answerable, answer="正位", reason="Synthetic image response")
    comparison = TextComparison(agreement=agreement, task_relevant=relevant, question_quality=quality,
                                reason="Synthetic text agreement for 正位 versus 正位/侧位")
    result = _comparison_decision(independent, comparison)
    assert result["accepted"] is accepted
    assert result["independent_answerable"] is answerable
    assert result["comparison_verified_image"] is False
    assert not {"evidence_supported", "visually_answerable", "answer_consistent"} & comparison.model_dump().keys()


@pytest.mark.parametrize("mutation", ["legacy_invocation", "legacy_events", "schema", "aggregation", "version"])
def test_old_or_changed_comparison_contract_cannot_resume(tmp_path, monkeypatch, mutation):
    import finetune_data_lab.benchmark as benchmark
    prepared, _, split = make_prepared(tmp_path)
    run = tmp_path / "run"
    evaluate_benchmark(prepared, run, Settings(), runner=FixtureRunner(), max_cases=2, split=split)
    invocation_path = run / "invocation.json"
    if mutation == "legacy_invocation":
        invocation = read_json(invocation_path)
        for field in ("evaluation_version", "evaluation_contract", "evaluation_contract_sha256"):
            invocation.pop(field)
        write_json(invocation_path, invocation)
    elif mutation == "legacy_events":
        events_path = run / "evaluations.jsonl"
        events = [json.loads(line) for line in events_path.read_text().splitlines()]
        for event in events:
            event.pop("evaluation_version")
            event.pop("evaluation_contract_sha256")
        events_path.write_text("".join(json.dumps(event) + "\n" for event in events))
    elif mutation == "schema":
        monkeypatch.setattr(TextComparison, "model_json_schema", classmethod(lambda cls, **kwargs: {"changed": True}))
    elif mutation == "aggregation":
        monkeypatch.setattr(benchmark, "COMPARISON_AGGREGATION",
                            benchmark.COMPARISON_AGGREGATION | {"minimum_question_quality": 5})
    else:
        monkeypatch.setattr(benchmark, "EVALUATION_VERSION", "next-evaluation-version")
    frozen = _asset_snapshot(run)
    runner = FixtureRunner()
    with pytest.raises(ValueError, match="Benchmark resume"):
        evaluate_benchmark(prepared, run, Settings(), runner=runner, max_cases=2, split=split)
    assert runner.calls == []
    assert _asset_snapshot(run) == frozen


def test_budget_missing_decisions_are_not_correct_rejections(tmp_path):
    prepared, _, split = make_prepared(tmp_path)
    result = evaluate_benchmark(prepared, tmp_path / "run", Settings(cleaner="builtin"),
                                 runner=FixtureRunner(stop_after=1), max_cases=2, split=split)
    assert result["status"] == "partial"
    assert result["measured_decisions"] == 1
    assert result["paired_case_count"] == 0
    assert result["metrics"]["candidate_visible"]["false_acceptance_rate"] is None
    assert result["metrics"]["answer_then_compare"]["samples"] == 0


def test_integrity_and_changed_evaluation_reject_before_inference(tmp_path):
    prepared, _, split = make_prepared(tmp_path)
    runner = FixtureRunner()
    cases = read_json(prepared / "cases.json")
    cases[0]["reference_answer"] = "tampered"
    write_json(prepared / "cases.json", cases)
    with pytest.raises(ValueError, match="integrity"):
        evaluate_benchmark(prepared, tmp_path / "run", Settings(), runner=runner, max_cases=2, split=split)
    assert runner.calls == []


def test_injected_runner_never_claims_live_even_for_original_source(tmp_path):
    prepared, _, split = make_prepared(tmp_path)
    preparation = read_json(prepared / "preparation.json")
    preparation["provenance"]["status"] = "original_osf_verified"
    write_json(prepared / "preparation.json", preparation)
    report = evaluate_benchmark(prepared, tmp_path / "run", Settings(),
                                runner=FixtureRunner(), max_cases=2, split=split)
    assert report["validation_mode"] == "fixture"
    assert report["model_provenance"]["visual_judge"]["backend"] == "fixture"


def test_changed_model_provenance_fails_resume(tmp_path):
    prepared, _, split = make_prepared(tmp_path)
    evaluate_benchmark(prepared, tmp_path / "run", Settings(),
                        runner=FixtureRunner(), max_cases=2, split=split)
    path = tmp_path / "run" / "model_provenance.json"
    identity = read_json(path)
    identity["model_provenance"]["visual_judge"]["adapter_version"] = "changed"
    write_json(path, identity)
    runner = FixtureRunner()
    with pytest.raises(ValueError, match="provenance"):
        evaluate_benchmark(prepared, tmp_path / "run", Settings(),
                            runner=runner, max_cases=2, split=split)
    assert runner.calls == []


def test_safe_download_and_cached_checksum(tmp_path):
    with pytest.raises(ValueError, match="host"):
        _fetch("http://127.0.0.1/private")
    path = tmp_path / "cache.json"
    path.write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        _source_file(path, "https://osf.io/download/example/", "0" * 64)


def test_unavailable_original_source_is_explicit_not_mirror_success(tmp_path, monkeypatch):
    import finetune_data_lab.benchmark as benchmark
    monkeypatch.setattr(benchmark, "_fetch", lambda *args, **kwargs: b'{"data":{"id":"wrong-project"}}')
    result = prepare_vqarad(tmp_path / "unavailable")
    assert result["status"] == "unavailable"
    assert not result["live_baseline_verified"]
    assert result["model_calls"] == 0


def test_selection_preserves_pairs_and_error_type_coverage():
    cases = []
    for index, kind in enumerate(("negation", "laterality", "view_conflict", "negation")):
        cases += [{"reference_id": str(index), "id": f"{index}-{expected}", "split": "holdout",
                   "negative_type": kind, "pixel_sha256": str(index), "expected_accept": expected}
                  for expected in (True, False)]
    selected = _select_cases(cases, "holdout", 6)
    assert len(selected) == 6
    assert {c["negative_type"] for c in selected} == {"negation", "laterality", "view_conflict"}
    assert selected == _select_cases(list(reversed(cases)), "holdout", 6)
    with pytest.raises(ValueError, match="even"):
        _select_cases(cases, "holdout", 3)


def test_metrics_count_errors_separately_with_null_denominators():
    metrics = _metrics([{"method": "candidate_visible", "expected_accept": True,
                         "accepted": False, "negative_type": "laterality"}])
    assert metrics["candidate_visible"]["false_rejections"] == 1
    assert metrics["candidate_visible"]["false_rejection_rate"] == 1
    assert metrics["candidate_visible"]["false_acceptance_rate"] is None
    assert metrics["answer_then_compare"]["samples"] == 0
