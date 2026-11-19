"""Synthetic source-relative tests; no live or medical accuracy assertions."""
import hashlib
import json
import shutil

import pytest
from PIL import Image

from finetune_data_lab.ai import BudgetExceeded
from finetune_data_lab.claim_pipeline import EVIDENCE_JUDGE, VISUAL_JUDGE
from finetune_data_lab.claim_quality import ClaimJudgment
from finetune_data_lab.claims_benchmark import (
    caption_statement, evaluate_claim_benchmark, prepare_claim_benchmark, verify_claim_benchmark,
)
from finetune_data_lab.models import Settings, TaskSpec
from finetune_data_lab.storage import digest, read_json, write_json
from test_case_evidence import assemble, records, xml


def prepared(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    raw = xml()
    inputs = records(raw)
    for i, record in enumerate(inputs):
        path = source / f"image{i}.png"
        Image.new("RGB", (16, 16), ["red", "green"][i]).save(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        record.images[0].path, record.images[0].sha256 = str(path), sha
        record.metadata["image_provenance"] = [{"original_path": str(path),
            "original_sha256": sha, "original_format": "PNG", "delivered_sha256": sha, "conversion": "none"}]
    record = assemble(raw, inputs)[0][0]
    path = source / "article.xml"
    path.write_bytes(raw)
    output = tmp_path / "prepared"
    prepare_claim_benchmark([record], {record.id: path}, output,
        TaskSpec(description="Synthetic XR CT observations", modality="XR CT", queries=["fixture"]),
        provenance={"kind": "synthetic_fixture"})
    return output


class Runner:
    def __init__(self, limit=100, malformed=False):
        self.calls = []
        self.limit, self.malformed = limit, malformed

    @property
    def stats(self):
        return {"backend": "fixture", "model_calls": len(self.calls)}

    def structured(self, role, system, user, schema, images=None):
        if len(self.calls) >= self.limit:
            raise BudgetExceeded("Synthetic bounded stop")
        data = json.loads(user)
        assert "expected_source_supported" not in user and "reference_quote" not in user
        assert "Biopsy reported" not in user
        if role == "visual_judge":
            assert system == VISUAL_JUDGE and len(images) == 2
            assert "captions" not in data and "evidence" not in str(data)
            claims = data["claims"]
        else:
            assert system == EVIDENCE_JUDGE and images is None
            claims = data["qa"]["claims"]
        self.calls.append((role, data))
        verdicts = [{"claim_id": c["id"], "evidence_supported": "not" not in c["text"],
            "visually_answerable": role == "visual_judge", "answer_consistent": "not" not in c["text"],
            "reason": "Synthetic only"} for c in claims]
        if self.malformed:
            verdicts.reverse()
        return ClaimJudgment(evidence_supported=True, visually_answerable=role == "visual_judge",
            answer_consistent=True, task_relevant=True, question_quality=5, reason="Synthetic",
            claims=verdicts)

    def close(self):
        pass


def test_preparation_replays_from_original_and_remains_portable(tmp_path):
    root = prepared(tmp_path)
    report = verify_claim_benchmark(root)
    assert report["candidate_cases"] == 4 and report["reference_claims"] == 2
    cases = read_json(root / "cases.json")
    assert [c["expected_source_supported"] for c in cases] == [True, False, True, False]
    assert all(c["visual_truth"] is None and c["clinical_truth"] is None for c in cases)
    assert cases[0]["qa"] == cases[2]["qa"]  # Reused QA; distinct target claims.
    relocated = tmp_path / "relocated"
    root.rename(relocated)
    shutil.rmtree(tmp_path / "input")
    assert verify_claim_benchmark(relocated) == report


@pytest.mark.parametrize("caption", [
    "CT may show a lesion.", "CT shows no lesion.", "CT shows a possible lesion.",
    "CT shows osteosarcoma.", "CT shows a lesion and demonstrates edema.",
    "CT showing a lesion.", "shows a lesion.", "CT shows.",
    "Radiographs can show a lucent lesion.", "CT is expected to show a lesion.",
    "The lesion that CT shows is likely a cyst.", "CT did show a lesion.",
    "If CT shows erosion, further assessment is needed.",
])
def test_unsupported_semantics_do_not_create_negative_truth(caption):
    assert caption_statement(caption) is None


def test_negation_preserves_scope_and_original_wording():
    sentence = "CT demonstrates an expansile lesion with cortical thinning."
    assert caption_statement(sentence) == (sentence,
        "CT does not demonstrate an expansile lesion with cortical thinning.")


@pytest.mark.parametrize("tamper", ["label", "claim", "image", "document", "xml"])
def test_rehashed_metadata_cannot_override_original_reference(tmp_path, tamper):
    root = prepared(tmp_path)
    report = read_json(root / "preparation.json")
    cases, manifest = read_json(root / "cases.json"), read_json(root / "identity_manifest.json")
    if tamper == "label":
        cases[0]["expected_source_supported"] = False
    elif tamper == "claim":
        cases[0]["qa"]["claims"][0]["text"] = "Made-up diagnosis"
    elif tamper == "image":
        (root / manifest["images"][0]["image_name"]).write_bytes(b"broken")
    elif tamper == "document":
        manifest["source_documents"] = []
    else:
        row = read_json(root / "records.json")[0]
        path = root / row["xml_path"]
        path.write_bytes(path.read_bytes().replace(b"lucent", b"opaque"))
    write_json(root / "cases.json", cases)
    write_json(root / "identity_manifest.json", manifest)
    report.update(cases_digest=digest(cases), manifest_digest=digest(manifest))
    write_json(root / "preparation.json", report)
    with pytest.raises((ValueError, OSError)):
        verify_claim_benchmark(root)


def test_real_contract_isolation_metrics_and_no_call_resume(tmp_path):
    root, runner = prepared(tmp_path), Runner()
    run = tmp_path / "evaluation"
    report = evaluate_claim_benchmark(root, run, Settings(), runner=runner)
    assert report["status"] == "complete" and len(runner.calls) == 8
    assert report["validation_mode"] == "fixture"
    assert report["source_relative_metrics"]["false_acceptances"] == 0
    assert report["source_relative_metrics"]["false_rejections"] == 0
    assert report["independent_visual_accuracy"]["reference_denominator"] == 0
    second = Runner()
    again = evaluate_claim_benchmark(root, run, Settings(), runner=second)
    assert second.calls == []
    assert again["source_relative_metrics"] == report["source_relative_metrics"]


def test_budget_stop_is_missing_measurement_then_resume(tmp_path):
    root, run = prepared(tmp_path), tmp_path / "eval"
    report = evaluate_claim_benchmark(root, run, Settings(), runner=Runner(limit=1))
    assert report["status"] == "partial" and report["stop_reason"] == "BudgetExceeded"
    assert report["source_relative_metrics"]["missing_candidates"] == 3
    assert report["source_relative_metrics"]["negatives"] == 0
    assert report["source_relative_metrics"]["false_acceptance_rate"] is None
    runner = Runner()
    again = evaluate_claim_benchmark(root, run, Settings(), runner=runner)
    assert again["status"] == "complete" and len(runner.calls) == 7


def test_incomplete_claim_coverage_not_scored_as_correct_rejection(tmp_path):
    root = prepared(tmp_path)
    report = evaluate_claim_benchmark(root, tmp_path / "eval", Settings(), runner=Runner(malformed=True))
    assert report["status"] == "partial" and report["stop_reason"] == "ModelError"
    assert report["source_relative_metrics"]["measured_candidates"] == 0


def test_changed_resume_inputs_fail_before_call(tmp_path):
    root, run = prepared(tmp_path), tmp_path / "eval"
    evaluate_claim_benchmark(root, run, Settings(), runner=Runner())
    runner = Runner()
    with pytest.raises(ValueError, match="identical"):
        evaluate_claim_benchmark(root, run, Settings(), runner=runner, max_cases=6)
    assert not runner.calls


def test_invalid_event_history_cannot_change_score(tmp_path):
    root, run = prepared(tmp_path), tmp_path / "eval"
    evaluate_claim_benchmark(root, run, Settings(), runner=Runner())
    events = [json.loads(line) for line in (run / "evaluations.jsonl").read_text().splitlines()]
    events[0]["target_supported"] = False
    (run / "evaluations.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    with pytest.raises(ValueError, match="history"):
        evaluate_claim_benchmark(root, run, Settings(), runner=Runner())


@pytest.mark.parametrize("operation", ["reverse", "missing", "remove"])
def test_rehashed_original_image_mapping_cannot_lose_order_or_coverage(tmp_path, operation):
    root = prepared(tmp_path)
    rows = read_json(root / "records.json")
    metadata = rows[0]["record"]["metadata"]
    if operation == "reverse":
        metadata["image_provenance"].reverse()
    elif operation == "missing":
        metadata["image_provenance"].pop()
    else:
        metadata.pop("image_provenance")
    write_json(root / "records.json", rows)
    report = read_json(root / "preparation.json")
    report["records_digest"] = digest(rows)
    write_json(root / "preparation.json", report)
    with pytest.raises(ValueError, match="provenance|originals"):
        verify_claim_benchmark(root)
