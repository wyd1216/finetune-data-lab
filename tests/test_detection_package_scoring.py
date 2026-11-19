"""Test protocol translation only; synthetic labels and an explicit verifier stub."""
import json

import pytest

from finetune_data_lab.cli import main
from finetune_data_lab.detection_package_scoring import score_detection_package


def material(tmp_path, monkeypatch):
    package = tmp_path / "synthetic-package"
    package.mkdir()
    (package / "manifest.json").write_text('{"synthetic_only":true}')
    rows = [
        {"id": "p", "evidence_id": "synthetic-positive", "split": "train",
         "qa": {"answer": '{"state":"localized","bbox":[100,200,300,400]}'},
         "supervision": {"reference_state": "present", "synthetic_only": True}},
        {"id": "n", "evidence_id": "synthetic-normal", "split": "train",
         "qa": {"answer": '{"state":"no_target"}'},
         "supervision": {"reference_state": "absent", "synthetic_only": True}},
    ]
    (package / "accepted.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    verified = []
    def stub(path):
        assert path == package
        verified.append(path)
        return {"valid": True, "schema_version": 7}
    monkeypatch.setattr("finetune_data_lab.export.verify_export", stub)
    predictions = tmp_path / "predictions.jsonl"
    return package, predictions, verified


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_public_command_scores_semantic_json_without_confusing_absence_and_abstention(tmp_path, monkeypatch, capsys):
    package, predictions, verified = material(tmp_path, monkeypatch)
    write_rows(predictions, [
        {"id": "p", "answer": '{ "bbox": [100, 200, 300, 400], "state": "localized" }'},
        {"id": "n", "answer": '{ "state": "abstain" }'},
    ])
    output = tmp_path / "score.json"
    assert main(["score-detection-package", str(package), "--predictions", str(predictions), "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert verified == [package]
    assert report["metrics"]["localization_metrics"]["mean_iou_all_present_references"] == 1
    presence = report["metrics"]["presence_metrics"]
    assert presence["true_negative_count"] == 0
    assert presence["absent_prediction_state_counts"]["abstain"] == 1
    assert report["reference_truth_medically_verified"] is False


@pytest.mark.parametrize("answer", [
    "[100,200,300,400]",  # A valid legacy box is an invalid schema-7 answer.
    '{"state":"no_target","bbox":null}',
    '{"state":"localized","bbox":[true,200,300,400]}',
    '{"state":"localized","bbox":[100.0,200,300,400]}',
    '{"state":"localized","bbox":[100,200,300,400],"diagnosis":"invented"}',
    '{"state":"no_target","state":"localized","bbox":[100,200,300,400]}',
])
def test_rejected_structured_output_cannot_be_reinterpreted_as_a_valid_box(tmp_path, monkeypatch, answer):
    package, predictions, _ = material(tmp_path, monkeypatch)
    write_rows(predictions, [{"id": "p", "answer": answer}, {"id": "n", "answer": '{"state":"no_target"}'}])
    report = score_detection_package(package, predictions, tmp_path / "score.json")
    assert report["metrics"]["prediction_state_counts"]["invalid"] == 1
    assert report["metrics"]["localization_metrics"]["mean_iou_all_present_references"] == 0
    assert report["metrics"]["presence_metrics"]["true_negative_count"] == 1
    assert len(report["protocol_errors"]) == 1


def test_error_empty_and_missing_remain_nondecisions(tmp_path, monkeypatch):
    package, predictions, _ = material(tmp_path, monkeypatch)
    write_rows(predictions, [{"id": "p", "answer": ""}, {"id": "n", "state": "error", "error_reason": "synthetic timeout"}])
    report = score_detection_package(package, predictions, tmp_path / "score.json")
    assert report["metrics"]["prediction_state_counts"]["empty"] == 1
    assert report["metrics"]["prediction_state_counts"]["error"] == 1
    assert report["metrics"]["presence_metrics"]["true_negative_count"] == 0
    predictions.write_text("")
    report = score_detection_package(package, predictions, tmp_path / "missing-score.json")
    assert report["metrics"]["prediction_state_counts"]["missing"] == 2


def test_package_and_existing_reports_cannot_be_modified_by_scoring(tmp_path, monkeypatch):
    package, predictions, _ = material(tmp_path, monkeypatch)
    predictions.write_text("")
    before = {p: p.read_bytes() for p in package.iterdir()}
    with pytest.raises(ValueError, match="outside"):
        score_detection_package(package, predictions, package / "score.json")
    output = tmp_path / "existing.json"
    output.write_text("preserve existing result")
    with pytest.raises(FileExistsError):
        score_detection_package(package, predictions, output)
    assert before == {p: p.read_bytes() for p in package.iterdir()}
    assert output.read_text() == "preserve existing result"
