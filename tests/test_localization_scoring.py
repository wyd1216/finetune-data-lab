"""Portable package/reference prediction scoring, using synthetic source bytes."""
import hashlib
import json

import pytest

from finetune_data_lab.cli import main
from finetune_data_lab.localization import build_localization_dataset
from finetune_data_lab.localization_scoring import score_localization_package
from test_localization_pipeline import material


def test_public_scoring_binds_frozen_reference_and_prediction_bytes(tmp_path, monkeypatch, capsys):
    _, index = material(tmp_path, monkeypatch)
    root = tmp_path / "run"
    build_localization_dataset(index, root, target=2)
    package = root / "dataset"
    before = {p: p.read_bytes() for p in package.rglob("*") if p.is_file()}
    accepted = [json.loads(line) for line in (package / "accepted.jsonl").read_text().splitlines()]
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("\n".join(json.dumps({"id": s["id"], "status": "prediction", "answer": s["qa"]["answer"]})
                                         for s in accepted) + "\n")
    output = tmp_path / "report.json"
    assert main(["score-localization", str(package), "--predictions", str(predictions), "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert report["metrics"]["mean_iou_all_references"] == 1
    assert report["metrics"]["reference_count"] == 2
    assert report["prediction_file_sha256"] == hashlib.sha256(predictions.read_bytes()).hexdigest()
    assert report["model_calls"] == 0 and report["independent_medical_validation"] == "not_established"
    assert before == {p: p.read_bytes() for p in before}
    with pytest.raises(FileExistsError):
        score_localization_package(package, predictions, output)


def test_scoring_cannot_write_into_package_or_replace_prediction_input(tmp_path, monkeypatch):
    _, index = material(tmp_path, monkeypatch)
    root = tmp_path / "run"
    build_localization_dataset(index, root, target=1)
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("")
    for output in (root / "dataset/new-report.json", predictions):
        with pytest.raises(ValueError, match="separate"):
            score_localization_package(root / "dataset", predictions, output)


@pytest.mark.parametrize("raw", ['{"id":"a","id":"b","status":"abstain"}', '{"id":"a","status":"prediction","answer":NaN}'])
def test_prediction_envelope_duplicate_fields_and_nonfinite_json_are_rejected(tmp_path, monkeypatch, raw):
    _, index = material(tmp_path, monkeypatch)
    root = tmp_path / "run"
    build_localization_dataset(index, root, target=1)
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(raw)
    output = tmp_path / "report.json"
    with pytest.raises(ValueError):
        score_localization_package(root / "dataset", predictions, output)
    assert not output.exists()
