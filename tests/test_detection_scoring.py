"""Synthetic declared references; these tests establish no medical labels."""
import hashlib
import json

import pytest

from finetune_data_lab.cli import main
from finetune_data_lab.detection_scoring import score_detection_files


def inputs(tmp_path):
    references = tmp_path / "references.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    rows = [
        {"id": "source-positive", "reference_state": "present", "reference_bbox": [100, 200, 300, 400],
         "target_scope": "synthetic-only", "reference_evidence": {"method": "synthetic-test-fixture"}},
        {"id": "source-normal", "reference_state": "absent", "target_scope": "synthetic-only",
         "reference_evidence": {"method": "synthetic-test-fixture"}},
    ]
    references.write_text("".join(json.dumps(row) + "\n" for row in rows))
    predictions.write_text(json.dumps({"id": "source-positive", "state": "localized", "answer": "[100,200,300,400]"}) + "\n"
                           + json.dumps({"id": "source-normal", "state": "abstain"}) + "\n")
    return references, predictions


def test_public_cli_hashes_exact_declared_inputs_without_claiming_reference_truth(tmp_path, monkeypatch, capsys):
    references, predictions = inputs(tmp_path)
    import socket
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: pytest.fail("unexpected network"))
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (references, predictions)}
    output = tmp_path / "scores.json"
    assert main(["score-detection", "--references", str(references), "--predictions", str(predictions), "--output", str(output)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(output.read_text())
    assert report["reference_truth_verified_by_this_scorer"] is False
    assert report["reference_file_sha256"] == hashlib.sha256(references.read_bytes()).hexdigest()
    assert report["prediction_file_sha256"] == hashlib.sha256(predictions.read_bytes()).hexdigest()
    assert report["model_calls"] == report["network_requests"] == 0
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before}
    with pytest.raises(FileExistsError):
        score_detection_files(references, predictions, output)


@pytest.mark.parametrize("payload", [
    '{"id":"source-normal","state":"abstain","state":"no_target"}\n',
    '{"id":"source-normal","state":"localized","answer":NaN}\n',
])
def test_ambiguous_json_cannot_silently_change_abstention_to_a_negative_answer(tmp_path, payload):
    references, predictions = inputs(tmp_path)
    predictions.write_text(payload)
    output = tmp_path / "unpublished.json"
    with pytest.raises(ValueError):
        score_detection_files(references, predictions, output)
    assert not output.exists()


def test_scores_cannot_change_the_inventory_of_a_frozen_input_package(tmp_path):
    references, predictions = inputs(tmp_path)
    (tmp_path / "manifest.json").write_text('{"synthetic_only":true}')
    with pytest.raises(ValueError, match="manifest-bound"):
        score_detection_files(references, predictions, tmp_path / "must-not-be-added.json")
    assert not (tmp_path / "must-not-be-added.json").exists()


def test_a_dangling_output_symlink_is_not_followed(tmp_path):
    references, predictions = inputs(tmp_path)
    link = tmp_path / "score-link.json"
    link.symlink_to(tmp_path / "new-target.json")
    with pytest.raises(ValueError, match="symlink"):
        score_detection_files(references, predictions, link)
    assert not (tmp_path / "new-target.json").exists()
