"""Seeded adapter boundaries with recorded responses; no live model acceptance."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from finetune_data_lab import uls_voi_seeded_quality as module
from finetune_data_lab import quality_protocol as engine
from finetune_data_lab.ai import ModelError
from finetune_data_lab.localization_metrics import score_predictions
from finetune_data_lab.storage import read_json, write_json
from test_uls_voi_quality import RecordedRunner, VALID, settings
from test_uls_voi_seeded import fixed as seeded_fixed

seeded, legacy = module.seeded, module.legacy


@pytest.fixture
def fixed(seeded_fixed, monkeypatch, tmp_path):
    args, ct, mask, header, _ = seeded_fixed

    def unique_volume(root, pair):
        index = int(pair["source_lesion_id"].split("_")[1]) - 100
        # Lightweight synthetic read-only volume views produce nine distinct PNGs.
        plane = ct[:, :, 64] + index * 37
        return np.broadcast_to(plane[:, :, None], seeded.SHAPE), mask, header

    monkeypatch.setattr(seeded, "_read_pair", unique_volume)
    package = tmp_path / "seeded"
    assert seeded.build_seeded(*args, package)["accepted"] == 9
    monkeypatch.setattr(module, "PACKAGE_MANIFEST", legacy.batch._hash(package / "manifest.json"))
    RecordedRunner.queue = []; RecordedRunner.requests = []
    return (*args, package)


def config(**changes):
    return settings(**({"max_model_calls": 9} | changes))


def run(fixed, tmp_path, **changes):
    output = tmp_path / "evaluation"
    report = module.run_seeded_quality(*fixed, output, config(**changes), runner_factory=RecordedRunner)
    return output, report


def verify(fixed, output, **changes):
    return module.verify_seeded_quality(*fixed, output, config(**changes))


def resign(output):
    completion = read_json(output / "completion.json")
    completion["artifacts"] = legacy._inventory(output)
    write_json(output / "completion.json", completion)


def test_actual_parent_and_seeded_rederivation_clean_payload_and_all_nine(fixed, tmp_path, monkeypatch):
    calls = []; actual = seeded.verify_seeded

    def observe(*args):
        calls.append(args[-1]); return actual(*args)

    monkeypatch.setattr(seeded, "verify_seeded", observe)
    parent_before = engine.snapshot(fixed[4]); source_before = engine.snapshot(fixed[0])
    seed_before = engine.snapshot(fixed[5])
    output, report = run(fixed, tmp_path)
    assert calls == [fixed[5]]  # Real source/parent/seed verification, not a checksum stub.
    assert report["metrics"]["reference_count"] == report["metrics"]["valid_count"] == 9
    assert report["selected_ids"] == list(module.SELECTED_IDS)
    assert report["version"] == module.VERSION and report["policy_contract"] == module.contract()
    assert report["point_consistency"]["point_containing_prediction_count"] == 9
    assert report["seeded_task_scope"]["conditioning_required"]
    assert not report["seeded_task_scope"]["paired_single_variable_comparison"]
    assert not report["seeded_task_scope"]["arbitrary_point_generalization_verified"]
    assert report["clinical_truth_established"] is report["training_eligible"] is False
    assert report["qualified_training_rows"] == report["negative_references"] == 0
    assert len(RecordedRunner.requests) == 9
    images = []
    for request in RecordedRunner.requests:
        assert request["system"] == module.SYSTEM
        assert "要求仅对应 bbox 字段" in request["system"]
        assert "来源mask中经验证" not in request["system"]
        assert json.loads(request["user"]) == {"question": seeded.QUESTION}
        assert "[502,502]" in request["user"]
        assert not any(private in request["user"] for private in
                       ("sample-", "bone_", "reference_mask", "source_k_index", "pixel_bbox", "segmented_pixels"))
        assert len(request["images"]) == 1
        image = request["images"][0]
        assert Path(image.path).stem == image.sha256
        images.append(image.sha256)
    assert len(set(images)) == 9
    assert verify(fixed, output)["new_model_calls"] == 0
    assert engine.snapshot(fixed[0]) == source_before and engine.snapshot(fixed[4]) == parent_before
    assert engine.snapshot(fixed[5]) == seed_before


def test_completed_recovery_keeps_all_evidence_without_backend_constructor(fixed, tmp_path):
    output, original = run(fixed, tmp_path)
    before = engine.snapshot(output)

    def forbidden(*a):
        raise AssertionError("No backend constructor allowed for completed recovery")

    resumed = module.run_seeded_quality(*fixed, output, config(), resume=True, runner_factory=forbidden)
    assert resumed == original and engine.snapshot(output) == before
    assert len(RecordedRunner.requests) == 9


def test_point_excluding_valid_box_is_only_a_sidecar_not_filtered_or_repaired(fixed, tmp_path):
    outside = VALID | {"bbox": [100, 100, 300, 300]}
    RecordedRunner.queue = [outside] + [copy.deepcopy(VALID) for _ in range(8)]
    output, report = run(fixed, tmp_path)
    assert report["metrics"]["valid_count"] == report["metrics"]["reference_count"] == 9
    assert report["rows"][0]["response"]["bbox"] == outside["bbox"]
    assert report["metrics"]["rows"][0]["prediction_bbox"] == outside["bbox"]
    assert report["point_consistency"]["point_excluding_prediction_count"] == 1
    assert report["point_consistency"]["rows"][0]["task_point_inconsistency"] == "valid_box_excludes_given_point"
    assert report["training_eligible"] is False and verify(fixed, output)["status"] == "passed"


@pytest.mark.parametrize("response,expected", [(VALID | {"bbox": None}, "abstain"),
    (VALID | {"bbox": [600, 700, 100, 200]}, "invalid"),
    (ModelError("synthetic known model error"), "error")])
def test_nonvalid_predictions_keep_nine_denominator_and_null_point_state(fixed, tmp_path, response, expected):
    RecordedRunner.queue = [response] + [copy.deepcopy(VALID) for _ in range(8)]
    output, report = run(fixed, tmp_path)
    assert report["metrics"]["reference_count"] == 9
    assert report["metrics"][expected + "_count"] == 1
    assert report["point_consistency"]["not_assessable_prediction_count"] == 1
    assert report["point_consistency"]["point_excluding_prediction_count"] == 0
    assert report["point_consistency"]["rows"][0]["prediction_contains_task_point"] is None
    assert verify(fixed, output)["status"] == "passed"


def test_budget_stop_does_not_shrink_nine_reference_population(fixed, tmp_path):
    output, report = run(fixed, tmp_path, max_model_calls=1)
    assert report["metrics"]["reference_count"] == 9 and report["metrics"]["missing_count"] == 8
    assert report["model_usage"]["model_calls"] == 1
    assert report["point_consistency"]["not_assessable_prediction_count"] == 8
    assert verify(fixed, output, max_model_calls=1)["status"] == "passed"


def test_unknown_interruption_does_not_repurchase_same_point_conditioned_request(fixed, tmp_path):
    RecordedRunner.queue = [KeyboardInterrupt()]
    output = tmp_path / "evaluation"
    with pytest.raises(KeyboardInterrupt):
        module.run_seeded_quality(*fixed, output, config(), runner_factory=RecordedRunner)
    report = module.run_seeded_quality(*fixed, output, config(), resume=True, runner_factory=RecordedRunner)
    assert len(RecordedRunner.requests) == report["model_usage"]["model_calls"] == 9
    assert report["metrics"]["error_count"] == report["unknown_dispatches_not_repurchased"] == 1
    assert report["metrics"]["reference_count"] == 9
    assert report["point_consistency"]["not_assessable_prediction_count"] == 1
    assert verify(fixed, output)["status"] == "passed"


@pytest.mark.parametrize("box,expected", [([502, 502, 600, 600], True), ([400, 400, 502, 502], True),
    ([400, 400, 501, 600], False), ([503, 400, 600, 600], False), ([400, 503, 600, 600], False)])
def test_point_containment_closed_continuous_edges_and_outside_counterexamples(box, expected):
    refs = [{"id": "synthetic", "reference_bbox": [400, 400, 600, 600]}]
    report = {"metrics": score_predictions(refs, [{"id": "synthetic", "status": "prediction", "answer": json.dumps(box)}])}
    sidecar = module.point_consistency(refs, report)
    assert sidecar["rows"][0]["prediction_contains_task_point"] is expected
    assert "<=xmax" in sidecar["rule"] and "closed continuous" in sidecar["rule"]


@pytest.mark.parametrize("status", ["invalid", "abstain", "empty", "error", "missing"])
def test_nonvalid_point_state_is_not_misreported_as_excluding_target(status):
    refs = [{"id": "synthetic"}]
    report = {"metrics": {"rows": [{"id": "synthetic", "status": status, "prediction_bbox": None}]}}
    sidecar = module.point_consistency(refs, report)
    assert sidecar["rows"][0]["prediction_contains_task_point"] is None
    assert sidecar["point_excluding_prediction_count"] == 0 and sidecar["not_assessable_prediction_count"] == 1


@pytest.mark.parametrize("which", ["source", "parent", "seeded", "metadata"])
def test_input_mutation_blocks_dispatch_or_recovery(fixed, tmp_path, which):
    path = {"source": fixed[0] / "manifest.json", "parent": fixed[4] / "accepted.jsonl",
            "seeded": fixed[5] / "accepted.jsonl", "metadata": fixed[1]}[which]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        run(fixed, tmp_path)
    assert RecordedRunner.requests == []


def test_completed_resume_detects_seed_asset_mutation_after_authentication(fixed, tmp_path, monkeypatch):
    output, _ = run(fixed, tmp_path)
    original = engine.Protocol._check

    def mutate_after_check(self, *args):
        value = original(self, *args)
        (fixed[5] / "unplanned-after-auth.txt").write_text("synthetic race")
        return value

    monkeypatch.setattr(engine.Protocol, "_check", mutate_after_check)
    with pytest.raises(ValueError, match="protected baseline changed"):
        module.run_seeded_quality(*fixed, output, config(), resume=True, runner_factory=RecordedRunner)
    assert len(RecordedRunner.requests) == 9


def test_repinning_report_cannot_forge_point_consistency(fixed, tmp_path):
    output, _ = run(fixed, tmp_path)
    report = read_json(output / "report.json")
    report["point_consistency"]["point_containing_prediction_count"] = 0
    write_json(output / "report.json", report); resign(output)
    with pytest.raises(ValueError, match="report/results disagree"):
        verify(fixed, output)


@pytest.mark.parametrize("output_kind", ["in_seeded", "seeded_ancestor", "alias"])
def test_seeded_asset_is_protected_from_run_output_overlap(fixed, tmp_path, output_kind):
    output = fixed[5] / "evaluation" if output_kind == "in_seeded" else tmp_path
    if output_kind == "alias":
        output = tmp_path / "alias"; output.symlink_to(fixed[5], target_is_directory=True)
    with pytest.raises(ValueError):
        module.run_seeded_quality(*fixed, output, config(), runner_factory=RecordedRunner)
    assert RecordedRunner.requests == []


@pytest.mark.parametrize("changes", [{"max_model_calls": 10}, {"max_total_tokens": 300001},
    {"retries": 1}, {"codex_timeout_seconds": 301}])
def test_budget_and_retry_expansion_fail_without_calls(fixed, tmp_path, changes):
    with pytest.raises(ValueError, match="Quality requires"):
        run(fixed, tmp_path, **changes)
    assert RecordedRunner.requests == []


def test_new_contract_pins_new_resolver_and_unmodified_engine_closure():
    identity = module.contract()
    assert identity["question"] == seeded.QUESTION
    assert identity["version"] == module.VERSION
    assert set(identity["implementation_sha256"]) == set(seeded.IMPLEMENTATIONS) | {
        "quality_protocol.py", "uls_voi_seeded_quality.py"}
    assert identity["parent_quality_contract"] == legacy.contract()
    assert identity["seeded_candidate_contract"] == seeded.contract()
    assert module.SeededProtocol.run_quality is engine.Protocol.run_quality
    assert module.SeededProtocol.verify_quality is engine.Protocol.verify_quality
