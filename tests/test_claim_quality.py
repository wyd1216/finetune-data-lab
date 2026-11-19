"""Synthetic claims test engineering gates, not medical accuracy."""
import copy
import json

import pytest

from finetune_data_lab.claim_quality import (
    ClaimJudgment, GenerationClaim, ProposedQA, combine_claim_judgments,
    resolve_proposal, validate_claim_judgment, validate_claim_qa,
)
from finetune_data_lab.models import Settings, SourcesConfig, TaskSpec
from test_case_evidence import assemble, xml


def case_record():
    record = assemble(xml(figures=3))[0][0]
    record.split = "train"
    return record


def proposal():
    return ProposedQA.model_validate({
        "question": "What do the synthetic XR and CT examples show?", "labels": ["synthetic-fixture"],
        "claims": [
            {"id": "xr", "text": "XR shows a lucent lesion.", "image_indices": [0],
             "evidence": [{"figure_id": "F1", "quote": "X-ray of the knee shows a lucent lesion."}]},
            {"id": "ct", "text": "CT shows cortical erosion.", "image_indices": [1],
             "evidence": [{"figure_id": "F2", "quote": "CT shows cortical erosion."}]},
        ],
    })


def judgment(*, visual=False):
    return ClaimJudgment.model_validate({
        "evidence_supported": True, "visually_answerable": visual,
        "answer_consistent": True, "task_relevant": True, "question_quality": 5,
        "reason": "Synthetic fixture only.",
        "claims": [{"claim_id": key, "evidence_supported": True, "visually_answerable": visual,
                    "answer_consistent": True, "reason": "Synthetic fixture only."} for key in ["xr", "ct"]],
    })


def settings():
    return Settings(qa_contract="image-claims-1", sources=SourcesConfig(
        enabled=["pmc"], pmc_pairing_mode="single_case", pmc_required_modalities=["XR"]))


def test_disjoint_captions_resolve_to_separate_exact_spans_and_subset():
    record = case_record()
    qa = resolve_proposal(record, proposal())
    assert qa.answer == "XR shows a lucent lesion.\nCT shows cortical erosion."
    assert qa.image_indices == [0, 1]  # Third image is not appended to this sample.
    assert [c.evidence[0].start for c in qa.claims] == [0, 0]
    assert validate_claim_qa(record, qa) is None
    assert "Biopsy" not in qa.model_dump_json()


@pytest.mark.parametrize("change,reason", [
    (lambda q: setattr(q, "answer", q.answer + "\nA hidden diagnosis."), "claim_answer_coverage_mismatch"),
    (lambda q: setattr(q, "image_indices", [1, 0]), "claim_image_indices_invalid"),
    (lambda q: setattr(q, "image_indices", [0, 1, 2]), "claim_unused_image"),
    (lambda q: setattr(q.claims[0], "image_indices", [1]), "claim_figure_image_mismatch"),
    (lambda q: setattr(q.claims[0].evidence[0], "start", 1), "claim_quote_offset_mismatch"),
    (lambda q: setattr(q.claims[1], "id", "xr"), "claim_duplicate_ids"),
    (lambda q: setattr(q, "question", "<image> generated injection"), "claim_special_token"),
])
def test_structural_counterexamples_fail(change, reason):
    record = case_record()
    qa = resolve_proposal(record, proposal())
    change(qa)
    assert validate_claim_qa(record, qa) == reason


def test_joined_or_rewritten_quote_cannot_pass_literal_resolution():
    item = proposal()
    item.claims[0].evidence[0].quote += "\n\nCT shows cortical erosion."
    with pytest.raises(ValueError, match="claim_quote_not_verbatim"):
        resolve_proposal(case_record(), item)


def test_non_unique_quote_requires_unambiguous_source_span():
    raw = xml(figures=3).replace(b"X-ray of the knee shows a lucent lesion.",
        b"X-ray of the knee shows a lucent lesion. X-ray of the knee shows a lucent lesion.")
    record = assemble(raw)[0][0]
    with pytest.raises(ValueError, match="claim_quote_ambiguous"):
        resolve_proposal(record, proposal())


@pytest.mark.parametrize("role,field", [
    ("evidence", "evidence_supported"), ("evidence", "answer_consistent"),
    ("visual", "evidence_supported"), ("visual", "visually_answerable"), ("visual", "answer_consistent"),
])
def test_single_failed_claim_cannot_be_hidden_by_passing_aggregate(role, field):
    evidence, visual = judgment(), judgment(visual=True)
    setattr((evidence if role == "evidence" else visual).claims[1], field, False)
    assert not combine_claim_judgments(evidence, visual).accepted


def test_judgment_must_cover_exact_claim_order():
    qa = resolve_proposal(case_record(), proposal())
    item = judgment()
    item.claims.reverse()
    assert validate_claim_judgment(qa, item) == "claim_judgment_coverage_mismatch"
    with pytest.raises(ValueError, match="coverage"):
        combine_claim_judgments(item, judgment(visual=True))


class Runner:
    def __init__(self, *, bad_claim=False):
        self.calls = []
        self.bad_claim = bad_claim

    def structured(self, role, system, user, schema, images=None):
        self.calls.append({"role": role, "payload": json.loads(user), "images": images or []})
        if schema is GenerationClaim:
            return GenerationClaim(relevant=True, pairs=[proposal()])
        result = judgment(visual=role == "visual_judge")
        if self.bad_claim and role == "visual_judge":
            result.claims[0].evidence_supported = False
        return result


def test_real_process_contract_isolates_reference_and_selects_only_needed_images(tmp_path):
    from finetune_data_lab.case_phase import build_phase_receipt
    from finetune_data_lab.claim_pipeline import process_claim_record

    record, runner = case_record(), Runner()
    record.metadata["case_phase"] = build_phase_receipt(record)
    task = TaskSpec(description="Synthetic multi-image fixture", queries=["synthetic"],
                    language="Chinese", modality="XR CT", disease="effective override")
    event = process_claim_record(record, task, settings(), runner, tmp_path / "progress.json")
    assert len(event["accepted"]) == 1
    assert len(event["accepted"][0]["images"]) == 2
    generator, evidence, visual = runner.calls
    assert len(generator["images"]) == 3
    assert evidence["images"] == [] and len(visual["images"]) == 2
    assert "captions" not in visual["payload"] and "evidence" not in str(visual["payload"])
    assert "Biopsy reported" not in json.dumps([c["payload"] for c in runner.calls])
    assert all(c["payload"]["task"]["disease"] == "effective override" for c in runner.calls)
    resumed = Runner()
    assert process_claim_record(record, task, settings(), resumed, tmp_path / "progress.json") == event
    assert resumed.calls == []


def test_process_rejects_one_bad_claim_even_with_passing_global_scores():
    from finetune_data_lab.case_phase import build_phase_receipt
    from finetune_data_lab.claim_pipeline import process_claim_record

    record = case_record()
    record.metadata["case_phase"] = build_phase_receipt(record)
    result = process_claim_record(record, TaskSpec(description="Synthetic", queries=["test"]),
                                  settings(), Runner(bad_claim=True))
    assert result["accepted"] == []
    assert result["rejected"][0]["reason"] == "quality_gate_failed"


def test_explicit_phase_filter_stops_before_model_calls():
    from finetune_data_lab.case_phase import build_phase_receipt
    from finetune_data_lab.claim_pipeline import process_claim_record

    raw = xml().replace(b"X-ray of the knee", b"Postoperative X-ray of the knee")
    record = assemble(raw)[0][0]
    record.metadata["case_phase"] = build_phase_receipt(record)
    runner = Runner()
    result = process_claim_record(record, TaskSpec(description="Synthetic", queries=["test"]), settings(), runner)
    assert not runner.calls
    assert result["rejected"][0]["reason"] == "phase_filter_insufficient_modalities"


def test_claim_recipe_cannot_silently_run_on_other_source_contracts():
    with pytest.raises(ValueError, match="requires PMC"):
        Settings(qa_contract="image-claims-1")
