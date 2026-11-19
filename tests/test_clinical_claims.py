"""Synthetic contract checks only; colored fixtures are not medical validation."""
import hashlib
import json

import pytest
from PIL import Image

from finetune_data_lab.case_evidence import assemble_single_case
from finetune_data_lab.case_phase import build_phase_receipt
from finetune_data_lab.claim_pipeline import (
    claim_generation_contract, claim_prompt_version, claim_runtime, process_claim_record,
    validate_claim_generation_contract,
)
from finetune_data_lab.claim_quality import (
    AcceptedClaimSample2, ClaimJudgment2, ClaimQA, GenerationClaim2, ProposedQA2,
    claim_types, combine_claim_judgments, resolve_proposal, validate_claim_qa,
)
from finetune_data_lab.export import export_dataset, verify_export
from finetune_data_lab.models import ImageRef, Settings, SourcesConfig, TaskSpec
from finetune_data_lab.quality import group_and_split
from test_case_evidence import XML_URL, records, xml
from test_claim_export import claim_fixture


CONTRACT = "image-claims-2"


def clinical_fixture(tmp_path, *, modality="XR", figures=1):
    raw = xml(figures=figures)
    if modality == "CT":
        raw = raw.replace(b"X-ray of the knee shows a lucent lesion.", b"CT of the knee shows a lucent lesion.")
    if modality == "MRI":
        raw = raw.replace(b"X-ray of the knee shows a lucent lesion.", b"MRI of the knee shows a low-signal lesion.")
    figure_records = records(raw)
    tmp_path.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(figure_records):
        path = tmp_path / f"fixture-{index}.png"
        Image.new("RGB", (16, 12), (80 + index * 40, 10, 120)).save(path)
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        source.images = [ImageRef(path=str(path), sha256=checksum)]
        source.metadata["image_provenance"] = [{"original_path": str(path), "original_sha256": checksum,
            "original_format": "PNG", "delivered_sha256": checksum, "conversion": "none"}]
    rows, issues = assemble_single_case(raw, figure_records, xml_url=XML_URL, version="pmc-single-case-4")
    assert not issues and len(rows) == 1
    record = group_and_split(rows, ratios=(1., 0., 0.))[0]
    record.metadata["case_phase"] = build_phase_receipt(record)
    caption = record.metadata["case_linkage"]["figures"][0]["caption"]
    proposal = ProposedQA2(question="Describe the visible lesion appearance.", labels=["synthetic-only"],
        claims=[{"id": "lesion", "text": caption, "image_indices": [0],
                 "evidence": [{"figure_id": "F1", "quote": caption}]}])
    qa = resolve_proposal(record, proposal, contract=CONTRACT)
    task = TaskSpec(description="Synthetic visible lesion observations", queries=["synthetic"],
                    modality=modality, disease="bone lesion", population="human", language="en", target_count=1)
    config = Settings(qa_contract=CONTRACT, sources=SourcesConfig(enabled=["pmc"], pmc_pairing_mode="single_case"),
                      split_ratios=(1., 0., 0.))
    return record, proposal, qa, task, config


def verdict(qa, *, visual=False):
    return ClaimJudgment2(evidence_supported=True, visually_answerable=visual, answer_consistent=True,
        task_relevant=True, question_quality=5, reason="Synthetic engineering fixture only.",
        claims=[{"claim_id": c.id, "evidence_supported": True, "visually_answerable": visual,
                 "answer_consistent": True, "reason": "Synthetic engineering fixture only."} for c in qa.claims])


class Runner:
    def __init__(self, proposal, *, reject_first=False):
        self.proposal = proposal
        self.reject_first = reject_first
        self.calls = []

    @property
    def stats(self):
        return {"backend": "fixture", "model_calls": len(self.calls)}

    def structured(self, role, system, user, schema, images=None):
        payload = json.loads(user)
        self.calls.append((role, system, payload, images or []))
        if role == "generator":
            proposal = self.proposal.model_copy(deep=True)
            if len(self.calls) > 1:
                proposal.claims[0].text = "A visible lesion is present at the knee."
            return schema(relevant=True, pairs=[proposal])
        candidate = payload.get("qa", payload)
        result = schema(evidence_supported=True, visually_answerable=role == "visual_judge",
            answer_consistent=True, task_relevant=True, question_quality=5, reason="Synthetic only.",
            claims=[{"claim_id": c["id"], "evidence_supported": True,
                "visually_answerable": role == "visual_judge", "answer_consistent": True,
                "reason": "Synthetic only."} for c in candidate["claims"]])
        if self.reject_first and role == "visual_judge" and len(self.calls) == 3:
            result.claims[0].evidence_supported = False
        return result


@pytest.mark.parametrize("modality", ["XR", "CT", "MRI"])
def test_one_supported_image_and_one_atomic_claim_are_explicitly_versioned(tmp_path, modality):
    record, proposal, qa, task, settings = clinical_fixture(tmp_path, modality=modality)
    assert validate_claim_qa(record, qa, contract=CONTRACT) is None
    assert validate_claim_qa(record, qa) == "claim_case_linkage_contract_mismatch"
    with pytest.raises(ValueError):
        ClaimQA.model_validate(qa.model_dump(mode="json"))
    assert len(qa.image_indices) == len(qa.claims) == 1
    assert settings.qa_contract == CONTRACT
    with pytest.raises(ValueError, match="required XR"):
        Settings(qa_contract="image-claims-1", sources=SourcesConfig(enabled=["pmc"], pmc_pairing_mode="single_case"))


def test_v2_does_not_relabel_historical_case_linkage(tmp_path):
    _, record, _, _ = claim_fixture(tmp_path)
    proposal = ProposedQA2(question="Describe the lesion.", labels=["synthetic"], claims=[{
        "id": "x", "text": "A round lucent lesion is visible.", "image_indices": [0],
        "evidence": [{"figure_id": "F1", "quote": "X-ray shows a round lucent lesion."}]}])
    with pytest.raises(ValueError, match="linkage_contract_mismatch"):
        resolve_proposal(record, proposal, contract=CONTRACT)


@pytest.mark.parametrize("field", ["evidence_supported", "visually_answerable", "answer_consistent"])
def test_single_claim_failure_still_rejects_whole_sample(tmp_path, field):
    _, _, qa, _, _ = clinical_fixture(tmp_path)
    evidence, visual = verdict(qa), verdict(qa, visual=True)
    setattr(visual.claims[0], field, False)
    assert not combine_claim_judgments(evidence, visual).accepted


def test_v2_claim_spans_and_whole_image_bindings_remain_required(tmp_path):
    record, _, qa, _, _ = clinical_fixture(tmp_path, figures=2)
    qa.claims[0].evidence[0].start = 1
    assert validate_claim_qa(record, qa, contract=CONTRACT) == "claim_quote_offset_mismatch"
    qa.claims[0].evidence[0].start = 0
    qa.image_indices = [0, 1]
    assert validate_claim_qa(record, qa, contract=CONTRACT) == "claim_unused_image"


@pytest.mark.parametrize("policy", ["legacy", "conservative-revision-1"])
def test_v2_process_uses_isolated_prompts_and_actual_single_claim_types(tmp_path, policy):
    record, proposal, _, task, settings = clinical_fixture(tmp_path)
    settings.generation_policy = policy
    runner = Runner(proposal)
    event = process_claim_record(record, task, settings, runner, tmp_path / "progress.json")
    assert len(event["accepted"]) == 1 and len(runner.calls) == 3
    generator, evidence, visual = runner.calls
    assert generator[0] == "generator" and len(generator[3]) == 1
    assert "least XR plus CT or MRI" not in generator[1]
    assert "each question must request XR plus CT/MRI" not in visual[1]
    for _, prompt, _, _ in runner.calls:
        assert "Generic modality" in prompt and "benign/malignant" in prompt
    assert "Biopsy" not in json.dumps([generator[2], evidence[2], visual[2]])
    assert not evidence[3] and len(visual[3]) == 1
    assert "captions" not in visual[2] and "evidence" not in json.dumps(visual[2])
    if policy != "legacy":
        replay = Runner(proposal)
        assert process_claim_record(record, task, settings, replay, tmp_path / "progress.json") == event
        assert replay.calls == []


def test_v2_revision_rechecks_the_single_claim_and_both_judges(tmp_path):
    record, proposal, _, task, settings = clinical_fixture(tmp_path)
    settings.generation_policy = "conservative-revision-1"
    runner = Runner(proposal, reject_first=True)
    event = process_claim_record(record, task, settings, runner, tmp_path / "progress.json")
    assert len(event["accepted"]) == 1 and len(runner.calls) == 6
    assert event["generation_metrics"]["revision_attempts"] == 1
    assert event["generation_metrics"]["revision_accepted"] == 1
    assert event["checks"][0]["revision_round"] == 1
    assert "failure_feedback" not in runner.calls[-1][2]


def test_default_prompt_and_contract_identities_are_unchanged():
    assert claim_prompt_version("legacy") == "medical-image-claims-1"
    old = claim_generation_contract("conservative-revision-1")
    new = claim_generation_contract("conservative-revision-1", CONTRACT)
    assert "qa_contract" not in old and new["qa_contract"] == CONTRACT
    assert old["prompt_version"] != new["prompt_version"]
    assert old["generator_prompt_sha256"] != new["generator_prompt_sha256"]
    validate_claim_generation_contract(old)
    validate_claim_generation_contract(new)
    with pytest.raises(ValueError):
        claim_types("unknown")
    assert claim_runtime(CONTRACT)["minimum_claims"] == 1


def clinical_package(tmp_path):
    record, _, qa, task, _ = clinical_fixture(tmp_path / "input")
    evidence, visual = verdict(qa), verdict(qa, visual=True)
    sample = AcceptedClaimSample2(id="synthetic-clinical-claim", evidence_id=record.id, split="train",
        images=[record.images[0]], qa=qa, judgment=combine_claim_judgments(evidence, visual))
    metadata = {"status": "complete", "target_count": 1, "qa_contract": CONTRACT,
        "claim_quality_version": CONTRACT, "phase_policy": "exclude_explicit_non_diagnostic",
        "pmc_pairing_mode": "single_case", "pmc_required_modalities": [], "task": task.model_dump(mode="json"),
        "prompt_version": "synthetic-image-claims-2", "model_provenance": {
            role: {"backend": "synthetic", "model": "fixture-only", "model_resolution": "explicit",
                   "adapter_version": "synthetic-image-claims-2"}
            for role in ("planner", "generator", "evidence_judge", "visual_judge")}}
    audit = [{"sample_id": sample.id, "evidence_judgment": evidence.model_dump(mode="json"),
              "visual_judgment": visual.model_dump(mode="json")}]
    package = tmp_path / "package"
    export_dataset([sample], [record], package, metadata, audit_records=audit)
    return package


def test_schema5_single_image_roundtrip_keeps_answer_boundary_and_reference_only_source(tmp_path):
    package = clinical_package(tmp_path)
    result = verify_export(package)
    assert result["schema_version"] == 5 and result["images_loaded"] == 1 and result["audit_verified"]
    trl = json.loads((package / "trl/train.jsonl").read_text())
    factory = json.loads((package / "llamafactory/train.jsonl").read_text())
    assert len(trl["images"]) == 1
    assert factory["conversations"][0]["value"].count("<image>") == 1
    assert "Biopsy" not in json.dumps([trl, factory])
    assert "schema 5 observation contract" in (package / "README.md").read_text()


def test_schema5_revised_single_claim_roundtrip_recomputes_parent_failure(tmp_path):
    reference = clinical_package(tmp_path / "reference")
    metadata = json.loads((reference / "manifest.json").read_text())["metadata"]
    record, proposal, _, task, settings = clinical_fixture(tmp_path / "revision-input")
    settings.generation_policy = "conservative-revision-1"
    runner = Runner(proposal, reject_first=True)
    event = process_claim_record(record, task, settings, runner)
    sample = AcceptedClaimSample2.model_validate(event["accepted"][0], strict=True)
    metadata.update(task=task.model_dump(mode="json"),
        prompt_version=claim_prompt_version(settings.generation_policy, CONTRACT),
        generation_contract=claim_generation_contract(settings.generation_policy, CONTRACT))
    package = tmp_path / "revised-package"
    export_dataset([sample], [record], package, metadata, audit_records=event["checks"])
    assert verify_export(package)["valid"]
    audit = json.loads((package / "audit.jsonl").read_text())
    assert len(audit["revision_parent"]["qa"]["claims"]) == 1
    assert audit["revision_parent"]["visual_judgment"]["claims"][0]["evidence_supported"] is False
    metadata["generation_contract"] = claim_generation_contract("conservative-revision-1")
    with pytest.raises(ValueError, match="contract.*disagree"):
        export_dataset([sample], [record], tmp_path / "mismatched-package", metadata, audit_records=event["checks"])


@pytest.mark.parametrize("schema", [2, 4])
def test_new_claim_package_cannot_be_downgraded_to_historical_schema(tmp_path, schema):
    package = clinical_package(tmp_path)
    manifest = json.loads((package / "manifest.json").read_text())
    manifest["schema_version"] = schema
    (package / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="claim|Claim"):
        verify_export(package)
