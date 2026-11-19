"""Synthetic revision lineage must be independently verifiable in a package."""
import copy

import pytest

from finetune_data_lab.claim_pipeline import claim_generation_contract, claim_prompt_version
from finetune_data_lab.claim_quality import ProposedQA, resolve_proposal
from finetune_data_lab.export import export_dataset, verify_export
from finetune_data_lab.storage import digest
from finetune_data_lab.models import Settings
from test_claim_export import claim_fixture, read_row, write_row, rehash


def test_revision_policy_requires_the_claim_contract():
    with pytest.raises(ValueError, match="image-claims-1"):
        Settings(generation_policy="conservative-revision-1")


def revision_fixture(tmp_path):
    sample, record, metadata, audit = claim_fixture(tmp_path)
    proposal = ProposedQA.model_validate({
        "question": "Describe the synthetic XR, CT and MRI observations.", "labels": ["synthetic_only"],
        "claims": [{"id": c.id, "text": c.text, "image_indices": c.image_indices,
                    "evidence": [{"figure_id": s.figure_id, "quote": s.quote} for s in c.evidence]}
                   for c in sample.qa.claims] + [{"id": "ct", "text": "The CT shows cortical erosion.",
                       "image_indices": [1], "evidence": [{"figure_id": "F2", "quote": "CT shows cortical erosion."}]}]})
    parent = resolve_proposal(record, proposal)
    evidence, visual = [copy.deepcopy(audit[0][k]) for k in ("evidence_judgment", "visual_judgment")]
    for value, visible in ((evidence, False), (visual, True)):
        value["claims"].append({"claim_id": "ct", "evidence_supported": not visible,
             "visually_answerable": False, "answer_consistent": not visible, "reason": "Synthetic failure only."})
    audit[0].update(revision_round=1, revision_parent_sha256=digest(parent.model_dump(mode="json")),
        revision_parent={"qa": parent.model_dump(mode="json"), "evidence_judgment": evidence,
                         "visual_judgment": visual})
    metadata["generation_contract"] = claim_generation_contract("conservative-revision-1")
    metadata["prompt_version"] = claim_prompt_version("conservative-revision-1")
    return sample, record, metadata, audit


def test_revision_package_retains_actual_rejected_parent_and_fresh_judgments(tmp_path):
    sample, record, metadata, audit = revision_fixture(tmp_path / "input")
    package = tmp_path / "package"
    export_dataset([sample], [record], package, metadata, audit_records=audit)
    assert verify_export(package)["valid"]
    row = read_row(package, "audit.jsonl")
    assert row["revision_round"] == 1 and row["revision_parent"] == audit[0]["revision_parent"]
    assert row["generation_contract_sha256"] == digest(metadata["generation_contract"])
    for relative in ("trl/train.jsonl", "llamafactory/train.jsonl"):
        assert "revision_parent" not in (package / relative).read_text()


@pytest.mark.parametrize("mutation", ["missing_contract", "parent_hash", "accepted_parent", "duplicate", "round"])
def test_invalid_revision_lineage_cannot_publish(tmp_path, mutation):
    sample, record, metadata, audit = revision_fixture(tmp_path / "input")
    row = audit[0]
    if mutation == "missing_contract":
        del metadata["generation_contract"]
    elif mutation == "parent_hash":
        row["revision_parent_sha256"] = "0" * 64
    elif mutation == "round":
        row["revision_round"] = 2
    elif mutation == "accepted_parent":
        value = row["revision_parent"]["visual_judgment"]["claims"][-1]
        value.update(evidence_supported=True, visually_answerable=True, answer_consistent=True)
    else:
        row["revision_parent"]["qa"] = sample.qa.model_dump(mode="json")
        for key in ("evidence_judgment", "visual_judgment"):
            row["revision_parent"][key] = copy.deepcopy(row[key])
        row["revision_parent"]["visual_judgment"]["claims"][0]["evidence_supported"] = False
        row["revision_parent_sha256"] = digest(row["revision_parent"]["qa"])
    with pytest.raises(ValueError):
        export_dataset([sample], [record], tmp_path / "package", metadata, audit_records=audit)


def test_rehashed_revision_lineage_tampering_still_fails(tmp_path):
    sample, record, metadata, audit = revision_fixture(tmp_path / "input")
    package = tmp_path / "package"
    export_dataset([sample], [record], package, metadata, audit_records=audit)
    row = read_row(package, "audit.jsonl")
    row["revision_round"] = 2
    write_row(package, "audit.jsonl", row)
    rehash(package)
    with pytest.raises(ValueError, match="lineage"):
        verify_export(package)


@pytest.mark.parametrize("target", ["parent", "accepted"])
def test_conservative_claim_limit_is_enforced_on_both_lineage_ends(tmp_path, target):
    sample, record, metadata, audit = revision_fixture(tmp_path / "input")
    if target == "parent":
        qa = audit[0]["revision_parent"]["qa"]
        extra = copy.deepcopy(qa["claims"][0])
        extra["id"] = "extra"
        qa["claims"].append(extra)
        qa["answer"] = "\n".join(c["text"] for c in qa["claims"])
        audit[0]["revision_parent_sha256"] = digest(qa)
        judgments = audit[0]["revision_parent"]
    else:
        for name in ("extra1", "extra2"):
            extra = sample.qa.claims[0].model_copy(deep=True)
            extra.id = name
            sample.qa.claims.append(extra)
        sample.qa.answer = "\n".join(c.text for c in sample.qa.claims)
        judgments = audit[0]
    for key in ("evidence_judgment", "visual_judgment"):
        for name in (["extra"] if target == "parent" else ["extra1", "extra2"]):
            verdict = copy.deepcopy(judgments[key]["claims"][0])
            verdict["claim_id"] = name
            judgments[key]["claims"].append(verdict)
    with pytest.raises(ValueError):
        export_dataset([sample], [record], tmp_path / "package", metadata, audit_records=audit)


def test_revision_parent_cannot_use_an_image_rejected_by_cohort(tmp_path):
    from finetune_data_lab.case_cohort import build_cohort_receipt, COHORT_POLICY_NAME
    from finetune_data_lab.case_phase import build_phase_receipt
    from finetune_data_lab.cohort_pipeline import cohort_contract, XML_USE
    from finetune_data_lab.export import _revision_audit
    from test_case_cohort import fixture, extraction, PROVENANCE
    from test_claim_revision import initial, proposal
    record, raw = fixture(figures=3)
    record.metadata["case_phase"] = build_phase_receipt(record)
    value = extraction(record, raw)
    value["lesions"][0]["image_indices"] = [0, 1]
    record.metadata["case_cohort"] = build_cohort_receipt(record, raw, extraction=value, model_provenance=PROVENANCE)
    xml = tmp_path / "source.xml"
    xml.write_bytes(raw)
    record.metadata.update(case_cohort_state="evaluated", case_cohort_xml={"path": str(xml),
        "sha256": record.metadata["case_linkage"]["xml_sha256"], "use": XML_USE})
    parent, accepted = resolve_proposal(record, initial()), resolve_proposal(record, proposal())
    def judgment(qa, visual, fail):
        return {"evidence_supported": True, "visually_answerable": visual, "answer_consistent": True,
            "task_relevant": True, "question_quality": 5, "reason": "Synthetic only.",
            "claims": [{"claim_id": c.id, "evidence_supported": not (fail and i == len(qa.claims)-1),
                "visually_answerable": visual, "answer_consistent": True, "reason": "Synthetic only."}
                for i, c in enumerate(qa.claims)]}
    row = {"revision_round": 1, "revision_parent_sha256": digest(parent.model_dump(mode="json")),
        "revision_parent": {"qa": parent.model_dump(mode="json"),
            "evidence_judgment": judgment(parent, False, False), "visual_judgment": judgment(parent, True, True)}}
    sample = type("SyntheticSample", (), {"qa": accepted})()
    metadata = {"qa_contract": "image-claims-1", "phase_policy": "exclude_explicit_non_diagnostic", "generation_contract": claim_generation_contract("conservative-revision-1"),
        "cohort_contract": cohort_contract(COHORT_POLICY_NAME), "model_provenance": {"cohort_extractor": PROVENANCE}}
    with pytest.raises(ValueError, match="parent source"):
        _revision_audit(row, sample, record, metadata)
