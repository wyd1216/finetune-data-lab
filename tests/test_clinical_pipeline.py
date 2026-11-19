"""Offline schema-5 pipeline integration; no model or medical validation claims."""
import copy
import hashlib
import json
import shutil

import pytest
from PIL import Image

from finetune_data_lab import pipeline
from finetune_data_lab.case_cohort import BINDING_CASE_COHORT_VERSION, COHORT_POLICY_NAME, cohort_schema
from finetune_data_lab.case_evidence import assemble_single_case
from finetune_data_lab.claim_quality import ClaimJudgment2, GenerationClaim2, ProposedQA2
from finetune_data_lab.demo import FixtureRunner
from finetune_data_lab.export import verify_export
from finetune_data_lab.models import ImageRef, Settings, SourcesConfig, TaskSpec
from finetune_data_lab.storage import read_json, write_json
from test_case_cohort import DIAGNOSIS, LOCATION, extraction
from test_case_evidence import XML_URL, records as figure_records, xml
from test_claim_export import rehash


DESCRIPTION = "Synthetic bone-lesion visible-location and appearance pipeline fixture."


def source(tmp_path, *, modality="XR", postoperative=False):
    raw = xml(figures=1, extra=f"<p>{LOCATION}</p>").replace(
        b"Biopsy reported a source diagnosis. This is reference evidence only.", DIAGNOSIS.encode())
    original_caption = b"X-ray of the knee shows a lucent lesion."
    caption = {"XR": original_caption, "CT": b"CT of the knee shows a lucent lesion.",
               "MRI": b"MRI of the knee shows a low-signal lesion."}[modality]
    if postoperative:
        caption = b"Postoperative " + caption
    raw = raw.replace(original_caption, caption)
    rows = figure_records(raw)
    path = tmp_path / "original-source.png"
    Image.new("RGB", (16, 12), (80, 10, 120)).save(path)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    rows[0].images = [ImageRef(path=str(path), sha256=checksum)]
    rows[0].metadata["image_provenance"] = [{"original_path": str(path), "original_sha256": checksum,
        "original_format": "PNG", "delivered_sha256": checksum, "conversion": "none"}]
    cases, issues = assemble_single_case(raw, rows, xml_url=XML_URL, version="pmc-single-case-4")
    assert not issues and len(cases) == 1
    originals = tmp_path / "originals"
    originals.mkdir()
    (originals / (hashlib.sha256(raw).hexdigest() + ".xml")).write_bytes(raw)
    settings = Settings(qa_contract="image-claims-2", cohort_policy=COHORT_POLICY_NAME,
        cohort_repair_policy="evidence_binding_once", cohort_xml_dir=str(originals),
        split_ratios=(1., 0., 0.), pairs_per_record=1,
        sources=SourcesConfig(enabled=["pmc"], pmc_pairing_mode="single_case"))
    return cases[0], raw, settings


class ClinicalRunner(FixtureRunner):
    def __init__(self, record, raw, *, uncertain=False, candidate="clinical"):
        super().__init__()
        self.value = extraction(record, raw)
        if uncertain:
            self.value["assertions"][0]["target_scope"] = "unknown"
        self.requests = []
        self.candidate = candidate
        self.caption = record.metadata["case_linkage"]["figures"][0]["caption"]
        self.modality = record.metadata["case_linkage"]["modalities"][0]

    def structured(self, role, system, user, schema, images=None):
        self.calls += 1
        payload = json.loads(user) if role != "planner" else user
        self.requests.append({"role": role, "system": system, "payload": payload,
                              "schema": schema, "images": list(images or [])})
        if role == "planner":
            assert schema is TaskSpec
            return TaskSpec(description=DESCRIPTION, queries=["synthetic lesion"],
                modality=self.modality, disease="bone lesion", population="human", language="en", target_count=1)
        if role == "cohort_extractor":
            assert schema is cohort_schema(BINDING_CASE_COHORT_VERSION)
            assert not images and DIAGNOSIS in user and LOCATION in user
            return schema.model_validate(self.value, strict=True)
        assert DIAGNOSIS not in user and "semantic_extraction" not in user
        if role == "generator":
            assert schema is GenerationClaim2 and len(images) == 1
            assert "Exampleoma" not in user and "pathology_result" not in user
            text = {"clinical": self.caption, "generic": "This is an X-ray.",
                    "diagnostic": "This is benign Exampleoma."}[self.candidate]
            question = "What modality is shown?" if self.candidate == "generic" else "Describe the visible bone lesion."
            return GenerationClaim2(relevant=True, pairs=[ProposedQA2(question=question,
                labels=["synthetic-only"], claims=[{"id": "lesion", "text": text, "image_indices": [0],
                    "evidence": [{"figure_id": "F1", "quote": self.caption}]}])])
        assert schema is ClaimJudgment2
        claims = payload.get("qa", payload)["claims"]
        assert len(claims) == 1
        if role == "visual_judge":
            assert len(images) == 1 and "captions" not in payload and "evidence" not in json.dumps(payload)
        else:
            assert role == "evidence_judge" and not images
        supported = self.candidate != "diagnostic"
        return ClaimJudgment2(evidence_supported=supported, visually_answerable=bool(images) and supported,
            answer_consistent=supported, task_relevant=self.candidate == "clinical", question_quality=5,
            reason="Synthetic fixed judgments; not clinical reference truth.",
            claims=[{"claim_id": c["id"], "evidence_supported": supported,
                "visually_answerable": bool(images) and supported, "answer_consistent": supported,
                "reason": "Synthetic fixed judgment only."} for c in claims])


def execute(tmp_path, **kwargs):
    fixture_keys = {key: kwargs.pop(key) for key in ("modality", "postoperative") if key in kwargs}
    record, raw, settings = source(tmp_path, **fixture_keys)
    runner = ClinicalRunner(record, raw, **kwargs)
    before = copy.deepcopy(record.model_dump(mode="json"))
    raw_hash = hashlib.sha256(raw).hexdigest()
    image_hash = hashlib.sha256((tmp_path / "original-source.png").read_bytes()).hexdigest()
    collector = lambda *_: ([record.model_copy(deep=True)], [])
    root = tmp_path / "run"
    result = pipeline.build(DESCRIPTION, settings, root, runner=runner, collector=collector, validation_mode="fixture")
    assert record.model_dump(mode="json") == before
    assert hashlib.sha256((tmp_path / "original-source.png").read_bytes()).hexdigest() == image_hash
    assert (tmp_path / "originals" / f"{raw_hash}.xml").read_bytes() == raw
    return root, result, record, settings, runner, collector


@pytest.mark.parametrize("modality", ["XR", "CT", "MRI"])
def test_single_modality_build_runs_v4_cohort_before_schema5_synthesis_and_delivery(tmp_path, modality):
    root, result, _, _, runner, _ = execute(tmp_path, modality=modality)
    assert result["status"] == "complete" and result["accepted_count"] == 1
    assert [r["role"] for r in runner.requests] == [
        "planner", "cohort_extractor", "generator", "evidence_judge", "visual_judge"]
    package = root / "dataset"
    check = verify_export(package)
    assert check["schema_version"] == 5 and check["images_loaded"] == 1 and check["audit_verified"]
    manifest = read_json(package / "manifest.json")
    source_row, sample, audit = [read_json(package / p) for p in ("sources.jsonl", "accepted.jsonl", "audit.jsonl")]
    assert source_row["metadata"]["case_linkage"]["version"] == "pmc-single-case-4"
    assert source_row["metadata"]["case_cohort"]["version"] == BINDING_CASE_COHORT_VERSION
    assert source_row["metadata"]["case_cohort"]["decision"]["eligible_image_indices"] == [0]
    assert audit["cohort_receipt_sha256"] == source_row["metadata"]["case_cohort"]["receipt_sha256"]
    assert "cohort_execution_sha256" in audit and sample["qa"]["image_indices"] == [0]
    assert len(sample["qa"]["claims"]) == 1
    assert manifest["metadata"]["claim_quality_version"] == "image-claims-2"
    assert manifest["metadata"]["acceptance"]["framework_preprocessing"] == "not_run"
    for name in ("trl/train.jsonl", "llamafactory/train.jsonl"):
        text = (package / name).read_text()
        assert "Exampleoma" not in text and "Biopsy" not in text and "certainty_wording_evidence" not in text


def test_completed_clinical_resume_is_zero_call_and_original_sources_unchanged(tmp_path, monkeypatch):
    root, result, record, settings, runner, _ = execute(tmp_path)
    before = record.model_dump(mode="json")
    files = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "originals").iterdir()}
    files[tmp_path / "original-source.png"] = hashlib.sha256((tmp_path / "original-source.png").read_bytes()).hexdigest()
    calls = runner.calls
    monkeypatch.setattr(pipeline, "make_runner", lambda *_: pytest.fail("Completed resume created a runner"))
    def no_collection(*_):
        pytest.fail("Completed clinical resume recollected evidence")
    assert pipeline.build(DESCRIPTION, settings, root, collector=no_collection,
        validation_mode="fixture", resume=True) == result
    assert runner.calls == calls and record.model_dump(mode="json") == before
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == checksum for p, checksum in files.items())
    portable = tmp_path / "portable-package"
    shutil.copytree(root / "dataset", portable)
    shutil.rmtree(root)
    shutil.rmtree(tmp_path / "originals")
    (tmp_path / "original-source.png").unlink()
    assert verify_export(portable)["valid"]


def test_uncertain_clinical_cohort_never_reaches_generator(tmp_path):
    root, result, _, _, runner, _ = execute(tmp_path, uncertain=True)
    assert result["status"] == "partial" and result["accepted_count"] == 0
    assert [r["role"] for r in runner.requests] == ["planner", "cohort_extractor"]
    assert read_json(root / "summary.json")["rejection_counts"] == {"cohort_uncertain": 1}
    assert verify_export(root / "dataset")["schema_version"] == 5


def test_missing_original_cohort_xml_fails_before_extraction_and_generation(tmp_path):
    record, raw, settings = source(tmp_path)
    for path in (tmp_path / "originals").iterdir():
        path.unlink()
    runner = ClinicalRunner(record, raw)
    with pytest.raises(ValueError, match="requires original local JATS"):
        pipeline.build(DESCRIPTION, settings, tmp_path / "run", runner=runner,
            collector=lambda *_: ([record.model_copy(deep=True)], []), validation_mode="fixture")
    assert [r["role"] for r in runner.requests] == ["planner"]
    assert not (tmp_path / "run/dataset").exists()


def test_excluded_phase_cannot_bypass_cohort_using_single_image_contract(tmp_path):
    root, result, _, _, runner, _ = execute(tmp_path, postoperative=True)
    assert result["accepted_count"] == 0 and result["status"] == "partial"
    assert [r["role"] for r in runner.requests] == ["planner"]
    assert read_json(root / "summary.json")["rejection_counts"] == {"phase_filter_insufficient_modalities": 1}
    assert verify_export(root / "dataset")["valid"]


@pytest.mark.parametrize("candidate", ["generic", "diagnostic"])
def test_clinical_production_keeps_quality_gate_for_auxiliary_and_unverified_diagnostic_answers(tmp_path, candidate):
    root, result, _, _, runner, _ = execute(tmp_path, candidate=candidate)
    assert result["accepted_count"] == 0 and result["status"] == "partial"
    assert [r["role"] for r in runner.requests][-2:] == ["evidence_judge", "visual_judge"]
    assert read_json(root / "summary.json")["rejection_counts"] == {"quality_gate_failed": 1}
    assert verify_export(root / "dataset")["valid"]


def test_rehashed_schema5_cannot_remove_required_cohort_receipt(tmp_path):
    root, _, _, _, _, _ = execute(tmp_path)
    package = root / "dataset"
    row = read_json(package / "sources.jsonl")
    del row["metadata"]["case_cohort"]
    write_json(package / "sources.jsonl", row)
    rehash(package)
    with pytest.raises(ValueError):
        verify_export(package)
