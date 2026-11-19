"""Synthetic source-reference tests; never evidence of clinical accuracy."""
import copy
import hashlib
from pathlib import Path

import httpx
import pytest
from PIL import Image

from finetune_data_lab import bone_diagnosis as pipeline
from finetune_data_lab.ai import ModelError
from finetune_data_lab.case_diagnosis import (
    DiagnosisExtraction, DiagnosisReview, Quote, bind_quote, source_payload,
    validate_extraction, extraction_skeleton, export_diagnosis, verify_diagnosis_export,
)
from finetune_data_lab.case_evidence import assemble_single_case, SINGLE_MODALITY_CASE_LINKAGE_VERSION
from finetune_data_lab.models import ImageRef
from finetune_data_lab.storage import digest, read_json, write_json
from test_case_evidence import records, xml, XML_URL


@pytest.fixture
def material(tmp_path):
    raw = xml().replace(b"Biopsy reported a source diagnosis. This is reference evidence only.",
        b"Histopathology of the bone lesion confirmed osteoblastoma.")
    source = records(raw)
    for i, record in enumerate(source):
        path = tmp_path / f"synthetic-{i}.png"
        Image.new("RGB", (128, 128), (100 + i * 100, 20, 30)).save(path)
        record.images = [ImageRef(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())]
    assembled, issues = assemble_single_case(raw, source, xml_url=XML_URL,
                                             version=SINGLE_MODALITY_CASE_LINKAGE_VERSION)
    assert not issues
    record = assembled[0]; record.split = "train"
    paragraphs = record.metadata["case_linkage"]["reference_only_paragraphs"]
    def q(index):
        return {"locator": paragraphs[index]["locator"], "quote": paragraphs[index]["text"]}
    response = DiagnosisExtraction(eligible=True, reason="Explicit synthetic reference",
        source_diagnosis="osteoblastoma", diagnosis_zh="骨母细胞瘤", reference_type="pathology_confirmed",
        diagnosis_evidence=[q(2)], confirmation_evidence=[q(2)], bone_relation_evidence=[q(2)],
        selected_images=[{"image_index": i, "same_lesion_evidence": q(1)} for i in range(2)],
        context=[{"kind": "age", "text_zh": "21岁", "evidence": q(0), "timing": "presentation"}],
        source_conflict=False)
    review = DiagnosisReview(**{key: [] if key == "reasons" else True for key in DiagnosisReview.model_fields})
    original = tmp_path / "original.xml"; original.write_bytes(raw)
    return record, raw, response, review, original


def test_diagnosis_reference_is_separate_from_image_visible_claim(material):
    record, raw, response, review, _ = material
    assert "osteoblastoma" not in record.evidence
    receipt = validate_extraction(record, raw, response, review)
    assert receipt["image_indices"] == [0, 1]
    assert receipt["diagnosis_evidence"][0]["start"] == 0
    assert record.patient_id is None


def test_reference_must_bind_to_its_locator(material):
    record, raw, response, _, _ = material
    response.diagnosis_evidence[0].locator = response.context[0].evidence.locator
    with pytest.raises(ValueError, match="citation_not_unique"):
        validate_extraction(record, raw, response)


def test_ambiguous_quote_cannot_select_one_occurrence():
    with pytest.raises(ValueError, match="citation_not_unique"):
        bind_quote(Quote(locator="p", quote="same"), {"p": "same and same"})


@pytest.mark.parametrize("field", ["final_diagnosis_supported", "reference_type_supported", "same_case_and_lesion",
    "no_unresolved_source_conflict", "no_known_posttreatment_images", "no_answer_leakage_in_images"])
def test_critical_rejections_cannot_be_averaged_away(material, field):
    record, raw, response, review, _ = material
    setattr(review, field, False)
    with pytest.raises(ValueError, match="review_rejected:" + field):
        validate_extraction(record, raw, response, review)


@pytest.mark.parametrize("mutation,reason", [
    (lambda x: setattr(x, "source_conflict", True), "conflicting"),
    (lambda x: setattr(x, "reference_type", "unresolved"), "unresolved"),
    (lambda x: setattr(x, "source_diagnosis", "osteosarcoma"), "not_in_bound_quote"),
    (lambda x: setattr(x.context[0], "text_zh", "病理确诊骨母细胞瘤"), "leaked"),
    (lambda x: setattr(x.context[0], "timing", "unknown"), "timing_unknown"),
    (lambda x: x.selected_images.reverse(), "image_selection"),
    (lambda x: setattr(x.selected_images[0], "image_index", 50), "image_selection"),
])
def test_invalid_supervision_and_context(material, mutation, reason):
    record, raw, response, _, _ = material
    mutation(response)
    with pytest.raises(ValueError, match=reason):
        validate_extraction(record, raw, response)


def test_binding_repair_cannot_change_diagnosis_or_context(material):
    response = material[2]
    repaired = response.model_copy(deep=True)
    repaired.diagnosis_evidence[0].quote += " "
    assert extraction_skeleton(repaired) == extraction_skeleton(response)
    repaired.diagnosis_zh = "骨肉瘤"
    assert extraction_skeleton(repaired) != extraction_skeleton(response)


def case(material):
    record, raw, response, review, original = material
    return {"case_id": "synthetic-case", "group_id": "synthetic-group", "split": "train",
        "record": record.model_dump(mode="json"), "xml_path": str(original),
        "extraction": response.model_dump(mode="json"), "review": review.model_dump(mode="json"),
        "bindings": validate_extraction(record, raw, response, review), "audit": {"synthetic": True}}


def test_portable_export_both_views_and_one_case(material, tmp_path):
    output = tmp_path / "package"
    manifest = export_diagnosis([case(material)], output, {"synthetic": True})
    assert manifest["case_count"] == 1 and manifest["sample_count"] == 2
    assert verify_diagnosis_export(output)["samples"] == 2
    before = {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}
    export_diagnosis([case(material)], output, {"synthetic": True})
    assert before == {p.relative_to(output): p.read_bytes() for p in output.rglob("*") if p.is_file()}


def test_duplicate_source_group_not_two_independent_cases(material, tmp_path):
    one = case(material); two = copy.deepcopy(one); two["case_id"] = "synthetic-two"
    with pytest.raises(ValueError, match="Duplicate case/group"):
        export_diagnosis([one, two], tmp_path / "package", {"synthetic": True})


class FakeRunner:
    def __init__(self, response, review, root):
        self.response, self.review = response, review
        self.ledger = {"attempts": []}; self.calls = 0
        self.cache = root / "cache"; self.cache.mkdir(parents=True)
    @property
    def stats(self):
        return {"model_calls": self.calls, "total_tokens": self.calls * 10, "cli_version": "synthetic"}
    def structured(self, role, system, user, schema, images):
        self.calls += 1
        self.ledger["attempts"].append({"status": "complete", "request": str(self.calls)})
        result = self.response if schema is DiagnosisExtraction else self.review
        write_json(self.cache / f"{self.calls}.json", result.model_dump(mode="json"))
        return result
    def close(self): pass


def test_durable_model_cache_reuses_response_and_failed_attempt_is_not_rebought(material, tmp_path):
    runner = FakeRunner(material[2], material[3], tmp_path)
    wrapper = pipeline.DurableInference(runner, tmp_path / "requests")
    request = ("cohort_extractor", "synthetic", {}, DiagnosisExtraction)
    result, key = wrapper.call(*request)
    assert wrapper.call(*request)[0] == result and runner.calls == 1
    saved = read_json(tmp_path / "requests" / (key + ".json"))
    saved["status"] = "started"; saved.pop("response")
    write_json(tmp_path / "requests" / (key + ".json"), saved)
    assert wrapper.call(*request)[0] == result and runner.calls == 1
    saved["status"] = "failed"
    runner.ledger["attempts"][0]["status"] = "interrupted_unknown_usage"
    write_json(tmp_path / "requests" / (key + ".json"), saved)
    with pytest.raises(ModelError, match="no automatic repurchase"):
        wrapper.call(*request)
    assert runner.calls == 1


def test_new_http_budget_does_not_relax_old_contract(tmp_path):
    with pytest.raises(ValueError):
        pipeline.TrialFetcher(tmp_path / "old", max_attempts=300)
    def reply(request): return httpx.Response(200, content=b"synthetic")
    with pipeline.DiagnosisFetcher(tmp_path / "new", max_attempts=300, transport=httpx.MockTransport(reply)) as f:
        f.get("https://pmc-oa-opendata.s3.amazonaws.com/PMC123.1/image.png")
        assert f.stats["http_attempts"] == 1
        assert f.contract["version"] != pipeline.TrialFetcher.CONTRACT_VERSION


def test_partition_cannot_be_reassigned_from_original_doi():
    selection = {"assignments": [{"partition": "test", "document_keys": ["doi:10.1/example"]}]}
    assert pipeline.partition_conflict(["doi:10.1/example"], "train", selection)
    assert pipeline.partition_conflict(["pmcid:PMC123"], "train", selection) is None


def test_end_to_end_synthetic_and_completed_resume(material, tmp_path, monkeypatch):
    record, raw, response, review, original = material
    selection = {"assignments": [{"pmcid": "PMC123", "partition": "train", "exclusion_reasons": [],
        "document_keys": ["pmcid:PMC123"], "group_key": "synthetic-group", "index_hint_priority": [True]}]}
    selection_path = tmp_path / "selection.json"; write_json(selection_path, selection)
    benchmark = tmp_path / "benchmark.json"
    write_json(benchmark, {"images": [{"sha256": "0" * 64, "pixel_sha256": "0" * 64}]})
    monkeypatch.setattr(pipeline, "verify_trial_candidates", lambda p: selection)
    def preflight(pmcid, fetcher, **kwargs):
        return {"status": "preflight_passed", "pmcid": "PMC123", "prefix": "PMC123.1/", "metadata": {},
            "original_xml_path": str(original), "original_xml_sha256": hashlib.sha256(raw).hexdigest()}
    monkeypatch.setattr(pipeline, "preflight_pmc_document", preflight)
    monkeypatch.setattr(pipeline, "_pmc_licensed_figures", lambda *a: [record.model_copy(deep=True)])
    config = pipeline.DiagnosisConfig(candidate_manifest=str(selection_path), benchmark_manifest=str(benchmark),
                                      target_cases=1, max_documents=1)
    runner = FakeRunner(response, review, tmp_path / "fake")
    root = tmp_path / "run"
    report = pipeline.run_bone_diagnosis(config, "synthetic diagnosis", root, runner_factory=lambda *a: runner)
    assert report["accepted_cases"] == 1 and report["status"] == "complete" and runner.calls == 2
    assert report["model_usage"]["model_calls"] == 2
    def no_runner(*a): raise AssertionError("Completed resume must not construct backend")
    assert pipeline.run_bone_diagnosis(config, "synthetic diagnosis", root, resume=True,
                                        runner_factory=no_runner) == report
