"""Portable original-label evidence, using only synthetic source records."""
import hashlib
import json
import shutil

import pytest
from PIL import Image

from finetune_data_lab.export import export_dataset, verify_export
from finetune_data_lab.models import AcceptedSample, EvidenceRecord, ImageRef, Judgment, QA, TaskSpec
from finetune_data_lab.quality import inspect_image


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def fixture(tmp_path):
    path = tmp_path / "synthetic.png"
    Image.new("RGB", (12, 9), "green").save(path)
    labels = {"image_id": "IMG000001.jpeg", "tumor": "0", "benign": "0", "malignant": "0",
              "frontal": "1", "center": "1", "age": "12", "gender": "F"}
    metadata = {
        "synthetic": True, "not_medical_data": True,
        "original_labels": labels, "original_labels_sha256": canonical_sha(labels),
        "annotation_class": "normal", "source_label_semantics": "reference labels; not visually confirmed findings",
        "patient_identity_available": False, "source_isolation_granularity": "dataset (patient identity unavailable)",
        "grouping_reason": "source patient identity unavailable", "source_policy_version": "synthetic-source-v1",
        "archive_sha256": "a" * 64, "archive_md5": "b" * 32,
        "archive_member": "BTXRD/images/IMG000001.jpeg", "table_archive_member": "BTXRD/dataset.xlsx",
        "table_sha256": "c" * 64, "table_sheet": "sheet1", "table_row": 2,
        "selection_policy": "synthetic fixture", "selection_seed": 42,
        "archive_path": "/local/private/source/archive.zip", "table_path": "/local/private/source/dataset.xlsx",
        "download_url": "https://example.invalid/data?token=DO_NOT_PUBLISH",
        "api_key": "DO_NOT_PUBLISH",
        "region_annotation": {"archive_member": "BTXRD/Annotations/IMG000001.json", "sha256": "d" * 64,
                              "path": "/local/private/source/annotation.json", "api_key": "DO_NOT_PUBLISH",
                              "use": "preserved original; geometry not used as QA supervision"},
    }
    record = EvidenceRecord(id="synthetic-btxrd", source="btxrd", source_id="synthetic-record",
                            url="https://example.invalid/synthetic", license="cc0-1.0",
                            evidence="Synthetic fixture: a green rectangle is visible.",
                            images=[ImageRef(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())],
                            group_id="synthetic-whole-dataset", split="train", metadata=metadata)
    sample = AcceptedSample(id="synthetic-sample", evidence_id=record.id, split="train", images=record.images,
                            qa=QA(question="What color is the rectangle?", answer="The rectangle is green.",
                                  evidence_quote="a green rectangle is visible.", labels=["synthetic_fixture"]),
                            judgment=Judgment(evidence_supported=True, visually_answerable=True,
                                              answer_consistent=True, task_relevant=True, question_quality=5,
                                              reason="Synthetic fixture judgment; no medical validation."))
    return record, sample


def publish(tmp_path, record, sample):
    output = tmp_path / "release"
    export_dataset([sample], [record], output, {"status": "complete", "target_count": 1})
    return output


def rewrite_source(output, transform):
    path = output / "sources.jsonl"
    row = json.loads(path.read_text())
    transform(row["metadata"])
    path.write_text(json.dumps(row) + "\n")
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"]["sources.jsonl"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))


def test_original_labels_and_locator_survive_portable_export_without_local_paths(tmp_path):
    record, sample = fixture(tmp_path)
    original = record.model_dump(mode="json")
    output = publish(tmp_path, record, sample)
    source_text = (output / "sources.jsonl").read_text()
    public = json.loads(source_text)["metadata"]
    for key in ("original_labels", "original_labels_sha256", "annotation_class", "source_label_semantics",
                "patient_identity_available", "source_isolation_granularity", "grouping_reason",
                "source_policy_version", "archive_sha256", "archive_md5", "archive_member",
                "table_archive_member", "table_sha256", "table_sheet", "table_row", "selection_policy", "selection_seed"):
        assert public[key] == record.metadata[key]
    assert public["region_annotation"] == {key: record.metadata["region_annotation"][key]
                                           for key in ("archive_member", "sha256", "use")}
    assert "/local/private" not in source_text and "DO_NOT_PUBLISH" not in source_text
    assert not {"archive_path", "table_path", "download_url", "api_key"} & public.keys()
    assert record.model_dump(mode="json") == original
    assert "original_labels" not in (output / "trl/train.jsonl").read_text()
    moved = tmp_path / "moved"
    shutil.move(output, moved)
    (tmp_path / "synthetic.png").unlink()
    assert verify_export(moved)["valid"]


@pytest.mark.parametrize("mutation", ["changed_label", "missing_labels", "missing_digest"])
def test_original_label_hash_checked_before_publication(tmp_path, mutation):
    record, sample = fixture(tmp_path)
    if mutation == "changed_label":
        record.metadata["original_labels"]["tumor"] = "1"
    elif mutation == "missing_labels":
        del record.metadata["original_labels"]
    else:
        del record.metadata["original_labels_sha256"]
    with pytest.raises(ValueError, match="original label"):
        publish(tmp_path, record, sample)
    assert not (tmp_path / "release").exists()


def test_rehashed_manifest_cannot_hide_changed_original_label(tmp_path):
    record, sample = fixture(tmp_path)
    output = publish(tmp_path, record, sample)
    rewrite_source(output, lambda meta: meta["original_labels"].update(tumor="1"))
    with pytest.raises(ValueError, match="original label checksum"):
        verify_export(output)


@pytest.mark.parametrize("field,value", [("api_key", "DO_NOT_PUBLISH"), ("source_path", "/local/private/record")])
def test_unsafe_original_labels_are_rejected_not_silently_rewritten(tmp_path, field, value):
    record, sample = fixture(tmp_path)
    record.metadata["original_labels"][field] = value
    record.metadata["original_labels_sha256"] = canonical_sha(record.metadata["original_labels"])
    with pytest.raises(ValueError, match="original labels"):
        publish(tmp_path, record, sample)
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("mutation", ["region_path", "archive_path", "archive_traversal", "region_checksum"])
def test_verified_package_rejects_nonportable_or_invalid_source_locations(tmp_path, mutation):
    record, sample = fixture(tmp_path)
    output = publish(tmp_path, record, sample)
    def alter(meta):
        if mutation == "region_path":
            meta["region_annotation"]["path"] = "/local/private/annotation.json"
        elif mutation == "archive_path":
            meta["archive_path"] = "/local/private/archive.zip"
        elif mutation == "archive_traversal":
            meta["archive_member"] = "../escape.jpeg"
        else:
            meta["region_annotation"]["sha256"] = "invalid"
    rewrite_source(output, alter)
    with pytest.raises(ValueError, match="source"):
        verify_export(output)


def test_legacy_package_without_structured_source_fields_still_verifies(tmp_path):
    record, sample = fixture(tmp_path)
    record.metadata = {"synthetic": True, "not_medical_data": True}
    output = publish(tmp_path, record, sample)
    assert verify_export(output)["valid"]


def test_frozen_audit_hash_uses_task_fields_recorded_before_new_defaults(tmp_path):
    record, sample = fixture(tmp_path)
    output = tmp_path / "audited-release"
    metadata = {"status": "complete", "target_count": 1, "prompt_version": "synthetic-v1",
                "task": TaskSpec(description="Synthetic fixture", queries=["synthetic"]).model_dump(mode="json"),
                "model_provenance": {role: {"backend": "fixture", "model": "synthetic",
                                           "model_resolution": "configured", "adapter_version": "fixture-v1"}
                                     for role in ("planner", "generator", "evidence_judge", "visual_judge")}}
    evidence_judgment = sample.judgment.model_dump(mode="json") | {"visually_answerable": False}
    export_dataset([sample], [record], output, metadata, audit_records=[{
        "sample_id": sample.id, "evidence_judgment": evidence_judgment,
        "visual_judgment": sample.judgment.model_dump(mode="json")}])
    # Emulate a valid frozen release from before TaskSpec.population existed.
    task_path, report_path, audit_path = (output / name for name in ("task.json", "report.json", "audit.jsonl"))
    task = json.loads(task_path.read_text())
    task.pop("population")
    task_path.write_text(json.dumps(task))
    report = json.loads(report_path.read_text())
    report["metadata"]["task"] = task
    report_path.write_text(json.dumps(report))
    audit = json.loads(audit_path.read_text())
    audit["task_sha256"] = canonical_sha(task)
    audit_path.write_text(json.dumps(audit) + "\n")
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["metadata"]["task"] = task
    for path in (task_path, report_path, audit_path):
        manifest["artifacts"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    assert verify_export(output)["audit_verified"]


def gated_fixture(tmp_path):
    record, sample = fixture(tmp_path)
    record.source_id = "figshare:27865398:v1:IMG000001.jpeg"
    record.group_id = "btxrd:figshare:27865398:v1:dataset"
    image_info = inspect_image(record.images[0].path)
    record.metadata.update({
        "source_policy_version": "btxrd-original-v1-2",
        "source_quality": {
            "gate_version": "btxrd-pre-synthesis-quality-1", "status": "eligible", "reasons": [],
            "representative_source_id": record.source_id,
            "duplicate_source_ids": ["figshare:27865398:v1:IMG000002.jpeg"],
            "pixel_group": {key: image_info[key] for key in ("pixel_digest_version", "pixel_sha256")}},
        "source_quality_report_sha256": "e" * 64,
        "source_quality_decisions_sha256": "f" * 64})
    return record, sample


def test_source_quality_receipt_and_audit_locators_survive_moving_package(tmp_path):
    record, sample = gated_fixture(tmp_path)
    output = publish(tmp_path, record, sample)
    metadata = json.loads((output / "sources.jsonl").read_text())["metadata"]
    for field in ("source_quality", "source_quality_report_sha256", "source_quality_decisions_sha256"):
        assert metadata[field] == record.metadata[field]
    assert "source_quality" not in (output / "trl/train.jsonl").read_text()
    moved = tmp_path / "moved"
    shutil.move(output, moved)
    (tmp_path / "synthetic.png").unlink()
    assert verify_export(moved)["valid"]


def alter_gate(metadata, mutation):
    gate = metadata["source_quality"]
    if mutation == "remove_all":
        for field in ("source_quality", "source_quality_report_sha256", "source_quality_decisions_sha256"):
            del metadata[field]
    elif mutation == "missing_report":
        del metadata["source_quality_report_sha256"]
    elif mutation == "missing_decisions":
        del metadata["source_quality_decisions_sha256"]
    elif mutation == "bad_audit_hash":
        metadata["source_quality_report_sha256"] = "not-a-checksum"
    elif mutation == "missing_original_binding":
        del metadata["table_sha256"]
    elif mutation == "wrong_table_row":
        metadata["table_row"] = 1
    elif mutation == "wrong_image_locator":
        metadata["archive_member"] = "BTXRD/images/IMG000999.jpeg"
    elif mutation == "wrong_table_locator":
        metadata["table_archive_member"] = "BTXRD/other.xlsx"
    elif mutation == "status":
        gate["status"] = "quarantined"
    elif mutation == "reasons":
        gate["reasons"] = [{"code": "pixel_class_conflict"}]
    elif mutation == "version":
        gate["gate_version"] = "unsupported"
    elif mutation == "representative":
        gate["representative_source_id"] = gate["duplicate_source_ids"][0]
    elif mutation == "self_duplicate":
        gate["duplicate_source_ids"].append(gate["representative_source_id"])
    elif mutation == "repeat_duplicate":
        gate["duplicate_source_ids"] *= 2
    elif mutation == "cross_release_duplicate":
        gate["duplicate_source_ids"] = ["figshare:27865398:v2:IMG000002.jpeg"]
    elif mutation == "duplicate_path":
        gate["duplicate_source_ids"] = ["/private/source/IMG000002.jpeg"]
    elif mutation == "nondeterministic_representative":
        gate["duplicate_source_ids"] = ["figshare:27865398:v1:IMG000000.jpeg"]
    elif mutation == "credentials":
        gate["api_key"] = "DO_NOT_PUBLISH"
    elif mutation == "path":
        gate["audit_path"] = "/private/audit.json"
    elif mutation == "pixel_credentials":
        gate["pixel_group"]["access_token"] = "DO_NOT_PUBLISH"
    elif mutation == "pixel_version":
        gate["pixel_group"]["pixel_digest_version"] = "unsupported"
    elif mutation == "invalid_pixel_hash":
        gate["pixel_group"]["pixel_sha256"] = "not-a-checksum"
    elif mutation == "different_pixels":
        gate["pixel_group"]["pixel_sha256"] = "0" * 64
    else:
        raise AssertionError(mutation)


@pytest.mark.parametrize("mutation", [
    "remove_all", "missing_report", "missing_decisions", "bad_audit_hash", "missing_original_binding",
    "wrong_table_row", "wrong_image_locator", "wrong_table_locator", "status", "reasons", "version",
    "representative", "self_duplicate", "repeat_duplicate", "cross_release_duplicate", "duplicate_path",
    "nondeterministic_representative", "credentials", "path", "pixel_credentials", "pixel_version",
    "invalid_pixel_hash", "different_pixels"])
def test_invalid_source_quality_receipt_rejected_before_publication(tmp_path, mutation):
    record, sample = gated_fixture(tmp_path)
    alter_gate(record.metadata, mutation)
    with pytest.raises(ValueError, match="source quality"):
        publish(tmp_path, record, sample)
    assert not (tmp_path / "release").exists()


@pytest.mark.parametrize("mutation", ["remove_all", "missing_decisions", "credentials", "path", "status",
                                       "representative", "wrong_image_locator", "different_pixels"])
def test_rehashed_manifest_cannot_hide_invalid_source_quality_receipt(tmp_path, mutation):
    record, sample = gated_fixture(tmp_path)
    output = publish(tmp_path, record, sample)
    rewrite_source(output, lambda metadata: alter_gate(metadata, mutation))
    with pytest.raises(ValueError, match="source quality"):
        verify_export(output)


@pytest.mark.parametrize("mutation", ["group", "patient_id", "patient_claim"])
def test_gated_source_cannot_infer_patient_identity_or_weaken_dataset_isolation(tmp_path, mutation):
    record, sample = gated_fixture(tmp_path)
    if mutation == "group":
        record.group_id = "invented-patient-group"
    elif mutation == "patient_id":
        record.patient_id = "invented-patient"
    else:
        record.metadata["patient_identity_available"] = True
    with pytest.raises(ValueError, match="source quality.*isolation"):
        publish(tmp_path, record, sample)
