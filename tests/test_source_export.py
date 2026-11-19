"""Synthetic records verify source-reference delivery without invented judgments."""
import hashlib
import json
import shutil

import pytest
from PIL import Image

from finetune_data_lab.btxrd import COLUMNS, GROUP_ID
from finetune_data_lab.export import export_dataset, verify_export
from finetune_data_lab.models import AcceptedSample, EvidenceRecord, ImageRef, Judgment, QA
from finetune_data_lab.quality import inspect_image
from finetune_data_lab.source_recipes import make_source_sample


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def fixture(tmp_path):
    image = tmp_path / "synthetic.jpeg"
    Image.new("RGB", (12, 9), "green").save(image)
    info = inspect_image(image)
    labels = dict.fromkeys(COLUMNS, "0")
    labels.update(image_id="IMG000001.jpeg", center="1", age="25", gender="F", frontal="1")
    labels["lower limb"] = "1"
    source_id = "figshare:27865398:v1:IMG000001.jpeg"
    metadata = {
        "synthetic": True, "not_medical_data": True, "original_labels": labels,
        "original_labels_sha256": canonical_sha(labels), "annotation_class": "normal",
        "source_label_semantics": "Synthetic source reference; not medical truth",
        "patient_identity_available": False, "source_isolation_granularity": "dataset (patient identity unavailable)",
        "source_policy_version": "btxrd-original-v1-2",
        "archive_sha256": "a" * 64, "archive_md5": "b" * 32,
        "archive_member": "BTXRD/images/IMG000001.jpeg", "table_archive_member": "BTXRD/dataset.xlsx",
        "table_sha256": "c" * 64, "table_sheet": "sheet1", "table_row": 2,
        "source_quality_report_sha256": "d" * 64, "source_quality_decisions_sha256": "e" * 64,
        "source_quality_index_manifest_sha256": "f" * 64, "source_corpus_manifest_sha256": "1" * 64,
        "source_annotations_sha256": "2" * 64, "curated_source_loader_version": "synthetic-loader-v1",
        "source_quality": {"gate_version": "btxrd-pre-synthesis-quality-1", "status": "eligible",
                           "reasons": [], "representative_source_id": source_id, "duplicate_source_ids": [],
                           "pixel_group": {key: info[key] for key in ("pixel_sha256", "pixel_digest_version")}},
        "archive_path": "/private/original/archive.zip", "table_path": "/private/original/dataset.xlsx",
        "api_key": "DO_NOT_PUBLISH", "image_integrity": [info],
    }
    record = EvidenceRecord(id="synthetic-btxrd-source", source="btxrd", source_id=source_id,
                            url="https://example.invalid/synthetic", license="cc0-1.0",
                            evidence="Synthetic source-reference fixture; not medical data.",
                            images=[ImageRef(path=str(image), sha256=info["sha256"])],
                            group_id=GROUP_ID, split="train", metadata=metadata)
    return record, make_source_sample(record, "body_region")


def publish(tmp_path, record, samples):
    output = tmp_path / "release"
    export_dataset(samples, [record], output, {"supervision_mode": "source_reference",
                                              "status": "complete", "target_count": len(samples),
                                              "source_supervision": {"synthetic": True},
                                              "source_selection": {"unique_images": 1}})
    return output


def rewrite_artifact(output, name, transform):
    path = output / name
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    transform(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))


def test_source_reference_package_is_portable_and_honest(tmp_path):
    record, sample = fixture(tmp_path)
    original = record.model_dump(mode="json")
    samples = [sample, make_source_sample(record, "projection"), make_source_sample(record, "tumor_class")]
    output = publish(tmp_path, record, samples)
    result = verify_export(output)
    assert result["schema_version"] == 3 and result["audit_verified"]
    assert result["counts"] == {"train": 3, "validation": 0, "test": 0}
    assert not (output / "task.json").exists()
    manifest = json.loads((output / "manifest.json").read_text())
    meta = manifest["metadata"]
    assert meta["supervision_mode"] == "source_reference"
    assert meta["source_audit_schema_version"] == 1
    assert meta["synthetic_answers"] is meta["automatically_evaluated"] is meta["human_reviewed"] is False
    assert meta["source_annotations_human_provided"] is True
    assert meta["question_origin"] == "fixed_template" and meta["answer_origin"] == "source_label_mapping"
    assert meta["model_evaluation"] == "not_run"
    assert "model_provenance" not in meta and "audit_schema_version" not in meta
    accepted = [json.loads(line) for line in (output / "accepted.jsonl").read_text().splitlines()]
    assert all("judgment" not in row and "labels" not in row["qa"] for row in accepted)
    audit = [json.loads(line) for line in (output / "audit.jsonl").read_text().splitlines()]
    assert {row["sample_id"] for row in audit} == {sample.id for sample in samples}
    assert all("evidence_judgment" not in row and "visual_judgment" not in row for row in audit)
    public_text = (output / "sources.jsonl").read_text()
    public = json.loads(public_text)["metadata"]
    for field in ("source_quality_index_manifest_sha256", "source_corpus_manifest_sha256",
                  "source_annotations_sha256", "curated_source_loader_version"):
        assert public[field] == record.metadata[field]
    assert "/private/original" not in public_text and "DO_NOT_PUBLISH" not in public_text
    assert "original_labels" not in (output / "trl/train.jsonl").read_text()
    card = (output / "README.md").read_text()
    assert "no AI generation or model-based evaluation" in card
    assert "not independent medical validation" in card
    assert record.model_dump(mode="json") == original
    moved = tmp_path / "moved"
    shutil.move(output, moved)
    (tmp_path / "synthetic.jpeg").unlink()
    assert verify_export(moved)["valid"]


@pytest.mark.parametrize("mutation", ["answer", "question", "selected_fields", "target_code", "recipe_hash", "recipe_version"])
def test_rehashed_manifest_cannot_hide_changed_derivation(tmp_path, mutation):
    record, sample = fixture(tmp_path)
    output = publish(tmp_path, record, [sample])

    def alter(rows):
        row = rows[0]
        if mutation in {"answer", "question"}:
            row["qa"][mutation] += " changed"
        elif mutation == "selected_fields":
            row["supervision"]["selected_source_fields"]["lower limb"] = "0"
        else:
            key = "recipe_sha256" if mutation == "recipe_hash" else mutation
            row["supervision"][key] = "0" * 64 if mutation == "recipe_hash" else "unsupported"
    rewrite_artifact(output, "accepted.jsonl", alter)
    with pytest.raises(ValueError):
        verify_export(output)


def test_rehashed_manifest_cannot_hide_changed_derivation_audit(tmp_path):
    record, sample = fixture(tmp_path)
    output = publish(tmp_path, record, [sample])
    rewrite_artifact(output, "audit.jsonl", lambda rows: rows[0].update(sample_id="another-sample"))
    with pytest.raises(ValueError, match="derivation audit"):
        verify_export(output)


@pytest.mark.parametrize("field", ["source_quality_index_manifest_sha256", "source_corpus_manifest_sha256",
                                   "source_annotations_sha256"])
def test_invalid_optional_source_corpus_hashes_block_publication(tmp_path, field):
    record, sample = fixture(tmp_path)
    record.metadata[field] = "invalid-hash"
    with pytest.raises(ValueError, match="source checksum"):
        publish(tmp_path, record, [sample])
    assert not (tmp_path / "release").exists()


def test_source_sample_requires_explicit_source_export_mode(tmp_path):
    record, sample = fixture(tmp_path)
    with pytest.raises(ValueError, match="explicit supervision_mode"):
        export_dataset([sample], [record], tmp_path / "release", {"status": "complete", "target_count": 1})


@pytest.mark.parametrize("forbidden", ["model_provenance", "audit_records"])
def test_source_mode_rejects_fictitious_ai_provenance(tmp_path, forbidden):
    record, sample = fixture(tmp_path)
    metadata = {"supervision_mode": "source_reference", "target_count": 1}
    arguments = {}
    if forbidden == "model_provenance":
        metadata[forbidden] = {}
    else:
        arguments[forbidden] = []
    with pytest.raises(ValueError, match="AI audits or model provenance"):
        export_dataset([sample], [record], tmp_path / "release", metadata, **arguments)


def test_source_mode_rejects_mixed_ai_and_source_samples(tmp_path):
    record, source = fixture(tmp_path)
    ai = AcceptedSample(id="synthetic-ai", evidence_id=record.id, split="train", images=record.images,
                        qa=QA(question="Synthetic question?", answer="Synthetic answer.",
                              evidence_quote=record.evidence, labels=["synthetic_fixture"]),
                        judgment=Judgment(evidence_supported=True, visually_answerable=True,
                                          answer_consistent=True, task_relevant=True, question_quality=5,
                                          reason="Synthetic fixture; no model called."))
    with pytest.raises(ValueError, match="only SourceSupervisedSample"):
        publish(tmp_path, record, [source, ai])


def test_explicit_source_mode_can_publish_empty_partial_without_fake_judgments(tmp_path):
    output = tmp_path / "empty-source-release"
    export_dataset([], [], output, {"supervision_mode": "source_reference", "target_count": 100,
                                   "status": "partial", "stop_reason": "no_eligible_source_rows"})
    result = verify_export(output)
    assert result["schema_version"] == 3 and result["status"] == "partial"
    assert result["counts"] == {"train": 0, "validation": 0, "test": 0}
    assert (output / "audit.jsonl").read_text() == ""
    assert not (output / "task.json").exists()


def test_source_mode_rejects_forged_model_evaluation_claim_after_rehash(tmp_path):
    record, sample = fixture(tmp_path)
    output = publish(tmp_path, record, [sample])
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["metadata"]["model_evaluation"] = "passed"
    report_path = output / "report.json"
    report = json.loads(report_path.read_text())
    report["metadata"] = manifest["metadata"]
    report_path.write_text(json.dumps(report))
    manifest["artifacts"]["report.json"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="construction/evaluation claims"):
        verify_export(output)
