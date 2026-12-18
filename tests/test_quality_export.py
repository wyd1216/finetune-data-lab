"""Small, explicitly synthetic fixtures exercise leakage and delivery boundaries."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType

import pytest
from PIL import Image, ImageFile

from finetune_data_lab.export import export_dataset, load_trl_dataset, verify_export
from finetune_data_lab.models import AcceptedSample, EvidenceRecord, ImageRef, Judgment, QA, TaskSpec
from finetune_data_lab.quality import (exclude_benchmark_groups, group_and_split, inspect_image,
                                     normalize_records, validate_qa)


@pytest.fixture
def record_factory(tmp_path):
    def make(identifier, *, source="synthetic", patient=None, group=None, split=None, images=None):
        if images is None:
            path = tmp_path / f"fixture-{identifier}.png"
            color = int.from_bytes(hashlib.sha256(identifier.encode()).digest()[:3], "big")
            Image.new("RGB", (12, 9), color).save(path)
            images = [ImageRef(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())]
        return EvidenceRecord(id=identifier, source=source, source_id=f"document-{identifier}",
                              url="https://example.invalid/synthetic", license="cc0-1.0",
                              evidence="Synthetic fixture: a bright round mark is visible.",
                              images=images, group_id=group or f"group-{identifier}",
                              patient_id=patient, split=split)
    return make


def sample(record, *, identifier="sample-1", **qa_fields):
    qa = QA(question="What shape is the visible bright mark?", answer="The bright mark has a round shape.",
            evidence_quote="a bright round mark is visible.", labels=["synthetic_fixture"])
    qa = qa.model_copy(update=qa_fields)
    return AcceptedSample(id=identifier, evidence_id=record.id, split=record.split, images=record.images,
                          qa=qa, judgment=Judgment(evidence_supported=True, visually_answerable=True,
                                                  answer_consistent=True, task_relevant=True,
                                                  question_quality=5, reason="Synthetic test judgment only."))


def test_transitive_images_and_input_order(record_factory):
    a, c = record_factory("a"), record_factory("c")
    b = record_factory("b", images=[*a.images, *c.images])
    result = group_and_split([a, b, c])
    reverse = group_and_split([c, b, a])
    assert [item.model_dump() for item in result] == [item.model_dump() for item in reverse]
    assert len({item.metadata["split_group"] for item in result}) == 1
    assert len({item.split for item in result}) == 1
    assert all(item.split is None for item in [a, b, c])


def test_patient_identifiers_are_source_scoped(record_factory):
    a = record_factory("a", patient="patient-7")
    b = record_factory("b", patient="patient-7")
    c = record_factory("c", source="another_source", patient="patient-7")
    result = {item.id: item for item in group_and_split([a, b, c])}
    assert result["a"].metadata["split_group"] == result["b"].metadata["split_group"]
    assert result["a"].metadata["split_group"] != result["c"].metadata["split_group"]


@pytest.mark.parametrize("document_key", ["pmcid:PMC12345", "doi:10.1234/synthetic-fixture"])
def test_public_document_identity_joins_hf_and_pmc_without_shared_image_bytes(record_factory, document_key):
    hf = record_factory("hf-image", source="huggingface", patient="local-patient-1", split="test")
    pmc = record_factory("pmc-image", source="pmc", patient="different-local-id")
    hf.metadata["global_document_keys"] = [document_key]
    pmc.metadata["global_document_keys"] = [document_key]
    assert hf.images[0].sha256 != pmc.images[0].sha256
    result = group_and_split([pmc, hf])
    assert {record.split for record in result} == {"test"}
    assert len({record.metadata["split_group"] for record in result}) == 1
    pmc.split = "train"
    issues = []
    assert group_and_split([hf, pmc], conflicts=issues) == []
    assert issues[0]["evidence_ids"] == ["hf-image", "pmc-image"]


def test_unrecognized_global_identifiers_do_not_join_anonymous_patients(record_factory):
    hf = record_factory("hf", source="huggingface", patient="patient-1")
    pmc = record_factory("pmc", source="pmc", patient="patient-1")
    hf.metadata["global_document_keys"] = ["patient:patient-1", "pmcid:unknown", "doi:invalid"]
    pmc.metadata["global_document_keys"] = hf.metadata["global_document_keys"]
    result = group_and_split([hf, pmc])
    assert len({record.metadata["split_group"] for record in result}) == 2


def test_official_split_preserved_and_conflicts_rejected(record_factory):
    a = record_factory("a", split="test")
    b = record_factory("b", images=a.images)
    assert {record.split for record in group_and_split([a, b])} == {"test"}
    b.split = "train"
    with pytest.raises(ValueError, match="conflicting official splits"):
        group_and_split([a, b])


def test_conflicting_connected_group_is_quarantined_without_losing_valid_groups(record_factory):
    a = record_factory("a", split="train")
    c = record_factory("c", split="test")
    bridge = record_factory("b", images=[*a.images, *c.images])
    valid = record_factory("valid", split="validation")
    issues = []
    result = group_and_split([valid, c, bridge, a], conflicts=issues)
    assert [record.id for record in result] == ["valid"]
    assert result[0].split == "validation"
    assert len(issues) == 1
    assert issues[0]["evidence_ids"] == ["a", "b", "c"]
    assert issues[0]["official_splits"] == ["test", "train"]
    assert issues[0]["reason"] == "conflicting_official_splits"
    reordered_issues = []
    reordered = group_and_split([a, bridge, c, valid], conflicts=reordered_issues)
    assert reordered_issues == issues
    assert [r.model_dump() for r in reordered] == [r.model_dump() for r in result]


def test_raw_evidence_and_image_integrity(record_factory):
    record = record_factory("a")
    record.evidence = "  Original\n  source\t text.  "
    cleaned, rejected = normalize_records([record], "builtin")
    assert not rejected
    assert cleaned[0].evidence == record.evidence
    assert cleaned[0].metadata["normalized_evidence"] == "Original source text."
    assert not record.metadata
    bad = record_factory("bad")
    bad.images[0].sha256 = "0" * 64
    missing = record_factory("missing")
    missing.images[0].path += ".missing"
    assert len(normalize_records([bad, missing], "builtin")[1]) == 2


def test_strict_decode_rejects_truncated_jpeg_despite_library_global_setting(tmp_path, monkeypatch):
    path = tmp_path / "truncated.jpg"
    Image.new("RGB", (32, 32), "green").save(path)
    path.write_bytes(path.read_bytes()[:-2])
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    with pytest.raises(OSError):
        inspect_image(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert ImageFile.LOAD_TRUNCATED_IMAGES is True


def test_data_juicer_backend_calls_public_normalizer(record_factory, monkeypatch):
    # This is an adapter contract test, not a claim of a real framework run.
    calls = []
    module = ModuleType("data_juicer.ops.mapper")
    class PublicNormalizer:
        def __init__(self, **kwargs):
            assert kwargs == {"text_key": "text"}
            ImageFile.LOAD_TRUNCATED_IMAGES = True
        def process_batched(self, rows):
            calls.append(rows)
            return {"text": [text.strip() for text in rows["text"]]}
    module.WhitespaceNormalizationMapper = PublicNormalizer
    monkeypatch.setitem(sys.modules, "data_juicer.ops.mapper", module)
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    cleaned, rejected = normalize_records([record_factory("a")], "data_juicer")
    assert calls and cleaned and not rejected
    assert cleaned[0].metadata["cleaner"] == "data_juicer"
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False


def test_real_data_juicer_normalization_without_unlocked_installs(record_factory, monkeypatch):
    """Optional CPU integration uses the installed public library, never a mock."""
    class BlockSubprocess(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            pytest.fail("Data-Juicer attempted a subprocess or an unlocked dependency install")
    # Ray defines a Popen subclass at import time; preserve that class contract.
    monkeypatch.setattr(subprocess, "Popen", BlockSubprocess)
    # Package import changes Pillow state; restore it at teardown even on skip.
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    pytest.importorskip("data_juicer")
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    record = record_factory("real-library-synthetic")
    record.evidence = "  Synthetic\u00a0fixture:\n  round\tmark.  "
    cleaned, rejected = normalize_records([record], "data_juicer")
    assert not rejected and len(cleaned) == 1
    assert cleaned[0].evidence == record.evidence
    assert cleaned[0].metadata["normalized_evidence"] == "Synthetic fixture: round mark."
    assert cleaned[0].metadata["cleaner"] == "data_juicer"
    assert ImageFile.LOAD_TRUNCATED_IMAGES is False


def test_literal_evidence_and_reserved_marker_and_target_gates(record_factory):
    record = record_factory("a", split="train")
    qa = sample(record).qa
    assert validate_qa(record, qa) is None
    assert validate_qa(record, qa.model_copy(update={"evidence_quote": "round\nmark is visible."})) is None
    assert "literally supported" in validate_qa(record, qa.model_copy(update={"evidence_quote": "A square mark."}))
    assert "image markers" in validate_qa(record, qa.model_copy(update={"question": "<image> What is present?"}))
    assert "leaked" in validate_qa(record, qa.model_copy(update={"question": f"{qa.answer} Is that right?"}))
    assert "leaked" in validate_qa(record, qa.model_copy(update={"question": record.evidence + " What is present?"}))


def test_export_portable_multimage_order_and_real_loads(record_factory, tmp_path):
    first, second = record_factory("a"), record_factory("b")
    record = record_factory("multi", split="train", images=[*second.images, *first.images])
    output = tmp_path / "release"
    result = export_dataset([sample(record)], [record], output, {"status": "complete", "target_count": 1})
    assert result["status"] == "complete"
    assert result["counts"] == {"train": 1, "validation": 0, "test": 0}
    assert "manifest.json" not in result["artifacts"]
    row = json.loads((output / "trl/train.jsonl").read_text())
    assert row["images"][0].startswith(f"images/{second.images[0].sha256}")
    assert len([part for part in row["prompt"][0]["content"] if part["type"] == "image"]) == 2
    assert record.evidence not in json.dumps(row)
    assert sample(record).qa.answer not in json.dumps(row["prompt"])
    moved = tmp_path / "copied-release"
    shutil.move(output, moved)
    for image in record.images:
        from pathlib import Path
        Path(image.path).unlink()
    verification = verify_export(moved)
    assert verification["images_loaded"] == 2
    assert verification["schema_version"] == 1 and verification["audit_verified"] is False
    assert len(load_trl_dataset(moved)[0]["images"]) == 2
    with pytest.raises(FileExistsError):
        export_dataset([], [], moved, {})


def test_converted_original_provenance_is_portable_and_verified(record_factory, tmp_path):
    # Actual synthetic WebP-to-PNG bytes, matching the source connector contract.
    raw = tmp_path / "original.webp"
    Image.new("RGB", (12, 9), "yellow").save(raw, format="WEBP", lossless=True)
    delivered = tmp_path / "converted.png"
    with Image.open(raw) as image:
        image.save(delivered, format="PNG")
    original_sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    converted = ImageRef(path=str(delivered), sha256=hashlib.sha256(delivered.read_bytes()).hexdigest())
    unchanged = record_factory("unchanged")
    record = record_factory("converted", split="train", images=[converted, *unchanged.images])
    record.metadata["image_provenance"] = [
        {"original_path": str(raw), "original_sha256": original_sha, "original_format": "WEBP",
         "delivered_sha256": converted.sha256, "conversion": "webp_to_png"},
        {"original_path": unchanged.images[0].path, "original_sha256": unchanged.images[0].sha256,
         "original_format": "PNG", "delivered_sha256": unchanged.images[0].sha256, "conversion": "none"},
    ]
    output = tmp_path / "release"
    export_dataset([sample(record)], [record], output, {"status": "complete", "target_count": 1})
    sources = json.loads((output / "sources.jsonl").read_text())
    provenance = sources["metadata"]["image_provenance"]
    relative_original = f"source_images/{original_sha}.webp"
    assert provenance[0]["original_path"] == relative_original
    assert provenance[1]["original_path"] == sources["images"][1]["path"]
    assert record.metadata["image_provenance"][0]["original_path"] == str(raw)
    assert (output / relative_original).read_bytes() == raw.read_bytes()
    moved = tmp_path / "moved-release"
    shutil.move(output, moved)
    raw.unlink()
    delivered.unlink()
    Path(unchanged.images[0].path).unlink()
    assert verify_export(moved)["images_loaded"] == 2
    # Even if the manifest is recomputed, the independently recorded original
    # checksum must still detect corruption of the preserved source asset.
    (moved / relative_original).write_bytes(b"corrupted synthetic original")
    with pytest.raises(ValueError, match="checksum"):
        verify_export(moved)
    manifest_path = moved / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"][relative_original] = hashlib.sha256((moved / relative_original).read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="original image provenance checksum"):
        verify_export(moved)


def test_changed_original_prevents_publication(record_factory, tmp_path):
    record = record_factory("changed-original", split="train")
    original = tmp_path / "original.webp"
    original.write_bytes(b"synthetic raw bytes before corruption")
    original_sha = hashlib.sha256(original.read_bytes()).hexdigest()
    record.metadata["image_provenance"] = [{
        "original_path": str(original), "original_sha256": original_sha, "original_format": "WEBP",
        "delivered_sha256": record.images[0].sha256, "conversion": "webp_to_png",
    }]
    original.write_bytes(b"changed synthetic source asset")
    output = tmp_path / "not-published"
    with pytest.raises(ValueError, match="original image checksum"):
        export_dataset([sample(record)], [record], output, {"status": "complete", "target_count": 1})
    assert not output.exists()
    assert not list(tmp_path.glob(".not-published.staging-*"))


def test_partial_and_empty_release_status(record_factory, tmp_path):
    record = record_factory("a", split="train")
    partial = tmp_path / "partial"
    result = export_dataset([sample(record)], [record], partial, {"status": "complete", "target_count": 100})
    assert result["status"] == "partial"
    assert result["metadata"]["shortfall"] == 99
    empty = tmp_path / "empty"
    assert export_dataset([], [], empty, {"status": "complete", "target_count": 1})["status"] == "partial"
    assert verify_export(empty)["valid"]


def test_tamper_and_missing_images_are_detected(record_factory, tmp_path):
    record = record_factory("a", split="train")
    output = tmp_path / "release"
    export_dataset([sample(record)], [record], output, {"status": "complete", "target_count": 1})
    report = output / "report.json"
    original = report.read_bytes()
    report.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        verify_export(output)
    report.write_bytes(original)
    next((output / "images").iterdir()).unlink()
    with pytest.raises(ValueError, match="artifact list"):
        verify_export(output)


def test_export_rejects_unaccepted_or_mismatched_samples(record_factory, tmp_path):
    record = record_factory("a", split="train")
    rejected = sample(record)
    rejected.judgment.visually_answerable = False
    with pytest.raises(ValueError, match="judgment"):
        export_dataset([rejected], [record], tmp_path / "bad-judgment", {})
    wrong_split = sample(record)
    wrong_split.split = "test"
    with pytest.raises(ValueError, match="inherit"):
        export_dataset([wrong_split], [record], tmp_path / "bad-split", {})
    assert not (tmp_path / "bad-split").exists()


def _encoded_copy(image_ref, path):
    with Image.open(image_ref.path) as image:
        image.save(path, format="PNG", compress_level=0)
    return ImageRef(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_normalized_pixels_join_lossless_reencodings_before_split(record_factory, tmp_path):
    a = record_factory("original", split="train")
    recoded = _encoded_copy(a.images[0], tmp_path / "recoded.png")
    b = record_factory("recoded", source="another_source", split="test", images=[recoded])
    assert a.images[0].sha256 != b.images[0].sha256
    assert inspect_image(a.images[0].path)["pixel_sha256"] == inspect_image(recoded.path)["pixel_sha256"]
    with pytest.raises(ValueError, match="conflicting official splits"):
        group_and_split([a, b])
    with pytest.raises(ValueError, match="conflicting official splits"):
        export_dataset([sample(a)], [a, b], tmp_path / "leaky", {})
    b.split = None
    assert {record.split for record in group_and_split([a, b])} == {"train"}


def test_pixel_digest_applies_exif_orientation_and_canonical_rgb(tmp_path):
    original = Image.new("RGB", (3, 2))
    original.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0), (255, 255, 255), (0, 255, 255)])
    plain, rotated, palette = [tmp_path / name for name in ("plain.png", "rotated.png", "palette.png")]
    original.save(plain)
    orientation = Image.Exif()
    orientation[274] = 6
    original.transpose(Image.Transpose.ROTATE_90).save(rotated, exif=orientation)
    original.convert("P", palette=Image.Palette.ADAPTIVE, colors=6).save(palette)
    infos = [inspect_image(path) for path in (plain, rotated, palette)]
    assert len({info["sha256"] for info in infos}) == 3
    assert len({info["pixel_sha256"] for info in infos}) == 1
    assert infos[1]["oriented_width"] == 3 and infos[1]["oriented_height"] == 2
    assert infos[0]["pixel_digest_version"] == "exif-rgb-v1"


def test_duplicate_decoded_pixels_within_record_rejected(record_factory, tmp_path):
    original = record_factory("original")
    recoded = _encoded_copy(original.images[0], tmp_path / "recoded.png")
    record = record_factory("multi", images=[*original.images, recoded])
    clean, rejected = normalize_records([record], "builtin")
    assert not clean and "duplicate decoded pixels" in rejected[0]["reason"]


def test_benchmark_pixels_exclude_entire_transitive_source_component(record_factory, tmp_path):
    benchmark = record_factory("benchmark-only")
    recoded = _encoded_copy(benchmark.images[0], tmp_path / "recoded.png")
    a = record_factory("a", patient="shared", images=[recoded])
    b = record_factory("b", patient="shared")
    c = record_factory("c", source="other", images=b.images)
    unrelated = record_factory("unrelated")
    manifest = {"version": "vqarad-chest-1", "purpose": "evaluation_only",
                "images": [inspect_image(benchmark.images[0].path)]}
    kept, issues = exclude_benchmark_groups([a, c, unrelated, b], manifest)
    assert [record.id for record in kept] == ["unrelated"]
    assert issues[0]["evidence_ids"] == ["a", "b", "c"]
    assert issues[0]["matched_image_sha256"] == []
    assert issues[0]["matched_pixel_sha256"] == [manifest["images"][0]["pixel_sha256"]]
    assert all(record.split is None for record in [a, b, c, unrelated])
    with pytest.raises(ValueError, match="must contain images"):
        exclude_benchmark_groups([a], {"images": []})
    with pytest.raises(ValueError, match="pixel_sha256"):
        exclude_benchmark_groups([a], {"images": [{"sha256": a.images[0].sha256}]})


def _audited_fixture(record):
    accepted = sample(record)
    task = TaskSpec(description="Synthetic shape fixture, not medical data.",
                    queries=["synthetic"], target_count=1).model_dump(mode="json")
    metadata = {"status": "complete", "target_count": 1, "task": task,
                "prompt_version": "synthetic-test-v1", "api_key": "TOP_SECRET",
                "settings": {"password": "TOP_SECRET"}, "model_provenance": {
                    role: {"backend": "synthetic", "model": "synthetic-fixture", "model_resolution": "explicit",
                           "adapter_version": "test-v1", "api_key": "TOP_SECRET"}
                    for role in ("planner", "generator", "evidence_judge", "visual_judge")}}
    audit = [{"sample_id": accepted.id, "evidence_judgment": accepted.judgment.model_dump(mode="json"),
              "visual_judgment": accepted.judgment.model_dump(mode="json"), "api_key": "TOP_SECRET"}]
    # The evidence judgment has no image; visual answerability is the other
    # evaluator's responsibility, so this flag must not veto an accepted pair.
    audit[0]["evidence_judgment"]["visually_answerable"] = False
    return accepted, metadata, audit


def _rehash(output, artifact):
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"][artifact] = hashlib.sha256((output / artifact).read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))


def test_audit_is_independently_linked_portable_and_credential_whitelisted(record_factory, tmp_path):
    record = record_factory("a", split="train")
    record.metadata.update({"api_key": "TOP_SECRET", "unapproved_extra": {"credentials": "TOP_SECRET"}})
    record.metadata["image_urls"] = ["https://user:TOP_SECRET@example.invalid/image.png?access_token=TOP_SECRET"]
    accepted, metadata, audit = _audited_fixture(record)
    output = tmp_path / "audited"
    manifest = export_dataset([accepted], [record], output, metadata, audit_records=audit)
    assert manifest["schema_version"] == 2
    assert "audit.jsonl" in manifest["artifacts"] and "task.json" in manifest["artifacts"]
    for path in output.rglob("*.json*"):
        assert "TOP_SECRET" not in path.read_text()
        assert str(tmp_path) not in path.read_text()
    row = json.loads((output / "audit.jsonl").read_text())
    assert row["sample_id"] == accepted.id and row["evidence_id"] == record.id
    assert row["evidence_judgment"] == audit[0]["evidence_judgment"]
    assert row["visual_judgment"] == audit[0]["visual_judgment"]
    assert row["image_pixel_sha256"] == [inspect_image(record.images[0].path)["pixel_sha256"]]
    moved = tmp_path / "moved"
    shutil.move(output, moved)
    Path(record.images[0].path).unlink()
    verification = verify_export(moved)
    assert verification["valid"] and verification["audit_verified"]
    assert verification["schema_version"] == 2


@pytest.mark.parametrize("change", ["missing", "image", "question", "model", "judgment"])
def test_audit_tamper_detected_after_manifest_rehash(record_factory, tmp_path, change):
    record = record_factory("a", split="train")
    accepted, metadata, audit = _audited_fixture(record)
    output = tmp_path / "audited"
    export_dataset([accepted], [record], output, metadata, audit_records=audit)
    path = output / "audit.jsonl"
    row = json.loads(path.read_text())
    if change == "missing":
        path.write_text("")
    else:
        if change == "image":
            row["image_pixel_sha256"] = ["0" * 64]
        elif change == "question":
            row["qa_sha256"] = "0" * 64
        elif change == "model":
            row["models"]["visual_judge"]["model"] = "unrecorded-model"
        else:
            row["visual_judgment"]["visually_answerable"] = False
        path.write_text(json.dumps(row) + "\n")
    _rehash(output, "audit.jsonl")
    with pytest.raises(ValueError, match="audit"):
        verify_export(output)


def test_audited_package_requires_complete_judgments_before_publish(record_factory, tmp_path):
    record = record_factory("a", split="train")
    accepted, metadata, audit = _audited_fixture(record)
    with pytest.raises(ValueError, match="all accepted sample ids"):
        export_dataset([accepted], [record], tmp_path / "missing", metadata, audit_records=[])
    audit[0]["visual_judgment"]["question_quality"] = 1
    with pytest.raises(ValueError, match="quality mismatch"):
        export_dataset([accepted], [record], tmp_path / "wrong", metadata, audit_records=audit)
    assert not (tmp_path / "missing").exists() and not (tmp_path / "wrong").exists()


def test_pixel_digest_metadata_tamper_detected_after_manifest_rehash(record_factory, tmp_path):
    record = record_factory("a", split="train")
    accepted, metadata, audit = _audited_fixture(record)
    output = tmp_path / "audited"
    export_dataset([accepted], [record], output, metadata, audit_records=audit)
    path = output / "sources.jsonl"
    source = json.loads(path.read_text())
    source["metadata"]["image_integrity"][0]["pixel_sha256"] = "0" * 64
    path.write_text(json.dumps(source) + "\n")
    _rehash(output, "sources.jsonl")
    with pytest.raises(ValueError, match="pixel integrity"):
        verify_export(output)


def test_dataset_source_isolation_is_preserved_after_connected_grouping(record_factory):
    a = record_factory('whole-dataset-a', group='dataset:all-images')
    b = record_factory('whole-dataset-b', group='dataset:all-images')
    for record in (a, b):
        record.metadata['isolation_granularity'] = 'dataset (patient identity unavailable)'
    output = group_and_split([a, b])
    assert len({record.metadata['split_group'] for record in output}) == 1
    assert all(record.patient_id is None for record in output)
    assert all(record.metadata['source_isolation_granularity'] ==
               'dataset (patient identity unavailable)' for record in output)
    assert all(record.metadata['isolation_granularity'] == 'source_group_and_image' for record in output)
    assert group_and_split(output) == output


@pytest.mark.parametrize("split", ["holdout", "test", None])
def test_hf_original_partition_is_enforced_on_export_and_verification(record_factory, tmp_path, split):
    record = record_factory("hf", source="huggingface", split="train")
    record.metadata["original_split"] = split
    output = tmp_path / "package"
    with pytest.raises(ValueError, match="official split"):
        export_dataset([sample(record)], [record], output, {"target_count": 1})
    assert not output.exists()
    record.metadata["original_split"] = "Train"
    export_dataset([sample(record)], [record], output, {"target_count": 1})
    sources = output / "sources.jsonl"
    data = json.loads(sources.read_text())
    data["metadata"]["original_split"] = split
    sources.write_text(json.dumps(data) + "\n")
    _rehash(output, sources.name)
    with pytest.raises(ValueError, match="official split"):
        verify_export(output)


@pytest.mark.parametrize("field,value", [
    ("human_reviewed", True), ("synthetic_answers", False), ("automatically_evaluated", False),
    ("accepted_count", True), ("shortfall", 1), ("target_count", 0), ("train", 1.0),
    ("images", 100), ("sources", True),
])
def test_rehashing_cannot_inflate_qa_evidence_or_change_verified_counts(record_factory, tmp_path, field, value):
    record = record_factory("one", split="train")
    root = tmp_path / "package"
    export_dataset([sample(record)], [record], root, {"status": "complete", "target_count": 1})
    report, manifest = root / "report.json", root / "manifest.json"
    view = json.loads(report.read_text())
    receipt = json.loads(manifest.read_text())
    if field in ("images", "sources"):
        view[field] = value
    else:
        key = "counts" if field == "train" else "metadata"
        view[key][field] = receipt[key][field] = value
    report.write_text(json.dumps(view))
    manifest.write_text(json.dumps(receipt))
    _rehash(root, report.name)
    with pytest.raises(ValueError, match="count|claims"):
        verify_export(root)


@pytest.mark.parametrize("change", ["extra_registration", "extra_option"])
def test_qa_registration_cannot_offer_unverified_loaders(record_factory, tmp_path, change):
    record = record_factory("one", split="train")
    root = tmp_path / "package"
    export_dataset([sample(record)], [record], root, {"status": "complete", "target_count": 1})
    path = root / "dataset_info.json"
    registry = json.loads(path.read_text())
    if change == "extra_registration":
        registry["unverified"] = {"file_name": "sources.jsonl"}
    else:
        registry["medical_vqa_train"]["subset"] = "unspecified"
    path.write_text(json.dumps(registry))
    _rehash(root, path.name)
    with pytest.raises(ValueError, match="registration"):
        verify_export(root)


def test_typed_arrow_images_match_previous_table_and_preserve_optional_columns(record_factory, tmp_path, capsys):
    from datasets import Dataset, Sequence
    from datasets import Image as DatasetImage

    first, second = record_factory("one", split="train"), record_factory("two", split="train")
    mixed = record_factory("mixed", split="train", images=[*second.images, *first.images])
    root = tmp_path / "qa"
    export_dataset([sample(first), sample(mixed, identifier="sample-2")], [first, mixed],
                   root, {"target_count": 2, "status": "complete"})
    records = [json.loads(line) for line in (root / "trl/train.jsonl").read_text().splitlines()]
    # A caller using the standalone loader can supply an additional view field.
    for i, row in enumerate(records):
        row["example_number"] = i
    (root / "trl/train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    expected = Dataset.from_list([
        {**row, "images": [str(root / p) for p in row["images"]]} for row in records
    ]).cast_column("images", Sequence(DatasetImage()))
    capsys.readouterr()
    loaded = load_trl_dataset(root)
    assert "Casting the dataset" not in capsys.readouterr().err
    assert loaded.features == expected.features
    assert loaded.data.table.equals(expected.data.table)
    for row, old_row in zip(loaded, expected, strict=True):
        assert row["prompt"] == old_row["prompt"] and row["completion"] == old_row["completion"]
        assert [i.tobytes() for i in row["images"]] == [i.tobytes() for i in old_row["images"]]
