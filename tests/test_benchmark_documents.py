"""Synthetic document identities; no clinical labels or shared assets."""
import copy
import hashlib

from PIL import Image
import pytest

from finetune_data_lab.benchmark_documents import (
    SOURCE_DOCUMENTS_VERSION, benchmark_source_documents,
)
from finetune_data_lab.benchmark_identity import merge_identity_manifests
from finetune_data_lab.models import EvidenceRecord, ImageRef
from finetune_data_lab.quality import exclude_benchmark_groups, inspect_image
from finetune_data_lab.storage import digest, read_json, write_json


def manifest(*ids, images=None):
    return {
        "version": "synthetic-reference-1", "purpose": "evaluation_only",
        "images": [] if images is None else images,
        "source_documents_version": SOURCE_DOCUMENTS_VERSION,
        "source_documents": [{"source": "pmc", "source_id": value} for value in ids],
    }


@pytest.fixture
def record(tmp_path):
    def create(name, *, pmcid=None, source="pmc", source_id=None, metadata=None,
               group=None, patient=None, images=None):
        if images is None:
            path = tmp_path / f"{name}.png"
            color = tuple(hashlib.sha256(name.encode()).digest()[:3])
            Image.new("RGB", (8, 8), color).save(path)
            images = [ImageRef(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())]
        return EvidenceRecord(
            id=name, source=source, source_id=source_id or f"{pmcid}.1:F{name}",
            url="https://example.invalid/synthetic", license="cc0-1.0",
            evidence="Synthetic image with an unspecified shape.", images=images,
            group_id=group or (f"pmc:{pmcid}" if pmcid else name), patient_id=patient,
            metadata={} if metadata is None else metadata,
        )
    return create


def test_same_document_different_images_and_article_versions_are_excluded(record):
    a = record("a", pmcid="PMC123", source_id="PMC123.1:F1")
    b = record("b", pmcid="PMC123", source_id="PMC123.7:case:abcdef")
    keep = record("keep", pmcid="PMC1234")
    before = [r.model_dump() for r in [a, b, keep]]
    kept, issues = exclude_benchmark_groups([b, keep, a], manifest("PMC123"))
    assert [r.id for r in kept] == ["keep"]
    assert len(issues) == 1 and issues[0]["evidence_ids"] == ["a", "b"]
    assert issues[0]["matched_source_documents"] == [{"source": "pmc", "source_id": "PMC123"}]
    assert issues[0]["source_documents_version"] == SOURCE_DOCUMENTS_VERSION
    assert issues[0]["matched_image_sha256"] == issues[0]["matched_pixel_sha256"] == []
    assert [r.model_dump() for r in [a, b, keep]] == before


@pytest.mark.parametrize("source_id", [
    "PMC123", "PMC123.1", "PMC123:F1", "PMC123.12:F1", "PMC123.2:case:abc",
])
def test_native_source_id_fallback_requires_no_new_metadata(record, source_id):
    item = record("native", pmcid="PMC123", source_id=source_id, group="original-local-group")
    kept, issues = exclude_benchmark_groups([item], manifest("PMC123"))
    assert kept == [] and issues[0]["evidence_ids"] == ["native"]


def test_document_hit_excludes_transitive_patient_image_and_cross_connector_groups(record):
    a = record("a", pmcid="PMC123")
    mirror = record("mirror", source="huggingface", source_id="dataset/config/train/0",
                    metadata={"global_document_keys": ["pmcid:PMC123"]}, patient="known-source-patient")
    linked = record("linked", source="huggingface", source_id="dataset/config/train/1",
                    patient="known-source-patient")
    pixel_copy = record("copy", source="other", source_id="unrelated-source-row", images=linked.images)
    unrelated = record("safe", pmcid="PMC1234")
    # Native metadata explicitly connects the PMC and cross-connector copies.
    a.metadata["global_document_keys"] = ["pmcid:PMC123"]
    rows = [unrelated, linked, pixel_copy, mirror, a]
    kept, issues = exclude_benchmark_groups(rows, manifest("PMC123"))
    assert [r.id for r in kept] == ["safe"]
    assert issues[0]["evidence_ids"] == ["a", "copy", "linked", "mirror"]
    reversed_result = exclude_benchmark_groups(list(reversed(rows)), manifest("PMC123"))
    assert reversed_result == (kept, issues)


def test_cross_connector_local_source_id_is_not_a_public_document(record):
    unrelated = record("local", source="huggingface", source_id="PMC123", group="local")
    kept, issues = exclude_benchmark_groups([unrelated], manifest("PMC123"))
    assert kept == [unrelated] and issues == []


def test_inconsistent_explicit_native_ids_cannot_hide_document_match(record):
    item = record("native", pmcid="PMC1234", source_id="PMC1234.1:F1",
                  metadata={"pmcid": "PMC123"})
    assert exclude_benchmark_groups([item], manifest("PMC123"))[0] == []


@pytest.mark.parametrize("change", [
    {"source_documents_version": "source-documents-2"},
    {"source_documents_version": None},
    {"source_documents_version": True},
    {"source_documents": None},
    {"source_documents": {}},
    {"source_documents": [None]},
    {"source_documents": [{"source": "PMC", "source_id": "PMC123"}]},
    {"source_documents": [{"source": "doi", "source_id": "10.1000/synthetic"}]},
    {"source_documents": [{"source": "pmc", "source_id": "PMC123", "patient_id": "invented"}]},
    {"source_documents": [{"source": "pmc", "source_id": "PMC123", "origins": []}]},
    {"source_documents": [{"source": "pmc", "source_id": 123}]},
    {"source_documents": [{"source": "pmc", "source_id": "PMC0"}]},
    {"source_documents": [{"source": "pmc", "source_id": "PMC0123"}]},
    {"source_documents": [{"source": "pmc", "source_id": "pmc123"}]},
    {"source_documents": [{"source": "pmc", "source_id": " PMC123"}]},
    {"source_documents": [{"source": "pmc", "source_id": "PMC123.1"}]},
    {"source_documents": [{"source": "pmc", "source_id": "PMC123:F1"}]},
    {"source_documents": [{"source": "pmc", "source_id": "PMC１２３"}]},
    {"purpose": "training"},
])
def test_malformed_or_unknown_document_contract_fails_even_with_no_records(change):
    value = manifest("PMC123")
    value.update(change)
    with pytest.raises(ValueError):
        exclude_benchmark_groups([], value)


@pytest.mark.parametrize("missing", ["source_documents", "source_documents_version", "purpose"])
def test_partial_document_extension_fails_closed(missing):
    value = manifest("PMC123")
    del value[missing]
    with pytest.raises(ValueError):
        exclude_benchmark_groups([], value)


@pytest.mark.parametrize("source_id", [
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/", "PMC1234-extra", "PMC123.0:F1",
    "PMC123:F1 trailing", "PMC1234/F1", "PMC123::F1", "pmc123:F1",
])
def test_malformed_native_identity_fails_closed_in_document_mode(record, source_id):
    item = record("invalid", pmcid="PMC123", source_id=source_id)
    with pytest.raises(ValueError, match="PMC source_id"):
        exclude_benchmark_groups([item], manifest("PMC123"))


@pytest.mark.parametrize("metadata", [
    {"global_document_keys": "pmcid:PMC123"},
    {"global_document_keys": [123]},
    {"global_document_keys": ["pmcid:PMC0123"]},
    {"pmcid": "PMC123.1"},
])
def test_malformed_record_document_metadata_fails_closed(record, metadata):
    item = record("invalid", pmcid="PMC123", metadata=metadata)
    with pytest.raises(ValueError):
        exclude_benchmark_groups([item], manifest("PMC123"))


def test_old_image_only_manifest_keeps_old_behavior_and_issue_shape(record):
    item = record("legacy", pmcid="PMC123", source_id="legacy-unparsed-id",
                  metadata={"global_document_keys": None})
    legacy = {"images": [inspect_image(item.images[0].path)]}
    kept, issues = exclude_benchmark_groups([item], legacy)
    assert not kept and len(issues) == 1
    assert set(issues[0]) == {
        "stage", "reason", "evidence_ids", "split_group", "matched_image_sha256", "matched_pixel_sha256"}
    assert benchmark_source_documents(legacy) == []
    with pytest.raises(ValueError, match="must contain images"):
        exclude_benchmark_groups([], {"images": []})


def test_document_extension_preserves_image_matching_and_validates_images(record):
    a = record("a", pmcid="PMC123")
    b = record("b", pmcid="PMC999")
    value = manifest("PMC123", images=[inspect_image(b.images[0].path)])
    kept, issues = exclude_benchmark_groups([a, b], value)
    assert not kept and len(issues) == 2
    value["images"][0]["pixel_sha256"] = "not-a-hash"
    with pytest.raises(ValueError, match="pixel_sha256"):
        exclude_benchmark_groups([], value)


def test_union_propagates_documents_and_parent_receipts_deterministically(tmp_path, record):
    one, two, output = [tmp_path / name for name in ["one.json", "two.json", "union.json"]]
    write_json(one, manifest("PMC456", "PMC123", "PMC123"))
    write_json(two, manifest("PMC123"))
    report = merge_identity_manifests([two, one], output)
    assert report["version"] == "benchmark-identity-union-2"
    assert report["source_documents_version"] == SOURCE_DOCUMENTS_VERSION
    assert report["images"] == []
    assert report["source_documents"] == [
        {"source": "pmc", "source_id": "PMC123"}, {"source": "pmc", "source_id": "PMC456"}]
    assert report["counts"]["unique_source_documents"] == 2
    assert len(report["source_document_origins"][0]["origins"]) == 2
    assert len(report["source_document_origins"][1]["origins"]) == 1
    for parent in report["parents"]:
        path = output.parent / parent["path"]
        assert parent["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert parent["semantic_sha256"] == digest(read_json(path))
        assert parent["source_documents_version"] == SOURCE_DOCUMENTS_VERSION
    original = output.read_bytes()
    assert merge_identity_manifests([one, two], output) == report
    assert output.read_bytes() == original
    item = record("new-figure", pmcid="PMC123", source_id="PMC123.4:never-listed")
    assert exclude_benchmark_groups([item], read_json(output))[0] == []


def test_union_image_only_outputs_remain_version_one_without_extension_fields(tmp_path):
    parent, output = tmp_path / "parent.json", tmp_path / "union.json"
    write_json(parent, {"version": "synthetic-1", "purpose": "evaluation_only",
                        "images": [{"sha256": "a" * 64, "pixel_sha256": "b" * 64}]})
    result = merge_identity_manifests([parent], output)
    assert result["version"] == "benchmark-identity-union-1"
    assert not {"source_documents", "source_documents_version", "source_document_origins"} & set(result)
    assert "unique_source_documents" not in result["counts"]
    assert "declared_source_documents" not in result["parents"][0]


def test_union_rejects_unknown_document_version_without_publishing(tmp_path):
    parent, output = tmp_path / "parent.json", tmp_path / "union.json"
    value = manifest("PMC123")
    value["source_documents_version"] = "future-version"
    write_json(parent, value)
    with pytest.raises(ValueError, match="source_documents_version"):
        merge_identity_manifests([parent], output)
    assert not output.exists()


def test_pipeline_document_fields_enter_existing_resume_fingerprint(tmp_path):
    from finetune_data_lab import pipeline
    from finetune_data_lab.demo import collect_fixture
    from test_pipeline import DESCRIPTION, StubRunner, config

    path, root = tmp_path / "benchmark.json", tmp_path / "run"
    value = manifest("PMC123")
    write_json(path, value)
    settings = config().model_copy(update={"benchmark_manifest": str(path)})
    runner = StubRunner()

    def collector(task, settings, directory):
        rows, issues = collect_fixture(task, settings, directory)
        for item in rows:
            item.source = "pmc"
            item.source_id = "PMC123.9:F-unlisted"
            item.group_id = "pmc:PMC123"
        return rows, issues

    result = pipeline.build(DESCRIPTION, settings, root, runner=runner,
                            collector=collector, validation_mode="fixture")
    assert result["accepted_count"] == 0
    assert [r["role"] for r in runner.requests] == ["planner"]
    request = read_json(root / "invocation.json")
    assert request["benchmark_manifest_sha256"] == digest(value)
    changed = copy.deepcopy(value)
    changed["source_documents"][0]["source_id"] = "PMC456"
    write_json(path, changed)
    with pytest.raises(ValueError, match="Resume requires"):
        pipeline.build(DESCRIPTION, settings, root, runner=runner, resume=True,
                       collector=collector, validation_mode="fixture")
    assert [r["role"] for r in runner.requests] == ["planner"]


def test_invalid_document_version_stops_before_run_directory_or_model_call(tmp_path):
    from finetune_data_lab import pipeline
    from test_pipeline import DESCRIPTION, StubRunner, config

    path, root = tmp_path / "benchmark.json", tmp_path / "run"
    value = manifest("PMC123")
    value["source_documents_version"] = "unknown"
    write_json(path, value)
    runner = StubRunner()
    with pytest.raises(ValueError, match="source_documents_version"):
        pipeline.build(DESCRIPTION, config().model_copy(update={"benchmark_manifest": str(path)}),
                       root, runner=runner, validation_mode="fixture")
    assert not root.exists() and runner.requests == []
