"""Opt-in whole-figure production gating; all materials and judgments synthetic."""
import copy
import hashlib
import json

import pytest

from finetune_data_lab import pipeline
from finetune_data_lab.case_evidence import assemble_single_case
from finetune_data_lab.case_phase import build_phase_receipt
from finetune_data_lab.claim_pipeline import process_claim_record
from finetune_data_lab.export import export_dataset, verify_export
from finetune_data_lab.figure_gate import build_figure_gate_receipt, figure_gate_contract
from finetune_data_lab.models import Settings, TaskSpec
from finetune_data_lab.quality import group_and_split
from finetune_data_lab.storage import digest, read_json, write_json
from test_case_evidence import XML_URL, records as figure_records, xml
from test_claim_export import claim_fixture, rehash
from test_clinical_pipeline import ClinicalRunner, DESCRIPTION, source


def configured_case(tmp_path, *, mixed=False, policy="legacy", monkeypatch=None):
    if mixed:
        import test_clinical_pipeline
        original = test_clinical_pipeline.xml
        monkeypatch.setattr(test_clinical_pipeline, "xml", lambda **kw: original(**kw).replace(
            b"X-ray of the knee shows a lucent lesion.",
            b"MRI shows a lucent lesion (A); macroscopy (B); haematoxylin staining (C)."))
    record, raw, settings = source(tmp_path)
    settings.figure_policy = "whole-figure-radiology-1"
    settings.generation_policy = policy
    runner = ClinicalRunner(record, raw)
    task = TaskSpec(description=DESCRIPTION, queries=["synthetic lesion"], modality="XR MRI",
                    population="human", disease="bone lesion", language="en", target_count=1)
    return record, raw, settings, runner, task


@pytest.mark.parametrize("policy", ["legacy", "conservative-revision-1"])
def test_all_mixed_figures_stop_before_any_cohort_or_generation_call(tmp_path, monkeypatch, policy):
    record, _, settings, runner, task = configured_case(tmp_path, mixed=True, policy=policy, monkeypatch=monkeypatch)
    before = record.model_dump(mode="json")
    result = pipeline.build(DESCRIPTION, settings, tmp_path / "run", runner=runner,
        collector=lambda *_: ([record.model_copy(deep=True)], []), fixed_task=task, validation_mode="fixture")
    assert result["accepted_count"] == 0 and result["status"] == "partial"
    assert runner.calls == 0
    summary = read_json(tmp_path / "run/summary.json")
    assert summary["rejection_counts"] == {"whole_figure_filter_insufficient_modalities": 1}
    row = read_json(tmp_path / "run/dataset/sources.jsonl")
    assert len(row["images"]) == 1  # Original rejected images remain audit evidence.
    assert row["metadata"]["whole_figure_gate"]["eligible_image_indices"] == []
    assert row["metadata"]["case_cohort_state"] == "not_evaluated"
    assert record.model_dump(mode="json") == before
    assert verify_export(tmp_path / "run/dataset")["valid"]


@pytest.mark.parametrize("policy", ["legacy", "conservative-revision-1"])
def test_supported_pipeline_binds_receipt_and_resume_is_zero_call(tmp_path, monkeypatch, policy):
    record, _, settings, runner, task = configured_case(tmp_path, policy=policy)
    root = tmp_path / "run"
    result = pipeline.build(DESCRIPTION, settings, root, runner=runner,
        collector=lambda *_: ([record.model_copy(deep=True)], []), fixed_task=task, validation_mode="fixture")
    assert result["accepted_count"] == 1
    assert [r["role"] for r in runner.requests] == ["cohort_extractor", "generator", "evidence_judge", "visual_judge"]
    package = root / "dataset"
    metadata = read_json(package / "manifest.json")["metadata"]
    source_row, accepted, audit = [read_json(package / path) for path in ("sources.jsonl", "accepted.jsonl", "audit.jsonl")]
    assert read_json(root / "invocation.json")["figure_contract"] == figure_gate_contract()
    assert metadata["figure_contract"] == figure_gate_contract()
    assert audit["whole_figure_gate_sha256"] == source_row["metadata"]["whole_figure_gate"]["receipt_sha256"]
    assert audit["figure_contract_sha256"] == digest(metadata["figure_contract"])
    assert accepted["split"] == source_row["split"] == "train"
    assert accepted["qa"]["image_indices"] == [0]
    assert verify_export(package)["audit_verified"]
    calls = runner.calls
    monkeypatch.setattr(pipeline, "make_runner", lambda *_: pytest.fail("Completed resume initializes a model"))
    assert pipeline.build(DESCRIPTION, settings, root, fixed_task=task,
        collector=lambda *_: pytest.fail("Completed resume recollects"), validation_mode="fixture", resume=True) == result
    assert runner.calls == calls


def export_fixture(tmp_path, *, mixed_selected=False):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    if mixed_selected:
        captions = [f["caption"] for f in record.metadata["case_linkage"]["figures"]]
        raw = xml(figures=3)
        old = ["X-ray of the knee shows a lucent lesion.", "CT shows cortical erosion.",
               "STIR and T1WI images show surrounding edema."]
        for index, caption in enumerate(captions):
            raw = raw.replace(old[index].encode(), (caption + (" Macroscopy (B)." if index == 2 else "")).encode())
        rows = figure_records(raw)
        for index, row in enumerate(rows):
            row.images = [record.images[index].model_copy(deep=True)]
            row.metadata["image_provenance"] = [copy.deepcopy(record.metadata["image_provenance"][index])]
        cases, issues = assemble_single_case(raw, rows, xml_url=XML_URL)
        assert not issues and len(cases) == 1
        record = group_and_split(cases, ratios=(1., 0., 0.))[0]
        record.metadata["case_phase"] = build_phase_receipt(record)
        sample.evidence_id = record.id
    record.metadata["whole_figure_gate"] = build_figure_gate_receipt(record)
    metadata.update(figure_policy="whole-figure-radiology-1", figure_contract=figure_gate_contract())
    return sample, record, metadata, audit


def test_selected_mixed_figure_cannot_be_exported_even_with_positive_judges(tmp_path):
    sample, record, metadata, audit = export_fixture(tmp_path, mixed_selected=True)
    assert record.metadata["whole_figure_gate"]["eligible_image_indices"] == [0, 1]
    assert sample.qa.image_indices == [0, 2]
    with pytest.raises(ValueError, match="phase-ineligible image"):
        export_dataset([sample], [record], tmp_path / "package", metadata, audit_records=audit)


def test_multiple_images_keep_original_order_and_complete_audit(tmp_path):
    sample, record, metadata, audit = export_fixture(tmp_path)
    package = tmp_path / "package"
    export_dataset([sample], [record], package, metadata, audit_records=audit)
    assert verify_export(package)["audit_verified"]
    source_row = read_json(package / "sources.jsonl")
    accepted = read_json(package / "accepted.jsonl")
    assert len(source_row["images"]) == 3
    assert accepted["qa"]["image_indices"] == [0, 2]
    assert [i["sha256"] for i in accepted["images"]] == [source_row["images"][i]["sha256"] for i in [0, 2]]


@pytest.mark.parametrize("mutation", ["missing", "rehashed_eligibility", "missing_contract", "changed_contract", "missing_policy"])
def test_rehashed_portable_package_cannot_bypass_figure_receipt(tmp_path, mutation):
    sample, record, metadata, audit = export_fixture(tmp_path)
    package = tmp_path / "package"
    export_dataset([sample], [record], package, metadata, audit_records=audit)
    row = read_json(package / "sources.jsonl")
    manifest = read_json(package / "manifest.json")
    if mutation == "missing":
        del row["metadata"]["whole_figure_gate"]
    elif mutation == "rehashed_eligibility":
        gate = row["metadata"]["whole_figure_gate"]
        gate["eligible_image_indices"] = [0]
        gate["receipt_sha256"] = digest({k: v for k, v in gate.items() if k != "receipt_sha256"})
    elif mutation == "missing_contract":
        del manifest["metadata"]["figure_contract"]
    elif mutation == "missing_policy":
        del manifest["metadata"]["figure_policy"]
    else:
        manifest["metadata"]["figure_contract"]["rules_sha256"] = "0" * 64
    write_json(package / "sources.jsonl", row)
    write_json(package / "manifest.json", manifest)
    rehash(package)
    with pytest.raises(ValueError):
        verify_export(package)


@pytest.mark.parametrize("interrupted", [False, True])
def test_gate_contract_change_refuses_resume_before_runner(tmp_path, monkeypatch, interrupted):
    record, _, settings, runner, task = configured_case(tmp_path)
    root = tmp_path / "run"
    if interrupted:
        original = runner.structured
        def stop_generator(role, *args, **kwargs):
            if role == "generator":
                raise RuntimeError("Synthetic interruption before generation")
            return original(role, *args, **kwargs)
        monkeypatch.setattr(runner, "structured", stop_generator)
        with pytest.raises(RuntimeError, match="Synthetic interruption"):
            pipeline.build(DESCRIPTION, settings, root, runner=runner,
                collector=lambda *_: ([record.model_copy(deep=True)], []), fixed_task=task, validation_mode="fixture")
        assert not (root / "dataset").exists()
    else:
        pipeline.build(DESCRIPTION, settings, root, runner=runner,
            collector=lambda *_: ([record.model_copy(deep=True)], []), fixed_task=task, validation_mode="fixture")
    import finetune_data_lab.figure_gate as gate
    changed = figure_gate_contract() | {"implementation_sha256": "0" * 64}
    monkeypatch.setattr(gate, "figure_gate_contract", lambda: changed)
    monkeypatch.setattr(pipeline, "make_runner", lambda *_: pytest.fail("Changed-contract resume initializes model"))
    with pytest.raises(ValueError, match="Resume requires the same"):
        pipeline.build(DESCRIPTION, settings, root, fixed_task=task, validation_mode="fixture", resume=True)


@pytest.mark.parametrize("policy", ["legacy", "conservative-revision-1"])
def test_generation_intersects_phase_figure_and_cohort_without_renumbering(tmp_path, monkeypatch, policy):
    _, record, metadata, _ = export_fixture(tmp_path)
    config = Settings(qa_contract="image-claims-2", figure_policy="whole-figure-radiology-1",
        generation_policy=policy, cohort_policy="source_reported_bone_centered_tumor",
        sources={"enabled": ["pmc"], "pmc_pairing_mode": "single_case"})
    # Each gate admits a different superset; only original source index 2 survives.
    monkeypatch.setattr("finetune_data_lab.case_phase.eligible_image_indices", lambda *_args, **_kw: [0, 2])
    monkeypatch.setattr("finetune_data_lab.figure_gate.eligible_figure_image_indices", lambda *_: [1, 2])
    monkeypatch.setattr("finetune_data_lab.cohort_pipeline.validate_cohort_source", lambda *_a, **_kw: [0, 2])

    class Runner:
        stats = {"backend": "fixture", "model_calls": 0}
        calls = 0
        def structured(self, role, system, user, schema, images=None):
            self.calls += 1
            payload = json.loads(user)
            assert role == "generator" and [i.sha256 for i in images] == [record.images[2].sha256]
            assert payload["images"] == [{"attachment_index": 0, "source_image_index": 2,
                "figure_id": "F3", "modality": "MRI"}]
            assert [f["figure_id"] for f in payload["captions"]] == ["F3"]
            return schema(relevant=False, pairs=[])
    runner = Runner()
    event = process_claim_record(record, TaskSpec.model_validate(metadata["task"]), config, runner)
    assert runner.calls == 1 and event["eligible_image_indices"] == [2]


def test_figure_defaults_keep_legacy_settings_payload_and_reject_unsupported_scope():
    assert "figure_policy" not in Settings().model_dump(mode="json")
    with pytest.raises(ValueError, match="image-claims contract"):
        Settings(figure_policy="whole-figure-radiology-1")


def test_default_legacy_request_and_fingerprint_have_no_figure_extension(tmp_path):
    from finetune_data_lab.btxrd_quality import QUALITY_GATE_VERSION
    from finetune_data_lab.scheduling import SCHEDULING_VERSION
    from finetune_data_lab.sources import SOURCE_POLICY_VERSION
    from test_pipeline import DESCRIPTION as LEGACY_DESCRIPTION, build_fixture, config

    root = tmp_path / "legacy"
    build_fixture(root)
    old_settings = config().model_dump(mode="json")
    old_settings.pop("qa_contract")
    old_settings.pop("phase_policy")
    old_request = {"description": LEGACY_DESCRIPTION, "settings": old_settings, "overrides": {},
        "prompt_version": pipeline.PROMPT_VERSION, "source_policy_version": SOURCE_POLICY_VERSION,
        "source_quality_version": QUALITY_GATE_VERSION, "scheduling_version": SCHEDULING_VERSION,
        "validation_mode": "fixture"}
    assert read_json(root / "invocation.json") == old_request | {"fingerprint": digest(old_request)}
    metadata = read_json(root / "dataset/manifest.json")["metadata"]
    assert "figure_contract" not in metadata and "figure_policy" not in metadata
    assert "whole_figure_gate" not in read_json(root / "dataset/sources.jsonl")["metadata"]
    assert "whole_figure_gate_sha256" not in read_json(root / "dataset/audit.jsonl")


def test_fixed_source_rebuild_clears_parent_gate_before_recomputing_and_keeps_parent(tmp_path):
    from finetune_data_lab.refinement import refine_case_package

    record, raw, settings, runner, task = configured_case(tmp_path)
    parent = tmp_path / "parent"
    pipeline.build(DESCRIPTION, settings, parent, runner=runner,
        collector=lambda *_: ([record.model_copy(deep=True)], []), fixed_task=task, validation_mode="fixture")
    package = parent / "dataset"
    frozen = {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in package.rglob("*") if p.is_file()}
    output = tmp_path / "refined"
    new_runner = ClinicalRunner(record, raw)
    result = refine_case_package(package, settings, output, runner=new_runner)
    assert result["accepted_count"] == 1
    assert "whole_figure_gate" not in read_json(output / "collected.json")["records"][0]["metadata"]
    new_source = read_json(output / "dataset/sources.jsonl")
    assert new_source["metadata"]["whole_figure_gate"]["eligible_image_indices"] == [0]
    assert [r["role"] for r in new_runner.requests] == ["cohort_extractor", "generator", "evidence_judge", "visual_judge"]
    assert frozen == {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in package.rglob("*") if p.is_file()}
