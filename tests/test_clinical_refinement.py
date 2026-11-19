"""Verified fixed-source reuse: no collection, planning or old QA reuse."""
import hashlib
import socket

import httpx
import pytest

from finetune_data_lab.export import verify_export
from finetune_data_lab.models import Settings
from finetune_data_lab.refinement import refine_case_package
from finetune_data_lab.storage import read_json
from test_clinical_pipeline import ClinicalRunner, execute


def inventory(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def test_schema5_refinement_keeps_full_task_splits_and_evidence_without_source_http_or_planning(tmp_path, monkeypatch):
    parent, result, record, settings, _, _ = execute(tmp_path)
    package = parent / "dataset"
    before = inventory(package)
    raw = next((tmp_path / "originals").glob("*.xml")).read_bytes()
    runner = ClinicalRunner(record, raw)
    task = read_json(parent / "task.json")
    output = tmp_path / "rebuild"
    def blocked(*_args, **_kwargs):
        pytest.fail("Fixed-source refinement attempted source HTTP/DNS")
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(httpx.Client, "send", blocked)
    refined = refine_case_package(package, settings, output, runner=runner)
    assert refined["accepted_count"] == 1
    assert [r["role"] for r in runner.requests] == ["cohort_extractor", "generator", "evidence_judge", "visual_judge"]
    assert read_json(output / "task.json") == task
    assert verify_export(output / "dataset")["schema_version"] == 5
    assert inventory(package) == before
    source = read_json(output / "dataset/sources.jsonl")
    parent_source = read_json(package / "sources.jsonl")
    assert source["split"] == parent_source["split"] == "train"
    assert source["metadata"]["case_linkage"] == parent_source["metadata"]["case_linkage"]
    assert [i["sha256"] for i in source["images"]] == [i["sha256"] for i in parent_source["images"]]
    provenance = read_json(output / "dataset/manifest.json")["metadata"]["input_provenance"]
    assert provenance["mode"] == "fixed_verified_case_source_refinement"
    assert provenance["parent_manifest_sha256"] == before["manifest.json"]
    assert provenance["parent_model_responses_reused"] is False
    assert provenance["parent_accepted_samples_reused"] is False
    assert provenance["new_source_download_bytes"] == 0
    calls = runner.calls
    assert refine_case_package(package, settings, output, runner=runner, resume=True) == refined
    assert runner.calls == calls and inventory(package) == before


def test_schema5_parent_cannot_be_silently_downgraded_to_historical_claim_contract(tmp_path):
    parent, _, _, config, runner, _ = execute(tmp_path)
    old = config.model_copy(deep=True)
    old.qa_contract = "image-claims-1"
    old.sources.pmc_required_modalities = ["XR"]
    calls = runner.calls
    with pytest.raises(ValueError, match="matching schema 5"):
        refine_case_package(parent / "dataset", old, tmp_path / "wrong-contract", runner=runner)
    assert runner.calls == calls


def test_semantics_defaults_keep_old_settings_payload_and_explicit_incompatible_settings_fail():
    assert "cohort_semantics" not in Settings().model_dump(mode="json")
    with pytest.raises(ValueError, match="enabled cohort"):
        Settings(cohort_semantics="entity-attributes-1")
    with pytest.raises(ValueError, match="historical binding repair"):
        Settings(qa_contract="image-claims-2", cohort_policy="source_reported_bone_centered_tumor",
            cohort_semantics="entity-attributes-1", cohort_repair_policy="evidence_binding_once",
            sources={"enabled": ["pmc"], "pmc_pairing_mode": "single_case"})


def test_schema5_fixed_sources_are_reinterpreted_under_v5_before_new_qa(tmp_path, monkeypatch):
    from finetune_data_lab.case_cohort import cohort_schema
    import json

    parent, _, record, settings, _, _ = execute(tmp_path)
    settings.cohort_semantics = "entity-attributes-1"
    settings.cohort_repair_policy = "off"
    raw = next((tmp_path / "originals").glob("*.xml")).read_bytes()

    class EntityRunner(ClinicalRunner):
        def structured(self, role, system, user, schema, images=None):
            if role == "cohort_extractor":
                assert schema is cohort_schema("source-bone-centered-cohort-5")
                assert not images
                self.calls += 1
                self.requests.append({"role": role, "payload": json.loads(user)})
                value = self.value | {"entity_groups": [{"entity_id": "e1", "entity_mention_raw": "Exampleoma",
                    "entity_assertion_ids": ["a1"]}], "entity_attribute_links": []}
                return schema.model_validate(value)
            return super().structured(role, system, user, schema, images=images)

    runner = EntityRunner(record, raw)
    output = tmp_path / "v5-refinement"
    def blocked(*_args, **_kwargs):
        pytest.fail("V5 fixed-source refinement attempted source HTTP/DNS")
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(httpx.Client, "send", blocked)
    before = inventory(parent / "dataset")
    result = refine_case_package(parent / "dataset", settings, output, runner=runner)
    assert result["status"] == "complete" and result["accepted_count"] == 1
    assert [r["role"] for r in runner.requests] == ["cohort_extractor", "generator", "evidence_judge", "visual_judge"]
    metadata = read_json(output / "dataset/manifest.json")["metadata"]
    assert metadata["cohort_contract"]["version"] == "source-bone-centered-cohort-5"
    assert metadata["cohort_contract"]["execution_version"] == "source-cohort-execution-3"
    assert read_json(output / "task.json") == read_json(parent / "task.json")
    assert verify_export(output / "dataset")["audit_verified"]
    assert inventory(parent / "dataset") == before
