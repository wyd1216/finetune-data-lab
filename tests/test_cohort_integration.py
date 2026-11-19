"""Synthetic integration of source-cohort, resume and portable supervision gates."""
import hashlib
import shutil
from pathlib import Path

import pytest
from PIL import Image

from finetune_data_lab.ai import BudgetExceeded, ModelError
from finetune_data_lab.case_cohort import COHORT_POLICY_NAME, CohortExtraction, cohort_schema
from finetune_data_lab.cohort_pipeline import prepare_cohort_records, assess_cohort
from finetune_data_lab.claim_quality import ClaimJudgment, GenerationClaim
from finetune_data_lab.demo import FixtureRunner
from finetune_data_lab.export import verify_export
from finetune_data_lab.inference import public_model_provenance
from finetune_data_lab.models import ImageRef, Settings, TaskSpec
from finetune_data_lab.pipeline import build
from finetune_data_lab.storage import read_json, write_json
from test_case_cohort import fixture, extraction, DIAGNOSIS
from test_case_evidence import assemble, records as figure_records
from test_claim_quality import settings as claim_settings, proposal, judgment
from test_claim_export import rehash


def source(tmp_path, *, extra=""):
    _, raw = fixture(figures=3, extra=extra)
    rows = figure_records(raw)
    for index, row in enumerate(rows):
        path = tmp_path / f"synthetic-{index}.png"
        Image.new("RGB", (16, 12), (index * 60, 20, 90)).save(path)
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        row.images = [ImageRef(path=str(path), sha256=checksum)]
        row.metadata["image_provenance"] = [{"original_path": str(path), "original_sha256": checksum,
            "original_format": "PNG", "delivered_sha256": checksum, "conversion": "none"}]
    record = assemble(raw, rows)[0][0]
    originals = tmp_path / "originals"
    originals.mkdir()
    (originals / (hashlib.sha256(raw).hexdigest() + ".xml")).write_bytes(raw)
    config = claim_settings()
    config.cohort_policy = COHORT_POLICY_NAME
    config.cohort_xml_dir = str(originals)
    config.split_ratios = (1., 0., 0.)
    return record, raw, config


class Runner(FixtureRunner):
    def __init__(self, record, raw, *, fail=None, indices=None, interrupt=False):
        super().__init__()
        self.value = extraction(record, raw)
        if indices is not None:
            self.value["lesions"][0]["image_indices"] = indices
        self.fail, self.interrupt, self.requests = fail, interrupt, []

    def structured(self, role, system, user, schema, images=None):
        self.calls += 1
        self.requests.append((role, user, images))
        if schema is TaskSpec:
            return TaskSpec(description="Synthetic cohort fixture", queries=["synthetic"],
                            modality="XR CT", language="English", target_count=1)
        if schema in (CohortExtraction, cohort_schema()):
            assert images is None and DIAGNOSIS in user
            if self.fail == "budget":
                raise BudgetExceeded("synthetic limit")
            if self.fail == "model":
                raise ModelError("synthetic failure")
            return schema.model_validate(self.value)
        assert DIAGNOSIS not in user and "Exampleoma" not in user and "semantic_extraction" not in user
        if schema is GenerationClaim:
            if self.interrupt:
                raise RuntimeError("synthetic interruption after cohort")
            return GenerationClaim(relevant=True, pairs=[proposal()])
        if schema is ClaimJudgment:
            return judgment(visual=bool(images))
        raise AssertionError(schema)


def execute(tmp_path, *, fail=None, indices=None, interrupt=False):
    record, raw, config = source(tmp_path)
    runner = Runner(record, raw, fail=fail, indices=indices, interrupt=interrupt)
    collector = lambda *args: ([record.model_copy(deep=True)], [])
    root = tmp_path / "run"
    result = build("Synthetic source-cohort test", config, root, runner=runner,
                   collector=collector, validation_mode="fixture")
    return root, result, record, config, runner, collector


def test_cohort_end_to_end_binds_audit_and_portable_original_without_pathology_leak(tmp_path):
    root, result, _, config, runner, collector = execute(tmp_path)
    assert result["accepted_count"] == 1
    assert [r[0] for r in runner.requests] == ["planner", "cohort_extractor", "generator", "evidence_judge", "visual_judge"]
    package = root / "dataset"
    row = read_json(package / "sources.jsonl")
    audit = read_json(package / "audit.jsonl")
    assert row["metadata"]["case_cohort_state"] == "evaluated"
    assert audit["cohort_receipt_sha256"] == row["metadata"]["case_cohort"]["receipt_sha256"]
    assert row["metadata"]["case_cohort_xml"]["path"].startswith("source_documents/")
    for name in ["trl/train.jsonl", "llamafactory/train.jsonl"]:
        assert "Exampleoma" not in (package / name).read_text()
        assert "Biopsy" not in (package / name).read_text()
    count = runner.calls
    assert build("Synthetic source-cohort test", config, root, runner=runner, collector=collector,
                 validation_mode="fixture", resume=True) == result
    assert runner.calls == count
    moved = tmp_path / "portable"
    shutil.copytree(package, moved)
    shutil.rmtree(root)
    shutil.rmtree(tmp_path / "originals")
    assert verify_export(moved)["valid"]


@pytest.mark.parametrize("fail,state,reason", [("budget", "not_evaluated", "model_limit_reached"),
                                               ("model", "failed", "collected_source_pool_exhausted")])
def test_partial_delivery_preserves_unevaluated_and_failed_as_distinct_states(tmp_path, fail, state, reason):
    root, result, _, _, runner, _ = execute(tmp_path, fail=fail)
    assert result["status"] == "partial" and result["accepted_count"] == 0
    assert result["stop_reason"] == reason
    row = read_json(root / "dataset/sources.jsonl")
    assert row["metadata"]["case_cohort_state"] == state and "case_cohort" not in row["metadata"]
    assert all(r[0] not in {"generator", "visual_judge"} for r in runner.requests)
    assert verify_export(root / "dataset")["valid"]


def test_cohort_image_subset_cannot_use_unbound_modality_to_make_qa(tmp_path):
    root, result, _, _, runner, _ = execute(tmp_path, indices=[0])
    assert result["accepted_count"] == 0
    assert read_json(root / "summary.json")["rejection_counts"] == {"cohort_filter_insufficient_modalities": 1}
    assert len(runner.requests) == 2


def test_resume_uses_own_original_and_cached_cohort_after_external_root_disappears(tmp_path):
    record, raw, config = source(tmp_path)
    runner = Runner(record, raw)
    model = public_model_provenance(config, runner)["cohort_extractor"]
    root = tmp_path / "run"
    first = record.model_copy(deep=True)
    prepare_cohort_records([first], config, root, model)
    assert assess_cohort(first, config, runner, root, model) == "eligible"
    shutil.rmtree(tmp_path / "originals")
    second = record.model_copy(deep=True)
    prepare_cohort_records([second], config, root, model)
    assert assess_cohort(second, config, runner, root, model) == "eligible" and runner.calls == 1
    Path(second.metadata["case_cohort_xml"]["path"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        prepare_cohort_records([record], config, root, model)


@pytest.mark.parametrize("mutation", ["xml", "decision", "state", "missing_receipt", "model", "image_subset"])
def test_rehashed_export_cannot_hide_cohort_binding_changes(tmp_path, mutation):
    root, _, _, _, _, _ = execute(tmp_path)
    package = root / "dataset"
    row = read_json(package / "sources.jsonl")
    if mutation == "xml":
        path = package / row["metadata"]["case_cohort_xml"]["path"]
        path.write_bytes(path.read_bytes() + b"\n")
    elif mutation == "decision":
        row["metadata"]["case_cohort"]["decision"]["status"] = "excluded"
    elif mutation == "state":
        row["metadata"]["case_cohort_state"] = "not_evaluated"
    elif mutation == "missing_receipt":
        del row["metadata"]["case_cohort"]
    elif mutation == "model":
        row["metadata"]["case_cohort"]["model_provenance"]["model"] = "unrecorded-model"
    else:
        row["metadata"]["case_cohort"]["decision"]["eligible_image_indices"] = [0]
    write_json(package / "sources.jsonl", row)
    rehash(package)
    with pytest.raises(ValueError):
        verify_export(package)


def test_off_defaults_keep_legacy_serialization_and_roles():
    config = Settings()
    dumped = config.model_dump(mode="json")
    assert "cohort_policy" not in dumped and "cohort_xml_dir" not in dumped
    assert "generation_policy" not in dumped
    assert not any(k.startswith("pmc_batch") or k in {"pmc_collection_mode", "pmc_max_batches"} for k in dumped["sources"])
    assert "cohort_extractor" not in public_model_provenance(config, FixtureRunner())


def test_oversized_source_is_isolated_and_resume_preserves_failure_without_inference(tmp_path):
    record, raw, config = source(tmp_path, extra="<p>" + "x" * 32001 + "</p>")
    runner = FixtureRunner()
    model = public_model_provenance(config, runner)["cohort_extractor"]
    root = tmp_path / "run"
    prepare_cohort_records([record], config, root, model)
    assert assess_cohort(record, config, runner, root, model) == "failed"
    assert record.metadata["case_cohort_error"] == "input_limit"
    assert "case_cohort" not in record.metadata
    prepare_cohort_records([record], config, root, model)
    assert assess_cohort(record, config, runner, root, model) == "failed"
    assert runner.calls == 0


def test_legacy_receipt_validates_only_under_legacy_package_contract(tmp_path):
    from finetune_data_lab.case_cohort import LEGACY_CASE_COHORT_VERSION, build_cohort_receipt
    from finetune_data_lab.cohort_pipeline import (cohort_contract, validate_cohort_contract,
                                                 validate_cohort_source)
    record, raw, config = source(tmp_path)
    runner = Runner(record, raw)
    provenance = public_model_provenance(config, runner)
    prepare_cohort_records([record], config, tmp_path / "run", provenance["cohort_extractor"])
    record.metadata["case_cohort_state"] = "evaluated"
    record.metadata["case_cohort"] = build_cohort_receipt(record, raw,
        extraction=runner.value, model_provenance=provenance["cohort_extractor"],
        version=LEGACY_CASE_COHORT_VERSION)
    legacy = cohort_contract(config.cohort_policy, version=LEGACY_CASE_COHORT_VERSION)
    validate_cohort_contract(legacy)
    metadata = {"cohort_contract": legacy, "model_provenance": provenance}
    assert validate_cohort_source(record, metadata, require_eligible=True) == [0, 1, 2]
    metadata["cohort_contract"] = cohort_contract(config.cohort_policy)
    assert metadata["cohort_contract"] != legacy
    with pytest.raises(ValueError, match="rule version"):
        validate_cohort_source(record, metadata)
