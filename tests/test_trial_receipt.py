"""Portable acquisition audit counterexamples, with synthetic source metadata."""
import copy
import json

import pytest

from finetune_data_lab import bone_trial
from finetune_data_lab.export import _validate_collection_receipt
from finetune_data_lab.storage import digest
from test_case_evidence import xml
from test_single_modality_case import assemble_v4


def fixture():
    record = assemble_v4(xml(figures=1))[0][0]
    record.split = "train"
    raw = {"receipt_sha256": "1" * 64, "state_sha256": "2" * 64,
        "request": {"settings": {"sources": {"max_candidates": 60, "max_records": 20,
            "max_download_bytes": 150_000_000},
            "generator": {"api_key_env": "SYNTHETIC_PRIVATE_MARKER", "base_url": "https://private.example"},
            "cohort_xml_dir": "/synthetic/private/evidence"},
            "selection_sha256": "3" * 64,
            "implementation_sha256": {name: "4" * 64 for name in bone_trial.IMPLEMENTATION_FILES}},
        "stop_reason": "selected_document_pool_exhausted", "source_documents_considered": 2,
        "collected_records": 1, "http_budget": {"http_attempts": 4, "received_bytes": 1000,
            "unknown_transfer_charge": 0, "accounted_bytes": 1000, "max_http_attempts": 120,
            "max_download_bytes": 150_000_000, "cache_entries": 4}}
    receipt = bone_trial.portable_trial_receipt(raw, [record])
    metadata = {"qa_contract": "image-claims-2", "pipeline_metrics": {"raw_records": 1},
        "input_provenance": {"mode": "indexed_original_pmc_trial", "selection_sha256": "3" * 64,
            "trial_implementation_sha256": copy.deepcopy(receipt["implementation_sha256"])},
        "collection_receipt": receipt}
    return raw, receipt, record, metadata


def rehash(receipt):
    receipt["receipt_sha256"] = digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})


def test_portable_projection_excludes_private_settings_and_local_paths():
    raw, receipt, record, metadata = fixture()
    before = copy.deepcopy(raw)
    bone_trial.validate_portable_trial_receipt(receipt, [record], metadata)
    _validate_collection_receipt([record], metadata)
    serialized = json.dumps(receipt)
    assert "SYNTHETIC_PRIVATE_MARKER" not in serialized and "private.example" not in serialized
    assert "/synthetic/" not in serialized and "settings" not in receipt and "request" not in receipt
    assert receipt["request_sha256"] == digest(raw["request"])
    assert receipt["raw_receipt_sha256"] == raw["receipt_sha256"]
    assert raw == before


@pytest.mark.parametrize("change", ["digest", "contract", "selection", "partition", "patient", "medical_truth", "holdout"])
def test_rehashed_portable_scope_cannot_escape_trial_contract(change):
    _, receipt, record, metadata = fixture()
    if change == "digest": receipt["raw_receipt_sha256"] = "not-a-digest"
    if change == "contract": metadata["qa_contract"] = "image-claims-1"
    if change == "selection": metadata["input_provenance"]["selection_sha256"] = "f" * 64
    if change == "partition": receipt["partition"] = "test"
    if change == "patient": receipt["patient_identity"] = "inferred_from_article"
    if change == "medical_truth": receipt["medical_ground_truth_validated"] = True
    if change == "holdout": receipt["holdout_documents_acquired"] = 1
    rehash(receipt)
    with pytest.raises(ValueError): bone_trial.validate_portable_trial_receipt(receipt, [record], metadata)


@pytest.mark.parametrize("change", ["top_field", "limit_field", "budget_field", "implementation_field", "implementation_digest", "implementation_swapped"])
def test_public_contract_rejects_unknown_or_unbound_fields(change):
    _, receipt, record, metadata = fixture()
    if change == "top_field": receipt["local_api_key_env"] = "SYNTHETIC_PRIVATE_MARKER"
    if change == "limit_field": receipt["limits"]["local_cache"] = "/synthetic/private"
    if change == "budget_field": receipt["http_budget"]["private_cache"] = "/synthetic/private"
    if change == "implementation_field": receipt["implementation_sha256"]["private/path.py"] = "4" * 64
    if change == "implementation_digest": receipt["implementation_sha256"]["pipeline.py"] = "invalid"
    if change == "implementation_swapped": receipt["implementation_sha256"]["pipeline.py"] = "e" * 64
    rehash(receipt)
    with pytest.raises(ValueError): bone_trial.validate_portable_trial_receipt(receipt, [record], metadata)


@pytest.mark.parametrize("change", ["record_count", "considered_count", "raw_count", "duplicate_roster", "wrong_image", "wrong_xml", "wrong_source", "heldout_record", "invented_patient"])
def test_raw_roster_counts_images_and_source_partition_are_bound(change):
    _, receipt, record, metadata = fixture()
    if change == "record_count": receipt["collected_records"] = 2
    if change == "considered_count": receipt["source_documents_considered"] = 0
    if change == "raw_count": metadata["pipeline_metrics"]["raw_records"] = 2
    if change == "duplicate_roster": receipt["raw_source_identities"].append(copy.deepcopy(receipt["raw_source_identities"][0]))
    if change == "wrong_image": receipt["raw_source_identities"][0]["image_sha256"] = ["e" * 64]
    if change == "wrong_xml": receipt["raw_source_identities"][0]["xml_sha256"] = "e" * 64
    if change == "wrong_source": receipt["raw_source_identities"][0]["source"] = "huggingface"
    if change == "heldout_record": record.split = "test"
    if change == "invented_patient": record.patient_id = "article-case-is-not-patient-id"
    rehash(receipt)
    with pytest.raises(ValueError): bone_trial.validate_portable_trial_receipt(receipt, [record], metadata)


@pytest.mark.parametrize("change", ["attempts", "bool_count", "negative", "sum", "cache", "byte_limit", "source_limit", "stop_reason"])
def test_public_budget_is_cumulative_and_within_phase_configuration(change):
    _, receipt, record, metadata = fixture()
    if change == "attempts": receipt["http_budget"]["http_attempts"] = 121
    if change == "bool_count": receipt["http_budget"]["http_attempts"] = True
    if change == "negative": receipt["http_budget"]["unknown_transfer_charge"] = -1
    if change == "sum": receipt["http_budget"]["accounted_bytes"] = 999
    if change == "cache": receipt["http_budget"]["cache_entries"] = 5
    if change == "byte_limit": receipt["http_budget"]["max_download_bytes"] = 200_000_000
    if change == "source_limit": receipt["limits"]["max_candidates"] = 61
    if change == "stop_reason": receipt["stop_reason"] = "quality_quota_filled"
    rehash(receipt)
    with pytest.raises(ValueError): bone_trial.validate_portable_trial_receipt(receipt, [record], metadata)


def test_pipeline_filtered_subset_does_not_rewrite_original_roster():
    _, receipt, _, metadata = fixture()
    # Normalization/benchmark filtering may remove every collected source. The
    # immutable raw count still records acquisition, not delivered sample count.
    bone_trial.validate_portable_trial_receipt(receipt, [], metadata)
    assert receipt["collected_records"] == len(receipt["raw_source_identities"]) == 1


def test_unhashed_mutation_is_always_rejected():
    _, receipt, record, metadata = fixture()
    receipt["source_documents_considered"] += 1
    with pytest.raises(ValueError): bone_trial.validate_portable_trial_receipt(receipt, [record], metadata)


def test_unavoidable_stream_chunk_overrun_is_preserved_in_partial_audit():
    raw, _, record, metadata = fixture()
    raw["stop_reason"] = "source_http_or_download_limit_reached"
    raw["http_budget"]["received_bytes"] = raw["http_budget"]["accounted_bytes"] = 150_000_013
    receipt = bone_trial.portable_trial_receipt(raw, [record])
    assert receipt["download_budget_overrun_bytes"] == 13
    bone_trial.validate_portable_trial_receipt(receipt, [record], metadata)


@pytest.mark.parametrize("change", ["underreport", "bool", "negative", "unexplained"])
def test_overrun_cannot_be_hidden_or_claimed_as_normal_completion(change):
    raw, _, record, metadata = fixture()
    raw["stop_reason"] = "source_http_or_download_limit_reached"
    raw["http_budget"]["received_bytes"] = raw["http_budget"]["accounted_bytes"] = 150_000_013
    receipt = bone_trial.portable_trial_receipt(raw, [record])
    if change == "underreport": receipt["download_budget_overrun_bytes"] = 0
    if change == "bool": receipt["download_budget_overrun_bytes"] = True
    if change == "negative": receipt["download_budget_overrun_bytes"] = -13
    if change == "unexplained": receipt["stop_reason"] = "selected_document_pool_exhausted"
    rehash(receipt)
    with pytest.raises(ValueError): bone_trial.validate_portable_trial_receipt(receipt, [record], metadata)
