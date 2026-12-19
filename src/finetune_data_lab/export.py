"""Immutable, portable TRL and LLaMA-Factory dataset delivery packages."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import urlsplit, urlunsplit

from .claim_quality import (AcceptedClaimSample, CLAIM_QUALITY_VERSION, validate_claim_qa,
                            combine_claim_judgments, validate_claim_judgment,
                            claim_types, CLAIM_QUALITY_VERSIONS, CLINICAL_CLAIM_QUALITY_VERSION)
from .models import AcceptedSample, EvidenceRecord, Judgment, SourceSupervisedSample, TaskSpec
from .package_files import inventory
from .quality import group_and_split, validate_qa
from .rrg import REPORT_VERSIONS, XR_SCHEMAS, verify_report_release
from .source_isolation import verify_collection_groups

SPLITS = ("train", "validation", "test")
EXPORT_FORMATS = ("jsonl", "parquet-tuned-v1")
DEFAULT_EXPORT_FORMAT = "jsonl"
PARQUET_TUNED_ROW_GROUP_SIZE = 50
PARQUET_TUNED_DATA_PAGE_SIZE = 50 * 1024
AUDIT_SCHEMA_VERSION = 1
SOURCE_AUDIT_SCHEMA_VERSION = 1
CLAIM_AUDIT_SCHEMA_VERSION = 1
MODEL_ROLES = ("planner", "generator", "evidence_judge", "visual_judge")
MODEL_FIELDS = ("backend", "model", "model_resolution", "adapter_version")
PUBLIC_METADATA_FIELDS = {
    "status", "target_count", "stop_reason", "task", "config_fingerprint", "prompt_version",
    "validation_mode", "backend", "cleaner", "model_usage", "collected_records", "source_issue_count",
    "normalization_rejections", "rejection_counts", "split_granularity", "source_issues",
    "normalization_issues", "model_provenance", "evaluation_isolation", "pipeline_metrics",
    "acceptance", "benchmark_exclusion", "stage_metrics", "evaluation_version",
    "quality_validation", "preprocessing_validation", "source_coverage", "benchmark_identity",
    "source_recipe_version", "supervision_mode", "question_origin", "answer_origin", "source_supervision",
    "source_selection", "selection_policy", "selection_seed", "model_evaluation",
    "source_annotations_human_provided",
    "pmc_pairing_mode", "pmc_required_modalities", "qa_contract", "claim_quality_version", "phase_policy",
    "input_provenance",
    "cohort_contract", "collection_receipt", "generation_contract", "phase_contract",
    "figure_contract", "figure_policy", "export_format",
}
PUBLIC_SOURCE_METADATA_FIELDS = {
    "dataset", "dataset_revision", "config", "original_split", "row_index", "image_column", "image_urls",
    "image_provenance", "global_document_keys", "isolation_granularity", "query", "original_annotation",
    "pmcid", "version", "figure_id", "title", "citation", "doi", "xml_url", "normalized_evidence",
    "cleaner", "image_integrity", "split_group", "synthetic", "not_medical_data",
    "original_labels", "original_labels_sha256", "annotation_class", "source_label_semantics",
    "patient_identity_available", "source_isolation_granularity", "grouping_reason",
    "archive_sha256", "archive_md5", "archive_member", "table_archive_member", "table_sha256",
    "table_sheet", "table_row", "selection_policy", "selection_seed", "source_policy_version",
    "region_annotation", "source_quality", "source_quality_report_sha256", "source_quality_decisions_sha256",
    "curated_source_loader_version", "source_quality_index_manifest_sha256", "source_corpus_manifest_sha256",
    "source_annotations_sha256",
    "case_linkage", "case_phase", "query_strategy", "effective_query", "attribution",
    "case_cohort", "case_cohort_state", "case_cohort_error", "case_cohort_xml", "case_cohort_execution",
    "whole_figure_gate",
}


def _canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _validate_collection_receipt(records, metadata):
    if "collection_receipt" not in metadata:
        return
    from .collection_state import source_identity, verify_receipt
    receipt = metadata["collection_receipt"]
    if receipt.get("version") in {"clinical-pmc-collection-1", "clinical-pmc-collection-2"}:
        from .bone_trial import validate_portable_trial_receipt
        validate_portable_trial_receipt(receipt, records, metadata)
        return
    verify_receipt(receipt)
    if (receipt["status"] != "stopped" or receipt["pending_candidate"] is not None
            or metadata.get("pipeline_metrics", {}).get("raw_records") != receipt["records_collected"]):
        raise ValueError("Collection receipt is unfinished or disagrees with raw source count")
    roster = {row["record_id"]: row for row in receipt["raw_source_identities"]}
    if any(roster.get(record.id) != source_identity(record) for record in records):
        raise ValueError("Export source identity differs from collection receipt")


def _public_model_provenance(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError("audit requires model provenance for each inference role")
    public = {}
    roles = (*MODEL_ROLES, "cohort_extractor") if "cohort_extractor" in value else MODEL_ROLES
    for role in roles:
        model = value.get(role)
        if not isinstance(model, dict):
            raise ValueError(f"missing model provenance: {role}")
        identity = {key: model.get(key) for key in MODEL_FIELDS}
        if any(not isinstance(identity[key], str) or not identity[key]
               for key in MODEL_FIELDS if key != "model"):
            raise ValueError(f"invalid model provenance: {role}")
        if identity["model"] is not None and not isinstance(identity["model"], str):
            raise ValueError(f"invalid model identifier: {role}")
        public[role] = identity
    return public


def _public_metadata(value):
    """Drop configuration/credential dictionaries even inside public reports."""
    forbidden = {"api_key", "api_key_env", "authorization", "headers", "credentials", "password",
                 "secret", "secrets", "access_token", "refresh_token", "base_url", "settings", "env"}
    if isinstance(value, dict):
        return {key: _public_metadata(item) for key, item in value.items()
                if str(key).lower() not in forbidden}
    if isinstance(value, list):
        return [_public_metadata(item) for item in value]
    return value


def _public_url(value: str) -> str:
    """Keep durable source locations, excluding signed queries and userinfo."""
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return value
    host = parts.hostname
    if ":" in host:
        host = f"[{host}]"
    if parts.port is not None:
        host += f":{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _archive_member(value: str) -> None:
    """Source archive locators are portable names, not local filesystem paths."""
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value or
            "\x00" in value or value.startswith("/") or
            any(part in {"", ".", ".."} for part in value.split("/")) or
            PurePosixPath(value).as_posix() != value):
        raise ValueError("invalid source archive member")


def _public_region_annotation(value: dict) -> dict:
    if not isinstance(value, dict):
        raise ValueError("invalid source region annotation")
    if not value:
        return {}
    # Geometry is retained by the original source archive, not delivered as QA
    # supervision. Preserve a verifiable locator without leaking the run path.
    result = {key: value.get(key) for key in ("archive_member", "sha256", "use")}
    _archive_member(result["archive_member"])
    if not isinstance(result["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", result["sha256"]):
        raise ValueError("invalid source region annotation checksum")
    if not isinstance(result["use"], str) or not result["use"]:
        raise ValueError("missing source region annotation semantics")
    return result


def _validate_source_quality(record: EvidenceRecord, image_info: list[dict] | None = None) -> None:
    """Validate an optional, portable pre-synthesis BTXRD gate receipt.

    Report/decision hashes identify the external full-source audit, just as
    archive/table hashes identify original evidence. This package can verify the
    selected row and actual image binding, not re-run an absent full-source audit.
    Keep known receipt versions explicit so future rule changes do not silently
    reinterpret frozen releases.
    """
    metadata = record.metadata
    fields = {"source_quality", "source_quality_report_sha256", "source_quality_decisions_sha256"}
    present = fields & metadata.keys()
    if not present and metadata.get("source_policy_version") != "btxrd-original-v1-2":
        return  # Frozen pre-gate releases remain verifiable.
    if present != fields:
        raise ValueError(f"incomplete source quality receipt: {record.id}")
    if record.source != "btxrd":
        raise ValueError(f"unsupported source quality receipt: {record.id}")
    if (record.group_id != "btxrd:figshare:27865398:v1:dataset" or record.patient_id is not None or
            metadata.get("patient_identity_available") is not False):
        raise ValueError(f"source quality receipt changed original source isolation: {record.id}")
    gate = metadata["source_quality"]
    gate_fields = {"gate_version", "status", "reasons", "representative_source_id", "duplicate_source_ids", "pixel_group"}
    if not isinstance(gate, dict) or set(gate) != gate_fields:
        raise ValueError(f"invalid source quality receipt fields: {record.id}")
    if gate["gate_version"] != "btxrd-pre-synthesis-quality-1":
        raise ValueError(f"unsupported source quality gate version: {record.id}")
    if gate["status"] != "eligible" or gate["reasons"] != []:
        raise ValueError(f"source quality receipt is not eligible: {record.id}")
    source_pattern = r"figshare:27865398:v1:IMG[0-9]{6}\.(?:jpeg|jpg)"
    if (not re.fullmatch(source_pattern, record.source_id) or
            gate["representative_source_id"] != record.source_id):
        raise ValueError(f"source quality representative mismatch: {record.id}")
    duplicates = gate["duplicate_source_ids"]
    if (not isinstance(duplicates, list) or any(
            not isinstance(value, str) or not re.fullmatch(source_pattern, value) for value in duplicates) or
            len(set(duplicates)) != len(duplicates) or record.source_id in duplicates or
            duplicates != sorted(duplicates) or any(value < record.source_id for value in duplicates)):
        raise ValueError(f"invalid source quality duplicate identities: {record.id}")
    required = {"original_labels", "original_labels_sha256", "archive_sha256", "archive_member",
                "table_sha256", "table_archive_member", "table_sheet", "table_row"}
    if not required.issubset(metadata):
        raise ValueError(f"incomplete source quality evidence binding: {record.id}")
    image_id = record.source_id.rsplit(":", 1)[-1]
    if (metadata["original_labels"].get("image_id") != image_id or
            metadata["archive_member"] != "BTXRD/images/" + image_id or
            metadata["table_archive_member"] != "BTXRD/dataset.xlsx" or
            metadata["table_sheet"] != "sheet1" or metadata["table_row"] < 2):
        raise ValueError(f"source quality evidence locator mismatch: {record.id}")
    for field in fields - {"source_quality"}:
        if not isinstance(metadata[field], str) or not re.fullmatch(r"[a-f0-9]{64}", metadata[field]):
            raise ValueError(f"invalid source quality audit checksum: {record.id}")
    pixels = gate["pixel_group"]
    if (not isinstance(pixels, dict) or set(pixels) != {"pixel_digest_version", "pixel_sha256"} or
            pixels["pixel_digest_version"] != "exif-rgb-v1" or
            not isinstance(pixels["pixel_sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", pixels["pixel_sha256"])):
        raise ValueError(f"invalid source quality pixel identity: {record.id}")
    if len(record.images) != 1:
        raise ValueError(f"source quality receipt requires one original image: {record.id}")
    if image_info is not None and (len(image_info) != 1 or any(
            image_info[0][field] != pixels[field] for field in ("pixel_digest_version", "pixel_sha256"))):
        raise ValueError(f"source quality actual image pixel mismatch: {record.id}")


def _validate_source_annotations(record: EvidenceRecord, *, portable: bool = False,
                                  image_info: list[dict] | None = None) -> None:
    """Verify optional source-label identity; legacy packages may lack it.

    Label values are preserved literally. Reject an unsafe mapping rather than
    silently deleting keys and then claiming its original checksum still holds.
    Archive/table hashes identify external immutable evidence; verifying a
    package alone does not re-download or clinically validate that evidence.
    """
    metadata = record.metadata
    if record.source == "huggingface":
        from .sources import validate_hf_partition
        validate_hf_partition(record)
    if record.source == "pmc" or "case_linkage" in metadata or record.id.startswith("pmc-case-"):
        from .case_evidence import verify_case_linkage
        verify_case_linkage(record)
    if ("original_labels" in metadata) != ("original_labels_sha256" in metadata):
        raise ValueError(f"incomplete original label provenance: {record.id}")
    if "original_labels" in metadata:
        labels = metadata["original_labels"]
        if (not isinstance(labels, dict) or not labels or
                any(not isinstance(key, str) or not isinstance(value, str) for key, value in labels.items())):
            raise ValueError(f"invalid original label mapping: {record.id}")
        if _public_metadata(labels) != labels:
            raise ValueError(f"credential fields in original labels: {record.id}")
        for value in labels.values():
            if (value.startswith(("/", "~/", "file:", "http:", "https:")) or
                    PureWindowsPath(value).is_absolute()):
                raise ValueError(f"nonportable location in original labels: {record.id}")
        checksum = metadata["original_labels_sha256"]
        if (not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum) or
                checksum != _canonical_sha(labels)):
            raise ValueError(f"original label checksum mismatch: {record.id}")
    for key, digits in (("archive_sha256", 64), ("archive_md5", 32), ("table_sha256", 64),
                        ("source_quality_index_manifest_sha256", 64), ("source_corpus_manifest_sha256", 64),
                        ("source_annotations_sha256", 64)):
        if key in metadata and (not isinstance(metadata[key], str) or
                                not re.fullmatch(r"[a-f0-9]{" + str(digits) + r"}", metadata[key])):
            raise ValueError(f"invalid original source checksum {key}: {record.id}")
    for key in ("archive_member", "table_archive_member"):
        if key in metadata:
            _archive_member(metadata[key])
    if "table_row" in metadata and (type(metadata["table_row"]) is not int or metadata["table_row"] < 1):
        raise ValueError(f"invalid original table row: {record.id}")
    if "region_annotation" in metadata:
        region = _public_region_annotation(metadata["region_annotation"])
        if portable and region != metadata["region_annotation"]:
            raise ValueError(f"nonportable source region annotation: {record.id}")
    if portable and any(key in metadata for key in ("archive_path", "table_path", "download_url")):
        raise ValueError(f"nonportable original source metadata: {record.id}")
    _validate_source_quality(record, image_info)


def _is_case_record(record: EvidenceRecord) -> bool:
    return ("case_linkage" in record.metadata or record.id.startswith("pmc-case-")
            or ":case:" in record.source_id)


def _validate_pmc_pairing(records: list[EvidenceRecord], mode: str | None,
                          required_modalities: list[str] | None = None) -> None:
    # Absence is permitted only when reading historical packages. New exports
    # derive an explicit declaration, or preserve the caller's collection mode.
    required_modalities = [] if required_modalities is None else required_modalities
    if (not isinstance(required_modalities, list) or any(
            not isinstance(item, str) or item not in {"XR", "CT", "MRI"} for item in required_modalities)):
        raise ValueError("invalid PMC required modalities")
    if required_modalities and mode not in {"single_case", "mixed"}:
        raise ValueError("required PMC modalities need case pairing")
    if mode is None:
        return
    if not isinstance(mode, str) or mode not in {"figure", "single_case", "mixed"}:
        raise ValueError("invalid PMC pairing mode")
    from .case_evidence import verify_case_linkage

    for record in records:
        if record.source != "pmc":
            continue
        case = _is_case_record(record)
        if mode == "single_case" and not case:
            raise ValueError("single_case package contains a PMC source without case linkage")
        if mode == "figure" and case:
            raise ValueError("figure package cannot contain case-linked PMC sources")
        if case:
            if not isinstance(record.metadata.get("case_linkage"), dict):
                raise ValueError("case package is missing its case linkage")
            verify_case_linkage(record)
            if set(required_modalities) - set(record.metadata["case_linkage"]["modalities"]):
                raise ValueError("case source lacks a required task modality")


def _audit_rows(samples: list[AcceptedSample], records: dict[str, EvidenceRecord],
                metadata: dict, audit_records: list[dict]) -> list[dict]:
    # Hash the fields actually recorded in this package. Adding a TaskSpec
    # default (for example population) must not invalidate frozen old audits.
    task = TaskSpec.model_validate(metadata.get("task"), strict=True).model_dump(mode="json", exclude_unset=True)
    if not isinstance(metadata.get("prompt_version"), str) or not metadata["prompt_version"]:
        raise ValueError("audit requires prompt_version")
    models = _public_model_provenance(metadata.get("model_provenance"))
    by_id = {}
    for row in audit_records:
        if not isinstance(row, dict) or not isinstance(row.get("sample_id"), str):
            raise ValueError("invalid sample audit record")
        if row["sample_id"] in by_id:
            raise ValueError("duplicate sample audit record")
        by_id[row["sample_id"]] = row
    if set(by_id) != {sample.id for sample in samples}:
        raise ValueError("audit must match all accepted sample ids exactly")
    result = []
    for sample in sorted(samples, key=lambda item: item.id):
        row = by_id[sample.id]
        evidence = Judgment.model_validate(row.get("evidence_judgment"), strict=True)
        visual = Judgment.model_validate(row.get("visual_judgment"), strict=True)
        for flag in ("evidence_supported", "visually_answerable", "answer_consistent", "task_relevant"):
            # The evidence-only evaluator has no image and cannot certify visual
            # answerability. This gate belongs solely to the visual evaluator.
            combined = (getattr(visual, flag) if flag == "visually_answerable"
                        else getattr(evidence, flag) and getattr(visual, flag))
            if getattr(sample.judgment, flag) != combined:
                raise ValueError(f"audit combined judgment mismatch: {sample.id}")
        if sample.judgment.question_quality != min(evidence.question_quality, visual.question_quality):
            raise ValueError(f"audit combined quality mismatch: {sample.id}")
        record = records[sample.evidence_id]
        receipt = {"schema_version": AUDIT_SCHEMA_VERSION, "sample_id": sample.id,
                       "evidence_id": sample.evidence_id, "split": sample.split,
                       "task_sha256": _canonical_sha(task), "prompt_version": metadata["prompt_version"],
                       "models": models, "qa_sha256": _canonical_sha(sample.qa.model_dump(mode="json")),
                       "image_sha256": [image.sha256 for image in sample.images],
                       "image_pixel_sha256": [item["pixel_sha256"] for item in record.metadata["image_integrity"]],
                       "evidence_judgment": evidence.model_dump(mode="json"),
                       "visual_judgment": visual.model_dump(mode="json"),
                       "combined_judgment": sample.judgment.model_dump(mode="json")}
        if metadata.get("pmc_pairing_mode") in {"single_case", "mixed"} and _is_case_record(record):
            receipt["case_linkage_sha256"] = record.metadata["case_linkage"]["linkage_sha256"]
        result.append(receipt)
    return result


def _validate_claim_metadata(metadata: dict) -> None:
    if (metadata.get("qa_contract") not in CLAIM_QUALITY_VERSIONS or
            metadata.get("claim_quality_version") != metadata.get("qa_contract") or
            not isinstance(metadata.get("phase_policy"), str) or
            metadata.get("phase_policy") not in {"exclude_explicit_non_diagnostic", "strict_pre_treatment"} or
            metadata.get("pmc_pairing_mode") != "single_case"):
        raise ValueError("claim package requires its versioned QA, quality, phase and single-case policies")
    if "figure_contract" in metadata or "figure_policy" in metadata:
        from .figure_gate import figure_gate_contract
        if (metadata.get("figure_policy") != "whole-figure-radiology-1"
                or metadata.get("figure_contract") != figure_gate_contract()):
            raise ValueError("Invalid whole-figure policy or contract")
    if "phase_contract" in metadata:
        from .case_phase import PHASE_RULES_SHA256_BY_VERSION
        contract = metadata["phase_contract"]
        if (not isinstance(contract, dict) or set(contract) != {"version", "rules_sha256"}
                or not isinstance(contract.get("version"), str)
                or contract["version"] not in PHASE_RULES_SHA256_BY_VERSION
                or contract["rules_sha256"] != PHASE_RULES_SHA256_BY_VERSION[contract["version"]]):
            raise ValueError("Invalid phase contract")
    if "generation_contract" in metadata:
        from .claim_pipeline import validate_claim_generation_contract, claim_prompt_version
        validate_claim_generation_contract(metadata["generation_contract"])
        if metadata["generation_contract"].get("qa_contract", CLAIM_QUALITY_VERSION) != metadata["qa_contract"]:
            raise ValueError("Generation contract and QA contract disagree")
        if metadata.get("prompt_version") != claim_prompt_version(metadata["generation_contract"]["policy"], metadata["qa_contract"]):
            raise ValueError("Generation contract and prompt version disagree")
    if "cohort_contract" in metadata:
        from .cohort_pipeline import validate_cohort_contract
        validate_cohort_contract(metadata["cohort_contract"])
        if "cohort_extractor" not in _public_model_provenance(metadata.get("model_provenance")):
            raise ValueError("Cohort package requires extractor model identity")


def _revision_audit(row, sample, record, metadata, *, package_root=None):
    fields = {"revision_parent", "revision_parent_sha256", "revision_round"}
    present = fields & row.keys()
    if not present:
        return {}
    if present != fields or "generation_contract" not in metadata:
        raise ValueError("Incomplete or undeclared claim revision lineage")
    parent = row["revision_parent"]
    if (type(row["revision_round"]) is not int or row["revision_round"] != 1
            or not isinstance(parent, dict) or set(parent) != {"qa", "evidence_judgment", "visual_judgment"}):
        raise ValueError("Invalid claim revision lineage")
    types = claim_types(metadata["qa_contract"])
    minimum_claims = 1 if metadata["qa_contract"] == CLINICAL_CLAIM_QUALITY_VERSION else 2
    qa = types["qa"].model_validate(parent["qa"], strict=True)
    allowed = _validate_claim_source(record, metadata, package_root=package_root)
    if "cohort_contract" in metadata:
        from .cohort_pipeline import validate_cohort_source
        cohort_allowed = validate_cohort_source(record, metadata, package_root=package_root, require_eligible=True)
        allowed = [i for i in allowed if i in cohort_allowed]
    if (validate_claim_qa(record, qa, contract=metadata["qa_contract"]) is not None
            or not minimum_claims <= len(qa.claims) <= metadata["generation_contract"]["maximum_claims_per_qa"]
            or not set(qa.image_indices).issubset(allowed)
            or row["revision_parent_sha256"] != _canonical_sha(qa.model_dump(mode="json"))):
        raise ValueError("Revision parent source or checksum mismatch")
    evidence = types["judgment"].model_validate(parent["evidence_judgment"], strict=True)
    visual = types["judgment"].model_validate(parent["visual_judgment"], strict=True)
    if any(validate_claim_judgment(qa, judgment) for judgment in (evidence, visual)):
        raise ValueError("Revision parent judgment structure mismatch")
    if combine_claim_judgments(evidence, visual).accepted:
        raise ValueError("Revision parent was not a rejected candidate")
    from .claim_pipeline import claim_candidate_signature
    if claim_candidate_signature(record, qa) == claim_candidate_signature(record, sample.qa):
        raise ValueError("Revision duplicates its rejected parent")
    return {"revision_round": 1, "revision_parent_sha256": row["revision_parent_sha256"],
            "revision_parent": {"qa": qa.model_dump(mode="json"),
                "evidence_judgment": evidence.model_dump(mode="json"),
                "visual_judgment": visual.model_dump(mode="json")}}


def _validate_claim_source(record: EvidenceRecord, metadata: dict, *, package_root=None) -> list[int]:
    from .case_phase import eligible_image_indices, verify_phase_receipt

    if record.source != "pmc" or not _is_case_record(record):
        raise ValueError("claim package requires case-linked PMC evidence")
    is_clinical_linkage = record.metadata["case_linkage"].get("version") == "pmc-single-case-4"
    if is_clinical_linkage != (metadata["qa_contract"] == CLINICAL_CLAIM_QUALITY_VERSION):
        raise ValueError("Claim source linkage and QA contract disagree")
    receipt = record.metadata.get("case_phase")
    if not isinstance(receipt, dict):
        raise ValueError("claim package requires a case phase receipt")
    verify_phase_receipt(record, receipt)
    if "phase_contract" in metadata and any(
            receipt.get(key) != value for key, value in metadata["phase_contract"].items()):
        raise ValueError("Phase receipt differs from the declared phase contract")
    from .cohort_pipeline import validate_cohort_source
    validate_cohort_source(record, metadata, package_root=package_root)
    eligible = eligible_image_indices(record, receipt, policy=metadata["phase_policy"])
    gate = record.metadata.get("whole_figure_gate")
    if "figure_contract" in metadata:
        from .figure_gate import eligible_figure_image_indices
        if not isinstance(gate, dict):
            raise ValueError("claim package requires a whole-figure receipt for every source")
        admitted = eligible_figure_image_indices(record, gate)
        eligible = [i for i in eligible if i in admitted]
    elif "whole_figure_gate" in record.metadata:
        raise ValueError("whole-figure source receipt requires its declared contract")
    return eligible


def _validate_claim_sample(sample, record: EvidenceRecord, metadata: dict, *, package_root=None) -> None:
    types = claim_types(metadata["qa_contract"])

    # Revalidate instances as well as serialized input: callers may have used
    # model_copy(update=...), which deliberately bypasses Pydantic validation.
    types["sample"].model_validate(sample.model_dump(mode="json"), strict=True)
    issue = validate_claim_qa(record, sample.qa, contract=metadata["qa_contract"])
    if issue:
        raise ValueError(f"invalid accepted claim QA {sample.id}: {issue}")
    minimum_claims = 1 if metadata["qa_contract"] == CLINICAL_CLAIM_QUALITY_VERSION else 2
    if "generation_contract" in metadata and not minimum_claims <= len(sample.qa.claims) <= metadata["generation_contract"]["maximum_claims_per_qa"]:
        raise ValueError("Accepted QA exceeds its conservative claim limit")
    eligible = _validate_claim_source(record, metadata, package_root=package_root)
    if "cohort_contract" in metadata:
        from .cohort_pipeline import validate_cohort_source
        indices = validate_cohort_source(record, metadata, package_root=package_root, require_eligible=True)
        eligible = [i for i in eligible if i in indices]
    if not set(sample.qa.image_indices).issubset(eligible):
        raise ValueError(f"claim selected a phase-ineligible image: {sample.id}")
    expected = [record.images[index].model_dump() for index in sample.qa.image_indices]
    if [image.model_dump() for image in sample.images] != expected:
        raise ValueError(f"claim selected image order/provenance mismatch: {sample.id}")
    if record.split != sample.split or not sample.judgment.accepted:
        raise ValueError(f"invalid accepted claim provenance/judgment: {sample.id}")


def _claim_source_identity(record: EvidenceRecord) -> dict:
    """Bind complete public evidence without binding workstation-local paths."""
    row = record.model_dump(mode="json")
    row["images"] = [{"sha256": image.sha256} for image in record.images]
    row["url"] = _public_url(row["url"])
    metadata = _public_metadata({key: value for key, value in row["metadata"].items()
                                 if key in PUBLIC_SOURCE_METADATA_FIELDS})
    if "image_urls" in metadata:
        metadata["image_urls"] = [_public_url(url) for url in metadata["image_urls"]]
    if "xml_url" in metadata:
        metadata["xml_url"] = _public_url(metadata["xml_url"])
    provenance = _image_provenance(record)
    if provenance is not None:
        metadata["image_provenance"] = [{key: value for key, value in item.items()
                                          if key != "original_path"} for item in provenance]
    if "region_annotation" in metadata:
        metadata["region_annotation"] = _public_region_annotation(metadata["region_annotation"])
    if "case_cohort_xml" in metadata:
        metadata["case_cohort_xml"] = {k: v for k, v in metadata["case_cohort_xml"].items() if k != "path"}
    row["metadata"] = metadata
    return row


def _claim_audit_rows(samples, records: dict[str, EvidenceRecord], metadata: dict,
                      audit_records: list[dict], *, package_root=None) -> list[dict]:
    _validate_claim_metadata(metadata)
    task = TaskSpec.model_validate(metadata.get("task"), strict=True).model_dump(mode="json", exclude_unset=True)
    if not isinstance(metadata.get("prompt_version"), str) or not metadata["prompt_version"]:
        raise ValueError("claim audit requires prompt_version")
    models = _public_model_provenance(metadata.get("model_provenance"))
    by_id = {}
    for row in audit_records:
        if not isinstance(row, dict) or not isinstance(row.get("sample_id"), str):
            raise ValueError("invalid claim audit record")
        if row["sample_id"] in by_id:
            raise ValueError("duplicate claim audit record")
        by_id[row["sample_id"]] = row
    if set(by_id) != {sample.id for sample in samples}:
        raise ValueError("claim audit must match all accepted sample ids exactly")
    result = []
    for sample in sorted(samples, key=lambda item: item.id):
        record = records.get(sample.evidence_id)
        if record is None:
            raise ValueError(f"unknown claim evidence reference: {sample.evidence_id}")
        _validate_claim_sample(sample, record, metadata, package_root=package_root)
        row = by_id[sample.id]
        types = claim_types(metadata["qa_contract"])
        evidence = types["judgment"].model_validate(row.get("evidence_judgment"), strict=True)
        visual = types["judgment"].model_validate(row.get("visual_judgment"), strict=True)
        for judgment in (evidence, visual):
            issue = validate_claim_judgment(sample.qa, judgment)
            if issue:
                raise ValueError(f"invalid claim audit: {issue}")
        combined = combine_claim_judgments(evidence, visual)
        if sample.judgment.model_dump(mode="json") != combined.model_dump(mode="json"):
            raise ValueError(f"claim audit combined judgment mismatch: {sample.id}")
        if not combined.accepted:
            raise ValueError(f"claim audit contains a rejected claim: {sample.id}")
        indices = sample.qa.image_indices
        result.append({
            "schema_version": CLAIM_AUDIT_SCHEMA_VERSION,
            "qa_contract": metadata["qa_contract"], "claim_quality_version": metadata["claim_quality_version"],
            "phase_policy": metadata["phase_policy"], "sample_id": sample.id,
            "evidence_id": sample.evidence_id, "split": sample.split,
            "source_record_sha256": _canonical_sha(_claim_source_identity(record)),
            "case_linkage_sha256": record.metadata["case_linkage"]["linkage_sha256"],
            "case_phase_sha256": record.metadata["case_phase"]["receipt_sha256"],
            "task_sha256": _canonical_sha(task), "prompt_version": metadata["prompt_version"],
            "models": models, "qa_sha256": _canonical_sha(sample.qa.model_dump(mode="json")),
            "image_indices": indices,
            "image_sha256": [record.images[index].sha256 for index in indices],
            "image_pixel_sha256": [record.metadata["image_integrity"][index]["pixel_sha256"] for index in indices],
            "evidence_judgment": evidence.model_dump(mode="json"),
            "visual_judgment": visual.model_dump(mode="json"),
            "combined_judgment": combined.model_dump(mode="json"),
        })
        if "cohort_contract" in metadata:
            result[-1]["cohort_receipt_sha256"] = record.metadata["case_cohort"]["receipt_sha256"]
            if "case_cohort_execution" in record.metadata:
                result[-1]["cohort_execution_sha256"] = _canonical_sha(record.metadata["case_cohort_execution"])
        if "generation_contract" in metadata:
            result[-1]["generation_contract_sha256"] = _canonical_sha(metadata["generation_contract"])
        if "figure_contract" in metadata:
            result[-1]["figure_contract_sha256"] = _canonical_sha(metadata["figure_contract"])
            result[-1]["whole_figure_gate_sha256"] = record.metadata["whole_figure_gate"]["receipt_sha256"]
        result[-1].update(_revision_audit(row, sample, record, metadata, package_root=package_root))
    return result


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _contained(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != relative:
        raise ValueError(f"nonportable or unsafe artifact path: {relative}")
    target = root / path
    if not target.resolve().is_relative_to(root.resolve()) or target.is_symlink():
        raise ValueError(f"artifact escapes package: {relative}")
    return target


def _image_provenance(record: EvidenceRecord) -> list[dict] | None:
    """Validate the source connector's ordered original/delivered byte mapping."""
    provenance = record.metadata.get("image_provenance")
    if provenance is None:
        return None
    if not isinstance(provenance, list) or len(provenance) != len(record.images):
        raise ValueError(f"incomplete image provenance: {record.id}")
    result = []
    for image, item in zip(record.images, provenance, strict=True):
        if not isinstance(item, dict):
            raise ValueError(f"invalid image provenance: {record.id}")
        checksum = item.get("original_sha256")
        if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise ValueError(f"invalid original image checksum: {record.id}")
        if not isinstance(item.get("original_path"), str) or not item["original_path"]:
            raise ValueError(f"missing original image path: {record.id}")
        if item.get("delivered_sha256") != image.sha256:
            raise ValueError(f"delivered image provenance order/hash mismatch: {record.id}")
        conversion, original_format = item.get("conversion"), item.get("original_format")
        if conversion == "none":
            if original_format not in {"PNG", "JPEG"} or checksum != image.sha256:
                raise ValueError(f"unchanged image provenance mismatch: {record.id}")
        elif conversion == "webp_to_png":
            if original_format != "WEBP":
                raise ValueError(f"converted image provenance mismatch: {record.id}")
        else:
            raise ValueError(f"unsupported image provenance conversion: {record.id}")
        result.append({key: item[key] for key in ("original_path", "original_sha256", "original_format",
                                                "delivered_sha256", "conversion")})
    return result


def load_trl_dataset(output: Path, split: str = "train"):
    """Load a portable JSONL split into the PIL-image schema used by SFTTrainer.

    JSON image references are relative to the package root. Resolve them at load
    time so copying the package never bakes in a workstation-specific path.
    """
    output = Path(output).resolve()
    if split not in SPLITS:
        raise ValueError(f"invalid split: {split}")
    rows = _read_jsonl(_contained(output, f"trl/{split}.jsonl"))
    if not rows:
        raise ValueError(f"split is empty: {split}")
    return _trl_from_rows(output, rows)


def _trl_from_rows(output: Path, rows: list[dict]):
    import pyarrow as pa
    from datasets import Dataset, DatasetInfo, Features, Sequence
    from datasets import Image as DatasetImage

    # Use the installed datasets library's storage type. Building this column
    # directly avoids a second whole-table cast and its stderr progress bar.
    # The generic JSON loader can also issue telemetry for a local file.
    images = Sequence(DatasetImage())
    storage = Features({"images": images}).arrow_schema.field("images").type
    paths = [[{"path": str(_contained(output, p))} for p in row["images"]] for row in rows]
    column = pa.array(paths, type=storage)
    table = pa.table({key: column if key == "images" else [row.get(key) for row in rows] for key in rows[0]})
    features = Features.from_arrow_schema(table.schema)
    features["images"] = images
    return Dataset(table, info=DatasetInfo(features=features))


def _collect_parquet_leaf_specs(schema) -> list[tuple[str, bool, bool]]:
    """Return ``(parquet_path, is_binary, is_nested)`` for each leaf column."""
    import pyarrow as pa

    specs: list[tuple[str, bool, bool]] = []

    def _visit(dtype, prefix: str, nested: bool) -> None:
        if pa.types.is_struct(dtype):
            for child in dtype:
                child_path = f"{prefix}.{child.name}" if prefix else child.name
                _visit(child.type, child_path, True)
        elif pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
            # Parquet schema paths always use "element" for list items regardless of Arrow's value_field.name.
            _visit(dtype.value_type, f"{prefix}.list.element", True)
        else:
            is_bin = (
                pa.types.is_binary(dtype)
                or pa.types.is_large_binary(dtype)
                or pa.types.is_fixed_size_binary(dtype)
            )
            specs.append((prefix, is_bin, nested))

    for field in schema:
        _visit(field.type, field.name, False)
    return specs


def _parquet_tuned_writer_options(schema, *, row_count: int, row_group_size: int, data_page_size: int,
                                  write_page_index: bool) -> dict:
    """Build pyarrow ParquetWriter options matching the parquet-tuned-v1 profile."""
    specs = _collect_parquet_leaf_specs(schema)
    compression = {path: "NONE" if is_bin else "ZSTD" for path, is_bin, _ in specs}
    use_dictionary = [path for path, is_bin, _ in specs if not is_bin]
    column_encoding = {path: "PLAIN" for path, is_bin, _ in specs if is_bin}
    write_statistics = [path for path, is_bin, _ in specs if not is_bin]
    options = {
        "compression": compression,
        "use_dictionary": use_dictionary,
        "write_statistics": write_statistics,
        "data_page_size": data_page_size,
        "write_page_index": write_page_index,
        "row_group_size": min(row_count, row_group_size) if row_count > 0 else row_group_size,
    }
    if column_encoding:
        options["column_encoding"] = column_encoding
    return options


def _fsync_directory(directory: Path) -> None:
    if not hasattr(os, "O_DIRECTORY"):
        return
    try:
        dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def write_parquet_tuned(
    rows_or_table,
    path: Path,
    *,
    schema=None,
    row_group_size: int = PARQUET_TUNED_ROW_GROUP_SIZE,
    data_page_size: int = PARQUET_TUNED_DATA_PAGE_SIZE,
    write_page_index: bool = True,
) -> Path:
    """Atomically write rows or a ``pyarrow.Table`` using the ``parquet-tuned-v1`` profile.

    Text/metadata leaves use ZSTD + dictionary encoding; binary image leaves use
    uncompressed PLAIN encoding without dictionary or statistics; pages are
    capped at 50 KiB with page index enabled and row groups of 50 rows.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if isinstance(row_group_size, bool) or not isinstance(row_group_size, int) or row_group_size < 1:
        raise ValueError(f"row_group_size must be a positive integer, got {row_group_size!r}")
    if isinstance(data_page_size, bool) or not isinstance(data_page_size, int) or data_page_size < 1:
        raise ValueError(f"data_page_size must be a positive integer, got {data_page_size!r}")

    if isinstance(rows_or_table, pa.Table):
        table = rows_or_table
    elif isinstance(rows_or_table, list):
        if schema is not None:
            table = pa.Table.from_pylist(rows_or_table, schema=schema)
        else:
            table = pa.Table.from_pylist(rows_or_table)
    else:
        raise TypeError("rows_or_table must be a pyarrow.Table or list[dict]")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    options = _parquet_tuned_writer_options(
        table.schema,
        row_count=table.num_rows,
        row_group_size=row_group_size,
        data_page_size=data_page_size,
        write_page_index=write_page_index,
    )
    fd, tmp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            pq.write_table(table, fh, **options)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return destination


def _parquet_split_schema():
    import pyarrow as pa

    return pa.schema([
        ("id", pa.string()),
        ("split", pa.string()),
        ("question", pa.string()),
        ("answer", pa.string()),
        ("prompt", pa.string()),
        ("completion", pa.string()),
        ("images", pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))),
    ])


def load_parquet_tuned_dataset(path_or_files, *, split: str = "train"):
    """Load ``parquet-tuned-v1`` shard(s) via Hugging Face ``datasets`` Parquet loader."""
    from datasets import load_dataset

    if isinstance(path_or_files, (str, Path)):
        target = Path(path_or_files)
        if target.is_dir():
            data_files = str(_contained(target.resolve(), f"parquet/{split}.parquet"))
        else:
            data_files = str(target)
    else:
        data_files = [str(p) for p in path_or_files]
    return load_dataset("parquet", data_files=data_files, split="train")


def _validate_export_format(export_format: str) -> str:
    if export_format not in EXPORT_FORMATS:
        raise ValueError(f"unsupported export_format: {export_format!r} (expected one of {EXPORT_FORMATS})")
    return export_format


def export_dataset(samples: list[AcceptedSample | SourceSupervisedSample | AcceptedClaimSample], records: list[EvidenceRecord],
                   output: Path, metadata: dict, audit_records: list[dict] | None = None,
                   *, export_format: str = DEFAULT_EXPORT_FORMAT) -> dict:
    """Publish a verified dataset and return its manifest."""
    manifest, _ = publish_dataset(samples, records, output, metadata, audit_records, export_format=export_format)
    return manifest


def publish_dataset(samples: list[AcceptedSample | SourceSupervisedSample | AcceptedClaimSample],
                    records: list[EvidenceRecord], output: Path, metadata: dict,
                    audit_records: list[dict] | None = None,
                    *, export_format: str = DEFAULT_EXPORT_FORMAT) -> tuple[dict, dict]:
    """Return the manifest and verification of the exact staging directory renamed into place."""
    _validate_export_format(export_format)
    source_mode = metadata.get("supervision_mode") == "source_reference"
    claim_mode = metadata.get("qa_contract") in CLAIM_QUALITY_VERSIONS
    if not claim_mode and ("cohort_contract" in metadata or "generation_contract" in metadata or "phase_contract" in metadata
            or "figure_contract" in metadata or "figure_policy" in metadata or any(
            any(k.startswith("case_cohort") or k == "whole_figure_gate" for k in record.metadata) for record in records)):
        raise ValueError("Cohort extension requires schema 4")
    if "qa_contract" in metadata and not claim_mode:
        raise ValueError("unsupported QA contract")
    if claim_mode and source_mode:
        raise ValueError("claim export cannot use source-reference supervision")
    if source_mode:
        if any(not isinstance(sample, SourceSupervisedSample) for sample in samples):
            raise ValueError("source reference export requires only SourceSupervisedSample records")
        if audit_records is not None or "model_provenance" in metadata:
            raise ValueError("source reference export cannot contain AI audits or model provenance")
    elif claim_mode:
        if any(type(sample) is not claim_types(metadata["qa_contract"])["sample"] for sample in samples):
            raise ValueError("claim export requires only AcceptedClaimSample records")
        if audit_records is None:
            raise ValueError("claim export requires per-sample AI audit records")
    elif any(not isinstance(sample, AcceptedSample) for sample in samples):
        raise ValueError("source supervised samples require explicit supervision_mode=source_reference")
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"dataset version already exists: {output}")
    if len({record.id for record in records}) != len(records) or len({sample.id for sample in samples}) != len(samples):
        raise ValueError("evidence and accepted sample IDs must be unique")
    # Official split validation also catches transitive duplicate-image overlap.
    if any(record.split is None for record in records):
        raise ValueError("all exported evidence must have a split")
    records = group_and_split(records)
    for record in records:
        _validate_source_annotations(record, image_info=record.metadata["image_integrity"])
    metadata = dict(metadata)
    _validate_collection_receipt(records, metadata)
    pmc_records = [record for record in records if record.source == "pmc"]
    if metadata.get("pmc_pairing_mode") is None and pmc_records:
        cases = sum(_is_case_record(record) for record in pmc_records)
        metadata["pmc_pairing_mode"] = ("single_case" if cases == len(pmc_records)
                                        else "mixed" if cases else "figure")
    _validate_pmc_pairing(records, metadata.get("pmc_pairing_mode"), metadata.get("pmc_required_modalities"))
    if any(record.metadata.get("case_linkage", {}).get("version") == "pmc-single-case-4"
           for record in records) and metadata.get("qa_contract") != CLINICAL_CLAIM_QUALITY_VERSION:
        raise ValueError("Single-modality case linkage requires image-claims-2/schema 5")
    if claim_mode:
        _validate_claim_metadata(metadata)
        for record in records:
            _validate_claim_source(record, metadata)
    if any(_is_case_record(record) for record in records) and audit_records is None:
        raise ValueError("case export requires per-sample AI audit records")
    by_id = {record.id: record for record in records}
    for sample in samples:
        if sample.evidence_id not in by_id:
            raise ValueError(f"unknown evidence reference: {sample.evidence_id}")
        record = by_id[sample.evidence_id]
        if record.split != sample.split:
            raise ValueError(f"sample does not inherit evidence split: {sample.id}")
        if not claim_mode and [image.sha256 for image in sample.images] != [image.sha256 for image in record.images]:
            raise ValueError(f"sample image order does not match evidence: {sample.id}")
        if source_mode:
            from .source_recipes import validate_source_sample

            validate_source_sample(sample, record)
        elif claim_mode:
            _validate_claim_sample(sample, record, metadata)
        else:
            if not sample.judgment.accepted:
                raise ValueError(f"sample did not pass automatic judgment: {sample.id}")
            reason = validate_qa(record, sample.qa)
            if reason:
                raise ValueError(f"invalid accepted QA {sample.id}: {reason}")
    meta = _public_metadata({key: value for key, value in metadata.items() if key in PUBLIC_METADATA_FIELDS})
    if "model_provenance" in meta:
        meta["model_provenance"] = _public_model_provenance(meta["model_provenance"])
    if audit_records is not None:
        # New releases explicitly capture all current defaults before hashing.
        meta["task"] = TaskSpec.model_validate(meta.get("task"), strict=True).model_dump(mode="json")
    if source_mode:
        from .source_recipes import source_audit_rows

        audit = source_audit_rows(samples, by_id)
    elif claim_mode:
        audit = _claim_audit_rows(samples, by_id, meta, audit_records)
    else:
        audit = _audit_rows(samples, by_id, meta, audit_records) if audit_records is not None else None
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / f".{output.name}.publish-lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise FileExistsError(f"dataset publication is already locked: {output}") from exc
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"dataset version already exists: {output}")
        image_paths: dict[str, str] = {}
        for record in records:
            # group_and_split just decoded every source. The independent staging
            # verifier will check the copied bytes and decode the destination.
            for image, info in zip(record.images, record.metadata["image_integrity"], strict=True):
                relative = f"images/{image.sha256}.{'png' if info['format'] == 'PNG' else 'jpg'}"
                if image.sha256 not in image_paths:
                    destination = stage / relative
                    destination.parent.mkdir(exist_ok=True)
                    shutil.copyfile(image.path, destination)
                    image_paths[image.sha256] = relative

        def portable_images(images):
            return [{"path": image_paths[image.sha256], "sha256": image.sha256} for image in images]

        sources = []
        for record in sorted(records, key=lambda item: item.id):
            row = record.model_dump(mode="json")
            row["images"] = portable_images(record.images)
            row["url"] = _public_url(row["url"])
            row["metadata"] = _public_metadata({key: value for key, value in row["metadata"].items()
                                                if key in PUBLIC_SOURCE_METADATA_FIELDS})
            if "region_annotation" in row["metadata"]:
                row["metadata"]["region_annotation"] = _public_region_annotation(row["metadata"]["region_annotation"])
            if "image_urls" in row["metadata"]:
                row["metadata"]["image_urls"] = [_public_url(url) for url in row["metadata"]["image_urls"]]
            if "xml_url" in row["metadata"]:
                row["metadata"]["xml_url"] = _public_url(row["metadata"]["xml_url"])
            if "case_cohort_xml" in row["metadata"]:
                from .cohort_pipeline import cohort_xml
                raw = cohort_xml(record)
                relative = f"source_documents/{row['metadata']['case_cohort_xml']['sha256']}.xml"
                destination = stage / relative
                destination.parent.mkdir(exist_ok=True)
                if destination.exists() and destination.read_bytes() != raw:
                    raise ValueError("Conflicting cohort source XML")
                destination.write_bytes(raw)
                row["metadata"]["case_cohort_xml"]["path"] = relative
            provenance = _image_provenance(record)
            if provenance is not None:
                for image, item in zip(record.images, provenance, strict=True):
                    original = Path(item["original_path"])
                    try:
                        original_sha = _sha(original)
                    except OSError as exc:
                        raise ValueError(f"original image missing or unreadable: {record.id}") from exc
                    if original_sha != item["original_sha256"]:
                        raise ValueError(f"original image checksum mismatch: {record.id}")
                    if item["conversion"] == "webp_to_png":
                        relative = f"source_images/{item['original_sha256']}.webp"
                        destination = stage / relative
                        destination.parent.mkdir(exist_ok=True)
                        if not destination.exists():
                            shutil.copyfile(original, destination)
                    else:
                        relative = image_paths[image.sha256]
                    item["original_path"] = relative
                row["metadata"]["image_provenance"] = provenance
            sources.append(row)
        accepted = []
        trl = {split: [] for split in SPLITS}
        factory = {split: [] for split in SPLITS}
        parquet_rows = {split: [] for split in SPLITS} if export_format == "parquet-tuned-v1" else None
        for sample in sorted(samples, key=lambda item: item.id):
            row = sample.model_dump(mode="json")
            row["images"] = portable_images(sample.images)
            accepted.append(row)
            paths = [image_paths[image.sha256] for image in sample.images]
            prompt = [{"role": "user", "content": [
                *[{"type": "image"} for _ in paths], {"type": "text", "text": sample.qa.question}]}]
            completion = [{"role": "assistant", "content": [{"type": "text", "text": sample.qa.answer}]}]
            trl[sample.split].append({
                "prompt": prompt,
                "completion": completion,
                "images": paths,
            })
            factory[sample.split].append({
                "conversations": [{"from": "human", "value": "<image>" * len(paths) + sample.qa.question},
                                  {"from": "gpt", "value": sample.qa.answer}], "images": paths,
            })
            if parquet_rows is not None:
                parquet_rows[sample.split].append({
                    "id": sample.id,
                    "split": sample.split,
                    "question": sample.qa.question,
                    "answer": sample.qa.answer,
                    "prompt": json.dumps(prompt, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                    "completion": json.dumps(completion, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                    "images": [{"bytes": (stage / p).read_bytes(), "path": p} for p in paths],
                })
        for split in SPLITS:
            _jsonl(stage / "trl" / f"{split}.jsonl", trl[split])
            _jsonl(stage / "llamafactory" / f"{split}.jsonl", factory[split])
            if parquet_rows is not None and parquet_rows[split]:
                write_parquet_tuned(
                    parquet_rows[split],
                    stage / "parquet" / f"{split}.parquet",
                    schema=_parquet_split_schema(),
                )
        if parquet_rows is not None:
            meta["export_format"] = export_format
        else:
            meta.pop("export_format", None)
        _json(stage / "dataset_info.json", {f"medical_vqa_{split}": {
            "file_name": f"llamafactory/{split}.jsonl", "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
            "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"},
        } for split in SPLITS})
        _jsonl(stage / "accepted.jsonl", accepted)
        _jsonl(stage / "sources.jsonl", sources)
        if audit is not None:
            _jsonl(stage / "audit.jsonl", audit)
            if source_mode:
                meta["source_audit_schema_version"] = SOURCE_AUDIT_SCHEMA_VERSION
            else:
                _json(stage / "task.json", TaskSpec.model_validate(meta["task"]).model_dump(mode="json"))
                if claim_mode:
                    meta["claim_audit_schema_version"] = CLAIM_AUDIT_SCHEMA_VERSION
                else:
                    meta["audit_schema_version"] = AUDIT_SCHEMA_VERSION
        target = meta.get("target_count", len(samples) or 100)
        if type(target) is not int or target < 1:
            raise ValueError("Invalid QA target count")
        complete = bool(trl["train"]) and len(samples) >= target and meta.get("status") == "complete"
        meta.update({"status": "complete" if complete else "partial", "target_count": target,
                     "accepted_count": len(samples), "shortfall": max(0, target - len(samples)),
                     "human_reviewed": False, "synthetic_answers": not source_mode,
                     "automatically_evaluated": not source_mode})
        if source_mode:
            meta.update({"question_origin": "fixed_template", "answer_origin": "source_label_mapping",
                         "model_evaluation": "not_run", "source_annotations_human_provided": True})
        counts = {split: len(trl[split]) for split in SPLITS}
        report = {"metadata": meta, "counts": counts, "sources": len(records), "images": len(image_paths)}
        if claim_mode:
            report.update({"bundled_images": len(image_paths),
                           "training_unique_images": len({image.sha256 for sample in samples for image in sample.images}),
                           "training_image_references": sum(len(sample.images) for sample in samples)})
        _json(stage / "report.json", report)
        title = "Medical VQA dataset"
        provenance = (
            "Records pair images with source reports, captions or structured annotations. "
            "Question and answer pairs must pass structural checks, a text-evidence judgment "
            "and a separate visual judgment. "
        )
        if meta.get("validation_mode") == "fixture":
            title = "QA integration fixture"
            provenance = "This package exercises the data pipeline with test inputs. "
            if records and all(r.metadata.get("not_medical_data") is True for r in records):
                title = "Synthetic QA integration fixture"
                provenance = "These synthetic images and answers are for software testing only. "
            if meta.get("model_usage", {}).get("backend") == "fixture":
                provenance += "The demo uses fixed responses and makes no model calls. "
        card = (
            "---\nlanguage: []\ntask_categories:\n- visual-question-answering\n"
            f"license: other\npretty_name: {title}\n---\n\n"
            f"# {title}\n\n"
            f"Build status: **{meta['status']}**. Accepted: {len(samples)} / {target}.\n\n"
            "## Construction and provenance\n\n"
            f"{provenance}"
            "Separate evaluation inputs do not imply different model weights or independent medical validation. "
            "This release has not received human clinical annotation or review. "
            "`accepted.jsonl` stores generation targets, supporting quotes and judgments; "
            "`sources.jsonl` stores original evidence, source URLs, licenses and isolation metadata. "
            "When available, original structured labels retain their canonical checksum and archive/table locators. "
            "Region-annotation locators and hashes refer to the original archive; their geometry is not QA supervision. "
            "Converted WebP originals are preserved in `source_images/`; original-image provenance paths "
            "are relative to this package and verified against original byte hashes. "
            "Original evidence is not included in training prompts. See `report.json` for run configuration and counts.\n\n"
            + ("`audit.jsonl` independently links every accepted sample to both judgments, role model identifiers, "
               "prompt version, image/QA hashes and the canonical effective task in `task.json`. "
               "`QA.labels` are generated task tags, not validated medical supervision labels.\n\n"
               if audit is not None else "") +
            "## Loading\n\n"
            "TRL: use `finetune_data_lab.export.load_trl_dataset(package_root, 'train')` to resolve "
            "relative image paths into decoded Pillow images. "
            "LLaMA-Factory: set `dataset_dir` and `media_dir` to this package root, then select "
            "`medical_vqa_train` from the root `dataset_info.json`. "
            "Validation/test names follow the same pattern; empty splits contain zero bytes.\n\n"
            "## Limitations and licenses\n\n"
            "Model-based gates do not establish clinical correctness. Source sampling, image interpretation, "
            "and automated judgments can introduce selection bias or errors. Patient isolation is used only "
            "where a source provides patient identifiers; otherwise source document and duplicate image "
            "isolation apply. Source licenses are recorded per evidence item; this package does not assign "
            "one new license to mixed source materials.\n"
        )
        if claim_mode:
            card += (
                "\n## Per-image claims and examination phase\n\n"
                "Each answer is exactly the ordered claim texts. Every claim has literal caption spans, "
                "original figure identifiers and source-image indices; each selected image has claim support. "
                "Both judges evaluate every accepted claim, and every required condition must pass. The evidence-only "
                "judge cannot certify visibility. Original case evidence and all source images remain in the "
                "audit package; training adapters contain only the selected images and question. "
                "The report distinguishes bundled images, unique training images and training image references.\n\n"
                f"Examination phase policy: `{meta['phase_policy']}`. "
                + ("An unknown phase remains unknown and may be admitted; absence of an exclusion cue does not "
                   "prove pretreatment acquisition. " if meta["phase_policy"] == "exclude_explicit_non_diagnostic"
                   else "Unknown phases are excluded; retained timing is classified only from explicit source wording. ") +
                "Source-asserted case linkage does not prove a shared encounter, "
                "contemporaneous imaging or independently established patient identity. Caption observations "
                "and pathology references remain source assertions, not clinical truth or image-only diagnostic "
                "supervision. This contract does not establish medical accuracy or training benefit.\n"
            )
            if meta["qa_contract"] == CLINICAL_CLAIM_QUALITY_VERSION:
                card += (
                    "\nThis schema 5 observation contract allows one or more XR/CT/MRI images and one or "
                    "more atomic claims about visible bone-lesion location or appearance. Generic acquisition "
                    "or body-region questions are auxiliary tasks. Source diagnoses, histologic subtypes and "
                    "benign/malignant labels are reference-only, never image-visible answer supervision. "
                    "Single-modality and cross-modal samples must be counted separately; multiple modalities "
                    "alone do not establish same-lesion diagnostic integration.\n"
                )
        if meta.get("cohort_contract") is not None:
            card += (
                "\n## Source-cohort admission\n\n"
                "An isolated AI extractor interprets the original JATS case assertions and their lesion/image "
                "relationships. Exact quotations, source locators, XML hashes and the resulting admission "
                "decision are reproducible from `source_documents/` and `sources.jsonl`. The sample audit "
                "binds the applicable cohort receipt. These checks establish source binding, not the medical "
                "truth or completeness of that interpretation, primary bone origin, or a shared encounter. "
                "Only images admitted by both the phase and cohort policies can enter generation. Source "
                "diagnoses and cohort interpretations remain outside question generation, answer-support "
                "evaluation and training inputs. Uncertain, excluded, failed and not-evaluated states remain "
                "distinct; no such source can supply an accepted QA.\n"
            )
        if meta.get("figure_contract") is not None:
            card += (
                "\n## Whole-original-figure selection\n\n"
                "The explicit whole-figure policy recomputes caption-based content decisions and rejects "
                "an entire original figure when any panel is identified as unsupported pathology or gross "
                "specimen content. It neither crops panels nor certifies image content or medical truth. "
                "Training uses the intersection of figure, phase and applicable cohort eligibility. "
                "Rejected original images remain available only as source audit evidence.\n"
            )
        if meta.get("generation_contract") is not None:
            card += (
                "\n## Conservative generation and bounded revision\n\n"
                "Questions use a small number of image-visible claims. A structurally valid candidate "
                "rejected by the original two judges may receive at most one generated revision. "
                "Feedback is fallible guidance, not source evidence. The new question and every new claim "
                "must pass the same complete structural and two-judge checks; judges do not see prior "
                "feedback or scores. A revision cannot inherit a parent's passing claims or retry identical "
                "observations by changing labels or question wording. The public generation contract "
                "binds policy and prompt identities. Accepted revisions retain their actually rejected "
                "parent QA and judgments in `audit.jsonl`; training adapters contain only the final QA. "
                "This automated revision does not establish independent medical truth.\n"
            )
        if source_mode:
            card = (
                "---\nlanguage: []\ntask_categories:\n- visual-question-answering\n"
                "license: other\npretty_name: Medical image source-reference supervision\n---\n\n"
                "# Medical image source-reference dataset\n\n"
                f"Build status: **{meta['status']}**. Derived samples: {len(samples)} / {target}.\n\n"
                "## Construction and provenance\n\n"
                "Questions use fixed, versioned task templates. Answers are deterministic mappings of existing "
                "source reference annotations, with no AI generation or model-based evaluation. "
                "Original annotations were supplied by the source dataset; no new human review was performed "
                "for this release. Source-consistency checks and exact derivation checks are engineering gates, "
                "not independent medical validation or proof of image-only diagnostic certainty. "
                "Source labels do not establish pathology-confirmed diagnoses, and a normal source class does "
                "not rule out every possible abnormality.\n\n"
                "`accepted.jsonl` stores each question, answer, recipe identity and literal fields used for derivation; "
                "it does not contain invented model judgments. `sources.jsonl` preserves original labels, their "
                "checksums, source URLs, licenses, image identities and archive/table locators. "
                "`audit.jsonl` binds every derived sample to its source and versioned mapping. "
                "Quality-index and source-corpus hashes identify the external immutable evidence; verifying "
                "this package does not independently re-fetch or medically validate that source. "
                "Original labels and evidence are not appended to training prompts.\n\n"
                "## Loading\n\n"
                "TRL: use `finetune_data_lab.export.load_trl_dataset(package_root, 'train')`. "
                "LLaMA-Factory: set `dataset_dir` and `media_dir` to this package root and select "
                "the compatibility registration `medical_vqa_train`. Validation/test names follow the same "
                "pattern; empty splits contain zero bytes.\n\n"
                "## Limitations and licenses\n\n"
                "Report unique image/source counts separately from multiple tasks derived from one image. "
                "Patient identity is not inferred from pixels or demographic labels. BTXRD source records "
                "retain dataset-level isolation because reliable patient identifiers are unavailable. "
                "The delivered annotations remain fallible source references. Framework preprocessing, "
                "independent medical validation and training benefit are separate acceptance steps. "
                "Source licenses and attribution are recorded per evidence item; this package does not assign "
                "a new license to mixed source materials.\n"
            )
        (stage / "README.md").write_text(card, encoding="utf-8")
        checksums = {path.relative_to(stage).as_posix(): _sha(path)
                     for path in sorted(stage.rglob("*")) if path.is_file()}
        manifest = {"schema_version": 5 if metadata.get("qa_contract") == CLINICAL_CLAIM_QUALITY_VERSION else 4 if claim_mode else 3 if source_mode else 2 if audit is not None else 1,
                    "status": meta["status"], "metadata": meta,
                    "counts": counts, "artifacts": checksums}
        _json(stage / "manifest.json", manifest)
        verification = verify_export(stage)
        os.rename(stage, output)
        return manifest, verification
    finally:
        if stage.exists():
            shutil.rmtree(stage)
        lock.rmdir()


def _check_counts(observed, expected, label):
    if not isinstance(observed, dict) or any(type(observed.get(k)) is not int or observed[k] != n
                                             for k, n in expected.items()):
        raise ValueError(f"{label} count mismatch")


def verify_export(output: Path) -> dict:
    """Verify file hashes, source isolation, both adapter schemas, and image loads."""
    output = Path(output).resolve()
    manifest = json.loads(_contained(output, "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not manifest or not isinstance(manifest.get("version", ""), str):
        raise ValueError("invalid dataset manifest")
    schema_version = manifest.get("schema_version")
    if schema_version is not None and type(schema_version) not in (int, str):
        raise ValueError("unsupported dataset schema version")
    if schema_version in XR_SCHEMAS or manifest.get("version", "").startswith(REPORT_VERSIONS):
        return verify_report_release(output)
    if schema_version == "annotation-findings-1":
        from .annotation_findings import verify
        return verify(output)
    if schema_version == "btxrd-annotation-findings-1":
        from .btxrd_findings import verify
        return verify(output)
    if schema_version == "btxrd-annotation-report-1":
        from .btxrd_report import verify
        return verify(output)
    if schema_version == "btxrd-annotation-report-1000-1":
        from .btxrd_report_scale import verify
        return verify(output)
    if schema_version == "btxrd-annotation-report-3000-1":
        from .btxrd_report_expansion import verify
        return verify(output)
    if schema_version == 8:
        from .case_diagnosis import verify_diagnosis_export
        return verify_diagnosis_export(output)
    if schema_version == 7:
        from .detection_export import verify_detection_export
        return verify_detection_export(output)
    if schema_version == 6:
        from .localization_export import verify_localization_export
        return verify_localization_export(output)
    if type(schema_version) is not int or schema_version not in {1, 2, 3, 4, 5}:
        raise ValueError("unsupported dataset schema version")
    source_mode = schema_version == 3
    claim_mode = schema_version in {4, 5}
    if any(not isinstance(manifest.get(key), dict) or not manifest[key] for key in ("metadata", "artifacts")):
        raise ValueError("missing QA metadata or artifact list")
    for field in ("source_audit_schema_version", "claim_audit_schema_version", "audit_schema_version"):
        if field in manifest["metadata"] and type(manifest["metadata"][field]) is not int:
            raise ValueError("invalid audit schema version")
    if source_mode != (manifest.get("metadata", {}).get("supervision_mode") == "source_reference"):
        raise ValueError("dataset schema and supervision mode disagree")
    if claim_mode:
        _validate_claim_metadata(manifest.get("metadata", {}))
        if (schema_version == 5) != (manifest["metadata"]["qa_contract"] == CLINICAL_CLAIM_QUALITY_VERSION):
            raise ValueError("dataset schema and claim QA contract disagree")
    elif any(key in manifest.get("metadata", {}) for key in
             ("qa_contract", "claim_quality_version", "claim_audit_schema_version", "phase_policy", "cohort_contract", "generation_contract", "phase_contract", "figure_contract", "figure_policy")):
        raise ValueError("claim metadata requires dataset schema version 4")
    artifacts = manifest["artifacts"]
    if "manifest.json" in artifacts:
        raise ValueError("manifest must not hash itself")
    actual = inventory(output)
    del actual["manifest.json"]
    if actual.keys() != artifacts.keys():
        raise ValueError("artifact list differs from manifest")
    for relative, checksum in artifacts.items():
        if _sha(actual[relative]) != checksum:
            raise ValueError(f"artifact checksum mismatch: {relative}")
    sources = [EvidenceRecord.model_validate(row, strict=claim_mode) for row in _read_jsonl(output / "sources.jsonl")]
    _validate_collection_receipt(sources, manifest.get("metadata", {}))
    if claim_mode:
        sample_model = claim_types(manifest["metadata"]["qa_contract"])["sample"]
    else:
        sample_model = SourceSupervisedSample if source_mode else AcceptedSample
    accepted = [sample_model.model_validate(row, strict=claim_mode) for row in _read_jsonl(output / "accepted.jsonl")]
    if len({item.id for item in sources}) != len(sources) or len({item.id for item in accepted}) != len(accepted):
        raise ValueError("duplicate provenance ids")
    by_id = {item.id: item for item in sources}
    pairing_mode = manifest.get("metadata", {}).get("pmc_pairing_mode")
    _validate_pmc_pairing(sources, pairing_mode, manifest.get("metadata", {}).get("pmc_required_modalities"))
    if any(record.metadata.get("case_linkage", {}).get("version") == "pmc-single-case-4"
           for record in sources) and schema_version != 5:
        raise ValueError("Single-modality case linkage requires image-claims-2/schema 5")
    if pairing_mode is not None and any(_is_case_record(record) for record in sources) and schema_version not in {2, 4, 5}:
        raise ValueError("case package requires dataset schema version 2 or 4 and per-sample audits")
    for record in sources:
        if not claim_mode and any(k.startswith("case_cohort") or k == "whole_figure_gate" for k in record.metadata):
            raise ValueError("Cohort source extension requires schema 4")
        if record.split is None:
            raise ValueError("source has no split")
        if any(image.path not in actual for image in record.images):
            raise ValueError("source image is not a pinned package artifact")
    # Rebuild the graph once from the portable images. Match by ID since
    # grouping sorts records and replaces any metadata provided by the package.
    verified_sources = group_and_split(sources, image_root=output)
    for verified in verified_sources:
        record = by_id[verified.id]
        image_info = verified.metadata["image_integrity"]
        if record.metadata.get("split_group") != verified.metadata["split_group"]:
            raise ValueError("Portable source group differs from recomputed graph")
        _validate_source_annotations(record, portable=True, image_info=image_info)
        if schema_version in {2, 3, 4, 5} and record.metadata.get("image_integrity") != image_info:
            raise ValueError(f"decoded pixel integrity mismatch: {record.id}")
        if claim_mode:
            _validate_claim_source(record, manifest["metadata"], package_root=output)
        provenance = _image_provenance(record)
        if provenance is not None:
            for image, item, info in zip(record.images, provenance, image_info, strict=True):
                if item["conversion"] == "webp_to_png":
                    expected_path = f"source_images/{item['original_sha256']}.webp"
                    if info["format"] != "PNG":
                        raise ValueError(f"WebP conversion did not deliver PNG: {record.id}")
                else:
                    expected_path = image.path
                    if item["original_format"] != info["format"]:
                        raise ValueError(f"original image format mismatch: {record.id}")
                if item["original_path"] != expected_path:
                    raise ValueError(f"nonportable original image provenance path: {record.id}")
                original = _contained(output, item["original_path"])
                if _sha(original) != item["original_sha256"]:
                    raise ValueError(f"original image provenance checksum mismatch: {record.id}")
    if not source_mode:
        flags = {"human_reviewed": False, "synthetic_answers": True, "automatically_evaluated": True}
        if any(manifest["metadata"].get(k) is not value for k, value in flags.items()):
            raise ValueError("QA package has inconsistent construction/evaluation claims")
    if source_mode:
        from .source_recipes import source_audit_rows, validate_source_sample

        meta = manifest["metadata"]
        if (meta.get("source_audit_schema_version") != SOURCE_AUDIT_SCHEMA_VERSION or
                "audit.jsonl" not in artifacts):
            raise ValueError("source reference package requires its versioned derivation audit")
        if ("task.json" in artifacts or "audit_schema_version" in meta or "model_provenance" in meta):
            raise ValueError("source reference package cannot contain AI task/audit provenance")
        expected_flags = {"question_origin": "fixed_template", "answer_origin": "source_label_mapping",
                          "model_evaluation": "not_run", "human_reviewed": False,
                          "source_annotations_human_provided": True, "synthetic_answers": False,
                          "automatically_evaluated": False}
        if any(type(meta.get(key)) is not type(value) or meta.get(key) != value
               for key, value in expected_flags.items()):
            raise ValueError("source reference package has inconsistent construction/evaluation claims")
        for sample in accepted:
            record = by_id.get(sample.evidence_id)
            if record is None:
                raise ValueError(f"unknown source reference evidence: {sample.evidence_id}")
            validate_source_sample(sample, record)
        audit = _read_jsonl(output / "audit.jsonl")
        expected_audit = source_audit_rows(accepted, {record.id: record for record in verified_sources})
        if audit != expected_audit:
            raise ValueError("source reference derivation audit mismatch")
    elif claim_mode:
        meta = manifest["metadata"]
        if (meta.get("claim_audit_schema_version") != CLAIM_AUDIT_SCHEMA_VERSION or
                "audit_schema_version" in meta or "source_audit_schema_version" in meta):
            raise ValueError("missing or unsupported claim audit schema version")
        if not {"task.json", "audit.jsonl"}.issubset(artifacts):
            raise ValueError("claim package requires task.json and audit.jsonl")
        task = TaskSpec.model_validate(json.loads((output / "task.json").read_text()), strict=True).model_dump(
            mode="json", exclude_unset=True)
        if task != meta.get("task"):
            raise ValueError("task artifact differs from effective claim task metadata")
        audit = _read_jsonl(output / "audit.jsonl")
        expected_audit = _claim_audit_rows(accepted, {record.id: record for record in verified_sources}, meta, audit, package_root=output)
        if audit != expected_audit:
            raise ValueError("claim audit provenance or content mismatch")
    elif schema_version == 2:
        if manifest["metadata"].get("audit_schema_version") != AUDIT_SCHEMA_VERSION:
            raise ValueError("missing or unsupported audit schema version")
        if not {"task.json", "audit.jsonl"}.issubset(artifacts):
            raise ValueError("audited package requires task.json and audit.jsonl")
        task = TaskSpec.model_validate(json.loads((output / "task.json").read_text()), strict=True).model_dump(
            mode="json", exclude_unset=True)
        if task != manifest["metadata"].get("task"):
            raise ValueError("task artifact differs from effective task metadata")
        audit = _read_jsonl(output / "audit.jsonl")
        if pairing_mode is None and any("case_linkage_sha256" in row for row in audit):
            raise ValueError("case audit requires an explicit PMC pairing mode")
        expected_audit = _audit_rows(accepted, {record.id: record for record in verified_sources},
                                    manifest["metadata"], audit)
        if audit != expected_audit:
            raise ValueError("audit provenance or content mismatch")
    elif "audit.jsonl" in artifacts or "task.json" in artifacts or "audit_schema_version" in manifest["metadata"]:
        raise ValueError("audited artifacts require dataset schema version 2")
    info = json.loads((output / "dataset_info.json").read_text(encoding="utf-8"))
    if not isinstance(info, dict) or info.keys() != {f"medical_vqa_{split}" for split in SPLITS}:
        raise ValueError("Unexpected LLaMA-Factory registration set")
    counts = {}
    for split in SPLITS:
        samples = sorted((item for item in accepted if item.split == split), key=lambda item: item.id)
        trl = _read_jsonl(output / "trl" / f"{split}.jsonl")
        factory = _read_jsonl(output / "llamafactory" / f"{split}.jsonl")
        counts[split] = len(samples)
        if len(trl) != len(samples) or len(factory) != len(samples):
            raise ValueError(f"split count mismatch: {split}")
        registration = info[f"medical_vqa_{split}"]
        if registration != {
            "file_name": f"llamafactory/{split}.jsonl", "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
            "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"},
        }:
            raise ValueError(f"invalid LLaMA-Factory registration: {split}")
        for sample, trl_row, lf_row in zip(samples, trl, factory, strict=True):
            record = by_id.get(sample.evidence_id)
            if record is None or record.split != sample.split or (not source_mode and not sample.judgment.accepted):
                raise ValueError(f"invalid accepted provenance: {sample.id}")
            if claim_mode:
                _validate_claim_sample(sample, record, manifest["metadata"], package_root=output)
            elif [i.model_dump() for i in sample.images] != [i.model_dump() for i in record.images]:
                raise ValueError(f"image order/provenance mismatch: {sample.id}")
            if not source_mode and not claim_mode:
                reason = validate_qa(record, sample.qa)
                if reason:
                    raise ValueError(f"invalid accepted QA: {reason}")
            paths = [image.path for image in sample.images]
            expected_prompt = [{"role": "user", "content": [*[{"type": "image"} for _ in paths], {"type": "text", "text": sample.qa.question}]}]
            expected_completion = [{"role": "assistant", "content": [{"type": "text", "text": sample.qa.answer}]}]
            if trl_row != {"prompt": expected_prompt, "completion": expected_completion, "images": paths}:
                raise ValueError(f"TRL schema/content mismatch: {sample.id}")
            expected_lf = {"conversations": [{"from": "human", "value": "<image>" * len(paths) + sample.qa.question},
                                             {"from": "gpt", "value": sample.qa.answer}], "images": paths}
            if lf_row != expected_lf:
                raise ValueError(f"LLaMA-Factory schema/content mismatch: {sample.id}")
        if samples:
            dataset = _trl_from_rows(output, trl)
            if len(dataset) != len(samples):
                raise ValueError("TRL loader row count mismatch")
            for index, sample in enumerate(samples):
                images = dataset[index]["images"]
                if len(images) != len(sample.images):
                    raise ValueError("TRL loader image count mismatch")
                for image in images:
                    image.load()
            from datasets import Dataset
            loaded_lf = Dataset.from_list(factory)
            if len(loaded_lf) != len(samples):
                raise ValueError("LLaMA-Factory JSON loader row count mismatch")
    _check_counts(manifest.get("counts"), counts, "manifest")
    verify_collection_groups(verified_sources, accepted, manifest["metadata"])
    if counts.keys() != manifest["counts"].keys():
        raise ValueError("manifest count mismatch")
    meta = manifest["metadata"]
    if "export_format" in meta:
        declared_format = _validate_export_format(meta["export_format"])
        if declared_format == "parquet-tuned-v1":
            import pyarrow.parquet as pq

            split_plans = []
            expected_parquet: set[str] = set()
            for split in SPLITS:
                samples = sorted((item for item in accepted if item.split == split), key=lambda item: item.id)
                rel = f"parquet/{split}.parquet"
                if not samples:
                    if rel in artifacts:
                        raise ValueError(f"unexpected empty parquet shard: {rel}")
                    continue
                expected_parquet.add(rel)
                if rel not in artifacts:
                    raise ValueError(f"missing parquet-tuned-v1 shard: {rel}")
                split_plans.append((split, samples, rel))
            unexpected_parquet = sorted({rel for rel in artifacts if rel.startswith("parquet/")} - expected_parquet)
            if unexpected_parquet:
                raise ValueError(f"unexpected parquet artifacts: {unexpected_parquet}")
            for split, samples, rel in split_plans:
                table = pq.read_table(actual[rel])
                if table.num_rows != len(samples):
                    raise ValueError(f"parquet row count mismatch: {split}")
                if table["id"].to_pylist() != [sample.id for sample in samples]:
                    raise ValueError(f"parquet row order/id mismatch: {split}")
                if any(value != split for value in table["split"].to_pylist()):
                    raise ValueError(f"parquet split value mismatch: {split}")
                pq_questions = table["question"].to_pylist()
                pq_answers = table["answer"].to_pylist()
                pq_prompts = table["prompt"].to_pylist()
                pq_completions = table["completion"].to_pylist()
                pq_images = table["images"].to_pylist()
                for sample, q_val, a_val, p_val, c_val, row_imgs in zip(
                    samples, pq_questions, pq_answers, pq_prompts, pq_completions, pq_images, strict=True
                ):
                    paths = [image_ref.path for image_ref in sample.images]
                    expected_prompt = json.dumps(
                        [{"role": "user", "content": [*[{"type": "image"} for _ in paths],
                                                      {"type": "text", "text": sample.qa.question}]}],
                        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                    )
                    expected_completion = json.dumps(
                        [{"role": "assistant", "content": [{"type": "text", "text": sample.qa.answer}]}],
                        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                    )
                    if (q_val != sample.qa.question or a_val != sample.qa.answer
                            or p_val != expected_prompt or c_val != expected_completion):
                        raise ValueError(f"parquet text/message mismatch: {sample.id}")
                    if len(row_imgs) != len(sample.images):
                        raise ValueError(f"parquet image count mismatch: {sample.id}")
                    for image_ref, item in zip(sample.images, row_imgs, strict=True):
                        expected_bytes = _contained(output, image_ref.path).read_bytes()
                        if item["path"] != image_ref.path or item["bytes"] != expected_bytes:
                            raise ValueError(f"parquet inline image mismatch: {sample.id}")
        elif any(rel.startswith("parquet/") for rel in artifacts):
            raise ValueError("parquet shards require export_format='parquet-tuned-v1'")
    elif any(rel.startswith("parquet/") for rel in artifacts):
        raise ValueError("parquet shards require export_format='parquet-tuned-v1'")
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    if (not isinstance(report, dict) or _canonical_sha(report.get("metadata")) != _canonical_sha(meta)
            or report.get("counts") != counts):
        raise ValueError("report metadata differs from manifest")
    _check_counts(report["counts"], counts, "report")
    unique_images = len({image.sha256 for record in sources for image in record.images})
    _check_counts(report, {"sources": len(sources), "images": unique_images}, "report source/image")
    if claim_mode:
        image_counts = {"bundled_images": unique_images,
                        "training_unique_images": len({image.sha256 for sample in accepted for image in sample.images}),
                        "training_image_references": sum(len(sample.images) for sample in accepted)}
        _check_counts(report, image_counts, "claim report source/training image")
    target = meta.get("target_count")
    if type(target) is not int or target < 1:
        raise ValueError("invalid target count")
    expected = {"target_count": target, "accepted_count": len(accepted), "shortfall": max(0, target - len(accepted))}
    _check_counts(meta, expected, "metadata")
    expected_complete = counts["train"] > 0 and len(accepted) >= target
    if manifest["status"] not in {"partial", "complete"} or (manifest["status"] == "complete" and not expected_complete):
        raise ValueError("invalid dataset completion status")
    if meta.get("status") != manifest["status"]:
        raise ValueError("metadata status mismatch")
    return {"valid": True, "status": manifest["status"], "counts": counts,
            "schema_version": schema_version, "audit_verified": schema_version in {2, 3, 4, 5},
            "images_loaded": sum(len(s.images) for s in accepted)}
