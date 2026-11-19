"""Explicit evaluation-only document identities, independent of image encoding.

These keys identify public source documents, never patients or clinical truth.
Legacy image-only manifests do not opt into this versioned extension.
"""
from __future__ import annotations

import re

from .models import EvidenceRecord

SOURCE_DOCUMENTS_VERSION = "source-documents-1"
_PMCID = re.compile(r"PMC[1-9][0-9]*", re.ASCII)
_PMC_SOURCE_ID = re.compile(
    r"(PMC[1-9][0-9]*)(?:\.[1-9][0-9]*)?(?::[^\s:]+(?::[^\s:]+)*)?", re.ASCII
)


def benchmark_source_documents(manifest: dict) -> list[dict]:
    """Strictly validate and canonicalize the optional document extension.

    Canonical PMC accessions omit article versions and figure/case suffixes.
    Unknown extension versions and ambiguous entry shapes fail closed.
    """
    if not isinstance(manifest, dict):
        raise ValueError("benchmark identity manifest must be an object")
    present = "source_documents" in manifest
    versioned = "source_documents_version" in manifest
    if not present and not versioned:
        return []
    if (not present or not versioned
            or manifest["source_documents_version"] != SOURCE_DOCUMENTS_VERSION):
        raise ValueError("Unsupported or missing benchmark source_documents_version")
    if manifest.get("purpose") != "evaluation_only":
        raise ValueError("Benchmark source_documents require evaluation_only purpose")
    rows = manifest["source_documents"]
    if not isinstance(rows, list):
        raise ValueError("benchmark source_documents must be a list")
    identities = set()
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"source", "source_id"}
                or row["source"] != "pmc" or not isinstance(row["source_id"], str)
                or not _PMCID.fullmatch(row["source_id"])):
            raise ValueError("Invalid benchmark source document; expected canonical pmc/PMCID")
        identities.add(row["source_id"])
    return [{"source": "pmc", "source_id": value} for value in sorted(identities)]


def record_pmc_documents(record: EvidenceRecord) -> set[str]:
    """Read explicit canonical public identities, with a PMC-connector fallback.

    Cross-connector matching only uses global_document_keys. Source-local IDs in
    another repository must not accidentally become PMC accessions. For native
    PMC records, source_id, metadata.pmcid and group_id are explicit identities:
    retain every valid identity conservatively rather than let inconsistent
    metadata hide an otherwise matching document.
    """
    result = set()
    keys = record.metadata.get("global_document_keys", [])
    if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
        raise ValueError("Invalid source global_document_keys for benchmark document exclusion")
    for key in keys:
        if key.startswith("pmcid:"):
            value = key.removeprefix("pmcid:")
            if not _PMCID.fullmatch(value):
                raise ValueError("Invalid canonical PMC global document key")
            result.add(value)
    if record.source == "pmc":
        match = _PMC_SOURCE_ID.fullmatch(record.source_id)
        if not match:
            raise ValueError("Unrecognized PMC source_id for benchmark document exclusion")
        result.add(match[1])
        if "pmcid" in record.metadata:
            value = record.metadata["pmcid"]
            if not isinstance(value, str) or not _PMCID.fullmatch(value):
                raise ValueError("Invalid PMC metadata document identity")
            result.add(value)
        if record.group_id.startswith("pmc:"):
            value = record.group_id.removeprefix("pmc:")
            if not _PMCID.fullmatch(value):
                raise ValueError("Invalid PMC source group document identity")
            result.add(value)
    return result
