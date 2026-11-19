"""Freeze publication groups and preflight original PMC evidence for a small trial.

MultiCaRe is a discovery index here. Its labels, captions, case IDs and license
strings never supply medical truth, global patient identities or image rights.
This module does not fetch images or invoke a model.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from urllib.parse import unquote, urlencode, urlsplit

from .attribution import extract_jats_attribution
from .benchmark_documents import benchmark_source_documents
from .bone_source_audit import AUDIT_VERSION, BONE_TERMS, MULTICARE_MD5
from .case_evidence import (SINGLE_MODALITY_CASE_LINKAGE_VERSION, _NONHUMAN_CASE,
    figure_modality, inspect_single_case)
from .network import FetchError
from .quality import exclude_benchmark_groups
from .sources import PMC_BUCKET, _pmc_get, _pmc_url, _text, _xml, canonical_document_keys, normalize_license
from .storage import digest, read_json

VERSION = "bone-original-source-trial-1"
CONTINUATION_VERSION = "bone-original-source-trial-2"
PREFLIGHT_VERSION = "bone-original-pmc-preflight-1"
_PMCID = re.compile(r"PMC[1-9][0-9]*", re.ASCII)
_RADIOLOGY = {"x_ray", "ct", "mri"}
_BONE_LOCATION = re.compile(
    r"\b(?:bone|osseous|intraosseous|sternum|sternal|ribs?|scaphoid|patella\w*|clavic\w*|"
    r"scapul\w*|femur|femoral|tibia\w*|humer\w*|radius|radial|ulna\w*|fibula\w*|"
    r"calcane\w*|talus|talar|metacarp\w*|metatars\w*|vertebr\w*|spinal|spine|"
    r"mandib\w*|maxill\w*|acetabul\w*|ilium|iliac|pelvi\w*|sacrum|sacral|"
    r"carpal|carpus|phalan\w*|skull|calvar\w*|cranial)\b", re.I,
)
_EXPLICIT_NONBONE_TITLE = re.compile(r"\b(?:extra[ -]?(?:osseous|skeletal)|soft[ -]+tissue)\b", re.I)
_POSTTREATMENT_TITLE = re.compile(r"\bpost[ -]?(?:radiotherap\w*|treatment|operativ\w*|surg\w*|resection|chemotherap\w*)\b", re.I)
_HINT_FIELDS = ("cc_by_radiology_present", "no_explicit_nonbone_title", "no_posttreatment_title",
    "bone_location_title_term", "bone_task_title_term", "index_single_case_hint",
    "radiology_modality_label_count", "cc_by_main_image_count_capped_four", "radiology_main_image_count_capped_four")


def _hashes(path: Path) -> dict:
    sha, md5, size = hashlib.sha256(), hashlib.md5(), 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            sha.update(chunk); md5.update(chunk); size += len(chunk)
    return {"sha256": sha.hexdigest(), "md5": md5.hexdigest(), "bytes": size}


def _bound_path(root: Path, name: str) -> Path:
    relative = PurePosixPath(name)
    if relative.is_absolute() or any(p in {".", ".."} for p in relative.parts) or "\\" in name:
        raise ValueError("Source audit artifact path is invalid")
    result = root.joinpath(*relative.parts)
    if any(p.is_symlink() for p in (result, *result.parents) if p != root.parent):
        raise ValueError("Source audit input must not contain symlinks")
    if not result.is_file() or not result.resolve().is_relative_to(root):
        raise ValueError("Source audit artifact is missing or outside its run")
    return result


def _self_digest(value: dict, key: str) -> None:
    if value.get(key) != digest({k: v for k, v in value.items() if k != key}):
        raise ValueError("Source audit self-digest differs")


def _source_index(audit_root: Path) -> tuple[list[dict], dict, dict]:
    """Verify the immutable audit and all raw/source artifacts before selection."""
    audit_root = Path(audit_root).resolve(strict=True)
    manifest = read_json(audit_root / "manifest.json")
    _self_digest(manifest, "manifest_sha256")
    if manifest.get("audit_version") != AUDIT_VERSION or manifest.get("status") != "complete":
        raise ValueError("Trial discovery requires a complete supported source audit")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("Source audit lacks artifact bindings")
    for name, expected in artifacts.items():
        if _hashes(_bound_path(audit_root, name)) != expected:
            raise ValueError("Source audit artifact differs: " + name)
    for required in ("report.json", "invocation.json", "candidate-reservations.json", "multicare/cases.jsonl"):
        if required not in artifacts:
            raise ValueError("Source audit lacks required bound inputs")
    invocation = read_json(audit_root / "invocation.json")
    _self_digest(invocation, "fingerprint")
    if invocation["fingerprint"] != manifest.get("config_fingerprint"):
        raise ValueError("Source audit invocation binding differs")
    report = read_json(audit_root / "report.json")
    if report.get("config_fingerprint") != invocation["fingerprint"] or report.get("status") != "complete":
        raise ValueError("Source audit report binding differs")
    sources = [s for s in report.get("sources", []) if s.get("source") == "multicare"]
    if len(sources) != 1 or sources[0].get("execution_status") != "complete":
        raise ValueError("Trial discovery requires a complete MultiCaRe source index")
    source = sources[0]
    receipts = source.get("source_receipts", [])
    for name, md5 in MULTICARE_MD5.items():
        url = f"https://zenodo.org/records/20416562/files/{name}?download=1"
        matching = [row for row in receipts if row.get("url") == url]
        if len(matching) != 1:
            raise ValueError("MultiCaRe raw source receipt is missing or duplicated")
        receipt = matching[0]
        expected = {key: receipt.get(key) for key in ("bytes", "sha256", "md5")}
        if expected != artifacts.get(receipt.get("path")) or expected["md5"] != md5:
            raise ValueError("MultiCaRe fixed raw source identity differs")
    reservations = read_json(audit_root / "candidate-reservations.json")
    _self_digest(reservations, "reservation_sha256")
    for name, sha in reservations.get("input_file_sha256", {}).items():
        if _hashes(Path(name))["sha256"] != sha:
            raise ValueError("Previously used development source binding differs")
    rows, seen = [], set()
    for line in (audit_root / "multicare/cases.jsonl").read_text().splitlines():
        if not line:
            continue
        row = json.loads(line)
        pmcid, key = row.get("document_id"), row.get("source_case_id")
        if (not isinstance(pmcid, str) or not _PMCID.fullmatch(pmcid) or not isinstance(key, str)
                or not re.fullmatch(re.escape(pmcid) + r"_[0-9]+", key) or key in seen
                or row.get("case_key") != "multicare:20416562:" + key
                or row.get("global_patient_identity") is not None or row.get("generation_ready") is not False):
            raise ValueError("MultiCaRe candidate identity or unvalidated status differs")
        original, metadata = row.get("original_case", {}), row.get("article_metadata", {})
        if (original.get("case_id") != key or original.get("article_id") != pmcid
                or metadata.get("article_id") != pmcid
                or metadata.get("original_article_metadata", {}).get("pmcid") != pmcid):
            raise ValueError("MultiCaRe candidate original source relation differs")
        for image in row.get("images", []):
            caption, relation = image.get("original_caption_row", {}), image.get("original_case_image", {})
            if (caption.get("patient_id") != key or relation.get("case_id") != key
                    or relation.get("article_id") != pmcid
                    or caption.get("main_image") != relation.get("image_id")
                    or image.get("medical_reference_validated") is not False):
                raise ValueError("MultiCaRe candidate image relation differs")
        seen.add(key); rows.append(row)
    if (len(rows) != source.get("candidate_cases")
            or len({r["document_id"] for r in rows}) != source.get("candidate_documents")):
        raise ValueError("MultiCaRe candidate counts differ from audit")
    return rows, reservations, {"audit_root": str(audit_root),
        "audit_manifest_sha256": _hashes(audit_root / "manifest.json")["sha256"],
        "candidate_index_sha256": artifacts["multicare/cases.jsonl"]["sha256"],
        "candidate_reservations_sha256": artifacts["candidate-reservations.json"]["sha256"],
        "raw_source_receipts": receipts}


def _publish(path: Path, payload: dict) -> None:
    data = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if path.is_symlink():
        raise ValueError("Frozen source selection must not be a symlink")
    if path.exists():
        if path.is_file() and path.read_bytes() == data:
            return
        raise ValueError("Source selection already frozen with different inputs")
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=".source-selection-", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != data:
                raise ValueError("Source selection changed during publication") from None
    finally:
        Path(name).unlink(missing_ok=True)


def _hint_priority(rows: list[dict]) -> tuple:
    radiology, by_radiology, labels = set(), set(), set()
    for row in rows:
        for image in row["images"]:
            caption = image["original_caption_row"]
            label = caption.get("image_subtype")
            if label in _RADIOLOGY:
                radiology.add(caption["main_image"]); labels.add(label)
                if caption.get("license", "").strip().casefold() == "cc by":
                    by_radiology.add(caption["main_image"])
    title = rows[0]["article_metadata"].get("title") or ""
    single = rows[0]["article_metadata"]["original_article_metadata"].get("case_amount") == 1
    # Hints rank discovery only. Negation, differential diagnoses and auto labels
    # cannot make a candidate a positive medical reference.
    return (bool(by_radiology), not bool(_EXPLICIT_NONBONE_TITLE.search(title)),
            not bool(_POSTTREATMENT_TITLE.search(title)), bool(_BONE_LOCATION.search(title)),
            bool(BONE_TERMS.search(title)), single,
            len(labels), min(len(by_radiology), 4), min(len(radiology), 4))


def freeze_trial_candidates(audit_root: Path, output_path: Path, *, benchmark_manifest: Path,
                            max_documents: int = 60, seed: int = 42,
                            continue_from: Path | None = None) -> dict:
    """Freeze all index document groups, then select bounded train candidates.

    The index is only a retrieval hint. Holdout assignment never sees original
    JATS eligibility, image bytes, generated answers or model outcomes.
    """
    if type(max_documents) is not int or not 0 < max_documents <= 60 or type(seed) is not int:
        raise ValueError("Trial selection requires 1–60 documents and an integer seed")
    if Path(output_path).resolve().is_relative_to(Path(audit_root).resolve(strict=True)):
        raise ValueError("Frozen trial output must be outside the immutable source audit")
    if continue_from is not None:
        from .bone_trial_continuation import freeze_continuation_candidates
        return freeze_continuation_candidates(audit_root, output_path,
            benchmark_manifest=benchmark_manifest, max_documents=max_documents,
            seed=seed, parent_trial_run=continue_from)
    rows, reservations, binding = _source_index(audit_root)
    benchmark_path = Path(benchmark_manifest).resolve(strict=True)
    benchmark = read_json(benchmark_path)
    exclude_benchmark_groups([], benchmark)  # full byte/pixel/raw/document schema validation
    benchmark_pmcs = {row["source_id"] for row in benchmark_source_documents(benchmark)}
    development = set()
    for key in reservations.get("development_document_exclusions", []):
        if not isinstance(key, str) or not key.startswith("pmcid:") or not _PMCID.fullmatch(key[6:]):
            raise ValueError("Previously used development document identity is invalid")
        development.add(key[6:])
    by_document = defaultdict(list)
    for row in rows:
        by_document[row["document_id"]].append(row)
    # Equal DOI joins are conservative source-document copies, not patient joins.
    parent = {key: key for key in by_document}
    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]; key = parent[key]
        return key
    doi_owner = {}
    for pmcid in sorted(by_document):
        for row in by_document[pmcid]:
            doi = row["article_metadata"]["original_article_metadata"].get("doi")
            for key in canonical_document_keys(doi):
                if key.startswith("doi:"):
                    if key in doi_owner:
                        a, b = find(pmcid), find(doi_owner[key]); parent[max(a, b)] = min(a, b)
                    doi_owner[key] = pmcid
    groups = defaultdict(list)
    for pmcid in sorted(by_document): groups[find(pmcid)].append(pmcid)
    group_keys = {root: digest({"document_ids": documents}) for root, documents in groups.items()}
    excluded = set()
    for root, documents in groups.items():
        if set(documents) & (development | benchmark_pmcs): excluded.add(root)
    ordered = sorted((root for root in groups if root not in excluded),
                     key=lambda root: digest({"seed": seed, "group": group_keys[root]}))
    exact = [len(ordered) * r for r in (0.8, 0.1, 0.1)]
    sizes = [int(v) for v in exact]
    for index in sorted(range(3), key=lambda i: (-(exact[i] - sizes[i]), i))[:len(ordered) - sum(sizes)]:
        sizes[index] += 1
    partitions, cursor = {}, 0
    for split, size in zip(("train", "validation", "test"), sizes, strict=True):
        for root in ordered[cursor:cursor + size]: partitions[root] = split
        cursor += size
    assignments = []
    for root, documents in sorted(groups.items()):
        reasons = []
        if set(documents) & development: reasons.append("previous_development_document")
        if set(documents) & benchmark_pmcs: reasons.append("evaluation_only_document")
        for pmcid in documents:
            cases = sorted(by_document[pmcid], key=lambda row: row["source_case_id"])
            document_keys = canonical_document_keys(pmcid, *[row["article_metadata"]["original_article_metadata"].get("doi") for row in cases])
            assignments.append({"pmcid": pmcid, "group_key": group_keys[root],
                "partition": partitions.get(root, "excluded"), "exclusion_reasons": reasons,
                "document_keys": document_keys,
                "source_case_ids": [row["source_case_id"] for row in cases],
                "index_hint_priority": list(_hint_priority(cases)),
                "global_patient_id": None, "generation_ready": False})
    eligible = [row for row in assignments if row["partition"] == "train" and any(
        i["original_caption_row"].get("image_subtype") in _RADIOLOGY
        for case in by_document[row["pmcid"]] for i in case["images"])]
    eligible.sort(key=lambda row: (tuple(-int(v) for v in row["index_hint_priority"]),
        digest({"seed": seed, "selection": row["pmcid"]})))
    selected = [row["pmcid"] for row in eligible[:max_documents]]
    development_keys = {"pmcid:" + value for value in development}
    for name in reservations.get("input_file_sha256", {}):
        if Path(name).name != "sources.jsonl":
            continue
        for line in Path(name).read_text().splitlines():
            if not line:
                continue
            record = json.loads(line)
            metadata = record.get("metadata", {})
            if record.get("source") == "pmc":
                development_keys.update(canonical_document_keys(metadata.get("pmcid"), metadata.get("doi")))
                for value in metadata.get("global_document_keys", []):
                    development_keys.update(canonical_document_keys(value.removeprefix("doi:") if value.startswith("doi:") else value.removeprefix("pmcid:")))
    payload = {"version": VERSION, "purpose": "frozen_source_discovery_and_document_holdouts",
        "source_binding": binding, "benchmark_manifest": str(benchmark_path),
        "benchmark_manifest_sha256": _hashes(benchmark_path)["sha256"],
        "seed": seed, "max_documents": max_documents, "partition_ratios": [0.8, 0.1, 0.1],
        "ranking_policy": {"version": "bone-title-context-priority-2", "priority_fields": list(_HINT_FIELDS),
            "bone_location_pattern": _BONE_LOCATION.pattern, "explicit_nonbone_pattern": _EXPLICIT_NONBONE_TITLE.pattern,
            "posttreatment_pattern": _POSTTREATMENT_TITLE.pattern,
            "meaning": "Lexical retrieval priority only; does not classify medical origin, treatment phase, labels or truth, and cannot override source gates."},
        "assignments": assignments, "selected_train_pmcids": selected,
        "counts": {"candidate_cases": len(rows), "candidate_documents": len(assignments),
            "document_groups": len(groups), "partition_groups": dict(Counter(partitions.values())),
            "partition_documents": dict(Counter(row["partition"] for row in assignments)),
            "selected_train_documents": len(selected), "reliable_patients": None, "examinations": None},
        "previous_development_document_exclusions": sorted(development),
        "previous_development_global_document_keys": sorted(development_keys),
        "benchmark_document_exclusions": sorted(benchmark_pmcs),
        "image_identity_exclusion_required_after_download": True,
        "isolation_granularity": "document plus identical declared DOI; global patient identity unavailable",
        "clinical_test_set_ready": False, "medical_reference_validated": False,
        "model_calls": 0, "network_requests": 0, "images_downloaded": 0,
        "limitations": ["Index terms, labels, caption license strings and case IDs are retrieval hints only.",
            "Frozen document holdouts do not establish patient-independent or clinically validated testing.",
            "Every image and derived sample must inherit its connected document assignment; never reassign by outcomes.",
            "Production must recheck original JATS permissions, single-case linkage, cohort/phase evidence and image identities.",
            "Cases without indexed radiology images are not disease negatives; they remain unselected candidates."]}
    payload["selection_sha256"] = digest(payload)
    _publish(Path(output_path), payload)
    return payload


def verify_trial_candidates(selection_path: Path, *, audit_root: Path | None = None,
                            benchmark_manifest: Path | None = None) -> dict:
    """Recompute a frozen selection from bound inputs without rewriting it."""
    selection_path = Path(selection_path)
    if selection_path.is_symlink():
        raise ValueError("Frozen source selection must not be a symlink")
    payload = read_json(selection_path)
    _self_digest(payload, "selection_sha256")
    if payload.get("version") not in {VERSION, CONTINUATION_VERSION}:
        raise ValueError("Unsupported frozen source selection version")
    bound_root = Path(payload["source_binding"]["audit_root"]).resolve(strict=True)
    bound_benchmark = Path(payload["benchmark_manifest"]).resolve(strict=True)
    if audit_root is not None and Path(audit_root).resolve(strict=True) != bound_root:
        raise ValueError("Frozen source audit input changed")
    if benchmark_manifest is not None and Path(benchmark_manifest).resolve(strict=True) != bound_benchmark:
        raise ValueError("Frozen benchmark input changed")
    return freeze_trial_candidates(bound_root, selection_path, benchmark_manifest=bound_benchmark,
        max_documents=payload["max_documents"], seed=payload["seed"],
        continue_from=Path(payload["continuation"]["parent_trial_run"])
            if payload["version"] == CONTINUATION_VERSION else None)


def original_document_partition_issue(preflight: dict, selection: dict) -> dict | None:
    """Reject original DOI discoveries connecting a candidate to reserved data.

    This is an additional conservative barrier. Missing source DOI/patient keys
    cannot establish independence and are not fabricated from case IDs.
    """
    pmcid = preflight.get("pmcid")
    assignments = {row["pmcid"]: row for row in selection["assignments"]}
    assignment = assignments.get(pmcid)
    if assignment is None or assignment["partition"] != "train" or pmcid not in selection["selected_train_pmcids"]:
        return {"reason": "original_document_not_frozen_train_candidate", "pmcid": pmcid}
    identifiers = canonical_document_keys(pmcid, preflight.get("metadata", {}).get("doi"),
        *[row.get("text") for row in preflight.get("original_attribution", {}).get("dois", [])])
    original_keys = set(identifiers)
    development = original_keys & set(selection.get("previous_development_global_document_keys", []))
    if development:
        return {"reason": "original_document_connects_previous_development", "matched_keys": sorted(development)}
    previous_trial = original_keys & set(selection.get("previous_trial_global_document_keys", []))
    if previous_trial:
        return {"reason": "original_document_connects_previous_trial", "matched_keys": sorted(previous_trial)}
    reserved = []
    for row in selection["assignments"]:
        if row["partition"] == "train":
            continue
        matched = original_keys & set(row.get("document_keys", []))
        if matched:
            reserved.append({"pmcid": row["pmcid"], "partition": row["partition"], "matched_keys": sorted(matched)})
    if reserved:
        return {"reason": "original_document_connects_reserved_or_excluded_group", "matches": reserved}
    return None


def preflight_pmc_document(pmcid: str, fetcher, *, allowed_licenses: list[str] | tuple[str, ...],
                           output_root: Path | None = None) -> dict:
    """Fetch latest original cloud metadata/JATS; never request image bytes.

    ``fetcher`` follows the existing public-source .get/.json contract; the caller
    owns a single durable HTTP/byte budget shared with subsequent image collection.
    Budget exceptions propagate; structural/permission rejection is a normal row.
    """
    if not isinstance(pmcid, str) or not _PMCID.fullmatch(pmcid):
        raise ValueError("Expected one canonical PMC document ID")
    allowed = {normalize_license(value) for value in allowed_licenses}
    if not allowed or any(not re.fullmatch(r"cc-(?:by|by-nc|by-sa|by-nc-sa)-[1-9]\.[0-9]|cc0-1\.0", x) for x in allowed):
        raise ValueError("Original-source preflight requires explicit versioned CC licenses")
    result = {"version": PREFLIGHT_VERSION, "pmcid": pmcid, "status": "rejected", "reasons": [],
        "case_linkage_version": SINGLE_MODALITY_CASE_LINKAGE_VERSION,
        "image_downloads": 0, "model_calls": 0, "medical_reference_validated": False,
        "clinical_test_set_ready": False}
    def reject(reason, detail=""):
        result["reasons"].append({"reason": reason, "detail": detail})
        return result
    listing_url = PMC_BUCKET + "/?" + urlencode({"list-type": "2", "prefix": pmcid + ".", "delimiter": "/", "max-keys": 20})
    listing = _xml(fetcher.get(listing_url, max_bytes=1_000_000))
    if any((n.text or "").strip().lower() == "true" for n in listing.findall(".//{*}IsTruncated")):
        return reject("truncated_article_versions", "Latest cloud version cannot be established from a truncated listing")
    prefixes = [n.text for n in listing.findall(".//{*}CommonPrefixes/{*}Prefix")
                if n.text and re.fullmatch(re.escape(pmcid) + r"\.[1-9][0-9]*/", n.text)]
    if not prefixes: return reject("no_cloud_version")
    prefix = max(prefixes, key=lambda value: int(value.split(".")[-1].rstrip("/")))
    result["prefix"] = prefix
    metadata_url = PMC_BUCKET + "/metadata/" + prefix.rstrip("/") + ".json"
    metadata = fetcher.json(metadata_url, max_bytes=1_000_000)
    if not isinstance(metadata, dict) or str(metadata.get("pmcid", pmcid)) != pmcid:
        raise FetchError("Original PMC metadata identifier differs")
    result.update(metadata_url=metadata_url, metadata=metadata, metadata_sha256=digest(metadata))
    if str(metadata.get("is_retracted", "no")).lower() in {"yes", "true", "1"}:
        return reject("retracted_latest_version")
    category = normalize_license(metadata.get("license_code", ""))
    families = {re.sub(r"-\d+(?:\.\d+)*$", "", value) for value in allowed}
    if category not in allowed | families:
        return reject("cloud_license_not_allowed", category or "unknown")
    xml_url = _pmc_url(metadata.get("xml_url"), prefix)
    raw = _pmc_get(fetcher, xml_url, max_bytes=10_000_000)
    result.update(xml_url=xml_url, original_xml_sha256=hashlib.sha256(raw).hexdigest(), original_xml_bytes=len(raw))
    if output_root is not None:
        destination = Path(output_root) / "documents" / (result["original_xml_sha256"] + ".xml")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_symlink() or (destination.exists() and destination.read_bytes() != raw):
            raise ValueError("Original JATS destination differs")
        if not destination.exists(): destination.write_bytes(raw)
        result["original_xml_path"] = str(destination.resolve())
    article = _xml(raw)
    if article.get("article-type") in {"retraction", "correction", "expression-of-concern"}:
        return reject("excluded_article_type")
    attribution = extract_jats_attribution(raw)
    permissions = set()
    for license_row in attribution["licenses"]:
        values = [item["href"] for item in license_row["hrefs"]] + [item["text"] for item in license_row["paragraphs"] + license_row["references"]]
        for value in values:
            permissions.update(normalize_license(url) for url in re.findall(r"https?://creativecommons\.org/[^\s<>\"']+", value))
    if category in allowed: permissions.add(category)
    result.update(original_attribution=attribution, versioned_licenses=sorted(permissions))
    if not permissions or not permissions <= allowed:
        return reject("original_license_not_allowed", ",".join(sorted(permissions)) or "unknown")
    try:
        document = inspect_single_case(raw, version=SINGLE_MODALITY_CASE_LINKAGE_VERSION)
    except ValueError as exc:
        return reject(getattr(exc, "reason", "invalid_single_case_document"), str(exc))
    if document["pmcid"] != pmcid:
        raise FetchError("Original JATS PMCID differs from its discovery document")
    media = defaultdict(list)
    for value in metadata.get("media_urls", []):
        url = _pmc_url(value, prefix)
        filename = PurePosixPath(unquote(urlsplit(url).path))
        if filename.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            media[filename.stem].append(url)
    referenced = {value for paragraph in document["paragraphs"] for value in paragraph["xrefs"]}
    if referenced - document["figures"].keys():
        return reject("invalid_case_figure_reference")
    figures, omitted = [], []
    by_id = {node.get("id"): node for node in article.findall(".//{*}fig")}
    for identifier in sorted(referenced):
        info, node = document["figures"][identifier], by_id[identifier]
        if _NONHUMAN_CASE.search(info["caption"]):
            omitted.append({"figure_id": identifier, "reason": "nonhuman_case_figure_context"}); continue
        modality = figure_modality(info["caption"])
        if modality is None:
            omitted.append({"figure_id": identifier, "reason": "unsupported_or_ambiguous_whole_figure_modality"}); continue
        if (node.findall(".//{*}permissions") or node.findall(".//{*}license")
                or re.search(r"\b(reproduced|reprinted|adapted|permission|copyright)\b|©", _text(node), re.I)):
            omitted.append({"figure_id": identifier, "reason": "third_party_figure_rights"}); continue
        urls = []
        for href in info["graphic_hrefs"]:
            parts = urlsplit(href)
            if parts.scheme or parts.netloc or "\\" in href or ".." in PurePosixPath(unquote(parts.path)).parts:
                return reject("unsafe_figure_graphic_reference", identifier)
            matches = media.get(PurePosixPath(unquote(parts.path)).stem, [])
            if len(matches) != 1:
                urls = []; break
            if matches[0] not in urls: urls.append(matches[0])
        if not 1 <= len(urls) <= 8:
            omitted.append({"figure_id": identifier, "reason": "missing_or_ambiguous_supported_media"}); continue
        figures.append({"figure_id": identifier, "figure_locator": info["figure_locator"],
            "caption": info["caption"], "caption_modality_hint": modality, "media_urls": urls})
    result.update(single_case_section_locator=document["section_locator"], figures=figures, omitted_figures=omitted,
        source_modalities=sorted({row["caption_modality_hint"] for row in figures}),
        referenced_figure_count=len(referenced), global_patient_id=None,
        supervision_status="unassessed_original_caption_and_body_evidence_only")
    if not figures: return reject("no_supported_referenced_radiology_figures")
    result["status"] = "preflight_passed"
    return result
