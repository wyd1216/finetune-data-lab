"""Versioned diagnosis-only original JATS adaptation. Legacy receipts stay unchanged.

The mechanical changes recognize explicit human patient introductions, additional
single-case headings/types, and preserve original quotation text and locators.
Medical eligibility is still established by the separate source-reference checks.
"""
from __future__ import annotations
import copy
import hashlib
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlencode, urlsplit
from . import case_evidence as legacy
from .case_evidence import (_Reject, _sha, _digest, _tag, _text, _child, _paths,
    _paragraph_text, _narrative_nodes, _FLOATS, _figure_info, _AMBIGUITY,
    _NONHUMAN_CASE, _HUMAN_CASE, _url, _reference_bindings, figure_modality)
from .models import EvidenceRecord
from .network import FetchError
from .storage import digest
from .sources import PMC_BUCKET, _pmc_get, _pmc_url, _xml, normalize_license
from .attribution import extract_jats_attribution
from .case_phase import (_body_scopes, _figure_receipt, CASE_PHASE_VERSION,
                         PHASE_RULES_SHA256_BY_VERSION)
from .figure_gate import inspect_figure_caption, WHOLE_FIGURE_GATE_RULES_SHA256

VERSION = "diagnosis-original-jats-1"
CASE_LINKAGE_VERSION = SINGLE_MODALITY_CASE_LINKAGE_VERSION = VERSION
SECTION_VERSION = "diagnosis-original-jats-2"
_SUPPORTED_VERSIONS = {VERSION, SECTION_VERSION}
_CASE_TITLES = {"case report", "case presentation", "presentation of case",
    "patient and observation", "patient presentation", "clinical presentation",
    "case summary", "patient"}
_ADDITIONAL_CASE_TITLES = {"case description", "clinical case", "patient history"}
_DIAGNOSTIC_SECTION_TITLES = {
    "timeline", "diagnostic assessment", "diagnostic evaluation",
    "histopathological findings", "pathological findings",
}


def _case_sections(body, parents, version):
    """Select one case introduction and its contiguous diagnostic siblings."""
    titles = _CASE_TITLES
    if version == SECTION_VERSION:
        titles = titles | _ADDITIONAL_CASE_TITLES
    sections = [
        node for node in body.iter()
        if _tag(node) == "sec" and _text(_child(node, "title")).casefold().strip(" .:") in titles
    ]
    if len(sections) != 1:
        raise _Reject("ambiguous_case_sections", "Exactly one explicitly titled single-case section is required")
    primary = sections[0]
    selected = [primary]
    if version == SECTION_VERSION:
        siblings = list(parents[primary])
        seen_titles = set()
        for sibling in siblings[siblings.index(primary) + 1:]:
            title = _text(_child(sibling, "title")).casefold().strip(" .:")
            if _tag(sibling) != "sec" or title not in _DIAGNOSTIC_SECTION_TITLES:
                break
            if title in seen_titles:
                raise _Reject("ambiguous_case_sections", "Repeated diagnostic section beside the case")
            seen_titles.add(title)
            selected.append(sibling)
    return selected


# Recognition-only normalization; evidence never uses this transformed string.
_DASHES = str.maketrans({c: "-" for c in "‐‑‒–—−"})
_PRESENTATION = re.compile(
    r"\b(?:a|an)\s+(?:\d{1,3}|[a-z]+(?:-[a-z]+)*)[ -]+years?[ -]+old"
    r"[ ,]+(?:(?!and\b|or\b|another\b)[a-z][a-z-]*[ ,]+){0,3}"
    r"(?:male|female|man|woman|boy|girl|patient|person)\b", re.I)
_PMCID = re.compile(r"PMC[1-9]\d*\Z")
PREFLIGHT_VERSION = VERSION + "-preflight"
def _version_modality(caption, version):
    if version not in _SUPPORTED_VERSIONS:
        raise ValueError("Unsupported diagnosis source contract")
    return figure_modality(caption)
def _evidence(figures, paragraphs, *, version):
    return "\n\n".join(f["caption"] for f in figures)
def _source_id(version, locator, linkage_version):
    return f"{version.rstrip('/')}:{linkage_version}:{_sha(locator.encode())[:16]}"

def _document(raw: bytes, *, version: str = CASE_LINKAGE_VERSION) -> dict:
    if not isinstance(raw, bytes) or not raw or len(raw) > 10_000_000:
        raise _Reject("invalid_case_xml", "Expected bounded original JATS XML bytes")
    if b"<!ENTITY" in raw.upper() or b"\x00" in raw:
        raise _Reject("invalid_case_xml", "Entity declarations and UTF-16/32 XML are unsupported")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise _Reject("invalid_case_xml", "Invalid JATS XML") from exc
    article_type = root.get("article-type", "")
    front = _child(root, "front")
    explicit_case = any(re.search(r"\bcase[ -]report\b", _text(n), re.I)
        for n in front.iter() if _tag(n) in {"article-title", "subject"}) if front is not None else False
    if (_tag(root) != "article" or not (article_type in {"case-report", "case-study"}
            or article_type in {"research-article", "other"} and explicit_case)):
        raise _Reject("unsupported_case_article_type", "Require explicit single-case publication scope")
    paths, parents = _paths(root)
    body = _child(root, "body")
    if body is None:
        raise _Reject("missing_single_case_section", "Article body is missing")
    selected_sections = _case_sections(body, parents, version)
    primary = selected_sections[0]
    section_title = _text(_child(primary, "title"))
    paragraphs, references = [], []
    for section in selected_sections:
        for node in section.iter():
            if _tag(node) != "p":
                continue
            ancestor = parents.get(node)
            excluded = False
            while ancestor is not None and ancestor is not section:
                if _tag(ancestor) in _FLOATS:
                    excluded = True
                    break
                ancestor = parents.get(ancestor)
            if excluded:
                continue
            text = _paragraph_text(node)
            if not text:
                continue
            xrefs = []
            for xref in _narrative_nodes(node):
                if _tag(xref) == "xref" and xref.get("ref-type") == "fig":
                    for identifier in xref.get("rid", "").split():
                        if identifier not in xrefs:
                            xrefs.append(identifier)
                        references.append({"reference_index": len(references), "paragraph_locator": paths[node],
                                           "xref_locator": paths[xref], "xref_rid": xref.get("rid", ""),
                                           "xref_text": _text(xref), "figure_id": identifier})
            paragraphs.append({"locator": paths[node], "text": text, "xrefs": xrefs})
    titles = [_text(node) for node in body.iter() if _tag(node) == "title"]
    article_titles = [_text(node) for node in root.iter() if _tag(node) == "article-title"
                      and "/front[" in paths[node]]
    narrative = "\n".join(row["text"] for row in paragraphs).translate(_DASHES)
    if _NONHUMAN_CASE.search("\n".join([*article_titles, narrative])):
        raise _Reject("nonhuman_case_context", "Human single-case source required")
    if not (_HUMAN_CASE.search(narrative) or _PRESENTATION.search(narrative)):
        raise _Reject("human_case_context_unconfirmed", "Human case subject must be explicitly introduced")
    if (_AMBIGUITY.search("\n".join([*titles, *article_titles, narrative]))
            or len(_PRESENTATION.findall(narrative)) > 1):
        raise _Reject("ambiguous_multiple_cases", "Source wording suggests multiple or separately introduced patients/cases")
    if not paragraphs or not (_PRESENTATION.search(narrative) or re.search(r"\b(?:the|our) patient\b", narrative, re.I)):
        raise _Reject("missing_single_patient_narrative", "Single-patient narrative could not be established from explicit wording")
    identifiers = set()
    for node in root.iter():
        if _tag(node) == "article-id" and "/front[" in paths[node] and node.get("pub-id-type") in {"pmcid", "pmc"}:
            value = _text(node)
            identifiers.add(value if value.startswith("PMC") else "PMC" + value)
    if len(identifiers) != 1 or not re.fullmatch(r"PMC[1-9]\d*", next(iter(identifiers), "")):
        raise _Reject("invalid_case_document_identity", "One unambiguous source PMCID is required")
    figures = {}
    for node in root.iter():
        if _tag(node) != "fig":
            continue
        info = _figure_info(node, paths)
        identifier = info["figure_id"]
        if not identifier or identifier in figures:
            raise _Reject("ambiguous_figure_identifiers", "Every figure must have a unique source ID")
        figures[identifier] = info
    document = {"article_type": article_type, "pmcid": next(iter(identifiers)), "section_locator": paths[primary],
                "section_title": section_title, "paragraphs": paragraphs, "figures": figures, "references": references}
    if version == SECTION_VERSION:
        document["case_sections"] = [
            {"locator": paths[section], "title": _text(_child(section, "title"))}
            for section in selected_sections
        ]
    return document

def inspect_single_case(article_xml: bytes, *, version: str = SINGLE_MODALITY_CASE_LINKAGE_VERSION) -> dict:
    """Inspect original JATS before image downloads, without asserting eligibility.

    Returns source section, figure and actual body-reference metadata. A valid
    document still requires licensed, checksum-verified figures, full linkage,
    task-specific cohort/phase checks and independent answer judgments. No
    article-local case key is promoted to a reliable patient identifier.
    """
    if version not in _SUPPORTED_VERSIONS:
        raise ValueError("Unsupported case linkage version")
    document = _document(article_xml, version=version)
    referenced = {identifier for row in document["paragraphs"] for identifier in row["xrefs"]}
    if referenced - document["figures"].keys():
        raise _Reject("invalid_case_figure_reference", "Case narrative references a missing original figure ID")
    return document

def assemble_single_case(article_xml: bytes, figure_records: list[EvidenceRecord], *, xml_url: str,
                         version: str | None = None
                         ) -> tuple[list[EvidenceRecord], list[dict]]:
    """Return zero/one linked record and explicit exclusions; never change inputs."""
    issues = []
    try:
        linkage_version = CASE_LINKAGE_VERSION if version is None else version
        if linkage_version not in _SUPPORTED_VERSIONS:
            raise _Reject("unsupported_case_linkage_version", "Unsupported case linkage version")
        document = _document(article_xml, version=linkage_version)
        canonical_url = _url(xml_url)
        referenced = {identifier for row in document["paragraphs"] for identifier in row["xrefs"]}
        if referenced - document["figures"].keys():
            raise _Reject("invalid_case_figure_reference", "Case narrative references a missing original figure ID")
        by_figure = {}
        for record in figure_records:
            identifier = record.metadata.get("figure_id")
            if identifier in by_figure:
                raise _Reject("ambiguous_figure_records", "Multiple source records claim one figure ID")
            by_figure[identifier] = record
        selected, records = [], []
        for identifier, info in document["figures"].items():
            if identifier not in referenced or identifier not in by_figure:
                continue
            record = by_figure[identifier]
            if (record.source != "pmc" or record.metadata.get("pmcid") != document["pmcid"]
                    or record.group_id != f"pmc:{document['pmcid']}" or record.patient_id is not None
                    or record.evidence != info["caption"]
                    or _url(record.metadata.get("xml_url", "")) != canonical_url):
                raise _Reject("case_source_mismatch", "Figure identity, caption, or source document does not match original XML")
            modality = _version_modality(info["caption"], linkage_version)
            if modality is None:
                issues.append({"source": "pmc", "source_id": record.source_id,
                               "reason": "case_figure_modality_ambiguous",
                               "detail": "Each selected original figure must identify exactly one supported XR/CT/MRI modality"})
                continue
            if _AMBIGUITY.search(info["caption"]):
                raise _Reject("ambiguous_multiple_cases", "Selected caption suggests multiple patients/cases")
            if _NONHUMAN_CASE.search(info["caption"]):
                raise _Reject("nonhuman_case_context", "Selected caption identifies a nonhuman subject")
            selected.append(info | {"source_record_id": record.id, "source_id": record.source_id,
                                    "modality": modality, "image_sha256": [image.sha256 for image in record.images],
                                    "image_urls": [_url(url) for url in record.metadata.get("image_urls", [])]})
            records.append(record)
        if not records:
            raise _Reject("insufficient_linked_case_images", "No supported figure is explicitly referenced from the case section")
        first = records[0]
        version = first.metadata.get("version", "").rstrip("/")
        if not re.fullmatch(re.escape(document["pmcid"]) + r"\.\d+", version):
            raise _Reject("invalid_case_document_version", "A fixed PMC document version is required")
        if any(record.license != first.license or record.split != first.split
               or record.metadata.get("version", "").rstrip("/") != version
               or record.metadata.get("global_document_keys") != first.metadata.get("global_document_keys")
               for record in records):
            raise _Reject("case_source_mismatch", "Selected figures disagree on document version, license, split, or identity")
        selected_ids = {row["figure_id"] for row in selected}
        paragraphs = [row for row in document["paragraphs"] if selected_ids.intersection(row["xrefs"])]
        omitted = {identifier: info | {"reason": (
            "not_available_from_validated_source_connector" if identifier not in by_figure
            else "unsupported_or_ambiguous_figure_modality")}
            for identifier, info in document["figures"].items() if identifier in referenced - selected_ids}
        images = [image.model_copy(deep=True) for record in records for image in record.images]
        if not 1 <= len(images) <= 8 or len({image.sha256 for image in images}) != len(images):
            raise _Reject("insufficient_or_duplicate_case_images", "A case requires 1..8 distinct original images")
        modalities = sorted({row["modality"] for row in selected})
        bindings = []
        for figure in selected:
            for index, sha in enumerate(figure["image_sha256"]):
                bindings.append({"image_index": len(bindings), "figure_id": figure["figure_id"],
                                 "figure_image_index": index, "sha256": sha, "modality": figure["modality"]})
        evidence = _evidence(selected, paragraphs, version=linkage_version)
        linkage = {"version": linkage_version, "article_type": document["article_type"], "pmcid": document["pmcid"],
                   "xml_sha256": _sha(article_xml), "xml_url": canonical_url,
                   "section_locator": document["section_locator"], "section_title": document["section_title"],
                   "scope": "source_asserted_single_case_section", "patient_identity_available": False,
                   "training_input_policy": "images_and_question_only", "clinical_truth_validated": False,
                   "reference_only_paragraphs": document["paragraphs"], "selected_paragraphs": paragraphs,
                   "figures": selected, "image_bindings": bindings, "modalities": modalities,
                   "generation_evidence_policy": "selected_figure_captions_only",
                   "figure_reference_bindings": _reference_bindings(document, selected_ids, omitted),
                   "omitted_figures": list(omitted.values()),
                   "evidence_sha256": _sha(evidence.encode())}
        if linkage_version == SECTION_VERSION:
            linkage["case_sections"] = document["case_sections"]
        linkage["linkage_sha256"] = _digest(linkage)
        metadata = copy.deepcopy(first.metadata)
        for field in ("figure_id", "image_integrity", "normalized_evidence", "split_group", "image_provenance"):
            metadata.pop(field, None)
        metadata.update({"diagnosis_linkage": linkage, "xml_url": canonical_url,
                         "image_urls": [url for row in selected for url in row["image_urls"]],
                         "original_annotation": "published figure captions; single-case narrative retained as reference only",
                         "isolation_granularity": "document (patient identity unavailable)"})
        if all("image_provenance" in record.metadata for record in records):
            metadata["image_provenance"] = copy.deepcopy([item for record in records for item in record.metadata["image_provenance"]])
        elif any("image_provenance" in record.metadata for record in records):
            raise _Reject("case_source_mismatch", "Original image provenance is present for only part of the case")
        source_id = _source_id(version, document["section_locator"], linkage_version)
        result = EvidenceRecord(id="pmc-diagnosis-" + _sha(source_id.encode())[:24], source="pmc", source_id=source_id,
                                url=first.url, license=first.license, evidence=evidence, images=images,
                                group_id=f"pmc:{document['pmcid']}", patient_id=None, split=first.split, metadata=metadata)
        return [result], issues
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        issues.append({"source": "pmc", "source_id": figure_records[0].metadata.get("pmcid", "unknown") if figure_records else "unknown",
                       "reason": exc.reason if isinstance(exc, _Reject) else "invalid_case_linkage", "detail": str(exc)})
        return [], issues

def preflight_pmc_document(pmcid: str, fetcher, *, allowed_licenses: list[str] | tuple[str, ...],
                           output_root: Path | None = None, version: str = VERSION) -> dict:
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
    result = {"version": version + "-preflight", "pmcid": pmcid, "status": "rejected", "reasons": [],
        "case_linkage_version": version,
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
        document = inspect_single_case(raw, version=version)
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
    if version == SECTION_VERSION:
        result["case_sections"] = document["case_sections"]
    if not figures: return reject("no_supported_referenced_radiology_figures")
    result["status"] = "preflight_passed"
    return result



def predownload_screen(preflight: dict, raw: bytes) -> dict:
    """Run the same figure and phase rules on original JATS before media transfer."""
    if preflight["status"] != "preflight_passed" or _sha(raw) != preflight["original_xml_sha256"]:
        raise ValueError("Screening requires verified preflight JATS")
    document = inspect_single_case(raw, version=preflight["case_linkage_version"])
    figures = preflight["figures"]
    selected = {figure["figure_id"] for figure in figures}
    omitted = {row["figure_id"]: row for row in preflight["omitted_figures"]}
    scopes, blind_spots = _body_scopes({
        "reference_only_paragraphs": document["paragraphs"],
        "figure_reference_bindings": _reference_bindings(document, selected, omitted),
    })
    decisions = []
    for figure in figures:
        figure_id = figure["figure_id"]
        original = document["figures"][figure_id]
        if (figure["figure_locator"] != original["figure_locator"]
                or figure["caption"] != original["caption"]
                or figure["caption_modality_hint"] != figure_modality(original["caption"])):
            raise ValueError("Preflight figure disagrees with original JATS")
        phase = _figure_receipt(
            original | {"modality": figure["caption_modality_hint"], "image_sha256": []},
            [], scopes.get(figure_id, []), blind_spots,
        )
        decision = inspect_figure_caption(original["caption"])
        allowed = (phase["policy_eligibility"]["exclude_explicit_non_diagnostic"]
                   and decision["eligible"]
                   and decision["modality"] == figure["caption_modality_hint"])
        decisions.append({
            "figure_id": figure_id, "eligible": allowed, "phase_status": phase["status"],
            "whole_figure_decision": decision, "media_urls": figure["media_urls"],
        })
    return {
        "rule": "original-figure-first-1",
        "original_xml_sha256": preflight["original_xml_sha256"],
        "phase_rules_sha256": PHASE_RULES_SHA256_BY_VERSION[CASE_PHASE_VERSION],
        "whole_figure_rules_sha256": WHOLE_FIGURE_GATE_RULES_SHA256,
        "figures": decisions,
        "eligible_to_collect": any(row["eligible"] for row in decisions),
    }


def verify_linkage(record, raw):
    linkage = record.metadata.get("diagnosis_linkage")
    if not isinstance(linkage, dict) or linkage.get("version") not in _SUPPORTED_VERSIONS:
        raise ValueError("Missing versioned diagnosis linkage")
    if record.patient_id is not None or record.source != "pmc":
        raise ValueError("Unsupported diagnosis patient identity/source")
    figures = []
    for f in linkage["figures"]:
        image_bindings = [b for b in linkage["image_bindings"] if b["figure_id"] == f["figure_id"]]
        meta = copy.deepcopy(record.metadata)
        meta.pop("diagnosis_linkage", None)
        meta.update(figure_id=f["figure_id"], image_urls=f["image_urls"])
        if "image_provenance" in meta:
            meta["image_provenance"] = [meta["image_provenance"][b["image_index"]] for b in image_bindings]
        source_id = f"{meta['version']}:{f['figure_id']}"
        if f["source_id"] != source_id or f["source_record_id"] != "pmc-" + _sha(source_id.encode())[:24]:
            raise ValueError("Original figure source identity differs")
        stems = {PurePosixPath(unquote(urlsplit(h).path)).stem for h in f["graphic_hrefs"]}
        for url in f["image_urls"]:
            _pmc_url(url, meta["version"] + "/")
            if PurePosixPath(unquote(urlsplit(url).path)).stem not in stems:
                raise ValueError("Original figure URL differs from JATS graphic")
        figures.append(EvidenceRecord(id=f["source_record_id"], source="pmc", source_id=source_id,
            url=record.url, license=record.license, evidence=f["caption"], group_id=record.group_id,
            split=record.split, images=[record.images[b["image_index"]] for b in image_bindings], metadata=meta))
    rebuilt, issues = assemble_single_case(raw, figures, xml_url=linkage["xml_url"], version=linkage["version"])
    if len(rebuilt) != 1:
        raise ValueError("Original diagnosis linkage cannot be rebuilt: " + str(issues))
    expected = rebuilt[0]
    if (expected.metadata["diagnosis_linkage"] != linkage or expected.id != record.id
            or expected.source_id != record.source_id or expected.evidence != record.evidence
            or expected.images != record.images or expected.group_id != record.group_id):
        raise ValueError("Original diagnosis source/image linkage differs")


def source_payload(record, raw):
    verify_linkage(record, raw)
    linkage = record.metadata["diagnosis_linkage"]
    version = linkage["version"]
    scopes, blind_spots = _body_scopes(linkage)
    phases, figures = [], []
    for f in linkage["figures"]:
        bindings = [b for b in linkage["image_bindings"] if b["figure_id"] == f["figure_id"]]
        phases.append(_figure_receipt(f, bindings, scopes.get(f["figure_id"], []), blind_spots))
        decision = inspect_figure_caption(f["caption"])
        if decision["modality"] != f["modality"]:
            decision = {**decision, "eligible": False, "reason": "modality_disagreement"}
        figures.append({"figure_id": f["figure_id"], "image_indices": [b["image_index"] for b in bindings], **decision})
    common = {"linkage_sha256": linkage["linkage_sha256"], "xml_sha256": linkage["xml_sha256"],
              "source_contract": version, "clinical_truth_validated": False}
    phase = {**common, "version": version + "-phase", "rules_sha256": PHASE_RULES_SHA256_BY_VERSION[CASE_PHASE_VERSION],
             "figure_receipts": phases, "policy_image_indices": {p: [i for f in phases
                 if f["policy_eligibility"][p] for i in f["image_indices"]]
                 for p in ("exclude_explicit_non_diagnostic", "strict_pre_treatment")}}
    figure = {**common, "version": version + "-figure", "rules_sha256": WHOLE_FIGURE_GATE_RULES_SHA256,
              "figure_receipts": figures, "eligible_image_indices": [i for f in figures if f["eligible"] for i in f["image_indices"]]}
    for receipt in (phase, figure):
        receipt["receipt_sha256"] = _digest(receipt)
    allowed = sorted(set(phase["policy_image_indices"]["exclude_explicit_non_diagnostic"]) & set(figure["eligible_image_indices"]))
    texts = {p["locator"]: p["text"] for p in linkage["reference_only_paragraphs"]}
    texts.update({f["figure_locator"]: f["caption"] for f in linkage["figures"]})
    return {"contract": "case-diagnosis-1", "source_contract": version, "passages": texts,
        "figures": [{k: b[k] for k in ("image_index", "figure_id", "modality")} for b in linkage["image_bindings"]],
        "allowed_image_indices": allowed, "phase_receipt": phase, "figure_receipt": figure}
