"""Conservative, source-asserted single-case linkage for published 2D figures.

This module neither downloads images nor establishes patient identity or medical
truth. The source connector remains responsible for licenses and original image
bytes. All narrative/caption text here is reference evidence, never training input.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit, urlunsplit

from .jats_dom import extract_section_paragraphs
from .models import EvidenceRecord
from .xml_safe import parse_xml_bytes

CASE_LINKAGE_VERSION = "pmc-single-case-3"
SINGLE_MODALITY_CASE_LINKAGE_VERSION = "pmc-single-case-4"
JATS_DOM_CASE_LINKAGE_VERSION = "pmc-single-case-5"
_LEGACY_VERSION = "pmc-single-case-1"
_CAPTION_ONLY_VERSION = "pmc-single-case-2"
_SINGLE_MODALITY_VERSIONS = {SINGLE_MODALITY_CASE_LINKAGE_VERSION, JATS_DOM_CASE_LINKAGE_VERSION}
_SUPPORTED_VERSIONS = {_LEGACY_VERSION, _CAPTION_ONLY_VERSION, "pmc-single-case-3",
                       SINGLE_MODALITY_CASE_LINKAGE_VERSION, JATS_DOM_CASE_LINKAGE_VERSION}
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_CASE_TITLES = {"case report", "case presentation", "presentation of case"}
_FLOATS = {"fig", "table-wrap", "boxed-text", "supplementary-material"}
_AMBIGUITY = re.compile(
    r"\b(?:another|second|third|other|different|additional)\s+(?:\w+\s+)?patient\b"
    r"|\b(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:patients|cases)\b"
    r"|\bcase\s*(?:no\.?\s*)?(?:\d+|ii|iii|iv)\b"
    r"|\b(?:case series|multiple cases|multiple patients|control subjects?|healthy controls?)\b",
    re.I,
)
_LEGACY_PRESENTATION = re.compile(
    r"\b(?:a|an)\s+(?:\d{1,3}|[a-z]+(?:-[a-z]+)*)[ -]+year[ -]+old\s+"
    r"(?:male|female|man|woman|boy|girl|patient)\b", re.I,
)
_PATIENT_MODIFIER = (r"(?!(?:and|or|another|other|second|third|a|an|the|male|female|man|woman|"
                     r"boy|girl|patient|person)\b)[a-z][a-z-]{0,30}")
_PRESENTATION = re.compile(
    r"\b(?:a|an)\s+(?:\d{1,3}|[a-z]+(?:-[a-z]+)*)[ -]+year[ -]+old\s+"
    rf"(?:{_PATIENT_MODIFIER}\s+){{0,2}}(?:male|female|man|woman|boy|girl|patient|person)\b", re.I,
)
# V4 is an opt-in human clinical collection contract. These expressions inspect
# the selected case and article title only, not literature cited in discussion.
# A bare CAT can denote CT and a human canine tooth is not a veterinary subject.
_NONHUMAN_CASE = re.compile(
    r"\b(?:mice|mouse|murine|rats?|rodents?|rabbits?|porcine|swine|pigs?|ovine|sheep|"
    r"bovine|cattle|zebrafish|xenografts?|veterinary|veterinarian)\b"
    r"|\b(?:canine|feline)\s+(?:patients?|osteosarcomas?|bone[\s-]+tumou?rs?)\b"
    r"|\b(?:a|an|the|in|of|from)\s+(?:(?:a|an|the|adult|young|male|female|neutered|spayed|"
    r"domestic|\d+[ -](?:year|month)[ -]old)\s+){0,4}(?:dogs?|cats?)\b"
    r"(?![\s-]+(?:scans?|scanning|scanners?|bites?|scratch(?:es)?|owners?|handlers?))"
    r"|\b(?:canis[\s-]+familiaris|felis[\s-]+catus)\b", re.I,
)
_HUMAN_CASE = re.compile(r"\b(?:man|woman|boy|girl|person|human\s+(?:patient|subject|case))\b", re.I)
_MODALITIES = {
    "XR": re.compile(r"\b(?:x[\s-]?rays?|radiograph(?:s|y|ic)?|plain[\s-]+films?)\b", re.I),
    "CT": re.compile(r"\bCT\b|\b(?:computed|computerized|computerised)[\s-]+tomograph(?:y|ic)\b", re.I),
    "MRI": re.compile(r"\b(?:MRI|MR|STIR|T[12]W(?:I)?)\b|\bmagnetic[\s-]+resonance\b"
                      r"|\bT[12][\s-]+weighted\b", re.I),
}
_OTHER_MODALITY = re.compile(r"\b(?:PET|SPECT|DSA|ultrasound|sonograph\w*|histolog\w*|"
                             r"histopatholog\w*|photomicrograph\w*)\b", re.I)
# V1/V2 receipts retain the frozen patterns above. V3 rejects whole figures that
# contain unsupported panels; a familiar radiology word cannot qualify a collage.
_UNSUPPORTED_FIGURE = re.compile(
    r"\b(?:PET|SPECT|DSA|ultrasound|sonograph\w*|histolog\w*|histopatholog\w*|"
    r"photomicrograph\w*|scintigraph\w*|positron[\s-]+emission[\s-]+tomograph\w*|"
    r"single[\s-]+photon[\s-]+emission[\s-]+(?:computed[\s-]+)?tomograph\w*|"
    r"bone[\s-]+scans?|nuclear[\s-]+medicine|radionuclide[\s-]+(?:images?|scans?)|"
    r"photographs?|photographic|photography|photos?|specimens?|ex[\s-]+vivo)\b"
    r"|\b(?:clinical|intra[\s-]?oral|intra[\s-]?operative|operative|surgical|gross|macroscopic)"
    r"[\s-]+(?:aspects?|appearances?|images?|pictures?|views?)\b"
    r"|\bradiographs?[\s-]+of[\s-]+(?:the[\s-]+)?(?:excised|resected)\b", re.I,
)
# A narrowly recognized reference to another examination is not an assertion
# that its image is included. Do not mask a modality followed by a panel label
# or image/scan/view noun: that remains an ambiguous or mixed original figure.
_COMPARISON_REFERENCE = re.compile(
    r"\bas[\s-]+(?:previously[\s-]+)?(?:shown|seen|demonstrated|depicted|identified)"
    r"[\s-]+(?:on|in|by)[\s-]+(?:the[\s-]+)?"
    r"(?P<modality>magnetic[\s-]+resonance|(?:computed|computerized|computerised)[\s-]+tomography|"
    r"positron[\s-]+emission[\s-]+tomography|bone[\s-]+scans?|radiographs?|"
    r"x[\s-]?rays?|MRI|MR|CT|PET|SPECT|ultrasound)\b"
    r"(?!\s*(?:[(/+\[]|and\b|or\b|images?\b|scans?\b|views?\b|panels?\b))",
    re.I,
)


class _Reject(ValueError):
    def __init__(self, reason: str, detail: str):
        self.reason = reason
        super().__init__(detail)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest(value) -> str:
    return _sha(json.dumps(value, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode())


def _tag(node: ET.Element) -> str:
    return node.tag.rsplit("}", 1)[-1]


def _text(node: ET.Element | None) -> str:
    # Match the source connector's whitespace normalization, retaining words.
    return " ".join(" ".join(node.itertext()).split()) if node is not None else ""


def _narrative_nodes(node: ET.Element):
    yield node
    for child in node:
        if _tag(child) not in _FLOATS:
            yield from _narrative_nodes(child)


def _paragraph_text(node: ET.Element) -> str:
    # JATS permits an entire figure inside a narrative p. Its caption is a
    # separate evidence span, not patient narrative; preserve surrounding tails.
    parts = []

    def visit(current):
        if current.text:
            parts.append(current.text)
        for child in current:
            if _tag(child) not in _FLOATS:
                visit(child)
            if child.tail:
                parts.append(child.tail)

    visit(node)
    return " ".join(" ".join(parts).split())


def _child(node: ET.Element, tag: str) -> ET.Element | None:
    return next((child for child in node if _tag(child) == tag), None)


def _url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("case source URL must be an absolute public HTTPS URL")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))


def _paths(root: ET.Element) -> tuple[dict, dict]:
    paths, parents = {}, {}

    def visit(node, path):
        paths[node] = path
        counts = Counter()
        for child in node:
            name = _tag(child)
            counts[name] += 1
            parents[child] = node
            visit(child, f"{path}/{name}[{counts[name]}]")

    visit(root, f"/{_tag(root)}[1]")
    return paths, parents


def _figure_info(node: ET.Element, paths: dict) -> dict:
    hrefs = []
    for graphic in node.iter():
        if _tag(graphic) != "graphic":
            continue
        href = graphic.get("{http://www.w3.org/1999/xlink}href", graphic.get("href", ""))
        if href not in hrefs:
            hrefs.append(href)
    return {"figure_id": node.get("id", ""), "figure_locator": paths[node],
            "caption": _text(_child(node, "caption")), "graphic_hrefs": hrefs}


def _document(raw: bytes, *, version: str = CASE_LINKAGE_VERSION) -> dict:
    root = parse_xml_bytes(
        raw,
        max_bytes=10_000_000,
        error_factory=lambda msg: _Reject("invalid_case_xml", msg),
    )
    if _tag(root) != "article" or root.get("article-type") != "case-report":
        raise _Reject("unsupported_case_article_type", "Only explicitly typed JATS case-report articles are supported")
    paths, parents = _paths(root)
    body = _child(root, "body")
    if body is None:
        raise _Reject("missing_single_case_section", "Article body is missing")
    sections = [node for node in body.iter() if _tag(node) == "sec"
                and _text(_child(node, "title")).casefold() in _CASE_TITLES]
    if len(sections) != 1:
        raise _Reject("ambiguous_case_sections", "Exactly one explicitly titled single-case section is required")
    section = sections[0]
    section_title = _text(_child(section, "title"))
    xref_spans = None
    if version == JATS_DOM_CASE_LINKAGE_VERSION:
        paragraphs, references, xref_spans = extract_section_paragraphs(section, paths, parents)
    else:
        paragraphs, references = [], []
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
    narrative = "\n".join(row["text"] for row in paragraphs)
    if version in _SINGLE_MODALITY_VERSIONS:
        if _NONHUMAN_CASE.search("\n".join([*article_titles, narrative])):
            raise _Reject("nonhuman_case_context", "Explicit nonhuman case context is unsupported for the human clinical contract")
        if not _HUMAN_CASE.search(narrative):
            raise _Reject("human_case_context_unconfirmed", "Human case subject must be explicitly introduced in the case narrative")
    presentation = _LEGACY_PRESENTATION if version == _LEGACY_VERSION else _PRESENTATION
    if (_AMBIGUITY.search("\n".join([*titles, *article_titles, narrative]))
            or len(presentation.findall(narrative)) > 1):
        raise _Reject("ambiguous_multiple_cases", "Source wording suggests multiple or separately introduced patients/cases")
    if not paragraphs or not (presentation.search(narrative) or re.search(r"\b(?:the|our) patient\b", narrative, re.I)):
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
    document = {"pmcid": next(iter(identifiers)), "section_locator": paths[section],
                "section_title": section_title, "paragraphs": paragraphs, "figures": figures, "references": references}
    if xref_spans is not None:
        document["xref_spans"] = xref_spans
    return document


def _modality(caption: str) -> str | None:
    """Frozen V1/V2 interpretation, used only to read their historical receipts."""
    names = [name for name, pattern in _MODALITIES.items() if pattern.search(caption)]
    return names[0] if len(names) == 1 and not _OTHER_MODALITY.search(caption) else None


def figure_modality(caption: str) -> str | None:
    """Conservatively identify one supported modality for the entire source figure.

    This is a caption-based collection gate, not image classification or medical
    validation. No panels are cropped or reassigned. Time points and clinical
    claims in a caption still require their own task/answer checks.
    """
    if not isinstance(caption, str) or not caption.strip():
        return None
    caption = _COMPARISON_REFERENCE.sub(lambda match: match.group(0)[:match.start("modality") - match.start()], caption)
    if _UNSUPPORTED_FIGURE.search(caption):
        return None
    names = [name for name, pattern in _MODALITIES.items() if pattern.search(caption)]
    return names[0] if len(names) == 1 else None


def _version_modality(caption: str, version: str) -> str | None:
    return figure_modality(caption) if version in {"pmc-single-case-3", *_SINGLE_MODALITY_VERSIONS} else _modality(caption)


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


def _evidence(figures: list[dict], paragraphs: list[dict], *, version: str = CASE_LINKAGE_VERSION) -> str:
    texts = [figure["caption"] for figure in figures]
    if version == _LEGACY_VERSION:
        texts.extend(paragraph["text"] for paragraph in paragraphs)
    # V2 deliberately leaves even imaging-linked body paragraphs reference-only:
    # one paragraph can also contain biopsy, diagnosis or unavailable-image facts.
    return "\n\n".join(texts)


def _reference_bindings(document: dict, selected: set[str], omitted: dict[str, dict]) -> list[dict]:
    return [row | {"figure_locator": document["figures"][row["figure_id"]]["figure_locator"],
                   "selected": row["figure_id"] in selected,
                   "omission_reason": None if row["figure_id"] in selected else omitted[row["figure_id"]]["reason"]}
            for row in document["references"]]


def _source_id(version: str, locator: str) -> str:
    return f"{version.rstrip('/')}:case:{_sha(locator.encode())[:16]}"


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
            if linkage_version in _SINGLE_MODALITY_VERSIONS and _NONHUMAN_CASE.search(info["caption"]):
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
        minimum_images = 1 if linkage_version in _SINGLE_MODALITY_VERSIONS else 2
        if not minimum_images <= len(images) <= 8 or len({image.sha256 for image in images}) != len(images):
            raise _Reject("insufficient_or_duplicate_case_images", f"A case requires {minimum_images}..8 distinct original images")
        modalities = sorted({row["modality"] for row in selected})
        if linkage_version not in _SINGLE_MODALITY_VERSIONS and len(modalities) < 2:
            raise _Reject("insufficient_case_modalities", "At least two explicitly identified modalities are required")
        bindings = []
        for figure in selected:
            for index, sha in enumerate(figure["image_sha256"]):
                bindings.append({"image_index": len(bindings), "figure_id": figure["figure_id"],
                                 "figure_image_index": index, "sha256": sha, "modality": figure["modality"]})
        evidence = _evidence(selected, paragraphs, version=linkage_version)
        linkage = {"version": linkage_version, "article_type": "case-report", "pmcid": document["pmcid"],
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
        if linkage_version == JATS_DOM_CASE_LINKAGE_VERSION:
            linkage["xref_spans"] = document["xref_spans"]
        linkage["linkage_sha256"] = _digest(linkage)
        metadata = copy.deepcopy(first.metadata)
        for field in ("figure_id", "image_integrity", "normalized_evidence", "split_group", "image_provenance"):
            metadata.pop(field, None)
        metadata.update({"case_linkage": linkage, "xml_url": canonical_url,
                         "image_urls": [url for row in selected for url in row["image_urls"]],
                         "original_annotation": "published figure captions; single-case narrative retained as reference only",
                         "isolation_granularity": "document (patient identity unavailable)"})
        if all("image_provenance" in record.metadata for record in records):
            metadata["image_provenance"] = copy.deepcopy([item for record in records for item in record.metadata["image_provenance"]])
        elif any("image_provenance" in record.metadata for record in records):
            raise _Reject("case_source_mismatch", "Original image provenance is present for only part of the case")
        source_id = _source_id(version, document["section_locator"])
        result = EvidenceRecord(id="pmc-case-" + _sha(source_id.encode())[:24], source="pmc", source_id=source_id,
                                url=first.url, license=first.license, evidence=evidence, images=images,
                                group_id=f"pmc:{document['pmcid']}", patient_id=None, split=first.split, metadata=metadata)
        verify_case_linkage(result, article_xml)
        return [result], issues
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        issues.append({"source": "pmc", "source_id": figure_records[0].metadata.get("pmcid", "unknown") if figure_records else "unknown",
                       "reason": exc.reason if isinstance(exc, _Reject) else "invalid_case_linkage", "detail": str(exc)})
        return [], issues


def verify_case_linkage(record: EvidenceRecord, article_xml: bytes | None = None) -> None:
    """Verify portable internal bindings; supplied XML additionally rechecks source text.

    A checksum detects changes; it does not independently authenticate a publisher
    or prove medical truth. Image bytes remain the caller's verification duty.
    """
    linkage = record.metadata.get("case_linkage")
    if linkage is None:
        if record.id.startswith("pmc-case-") or ":case:" in record.source_id:
            raise ValueError("case record is missing its case_linkage evidence")
        return
    try:
        _verify(record, linkage, article_xml)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("invalid case_linkage structure") from exc


def _verify_v2_references(linkage: dict, figures: list[dict], paragraphs: list[dict]) -> dict[str, dict]:
    if linkage["generation_evidence_policy"] != "selected_figure_captions_only":
        raise ValueError("unsupported case generation evidence policy")
    selected = {row["figure_id"]: row for row in figures}
    omitted = {}
    if not isinstance(linkage["omitted_figures"], list):
        raise ValueError("case omitted figures must be explicit")
    for row in linkage["omitted_figures"]:
        if (set(row) != {"figure_id", "figure_locator", "caption", "graphic_hrefs", "reason"}
                or not isinstance(row["figure_id"], str) or not row["figure_id"]
                or row["figure_id"] in selected or row["figure_id"] in omitted
                or not isinstance(row["caption"], str) or not isinstance(row["graphic_hrefs"], list)
                or any(not isinstance(href, str) for href in row["graphic_hrefs"])
                or not row["figure_locator"].startswith("/article[1]/")
                or row["reason"] not in {"not_available_from_validated_source_connector",
                                         "unsupported_or_ambiguous_figure_modality"}):
            raise ValueError("invalid case omitted figure evidence")
        if (row["reason"] == "unsupported_or_ambiguous_figure_modality"
                and _version_modality(row["caption"], linkage["version"]) is not None):
            raise ValueError("omitted figure modality does not justify its reason")
        omitted[row["figure_id"]] = row
    all_figures = selected | omitted
    by_paragraph = {row["locator"]: row for row in paragraphs}
    expected_pairs = {(row["locator"], identifier) for row in paragraphs for identifier in row["xrefs"]}
    if set(all_figures) != {identifier for _, identifier in expected_pairs}:
        raise ValueError("case figure references lack selected/omitted coverage")
    bindings = linkage["figure_reference_bindings"]
    if not isinstance(bindings, list) or not bindings:
        raise ValueError("case source xref bindings are missing")
    expected_binding_keys = {"reference_index", "paragraph_locator", "xref_locator", "xref_rid", "xref_text",
                             "figure_id", "figure_locator", "selected", "omission_reason"}
    is_dom_v5 = linkage["version"] == JATS_DOM_CASE_LINKAGE_VERSION
    if is_dom_v5:
        expected_binding_keys.add("xref_span")
    covered, nodes = set(), {}
    for index, row in enumerate(bindings):
        if set(row) != expected_binding_keys:
            raise ValueError("invalid case source xref fields")
        identifier, locator = row["figure_id"], row["paragraph_locator"]
        if (type(row["reference_index"]) is not int or row["reference_index"] != index
                or locator not in by_paragraph or identifier not in all_figures
                or identifier not in by_paragraph[locator]["xrefs"]
                or not row["xref_locator"].startswith(locator + "/")
                or not re.search(r"/xref\[[1-9]\d*\]$", row["xref_locator"])
                or not isinstance(row["xref_rid"], str) or identifier not in row["xref_rid"].split()
                or not isinstance(row["xref_text"], str)
                or row["figure_locator"] != all_figures[identifier]["figure_locator"]
                or type(row["selected"]) is not bool or row["selected"] != (identifier in selected)
                or row["omission_reason"] != (None if identifier in selected else omitted[identifier]["reason"])):
            raise ValueError("case source xref binding mismatch")
        if is_dom_v5:
            span = row["xref_span"]
            if (not isinstance(span, list) or len(span) != 2
                    or type(span[0]) is not int or type(span[1]) is not int
                    or not (0 <= span[0] <= span[1] <= len(by_paragraph[locator]["text"]))):
                raise ValueError("invalid case source xref span")
        covered.add((locator, identifier))
        nodes.setdefault((locator, row["xref_locator"]), []).append(row)
    if covered != expected_pairs:
        raise ValueError("case source xref coverage is incomplete")
    for rows in nodes.values():
        first = rows[0]
        if (any(row["xref_rid"] != first["xref_rid"] or row["xref_text"] != first["xref_text"]
                or (is_dom_v5 and row["xref_span"] != first["xref_span"]) for row in rows)
                or [row["figure_id"] for row in rows] != first["xref_rid"].split()):
            raise ValueError("case source xref targets are incomplete")
    if is_dom_v5:
        xref_spans = linkage.get("xref_spans")
        if not isinstance(xref_spans, list) or not xref_spans:
            raise ValueError("case source xref_spans are missing")
        seen_spans = []
        for entry in xref_spans:
            if set(entry) != {"paragraph_locator", "xref_locator", "xref_rid", "rids", "span", "xref_text", "scope_coverage"}:
                raise ValueError("invalid case source xref_span entry")
            key = (entry["paragraph_locator"], entry["xref_locator"])
            node_rows = nodes.get(key)
            if (not node_rows
                    or entry["xref_rid"] != node_rows[0]["xref_rid"]
                    or entry["rids"] != [r["figure_id"] for r in node_rows]
                    or entry["span"] != node_rows[0]["xref_span"]
                    or entry["xref_text"] != node_rows[0]["xref_text"]
                    or entry["scope_coverage"] not in {"panel_limited", "whole_figure_reference"}):
                raise ValueError("case source xref_spans mismatch")
            seen_spans.append(key)
        if len(seen_spans) != len(set(seen_spans)) or set(seen_spans) != set(nodes):
            raise ValueError("case source xref_spans coverage mismatch")
    return omitted


def _verify(record: EvidenceRecord, linkage: dict, article_xml: bytes | None) -> None:
    if not isinstance(linkage, dict) or linkage.get("version") not in _SUPPORTED_VERSIONS:
        raise ValueError("invalid case linkage policy or unsupported version")
    linkage_version = linkage["version"]
    expected_keys = {"version", "article_type", "pmcid", "xml_sha256", "xml_url", "section_locator", "section_title",
                     "scope", "patient_identity_available", "training_input_policy", "clinical_truth_validated",
                     "reference_only_paragraphs", "selected_paragraphs", "figures", "image_bindings", "modalities",
                     "evidence_sha256", "linkage_sha256"}
    if linkage_version != _LEGACY_VERSION:
        expected_keys |= {"generation_evidence_policy", "figure_reference_bindings", "omitted_figures"}
    if linkage_version == JATS_DOM_CASE_LINKAGE_VERSION:
        expected_keys.add("xref_spans")
    if set(linkage) != expected_keys:
        raise ValueError("invalid case_linkage fields")
    if (linkage["article_type"] != "case-report"
            or linkage["scope"] != "source_asserted_single_case_section"
            or linkage["patient_identity_available"] is not False or linkage["clinical_truth_validated"] is not False
            or linkage["training_input_policy"] != "images_and_question_only"):
        raise ValueError("invalid case linkage policy or unsupported version")
    if any(not isinstance(linkage[key], str) or not _HASH.fullmatch(linkage[key])
           for key in ("xml_sha256", "evidence_sha256", "linkage_sha256")):
        raise ValueError("invalid case linkage digest")
    if _digest({key: value for key, value in linkage.items() if key != "linkage_sha256"}) != linkage["linkage_sha256"]:
        raise ValueError("case linkage checksum mismatch")
    pmcid = linkage["pmcid"]
    version = record.metadata.get("version", "").rstrip("/")
    if (not re.fullmatch(r"PMC[1-9]\d*", pmcid) or not re.fullmatch(re.escape(pmcid) + r"\.\d+", version)
            or record.metadata.get("pmcid") != pmcid or record.group_id != f"pmc:{pmcid}"
            or record.patient_id is not None or record.source != "pmc"
            or f"pmcid:{pmcid}" not in record.metadata.get("global_document_keys", [])):
        raise ValueError("case document identity mismatch")
    if (not re.fullmatch(r"/article\[1\]/body\[1\](?:/sec\[[1-9]\d*\])+", linkage["section_locator"])
            or linkage["section_title"].casefold() not in _CASE_TITLES):
        raise ValueError("invalid case section identity")
    source_id = _source_id(version, linkage["section_locator"])
    if record.source_id != source_id or record.id != "pmc-case-" + _sha(source_id.encode())[:24]:
        raise ValueError("case record identity mismatch")
    if linkage["xml_url"] != _url(linkage["xml_url"]) or _url(record.metadata["xml_url"]) != linkage["xml_url"]:
        raise ValueError("case XML URL mismatch")
    paragraphs = linkage["reference_only_paragraphs"]
    if not isinstance(paragraphs, list) or not paragraphs:
        raise ValueError("case reference paragraphs are missing")
    seen = set()
    for row in paragraphs:
        if (set(row) != {"locator", "text", "xrefs"} or not isinstance(row["text"], str) or not row["text"]
                or not row["locator"].startswith(linkage["section_locator"] + "/") or row["locator"] in seen
                or not isinstance(row["xrefs"], list) or any(not isinstance(item, str) or not item for item in row["xrefs"])
                or len(set(row["xrefs"])) != len(row["xrefs"])):
            raise ValueError("invalid case paragraph evidence")
        seen.add(row["locator"])
    if linkage_version in _SINGLE_MODALITY_VERSIONS:
        narrative = "\n".join(row["text"] for row in paragraphs)
        if _NONHUMAN_CASE.search(narrative) or not _HUMAN_CASE.search(narrative):
            raise ValueError("human case narrative is unconfirmed or explicitly nonhuman")
    figures = linkage["figures"]
    if not isinstance(figures, list) or not figures:
        raise ValueError("case figure evidence is missing")
    figure_ids, bindings, urls = set(), [], []
    for figure in figures:
        if set(figure) != {"figure_id", "figure_locator", "caption", "graphic_hrefs", "source_record_id", "source_id",
                           "modality", "image_sha256", "image_urls"}:
            raise ValueError("invalid case figure fields")
        identifier = figure["figure_id"]
        original_source_id = f"{version}:{identifier}"
        if (not isinstance(identifier, str) or not identifier or identifier in figure_ids
                or figure["source_id"] != original_source_id
                or figure["source_record_id"] != "pmc-" + _sha(original_source_id.encode())[:24]
                or figure["modality"] is None
                or figure["modality"] != _version_modality(figure["caption"], linkage_version)
                or not figure["figure_locator"].startswith("/article[1]/")):
            raise ValueError("case figure identity or modality mismatch")
        if linkage_version in _SINGLE_MODALITY_VERSIONS and _NONHUMAN_CASE.search(figure["caption"]):
            raise ValueError("case figure identifies a nonhuman subject")
        figure_ids.add(identifier)
        hashes, image_urls, hrefs = figure["image_sha256"], figure["image_urls"], figure["graphic_hrefs"]
        if (not isinstance(hashes, list) or not hashes or len(hashes) != len(image_urls) or len(hashes) != len(hrefs)
                or any(not isinstance(sha, str) or not _HASH.fullmatch(sha) for sha in hashes)):
            raise ValueError("case figure image binding is incomplete")
        for index, (sha, url, href) in enumerate(zip(hashes, image_urls, hrefs, strict=True)):
            parsed = urlsplit(href)
            if (parsed.scheme or parsed.netloc or "\\" in href or ".." in PurePosixPath(unquote(parsed.path)).parts
                    or not href or _url(url) != url
                    or PurePosixPath(unquote(parsed.path)).stem != PurePosixPath(unquote(urlsplit(url).path)).stem):
                raise ValueError("case graphic-to-image URL mismatch")
            bindings.append({"image_index": len(bindings), "figure_id": identifier,
                             "figure_image_index": index, "sha256": sha, "modality": figure["modality"]})
        urls.extend(image_urls)
    selected = [row for row in paragraphs if row["xrefs"] and (
        set(row["xrefs"]) <= figure_ids if linkage_version == _LEGACY_VERSION
        else bool(figure_ids.intersection(row["xrefs"])))]
    if (linkage["selected_paragraphs"] != selected
            or {identifier for row in selected for identifier in row["xrefs"] if identifier in figure_ids} != figure_ids):
        raise ValueError("case paragraph-to-figure linkage mismatch")
    omitted = _verify_v2_references(linkage, figures, paragraphs) if linkage_version != _LEGACY_VERSION else {}
    modalities = sorted({row["modality"] for row in figures})
    minimum_images = 1 if linkage_version in _SINGLE_MODALITY_VERSIONS else 2
    if ((linkage_version not in _SINGLE_MODALITY_VERSIONS and len(modalities) < 2)
            or linkage["modalities"] != modalities):
        message = ("case requires at least one explicitly identified supported modality"
                   if linkage_version in _SINGLE_MODALITY_VERSIONS
                   else "case requires multiple explicitly identified modalities")
        raise ValueError(message)
    if (linkage["image_bindings"] != bindings or not minimum_images <= len(bindings) <= 8
            or len({row["sha256"] for row in bindings}) != len(bindings)
            or [row["sha256"] for row in bindings] != [image.sha256 for image in record.images]
            or record.metadata.get("image_urls") != urls):
        raise ValueError("case image order or binding mismatch")
    evidence = _evidence(figures, selected, version=linkage_version)
    if record.evidence != evidence or linkage["evidence_sha256"] != _sha(evidence.encode()):
        raise ValueError("case evidence text mismatch")
    if article_xml is not None:
        if _sha(article_xml) != linkage["xml_sha256"]:
            raise ValueError("original case XML checksum mismatch")
        document = _document(article_xml, version=linkage_version)
        if any(document[key] != linkage[key] for key in ("pmcid", "section_locator", "section_title")):
            raise ValueError("original case section mismatch")
        if document["paragraphs"] != paragraphs:
            raise ValueError("original case paragraphs mismatch")
        for figure in [*figures, *omitted.values()]:
            original = document["figures"].get(figure["figure_id"])
            if original is None or any(figure[key] != value for key, value in original.items()):
                raise ValueError("original case figure evidence mismatch")
        if linkage_version != _LEGACY_VERSION:
            if _reference_bindings(document, figure_ids, omitted) != linkage["figure_reference_bindings"]:
                raise ValueError("original case xref bindings mismatch")
        if linkage_version == JATS_DOM_CASE_LINKAGE_VERSION:
            if document["xref_spans"] != linkage["xref_spans"]:
                raise ValueError("original case xref_spans mismatch")
