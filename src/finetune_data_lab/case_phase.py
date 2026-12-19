"""Recomputable source phase evidence, separate from frozen case-linkage receipts.

The default policy excludes explicitly unsuitable phases but retains *unknown*
timing as unknown. Neither retained images nor source narrative establish a shared
examination date, clinical truth, or an untreated patient.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict

from .case_evidence import verify_case_linkage
from .jats_dom import PANEL_SLICE_CHARS, is_panel_limited
from .models import EvidenceRecord

LEGACY_CASE_PHASE_VERSION = "pmc-case-phase-1"
CASE_PHASE_VERSION = "pmc-case-phase-2"
JATS_DOM_CASE_PHASE_VERSION = "pmc-case-phase-3"
SUPPORTED_CASE_PHASE_VERSIONS = (LEGACY_CASE_PHASE_VERSION, CASE_PHASE_VERSION, JATS_DOM_CASE_PHASE_VERSION)
# The original patterns and xref parser remain frozen for historical receipts.
_PATTERNS = {
    "pre_treatment": r"\bpre[\s-]*(?:operative|treatment|intervention)\b|\bbefore\s+(?:the\s+)?(?:biopsy|surgery|operation|treatment)\b",
    "biopsy": r"\b(?:CT|MRI|image)[\s-]*guided\s+biopsy\b|\bbiopsy\s+needle\b|\bduring\s+(?:the\s+)?biopsy\b",
    "intraoperative": r"\bintra[\s-]*operative\b|\bduring\s+(?:the\s+)?(?:operation|surgery)\b",
    "postoperative": r"\bpost[\s-]*operativ(?:e|ely)\b|\bafter\s+(?:the\s+)?(?:surgery|operation|resection)\b",
    "followup": r"\bfollow[\s-]*up\b",
    "historical": r"\b(?:images?|radiographs?|CT|MRI)\b[^.!?]{0,40}\b(?:taken|obtained|performed)\b[^.!?]{0,24}\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an)\s+(?:years?|months?|decades?)\s+(?:ago|earlier)\b",
    "current_presentation": r"\b(?:first|current|initial)\s+(?:visit|presentation|examination)\b",
    "contrast_condition": r"\bpre[\s-]+and\s+post[\s-]*contrast\b|\b(?:pre|post)[\s-]*contrast\b",
    "diagnostic_purpose": r"\bto\s+(?:know|assess|evaluate|determine|characterize|characterise)\b[^.!?]{0,160}\b(?:MRI|CT|radiographs?|imaging)\b",
}
_RULES = {key: re.compile(value, re.I) for key, value in _PATTERNS.items()}
_BIOPSY_MODIFIERS_V2 = r"(?:(?:bone|core|needle)[\s-]+){0,3}"
_GUIDED_BIOPSY_V2 = r"(?:CT|MRI|image)[\s-]*guided\s+" + _BIOPSY_MODIFIERS_V2 + r"biopsy\b"
_PATTERNS_V2 = {
    **_PATTERNS,
    "pre_treatment": (
        r"\bpre[\s-]*(?:operative|treatment|intervention)\b|\bbefore\s+(?:(?:the|a|an)\s+)?(?:"
        + _GUIDED_BIOPSY_V2 + "|" + _BIOPSY_MODIFIERS_V2 + r"biopsy\b|(?:surgery|operation|treatment)\b)"
    ),
    "biopsy": r"\b" + _GUIDED_BIOPSY_V2 + r"|\bbiopsy\s+needle\b|\bduring\s+(?:the\s+)?biopsy\b",
}
_RULES_BY_VERSION = {
    LEGACY_CASE_PHASE_VERSION: _RULES,
    CASE_PHASE_VERSION: {key: re.compile(value, re.I) for key, value in _PATTERNS_V2.items()},
    JATS_DOM_CASE_PHASE_VERSION: {key: re.compile(value, re.I) for key, value in _PATTERNS_V2.items()},
}
_CITATION_PATTERN = (
    r"\b(?:figures?|figs?)\.?\s*\d+[a-z]?\b"
    r"(?:(?:\s*(?:[,;–-]|\band\b|\bto\b)\s*|\s+)(?:\d+[a-z]?|[a-z])\b)*"
)
_CITATION = re.compile(_CITATION_PATTERN, re.I)
_WHOLE_PRETREATMENT = re.compile(
    r"^\s*pre[\s-]*(?:operative|treatment|intervention)\s+"
    r"(?:(?:plain|contrast[\s-]+enhanced|axial|coronal|sagittal|AP|lateral)\s+){0,3}"
    r"(?:radiographs?|images?|imaging|CT|MRI|MR|X[\s-]?rays?)\b(?!\s*[\[(][a-z0-9])", re.I,
)
_POLICIES = ("exclude_explicit_non_diagnostic", "strict_pre_treatment")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest(value) -> str:
    return _sha(json.dumps(value, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode())


_RULESET = {
    "version": LEGACY_CASE_PHASE_VERSION,
    "patterns": _PATTERNS,
    "citation_pattern": _CITATION_PATTERN,
    "whole_pretreatment_pattern": _WHOLE_PRETREATMENT.pattern,
    "text_normalization": "existing_case_linkage_whitespace_normalized_text",
    "caption_signal_scope": "caption_statement_scope_unresolved; whole_figure_pre_treatment_assertion_separate",
    "xref_scope": "unique_ordered_literal_matches_inside_figure_citations; ambiguous_matches_unused",
    "sentence_scope": "containing_sentence; one_preceding_sentence_for_citation_only_sentence",
    "multiple_figure_sentence": "record_but_do_not_apply_its_phase_signals",
    "panel_scope": "negative_phase_excludes_whole_figure; positive_phase_does_not_prove_whole_figure",
    "compatible_labels": [["postoperative", "followup"]],
    "current_presentation": "not_pre_treatment; historical_plus_current_is_mixed",
    "diagnostic_purpose": "intent_only_not_treatment_timing",
    "narrative_order": "never_used_as_chronology",
    "default_unknown": "retain_with_unknown_timing",
    "strict_unknown": "exclude",
}
# Compatibility alias: cohort v1-v3 bind this identity for the unchanged xref
# parser. New phase contracts must use PHASE_RULES_SHA256_BY_VERSION instead.
PHASE_RULES_SHA256 = _digest(_RULESET)
LEGACY_PHASE_RULES_SHA256 = PHASE_RULES_SHA256
PHASE_RULES_SHA256_BY_VERSION = {
    LEGACY_CASE_PHASE_VERSION: PHASE_RULES_SHA256,
    CASE_PHASE_VERSION: _digest({
        **_RULESET,
        "version": CASE_PHASE_VERSION,
        "patterns": _PATTERNS_V2,
        "biopsy_modifier_scope": "at_most_three_literal_bone_core_needle_modifiers",
        "before_biopsy_scope": "biopsy_match_contained_in_explicit_before_phrase_is_not_a_procedure_signal",
    }),
    JATS_DOM_CASE_PHASE_VERSION: _digest({
        **_RULESET,
        "version": JATS_DOM_CASE_PHASE_VERSION,
        "patterns": _PATTERNS_V2,
        "biopsy_modifier_scope": "at_most_three_literal_bone_core_needle_modifiers",
        "before_biopsy_scope": "biopsy_match_contained_in_explicit_before_phrase_is_not_a_procedure_signal",
        "xref_scope": "dom_ast_exact_xref_spans_with_tail_offset_slice",
        "panel_slice_chars": PANEL_SLICE_CHARS,
    }),
}


def _sentences(text: str, citations: list[tuple[int, int]]) -> list[tuple[int, int]]:
    spans, start = [], 0
    for match in re.finditer(r"[.!?](?=\s|[A-Z]|$)", text):
        if any(a <= match.start() < b for a, b in citations):
            continue
        end = match.end()
        if text[start:end].strip():
            spans.append((start, end))
        start = end
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _body_scopes_from_spans(linkage: dict, paragraphs: dict[str, dict], grouped: dict[str, list[dict]],
                            citations_by_paragraph: dict[str, list[tuple[int, int]]]) -> tuple[dict[str, list[dict]], list[dict]]:
    scopes, blind_spots = defaultdict(list), []
    spans_by_paragraph = defaultdict(list)
    if isinstance(linkage.get("xref_spans"), list):
        for entry in linkage["xref_spans"]:
            spans_by_paragraph[entry["paragraph_locator"]].append(entry)
    for locator, refs in grouped.items():
        text = paragraphs[locator]["text"]
        citations = citations_by_paragraph[locator]
        entries = spans_by_paragraph.get(locator)
        if not entries:
            nodes = {}
            for ref in refs:
                node = nodes.setdefault(ref["xref_locator"], {
                    "rids": [],
                    "span": ref["xref_span"],
                    "xref_text": ref["xref_text"],
                })
                node["rids"].append(ref["figure_id"])
            entries = [
                {
                    "paragraph_locator": locator,
                    "xref_locator": node_locator,
                    "rids": node["rids"],
                    "span": node["span"],
                    "xref_text": node["xref_text"],
                }
                for node_locator, node in nodes.items()
            ]
        sentences = _sentences(text, citations)
        resolved = []
        for entry in entries:
            a, b = entry["span"]
            resolved.append((entry, (a, b)))
        for entry, (a, b) in resolved:
            index = next((i for i, (start, end) in enumerate(sentences) if start <= a < end), None)
            if index is None:
                continue
            start, end = sentences[index]
            rest = text[start:a] + text[b:end]
            rest = re.sub(r"\b(?:figures?|figs?)\b", "", rest, flags=re.I)
            if not re.search(r"[a-z]", rest, re.I) and index:
                start = sentences[index - 1][0]
            target_ids = {
                rid
                for other, (c, _) in resolved
                if start <= c < end
                for rid in other["rids"]
            }
            panel_limited = is_panel_limited(entry["xref_text"], text, (a, b))
            use = len(target_ids) == 1
            scope = {
                "paragraph_locator": locator,
                "paragraph_sha256": _sha(text.encode()),
                "xref_locator": entry["xref_locator"],
                "xref_text": entry["xref_text"],
                "xref_span": [a, b],
                "sentence_span": [start, end],
                "text": text[start:end],
                "figure_ids_in_sentence": sorted(target_ids),
                "phase_signals_used": use,
                "scope_coverage": "panel_limited" if panel_limited else "whole_figure_reference",
            }
            if not use:
                blind_spots.append({
                    "paragraph_locator": locator,
                    "xref_locator": entry["xref_locator"],
                    "figure_ids": sorted(target_ids),
                    "reason": "multiple_figures_in_same_sentence",
                })
            for rid in entry["rids"]:
                scopes[rid].append(scope)
    return dict(scopes), blind_spots


def _body_scopes(linkage: dict, *, version: str = CASE_PHASE_VERSION) -> tuple[dict[str, list[dict]], list[dict]]:
    """Bind xref locations to normalized paragraphs using versioned matching rules.

    Legacy v1/v2 bind only unambiguous literal xref text inside figure citations.
    v3 consumes DOM AST ``xref_spans`` (or per-binding ``xref_span``) directly
    and classifies ``panel_limited`` from ``text[end:end+24]``.
    """
    references = linkage.get("figure_reference_bindings")
    if references is None:
        return {}, [{"reason": "legacy_linkage_has_no_exact_xref_receipts"}]
    paragraphs = {p["locator"]: p for p in linkage["reference_only_paragraphs"]}
    grouped = defaultdict(list)
    for reference in references:
        grouped[reference["paragraph_locator"]].append(reference)
    if version == JATS_DOM_CASE_PHASE_VERSION and (
        isinstance(linkage.get("xref_spans"), list)
        or (references and all("xref_span" in ref for ref in references))
    ):
        citations_by_paragraph = {
            locator: [m.span() for m in _CITATION.finditer(paragraphs[locator]["text"])]
            for locator in grouped
        }
        return _body_scopes_from_spans(linkage, paragraphs, grouped, citations_by_paragraph)
    scopes, blind_spots = defaultdict(list), []
    for locator, refs in grouped.items():
        text = paragraphs[locator]["text"]
        citations = [m.span() for m in _CITATION.finditer(text)]
        nodes = {}
        for ref in refs:
            node = nodes.setdefault(ref["xref_locator"], {"references": [], "text": ref["xref_text"]})
            node["references"].append(ref)
        by_text = defaultdict(list)
        for node_locator, node in nodes.items():
            by_text[node["text"]].append((node_locator, node))
        matched = {}
        for literal, entries in by_text.items():
            pattern = re.compile(r"(?<!\w)" + re.escape(literal) + r"(?!\w)") if literal else None
            matches = [m.span() for m in pattern.finditer(text)
                       if any(a <= m.start() and m.end() <= b for a, b in citations)] if pattern else []
            # The same displayed label can occur several times; bind in document
            # xref order only when every occurrence is accounted for exactly.
            if len(matches) != len(entries):
                for node_locator, node in entries:
                    blind_spots.append({"paragraph_locator": locator, "xref_locator": node_locator,
                                        "figure_ids": [r["figure_id"] for r in node["references"]],
                                        "reason": "xref_text_not_uniquely_matched_in_figure_citations"})
                continue
            for (node_locator, node), match in zip(entries, matches, strict=True):
                matched[node_locator] = (node, match)
        ordered = [(r["xref_locator"], matched[r["xref_locator"]][1]) for r in refs if r["xref_locator"] in matched]
        if any(a[1][0] > b[1][0] for a, b in zip(ordered, ordered[1:])):
            blind_spots.append({"paragraph_locator": locator, "figure_ids": sorted({r["figure_id"] for r in refs}),
                                "reason": "xref_text_order_disagrees_with_source_receipt"})
            continue
        sentences = _sentences(text, citations)
        for node_locator, (node, (a, b)) in matched.items():
            index = next((i for i, (start, end) in enumerate(sentences) if start <= a < end), None)
            if index is None:
                continue
            start, end = sentences[index]
            rest = text[start:a] + text[b:end]
            rest = re.sub(r"\b(?:figures?|figs?)\b", "", rest, flags=re.I)
            if not re.search(r"[a-z]", rest, re.I) and index:
                start = sentences[index - 1][0]
            target_ids = {r["figure_id"] for other, (_, (c, _)) in matched.items()
                          if start <= c < end for r in nodes[other]["references"]}
            own_citation = next((text[c:d] for c, d in citations if c <= a and b <= d), "")
            panel_limited = bool(re.search(r"\d+[a-z]\b|\b\d+\s+[a-z]\b", own_citation, re.I))
            use = len(target_ids) == 1
            scope = {"paragraph_locator": locator, "paragraph_sha256": _sha(text.encode()),
                     "xref_locator": node_locator, "xref_text": node["text"], "xref_span": [a, b],
                     "sentence_span": [start, end], "text": text[start:end],
                     "figure_ids_in_sentence": sorted(target_ids), "phase_signals_used": use,
                     "scope_coverage": "panel_limited" if panel_limited else "whole_figure_reference"}
            if not use:
                blind_spots.append({"paragraph_locator": locator, "xref_locator": node_locator,
                                    "figure_ids": sorted(target_ids), "reason": "multiple_figures_in_same_sentence"})
            for ref in node["references"]:
                scopes[ref["figure_id"]].append(scope)
    return dict(scopes), blind_spots


def _signals(text: str, *, origin: str, locator: str, offset: int = 0, coverage: str = "whole_figure",
             version: str = CASE_PHASE_VERSION) -> list[dict]:
    signals = [{"rule_id": name, "origin": origin, "locator": locator,
             "span": [offset + m.start(), offset + m.end()], "text": m.group(), "scope_coverage": coverage}
            for name, rule in _RULES_BY_VERSION[version].items() for m in rule.finditer(text)]
    if version == LEGACY_CASE_PHASE_VERSION:
        return signals
    # "CT obtained before CT-guided bone biopsy" describes a prior examination,
    # not a picture acquired during that procedure. Do not suppress independent
    # procedure signals elsewhere in the same sentence/caption.
    before_spans = [s["span"] for s in signals if s["rule_id"] == "pre_treatment"
                    and re.match(r"before\b", s["text"], re.I)]
    return [s for s in signals if s["rule_id"] != "biopsy" or not any(
        start <= s["span"][0] and s["span"][1] <= end for start, end in before_spans)]


def _phase_labels(signals: list[dict]) -> set[str]:
    labels = {s["rule_id"] for s in signals} - {"contrast_condition", "diagnostic_purpose"}
    if "current_presentation" in labels and "historical" not in labels:
        labels.remove("current_presentation")
    return labels


def _families(labels: set[str]) -> set[str]:
    labels = set(labels)
    if "followup" in labels:
        labels.discard("postoperative")
    return labels


def _figure_receipt(figure: dict, bindings: list[dict], scopes: list[dict], blind_spots: list[dict],
                    *, version: str = CASE_PHASE_VERSION) -> dict:
    caption = figure["caption"]
    cap = _signals(caption, origin="caption", locator=figure["figure_locator"] + "/caption",
                   coverage="caption_statement_scope_unresolved", version=version)
    body = [s for scope in scopes if scope["phase_signals_used"] for s in _signals(
        scope["text"], origin="xref_body_sentence", locator=scope["paragraph_locator"],
        offset=scope["sentence_span"][0], coverage=scope["scope_coverage"], version=version)]
    cap_labels, body_labels = _phase_labels(cap), _phase_labels(body)
    labels = cap_labels | body_labels
    families = _families(labels)
    whole_pre = bool(_WHOLE_PRETREATMENT.search(caption)) or any(
        s["rule_id"] == "pre_treatment" and s["scope_coverage"] == "whole_figure_reference" for s in body)
    # A positive panel-specific timing claim does not cover the entire figure.
    if families == {"pre_treatment"} and not whole_pre:
        status = "unknown"
    elif len(families) > 1:
        independently_incompatible = (len(_families(cap_labels)) <= 1 and len(_families(body_labels)) <= 1
                                      and bool(cap_labels) and bool(body_labels))
        status = "conflicted" if independently_incompatible else "mixed"
    elif not families:
        status = "unknown"
    else:
        status = {"pre_treatment": "diagnostic", "biopsy": "procedural"}.get(next(iter(families)), next(iter(families)))
    eligible = status in {"diagnostic", "unknown"}
    return {
        "figure_id": figure["figure_id"], "figure_locator": figure["figure_locator"],
        "caption": caption, "caption_sha256": _sha(caption.encode()), "modality": figure["modality"],
        "image_indices": [b["image_index"] for b in bindings], "image_sha256": figure["image_sha256"],
        "status": status, "phase_labels": sorted(labels), "whole_figure_pre_treatment_assertion": whole_pre,
        "diagnostic_intent_asserted": any(s["rule_id"] == "diagnostic_purpose" for s in cap + body),
        "signals": cap + body, "xref_scopes": scopes,
        "body_scope_blind_spots": [s for s in blind_spots if "figure_ids" not in s or figure["figure_id"] in s["figure_ids"]],
        "policy_eligibility": {"exclude_explicit_non_diagnostic": eligible,
                               "strict_pre_treatment": status == "diagnostic"},
        "same_encounter": "not_established",
    }


def build_phase_receipt(record: EvidenceRecord, *, version: str = CASE_PHASE_VERSION) -> dict:
    """Derive an immutable-quality receipt without editing the record or XML."""
    if not isinstance(version, str) or version not in SUPPORTED_CASE_PHASE_VERSIONS:
        raise ValueError("unsupported case phase receipt version")
    verify_case_linkage(record)
    linkage = record.metadata.get("case_linkage")
    if not isinstance(linkage, dict):
        raise ValueError("phase receipts require a validated single-case linkage")
    scopes, blind_spots = _body_scopes(linkage, version=version)
    figures = [_figure_receipt(f, [b for b in linkage["image_bindings"] if b["figure_id"] == f["figure_id"]],
                               scopes.get(f["figure_id"], []), blind_spots, version=version) for f in linkage["figures"]]
    receipt = {
        "version": version, "rules_sha256": PHASE_RULES_SHA256_BY_VERSION[version],
        "evidence_id": record.id, "source_id": record.source_id,
        "case_linkage_version": linkage["version"], "case_linkage_sha256": linkage["linkage_sha256"],
        "xml_sha256": linkage["xml_sha256"], "figure_receipts": figures,
        "policy_image_indices": {policy: [i for f in figures if f["policy_eligibility"][policy]
                                           for i in f["image_indices"]] for policy in _POLICIES},
        "same_encounter": "not_established", "clinical_truth_validated": False,
        "unknown_policy": "default_retains_unknown_without_asserting_diagnostic_or_pretreatment_timing",
        "limitations": ["Only explicit source wording is classified; narrative order is not acquisition chronology.",
                        "Unknown timing is retained only under the default exclusion policy.",
                        "Body sentence evidence is unused when literal xref binding is ambiguous.",
                        "Any explicit excluded phase in a panel excludes its entire original figure.",
                        "Retained multimodal figures do not establish a shared examination date."],
    }
    receipt["receipt_sha256"] = _digest(receipt)
    return receipt


def verify_phase_receipt(record: EvidenceRecord, receipt: dict) -> None:
    """Recompute all classifications and bindings; a recomputed hash is insufficient."""
    if not isinstance(receipt, dict):
        raise ValueError("case phase receipt must be an object")
    expected = build_phase_receipt(record, version=receipt.get("version"))
    try:
        matches = isinstance(receipt, dict) and _digest(receipt) == _digest(expected)
    except (ValueError, TypeError):
        matches = False
    if not matches:
        raise ValueError("case phase receipt does not match recomputed source evidence and rules")


def eligible_image_indices(record: EvidenceRecord, receipt: dict,
                           policy: str = "exclude_explicit_non_diagnostic") -> list[int]:
    if policy not in _POLICIES:
        raise ValueError("unsupported case phase selection policy")
    verify_phase_receipt(record, receipt)
    return list(receipt["policy_image_indices"][policy])
