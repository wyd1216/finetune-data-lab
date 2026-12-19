"""Opt-in, recomputable whole-figure radiology gate above frozen case linkage.

The historical ``figure_modality`` interpretation remains unchanged.  This gate
rejects an entire original figure when its caption identifies unsupported
macroscopic/pathology panels; it never crops, relabels or edits source evidence.
Caption eligibility is neither an image classifier nor medical validation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from . import case_evidence
from .models import EvidenceRecord

WHOLE_FIGURE_GATE_VERSION = "whole-figure-radiology-1"

# These are positive mentions of unsupported content, including the previously
# missed noun "macroscopy" and stain names that do not contain "histology".
# A bare "biopsy" is intentionally absent: MRI obtained before biopsy is still
# MRI; acquisition/treatment purpose has a separate phase contract.
_UNSUPPORTED_PATTERNS = {
    "macroscopic_content": r"\bmacroscop(?:y|ic(?:al(?:ly)?)?)\b",
    "gross_content": r"\bgross[\s-]+(?:specimens?|patholog\w*|sections?|appearances?|images?|views?|pictures?|photographs?)\b",
    "haematoxylin_stain": r"\bh(?:ae|e)matoxylin(?:e)?\b",
    "he_stain_abbreviation": (r"\bH\s*(?:&|/|and)\s*E\b|"
                               r"\bH\.\s*E\.?(?=\s*(?:stain\w*\b|[([{,;.]|$))|"
                               r"\bH\s+E\s+stain\w*\b"),
    "eosin_stain": r"\beosin(?:e)?[\s-]+(?:stain(?:ing|ed|s)?|sections?)\b",
    "microscopic_content": r"\b(?:microscopy|microscopic(?:al(?:ly)?)?|micrographs?|immunohistochem\w*|immunostain\w*)\b",
}
_UNSUPPORTED_RULES = {name: re.compile(pattern, re.I)
                      for name, pattern in _UNSUPPORTED_PATTERNS.items()}

# A bounded absence phrase is context, not a displayed pathology panel.  The
# right boundary forbids silently masking "no histology available (B)" or a
# longer unrecognized construction.  Every ignored span remains in the receipt.
# This does not mask a different positive mention elsewhere in the caption.
_ABSENT_HISTOLOGY_PATTERN = (
    r"\bno\s+(?:histology|histopathology)\s+(?:(?:is|was)\s+)?available\b"
    r"(?=\s*(?:[.;,!?]|$))"
)
_ABSENT_HISTOLOGY = re.compile(_ABSENT_HISTOLOGY_PATTERN, re.I)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _digest(value) -> str:
    return _sha(json.dumps(value, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode())


WHOLE_FIGURE_GATE_RULES_SHA256 = _digest({
    "version": WHOLE_FIGURE_GATE_VERSION,
    "unsupported_patterns": _UNSUPPORTED_PATTERNS,
    "absent_histology_pattern": _ABSENT_HISTOLOGY_PATTERN,
    "base_interpretation": "frozen_case_evidence.figure_modality",
    "base_component_sha256": _sha(Path(case_evidence.__file__).read_bytes()),
    "text_scope": "original_whitespace_normalized_caption_only",
    "absence_scope": "only_exact_bounded_no_histology_available_phrase",
    "panel_policy": "one_unsupported_panel_excludes_entire_original_figure",
    "modality_policy": "one_supported_modality_matching_original_linkage",
    "body_policy": "body_not_used_to_assign_figure_content",
    "image_policy": "no_cropping_no_reordering_no_synthetic_patient_identity",
})

_RECEIPT_FIELDS = (
    "version", "rules_sha256", "schema_sha256", "evidence_id", "source_id",
    "case_linkage_version", "case_linkage_sha256", "xml_sha256",
    "figure_receipts", "eligible_image_indices", "clinical_truth_validated",
    "limitations", "receipt_sha256",
)
_FIGURE_FIELDS = (
    "figure_id", "figure_locator", "caption_sha256", "image_indices",
    "image_sha256", "case_linkage_modality", "modality", "eligible", "reason",
    "unsupported_signals", "ignored_background",
)
WHOLE_FIGURE_GATE_SCHEMA_SHA256 = _digest({
    "version": WHOLE_FIGURE_GATE_VERSION,
    "receipt_fields": _RECEIPT_FIELDS, "figure_fields": _FIGURE_FIELDS,
    "signal_fields": ["rule_id", "span", "text"],
    "signal_span": "two_original_caption_character_offsets_start_inclusive_end_exclusive",
    "image_indices": "original_case_linkage_image_order_not_reindexed",
    "field_validation": "exact_recomputation_from_validated_case_linkage",
})


def figure_gate_contract(*, version: str = WHOLE_FIGURE_GATE_VERSION) -> dict:
    """Implementation identity for explicit new-run fingerprints, never legacy defaults."""
    if version != WHOLE_FIGURE_GATE_VERSION:
        raise ValueError("unsupported whole-figure gate version")
    return {"version": version, "rules_sha256": WHOLE_FIGURE_GATE_RULES_SHA256,
            "schema_sha256": WHOLE_FIGURE_GATE_SCHEMA_SHA256,
            "implementation_sha256": _sha(Path(__file__).read_bytes()),
            "legacy_case_evidence_sha256": _sha(Path(case_evidence.__file__).read_bytes())}


def inspect_figure_caption(caption: str) -> dict:
    """Return a deterministic caption decision; unknown wording stays unknown.

    ``ignored_background`` records the few absence phrases excluded from content
    detection.  Offsets always index the original caption, including after masking.
    """
    if not isinstance(caption, str) or not caption.strip():
        return {"modality": None, "eligible": False,
                "reason": "missing_figure_caption", "unsupported_signals": [],
                "ignored_background": []}
    ignored = [{"rule_id": "explicit_histology_unavailable", "span": list(m.span()),
                "text": m.group()} for m in _ABSENT_HISTOLOGY.finditer(caption)]
    masked = list(caption)
    for row in ignored:
        start, end = row["span"]
        masked[start:end] = " " * (end - start)
    masked_caption = "".join(masked)
    signals = [{"rule_id": name, "span": list(match.span()), "text": match.group()}
               for name, rule in _UNSUPPORTED_RULES.items()
               for match in rule.finditer(masked_caption)]
    signals.sort(key=lambda row: (row["span"], row["rule_id"]))
    modality = case_evidence.figure_modality(masked_caption)
    eligible = modality is not None and not signals
    return {"modality": modality if eligible else None, "eligible": eligible,
            "reason": ("unsupported_explicit_figure_content" if signals else
                       "one_supported_caption_modality" if eligible else
                       "unsupported_or_ambiguous_whole_figure"),
            "unsupported_signals": signals, "ignored_background": ignored}


def safe_figure_modality(caption: str) -> str | None:
    """New opt-in collection entry; historical ``figure_modality`` is unchanged."""
    return inspect_figure_caption(caption)["modality"]


def build_figure_gate_receipt(record: EvidenceRecord, *,
                              version: str = WHOLE_FIGURE_GATE_VERSION,
                              article_xml: bytes | None = None) -> dict:
    """Bind whole-original-figure decisions to portable source/image evidence."""
    if version != WHOLE_FIGURE_GATE_VERSION:
        raise ValueError("unsupported whole-figure gate version")
    case_evidence.verify_case_linkage(record, article_xml)
    linkage = record.metadata.get("case_linkage")
    if not isinstance(linkage, dict):
        raise ValueError("whole-figure gate requires validated case linkage")
    figures = []
    for figure in linkage["figures"]:
        bindings = [row for row in linkage["image_bindings"]
                    if row["figure_id"] == figure["figure_id"]]
        decision = inspect_figure_caption(figure["caption"])
        if decision["eligible"] and decision["modality"] != figure["modality"]:
            decision = {**decision, "eligible": False,
                        "reason": "case_linkage_modality_disagreement"}
        figures.append({"figure_id": figure["figure_id"],
                        "figure_locator": figure["figure_locator"],
                        "caption_sha256": _sha(figure["caption"].encode()),
                        "image_indices": [row["image_index"] for row in bindings],
                        "image_sha256": [row["sha256"] for row in bindings],
                        "case_linkage_modality": figure["modality"], **decision})
    receipt = {
        "version": version, "rules_sha256": WHOLE_FIGURE_GATE_RULES_SHA256,
        "schema_sha256": WHOLE_FIGURE_GATE_SCHEMA_SHA256,
        "evidence_id": record.id, "source_id": record.source_id,
        "case_linkage_version": linkage["version"],
        "case_linkage_sha256": linkage["linkage_sha256"],
        "xml_sha256": linkage["xml_sha256"], "figure_receipts": figures,
        "eligible_image_indices": [index for figure in figures if figure["eligible"]
                                   for index in figure["image_indices"]],
        "clinical_truth_validated": False,
        "limitations": [
            "Caption-based exclusion is not visual image classification or medical truth.",
            "Only supported literal caption constructions are recognized.",
            "A rejected panel rejects its entire original figure; no panel cropping.",
            "Timing, cohort, lesion association and answer support require separate gates.",
        ],
    }
    receipt["receipt_sha256"] = _digest(receipt)
    return receipt


def verify_figure_gate_receipt(record: EvidenceRecord, receipt: dict,
                               *, article_xml: bytes | None = None) -> None:
    """Recompute decisions and all bindings; rehashing fabricated fields fails."""
    if not isinstance(receipt, dict):
        raise ValueError("whole-figure gate receipt must be an object")
    expected = build_figure_gate_receipt(record, version=receipt.get("version"),
                                         article_xml=article_xml)
    try:
        matches = _digest(receipt) == _digest(expected)
    except (ValueError, TypeError):
        matches = False
    if not matches:
        raise ValueError("whole-figure gate receipt disagrees with source evidence and rules")


def eligible_figure_image_indices(record: EvidenceRecord, receipt: dict) -> list[int]:
    """Return original image indices only after complete receipt verification."""
    verify_figure_gate_receipt(record, receipt)
    return list(receipt["eligible_image_indices"])


def figure_gate_contract_v2(
    *,
    upstream_semantic_sha256: dict[str, str] | str | None = None,
) -> dict:
    """Additive v2 semantic contract decoupling rules from raw file SHA-256 locks.

    Leaves v1 ``WHOLE_FIGURE_GATE_RULES_SHA256`` and ``figure_gate_contract()`` untouched.
    """
    from .ledger_sqlite import semantic_contract_v2

    rules = {
        "unsupported_patterns": _UNSUPPORTED_PATTERNS,
        "absent_histology_pattern": _ABSENT_HISTOLOGY_PATTERN,
        "panel_policy": "one_unsupported_panel_excludes_entire_original_figure",
        "modality_policy": "one_supported_modality_matching_original_linkage",
        "body_policy": "body_not_used_to_assign_figure_content",
        "image_policy": "no_cropping_no_reordering_no_synthetic_patient_identity",
    }
    schema = {
        "receipt_fields": list(_RECEIPT_FIELDS),
        "figure_fields": list(_FIGURE_FIELDS),
    }
    return semantic_contract_v2(
        contract_version="whole-figure-radiology-2",
        rules=rules,
        schema=schema,
        upstream_semantic_sha256=upstream_semantic_sha256,
        impl_paths=(Path(__file__), Path(case_evidence.__file__)),
    )
