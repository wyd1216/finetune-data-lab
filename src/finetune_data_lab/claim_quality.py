"""Versioned per-image claims; original annotations are never rewritten.

Text identity and image bindings are engineering checks. Model judgments remain
fallible, and neither this contract nor agreement establishes medical truth.
"""
from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import Field

from .case_evidence import verify_case_linkage
from .models import EvidenceRecord, ImageRef, Judgment, StrictModel

CLAIM_QUALITY_VERSION = "image-claims-1"
CLINICAL_CLAIM_QUALITY_VERSION = "image-claims-2"
CLAIM_QUALITY_VERSIONS = {CLAIM_QUALITY_VERSION, CLINICAL_CLAIM_QUALITY_VERSION}
Index = Annotated[int, Field(strict=True, ge=0, le=7)]


class EvidenceSpan(StrictModel):
    figure_id: str = Field(min_length=1)
    start: int = Field(strict=True, ge=0)
    end: int = Field(strict=True, gt=0)
    quote: str = Field(min_length=1)


class AnswerClaim(StrictModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,40}$")
    text: str = Field(min_length=1)
    image_indices: list[Index] = Field(min_length=1, max_length=8)
    evidence: list[EvidenceSpan] = Field(min_length=1, max_length=8)


class ClaimQA(StrictModel):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    labels: list[str] = Field(min_length=1, max_length=12)
    image_indices: list[Index] = Field(min_length=2, max_length=8)
    claims: list[AnswerClaim] = Field(min_length=2, max_length=8)


class QuotedEvidence(StrictModel):
    figure_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class ProposedClaim(StrictModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,40}$")
    text: str = Field(min_length=1)
    image_indices: list[Index] = Field(min_length=1, max_length=8)
    evidence: list[QuotedEvidence] = Field(min_length=1, max_length=8)


class ProposedQA(StrictModel):
    question: str = Field(min_length=1)
    labels: list[str] = Field(min_length=1, max_length=12)
    claims: list[ProposedClaim] = Field(min_length=2, max_length=8)


class GenerationClaim(StrictModel):
    relevant: bool
    pairs: list[ProposedQA] = Field(default_factory=list, max_length=4)


class ClaimVerdict(StrictModel):
    claim_id: str = Field(min_length=1)
    evidence_supported: bool
    visually_answerable: bool
    answer_consistent: bool
    reason: str = Field(min_length=1)


class ClaimJudgment(Judgment):
    claims: list[ClaimVerdict] = Field(min_length=2, max_length=8)


class AcceptedClaimSample(StrictModel):
    id: str
    evidence_id: str
    split: Literal["train", "validation", "test"]
    images: list[ImageRef] = Field(min_length=2)
    qa: ClaimQA
    judgment: Judgment


class ClaimQA2(ClaimQA):
    """Visible lesion observations from one or more supported radiology images."""
    image_indices: list[Index] = Field(min_length=1, max_length=8)
    claims: list[AnswerClaim] = Field(min_length=1, max_length=8)


class ProposedQA2(ProposedQA):
    claims: list[ProposedClaim] = Field(min_length=1, max_length=8)


class GenerationClaim2(GenerationClaim):
    pairs: list[ProposedQA2] = Field(default_factory=list, max_length=4)


class ClaimJudgment2(ClaimJudgment):
    claims: list[ClaimVerdict] = Field(min_length=1, max_length=8)


class AcceptedClaimSample2(AcceptedClaimSample):
    images: list[ImageRef] = Field(min_length=1)
    qa: ClaimQA2


def claim_types(contract: str = CLAIM_QUALITY_VERSION) -> dict:
    if contract == CLAIM_QUALITY_VERSION:
        return {"qa": ClaimQA, "proposal": ProposedQA, "generation": GenerationClaim,
                "judgment": ClaimJudgment, "sample": AcceptedClaimSample}
    if contract == CLINICAL_CLAIM_QUALITY_VERSION:
        return {"qa": ClaimQA2, "proposal": ProposedQA2, "generation": GenerationClaim2,
                "judgment": ClaimJudgment2, "sample": AcceptedClaimSample2}
    raise ValueError("unknown_image_claim_contract")


def claim_modalities_sufficient(modalities, contract: str = CLAIM_QUALITY_VERSION) -> bool:
    claim_types(contract)
    modalities = set(modalities)
    if contract == CLINICAL_CLAIM_QUALITY_VERSION:
        return bool(modalities) and modalities <= {"XR", "CT", "MRI"}
    return "XR" in modalities and len(modalities) >= 2


def resolve_proposal(record: EvidenceRecord, proposal: ProposedQA, *,
                     contract: str = CLAIM_QUALITY_VERSION) -> ClaimQA:
    """Resolve unique literal quotes into offsets without asking a model to count.

    The delivered answer is exactly the claims, so free-floating answer text cannot
    evade per-claim review. Duplicate/ambiguous quotes are rejected, not guessed.
    """
    verify_case_linkage(record)
    figures = {row["figure_id"]: row for row in record.metadata["case_linkage"]["figures"]}
    claims = []
    for proposed in proposal.claims:
        spans = []
        for quoted in proposed.evidence:
            if quoted.figure_id not in figures:
                raise ValueError("claim_unknown_figure")
            caption = figures[quoted.figure_id]["caption"]
            start = caption.find(quoted.quote)
            if start < 0:
                raise ValueError("claim_quote_not_verbatim")
            if caption.find(quoted.quote, start + 1) >= 0:
                raise ValueError("claim_quote_ambiguous")
            spans.append(EvidenceSpan(figure_id=quoted.figure_id, start=start,
                                      end=start + len(quoted.quote), quote=quoted.quote))
        claims.append(AnswerClaim(id=proposed.id, text=proposed.text,
                                 image_indices=proposed.image_indices, evidence=spans))
    qa = claim_types(contract)["qa"](question=proposal.question, answer="\n".join(c.text for c in claims),
                 labels=proposal.labels, claims=claims,
                 image_indices=sorted({i for c in claims for i in c.image_indices}))
    issue = validate_claim_qa(record, qa, contract=contract)
    if issue:
        raise ValueError(issue)
    return qa


def validate_claim_qa(record: EvidenceRecord, qa: ClaimQA, *,
                      contract: str = CLAIM_QUALITY_VERSION) -> str | None:
    """Check exact spans, complete answer/image coverage, and multimodal scope."""
    claim_types(contract)
    try:
        verify_case_linkage(record)
        linkage = record.metadata["case_linkage"]
    except (ValueError, KeyError, TypeError):
        return "claim_requires_valid_case_linkage"
    if (linkage.get("version") == "pmc-single-case-4") != (contract == CLINICAL_CLAIM_QUALITY_VERSION):
        return "claim_case_linkage_contract_mismatch"
    if qa.image_indices != sorted(set(qa.image_indices)) or any(i >= len(record.images) for i in qa.image_indices):
        return "claim_image_indices_invalid"
    if len({c.id for c in qa.claims}) != len(qa.claims):
        return "claim_duplicate_ids"
    if qa.answer != "\n".join(c.text for c in qa.claims):
        return "claim_answer_coverage_mismatch"
    for text in [qa.question, qa.answer, *qa.labels]:
        if not text.strip():
            return "claim_empty_text"
        if re.search(r"<\|[^>]*\|>|\[/?INST\]|<image>|</?s>", text):
            return "claim_special_token"
    bindings = {row["image_index"]: row for row in linkage["image_bindings"]}
    figures = {row["figure_id"]: row for row in linkage["figures"]}
    # This first recipe explicitly targets XR plus CT/MRI. Other tasks need a
    # separately versioned recipe rather than silently changing this boundary.
    modalities = {bindings[i]["modality"] for i in qa.image_indices}
    if not claim_modalities_sufficient(modalities, contract):
        return ("claim_requires_supported_radiology_evidence" if contract == CLINICAL_CLAIM_QUALITY_VERSION
                else "claim_requires_xr_and_cross_modal_evidence")
    covered = set()
    for claim in qa.claims:
        if (claim.image_indices != sorted(set(claim.image_indices))
                or not set(claim.image_indices).issubset(qa.image_indices)):
            return "claim_image_indices_invalid"
        if not claim.text.strip():
            return "claim_empty_text"
        figure_ids = {bindings[i]["figure_id"] for i in claim.image_indices}
        if {span.figure_id for span in claim.evidence} != figure_ids:
            return "claim_figure_image_mismatch"
        identities = set()
        for span in claim.evidence:
            caption = figures[span.figure_id]["caption"]
            if (span.start >= span.end or span.end > len(caption)
                    or caption[span.start:span.end] != span.quote or not span.quote.strip()):
                return "claim_quote_offset_mismatch"
            key = (span.figure_id, span.start, span.end)
            if key in identities:
                return "claim_duplicate_span"
            identities.add(key)
        covered.update(claim.image_indices)
    if covered != set(qa.image_indices):
        return "claim_unused_image"
    return None


def validate_claim_judgment(qa: ClaimQA, judgment: ClaimJudgment) -> str | None:
    if [row.claim_id for row in judgment.claims] != [claim.id for claim in qa.claims]:
        return "claim_judgment_coverage_mismatch"
    return None


def combine_claim_judgments(evidence: ClaimJudgment, visual: ClaimJudgment) -> Judgment:
    """Any negative claim fails the sample; averages never rescue a failed item."""
    if ([row.claim_id for row in evidence.claims] != [row.claim_id for row in visual.claims]
            or len({row.claim_id for row in evidence.claims}) != len(evidence.claims)):
        raise ValueError("claim_judgment_coverage_mismatch")
    return Judgment(
        evidence_supported=(evidence.evidence_supported and visual.evidence_supported
                            and all(c.evidence_supported for c in [*evidence.claims, *visual.claims])),
        visually_answerable=visual.visually_answerable and all(c.visually_answerable for c in visual.claims),
        answer_consistent=(evidence.answer_consistent and visual.answer_consistent
                           and all(c.answer_consistent for c in [*evidence.claims, *visual.claims])),
        task_relevant=evidence.task_relevant and visual.task_relevant,
        question_quality=min(evidence.question_quality, visual.question_quality),
        reason=f"Evidence: {evidence.reason}; Visual: {visual.reason}",
    )
