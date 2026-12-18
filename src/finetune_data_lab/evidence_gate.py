"""Optional rejection before visual review, for QA without a revision round."""
from .claim_quality import ClaimJudgment, validate_claim_judgment
from .models import Judgment

POLICY = "evidence-first-1"


def check_policy(enabled: bool, generation_policy: str) -> str | None:
    if enabled and generation_policy != "legacy":
        raise ValueError("Evidence-first cannot provide both reviews required for revision")
    return POLICY if enabled else None


def early_rejection(qa, evidence: Judgment) -> dict | None:
    """Only reject conditions that no visual judgment can overturn.

    A text-only judge's visually_answerable flag has no role in acceptance.
    Keep the actual evidence response, never synthesize a missing visual score.
    """
    failures = [key for key in ("evidence_supported", "answer_consistent", "task_relevant")
                if not getattr(evidence, key)]
    if evidence.question_quality < 4:
        failures.append("question_quality")
    issue = None
    if isinstance(evidence, ClaimJudgment):
        issue = validate_claim_judgment(qa, evidence)
        for key in ("evidence_supported", "answer_consistent"):
            if key not in failures and any(not getattr(c, key) for c in evidence.claims):
                failures.append(key)
    if not failures and not issue:
        return None
    return {"qa": qa.model_dump(mode="json"), "evidence_judgment": evidence.model_dump(mode="json"),
            "reason": issue or "evidence_gate_failed", "visual_review": "not_requested",
            "evidence_failures": failures}
