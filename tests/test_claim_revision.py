"""Synthetic single-round revision behavior; no medical accuracy claims."""
import copy
import json

import pytest

from finetune_data_lab.ai import BudgetExceeded, ModelError
from finetune_data_lab.case_phase import build_phase_receipt
from finetune_data_lab.claim_pipeline import (
    CLAIM_PROMPT_VERSION, CONSERVATIVE_GENERATION_POLICY, CONSERVATIVE_GENERATOR,
    EVIDENCE_JUDGE, GENERATOR, REVISION_GENERATOR, VISUAL_JUDGE,
    claim_candidate_signature, claim_generation_contract, claim_prompt_version,
    process_claim_record, validate_claim_generation_contract,
)
from finetune_data_lab.claim_quality import ClaimJudgment, GenerationClaim, ProposedQA, resolve_proposal
from finetune_data_lab.models import TaskSpec
from finetune_data_lab.storage import digest
from test_claim_quality import case_record, proposal, settings


def inputs():
    record = case_record()
    record.metadata["case_phase"] = build_phase_receipt(record)
    task = TaskSpec(description="Synthetic XR and CT/MRI observations", queries=["synthetic"],
                    language="Chinese", modality="XR CT MRI", disease="source scope only")
    config = settings().model_copy(update={"generation_policy": CONSERVATIVE_GENERATION_POLICY})
    return record, task, config


def initial():
    value = proposal().model_dump(mode="json")
    value["question"] = "What do XR, CT, and MRI show, including the reaction?"
    value["claims"].append({"id": "mr", "text": "MRI shows edema and a marked periosteal reaction.",
                             "image_indices": [2], "evidence": [{"figure_id": "F3",
                             "quote": "STIR and T1WI images show surrounding edema."}]})
    return ProposedQA.model_validate(value)


def generation(*pairs, relevant=True):
    return GenerationClaim(relevant=relevant, pairs=list(pairs))


class Runner:
    def __init__(self, generations=None, *, reject_questions=None, stop_before=None,
                 error_role=None, invalid_role=None, reject_all=False, budget_after_role=None):
        self.generations = list(generations if generations is not None else [generation(initial()), generation(proposal())])
        self.reject_questions = set(reject_questions if reject_questions is not None else [initial().question])
        self.stop_before = stop_before
        self.error_role = error_role
        self.invalid_role = invalid_role
        self.reject_all = reject_all
        self.budget_after_role = budget_after_role
        self.calls = []

    @property
    def stats(self):
        return {"backend": "fixture", "model_calls": len(self.calls)}

    def structured(self, role, system, user, schema, images=None):
        if self.stop_before is not None and len(self.calls) >= self.stop_before:
            raise BudgetExceeded("Synthetic limit before request")
        payload = json.loads(user)
        self.calls.append({"role": role, "system": system, "payload": payload,
                           "images": [image.sha256 for image in images or []]})
        if role == self.error_role:
            raise ModelError("Synthetic provider failure")
        if role == self.budget_after_role:
            raise BudgetExceeded("Synthetic charged request exceeded reservation")
        if schema is GenerationClaim:
            assert role == "generator"
            value = self.generations.pop(0)
            if isinstance(value, Exception):
                raise value
            return value
        assert schema is ClaimJudgment
        qa = payload.get("qa", payload)
        ids = [row["id"] for row in qa["claims"]]
        visual = role == "visual_judge"
        reject = visual and (self.reject_all or qa["question"] in self.reject_questions)
        result = ClaimJudgment.model_validate({
            "evidence_supported": True, "visually_answerable": visual, "answer_consistent": True,
            "task_relevant": True, "question_quality": 5, "reason": "Synthetic role feedback only.",
            "claims": [{"claim_id": key, "evidence_supported": not (reject and i == len(ids) - 1),
                        "visually_answerable": visual and not (reject and i == len(ids) - 1),
                        "answer_consistent": not (reject and i == len(ids) - 1),
                        "reason": "Synthetic uncertain detail." if reject and i == len(ids) - 1 else "Synthetic pass."}
                       for i, key in enumerate(ids)]})
        if role == self.invalid_role:
            result.claims[0].claim_id = "absent"
        return result


def test_policy_is_opt_in_with_frozen_legacy_prompt_and_new_contract():
    assert claim_generation_contract("legacy") is None
    assert claim_prompt_version("legacy") == CLAIM_PROMPT_VERSION
    contract = claim_generation_contract(CONSERVATIVE_GENERATION_POLICY)
    validate_claim_generation_contract(contract)
    assert contract["max_revision_rounds"] == 1
    assert contract["revision_scope"] == "per_original_candidate"
    assert contract["prompt_version"] != CLAIM_PROMPT_VERSION
    assert CONSERVATIVE_GENERATOR.startswith(GENERATOR)
    assert "TWO or THREE" in CONSERVATIVE_GENERATOR and "STIR/T1/T2" in CONSERVATIVE_GENERATOR
    assert "question and answer scope together" in REVISION_GENERATOR
    with pytest.raises(ValueError):
        validate_claim_generation_contract({**contract, "max_revision_rounds": 2})
    with pytest.raises(ValueError):
        claim_generation_contract("unknown")


def test_original_acceptance_does_not_trigger_revision():
    record, task, config = inputs()
    runner = Runner([generation(proposal())], reject_questions=[])
    result = process_claim_record(record, task, config, runner)
    assert len(result["accepted"]) == 1 and not result["revisions"]
    assert [c["role"] for c in runner.calls] == ["generator", "evidence_judge", "visual_judge"]
    assert result["generation_metrics"] == {"initial_pairs": 1, "initial_accepted": 1,
        "revision_pairs": 0, "revision_attempts": 0, "revision_accepted": 0}
    assert "revision_parent" not in result["checks"][0]


def test_real_rejection_then_fresh_revision_gets_complete_independent_reassessment(tmp_path):
    record, task, config = inputs()
    runner = Runner()
    result = process_claim_record(record, task, config, runner, tmp_path / "progress.json")
    assert [c["role"] for c in runner.calls] == ["generator", "evidence_judge", "visual_judge"] * 2
    assert runner.calls[0]["system"] == CONSERVATIVE_GENERATOR
    assert runner.calls[3]["system"] == REVISION_GENERATOR
    assert runner.calls[1]["system"] == runner.calls[4]["system"] == EVIDENCE_JUDGE
    assert runner.calls[2]["system"] == runner.calls[5]["system"] == VISUAL_JUDGE
    assert len(result["accepted"]) == 1 and len(result["rejected"]) == 1
    assert result["rejected"][0]["reason"] == "quality_gate_failed"
    assert result["accepted"][0]["qa"]["question"] != initial().question
    assert result["generation_metrics"] == {"initial_pairs": 1, "initial_accepted": 0,
        "revision_pairs": 1, "revision_attempts": 1, "revision_accepted": 1}
    parent = result["checks"][0]["revision_parent"]
    assert set(parent) == {"qa", "evidence_judgment", "visual_judgment"}
    assert result["checks"][0]["revision_parent_sha256"] == digest(parent["qa"])
    assert result["checks"][0]["revision_round"] == 1
    assert runner.calls[3]["payload"]["failure_feedback"]["visual_judgment"] == parent["visual_judgment"]
    for call in (runner.calls[4], runner.calls[5]):
        assert "failure_feedback" not in call["payload"] and "previous_candidate" not in call["payload"]
        assert "revision_parent" not in call["payload"]
    assert "captions" not in runner.calls[5]["payload"] and not runner.calls[4]["images"]
    assert len(runner.calls[3]["images"]) == 3 and len(runner.calls[5]["images"]) == 2
    assert "Biopsy reported" not in json.dumps([c["payload"] for c in runner.calls])
    replay = Runner([])
    assert process_claim_record(record, task, config, replay, tmp_path / "progress.json") == result
    assert replay.calls == []


def test_revised_rejection_never_triggers_a_second_revision():
    record, task, config = inputs()
    runner = Runner(reject_all=True)
    result = process_claim_record(record, task, config, runner)
    assert result["accepted"] == []
    assert len(runner.calls) == 6 and len(result["revisions"]) == 1
    assert result["revisions"][0]["status"] == "quality_rejected"
    assert len([r for r in result["rejected"] if r["reason"] == "quality_gate_failed"]) == 2
    assert result["generation_metrics"]["revision_accepted"] == 0


@pytest.mark.parametrize("failure", ["structure", "model_error", "invalid_judgment"])
def test_only_valid_two_judge_quality_rejections_can_trigger_revision(failure):
    record, task, config = inputs()
    candidate = initial()
    options = {}
    if failure == "structure":
        candidate.claims[0].evidence[0].quote = "Not present in the original caption."
    elif failure == "model_error":
        options["error_role"] = "evidence_judge"
    else:
        options["invalid_role"] = "visual_judge"
    runner = Runner([generation(candidate)], **options)
    result = process_claim_record(record, task, config, runner)
    assert not result["accepted"] and not result["revisions"]
    assert result["generation_metrics"]["revision_attempts"] == 0
    assert sum(c["role"] == "generator" for c in runner.calls) == 1


def test_failed_claim_cannot_be_deleted_and_directly_marked_accepted():
    record, task, config = inputs()
    runner = Runner(reject_all=True)
    result = process_claim_record(record, task, config, runner)
    assert len(runner.calls) == 6  # Retained two claims underwent both fresh judges.
    assert len(runner.calls[5]["payload"]["claims"]) == 2
    assert not result["accepted"]


@pytest.mark.parametrize("changed_question", [False, True])
def test_same_observations_with_new_ids_labels_or_question_are_not_rejudged(changed_question):
    record, task, config = inputs()
    duplicate = initial()
    for claim in duplicate.claims:
        claim.id += "_renamed"
    duplicate.labels = ["different generated task tag"]
    if changed_question:
        duplicate.question = "Could you describe these images again?"
    runner = Runner([generation(initial()), generation(duplicate)])
    result = process_claim_record(record, task, config, runner)
    assert len(runner.calls) == 4 and not result["accepted"]
    assert result["revisions"][0]["status"] == "duplicate_rejected"
    assert result["rejected"][-1]["reason"] == "claim_duplicate_candidate"


def test_signature_ignores_claim_order_and_equivalent_whitespace():
    record, _, _ = inputs()
    first = resolve_proposal(record, proposal())
    second = copy.deepcopy(first)
    second.claims.reverse()
    second.claims[0].text = "  " + second.claims[0].text.upper() + "  "
    assert claim_candidate_signature(record, first) == claim_candidate_signature(record, second)
    second.claims.append(copy.deepcopy(second.claims[0]))
    assert claim_candidate_signature(record, first) == claim_candidate_signature(record, second)


@pytest.mark.parametrize("mode", ["decline", "empty", "too_many", "structure"])
def test_revision_result_cannot_bypass_shape_or_choice_limits(mode):
    record, task, config = inputs()
    revised = generation(proposal())
    if mode == "decline":
        revised = generation(relevant=False)
    elif mode == "empty":
        revised = generation()
    elif mode == "too_many":
        revised = generation(proposal(), proposal())
    else:
        revised.pairs[0].claims[1].image_indices = [2]  # Caption/image mismatch.
    runner = Runner([generation(initial()), revised])
    result = process_claim_record(record, task, config, runner)
    assert len(runner.calls) == 4 and not result["accepted"]
    assert result["generation_metrics"]["revision_attempts"] == 1


@pytest.mark.parametrize("stop_before", range(6))
def test_resume_reuses_each_completed_response_and_preserves_single_round(tmp_path, stop_before):
    record, task, config = inputs()
    path = tmp_path / "progress.json"
    original_generations = [generation(initial()), generation(proposal())]
    interrupted = Runner(copy.deepcopy(original_generations), stop_before=stop_before)
    with pytest.raises(BudgetExceeded):
        process_claim_record(record, task, config, interrupted, path)
    checkpoint = json.loads(path.read_text())
    if stop_before == 3:
        assert checkpoint["generation_metrics"]["revision_attempts"] == 0
        assert checkpoint["rejected"][0]["reason"] == "quality_gate_failed"
    consumed = sum(c["role"] == "generator" for c in interrupted.calls)
    resumed = Runner(copy.deepcopy(original_generations[consumed:]))
    result = process_claim_record(record, task, config, resumed, path)
    assert len(interrupted.calls) + len(resumed.calls) == 6
    assert len(result["accepted"]) == 1 and len(result["revisions"]) == 1
    assert len(result["rejected"]) == 1
    final_replay = Runner([])
    assert process_claim_record(record, task, config, final_replay, path) == result
    assert final_replay.calls == []


def test_resume_does_not_trust_materialized_accepted_list(tmp_path):
    record, task, config = inputs()
    path = tmp_path / "progress.json"
    expected = process_claim_record(record, task, config, Runner(), path)
    corrupted = json.loads(path.read_text())
    corrupted["accepted"] = [{"id": "invented-pass"}]
    path.write_text(json.dumps(corrupted))
    runner = Runner([])
    assert process_claim_record(record, task, config, runner, path) == expected
    assert runner.calls == []


@pytest.mark.parametrize("tamper", ["task", "contract", "request"])
def test_progress_identity_mismatch_refuses_cache_reuse(tmp_path, tamper):
    record, task, config = inputs()
    path = tmp_path / "progress.json"
    process_claim_record(record, task, config, Runner(), path)
    if tamper == "task":
        task.language = "French"
    else:
        value = json.loads(path.read_text())
        if tamper == "contract":
            value["claim_generation_contract"]["max_revision_rounds"] = 99
        else:
            value["request_cache"]["revision/0/generation"]["request_sha256"] = "0" * 64
        path.write_text(json.dumps(value))
    runner = Runner([])
    with pytest.raises(ValueError, match="claim_revision"):
        process_claim_record(record, task, config, runner, path)
    assert runner.calls == []


def test_legacy_progress_cannot_be_used_by_opt_in_policy(tmp_path):
    record, task, config = inputs()
    path = tmp_path / "progress.json"
    legacy = Runner([generation(proposal())], reject_questions=[])
    process_claim_record(record, task, settings(), legacy, path)
    with pytest.raises(ValueError, match="progress_identity"):
        process_claim_record(record, task, config, Runner([]), path)
    assert legacy.calls[0]["system"] == GENERATOR


def test_revision_progress_cannot_be_silently_replayed_by_legacy(tmp_path):
    record, task, config = inputs()
    path = tmp_path / "progress.json"
    process_claim_record(record, task, config, Runner(), path)
    with pytest.raises(ValueError, match="requires_policy"):
        process_claim_record(record, task, settings(), Runner([]), path)


def test_unknown_candidate_cache_slot_cannot_inflate_revision_metrics(tmp_path):
    record, task, config = inputs()
    path = tmp_path / "progress.json"
    process_claim_record(record, task, config, Runner(), path)
    value = json.loads(path.read_text())
    value["request_cache"]["revision/3/generation"] = value["request_cache"]["revision/0/generation"]
    path.write_text(json.dumps(value))
    runner = Runner([])
    with pytest.raises(ValueError, match="progress_slot_invalid"):
        process_claim_record(record, task, config, runner, path)
    assert runner.calls == []


def test_revision_model_error_is_terminal_and_never_retried_on_resume(tmp_path):
    record, task, config = inputs()
    path = tmp_path / "progress.json"
    runner = Runner([generation(initial()), ModelError("Synthetic revision failed")])
    result = process_claim_record(record, task, config, runner, path)
    assert len(runner.calls) == 4
    assert result["revisions"][0]["status"] == "model_error"
    assert result["generation_metrics"]["revision_attempts"] == 1
    assert result["generation_metrics"]["revision_pairs"] == 0
    replay = Runner([])
    assert process_claim_record(record, task, config, replay, path) == result
    assert replay.calls == []


def test_charged_revision_budget_exception_retains_attempt_without_invented_result(tmp_path):
    record, task, config = inputs()
    path = tmp_path / "progress.json"
    runner = Runner([generation(initial()), BudgetExceeded("Synthetic charged revision")])
    with pytest.raises(BudgetExceeded):
        process_claim_record(record, task, config, runner, path)
    result = json.loads(path.read_text())
    assert len(runner.calls) == 4 and not result["accepted"]
    assert result["generation_metrics"]["revision_attempts"] == 1
    assert result["generation_metrics"]["revision_pairs"] == 0
    assert result["request_cache"]["revision/0/generation"]["state"] == "pending"


def test_conservative_claim_count_limit_rejects_before_judges():
    record, task, config = inputs()
    candidate = initial()
    extra = copy.deepcopy(candidate.claims[-1])
    extra.id = "fourth"
    extra.text = "MRI depicts additional surrounding edema."
    candidate.claims.append(extra)
    runner = Runner([generation(candidate)])
    result = process_claim_record(record, task, config, runner)
    assert len(runner.calls) == 1 and not result["accepted"] and not result["revisions"]
    assert result["rejected"][0]["reason"] == "claim_conservative_claim_count"


def test_phase_gate_still_stops_before_all_model_calls():
    record, task, config = inputs()
    config = config.model_copy(update={"phase_policy": "strict_pre_treatment"})
    runner = Runner([])
    result = process_claim_record(record, task, config, runner)
    assert not runner.calls and not result["accepted"]
    assert result["rejected"][0]["reason"] == "phase_filter_insufficient_modalities"


def test_each_original_candidate_can_use_one_revision_but_not_more():
    record, task, config = inputs()
    other_initial = initial()
    other_initial.question = "What complementary findings appear in these three synthetic images?"
    other_initial.claims[-1].text = "MRI shows surrounding edema."
    other_revision = proposal()
    other_revision.question = "Describe the cortical appearance on CT and lucency on XR."
    other_revision.claims[-1].text = "CT depicts cortical erosion."
    runner = Runner([generation(initial(), other_initial), generation(proposal()), generation(other_revision)],
                    reject_questions=[initial().question, other_initial.question])
    result = process_claim_record(record, task, config, runner)
    assert len(runner.calls) == 11  # One shared initial generation + two 5-call rejection/revision paths.
    assert len(result["accepted"]) == 2 and len(result["revisions"]) == 2
    assert result["generation_metrics"] == {"initial_pairs": 2, "initial_accepted": 0,
        "revision_pairs": 2, "revision_attempts": 2, "revision_accepted": 2}


def test_evidence_first_is_incompatible_with_a_revision_that_requires_both_reviews():
    record, task, config = inputs()
    runner = Runner()
    with pytest.raises(ValueError, match="revision"):
        process_claim_record(record, task, config, runner, evidence_first=True)
    assert not runner.calls


@pytest.mark.parametrize("failure", ["coverage", "claim", "pass"])
def test_evidence_first_claim_coverage_per_claim_veto_and_resume(tmp_path, failure):
    record, task, _ = inputs()

    class EvidenceRunner(Runner):
        def structured(self, role, *args, **kwargs):
            result = super().structured(role, *args, **kwargs)
            if role == "evidence_judge" and failure == "claim":
                result.claims[-1].answer_consistent = False
            return result

    path = tmp_path / "progress.json"
    runner = EvidenceRunner([generation(proposal())], reject_questions=[],
                            invalid_role="evidence_judge" if failure == "coverage" else None)
    event = process_claim_record(record, task, settings(), runner, path, evidence_first=True)
    assert bool(event["accepted"]) == (failure == "pass")
    assert len(runner.calls) == (3 if failure == "pass" else 2)
    if failure != "pass":
        [decision] = event["rejected"]
        assert decision["visual_review"] == "not_requested" and "visual_judgment" not in decision
        assert decision["reason"] == ("claim_judgment_coverage_mismatch" if failure == "coverage"
                                      else "evidence_gate_failed")
    replay = Runner([])
    assert process_claim_record(record, task, settings(), replay, path, evidence_first=True) == event
    assert not replay.calls
    with pytest.raises(ValueError, match="judge policy"):
        process_claim_record(record, task, settings(), replay, path)
