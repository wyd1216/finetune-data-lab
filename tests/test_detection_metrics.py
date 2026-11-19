"""Source-relative presence decisions must retain failures and uncertainty."""
import copy
import json

import pytest

from finetune_data_lab.detection_metrics import parse_json, score_predictions


def reference(identity="a", state="present", **extra):
    row = {"id": identity, "reference_state": state, "target_scope": "source:bone_tumor_target",
           "reference_evidence": {"declaration": "synthetic reference only"}}
    if state == "present":
        row["reference_bbox"] = [100, 100, 300, 300]
    return {**row, **extra}


def prediction(identity="a", state="localized", answer="[100,100,300,300]", **extra):
    row = {"id": identity, "state": state}
    if state == "localized":
        row["answer"] = answer
    return {**row, **extra}


def test_source_presence_and_geometry_are_different_and_inputs_are_not_modified():
    refs = [reference("present"), reference("absent", "absent"), reference("unknown", "unresolved")]
    preds = [prediction("present", answer="[800,800,900,900]"),
             prediction("absent", "no_target"), prediction("unknown", "localized")]
    original = copy.deepcopy((refs, preds))
    result = score_predictions(refs, preds)
    assert (refs, preds) == original
    assert result["presence_metrics"]["accuracy_decided_references"] == 1
    assert result["presence_metrics"]["determinate_reference_count"] == 2
    assert result["localization_metrics"]["mean_iou_all_present_references"] == 0
    unknown = next(row for row in result["rows"] if row["id"] == "unknown")
    assert unknown["presence_correct"] is unknown["iou"] is None
    assert result["scope"] == "source_relative_engineering_not_clinical_performance"
    assert result["reference_evidence_status"] == "provider_declared_not_verified_by_scorer"
    result["rows"][0]["reference_evidence"]["declaration"] = "changed output"
    assert refs == original[0]


def test_abstention_errors_invalid_empty_and_missing_never_become_true_negatives():
    states = ("no_target", "localized", "abstain", "error", "invalid", "empty", "missing")
    refs = [reference(state, "absent") for state in states]
    preds = [prediction("no_target", "no_target"), prediction("localized"),
             prediction("abstain", "abstain"), prediction("error", "error", error_reason="timeout"),
             prediction("invalid", answer="[]"), prediction("empty", answer="  ")]
    result = score_predictions(refs, preds)
    metrics = result["presence_metrics"]
    assert metrics["true_negative_count"] == metrics["false_positive_count"] == 1
    assert metrics["false_negative_count"] == metrics["true_positive_count"] == 0
    assert metrics["decision_count"] == 2 and metrics["nondecision_count"] == 5
    assert metrics["absent_decision_coverage"] == pytest.approx(2/7)
    assert metrics["correct_absence_rate_all_absent_references"] == pytest.approx(1/7)
    assert metrics["false_positive_rate_all_absent_references"] == pytest.approx(1/7)
    assert metrics["false_positive_rate_decided_absent_references"] == .5
    assert all(result["prediction_state_counts"][state] == 1 for state in states)
    assert result["localization_metrics"]["mean_iou_all_present_references"] is None


def test_missing_positive_predictions_reduce_fixed_denominator_iou_and_coverage():
    refs = [reference(identity) for identity in ("oracle", "empty", "abstain", "error", "missing", "no_target", "bad")]
    preds = [prediction("oracle"), prediction("empty", answer=""), prediction("abstain", "abstain"),
             prediction("error", "error"), prediction("no_target", "no_target"), prediction("bad", answer="[]")]
    result = score_predictions(refs, preds)
    presence = result["presence_metrics"]
    assert presence["true_positive_count"] == presence["false_negative_count"] == 1
    assert presence["accuracy_decided_references"] == .5
    assert presence["correct_presence_utility_all_determinate_references"] == pytest.approx(1/7)
    geometry = result["localization_metrics"]
    assert geometry["mean_iou_all_present_references"] == pytest.approx(1/7)
    assert geometry["mean_iou_localized_present_predictions"] == 1
    assert geometry["iou_hits"] == {"0.5": 1, "0.75": 1}
    assert geometry["iou_hit_rates_all_present_references"] == {"0.5": 1/7, "0.75": 1/7}


def test_whole_image_box_is_a_presence_decision_but_not_precise_localization():
    result = score_predictions([reference()], [prediction(answer="[0,0,1000,1000]")])
    row = result["rows"][0]
    assert row["presence_correct"] is True
    assert row["reference_area_coverage"] == 1
    assert row["prediction_area_ratio"] == 25
    assert row["iou"] == .04
    assert result["localization_metrics"]["iou_hits"] == {"0.5": 0, "0.75": 0}


def test_continuous_edges_and_thresholds_have_no_pixel_plus_one():
    refs = [reference("half"), reference("threequarters"), reference("touch")]
    preds = [prediction("half", answer="[100,100,200,300]"),
             prediction("threequarters", answer="[100,100,250,300]"),
             prediction("touch", answer="[300,100,400,300]")]
    result = score_predictions(refs, preds)
    assert result["localization_metrics"]["iou_hits"] == {"0.5": 2, "0.75": 1}
    assert result["rows"][-1]["iou"] == 0
    assert result == score_predictions(list(reversed(refs)), list(reversed(preds)))


@pytest.mark.parametrize("state", ["localized", "no_target", "abstain", "error"])
def test_unresolved_reference_is_audited_but_never_scored_as_positive_or_negative(state):
    result = score_predictions([reference(state="unresolved")], [prediction(state=state)])
    metrics = result["presence_metrics"]
    assert metrics["determinate_reference_count"] == metrics["decision_count"] == 0
    assert metrics["unresolved_reference_count_excluded"] == 1
    assert metrics["accuracy_decided_references"] is None
    assert metrics["false_positive_rate_all_absent_references"] is None
    assert result["localization_metrics"]["mean_iou_all_present_references"] is None
    assert result["rows"][0]["presence_correct"] is None
    assert result["prediction_state_counts"][state] == 1


def test_no_references_or_no_decisions_has_undefined_conditional_metrics():
    empty = score_predictions([], [])
    assert empty["target_scope"] is None
    assert empty["provided_coverage"] is None
    assert all(value is None for key, value in empty["presence_metrics"].items()
               if "rate" in key or "coverage" in key or "accuracy" in key or "utility" in key)
    all_missing = score_predictions([reference("p"), reference("n", "absent")], [])
    metrics = all_missing["presence_metrics"]
    assert metrics["decision_coverage"] == metrics["correct_presence_utility_all_determinate_references"] == 0
    assert metrics["accuracy_decided_references"] is None
    assert metrics["false_positive_rate_all_absent_references"] == 0
    assert metrics["false_positive_rate_decided_absent_references"] is None
    assert metrics["true_negative_count"] == 0


@pytest.mark.parametrize("answer", [
    None, False, [100,100,300,300], "[]", "null", "true", "{}", "[100,100,300]",
    "[100,100,300,300,400]", "[[100,100,300,300]]", '["100",100,300,300]',
    "[false,100,300,300]", "[100.0,100,300,300]", "[1e2,100,300,300]",
    "[NaN,100,300,300]", "[Infinity,100,300,300]", "[-Infinity,100,300,300]",
    "[1e999,100,300,300]", "[-1,100,300,300]", "[100,100,1001,300]",
    "[300,100,100,300]", "[100,100,100,300]", "[100,300,300,100]",
    "```json\n[100,100,300,300]\n```", "answer: [100,100,300,300]", "[100,100,300,300] trailing",
    '{"bbox":[100,100,300,300],"bbox":[200,200,400,400]}',
])
def test_bad_coordinate_answers_are_not_repaired_or_mistaken_for_no_target(answer):
    result = score_predictions([reference(state="absent")], [prediction(answer=answer)])
    assert result["prediction_state_counts"]["invalid"] == 1
    assert result["presence_metrics"]["false_positive_count"] == 0
    assert result["presence_metrics"]["true_negative_count"] == 0
    assert result["presence_metrics"]["decision_coverage"] == 0


@pytest.mark.parametrize("state,extra", [
    ("no_target", {"answer": None}), ("abstain", {"answer": ""}),
    ("error", {"answer": "[]"}), ("localized", {"bbox": [100,100,300,300]}),
    ("no_target", {"bbox": None}), ("abstain", {"prediction_bbox": None}),
    ("no_target", {"reference_bbox": None}), ("error", {"error_reason": False}),
    ("localized", {"error_reason": "but actually an error"}),
    ("no_target", {"error_reason": "failure"}), ("prediction", {}), (False, {}),
])
def test_ambiguous_prediction_fields_are_invalid_instead_of_silently_ignored(state, extra):
    result = score_predictions([reference()], [{**prediction(state=state), **extra}])
    assert result["prediction_state_counts"]["invalid"] == 1
    assert result["presence_metrics"]["decision_count"] == 0


@pytest.mark.parametrize("refs,preds,reason", [
    ([reference(), reference()], [], "duplicate reference"),
    ([reference()], [prediction(), prediction()], "duplicate prediction"),
    ([reference()], [prediction("unknown")], "unknown prediction"),
    ([], [prediction()], "unknown prediction"),
    ([reference("a"), reference("b", target_scope="other")], [], "mixed target_scope"),
    ([reference(identity=" ")], [], "nonempty string id"),
    ([reference()], [{"id": 1, "state": "abstain"}], "nonempty string id"),
    ([reference(reference_state=False)], [], "invalid reference state"),
    ([reference(target_scope=" ")], [], "nonempty target_scope"),
    ([reference(target_scope=1)], [], "nonempty target_scope"),
    ([reference(reference_evidence={})], [], "reference_evidence"),
    ([reference(reference_evidence=None)], [], "reference_evidence"),
    ([reference(provenance=[])], [], "provenance"),
    ([reference(reference_evidence={"value": float("nan")})], [], "finite_json"),
    ([reference(reference_evidence={1: "integer key"})], [], "finite_json"),
    ([reference(state="absent", reference_bbox=None)], [], "must not include reference_bbox"),
    ([reference(state="unresolved", reference_bbox=[0,0,1,1])], [], "must not include reference_bbox"),
    ([reference(bbox=[0,0,1,1])], [], "coordinate alias"),
])
def test_invalid_reference_or_association_cannot_shrink_the_denominator(refs, preds, reason):
    with pytest.raises(ValueError, match=reason):
        score_predictions(refs, preds)


@pytest.mark.parametrize("box", [None, [], [False,100,300,300], [100.0,100,300,300],
                                  [-1,0,100,100], [100,100,100,300], [300,100,100,300]])
def test_invalid_positive_reference_box_blocks_scoring(box):
    with pytest.raises(ValueError, match="invalid reference"):
        score_predictions([reference(reference_bbox=box)], [])


@pytest.mark.parametrize("text", [
    '{"id":"a","id":"b"}', '{"nested":{"id":1,"id":2}}',
    '{"evidence":NaN}', '{"evidence":Infinity}', '{"evidence":-Infinity}',
    '{"evidence":1e999}',
])
def test_json_file_adapters_can_reject_duplicate_keys_and_nonfinite_metadata(text):
    with pytest.raises(ValueError):
        parse_json(text)


def test_output_is_finite_json_and_does_not_claim_to_authenticate_evidence():
    result = score_predictions([reference(provenance={"source": "synthetic"})], [prediction()])
    assert parse_json(json.dumps(result, allow_nan=False)) == result
    assert result["aggregation"]["reference_evidence_is_provider_declared_not_verified"] is True
    assert result["rows"][0]["reference_evidence"] == {"declaration": "synthetic reference only"}


def test_unresolved_predictions_cannot_improve_determinate_accuracy_or_positive_iou():
    base = score_predictions([reference()], [prediction(state="no_target")])
    extended = score_predictions([reference(), *[reference(f"u{i}", "unresolved") for i in range(20)]],
                                 [prediction(state="no_target"), *[prediction(f"u{i}") for i in range(20)]])
    assert extended["presence_metrics"]["determinate_reference_count"] == 1
    assert extended["presence_metrics"]["correct_presence_utility_all_determinate_references"] == 0
    assert extended["presence_metrics"]["accuracy_decided_references"] == 0
    assert extended["localization_metrics"] == base["localization_metrics"]


def test_pathological_metadata_or_json_cannot_escape_as_an_unbounded_recursion_error():
    cyclic = {}
    cyclic["cycle"] = cyclic
    with pytest.raises(ValueError, match="metadata_exceeds_parser_limits"):
        score_predictions([reference(reference_evidence=cyclic)], [])
    with pytest.raises(ValueError, match="json_input_exceeds_parser_limits"):
        parse_json("[" * 2000 + "0" + "]" * 2000)


@pytest.mark.parametrize("refs,preds", [({}, []), ([], {}), (None, []), ([], None)])
def test_rows_require_lists_instead_of_silently_iterating_mapping_keys(refs, preds):
    with pytest.raises(ValueError, match="must be lists"):
        score_predictions(refs, preds)
