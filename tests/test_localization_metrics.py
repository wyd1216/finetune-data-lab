"""Closed-form synthetic geometry, not clinical correctness examples."""
import copy
import json

import pytest

from finetune_data_lab.localization_metrics import score_predictions


def reference(identity="a", box=None, **extra):
    return {"id":identity, "reference_bbox":[100,100,300,300] if box is None else box, **extra}


def prediction(identity="a", answer="[100,100,300,300]", status="prediction", **extra):
    return {"id":identity, "status":status, "answer":answer, **extra}


def test_oracle_matches_quantized_reference_exactly_without_mutating_inputs():
    references = [reference(audit={"not_an_image":True})]
    predictions = [prediction()]
    before = copy.deepcopy((references,predictions))
    result = score_predictions(references,predictions)
    assert (references,predictions) == before
    assert result["valid_count"] == result["prediction_count"] == result["reference_count"] == 1
    assert result["mean_iou_all_references"] == result["mean_iou_valid_predictions"] == 1
    assert result["iou_hits"] == {"0.5":1,"0.75":1}
    assert result["rows"][0]["reference_area_coverage"] == 1
    assert result["rows"][0]["prediction_area_ratio"] == 1
    assert "not_clinical_validation" in result["scope"]


def test_closed_form_overlap_and_full_image_coverage_do_not_imply_precise_box():
    shifted = score_predictions([reference()],[prediction(answer="[200,100,400,300]")])["rows"][0]
    assert shifted["iou"] == pytest.approx(1/3)
    assert shifted["reference_area_coverage"] == 0.5 and shifted["prediction_area_ratio"] == 1
    full = score_predictions([reference()],[prediction(answer="[0,0,1000,1000]")])["rows"][0]
    assert full["reference_area_coverage"] == 1
    assert full["iou"] == pytest.approx(.04)
    assert full["prediction_area_ratio"] == 25


@pytest.mark.parametrize("box", [[300,100,500,300],[301,100,500,300],[900,900,1000,1000]])
def test_touching_edges_or_disjoint_boxes_have_zero_continuous_intersection(box):
    result = score_predictions([reference()],[prediction(answer=json.dumps(box))])
    assert result["valid_count"] == 1 and result["rows"][0]["iou"] == 0


@pytest.mark.parametrize("answer", [
    "[]", "null", "true", "{}", "[100,100,300]", "[100,100,300,300,400]",
    "[[100,100,300,300]]", '["100",100,300,300]', "[false,100,300,300]",
    "[100.0,100,300,300]", "[1e2,100,300,300]", "[NaN,100,300,300]",
    "[Infinity,100,300,300]", "[-Infinity,100,300,300]", "[1e999,100,300,300]",
    "[-1,100,300,300]", "[100,100,1001,300]", "[300,100,100,300]",
    "[100,100,100,300]", "[100,300,300,100]", "[100,100,300,100]",
    "```json\n[100,100,300,300]\n```", "answer: [100,100,300,300]", "[100,100,300,300] trailing",
    None, [100,100,300,300], False,
])
def test_strict_prediction_parser_never_repairs_or_coerces(answer):
    result = score_predictions([reference()],[prediction(answer=answer)])
    assert result["invalid_count"] == 1 and result["valid_count"] == 0
    assert result["mean_iou_all_references"] == 0
    assert result["mean_iou_valid_predictions"] is None
    assert result["rows"][0]["iou"] is None


def test_statuses_are_disjoint_and_all_reference_denominator_is_fixed():
    refs = [reference(identity) for identity in ("valid","invalid","empty","abstain","error","missing")]
    preds = [prediction("valid"),prediction("invalid","[]"),prediction("empty"," \n\t"),
             prediction("abstain",status="abstain"),prediction("error",status="error",error_reason="synthetic_timeout")]
    result = score_predictions(refs,preds)
    assert result["reference_count"] == 6 and result["prediction_count"] == 5
    assert all(result[status+"_count"] == 1 for status in ("valid","invalid","empty","abstain","error","missing"))
    assert result["mean_iou_all_references"] == pytest.approx(1/6)
    assert result["mean_iou_valid_predictions"] == 1
    assert result["provided_coverage"] == pytest.approx(5/6)
    assert result["valid_coverage"] == pytest.approx(1/6)
    assert result["iou_hit_rates_all_references"] == {"0.5":1/6,"0.75":1/6}
    error = next(row for row in result["rows"] if row["id"] == "error")
    assert error["reason"] == "synthetic_timeout"


def test_missing_all_predictions_reports_zero_utility_and_no_conditional_measurement():
    result = score_predictions([reference()],[])
    assert result["missing_count"] == 1 and result["valid_coverage"] == 0
    assert result["mean_iou_all_references"] == 0
    assert result["mean_iou_valid_predictions"] is None


def test_no_references_reports_undefined_rates_without_manufacturing_success():
    result = score_predictions([],[])
    assert result["reference_count"] == result["prediction_count"] == 0
    assert result["valid_coverage"] is result["provided_coverage"] is None
    assert result["mean_iou_all_references"] is result["mean_iou_valid_predictions"] is None
    assert result["iou_hits"] == {"0.5":0,"0.75":0}
    assert result["iou_hit_rates_all_references"] == {"0.5":None,"0.75":None}


@pytest.mark.parametrize("references,predictions,reason", [
    ([reference(),reference()],[],"duplicate reference"),
    ([reference()],[prediction(),prediction()],"duplicate prediction"),
    ([reference()],[prediction("unknown")],"unknown prediction"),
    ([],[prediction()],"unknown prediction"),
    ([reference()],[prediction(status="unexpected")],"unsupported prediction status"),
    ([reference()],[prediction(status=True)],"unsupported prediction status"),
    ([reference()],[prediction(status="error",error_reason=False)],"error_reason"),
    ([reference(identity="")],[],"nonempty string"),
    ([reference()],[prediction(identity=1)],"nonempty string"),
])
def test_ambiguous_or_unknown_association_blocks_scoring(references,predictions,reason):
    with pytest.raises(ValueError,match=reason):
        score_predictions(references,predictions)


@pytest.mark.parametrize("box", [[False,100,300,300],[100.0,100,300,300],None,[],[300,100,100,300],[-1,0,100,100]])
def test_invalid_reference_is_not_silently_excluded_from_the_denominator(box):
    with pytest.raises(ValueError,match="invalid reference"):
        score_predictions([reference(box=box) if box is not None else {"id":"a","reference_bbox":None}],[])


def test_source_float_iou_is_separate_from_quantized_oracle_and_discloses_its_denominator():
    refs = [reference("raw",source_pixel_bbox=[10.05,10.05,29.95,29.95],width=100,height=100),
            reference("no_raw"), reference("raw_missing",source_pixel_bbox=[10.,10.,30.,30.],width=100,height=100)]
    result = score_predictions(refs,[prediction("raw"),prediction("no_raw")])
    pixel = result["source_pixel_metrics"]
    expected = (19.9*19.9)/(20*20)
    assert result["mean_iou_valid_predictions"] == 1
    assert pixel["reference_count"] == 2 and pixel["valid_prediction_count"] == 1
    assert pixel["mean_iou_valid_predictions_with_source_pixels"] == pytest.approx(expected)
    assert pixel["mean_iou_all_references_with_source_pixels"] == pytest.approx(expected/2)
    assert next(r for r in result["rows"] if r["id"] == "no_raw")["source_pixel_iou"] is None


@pytest.mark.parametrize("box,pixels,dimension", [
    ([0,0,1000,1000],[0.,0.,1e307,1e307],10**307),
    ([0,0,1,1],[1e-200,1e-200,2e-200,2e-200],1),
])
def test_finite_extreme_source_areas_do_not_overflow_or_divide_by_zero(box,pixels,dimension):
    result = score_predictions([reference(box=box,source_pixel_bbox=pixels,width=dimension,height=dimension)],
                               [prediction(answer=json.dumps(box))])
    iou = result["rows"][0]["source_pixel_iou"]
    assert 0 <= iou <= 1
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize("extra", [
    {"source_pixel_bbox":[1.,1.,5.,5.]},
    {"source_pixel_bbox":[1.,1.,5.,5.],"width":False,"height":10},
    {"source_pixel_bbox":[1.,1.,5.,5.],"width":10.,"height":10},
    {"source_pixel_bbox":[False,1.,5.,5.],"width":10,"height":10},
    {"source_pixel_bbox":[float("nan"),1.,5.,5.],"width":10,"height":10},
    {"source_pixel_bbox":[1.,1.,15.,5.],"width":10,"height":10},
    {"source_pixel_bbox":[5.,1.,1.,5.],"width":10,"height":10},
    {"source_pixel_bbox":None,"width":10,"height":10},
])
def test_incomplete_or_invalid_optional_pixel_reference_blocks_scoring(extra):
    with pytest.raises(ValueError,match="invalid reference"):
        score_predictions([reference(**extra)],[])


def test_fixed_iou_thresholds_are_inclusive_and_order_does_not_change_results():
    refs = [reference("a"),reference("b")]
    preds = [prediction("b","[100,100,200,300]"),prediction("a","[100,100,250,300]")]
    first = score_predictions(refs,preds)
    assert first["iou_hits"] == {"0.5":2,"0.75":1}
    assert first == score_predictions(list(reversed(refs)),list(reversed(preds)))
