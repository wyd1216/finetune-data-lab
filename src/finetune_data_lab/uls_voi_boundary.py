"""Fixed-image boundary-instruction comparison, not automatic label correction."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path

from . import uls_voi_quality as legacy
from .quality_protocol import Policy, Protocol, snapshot
from .storage import digest, read_json

VERSION = "uls-voi-uniform-boundary-instruction-1"
BASELINE_REPORT_SHA256 = "797fbb0bd3245a32461d4fbb14733fd4173837a9328eb5b3ad8378e56e83c91a"
BASELINE_COMPLETION_SHA256 = "c051fd2c672b0324d91968b02b86c26aa81ad058917da471230034166c4ac948"
ADDITION = ("在完整覆盖你能可靠辨识的同一可见目标范围前提下，给出尽可能贴近边界的轴对齐外接框；"
    "避免无依据扩大到邻近结构或整个解剖区域；不能可靠确定目标或边界仍bbox=null。"
    "矩形内部可自然包含正常组织，不要求零正常像素，也不能为缩框漏掉可见病灶。")
QUESTION = legacy.QUESTION
SYSTEM = legacy.SYSTEM + ADDITION
EPSILON = 1e-12
IMPLEMENTATIONS = (*legacy.IMPLEMENTATIONS, "quality_protocol.py", "uls_voi_boundary.py")
HINT_RULE = {"epsilon": EPSILON,
    "worth_followup_validation": "delta_mean_IoU_all > epsilon; valid_count not lower; coverage_utility_all >= old-epsilon; invalid/error/empty/missing counts not higher",
    "tradeoff": "delta_mean_IoU_all > epsilon but at least one guard worsens",
    "not_improved": "delta_mean_IoU_all <= epsilon",
    "scope": "descriptive engineering follow-up hint, never clinical truth, production adoption or training eligibility"}


def _policy():
    return Policy(version=VERSION, question=QUESTION, system=SYSTEM, schema=legacy.QualityResponse,
        implementation_files=IMPLEMENTATIONS, contract_data={
            "purpose": "development_quality_audit", "comparison": "same nine images; new uniform instruction only",
            "fixed_system_addition": ADDITION, "question_unchanged": True, "schema_unchanged": True,
            "baseline_report_sha256": BASELINE_REPORT_SHA256,
            "baseline_completion_sha256": BASELINE_COMPLETION_SHA256,
            "baseline_policy": "authenticate frozen historical audit before any new dispatch; full baseline inventory remains immutable",
            "inference_configuration_policy": "new Settings must equal authenticated baseline Settings except max_model_calls/max_total_tokens; every allowed operational difference is disclosed",
            "comparison_rule": HINT_RULE,
            "all_reference_utility": "IoU and source coverage: invalid/empty/abstain/error/missing each contribute zero; all nine remain",
            "secondary_source_pixel_iou": "existing original-pixel IoU paired over all fixed references; failures contribute zero; descriptive only, not used by engineering hint",
            "conditional_area_metrics": "delta area ratio and coverage only when both boxes valid; explicit paired count; unavailable stays null",
            "causal_scope": "non-blind development paired observations; unresolved default model/time/stochasticity prevent prompt-only causal claims",
            "reference_policy": "immutable original masks/answers; flags and metrics never rewrite supervision or eligibility",
            "task_identifiability": "a retained 3D target mask does not prove a unique target in the unmarked 2D maximum-area display; low overlap may reflect another visible instance",
            "budget": "new <=9 calls, <=300000 reported-token between-call threshold, <=300s per call, retries=0; old spend not refunded"})


def contract():
    return _policy().contract()


def _value(row, name):
    return row[name] if row["status"] == "valid" else 0.0


def _direction(delta):
    return "improved" if delta > EPSILON else "worsened" if delta < -EPSILON else "tie_within_epsilon"


def paired_comparison(references, old_report, new_report, *, baseline_fingerprint):
    """Pure paired arithmetic. Failures stay in nine-row utility denominators."""
    ids = [r["id"] for r in references]
    if (not ids or old_report["selected_ids"] != ids or new_report["selected_ids"] != ids
            or len(set(ids)) != len(ids)):
        raise ValueError("Boundary comparison requires identical full selection and rank order")
    old = {r["id"]: r for r in old_report["metrics"]["rows"]}
    new = {r["id"]: r for r in new_report["metrics"]["rows"]}
    if (len(old) != len(ids) or len(new) != len(ids) or set(old) != set(ids) or set(new) != set(ids)
            or len(old_report["metrics"]["rows"]) != len(ids) or len(new_report["metrics"]["rows"]) != len(ids)):
        raise ValueError("Boundary comparison cannot drop or duplicate any source reference")
    old_responses = {r["id"]: r["response"] for r in old_report["rows"]}
    new_responses = {r["id"]: r["response"] for r in new_report["rows"]}
    rows = []
    for ref in references:
        before, after = old[ref["id"]], new[ref["id"]]
        if before["reference_bbox"] != ref["reference_bbox"] or after["reference_bbox"] != ref["reference_bbox"]:
            raise ValueError("Boundary source reference changed")
        if any(r["status"] == "valid" and r["source_pixel_iou"] is None for r in (before, after)):
            raise ValueError("Boundary original-pixel geometry must remain available for every fixed reference")
        paired = before["status"] == after["status"] == "valid"
        delta = _value(after, "iou") - _value(before, "iou")
        rows.append({"id": ref["id"], "image_sha256": ref["image_sha256"],
            "reference_sha256": digest({k: ref[k] for k in ("reference_bbox", "source_pixel_bbox", "width", "height")}),
            "old_status": before["status"], "new_status": after["status"],
            "old_iou_utility": _value(before, "iou"), "new_iou_utility": _value(after, "iou"),
            "delta_iou_utility": delta, "direction": _direction(delta),
            "old_source_pixel_iou_utility": _value(before, "source_pixel_iou"),
            "new_source_pixel_iou_utility": _value(after, "source_pixel_iou"),
            "delta_source_pixel_iou_utility": _value(after, "source_pixel_iou") - _value(before, "source_pixel_iou"),
            "old_coverage_utility": _value(before, "reference_area_coverage"),
            "new_coverage_utility": _value(after, "reference_area_coverage"),
            "delta_coverage_utility": _value(after, "reference_area_coverage") - _value(before, "reference_area_coverage"),
            "old_area_ratio": before["prediction_area_ratio"], "new_area_ratio": after["prediction_area_ratio"],
            "conditional_delta_area_ratio": after["prediction_area_ratio"] - before["prediction_area_ratio"] if paired else None,
            "conditional_delta_coverage": after["reference_area_coverage"] - before["reference_area_coverage"] if paired else None,
            "old_model_flags": {k: (old_responses[ref["id"]] or {}).get(k) for k in ("target_visible", "display_adequate")},
            "new_model_flags": {k: (new_responses[ref["id"]] or {}).get(k) for k in ("target_visible", "display_adequate")}})
    n = len(rows)
    before_iou = math.fsum(r["old_iou_utility"] for r in rows) / n
    after_iou = math.fsum(r["new_iou_utility"] for r in rows) / n
    before_cov = math.fsum(r["old_coverage_utility"] for r in rows) / n
    after_cov = math.fsum(r["new_coverage_utility"] for r in rows) / n
    old_counts = Counter(r["old_status"] for r in rows); new_counts = Counter(r["new_status"] for r in rows)
    no_quality_regression = new_counts["valid"] >= old_counts["valid"] and all(
        new_counts[s] <= old_counts[s] for s in ("invalid", "error", "empty", "missing"))
    delta = after_iou - before_iou
    hint = ("worth_followup_validation" if delta > EPSILON and no_quality_regression and after_cov >= before_cov - EPSILON
            else "tradeoff" if delta > EPSILON else "not_improved")
    conditional = [r for r in rows if r["conditional_delta_area_ratio"] is not None]
    worst = min(r["delta_iou_utility"] for r in rows)
    worst_coverage = min(r["delta_coverage_utility"] for r in rows)
    return {"version": "fixed-image-source-relative-paired-boundary-comparison-1", "reference_count": n,
        "baseline_fingerprint": baseline_fingerprint, "rows": rows,
        "mean_iou_utility_all": {"old": before_iou, "new": after_iou, "delta": delta},
        "source_pixel_iou_utility_all": {
            "old": math.fsum(r["old_source_pixel_iou_utility"] for r in rows) / n,
            "new": math.fsum(r["new_source_pixel_iou_utility"] for r in rows) / n,
            "delta": math.fsum(r["delta_source_pixel_iou_utility"] for r in rows) / n},
        "coverage_utility_all": {"old": before_cov, "new": after_cov, "delta": after_cov - before_cov},
        "status_counts": {phase: {s: counts[s] for s in ("valid", "abstain", "invalid", "error", "empty", "missing")}
                          for phase, counts in (("old", old_counts), ("new", new_counts))},
        "directions": dict(Counter(r["direction"] for r in rows)),
        "largest_regression": {"delta": worst if worst < -EPSILON else 0.0, "ids": [r["id"] for r in rows
            if worst < -EPSILON and abs(r["delta_iou_utility"] - worst) <= EPSILON]},
        "largest_coverage_regression": {"delta": worst_coverage if worst_coverage < -EPSILON else 0.0,
            "ids": [r["id"] for r in rows if worst_coverage < -EPSILON
                    and abs(r["delta_coverage_utility"] - worst_coverage) <= EPSILON]},
        "both_valid_conditional": {"pair_count": len(conditional),
            "mean_delta_area_ratio": math.fsum(r["conditional_delta_area_ratio"] for r in conditional) / len(conditional) if conditional else None,
            "mean_delta_coverage": math.fsum(r["conditional_delta_coverage"] for r in conditional) / len(conditional) if conditional else None},
        "engineering_hint": hint, "hint_rule": HINT_RULE,
        "model_provenance": {"old": old_report["model_provenance"]["visual_judge"],
                             "new": new_report["model_provenance"]["visual_judge"]},
        "old_and_new_usage_separate": {"old": old_report["model_usage"], "new": new_report["model_usage"]},
        "causal_prompt_effect_established": False, "independent_medical_or_visual_truth_established": False,
        "training_eligible": False, "qualified_training_rows": 0,
        "limitations": ["Same previously inspected nine development references, not a blind evaluation or clinical acceptance.",
            "Prompt chosen after baseline observations; unresolved default model, time and sampling remain confounders.",
            "A single retained 3D target mask need not be the only visible 2D lesion; maximum-area slicing can discard 3D instance context. Low IoU need not mean loose boundaries or incorrect source labels.",
            "A favorable mean or engineering hint can conceal individual regressions and never authorizes adoption or relabeling."]}


def _protocol(inputs, baseline_run, baseline_settings, settings):
    old_settings = baseline_settings.model_dump(mode="json")
    new_settings = settings.model_dump(mode="json")
    operational = {"max_model_calls", "max_total_tokens"}
    if {k: v for k, v in old_settings.items() if k not in operational} != {
            k: v for k, v in new_settings.items() if k not in operational}:
        raise ValueError("Boundary inference configuration must match authenticated baseline; only budget fields may differ")
    baseline = legacy._path(baseline_run)
    before = snapshot(baseline)
    if (legacy.batch._hash(baseline / "report.json") != BASELINE_REPORT_SHA256
            or legacy.batch._hash(baseline / "completion.json") != BASELINE_COMPLETION_SHA256):
        raise ValueError("Boundary fixed historical baseline identity differs")
    legacy.verify_quality(*inputs, baseline, baseline_settings)
    old_report = read_json(baseline / "report.json")
    old_invocation = read_json(baseline / "invocation.json")
    if snapshot(baseline) != before:
        raise ValueError("Historical baseline changed during authentication")
    context = {"baseline_path": str(baseline), "baseline_fingerprint": old_invocation["fingerprint"],
        "baseline_settings_sha256": digest(baseline_settings.model_dump(mode="json")),
        "baseline_report_sha256": BASELINE_REPORT_SHA256, "baseline_completion_sha256": BASELINE_COMPLETION_SHA256,
        "baseline_files_sha256": digest(before), "baseline_selected_ids": old_report["selected_ids"],
        "baseline_references_sha256": old_invocation["references_sha256"],
        "inference_settings_sha256": digest({k: v for k, v in new_settings.items() if k not in operational}),
        "operational_budget_changes": {k: {"old": old_settings[k], "new": new_settings[k]}
            for k in sorted(operational) if old_settings[k] != new_settings[k]}}

    def extend(refs, report):
        if digest(refs) != context["baseline_references_sha256"]:
            raise ValueError("Boundary paired image/reference identities differ from authenticated baseline")
        return {"paired_comparison": paired_comparison(refs, old_report, report,
            baseline_fingerprint=context["baseline_fingerprint"])}

    return Protocol(_policy(), context=context, protected_roots={str(baseline): before}, report_extension=extend)


def run_tight_quality(acquisition, candidates, official_split, benchmark_manifest, package, run_dir,
                      settings, *, baseline_run, baseline_settings, resume=False, runner_factory=None):
    inputs = (acquisition, candidates, official_split, benchmark_manifest, package)
    return _protocol(inputs, baseline_run, baseline_settings, settings).run_quality(*inputs, run_dir, settings,
        resume=resume, runner_factory=runner_factory)


def verify_tight_quality(acquisition, candidates, official_split, benchmark_manifest, package, run_dir,
                         settings, *, baseline_run, baseline_settings):
    inputs = (acquisition, candidates, official_split, benchmark_manifest, package)
    return _protocol(inputs, baseline_run, baseline_settings, settings).verify_quality(*inputs, run_dir, settings)
