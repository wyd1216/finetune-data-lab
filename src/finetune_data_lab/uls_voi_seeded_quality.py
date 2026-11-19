"""Fixed given-point CT development audit using the existing quality engine.

Only input resolution changes: the original source/parent verification remains
intact, and the seeded package is independently rederived and protected.  The
dispatch, once-only recovery and evidence state machine are inherited unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from . import uls_voi_seeded as seeded
from .quality_protocol import Policy, Protocol, snapshot
from .storage import digest

legacy = seeded.q
VERSION = "uls-voi-explicit-point-development-quality-1"
PACKAGE_MANIFEST = "d9481235c5aa9a3e90e48ea96c414078192871733a3bac3b5afdef3442931511"
SELECTED_IDS = tuple(f"sample-{rank:03d}" for rank in (1, 2, 3, 4, 5, 6, 7, 9, 10))
QUESTION = seeded.QUESTION
SYSTEM = (
    "你在进行给定目标点条件下的 CT 骨病灶定位开发评估。只依据所给清洁图像、统一问题及其中明确提供的目标点作答。"
    "目标点是合法任务条件，用于选择同一目标，不是框角点或参考轮廓。"
    "不得使用来源标注、参考答案、mask、参考框、来源或患者标识、原生层号、病例文本、显示统计或先前判断。"
    "只输出 bbox、target_visible、display_adequate、reason 四字段 JSON。"
    "bbox 为四整数 [xmin,ymin,xmax,ymax]，坐标以完整图像左上角为原点，x 向右、y 向下，按宽高归一化至 0–1000，"
    "最小边向下取整、最大边向上取整；不能可靠界定给定点所指目标时为 null。"
    "问题中仅输出数组或输出 null 的要求仅对应 bbox 字段，本次传输仍为 bbox、target_visible、display_adequate、reason 四字段 JSON。"
    "target_visible 表示此图中该目标是否可见，display_adequate 表示此固定显示是否足以尝试定位，两者不确定时各自为 null。"
    "不确定不表示临床阴性；给定目标点不保证当前显示中边界可辨。"
    "reason 只给简短视觉依据或限制，不生成诊断标签。不调用工具、网络或外部资料。"
)
QualityResponse = legacy.QualityResponse
IMPLEMENTATIONS = tuple(dict.fromkeys((*seeded.IMPLEMENTATIONS, "quality_protocol.py", "uls_voi_seeded_quality.py")))


def _policy():
    return Policy(version=VERSION, question=QUESTION, system=SYSTEM, schema=QualityResponse,
        implementation_files=IMPLEMENTATIONS, contract_data={
            "purpose": "development_quality_audit", "task": "given-point conditional bone lesion localization",
            "seeded_package_manifest_sha256": PACKAGE_MANIFEST,
            "seeded_candidate_contract": seeded.contract(), "fixed_selected_ids": list(SELECTED_IDS),
            "conditioning_required": True, "normalized_target_point": [502, 502],
            "point_authorship": "project-derived VOI center verified against original source mask, not original author exact click",
            "payload": "unchanged clean seeded PNG and common QUESTION with legal target point; source mask/box/ID/k/statistics remain scorer-only",
            "reference_policy": "verify_seeded completely rederives source/parent/point/PNG/sidecars/adapters and new-PNG v8 exclusion before dispatch",
            "response_policy": "independent bbox and visual flags first; source-relative scoring afterwards; no answer repair or retry",
            "budget": "Codex only; <=9 calls; <=300000 reported tokens checked between calls; <=300s timeout; zero retries; unknown consumption not repurchased",
            "point_containment": "descriptive sidecar only; xmin<=502<=xmax and ymin<=502<=ymax for valid predictions; closed continuous edges, no filtering or correction",
            "scope": "all nine previously inspected source groups, not holdout or new patients; fixed point does not establish arbitrary-point generalization",
            "comparison": "center-plane plus explicit conditioning differs from old maximum-area task; no paired prompt-only causal score",
            "eligibility": "flags, IoU and engineering controls do not approve medical truth, clinical use or training",
        })


def contract():
    return _policy().contract()


def _references(package):
    """Resolve only authenticated clean inputs and scorer-side references."""
    rows = seeded._read_rows(legacy.trial._file(package, "accepted.jsonl"))
    if tuple(row.get("id") for row in rows) != SELECTED_IDS:
        raise ValueError("Seeded quality requires the fixed nine ordered IDs without replacements")
    references = []
    for row in rows:
        ref = row["reference"]
        if (row.get("qa", {}).get("question") != QUESTION or row.get("conditioning_required") is not True
                or row.get("training_eligible") is not False or row.get("production_eligible") is not False
                or ref["seed"]["normalized_xy"] != [502, 502]
                or ref["seed"]["normalized_roundtrip_pixel_xy"] != [128, 128]
                or ref["seed"]["native_voxel_index"] != [128, 128, 64]
                or ref["seed"]["source_mask_foreground_verified"] is not True
                or ref.get("seed_space") != seeded.SEED_SPACE):
            raise ValueError("Seeded task point, question or candidate eligibility differs")
        image = legacy.trial._file(package, row["images"][0])
        with Image.open(image) as im:
            im.load()
            if im.format != "PNG" or im.mode != "L" or im.size != (256, 256):
                raise ValueError("Seeded quality requires the unchanged center-plane clean PNG")
            width, height = im.size
        if legacy.batch._hash(image) != row["image_sha256"]:
            raise ValueError("Seeded image hash differs")
        references.append({"id": row["id"], "image": str(image), "image_sha256": row["image_sha256"],
            "reference_bbox": ref["normalized_bbox"], "source_pixel_bbox": ref["pixel_bbox"],
            "width": width, "height": height})
    legacy.score_predictions(references, [])
    return references


def point_consistency(references, report):
    """Describe explicit-point containment without altering predictions or scores."""
    ids = [row["id"] for row in references]
    scores = report["metrics"]["rows"]
    if [row["id"] for row in scores] != ids or len(set(ids)) != len(ids):
        raise ValueError("Point diagnostic must preserve every fixed scored reference")
    rows = []
    for score in scores:
        box = score["prediction_bbox"]
        contains = (box[0] <= 502 <= box[2] and box[1] <= 502 <= box[3]) if score["status"] == "valid" else None
        rows.append({"id": score["id"], "status": score["status"], "normalized_point_xy": [502, 502],
                     "prediction_contains_task_point": contains,
                     "task_point_inconsistency": "valid_box_excludes_given_point" if contains is False else None})
    return {"version": "explicit-point-prediction-consistency-1", "reference_count": len(ids),
        "valid_prediction_count": sum(row["status"] == "valid" for row in rows),
        "point_containing_prediction_count": sum(row["prediction_contains_task_point"] is True for row in rows),
        "point_excluding_prediction_count": sum(row["prediction_contains_task_point"] is False for row in rows),
        "not_assessable_prediction_count": sum(row["prediction_contains_task_point"] is None for row in rows),
        "rows": rows, "rule": "xmin<=502<=xmax and ymin<=502<=ymax; closed continuous normalized pixel-edge frame",
        "action": "descriptive only; no response repair, row removal, source relabeling or eligibility promotion"}


class SeededProtocol(Protocol):
    """Adapt input resolution only, retaining the original engine byte-for-byte."""

    def _inputs(self, *inputs):
        package = Path(self.context["seeded_package_path"])
        if legacy.batch._hash(package / "manifest.json") != PACKAGE_MANIFEST:
            raise ValueError("Frozen seeded package manifest differs")
        verified = seeded.verify_seeded(*inputs, package)
        if verified["status"] != "passed" or verified["accepted"] != len(SELECTED_IDS) or verified["rejected"] != 1:
            raise ValueError("Seeded quality requires all nine original candidates and original quarantine")
        # The legacy-compatible pins keep source and ORIGINAL parent as roots0/1.
        # The independent seeded asset is protected separately by the engine.
        _, pins, roots = legacy._inputs(*inputs)
        pins["asset_modes"] = {str(root): {name: (root / name).stat().st_mode & 0o7777
            for name in pins[group]} for root, group in zip(roots[:2], ("source_files", "package_files"))}
        refs = _references(package)
        if (digest(refs) != self.context["seeded_references_sha256"]
                or [row["id"] for row in refs] != self.context["seeded_selected_ids"]
                or snapshot(package) != self.protected_roots[str(package)]):
            raise ValueError("Seeded references or protected candidate files changed")
        return refs, pins, roots


def _protocol(package):
    package = legacy._path(package)
    if legacy.batch._hash(package / "manifest.json") != PACKAGE_MANIFEST:
        raise ValueError("Frozen seeded package manifest differs")
    before = snapshot(package)
    references = _references(package)
    if snapshot(package) != before:
        raise ValueError("Seeded candidate changed while resolving references")
    context = {"seeded_package_path": str(package), "seeded_package_manifest_sha256": PACKAGE_MANIFEST,
        "seeded_references_sha256": digest(references), "seeded_selected_ids": list(SELECTED_IDS),
        "source_manifest_sha256": legacy.SOURCE_MANIFEST,
        "original_parent_manifest_sha256": legacy.PACKAGE_MANIFEST,
        "conditioning_required": True, "task_point_normalized_xy": [502, 502],
        "historical_paired_baseline": False}

    def extend(refs, report):
        return {"point_consistency": point_consistency(refs, report),
            "seeded_task_scope": {"conditioning_required": True, "normalized_point_xy": [502, 502],
                "point_only_selects_target_not_box_corner": True, "fixed_development_source_groups": len(SELECTED_IDS),
                "new_patient_count": None, "new_source_groups": 0, "arbitrary_point_generalization_verified": False,
                "paired_single_variable_comparison": False, "source_mask_is_independent_medical_truth": False,
                "same_source_as_old_maxarea_different_layer_and_task": True,
                "point_presence_does_not_guarantee_visual_boundary": True}}

    return SeededProtocol(_policy(), context=context, protected_roots={str(package): before}, report_extension=extend)


def run_seeded_quality(acquisition, candidates, official_split, benchmark, parent_package, package,
                       run_dir, settings, *, resume=False, runner_factory=None):
    return _protocol(package).run_quality(acquisition, candidates, official_split, benchmark, parent_package,
        run_dir, settings, resume=resume, runner_factory=runner_factory)


def verify_seeded_quality(acquisition, candidates, official_split, benchmark, parent_package, package,
                          run_dir, settings):
    return _protocol(package).verify_quality(acquisition, candidates, official_split, benchmark, parent_package,
        run_dir, settings)
