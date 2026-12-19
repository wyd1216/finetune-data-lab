"""Standard-library-only source-reference detection protocol and sample recipe.

This is a source-label contract, not a claim of independent medical truth.
Framework workers may import this file without importing project models.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
from collections import defaultdict, deque

VERSION = "btxrd-source-detection-1"
SELECTION_VERSION = "parent-class-round-robin-and-source-normal-seeded-1"
GROUP_ID = "btxrd:figshare:27865398:v1:dataset"
PRESENCE_FIELDS = ("tumor", "benign", "malignant", "osteochondroma", "multiple osteochondromas",
    "simple bone cyst", "giant cell tumor", "osteofibroma", "synovial osteochondroma", "other bt",
    "osteosarcoma", "other mt")
QUESTION = ("请判断这张X线影像中是否存在本任务定义的骨肿瘤或肿瘤样病灶。"
    "若存在且可定位，只输出{\"state\":\"localized\",\"bbox\":[xmin,ymin,xmax,ymax]}；"
    "坐标按原图宽高归一化为0至1000的整数。若不存在，只输出{\"state\":\"no_target\"}；"
    "若无法判断，只输出{\"state\":\"abstain\"}。不得将无法判断视为不存在，不要输出其他内容。")


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _is_sha(value) -> bool:
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def contract() -> dict:
    return {"recipe_version": VERSION, "schema_version": 7, "supervision_mode": "source_detection",
        "question": QUESTION, "selection_version": SELECTION_VERSION,
        "answer_protocol": {"localized": {"state": "localized", "bbox": "four integers 0..1000; xmin<xmax, ymin<ymax"},
            "no_target": {"state": "no_target"}, "abstain": {"state": "abstain"},
            "canonical_key_order": "state, then bbox for localized; compact JSON without whitespace",
            "inference_parsing": "strict semantic JSON; optional whitespace/key order via require_canonical=False",
            "training_states": ["localized", "no_target"], "abstain_training_references": 0},
        "coordinates": "continuous original image boundaries; minima floor and maxima ceil on 0..1000 grid; unchanged original image",
        "positive_reference": "verified schema6 parent original source rectangle with same-label polygon, retained unchanged",
        "negative_reference": "explicit BTXRD normal class and zero source presence flags, full-source eligible, singleton pixel group, no region",
        "label_scope": "BTXRD source-defined tumor/tumor-like image class; not every bone abnormality or absence of cancer in a patient",
        "isolation": "whole BTXRD source group, train only; patient/examination unknown",
        "medical_validation": "not independently established by source matching or engineering checks",
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def parse_detection_answer(answer: str, *, allow_abstain: bool = False, require_canonical: bool = True) -> dict:
    """Parse only canonical protocol answers, rejecting coercions and null boxes."""
    if not isinstance(answer, str) or type(allow_abstain) is not bool or type(require_canonical) is not bool:
        raise ValueError("Detection answer must be a canonical JSON string")
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate detection answer field")
            value[key] = item
        return value
    def invalid_constant(value):
        raise ValueError("Nonfinite detection answer")
    try:
        value = json.loads(answer, object_pairs_hook=pairs, parse_constant=invalid_constant)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Detection answer must be canonical JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("Detection answer must be an object")
    state = value.get("state")
    if state == "localized":
        bbox = value.get("bbox")
        if (set(value) != {"state", "bbox"} or not isinstance(bbox, list) or len(bbox) != 4
                or any(type(x) is not int or not 0 <= x <= 1000 for x in bbox)
                or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]):
            raise ValueError("Localized detection requires a nonempty four-integer bbox")
        canonical = json.dumps({"state": state, "bbox": bbox}, separators=(",", ":"))
    elif state == "no_target" or state == "abstain" and allow_abstain:
        if set(value) != {"state"}:
            raise ValueError("Detection nonlocalization state cannot carry bbox or other fields")
        canonical = json.dumps({"state": state}, separators=(",", ":"))
    else:
        raise ValueError("Unsupported detection state or abstention training reference")
    if require_canonical and answer != canonical:
        raise ValueError("Detection answer is not canonical JSON")
    return value


def make_detection_sample(record: dict, reference_state: str, *, parent_sample: dict | None = None,
                          positive_manifest_sha256: str | None = None) -> dict:
    """Derive one deterministic training sample from verified source evidence.

    Callers must verify the original inputs; this function additionally refuses
    ambiguous labels, quality aliases and unsupported training states.
    """
    if (not isinstance(record, dict) or record.get("source") != "btxrd" or record.get("group_id") != GROUP_ID
            or record.get("patient_id") is not None or record.get("split") != "train"
            or not isinstance(record.get("images"), list) or len(record["images"]) != 1):
        raise ValueError("Detection requires one original train-only BTXRD image")
    image, meta = record["images"][0], record.get("metadata", {})
    if not _is_sha(image.get("sha256")):
        raise ValueError("Detection requires an image byte identity")
    labels, quality = meta.get("original_labels", {}), meta.get("source_quality", {})
    flags = {field: labels.get(field) for field in PRESENCE_FIELDS}
    if (quality.get("status") != "eligible" or quality.get("duplicate_source_ids") != []
            or any(value not in {"0", "1"} for value in flags.values())):
        raise ValueError("Detection requires eligible singleton source supervision")
    proof_keys = ("table_sha256", "source_corpus_manifest_sha256", "source_annotations_sha256",
                  "source_quality_index_manifest_sha256", "source_quality_report_sha256", "source_quality_decisions_sha256")
    if any(not _is_sha(meta.get(key)) for key in proof_keys) or type(meta.get("table_row")) is not int:
        raise ValueError("Detection requires original table/source/quality bindings")
    proof = {key: meta[key] for key in proof_keys}
    proof.update(source_id=record["source_id"], table_row=meta["table_row"], original_presence_flags=flags,
                 source_quality_sha256=_digest(quality))
    supervision = {"kind": "source_detection", "recipe_version": VERSION, "recipe_sha256": _digest(contract()),
                   "reference_state": reference_state, "source_reference": proof}
    if reference_state == "present":
        if (meta.get("annotation_class") not in {"benign", "malignant"} or flags["tumor"] != "1"
                or not isinstance(parent_sample, dict) or not _is_sha(positive_manifest_sha256)):
            raise ValueError("Localized detection requires a verified positive parent")
        parent_supervision = parent_sample.get("supervision", {})
        receipt = parent_supervision.get("geometry_receipt")
        if (parent_supervision.get("kind") != "source_localization" or not isinstance(receipt, dict)
                or parent_supervision.get("geometry_receipt_sha256") != _digest(receipt)
                or not _is_sha(parent_supervision.get("annotation_sha256"))
                or parent_sample.get("evidence_id") != record["id"] or parent_sample.get("split") != "train"
                or len(parent_sample.get("images", [])) != 1
                or parent_sample["images"][0].get("sha256") != image["sha256"]
                or not isinstance(parent_sample.get("id"), str) or not parent_sample["id"]):
            raise ValueError("Positive parent identity or geometry receipt differs")
        bbox = receipt.get("normalized_bbox")
        answer = json.dumps({"state": "localized", "bbox": bbox}, separators=(",", ":"))
        if parent_sample.get("qa", {}).get("answer") != json.dumps(bbox, separators=(",", ":")):
            raise ValueError("Positive parent answer differs from original geometry")
        supervision.update(geometry_receipt=copy.deepcopy(receipt), geometry_receipt_sha256=_digest(receipt),
            annotation_sha256=parent_supervision["annotation_sha256"], parent_sample_id=parent_sample["id"],
            positive_manifest_sha256=positive_manifest_sha256)
    elif reference_state == "absent":
        if (meta.get("annotation_class") != "normal" or any(value != "0" for value in flags.values())
                or bool(meta.get("region_annotation")) or meta.get("localization_annotation")
                or parent_sample is not None or positive_manifest_sha256 is not None):
            raise ValueError("No-target detection requires explicit original normal supervision without region")
        answer = '{"state":"no_target"}'
    else:
        raise ValueError("Unknown, unresolved and abstention references cannot become training labels")
    parse_detection_answer(answer)
    identity = {"recipe_version": VERSION, "evidence_id": record["id"], "source_id": record["source_id"],
                "image_sha256": image["sha256"], "supervision": supervision}
    return {"id": "source-detection-" + _digest(identity), "evidence_id": record["id"], "split": "train",
        "images": copy.deepcopy(record["images"]), "qa": {"question": QUESTION, "answer": answer},
        "supervision": supervision}


def select_positive_samples(parent_samples: list[dict], parent_records: list[dict], target: int, seed: int) -> list[dict]:
    """The historical class round-robin selection, without changing references."""
    if type(target) is not int or target < 0 or type(seed) is not int:
        raise ValueError("Positive selection requires bounded count and integer seed")
    by_id = {record["id"]: record for record in parent_records}
    if len(by_id) != len(parent_records) or len({s["id"] for s in parent_samples}) != len(parent_samples):
        raise ValueError("Repeated positive parent identities")
    buckets = defaultdict(list)
    pixels = set()
    for sample in parent_samples:
        record = by_id.get(sample["evidence_id"])
        if record is None:
            raise ValueError("Positive parent sample lacks its source")
        pixel = record["metadata"]["source_quality"]["pixel_group"]["pixel_sha256"]
        if pixel in pixels:
            raise ValueError("Positive parent repeats normalized source pixels")
        pixels.add(pixel)
        buckets[record["metadata"]["annotation_class"]].append(sample)
    queues = {key: deque(sorted(items, key=lambda s: _digest({"seed": seed,
                 "source_id": by_id[s["evidence_id"]]["source_id"]}))) for key, items in buckets.items()}
    selected = []
    while len(selected) < target:
        advanced = False
        for key in sorted(queues):
            if queues[key]:
                selected.append(queues[key].popleft())
                advanced = True
                if len(selected) == target:
                    break
        if not advanced:
            break
    return selected


def select_negative_source_ids(quality_rows: list[dict], target: int, seed: int) -> list[str]:
    """Rank explicit source normals after complete original pixel grouping.

    The complete cohort, including aliases and quarantines, is mandatory input.
    This rule uses frozen metadata only so portable verification can reproduce it.
    Selected image bytes, decoding and transforms are separately verified.
    """
    if type(target) is not int or target < 0 or type(seed) is not int:
        raise ValueError("Negative selection requires bounded count and integer seed")
    if len({row["source_id"] for row in quality_rows}) != len(quality_rows):
        raise ValueError("Negative selection requires unique original source rows")
    groups = defaultdict(list)
    for row in quality_rows:
        image = row.get("image") if isinstance(row, dict) else None
        integrity = image.get("integrity") if isinstance(image, dict) else None
        pixel = integrity.get("pixel_sha256") if isinstance(integrity, dict) else None
        if isinstance(pixel, str) and pixel:
            groups[pixel].append(row["source_id"])
    candidates = []
    for row in quality_rows:
        labels, quality = row.get("original_labels", {}), row.get("source_quality", {})
        image = row.get("image") if isinstance(row, dict) else None
        info = image.get("integrity") if isinstance(image, dict) else None
        if not isinstance(image, dict) or not isinstance(info, dict):
            continue
        if (row.get("source_class") == "normal" and all(labels.get(f) == "0" for f in PRESENCE_FIELDS)
                and row.get("region_annotation") is None and quality.get("status") == "eligible"
                and quality.get("duplicate_source_ids") == [] and image.get("valid") is True
                and info.get("format") == "JPEG" and _is_sha(info.get("pixel_sha256"))
                and len(groups[info["pixel_sha256"]]) == 1):
            candidates.append(row["source_id"])
    return sorted(candidates, key=lambda source_id: _digest({"seed": seed, "source_id": source_id}))[:target]
