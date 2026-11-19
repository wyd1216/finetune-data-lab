"""Conservative original-coordinate localization; no generated medical labels.

Only one original rectangle supported by one same-label polygon is eligible.
The original image is never resized, cropped, rotated or annotated for training.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import copy
import hashlib
import json
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from .models import ImageRef
from .storage import RunLock, digest, read_json, write_json

RECIPE_VERSION = "btxrd-source-localization-1"
SELECTION_VERSION = "one-original-image-class-balanced-1"
QUESTION = ("请定位这张X线影像中来源标注的骨病灶，输出其外接矩形。"
            "坐标按原图宽高归一化至0至1000，顺序为[xmin,ymin,xmax,ymax]。只输出一个JSON数组。")


class LocalizationQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str
    answer: str


class SourceLocalizationSample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    evidence_id: str
    split: str
    images: list[ImageRef] = Field(min_length=1, max_length=1)
    qa: LocalizationQuestion
    supervision: dict


def contract() -> dict:
    from .localization_geometry import geometry_contract
    return {"recipe_version": RECIPE_VERSION, "question": QUESTION,
            "supervision_mode": "source_localization", "schema_version": 6,
            "geometry": geometry_contract(), "selection_version": SELECTION_VERSION,
            "source_shape_audit_version": "btxrd-source-shape-audit-1",
            "duplicate_policy": "exclude_all_duplicate_source_ids_groups_in_this_pilot_not_a_medical_error_claim",
            "selection": "class round-robin; seeded digest rank; one original image per sample",
            "isolation": "whole original BTXRD dataset group, train only; patient identity unknown",
            "target_semantics": "original source rectangle; not independently validated lesion truth"}


def image_identity(path: Path, info: dict, image_id: str) -> dict:
    with Image.open(path) as image:
        image.load()
        orientation = image.getexif().get(274)
        image_format = image.format
        size = image.size
    if size != (info["width"], info["height"]):
        raise ValueError("Decoded original image dimensions differ from source integrity")
    return {"image_format": image_format, "exif_orientation": orientation,
            "image_path": image_id, "byte_sha256": info["sha256"],
            "pixel_sha256": info["pixel_sha256"]}


def literal_labels(record) -> list[str]:
    from .btxrd import DIAGNOSES
    labels = record.metadata["original_labels"]
    return [field for field in DIAGNOSES if labels.get(field) == "1"]


def make_sample(record, receipt: dict, annotation_sha: str) -> SourceLocalizationSample:
    from .btxrd import GROUP_ID
    if (record.source != "btxrd" or record.group_id != GROUP_ID or record.patient_id is not None
            or record.split != "train" or len(record.images) != 1):
        raise ValueError("Localization requires original train-only BTXRD evidence")
    supervision = {"kind": "source_localization", "recipe_version": RECIPE_VERSION,
                   "recipe_sha256": digest(contract()), "annotation_sha256": annotation_sha,
                   "geometry_receipt": copy.deepcopy(receipt), "geometry_receipt_sha256": digest(receipt)}
    identity = {"evidence_id": record.id, "source_id": record.source_id,
                "image_sha256": record.images[0].sha256,
                "quality_index_manifest_sha256": record.metadata["source_quality_index_manifest_sha256"],
                "supervision": supervision}
    return SourceLocalizationSample(id="localization-" + digest(identity), evidence_id=record.id,
        split="train", images=record.images,
        qa=LocalizationQuestion(question=QUESTION, answer=json.dumps(receipt["normalized_bbox"], separators=(",", ":"))),
        supervision=supervision)


def select_records(records: list, target: int, seed: int) -> list:
    """One image per row, balanced by source class without changing labels."""
    buckets = defaultdict(list)
    pixels = set()
    for record in records:
        pixel = record.metadata["source_quality"]["pixel_group"]["pixel_sha256"]
        if pixel in pixels:
            raise ValueError("Localization selection requires unique normalized image identities")
        pixels.add(pixel)
        buckets[record.metadata["annotation_class"]].append(record)
    queues = {key: deque(sorted(items, key=lambda r: digest({"seed": seed, "source_id": r.source_id})))
              for key, items in buckets.items()}
    result = []
    while len(result) < target:
        advanced = False
        for key in sorted(queues):
            if queues[key]:
                result.append(queues[key].popleft())
                advanced = True
                if len(result) == target:
                    break
        if not advanced:
            break
    return result


def _audit_source_regions(rows: list[dict], source: Path) -> dict:
    """Audit every original region before sampling, including quarantine.

    Duplicate aliases are examined even though this first portable pilot rejects
    their entire group rather than declaring an unbundled alias consistent.
    """
    from .btxrd import DIAGNOSES
    from .curated_source import _safe_file
    from .localization_geometry import GeometryRejection, audit_annotation_geometry, derive_localization
    from .quality import inspect_image
    checked = {}
    for row in rows:
        if not row.get("region_annotation"):
            continue
        region = row["region_annotation"]
        raw = _safe_file(source, region["path"]).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != region["sha256"]:
            raise ValueError("Original region bytes changed after source quality verification")
        path = _safe_file(source, row["image"]["path"])
        expected = row["image"].get("integrity")
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected is not None and actual_sha != expected["sha256"]:
            raise ValueError("Original region-group image bytes changed")
        binding_error = None
        try:
            info = inspect_image(path, expected["sha256"] if expected is not None else None)
        except (ValueError, OSError):
            # Unsupported containers remain excluded. Still inspect all raw
            # shapes, using actual decoded dimensions where available.
            binding_error = "source_image_not_supported_by_original_image_inspection"
            info = None
            try:
                with Image.open(path) as image:
                    image.load()
                    width, height = image.size
                    image_format, orientation = image.format, image.getexif().get(274)
            except (OSError, ValueError):
                declaration = json.loads(raw)
                width, height = declaration.get("imageWidth"), declaration.get("imageHeight")
                if type(width) is not int or width < 1:
                    width = 1
                if type(height) is not int or height < 1:
                    height = 1
                image_format, orientation = "unavailable", None
                binding_error = "source_image_undecodable_annotation_dimensions_unverified"
            identity = {"image_format": image_format, "exif_orientation": orientation,
                        "image_path": row["image_id"], "byte_sha256": actual_sha, "pixel_sha256": None}
        else:
            if expected is not None and digest(info) != digest(expected):
                if row["image"].get("valid") is True:
                    raise ValueError("Original region-group image integrity differs from frozen source")
                if any(info.get(key) != value for key, value in expected.items()):
                    raise ValueError("Original invalid image integrity differs from frozen source")
                binding_error = "original_source_image_not_eligible_for_JPEG_localization"
            width, height = info["width"], info["height"]
            identity = image_identity(path, info, row["image_id"])
        labels = [field for field in DIAGNOSES if row["original_labels"].get(field) == "1"]
        annotation = json.loads(raw)
        audit = audit_annotation_geometry(annotation, width, height, labels,
                    image_identity=identity, annotation_sha256=sha)
        if binding_error:
            audit["image_binding_error"] = binding_error
            audit["source_geometry_valid"] = False
            audit["geometry_errors"].append({"shape_index": None, "code": binding_error})
        try:
            receipt = derive_localization(annotation, width, height, labels,
                    image_identity=identity, annotation_sha256=sha)
        except GeometryRejection as error:
            code, receipt = error.code, None
        else:
            code = None
        checked[row["source_id"]] = {"audit": audit, "receipt": receipt, "rejection": code,
                                     "info": info, "identity": identity, "raw": raw, "sha256": sha}
    return checked


def build_localization_dataset(index: Path, root: Path, *, target: int = 10, seed: int = 42,
                               benchmark_manifest: Path | None = None, resume: bool = False) -> dict:
    from .curated_source import load_btxrd_quality_index, LOADER_VERSION
    from .localization_export import export_localization, verify_localization_export

    if type(target) is not int or not 1 <= target <= 100000 or type(seed) is not int:
        raise ValueError("Specify a bounded positive target and integer seed")
    index, root = Path(index).resolve(strict=True), Path(root).resolve()
    raw_index = (index / "manifest.json").read_bytes()
    index_obj = json.loads(raw_index)
    ref = index_obj.get("source_corpus", {})
    locator = ref.get("path")
    if (not isinstance(locator, str) or not locator or Path(locator).is_absolute()
            or "\\" in locator or "\x00" in locator or ref.get("manifest") != "source_manifest.json"):
        raise ValueError("Invalid immutable source corpus locator")
    source = (index / locator).resolve(strict=True)
    if source == index or any(root.is_relative_to(p) or p.is_relative_to(root) for p in (source, index)):
        raise ValueError("Run directory must be separate from immutable source corpus and quality index")
    source_bytes = (source / "source_manifest.json").read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != ref.get("manifest_sha256"):
        raise ValueError("Immutable source manifest differs from quality index")
    benchmark = read_json(Path(benchmark_manifest)) if benchmark_manifest is not None else None
    request = {"contract": contract(), "quality_index_manifest_sha256": hashlib.sha256(raw_index).hexdigest(),
               "source_manifest_sha256": hashlib.sha256(source_bytes).hexdigest(),
               "loader_version": LOADER_VERSION, "target_count": target, "seed": seed,
               "benchmark_manifest_sha256": digest(benchmark) if benchmark is not None else None}
    fingerprint = digest(request)
    with RunLock(root):
        invocation = root / "invocation.json"
        if invocation.exists():
            if not resume or read_json(invocation) != request | {"fingerprint": fingerprint}:
                raise ValueError("Resume requires identical localization contract, source, benchmark, target and seed")
        else:
            write_json(invocation, request | {"fingerprint": fingerprint})
        output = root / "dataset"
        if output.exists():
            # Pure local re-verification of immutable inputs; no models, network,
            # sampling, copying or result rewriting on a completed resume.
            _, current_source_report = load_btxrd_quality_index(index, benchmark_manifest=benchmark)
            verification = verify_localization_export(output)
            metadata = read_json(output / "report.json")["metadata"]
            if metadata.get("config_fingerprint") != fingerprint:
                raise ValueError("Localization package belongs to another request")
            if metadata.get("source_verification") != current_source_report:
                raise ValueError("Frozen source/index verification changed since completed build")
            original_rows = [json.loads(line) for line in (index / "records.jsonl").read_text().splitlines() if line]
            checked = _audit_source_regions(original_rows, source)
            old_decisions = {row["source_id"]: row for row in
                (json.loads(line) for line in (output / "localization_quality.jsonl").read_text().splitlines() if line)}
            for source_id, value in checked.items():
                if old_decisions[source_id].get("geometry_audit") != value["audit"]:
                    raise ValueError("Completed localization source geometry audit changed")
        else:
            records, source_report = load_btxrd_quality_index(index, benchmark_manifest=benchmark)
            write_json(root / "source_verification.json", source_report)
            # The loader has verified the complete quality index before this task filter.
            original_rows = [json.loads(line) for line in (index / "records.jsonl").read_text().splitlines() if line]
            checked = _audit_source_regions(original_rows, source)
            by_source = {record.source_id: record for record in records}
            decisions, candidates, receipts, raw_annotations = [], [], {}, {}
            for row in original_rows:
                record = by_source.get(row["source_id"])
                decision = {"source_id": row["source_id"], "image_id": row["image_id"],
                            "quality_status": row["source_quality"]["status"],
                            "selected": False, "localization_status": "ineligible", "reasons": []}
                check = checked.get(row["source_id"])
                if check is not None:
                    decision["geometry_audit"] = check["audit"]
                    decision["single_box_recipe_rejection"] = check["rejection"]
                if record is None:
                    decision["reasons"] = (["benchmark_source_group_excluded"] if source_report["benchmark_exclusions"]
                                           else ["source_quality_" + row["source_quality"]["status"]])
                elif not row.get("region_annotation"):
                    decision["reasons"] = ["original_region_annotation_absent"]
                elif row["source_quality"]["duplicate_source_ids"]:
                    decision["reasons"] = ["duplicate_geometry_group_excluded_pilot"]
                else:
                    record = record.model_copy(deep=True, update={"split": "train"})
                    receipt = check["receipt"]
                    if receipt is None:
                        decision["reasons"] = [check["rejection"]]
                    else:
                        annotation_sha = check["sha256"]
                        record.metadata["image_integrity"] = [check["info"]]
                        record.metadata["region_annotation"]["use"] = "original source rectangle reused as deterministic localization reference; polygon checks geometry only"
                        record.metadata["localization_annotation"] = {"path": f"annotations/{annotation_sha}.json",
                            "sha256": annotation_sha, "original_image_id": row["image_id"],
                            "literal_source_labels": literal_labels(record), "image_identity": check["identity"]}
                        candidates.append(record)
                        receipts[record.id] = receipt
                        raw_annotations[annotation_sha] = check["raw"]
                        decision.update(localization_status="eligible", reasons=[])
                decisions.append(decision)
            selected = select_records(candidates, target, seed)
            used = {record.source_id for record in selected}
            for decision in decisions:
                decision["selected"] = decision["source_id"] in used
            samples = [make_sample(record, receipts[record.id], record.metadata["localization_annotation"]["sha256"])
                       for record in selected]
            selection = {"selection_version": SELECTION_VERSION, "seed": seed, "target_count": target,
                         "original_source_records": len(original_rows), "source_quality_eligible": len(records),
                         "localization_eligible": len(candidates), "selected_count": len(selected),
                         "region_sources_audited": len(checked),
                         "source_shapes_audited": sum(v["audit"]["shape_count"] for v in checked.values()),
                         "source_geometry_error_counts": dict(Counter(e["code"] for v in checked.values() for e in v["audit"]["geometry_errors"])),
                         "selected_source_ids": [record.source_id for record in selected],
                         "selected_by_source_class": dict(Counter(r.metadata["annotation_class"] for r in selected)),
                         "rejection_reasons": dict(Counter(reason for row in decisions for reason in row["reasons"]))}
            write_json(root / "selection.json", selection)
            (root / "localization_quality.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in decisions))
            status = "complete" if len(samples) == target else "partial"
            metadata = {"status": status, "target_count": target, "accepted_count": len(samples),
                        "shortfall": max(0, target - len(samples)), "config_fingerprint": fingerprint,
                        "execution_request": request,
                        "supervision_mode": "source_localization", "localization_contract": contract(),
                        "source_verification": source_report, "source_coverage": selection,
                        "benchmark_manifest": benchmark, "stop_reason": "target_reached" if status == "complete" else "eligible_localization_sources_exhausted",
                        "model_usage": {"model_calls": 0, "total_tokens": 0, "cost_usd": 0},
                        "network_requests": 0, "patient_count": None, "exam_count": None,
                        "source_groups": 1 if samples else 0,
                        "independent_medical_validation": "not_run", "framework_preprocessing": "not_run",
                        "downstream_training_utility": "not_evaluated", "human_reviewed": False,
                        "completion_scope": "requested engineering samples only; not clinical validation"}
            export_localization(samples, selected, output, metadata, raw_annotations, source=source,
                                quality_decisions=decisions)
            verification = verify_localization_export(output)
        result = {"status": metadata["status"], "accepted_count": metadata["accepted_count"],
                  "target_count": target, "dataset": str(output), "supervision_mode": "source_localization",
                  "model_calls": 0, "network_requests": 0, "verification": verification,
                  "source_coverage": metadata["source_coverage"]}
        if not (root / "result.json").exists() or read_json(root / "result.json") != result:
            write_json(root / "result.json", result)
        return result
