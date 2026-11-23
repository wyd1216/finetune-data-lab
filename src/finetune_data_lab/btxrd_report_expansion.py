"""Extend the frozen XR report release with explicit source-positive and control views."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from . import btxrd, btxrd_findings as findings, btxrd_report_scale as scale
from .case_diagnosis import make_adapters
from .curated_source import _safe_file
from .localization_export import _registration
from .quality import inspect_image
from .storage import RunLock, read_json, write_json


VERSION = "btxrd-annotation-report-3000-1"
POSITIVE_QUOTAS = {"osteosarcoma": 260, "other_malignant": 37, "benign": 1188}
CONTROL_COUNT = 1515
TARGET = sum(POSITIVE_QUOTAS.values()) + CONTROL_COUNT
INSTRUCTION = ("Write concise English Findings and Impression about the target of bone tumor on this radiograph. "
               "Use image-relative locations if a target is present.")
FLAGS = ("tumor", "benign", "malignant", *btxrd.DIAGNOSES)


def select(parent):
    sources = {name: parent / "source" / name for name in findings.SOURCE_FILES}
    positive, _ = findings.source_selection(sources, quotas=POSITIVE_QUOTAS)
    old_ids = {r["source_id"] for r in findings.lines(parent / "accepted.jsonl")}
    if not old_ids <= {r["source_id"] for _, r in positive}:
        raise ValueError("The expanded positive pool must contain all frozen parent records")
    all_rows = findings.lines(sources["records.jsonl"])
    pixel_counts = Counter((r.get("image") or {}).get("integrity", {}).get("pixel_sha256") for r in all_rows)
    controls = [r for r in all_rows if r["source_quality"]["status"] == "eligible" and r["source_class"] == "normal"
                and r["source_group"] == btxrd.GROUP_ID and r["patient_id"] is None and r["split"] is None
                and all(r["original_labels"][key] == "0" for key in FLAGS) and not r.get("region_annotation")
                and pixel_counts[r["image"]["integrity"]["pixel_sha256"]] == 1]
    if len(controls) < CONTROL_COUNT:
        raise ValueError("Insufficient explicit BTXRD source controls for the frozen cohort")
    controls.sort(key=lambda r: hashlib.sha256(f"{findings.SEED}:{r['source_id']}".encode()).hexdigest())
    return [(c, r) for c, r in positive if r["source_id"] not in old_ids], controls[:CONTROL_COUNT], len(controls)


def control_row(row, path):
    raw = row["original_labels"]
    if btxrd._class_name(raw) != "normal" or row.get("region_annotation") or any(raw[k] != "0" for k in FLAGS):
        raise ValueError("Negative target requires the explicit source normal classification")
    info = inspect_image(path, row["image"]["integrity"]["sha256"])
    if info != row["image"]["integrity"]:
        raise ValueError("Control image changed from the verified source")
    image = row["image"]["path"]
    projection, = [k for k in btxrd.VIEWS if raw[k] == "1"]
    regions = [k for k in btxrd.REGIONS if raw[k] == "1"]
    anatomy = [k for k in btxrd.ANATOMY if raw[k] == "1"]
    context = f" of the {' and '.join(regions)}" if regions else ""
    text = f"{projection.capitalize()} radiograph{context}. No target bone tumor is identified on this radiograph."
    impression = f"No target bone tumor identified on this {projection} view."
    target = {"source_id": row["source_id"], "image": image, "image_sha256": info["sha256"], "split": "train",
              "instruction": INSTRUCTION, "findings": text, "impression": impression,
              "report": f"Findings: {text}\nImpression: {impression}",
              "findings_source": "explicit_source_normal_control", "impression_source": "explicit_source_normal_control",
              "report_source": "synthetic_annotation_report"}
    labels = {"source_id": row["source_id"], "image": image, "split": "train",
        "image_level": {"modality": "XR", "projections": [projection], "anatomy": anatomy, "body_regions": regions},
        "lesion_annotation": {"present": False, "source_shape_label": None, "image_width_px": info["width"],
            "image_height_px": info["height"], "bbox_xyxy_px": None, "bbox_xyxy_0_1000": None, "polygon_xy_px": None,
            "shape_indices": None, "contour_pixels_by_image_third": None, "contour_area_px": None,
            "bbox_center_image_third": None, "bbox_center_horizontal_image_third": None,
            "contour_extent_image_thirds": [], "contour_bounds_xyxy_px": None, "contour_area_image_fraction": None,
            "lesion_anatomy": None, "patient_laterality": None, "physical_size_mm": None, "lesion_count": None,
            "histologic_grade": None, "invasion": None},
        "source_reference": {"behavior_category": "normal", "image_diagnosis_categories": [],
            "annotated_lesion_category": None, "impression": "The source labels this image as a no-tumor control.",
            "independent_medical_validation": None},
        "source": {"revision": "figshare:27865398:v1", "url": row["source_url"], "license": row["license"],
            "source_group": row["source_group"], "table_row": row["table_row"], "original_labels": raw,
            "image_sha256": info["sha256"], "annotation": None, "annotation_sha256": None,
            "patient_id": None, "exam_id": None, "sampling_cohort": "source_normal_control"}}
    evidence = {"status": "eligible", "source_id": row["source_id"], "image": image, "image_identity": info,
                "source_table_columns": [projection, *regions, *FLAGS], "negative_reference": "explicit_source_normal_class"}
    return target, labels, evidence


def prefixed(row):
    value = dict(row, image="parent/" + row["image"])
    fields = value.get("source", value)
    if fields.get("annotation"):
        fields = dict(fields, annotation="parent/" + fields["annotation"])
        if "source" in value:
            value["source"] = fields
        else:
            value = fields
    return value


def outputs(parent, selected, controls, pool, root):
    reports, labels, evidence = ([prefixed(r) for r in findings.lines(parent / f"{name}.jsonl")]
                                 for name in ("accepted", "labels", "evidence"))
    for (cohort, row), audit in zip(selected, findings.materialize_records(selected, root), strict=True):
        if audit["status"] != "eligible":
            raise ValueError("A frozen additional positive failed source geometry verification")
        a, b, c = scale.render(audit, cohort, row)
        reports.append(a)
        labels.append(b)
        evidence.append(c)
    for row in controls:
        a, b, c = control_row(row, _safe_file(root, row["image"]["path"]))
        reports.append(a)
        labels.append(b)
        evidence.append(c)
    if len(reports) != TARGET or len({e["image_identity"]["pixel_sha256"] for e in evidence}) != TARGET:
        raise ValueError("Expanded BTXRD must contain 3,000 unique source pixel identities")
    trl, factory = [], []
    for row in reports:
        row["instruction"] = INSTRUCTION
        a, b = make_adapters([row["image"]], INSTRUCTION, row["report"])
        trl.append(a)
        factory.append(b)
    counts = Counter(r["source"]["sampling_cohort"] for r in labels)
    summary = {"status": "complete", "train_images": TARGET, "positive_images": sum(POSITIVE_QUOTAS.values()),
        "control_images": CONTROL_COUNT, "parent_images_included": TARGET - len(selected) - len(controls),
        "new_positive_images": len(selected), "new_control_images": len(controls), "source_control_pool": pool,
        "source_cohorts": dict(counts), "distinct_reports": len({r["report"] for r in reports}),
        "patient_count": None, "exam_count": None, "model_calls": 0, "clinical_validation": "not_run"}
    payload = {"accepted.jsonl": findings._jsonl(reports), "labels.jsonl": findings._jsonl(labels),
               "evidence.jsonl": findings._jsonl(evidence), "dataset_info.json": json.dumps(_registration(), indent=2),
               "DATA_CARD.md": data_card()}
    for name, rows in (("trl", trl), ("llamafactory", factory)):
        for split in ("train", "validation", "test"):
            payload[f"{name}/{split}.jsonl"] = findings._jsonl(rows if split == "train" else [])
    return payload, summary


def verify(package):
    package = Path(package).resolve()
    manifest = read_json(package / "manifest.json")
    parent = package / "parent"
    if (manifest["schema_version"] != VERSION or parent.is_symlink()
            or manifest["parent_manifest_sha256"] != findings._sha(parent / "manifest.json")):
        raise ValueError("Expanded BTXRD parent binding mismatch")
    scale.verify(parent)
    positive, controls, pool = select(parent)
    payload, summary = outputs(parent, positive, controls, pool, package)
    files = {p.relative_to(package).as_posix(): p for p in package.rglob("*") if p.is_file() and not p.is_relative_to(parent)}
    originals = {r["image"]["path"] for r in [*(row for _, row in positive), *controls]}
    originals.update(r["region_annotation"]["path"] for _, r in positive)
    expected = set(payload) | {"summary.json"} | originals
    if (any(p.is_symlink() for p in package.rglob("*")) or set(files) != expected | {"manifest.json"}
            or set(manifest["artifacts"]) != expected or manifest["counts"] != {"train": TARGET, "validation": 0, "test": 0}
            or any(findings._sha(files[k]) != sha for k, sha in manifest["artifacts"].items())
            or any(files[k].read_text(encoding="utf-8") != v for k, v in payload.items())
            or read_json(files["summary.json"]) != summary):
        raise ValueError("Expanded BTXRD differs from verified sources")
    return {"status": "passed", "samples": TARGET, "model_calls": 0}


def build(parent, corpus, run):
    parent, corpus, run = (Path(p).resolve() for p in (parent, corpus, run))
    if any(run.is_relative_to(p) or p.is_relative_to(run) for p in (parent, corpus)):
        raise ValueError("Run location overlaps a frozen input")
    with RunLock(run):
        package = run / "dataset"
        parent_hash = findings._sha(parent / "manifest.json")
        if package.exists():
            if read_json(package / "manifest.json")["parent_manifest_sha256"] != parent_hash:
                raise ValueError("Run already contains a different parent")
            verify(package)
            return read_json(package / "summary.json")
        scale.verify(parent)
        if (findings._sha(corpus / "source_manifest.json") !=
                read_json(parent / "source/quality_manifest.json")["source_corpus"]["manifest_sha256"]):
            raise ValueError("BTXRD source corpus differs from the parent")
        positive, controls, pool = select(parent)
        print(f"Selected {len(positive)} additional positive views and {len(controls)} explicit source controls", flush=True)
        payload, summary = outputs(parent, positive, controls, pool, corpus)
        with tempfile.TemporaryDirectory(dir=run) as scratch:
            stage = Path(scratch) / "dataset"
            shutil.copytree(parent, stage / "parent")
            for row in [*(r for _, r in positive), *controls]:
                paths = [row["image"]["path"]]
                if row.get("region_annotation"):
                    paths.append(row["region_annotation"]["path"])
                for name in paths:
                    (stage / name).parent.mkdir(exist_ok=True)
                    shutil.copyfile(_safe_file(corpus, name), stage / name)
            for name, text in payload.items():
                path = stage / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(text, encoding="utf-8")
            write_json(stage / "summary.json", summary)
            write_json(stage / "manifest.json", {"schema_version": VERSION, "parent_manifest_sha256": parent_hash,
                "counts": {"train": TARGET, "validation": 0, "test": 0},
                "artifacts": {p.relative_to(stage).as_posix(): findings._sha(p) for p in stage.rglob("*")
                              if p.is_file() and not p.is_relative_to(stage / "parent")}})
            verify(stage)
            stage.rename(package)
        return summary


def data_card():
    return ("# BTXRD 图像级报告训练数据 · 3,000 张\n\n"
            "3,000 张原始 X 光片含 1,485 张良性或恶性来源阳性图和 1,515 张来源无目标骨肿瘤对照图。"
            "保留千张包的全部原图与报告，新增 485 张阳性和 1,515 张对照。阳性使用同一套框和轮廓推导规则。"
            "对照依赖原表明确的来源正常类及全部肿瘤旗标为零，目标文本的否定范围只覆盖骨肿瘤。\n\n"
            "每条提供 Findings、Impression 与可追溯结构化标签。BTXRD 患者及检查身份未知，整来源用于训练。"
            "原始分类未独立医学验证。图像内左右、实际解剖病灶侧别与病理诊断有各自的证据范围。\n\n"
            "[BTXRD 原件及作者署名，CC BY 4.0](https://doi.org/10.6084/m9.figshare.27865398.v1)\n")
