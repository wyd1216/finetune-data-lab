"""Expand a verified BTXRD findings package into reports with reusable source labels."""
import json
from pathlib import Path
import shutil
import tempfile

from . import btxrd, btxrd_findings as parent
from .case_diagnosis import make_adapters
from .localization_export import _registration
from .storage import RunLock, read_json, write_json


VERSION = "btxrd-annotation-report-1"
INSTRUCTION = "Write a concise English Findings and Impression for the bone lesion on this radiograph. Use image-relative locations."
REFERENCE_NAMES = {"other bt": "other benign tumor", "other mt": "other malignant tumor"}


def derive(row, evidence, source, *, image_prefix="parent/"):
    """Keep image-level context, lesion geometry and source-reference diagnosis distinct."""
    raw = source["original_labels"]
    behavior = btxrd._class_name(raw)
    geometry = evidence["geometry"]
    label = geometry["source_shape_label"]
    if (row["source_id"] != evidence["source_id"] or row["source_id"] != source["source_id"]
            or row["image_sha256"] != evidence["image_identity"]["sha256"]
            or row["image"] != evidence["image"] or row["split"] != "train"
            or label not in btxrd.DIAGNOSES or raw[label] != "1" or behavior not in {"benign", "malignant"}):
        raise ValueError("BTXRD report source/evidence/sample binding mismatch")
    center, = [f for f in evidence["facts"] if f["kind"] == "center" and f["concept"] == "bone lesion"]
    third, = center["thirds"]
    image = image_prefix + row["image"]
    impression = f"Bone lesion centered in the {third} third of the image."
    reference_name = REFERENCE_NAMES.get(label, label)
    source_impression = f"The source annotation labels the marked bone lesion as {reference_name}."
    report = row | {"image": image, "instruction": INSTRUCTION, "impression": impression,
                    "report": f"Findings: {row['findings']}\nImpression: {impression}",
                    "findings_source": row["report_source"],
                    "impression_source": "deterministic_annotation_summary",
                    "report_source": "synthetic_annotation_report"}
    fact_receipt = {"status": "eligible", "source_id": row["source_id"], "image": image,
                    "image_identity": evidence["image_identity"], "source_fact_group": row["fact_group"],
                    "impression_fact_ids": [center["id"]], "annotation": image_prefix + evidence["annotation"],
                    "annotation_sha256": evidence["annotation_sha256"]}
    labels = {"source_id": row["source_id"], "image": image, "split": "train",
        "image_level": {"modality": "XR",
                        "projections": [k for k in btxrd.VIEWS if raw[k] == "1"],
                        "anatomy": [k for k in btxrd.ANATOMY if raw[k] == "1"],
                        "body_regions": [k for k in btxrd.REGIONS if raw[k] == "1"]},
        "lesion_annotation": {"present": True, "source_shape_label": label,
            "image_width_px": geometry["image_width"], "image_height_px": geometry["image_height"],
            "bbox_xyxy_px": geometry["pixel_bbox"], "bbox_xyxy_0_1000": geometry["normalized_bbox"],
            "polygon_xy_px": geometry["polygon_points"], "shape_indices": geometry["shape_indices"],
            "contour_pixels_by_image_third": dict(zip(("upper", "middle", "lower"),
                evidence["measurements"]["contour_pixels_by_third"], strict=True)),
            "contour_area_px": evidence["measurements"]["contour_raster_area_px"],
            "bbox_center_image_third": third,
            "contour_extent_image_thirds": next((f["thirds"] for f in evidence["facts"] if f["kind"] == "extent"), []),
            "lesion_anatomy": None, "patient_laterality": None, "physical_size_mm": None,
            "lesion_count": None, "histologic_grade": None, "invasion": None},
        "source_reference": {"behavior_category": behavior,
            "image_diagnosis_categories": [k for k in btxrd.DIAGNOSES if raw[k] == "1"],
            "annotated_lesion_category": reference_name, "impression": source_impression,
            "independent_medical_validation": None},
        "source": {"revision": "figshare:27865398:v1", "url": evidence["source_url"], "license": evidence["license"],
            "source_group": evidence["source_group"], "table_row": source["table_row"],
            "image_sha256": row["image_sha256"], "annotation": fact_receipt["annotation"],
            "annotation_sha256": evidence["annotation_sha256"], "original_labels": raw,
            "patient_id": None, "exam_id": None}}
    return report, labels, fact_receipt


def outputs(package):
    evidence = {r["source_id"]: r for r in parent.lines(package / "evidence.jsonl")}
    sources = {r["source_id"]: r for r in parent.lines(package / "source/records.jsonl")}
    reports, labels, receipts, trl, factory = [], [], [], [], []
    for row in parent.lines(package / "accepted.jsonl"):
        key = row["source_id"]
        report, label, receipt = derive(row, evidence[key], sources[key])
        reports.append(report)
        labels.append(label)
        receipts.append(receipt)
        a, b = make_adapters([report["image"]], INSTRUCTION, report["report"])
        trl.append(a)
        factory.append(b)
    summary = {"status": "complete", "train_images": len(reports), "new_images": 0,
        "findings_rows": len(reports), "impression_rows": len(reports), "structured_label_rows": len(labels),
        "source_reference_impression_rows": len(labels), "distinct_impressions": len({r["impression"] for r in reports}),
        "distinct_reports": len({r["report"] for r in reports}), "patient_count": None, "exam_count": None,
        "model_calls_for_expansion": 0, "original_findings": read_json(package / "summary.json")}
    payload = {"accepted.jsonl": parent._jsonl(reports), "labels.jsonl": parent._jsonl(labels),
               "evidence.jsonl": parent._jsonl(receipts), "dataset_info.json": json.dumps(_registration(), indent=2),
               "DATA_CARD.md": data_card(summary)}
    for name, rows in (("trl", trl), ("llamafactory", factory)):
        for split in ("train", "validation", "test"):
            payload[f"{name}/{split}.jsonl"] = parent._jsonl(rows if split == "train" else [])
    return payload, summary


def verify(package):
    root = Path(package).resolve()
    manifest = read_json(root / "manifest.json")
    original = root / "parent"
    if (manifest["schema_version"] != VERSION or original.is_symlink()
            or parent._sha(original / "manifest.json") != manifest["parent_manifest_sha256"]):
        raise ValueError("BTXRD report parent or contract mismatch")
    parent.verify(original)
    payload, summary = outputs(original)
    files = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file() and not p.is_relative_to(original)}
    expected = set(payload) | {"summary.json"}
    if (any(p.is_symlink() for p in root.rglob("*")) or expected != set(manifest["artifacts"])
            or set(files) != expected | {"manifest.json"}
            or any(parent._sha(files[name]) != sha for name, sha in manifest["artifacts"].items())
            or any(files[name].read_text(encoding="utf-8") != text for name, text in payload.items())
            or read_json(files["summary.json"]) != summary
            or manifest["counts"] != {"train": summary["train_images"], "validation": 0, "test": 0}):
        raise ValueError("BTXRD report differs from parent-derived report or labels")
    return {"status": "passed", "samples": summary["train_images"], "model_calls": 0}


def build(original, run, *, resume=False):
    original, run = Path(original).resolve(strict=True), Path(run).resolve()
    if run.is_relative_to(original) or original.is_relative_to(run):
        raise ValueError("Report run must stay outside the parent package")
    binding = {"schema_version": VERSION, "parent_manifest_sha256": parent._sha(original / "manifest.json")}
    with RunLock(run):
        checkpoint = run / "binding.json"
        if checkpoint.exists():
            if not resume or read_json(checkpoint) != binding:
                raise ValueError("Report resume requires the unchanged parent and contract")
        else:
            if any(p.name != ".run.lock" for p in run.iterdir()):
                raise ValueError("New BTXRD report run must be empty")
            write_json(checkpoint, binding)
        parent.verify(original)
        package = run / "dataset"
        if package.exists():
            verify(package)
            if read_json(package / "manifest.json")["parent_manifest_sha256"] != binding["parent_manifest_sha256"]:
                raise ValueError("Completed report does not match the requested parent")
            return read_json(package / "summary.json")
        payload, summary = outputs(original)
        with tempfile.TemporaryDirectory(dir=run) as scratch:
            stage = Path(scratch) / "dataset"
            shutil.copytree(original, stage / "parent")
            for name, text in payload.items():
                path = stage / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(text, encoding="utf-8")
            write_json(stage / "summary.json", summary)
            write_json(stage / "manifest.json", {**binding,
                "counts": {"train": summary["train_images"], "validation": 0, "test": 0},
                "artifacts": {name: parent._sha(stage / name) for name in (*payload, "summary.json")}})
            verify(stage)
            stage.rename(package)
        return summary


def data_card(summary):
    return ("# BTXRD 骨肿瘤 X 光 Findings、Impression 与结构化标签\n\n"
            f"本批在已验收的 {summary['train_images']} 张 BTXRD 图像上交付英文 Findings 和 Impression。"
            "训练输入为整张 X 光片及固定指令。Findings 复用已核验的文字，Impression 根据标注框中心所在分区汇总骨病灶。\n\n"
            "`labels.jsonl` 收录图像级解剖、投照和身体区域标签，病灶框、轮廓与图像分区，"
            "以及来源分类、诊断标签和来源参考印象。默认报告监督只采用影像标注支持的所见及印象。"
            "原始二值标签中的 0 表示该字段未激活。患者侧别、病灶实际尺寸、病理分级、侵犯及病灶总数等缺失信息记为 null。"
            "患者与检查身份未知，所有记录均用于训练。临床有效性与训练收益待独立验证。\n\n"
            "来源为 BTXRD Figshare v1，许可为 CC BY 4.0。"
            "[原始数据与作者署名](https://doi.org/10.6084/m9.figshare.27865398.v1)\n")
