"""Build the 1,000-image BTXRD report release from frozen source annotations."""
from collections import Counter
import json
from pathlib import Path
import shutil
import tempfile

from . import btxrd_findings as findings, btxrd_report as pilot
from .case_diagnosis import make_adapters
from .curated_source import _safe_file
from .localization_export import _registration
from .storage import RunLock, read_json, write_json


VERSION = "btxrd-annotation-report-1000-1"
QUOTAS = {"osteosarcoma": 260, "other_malignant": 37, "benign": 703}
TARGET = sum(QUOTAS.values())
PILOT_FILES = ("pilot_manifest.json", "pilot_accepted.jsonl")
HORIZONTAL_THIRDS = ("image-left", "central", "image-right")


def render(record, cohort, source):
    """Use the box for image position and the table for radiograph context."""
    # Start with the v2 structured labels and report schema.
    row = {"source_id": record["source_id"], "image": record["image"], "split": "train",
           "image_sha256": record["image_identity"]["sha256"], "fact_group": record["fact_group"],
           "report_source": "synthetic_annotation_template", "findings": ""}
    report, labels, evidence = pilot.derive(row, record, source, image_prefix="")
    image = labels["image_level"]
    lesion = labels["lesion_annotation"]
    x_min, _, x_max, _ = lesion["bbox_xyxy_px"]
    width, height = lesion["image_width_px"], lesion["image_height_px"]
    horizontal = HORIZONTAL_THIRDS[min(2, int(3 * (x_min + x_max) / (2 * width)))]
    vertical = lesion["bbox_center_image_third"]
    projection, = image["projections"]
    region, = image["body_regions"]
    anatomy = [name.replace("-joint", " joint") for name in image["anatomy"]]
    projected_area = ", ".join(anatomy[:-1]) + " and " + anatomy[-1] if len(anatomy) > 1 else anatomy[0]
    impression = f"Bone lesion centered in the {vertical} row, {horizontal} column of this {projection} radiograph."
    description = (f"{projection.capitalize()} radiograph of the {region}. Recorded anatomy includes the {projected_area}. "
                   f"A bone lesion is centered in the {vertical} row and {horizontal} column of the image.")
    extent = lesion["contour_extent_image_thirds"]
    if extent:
        zones = " and ".join(extent) if len(extent) == 2 else "upper, middle, and lower"
        description += f" The annotated contour spans the {zones} thirds of the image."

    points = lesion["polygon_xy_px"]
    xs, ys = zip(*points, strict=True)
    lesion.update(bbox_center_horizontal_image_third=horizontal, contour_bounds_xyxy_px=[min(xs), min(ys), max(xs), max(ys)],
                  contour_area_image_fraction=lesion["contour_area_px"] / (width * height))
    labels["source"]["sampling_cohort"] = cohort
    report.update(findings=description, impression=impression,
                  report=f"Findings: {description}\nImpression: {impression}")
    evidence.update(template="btxrd-annotated-view-and-grid-1", source_table_columns=[*image["projections"], *image["body_regions"],
                        *image["anatomy"]], box_center_image_grid={"row": vertical, "column": horizontal},
                    contour_extent_image_thirds=extent)
    return report, labels, evidence


def source_paths(index, localization, benchmark, original):
    values = (index / "manifest.json", index / "records.jsonl", localization / "manifest.json",
              localization / "localization_quality.jsonl", benchmark, original / "manifest.json", original / "accepted.jsonl")
    return dict(zip(findings.SOURCE_FILES + PILOT_FILES, values, strict=True))


def binding(paths):
    return {"schema_version": VERSION, "seed": findings.SEED, "quotas": QUOTAS,
            "sources": {name: findings._sha(path) for name, path in paths.items()},
            "license": "cc-by-4.0", "source_revision": "figshare:27865398:v1"}


def outputs(selected, records, pools, paths):
    old = read_json(paths["pilot_manifest.json"])
    if (old["schema_version"] != pilot.VERSION
            or old["artifacts"]["accepted.jsonl"] != findings._sha(paths["pilot_accepted.jsonl"])):
        raise ValueError("Invalid BTXRD report pilot binding")
    prior = {r["source_id"]: r["image_sha256"] for r in findings.lines(paths["pilot_accepted.jsonl"])}
    reports, labels, audit, trl, factory = [], [], [], [], []
    checksums = {}
    for (cohort, source), record in zip(selected, records, strict=True):
        if record["status"] != "eligible":
            continue
        report, label, evidence = render(record, cohort, source)
        reports.append(report)
        labels.append(label)
        audit.append(evidence)
        checksums[record["source_id"]] = report["image_sha256"]
        a, b = make_adapters([report["image"]], pilot.INSTRUCTION, report["report"])
        trl.append(a)
        factory.append(b)
    if (len(checksums) != len(reports) or len(set(checksums.values())) != len(reports)
            or len(prior) != old["counts"]["train"] or not prior.items() <= checksums.items()):
        raise ValueError("Scale release must retain the verified pilot images with no duplicates")
    summary = {"status": "complete" if len(reports) == TARGET else "partial", "target_images": TARGET,
        "train_images": len(reports), "pilot_images_included": len(prior), "new_images": len(reports) - len(prior),
        "findings_rows": len(reports), "impression_rows": len(reports), "structured_label_rows": len(labels),
        "distinct_reports": len({r["report"] for r in reports}), "distinct_impressions": len({r["impression"] for r in reports}),
        "source_cohorts": dict(Counter(r["source"]["sampling_cohort"] for r in labels)),
        "source_lesion_categories": dict(Counter(r["source_reference"]["annotated_lesion_category"] for r in labels)),
        "source_projections": dict(Counter(r["image_level"]["projections"][0] for r in labels)),
        "source_body_regions": dict(Counter(r["image_level"]["body_regions"][0] for r in labels)),
        "contour_extent_rows": sum(bool(r["lesion_annotation"]["contour_extent_image_thirds"]) for r in labels),
        "rejections": dict(Counter(r["reason"] for r in records if r["status"] == "quarantined")),
        "eligible_pool": pools, "patient_count": None, "exam_count": None, "model_calls": 0,
        "clinical_validation": "not_run", "training_started": False}
    payload = {"accepted.jsonl": findings._jsonl(reports), "labels.jsonl": findings._jsonl(labels),
        "evidence.jsonl": findings._jsonl(audit), "dataset_info.json": json.dumps(_registration(), indent=2),
        "DATA_CARD.md": data_card(summary)}
    for name, rows in (("trl", trl), ("llamafactory", factory)):
        for split in ("train", "validation", "test"):
            payload[f"{name}/{split}.jsonl"] = findings._jsonl(rows if split == "train" else [])
    return payload, summary


def verify(package):
    package = Path(package).resolve()
    manifest = read_json(package / "manifest.json")
    files = {p.relative_to(package).as_posix(): p for p in package.rglob("*") if p.is_file()}
    if any(p.is_symlink() for p in package.rglob("*")) or set(files) != set(manifest["artifacts"]) | {"manifest.json"}:
        raise ValueError("BTXRD scale package inventory mismatch")
    if any(findings._sha(files[name]) != sha for name, sha in manifest["artifacts"].items()):
        raise ValueError("Changed BTXRD scale artifact")
    sources = {n: files[f"source/{n}"] for n in findings.SOURCE_FILES + PILOT_FILES}
    if manifest["binding"] != binding(sources) or manifest["schema_version"] != VERSION:
        raise ValueError("BTXRD scale binding mismatch")
    selected, pools = findings.source_selection(sources, quotas=QUOTAS)
    records = findings.materialize_records(selected, package)
    payload, summary = outputs(selected, records, pools, sources)
    expected = (set(payload) | {"manifest.json", "summary.json"} | {f"source/{n}" for n in sources}
                | {r[field] for r in records for field in ("image", "annotation")})
    if (set(files) != expected or any(files[name].read_text(encoding="utf-8") != text for name, text in payload.items())
            or read_json(files["summary.json"]) != summary
            or manifest["counts"] != {"train": summary["train_images"], "test": 0, "validation": 0}):
        raise ValueError("Scale report or labels differ from frozen sources")
    return {"status": "passed", "samples": summary["train_images"], "model_calls": 0}


def build(index, localization, benchmark, original, run, *, resume=False):
    index, localization, benchmark, original, run = (Path(p).resolve() for p in (index, localization, benchmark, original, run))
    sources = source_paths(index, localization, benchmark, original)
    corpus = (index / read_json(sources["quality_manifest.json"])["source_corpus"]["path"]).resolve(strict=True)
    if any(run.is_relative_to(p) or p.is_relative_to(run) for p in (index, corpus, localization, benchmark.parent, original)):
        raise ValueError("Scale run must stay outside immutable inputs")
    with RunLock(run):
        request = binding(sources)
        checkpoint = run / "binding.json"
        if checkpoint.exists():
            if not resume or read_json(checkpoint) != request:
                raise ValueError("Scale resume requires unchanged source, pilot and benchmark")
        else:
            if any(p.name != ".run.lock" for p in run.iterdir()):
                raise ValueError("Scale run directory must be empty")
            write_json(checkpoint, request)
        package = run / "dataset"
        if package.exists():
            if read_json(package / "manifest.json")["binding"] != request:
                raise ValueError("Scale package belongs to a different run")
            verify(package)
            return read_json(package / "summary.json")
        pilot.verify(original)
        selected, pools = findings.source_selection(sources, quotas=QUOTAS)
        print(f"Selected {len(selected)} BTXRD images from {sum(pools.values())} eligible source images", flush=True)
        records = findings.materialize_records(selected, corpus)
        payload, summary = outputs(selected, records, pools, sources)
        with tempfile.TemporaryDirectory(dir=run) as temp:
            stage = Path(temp) / "dataset"
            (stage / "source").mkdir(parents=True, mode=0o700)
            for name, path in sources.items():
                shutil.copyfile(path, stage / "source" / name)
            for record in records:
                for field in ("image", "annotation"):
                    name = record[field]
                    (stage / name).parent.mkdir(exist_ok=True)
                    shutil.copyfile(_safe_file(corpus, name), stage / name)
            for name, text in payload.items():
                path = stage / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(text, encoding="utf-8")
            write_json(stage / "summary.json", summary)
            write_json(stage / "manifest.json", {"schema_version": VERSION, "binding": request,
                "counts": {"train": summary["train_images"], "validation": 0, "test": 0},
                "artifacts": {p.relative_to(stage).as_posix(): findings._sha(p) for p in stage.rglob("*") if p.is_file()}})
            verify(stage)
            stage.rename(package)
        return summary


def data_card(summary):
    return ("# BTXRD 骨肿瘤 X 光报告与结构化标签 · 1,000 张\n\n"
            f"交付 {summary['train_images']} 张原始图像，每张图配对英文 Findings、Impression 和结构化标签。"
            f"包含上一版的 {summary['pilot_images_included']} 张，新增 {summary['new_images']} 张。"
            "按固定种子选取全部合格恶性来源图并抽取良性图。BTXRD 全来源为训练用途，患者和检查数量未知。\n\n"
            "报告按源表投照与图像级解剖覆盖、原标注框和轮廓确定性生成。纵横分区均针对显示图像，"
            "横向分区使用 image-left 和 image-right 标记。结构化标签保存源病种、良恶性、参考印象、坐标、原始标注和几何派生值。"
            "缺少依据的患者侧别、病灶实际尺寸、分级及侵犯信息保留为 null。独立临床验收与训练收益待验证。\n\n"
            "来源为 BTXRD Figshare v1，许可为 CC BY 4.0。"
            "[原始数据与作者署名](https://doi.org/10.6084/m9.figshare.27865398.v1)\n")
