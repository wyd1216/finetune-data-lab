"""Build a train-only candidate, or replay the full source audit against a frozen package."""

import argparse
from collections import Counter
from pathlib import Path
import random
import shutil
import tempfile

from build_btxrd_priority_rrg import (INDEX, PARENT, PARENT_PIN, PREPARED, PROJECT, RELEASES,
                                      SHARED, fingerprint, frozen_images)
from finetune_data_lab import btxrd, btxrd_instances, btxrd_report_expansion, localization_geometry
from finetune_data_lab.localization import image_identity
from finetune_data_lab.localization_geometry import GeometryRejection
from finetune_data_lab.quality import inspect_image
from finetune_data_lab.rrg import asset, export_visual_report, file_sha, jsonl, require, rows
from finetune_data_lab.storage import RunLock, read_json, write_json

NAME = "btxrd-xr-rrg-v2"
RUN = PROJECT / "runs" / NAME
PINS = {
    "index": "438e8aab44365f8cb564a1bf62793d6c7248525487595699ce568dbda92f85b0",
    "quality": "472bf6fac66cdd2bf0bbc23b005fe0dff6260fe3aa573855bda6acab04b89019",
    "identity_v8": "34be87bd3c586105f28603b1fc6ce6b7fabe944156d6128cff9520969136e9a6",
    "parent": PARENT_PIN,
}


def pinned(path, pin):
    require(file_sha(path) == pin, f"Source pin differs: {path}")
    return path


def candidates():
    index = read_json(pinned(INDEX, PINS["index"]))
    records = {f["path"]: f["sha256"] for f in index["files"]}
    raw = rows(pinned(INDEX.with_name("records.jsonl"), records["records.jsonl"]))
    quality = RELEASES / "bone-localization-v1"
    pins = read_json(pinned(quality / "manifest.json", PINS["quality"]))["artifacts"]
    rejected = rows(pinned(quality / "localization_quality.jsonl", pins["localization_quality.jsonl"]))
    extra = {r["source_id"] for r in rejected if "unsupported_shape_count" in r["reasons"]}
    parent = RELEASES / PARENT
    pins = read_json(pinned(parent / "manifest.json", PARENT_PIN))["artifacts"]
    old = {r["source_id"]: r for r in rows(pinned(parent / "accepted.jsonl", pins["accepted.jsonl"]))}
    require(len(extra) == 222 and len(old) == 3000 and not extra.intersection(old), "Candidate pool changed")
    corpus = index["source_corpus"]["manifest_sha256"]
    sources = read_json(pinned(PREPARED / "source_manifest.json", corpus))
    files = {f["path"]: f["sha256"] for f in sources["files"]}
    selected = [r for r in raw if r["source_id"] in extra or r["source_id"] in old]
    require(len(selected) == len({r["source_id"] for r in selected}) == 3222, "Duplicate or missing candidate")
    return selected, old, files, corpus, pinned(parent / "dataset_info.json", pins["dataset_info.json"])


def screen(selected, files):
    union = read_json(pinned(SHARED / "benchmarks/identity-union-v8.json", PINS["identity_v8"]))
    blocked = {r.get(k) for field in ("images", "raw_images", "undecodable_images")
               for r in union[field] for k in ("sha256", "pixel_sha256") if r.get(k)}
    pins, frozen = frozen_images()
    blocked.update(v for sha, pixel, _ in frozen.values() for v in (sha, pixel))
    hashes, pairs, reasons = {}, [], {}
    for row in selected:
        key, source = row["source_id"], row["image"]
        require(row["source_quality"]["status"] == "eligible" and row["source_group"] == btxrd.GROUP_ID
                and row["patient_id"] is None and row["split"] is None, "Ineligible source row")
        path = asset(PREPARED, source["path"])
        info = inspect_image(path, files[source["path"]])
        require(info == source["integrity"], "Changed source pixels")
        h = fingerprint(path)
        if {info["sha256"], info["pixel_sha256"]} & blocked or any(
                (h ^ other).bit_count() <= 6 for _, _, other in frozen.values()):
            reasons[key] = "evaluation_overlap"
        for previous, other in hashes.items():
            distance = (h ^ other).bit_count()
            if distance <= 6:
                pairs.append({"ids": [previous, key], "distance": distance})
                for item in (previous, key):
                    reasons.setdefault(item, "near_duplicate_review")
        hashes[key] = h
    return pins, len(frozen), pairs, reasons


def derive(row, files):
    raw = row["original_labels"]
    source = row["image"]
    info = source["integrity"]
    region = row["region_annotation"]
    if not region:
        require(row["source_class"] == "normal" and all(raw[k] == "0" for k in btxrd_report_expansion.FLAGS),
                "Missing annotation does not imply a normal control")
        return []
    require(row["source_class"] in ("benign", "malignant") and region["pairing_valid"], "Invalid source label")
    annotation = read_json(pinned(asset(PREPARED, region["path"]), files[region["path"]]))
    identity = image_identity(asset(PREPARED, source["path"]), info, row["image_id"])
    labels = [name for name in btxrd.DIAGNOSES if raw[name] == "1"]
    return btxrd_instances.instances(annotation, info["width"], info["height"], labels, identity)


def build(stage):
    selected, old, files, corpus, registration = candidates()
    pins, frozen_count, pairs, excluded = screen(selected, files)
    print(f"Screened {len(selected)} candidates, {len(pairs)} near pairs", flush=True)
    accepted, evidence, audit = [], [], []
    for row in selected:
        key, source, raw = row["source_id"], row["image"], row["original_labels"]
        path = source["path"]
        info = source["integrity"]
        if key in old:
            require(old[key]["image_sha256"] == info["sha256"] and old[key]["split"] == "train",
                    "Parent binding mismatch")
        review = {"source_id": key, "from_parent": key in old, "source_class": row["source_class"]}
        try:
            regions = derive(row, files)
            require((len(regions) > 1) == (key not in old), "Unexpected number of regions")
            review["region_count"] = len(regions)
        except GeometryRejection as exc:
            review["geometry_error"] = exc.code
            excluded.setdefault(key, exc.code)
        review["decision"] = excluded.get(key, "accepted")
        audit.append(review)
        if key in excluded:
            continue
        target = stage / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(asset(PREPARED, path), target)
        pinned(target, info["sha256"])
        view, = [k for k in btxrd.VIEWS if raw[k] == "1"]
        anatomy = [k for k in btxrd.ANATOMY if raw[k] == "1"]
        body = [k for k in btxrd.REGIONS if raw[k] == "1"]
        findings, impression = btxrd_instances.report(regions)
        context = " of the " + " and ".join(body) if body else ""
        findings = f"{view.capitalize()} radiograph{context}. {findings}"
        record = {"source_id": key, "image": path, "images": [path], "image_sha256": info["sha256"],
                  "instruction": btxrd_instances.PROMPT, "split": "train", "findings": findings,
                  "impression": impression, "report": f"Findings: {findings}\nImpression: {impression}",
                  "report_source": "synthetic_source_annotation"}
        accepted.append(record)
        region = row["region_annotation"]
        evidence.append({"source_id": key, "image": path, "image_identity": info, "status": "eligible",
                         "source_group": row["source_group"], "patient_id": None, "exam_id": None,
                         "source_table_row": row["table_row"], "source_class": row["source_class"],
                         "annotation": region, "annotation_sha256": files[region["path"]] if region else None,
                         "original_labels": raw, "view": view, "body_regions": body, "image_anatomy": anatomy,
                         "target_present": bool(regions), "regions": regions, "lesion_count": None,
                         "patient_laterality": None, "physical_size_mm": None, "lesion_anatomy": None})
    require(len({e["image_identity"]["pixel_sha256"] for e in evidence}) == len(accepted),
            "Repeated accepted pixels")
    counts = Counter(len(e["regions"]) for e in evidence)
    require(sum(v for k, v in counts.items() if k > 1) > 0, "No multi-region references")
    order = list(range(len(accepted)))
    random.Random(42).shuffle(order)
    accepted, evidence = ([group[i] for i in order] for group in (accepted, evidence))
    for name, group in (("accepted", accepted), ("evidence", evidence), ("audit", audit), ("near_pairs", pairs)):
        (stage / f"{name}.jsonl").write_text(jsonl(group))
    shutil.copyfile(registration, stage / "dataset_info.json")
    for framework in ("trl", "llamafactory"):
        folder = stage / framework
        folder.mkdir()
        (folder / "train.jsonl").write_text(jsonl(export_visual_report(r, framework) for r in accepted))
        for split in ("validation", "test"):
            (folder / f"{split}.jsonl").write_text("")
    summary = {"candidates": len(selected), "accepted": len(accepted), "by_region_count": dict(counts),
               "source_classes": dict(Counter(e["source_class"] for e in evidence)),
               "excluded": dict(Counter(excluded.values())), "near_pairs": len(pairs),
               "multi_review": dict(Counter(r["decision"] for r in audit if not r["from_parent"])),
               "frozen_images_screened": frozen_count, "medical_validation": False}
    write_json(stage / "summary.json", summary)
    (stage / "DATA_CARD.md").write_text(
        f"# BTXRD XR-RRG v2 · partial\n\n{len(accepted)} train-only images including "
        f"{len(accepted) - counts[0] - counts[1]} multi-region images. Derived from the "
        "[BTXRD authors’ original release](https://doi.org/10.6084/m9.figshare.27865398.v1), CC BY 4.0. "
        "Overlaps the 3000-image parent. Keep the whole source together. Patient and study IDs unknown. "
        "Image-relative coordinates are normalized to 0–1000, minima rounded down and maxima up. "
        "Unique rectangle/contour pairing under strict containment and equal source labels. "
        "Regions are annotations, not independently verified lesion counts. Synthetic English reports only. "
        "Controls exclude the target tumor only. No independent clinical validation or training benefit established. "
        "Use evidence.jsonl for source rows, pixel geometry and provenance only. "
        "Audit decisions and dHash candidates are in audit.jsonl and near_pairs.jsonl.\n")
    write_json(stage / "manifest.json", {"schema_version": NAME, "source_pins": PINS, "parent": PARENT,
        "source_manifest_sha256": corpus, "source_group": btxrd.GROUP_ID, "license": "CC-BY-4.0",
        "seed": 42, "near_duplicate_distance": 6, "evaluation_pins": pins, "status": "partial",
        "counts": {"train": len(accepted), "validation": 0, "test": 0},
        "code": {p.name: file_sha(p) for p in (Path(__file__), Path(btxrd_instances.__file__),
                  Path(localization_geometry.__file__), Path(__file__).with_name("build_btxrd_priority_rrg.py"))},
        "files": {p.relative_to(stage).as_posix(): file_sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    with RunLock(RUN), tempfile.TemporaryDirectory(dir=RUN) as tmp:
        stage = Path(tmp)
        package = args.verify or RUN / "package"
        require(args.verify or not package.exists(), "Use --verify to check an existing build")
        summary = build(stage)
        if args.verify:
            files = lambda root: {p.relative_to(root): file_sha(p) for p in root.rglob("*") if p.is_file()}
            require(files(stage) == files(package), "Source replay differs from package")
        else:
            stage.rename(package)
        print(summary)


if __name__ == "__main__":
    main()
