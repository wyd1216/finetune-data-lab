"""Publish patient-grouped public XR development validation from source evidence."""

import argparse
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from finetune_data_lab import digital_hand_atlas, rrg_hme
from finetune_data_lab.fracatlas_benchmark import _publish
from finetune_data_lab.quality import inspect_image
from finetune_data_lab.rrg import (
    asset,
    file_sha,
    jsonl,
    register_release,
    require,
    verify_report_release,
)
from finetune_data_lab.rrg_history import excluded_images, index, permitted
from finetune_data_lab.storage import RunLock, read_json, write_json

VERSION = "bone-xr-public-development-v1"
ASSET = "bone_xr_public_development_v1"
SOURCE_LICENSE = {"HME": "CC-BY-4.0", "DHA": "public source, local research and education"}


def load_hme(run):
    plan = rrg_hme.read_source(run)
    source = run / "source"
    metadata = "metadata.csv"
    annotation = "annotations/coco/train/_annotations.coco.json"
    for name in (metadata, annotation):
        require(file_sha(source / name) == plan[name]["sha256"], "HME source reference changed")
    assigned = rrg_hme.official_assignments(plan, source / metadata)
    coco = rrg_hme.coco_boxes(read_json(source / annotation))
    names = {name for name, row in assigned.items() if row["split"] == "train"}
    require(set(coco) == {name for name in names if assigned[name]["class"] == "hme"},
            "HME source assignment and COCO membership differ")
    candidates, rejected = [], []
    for name in sorted(names):
        row = assigned[name]
        patient = f"{rrg_hme.PATIENT_NAMESPACE}:{row['Patient_id']}"
        path = source / row["source_path"]
        info, labels = coco.get(name, (None, []))
        if row["source_patient_partition_conflict"] or not path.is_file():
            rejected.append({"id": name, "patient_id": patient, "reason":
                            "upstream_patient_partition_conflict" if row["source_patient_partition_conflict"]
                            else "missing_source_image"})
            continue
        pin = plan[row["source_path"]]
        identity = inspect_image(path, pin["sha256"])
        with Image.open(path) as image:
            require(image.getexif().get(274) in (None, 1), "HME annotation orientation changed")
        if info:
            require([info["width"], info["height"]] == [identity["width"], identity["height"]],
                    "HME image and COCO dimensions disagree")
        candidates.append({"id": f"hme-new-{path.stem}", "patient_id": patient, "source": "HME",
                           "region": row["bone_location"], "source_partition": "train", "path": path,
                           "positive": row["class"] == "hme", "boxes": [v["bbox_xywh_pixels"] for v in labels],
                           "identity": identity, "source_pin": pin, "source_metadata": row,
                           "eligible": int(row["number_exostoses"]) == len(labels)})
    return candidates, rejected


def load_atlas(run):
    receipt = run / "atlas.json"
    require(receipt.is_file(), "Missing Atlas receipt for the requested public XR cohort")
    data = read_json(receipt)
    require(data["source"] == digital_hand_atlas.PAGE and data["archive_bytes"] == digital_hand_atlas.SIZE
            and data["archive_last_modified"] == digital_hand_atlas.REVISION, "Atlas source revision changed")
    records = data["records"]
    require(0 < len(records) == len({r["image"] for r in records}) == len({r["patient_group"] for r in records}),
            "Empty or repeated Atlas patient or image")
    candidates = []
    for row in records:
        key = row["source_key"]
        require(re.fullmatch(r"[0-9]+", key) and row["image"] == f"dha-{key}.png"
                and Path(row["member"]).stem == key and re.fullmatch(r"DHA:[0-9a-f]{64}", row["patient_group"])
                and re.fullmatch(r"[0-9a-f]{64}", row["jpeg_sha256"]), "Invalid Atlas image or patient binding")
        path = asset(run / "atlas", row["image"])
        with Image.open(path) as image:
            require(image.format == "PNG" and not image.info and image.mode == "L",
                    "Atlas display must be a metadata-free grayscale PNG")
        candidates.append({"id": path.stem, "patient_id": row["patient_group"], "source": "DHA",
                           "region": "hand/wrist", "source_partition": None, "path": path,
                           "positive": False, "boxes": [], "identity": inspect_image(path, row["image_sha256"]),
                           "source_pin": row, "source_metadata": None, "eligible": True})
    return candidates


def publish(hme, atlas, shared):
    destination = shared / "benchmarks" / VERSION
    license_name = "per source; HME CC-BY-4.0; DHA local research and education"
    with RunLock(hme):
        if destination.exists():
            verified = verify_report_release(destination)
            register_release(shared, destination, asset_id=ASSET, purpose="patient_grouped_xr_evaluation_only",
                             license_name=license_name)
            return verified
        candidates, rejected = load_hme(hme)
        candidates.extend(load_atlas(atlas))
        history = index(shared, hme.parent)
        denied, btxrd = rrg_hme.btxrd_exclusions(shared)
        historical = excluded_images(history, "validation")
        pixels = defaultdict(set)
        excluded_patients = {row["patient_id"] for row in rejected}
        rejects_by_patient = {}
        for row in candidates:
            ident = row["identity"]
            keys = {ident["sha256"], ident["pixel_sha256"]}
            if row["source"] == "DHA":
                keys.add(row["source_pin"]["jpeg_sha256"])
            patient = row["patient_id"]
            pixels[ident["pixel_sha256"]].add(patient)
            if keys & denied:
                rejects_by_patient[patient] = "BTXRD_image_overlap"
            elif keys & historical or not permitted(patient, "validation", history):
                rejects_by_patient[patient] = "prior_project_exposure"
        for groups in pixels.values():
            if len(groups) > 1:
                for patient in groups:
                    rejects_by_patient[patient] = "pixel_collision_across_patient_groups"
        with tempfile.TemporaryDirectory(prefix=".xr-validation-", dir=destination.parent) as temp:
            stage = Path(temp) / VERSION
            (stage / "images").mkdir(parents=True)
            reports, labels, seen_pixels = [], [], set()
            for row in candidates:
                patient = row["patient_id"]
                pixel = row["identity"]["pixel_sha256"]
                reason = rejects_by_patient.get(patient)
                if patient in excluded_patients:
                    reason = "patient_has_missing_or_conflicting_source_view"
                if reason or not row["eligible"] or pixel in seen_pixels:
                    rejected.append({"id": row["id"], "patient_id": patient,
                                     "reason": reason or ("source_count_conflict" if not row["eligible"] else "duplicate_view")})
                    continue
                seen_pixels.add(pixel)
                relative = f"images/{row['id']}.png"
                shutil.copyfile(row["path"], stage / relative)
                require(file_sha(stage / relative) == row["identity"]["sha256"], "XR source changed during staging")
                report = {"sample_id": row["id"], "patient_id": patient, "split": "validation",
                          "images": [relative], "source": row["source"], "body_region": row["region"]}
                if row["source"] == "HME":
                    findings, impression = rrg_hme.report_text(row["region"], row["boxes"])
                    reference = "author_exostosis_boxes" if row["positive"] else "author_normal_control"
                else:
                    findings = "Left hand and wrist radiograph from the source normal development cohort."
                    impression = "Source normal skeletal development control."
                    reference = "atlas_normal_development_control"
                reports.append(report | {"findings": findings, "impression": impression})
                labels.append({k: v for k, v in row.items() if k not in ("path", "eligible")} |
                              {"sample_id": row["id"], "image": relative, "reference": reference,
                               "original_images": [{"pixel_sha256": pixel, "source_receipt": {
                                   "sha256": row["source_pin"].get("jpeg_sha256", row["identity"]["sha256"])}}]})
            groups = Counter((r["source"], r["positive"]) for r in labels)
            require(groups["HME", True] and groups["HME", False], "HME development set lacks a reference class")
            summary = {"status": "partial", "scope": "evaluation_only",
                       "splits": {"train": 0, "validation": len(reports), "test": 0},
                       "patients": len({r["patient_id"] for r in labels}), "BTXRD": btxrd,
                       "duplicate_hash_method": "source byte SHA-256 and EXIF-oriented RGB pixel SHA-256",
                       "source_images": {source: sum(r["source"] == source for r in labels) for source in SOURCE_LICENSE},
                       "sources": {source: {"positive": groups[source, True], "negative": groups[source, False],
                                    "patient_groups": len({r["patient_id"] for r in labels if r["source"] == source}),
                                    "regions": dict(Counter(r["region"] for r in labels if r["source"] == source))}
                                   for source in SOURCE_LICENSE},
                       "missing": ["additional patient-disjoint wrist lesion positives", "lesion-adjudicated wrist negatives"],
                       "rejections": dict(Counter(r["reason"] for r in rejected))}
            for name, items in (("validation", reports), ("labels", labels), ("rejected", rejected)):
                (stage / f"{name}.jsonl").write_text(jsonl(items), encoding="utf-8")
            write_json(stage / "summary.json", summary)
            source_ref = stage / "source-reference"
            source_ref.mkdir()
            shutil.copyfile(hme / "source/metadata.csv", source_ref / "hme-metadata.csv")
            shutil.copyfile(hme / "source/annotations/coco/train/_annotations.coco.json", source_ref / "hme-train-coco.json")
            if groups["DHA", False]:
                atlas_receipt = read_json(atlas / "atlas.json")
                write_json(source_ref / "atlas-transfer.json", {k: v for k, v in atlas_receipt.items() if k != "records"})
            (stage / "DATA_CARD.md").write_text(
                f"""# Public X-ray development evaluation

{summary['splits']['validation']} radiographs from {summary['patients']} source patient groups.
HME supplies {groups['HME', True]} annotated exostosis views and {groups['HME', False]} author normal controls.
The original author train assignment is preserved as source metadata. Its eligible groups are used for local validation only.
[Aridhi and Mohsni, HME v5, CC BY 4.0]({rrg_hme.SOURCE}).

Children's Hospital Los Angeles supplies {groups['DHA', False]} hand/wrist views from the Digital Hand Atlas normal-development cohort.
The cohort was clinically screened for normal skeletal development and the source images were read for bone age.
These are normal-cohort screening controls with no per-view focal-lesion adjudication in the source.
The JPEG display was decoded to grayscale PNG with metadata removed for local research.
[USC archive]({digital_hand_atlas.PAGE}) · [Source methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC1978493/).

All rows are grouped by source patient, and exact file and normalized pixel identities were screened against the available fingerprints for all 3,746 BTXRD records. Cross-source patient identity and perceptual near duplicates remain unverified.
""", encoding="utf-8")
            write_json(stage / "manifest.json", {"version": VERSION, "files": {
                path.relative_to(stage).as_posix(): file_sha(path) for path in sorted(stage.rglob("*")) if path.is_file()}})
            receipt = summary | {"manifest_sha256": file_sha(stage / "manifest.json")}
            write_json(stage.with_suffix(".validation.json"), receipt)
            verified = verify_report_release(stage)
            receipt_path = destination.with_suffix(".validation.json")
            if receipt_path.exists():
                require(read_json(receipt_path) == receipt, "Prior validation publication differs")
            else:
                _publish(stage.with_suffix(".validation.json"), receipt_path)
            _publish(stage, destination)
            register_release(shared, destination, asset_id=ASSET, purpose="patient_grouped_xr_evaluation_only",
                             license_name=license_name)
            return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hme", type=Path, required=True)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("../datasets"))
    parser.add_argument("--download", action="store_true", help="Fetch public files before publication")
    args = parser.parse_args()
    shared = args.data_root.resolve()
    if args.download and not (shared / "benchmarks" / VERSION).exists():
        with RunLock(args.hme):
            rrg_hme.acquire(args.hme, rrg_hme.read_source(args.hme, download=True), source_train=True)
        with RunLock(args.atlas):
            receipt = args.atlas / "atlas.json"
            if not receipt.exists():
                write_json(receipt, digital_hand_atlas.acquire(args.atlas / "atlas"))
    print(publish(args.hme, args.atlas, shared), flush=True)
