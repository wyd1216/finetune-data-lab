"""Build a source-stratified X-ray RRG evaluation package from Mendeley HME v5."""

import csv
import json
import math
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import monotonic

import httpx
from PIL import Image

from .fracatlas_benchmark import _publish
from .quality import inspect_image
from .rrg import export_visual_report, file_sha, jsonl, register_release, require, rows, verify_report_release
from .rrg_history import audit, excluded_images, index, permitted
from .rrg_run import TransferLedger, TransferLimit, fetch_pinned_ranges
from .storage import append_event, digest, read_json, write_json


VERSION = "hme-xr-rrg-holdout-v1"
SOURCE = "https://doi.org/10.17632/w659rhr75s.5"
DATASET_ID = "w659rhr75s"
PATIENT_NAMESPACE = "Mendeley-HME"
SPLITS = {"train": "train", "valid": "validation", "test": "test"}
PATIENT_ID = re.compile(r"[A-Za-z0-9_-]+")
SOURCE_FILE = re.compile(r"(?:hme|normal)\d+\.png")
RANGE_BYTES = 384 * 1024
INSTRUCTION = "Write Findings and Impression for exostoses on this radiograph."
REGIONS = {"ankle", "arm", "forearm", "hand", "hip", "knee", "leg", "pelvis", "shoulder"}


def read_source(run, *, download=False):
    names = {"hme-metadata.json": f"datasets/{DATASET_ID}", "hme-folders.json": f"datasets/{DATASET_ID}/folders/5"}
    outputs = {}
    for name, endpoint in names.items():
        path = run / name
        if path.is_file() or not download:
            outputs[name] = read_json(path)
            continue
        with httpx.stream("GET", f"https://data.mendeley.com/public-api/{endpoint}", timeout=25) as response:
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                body.extend(chunk)
                require(len(body) <= 4 * 1024 * 1024, "HME metadata exceeds source limit")
        outputs[name] = json.loads(body)
    plan = source_plan(outputs["hme-metadata.json"], outputs["hme-folders.json"])
    for name, value in outputs.items():
        if not (run / name).is_file():
            write_json(run / name, value)
    return plan


def source_plan(metadata, directories):
    require(metadata["id"] == DATASET_ID and metadata["version"] == 5
            and metadata["doi"]["id"] == "10.17632/w659rhr75s.5"
            and metadata["data_licence"]["short_name"] == "CC BY 4.0", "Unexpected HME source version or license")
    directory = {entry["id"]: entry for entry in directories}
    require(len(directory) == len(directories), "Duplicate HME source folders")
    paths = {}
    for entry in metadata["files"]:
        name = entry["filename"]
        require(Path(name).name == name, "Invalid HME file name")
        stack, parent = [], entry.get("folder_id")
        while parent:
            require(parent in directory and len(stack) < 8, "Unresolved or cyclic HME folder path")
            item = directory[parent]
            fname = item["name"]
            require(Path(fname).name == fname and fname not in (".", ".."), "Invalid HME folder name")
            stack.append(fname)
            parent = item.get("parent_id")
        path = "/".join([*reversed(stack), name])
        if not path.startswith("dataset_hme_updated/"):
            continue
        rel = path.removeprefix("dataset_hme_updated/")
        if rel not in ("metadata.csv", "README.md", "LICENSE") and not re.fullmatch(
            r"(?:annotations/coco/(?:train|valid|test)/(?:_annotations\.coco\.json|hme\d+\.png)|"
            r"normal/images/(?:train|valid|test)/normal\d+\.png)", rel
        ):
            continue
        detail = entry["content_details"]
        require(rel not in paths and re.fullmatch(r"[a-f\d-]{36}", entry["id"])
                and re.fullmatch(r"[a-f\d]{64}", detail["sha256_hash"]) and 0 < detail["size"] <= 10 * 1024 * 1024,
                "Invalid or duplicate HME source pin")
        paths[rel] = {"id": entry["id"], "bytes": detail["size"], "sha256": detail["sha256_hash"]}
    require(sum(path.endswith(".png") for path in paths) == 123, "HME source inventory differs from v5")
    return paths


def acquire(run, plan, *, source_train=False):
    max_requests, max_mib = (480, 180) if source_train else (96, 64)
    ledger = TransferLedger(run / "transfer", plan, max_requests=max_requests, max_bytes=max_mib * 1024 * 1024)
    mirrors = defaultdict(list)
    for entry in read_json(run / "hme-metadata.json")["files"]:
        if re.fullmatch(r"[a-f\d-]{36}", entry["id"]):
            detail = entry["content_details"]
            mirrors[(entry["filename"], detail["size"], detail["sha256_hash"])].append(entry["id"])

    def fetch(item):
        name, pin = item
        path = run / "source" / name
        if path.is_file():
            require(path.stat().st_size == pin["bytes"] and file_sha(path) == pin["sha256"], "Stored HME source file changed")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(path.suffix + ".part")
        ranges = run / "transfer" / "ranges" / name / pin["sha256"]
        resume = (ranges / "ranges.json").is_file()
        matched = mirrors[(path.name, pin["bytes"], pin["sha256"])]
        mirror = next((uuid for uuid in matched if uuid != pin["id"]), pin["id"])
        routes = ((pin["id"], "file_downloaded"), (pin["id"], "file_viewed"), (mirror, "file_downloaded"))
        for attempt, (source_id, route) in enumerate(routes):
            url = f"https://data.mendeley.com/public-files/datasets/{DATASET_ID}/files/{source_id}/{route}"
            try:
                if pin["bytes"] >= 2 * RANGE_BYTES and (resume or attempt == 1):
                    fetch_pinned_ranges(client, ledger, url=url, key=name, target=path, pin=pin,
                                        cache=ranges, chunk_bytes=RANGE_BYTES)
                    shutil.rmtree(ranges)
                    return
                with ledger.transfer(name, pin["bytes"]) as consume:
                    if attempt == 2 and shutil.which("curl"):
                        try:
                            result = subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                                "--connect-timeout", "12", "--max-time", "240", "--max-filesize", str(pin["bytes"]),
                                "--output", str(partial), url], capture_output=True, timeout=245)
                        finally:
                            if partial.exists():
                                consume(partial.stat().st_size)
                        require(result.returncode == 0, "HME mirror transport failed")
                    else:
                        with client.stream("GET", url, headers={"Accept-Encoding": "identity"}) as response:
                            response.raise_for_status()
                            with partial.open("wb") as target:
                                for chunk in response.iter_raw():
                                    consume(len(chunk))
                                    require(target.tell() + len(chunk) <= pin["bytes"], "HME download exceeds source pin")
                                    target.write(chunk)
                require(partial.stat().st_size == pin["bytes"] and file_sha(partial) == pin["sha256"], "HME source SHA mismatch")
                partial.replace(path)
                if ranges.is_dir():
                    shutil.rmtree(ranges)
                return
            except TransferLimit:
                raise
            except (ValueError, httpx.HTTPError, subprocess.TimeoutExpired) as exc:
                partial.unlink(missing_ok=True)
                resume = isinstance(exc, httpx.TransportError) and (ranges / "ranges.json").is_file()
                if attempt == 2:
                    raise

    failures = {}
    skipped = {}
    started = monotonic()
    before = ledger.stats
    with httpx.Client(timeout=25, follow_redirects=True) as client, ThreadPoolExecutor(max_workers=8) as pool:
        try:
            fetch(("metadata.csv", plan["metadata.csv"]))
            assigned = official_assignments(plan, run / "source/metadata.csv")
        except (ValueError, httpx.HTTPError, subprocess.TimeoutExpired) as exc:
            failures["metadata.csv"] = type(exc).__name__
        metadata_done = monotonic()
        if not failures:
            selected = acquisition_objects(plan, assigned, source_train=source_train)
            skipped = {row["source_path"]: plan[row["source_path"]]["bytes"] for row in assigned.values()
                       if (row["split"] == "train") == source_train and row["source_patient_partition_conflict"]}
            tasks = {pool.submit(fetch, (name, pin)): name for name, pin in sorted(selected.items()) if name != "metadata.csv"}
            for task in as_completed(tasks):
                try:
                    task.result()
                except (ValueError, httpx.HTTPError, subprocess.TimeoutExpired) as exc:
                    failures[tasks[task]] = type(exc).__name__
    after = ledger.stats
    append_event(run / "transfer/invocations.jsonl", {
        "status": "partial" if failures else "complete", "metadata_seconds": metadata_done - started,
        "object_phase_seconds": monotonic() - metadata_done, "attempts": after["requests"] - before["requests"],
        "body_bytes": after["body_bytes_read"] - before["body_bytes_read"], "failed_objects": len(failures)})
    write_json(run / "acquisition.json", after | {"failed_objects": failures,
               "patient_conflict_downloads_avoided": skipped})
    require(not failures, f"HME source acquisition incomplete: {', '.join(sorted(failures))}")
    return after


def official_assignments(plan, metadata_path):
    with metadata_path.open(newline="", encoding="utf-8-sig") as stream:
        metadata = list(csv.DictReader(stream))
    # These two exact v5 metadata aliases differ from the published PNGs by one character.
    aliases = {"norma49.png": "normal49.png", "norma53.png": "normal53.png"}
    identity = {aliases.get(row["file_name"], row["file_name"]): row for row in metadata}
    require(len(identity) == len(metadata), "Duplicate HME metadata file name")
    assigned, patients, hashes = {}, defaultdict(set), {}
    for name, pin in sorted(plan.items()):
        if not name.endswith(".png"):
            continue
        file = Path(name)
        row = identity.get(file.name)
        source_split = SPLITS[file.parent.name]
        source_class = "normal" if name.startswith("normal/") else "hme"
        require(SOURCE_FILE.fullmatch(file.name) and row and row["class"] == source_class
                and PATIENT_ID.fullmatch(row["Patient_id"]) and file.name not in assigned,
                "HME source image does not have a unique matching class and patient")
        patient = row["Patient_id"]
        patients[patient].add((source_split, source_class))
        require(hashes.setdefault(pin["sha256"], (source_split, patient)) == (source_split, patient),
                "Identical HME source bytes cross patients or partitions")
        require(set(row["bone_location"].split("/")) <= REGIONS, "Unknown HME anatomy metadata")
        assigned[file.name] = row | {"source_path": name, "split": source_split}
    require(assigned.keys() == identity.keys(), "HME metadata and source image inventory differ")
    for row in assigned.values():
        row["source_patient_partition_conflict"] = len(patients[row["Patient_id"]]) > 1
    return assigned


def acquisition_objects(plan, assigned, *, source_train=False):
    # Count-discordant views still enter pixel-level patient isolation.
    evaluation = {row["source_path"] for row in assigned.values()
                  if (row["split"] == "train") == source_train and not row["source_patient_partition_conflict"]}
    return {name: pin for name, pin in plan.items() if not name.endswith(".png") or name in evaluation}


def coco_boxes(document):
    images = {row["id"]: row for row in document["images"]}
    require(len(images) == len(document["images"]) == len({row["file_name"] for row in images.values()}),
            "Duplicated HME COCO image identity")
    categories = [row["id"] for row in document["categories"] if row["name"].casefold() == "exostosis"]
    require(len(categories) == 1, "Missing HME COCO exostosis category")
    annotations, seen = defaultdict(list), set()
    for row in document["annotations"]:
        require(row["id"] not in seen and row["image_id"] in images and row["category_id"] == categories[0],
                "Unexpected COCO category, repeated annotation or image reference")
        seen.add(row["id"])
        image = images[row["image_id"]]
        box = row["bbox"]
        require(len(box) == 4 and all(math.isfinite(coordinate) for coordinate in box), "Invalid exostosis coordinates")
        x, y, width, height = box
        require(x >= 0 and y >= 0 and width > 0 and height > 0
                and x + width <= image["width"] and y + height <= image["height"], "Exostosis box outside its source image")
        annotations[row["image_id"]].append({"annotation_id": row["id"], "bbox_xywh_pixels": box})
    require(annotations.keys() == images.keys(), "An HME COCO image lacks exostosis boxes")
    return {image["file_name"]: (image, annotations[key]) for key, image in images.items()}


def report_text(region, boxes):
    if boxes:
        count = len(boxes)
        finding = "One osseous excrescence is seen" if count == 1 else f"{count} osseous excrescences are seen"
        impression = "Osseous exostosis." if count == 1 else "Multiple osseous exostoses."
    else:
        finding, impression = "No focal osseous excrescence is identified", "No exostosis identified on this view."
    return f"{finding} on this radiograph ({region.replace('/', ', ')}).", impression


def btxrd_exclusions(data_root):
    baseline = data_root / "bone_tumor/curated/btxrd-quality-v1"
    record_path = baseline / "records.jsonl"
    checksum = next(item["sha256"] for item in read_json(baseline / "manifest.json")["files"]
                    if item["path"] == record_path.name)
    require(file_sha(record_path) == checksum, "BTXRD identity index changed")
    references = rows(record_path)
    require(len({row["image_id"] for row in references}) == len(references) == 3746, "BTXRD identity coverage is incomplete")
    keys = {value for row in references for name, value in row["image"]["integrity"].items()
            if name in ("sha256", "pixel_sha256")}
    return keys, {"index_sha256": checksum, "byte_images": len(references),
                  "pixel_images": sum("pixel_sha256" in row["image"]["integrity"] for row in references)}


def build(run, data_root, plan, *, runs_root):
    source = run / "source"
    require(file_sha(source / "metadata.csv") == plan["metadata.csv"]["sha256"], "HME metadata checksum mismatch")
    assigned = official_assignments(plan, source / "metadata.csv")
    acquired = acquisition_objects(plan, assigned)
    for name, pin in acquired.items():
        if name != "metadata.csv":
            require(file_sha(source / name) == pin["sha256"], f"HME source checksum mismatch: {name}")
    history = index(data_root, runs_root)
    historical = excluded_images(history, "test")
    btxrd, btxrd_receipt = btxrd_exclusions(data_root)
    stage = run / "stage"
    if (stage / "manifest.json").exists():
        verified = verify_report_release(stage)
        saved = read_json(stage / "summary.json")
        require(saved["plan_sha256"] == digest(plan) and saved["history_sha256"] == digest(history)
                and saved["BTXRD"] == btxrd_receipt, "HME stage inputs changed")
        return saved | {"stage_manifest_sha256": verified["manifest_sha256"]}
    (stage / "images").mkdir(parents=True, exist_ok=True)
    combined, labels, rejected = [], [], []
    inspected, pixels, held_patients = {}, {}, set()
    denied = btxrd | historical
    for name, row in assigned.items():
        if row["split"] == "train" or row["source_patient_partition_conflict"]:
            continue
        relative = row["source_path"]
        identity = inspect_image(source / relative, plan[relative]["sha256"])
        inspected[name] = identity
        patient = PATIENT_NAMESPACE + ":" + row["Patient_id"]
        require(pixels.setdefault(identity["pixel_sha256"], patient) == patient,
                "Identical HME pixels cross patients")
        if denied.intersection((identity["sha256"], identity["pixel_sha256"])) or not permitted(patient, row["split"], history):
            held_patients.add(patient)
    for role, split in SPLITS.items():
        ref = f"annotations/coco/{role}/_annotations.coco.json"
        boxes = coco_boxes(read_json(source / ref))
        names = [name for name, row in assigned.items() if row["split"] == split]
        require(boxes.keys() == {name for name in names if assigned[name]["class"] == "hme"},
                "HME COCO and published positive filenames differ")
        if split == "train":
            continue
        for name in sorted(names):
            row = assigned[name]
            patient = PATIENT_NAMESPACE + ":" + row["Patient_id"]
            if row["source_patient_partition_conflict"]:
                rejected.append({"image": name, "patient_id": patient, "split": split, "reason": "source_patient_partition_conflict"})
                continue
            if patient in held_patients:
                rejected.append({"image": name, "patient_id": patient, "split": split, "reason": "known_identity_overlap"})
                continue
            original = source / row["source_path"]
            pixel_data = inspected[name]
            info, annotations = boxes.get(name, (None, []))
            if info:
                require((info["width"], info["height"]) == (pixel_data["width"], pixel_data["height"]),
                        "HME COCO dimensions do not match source PNG")
            with Image.open(original) as image:
                require(image.getexif().get(274) in (None, 1), "HME source has an unverified EXIF transform")
            if int(row["number_exostoses"]) != len(annotations):
                rejected.append({"image": name, "patient_id": patient, "split": split, "reason": "source_count_conflict",
                                 "coco_count": len(annotations), "metadata_count": int(row["number_exostoses"])})
                continue
            findings, impression = report_text(row["bone_location"], annotations)
            relative = f"images/{name}"
            shutil.copyfile(original, stage / relative)
            sample = f"hme-xr-{Path(name).stem}"
            combined.append({"sample_id": sample, "patient_id": patient, "split": split, "study_id": None,
                             "images": [relative], "modalities": ["XR"], "instruction": INSTRUCTION,
                             "findings": findings, "impression": impression, "report": f"Findings: {findings}\n\nImpression: {impression}"})
            labels.append({"sample_id": sample, "patient_id": patient, "source_class": row["class"],
                           "body_region": row["bone_location"], "source_count": int(row["number_exostoses"]),
                           "presence": bool(annotations), "lesions": annotations, "clinical_report_available": False,
                           "reference_type": "author_exostosis_boxes" if info else "author_normal_control",
                           "source_metadata_row": row, "coco_image_id": info["id"] if info else None,
                           "coco_path": ref if info else None, "image_identity": pixel_data,
                           "original_images": [{"pixel_sha256": pixel_data["pixel_sha256"],
                                                "source_receipt": plan[row["source_path"]]}]})
    label_index = {row["sample_id"]: row for row in labels}
    counts = {s: sum(r["split"] == s for r in combined) for s in SPLITS.values()}
    require(counts["train"] == 0 and all({label_index[r["sample_id"]]["presence"] for r in combined if r["split"] == s}
                                       == {False, True} for s in ("validation", "test")), "HME evaluation lacks either reference class")
    for split in counts:
        selected = [r for r in combined if r["split"] == split]
        (stage / (split + ".jsonl")).write_text(jsonl(selected), encoding="utf-8")
        for framework in ("trl", "llamafactory"):
            (stage / framework).mkdir(exist_ok=True)
            (stage / framework / (split + ".jsonl")).write_text(jsonl(export_visual_report(r, framework) for r in selected), encoding="utf-8")
    (stage / "accepted.jsonl").write_text(jsonl(row | {"id": row["sample_id"], "case_id": row["sample_id"],
        "input_view": "image_only"} for row in combined), encoding="utf-8")
    (stage / "labels.jsonl").write_text(jsonl(labels), encoding="utf-8")
    (stage / "rejected.jsonl").write_text(jsonl(rejected), encoding="utf-8")
    write_json(stage / "source-pins.json", plan)
    raw = stage / "source-reference"
    for name in acquired:
        if not name.endswith(".png"):
            (raw / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, raw / name)
    stage_names = {row["images"][0] for row in combined}
    for image in (stage / "images").iterdir():
        if "images/" + image.name not in stage_names:
            image.unlink()
    summary = {"version": VERSION, "status": "staged", "source": SOURCE, "source_license": "CC BY 4.0",
               "source_image_total": len(assigned), "split_unit": "author_patient", "record_unit": "radiograph",
               "clinical_exam_count": None, "splits": counts, "patients": len({r["patient_id"] for r in combined}),
               "patients_by_split": {s: len({r["patient_id"] for r in combined if r["split"] == s}) for s in counts},
               "labels_by_split": {s: dict(Counter(label_index[r["sample_id"]]["source_class"] for r in combined
                                                    if r["split"] == s)) for s in counts},
               "reasons": dict(Counter(row["reason"] for row in rejected)), "plan_sha256": digest(plan),
               "history_sha256": digest(history), "BTXRD": btxrd_receipt, "medical_validation": False}
    write_json(stage / "summary.json", summary)
    seal(stage, summary)
    return summary


def seal(package, summary):
    manifest = package / "manifest.json"
    write_json(manifest, {"version": VERSION, "files": {p.relative_to(package).as_posix(): file_sha(p)
               for p in sorted(package.rglob("*")) if p.is_file() and p != manifest}})
    write_json(package.with_suffix(".validation.json"), summary | {"manifest_sha256": file_sha(manifest)})
    return verify_report_release(package)


def publish(run, data_root, framework_dir, *, runs_root):
    stage = run / "stage"
    destination = data_root / "benchmarks" / VERSION
    if destination.exists():
        result = verify_report_release(destination)
        register_release(data_root, destination, asset_id="hme_xr_rrg_holdout_v1",
                         purpose="exostosis_report_evaluation_only", license_name="CC-BY-4.0")
        return result
    verify_report_release(stage)
    summary = read_json(stage / "summary.json")
    current = audit(stage, data_root, runs_root)
    require(not any(current["conflicts_by_split"].values()) and not any(current["checks_with_known_image_reuse"].values())
            and btxrd_exclusions(data_root)[1] == summary["BTXRD"], "HME isolation evidence changed before publish")
    data = rows(stage / "accepted.jsonl")
    expected = [(r["sample_id"], r["split"], [file_sha(stage / p) for p in r["images"]]) for r in data]
    summary.update(status="complete", supervision="annotation_guided_report_synthesis", frameworks={},
                   primary_malignant_bone_tumor_reference=False, training_started=False)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".hme-rrg-") as temporary:
        candidate = Path(temporary) / VERSION
        shutil.copytree(stage, candidate)
        validation_dir = candidate / "framework-preprocessing"
        validation_dir.mkdir()
        for name in ("trl", "llamafactory"):
            result_path = framework_dir / (name + ".json")
            result = read_json(result_path)
            require(result["framework"] == name and result["status"] == "passed" and result["samples"] == len(data)
                    and result["original_splits_preserved"] and result["training_started"] is False
                    and result["loader_view_is_training_data"] is False
                    and all(result["controls"].get(control) is True for control in ("image_order", "prompt_supervision", "truncation")),
                    f"HME {name} framework validation failed")
            actual = [(r["sample_id"], r["original_split"], r["image_sha256"]) for b in result["batches"] for r in b["rows"]]
            require(actual == expected and all(batch["no_truncation"] and batch["answer_boundary_verified"] for batch in result["batches"]),
                    "Framework receipt does not bind the exact HME rows, splits and image hashes")
            shutil.copyfile(result_path, validation_dir / result_path.name)
            summary["frameworks"][name] = {"samples": result["samples"], "version": result["versions"][name],
                                           "sha256": file_sha(result_path)}
        write_json(candidate / "summary.json", summary)
        (candidate / "DATA_CARD.md").write_text(f"""# HME X-ray exostosis RRG evaluation

Source: Aridhi and Mohsni, *Hereditary Multiple Exostoses X-ray Images*, v5, [10.17632/w659rhr75s.5]({SOURCE}), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images are the source-published radiographs. The source describes brightness adjustments for some images. The new reports, manifest and label layout are project derivatives.

Evaluation-only. Author validation and test assignments are preserved by pseudonymous source patient. Radiographs by split: {summary['splits']}. Distinct author patients by split: {summary['patients_by_split']}. Cases represent pediatric exostosis findings and source normal controls. Radiograph-level records are provided; examination identity is unavailable. Source counts and boxes are verified against the exact PNG and dimensions. Discordant label counts or known identity overlaps are rejected. The exact byte and canonical pixel comparison against BTXRD is limited to known fingerprints; cross-institution patient identity and perceptual near duplicates are unverified.

Findings and Impression are deterministic descriptions of source-labelled skeletal regions and box counts or source normal controls. The source does not provide same-exam radiology reports, lesion-side labels, histopathology or a validated reference for malignant primary bone tumors. Metadata and boxes stay on the reference side. Image and generic prompt form the model input. TRL and LLaMA-Factory preprocessing receipts cover every record. Model predictions and medical efficacy were outside this preprocessing check.
""", encoding="utf-8")
        checked = seal(candidate, summary)
        # The validation receipt is immutable too; publish it before the directory so a replay
        # can verify and register the directory after an interruption.
        receipt = destination.with_suffix(".validation.json")
        payload = read_json(candidate.with_suffix(".validation.json"))
        if receipt.exists():
            require(read_json(receipt) == payload, "HME publication receipt differs from its previous attempt")
        else:
            write_json(receipt, payload)
        _publish(candidate, destination)
    register_release(data_root, destination, asset_id="hme_xr_rrg_holdout_v1",
                     purpose="exostosis_report_evaluation_only", license_name="CC-BY-4.0")
    return checked
