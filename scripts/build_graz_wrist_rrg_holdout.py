"""Build patient-disjoint annotated wrist-XR report references from pinned Figshare v2."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import zipfile
import zlib

import httpx
import numpy as np
from PIL import Image, ImageOps

from finetune_data_lab.fracatlas_benchmark import _publish
from finetune_data_lab.quality import PIXEL_DIGEST_VERSION, inspect_image
from finetune_data_lab.rrg import export_visual_report, file_sha as sha, jsonl, register_release, require, rows as read_lines
from finetune_data_lab.rrg_history import GRAZ, excluded_images, index, patient_key, permitted
from finetune_data_lab.rrg_run import TransferLedger, TransferLimit, checkpoint
from finetune_data_lab.storage import RunLock, digest, read_json, write_json


VERSION = "graz-wrist-rrg-holdout-v1"
SOURCE = "https://doi.org/10.6084/m9.figshare.14825193.v2"
URL = "https://ndownloader.figshare.com/files/"
SOURCE_MD5 = {"dataset.csv": "f2e996300443654faa62983b7ef1b4c1",
              "annotations.zip": "e484b434286428750e9c838a7ed6ada7"}
SOURCE_FILES = {"dataset.csv": (35026432, 1850724), "annotations.zip": (34268819, 26304897)}
ARCHIVES = [(34268828, 4046496654), (34268849, 4122307169), (34268864, 3851047067), (34268891, 4207646096)]
SPLITS = ("validation", "test")
COHORTS = {"bonelesion": "focal bone lesion", "boneanomaly": "bone abnormality", "fracture": "fracture"}
VISIBLE = COHORTS | {"periostealreaction": "periosteal reaction", "metal": "metallic material",
                     "foreignbody": "foreign body", "softtissue": "soft tissue swelling",
                     "pronatorsign": "pronator quadratus sign"}
GEOMETRY = {tag: "polygon" if tag in ("bonelesion", "periostealreaction") else "rectangle" for tag in VISIBLE}
PROMPT = "Describe the bone findings on these wrist radiographs. Provide Findings and Impression."
PUB = Path(__file__).resolve().parents[2] / "datasets/benchmarks" / VERSION


class Archive(io.RawIOBase):
    """A bounded, resumable file view for ZIP members, checked again by ZIP CRC."""

    def __init__(self, client, cache, file_id, length, ledger):
        self.client, self.cache, self.file_id, self.length, self.ledger = client, cache, file_id, length, ledger
        self.offset = 0

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=io.SEEK_SET):
        self.offset = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: self.length}[whence]
        if self.offset < 0:
            raise OSError("Invalid ZIP seek")
        return self.offset

    def read(self, size=-1):
        start = self.offset
        size = min(self.length - start, size if size >= 0 else self.length)
        if size <= 0:
            return b""
        require(size <= 32_000_000, "Unexpected oversized ZIP range")
        end = start + size - 1
        cached = self.cache / f"{self.file_id}-{start}-{end}.bin"
        if not cached.is_file():
            for attempt in range(3):
                try:
                    with self.ledger.transfer(cached.name, size) as consume, self.client.stream("GET", URL + str(self.file_id),
                                            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                                            params={"offset": start}) as response:
                        require(response.status_code == 206 and response.headers.get("Content-Range") ==
                                f"bytes {start}-{end}/{self.length}", "Official ZIP server did not return the requested range")
                        buffer = bytearray()
                        for chunk in response.iter_raw():
                            consume(len(chunk))
                            buffer.extend(chunk)
                            require(len(buffer) <= size, "ZIP range exceeded declared length")
                    require(len(buffer) == size, "Truncated ZIP range")
                    cached.with_suffix(".tmp").write_bytes(buffer)
                    cached.with_suffix(".tmp").replace(cached)
                    break
                except TransferLimit:
                    raise
                except (httpx.HTTPError, ValueError):
                    if attempt == 2:
                        raise
        data = cached.read_bytes()
        require(len(data) == size, "Cached ZIP range size changed")
        self.offset += size
        return data


def acquire_metadata(source, ledger):
    source.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=45, follow_redirects=True) as client:
        for name, (file_id, length) in SOURCE_FILES.items():
            path = source / name
            if path.is_file():
                continue
            part = path.with_suffix(path.suffix + ".part")
            for attempt in range(3):
                try:
                    with ledger.transfer(name, length) as consume, client.stream(
                            "GET", URL + str(file_id), headers={"Accept-Encoding": "identity"}) as reply:
                        reply.raise_for_status()
                        with part.open("wb") as f:
                            for block in reply.iter_raw():
                                consume(len(block))
                                require(f.tell() + len(block) <= length, "Official metadata exceeds pinned length")
                                f.write(block)
                    require(part.stat().st_size == length and hashlib.md5(part.read_bytes()).hexdigest() == SOURCE_MD5[name],
                            "Official metadata size or checksum mismatch")
                    part.replace(path)
                    break
                except TransferLimit:
                    raise
                except (httpx.HTTPError, OSError, ValueError):
                    if attempt == 2:
                        raise


def exam_plan(source, *, excluded=()):
    for name, checksum in SOURCE_MD5.items():
        require(hashlib.md5((source / name).read_bytes()).hexdigest() == checksum, "Official metadata checksum changed")
    with (source / "dataset.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {row["filestem"]: row for row in csv.DictReader(f)}
    require(len(rows) == 20327, "Unexpected source radiograph count")
    groups = defaultdict(list)
    source_refs = {}
    with zipfile.ZipFile(source / "annotations.zip") as archive:
        classes = {row["title"]: row["shape"] for row in json.loads(archive.read("supervisely/meta.json"))["classes"]}
        require({k: classes[k] for k in VISIBLE} == GEOMETRY, "Official annotation geometry ontology changed")
        members = [name for name in archive.namelist() if name.startswith("supervisely/wrist/ann/") and name.endswith(".json")]
        for member in members:
            stem = Path(member).name.removesuffix(".json").removesuffix(".png")
            src = rows[stem]
            patient, study = src["patient_id"], src["study_number"]
            require(patient.isdecimal() and study.isdecimal() and re.fullmatch(r"[A-Za-z0-9_-]+", stem), "Invalid identity fields")
            raw = archive.read(member)
            ann = json.loads(raw)
            require(stem not in source_refs and stem.split("_")[0] == patient.zfill(4), "Annotation identity mismatch")
            objects = [obj for obj in ann["objects"] if obj["classTitle"] in VISIBLE]
            source_refs[stem] = set(obj["classTitle"] for obj in objects)
            groups[patient, study].append({"filestem": stem, "projection": src["projection"], "age": src["age"],
                                            "laterality": src["laterality"], "official_annotation": member,
                                            "annotation_sha256": hashlib.sha256(raw).hexdigest(),
                                            "shape": [ann["size"]["height"], ann["size"]["width"]], "objects": objects})
    require(set(rows) == set(source_refs), "Annotations and source images differ")
    patients = defaultdict(list)
    for (patient, exam), images in groups.items():
        tags = set().union(*(source_refs[r["filestem"]] for r in images))
        patients[patient].append((exam, images, tags))
    by_type = defaultdict(list)
    for patient, exams in patients.items():
        all_tags = set().union(*(row[2] for row in exams))
        key = next((k for k in COHORTS if k in all_tags), None)
        if key is None:
            continue
        exam, images, _ = min((x for x in exams if key in x[2]),
                              key=lambda x: (len({r["projection"] for r in x[1]}) < 2, digest([VERSION, patient, x[0]])))
        by_type[key].append({"patient": patient, "exam": exam, "stratum": key,
                             "images": sorted(images, key=lambda r: (r["projection"], r["filestem"]))})
    require(len(by_type["bonelesion"]) == 24, "Author-marked bone-lesion group count changed")
    cohort = []
    for key, examples in by_type.items():
        selected = sorted((row for row in examples if row["patient"] not in excluded),
                          key=lambda r: digest([VERSION, key, r["patient"]]))[:24]
        for i, row in enumerate(selected):
            cohort.append(row | {"split": SPLITS[i % 2]})
    return sorted(cohort, key=lambda r: (r["split"], r["stratum"], int(r["patient"])))


def render_case(case, originals, image_dir, exclusions, *, pinned=None):
    input_paths, labels, present = [], [], {}
    key = f"graz-{case['patient']}-{case['exam']}"
    for view in case["images"]:
        stem = view["filestem"]
        original = originals / (stem + ".png")
        pin = pinned[stem] if pinned is not None else read_json(original.with_suffix(".json"))
        native = original.read_bytes()
        require(hashlib.sha256(native).hexdigest() == pin["sha256"] and len(native) == pin["bytes"]
                and zlib.crc32(native) == pin["crc32"] and Path(pin["member"]).name == original.name
                and pin["file_id"] in dict(ARCHIVES), "Original official PNG checksum or member identity changed")
        with Image.open(original) as img:
            pixels = np.asarray(img)
        require(list(pixels.shape) == view["shape"] and pixels.dtype.kind in "iu" and pixels.max() > pixels.min(),
                "Image and annotation dimensions or bit depth differ")
        display = image_dir / (stem + ".png")
        low, high = int(pixels.min()), int(pixels.max())
        converted = ((pixels.astype(np.int64) - low) * 255 // (high - low)).astype(np.uint8)
        if pinned is None:
            Image.fromarray(converted).save(display)
        else:
            with Image.open(display) as image:
                require(np.array_equal(np.asarray(image), converted), "Clean display pixels differ from source replay")
        normal = inspect_image(display)
        raw_id = inspect_image(original)
        require(all(x["sha256"] not in exclusions and x["pixel_sha256"] not in exclusions for x in (normal, raw_id)),
                "Exact duplicate with a registered source image")
        input_paths.append("images/" + display.name)
        objects = []
        for obj in view["objects"]:
            points = obj["points"]["exterior"]
            height, width = view["shape"]
            tag = obj["classTitle"]
            kind = GEOMETRY[tag]
            require((len(points) == 2 if kind == "rectangle" else len(points) >= 3)
                    and all(math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height for x, y in points),
                    "Invalid or out-of-bounds author annotation")
            present.setdefault(tag, []).append(len(input_paths))
            objects.append({"source_class": tag, "geometry_type": kind, "source_points": obj["points"]})
        labels.append({k: v for k, v in view.items() if k != "objects"} |
                      {"source_png": "source-images/" + original.name, "source_receipt": pin, "objects": objects,
                       "pixel_sha256": normal["pixel_sha256"], "display_window": [low, high], "image": input_paths[-1]})
    require(case["stratum"] in present, "Selected source finding missing from delivered views")
    phrases = [f"{VISIBLE[k].capitalize()} annotated on view{'s' if len(set(views)) > 1 else ''} " +
               ", ".join(map(str, sorted(set(views)))) + "." for k, views in sorted(present.items())]
    finding = " ".join(phrases)
    impression = ", ".join(VISIBLE[k] for k in VISIBLE if k in present).capitalize() + "."
    identity = {"id": key, "case_id": key, "exam_id": key, "patient_id": "GRAZPEDWRI-DX:" + case["patient"],
                "split": case["split"], "input_view": "complete_source_wrist_study"}
    report = identity | {"images": input_paths, "instruction": PROMPT, "findings": finding, "impression": impression,
                         "report": f"Findings: {finding}\nImpression: {impression}", "report_source": "author_finding_annotations"}
    label = identity | {"stratum": case["stratum"], "encoded_age": labels[0]["age"], "modality": "XR", "anatomy": "wrist",
                        "original_images": labels, "tumor_diagnosis": None, "absence_of_tumor": None}
    return report, label


def exclusions(btxrd):
    images = sorted(p for p in btxrd.rglob("*") if p.is_file() and p.name.startswith("IMG") and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    require(len({p.name for p in images}) == len(images) == 3746, "Complete BTXRD image collection required for exclusion")
    def identities(path):
        # The complete source includes BMP and MPO objects with JPEG filenames.
        raw = path.read_bytes()
        with Image.open(io.BytesIO(raw)) as image:
            pixels = ImageOps.exif_transpose(image).convert("RGB")
        prefix = f"{PIXEL_DIGEST_VERSION}\0{pixels.width}\0{pixels.height}\0RGB\0".encode("ascii")
        return hashlib.sha256(raw).hexdigest(), hashlib.sha256(prefix + pixels.tobytes()).hexdigest()
    with ThreadPoolExecutor(8) as pool:
        return {key for pair in pool.map(identities, images) for key in pair}


def adapters(stage, rows):
    for framework in ("trl", "llamafactory"):
        (stage / framework).mkdir(exist_ok=True)
        for split in (*SPLITS, "train"):
            records = [export_visual_report(row, framework) for row in rows if row["split"] == split]
            (stage / framework / f"{split}.jsonl").write_text(jsonl(records), encoding="utf-8")


def plan_run(run, *, legacy=False):
    ledger = TransferLedger(run / "network", {"metadata": SOURCE_FILES, "archives": ARCHIVES, "version": VERSION},
                            max_requests=1800, max_bytes=1_000_000_000)
    acquire_metadata(run / "source", ledger)
    history = None
    excluded = set()
    if not legacy:
        history = index(PUB.parents[1], Path(__file__).resolve().parents[1] / "runs")
        require(not any("graz" in f for f in history["unavailable_artifacts"]), "GRAZ exposure history is incomplete")
        excluded = {key.split(":", 1)[1] for key in history["usage"]
                    if key.startswith(GRAZ + ":") and not permitted(key, "test", history)}
    cohort = exam_plan(run / "source", excluded=excluded)
    counts = {s: dict(Counter(r["stratum"] for r in cohort if r["split"] == s)) for s in SPLITS}
    ready = all(counts[split].get("bonelesion", 0) for split in SPLITS)
    result = {"status": "ready" if ready else "blocked", "groups_by_split_and_label": counts,
              "excluded_historical_patient_count": len(excluded), "source": SOURCE, "legacy": legacy}
    write_json(run / "source-preflight.json", result)
    return cohort, sorted(excluded), history, ledger, result


def scoped_history(history):
    return digest({key: uses for key, uses in history["usage"].items() if key.startswith(GRAZ + ":")})


def build(run, btxrd, *, legacy=False):
    cohort, excluded, history, ledger, preflight = plan_run(run, legacy=legacy)
    if preflight["status"] != "ready":
        print(preflight, flush=True)
        return None
    selection = run / "selection.json"
    if selection.exists():
        require(read_json(selection) == cohort, "Frozen X-ray patient plan changed")
    else:
        write_json(selection, cohort)
    freeze = {"excluded": excluded, "history": scoped_history(history) if history is not None else None}
    history_path = run / "history-exclusions.json"
    if history_path.exists():
        require(read_json(history_path) == freeze, "Frozen history exclusions changed")
    else:
        write_json(history_path, freeze)
    stage = run / "stage"
    binding = {"selection": cohort, "history": freeze, "source": SOURCE_MD5, "btxrd": str(btxrd.resolve()),
               "build_code": sha(Path(__file__))}
    stage_receipt = run / "pairing-stage.json"
    if checkpoint(stage, stage_receipt, binding):
        print({"status": "resumed", "stage": "pairing", "rows": len(read_lines(stage / "accepted.jsonl"))}, flush=True)
        return stage
    need = {view["filestem"] for case in cohort for view in case["images"]}
    print(f"Frozen {len(cohort)} patient groups and {len(need)} original projections", flush=True)
    for name in ("original", "ranges"):
        (run / name).mkdir(exist_ok=True)
    archive_errors = {}

    def download(meta):
        file_id, size = meta
        with httpx.Client(follow_redirects=True, timeout=35) as client:
            with zipfile.ZipFile(Archive(client, run / "ranges", file_id, size, ledger)) as archive:
                matching = [entry for entry in archive.infolist() if Path(entry.filename).stem in need and entry.filename.endswith(".png")]
                require(len(matching) == len({Path(entry.filename).stem for entry in matching}), "Repeated study member in archive")
                for entry in matching:
                    target = run / "original" / Path(entry.filename).name
                    receipt = target.with_suffix(".json")
                    if receipt.exists():
                        stored = read_json(receipt)
                        require(stored["file_id"] == file_id and stored["member"] == entry.filename and stored["crc32"] == entry.CRC
                                and stored["sha256"] == sha(target), "Cached member identity changed")
                        continue
                    try:
                        original = archive.read(entry)
                        require(len(original) == entry.file_size, "ZIP PNG size mismatch")
                        target.write_bytes(original)
                        write_json(receipt, {"file_id": file_id, "member": entry.filename, "crc32": entry.CRC,
                                             "bytes": len(original), "sha256": hashlib.sha256(original).hexdigest()})
                    except (ValueError, OSError, zipfile.BadZipFile, httpx.HTTPError) as exc:
                        archive_errors[target.stem] = str(exc)
        print(f"Official archive {file_id} processed {len(matching)} selected views", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, ARCHIVES))
    write_json(run / "acquisition.json", {**ledger.stats, "errors": archive_errors})
    denied = exclusions(btxrd)
    if history is not None:
        denied.update(excluded_images(history, "test"))
    for name in ("images", "source-images"):
        (stage / name).mkdir(parents=True, exist_ok=True)
    rows, labels, failures = [], [], []
    used = set()
    for case in cohort:
        try:
            row, label = render_case(case, run / "original", stage / "images", denied)
            pixels = {r["pixel_sha256"] for r in label["original_images"]}
            require(not used & pixels and len(pixels) == len(row["images"]), "Repeated displayed pixels within frozen cohort")
        except (ValueError, OSError) as exc:
            failures.append({k: case[k] for k in ("patient", "exam", "split", "stratum")} | {"reason": str(exc)})
            continue
        used.update(pixels)
        rows.append(row)
        labels.append(label)
        for name in row["images"]:
            shutil.copyfile(run / "original" / Path(name).name, stage / "source-images" / Path(name).name)
    expected = {p for row in rows for p in row["images"]}
    for path in (stage / "images").glob("*.png"):
        if path.relative_to(stage).as_posix() not in expected:
            path.unlink()
    for path in (stage / "source-images").glob("*.png"):
        if "images/" + path.name not in expected:
            path.unlink()
    require(len({r["patient_id"] for r in rows}) == len(rows), "Patient overlaps across X-ray partitions")
    (stage / "quarantine.jsonl").write_text(jsonl(failures), encoding="utf-8")
    for split in SPLITS:
        subset = [row for row in rows if row["split"] == split]
        require(subset, "No usable records for X-ray split")
        (stage / f"{split}.jsonl").write_text(jsonl(subset), encoding="utf-8")
    for name, content in (("accepted", rows), ("labels", labels), ("quarantine", failures)):
        (stage / f"{name}.jsonl").write_text(jsonl(content), encoding="utf-8")
    shutil.copyfile(selection, stage / "selection.json")
    if not legacy:
        shutil.copyfile(history_path, stage / "history-exclusions.json")
    shutil.copytree(run / "source", stage / "source-metadata", dirs_exist_ok=True)
    adapters(stage, rows)
    counts = {split: dict(Counter(row["stratum"] for row in labels if row["split"] == split)) for split in SPLITS}
    summary = {"version": VERSION if legacy else VERSION.removesuffix("v1") + "v2",
               "status": "partial" if failures else "complete", "source": SOURCE,
               "splits": {split: sum(counts[split].values()) for split in SPLITS} | {"train": 0},
               "by_split_source_label": counts, "image_views": len(expected), "patients": len(rows), "exam_count": len(rows),
               "scope": "pediatric_wrist_finding_reports_only", "bt_xr_source_images_compared": 3746,
               "primary_bone_tumor_evaluation_exams": 0, "pairing_replayed": False, "frameworks": {}}
    write_json(stage / "summary.json", summary)
    if not failures:
        checkpoint(stage, stage_receipt, binding, (f.relative_to(stage).as_posix() for f in stage.rglob("*") if f.is_file()))
    print(summary, flush=True)
    return stage


def verify(stage, denied):
    freeze = stage / "history-exclusions.json"
    expected = exam_plan(stage / "source-metadata", excluded=read_json(freeze)["excluded"] if freeze.exists() else ())
    require(expected == read_json(stage / "selection.json"), "Official source patient assignment no longer matches")
    cases = {f"graz-{r['patient']}-{r['exam']}": r for r in expected}
    rows, labels = read_lines(stage / "accepted.jsonl"), read_lines(stage / "labels.jsonl")
    pixels, patients = set(), set()
    for row, label in zip(rows, labels, strict=True):
        case = cases[row["id"]]
        pin = {item["filestem"]: item["source_receipt"] for item in label["original_images"]}
        regenerated = render_case(case, stage / "source-images", stage / "images", denied, pinned=pin)
        require(regenerated == (row, label), "XR source annotations, report or view order did not replay")
        hashed = {r["pixel_sha256"] for r in label["original_images"]}
        require(row["patient_id"] not in patients and not pixels & hashed, "Cross-patient or pixel repeat")
        patients.add(row["patient_id"])
        pixels.update(hashed)
    for split in SPLITS:
        require(read_lines(stage / f"{split}.jsonl") == [r for r in rows if r["split"] == split], "Partition changed")
        for framework in ("trl", "llamafactory"):
            actual = read_lines(stage / framework / f"{split}.jsonl")
            for row, item in zip((r for r in rows if r["split"] == split), actual, strict=True):
                require(row["images"] == item["images"], "Adapter image order differs")
                if framework == "trl":
                    user, = item["prompt"]
                    assistant, = item["completion"]
                    require([c["type"] for c in user["content"]] == ["image"] * len(row["images"]) + ["text"]
                            and user["content"][-1]["text"] == PROMPT and assistant["content"][0]["text"] == row["report"],
                            "Adapter prompt revealed target or answer changed")
                else:
                    user, assistant = item["conversations"]
                    require(user["value"] == "<image>" * len(row["images"]) + PROMPT and assistant["value"] == row["report"],
                            "Adapter prompt revealed target or answer changed")
    return len(rows)


def publish(run, btxrd, framework_dir):
    stage = run / "stage"
    freeze = stage / "history-exclusions.json"
    destination = PUB
    denied = exclusions(btxrd)
    if freeze.exists():
        history = index(PUB.parents[1], Path(__file__).resolve().parents[1] / "runs")
        require(read_json(freeze)["history"] == scoped_history(history), "Patient history changed after assignment")
        require(all(permitted(patient_key(r["patient_id"]), r["split"], history) for r in read_lines(stage / "accepted.jsonl")),
                "Previously used GRAZ patient cannot be published in the new partitions")
        denied.update(excluded_images(history, "test"))
        destination = PUB.with_name(VERSION.removesuffix("v1") + "v2")
    receipt = read_json(stage / "summary.json")
    replayed = verify(stage, denied)
    require(replayed == receipt["patients"], "Replay size differs from built dataset")
    receipt["pairing_replayed"] = True
    receipt["pinned_archive_range_bytes"] = sum(p.stat().st_size for p in (run / "ranges").glob("*.bin"))
    receipt["frameworks"] = {}
    rows = [row for split in SPLITS for row in read_lines(stage / f"{split}.jsonl")]
    row_bindings = [(r["id"], r["split"], [sha(stage / p) for p in r["images"]]) for r in rows]
    (stage / "framework-preprocessing").mkdir(exist_ok=True)
    for name in ("trl", "llamafactory"):
        path = framework_dir / f"{name}.json"
        result = read_json(path)
        require(result["status"] == "passed" and result["samples"] == replayed and result["original_splits_preserved"]
                and result["training_started"] is False and all(result["controls"].values()), "Required XR framework replay failed")
        actual = [(r["sample_id"], r["original_split"], r["image_sha256"]) for b in result["batches"] for r in b["rows"]]
        require(actual == row_bindings, "Framework receipt does not identify the actual published rows and views")
        shutil.copyfile(path, stage / "framework-preprocessing" / path.name)
        receipt["frameworks"][name] = {"samples": replayed, "images": sum(b["images"] for b in result["batches"]),
                                       "report_sha256": sha(path), "version": result["versions"].get(name)}
    receipt["diversity"] = {
        "finding_objects": dict(Counter(obj["source_class"] for label in read_lines(stage / "labels.jsonl")
            for image in label["original_images"] for obj in image["objects"])),
        "projection_counts": dict(Counter(image["projection"] for label in read_lines(stage / "labels.jsonl") for image in label["original_images"])),
        "sources": ["GRAZPEDWRI-DX"], "regions": ["wrist"], "reference_types": ["author_finding_annotations"]}
    (stage / "DATA_CARD.md").write_text(f"""# GRAZPEDWRI-DX wrist radiograph report evaluation

This evaluation-only package uses GRAZPEDWRI-DX v2 by Nagy et al., CC BY 4.0. It contains {replayed} source patients, one complete selected radiographic exam per patient and {receipt['image_views']} views. Assignments use the official anonymized patient ID. The selected exam normally prioritizes having multiple views. The evaluation covers pediatric wrist findings in a trauma cohort.

The English Findings and Impression are deterministic references derived from annotated visible findings. Focal bone lesion, bone abnormality, and fracture are strata based on annotation coverage. The report does not infer tumor status, and absent annotations do not prove clinical absence. Original source PNGs remain alongside full-field linearly normalized model inputs. Only the display views and a generic instruction are model inputs. Each view is bound to the original name, ZIP CRC, original annotation SHA256, and coordinates.

Both published partitions passed complete source and report replay, plus actual TRL and LLaMA-Factory MedGemma preprocessing. There are no training records. Exact file and RGB pixel identity were compared with all 3,746 BTXRD originals. This benchmark measures source-supported wrist findings and does not certify primary bone tumor RRG.

[Author data release]({SOURCE}) · [Data paper](https://doi.org/10.1038/s41597-022-01328-z)
""", encoding="utf-8")
    write_json(stage / "summary.json", receipt)
    write_json(stage / "manifest.json", {"version": receipt["version"], "license": "CC BY 4.0", "summary": receipt,
        "files": {path.relative_to(stage).as_posix(): sha(path) for path in sorted(stage.rglob("*")) if path.is_file() and path.name != "manifest.json"}})
    checksum = sha(stage / "manifest.json")
    _publish(stage, destination)
    write_json(destination.with_suffix(".validation.json"), receipt | {"manifest_sha256": checksum})
    if destination != PUB:
        register_release(PUB.parents[1], destination, asset_id="bone_rrg_graz_wrist_holdout_v2",
                         purpose="pediatric_wrist_finding_report_evaluation_only", license_name="CC-BY-4.0")
    print(receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--btxrd", type=Path, default=PUB.parents[1] / "bone_tumor/prepared/btxrd-v1/images")
    parser.add_argument("--publish-frameworks", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--legacy-v1", action="store_true", help="Replay the historical cohort, not a new independent assessment")
    args = parser.parse_args()
    with RunLock(args.run):
        if args.preflight:
            _, _, _, _, result = plan_run(args.run, legacy=args.legacy_v1)
            print(result, flush=True)
            return 0 if result["status"] == "ready" else 2
        elif args.publish_frameworks:
            publish(args.run, args.btxrd, args.publish_frameworks)
        else:
            return 0 if build(args.run, args.btxrd, legacy=args.legacy_v1) is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
