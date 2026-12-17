"""Publish matched and anatomy-prioritized train-only BTXRD RRG selections."""

from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import tempfile

from finetune_data_lab import btxrd, btxrd_report_expansion
from finetune_data_lab.localization import image_identity
from finetune_data_lab.localization_geometry import derive_localization
from finetune_data_lab.quality import inspect_image
from finetune_data_lab.rrg import asset, file_sha, jsonl, register_release, require, rows, verify_report_release
from finetune_data_lab.storage import RunLock, read_json, write_json
from PIL import Image, ImageOps


PROJECT = Path(__file__).resolve().parents[1]
SHARED = PROJECT.parent / "datasets"
RELEASES = SHARED / "bone_tumor/releases"
NAME = "btxrd-rrg-priority-xr-v1"
ASSET_ID = "bone_tumor_btxrd_rrg_priority_xr_v1"
PARENT = "btxrd-report-scale3000-v1"
PARENT_PIN = "b60e23312e8bbcf0a6f1da4229859994cc10db6c65622144d7f180f58601c9f0"
INDEX = SHARED / "bone_tumor/curated/btxrd-quality-v1/manifest.json"
PREPARED = SHARED / "bone_tumor/prepared/btxrd-v1"
EVALUATION = ("hme-xr-rrg-holdout-v1", "graz-wrist-rrg-holdout-v1", "bone-xr-public-development-v1")
SEED = 42
PER_CLASS = 256
CENTRAL = ("middle", "central")


def ranked(records, salt):
    return sorted(records, key=lambda r: hashlib.sha256(f"{SEED}:{salt}:{r['id']}".encode()).digest())


def cells(lesion, bbox):
    x0, y0, x1, y1 = bbox
    width, height = (lesion[f"image_{axis}_px"] for axis in ("width", "height"))
    require(0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height, "Out-of-bounds lesion")
    return (("upper", "middle", "lower")[int(3 * (y0 + y1) / (2 * height))],
            ("image-left", "central", "image-right")[int(3 * (x0 + x1) / (2 * width))])


def anatomy(raw):
    flags = {"wrist_joint": raw["wrist-joint"] == "1", "hip_joint": raw["hip-joint"] == "1",
             "pelvis": raw["pelvis"] == "1", "hip_bone": raw["hip bone"] == "1",
             "radius_or_ulna_proxy": raw["radius"] == "1" or raw["ulna"] == "1"}
    return [key for key, value in flags.items() if value]


def select(positive, controls):
    require(min(len(positive), len(controls)) >= PER_CLASS, "Insufficient vetted training records")
    priority = [r for r in positive if r["coverage"]]
    require(len(priority) <= PER_CLASS, "Priority pool exceeds recipe quota")
    occupied = Counter(tuple(r["grid"]) for r in priority)
    off_center = defaultdict(list)
    for row in ranked(positive, "off-center"):
        cell = tuple(row["grid"])
        if not row["coverage"] and cell != CENTRAL:
            off_center[cell].append(row)
    while len(priority) < PER_CLASS:
        require(bool(off_center), "Insufficient noncentral training boxes")
        cell = min(off_center, key=lambda key: (occupied[key], key))
        priority.append(off_center[cell].pop())
        occupied[cell] += 1
        if not off_center[cell]:
            del off_center[cell]
    common = ranked(controls, "control")[:PER_CLASS]
    # Use identical negative examples at the same positions in both arms.
    return {name: [row for pair in zip(ranked(targets, "positive-order"), common, strict=True) for row in pair]
            for name, targets in (("random", ranked(positive, "uniform")[:PER_CLASS]), ("targeted", priority))}


def fingerprint(path):
    with Image.open(path) as image:
        image.draft("L", (128, 128))
        gray = ImageOps.exif_transpose(image).convert("L")
        h = list(gray.resize((9, 8), Image.Resampling.LANCZOS).tobytes())
        v = list(gray.resize((8, 9), Image.Resampling.LANCZOS).tobytes())
    horizontal = sum((h[9*y+x] > h[9*y+x+1]) << (8*y+x) for y in range(8) for x in range(8))
    vertical = sum((v[8*y+x] > v[8*(y+1)+x]) << (8*y+x) for y in range(8) for x in range(8))
    return (horizontal << 64) | vertical


def frozen_images():
    pins, checks = {}, {}
    for name in EVALUATION:
        package = SHARED / "benchmarks" / name
        receipt = verify_report_release(package)
        pins[name] = receipt["manifest_sha256"]
        for part in ("validation", "test"):
            path = package / f"{part}.jsonl"
            if not path.exists():
                continue
            for record in rows(path):
                for image in record["images"]:
                    file = asset(package, image)
                    info = inspect_image(file)
                    checks[(name, part, image)] = (info["sha256"], info["pixel_sha256"], fingerprint(file))
    return pins, checks


def build(stage):
    parent = RELEASES / PARENT
    require(file_sha(parent / "manifest.json") == PARENT_PIN, "Changed parent release")
    pins = read_json(parent / "manifest.json")["artifacts"]
    for name in ("accepted.jsonl", "labels.jsonl"):
        require(file_sha(parent / name) == pins[name], f"Changed parent {name}")
    index = read_json(INDEX)
    record_path = INDEX.with_name("records.jsonl")
    record_pin, = (item["sha256"] for item in index["files"] if item["path"] == record_path.name)
    require(file_sha(record_path) == record_pin and file_sha(PREPARED / "source_manifest.json") ==
            index["source_corpus"]["manifest_sha256"], "Changed original source index or corpus")
    raw_rows = rows(record_path)
    source = {r["source_id"]: r for r in raw_rows}
    identities = [r["image"]["integrity"] for r in raw_rows]
    pixel_counts = Counter(info.get("pixel_sha256") for info in identities)
    labels = {row["source_id"]: row for row in rows(parent / "labels.jsonl")}
    pools = {True: [], False: []}
    for report in rows(parent / "accepted.jsonl"):
        key = report["source_id"]
        label = labels.pop(key)
        raw = source[key]
        box = label["lesion_annotation"]
        info = raw["image"]["integrity"]
        require(label["image"] == report["image"] and report["image_sha256"] == info["sha256"]
                and label["source"]["original_labels"] == raw["original_labels"]
                and raw["source_quality"]["status"] == "eligible" and raw["patient_id"] is None
                and raw["source_group"] == btxrd.GROUP_ID and label["split"] == report["split"] == "train",
                f"Source identity or report binding mismatch for {key}")
        present = box["present"]
        if present:
            grid = cells(box, box["bbox_xyxy_px"])
            require(grid == (box["bbox_center_image_third"], box["bbox_center_horizontal_image_third"]),
                    f"Parent grid does not follow source box for {key}")
        else:
            grid = None
            require(raw["source_class"] == "normal" and raw["region_annotation"] is None
                    and all(raw["original_labels"][flag] == "0" for flag in btxrd_report_expansion.FLAGS)
                    and pixel_counts[info["pixel_sha256"]] == 1,
                    f"Unverified source normal control {key}")
        pools[present].append(dict(report, id=key, image=raw["image"]["path"], positive=present,
                                   pixel_sha256=info["pixel_sha256"], grid=grid,
                                   coverage=anatomy(raw["original_labels"]) if present else []))
    require(not labels and [len(pools[key]) for key in (True, False)] == [1485, 1515],
            "Unexpected frozen report pool")
    arms = select(pools[True], pools[False])
    evaluation_pins, evaluation = frozen_images()
    blocked = {digest for byte, pixel, _ in evaluation.values() for digest in (byte, pixel)}
    require(all(not (blocked & {info.get("sha256"), info.get("pixel_sha256")}) for info in identities),
            "BTXRD source overlaps a frozen evaluation image")
    unique = {r["id"]: r for arm in arms.values() for r in arm}
    evidence = []
    for key, row in sorted(unique.items()):
        raw = source[key]
        image = asset(PREPARED, row["image"])
        meta = inspect_image(image, row["image_sha256"])
        require(meta == raw["image"]["integrity"], f"Prepared image identity mismatch for {key}")
        dhash = fingerprint(image)
        require(all((dhash ^ other).bit_count() > 6 for _, _, other in evaluation.values()),
                f"Possible near-duplicate of frozen evaluation image: {key}")
        region = raw["region_annotation"]
        geometry = None
        if row["positive"]:
            annotation = asset(PREPARED, region["path"])
            annotation_sha = file_sha(annotation)
            require(annotation_sha == region["sha256"], f"Original source region changed for {key}")
            geometry = derive_localization(read_json(annotation), meta["width"], meta["height"],
                [name for name in btxrd.DIAGNOSES if raw["original_labels"][name] == "1"],
                image_identity=image_identity(image, meta, raw["image_id"]), annotation_sha256=annotation_sha)
            lesion = {"image_width_px": meta["width"], "image_height_px": meta["height"]}
            require(row["grid"] == cells(lesion, geometry["pixel_bbox"]), f"Original box grid mismatch for {key}")
            phrase = f'{row["grid"][0]} row and {row["grid"][1]} column'
            require(phrase in row["findings"], f"Findings do not match the original box for {key}")
        evidence.append({"source_id": key, "source_group": raw["source_group"], "patient_id": None, "exam_id": None,
                         "source_table_row": raw["table_row"], "original_labels": raw["original_labels"],
                         "image_identity": meta, "source_annotation": region, "geometry": geometry})
    summary = {"eligible_positive": len(pools[True]), "eligible_negatives": len(pools[False]), "unique_images": len(unique),
               "shared_positives": len({r["id"] for r in arms["random"] if r["positive"]} &
                                       {r["id"] for r in arms["targeted"] if r["positive"]}),
               "frozen_images_checked": dict(Counter(part for _, part, _ in evaluation)),
               "exact_matches": 0, "near_duplicate_flags": 0,
               "arms": {name: {"images": len(arm), "positive": sum(r["positive"] for r in arm),
                               "noncentral": sum(r["positive"] and tuple(r["grid"]) != CENTRAL for r in arm),
                               "coverage": dict(Counter(region for r in arm for region in r["coverage"])),
                               "grid": dict(Counter("/".join(r["grid"]) for r in arm if r["positive"]))}
                        for name, arm in arms.items()}}
    for name, arm in arms.items():
        require(len({r["pixel_sha256"] for r in arm}) == len(arm), f"Repeated image in {name} arm")
        (stage / f"{name}.jsonl").write_text(jsonl(arm), encoding="utf-8")
    (stage / "evidence.jsonl").write_text(jsonl(evidence), encoding="utf-8")
    write_json(stage / "summary.json", summary)
    write_json(stage / "manifest.json", {"recipe": NAME, "seed": SEED, "license": "cc-by-4.0", "split": "train",
        "source_group": btxrd.GROUP_ID, "patient_count": None, "exam_count": None,
        "parent": {"release": PARENT, "sha256": PARENT_PIN}, "original_corpus": PREPARED.relative_to(SHARED).as_posix(),
        "original_corpus_sha256": index["source_corpus"]["manifest_sha256"], "btxrd_records_sha256": record_pin,
        "evaluation_pins": evaluation_pins, "near_duplicate_distance": 6, "builder_sha256": file_sha(Path(__file__)),
        "files": {p.name: file_sha(p) for p in sorted(stage.iterdir())}})
    return summary


def main():
    run = PROJECT / "runs" / NAME
    package = RELEASES / NAME
    receipt = package.with_suffix(".validation.json")
    with RunLock(run):
        require(not package.exists() and not receipt.exists(), "Selection version already exists")
        with tempfile.TemporaryDirectory(dir=run) as tmp:
            stage = Path(tmp) / NAME
            stage.mkdir()
            summary = build(stage)
            stage.rename(package)
        write_json(receipt, {"status": "source_binding_and_overlap_checks_passed",
            "manifest_sha256": file_sha(package / "manifest.json"), "splits": {"train": summary["unique_images"],
            "validation": 0, "test": 0}, "arms": summary["arms"]})
        register_release(SHARED, package, asset_id=ASSET_ID, purpose="matched_train_only_rrg_sampling_experiment",
                         license_name="cc-by-4.0")
        print(summary, flush=True)


if __name__ == "__main__":
    main()
