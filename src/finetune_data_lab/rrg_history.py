"""Source-qualified patient assignment and recorded use for RRG releases."""

from collections import Counter, defaultdict
from pathlib import Path
import re

from .rrg import file_sha, require, rows
from .storage import digest, read_json, write_json


VERSION = "rrg-patient-history-1"
GRAZ = "GRAZPEDWRI-DX"
FAMILIES = {"graz-wrist-rrg": GRAZ, "spine-mets-rrg": "Spine-Mets-CT-SEG"}
ROLES = {"reserved", "calibration", "model_dispatch", "model_attempt_unknown",
         "training_partition", "validation", "test", "development"}
GRAZ_REPORTS = ("graz-localization-calibration-v1", "graz-detection-calibration-v1", "graz-detection-holdout-v1")


def patient_key(value, source=None):
    require(isinstance(value, str) and value.strip() == value and value, "Missing source patient identifier")
    legacy = re.fullmatch(r"graz:14825193:v2:patient:(\d+)", value)
    if legacy:
        return f"{GRAZ}:{int(legacy[1])}"
    if ":" in value:
        prefix, value = value.split(":", 1)
        require(source is None or prefix == source, "Patient source namespace conflicts")
        source = prefix
    require(source and value and ":" not in value, "Unqualified source patient identifier")
    if source == GRAZ:
        require(value.isascii() and value.isdecimal(), "Invalid GRAZ patient number")
        value = str(int(value))
    return f"{source}:{value}"


def read_cohort(package):
    package = Path(package)
    source = next((family for prefix, family in FAMILIES.items() if package.name.startswith(prefix)), None)
    for split in ("train", "validation", "test"):
        path = package / f"{split}.jsonl"
        if not path.exists():
            continue
        for row in rows(path):
            require(row["split"] == split, "RRG package partition mismatch")
            yield patient_key(row.get("patient_id", row.get("patient_group")), source), (row.get("exam_id") or row["sample_id"]), split, row


def record_images(row):
    found = []
    images = row.get("images")
    if isinstance(images, (list, tuple)):
        found.extend(x.strip() for x in images if isinstance(x, str) and x.strip())
    elif isinstance(images, str) and images.strip():
        found.append(images.strip())
    image = row.get("image")
    if isinstance(image, str) and image.strip():
        found.append(image.strip())
    nested = row.get("input")
    if isinstance(nested, dict) and isinstance(nested.get("image"), str) and nested["image"].strip():
        found.append(nested["image"].strip())
    return list(dict.fromkeys(found))


def image_pin(package_manifest, name):
    value = (package_manifest.get("files") or package_manifest.get("artifacts") or {}).get(name)
    return value.get("sha256") if isinstance(value, dict) else value


def derived_image_keys(package):
    """Adapters that keep both normalized views and source originals expose both identities."""
    path = Path(package) / "labels.jsonl"
    if not path.is_file():
        return {}
    keys = {}
    for row in rows(path):
        if not row.get("original_images"):
            continue
        keys[row.get("exam_id") or row["sample_id"]] = {key for view in row["original_images"]
                               for key in (view.get("pixel_sha256"), view.get("source_receipt", {}).get("sha256"))
                               if isinstance(key, str)}
    return keys


def index(data_root, run_root, *, excluding=None):
    data_root, run_root = Path(data_root), Path(run_root)
    usage, images, exams, pins, missing = defaultdict(list), defaultdict(set), defaultdict(set), {}, []

    def note(patient, role, artifact, exam=None):
        require(role in ROLES, "Invalid patient use role")
        item = {"role": role, "artifact": artifact, "exam_id": exam}
        if item not in usage[patient]:
            usage[patient].append(item)

    def bind(path):
        name = str(path.resolve())
        pins[name] = file_sha(path)
        return name

    def photograph(checksum, role):
        if isinstance(checksum, str):
            normalized = checksum.strip().lower()
            if re.fullmatch(r"[0-9a-f]{64}", normalized):
                images[normalized].add(role)

    benchmarks = data_root / "benchmarks"
    for relative in ("graz-bone-reference-v1/identity_manifest.json", "graz-patient-positive-reserve-v1.identities.json"):
        path = benchmarks / relative
        if not path.is_file():
            missing.append(relative)
            continue
        artifact = bind(path)
        source = read_json(path)
        for value in source["patient_groups"]:
            note(patient_key(value), "reserved", artifact)
        for kind in ("images", "raw_images"):
            for item in source.get(kind, []):
                if isinstance(item, dict):
                    for key in ("sha256", "pixel_sha256"):
                        photograph(item.get(key), "reserved")
    references = benchmarks / "graz-localization-reference-v1/references.jsonl"
    if references.is_file():
        refs = {row["id"]: patient_key(row["patient_group"]) for row in rows(references)}
        bind(references)
        for run in GRAZ_REPORTS:
            folder = run_root / run
            event_path, result_path, report_path = (folder / name for name in
                                                      ("inference_events.jsonl", "predictions.jsonl", "report.json"))
            absent = [str(p.relative_to(run_root)) for p in (event_path, result_path, report_path) if not p.is_file()]
            if absent:
                missing.extend(absent)
                continue
            artifact = bind(report_path)
            bind(event_path)
            bind(result_path)
            report = read_json(report_path)
            selected = report["selected_reference_ids"]
            events = rows(event_path)
            predictions = rows(result_path)
            starts = [e["id"] for e in events if e["event"] == "started"]
            finishes = [e for e in events if e["event"] == "finished"]
            confirmed = (
                report["status"] == "complete" and len(set(selected)) == len(selected)
                and [p["id"] for p in predictions] == selected and all(p.get("request_sha256") for p in predictions)
                and len(starts) == len(finishes) == len(selected) and len(set(starts)) == len(starts)
                and set(starts) == {e["id"] for e in finishes} and all(e["model_calls"] == 1 for e in finishes)
                and report["model_usage"]["model_calls"] == len(selected)
            )
            for ref in selected:
                reference = ref.removeprefix("graz-source-detection-1-")
                require(reference in refs, "Historical GRAZ request references an unknown case")
                if "calibration" in run:
                    note(refs[reference], "calibration", artifact)
                if starts:
                    note(refs[reference], "model_dispatch" if confirmed else "model_attempt_unknown", artifact)
    else:
        missing.append(references.name)
    spine = benchmarks / "spine-mets-original-probe-v1/contract.json"
    if spine.is_file():
        artifact = bind(spine)
        for patient in read_json(spine)["selected_source_patients"]:
            note(patient_key(patient, "Spine-Mets-CT-SEG"), "development", artifact)
    catalog = data_root / "catalog.json"
    bind(catalog)
    # Use explicit schema families, preserving old read-only package identities.
    prefixes = ("bone-rrg-3d-holdout-", "myeloma-rrg-holdout-", "spine-mets-rrg-holdout-",
                "dolchid-rrg-cbct-holdout-", "graz-wrist-rrg-holdout-", "bone-rrg-ct-training-research-",
                "hme-xr-rrg-holdout-", "bone-xr-public-development-")
    for item in read_json(catalog)["assets"]:
        relative = Path(item["path"])
        if not relative.name.startswith(prefixes):
            continue
        require(not relative.is_absolute() and ".." not in relative.parts, "Invalid catalog asset path")
        package = data_root / relative
        if excluding and package.resolve() == Path(excluding).resolve():
            continue
        for split in ("train", "validation", "test"):
            path = package / f"{split}.jsonl"
            if path.is_file():
                bind(path)
            elif (item.get("splits") or {}).get(split, 0):
                missing.append(str(relative / path.name))
        manifest_path = package / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.is_file() else {}
        if manifest:
            bind(manifest_path)
        originals = derived_image_keys(package)
        if originals:
            bind(package / "labels.jsonl")
        for patient, exam, split, row in read_cohort(package):
            role = "training_partition" if split == "train" else split
            note(patient, role, str((package / f"{split}.jsonl").resolve()), row.get("exam_id"))
            if row.get("exam_id"):
                exams[f"{patient.split(':', 1)[0]}:{exam}"].add(role)
            for name in record_images(row):
                photograph(image_pin(manifest, name), role)
            for checksum in originals.get(exam, ()):
                photograph(checksum, role)
    return {"version": VERSION, "usage": dict(usage), "pins": pins, "unavailable_artifacts": missing,
            "image_uses": {key: sorted(roles) for key, roles in images.items()},
            "exam_uses": {key: sorted(roles) for key, roles in exams.items()}}


def eligible_role(roles, split):
    if split == "train":
        return not set(roles).intersection(ROLES - {"training_partition"})
    require(split in ("validation", "test"), "Unsupported RRG split")
    return not roles


def permitted(patient, split, history):
    return eligible_role({x["role"] for x in history["usage"].get(patient, ())}, split)


def excluded_images(history, split):
    return {key for key, roles in history["image_uses"].items() if not eligible_role(roles, split)}


def audit(package, data_root, run_root, output=None):
    history = index(data_root, run_root, excluding=package)
    counts, reused, image_hits, exam_hits, overlaps = Counter(), Counter(), Counter(), Counter(), []
    cohort = {}
    manifest_path = Path(package) / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    originals = derived_image_keys(package)
    for patient, exam, split, row in read_cohort(package):
        require(cohort.setdefault(patient, split) == split, "Patient crosses current RRG splits")
        seen = history["usage"].get(patient, [])
        if seen:
            overlaps.append({"patient": patient, "exam_id": row.get("exam_id"), "record_id": exam, "split": split, "history": seen})
        keys = {image_pin(manifest, name) for name in record_images(row)} | originals.get(exam, set())
        image_hits[split] += int(any(not eligible_role(history["image_uses"].get(key, []), split) for key in keys))
        exam_hits[split] += int(bool(row.get("exam_id")) and not eligible_role(
            history["exam_uses"].get(f"{patient.split(':', 1)[0]}:{exam}", []), split))
    for patient, split in cohort.items():
        counts[split] += 1
        reused[split] += int(not permitted(patient, split, history))
    by_role = {split: dict(Counter(role for patient, group in cohort.items() if group == split
                for role in {item["role"] for item in history["usage"].get(patient, ())})) for split in counts}
    result = {"version": VERSION, "status": "audited", "patients_by_split": dict(counts), "conflicts_by_split": dict(reused),
              "history_roles_by_split": by_role, "overlaps": overlaps, "history_pins": history["pins"],
              "checks_with_known_exam_reuse": dict(exam_hits), "checks_with_known_image_reuse": dict(image_hits),
              "history_sha256": digest(history), "unavailable_artifacts": history["unavailable_artifacts"],
              "training_partition_does_not_verify_actual_training": True,
              "assessment_scope": "known_local_assets_and_recorded_model_dispatches"}
    if output:
        write_json(Path(output), result)
    return result
