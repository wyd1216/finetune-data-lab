"""Shared radiology-report records, adapters, and release integrity checks."""

import hashlib
import json
from pathlib import Path

from .package_files import inventory
from .storage import RunLock, digest, read_json, write_json

SPLITS = ("train", "validation", "test")
XR_SCHEMAS = ("btxrd-xr-rrg-v2", "btxrd-xr-rrg-v3")
XR_ADAPTERS = ("hme-xr-rrg-holdout-", "graz-wrist-rrg-holdout-")
EVALUATION_ONLY = (*XR_ADAPTERS, "spine-mets-rrg-holdout-", "bone-xr-public-development-")
CT_TRAINING = "bone-rrg-ct-training-research-"
REPORT_VERSIONS = (*EVALUATION_ONLY, CT_TRAINING)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def jsonl(records):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in records)


def asset(root, relative):
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, "Unsafe RRG package path")
    root = Path(root).resolve(strict=True)
    target = root / path
    require(target.resolve(strict=True).is_relative_to(root) and target.is_file(), "Missing or escaped RRG package file")
    return target


def export_visual_report(record, framework):
    images, instruction, report = (record[key] for key in ("images", "instruction", "report"))
    require(images and len(set(images)) == len(images) and instruction.strip() and report.strip(),
            "Incomplete RRG image or text record")
    if framework == "trl":
        return {"images": images, "prompt": [{"role": "user", "content":
            [{"type": "image"} for _ in images] + [{"type": "text", "text": instruction}]}],
            "completion": [{"role": "assistant", "content": [{"type": "text", "text": report}]}]}
    require(framework == "llamafactory", "Invalid RRG adapter")
    return {"images": images, "conversations": [{"from": "human", "value": "<image>" * len(images) + instruction},
                                               {"from": "gpt", "value": report}]}


def _split_counts(counts):
    require(isinstance(counts, dict) and counts.keys() <= set(SPLITS)
            and all(type(n) is int and n >= 0 for n in counts.values()) and any(counts.values()),
            "Invalid RRG split counts")
    return counts


def _file_pin(pin):
    return pin.get("sha256") if isinstance(pin, dict) else pin


def _check_scope(root, manifest, splits, received):
    """Bind the same policy and small pinned summaries during verification and registration."""
    version = manifest.get("version", "")
    pins = manifest["files"]
    summaries = [manifest[key] for key in ("summary", "validation") if key in manifest]
    for name in ("summary.json", "validation.json"):
        if name in pins:
            path = root / name
            require(not path.is_symlink() and path.is_file() and file_sha(path) == _file_pin(pins[name]),
                    "RRG summary changed")
            summaries.append(read_json(path))
    require(all(isinstance(s, dict) for s in summaries), "Invalid RRG summary")
    if version.startswith("bone-xr-public-development-"):
        require(received.get("scope") == "evaluation_only" and summaries
                and all(s.get("scope") == "evaluation_only" for s in summaries)
                and splits == {"train": 0, "validation": splits.get("validation"), "test": 0},
                "Public XR development data must be validation-only")
    if version.startswith(EVALUATION_ONLY) or received.get("scope") == "evaluation_only":
        require(not splits.get("train"), "RRG evaluation data cannot include training rows")
    if version.startswith(CT_TRAINING):
        require(not splits.get("validation") and not splits.get("test"), "Research CT release must be train-only")
    if version.startswith(REPORT_VERSIONS):
        expected = "validation.json" if version.startswith("spine-mets-rrg-holdout-") else "summary.json"
        require(expected in pins, "Missing RRG release summary")
    for summary in summaries:
        require(_split_counts(summary.get("splits")) == splits, "RRG summary and receipt split counts disagree")
        for key in ("status", "scope"):
            if key in summary:
                require(received.get(key) == summary[key], f"RRG summary and receipt {key} disagree")
        if version.startswith(REPORT_VERSIONS):
            require(summary.keys() <= received.keys() and digest(summary) == digest({k: received[k] for k in summary}),
                    "RRG pinned summary differs from the release receipt")
    return summaries


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def report_patient_key(version, row):
    """Use the same patient namespace as the historical exposure registry."""
    from .rrg_history import FAMILIES, patient_key

    key = row.get("patient_id", row.get("patient_group"))
    require(_nonempty(key) and key == key.strip(), "Missing source patient identifier")
    if not version.startswith(REPORT_VERSIONS):
        return key
    source = next((name for prefix, name in FAMILIES.items() if version.startswith(prefix)), None)
    return patient_key(key, source)


def _check_records(root, files, splits, version):
    patients, records, image_splits = {}, {}, {}
    exam_ids = set()
    adapters = version.startswith(XR_ADAPTERS) or any(
        name.startswith(("trl/", "llamafactory/")) for name in files)
    if version.startswith(XR_ADAPTERS):
        require("accepted.jsonl" in files, "Missing RRG accepted rows")
    # Always enumerate the physical partitions. Legacy receipts may omit an empty split.
    for split in SPLITS:
        name = f"{split}.jsonl"
        partition = rows(root / name) if name in files else []
        require(len(partition) == splits.get(split, 0), f"RRG {split} size differs from receipt")
        for record in partition:
            require(isinstance(record, dict), "Invalid RRG record")
            key = report_patient_key(version, record)
            identity = record.get("exam_id") or record.get("sample_id")
            require(record.get("split") == split and _nonempty(identity) and identity == identity.strip()
                    and identity not in records, "Wrong partition, missing or duplicate record")
            require(patients.setdefault(key, split) == split, "Source patient crosses RRG partitions")
            records[identity] = record
            if record.get("exam_id"):
                exam_ids.add(identity)
            output = record.get("output", record)
            require(isinstance(output, dict) and all(_nonempty(output.get(k)) for k in ("findings", "impression")),
                    "Empty RRG report section")
            images = record.get("images")
            if "images" not in record and isinstance(record.get("input"), dict):
                images = [record["input"].get("image")]
            require(isinstance(images, list) and images and all(_nonempty(i) and i in files for i in images)
                    and len(set(images)) == len(images), "RRG report references a duplicate or unpinned image")
            for image in images:
                if version.startswith(REPORT_VERSIONS):
                    suffixes = ((".nii", ".nii.gz") if version.startswith((CT_TRAINING, "spine-mets-rrg-holdout-"))
                                else (".png", ".jpeg", ".jpg"))
                    require(image.lower().endswith(suffixes), "Unexpected RRG image type")
                require(image_splits.setdefault(files[image], split) == split,
                        "Identical image crosses RRG partitions")
            if adapters:
                require(_nonempty(record.get("instruction")) and _nonempty(record.get("report")),
                        "Incomplete RRG adapter text")
            if version.startswith((*XR_ADAPTERS, CT_TRAINING)):
                newline = "\n\n" if version.startswith("hme-xr-rrg-holdout-") else "\n"
                require(record.get("report") == f"Findings: {output['findings']}{newline}Impression: {output['impression']}",
                        "RRG report differs from findings and impression")
        if adapters:
            for framework in ("trl", "llamafactory"):
                path = f"{framework}/{name}"
                require(path in files and rows(root / path) == [export_visual_report(r, framework) for r in partition],
                        f"RRG {framework} adapter differs from {split} rows")
    if "accepted.jsonl" in files:
        remaining = set(records)
        for row in rows(root / "accepted.jsonl"):
            require(isinstance(row, dict), "Invalid RRG accepted row")
            key = row.get("exam_id") or row.get("sample_id")
            # HME adds loader-only fields to the accepted view.
            require(_nonempty(key) and key in remaining and records[key].items() <= row.items(),
                    "RRG accepted row differs from its partition")
            remaining.remove(key)
        require(not remaining, "Missing RRG accepted rows")
    return {"patients": len(patients), "records": len(records),
            "exams": len(exam_ids) if len(exam_ids) == len(records) else None}


def verify_report_release(root):
    """Check package integrity independently of the source-specific evidence replay."""
    root = Path(root).resolve(strict=True)
    manifest_path = root / "manifest.json"
    require(not manifest_path.is_symlink() and manifest_path.is_file(), "Missing RRG manifest or unexpected symlink")
    manifest = read_json(manifest_path)
    require(isinstance(manifest, dict), "Invalid RRG manifest")
    schema = manifest.get("schema_version")
    receipt = root.with_suffix(".validation.json")
    received = None
    if schema not in XR_SCHEMAS or receipt.exists() or receipt.is_symlink() or root.parent.name == "releases":
        require(receipt.is_file() and not receipt.is_symlink(), "Missing XR/RRG release receipt or unexpected symlink")
        received = read_json(receipt)
        require(isinstance(received, dict) and received.get("manifest_sha256") == file_sha(manifest_path),
                "XR release pin or counts changed" if schema in XR_SCHEMAS else "RRG release pin changed")
        splits = _split_counts(received.get("splits"))
    if schema in XR_SCHEMAS:
        counts = _split_counts(manifest.get("counts"))
        if received is not None:
            require(counts == splits, "XR release pin or counts changed")
        if schema == "btxrd-xr-rrg-v3":
            from .btxrd_v3 import verify
        else:
            from .btxrd_instances import verify
        inventory(root)  # Frozen recipe verifiers also replay their own inventories.
        result = verify(root)
        if received is not None:
            require(received["manifest_sha256"] == result["manifest_sha256"] and splits == result["counts"],
                    "XR release pin or counts changed")
        return {"status": "passed", **result}

    version = manifest.get("version", "")
    pins = manifest.get("files")
    require(isinstance(version, str) and isinstance(pins, dict), "Unsupported RRG manifest format")
    files = inventory(root)
    del files["manifest.json"]
    require(files.keys() == pins.keys(), "RRG release inventory changed")
    hashes = {name: _file_pin(pin) for name, pin in pins.items()}
    summaries = _check_scope(root, manifest, splits, received)
    for name, path in files.items():
        if isinstance(pins[name], dict) and "bytes" in pins[name]:
            size = pins[name]["bytes"]
            require(type(size) is int and path.stat().st_size == size, f"RRG file size changed: {name}")
        if name not in ("summary.json", "validation.json"):
            require(file_sha(path) == hashes[name], f"RRG file identity changed: {name}")
    counts = _check_records(root, hashes, splits, version)
    for report in [received, *summaries]:
        for key in ("patients", "source_patients"):
            if key in report:
                require(type(report[key]) is int and report[key] == counts["patients"], "RRG patient count mismatch")
    return {"status": "passed", "manifest_sha256": received["manifest_sha256"], "splits": splits,
            **counts, "scope": "package_integrity"}


def _license_key(value):
    require(_nonempty(value), "Missing RRG license")
    return "-".join(value.upper().split())


def _check_registration(relative, metadata, receipt, splits, purpose, license_name):
    """Keep the catalog compatible with restrictions of the pinned release."""
    require(receipt.get("status") in ("partial", "complete", "passed", "source_binding_and_overlap_checks_passed"),
            "Cannot register an unreleased RRG package")
    require(_nonempty(purpose), "Missing RRG registration purpose")
    evaluation = purpose == "evaluation_only" or purpose.endswith("_evaluation_only")
    if (relative.startswith("benchmarks/") or metadata.get("version", "").startswith(EVALUATION_ONLY)
            or receipt.get("scope") == "evaluation_only"):
        require(evaluation, "RRG evaluation package requires an evaluation-only catalog purpose")
    require(not (evaluation and splits.get("train")), "RRG evaluation data cannot include training rows")
    if "license" in metadata:
        require(_license_key(metadata["license"]) == _license_key(license_name),
                "RRG catalog license disagrees with the manifest")
    patients = receipt.get("source_patients", receipt.get("patients"))
    for key in ("source_patients", "patients"):
        if key in receipt:
            value = receipt[key]
            require(type(value) is int and 0 < value <= sum(splits.values()) and value == patients,
                    "Invalid RRG patient count for registration")
    return patients


def register_release(data_root, package, *, asset_id, purpose, license_name):
    data_root, package = Path(data_root).resolve(), Path(package).resolve()
    relative = package.relative_to(data_root).as_posix()
    receipt = package.with_suffix(".validation.json")
    manifest = package / "manifest.json"
    require(not receipt.is_symlink() and not manifest.is_symlink(), "Unexpected RRG registration symlink")
    accepted = read_json(receipt)
    require(isinstance(accepted, dict) and file_sha(manifest) == accepted.get("manifest_sha256"),
            "Cannot register an unverified RRG manifest pin")
    metadata = read_json(manifest)
    require(isinstance(metadata, dict) and isinstance(metadata.get("version", ""), str)
            and isinstance(metadata.get("files"), dict), "Invalid RRG registration manifest")
    splits = _split_counts(accepted.get("splits"))
    if metadata.get("schema_version") in XR_SCHEMAS:
        require(splits == _split_counts(metadata.get("counts")), "XR registration split counts changed")
    elif metadata.get("version", "").startswith(REPORT_VERSIONS):
        _check_scope(package, metadata, splits, accepted)
    source_patient_groups = _check_registration(relative, metadata, accepted, splits, purpose, license_name)
    access_policy = "immutable_published_version"
    if "-NC" in _license_key(license_name):
        access_policy = "local_noncommercial_immutable_published_version"
    record = {"id": asset_id, "path": relative, "producer": "finetune-data-lab", "purpose": purpose,
              "license": license_name, "status": accepted["status"], "access_policy": access_policy,
              "splits": accepted["splits"], "manifest_sha256": accepted["manifest_sha256"],
              "validation_report": relative + ".validation.json"}
    if source_patient_groups is not None:
        record["source_patient_groups"] = source_patient_groups
    catalog = data_root / "catalog.json"
    with RunLock(data_root / ".catalog-lock"):
        data = read_json(catalog)
        existing = [row for row in data["assets"] if row["id"] == asset_id or row["path"] == relative]
        if existing:
            require(digest(existing) == digest([record]), "Existing catalog entry conflicts with the RRG release")
        else:
            data["assets"].append(record)
            write_json(catalog, data)
    return record
