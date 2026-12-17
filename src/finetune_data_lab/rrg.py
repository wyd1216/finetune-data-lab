"""Shared radiology-report records, adapters, and release integrity checks."""

import hashlib
import json
from pathlib import Path

from .storage import RunLock, read_json, write_json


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


def verify_report_release(root):
    """Check package integrity independently of the source-specific evidence replay."""
    root = Path(root).resolve(strict=True)
    manifest = read_json(root / "manifest.json")
    schema = manifest.get("schema_version")
    if schema in {"btxrd-xr-rrg-v2", "btxrd-xr-rrg-v3"}:
        if schema == "btxrd-xr-rrg-v3":
            from .btxrd_v3 import verify
        else:
            from .btxrd_instances import verify
        require(not any(p.is_symlink() for p in root.rglob("*")), "Unexpected XR package symlink")
        result = verify(root)
        receipt = root.with_suffix(".validation.json")
        if receipt.exists() or receipt.is_symlink() or root.parent.name == "releases":
            require(receipt.is_file() and not receipt.is_symlink(), "Missing XR release receipt")
            acceptance = read_json(receipt)
            require(acceptance["manifest_sha256"] == result["manifest_sha256"]
                    and acceptance["splits"] == result["counts"], "XR release pin or counts changed")
        return {"status": "passed", **result}
    received = read_json(root.with_suffix(".validation.json"))
    require(file_sha(root / "manifest.json") == received["manifest_sha256"], "RRG release pin changed")
    files = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file() and p != root / "manifest.json"}
    require(files.keys() == manifest["files"].keys(), "RRG release inventory changed")
    for name, pin in manifest["files"].items():
        path = asset(root, name)
        require(not path.is_symlink() and file_sha(path) == (pin["sha256"] if isinstance(pin, dict) else pin),
                f"RRG file identity changed: {name}")
    splits = received["splits"]
    if manifest.get("version", "").startswith("bone-xr-public-development-"):
        summary = read_json(asset(root, "summary.json"))
        require(received["scope"] == summary["scope"] == "evaluation_only"
                and splits == summary["splits"] == {"train": 0, "validation": splits["validation"], "test": 0}
                and splits["validation"] > 0, "Public XR development data must be validation-only")
    patients, record_ids, exam_ids = {}, set(), set()
    for split, count in splits.items():
        path = root / (split + ".jsonl")
        records = rows(path) if path.exists() else []
        require(len(records) == count, f"RRG {split} size differs from receipt")
        for record in records:
            key = record.get("patient_id", record.get("patient_group"))
            identity = record.get("exam_id") or record.get("sample_id")
            require(record["split"] == split and identity and identity not in record_ids and key,
                    "Wrong partition, missing or duplicate record, or unknown patient group")
            require(patients.setdefault(key, split) == split, "Source patient crosses RRG partitions")
            record_ids.add(identity)
            if record.get("exam_id"):
                exam_ids.add(record["exam_id"])
            output = record.get("output", record)
            require(all(output.get(key, "").strip() for key in ("findings", "impression")), "Empty RRG report section")
            images = record.get("images") or [record["input"]["image"]]
            require(all(image in files for image in images), "RRG report references an unpinned image")
    return {"status": "passed", "manifest_sha256": received["manifest_sha256"], "splits": splits,
            "patients": len(patients), "records": len(record_ids),
            "exams": len(exam_ids) if exam_ids == record_ids else None, "scope": "package_integrity"}


def register_release(data_root, package, *, asset_id, purpose, license_name):
    data_root, package = Path(data_root).resolve(), Path(package).resolve()
    relative = package.relative_to(data_root).as_posix()
    accepted = read_json(package.with_suffix(".validation.json"))
    require(file_sha(package / "manifest.json") == accepted["manifest_sha256"], "Cannot register an unverified RRG manifest pin")
    access_policy = "immutable_published_version"
    if "-NC" in license_name:
        access_policy = "local_noncommercial_immutable_published_version"
    record = {"id": asset_id, "path": relative, "producer": "finetune-data-lab", "purpose": purpose,
              "license": license_name, "status": accepted["status"], "access_policy": access_policy,
              "splits": accepted["splits"], "manifest_sha256": accepted["manifest_sha256"],
              "validation_report": relative + ".validation.json"}
    source_patient_groups = accepted.get("source_patients", accepted.get("patients"))
    if source_patient_groups is not None:
        record["source_patient_groups"] = source_patient_groups
    catalog = data_root / "catalog.json"
    with RunLock(data_root / ".catalog-lock"):
        data = read_json(catalog)
        existing = [row for row in data["assets"] if row["id"] == asset_id or row["path"] == relative]
        if existing:
            require(existing == [record], "Existing catalog entry conflicts with the RRG release")
        else:
            data["assets"].append(record)
            write_json(catalog, data)
    return record
