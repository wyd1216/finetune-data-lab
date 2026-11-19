"""Bounded deterministic source-detection SFT from verified existing labels."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .source_detection import (SELECTION_VERSION, contract, make_detection_sample,
                               select_negative_source_ids, select_positive_samples)
from .storage import RunLock, digest, read_json, write_json


def implementation_fingerprint() -> dict:
    directory = Path(__file__).parent
    return {name: hashlib.sha256((directory / (name + ".py")).read_bytes()).hexdigest()
            for name in ("source_detection", "detection_pipeline", "detection_export", "curated_source",
                         "supervision_audit", "localization_export", "btxrd_quality", "btxrd", "quality")}


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _output_path(path: Path) -> Path:
    path = Path(path).absolute()
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("Detection output path cannot contain symlinks")
    return path.resolve()


def _result(output: Path, metadata: dict, verification: dict) -> dict:
    return {"status": metadata["status"], "accepted_count": metadata["accepted_count"],
        "positive_count": metadata["positive_count"], "negative_count": metadata["negative_count"],
        "target_count": metadata["target_count"], "target_positive_count": metadata["target_positive_count"],
        "target_negative_count": metadata["target_negative_count"], "dataset": str(output),
        "supervision_mode": "source_detection", "model_calls": 0, "network_requests": 0,
        "source_coverage": metadata["source_coverage"], "verification": verification}


def build_detection_dataset(positive_package: Path, index: Path, root: Path, *, absence_audit: Path,
                            positive_target: int = 10, negative_target: int = 10, seed: int = 42,
                            benchmark_manifest: Path | None = None, resume: bool = False) -> dict:
    from .curated_source import LOADER_VERSION, load_btxrd_quality_index
    from .detection_export import export_detection, verify_detection_export
    from .export import verify_export
    from .localization import image_identity
    from .supervision_audit import verify_supervision_audit

    if (any(type(value) is not int or not 0 <= value <= 100000 for value in (positive_target, negative_target))
            or not 1 <= positive_target + negative_target <= 100000 or type(seed) is not int):
        raise ValueError("Detection targets must be bounded nonnegative integers with a positive total and integer seed")
    positive_package, index, absence_audit = (Path(path).resolve(strict=True)
                                             for path in (positive_package, index, absence_audit))
    root = _output_path(root)
    index_raw = (index / "manifest.json").read_bytes()
    index_manifest = json.loads(index_raw)
    source_ref = index_manifest.get("source_corpus", {})
    locator = source_ref.get("path")
    if (not isinstance(locator, str) or not locator or Path(locator).is_absolute()
            or "\\" in locator or "\x00" in locator or source_ref.get("manifest") != "source_manifest.json"):
        raise ValueError("Invalid original detection source locator")
    source = (index / locator).resolve(strict=True)
    for immutable in (positive_package, index, absence_audit, source):
        if root.is_relative_to(immutable) or immutable.is_relative_to(root):
            raise ValueError("Detection output must be separate from immutable parent, source, index and audit")
    source_raw = (source / "source_manifest.json").read_bytes()
    if hashlib.sha256(source_raw).hexdigest() != source_ref.get("manifest_sha256"):
        raise ValueError("Detection original source manifest binding mismatch")
    benchmark = read_json(Path(benchmark_manifest)) if benchmark_manifest is not None else None
    audit_summary = verify_supervision_audit(absence_audit)
    audit_binding = read_json(absence_audit / "bindings.json")
    if ((absence_audit / audit_binding["index_locator"]).resolve(strict=True) != index
            or audit_summary["quality_index_manifest_sha256"] != hashlib.sha256(index_raw).hexdigest()
            or audit_summary["source_manifest_sha256"] != hashlib.sha256(source_raw).hexdigest()):
        raise ValueError("Detection absence audit belongs to another original source or quality index")
    parent_verification = verify_export(positive_package)
    parent_manifest = read_json(positive_package / "manifest.json")
    if parent_manifest.get("schema_version") != 6 or parent_verification.get("schema_version") != 6:
        raise ValueError("Detection positives require a verified schema6 localization parent")
    parent_sha = hashlib.sha256((positive_package / "manifest.json").read_bytes()).hexdigest()
    request = {"contract": contract(), "implementation_sha256": implementation_fingerprint(),
        "positive_manifest_sha256": parent_sha, "quality_index_manifest_sha256": hashlib.sha256(index_raw).hexdigest(),
        "source_manifest_sha256": hashlib.sha256(source_raw).hexdigest(),
        "absence_audit_manifest_sha256": audit_summary["manifest_sha256"], "positive_target": positive_target,
        "negative_target": negative_target, "seed": seed, "loader_version": LOADER_VERSION,
        "benchmark_manifest_sha256": digest(benchmark) if benchmark is not None else None}
    fingerprint = digest(request)
    with RunLock(root):
        invocation = root / "invocation.json"
        if invocation.exists():
            if not resume or digest(read_json(invocation)) != digest(request | {"fingerprint": fingerprint}):
                raise ValueError("Detection resume requires identical parent, source, audit, contract, targets, benchmark and seed")
        else:
            if resume:
                raise ValueError("Detection resume requires an existing invocation")
            if any(path.name != ".run.lock" for path in root.iterdir()):
                raise ValueError("Detection output must be a new empty run directory")
            write_json(invocation, request | {"fingerprint": fingerprint})
        # The complete source participates in benchmark isolation, even when
        # the matching row is a quarantine or an unselected normal/positive.
        loaded, source_report = load_btxrd_quality_index(index, benchmark_manifest=benchmark)
        if source_report["benchmark_exclusions"]:
            raise ValueError("Detection entire BTXRD source group conflicts with the frozen benchmark")
        if digest(parent_manifest["metadata"].get("source_verification")) != digest(source_report):
            raise ValueError("Detection positive parent and current full-source verification differ")
        output = root / "dataset"
        if output.exists():
            verification = verify_detection_export(output)
            metadata = read_json(output / "report.json")["metadata"]
            if (metadata.get("config_fingerprint") != fingerprint
                    or digest(metadata.get("execution_request")) != digest(request)
                    or digest(metadata.get("source_verification")) != digest(source_report)):
                raise ValueError("Completed detection package differs from the bound request or source verification")
            source_receipt = root / "source_verification.json"
            if not source_receipt.is_file() or digest(read_json(source_receipt)) != digest(source_report):
                raise ValueError("Completed detection source verification receipt differs; refusing to rewrite it")
            result = _result(output, metadata, verification)
            if not (root / "result.json").is_file() or digest(read_json(root / "result.json")) != digest(result):
                raise ValueError("Completed detection result receipt differs; refusing to rewrite it")
            return result
        quality_rows = _rows(index / "records.jsonl")
        all_negative_ids = select_negative_source_ids(quality_rows, len(quality_rows), seed)
        audit_candidates = _rows(absence_audit / "absence_candidates.jsonl")
        if (set(all_negative_ids) != {row["source_id"] for row in audit_candidates}
                or len(all_negative_ids) != len(audit_candidates)):
            raise ValueError("Detection normal candidate rule differs from bound supervision audit")
        parent_samples = _rows(positive_package / "accepted.jsonl")
        parent_records = _rows(positive_package / "sources.jsonl")
        positive_samples = select_positive_samples(parent_samples, parent_records, positive_target, seed)
        negative_ids = select_negative_source_ids(quality_rows, negative_target, seed)
        current = {record.source_id: record for record in loaded}
        parent_by_id = {record["id"]: record for record in parent_records}
        original_by_source = {row["source_id"]: row for row in quality_rows}
        samples, records = [], []
        positive_source_ids = []
        for parent_sample in positive_samples:
            record = copy.deepcopy(parent_by_id[parent_sample["evidence_id"]])
            if record["source_id"] not in current:
                raise ValueError("Detection positive parent no longer belongs to the eligible source cohort")
            record["images"][0]["path"] = str(positive_package / record["images"][0]["path"])
            samples.append(make_detection_sample(record, "present", parent_sample=parent_sample,
                                                   positive_manifest_sha256=parent_sha))
            records.append(record)
            positive_source_ids.append(record["source_id"])
        for source_id in negative_ids:
            if source_id not in current:
                raise ValueError("Detection selected normal is not in the fully verified source cohort")
            record = current[source_id].model_dump(mode="json")
            record["split"] = "train"
            info = original_by_source[source_id]["image"]["integrity"]
            identity = image_identity(Path(record["images"][0]["path"]), info,
                                      record["metadata"]["original_labels"]["image_id"])
            if identity["image_format"] != "JPEG" or identity["exif_orientation"] not in (None, 1):
                raise ValueError("Detection selected normal requires unchanged, unrotated original JPEG")
            record["metadata"]["image_integrity"] = [copy.deepcopy(info)]
            samples.append(make_detection_sample(record, "absent"))
            records.append(record)
        if len({record["source_id"] for record in records}) != len(records):
            raise ValueError("Detection positive and negative selections overlap source identities")
        positive_count, negative_count = len(positive_samples), len(negative_ids)
        total, target = len(samples), positive_target + negative_target
        metadata = {"status": "complete" if total == target else "partial", "supervision_mode": "source_detection",
            "detection_contract": contract(), "execution_request": request, "config_fingerprint": fingerprint,
            "source_verification": source_report, "benchmark_manifest": benchmark,
            "positive_manifest_sha256": parent_sha, "absence_audit_manifest_sha256": audit_summary["manifest_sha256"],
            "target_positive_count": positive_target, "target_negative_count": negative_target, "target_count": target,
            "positive_count": positive_count, "negative_count": negative_count, "accepted_count": total,
            "shortfall": target - total, "positive_shortfall": positive_target - positive_count,
            "negative_shortfall": negative_target - negative_count,
            "selection": {"version": SELECTION_VERSION, "seed": seed,
                "positive_parent_sample_ids": [sample["id"] for sample in positive_samples],
                "positive_source_ids": positive_source_ids, "negative_source_ids": negative_ids},
            "source_coverage": {"original_records": len(quality_rows), "negative_candidate_count": len(all_negative_ids),
                "positive_parent_available_count": len(parent_samples), "selected_positive_count": positive_count,
                "selected_negative_count": negative_count, "source_groups": 1 if samples else 0,
                "patient_count": None, "exam_count": None},
            "model_calls": 0, "network_requests": 0, "patient_count": None, "exam_count": None,
            "source_groups": 1 if samples else 0, "abstention_training_references": 0,
            "independent_medical_validation": "not_run", "framework_preprocessing": "not_run",
            "downstream_training_utility": "not_evaluated", "human_reviewed": False,
            "completion_scope": "requested source-reference engineering delivery; not clinical validation"}
        export_detection(samples, records, output, metadata, positive_package=positive_package)
        verification = verify_detection_export(output)
        result = _result(output, metadata, verification)
        write_json(root / "source_verification.json", source_report)
        write_json(root / "result.json", result)
        return result
