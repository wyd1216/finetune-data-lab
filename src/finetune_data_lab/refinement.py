"""Rebuild QA against fixed, verified published sources with new quality rules."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .export import verify_export
from .models import EvidenceRecord, Settings, TaskSpec
from .pipeline import build
from .storage import RunLock, digest, read_json


def _task_overrides(task: TaskSpec, root: Path, resume: bool) -> dict:
    overrides = {key: getattr(task, key) for key in ("language", "population", "disease", "modality")}
    overrides["target_count"] = task.target_count
    saved = read_json(root / "invocation.json").get("overrides", {}) if resume and (root / "invocation.json").exists() else None
    for field in ("include_terms", "exclude_terms"):
        value = getattr(task, field)
        # Preserve only the safe legacy fingerprint with absent empty filters.
        if saved is not None and field not in saved and not value:
            continue
        overrides[field] = value
    return overrides


def _literal_collector(records, task, original_issues=()):
    def collector(_task, _settings, _directory):
        from .sources import _matches_task
        selected, issues = [], [dict(issue) for issue in original_issues]
        for record in records:
            if all(_matches_task(f["caption"], task) for f in record.metadata["case_linkage"]["figures"]):
                selected.append(record.model_copy(deep=True))
            else:
                issues.append({"source": "pmc", "source_id": record.source_id,
                               "reason": "parent_task_literal_constraint"})
        return selected, issues
    return collector


def refine_case_package(package: Path, settings: Settings, root: Path, *, target: int | None = None,
                        resume: bool = False, runner=None) -> dict:
    """No new source discovery/download; original bytes/splits remain immutable.

    This reruns planning/generation/judging under the configured budgets. It does
    not relabel old accepted QA as newly validated and never reuses model caches
    from the source package. Source identity is part of the resume fingerprint.
    """
    if settings.qa_contract not in {"image-claims-1", "image-claims-2"}:
        raise ValueError("case refinement requires image-claims-1 or image-claims-2")
    package, root = Path(package).resolve(), Path(root).resolve()
    if package == root or package in root.parents or root in package.parents:
        raise ValueError("refinement output must be isolated from its immutable source package")
    verification = verify_export(package)
    manifest_bytes = (package / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    expected_schemas = {5} if settings.qa_contract == "image-claims-2" else {2, 4}
    if verification["schema_version"] not in expected_schemas:
        raise ValueError("case refinement requires a task-audited schema 2 or 4 input package, or matching schema 5 for image-claims-2")
    task = TaskSpec.model_validate(manifest["metadata"]["task"])
    if target is not None:
        task = TaskSpec.model_validate(task.model_dump() | {"target_count": target})
    originals = [EvidenceRecord.model_validate(json.loads(line))
                 for line in (package / "sources.jsonl").read_text().splitlines() if line.strip()]
    if not originals or any(r.source != "pmc" or "case_linkage" not in r.metadata for r in originals):
        raise ValueError("case refinement requires only validated PMC single-case source records")
    if len(originals) > settings.sources.max_records:
        raise ValueError("fixed source records exceed configured max_records; use an explicit bounded source package")
    records = []
    for original in originals:
        record = original.model_copy(deep=True)
        for image in record.images:
            image.path = str(package / image.path)
        for item in record.metadata.get("image_provenance", []):
            item["original_path"] = str(package / item["original_path"])
        # The new pipeline computes its own phase receipt from frozen captions.
        record.metadata.pop("case_phase", None)
        record.metadata.pop("whole_figure_gate", None)
        record.metadata.pop("case_cohort", None)
        record.metadata.pop("case_cohort_state", None)
        record.metadata.pop("case_cohort_error", None)
        record.metadata.pop("case_cohort_execution", None)
        if settings.cohort_policy != "off" and "case_cohort_xml" in record.metadata:
            record.metadata["case_cohort_xml"]["path"] = str(package / record.metadata["case_cohort_xml"]["path"])
        else:
            record.metadata.pop("case_cohort_xml", None)
        records.append(record)
    if resume and (root / "collected.json").exists():
        cached = json.loads((root / "collected.json").read_text())
        locations = {r.id: ([i.path for i in r.images],
                           [i["original_path"] for i in r.metadata.get("image_provenance", [])]) for r in records}
        for row in cached["records"]:
            cached_locations = ([i["path"] for i in row["images"]],
                                [i["original_path"] for i in row["metadata"].get("image_provenance", [])])
            if locations.get(row["id"]) != cached_locations:
                raise ValueError("Parent package location changed since collection; start a new run instead of reusing stale paths")
    provenance = {
        "mode": "fixed_published_source_refinement", "automatic_source_discovery": False,
        "new_source_download_bytes": 0, "source_records": len(records),
        "parent_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "parent_schema_version": verification["schema_version"],
        "parent_task_sha256": hashlib.sha256((package / "task.json").read_bytes()).hexdigest(),
        "parent_accepted_samples_reused": False,
    }

    if settings.qa_contract == "image-claims-2":
        provenance.update(mode="fixed_verified_case_source_refinement",
            parent_status=manifest["status"], parent_model_responses_reused=False,
            parent_input_provenance=manifest["metadata"].get("input_provenance", {}),
            parent_collection_receipt_sha256=manifest["metadata"].get("collection_receipt", {}).get("receipt_sha256"),
            parent_production_usage=manifest["metadata"].get("model_usage", {}))

    validation_mode = "live_fixed_source_refinement" if runner is None else "fixture"
    if settings.qa_contract == "image-claims-2" and runner is not None:
        validation_mode = "fixture" if runner.stats.get("backend") == "fixture" else "live_fixed_source_refinement"
    return build(task.description, settings, root, overrides=_task_overrides(task, root, resume), resume=resume,
                 runner=runner, collector=_literal_collector(records, task), validation_mode=validation_mode,
                 input_provenance=provenance,
                 fixed_task=task if settings.qa_contract == "image-claims-2" else None)


def refine_collected_run(parent_run: Path, settings: Settings, root: Path, *, target: int | None = None,
                         resume: bool = False, runner=None) -> dict:
    """Rebuild from a stopped, verified collection, without requiring a QA package.

    The parent lock stays held throughout the child build. Only original
    collected evidence is reused; parent QA, decisions and model caches are not
    read. The parent collection may be complete while its later QA run was
    interrupted. File digests establish reproducibility, not publisher identity.
    """
    from .case_evidence import verify_case_linkage
    from .cohort_pipeline import XML_USE
    from .collection_state import STATE_FILE, RECEIPT_FILE
    from .export import _image_provenance
    from .quality import inspect_image
    from .sources import verify_paged_collection

    if settings.qa_contract != "image-claims-1":
        raise ValueError("collected case refinement requires image-claims-1")
    parent_run, root = Path(parent_run).resolve(), Path(root).resolve()
    if parent_run == root or parent_run in root.parents or root in parent_run.parents:
        raise ValueError("refinement output must be isolated from its immutable parent run")
    if root.exists() and (not root.is_dir() or (
            not (root / "invocation.json").is_file() and any(root.iterdir()))):
        raise ValueError("fresh collected refinement requires an empty output directory")
    lock_path = parent_run / ".run.lock"
    if (not parent_run.is_dir() or not lock_path.is_file()
            or not lock_path.resolve().is_relative_to(parent_run)):
        raise ValueError("collected refinement requires an existing parent run and lock")
    parent_files = {}

    def original_file(path: Path, *, expected: str | None = None) -> bytes:
        path = path.resolve()
        if not path.is_relative_to(parent_run) or not path.is_file():
            raise ValueError("parent collection file is missing or outside its run")
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        if expected is not None and checksum != expected:
            raise ValueError("parent collection file checksum mismatch")
        parent_files[path.relative_to(parent_run).as_posix()] = checksum
        return raw

    with RunLock(parent_run):
        invocation = json.loads(original_file(parent_run / "invocation.json"))
        if (not isinstance(invocation, dict) or not {"settings", "description", "overrides"}.issubset(invocation)
                or invocation.get("fingerprint") !=
                digest({key: value for key, value in invocation.items() if key != "fingerprint"})):
            raise ValueError("parent invocation fingerprint mismatch")
        parent_settings = Settings.model_validate(invocation["settings"])
        task = TaskSpec.model_validate(json.loads(original_file(parent_run / "task.json")))
        overrides = invocation.get("overrides", {})
        allowed = {"target_count", "language", "modality", "disease", "population", "include_terms", "exclude_terms"}
        if (task.description != invocation.get("description") or task.domain.lower() != "medical"
                or not isinstance(overrides, dict) or set(overrides) - allowed
                or any(getattr(task, key) != value for key, value in overrides.items() if value is not None)):
            raise ValueError("parent effective task disagrees with its invocation")
        checkpoint = json.loads(original_file(parent_run / "collected.json"))
        if (not isinstance(checkpoint, dict) or set(checkpoint) != {"records", "sha256"}
                or not isinstance(checkpoint["records"], list)
                or digest(checkpoint["records"]) != checkpoint["sha256"]):
            raise ValueError("parent collected-record checkpoint digest mismatch")
        originals = [EvidenceRecord.model_validate(row, strict=True) for row in checkpoint["records"]]
        issues = json.loads(original_file(parent_run / "source_issues.json"))
        if not isinstance(issues, list) or any(not isinstance(issue, dict) for issue in issues):
            raise ValueError("parent source issues must be a list of records")
        source_root = parent_run / "sources"
        state = json.loads(original_file(source_root / STATE_FILE))
        original_file(source_root / RECEIPT_FILE)
        receipt = verify_paged_collection(task, parent_settings, source_root, originals, issues)
        if (parent_settings.sources.pmc_pairing_mode != "single_case"
                or invocation.get("collection_contract") != receipt["implementation"]
                or invocation.get("source_policy_version") != receipt["source_policy_version"]):
            raise ValueError("parent invocation disagrees with its collection contract")
        original_file(Path(state["download_ledger_path"]))
        if not originals or any(r.source != "pmc" or "case_linkage" not in r.metadata for r in originals):
            raise ValueError("collected refinement requires validated PMC single-case records")
        if len(originals) > settings.sources.max_records:
            raise ValueError("fixed source records exceed configured max_records")
        records = []
        for original in originals:
            record = original.model_copy(deep=True)
            # Original collection records precede normalization and model work.
            if any(key.startswith("case_cohort") or key in {"case_phase", "whole_figure_gate"} for key in record.metadata):
                raise ValueError("parent collected checkpoint contains derived quality results")
            image_info = []
            for image in record.images:
                original_file(Path(image.path), expected=image.sha256)
                image_info.append(inspect_image(image.path, image.sha256))
            provenance = _image_provenance(record)
            if provenance is None:
                raise ValueError("parent collection requires original image provenance")
            for item, info in zip(provenance, image_info, strict=True):
                if not Path(item["original_path"]).resolve().is_relative_to(source_root):
                    raise ValueError("original image provenance is outside the parent source directory")
                original_file(Path(item["original_path"]), expected=item["original_sha256"])
                if ((item["conversion"] == "none" and item["original_format"] != info["format"])
                        or (item["conversion"] == "webp_to_png" and info["format"] != "PNG")):
                    raise ValueError("original image provenance format mismatch")
            xml_path = source_root / "documents" / (record.metadata["case_linkage"]["xml_sha256"] + ".xml")
            raw = original_file(xml_path, expected=record.metadata["case_linkage"]["xml_sha256"])
            verify_case_linkage(record, raw)
            if settings.cohort_policy != "off":
                record.metadata["case_cohort_xml"] = {"path": str(xml_path),
                    "sha256": record.metadata["case_linkage"]["xml_sha256"], "use": XML_USE}
            records.append(record)
        if target is not None:
            task = TaskSpec.model_validate(task.model_dump() | {"target_count": target})
        provenance = {
            "mode": "fixed_collected_source_refinement", "automatic_source_discovery": False,
            "new_source_download_bytes": 0, "source_records": len(records),
            "parent_invocation_fingerprint": invocation["fingerprint"],
            "parent_task_sha256": parent_files["task.json"],
            "parent_collected_records_sha256": checkpoint["sha256"],
            "parent_collection_receipt_sha256": receipt["receipt_sha256"],
            "parent_collection_stop_reason": receipt["stop_reason"],
            "parent_collection_downloaded_bytes": receipt["downloaded_bytes"],
            "parent_files_sha256": dict(sorted(parent_files.items())),
            "parent_accepted_samples_reused": False, "parent_model_responses_reused": False,
        }
        collector = _literal_collector(records, task, issues)
        if (root / "collected.json").exists() or (root / "source_issues.json").exists():
            selected, expected_issues = collector(task, settings, root / "sources")
            serialized = [record.model_dump(mode="json") for record in selected]
            if (not (root / "collected.json").is_file() or not (root / "source_issues.json").is_file()
                    or read_json(root / "collected.json") != {"records": serialized, "sha256": digest(serialized)}
                    or read_json(root / "source_issues.json") != expected_issues):
                raise ValueError("child collection checkpoint disagrees with verified parent sources")
        return build(task.description, settings, root, overrides=_task_overrides(task, root, resume),
                     resume=resume, runner=runner, collector=collector,
                     fixed_task=task, input_provenance=provenance,
                     validation_mode="live_fixed_collected_source_refinement" if runner is None else "fixture")
