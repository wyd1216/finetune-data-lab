"""Portable schema 6 packages, independently rederived from original geometry."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .models import EvidenceRecord
from .storage import digest

SPLITS = ("train", "validation", "test")


def _adapter_rows(sample):
    paths = [image.path for image in sample.images]
    trl = {"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": sample.qa.question}]}],
           "completion": [{"role": "assistant", "content": [{"type": "text", "text": sample.qa.answer}]}], "images": paths}
    lf = {"conversations": [{"from": "human", "value": "<image>" + sample.qa.question},
                            {"from": "gpt", "value": sample.qa.answer}], "images": paths}
    return trl, lf


def _registration():
    return {f"medical_vqa_{split}": {"file_name": f"llamafactory/{split}.jsonl", "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
            "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}
            for split in SPLITS}


def _audit(sample, record):
    return {"schema_version": 1, "sample_id": sample.id, "evidence_id": record.id,
            "source_id": record.source_id, "supervision_kind": "source_localization",
            "supervision": sample.supervision, "qa_sha256": digest(sample.qa.model_dump(mode="json")),
            "image_sha256": [image.sha256 for image in sample.images],
            "original_annotation_sha256": record.metadata["localization_annotation"]["sha256"],
            "source_quality_index_manifest_sha256": record.metadata["source_quality_index_manifest_sha256"],
            "table_row": record.metadata["table_row"], "model_evaluation": "not_run",
            "independent_medical_validation": "not_run"}


def export_localization(samples, records, output: Path, metadata: dict, raw_annotations: dict,
                        *, source: Path, quality_decisions: list[dict]) -> dict:
    from .export import _json, _jsonl, _sha
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Localization output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".localization-", dir=output.parent))
    try:
        by_id, portable, copied_samples = {}, [], []
        for original in sorted(records, key=lambda r: r.id):
            record = original.model_copy(deep=True)
            for image in record.images:
                relative = f"images/{image.sha256}.jpeg"
                target = stage / relative
                target.parent.mkdir(exist_ok=True)
                if hashlib.sha256(Path(image.path).read_bytes()).hexdigest() != image.sha256:
                    raise ValueError("Original image changed before portable export")
                shutil.copyfile(image.path, target)
                image.path = relative
            record.metadata.pop("download_url", None)
            annotation = record.metadata["localization_annotation"]
            raw = raw_annotations[annotation["sha256"]]
            if hashlib.sha256(raw).hexdigest() != annotation["sha256"]:
                raise ValueError("Original annotation bytes differ from source reference")
            path = stage / annotation["path"]
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(raw)
            portable.append(record)
            by_id[record.id] = record
        for original in sorted(samples, key=lambda s: s.id):
            sample = original.model_copy(deep=True)
            sample.images = copy.deepcopy(by_id[sample.evidence_id].images)
            copied_samples.append(sample)
        frozen = stage / "source_metadata"
        frozen.mkdir()
        for name in ("source_manifest.json", "dataset.xlsx", "source_annotations.jsonl"):
            shutil.copyfile(source / name, frozen / name)
        _jsonl(stage / "localization_quality.jsonl", quality_decisions)
        _jsonl(stage / "sources.jsonl", [r.model_dump(mode="json") for r in portable])
        _jsonl(stage / "accepted.jsonl", [s.model_dump(mode="json") for s in copied_samples])
        _jsonl(stage / "audit.jsonl", [_audit(s, by_id[s.evidence_id]) for s in copied_samples])
        for split in SPLITS:
            values = [_adapter_rows(s) for s in copied_samples if s.split == split]
            _jsonl(stage / "trl" / f"{split}.jsonl", [r[0] for r in values])
            _jsonl(stage / "llamafactory" / f"{split}.jsonl", [r[1] for r in values])
        _json(stage / "dataset_info.json", _registration())
        counts = {split: sum(s.split == split for s in copied_samples) for split in SPLITS}
        _json(stage / "report.json", {"metadata": metadata, "counts": counts,
             "sources": len(portable), "training_unique_images": len({s.images[0].sha256 for s in copied_samples})})
        (stage / "README.md").write_text(
            "# BTXRD source-reference localization pilot\n\n"
            f"{len(copied_samples)} original X-ray images; one source rectangle per training row. "
            "The answer is [xmin,ymin,xmax,ymax] in integer 0–1000 coordinates. Minima use floor and maxima use ceil. "
            "Image bytes and dimensions are unchanged. The accompanying original polygon checks pairing/geometry only; "
            "it is not a second instance or an independent medical validation.\n\n"
            "Training inputs contain only the image and fixed localization instruction. Original diagnosis fields and "
            "all annotation coordinates remain on the audit side; no pathology diagnosis is generated as an answer. "
            "BTXRD original reference labels are fallible and remain CC BY 4.0; original citation and source URL are in sources.jsonl.\n\n"
            "All records share the conservative original dataset group and train split. Patient and examination identity "
            "are unknown; validation and test splits are empty. Completion describes engineering sample delivery only. "
            "No visual model evaluation, independent medical validation, or downstream training benefit is claimed. "
            "Framework preprocessing must be verified separately.\n\n"
            "TRL: load_trl_dataset(package_root). LLaMA-Factory: dataset_dir and media_dir = package_root; "
            "dataset registration medical_vqa_train. Original annotation JSON and source table/manifest are included "
            "so verification rederives coordinates and pairing rather than trusting receipt hashes.\n", encoding="utf-8")
        manifest = {"schema_version": 6, "status": metadata["status"], "metadata": metadata, "counts": counts,
                    "artifacts": {p.relative_to(stage).as_posix(): _sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}}
        _json(stage / "manifest.json", manifest)
        verify_localization_export(stage)
        # RunLock protects the destination from concurrent builders.
        if output.exists():
            raise ValueError("Localization destination appeared during export")
        os.rename(stage, output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify_localization_export(output: Path) -> dict:
    from . import btxrd, btxrd_quality, curated_source
    from .export import _contained, _read_jsonl, _sha, _validate_source_annotations, load_trl_dataset
    from .localization import SourceLocalizationSample, contract, image_identity, literal_labels, make_sample
    from .localization_geometry import audit_annotation_geometry, derive_localization
    from .quality import inspect_image, exclude_benchmark_groups

    output = Path(output).resolve(strict=True)
    manifest = json.loads((output / "manifest.json").read_text())
    meta, artifacts = manifest.get("metadata", {}), manifest.get("artifacts", {})
    if (manifest.get("schema_version") != 6 or meta.get("supervision_mode") != "source_localization"
            or meta.get("localization_contract") != contract()):
        raise ValueError("Localization schema and versioned geometry contract disagree")
    if not isinstance(artifacts, dict) or "manifest.json" in artifacts:
        raise ValueError("Invalid localization artifact manifest")
    actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file() or p.is_symlink()}
    if actual != set(artifacts) | {"manifest.json"}:
        raise ValueError("Localization artifact inventory differs from manifest")
    for relative, checksum in artifacts.items():
        path = _contained(output, relative)
        if not path.is_file() or _sha(path) != checksum:
            raise ValueError("Localization artifact checksum mismatch: " + relative)
    frozen = output / "source_metadata"
    source_manifest = json.loads((frozen / "source_manifest.json").read_text())
    entries = curated_source._entries(source_manifest)
    source_report = meta.get("source_verification", {})
    request = meta.get("execution_request", {})
    if (digest(request) != meta.get("config_fingerprint") or request.get("contract") != contract()
            or request.get("target_count") != meta.get("target_count")
            or request.get("source_manifest_sha256") != source_report.get("source_manifest_sha256")
            or request.get("quality_index_manifest_sha256") != source_report.get("source_quality_index_manifest_sha256")
            or request.get("benchmark_manifest_sha256") != (digest(meta["benchmark_manifest"]) if meta.get("benchmark_manifest") is not None else None)):
        raise ValueError("Localization execution fingerprint differs from contract/source/benchmark")
    if _sha(frozen / "source_manifest.json") != source_report.get("source_manifest_sha256"):
        raise ValueError("Portable original source manifest identity mismatch")
    observed = {}
    table_raw = curated_source._verified(frozen, "dataset.xlsx", entries, observed)
    original_raw = curated_source._verified(frozen, "source_annotations.jsonl", entries, observed)
    if (hashlib.sha256(table_raw).hexdigest() != source_report.get("table_sha256") or
            hashlib.sha256(original_raw).hexdigest() != source_report.get("source_annotations_sha256")):
        raise ValueError("Portable source XLSX/annotation identity differs from verified source")
    originals = curated_source._keyed(curated_source._rows(original_raw))
    baseline_quality = {row["source_id"]:row["source_quality"] for row in
                        btxrd_quality.evaluate_rows(list(originals.values()))["decisions"]}
    # Rebuild duplicate membership from immutable original pixel identities,
    # rather than trusting an editable eligible receipt with an empty alias list.
    pixel_members = {}
    for row in originals.values():
        image = row.get("image") if isinstance(row, dict) else None
        integrity = image.get("integrity") if isinstance(image, dict) else None
        pixel = integrity.get("pixel_sha256") if isinstance(integrity, dict) else None
        if isinstance(pixel, str) and pixel:
            pixel_members.setdefault(pixel, []).append(row["source_id"])
    table = btxrd._table_rows(table_raw)
    if len(table) != len(originals):
        raise ValueError("Portable source table/annotation coverage mismatch")
    for number, labels in table:
        key = f'figshare:27865398:v1:{labels["image_id"]}'
        if key not in originals:
            raise ValueError("Missing portable source table row")
        curated_source._validate_source_row(originals[key], labels, number, entries)
    sources = [EvidenceRecord.model_validate(row) for row in _read_jsonl(output / "sources.jsonl")]
    samples = [SourceLocalizationSample.model_validate(row) for row in _read_jsonl(output / "accepted.jsonl")]
    if len({r.id for r in sources}) != len(sources) or len({s.id for s in samples}) != len(samples):
        raise ValueError("Duplicate localization source/sample identity")
    by_id = {r.id: r for r in sources}
    if len(sources) != len(samples) or {s.evidence_id for s in samples} != set(by_id):
        raise ValueError("Localization requires one sample per original source image")
    if len({s.images[0].sha256 for s in samples}) != len(samples):
        raise ValueError("Repeated localization image identity")
    if len({r.metadata["source_quality"]["pixel_group"]["pixel_sha256"] for r in sources}) != len(sources):
        raise ValueError("Repeated normalized localization image identity")
    expected_samples, expected_geometry_audits = [], {}
    for record in sources:
        original = originals.get(record.source_id)
        if (original is None or record.group_id != btxrd.GROUP_ID or record.patient_id is not None
                or record.split != "train" or len(record.images) != 1
                or record.id != "btxrd-" + hashlib.sha256(record.source_id.encode()).hexdigest()[:24]):
            raise ValueError("Invalid conservative localization source provenance")
        if len(pixel_members[original["image"]["integrity"]["pixel_sha256"]]) != 1:
            raise ValueError("Localization pilot excludes every original duplicate-image group")
        image = record.images[0]
        info = inspect_image(_contained(output, image.path), image.sha256)
        if (record.metadata.get("original_labels") != original["original_labels"]
                or record.metadata.get("table_row") != original["table_row"]
                or record.metadata.get("table_sha256") != source_report["table_sha256"]
                or record.metadata.get("annotation_class") != original["source_class"]
                or record.metadata.get("source_corpus_manifest_sha256") != source_report["source_manifest_sha256"]
                or record.metadata.get("source_annotations_sha256") != source_report["source_annotations_sha256"]
                or record.metadata.get("source_quality_index_manifest_sha256") != source_report["source_quality_index_manifest_sha256"]
                or record.metadata.get("source_quality_report_sha256") != source_report["source_quality_report_sha256"]
                or record.metadata.get("source_quality_decisions_sha256") != source_report["source_quality_decisions_sha256"]
                or record.metadata.get("archive_sha256") != source_manifest["source_archive"]["sha256"]
                or record.metadata.get("archive_md5") != source_manifest["source_archive"]["md5"]
                or record.metadata.get("image_integrity") != [info]
                or original["image"]["integrity"] != info):
            raise ValueError("Localization table/image/source row pairing differs from original")
        _validate_source_annotations(record, portable=True, image_info=[info])
        if (baseline_quality[record.source_id]["status"] != "eligible" or
                digest(record.metadata["source_quality"]) != digest(baseline_quality[record.source_id])):
            raise ValueError("Localization source eligibility differs from full original cohort gate")
        if record.metadata["source_quality"]["duplicate_source_ids"]:
            raise ValueError("Localization pilot excludes every original duplicate-image group")
        annotation = record.metadata.get("localization_annotation", {})
        raw_path = _contained(output, annotation.get("path", ""))
        annotation_sha = _sha(raw_path)
        original_region = original.get("region_annotation", {})
        if (annotation_sha != annotation.get("sha256") or annotation_sha != original_region.get("sha256")
                or annotation.get("path") != f"annotations/{annotation_sha}.json"
                or annotation.get("original_image_id") != original["image_id"]
                or annotation.get("literal_source_labels") != literal_labels(record)):
            raise ValueError("Localization original annotation/source pairing mismatch")
        identity = image_identity(_contained(output, image.path), info, original["image_id"])
        if annotation.get("image_identity") != identity:
            raise ValueError("Localization delivered image differs from original coordinate identity")
        receipt = derive_localization(json.loads(raw_path.read_bytes()), info["width"], info["height"],
                       literal_labels(record), image_identity=identity, annotation_sha256=annotation_sha)
        expected_geometry_audits[record.source_id] = audit_annotation_geometry(json.loads(raw_path.read_bytes()),
            info["width"], info["height"], literal_labels(record), image_identity=identity, annotation_sha256=annotation_sha)
        expected_samples.append(make_sample(record, receipt, annotation_sha))
    expected = {s.id: s for s in expected_samples}
    if {s.id for s in samples} != set(expected):
        raise ValueError("Localization sample identity does not match rederived original geometry")
    for sample in samples:
        if (sample.supervision.get("geometry_receipt_sha256") != digest(sample.supervision.get("geometry_receipt"))
                or digest(sample.model_dump(mode="json")) != digest(expected[sample.id].model_dump(mode="json"))):
            raise ValueError("Localization answer or receipt differs from original annotation geometry")
    audit = [_audit(s, by_id[s.evidence_id]) for s in sorted(samples, key=lambda s:s.id)]
    if digest(_read_jsonl(output / "audit.jsonl")) != digest(audit):
        raise ValueError("Localization audit differs from rederived evidence")
    benchmark = meta.get("benchmark_manifest")
    if benchmark is not None:
        # The exclusion helper inspects file bytes. Portable source locators
        # must resolve against this package, never the caller's working dir.
        benchmark_sources = [record.model_copy(deep=True) for record in sources]
        for record in benchmark_sources:
            for image in record.images:
                image.path = str(_contained(output, image.path))
        from .source_isolation import reserved_bytes
        _, exclusions = exclude_benchmark_groups(benchmark_sources, benchmark)
        protected = {h.strip().lower() for h in reserved_bytes(benchmark) if isinstance(h, str) and h.strip()}
        known_pixels = {v["pixel_sha256"].strip().lower() for v in benchmark["images"]
                        if isinstance(v.get("pixel_sha256"), str) and v["pixel_sha256"].strip()}
        def _row_overlaps_eval(row):
            image = row.get("image") if isinstance(row, dict) else None
            integrity = image.get("integrity") if isinstance(image, dict) else None
            if not isinstance(integrity, dict):
                return False
            sha_val, pix_val = integrity.get("sha256"), integrity.get("pixel_sha256")
            return ((isinstance(sha_val, str) and sha_val.strip().lower() in protected)
                    or (isinstance(pix_val, str) and pix_val.strip().lower() in known_pixels))
        if exclusions or (samples and any(_row_overlaps_eval(r) for r in originals.values())):
            raise ValueError("Localization source group overlaps evaluation identities")
    decisions = _read_jsonl(output / "localization_quality.jsonl")
    decision_map = curated_source._keyed(decisions)
    if set(decision_map) != set(originals):
        raise ValueError("Localization quality decisions must cover full original source")
    selected_sources = {r.source_id for r in sources}
    if {key for key, value in decision_map.items() if value.get("selected") is True} != selected_sources:
        raise ValueError("Localization selection audit differs from package")
    for source_id, expected_audit in expected_geometry_audits.items():
        decision = decision_map[source_id]
        if (decision.get("quality_status") != "eligible" or decision.get("localization_status") != "eligible"
                or decision.get("reasons") != [] or decision.get("single_box_recipe_rejection") is not None
                or digest(decision.get("geometry_audit")) != digest(expected_audit)):
            raise ValueError("Selected localization quality audit differs from original geometry")
    selection = meta.get("source_coverage", {})
    if (selection.get("original_source_records") != len(originals)
            or selection.get("selected_count") != len(samples)
            or set(selection.get("selected_source_ids", [])) != selected_sources
            or selection.get("seed") != request.get("seed")
            or selection.get("localization_eligible") != sum(row.get("localization_status") == "eligible" for row in decisions)):
        raise ValueError("Localization source coverage differs from complete quality decisions")
    if json.loads((output / "dataset_info.json").read_text()) != _registration():
        raise ValueError("Localization LLaMA-Factory registration mismatch")
    counts = {}
    for split in SPLITS:
        rows = sorted((s for s in samples if s.split == split), key=lambda s:s.id)
        counts[split] = len(rows)
        adapters = [_adapter_rows(s) for s in rows]
        if (_read_jsonl(output / "trl" / f"{split}.jsonl") != [r[0] for r in adapters]
                or _read_jsonl(output / "llamafactory" / f"{split}.jsonl") != [r[1] for r in adapters]):
            raise ValueError("Localization framework answer/image boundary mismatch")
        if rows:
            loaded = load_trl_dataset(output, split)
            if len(loaded) != len(rows):
                raise ValueError("Localization loader count mismatch")
            for row in loaded:
                for image in row["images"]:
                    image.load()
    report = json.loads((output / "report.json").read_text())
    target = meta.get("target_count")
    if (type(target) is not int or target < 1 or meta.get("accepted_count") != len(samples)
            or meta.get("shortfall") != max(0, target-len(samples))
            or counts != manifest.get("counts") or report.get("counts") != counts
            or report.get("metadata") != meta or report.get("sources") != len(sources)
            or report.get("training_unique_images") != len(samples)
            or manifest.get("status") != meta.get("status")
            or meta.get("status") != ("complete" if len(samples) >= target and samples else "partial")):
        raise ValueError("Localization report status/count mismatch")
    return {"valid": True, "status": manifest["status"], "counts": counts, "schema_version": 6,
            "audit_verified": True, "geometry_rederived": True, "images_loaded": len(samples),
            "independent_medical_validation": "not_run"}
