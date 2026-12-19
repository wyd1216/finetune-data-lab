"""Portable schema-7 source-reference detection, rederived from source evidence.

The complete schema-6 positive parent is carried once, including the full
original table and source inventory. Negative supervision comes from literal
normal labels, never merely from the absence of an annotation file.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from .storage import digest

SPLITS = ("train", "validation", "test")
CARD = """# BTXRD source-reference detection pilot

This package combines source-reference positive localization with explicit
source-normal controls. Answers are compact JSON: {"state":"localized","bbox":[xmin,ymin,xmax,ymax]}
or {"state":"no_target"}. Coordinates use continuous original image boundaries
normalized to 0–1000 integers, with floor minima and ceil maxima. Abstention is
an inference state and is never a training reference.

Positive references are rederived from the complete included schema-6 parent
in positive_reference/. Its original JPEGs and annotation JSON remain unchanged
and are stored once. Source-normal rows require the original table normal class,
all tumor/subtype presence flags zero, no original region, eligible full-source
quality, a singleton original pixel group, and matching original JPEG bytes,
pixels, dimensions and EXIF. Missing regions alone do not establish negatives.

Training inputs contain only an original image without any overlays added by this pipeline and the same detection
instruction. Labels, source text, original coordinates and audit evidence remain
outside model inputs. The target follows the BTXRD tumor/tumor-like source class;
no_target does not mean a healthy patient, no other abnormality, or clinically
confirmed absence of cancer. Source annotations are fallible.

All rows remain in the conservative whole-BTXRD train group. Reliable patient,
examination and lesion identities are unknown; validation and test are empty.
Counts describe engineering delivery, not independent medical accuracy,
clinical specificity or training benefit. Model inference and training are not
performed by this deterministic recipe. Real framework preprocessing requires
its own acceptance report and the validated full-image processor profile.

TRL: load_trl_dataset(package_root). LLaMA-Factory: dataset_dir and media_dir
are package_root, with medical_vqa_train registration. Sources retain CC BY 4.0
attribution and the original dataset URL. Verification needs only this package;
it rechecks the parent, original source table, all source rows and selected JPEGs.
"""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe(root: Path, relative: str) -> Path:
    from .curated_source import _safe_file
    return _safe_file(root, relative)


def _json(path: Path):
    def reject(value):
        raise ValueError("Nonfinite detection package JSON")
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError("Duplicate detection package JSON key")
            out[key] = value
        return out
    return json.loads(path.read_bytes(), parse_constant=reject, object_pairs_hook=pairs)


def _rows(path: Path) -> list[dict]:
    rows = [_json_value(line) for line in path.read_bytes().splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("Detection JSONL requires object rows")
    return rows


def _json_value(raw: bytes):
    # Reuse the same strict decoder without introducing temporary files.
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate detection package JSON key")
            value[key] = item
        return value
    def reject(value):
        raise ValueError("Nonfinite detection package JSON")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def _inventory(root: Path) -> set[str]:
    paths = list(root.rglob("*"))
    if any(path.is_symlink() or not (path.is_file() or path.is_dir()) for path in paths):
        raise ValueError("Detection package permits only regular files/directories, no symlinks")
    return {path.relative_to(root).as_posix() for path in paths if path.is_file()}


def _parent(root: Path) -> tuple[dict, list[dict], list[dict], str]:
    from .export import verify_export
    _inventory(root)
    manifest_path = _safe(root, "manifest.json")
    manifest = _json(manifest_path)
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 6:
        raise ValueError("Detection positive_reference must be a nonrecursive schema-6 localization package")
    verify_export(root)
    return manifest, _rows(_safe(root, "accepted.jsonl")), _rows(_safe(root, "sources.jsonl")), _sha(manifest_path)


def _source_context(parent: Path, source_report: dict) -> tuple[dict, list[dict]]:
    from . import btxrd, btxrd_quality, curated_source
    frozen = parent / "source_metadata"
    manifest_path = _safe(frozen, "source_manifest.json")
    source_manifest = _json(manifest_path)
    entries = curated_source._entries(source_manifest)
    if _sha(manifest_path) != source_report.get("source_manifest_sha256"):
        raise ValueError("Detection full-source manifest differs from positive parent")
    observed = {}
    table_raw = curated_source._verified(frozen, "dataset.xlsx", entries, observed)
    raw_rows = curated_source._verified(frozen, "source_annotations.jsonl", entries, observed)
    if (hashlib.sha256(table_raw).hexdigest() != source_report.get("table_sha256")
            or hashlib.sha256(raw_rows).hexdigest() != source_report.get("source_annotations_sha256")):
        raise ValueError("Detection original table/source rows differ from positive parent")
    originals = curated_source._keyed(curated_source._rows(raw_rows))
    table = btxrd._table_rows(table_raw)
    if len(table) != len(originals):
        raise ValueError("Detection original table/source coverage differs")
    seen = set()
    for number, labels in table:
        source_id = f'figshare:27865398:v1:{labels["image_id"]}'
        if source_id not in originals or source_id in seen:
            raise ValueError("Detection source table has missing/duplicate identities")
        seen.add(source_id)
        curated_source._validate_source_row(originals[source_id], labels, number, entries)
    result = btxrd_quality.evaluate_rows(list(originals.values()))
    if (digest(result["report"]["status_counts"]) != digest(source_report.get("quality_status_counts"))
            or len(originals) != source_report.get("original_records")):
        raise ValueError("Detection full-source quality differs from parent verification")
    return source_manifest, result["decisions"]


def _positive_record(parent_record: dict) -> dict:
    value = copy.deepcopy(parent_record)
    for image in value["images"]:
        image["path"] = "positive_reference/" + image["path"]
    value["metadata"]["localization_annotation"]["path"] = "positive_reference/" + value["metadata"]["localization_annotation"]["path"]
    return value


def _negative_record(root: Path, original: dict, source_manifest: dict, source_report: dict) -> dict:
    from . import curated_source
    from .export import _validate_source_annotations
    from .localization import image_identity
    from .models import EvidenceRecord
    from .quality import inspect_image
    source_ref = {"manifest_sha256": source_report["source_manifest_sha256"],
        "source_annotations_sha256": source_report["source_annotations_sha256"],
        "table_sha256": source_report["table_sha256"], "archive_sha256": source_manifest["source_archive"]["sha256"]}
    index_files = {"report.json": {"sha256": source_report["source_quality_report_sha256"]},
        "records.jsonl": {"sha256": source_report["source_quality_decisions_sha256"]}}
    # Original image IDs are safe source-manifest-bound filenames. Retaining
    # them for negatives lets the original record adapter be reused verbatim.
    path = _safe(root, original["image"]["path"])
    info = inspect_image(path, original["image"]["integrity"]["sha256"])
    if digest(info) != digest(original["image"]["integrity"]):
        raise ValueError("Detection normal JPEG bytes/pixels/dimensions differ from original source")
    identity = image_identity(path, info, original["image_id"])
    if (identity["image_format"] != "JPEG" or identity["exif_orientation"] not in (None, 1)
            or (identity["exif_orientation"] is not None and type(identity["exif_orientation"]) is not int)):
        raise ValueError("Detection normal requires an unchanged unrotated original JPEG")
    record = curated_source._record(original, root, source_manifest, source_ref,
        source_report["source_quality_index_manifest_sha256"], index_files)
    record.split = "train"
    record.images[0].path = original["image"]["path"]
    record.metadata.pop("download_url", None)
    record.metadata["image_integrity"] = [info]
    _validate_source_annotations(record, portable=True, image_info=[info])
    return EvidenceRecord.model_validate(record).model_dump(mode="json")


def _adapter_rows(sample: dict) -> tuple[dict, dict]:
    paths = [image["path"] for image in sample["images"]]
    question, answer = sample["qa"]["question"], sample["qa"]["answer"]
    return ({"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
        "completion": [{"role": "assistant", "content": [{"type": "text", "text": answer}]}], "images": paths},
        {"conversations": [{"from": "human", "value": "<image>" + question}, {"from": "gpt", "value": answer}], "images": paths})


def _audit(sample: dict, record: dict) -> dict:
    return {"schema_version": 1, "sample_id": sample["id"], "evidence_id": record["id"],
        "source_id": record["source_id"], "supervision_kind": "source_detection",
        "reference_state": sample["supervision"]["reference_state"], "supervision": sample["supervision"],
        "qa_sha256": digest(sample["qa"]), "images": sample["images"],
        "table_row": record["metadata"]["table_row"], "source_group": record["group_id"],
        "model_evaluation": "not_run", "independent_medical_validation": "not_run"}


def _rederive(root: Path, metadata: dict) -> tuple[list[dict], list[dict], dict]:
    from . import curated_source, source_detection as core
    from .models import EvidenceRecord
    from .quality import exclude_benchmark_groups
    parent_manifest, parent_samples, parent_records, parent_sha = _parent(root / "positive_reference")
    source_report = metadata.get("source_verification")
    if digest(source_report) != digest(parent_manifest["metadata"]["source_verification"]):
        raise ValueError("Detection source/index verification must match the complete positive parent")
    source_manifest, originals = _source_context(root / "positive_reference", source_report)
    request = metadata.get("execution_request", {})
    positive_target, negative_target, seed = request.get("positive_target"), request.get("negative_target"), request.get("seed")
    if (type(positive_target) is not int or not 0 <= positive_target <= 100000
            or type(negative_target) is not int or not 0 <= negative_target <= 100000
            or not 1 <= positive_target + negative_target <= 100000 or type(seed) is not int):
        raise ValueError("Detection requires bounded positive/negative targets and an integer seed")
    if (digest(metadata.get("detection_contract")) != digest(core.contract()) or metadata.get("supervision_mode") != "source_detection"
            or digest(request.get("contract")) != digest(core.contract()) or digest(request) != metadata.get("config_fingerprint")
            or request.get("positive_manifest_sha256") != parent_sha
            or request.get("source_manifest_sha256") != source_report["source_manifest_sha256"]
            or request.get("quality_index_manifest_sha256") != source_report["source_quality_index_manifest_sha256"]
            or request.get("loader_version") != curated_source.LOADER_VERSION
            or metadata.get("positive_manifest_sha256") != parent_sha
            or metadata.get("absence_audit_manifest_sha256") != request.get("absence_audit_manifest_sha256")
            or not isinstance(request.get("absence_audit_manifest_sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", request["absence_audit_manifest_sha256"])):
        raise ValueError("Detection execution contract/parent/source fingerprint differs")
    # The builder's shared helper binds all new implementation files. Imports
    # stay local so worker processes can use the standard-library-only core.
    from .detection_pipeline import implementation_fingerprint
    if request.get("implementation_sha256") != implementation_fingerprint():
        raise ValueError("Detection execution implementation fingerprint differs")
    benchmark = metadata.get("benchmark_manifest")
    if request.get("benchmark_manifest_sha256") != (digest(benchmark) if benchmark is not None else None):
        raise ValueError("Detection benchmark fingerprint differs")
    if benchmark is not None:
        from .source_isolation import reserved_bytes
        known_bytes = {h.strip().lower() for h in reserved_bytes(benchmark) if isinstance(h, str) and h.strip()}
        known_pixels = {image["pixel_sha256"].strip().lower() for image in benchmark["images"]
                        if isinstance(image.get("pixel_sha256"), str) and image["pixel_sha256"].strip()}
        def _row_overlaps_eval(row):
            image = row.get("image") if isinstance(row, dict) else None
            integrity = image.get("integrity") if isinstance(image, dict) else None
            if not isinstance(integrity, dict):
                return False
            sha_val, pix_val = integrity.get("sha256"), integrity.get("pixel_sha256")
            return ((isinstance(sha_val, str) and sha_val.strip().lower() in known_bytes)
                    or (isinstance(pix_val, str) and pix_val.strip().lower() in known_pixels))
        if any(_row_overlaps_eval(row) for row in originals):
            raise ValueError("Detection complete original source group overlaps evaluation identities")
    chosen = core.select_positive_samples(parent_samples, parent_records, positive_target, seed)
    negative_ids = core.select_negative_source_ids(originals, negative_target, seed)
    parents = {r["id"]: r for r in parent_records}
    originals_by_id = {r["source_id"]: r for r in originals}
    expected_records, expected_samples = [], []
    for sample in chosen:
        record = _positive_record(parents[sample["evidence_id"]])
        expected_records.append(record)
        expected_samples.append(core.make_detection_sample(record, "present", parent_sample=sample, positive_manifest_sha256=parent_sha))
    for source_id in negative_ids:
        record = _negative_record(root, originals_by_id[source_id], source_manifest, source_report)
        expected_records.append(record)
        expected_samples.append(core.make_detection_sample(record, "absent"))
    selection = {"version": core.SELECTION_VERSION, "seed": seed,
        "positive_parent_sample_ids": [sample["id"] for sample in chosen],
        "positive_source_ids": [parents[sample["evidence_id"]]["source_id"] for sample in chosen],
        "negative_source_ids": negative_ids}
    if digest(metadata.get("selection")) != digest(selection):
        raise ValueError("Detection deterministic selection differs from full source/parent rederivation")
    coverage = {"original_records": len(originals),
        "negative_candidate_count": len(core.select_negative_source_ids(originals, len(originals), seed)),
        "positive_parent_available_count": len(parent_samples), "selected_positive_count": len(chosen),
        "selected_negative_count": len(negative_ids), "source_groups": 1 if expected_samples else 0,
        "patient_count": None, "exam_count": None}
    if digest(metadata.get("source_coverage")) != digest(coverage):
        raise ValueError("Detection source coverage differs from full-source selection")
    if benchmark is not None:
        records = [EvidenceRecord.model_validate(row) for row in expected_records]
        for record in records:
            record.images[0].path = str(_safe(root, record.images[0].path))
        _, exclusions = exclude_benchmark_groups(records, benchmark)
        if exclusions:
            raise ValueError("Detection selected source group overlaps evaluation-only benchmark")
    return sorted(expected_records, key=lambda r: r["id"]), sorted(expected_samples, key=lambda s: s["id"]), selection


def export_detection(samples: list[dict], records: list[dict], output: Path, metadata: dict, *, positive_package: Path) -> dict:
    """Stage, independently verify, then atomically publish without replacement."""
    from .export import _json as write_json, _jsonl
    from .fracatlas_benchmark import _publish
    from .localization_export import _registration
    positive_package = Path(positive_package).resolve(strict=True)
    output = Path(output).absolute()
    if any(path.is_symlink() for path in (output, *output.parents)):
        raise ValueError("Detection output path cannot contain symlinks")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Detection output exists; choose a new version")
    if output.resolve().is_relative_to(positive_package):
        raise ValueError("Detection output must be outside the immutable positive parent")
    _parent(positive_package)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".detection-", dir=output.parent))
    try:
        frozen = stage / "positive_reference"
        for relative in sorted(_inventory(positive_package)):
            target = frozen / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_safe(positive_package, relative), target)
        for record in records:
            if record.get("metadata", {}).get("annotation_class") != "normal":
                continue
            if len(record.get("images", [])) != 1:
                raise ValueError("Detection requires one original image")
            original_path = Path(record["images"][0]["path"])
            if any(path.is_symlink() for path in (original_path, *original_path.parents)):
                raise ValueError("Detection original negative image path cannot contain symlinks")
            original_path = original_path.resolve(strict=True)
            if output.resolve().is_relative_to(original_path.parent.parent):
                raise ValueError("Detection output must be separate from original negative images")
            image_id = record["metadata"]["original_labels"]["image_id"]
            if not re.fullmatch(r"IMG[0-9]{6}\.(jpeg|jpg)", image_id):
                raise ValueError("Detection original negative image name is unsafe")
            target = stage / "images" / image_id
            target.parent.mkdir(exist_ok=True)
            if target.exists():
                raise ValueError("Duplicate detection negative image")
            shutil.copyfile(original_path, target)
        expected_records, expected_samples, selection = _rederive(stage, metadata)
        # Caller inputs are part of acceptance, not an authority over the source
        # rederivation. Normalize only transport paths and download URLs.
        actual_records = copy.deepcopy(records)
        expected_by_id = {row["id"]: row for row in expected_records}
        for row in actual_records:
            expected = expected_by_id.get(row.get("id"))
            if expected is None:
                raise ValueError("Detection caller supplied an unselected source")
            if (len(row.get("images", [])) != 1 or set(row["images"][0]) != {"path", "sha256"}
                    or row["images"][0]["sha256"] != expected["images"][0]["sha256"]):
                raise ValueError("Detection caller source image identity differs")
            row["images"][0]["path"] = expected["images"][0]["path"]
            row["metadata"].pop("download_url", None)
            if "localization_annotation" in row["metadata"]:
                row["metadata"]["localization_annotation"]["path"] = expected["metadata"]["localization_annotation"]["path"]
        actual_samples = copy.deepcopy(samples)
        for sample in actual_samples:
            expected = expected_by_id.get(sample.get("evidence_id"))
            if expected is None:
                raise ValueError("Detection caller supplied an unselected sample")
            if (len(sample.get("images", [])) != 1 or set(sample["images"][0]) != {"path", "sha256"}
                    or sample["images"][0]["sha256"] != expected["images"][0]["sha256"]):
                raise ValueError("Detection caller sample image identity differs")
            sample["images"][0]["path"] = expected["images"][0]["path"]
        if (digest(sorted(actual_records, key=lambda r:r["id"])) != digest(expected_records)
                or digest(sorted(actual_samples, key=lambda s:s["id"])) != digest(expected_samples)):
            raise ValueError("Detection caller records/supervision differ from original source rederivation")
        _jsonl(stage / "sources.jsonl", expected_records)
        _jsonl(stage / "accepted.jsonl", expected_samples)
        by_id = {r["id"]: r for r in expected_records}
        _jsonl(stage / "audit.jsonl", [_audit(s, by_id[s["evidence_id"]]) for s in expected_samples])
        write_json(stage / "selection.json", selection)
        for split in SPLITS:
            adapters = [_adapter_rows(s) for s in expected_samples if s["split"] == split]
            _jsonl(stage / "trl" / f"{split}.jsonl", [r[0] for r in adapters])
            _jsonl(stage / "llamafactory" / f"{split}.jsonl", [r[1] for r in adapters])
        write_json(stage / "dataset_info.json", _registration())
        counts = {split: sum(s["split"] == split for s in expected_samples) for split in SPLITS}
        write_json(stage / "report.json", {"metadata": metadata, "counts": counts, "sources": len(expected_records),
            "training_unique_images": len({s["images"][0]["sha256"] for s in expected_samples}),
            "reference_counts": {state: sum(s["supervision"]["reference_state"] == state for s in expected_samples) for state in ("present", "absent")}})
        (stage / "README.md").write_text(CARD, encoding="utf-8")
        manifest = {"schema_version": 7, "status": metadata["status"], "metadata": metadata, "counts": counts,
            "artifacts": {name: _sha(_safe(stage, name)) for name in sorted(_inventory(stage))}}
        write_json(stage / "manifest.json", manifest)
        verify_detection_export(stage)
        _publish(stage, output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def verify_detection_export(output: Path) -> dict:
    """Recompute all supervision and adapters using only this portable package."""
    from .export import load_trl_dataset
    from .localization_export import _registration
    from .source_detection import parse_detection_answer
    output = Path(output).resolve(strict=True)
    actual = _inventory(output)
    manifest = _json(_safe(output, "manifest.json"))
    metadata, artifacts = manifest.get("metadata", {}), manifest.get("artifacts", {})
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 7
            or metadata.get("supervision_mode") != "source_detection" or not isinstance(artifacts, dict)
            or "manifest.json" in artifacts or actual != set(artifacts) | {"manifest.json"}):
        raise ValueError("Detection schema or exact artifact inventory differs")
    for relative, checksum in artifacts.items():
        if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum) or _sha(_safe(output, relative)) != checksum:
            raise ValueError("Detection artifact checksum differs: " + relative)
    expected_records, expected_samples, selection = _rederive(output, metadata)
    parent_files = {"positive_reference/" + name for name in _inventory(output / "positive_reference")}
    expected_files = parent_files | {"manifest.json", "accepted.jsonl", "sources.jsonl", "audit.jsonl", "selection.json",
        "dataset_info.json", "report.json", "README.md"} | {f"{adapter}/{split}.jsonl" for adapter in ("trl", "llamafactory") for split in SPLITS}
    expected_files.update(r["images"][0]["path"] for r in expected_records if r["metadata"]["annotation_class"] == "normal")
    if actual != expected_files:
        raise ValueError("Detection contains unexpected, omitted or duplicate payload assets")
    sources, samples = _rows(_safe(output, "sources.jsonl")), _rows(_safe(output, "accepted.jsonl"))
    if digest(sources) != digest(expected_records) or digest(samples) != digest(expected_samples):
        raise ValueError("Detection sources/supervision differ from parent/original source rederivation")
    if len({s["images"][0]["sha256"] for s in samples}) != len(samples):
        raise ValueError("Detection repeats original image identity")
    pixels = [r["metadata"]["source_quality"]["pixel_group"]["pixel_sha256"] for r in sources]
    if len(set(pixels)) != len(pixels):
        raise ValueError("Detection repeats normalized source pixel identity")
    for sample in samples:
        parse_detection_answer(sample["qa"]["answer"])
        if sample["split"] != "train":
            raise ValueError("Detection cannot invent patient-independent validation/test splits")
    by_id = {r["id"]: r for r in expected_records}
    if (digest(_rows(_safe(output, "audit.jsonl"))) != digest([_audit(s, by_id[s["evidence_id"]]) for s in expected_samples])
            or digest(_json(_safe(output, "selection.json"))) != digest(selection)
            or _json(_safe(output, "dataset_info.json")) != _registration()
            or _safe(output, "README.md").read_text(encoding="utf-8") != CARD):
        raise ValueError("Detection audit, selection, registration or dataset card differs")
    counts = {}
    for split in SPLITS:
        chosen = [sample for sample in samples if sample["split"] == split]
        counts[split] = len(chosen)
        adapters = [_adapter_rows(sample) for sample in chosen]
        if (digest(_rows(_safe(output, f"trl/{split}.jsonl"))) != digest([v[0] for v in adapters])
                or digest(_rows(_safe(output, f"llamafactory/{split}.jsonl"))) != digest([v[1] for v in adapters])):
            raise ValueError("Detection framework answer/image boundary or annotation leakage mismatch")
        if chosen:
            loaded = load_trl_dataset(output, split)
            if len(loaded) != len(chosen):
                raise ValueError("Detection portable loader count differs")
            for row in loaded:
                for image in row["images"]:
                    image.load()
    report = _json(_safe(output, "report.json"))
    reference_counts = {state: sum(s["supervision"]["reference_state"] == state for s in samples) for state in ("present", "absent")}
    expected_report = {"metadata": metadata, "counts": counts, "sources": len(sources),
        "training_unique_images": len(samples), "reference_counts": reference_counts}
    request = metadata["execution_request"]
    target = request["positive_target"] + request["negative_target"]
    expected_status = "complete" if len(samples) == target else "partial"
    # JSON numeric types are part of the receipt. Python equality alone would
    # accept False as 0 or True as 1 after a coherent metadata/report rewrite.
    numeric_metadata = {"target_count": target, "target_positive_count": request["positive_target"],
        "target_negative_count": request["negative_target"], "positive_count": reference_counts["present"],
        "negative_count": reference_counts["absent"], "accepted_count": len(samples), "shortfall": target-len(samples),
        "positive_shortfall": request["positive_target"]-reference_counts["present"],
        "negative_shortfall": request["negative_target"]-reference_counts["absent"],
        "model_calls": 0, "network_requests": 0, "source_groups": 1 if samples else 0, "abstention_training_references": 0}
    if any(type(metadata.get(key)) is not int or metadata[key] != value for key, value in numeric_metadata.items()):
        raise ValueError("Detection metadata count type/value differs from rederived source counts")
    if (digest(report) != digest(expected_report) or counts != manifest.get("counts")
            or metadata.get("target_count") != target or metadata.get("target_positive_count") != request["positive_target"]
            or metadata.get("target_negative_count") != request["negative_target"]
            or metadata.get("positive_count") != reference_counts["present"] or metadata.get("negative_count") != reference_counts["absent"]
            or metadata.get("accepted_count") != len(samples) or metadata.get("shortfall") != target - len(samples)
            or metadata.get("positive_shortfall") != request["positive_target"] - reference_counts["present"]
            or metadata.get("negative_shortfall") != request["negative_target"] - reference_counts["absent"]
            or metadata.get("status") != expected_status or manifest.get("status") != expected_status
            or type(metadata.get("model_calls")) is not int or metadata["model_calls"] != 0
            or metadata.get("network_requests") != 0 or metadata.get("patient_count") is not None
            or metadata.get("exam_count") is not None or metadata.get("source_groups") != (1 if samples else 0)
            or metadata.get("abstention_training_references") != 0
            or metadata.get("independent_medical_validation") != "not_run"
            or metadata.get("framework_preprocessing") != "not_run"
            or metadata.get("downstream_training_utility") != "not_evaluated" or metadata.get("human_reviewed") is not False
            or metadata.get("completion_scope") != "requested source-reference engineering delivery; not clinical validation"):
        raise ValueError("Detection report counts/status/source-reference scope differs")
    return {"valid": True, "schema_version": 7, "status": expected_status, "counts": counts,
        "reference_counts": reference_counts, "audit_verified": True, "supervision_rederived": True,
        "positive_parent_verified": True, "images_loaded": len(samples), "independent_medical_validation": "not_run"}
