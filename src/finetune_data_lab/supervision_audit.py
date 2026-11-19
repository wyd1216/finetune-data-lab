"""Metadata-only audit of existing source-defined BTXRD supervision.

Image identities are inherited from the immutable full-source image audit. This
module does not reread image content, decode pixels, create SFT, or infer clinical
absence from missing annotation. Selected-image verification remains necessary
before any future training delivery.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

from . import btxrd, btxrd_quality, curated_source
from .fracatlas_benchmark import _publish
from .quality import PIXEL_DIGEST_VERSION


VERSION = "btxrd-supervision-feasibility-audit-1"
INDEX_FILES = {"records.jsonl", "eligible.jsonl", "quarantine.jsonl", "duplicates.jsonl", "duplicate_groups.jsonl", "report.json"}
OUTPUT_FILES = {"bindings.json", "summary.json", "decisions.jsonl", "absence_candidates.jsonl"}
LABEL_SCOPE = "BTXRD source-defined tumor/tumor-like image class; not every bone abnormality or absence of cancer in a patient"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _encoded(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return _sha(_encoded(value))


def _json(raw: bytes) -> Any:
    def no_constant(value):
        raise ValueError("Nonfinite supervision audit JSON")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate supervision audit JSON field")
            result[key] = value
        return result
    return json.loads(raw, parse_constant=no_constant, object_pairs_hook=unique)


def _rows(raw: bytes) -> list[dict]:
    result = [_json(line) for line in raw.splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in result):
        raise ValueError("Expected object supervision records")
    return result


def _without_symlinks(path: Path) -> Path:
    path = Path(path).absolute()
    for current in (path, *path.parents):
        if current.is_symlink():
            raise ValueError("Supervision audit paths must not contain symlinks")
    return path.resolve()


def _contract() -> dict:
    return {
        "version": VERSION, "label_scope": LABEL_SCOPE,
        "absence_rule": "explicit source normal class and zero tumor/benign/malignant/subtype flags; current full-source eligible gate; entire recorded pixel group singleton; no region annotation",
        "presence_rule": "explicit original tumor class; missing region never changes it to absent; no bbox derived",
        "abstention_rule": "no source-grounded should-abstain labels are available",
        "pixel_identity_scope": "prior manifest/index-recorded byte and pixel identities; no current image-content reread or decoding",
        "grouping": "one original BTXRD source group; patient/examination unknown; train-only recommendation without creating splits",
        "implementation_sha256": {name: _sha(Path(module.__file__).read_bytes()) for name, module in (
            ("supervision_audit", __import__(__name__, fromlist=["__file__"])),
            ("curated_source", curated_source), ("source_table", btxrd), ("quality_gate", btxrd_quality))},
    }


def _snapshot_unchanged(observed: dict) -> None:
    if any(curated_source._stat(path) != value for path, value in observed.items()):
        raise ValueError("Frozen supervision inputs changed during audit")


def _derive(index: Path, output: Path) -> tuple[dict, dict, list[dict], list[dict], dict, Path]:
    index = _without_symlinks(index)
    if not index.is_dir():
        raise ValueError("Supervision audit index must be an existing directory")
    observed: dict = {}
    manifest_raw = curated_source._read(curated_source._safe_file(index, "manifest.json"), observed)
    manifest = _json(manifest_raw)
    if (manifest.get("index_version") != "btxrd-quality-index-1"
            or manifest.get("producer", {}).get("quality_gate_version") != btxrd_quality.QUALITY_GATE_VERSION
            or manifest.get("producer", {}).get("pixel_digest_version") != PIXEL_DIGEST_VERSION):
        raise ValueError("Unsupported source quality index/gate/pixel version")
    entries = curated_source._entries(manifest, expected=INDEX_FILES)
    actual = {p.relative_to(index).as_posix() for p in index.rglob("*") if p.is_file() or p.is_symlink()}
    if actual != INDEX_FILES | {"manifest.json"} or any(p.is_symlink() for p in index.rglob("*")):
        raise ValueError("Quality index inventory differs from frozen manifest")
    data = {name: curated_source._verified(index, name, entries, observed) for name in sorted(entries)}
    source_ref = manifest.get("source_corpus")
    if not isinstance(source_ref, dict):
        raise ValueError("Missing original source binding")
    locator = source_ref.get("path")
    if (not isinstance(locator, str) or not locator or Path(locator).is_absolute() or "\\" in locator
            or "\x00" in locator or source_ref.get("manifest") != "source_manifest.json"):
        raise ValueError("Invalid original source locator")
    source = _without_symlinks(index / locator)
    if not source.is_dir() or source == index:
        raise ValueError("Invalid original source directory")
    if any(output.is_relative_to(parent) or parent.is_relative_to(output) for parent in (source, index)):
        raise ValueError("Supervision output must be outside and separate from immutable source/index inputs")
    source_raw = curated_source._read(curated_source._safe_file(source, "source_manifest.json"), observed)
    if _sha(source_raw) != source_ref.get("manifest_sha256"):
        raise ValueError("Original source manifest binding mismatch")
    source_manifest = _json(source_raw)
    source_files = curated_source._entries(source_manifest)
    original_raw = curated_source._verified(source, "source_annotations.jsonl", source_files, observed)
    table_raw = curated_source._verified(source, "dataset.xlsx", source_files, observed)
    if (source_ref.get("source_annotations_sha256") != _sha(original_raw)
            or source_ref.get("table_sha256") != _sha(table_raw)
            or source_ref.get("archive_sha256") != source_manifest.get("source_archive", {}).get("sha256")):
        raise ValueError("Original source annotation/table/archive binding mismatch")
    originals = curated_source._keyed(_rows(original_raw))
    table = btxrd._table_rows(table_raw)
    if len(table) != len(originals):
        raise ValueError("Source rows must cover every original XLSX row")
    seen = set()
    for number, labels in table:
        key = f'figshare:27865398:v1:{labels["image_id"]}'
        if key not in originals or key in seen:
            raise ValueError("Original table/source identity coverage mismatch")
        seen.add(key)
        curated_source._validate_source_row(originals[key], labels, number, source_files)
        if _digest(originals[key]["original_labels"]) != _digest(labels):
            raise ValueError("Original label types differ from XLSX")
    quality_rows = curated_source._keyed(_rows(data["records.jsonl"]))
    if set(quality_rows) != set(originals):
        raise ValueError("Quality index must retain every original source row")
    checked, region_results, region_paths = [], {}, set()
    for key, row in quality_rows.items():
        original = originals[key]
        if (set(row) != set(original) | {"source_quality", "source_verification"}
                or _digest({k: row[k] for k in original}) != _digest(original)):
            raise ValueError("Quality index altered original source values")
        verification = row["source_verification"]
        if (not isinstance(verification, dict) or verification.get("table_labels_verified") is not True
                or not isinstance(verification.get("issues"), list)
                or any(not isinstance(issue, str) for issue in verification["issues"])):
            raise ValueError("Invalid source verification receipt")
        info = verification.get("image_integrity")
        if info is not None:
            prior = (original.get("image") or {}).get("integrity") or {}
            # Preparation keeps only byte identities for rejected formats. The
            # older curation receipt can additionally contain decoded PNG
            # metadata before rejecting that format. Retain that quarantine,
            # while requiring every identity actually recorded by preparation.
            format_rejected = any(issue.startswith("Image decode/format check failed:")
                                  for issue in verification["issues"])
            if (not isinstance(info, dict)
                    or any(k not in info or _digest(value) != _digest(info[k]) for k, value in prior.items())
                    or (_digest(info) != _digest(prior)
                        and not (format_rejected and (original.get("image") or {}).get("valid") is False))):
                raise ValueError("Original recorded image identities differ from frozen verification")
        region = original.get("region_annotation")
        region_issues = []
        if region is not None:
            region_paths.add(region["path"])
            region_raw = curated_source._verified(source, region["path"], source_files, observed)
            try:
                annotation = _json(region_raw)
                if (info is None or not isinstance(annotation, dict)
                        or annotation.get("imagePath") != original["image_id"]
                        or annotation.get("imageWidth") != info["width"] or annotation.get("imageHeight") != info["height"]
                        or not isinstance(annotation.get("shapes"), list)):
                    region_issues.append("Region annotation imagePath/dimensions/structure mismatch")
            except (ValueError, TypeError, AttributeError):
                region_issues.append("Region annotation JSON is invalid")
        elif original["original_labels"].get("tumor") == "1":
            region_issues.append("Original tumor row is missing its region annotation")
        frozen_region_issues = [issue for issue in verification["issues"] if issue.startswith("Region annotation ") or issue == "Original tumor row is missing its region annotation"]
        if frozen_region_issues != region_issues:
            raise ValueError("Original region contents disagree with frozen source verification")
        region_results[key] = {"present": region is not None, "sha256": region.get("sha256") if region else None,
                               "metadata_pairing_issues": region_issues}
        candidate = copy.deepcopy(original)
        if verification["issues"]:
            candidate["validation_status"] = "quarantined"
            candidate["validation_errors"] = [*original.get("validation_errors", []), *verification["issues"]]
            if any(issue.startswith("Image decode/format check failed:") for issue in verification["issues"]) and candidate.get("image"):
                candidate["image"]["valid"] = False
        if row["source_quality"].get("gate_version") != btxrd_quality.QUALITY_GATE_VERSION:
            raise ValueError("Unsupported source row quality version")
        checked.append(candidate)
    all_manifest_regions = {name for name in source_files if name.startswith("annotations/") and name.endswith(".json")}
    actual_regions = {p.relative_to(source).as_posix() for p in (source / "annotations").rglob("*") if p.is_file() or p.is_symlink()}
    if region_paths != all_manifest_regions or actual_regions != all_manifest_regions:
        raise ValueError("All original region JSON must be referenced, listed and present exactly once")
    # No image-content read: require safe regular paths and preserve declared
    # byte/pixel identities. The quality gate below uses their frozen identities.
    for original in originals.values():
        image = original.get("image")
        if image:
            curated_source._safe_file(source, image["path"])
    recomputed = btxrd_quality.evaluate_rows(checked)
    for row in recomputed["decisions"]:
        if _digest(row["source_quality"]) != _digest(quality_rows[row["source_id"]]["source_quality"]):
            raise ValueError("Quality decision differs from full-source gate recomputation")
    if _digest(_rows(data["duplicate_groups.jsonl"])) != _digest(recomputed["duplicate_groups"]):
        raise ValueError("Original duplicate-group report differs from full source cohort")
    report = _json(data["report.json"])
    if _digest(report.get("source_corpus")) != _digest(source_ref):
        raise ValueError("Quality report source binding mismatch")
    for key, value in recomputed["report"].items():
        if key != "limitations" and _digest(report.get(key)) != _digest(value):
            raise ValueError("Quality report differs from recomputed source gate: " + key)
    for status, name in (("eligible", "eligible.jsonl"), ("quarantined", "quarantine.jsonl"), ("duplicate", "duplicates.jsonl")):
        partition = curated_source._keyed(_rows(data[name]))
        expected = {k: r for k, r in quality_rows.items() if r["source_quality"]["status"] == status}
        if _digest(partition) != _digest(expected):
            raise ValueError("Quality partition membership/content mismatch: " + name)
    pixel_members = defaultdict(list)
    for key, original in originals.items():
        pixel = ((original.get("image") or {}).get("integrity") or {}).get("pixel_sha256")
        if isinstance(pixel, str) and re.fullmatch("[a-f0-9]{64}", pixel):
            pixel_members[pixel].append(key)
    source_sha, quality_sha = _sha(source_raw), _sha(manifest_raw)
    decisions = []
    for key, original in sorted(originals.items()):
        labels, quality_row = original["original_labels"], quality_rows[key]
        gate, region = quality_row["source_quality"], region_results[key]
        info = (original.get("image") or {}).get("integrity") or {}
        pixel = info.get("pixel_sha256")
        explicit_absent = (original.get("source_class") == "normal"
            and all(labels.get(f) == "0" for f in ("tumor", "benign", "malignant", *btxrd.DIAGNOSES)))
        explicit_present = original.get("source_class") in {"benign", "malignant"} and labels.get("tumor") == "1"
        presence = "absent" if explicit_absent else "present" if explicit_present else "unresolved"
        reasons = []
        if not explicit_absent:
            reasons.append("not_explicit_source_normal")
        if gate["status"] != "eligible":
            reasons.append("source_quality_" + gate["status"])
        if not pixel or len(pixel_members.get(pixel, [])) != 1:
            reasons.append("not_singleton_source_pixel_group")
        if region["present"]:
            reasons.append("region_annotation_present_not_compatible_with_absence_candidate")
        if quality_row["source_verification"]["issues"]:
            reasons.append("original_source_verification_issues")
        eligible = not reasons
        decisions.append({
            "id": "btxrd-supervision-" + _digest({"source_id": key, "source_manifest_sha256": source_sha, "quality_index_manifest_sha256": quality_sha}),
            "source_id": key, "image_id": original["image_id"], "table_row": original["table_row"],
            "original_presence_flags": {f: labels.get(f) for f in ("tumor", "benign", "malignant", *btxrd.DIAGNOSES)},
            "source_class": original.get("source_class"), "source_presence": presence,
            "candidate_eligible": eligible, "reasons": reasons,
            "quality_status": gate["status"], "quality_reasons": copy.deepcopy(gate["reasons"]),
            "recorded_image_sha256": info.get("sha256"), "recorded_pixel_sha256": pixel,
            "image_sha256": info.get("sha256"), "pixel_sha256": pixel,
            "pixel_group_source_ids": sorted(pixel_members.get(pixel, [])),
            "region_annotation_present": region["present"], "region_sha256": region["sha256"],
            "region_metadata_pairing_issues": region["metadata_pairing_issues"],
            "source_manifest_sha256": source_sha, "quality_index_manifest_sha256": quality_sha,
            "source_group": btxrd.GROUP_ID, "patient_id": None, "exam_id": None,
            "source_split": None, "recommended_use": "train_only_after_new_contract_validation",
            "label_scope": LABEL_SCOPE, "abstention_ground_truth_available": False,
            "training_sample_created": False, "bbox_derived": False,
        })
    candidates = [row for row in decisions if row["candidate_eligible"]]
    normal = [row for row in decisions if row["source_class"] == "normal"]
    normal_eligible = [row for row in normal if row["quality_status"] == "eligible"]
    summary = {
        "version": VERSION, "status": "supervision_feasibility_audited", "label_scope": LABEL_SCOPE,
        "original_source_records": len(originals), "explicit_source_normal": len(normal),
        "source_presence_counts": dict(Counter(row["source_presence"] for row in decisions)),
        "quality_status_counts": recomputed["report"]["status_counts"],
        "normal_quality_status_counts": dict(Counter(row["quality_status"] for row in normal)),
        "normal_eligible": len(normal_eligible),
        "normal_eligible_duplicate_representatives": sum(len(row["pixel_group_source_ids"]) > 1 for row in normal_eligible),
        "absence_candidates": len(candidates), "absence_unique_pixel_candidates": len({row["pixel_sha256"] for row in candidates}),
        "all_region_json_verified": len(region_paths), "normal_with_region_annotation": sum(row["region_annotation_present"] for row in normal),
        "abstention_ground_truth": 0, "patient_count": None, "exam_count": None, "source_groups": 1,
        "source_splits_created": False, "recommended_training_isolation": "whole BTXRD source group, train only",
        "new_sft_samples": 0, "network_requests": 0, "model_calls": 0, "images_decoded": 0,
        "image_bytes_reread": 0, "images_copied": 0, "training_started": False,
        "source_manifest_sha256": source_sha, "quality_index_manifest_sha256": quality_sha,
        "decisions_sha256": _digest(decisions), "absence_candidates_sha256": _digest(candidates),
        "gaps": ["New explicit absence/localization output contract and selected-image/framework validation remain unimplemented.",
                 "Independent task-matched negative/abstention references are unavailable; source labels are not independent medical truth.",
                 "Reliable BTXRD patient/examination mapping and patient-independent evaluation are unavailable."],
        "interpretation": ["Absence derives from explicit normal-class source fields; lack of region annotation is only a consistency check.",
                           "Source positive classes remain present even if region annotation is missing or invalid; no bbox is generated.",
                           "Source normal is not absence of every bone abnormality or proof that a patient has no cancer.",
                           "AI abstention and image/annotation failure are not negative labels or should-abstain ground truth.",
                           "Candidate identities use previous full-source byte/pixel audit; this invocation never rereads or decodes image content."],
    }
    bindings = {"version": VERSION, "index_locator": os.path.relpath(index, output),
        "quality_index_manifest_sha256": quality_sha, "source_manifest_sha256": source_sha,
        "source_corpus_binding": copy.deepcopy(source_ref),
        "verified_quality_metadata": {k: {"sha256": _sha(v), "bytes": len(v)} for k, v in sorted(data.items())},
        "verified_source_metadata": {"dataset.xlsx": {"sha256": _sha(table_raw), "bytes": len(table_raw)},
            "source_annotations.jsonl": {"sha256": _sha(original_raw), "bytes": len(original_raw)},
            **{name: {"sha256": source_files[name]["sha256"], "bytes": source_files[name]["bytes"]} for name in sorted(region_paths)}},
        "image_identity_verification": "manifest-recorded identities from prior source quality audit; no current image-content read or decode"}
    _snapshot_unchanged(observed)
    return bindings, summary, decisions, candidates, observed, source


def _payloads(bindings, summary, decisions, candidates) -> dict[str, bytes]:
    return {"bindings.json": _encoded(bindings) + b"\n", "summary.json": _encoded(summary) + b"\n",
        "decisions.jsonl": b"".join(_encoded(row) + b"\n" for row in decisions),
        "absence_candidates.jsonl": b"".join(_encoded(row) + b"\n" for row in candidates)}


def verify_supervision_audit(output: Path) -> dict:
    output = _without_symlinks(output)
    manifest = _json(curated_source._safe_file(output, "manifest.json").read_bytes())
    if (manifest.get("version") != VERSION
            or manifest.get("purpose") != "source_supervision_feasibility_not_training_delivery"
            or _digest(manifest.get("contract")) != _digest(_contract())):
        raise ValueError("Supervision audit implementation/version contract differs")
    actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file() or p.is_symlink()}
    if (actual != OUTPUT_FILES | {"manifest.json"} or set(manifest.get("artifacts", {})) != OUTPUT_FILES
            or any(p.is_symlink() for p in output.rglob("*"))):
        raise ValueError("Supervision audit output inventory differs")
    raw = {name: curated_source._safe_file(output, name).read_bytes() for name in sorted(OUTPUT_FILES)}
    if {name: _sha(value) for name, value in raw.items()} != manifest["artifacts"]:
        raise ValueError("Supervision audit output artifact checksum mismatch")
    saved_binding = _json(raw["bindings.json"])
    locator = saved_binding.get("index_locator")
    if not isinstance(locator, str) or not locator or Path(locator).is_absolute() or "\\" in locator or "\x00" in locator:
        raise ValueError("Invalid supervision audit index locator")
    bindings, summary, decisions, candidates, observed, _ = _derive(output / locator, output)
    if raw != _payloads(bindings, summary, decisions, candidates):
        raise ValueError("Supervision output differs from original source/quality rederivation")
    if manifest.get("bindings_sha256") != _digest(bindings):
        raise ValueError("Supervision source bindings differ from manifest")
    _snapshot_unchanged(observed)
    return summary | {"valid": True, "manifest_sha256": _sha((output / "manifest.json").read_bytes())}


def audit_supervision(index: Path, output: Path, *, resume: bool = False) -> dict:
    output = _without_symlinks(output)
    if output.exists():
        if not resume:
            raise FileExistsError("Supervision audit output exists; use resume or choose a new version")
        bindings = _json(curated_source._safe_file(output, "bindings.json").read_bytes())
        if _without_symlinks(output / bindings.get("index_locator", "")) != _without_symlinks(index):
            raise ValueError("Supervision resume requires the same bound quality index")
        return verify_supervision_audit(output)
    if resume:
        raise ValueError("Supervision resume requires an existing complete audit")
    bindings, summary, decisions, candidates, observed, _ = _derive(index, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".supervision-audit-", dir=output.parent))
    try:
        payloads = _payloads(bindings, summary, decisions, candidates)
        for name, raw in payloads.items():
            (stage / name).write_bytes(raw)
        manifest = {"version": VERSION, "purpose": "source_supervision_feasibility_not_training_delivery", "contract": _contract(),
                    "bindings_sha256": _digest(bindings), "artifacts": {name: _sha(raw) for name, raw in payloads.items()}}
        (stage / "manifest.json").write_bytes(_encoded(manifest) + b"\n")
        _snapshot_unchanged(observed)
        _publish(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return verify_supervision_audit(output)
