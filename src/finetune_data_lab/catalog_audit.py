"""Aggregate, zero-leak cross-asset leakage audit over a catalog.json directory."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from .package_audit import _pixel_keys
from .rrg import (
    CT_TRAINING,
    EVALUATION_ONLY,
    EVALUATION_PURPOSES,
    EVALUATION_SCOPES,
    SPLITS,
    XR_SCHEMAS,
    file_sha,
    release_version,
)
from .rrg_history import FAMILIES, patient_key, record_images
from .sources import canonical_document_keys
from .storage import digest, read_json

VERSION = "catalog-audit-1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PMC_ARTICLE_PATH = re.compile(r"^/articles/(PMC[0-9]+)(?:/|$)", re.I)
_LEGACY_PMC_ARTICLE_PATH = re.compile(r"^/pmc/articles/(PMC[0-9]+)(?:/|$)", re.I)
_PMC_PREFIX = re.compile(r"^pmc(?:id)?:\s*(PMC[0-9]+)(?::|$)", re.I)
_TRAIN_PURPOSES = frozenset({"train", "training", "train_only"})
_EVAL_PURPOSES_LOWER = frozenset(p.lower() for p in EVALUATION_PURPOSES)
_EVAL_CONTEXT_TOKENS = frozenset({"benchmark", "evaluation", "eval", "holdout", "calibration", "pretraining"})
_NEGATED_TRAIN_PHRASES = (
    re.compile(r"(?:^|[^a-z0-9])(?:non|no|not|without|post)[\s_-]+(?:for[\s_-]+)?train(?:ing|only)?(?:$|[^a-z0-9])"),
    re.compile(r"(?:^|[^a-z0-9])pre[\s_-]+training(?:$|[^a-z0-9])"),
)
_PUBLIC_ERROR_CODES = frozenset({
    "conflicting_manifest_pins",
    "duplicate_qa_source_id",
    "escaped_path",
    "image_pin_mismatch",
    "index_receipt_study_mismatch",
    "index_split_digest_mismatch",
    "invalid_index_audit",
    "invalid_index_pins",
    "invalid_index_receipt",
    "invalid_jsonl_row",
    "invalid_manifest_object",
    "invalid_manifest_pins",
    "invalid_member_pin",
    "invalid_qa_image_entry",
    "invalid_qa_images",
    "invalid_qa_source_id",
    "invalid_split_name",
    "member_digest_mismatch",
    "missing_index_audit",
    "missing_member_file",
    "missing_qa_evidence_ref",
    "missing_qa_tables",
    "missing_record_images",
    "missing_xr_accepted",
    "partition_split_mismatch",
    "symlink_path",
    "unpinned_record_image",
    "unsafe_member_path",
    "unsupported_index_layout",
    "unsupported_manifest_layout",
    "unverifiable_index_member",
})
_NIFTI_SUFFIXES = (".nii", ".nii.gz")
_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256.fullmatch(value))


def _is_eval_purpose(value: object) -> bool:
    if not isinstance(value, str):
        return False
    lowered = value.strip().lower()
    return lowered in _EVAL_PURPOSES_LOWER or lowered.endswith("_evaluation_only")


def _is_train_purpose(value: object) -> bool:
    if not isinstance(value, str) or _is_eval_purpose(value):
        return False
    lowered = value.strip().lower()
    if lowered in _TRAIN_PURPOSES:
        return True
    if any(pattern.search(lowered) for pattern in _NEGATED_TRAIN_PHRASES):
        return False
    if lowered.startswith("train_only"):
        return True
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", lowered) if tok]
    if any(tok in _EVAL_CONTEXT_TOKENS for tok in tokens):
        return False
    if "training" in tokens:
        return True
    return any(tokens[i] == "train" and tokens[i + 1] == "only" for i in range(len(tokens) - 1))


def _safe_child(base: Path, base_resolved: Path, relative: object, *, error_code: str) -> Path:
    if not isinstance(relative, str) or not relative or "\x00" in relative or "\\" in relative:
        raise ValueError(error_code)
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != relative or relative == ".":
        raise ValueError(error_code)
    current = base
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink_path")
    if current.exists() and not current.resolve(strict=False).is_relative_to(base_resolved):
        raise ValueError("escaped_path")
    return current


def _read_jsonl_strict(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("invalid_jsonl_row")
            items.append(row)
    return items


def _collect_doc_tokens(value: object, tokens: list[object]) -> None:
    if isinstance(value, (list, tuple)):
        for item in value:
            _collect_doc_tokens(item, tokens)
        return
    if not isinstance(value, str):
        return
    text = value.strip()
    if not text:
        return
    tokens.append(text)
    match = _PMC_PREFIX.match(text)
    if match:
        tokens.append(match.group(1))
    if text.lower().startswith(("http://", "https://")):
        try:
            parsed = urlsplit(text)
        except ValueError:
            return
        host = (parsed.hostname or "").lower()
        if host == "pmc.ncbi.nlm.nih.gov":
            article = _PMC_ARTICLE_PATH.match(parsed.path)
            if article:
                tokens.append(article.group(1))
        elif host == "www.ncbi.nlm.nih.gov":
            article = _LEGACY_PMC_ARTICLE_PATH.match(parsed.path)
            if article:
                tokens.append(article.group(1))


def _extract_doc_keys(*values: object) -> set[str]:
    tokens: list[object] = []
    for value in values:
        _collect_doc_tokens(value, tokens)
    return set(canonical_document_keys(*tokens))


def _family_source(version: str, manifest: dict, rel_name: str) -> str | None:
    if version:
        for prefix, family in FAMILIES.items():
            if version.startswith(prefix):
                return family
    if manifest.get("release") == "petwb-bone-rrg-v2" or rel_name == "petwb-bone-rrg-v2":
        return "PETWB-REP"
    if rel_name:
        for prefix, family in FAMILIES.items():
            if rel_name.startswith(prefix):
                return family
    return None


def _normalize_patient(raw: object, family: str | None, fallback_ns: str | None) -> tuple[str, str] | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        key = patient_key(text, family)
    except ValueError:
        if ":" in text or not fallback_ns:
            return None
        return (fallback_ns, f"{fallback_ns}:{text}")
    ns = key.split(":", 1)[0]
    return (ns, key)


def _normalize_exam(raw: object, patient_ns: str | None, family: str | None, fallback_ns: str | None) -> str | None:
    if not isinstance(raw, str):
        return None
    exam = raw.strip()
    if not exam:
        return None
    ns = patient_ns or family or fallback_ns
    if not ns:
        return None
    if exam.startswith(f"{ns}:"):
        return exam
    return f"{ns}:{exam}"


def _pin_digest(value: object) -> str | None:
    if isinstance(value, str) and _is_sha256(value):
        return value
    if isinstance(value, dict):
        checksum = value.get("sha256")
        if isinstance(checksum, str) and _is_sha256(checksum):
            return checksum
    return None


@dataclass
class _IdentityBucket:
    byte_hashes: set[str] = field(default_factory=set)
    pixel_hashes: set[str] = field(default_factory=set)
    patients: set[str] = field(default_factory=set)
    exams: set[str] = field(default_factory=set)
    documents: set[str] = field(default_factory=set)
    nifti_hashes: set[str] = field(default_factory=set)

    def has_any(self) -> bool:
        return bool(self.byte_hashes or self.pixel_hashes or self.patients or self.exams or self.documents)


@dataclass
class _AssetRecord:
    index: int
    purpose_class: str
    eval_declared: bool
    train_bucket: _IdentityBucket = field(default_factory=_IdentityBucket)
    eval_bucket: _IdentityBucket = field(default_factory=_IdentityBucket)


def _resolve_manifest_pins(manifest: dict) -> tuple[str, dict]:
    has_files = "files" in manifest
    has_artifacts = "artifacts" in manifest
    has_index = "index_sha256" in manifest
    if has_files and has_artifacts:
        files, artifacts = manifest["files"], manifest["artifacts"]
        if not isinstance(files, dict) or not isinstance(artifacts, dict) or digest(files) != digest(artifacts):
            raise ValueError("conflicting_manifest_pins")
        return "files", files
    if has_files:
        if not isinstance(manifest["files"], dict):
            raise ValueError("invalid_manifest_pins")
        return "files", manifest["files"]
    if has_artifacts:
        if not isinstance(manifest["artifacts"], dict):
            raise ValueError("invalid_manifest_pins")
        return "artifacts", manifest["artifacts"]
    if has_index:
        if not isinstance(manifest["index_sha256"], dict) or not manifest["index_sha256"]:
            raise ValueError("invalid_index_pins")
        return "index_sha256", manifest["index_sha256"]
    raise ValueError("unsupported_manifest_layout")


def _verify_pinned_files(asset_dir: Path, asset_resolved: Path, pins: dict) -> dict[str, Path]:
    resolved_files: dict[str, Path] = {}
    for rel, raw_pin in pins.items():
        pin = _pin_digest(raw_pin)
        if pin is None:
            raise ValueError("invalid_member_pin")
        target = _safe_child(asset_dir, asset_resolved, rel, error_code="unsafe_member_path")
        if not target.is_file():
            raise ValueError("missing_member_file")
        if file_sha(target) != pin:
            raise ValueError("member_digest_mismatch")
        resolved_files[rel] = target
    return resolved_files


def _register_image(
    bucket: _IdentityBucket,
    rel: str,
    pin: str,
    target: Path,
    pixel_candidates: dict[str, Path],
    nifti_seen: set[str],
    *,
    pixels: bool,
) -> None:
    bucket.byte_hashes.add(pin)
    lower = rel.lower()
    if lower.endswith(_NIFTI_SUFFIXES):
        bucket.nifti_hashes.add(pin)
        if pixels:
            nifti_seen.add(pin)
    elif pixels and lower.endswith(_IMAGE_SUFFIXES):
        pixel_candidates.setdefault(pin, target)


def _load_qa_buckets(
    asset_dir: Path,
    asset_resolved: Path,
    pins: dict,
    verified_paths: dict[str, Path],
    train_bucket: _IdentityBucket,
    eval_bucket: _IdentityBucket,
    pixel_candidates: dict[str, Path],
    nifti_seen: set[str],
    *,
    asset_index: int,
    eval_declared: bool,
    pixels: bool,
) -> dict[str, int]:
    if "sources.jsonl" not in verified_paths or "accepted.jsonl" not in verified_paths:
        raise ValueError("missing_qa_tables")
    sources: dict[str, dict] = {}
    for row in _read_jsonl_strict(verified_paths["sources.jsonl"]):
        sid = row.get("id")
        if not isinstance(sid, str) or not sid:
            raise ValueError("invalid_qa_source_id")
        if sid in sources:
            raise ValueError("duplicate_qa_source_id")
        sources[sid] = row
    split_counts: Counter[str] = Counter()
    for row in _read_jsonl_strict(verified_paths["accepted.jsonl"]):
        split = row.get("split")
        if split not in SPLITS:
            raise ValueError("invalid_split_name")
        split_counts[split] += 1
        bucket = eval_bucket if (eval_declared or split in ("validation", "test")) else train_bucket
        src = sources.get(row.get("evidence_id"))
        if src is None:
            raise ValueError("missing_qa_evidence_ref")
        meta = src.get("metadata") if isinstance(src.get("metadata"), dict) else {}
        raw_source = src.get("source")
        src_name = raw_source.strip() if isinstance(raw_source, str) and raw_source.strip() else None
        raw_dataset = meta.get("dataset")
        dataset_name = raw_dataset.strip() if isinstance(raw_dataset, str) and raw_dataset.strip() else None
        if src_name is not None:
            fallback_ns = f"qa.{src_name}.{dataset_name}" if dataset_name else f"qa.{src_name}"
        else:
            fallback_ns = f"qa.asset{asset_index}"
        patient = _normalize_patient(src.get("patient_id"), None, fallback_ns)
        if patient is not None:
            bucket.patients.add(patient[1])
        patient_ns = patient[0] if patient is not None else fallback_ns
        exam = _normalize_exam(src.get("exam_id") or meta.get("exam_id"), patient_ns, None, fallback_ns)
        if exam is not None:
            bucket.exams.add(exam)
        docs = _extract_doc_keys(
            meta.get("global_document_keys"),
            meta.get("document_keys"),
            meta.get("pmcid"),
            meta.get("doi"),
            src.get("group_id"),
            src.get("source_id"),
            src.get("url"),
        )
        bucket.documents.update(docs)
        images = row.get("images")
        if not isinstance(images, list):
            raise ValueError("invalid_qa_images")
        for item in images:
            if not isinstance(item, dict):
                raise ValueError("invalid_qa_image_entry")
            rel = item.get("path")
            if rel not in verified_paths:
                raise ValueError("unpinned_record_image")
            pin = _pin_digest(pins[rel])
            if pin is None or (item.get("sha256") is not None and item.get("sha256") != pin):
                raise ValueError("image_pin_mismatch")
            _register_image(bucket, rel, pin, verified_paths[rel], pixel_candidates, nifti_seen, pixels=pixels)
    return dict(split_counts)


def _load_xr_buckets(
    pins: dict,
    verified_paths: dict[str, Path],
    train_bucket: _IdentityBucket,
    eval_bucket: _IdentityBucket,
    pixel_candidates: dict[str, Path],
    nifti_seen: set[str],
    *,
    schema: str,
    eval_declared: bool,
    pixels: bool,
) -> dict[str, int]:
    if "accepted.jsonl" not in verified_paths:
        raise ValueError("missing_xr_accepted")
    split_counts: Counter[str] = Counter()
    for row in _read_jsonl_strict(verified_paths["accepted.jsonl"]):
        split = row.get("split")
        if split not in SPLITS:
            raise ValueError("invalid_split_name")
        split_counts[split] += 1
        bucket = eval_bucket if (eval_declared or split in ("validation", "test")) else train_bucket
        patient = _normalize_patient(row.get("patient_id"), None, schema)
        if patient is not None:
            bucket.patients.add(patient[1])
        patient_ns = patient[0] if patient is not None else schema
        exam = _normalize_exam(row.get("exam_id"), patient_ns, None, schema)
        if exam is not None:
            bucket.exams.add(exam)
        bucket.documents.update(_extract_doc_keys(
            row.get("global_document_keys"),
            row.get("document_keys"),
            row.get("group_id"),
            row.get("doi"),
            row.get("pmcid"),
            row.get("source_id"),
            row.get("url"),
        ))
        refs = record_images(row)
        if not refs:
            raise ValueError("missing_record_images")
        for rel in refs:
            if rel not in verified_paths:
                raise ValueError("unpinned_record_image")
            pin = _pin_digest(pins[rel])
            if pin is None:
                raise ValueError("invalid_member_pin")
            _register_image(bucket, rel, pin, verified_paths[rel], pixel_candidates, nifti_seen, pixels=pixels)
    return dict(split_counts)


def _load_split_jsonl_buckets(
    verified_paths: dict[str, Path],
    pins: dict,
    train_bucket: _IdentityBucket,
    eval_bucket: _IdentityBucket,
    pixel_candidates: dict[str, Path],
    nifti_seen: set[str],
    *,
    version: str,
    manifest: dict,
    rel_name: str,
    eval_declared: bool,
    pixels: bool,
) -> dict[str, int]:
    present_splits = [s for s in SPLITS if f"{s}.jsonl" in verified_paths]
    if not present_splits:
        raise ValueError("unsupported_manifest_layout")
    family = _family_source(version, manifest, rel_name)
    fallback_ns = version or rel_name or None
    derived_by_exam: dict[str, set[str]] = {}
    if "labels.jsonl" in verified_paths:
        for row in _read_jsonl_strict(verified_paths["labels.jsonl"]):
            exam_ref = row.get("exam_id") or row.get("sample_id")
            if not isinstance(exam_ref, str) or not exam_ref:
                continue
            keys: set[str] = set()
            for view in row.get("original_images") or ():
                if isinstance(view, dict):
                    for candidate in (view.get("pixel_sha256"), (view.get("source_receipt") or {}).get("sha256")
                                      if isinstance(view.get("source_receipt"), dict) else None):
                        if _is_sha256(candidate):
                            keys.add(candidate)
            if keys:
                derived_by_exam.setdefault(exam_ref, set()).update(keys)
    split_counts: Counter[str] = Counter()
    for split in present_splits:
        for row in _read_jsonl_strict(verified_paths[f"{split}.jsonl"]):
            row_split = row.get("split", split)
            if row_split != split:
                raise ValueError("partition_split_mismatch")
            split_counts[split] += 1
            bucket = eval_bucket if (eval_declared or split in ("validation", "test")) else train_bucket
            pid = row.get("patient_id")
            raw_patient = pid if (pid is not None and (not isinstance(pid, str) or pid.strip())) else row.get("patient_group")
            patient = _normalize_patient(raw_patient, family, fallback_ns)
            if patient is not None:
                bucket.patients.add(patient[1])
            patient_ns = patient[0] if patient is not None else family
            exam = _normalize_exam(row.get("exam_id") or row.get("study_id"), patient_ns, family, fallback_ns)
            if exam is not None:
                bucket.exams.add(exam)
            src_info = row.get("source") if isinstance(row.get("source"), dict) else {}
            meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            bucket.documents.update(_extract_doc_keys(
                row.get("global_document_keys"),
                row.get("document_keys"),
                row.get("doi"),
                row.get("pmcid"),
                row.get("source_id"),
                row.get("url"),
                row.get("source_url"),
                manifest.get("source_url"),
                src_info.get("source_url"),
                src_info.get("doi"),
                src_info.get("pmcid"),
                meta.get("global_document_keys"),
                meta.get("document_keys"),
                meta.get("doi"),
                meta.get("pmcid"),
            ))
            exam_ref = row.get("exam_id") or row.get("sample_id")
            if isinstance(exam_ref, str) and exam_ref in derived_by_exam:
                bucket.byte_hashes.update(derived_by_exam[exam_ref])
            refs = record_images(row)
            if not refs:
                raise ValueError("missing_record_images")
            for rel in refs:
                if rel not in verified_paths:
                    raise ValueError("unpinned_record_image")
                pin = _pin_digest(pins[rel])
                if pin is None:
                    raise ValueError("invalid_member_pin")
                _register_image(bucket, rel, pin, verified_paths[rel], pixel_candidates, nifti_seen, pixels=pixels)
    return dict(split_counts)


def _load_index_sha_buckets(
    asset_dir: Path,
    asset_resolved: Path,
    manifest: dict,
    verified_paths: dict[str, Path],
    train_bucket: _IdentityBucket,
    eval_bucket: _IdentityBucket,
    pixel_candidates: dict[str, Path],
    nifti_seen: set[str],
    *,
    rel_name: str,
    eval_declared: bool,
    pixels: bool,
) -> dict[str, int]:
    present_splits = [s for s in SPLITS if f"{s}.jsonl" in verified_paths]
    if not present_splits:
        raise ValueError("unsupported_index_layout")
    frozen: dict | None = None
    if "split_manifest_sha256" in manifest:
        audit_path = _safe_child(asset_dir, asset_resolved, "audit.json", error_code="unsafe_member_path")
        if not audit_path.is_file():
            raise ValueError("missing_index_audit")
        audit_data = read_json(audit_path)
        if not isinstance(audit_data, dict) or not isinstance(audit_data.get("frozen_split"), dict):
            raise ValueError("invalid_index_audit")
        frozen = audit_data["frozen_split"]
        if digest(frozen) != manifest["split_manifest_sha256"]:
            raise ValueError("index_split_digest_mismatch")
    family = _family_source(release_version(manifest), manifest, rel_name)
    fallback_ns = manifest.get("release") if isinstance(manifest.get("release"), str) else (rel_name or None)
    split_counts: Counter[str] = Counter()
    for split in present_splits:
        for row in _read_jsonl_strict(verified_paths[f"{split}.jsonl"]):
            exam_raw = row.get("exam_id") or row.get("study_id")
            row_split = frozen.get(exam_raw) if (frozen is not None and isinstance(exam_raw, str)) else row.get("split", split)
            if row_split not in SPLITS or row_split != split:
                raise ValueError("partition_split_mismatch")
            split_counts[split] += 1
            bucket = eval_bucket if (eval_declared or split in ("validation", "test")) else train_bucket
            pid = row.get("patient_id")
            raw_patient = pid if (pid is not None and (not isinstance(pid, str) or pid.strip())) else row.get("patient_group")
            patient = _normalize_patient(raw_patient, family, fallback_ns)
            if patient is not None:
                bucket.patients.add(patient[1])
            patient_ns = patient[0] if patient is not None else family
            exam = _normalize_exam(exam_raw, patient_ns, family, fallback_ns)
            if exam is not None:
                bucket.exams.add(exam)
            bucket.documents.update(_extract_doc_keys(
                row.get("global_document_keys"),
                row.get("document_keys"),
                row.get("doi"),
                row.get("pmcid"),
                row.get("source_id"),
                row.get("url"),
            ))
            refs = record_images(row)
            if not refs:
                raise ValueError("missing_record_images")
            for rel in refs:
                img_path = _safe_child(asset_dir, asset_resolved, rel, error_code="unsafe_member_path")
                receipt_rel = (Path(rel).parent / "receipt.json").as_posix()
                receipt_path = _safe_child(asset_dir, asset_resolved, receipt_rel, error_code="unsafe_member_path")
                if not img_path.is_file() or not receipt_path.is_file():
                    raise ValueError("unverifiable_index_member")
                receipt = read_json(receipt_path)
                if not isinstance(receipt, dict) or not isinstance(receipt.get("files"), dict):
                    raise ValueError("invalid_index_receipt")
                receipt_study = receipt.get("study_id")
                if (not isinstance(exam_raw, str) or not exam_raw.strip()
                        or not isinstance(receipt_study, str) or receipt_study != exam_raw):
                    raise ValueError("index_receipt_study_mismatch")
                pin = _pin_digest(receipt["files"].get(img_path.name))
                if pin is None or file_sha(img_path) != pin:
                    raise ValueError("member_digest_mismatch")
                _register_image(bucket, rel, pin, img_path, pixel_candidates, nifti_seen, pixels=pixels)
    return dict(split_counts)


def _pair_overlap(left: _IdentityBucket, right: _IdentityBucket, *, pixels: bool) -> dict[str, int | None]:
    return {
        "bytes": len(left.byte_hashes & right.byte_hashes),
        "pixels": len(left.pixel_hashes & right.pixel_hashes) if pixels else None,
        "patient": len(left.patients & right.patients),
        "exam": len(left.exams & right.exams),
        "document": len(left.documents & right.documents),
    }


def _merge_overlap(first: dict[str, int | None], second: dict[str, int | None], *, pixels: bool) -> dict[str, int | None]:
    return {
        kind: (
            None
            if (kind == "pixels" and not pixels)
            else int(first[kind] or 0) + int(second[kind] or 0)
        )
        for kind in ("bytes", "pixels", "patient", "exam", "document")
    }


def audit_catalog(catalog_path: Path, *, pixels: bool = False, workers: int | None = None) -> dict:
    """Audit all assets declared in catalog.json using aggregate counts only."""
    if workers is not None and (not pixels or type(workers) is not int or workers < 1):
        raise ValueError("Use --workers with --pixels and a positive integer")
    catalog = Path(catalog_path)
    if catalog.is_symlink() or not catalog.is_file():
        raise ValueError("Catalog file is missing or is a symlink")
    catalog_resolved = catalog.resolve(strict=True)
    data_root = catalog_resolved.parent
    raw_catalog = read_json(catalog_resolved)
    if not isinstance(raw_catalog, dict) or not isinstance(raw_catalog.get("assets"), list):
        raise ValueError("Invalid catalog structure")
    assets = raw_catalog["assets"]

    missing_assets: list[dict] = []
    manifest_pin_mismatches: list[dict] = []
    unverifiable_assets: list[dict] = []
    purpose_split_conflicts: list[dict] = []
    records: list[_AssetRecord] = []
    pixel_candidates: dict[str, Path] = {}
    nifti_seen: set[str] = set()
    purpose_counter: Counter[str] = Counter()
    seen_asset_dirs: set[Path] = set()

    for idx, entry in enumerate(assets):
        if not isinstance(entry, dict):
            raise ValueError("Invalid catalog asset entry")
        raw_path = entry.get("path")
        asset_dir = _safe_child(data_root, data_root, raw_path, error_code="unsafe_asset_path")
        canonical_asset_dir = asset_dir.resolve(strict=False)
        if canonical_asset_dir in seen_asset_dirs:
            raise ValueError("Duplicate catalog asset path")
        seen_asset_dirs.add(canonical_asset_dir)
        rel_path = raw_path
        rel_name = Path(rel_path).name
        if not asset_dir.exists():
            missing_assets.append({"asset_index": idx, "reason": "missing_asset_dir"})
            continue
        if not asset_dir.is_dir():
            unverifiable_assets.append({"asset_index": idx, "reason": "asset_path_not_dir"})
            continue
        manifest_path = asset_dir / "manifest.json"
        if manifest_path.is_symlink():
            unverifiable_assets.append({"asset_index": idx, "reason": "manifest_symlink"})
            continue
        if not manifest_path.is_file():
            missing_assets.append({"asset_index": idx, "reason": "missing_manifest"})
            continue
        if "manifest_sha256" in entry:
            expected_pin = entry["manifest_sha256"]
            if not _is_sha256(expected_pin):
                manifest_pin_mismatches.append({"asset_index": idx, "reason": "invalid_manifest_pin"})
                continue
            try:
                actual_manifest_sha = file_sha(manifest_path)
            except OSError:
                unverifiable_assets.append({"asset_index": idx, "reason": "unreadable_manifest"})
                continue
            if actual_manifest_sha != expected_pin:
                manifest_pin_mismatches.append({"asset_index": idx, "reason": "manifest_sha256_mismatch"})
                continue
        try:
            manifest = read_json(manifest_path)
            if not isinstance(manifest, dict):
                raise ValueError("invalid_manifest_object")
            version = release_version(manifest)
            pin_kind, pins = _resolve_manifest_pins(manifest)
            asset_resolved = asset_dir.resolve(strict=True)
            verified_paths = _verify_pinned_files(asset_dir, asset_resolved, pins)
            schema = manifest.get("schema_version")
            eval_declared = (
                _is_eval_purpose(entry.get("purpose"))
                or rel_path.startswith("benchmarks/")
                or manifest.get("scope") in EVALUATION_SCOPES
                or _is_eval_purpose(manifest.get("purpose"))
                or version.startswith(EVALUATION_ONLY)
            )
            train_declared = (
                _is_train_purpose(entry.get("purpose"))
                or _is_train_purpose(manifest.get("purpose"))
                or version.startswith(CT_TRAINING)
            )
            train_bucket = _IdentityBucket()
            eval_bucket = _IdentityBucket()
            if pin_kind == "index_sha256":
                split_counts = _load_index_sha_buckets(
                    asset_dir, asset_resolved, manifest, verified_paths,
                    train_bucket, eval_bucket, pixel_candidates, nifti_seen,
                    rel_name=rel_name, eval_declared=eval_declared, pixels=pixels,
                )
            elif schema in (1, 2, 3, 4, 5):
                split_counts = _load_qa_buckets(
                    asset_dir, asset_resolved, pins, verified_paths,
                    train_bucket, eval_bucket, pixel_candidates, nifti_seen,
                    asset_index=idx, eval_declared=eval_declared, pixels=pixels,
                )
            elif schema in XR_SCHEMAS:
                split_counts = _load_xr_buckets(
                    pins, verified_paths, train_bucket, eval_bucket, pixel_candidates, nifti_seen,
                    schema=schema, eval_declared=eval_declared, pixels=pixels,
                )
            else:
                split_counts = _load_split_jsonl_buckets(
                    verified_paths, pins, train_bucket, eval_bucket, pixel_candidates, nifti_seen,
                    version=version, manifest=manifest, rel_name=rel_name,
                    eval_declared=eval_declared, pixels=pixels,
                )
        except ValueError as exc:
            error_code = str(exc)
            reason = error_code if error_code in _PUBLIC_ERROR_CODES else "invalid_manifest_or_record"
            unverifiable_assets.append({"asset_index": idx, "reason": reason})
            continue
        except (OSError, KeyError, TypeError, IndexError, AttributeError):
            unverifiable_assets.append({"asset_index": idx, "reason": "unreadable_or_corrupt_asset"})
            continue

        catalog_splits = entry.get("splits")
        catalog_train = (
            isinstance(catalog_splits, dict)
            and type(catalog_splits.get("train")) is int
            and catalog_splits["train"] > 0
        )
        actual_train = split_counts.get("train", 0) > 0
        actual_eval = split_counts.get("validation", 0) > 0 or split_counts.get("test", 0) > 0
        if eval_declared and (catalog_train or actual_train):
            purpose_split_conflicts.append({"asset_index": idx, "reason": "evaluation_asset_contains_train_rows"})
        if eval_declared and train_declared:
            purpose_split_conflicts.append({"asset_index": idx, "reason": "conflicting_purpose_declaration"})
        if version.startswith(CT_TRAINING) and actual_eval:
            purpose_split_conflicts.append({"asset_index": idx, "reason": "train_only_asset_contains_eval_rows"})

        if eval_declared and not (catalog_train or actual_train or train_declared):
            purpose_class = "evaluation_only"
        elif actual_train and actual_eval:
            purpose_class = "mixed"
        elif train_declared and not actual_eval:
            purpose_class = "training"
        elif actual_train and not actual_eval:
            purpose_class = "training"
        else:
            purpose_class = "unknown"
        purpose_counter[purpose_class] += 1
        records.append(_AssetRecord(
            index=idx,
            purpose_class=purpose_class,
            eval_declared=eval_declared,
            train_bucket=train_bucket,
            eval_bucket=eval_bucket,
        ))

    if pixels and pixel_candidates:
        try:
            pixel_map = _pixel_keys(pixel_candidates, workers)
        except (ValueError, OSError) as exc:
            raise ValueError("pixel_decode_failed") from exc
        for record in records:
            record.train_bucket.pixel_hashes = {
                pixel_map[pin] for pin in record.train_bucket.byte_hashes if pin in pixel_map
            }
            record.eval_bucket.pixel_hashes = {
                pixel_map[pin] for pin in record.eval_bucket.byte_hashes if pin in pixel_map
            }

    cross_purpose_leaks: list[dict] = []
    totals: dict[str, int | None] = {
        "bytes": 0,
        "pixels": 0 if pixels else None,
        "patient": 0,
        "exam": 0,
        "document": 0,
    }
    for left, right in combinations(records, 2):
        forward = _pair_overlap(left.train_bucket, right.eval_bucket, pixels=pixels)
        backward = _pair_overlap(right.train_bucket, left.eval_bucket, pixels=pixels)
        combined = _merge_overlap(forward, backward, pixels=pixels)
        if any((count or 0) > 0 for count in combined.values()):
            cross_purpose_leaks.append({
                "left_asset_index": left.index,
                "left_purpose": left.purpose_class,
                "right_asset_index": right.index,
                "right_purpose": right.purpose_class,
                "direction": "training_vs_evaluation",
                "shared_counts": combined,
            })
            totals = _merge_overlap(totals, combined, pixels=pixels)

    complete = not (missing_assets or manifest_pin_mismatches or unverifiable_assets)
    return {
        "version": VERSION,
        "cross_purpose_leaks": cross_purpose_leaks,
        "missing_assets": missing_assets,
        "manifest_pin_mismatches": manifest_pin_mismatches,
        "unverifiable_assets": unverifiable_assets,
        "purpose_split_conflicts": purpose_split_conflicts,
        "summary": {
            "assets_total": len(assets),
            "assets_verified": len(records),
            "assets_missing": len(missing_assets),
            "assets_pin_mismatch": len(manifest_pin_mismatches),
            "assets_unverifiable": len(unverifiable_assets),
            "purpose_counts": {
                key: purpose_counter[key] for key in ("evaluation_only", "training", "mixed", "unknown")
            },
            "purpose_split_conflict_count": len(purpose_split_conflicts),
            "cross_purpose_leak_pairs": len(cross_purpose_leaks),
            "leak_counts_by_kind": totals,
            "pixels_checked": pixels,
            "nifti_images_skipped": len(nifti_seen) if pixels else 0,
            "complete": complete,
        },
    }
