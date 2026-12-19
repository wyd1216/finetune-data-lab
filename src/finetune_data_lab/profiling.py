"""Zero-leak aggregate profiling for verified QA and report-generation packages."""
from __future__ import annotations

import math
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from .hygiene import audit_image_hygiene, near_duplicate_qa
from .package_audit import _read_package
from .rrg import SPLITS, XR_SCHEMAS, rows
from .rrg_history import record_images
from .storage import read_json

PROFILE_VERSION = "package-profile-1"
HEURISTIC_TOKEN_METHOD = "heuristic_cjk_aware_non_tokenizer_v1"
_VOLUME_SUFFIXES = (".nii", ".nii.gz")


def _validate_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _validate_threshold(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in (0, 1]")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0 or result > 1.0:
        raise ValueError(f"{name} must be a finite number in (0, 1]")
    return result


def estimate_tokens_heuristic(text: str) -> int:
    """Estimate token count without a model tokenizer (CJK/wide chars + ceil(rest / 4))."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not text:
        return 0
    wide_chars = sum(1 for ch in text if unicodedata.east_asian_width(ch) in {"W", "F"})
    remaining = len(text) - wide_chars
    return wide_chars + (math.ceil(remaining / 4) if remaining > 0 else 0)


def _quantiles(values: list[int | float]) -> dict[str, int | float | None]:
    if not values:
        return {"count": 0, "p50": None, "p90": None, "p99": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    p50, p90, p99 = np.percentile(arr, [50, 90, 99])
    return {
        "count": len(values),
        "p50": round(float(p50), 4),
        "p90": round(float(p90), 4),
        "p99": round(float(p99), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _distribution(counter: Counter[str]) -> dict[str, Any]:
    total = counter.total()
    keys = sorted(counter.keys())
    counts = {key: counter[key] for key in keys}
    rates = {key: (counter[key] / total if total else 0.0) for key in keys}
    k = len(keys)
    min_count = min(counts.values()) if k else 0
    imbalance_ratio = (max(counts.values()) / min_count) if k and min_count > 0 else None
    if k > 1 and total > 0:
        entropy = -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)
        normalized_entropy = entropy / math.log2(k)
    else:
        normalized_entropy = 0.0
    return {
        "counts": counts,
        "rates": rates,
        "num_categories": k,
        "imbalance_ratio": imbalance_ratio,
        "normalized_entropy": normalized_entropy,
    }


def _contained_path(root: Path, rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path or "\\" in rel_path:
        raise ValueError("invalid package-relative path")
    posix = PurePosixPath(rel_path)
    if posix.is_absolute() or ".." in posix.parts or "." in posix.parts:
        raise ValueError("package path escapes root")
    current = root
    for part in posix.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink not permitted inside package")
    resolved = current.resolve(strict=True)
    resolved.relative_to(root)
    return resolved


def _extract_labels(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _iter_profile_rows(root: Path, manifest: dict[str, Any]):
    schema = manifest.get("schema_version")
    qa = schema in (1, 2, 3, 4, 5)
    pins = manifest["artifacts" if qa else "files"]

    if qa:
        task_modality = "unspecified"
        task_info = manifest.get("metadata", {}).get("task")
        if isinstance(task_info, dict) and isinstance(task_info.get("modality"), str) and task_info["modality"].strip():
            task_modality = task_info["modality"].strip()
        sources: dict[str, tuple[str, str]] = {}
        for record in rows(root / "sources.jsonl"):
            source = str(record["source"])
            meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
            modality = meta.get("modality")
            if not isinstance(modality, str) or not modality.strip():
                modality = task_modality
            else:
                modality = modality.strip()
            sources[record["id"]] = (source, modality)
        for record in rows(root / "accepted.jsonl"):
            source, modality = sources[record["evidence_id"]]
            qa_data = record["qa"]
            images = [item["path"] for item in record["images"]]
            yield (
                str(record["split"]),
                source,
                modality,
                _extract_labels(qa_data.get("labels")),
                images,
                str(qa_data["question"]),
                str(qa_data["answer"]),
                pins,
            )
    elif schema in XR_SCHEMAS:
        for record in rows(root / "accepted.jsonl"):
            modality = record.get("modality")
            modality_name = modality.strip() if isinstance(modality, str) and modality.strip() else "radiograph"
            yield (
                str(record["split"]),
                str(schema),
                modality_name,
                _extract_labels(record.get("labels")),
                list(record["images"]),
                str(record["instruction"]),
                str(record["report"]),
                pins,
            )
    else:
        version_prefix = str(manifest["version"]).split("-v")[0]
        for split in SPLITS:
            name = f"{split}.jsonl"
            if name not in manifest["files"]:
                continue
            for record in rows(root / name):
                output = record.get("output", record)
                images = list(record_images(record))
                prompt = record.get("instruction")
                if not isinstance(prompt, str):
                    input_obj = record.get("input")
                    prompt = input_obj.get("prompt") if isinstance(input_obj, dict) else ""
                question = prompt if isinstance(prompt, str) else ""
                answer = record.get("report")
                if not isinstance(answer, str):
                    answer = f"{output['findings']}\n{output['impression']}"
                source = record.get("source")
                source_name = source.strip() if isinstance(source, str) and source.strip() else version_prefix
                modality = record.get("modality")
                if isinstance(modality, str) and modality.strip():
                    modality_name = modality.strip()
                elif any(path.lower().endswith(_VOLUME_SUFFIXES) for path in images):
                    modality_name = "ct"
                else:
                    modality_name = "unspecified"
                yield (
                    split,
                    source_name,
                    modality_name,
                    _extract_labels(record.get("labels")),
                    images,
                    question,
                    answer,
                    pins,
                )


def profile_package(
    package: str | Path,
    *,
    cutoff_len: int = 2048,
    tokens_per_image: int = 256,
    near_dup_threshold: float = 0.85,
    include_image_hygiene: bool = True,
    shingle_size: int = 5,
) -> dict[str, Any]:
    """Profile a verified QA or RRG package using zero-leak aggregate statistics only."""
    cutoff = _validate_int(cutoff_len, "cutoff_len", minimum=1)
    img_tokens = _validate_int(tokens_per_image, "tokens_per_image", minimum=0)
    dup_threshold = _validate_threshold(near_dup_threshold, "near_dup_threshold")
    k = _validate_int(shingle_size, "shingle_size", minimum=1)
    if not isinstance(include_image_hygiene, bool):
        raise ValueError("include_image_hygiene must be a bool")

    root = Path(package).resolve(strict=True)
    # Verify package integrity via the shared audit path before reading row statistics.
    _read_package(root, pixel_inputs=None)
    manifest = read_json(root / "manifest.json")

    split_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    unlabeled_rows = 0

    qa_pairs: list[tuple[str, str]] = []
    q_chars: list[int] = []
    a_chars: list[int] = []
    q_tokens_est: list[int] = []
    a_tokens_est: list[int] = []
    total_tokens_est: list[int] = []
    images_per_sample: list[int] = []
    img_count_hist: Counter[int] = Counter()

    exceeds_total = 0
    split_rows: Counter[str] = Counter()
    split_exceeds: Counter[str] = Counter()

    unique_2d_images: dict[str, Path] = {}
    unique_3d_volumes: set[str] = set()
    total_image_references = 0
    skipped_3d_references = 0

    for split, source, modality, labels, images, question, answer, pins in _iter_profile_rows(root, manifest):
        split_counts[split] += 1
        source_counts[source] += 1
        modality_counts[modality] += 1
        if labels:
            label_counts.update(labels)
        else:
            unlabeled_rows += 1

        qa_pairs.append((question, answer))
        q_c, a_c = len(question), len(answer)
        q_t, a_t = estimate_tokens_heuristic(question), estimate_tokens_heuristic(answer)
        n_img = len(images)
        est_total = q_t + a_t + n_img * img_tokens

        q_chars.append(q_c)
        a_chars.append(a_c)
        q_tokens_est.append(q_t)
        a_tokens_est.append(a_t)
        total_tokens_est.append(est_total)
        images_per_sample.append(n_img)
        img_count_hist[n_img] += 1

        split_rows[split] += 1
        if est_total > cutoff:
            exceeds_total += 1
            split_exceeds[split] += 1

        for rel_path in images:
            total_image_references += 1
            pin_entry = pins.get(rel_path)
            pin_sha = pin_entry.get("sha256") if isinstance(pin_entry, dict) else pin_entry
            key = pin_sha if isinstance(pin_sha, str) else rel_path
            if rel_path.lower().endswith(_VOLUME_SUFFIXES):
                unique_3d_volumes.add(key)
                skipped_3d_references += 1
                continue
            resolved = _contained_path(root, rel_path)
            unique_2d_images.setdefault(key, resolved)

    total_rows = len(qa_pairs)
    if include_image_hygiene:
        widths: list[int] = []
        heights: list[int] = []
        oriented_widths: list[int] = []
        oriented_heights: list[int] = []
        aspect_ratios: list[float] = []
        pixel_stds: list[float] = []
        formats: Counter[str] = Counter()
        modes: Counter[str] = Counter()
        bit_depths: Counter[str] = Counter()
        has_alpha_count = 0
        orientation_applied_count = 0
        metadata_hit_count = 0
        category_counts: Counter[str] = Counter()
        exif_tag_counts: Counter[str] = Counter()
        xmp_el_counts: Counter[str] = Counter()
        xmp_attr_counts: Counter[str] = Counter()
        iptc_tag_counts: Counter[str] = Counter()
        png_kw_counts: Counter[str] = Counter()
        low_std_count = 0
        extreme_aspect_count = 0
        low_res_count = 0

        for path in unique_2d_images.values():
            report = audit_image_hygiene(path.read_bytes())
            widths.append(report["width"])
            heights.append(report["height"])
            oriented_widths.append(report["oriented_width"])
            oriented_heights.append(report["oriented_height"])
            aspect_ratios.append(report["aspect_ratio"])
            pixel_stds.append(report["pixel_std"])
            formats[report["format"]] += 1
            modes[report["mode"]] += 1
            bit_depths[str(report["bit_depth"])] += 1
            if report["has_alpha"]:
                has_alpha_count += 1
            if report["orientation_applied"]:
                orientation_applied_count += 1
            if report["has_metadata"]:
                metadata_hit_count += 1
            category_counts.update(report["categories"])
            exif_tag_counts.update(report["exif"]["tag_names"])
            xmp_el_counts.update(report["xmp"]["element_names"])
            xmp_attr_counts.update(report["xmp"]["attribute_names"])
            iptc_tag_counts.update(report["iptc"]["tag_ids"])
            png_kw_counts.update(report["png_text"]["keywords"])
            if report["flags"]["low_std"]:
                low_std_count += 1
            if report["flags"]["extreme_aspect_ratio"]:
                extreme_aspect_count += 1
            if report["flags"]["low_resolution"]:
                low_res_count += 1

        audited = len(unique_2d_images)
        denom = audited if audited else 1
        image_hygiene: dict[str, Any] = {
            "enabled": True,
            "unique_images_audited": audited,
            "image_references": total_image_references,
            "skipped_3d_volumes": len(unique_3d_volumes),
            "skipped_3d_volume_references": skipped_3d_references,
            "widths": _quantiles(widths),
            "heights": _quantiles(heights),
            "oriented_widths": _quantiles(oriented_widths),
            "oriented_heights": _quantiles(oriented_heights),
            "aspect_ratios": _quantiles(aspect_ratios),
            "pixel_stds": _quantiles(pixel_stds),
            "formats": {key: formats[key] for key in sorted(formats)},
            "modes": {key: modes[key] for key in sorted(modes)},
            "bit_depths": {key: bit_depths[key] for key in sorted(bit_depths, key=int)},
            "has_alpha_count": has_alpha_count,
            "orientation_applied_count": orientation_applied_count,
            "metadata_hit_count": metadata_hit_count,
            "metadata_hit_rate": (metadata_hit_count / denom) if audited else 0.0,
            "metadata_category_counts": {key: category_counts[key] for key in sorted(category_counts)},
            "metadata_tag_name_counts": {
                "exif": {key: exif_tag_counts[key] for key in sorted(exif_tag_counts)},
                "xmp_elements": {key: xmp_el_counts[key] for key in sorted(xmp_el_counts)},
                "xmp_attributes": {key: xmp_attr_counts[key] for key in sorted(xmp_attr_counts)},
                "iptc": {key: iptc_tag_counts[key] for key in sorted(iptc_tag_counts)},
                "png_text_keywords": {key: png_kw_counts[key] for key in sorted(png_kw_counts)},
            },
            "flags": {
                "low_std_count": low_std_count,
                "low_std_rate": (low_std_count / denom) if audited else 0.0,
                "extreme_aspect_ratio_count": extreme_aspect_count,
                "extreme_aspect_ratio_rate": (extreme_aspect_count / denom) if audited else 0.0,
                "low_resolution_count": low_res_count,
                "low_resolution_rate": (low_res_count / denom) if audited else 0.0,
                "has_metadata_count": metadata_hit_count,
                "has_metadata_rate": (metadata_hit_count / denom) if audited else 0.0,
            },
        }
    else:
        image_hygiene = {
            "enabled": False,
            "unique_images_audited": 0,
            "unique_2d_images_seen": len(unique_2d_images),
            "image_references": total_image_references,
            "skipped_3d_volumes": len(unique_3d_volumes),
            "skipped_3d_volume_references": skipped_3d_references,
        }

    by_split: dict[str, dict[str, int | float]] = {}
    for split in sorted(split_rows):
        count = split_rows[split]
        exceeded = split_exceeds[split]
        by_split[split] = {
            "rows": count,
            "exceeds_cutoff_count": exceeded,
            "exceeds_cutoff_rate": (exceeded / count) if count else 0.0,
        }

    duplication = near_duplicate_qa(
        qa_pairs,
        jaccard_threshold=dup_threshold,
        shingle_size=k,
    )

    return {
        "version": PROFILE_VERSION,
        "total_rows": total_rows,
        "distributions": {
            "splits": _distribution(split_counts),
            "sources": _distribution(source_counts),
            "modalities": _distribution(modality_counts),
            "labels": _distribution(label_counts),
            "unlabeled_rows": unlabeled_rows,
        },
        "image_hygiene": image_hygiene,
        "text_lengths": {
            "is_heuristic": True,
            "method": HEURISTIC_TOKEN_METHOD,
            "question_chars": _quantiles(q_chars),
            "answer_chars": _quantiles(a_chars),
            "question_tokens_est": _quantiles(q_tokens_est),
            "answer_tokens_est": _quantiles(a_tokens_est),
            "total_tokens_est": _quantiles(total_tokens_est),
            "images_per_sample": _quantiles(images_per_sample),
            "images_per_sample_histogram": {str(n): img_count_hist[n] for n in sorted(img_count_hist)},
        },
        "truncation_risk": {
            "is_heuristic": True,
            "method": HEURISTIC_TOKEN_METHOD,
            "cutoff_len": cutoff,
            "tokens_per_image": img_tokens,
            "exceeds_cutoff_count": exceeds_total,
            "exceeds_cutoff_rate": (exceeds_total / total_rows) if total_rows else 0.0,
            "by_split": by_split,
        },
        "duplication": duplication,
        "scope": "verified_package_aggregate_profile_zero_leak",
        "limitations": [
            "Token counts are CJK-aware character heuristics, not exact model tokenizer outputs.",
            "3D NIfTI volumes (.nii/.nii.gz) are skipped by 2D image hygiene audits.",
            "Image metadata auditing reports tag and keyword names only; burned-in pixel text is not OCR-scanned.",
            "Near-duplicate QA detection uses normalized character shingles, not semantic embeddings.",
        ],
    }
