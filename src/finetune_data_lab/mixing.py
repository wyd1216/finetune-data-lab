"""Declarative single-split multi-source mixing and resampling with audit receipts."""
from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

SOURCE_MIX_VERSION = "source-mix-v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _row_image_ids(row: Mapping[str, Any], image_key: str) -> list[str]:
    items = row.get(image_key)
    if items is None:
        return []
    if not isinstance(items, (list, tuple)):
        raise ValueError("image references must be a list or tuple")
    identities: list[str] = []
    for item in items:
        if isinstance(item, str) and item.strip():
            identities.append(f"path:{item.strip()}")
        elif isinstance(item, Mapping):
            if "sha256" in item and item["sha256"] is not None:
                sha = item["sha256"]
                if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha.lower()):
                    raise ValueError("invalid image reference mapping")
                identities.append(f"sha256:{sha.lower()}")
            elif isinstance(item.get("path"), str) and item["path"].strip():
                identities.append(f"path:{item['path'].strip()}")
            else:
                raise ValueError("invalid image reference mapping")
        else:
            raise ValueError("invalid image reference entry")
    return identities


def mix_sources(
    rows: Iterable[Mapping[str, Any]],
    *,
    split: str = "train",
    source_key: str = "source",
    image_key: str = "images",
    split_key: str = "split",
    weights: Mapping[str, float] | None = None,
    temperature: float | None = None,
    total_samples: int | None = None,
    seed: int = 42,
    allow_oversample: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample a declarative mixture strictly within a single split and emit an audit receipt.

    Exactly one of ``weights`` (explicit non-negative source weights matching the observed
    sources) or ``temperature`` (``alpha`` in ``(0, 1]`` for ``p_i ~ n_i ** alpha``) must be
    provided. Cross-split mixing is rejected unconditionally.
    """
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a non-empty string")
    for field_name, field_value in (
        ("source_key", source_key),
        ("image_key", image_key),
        ("split_key", split_key),
    ):
        if not isinstance(field_value, str) or not field_value.strip():
            raise ValueError(f"{field_name} must be a non-empty string")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if total_samples is not None and (
        isinstance(total_samples, bool) or not isinstance(total_samples, int) or total_samples < 0
    ):
        raise ValueError("total_samples must be a non-negative integer or None")
    if not isinstance(allow_oversample, bool):
        raise ValueError("allow_oversample must be a bool")
    if (weights is None) == (temperature is None):
        raise ValueError("specify exactly one of weights or temperature")

    mode = "weights" if weights is not None else "temperature"
    alpha: float | None = None
    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError("temperature must be a finite number in (0, 1]")
        alpha = float(temperature)
        if not math.isfinite(alpha) or alpha <= 0.0 or alpha > 1.0:
            raise ValueError("temperature must be a finite number in (0, 1]")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    raw_source_images: dict[str, set[str]] = defaultdict(set)
    raw_global_images: set[str] = set()
    raw_total = 0

    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("every row must be a mapping")
        row_split = row.get(split_key)
        if row_split != split:
            raise ValueError("cross-split mixing is forbidden")
        source = row.get(source_key)
        if not isinstance(source, str) or not source.strip():
            raise ValueError("row missing valid source identifier")
        source_name = source.strip()
        image_ids = _row_image_ids(row, image_key)
        grouped[source_name].append(dict(row))
        raw_source_images[source_name].update(image_ids)
        raw_global_images.update(image_ids)
        raw_total += 1

    sources = sorted(grouped.keys())
    target_total = raw_total if total_samples is None else total_samples

    if weights is not None:
        if not isinstance(weights, Mapping):
            raise ValueError("weights must be a mapping")
        parsed_weights: dict[str, float] = {}
        for key, value in weights.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("weight keys must be non-empty strings")
            stripped_key = key.strip()
            if stripped_key in parsed_weights:
                raise ValueError("weights contains duplicate normalized source keys.")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("weight values must be finite non-negative numbers")
            val = float(value)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError("weight values must be finite non-negative numbers")
            parsed_weights[stripped_key] = val
        if set(parsed_weights.keys()) != set(sources):
            raise ValueError("weights keys must exactly match sources present in rows")
        if not sources:
            if target_total != 0:
                raise ValueError("cannot sample positive total_samples from empty rows")
            return [], {
                "version": SOURCE_MIX_VERSION,
                "split": split,
                "seed": seed,
                "mode": mode,
                "temperature": None,
                "total_rows": 0,
                "raw_total_rows": 0,
                "total_image_references": 0,
                "raw_unique_source_images": 0,
                "unique_source_images": 0,
                "oversampled": False,
                "per_source": {},
            }
        max_weight = max(parsed_weights.values())
        if max_weight <= 0.0:
            raise ValueError("weights must have a positive sum")
        scaled_weights = {s: parsed_weights[s] / max_weight for s in sources}
        weight_sum = math.fsum(scaled_weights.values())
        if not math.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError("weights must have a positive finite sum")
        probs = {s: scaled_weights[s] / weight_sum for s in sources}
    else:
        if not sources:
            if target_total != 0:
                raise ValueError("cannot sample positive total_samples from empty rows")
            return [], {
                "version": SOURCE_MIX_VERSION,
                "split": split,
                "seed": seed,
                "mode": mode,
                "temperature": alpha,
                "total_rows": 0,
                "raw_total_rows": 0,
                "total_image_references": 0,
                "raw_unique_source_images": 0,
                "unique_source_images": 0,
                "oversampled": False,
                "per_source": {},
            }
        assert alpha is not None
        scaled = {s: len(grouped[s]) ** alpha for s in sources}
        total_scaled = sum(scaled.values())
        probs = {s: scaled[s] / total_scaled for s in sources}

    if not allow_oversample and target_total > raw_total:
        raise ValueError("requested quota exceeds raw source count with allow_oversample=False")

    # Largest-remainder (Hamilton) allocation guarantees exact sum == target_total.
    try:
        raw_quotas = {s: probs[s] * target_total for s in sources}
    except OverflowError as exc:
        raise ValueError("total_samples is too large for floating-point quota allocation") from exc
    if any(not math.isfinite(val) for val in raw_quotas.values()):
        raise ValueError("total_samples is too large for floating-point quota allocation")
    quotas = {s: math.floor(raw_quotas[s]) for s in sources}
    remaining = target_total - sum(quotas.values())
    if remaining > 0:
        candidates = [s for s in sources if probs[s] > 0.0]
        candidates.sort(key=lambda s: (-(raw_quotas[s] - quotas[s]), s))
        for s in candidates[:remaining]:
            quotas[s] += 1

    if not allow_oversample and any(quotas[s] > len(grouped[s]) for s in sources):
        raise ValueError("requested quota exceeds raw source count with allow_oversample=False")

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    sampled_source_images: dict[str, set[str]] = defaultdict(set)
    sampled_global_images: set[str] = set()
    total_image_references = 0
    per_source: dict[str, dict[str, Any]] = {}

    for source_name in sources:
        source_rows = grouped[source_name]
        raw_count = len(source_rows)
        quota = quotas[source_name]
        chosen_indices: list[int] = []
        # Cycle through shuffled full epochs so no row repeats before all rows are seen.
        while len(chosen_indices) < quota:
            epoch = list(range(raw_count))
            rng.shuffle(epoch)
            need = quota - len(chosen_indices)
            chosen_indices.extend(epoch[:need])

        for idx in chosen_indices:
            row_copy = dict(source_rows[idx])
            image_ids = _row_image_ids(row_copy, image_key)
            sampled_source_images[source_name].update(image_ids)
            sampled_global_images.update(image_ids)
            total_image_references += len(image_ids)
            selected.append(row_copy)

        per_source[source_name] = {
            "raw_count": raw_count,
            "target_probability": probs[source_name],
            "sampled_count": quota,
            "actual_share": (quota / target_total) if target_total > 0 else 0.0,
            "raw_unique_images": len(raw_source_images[source_name]),
            "unique_images": len(sampled_source_images[source_name]),
            "effective_epochs_per_source": quota / raw_count,
            "oversampled": quota > raw_count,
        }

    rng.shuffle(selected)

    receipt = {
        "version": SOURCE_MIX_VERSION,
        "split": split,
        "seed": seed,
        "mode": mode,
        "temperature": alpha,
        "total_rows": len(selected),
        "raw_total_rows": raw_total,
        "total_image_references": total_image_references,
        "raw_unique_source_images": len(raw_global_images),
        "unique_source_images": len(sampled_global_images),
        "oversampled": any(item["oversampled"] for item in per_source.values()),
        "per_source": per_source,
    }
    return selected, receipt
