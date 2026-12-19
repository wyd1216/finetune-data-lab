"""Connected-component-preserving stratified splitting with deterministic allocation."""
from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from .models import EvidenceRecord

SPLITS = ("train", "validation", "test")


def _component_stratum(
    component: list[EvidenceRecord],
    stratify_by: Callable[[EvidenceRecord], str],
) -> str:
    counts: Counter[str] = Counter()
    for record in component:
        value = stratify_by(record)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("stratify_by must return a non-empty string")
        counts[value.strip()] += 1
    # Majority vote; break ties by lexicographically smallest stratum name for order independence.
    return min(counts, key=lambda label: (-counts[label], label))


def stratified_group_and_split(
    records: list[EvidenceRecord],
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    conflicts: list[dict] | None = None,
    *,
    image_root: Path | None = None,
    stratify_by: Callable[[EvidenceRecord], str],
) -> list[EvidenceRecord]:
    """Stratify connected components while preserving leakage boundaries and official splits.

    Official splits inside a connected component take precedence over ``ratios``.
    Components with conflicting official splits are rejected (``conflicts is None``)
    or quarantined identically to :func:`finetune_data_lab.quality.group_and_split`.
    """
    if (
        len(ratios) != 3
        or any(isinstance(x, bool) or not math.isfinite(x) or x < 0 for x in ratios)
        or abs(sum(ratios) - 1) > 1e-8
    ):
        raise ValueError("split ratios must be finite, nonnegative, and sum to one")
    if not callable(stratify_by):
        raise TypeError("stratify_by must be callable")

    from .quality import _connected_components

    components, inspections = _connected_components(records, image_root)
    ratios_map = dict(zip(SPLITS, ratios, strict=True))
    eligible_splits = [split for split in SPLITS if ratios_map[split] > 0.0]

    assigned: list[tuple[list[EvidenceRecord], str, str]] = []
    free_items: list[tuple[str, list[EvidenceRecord], str]] = []
    stratum_counts: dict[str, dict[str, int]] = defaultdict(lambda: {s: 0 for s in SPLITS})
    stratum_totals: Counter[str] = Counter()

    for component in components:
        evidence_ids = sorted(r.id for r in component)
        component_id = hashlib.sha256("\n".join(evidence_ids).encode()).hexdigest()
        official = {record.split for record in component if record.split is not None}
        if len(official) > 1:
            if conflicts is None:
                raise ValueError(f"conflicting official splits in connected group: {evidence_ids}")
            conflicts.append({
                "stage": "split",
                "reason": "conflicting_official_splits",
                "evidence_ids": evidence_ids,
                "split_group": component_id,
                "official_splits": sorted(official),
            })
            continue
        stratum = _component_stratum(component, stratify_by)
        stratum_totals[stratum] += len(component)
        if official:
            split = next(iter(official))
            stratum_counts[stratum][split] += len(component)
            assigned.append((component, component_id, split))
        else:
            free_items.append((stratum, component, component_id))

    # Process larger components first within each stratum; hash tie-break is deterministic.
    free_items.sort(
        key=lambda item: (
            item[0],
            -len(item[1]),
            hashlib.sha256(f"{seed}:{item[2]}".encode()).hexdigest(),
        )
    )
    for stratum, component, component_id in free_items:
        weight = len(component)
        total = stratum_totals[stratum]
        chosen = min(
            eligible_splits,
            key=lambda split: (
                (stratum_counts[stratum][split] + weight / 2.0) / (ratios_map[split] * total),
                -ratios_map[split],
                hashlib.sha256(f"{seed}:{component_id}:{split}".encode()).hexdigest(),
            ),
        )
        stratum_counts[stratum][chosen] += weight
        assigned.append((component, component_id, chosen))

    output: list[EvidenceRecord] = []
    for component, component_id, split in assigned:
        for record in component:
            copied = record.model_copy(deep=True)
            copied.split = split
            copied.metadata["split_group"] = component_id
            copied.metadata["image_integrity"] = inspections[record.id]
            copied.metadata.setdefault(
                "source_isolation_granularity",
                record.metadata.get("isolation_granularity", "unspecified_source_group"),
            )
            copied.metadata["isolation_granularity"] = (
                "patient" if record.patient_id else "source_group_and_image"
            )
            output.append(copied)
    return sorted(output, key=lambda r: r.id)
