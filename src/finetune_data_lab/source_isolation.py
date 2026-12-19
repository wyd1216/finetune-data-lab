"""Keep source identity links through normalization, without admitting rejected evidence."""
import hashlib
import re
from collections import defaultdict

from PIL import Image

from .models import EvidenceRecord
from .quality import exclude_benchmark_groups, group_and_split, inspect_image

VERSION = "source-links-before-filtering-1"


def reserved_bytes(manifest: dict) -> set[str]:
    """Validate the configured manifest before any planning request.

    The generic QA pipeline additionally consumes declared original bytes,
    including a byte-only identity that previously failed to decode.
    """
    exclude_benchmark_groups([], manifest)
    protected = {row["sha256"] for row in [*manifest["images"], *manifest.get("raw_images", [])]}
    undecodable = manifest.get("undecodable_images", [])
    if not isinstance(undecodable, list) or (undecodable and manifest.get("purpose") != "evaluation_only"):
        raise ValueError("Invalid undecodable benchmark image list or purpose")
    for row in undecodable:
        if (not isinstance(row, dict) or not isinstance(row.get("sha256"), str)
                or not re.fullmatch("[a-f0-9]{64}", row["sha256"]) or row.get("pixel_sha256") is not None):
            raise ValueError("Invalid undecodable benchmark byte identity")
        protected.add(row["sha256"])
    return protected


def _links(raw, clean):
    """Make temporary graph vertices. Never repair or publish a failed record."""
    by_hash = {image.sha256: image for row in clean for image in row.images}
    admitted = {row.id for row in clean}
    links, incomplete = list(clean), set()
    for row in raw:
        if row.id in admitted:
            continue
        images = {}
        for ref in row.images:
            # A bad checksum may still link two sources. Preserve both the
            # claimed identity (when known) and independently decoded bytes.
            if ref.sha256 in by_hash:
                images[ref.sha256] = by_hash[ref.sha256]
            try:
                observed = inspect_image(ref.path)["sha256"]
            except (ValueError, OSError, Image.DecompressionBombError):
                incomplete.add(row.id)
                continue
            if observed != ref.sha256:
                incomplete.add(row.id)
            images[observed] = ref.model_copy(update={"sha256": observed})
        # An image-less vertex can still carry a patient, document or split.
        # Only IDs admitted by normalization may leave partition_sources.
        links.append(row.model_copy(update={"images": list(images.values())}))
    return links, incomplete


def partition_sources(raw: list[EvidenceRecord], clean: list[EvidenceRecord], settings, benchmark, protected):
    """Keep collection membership for groups that lose a rejected bridge at export."""
    admitted = {row.id for row in clean}
    links, incomplete = _links(raw, clean) if len(raw) != len(clean) else (clean, set())
    excluded, conflicts = [], []
    if benchmark is not None:
        links, excluded = exclude_benchmark_groups(links, benchmark)
    grouped = group_and_split(links, seed=settings.seed, ratios=settings.split_ratios, conflicts=conflicts)
    if not protected and len(raw) == len(clean):
        return grouped, excluded, conflicts, []
    groups = defaultdict(list)
    for row in grouped:
        groups[row.metadata["split_group"]].append(row)
    kept, retained_links = [], []
    for component, members in groups.items():
        ids = [row.id for row in members]
        if not admitted.intersection(ids):
            continue
        if protected:
            protected_lower = {h.strip().lower() for h in protected if isinstance(h, str) and h.strip()}
            originals = {image.sha256.strip().lower() for row in members for image in row.images
                         if isinstance(image.sha256, str) and image.sha256.strip()}
            for row in members:
                provenance = row.metadata.get("image_provenance")
                if isinstance(provenance, (list, tuple)):
                    for item in provenance:
                        if isinstance(item, dict) and isinstance(item.get("original_sha256"), str):
                            val = item["original_sha256"].strip().lower()
                            if val:
                                originals.add(val)
            matches = sorted(originals & protected_lower)
            if matches:
                excluded.append({"stage": "benchmark_exclusion", "reason": "benchmark_connected_group",
                                 "evidence_ids": ids, "split_group": component, "matched_original_sha256": matches})
                continue
        if incomplete.intersection(ids):
            conflicts.append({"stage": "split", "reason": "unverifiable_image_link",
                              "evidence_ids": ids, "split_group": component})
            continue
        if not admitted.issuperset(ids):
            retained_links.append({"split_group": component, "split": members[0].split,
                                   "evidence_ids": sorted(ids)})
        kept.extend(row for row in members if row.id in admitted)
    return kept, excluded, conflicts, retained_links


def verify_collection_groups(records, accepted, metadata):
    """Check the declared membership delta, without treating rejected evidence as delivered.

    The portable graph can lose links when a rejected vertex is omitted.
    A receipt binds group membership and split, not the rejected image bytes.
    """
    metrics = metadata.get("pipeline_metrics", {})
    if not isinstance(metrics, dict) or metrics.get("isolation_policy", VERSION) != VERSION:
        raise ValueError("Invalid collection group metrics or policy")
    if "isolation_policy" not in metrics and "source_groups_with_rejected_members" not in metrics:
        return  # Historical and source-specific packages lack this receipt.
    groups = metrics.get("source_groups_with_rejected_members")
    if "isolation_policy" not in metrics or not isinstance(groups, list):
        raise ValueError("Invalid collection group receipt")
    by_id = {r.id: r for r in records}
    issues = metadata.get("normalization_issues")
    if not isinstance(issues, list) or not all(isinstance(issue, dict) for issue in issues):
        raise ValueError("Invalid collection group rejection log")
    rejected = {issue["evidence_id"] for issue in issues
                if issue.get("stage") == "normalize" and isinstance(issue.get("evidence_id"), str)}
    if rejected.intersection(by_id):
        raise ValueError("Collection group includes rejected evidence in delivered records")
    upstream, seen = {}, set()
    for entry in groups:
        ids = entry.get("evidence_ids") if isinstance(entry, dict) else None
        if (not isinstance(ids, list) or not all(isinstance(i, str) for i in ids)
                or ids != sorted(set(ids)) or seen.intersection(ids)):
            raise ValueError("Invalid or repeated collection group member")
        seen.update(ids)
        members = set(ids) & by_id.keys()
        omitted = set(ids) - members
        key = hashlib.sha256("\n".join(ids).encode()).hexdigest()
        if (not members or not omitted or not omitted <= rejected or entry.get("split_group") != key
                or any(by_id[i].split != entry.get("split") for i in members)):
            raise ValueError("Inconsistent collection group membership or split")
        upstream.update(dict.fromkeys(members, key))

    projection = {}
    for row in records:
        portable = row.metadata["split_group"]
        collected = upstream.setdefault(row.id, portable)
        if projection.setdefault(portable, collected) != collected:
            raise ValueError("Collection group splits a portable component")
    expected = {"independent_source_groups": len(set(upstream.values())),
                "accepted_source_groups": len({upstream[s.evidence_id] for s in accepted})}
    if any(type(metrics.get(name)) is not int or metrics[name] != n for name, n in expected.items()):
        raise ValueError("Collection group counts disagree")
