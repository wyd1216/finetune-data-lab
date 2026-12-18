"""Versioned source-label supervision, separate from AI-generated visual QA.

These recipes transform existing reference labels into targets. They do not
create clinical truth, visual judgments, pathology findings, or patient IDs.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import json
from pathlib import Path
import re

from .models import EvidenceRecord, SourceQuestion, SourceSupervisedSample, SourceSupervision
from .storage import RunLock, digest, read_json, write_json

RECIPE_VERSION = "btxrd-source-recipes-1"
RECIPES = {
    "body_region": {
        "fields": ["upper limb", "lower limb", "pelvis"],
        "question": "这张X线影像的主要成像区域属于哪一类：上肢、下肢还是骨盆？只输出一个类别名称。",
        "targets": {"upper limb": ["upper_limb", "上肢"], "lower limb": ["lower_limb", "下肢"],
                    "pelvis": ["pelvis", "骨盆"]},
        "semantics": "Source imaging-field category, not lesion location or complete anatomy coverage.",
    },
    "projection": {
        "fields": ["frontal", "lateral", "oblique"],
        "question": "这张X线影像的投照方向属于哪一类：正位、侧位还是斜位？只输出一个类别名称。",
        "targets": {"frontal": ["frontal", "正位"], "lateral": ["lateral", "侧位"],
                    "oblique": ["oblique", "斜位"]},
        "semantics": "Source projection category; frontal does not distinguish AP from PA.",
    },
    "tumor_class": {
        "fields": ["tumor", "benign", "malignant"],
        "question": "请将这张骨骼X线影像归为无肿瘤对照、良性或恶性三类之一。只输出一个类别名称。",
        "targets": {"normal": ["normal", "无肿瘤对照"], "benign": ["benign", "良性"],
                    "malignant": ["malignant", "恶性"]},
        "semantics": "Dataset reference class; no per-image pathology confirmation or exclusion of all other disease.",
    },
}


def recipe_sha256(recipe_id: str) -> str:
    if recipe_id not in RECIPES:
        raise ValueError(f"Unsupported source recipe: {recipe_id}")
    return digest({"version": RECIPE_VERSION, "recipe_id": recipe_id, **RECIPES[recipe_id]})


def make_source_sample(record: EvidenceRecord, recipe_id: str) -> SourceSupervisedSample:
    """Derive one target exactly; ambiguous or incomplete source fields fail."""
    from .btxrd import GROUP_ID, _class_name
    from .btxrd_quality import QUALITY_GATE_VERSION, audit_row
    from .network import FetchError

    recipe_hash = recipe_sha256(recipe_id)
    if (record.source != "btxrd" or record.group_id != GROUP_ID or record.patient_id is not None
            or record.split != "train" or len(record.images) != 1):
        raise ValueError("Source recipes require one BTXRD image and its original train-only dataset group")
    gate = record.metadata.get("source_quality", {})
    if (not isinstance(gate, dict) or gate.get("gate_version") != QUALITY_GATE_VERSION
            or gate.get("status") != "eligible" or gate.get("reasons") != []):
        raise ValueError("Source recipe requires a current eligible quality decision")
    index_hash = record.metadata.get("source_quality_index_manifest_sha256")
    if not isinstance(index_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", index_hash):
        raise ValueError("Source recipe requires the verified quality-index identity")
    labels = record.metadata.get("original_labels")
    if not isinstance(labels, dict) or digest(labels) != record.metadata.get("original_labels_sha256"):
        raise ValueError("Original labels differ from their source digest")
    try:
        category = _class_name(labels)
    except (FetchError, KeyError, TypeError) as exc:
        raise ValueError("Invalid original source class/schema") from exc
    if record.metadata.get("annotation_class") != category:
        raise ValueError("Source class metadata differs from the original labels")
    if audit_row({"original_labels": labels}) or (labels["malignant"] == "1" and labels["other bt"] == "1"):
        raise ValueError("Source fields contradict the eligible gate receipt")
    recipe = RECIPES[recipe_id]
    selected = {field: labels[field] for field in recipe["fields"]}
    if recipe_id == "tumor_class":
        key = category
    else:
        active = [field for field, value in selected.items() if value == "1"]
        if len(active) != 1:
            raise ValueError(f"{recipe_id} requires exactly one positive source label")
        key = active[0]
    code, answer = recipe["targets"][key]
    supervision = SourceSupervision(kind="source_label_mapping", recipe_id=recipe_id,
        recipe_version=RECIPE_VERSION, selected_source_fields=selected, target_code=code,
        original_labels_sha256=digest(labels), recipe_sha256=recipe_hash)
    identity = {"source_id": record.source_id, "evidence_id": record.id,
                "image_sha256": [image.sha256 for image in record.images],
                "quality_index_manifest_sha256": index_hash,
                "supervision": supervision.model_dump(mode="json")}
    return SourceSupervisedSample(id="source-" + digest(identity), evidence_id=record.id,
        split="train", images=record.images, qa=SourceQuestion(question=recipe["question"], answer=answer),
        supervision=supervision)


def validate_source_sample(sample: SourceSupervisedSample, record: EvidenceRecord) -> None:
    expected = make_source_sample(record, sample.supervision.recipe_id)
    if sample.model_dump(mode="json") != expected.model_dump(mode="json"):
        raise ValueError(f"Source-supervised target/provenance differs from its deterministic recipe: {sample.id}")


def source_audit_rows(samples: list[SourceSupervisedSample], records: dict[str, EvidenceRecord]) -> list[dict]:
    result = []
    for sample in sorted(samples, key=lambda item: item.id):
        record = records[sample.evidence_id]
        validate_source_sample(sample, record)
        result.append({
            "schema_version": 1, "sample_id": sample.id, "evidence_id": record.id,
            "source_id": record.source_id, "supervision_kind": "source_label_mapping",
            "supervision": sample.supervision.model_dump(mode="json"),
            "qa_sha256": digest(sample.qa.model_dump(mode="json")),
            "image_sha256": [image.sha256 for image in sample.images],
            "pixel_sha256": record.metadata["source_quality"]["pixel_group"]["pixel_sha256"],
            "quality_index_manifest_sha256": record.metadata["source_quality_index_manifest_sha256"],
            "source_quality_report_sha256": record.metadata["source_quality_report_sha256"],
            "source_quality_decisions_sha256": record.metadata["source_quality_decisions_sha256"],
            "table_sha256": record.metadata["table_sha256"], "table_row": record.metadata["table_row"],
            "archive_sha256": record.metadata["archive_sha256"], "archive_member": record.metadata["archive_member"],
            "model_evaluation": "not_run", "independent_medical_validation": "not_run",
        })
    return result


def select_source_samples(records: list[EvidenceRecord], target: int, seed: int,
                          recipes: list[str]) -> tuple[list[SourceSupervisedSample], dict]:
    """Balance tasks, target labels and original classes, with one task per image.

    Reusing one image for many templates cannot silently inflate this pilot's
    independent-image count. Exhaustion produces a partial result.
    """
    if not 1 <= target <= 100000 or not recipes or len(set(recipes)) != len(recipes):
        raise ValueError("Specify a positive bounded target and unique supported recipes")
    for recipe in recipes:
        recipe_sha256(recipe)
    if len({record.id for record in records}) != len(records):
        raise ValueError("Duplicate source record identifiers")
    pixel_by_record = {record.id: record.metadata["source_quality"]["pixel_group"]["pixel_sha256"] for record in records}
    if len(set(pixel_by_record.values())) != len(records):
        raise ValueError("Source recipe selection requires unique normalized source images")
    buckets = {recipe: defaultdict(lambda: defaultdict(list)) for recipe in recipes}
    skipped = []
    for recipe in recipes:
        for record in records:
            try:
                sample = make_source_sample(record, recipe)
            except ValueError as exc:
                skipped.append({"evidence_id": record.id, "recipe_id": recipe, "reason": str(exc)})
                continue
            buckets[recipe][sample.supervision.target_code][record.metadata["annotation_class"]].append(sample)
    for targets in buckets.values():
        for classes in targets.values():
            for category, candidates in classes.items():
                classes[category] = deque(sorted(candidates, key=lambda item: digest({"seed": seed, "id": item.id})))
    target_cursor = Counter()
    class_cursor = Counter()
    used = set()
    selected = []
    candidate_count = sum(len(values) for targets in buckets.values() for classes in targets.values() for values in classes.values())

    def take(recipe):
        targets = sorted(buckets[recipe])
        for _ in targets:
            target_code = targets[target_cursor[recipe] % len(targets)]
            target_cursor[recipe] += 1
            classes = buckets[recipe][target_code]
            categories = sorted(classes)
            for _ in categories:
                cursor_key = (recipe, target_code)
                category = categories[class_cursor[cursor_key] % len(categories)]
                class_cursor[cursor_key] += 1
                queue = classes[category]
                while queue:
                    sample = queue.popleft()
                    if pixel_by_record[sample.evidence_id] not in used:
                        return sample
        return None

    while len(selected) < target:
        advanced = False
        for recipe in recipes:
            sample = take(recipe)
            if sample is not None:
                used.add(pixel_by_record[sample.evidence_id])
                selected.append(sample)
                advanced = True
            if len(selected) >= target:
                break
        if not advanced:
            break
    return selected, {"selection_version": "one-image-balanced-source-tasks-1", "seed": seed,
        "target": target, "recipes": recipes, "source_records": len(records),
        "available_recipe_targets": candidate_count, "selected_samples": len(selected),
        "unique_source_images": len(used), "max_samples_per_image": 1,
        "samples_by_recipe": dict(Counter(sample.supervision.recipe_id for sample in selected)),
        "samples_by_recipe_target": {recipe: dict(Counter(sample.supervision.target_code for sample in selected
            if sample.supervision.recipe_id == recipe)) for recipe in recipes},
        "skipped_recipe_records": skipped}


def build_source_dataset(index: Path, root: Path, *, target: int = 100, seed: int = 42,
                         recipes: list[str] | None = None, benchmark_manifest: Path | None = None,
                         resume: bool = False) -> dict:
    from .curated_source import load_btxrd_quality_index, LOADER_VERSION
    from .export import publish_dataset, verify_export
    import hashlib

    index, root = Path(index).resolve(strict=True), Path(root).resolve()
    if root.is_relative_to(index) or index.is_relative_to(root):
        raise ValueError("Run directory must be separate from the immutable quality index")
    index_manifest_bytes = (index / "manifest.json").read_bytes()
    index_manifest = json.loads(index_manifest_bytes)
    source_ref = index_manifest.get("source_corpus") if isinstance(index_manifest, dict) else None
    locator = source_ref.get("path") if isinstance(source_ref, dict) else None
    if (not isinstance(locator, str) or not locator or Path(locator).is_absolute()
            or "\\" in locator or "\x00" in locator or source_ref.get("manifest") != "source_manifest.json"):
        raise ValueError("Invalid immutable source corpus locator in the quality index")
    # Protect the parent corpus before RunLock creates even its lock file. The
    # loader verifies this binding for a new build; a completed portable release
    # can still resume without re-reading the original source assets.
    source = (index / locator).resolve()
    if source == index or root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("Run directory must be separate from the immutable source corpus")
    recipes = list(recipes) if recipes is not None else list(RECIPES)
    if not 1 <= target <= 100000 or not recipes or len(set(recipes)) != len(recipes):
        raise ValueError("Invalid target or recipe selection")
    hashes = {recipe: recipe_sha256(recipe) for recipe in recipes}
    benchmark = read_json(Path(benchmark_manifest)) if benchmark_manifest is not None else None
    request = {"quality_index_manifest_sha256": hashlib.sha256(index_manifest_bytes).hexdigest(),
        "recipe_version": RECIPE_VERSION, "recipe_hashes": hashes, "target_count": target,
        "seed": seed, "recipes": recipes, "loader_version": LOADER_VERSION,
        "benchmark_manifest_sha256": digest(benchmark) if benchmark is not None else None}
    fingerprint = digest(request)
    with RunLock(root):
        invocation = root / "invocation.json"
        if invocation.exists():
            if not resume or read_json(invocation)["fingerprint"] != fingerprint:
                raise ValueError("Resume requires the same source index, recipes, target, seed and benchmark")
        else:
            write_json(invocation, request | {"fingerprint": fingerprint})
        output = root / "dataset"
        if output.exists():
            verification = verify_export(output)
            report = read_json(output / "report.json")["metadata"]
            if report.get("config_fingerprint") != fingerprint:
                raise ValueError("Published source dataset belongs to another request")
        else:
            records, source_report = load_btxrd_quality_index(index, benchmark_manifest=benchmark)
            write_json(root / "source_verification.json", source_report)
            # BTXRD has no patient identifiers: the whole source remains train.
            records = [record.model_copy(deep=True, update={"split": "train"}) for record in records]
            samples, selection = select_source_samples(records, target, seed, recipes)
            used = {sample.evidence_id for sample in samples}
            # Every selected source already has the official train split.
            # Publication independently groups and verifies that exact subset.
            records = [record for record in records if record.id in used]
            write_json(root / "selection.json", selection)
            metadata = {"status": "complete" if len(samples) >= target else "partial", "target_count": target,
                "stop_reason": "target_reached" if len(samples) >= target else "eligible_source_images_exhausted",
                "config_fingerprint": fingerprint, "validation_mode": "real_source_label_mapping",
                "supervision_mode": "source_reference", "source_recipe_version": RECIPE_VERSION,
                "source_supervision": {"recipe_hashes": hashes, "recipe_specs": {recipe: RECIPES[recipe] for recipe in recipes},
                    "language": "Chinese", "source_reference_not_pathology_truth": True},
                "source_coverage": {key: value for key, value in selection.items() if key != "skipped_recipe_records"},
                "benchmark_exclusion": {"configured": benchmark is not None,
                    "manifest_sha256": digest(benchmark) if benchmark is not None else None,
                    "excluded_groups": source_report.get("benchmark_exclusions", [])},
                "model_usage": {"model_calls": 0, "total_tokens": 0, "cost_usd": 0},
                "acceptance": {"source_consistency_checks": "passed_for_selected_sources",
                    "target_derivation": "verified_by_deterministic_recomputation", "visual_model_evaluation": "not_run",
                    "independent_medical_validation": "not_run", "framework_preprocessing": "not_run",
                    "downstream_training_utility": "not_evaluated"}}
            manifest, verification = publish_dataset(samples, records, output, metadata)
            report = manifest["metadata"]
        result = {"status": report["status"], "accepted_count": report["accepted_count"], "target_count": target,
            "dataset": str(output), "supervision_mode": "source_reference", "model_calls": 0,
            "verification": verification, "source_coverage": report.get("source_coverage", {})}
        write_json(root / "result.json", result)
        return result
