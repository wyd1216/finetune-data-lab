"""Metadata-only identity feasibility audit of the pinned BTXRD corpus.

This never decodes images or invents patient groups from demographics. Run with
the project's Python; raw rows remain outside the code repository.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from finetune_data_lab import btxrd, curated_source


def audit(corpus: Path, metadata: Path, output: Path) -> dict:
    corpus, metadata = Path(corpus).resolve(strict=True), Path(metadata).resolve(strict=True)
    output = Path(output).resolve()
    if output.is_relative_to(corpus) or output == metadata:
        raise ValueError("Write the audit outside immutable source inputs")
    if output.exists() or output.is_symlink():
        raise FileExistsError("Audit report exists; choose a new report")
    manifest_raw = (corpus / "source_manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    entries, observed = curated_source._entries(manifest), {}
    raw_table = curated_source._verified(corpus, "dataset.xlsx", entries, observed)
    raw_rows = curated_source._verified(corpus, "source_annotations.jsonl", entries, observed)
    rows = curated_source._keyed(curated_source._rows(raw_rows))
    table = btxrd._table_rows(raw_table)
    if len(table) != len(rows):
        raise ValueError("Original table/row coverage differs")
    for number, labels in table:
        key = "figshare:27865398:v1:" + labels["image_id"]
        curated_source._validate_source_row(rows[key], labels, number, entries)
    raw_metadata = metadata.read_bytes()
    original_metadata = json.loads(raw_metadata)
    files = original_metadata.get("files", [])
    if (original_metadata.get("id") != 27865398 or original_metadata.get("version") != 1
            or len(files) != 1 or files[0].get("name") != "BTXRD.zip"
            or files[0].get("computed_md5") != btxrd._PIN.md5
            or files[0].get("size") != btxrd._PIN.size):
        raise ValueError("Pinned original metadata/file inventory differs")
    combinations = Counter((labels["center"], labels["age"], labels["gender"]) for _, labels in table)
    centers = Counter(labels["center"] for _, labels in table)
    shape_groups, annotated, shape_count = Counter(), 0, 0
    for row in rows.values():
        region = row.get("region_annotation")
        if not region:
            continue
        raw = curated_source._verified(corpus, region["path"], entries, observed)
        if hashlib.sha256(raw).hexdigest() != region["sha256"]:
            raise ValueError("Original region annotation differs from source row")
        annotated += 1
        shapes = json.loads(raw)["shapes"]
        shape_count += len(shapes)
        for shape in shapes:
            group = shape.get("group_id")
            shape_groups["null" if group is None else "non_null"] += 1
    report = {"version": "btxrd-identity-feasibility-1", "source": "figshare:27865398:v1",
        "verification_scope": "Original manifest-bound XLSX, all source rows and all region JSON; no image decoding",
        "source_manifest_sha256": hashlib.sha256(manifest_raw).hexdigest(),
        "source_metadata_sha256": hashlib.sha256(raw_metadata).hexdigest(),
        "table_sha256": hashlib.sha256(raw_table).hexdigest(),
        "source_annotations_sha256": hashlib.sha256(raw_rows).hexdigest(),
        "original_images": len(rows), "original_table_fields": list(btxrd.COLUMNS),
        "source_patient_identifiers_available": any(row.get("patient_id") is not None for row in rows.values()),
        "official_split_available": any(row.get("split") is not None for row in rows.values()),
        "source_group_count": len({row.get("source_group") for row in rows.values()}),
        "source_group_values": sorted({str(row.get("source_group")) for row in rows.values()}),
        "patient_count": None, "exam_count": None, "independent_lesion_count": None,
        "center_counts": dict(sorted(centers.items())),
        "center_age_gender_combinations": len(combinations),
        "combinations_with_multiple_images": sum(n > 1 for n in combinations.values()),
        "largest_combination_image_count": max(combinations.values(), default=0),
        "demographic_combinations_are_patient_identifiers": False,
        "source_files": [{"name": item["name"], "size": item["size"]} for item in files],
        "separate_identity_mapping_file_in_original_release": False,
        "region_annotation_files_verified": annotated, "shape_records": shape_count,
        "source_shape_group_id_counts": dict(shape_groups),
        "reliable_patient_split_can_be_derived_from_these_fields": False,
        "recommended_isolation": "Entire BTXRD dataset source group, train only; external references stay evaluation only",
        "network_requests": 0, "model_calls": 0, "images_decoded": 0,
        "medical_annotation_accuracy": "not_evaluated"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.corpus, args.metadata, args.output), ensure_ascii=False, indent=2))
