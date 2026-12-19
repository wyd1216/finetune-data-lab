"""Comprehensive synthetic tests for PR-D4 (F22–F25):
3D/CBCT RRG unification (#12), portable btxrd_v3.verify, catalog_audit CLI,
framework_validation._trl_batches Arrow alignment, and export_messages_view.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import test_quality_export as qa_fixtures
from finetune_data_lab import btxrd_v3
from finetune_data_lab import framework_validation as fv
from finetune_data_lab.catalog_audit import VERSION as CATALOG_AUDIT_VERSION, audit_catalog
from finetune_data_lab.cli import main as cli_main
from finetune_data_lab.export import export_dataset, export_messages_view, verify_export
from finetune_data_lab.package_audit import audit_overlap
from finetune_data_lab.rrg import (
    export_visual_report,
    file_sha,
    jsonl,
    register_release,
    verify_report_release,
)
from finetune_data_lab.rrg_history import (
    audit as audit_rrg_history,
    excluded_images,
    index as index_rrg_history,
    record_images,
)
from finetune_data_lab.storage import digest, read_json, write_json

record_factory = qa_fixtures.record_factory


# ---------------------------------------------------------------------------
# Helpers for synthetic holdout, btxrd-xr-rrg-v3, petwb, and QA packages
# ---------------------------------------------------------------------------


def _seal_contract(root: Path, manifest_meta: dict, *, with_receipt: bool = False, receipt_extra: dict | None = None):
    manifest_path = root / "manifest.json"
    artifacts = {
        p.relative_to(root).as_posix(): file_sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != manifest_path
    }
    manifest = {**manifest_meta, "artifacts": artifacts}
    write_json(manifest_path, manifest)
    if with_receipt:
        receipt = {
            "manifest_sha256": file_sha(manifest_path),
            "splits": manifest_meta["counts"],
            "status": "partial",
            **(receipt_extra or {}),
        }
        write_json(root.with_suffix(".validation.json"), receipt)
    return manifest


def _make_bone_3d_holdout(
    root: Path,
    *,
    version: str = "bone-rrg-3d-holdout-2",
    patient_id: str = "CancerVerse:P100",
    exam_id: str = "EX100",
    language: str = "zh",
    volume_bytes: bytes = b"synthetic-nifti-3d-bone",
    train_rows: list[dict] | None = None,
    with_receipt: bool = False,
    scope: str = "local_noncommercial_evaluation",
):
    root.mkdir(parents=True, exist_ok=True)
    vol_rel = f"volumes/src/{exam_id}/ct.nii.gz"
    vol_path = root / vol_rel
    vol_path.parent.mkdir(parents=True, exist_ok=True)
    vol_path.write_bytes(volume_bytes)
    findings = "椎体可见异常信号" if language == "zh" else "Focal vertebral lesion."
    impression = "考虑椎体血管瘤" if language == "zh" else "Vertebral hemangioma."
    headings = ("影像所见", "诊断印象") if language == "zh" else ("Findings", "Impression")
    row = {
        "source_id": f"src:{exam_id}",
        "patient_id": patient_id,
        "exam_id": exam_id,
        "split": "validation",
        "images": [vol_rel],
        "modalities": ["CT"],
        "findings": findings,
        "impression": impression,
        "report": f"{headings[0]}: {findings}\n{headings[1]}: {impression}",
        "report_language": language,
    }
    t_rows = train_rows or []
    (root / "train.jsonl").write_text(jsonl(t_rows), encoding="utf-8")
    (root / "validation.jsonl").write_text(jsonl([row]), encoding="utf-8")
    (root / "test.jsonl").write_text("", encoding="utf-8")
    (root / "accepted.jsonl").write_text(jsonl([*t_rows, row]), encoding="utf-8")
    counts = {"train": len(t_rows), "validation": 1, "test": 0}
    summary = {
        "purpose": "evaluation_only",
        "splits": counts,
        "source_patient_groups": len({r["patient_id"] for r in [*t_rows, row]}),
    }
    write_json(root / "summary.json", summary)
    _seal_contract(
        root,
        {"contract": version, "scope": scope, "counts": counts},
        with_receipt=with_receipt,
        receipt_extra=summary,
    )
    return root, row


def _make_dolchid_holdout(
    root: Path,
    *,
    case_id: str = "AME_001",
    patient_id: str | None = None,
    exam_id: str | None = None,
    pixel_color: tuple[int, int, int] | int = 120,
    with_adapters: bool = True,
    with_receipt: bool = False,
    split: str = "test",
):
    root.mkdir(parents=True, exist_ok=True)
    img_rel = f"images/{case_id}.png"
    img_path = root / img_rel
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (16, 16), pixel_color).save(img_path)
    raw_dir = root / "raw" / case_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "image.nii.gz").write_bytes(f"synthetic-cbct-{case_id}".encode())
    (raw_dir / "label.nii.gz").write_bytes(f"synthetic-mask-{case_id}".encode())
    findings = "Selected axial CBCT image of the jaw."
    impression = "Jaw lesion centered in the middle row."
    row = {
        "source_id": f"figshare:30156622:v1:{case_id}",
        "patient_id": patient_id or f"DOLCHID:{case_id}",
        "exam_id": exam_id or f"DOLCHID:{case_id}:CBCT",
        "image": img_rel,
        "split": split,
        "instruction": "Describe the jaw lesion.",
        "findings": findings,
        "impression": impression,
        "report": f"Findings: {findings}\nImpression: {impression}",
        "image_sha256": file_sha(img_path),
    }
    partitions = {"train": [], "validation": [], "test": []}
    partitions[split].append(row)
    for part, part_rows in partitions.items():
        (root / f"{part}.jsonl").write_text(jsonl(part_rows), encoding="utf-8")
        if with_adapters:
            for fw in ("trl", "llamafactory"):
                (root / fw).mkdir(exist_ok=True)
                rendered = [export_visual_report({**r, "images": [r["image"]]}, fw) for r in part_rows]
                (root / fw / f"{part}.jsonl").write_text(jsonl(rendered), encoding="utf-8")
    (root / "accepted.jsonl").write_text(jsonl([row]), encoding="utf-8")
    counts = {part: len(part_rows) for part, part_rows in partitions.items()}
    summary = {
        "status": "complete",
        "purpose": "evaluation_only",
        "splits": counts,
        "patients": 1,
    }
    write_json(root / "summary.json", summary)
    _seal_contract(
        root,
        {"contract": "dolchid-rrg-cbct-holdout-1", "purpose": "evaluation_only", "counts": counts},
        with_receipt=with_receipt,
        receipt_extra=summary,
    )
    return root, row


def _make_myeloma_holdout(
    root: Path,
    *,
    patient_id: str = "Spinal-Multiple-Myeloma-SEG:M01",
    exam_id: str = "1.2.840.100",
    purpose: str = "myeloma_only_evaluation",
    volume_bytes: bytes = b"synthetic-myeloma-ct",
    with_receipt: bool = False,
):
    root.mkdir(parents=True, exist_ok=True)
    vol_rel = "volumes/m01/ct.nii.gz"
    vol_path = root / vol_rel
    vol_path.parent.mkdir(parents=True, exist_ok=True)
    vol_path.write_bytes(volume_bytes)
    findings = "Within the imaged spine, 1 annotated osteolytic lesion is present."
    impression = "Osteolytic spinal lesion."
    row = {
        "source_id": "Spinal-Multiple-Myeloma-SEG:m01",
        "patient_id": patient_id,
        "exam_id": exam_id,
        "split": "test",
        "images": [vol_rel],
        "modalities": ["CT"],
        "instruction": "Assess the spine CT.",
        "findings": findings,
        "impression": impression,
        "report": f"Findings: {findings}\nImpression: {impression}",
    }
    (root / "train.jsonl").write_text("", encoding="utf-8")
    (root / "validation.jsonl").write_text("", encoding="utf-8")
    (root / "test.jsonl").write_text(jsonl([row]), encoding="utf-8")
    (root / "accepted.jsonl").write_text(jsonl([row]), encoding="utf-8")
    counts = {"train": 0, "validation": 0, "test": 1}
    summary = {
        "status": "partial",
        "purpose": purpose,
        "splits": counts,
        "source_patients": 1,
    }
    write_json(root / "summary.json", summary)
    _seal_contract(
        root,
        {"contract": "myeloma-rrg-holdout-1", "purpose": purpose, "counts": counts},
        with_receipt=with_receipt,
        receipt_extra=summary,
    )
    return root, row


def _make_btxrd_v3_package(root: Path, *, builder_sha: str | None = None):
    root.mkdir(parents=True, exist_ok=True)
    img_rel = "images/sample_0.png"
    img_path = root / img_rel
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (32, 32), 90).save(img_path)
    img_sha = file_sha(img_path)
    ev = {
        "source_id": "btxrd_0",
        "image": img_rel,
        "status": "eligible",
        "source_group": "btxrd-synthetic-group",
        "target_present": True,
        "source_class": "benign",
        "image_identity": {"sha256": img_sha, "pixel_sha256": "a" * 64},
        "regions": [{"box_area_fraction": 0.004, "cell": ["upper", "image-left"]}],
    }
    ev["focus_index"] = btxrd_v3.focus(ev)
    ev["stratum"] = btxrd_v3.stratum(ev)
    rec = btxrd_v3.record(ev, 0)
    views = {"v3_same": ["btxrd_0"], "v3": ["btxrd_0"]}
    stats = {
        "full": btxrd_v3.summary([ev]),
        "reserved": 320,
        "v3_same": btxrd_v3.summary([ev]),
        "v3": btxrd_v3.summary([ev]),
    }
    info = {
        f"medical_vqa_{split}": {
            "file_name": f"llamafactory/{split}.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
            "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"},
        }
        for split in ("train", "validation", "test")
    }
    write_json(root / "dataset_info.json", info)
    write_json(root / "views.json", views)
    write_json(root / "summary.json", stats)
    (root / "DATA_CARD.md").write_text("# Synthetic v3\n", encoding="utf-8")
    (root / "accepted.jsonl").write_text(jsonl([rec]), encoding="utf-8")
    (root / "evidence.jsonl").write_text(jsonl([ev]), encoding="utf-8")
    for fw in ("trl", "llamafactory"):
        (root / fw).mkdir(exist_ok=True)
        (root / fw / "train.jsonl").write_text(jsonl([export_visual_report(rec, fw)]), encoding="utf-8")
        (root / fw / "validation.jsonl").write_text("", encoding="utf-8")
        (root / fw / "test.jsonl").write_text("", encoding="utf-8")
    files = {
        p.relative_to(root).as_posix(): file_sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    manifest = {
        "schema_version": btxrd_v3.NAME,
        "source_pins": {k: hashlib.sha256(k.encode()).hexdigest() for k in btxrd_v3.PINS},
        "source_group": "btxrd-synthetic-group",
        "source_manifest_sha256": "b" * 64,
        "evaluation_pins": {},
        "status": "partial",
        "license": "CC-BY-4.0",
        "seed": btxrd_v3.SEED,
        "patient_count": None,
        "counts": {"train": 1, "validation": 0, "test": 0},
        "prompt_count": len(btxrd_v3.PROMPTS),
        "small_area_upper_exclusive": 0.01,
        "medical_validation": False,
        "builder_sha256": builder_sha if builder_sha is not None else file_sha(Path(btxrd_v3.__file__)),
        "files": files,
    }
    write_json(root / "manifest.json", manifest)
    return root, manifest


def _rehash_btxrd_v3(root: Path, manifest: dict):
    manifest["files"] = {
        p.relative_to(root).as_posix(): file_sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    write_json(root / "manifest.json", manifest)


def _make_qa_package(root: Path, *records):
    samples = [
        qa_fixtures.sample(r, identifier=f"sample-{i}", answer=f"Synthetic answer {i}.")
        for i, r in enumerate(records)
    ]
    export_dataset(samples, list(records), root, {"target_count": max(1, len(records)), "status": "partial"})
    return root


def _make_petwb_index_asset(root: Path, *, patient_group: str = "P900", study_id: str = "S900", vol_bytes: bytes = b"petwb-ct"):
    root.mkdir(parents=True, exist_ok=True)
    vol_dir = root / "volumes" / study_id
    vol_dir.mkdir(parents=True, exist_ok=True)
    vol_path = vol_dir / "ct.nii.gz"
    vol_path.write_bytes(vol_bytes)
    write_json(vol_dir / "receipt.json", {
        "study_id": study_id,
        "files": {"ct.nii.gz": {"sha256": file_sha(vol_path), "bytes": len(vol_bytes)}},
    })
    frozen = {study_id: "validation"}
    write_json(root / "audit.json", {"frozen_split": frozen})
    val_row = {
        "study_id": study_id,
        "patient_group": patient_group,
        "images": [f"volumes/{study_id}/ct.nii.gz"],
        "findings": "Synthetic PET/CT finding.",
        "impression": "Synthetic impression.",
    }
    (root / "validation.jsonl").write_text(jsonl([val_row]), encoding="utf-8")
    manifest = {
        "release": "petwb-bone-rrg-v2",
        "split_manifest_sha256": digest(frozen),
        "index_sha256": {"validation.jsonl": file_sha(root / "validation.jsonl")},
    }
    write_json(root / "manifest.json", manifest)
    return root


def _make_rrg_train_package(
    root: Path,
    *,
    patient_id: str = "CancerVerse:T1",
    exam_id: str = "EX_T1",
    volume_bytes: bytes = b"ct-train-vol",
    image_ext: str = ".nii.gz",
    extra_fields: dict | None = None,
):
    root.mkdir(parents=True, exist_ok=True)
    img_rel = f"volumes/t1/img{image_ext}"
    img_path = root / img_rel
    img_path.parent.mkdir(parents=True, exist_ok=True)
    if image_ext in (".png", ".jpg"):
        Image.new("RGB", (16, 16), (20, 40, 60)).save(img_path)
    else:
        img_path.write_bytes(volume_bytes)
    row = {
        "sample_id": "train-1",
        "patient_id": patient_id,
        "exam_id": exam_id,
        "split": "train",
        "images": [img_rel],
        "findings": "Train finding.",
        "impression": "Train impression.",
        "report": "Findings: Train finding.\nImpression: Train impression.",
        **(extra_fields or {}),
    }
    (root / "train.jsonl").write_text(jsonl([row]), encoding="utf-8")
    summary = {"splits": {"train": 1, "validation": 0, "test": 0}}
    write_json(root / "summary.json", summary)
    files = {
        p.relative_to(root).as_posix(): file_sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    write_json(root / "manifest.json", {"version": "bone-rrg-ct-training-research-v1", "files": files})
    write_json(root.with_suffix(".validation.json"), {
        "manifest_sha256": file_sha(root / "manifest.json"),
        "splits": summary["splits"],
        "status": "partial",
    })
    return root


# ---------------------------------------------------------------------------
# F22 (#12): rrg_history.record_images + 3D/CBCT RRG holdout unification
# ---------------------------------------------------------------------------


def test_record_images_supports_plural_singular_nested_and_rejects_invalid():
    assert record_images({"images": ["a.png", "b.png"]}) == ["a.png", "b.png"]
    assert record_images({"images": ("a.png",)}) == ["a.png"]
    assert record_images({"image": "single.png"}) == ["single.png"]
    assert record_images({"input": {"image": "nested.png"}}) == ["nested.png"]
    assert record_images({"images": [], "image": "fallback.png"}) == ["fallback.png"]
    assert record_images({"images": ["", None], "image": "fallback.png"}) == ["fallback.png"]
    assert record_images({"images": "not-a-list", "image": "ok.png"}) == ["ok.png"]
    assert record_images({"image": "   ", "input": {"image": "nested.png"}}) == ["nested.png"]
    assert record_images({"image": 123, "input": {"image": ""}}) == []
    assert record_images({"input": "bad"}) == []
    assert record_images("not-a-dict") == []
    assert record_images({}) == []


def test_bone_3d_holdout_chinese_headings_and_optional_instruction(tmp_path):
    pkg, _ = _make_bone_3d_holdout(tmp_path / "benchmarks" / "bone-rrg-3d-holdout-v2", language="zh")
    res_rrg = verify_report_release(pkg)
    res_exp = verify_export(pkg)
    assert res_rrg["status"] == "passed" and res_rrg["patients"] == 1
    assert res_exp == res_rrg
    overlap = audit_overlap(pkg)
    assert overlap["cross_split_pairs_with_overlap"] == 0
    assert overlap["packages"][0]["splits"]["validation"]["rows_with_prompt"] == 0

    # Tampered Chinese heading rejected
    row = read_json(pkg / "validation.jsonl")
    row["report"] = f"Findings: {row['findings']}\nImpression: {row['impression']}"
    (pkg / "validation.jsonl").write_text(jsonl([row]), encoding="utf-8")
    (pkg / "accepted.jsonl").write_text(jsonl([row]), encoding="utf-8")
    _seal_contract(pkg, {"contract": "bone-rrg-3d-holdout-2", "scope": "local_noncommercial_evaluation",
                         "counts": {"train": 0, "validation": 1, "test": 0}})
    with pytest.raises(ValueError, match="report differs"):
        verify_report_release(pkg)

    # Unsupported report_language rejected
    pkg2, row2 = _make_bone_3d_holdout(tmp_path / "benchmarks" / "bone-rrg-3d-badlang", language="en")
    row2["report_language"] = "fr"
    (pkg2 / "validation.jsonl").write_text(jsonl([row2]), encoding="utf-8")
    (pkg2 / "accepted.jsonl").write_text(jsonl([row2]), encoding="utf-8")
    _seal_contract(pkg2, {"contract": "bone-rrg-3d-holdout-2", "scope": "local_noncommercial_evaluation",
                          "counts": {"train": 0, "validation": 1, "test": 0}})
    with pytest.raises(ValueError, match="report language"):
        verify_report_release(pkg2)

    # Train row rejected on holdout
    bad_train = {**row2, "source_id": "src:T", "patient_id": "CancerVerse:T", "exam_id": "T",
                 "split": "train", "report_language": "en"}
    pkg3, _ = _make_bone_3d_holdout(tmp_path / "benchmarks" / "bone-rrg-3d-train", train_rows=[bad_train])
    with pytest.raises(ValueError, match="evaluation data cannot include training"):
        verify_report_release(pkg3)

    # Missing/non-eval scope rejected
    pkg4, _ = _make_bone_3d_holdout(tmp_path / "benchmarks" / "bone-rrg-3d-scope", scope="training")
    with pytest.raises(ValueError, match="evaluation scope"):
        verify_report_release(pkg4)


def test_dolchid_holdout_singular_image_raw_nifti_and_history_audit(tmp_path):
    data_root = tmp_path / "datasets"
    pkg, row = _make_dolchid_holdout(data_root / "benchmarks" / "dolchid-rrg-cbct-holdout-v1", with_receipt=True)
    assert verify_report_release(pkg)["status"] == "passed"
    assert verify_export(pkg)["status"] == "passed"
    assert audit_overlap(pkg, pixels=True)["cross_split_pairs_with_overlap"] == 0

    write_json(data_root / "catalog.json", {"assets": []})
    reg = register_release(
        data_root, pkg, asset_id="dolchid", purpose="evaluation_only", license_name="CC-BY-4.0"
    )
    assert reg["source_patient_groups"] == 1
    history = index_rrg_history(data_root, tmp_path / "runs")
    img_sha = read_json(pkg / "manifest.json")["artifacts"][row["image"]]
    assert img_sha in excluded_images(history, "train")

    # Bidirectional audit detects same patient
    other, _ = _make_dolchid_holdout(data_root / "benchmarks" / "dolchid-rrg-cbct-holdout-dup", pixel_color=200)
    assert audit_rrg_history(other, data_root, tmp_path / "runs")["conflicts_by_split"] == {"test": 1}

    # Tampered trl adapter rejected
    (pkg / "trl" / "test.jsonl").write_text("", encoding="utf-8")
    _seal_contract(pkg, {"contract": "dolchid-rrg-cbct-holdout-1", "purpose": "evaluation_only",
                         "counts": {"train": 0, "validation": 0, "test": 1}},
                   with_receipt=True, receipt_extra=read_json(pkg / "summary.json"))
    with pytest.raises(ValueError, match="adapter"):
        verify_report_release(pkg)

    # Missing llamafactory when trl is present rejected
    pkg2, _ = _make_dolchid_holdout(tmp_path / "partial-fw", with_adapters=True)
    for f in (pkg2 / "llamafactory").iterdir():
        f.unlink()
    (pkg2 / "llamafactory").rmdir()
    _seal_contract(pkg2, {"contract": "dolchid-rrg-cbct-holdout-1", "purpose": "evaluation_only",
                          "counts": {"train": 0, "validation": 0, "test": 1}})
    with pytest.raises(ValueError, match="adapter"):
        verify_report_release(pkg2)


def test_myeloma_holdout_purpose_and_registration(tmp_path):
    data_root = tmp_path / "datasets"
    pkg, _ = _make_myeloma_holdout(data_root / "benchmarks" / "myeloma-rrg-holdout-v1", with_receipt=True)
    assert verify_report_release(pkg)["status"] == "passed"
    assert verify_export(pkg)["status"] == "passed"
    assert audit_overlap(pkg)["cross_split_pairs_with_overlap"] == 0

    write_json(data_root / "catalog.json", {"assets": []})
    with pytest.raises(ValueError, match="evaluation-only"):
        register_release(data_root, pkg, asset_id="myeloma_bad", purpose="train_only", license_name="CC-BY-4.0")
    rec = register_release(
        data_root, pkg, asset_id="myeloma", purpose="myeloma_only_evaluation", license_name="CC-BY-4.0"
    )
    assert rec["purpose"] == "myeloma_only_evaluation"

    # Non-eval purpose rejected
    bad_pkg, _ = _make_myeloma_holdout(tmp_path / "myeloma-bad", purpose="research")
    with pytest.raises(ValueError, match="evaluation-only"):
        verify_report_release(bad_pkg)


def test_conflicting_version_contract_and_files_artifacts_rejected(tmp_path):
    pkg, _ = _make_myeloma_holdout(tmp_path / "conflict-ver")
    manifest = read_json(pkg / "manifest.json")
    manifest["version"] = "other-release-v1"
    write_json(pkg / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Conflicting"):
        verify_report_release(pkg)
    with pytest.raises(ValueError, match="Conflicting"):
        verify_export(pkg)

    pkg2, _ = _make_myeloma_holdout(tmp_path / "conflict-files")
    manifest2 = read_json(pkg2 / "manifest.json")
    manifest2["files"] = {"extra.txt": "0" * 64}
    write_json(pkg2 / "manifest.json", manifest2)
    with pytest.raises(ValueError, match="Conflicting"):
        verify_report_release(pkg2)
    with pytest.raises(ValueError, match="Conflicting"):
        verify_export(pkg2)


# ---------------------------------------------------------------------------
# F22 (#12): Portable btxrd_v3.verify + data_root + fail-closed replay
# ---------------------------------------------------------------------------


def test_btxrd_v3_portable_verify_isolated_and_routes(tmp_path):
    pkg, _ = _make_btxrd_v3_package(tmp_path / "isolated" / "btxrd-xr-rrg-v3", builder_sha="0" * 64)
    direct = btxrd_v3.verify(pkg, portable=True)
    assert direct["valid"] is True
    assert direct["scope"] == "portable_package_integrity"
    assert direct["source_replay_verified"] is False
    assert direct["builder_sha256_matched"] is False

    routed = verify_report_release(pkg)
    assert routed["scope"] == "portable_package_integrity"
    assert routed["source_replay_verified"] is False
    assert routed["builder_sha256_matched"] is False
    assert verify_export(pkg)["scope"] == "portable_package_integrity"
    assert audit_overlap(pkg, pixels=True)["cross_split_pairs_with_overlap"] == 0

    pkg_match, _ = _make_btxrd_v3_package(tmp_path / "match" / "btxrd-xr-rrg-v3")
    assert btxrd_v3.verify(pkg_match, portable=True)["builder_sha256_matched"] is True

    # portable=True refused for materialize(verify_only=False)
    with pytest.raises(ValueError, match="only supported for verification"):
        btxrd_v3.materialize(pkg_match, verify_only=False, portable=True)

    # portable=False remains fail-closed when external deps absent
    custom_root = tmp_path / "custom_datasets"
    custom_root.mkdir()
    with pytest.raises(FileNotFoundError) as exc_info:
        btxrd_v3.verify(pkg_match, data_root=custom_root, portable=False)
    assert str(custom_root) in str(exc_info.value)


@pytest.mark.parametrize("tamper", [
    "byte", "extra_file", "hidden_file", "symlink", "counts",
    "accepted_prompt", "evidence_stratum", "views", "summary",
    "dataset_info", "trl", "llamafactory", "source_pins", "manifest_self",
])
def test_btxrd_v3_portable_rejects_tampering(tmp_path, tamper):
    pkg, manifest = _make_btxrd_v3_package(tmp_path / f"v3-{tamper}")
    if tamper == "byte":
        (pkg / "DATA_CARD.md").write_text("tampered\n", encoding="utf-8")
    elif tamper == "extra_file":
        (pkg / "extra.txt").write_text("x", encoding="utf-8")
    elif tamper == "hidden_file":
        (pkg / ".hidden").write_text("x", encoding="utf-8")
    elif tamper == "symlink":
        outside = tmp_path / "outside.txt"
        outside.write_text("x", encoding="utf-8")
        (pkg / "link.txt").symlink_to(outside)
    elif tamper == "counts":
        manifest["counts"]["train"] = 2
        write_json(pkg / "manifest.json", manifest)
    elif tamper == "accepted_prompt":
        rec = read_json(pkg / "accepted.jsonl")
        rec["instruction"] = "Tampered prompt"
        (pkg / "accepted.jsonl").write_text(jsonl([rec]), encoding="utf-8")
        _rehash_btxrd_v3(pkg, manifest)
    elif tamper == "evidence_stratum":
        ev = read_json(pkg / "evidence.jsonl")
        ev["stratum"] = "large"
        (pkg / "evidence.jsonl").write_text(jsonl([ev]), encoding="utf-8")
        _rehash_btxrd_v3(pkg, manifest)
    elif tamper == "views":
        write_json(pkg / "views.json", {"v3_same": ["missing"], "v3": ["btxrd_0"]})
        _rehash_btxrd_v3(pkg, manifest)
    elif tamper == "summary":
        s = read_json(pkg / "summary.json")
        s["full"]["positive"] = 99
        write_json(pkg / "summary.json", s)
        _rehash_btxrd_v3(pkg, manifest)
    elif tamper == "dataset_info":
        write_json(pkg / "dataset_info.json", {"wrong": {}})
        _rehash_btxrd_v3(pkg, manifest)
    elif tamper == "trl":
        (pkg / "trl" / "train.jsonl").write_text("", encoding="utf-8")
        _rehash_btxrd_v3(pkg, manifest)
    elif tamper == "llamafactory":
        (pkg / "llamafactory" / "test.jsonl").write_text(jsonl([{"x": 1}]), encoding="utf-8")
        _rehash_btxrd_v3(pkg, manifest)
    elif tamper == "source_pins":
        manifest["source_pins"]["parent"] = "not-hex"
        write_json(pkg / "manifest.json", manifest)
    elif tamper == "manifest_self":
        manifest["files"]["manifest.json"] = "0" * 64
        write_json(pkg / "manifest.json", manifest)
    with pytest.raises(ValueError):
        btxrd_v3.verify(pkg, portable=True)


# ---------------------------------------------------------------------------
# F23: catalog_audit + CLI audit-catalog
# ---------------------------------------------------------------------------


def test_catalog_audit_clean_complete_and_nifti_skipped(tmp_path, capsys):
    data_root = tmp_path / "data"
    eval_pkg, _ = _make_bone_3d_holdout(
        data_root / "benchmarks" / "bone-rrg-3d-holdout-v2",
        patient_id="CancerVerse:E1",
        exam_id="EX_E1",
        volume_bytes=b"eval-vol-bytes",
    )
    train_pkg = _make_rrg_train_package(
        data_root / "releases" / "bone-rrg-ct-training-research-v1",
        patient_id="CancerVerse:T1",
        exam_id="EX_T1",
        volume_bytes=b"train-vol-bytes",
    )
    catalog = data_root / "catalog.json"
    write_json(catalog, {"assets": [
        {
            "id": "CANARY_EVAL_ASSET_ID",
            "path": "benchmarks/bone-rrg-3d-holdout-v2",
            "purpose": "evaluation_only",
            "splits": {"train": 0, "validation": 1, "test": 0},
            "manifest_sha256": file_sha(eval_pkg / "manifest.json"),
        },
        {
            "id": "CANARY_TRAIN_ASSET_ID",
            "path": "releases/bone-rrg-ct-training-research-v1",
            "purpose": "train_only",
            "splits": {"train": 1, "validation": 0, "test": 0},
            "manifest_sha256": file_sha(train_pkg / "manifest.json"),
        },
    ]})
    assert cli_main(["audit-catalog", str(catalog), "--pixels"]) == 0
    raw = capsys.readouterr().out
    result = json.loads(raw)
    assert result["version"] == CATALOG_AUDIT_VERSION
    assert result["summary"]["complete"] is True
    assert result["summary"]["assets_verified"] == 2
    assert result["summary"]["cross_purpose_leak_pairs"] == 0
    assert result["summary"]["nifti_images_skipped"] == 2
    for canary in ("CANARY_EVAL_ASSET_ID", "CANARY_TRAIN_ASSET_ID", "CancerVerse:E1", "EX_E1", str(tmp_path)):
        assert canary not in raw


def test_catalog_audit_detects_byte_pixel_patient_exam_doc_leaks_without_canaries(record_factory, tmp_path, capsys):
    # 1) Pixel-only leak (reencoded PNG)
    d1 = tmp_path / "pixel"
    orig = record_factory("p1", split="train")
    reenc = qa_fixtures._encoded_copy(orig.images[0], tmp_path / "reenc.png")
    eval_rec = record_factory("p2", split="test", patient="CANARY_PAT_99", images=[reenc], source="other")
    train_qa = _make_qa_package(d1 / "releases" / "qa-train", orig)
    eval_qa = _make_qa_package(d1 / "benchmarks" / "qa-eval", eval_rec)
    cat1 = d1 / "catalog.json"
    write_json(cat1, {"assets": [
        {"id": "CANARY_ID_A", "path": "releases/qa-train", "purpose": "training",
         "manifest_sha256": file_sha(train_qa / "manifest.json")},
        {"id": "CANARY_ID_B", "path": "benchmarks/qa-eval", "purpose": "evaluation_only",
         "manifest_sha256": file_sha(eval_qa / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat1)]) == 0
    capsys.readouterr()
    assert cli_main(["audit-catalog", str(cat1), "--pixels"]) == 2
    out1 = capsys.readouterr().out
    assert json.loads(out1)["cross_purpose_leaks"][0]["shared_counts"]["pixels"] == 1
    assert "CANARY_PAT_99" not in out1 and "CANARY_ID_A" not in out1 and str(tmp_path) not in out1

    # 2) Legacy GRAZ patient_key leak
    d2 = tmp_path / "patient"
    t2 = _make_rrg_train_package(d2 / "releases" / "train-graz", patient_id="graz:14825193:v2:patient:0005",
                                 exam_id="EXA", volume_bytes=b"v1")
    e2, _ = _make_bone_3d_holdout(d2 / "benchmarks" / "eval-graz", patient_id="GRAZPEDWRI-DX:5",
                                  exam_id="EXB", volume_bytes=b"v2")
    cat2 = d2 / "catalog.json"
    write_json(cat2, {"assets": [
        {"path": "releases/train-graz", "purpose": "train_only", "manifest_sha256": file_sha(t2 / "manifest.json")},
        {"path": "benchmarks/eval-graz", "purpose": "evaluation_only", "manifest_sha256": file_sha(e2 / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat2)]) == 2
    assert json.loads(capsys.readouterr().out)["cross_purpose_leaks"][0]["shared_counts"]["patient"] == 1

    # 3) Byte + exam leak between petwb index_sha256 and bone-rrg-3d-holdout
    d3 = tmp_path / "petwb"
    pet = _make_petwb_index_asset(d3 / "benchmarks" / "petwb-bone-rrg-v2", patient_group="P77", study_id="S77",
                                  vol_bytes=b"shared-ct")
    tr3 = _make_rrg_train_package(d3 / "releases" / "tr3", patient_id="PETWB-REP:P99", exam_id="S77",
                                  volume_bytes=b"shared-ct")
    cat3 = d3 / "catalog.json"
    write_json(cat3, {"assets": [
        {"path": "benchmarks/petwb-bone-rrg-v2", "purpose": "evaluation_only",
         "manifest_sha256": file_sha(pet / "manifest.json")},
        {"path": "releases/tr3", "purpose": "training", "manifest_sha256": file_sha(tr3 / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat3), "--pixels"]) == 2
    res3 = json.loads(capsys.readouterr().out)
    assert res3["cross_purpose_leaks"][0]["shared_counts"]["bytes"] == 1
    assert res3["cross_purpose_leaks"][0]["shared_counts"]["exam"] == 1
    assert res3["summary"]["nifti_images_skipped"] == 1

    # 4) Global DOI + PMCID leak (zero false collision on unrelated numeric patient IDs)
    d4 = tmp_path / "docs"
    t4 = _make_rrg_train_package(
        d4 / "releases" / "t4", patient_id="1", exam_id="E1", volume_bytes=b"t4",
        extra_fields={"doi": "https://dx.doi.org/10.5555/CANARYDOI", "pmcid": "PMC000777"},
    )
    e4, _ = _make_bone_3d_holdout(d4 / "benchmarks" / "e4", patient_id="Other:1", exam_id="Other:E1", volume_bytes=b"e4")
    e4_row = read_json(e4 / "validation.jsonl")
    e4_row["source_url"] = "https://pmc.ncbi.nlm.nih.gov/articles/PMC777/"
    e4_row["document_keys"] = ["doi:10.5555/canarydoi"]
    (e4 / "validation.jsonl").write_text(jsonl([e4_row]), encoding="utf-8")
    (e4 / "accepted.jsonl").write_text(jsonl([e4_row]), encoding="utf-8")
    _seal_contract(e4, {"contract": "bone-rrg-3d-holdout-2", "scope": "local_noncommercial_evaluation",
                        "counts": {"train": 0, "validation": 1, "test": 0}})
    cat4 = d4 / "catalog.json"
    write_json(cat4, {"assets": [
        {"path": "releases/t4", "purpose": "training", "manifest_sha256": file_sha(t4 / "manifest.json")},
        {"path": "benchmarks/e4", "purpose": "evaluation_only", "manifest_sha256": file_sha(e4 / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat4)]) == 2
    out4 = capsys.readouterr().out
    counts4 = json.loads(out4)["cross_purpose_leaks"][0]["shared_counts"]
    assert counts4["document"] == 2
    assert counts4["patient"] == 0
    assert "CANARYDOI" not in out4 and "PMC777" not in out4


def test_catalog_audit_mixed_qa_conflicts_missing_pin_mismatch_unverifiable_and_traversal(record_factory, tmp_path, capsys):
    # Mixed QA package whose train split leaks into eval holdout
    d_mix = tmp_path / "mix"
    tr = record_factory("m-train", split="train")
    ev = record_factory("m-test", split="test")
    mix_pkg = _make_qa_package(d_mix / "releases" / "mixed", tr, ev)
    dolchid, _ = _make_dolchid_holdout(d_mix / "benchmarks" / "dolchid-rrg-cbct-holdout-v1")
    # Put matching bytes in dolchid image
    (dolchid / "images" / "AME_001.png").write_bytes(Path(tr.images[0].path).read_bytes())
    _seal_contract(dolchid, {"contract": "dolchid-rrg-cbct-holdout-1", "purpose": "evaluation_only",
                             "counts": {"train": 0, "validation": 0, "test": 1}})
    cat_mix = d_mix / "catalog.json"
    write_json(cat_mix, {"assets": [
        {"path": "releases/mixed", "purpose": "mixed", "manifest_sha256": file_sha(mix_pkg / "manifest.json")},
        {"path": "benchmarks/dolchid-rrg-cbct-holdout-v1", "purpose": "evaluation_only",
         "manifest_sha256": file_sha(dolchid / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat_mix)]) == 2
    mix_out = json.loads(capsys.readouterr().out)
    assert mix_out["summary"]["purpose_counts"]["mixed"] == 1
    assert mix_out["cross_purpose_leaks"][0]["shared_counts"]["bytes"] == 1

    # Purpose-split conflict (eval asset declaring train rows) -> exit 2
    d_conf = tmp_path / "conflict"
    tr_pkg = _make_rrg_train_package(d_conf / "benchmarks" / "bad-eval")
    cat_conf = d_conf / "catalog.json"
    write_json(cat_conf, {"assets": [
        {"path": "benchmarks/bad-eval", "purpose": "evaluation_only",
         "splits": {"train": 1, "validation": 0, "test": 0},
         "manifest_sha256": file_sha(tr_pkg / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat_conf)]) == 2
    assert json.loads(capsys.readouterr().out)["purpose_split_conflicts"]

    # Missing, pin mismatch, corrupt JSON, unsupported layout, symlinked manifest -> exit 1 (never 0!)
    d_inc = tmp_path / "incomplete"
    (d_inc / "corrupt").mkdir(parents=True)
    (d_inc / "corrupt" / "manifest.json").write_text("{CANARY_CORRUPT_JSON", encoding="utf-8")
    (d_inc / "unsupported").mkdir(parents=True)
    write_json(d_inc / "unsupported" / "manifest.json", {"jsonl_sha256": {}})
    (d_inc / "pinbad").mkdir(parents=True)
    write_json(d_inc / "pinbad" / "manifest.json", {"files": {}})
    (d_inc / "symmanifest").mkdir(parents=True)
    outside = tmp_path / "outside-manifest.json"
    write_json(outside, {"files": {}})
    (d_inc / "symmanifest" / "manifest.json").symlink_to(outside)
    cat_inc = d_inc / "catalog.json"
    write_json(cat_inc, {"assets": [
        {"path": "missing_dir", "purpose": "evaluation_only"},
        {"path": "corrupt", "purpose": "evaluation_only"},
        {"path": "unsupported", "purpose": "evaluation_only"},
        {"path": "pinbad", "purpose": "evaluation_only", "manifest_sha256": "0" * 64},
        {"path": "symmanifest", "purpose": "evaluation_only"},
    ]})
    assert cli_main(["audit-catalog", str(cat_inc)]) == 1
    inc_raw = capsys.readouterr().out
    inc = json.loads(inc_raw)
    assert inc["summary"]["complete"] is False
    assert inc["summary"]["assets_missing"] == 1
    assert inc["summary"]["assets_pin_mismatch"] == 1
    assert inc["summary"]["assets_unverifiable"] == 3
    assert "CANARY_CORRUPT_JSON" not in inc_raw

    # Traversal, absolute path, symlinked catalog, and --workers without --pixels
    for bad_path in ("../CANARY_TRAV", "/etc/passwd"):
        bad_cat = tmp_path / f"bad-{hash(bad_path)}.json"
        write_json(bad_cat, {"assets": [{"path": bad_path, "purpose": "evaluation_only"}]})
        with pytest.raises(ValueError):
            audit_catalog(bad_cat)
        assert cli_main(["audit-catalog", str(bad_cat)]) == 1
        err = capsys.readouterr().err
        assert "CANARY_TRAV" not in err and "/etc/passwd" not in err

    sym_cat = tmp_path / "sym-catalog.json"
    sym_cat.symlink_to(cat_inc)
    assert cli_main(["audit-catalog", str(sym_cat)]) == 1
    assert capsys.readouterr().err

    assert cli_main(["audit-catalog", str(cat_inc), "--workers", "2"]) == 1
    assert "--pixels" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# F24: framework_validation._trl_batches fast Arrow alignment
# ---------------------------------------------------------------------------


def _install_fake_trl(monkeypatch, captured):
    class Tokens(list):
        def tolist(self):
            return list(self)

    class Collator:
        def __init__(self, **kwargs):
            captured["collator_kwargs"] = kwargs

        def __call__(self, batch_rows):
            captured["rows"] = batch_rows
            return {"rows": batch_rows}

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            return "".join(str(m) for m in messages)

        def __call__(self, **kwargs):
            return {"input_ids": [Tokens([1, 2])]}

    monkeypatch.setitem(sys.modules, "trl.trainer.sft_trainer",
                        SimpleNamespace(DataCollatorForVisionLanguageModeling=Collator))
    return Processor()


def test_trl_batches_relative_absolute_empty_heterogeneous_and_errors(tmp_path, monkeypatch):
    captured = {}
    processor = _install_fake_trl(monkeypatch, captured)

    # Heterogeneous rows with relative paths
    pkg = tmp_path / "pkg"
    (pkg / "trl").mkdir(parents=True)
    img_a = pkg / "a.png"
    img_b = pkg / "b.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(img_a)
    Image.new("RGB", (8, 8), (40, 50, 60)).save(img_b)
    (pkg / "trl" / "train.jsonl").write_text("\n".join([
        json.dumps({"images": ["a.png"], "prompt": ["p1"], "completion": ["c1"]}),
        json.dumps({"images": ["b.png"], "prompt": ["p2"], "completion": ["c2"], "only_in_row_2": "hello"}),
    ]) + "\n", encoding="utf-8")
    collate = fv._trl_batches(pkg, processor)
    batch, expected, count = collate(10)
    assert count == 2 and len(expected) == 2
    assert batch["rows"][0]["only_in_row_2"] is None
    assert batch["rows"][1]["only_in_row_2"] == "hello"

    # adapter_scratch absolute paths
    scratch = tmp_path / "scratch"
    (scratch / "trl").mkdir(parents=True)
    (scratch / "trl" / "train.jsonl").write_text(
        json.dumps({"images": [str(img_a.absolute())], "prompt": ["p1"], "completion": ["c1"]}) + "\n",
        encoding="utf-8",
    )
    batch_abs, _, count_abs = fv._trl_batches(scratch, processor)(5)
    assert count_abs == 1 and len(batch_abs["rows"][0]["images"]) == 1

    # Empty rows construct empty Arrow table cleanly
    empty_pkg = tmp_path / "empty"
    (empty_pkg / "trl").mkdir(parents=True)
    (empty_pkg / "trl" / "train.jsonl").write_text("", encoding="utf-8")
    batch_empty, expected_empty, count_empty = fv._trl_batches(empty_pkg, processor)(5)
    assert count_empty == 0 and expected_empty == [] and batch_empty["rows"] == []

    # Relative traversal rejected
    trav_pkg = tmp_path / "trav"
    (trav_pkg / "trl").mkdir(parents=True)
    (trav_pkg / "trl" / "train.jsonl").write_text(
        json.dumps({"images": ["../pkg/a.png"], "prompt": ["p"], "completion": ["c"]}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="traverse"):
        fv._trl_batches(trav_pkg, processor)

    # Symlink escape rejected
    sym_pkg = tmp_path / "sym"
    (sym_pkg / "trl").mkdir(parents=True)
    (sym_pkg / "escape.png").symlink_to(img_a)
    (sym_pkg / "trl" / "train.jsonl").write_text(
        json.dumps({"images": ["escape.png"], "prompt": ["p"], "completion": ["c"]}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="symlink"):
        fv._trl_batches(sym_pkg, processor)

    # Malformed JSONL, non-dict row, missing/non-list images, non-str item
    for bad_content in (
        "{not-json\n",
        "[]\n",
        json.dumps({"prompt": ["p"], "completion": ["c"]}) + "\n",
        json.dumps({"images": "a.png", "prompt": ["p"], "completion": ["c"]}) + "\n",
        json.dumps({"images": [123], "prompt": ["p"], "completion": ["c"]}) + "\n",
    ):
        bad_pkg = tmp_path / f"bad-{abs(hash(bad_content))}"
        (bad_pkg / "trl").mkdir(parents=True)
        (bad_pkg / "trl" / "train.jsonl").write_text(bad_content, encoding="utf-8")
        with pytest.raises(ValueError):
            fv._trl_batches(bad_pkg, processor)


def test_trl_batches_imports_neither_pydantic_nor_export(tmp_path):
    pkg = tmp_path / "iso"
    (pkg / "trl").mkdir(parents=True)
    Image.new("RGB", (8, 8), (0, 0, 255)).save(pkg / "blue.png")
    (pkg / "trl" / "train.jsonl").write_text(
        json.dumps({"images": ["blue.png"], "prompt": ["p"], "completion": ["c"]}) + "\n", encoding="utf-8"
    )
    script = "\n".join([
        "import sys, types",
        "from pathlib import Path",
        "from finetune_data_lab import framework_validation as fv",
        "class C:",
        "    def __init__(self, **kw): pass",
        "    def __call__(self, rows): return {'rows': rows}",
        "sys.modules['trl.trainer.sft_trainer'] = types.SimpleNamespace(DataCollatorForVisionLanguageModeling=C)",
        f"fv._trl_batches(Path({str(pkg)!r}), object())",
        "assert 'pydantic' not in sys.modules, 'pydantic was imported'",
        "assert 'finetune_data_lab.export' not in sys.modules, 'export was imported'",
        "print('ISOLATED_OK')",
    ])
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "ISOLATED_OK" in proc.stdout


# ---------------------------------------------------------------------------
# F25: export.export_messages_view
# ---------------------------------------------------------------------------


def _dir_snapshot(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): file_sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_export_messages_view_openai_ms_swift_readonly_and_output_guards(record_factory, tmp_path):
    rec = record_factory("mv1", split="train")
    pkg = _make_qa_package(tmp_path / "pkg", rec)
    before = _dir_snapshot(pkg)

    openai_rows = export_messages_view(pkg, "train", format="openai")
    assert len(openai_rows) == 1
    rel_img = openai_rows[0]["messages"][0]["content"][0]["image_url"]["url"]
    assert not Path(rel_img).is_absolute() and str(tmp_path) not in json.dumps(openai_rows)
    assert openai_rows[0]["messages"][0]["content"][0]["type"] == "image_url"
    assert openai_rows[0]["messages"][0]["content"][1]["type"] == "text"
    assert openai_rows[0]["messages"][1]["role"] == "assistant"

    swift_out = tmp_path / "views" / "swift_train.jsonl"
    swift_rows = export_messages_view(pkg, "train", format="ms_swift", output_path=swift_out)
    assert swift_rows[0]["messages"][0]["content"].startswith("<image>")
    assert swift_rows[0]["images"] == [rel_img]
    assert json.loads(swift_out.read_text(encoding="utf-8").splitlines()[0]) == swift_rows[0]
    assert _dir_snapshot(pkg) == before

    # Invalid split/format
    with pytest.raises(ValueError, match="split"):
        export_messages_view(pkg, "dev")
    with pytest.raises(ValueError, match="format"):
        export_messages_view(pkg, "train", format="unknown")  # type: ignore[arg-type]

    # Refuse writing inside package (direct, relative .., equal, and via symlink)
    for bad_out in (pkg / "nested" / "out.jsonl", pkg / "trl" / ".." / "out.jsonl", pkg):
        with pytest.raises(ValueError, match="outside"):
            export_messages_view(pkg, "train", output_path=bad_out)
        assert not (pkg / "nested").exists()
    sym_dir = tmp_path / "sym-into-pkg"
    sym_dir.symlink_to(pkg)
    with pytest.raises(ValueError, match="outside"):
        export_messages_view(pkg, "train", output_path=sym_dir / "leak.jsonl")
    assert _dir_snapshot(pkg) == before

    # Reject image traversal, absolute image path, and malformed prompt/completion
    bad_pkg = tmp_path / "bad-view"
    (bad_pkg / "trl").mkdir(parents=True)
    Image.new("RGB", (8, 8), (1, 2, 3)).save(bad_pkg / "ok.png")
    bad_rows = [
        {"images": ["../pkg/trl/train.jsonl"], "prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "q"}]}],
         "completion": [{"role": "assistant", "content": [{"type": "text", "text": "a"}]}]},
        {"images": [str((bad_pkg / "ok.png").absolute())], "prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "q"}]}],
         "completion": [{"role": "assistant", "content": [{"type": "text", "text": "a"}]}]},
        {"images": ["ok.png"], "prompt": [{"role": "user", "content": [{"type": "text", "text": "missing image"}]}],
         "completion": [{"role": "assistant", "content": [{"type": "text", "text": "a"}]}]},
        {"images": ["ok.png"], "prompt": [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "image"}]}],
         "completion": [{"role": "assistant", "content": [{"type": "text", "text": "a"}]}]},
    ]
    for row in bad_rows:
        (bad_pkg / "trl" / "train.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            export_messages_view(bad_pkg, "train")


def test_extra_edge_cases_contracts_catalog_and_messages_view(tmp_path, capsys):
    # bone-rrg-3d-holdout-1 rejects .png record images
    b1, b1_row = _make_bone_3d_holdout(tmp_path / "b1", version="bone-rrg-3d-holdout-1", language="en")
    (b1 / "slice.png").write_bytes(b"fake-png")
    b1_row["images"] = ["slice.png"]
    (b1 / "validation.jsonl").write_text(jsonl([b1_row]), encoding="utf-8")
    (b1 / "accepted.jsonl").write_text(jsonl([b1_row]), encoding="utf-8")
    _seal_contract(b1, {"contract": "bone-rrg-3d-holdout-1", "scope": "local_noncommercial_evaluation",
                        "counts": {"train": 0, "validation": 1, "test": 0}})
    with pytest.raises(ValueError, match="image type"):
        verify_report_release(b1)

    # dolchid image vs images disagreement rejected
    dol, drow = _make_dolchid_holdout(tmp_path / "dol-mismatch")
    drow["images"] = ["other.png"]
    (dol / "other.png").write_bytes(b"x")
    (dol / "test.jsonl").write_text(jsonl([drow]), encoding="utf-8")
    (dol / "accepted.jsonl").write_text(jsonl([drow]), encoding="utf-8")
    _seal_contract(dol, {"contract": "dolchid-rrg-cbct-holdout-1", "purpose": "evaluation_only",
                         "counts": {"train": 0, "validation": 0, "test": 1}})
    with pytest.raises(ValueError, match="disagree"):
        verify_report_release(dol)

    # myeloma summary vs manifest purpose mismatch rejected
    mye, _ = _make_myeloma_holdout(tmp_path / "mye-mismatch")
    write_json(mye / "summary.json", read_json(mye / "summary.json") | {"purpose": "evaluation_only"})
    _seal_contract(mye, {"contract": "myeloma-rrg-holdout-1", "purpose": "myeloma_only_evaluation",
                         "counts": {"train": 0, "validation": 0, "test": 1}})
    with pytest.raises(ValueError, match="purpose disagree"):
        verify_report_release(mye)

    # catalog_audit unverifiable edge cases: symlinked member, missing petwb audit, missing petwb receipt,
    # member digest mismatch, conflicting files/artifacts
    cat_root = tmp_path / "cat-edges"
    sym_mem = cat_root / "sym_mem"
    sym_mem.mkdir(parents=True)
    ext = tmp_path / "ext.txt"
    ext.write_text("ext", encoding="utf-8")
    (sym_mem / "f.txt").symlink_to(ext)
    write_json(sym_mem / "manifest.json", {"files": {"f.txt": file_sha(ext)}})

    pet_no_audit = _make_petwb_index_asset(cat_root / "pet_no_audit")
    (pet_no_audit / "audit.json").unlink()

    pet_no_rcpt = _make_petwb_index_asset(cat_root / "pet_no_rcpt")
    (pet_no_rcpt / "volumes" / "S900" / "receipt.json").unlink()

    bad_dig = cat_root / "bad_dig"
    bad_dig.mkdir(parents=True)
    (bad_dig / "f.txt").write_bytes(b"actual")
    write_json(bad_dig / "manifest.json", {"files": {"f.txt": "0" * 64}})

    conflict_pins = cat_root / "conflict_pins"
    conflict_pins.mkdir(parents=True)
    write_json(conflict_pins / "manifest.json", {"files": {"a": "0" * 64}, "artifacts": {"b": "0" * 64}})

    edge_cat = cat_root / "catalog.json"
    write_json(edge_cat, {"assets": [
        {"path": "sym_mem", "purpose": "evaluation_only"},
        {"path": "pet_no_audit", "purpose": "evaluation_only"},
        {"path": "pet_no_rcpt", "purpose": "evaluation_only"},
        {"path": "bad_dig", "purpose": "evaluation_only"},
        {"path": "conflict_pins", "purpose": "evaluation_only"},
    ]})
    assert cli_main(["audit-catalog", str(edge_cat)]) == 1
    edge_res = json.loads(capsys.readouterr().out)
    assert edge_res["summary"]["assets_unverifiable"] == 5
    assert edge_res["summary"]["complete"] is False

    # Symlinked asset dir rejected
    sym_asset_root = tmp_path / "sym-asset"
    sym_asset_root.mkdir()
    (sym_asset_root / "linked").symlink_to(bad_dig)
    sym_asset_cat = sym_asset_root / "catalog.json"
    write_json(sym_asset_cat, {"assets": [{"path": "linked", "purpose": "evaluation_only"}]})
    with pytest.raises(ValueError, match="symlink"):
        audit_catalog(sym_asset_cat)

    # export_messages_view multi-image + Unicode + symlinks
    mv = tmp_path / "mv-multi"
    (mv / "trl").mkdir(parents=True)
    Image.new("RGB", (8, 8), (1, 1, 1)).save(mv / "i1.png")
    Image.new("RGB", (8, 8), (2, 2, 2)).save(mv / "i2.png")
    multi_row = {
        "images": ["i1.png", "i2.png"],
        "prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "请描述两张图"}]}],
        "completion": [{"role": "assistant", "content": [{"type": "text", "text": "合成结果"}]}],
    }
    (mv / "trl" / "train.jsonl").write_text(json.dumps(multi_row, ensure_ascii=False) + "\n", encoding="utf-8")
    out_uni = tmp_path / "out-uni.jsonl"
    swift = export_messages_view(mv, "train", format="ms_swift", output_path=out_uni)
    assert swift[0]["messages"][0]["content"] == "<image><image>请描述两张图"
    assert swift[0]["messages"][1]["content"] == "合成结果"
    assert "请描述两张图" in out_uni.read_text(encoding="utf-8")
    openai = export_messages_view(mv, "train", format="openai")
    assert [p["type"] for p in openai[0]["messages"][0]["content"]] == ["image_url", "image_url", "text"]

    sym_pkg = tmp_path / "sym-pkg"
    sym_pkg.symlink_to(mv)
    with pytest.raises(ValueError, match="non-symlink"):
        export_messages_view(sym_pkg, "train")

    (mv / "sym.png").symlink_to(mv / "i1.png")
    sym_img_row = {**multi_row, "images": ["sym.png", "i2.png"]}
    (mv / "trl" / "train.jsonl").write_text(json.dumps(sym_img_row, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="symlink"):
        export_messages_view(mv, "train")


def _seal_qa_dir(root: Path):
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["artifacts"] = {
        p.relative_to(root).as_posix(): file_sha(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != manifest_path
    }
    write_json(manifest_path, manifest)


def test_iteration2_catalog_audit_doc_keys_and_host_checks(record_factory, tmp_path, capsys):
    from finetune_data_lab.catalog_audit import _extract_doc_keys, _is_eval_purpose, _is_train_purpose

    # Unit checks for pmc:/pmcid:/list/legacy URL/spoofed hosts
    assert _extract_doc_keys("pmc:PMC00123") == {"pmcid:PMC123"}
    assert _extract_doc_keys("pmc:PMC00123:fig1") == {"pmcid:PMC123"}
    assert _extract_doc_keys("pmcid: PMC00123") == {"pmcid:PMC123"}
    assert _extract_doc_keys(["pmcid:PMC00123", "pmc:PMC00456:F1"]) == {"pmcid:PMC123", "pmcid:PMC456"}
    assert _extract_doc_keys(["https://pmc.ncbi.nlm.nih.gov/articles/PMC00789/"]) == {"pmcid:PMC789"}
    assert _extract_doc_keys(["https://www.ncbi.nlm.nih.gov/pmc/articles/PMC00321/"]) == {"pmcid:PMC321"}
    assert _extract_doc_keys("https://evil-pmc.ncbi.nlm.nih.gov.example.com/articles/PMC123/") == set()
    assert _extract_doc_keys("https://pmc.ncbi.nlm.nih.gov.evil.invalid/articles/PMC123/") == set()

    # Purpose classification checks (including underscore-bounded negated phrases)
    assert _is_train_purpose("matched_train_only_rrg_sampling_experiment") is True
    assert _is_train_purpose("conventional_ct_bone_findings_report_training_local_research") is True
    assert _is_train_purpose("post_training_benchmark") is False
    assert _is_train_purpose("non_training_evaluation") is False
    assert _is_train_purpose("non_training_research") is False
    assert _is_train_purpose("not_for_training") is False
    assert _is_train_purpose("pretraining") is False
    assert _is_train_purpose("pre_training_corpus") is False
    assert _is_eval_purpose("Evaluation_Only") is True
    assert _is_eval_purpose(" evaluation_only ") is True
    assert _is_eval_purpose("Myeloma_Only_Evaluation") is True

    # End-to-end QA metadata.global_document_keys & group_id="pmc:PMC..." vs holdout
    d_doc = tmp_path / "doc-leak"
    qa_tr = _make_qa_package(d_doc / "releases" / "qa-tr", record_factory("g1", split="train"))
    src_path = qa_tr / "sources.jsonl"
    src_row = read_json(src_path)
    src_row["group_id"] = "pmc:PMC999999"
    src_row["metadata"] = {"global_document_keys": ["pmcid:PMC999999", "doi:10.5555/real-qa-doi"]}
    src_path.write_text(jsonl([src_row]), encoding="utf-8")
    _seal_qa_dir(qa_tr)

    h1, h1_row = _make_bone_3d_holdout(d_doc / "benchmarks" / "h1", patient_id="CancerVerse:A", exam_id="A", volume_bytes=b"h1")
    h1_row["global_document_keys"] = ["pmcid:PMC999999"]
    (h1 / "validation.jsonl").write_text(jsonl([h1_row]), encoding="utf-8")
    (h1 / "accepted.jsonl").write_text(jsonl([h1_row]), encoding="utf-8")
    _seal_contract(h1, {"contract": "bone-rrg-3d-holdout-2", "scope": "local_noncommercial_evaluation",
                        "counts": {"train": 0, "validation": 1, "test": 0}})

    h2, h2_row = _make_bone_3d_holdout(d_doc / "benchmarks" / "h2", patient_id="CancerVerse:B", exam_id="B", volume_bytes=b"h2")
    h2_row["source_id"] = "pmc:PMC999999:fig1"
    (h2 / "validation.jsonl").write_text(jsonl([h2_row]), encoding="utf-8")
    (h2 / "accepted.jsonl").write_text(jsonl([h2_row]), encoding="utf-8")
    _seal_contract(h2, {"contract": "bone-rrg-3d-holdout-2", "scope": "local_noncommercial_evaluation",
                        "counts": {"train": 0, "validation": 1, "test": 0}})

    cat_doc = d_doc / "catalog.json"
    write_json(cat_doc, {"assets": [
        {"path": "releases/qa-tr", "purpose": "matched_train_only_rrg_sampling_experiment",
         "manifest_sha256": file_sha(qa_tr / "manifest.json")},
        {"path": "benchmarks/h1", "purpose": "Evaluation_Only", "manifest_sha256": file_sha(h1 / "manifest.json")},
        {"path": "benchmarks/h2", "purpose": " evaluation_only ", "manifest_sha256": file_sha(h2 / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat_doc)]) == 2
    res = json.loads(capsys.readouterr().out)
    assert res["summary"]["cross_purpose_leak_pairs"] == 2
    assert res["summary"]["leak_counts_by_kind"]["document"] == 2

    # group_id-only leak (no global_document_keys) + spoofed PMC host produces zero leaks
    d_grp = tmp_path / "grp-spoof"
    qa_grp = _make_qa_package(d_grp / "releases" / "qa-grp", record_factory("g2", split="train"))
    g_src = read_json(qa_grp / "sources.jsonl")
    g_src["group_id"] = "pmc:PMC888888"
    g_src["metadata"] = {}
    (qa_grp / "sources.jsonl").write_text(jsonl([g_src]), encoding="utf-8")
    _seal_qa_dir(qa_grp)

    h_leg, h_leg_row = _make_bone_3d_holdout(d_grp / "benchmarks" / "h-leg", patient_id="CancerVerse:L", exam_id="L", volume_bytes=b"hl")
    h_leg_row["url"] = "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC888888/"
    (h_leg / "validation.jsonl").write_text(jsonl([h_leg_row]), encoding="utf-8")
    (h_leg / "accepted.jsonl").write_text(jsonl([h_leg_row]), encoding="utf-8")
    _seal_contract(h_leg, {"contract": "bone-rrg-3d-holdout-2", "scope": "local_noncommercial_evaluation",
                           "counts": {"train": 0, "validation": 1, "test": 0}})

    h_spoof, h_spoof_row = _make_bone_3d_holdout(d_grp / "benchmarks" / "h-spoof", patient_id="CancerVerse:S", exam_id="S", volume_bytes=b"hs")
    h_spoof_row["url"] = "https://evil-pmc.ncbi.nlm.nih.gov.example.com/articles/PMC888888/"
    (h_spoof / "validation.jsonl").write_text(jsonl([h_spoof_row]), encoding="utf-8")
    (h_spoof / "accepted.jsonl").write_text(jsonl([h_spoof_row]), encoding="utf-8")
    _seal_contract(h_spoof, {"contract": "bone-rrg-3d-holdout-2", "scope": "local_noncommercial_evaluation",
                             "counts": {"train": 0, "validation": 1, "test": 0}})

    cat_grp = d_grp / "catalog.json"
    write_json(cat_grp, {"assets": [
        {"path": "releases/qa-grp", "purpose": "training", "manifest_sha256": file_sha(qa_grp / "manifest.json")},
        {"path": "benchmarks/h-leg", "purpose": "post_training_benchmark", "manifest_sha256": file_sha(h_leg / "manifest.json")},
        {"path": "benchmarks/h-spoof", "purpose": "evaluation_only", "manifest_sha256": file_sha(h_spoof / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat_grp)]) == 2
    res_grp = json.loads(capsys.readouterr().out)
    assert res_grp["purpose_split_conflicts"] == []
    assert res_grp["summary"]["cross_purpose_leak_pairs"] == 1
    assert res_grp["cross_purpose_leaks"][0]["right_asset_index"] == 1


def test_iteration2_catalog_dup_ids_petwb_null_patient_and_missing_source(record_factory, tmp_path, capsys):
    # 1) Case/whitespace eval purpose with train rows triggers purpose_split_conflicts
    d_ep = tmp_path / "eval-case"
    tr_ep = _make_rrg_train_package(d_ep / "releases" / "tr-ep")
    cat_ep = d_ep / "catalog.json"
    write_json(cat_ep, {"assets": [
        {"path": "releases/tr-ep", "purpose": "Evaluation_Only", "manifest_sha256": file_sha(tr_ep / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat_ep)]) == 2
    assert json.loads(capsys.readouterr().out)["purpose_split_conflicts"]

    # 2) Duplicate sources.jsonl id rejected -> unverifiable_assets exit 1
    d_dup = tmp_path / "dup-src"
    qa_dup = _make_qa_package(d_dup / "releases" / "qa-dup", record_factory("d1", split="train"))
    src_row = read_json(qa_dup / "sources.jsonl")
    clean_row = {**src_row, "patient_id": "CLEAN", "metadata": {}}
    (qa_dup / "sources.jsonl").write_text(jsonl([src_row, clean_row]), encoding="utf-8")
    _seal_qa_dir(qa_dup)
    cat_dup = d_dup / "catalog.json"
    write_json(cat_dup, {"assets": [
        {"path": "releases/qa-dup", "purpose": "training", "manifest_sha256": file_sha(qa_dup / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat_dup)]) == 1
    dup_res = json.loads(capsys.readouterr().out)
    assert dup_res["unverifiable_assets"] == [{"asset_index": 0, "reason": "duplicate_qa_source_id"}]

    # 3) Duplicate catalog asset path rejected (exit 1 sanitized stderr)
    cat_dup_path = d_dup / "catalog-dup-path.json"
    write_json(cat_dup_path, {"assets": [
        {"path": "releases/qa-dup", "purpose": "training"},
        {"path": "releases/qa-dup", "purpose": "training"},
    ]})
    with pytest.raises(ValueError, match="Duplicate"):
        audit_catalog(cat_dup_path)
    assert cli_main(["audit-catalog", str(cat_dup_path)]) == 1
    assert "qa-dup" not in capsys.readouterr().err

    # 4) petwb empty images: [] and receipt study_id=None rejected -> unverifiable_assets
    d_pet = tmp_path / "pet-bad"
    pet_empty = _make_petwb_index_asset(d_pet / "benchmarks" / "pet-empty")
    erow = read_json(pet_empty / "validation.jsonl")
    erow["images"] = []
    (pet_empty / "validation.jsonl").write_text(jsonl([erow]), encoding="utf-8")
    m_empty = read_json(pet_empty / "manifest.json")
    m_empty["index_sha256"]["validation.jsonl"] = file_sha(pet_empty / "validation.jsonl")
    write_json(pet_empty / "manifest.json", m_empty)

    pet_null = _make_petwb_index_asset(d_pet / "benchmarks" / "pet-null-study")
    rcpt = read_json(pet_null / "volumes" / "S900" / "receipt.json")
    rcpt["study_id"] = None
    write_json(pet_null / "volumes" / "S900" / "receipt.json", rcpt)

    cat_pet = d_pet / "catalog.json"
    write_json(cat_pet, {"assets": [
        {"path": "benchmarks/pet-empty", "purpose": "evaluation_only"},
        {"path": "benchmarks/pet-null-study", "purpose": "evaluation_only"},
    ]})
    assert cli_main(["audit-catalog", str(cat_pet)]) == 1
    pet_res = json.loads(capsys.readouterr().out)
    assert pet_res["unverifiable_assets"] == [
        {"asset_index": 0, "reason": "missing_record_images"},
        {"asset_index": 1, "reason": "index_receipt_study_mismatch"},
    ]

    # 5) patient_id: null falls back to patient_group
    d_pg = tmp_path / "pg-null"
    tr_pg = _make_rrg_train_package(
        d_pg / "releases" / "tr-pg",
        volume_bytes=b"pg1",
        extra_fields={"patient_id": None, "patient_group": "graz:14825193:v2:patient:77"},
    )
    ev_pg, _ = _make_bone_3d_holdout(
        d_pg / "benchmarks" / "ev-pg", patient_id="GRAZPEDWRI-DX:77", exam_id="E77", volume_bytes=b"pg2"
    )
    cat_pg = d_pg / "catalog.json"
    write_json(cat_pg, {"assets": [
        {"path": "releases/tr-pg", "purpose": "training", "manifest_sha256": file_sha(tr_pg / "manifest.json")},
        {"path": "benchmarks/ev-pg", "purpose": "evaluation_only", "manifest_sha256": file_sha(ev_pg / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat_pg)]) == 2
    assert json.loads(capsys.readouterr().out)["cross_purpose_leaks"][0]["shared_counts"]["patient"] == 1

    # 6) Two unrelated QA packages omitting 'source' do NOT collide on raw exam_id="1"
    d_ns = tmp_path / "no-src"
    qa_a = _make_qa_package(d_ns / "releases" / "qa-a", record_factory("ns-a", split="train", source="srcA"))
    sa = read_json(qa_a / "sources.jsonl")
    sa.pop("source")
    sa["exam_id"] = "1"
    (qa_a / "sources.jsonl").write_text(jsonl([sa]), encoding="utf-8")
    _seal_qa_dir(qa_a)
    qa_b = _make_qa_package(d_ns / "benchmarks" / "qa-b", record_factory("ns-b", split="test", source="srcB"))
    sb = read_json(qa_b / "sources.jsonl")
    sb.pop("source")
    sb["exam_id"] = "1"
    (qa_b / "sources.jsonl").write_text(jsonl([sb]), encoding="utf-8")
    _seal_qa_dir(qa_b)
    cat_ns = d_ns / "catalog.json"
    write_json(cat_ns, {"assets": [
        {"path": "releases/qa-a", "purpose": "training", "manifest_sha256": file_sha(qa_a / "manifest.json")},
        {"path": "benchmarks/qa-b", "purpose": "evaluation_only", "manifest_sha256": file_sha(qa_b / "manifest.json")},
    ]})
    assert cli_main(["audit-catalog", str(cat_ns)]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["leak_counts_by_kind"]["exam"] == 0


def test_iteration2_messages_view_outward_symlinks_and_btxrd_v3_hardening(record_factory, tmp_path):
    # export_messages_view rejects existing & dangling outward symlinks residing inside package
    pkg = _make_qa_package(tmp_path / "mv-pkg", record_factory("mv2", split="train"))
    victim = tmp_path / "outside-victim.jsonl"
    victim.write_text("KEEP_ME\n", encoding="utf-8")
    (pkg / "escape_link.jsonl").symlink_to(victim)
    with pytest.raises(ValueError, match="outside"):
        export_messages_view(pkg, "train", output_path=pkg / "escape_link.jsonl")
    assert victim.read_text(encoding="utf-8") == "KEEP_ME\n"

    dangling_target = tmp_path / "must-not-exist.jsonl"
    (pkg / "dangling_link.jsonl").symlink_to(dangling_target)
    with pytest.raises(ValueError, match="outside"):
        export_messages_view(pkg, "train", output_path=pkg / "dangling_link.jsonl")
    assert not dangling_target.exists()

    # Missing image raises ValueError (not FileNotFoundError echoing abs path)
    miss_pkg = tmp_path / "mv-miss"
    (miss_pkg / "trl").mkdir(parents=True)
    (miss_pkg / "trl" / "train.jsonl").write_text(json.dumps({
        "images": ["images/missing.png"],
        "prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "q"}]}],
        "completion": [{"role": "assistant", "content": [{"type": "text", "text": "a"}]}],
    }) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing") as exc_info:
        export_messages_view(miss_pkg, "train")
    assert str(tmp_path) not in str(exc_info.value)

    # btxrd_v3._verify_portable rejects omitted/empty pixel_sha256, invalid source_manifest_sha256, and FIFO
    for bad_pixel in (None, ""):
        v3_pix, m_pix = _make_btxrd_v3_package(tmp_path / f"v3-pix-{'none' if bad_pixel is None else 'empty'}")
        ev = read_json(v3_pix / "evidence.jsonl")
        if bad_pixel is None:
            ev["image_identity"].pop("pixel_sha256")
        else:
            ev["image_identity"]["pixel_sha256"] = ""
        (v3_pix / "evidence.jsonl").write_text(jsonl([ev]), encoding="utf-8")
        _rehash_btxrd_v3(v3_pix, m_pix)
        with pytest.raises(ValueError, match="image_identity"):
            btxrd_v3.verify(v3_pix, portable=True)

    v3_sm, m_sm = _make_btxrd_v3_package(tmp_path / "v3-bad-sm")
    m_sm["source_manifest_sha256"] = "not-a-sha"
    write_json(v3_sm / "manifest.json", m_sm)
    with pytest.raises(ValueError, match="source_manifest_sha256"):
        btxrd_v3.verify(v3_sm, portable=True)

    v3_fifo, _ = _make_btxrd_v3_package(tmp_path / "v3-fifo")
    os.mkfifo(v3_fifo / "rogue.pipe")
    with pytest.raises(ValueError, match="non-regular"):
        btxrd_v3.verify(v3_fifo, portable=True)


@pytest.mark.parametrize("case,match", [
    ("identity_missing", "image_identity"),
    ("identity_none", "image_identity"),
    ("identity_str", "image_identity"),
    ("ref_image_missing", "image path"),
])
def test_iteration3_btxrd_v3_portable_guard_order(tmp_path, case, match):
    pkg, manifest = _make_btxrd_v3_package(tmp_path / f"v3-guard-{case}")
    ev = read_json(pkg / "evidence.jsonl")
    if case == "identity_missing":
        ev.pop("image_identity")
    elif case == "identity_none":
        ev["image_identity"] = None
    elif case == "identity_str":
        ev["image_identity"] = "not-a-dict"
    else:
        ev.pop("image")
    (pkg / "evidence.jsonl").write_text(jsonl([ev]), encoding="utf-8")
    _rehash_btxrd_v3(pkg, manifest)
    with pytest.raises(ValueError, match=match):
        btxrd_v3.verify(pkg, portable=True)
