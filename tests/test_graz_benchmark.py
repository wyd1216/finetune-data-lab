"""Entirely synthetic source archives: never clinical validation fixtures."""
import csv
import hashlib
import io
import json
from pathlib import Path
import struct
import zipfile

import numpy as np
from PIL import Image
import pytest

from finetune_data_lab import graz_benchmark as graz
from finetune_data_lab.benchmark import (COMPARE_PROMPT, INDEPENDENT_PROMPT, IndependentAnswer,
    TextComparison, evaluate_benchmark)
from finetune_data_lab.grayscale16 import render_png16
from finetune_data_lab.models import Judgment, Settings
from finetune_data_lab.storage import digest, read_json, write_json


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False) + "\n").encode()


def archive(payloads):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, payload in payloads.items():
            z.writestr(name, payload)
    raw = stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        members = {i.filename: {"name": i.filename, "flags": i.flag_bits, "method": i.compress_type,
            "crc32": i.CRC, "compressed_size": i.compress_size, "size": i.file_size, "offset": i.header_offset}
            for i in z.infolist()}
        central = raw[z.start_dir:raw.rfind(b"PK\x05\x06")]
    return raw, members, central


def make_raw(tmp_path, *, duplicate=None, missing_polygon=False, bad_polygon=False, failed=False):
    root = tmp_path / "raw"
    root.mkdir()
    def put(name, raw):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    rows = []
    for i in range(1, 15):
        row = dict.fromkeys(graz.COLUMNS, "")
        row.update(filestem=f"{i:04d}_{i:010d}_01_WRI-R1_F010", patient_id=str(i), study_number="1",
            timehash=str(i), gender="F", age="10", laterality="R", projection="1", initial_exam="1")
        if i == 14:
            row["diagnosis_uncertain"] = "1"
        rows.append(row)
    patients = sorted(rows[:-1], key=lambda r: digest(["graz-bonelesion-patients-1", 42, r["patient_id"]]))[:12]
    first, second = [r["filestem"] for r in patients[:2]]
    annotations, images, source_labels = {}, {}, {}
    registry = {"classes": [{"title": "bonelesion", "shape": "polygon"}, {"title": "fracture", "shape": "rectangle"}],
                "tags_images": [], "tags_objects": []}
    annotations["supervisely/meta.json"] = encoded(registry)
    for i, row in enumerate(rows):
        stem = row["filestem"]
        values = np.roll(np.arange(320, dtype=np.uint16).reshape(20, 16) * 200, i + 1, axis=1)
        if stem in (first, second) and duplicate == "display":
            values = np.full((20, 16), 1000 if stem == first else 1001, dtype=np.uint16)
        stream = io.BytesIO()
        Image.fromarray(values).save(stream, format="PNG")
        images[stem + ".png"] = stream.getvalue()
        points = [[2.0, 2.0], [8.0, 2.0], [5.0, 10.0]]
        if bad_polygon and stem == first:
            points[0][0] = 1000
        objects = [{"classTitle": "bonelesion", "description": "", "bitmap": None, "tags": [],
                    "points": {"exterior": points, "interior": []}}]
        if missing_polygon and stem == first:
            objects = []
        annotation = {"tags": [], "description": "", "size": {"height": 20, "width": 16}, "objects": objects}
        annotations[f"supervisely/wrist/ann/{stem}.json"] = encoded(annotation)
        source_labels[f"yolov5/labels/{stem}.txt"] = b"1 0.3 0.3 0.2 0.4\n"
    if duplicate == "native":
        images[second + ".png"] = images[first + ".png"]
    annotation_raw, amembers, _ = archive(annotations | source_labels)
    image_raw, imembers, central = archive(images)
    candidates = [{"filestem": r["filestem"], "source_csv_row": r,
        "zip_member": amembers[f"yolov5/labels/{r['filestem']}.txt"],
        "annotation_sha256": sha(source_labels[f"yolov5/labels/{r['filestem']}.txt"]),
        "labels": [{"class_id": 1, "class_name": "bonelesion", "source_line": "1 0.3 0.3 0.2 0.4",
                    "yolo_normalized_center_xy_wh": [.3, .3, .2, .4]}]} for r in rows]
    selected, counts = graz._source_selection(candidates, {r["filestem"]: r for r in rows})
    source_files = []
    for fid, (name, size, md5) in graz.FILE_PINS.items():
        source_files.append({"id": fid, "name": name, "size": size, "computed_md5": md5,
            "supplied_md5": md5, "download_url": f"https://ndownloader.figshare.com/files/{fid}"})
    source_by_id = {f["id"]: f for f in source_files}
    meta = {"id": 14825193, "version": 2, "files": source_files,
            "license": {"url": "https://creativecommons.org/licenses/by/4.0/"}}
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=graz.COLUMNS)
    writer.writeheader(); writer.writerows(rows)
    values = {name: b"{}\n" for name in graz.SOURCE_NAMES}
    values.update({"graz-v2-metadata.json": encoded(meta), "graz-dataset.csv": text.getvalue().encode(),
        "graz-bonelesion-reference-candidates.jsonl": b"".join(encoded(r) for r in candidates),
        "graz-annotation-zip-members.json": encoded(list(amembers.values()))})
    for name, raw in values.items():
        put("metadata/" + name, raw)
    pins = {name: {"path": "metadata/" + name, "sha256": sha(raw), "bytes": len(raw)} for name, raw in values.items()}
    selection = {"seed": 42, "target_patients": 12, "purpose": "evaluation_only",
        "source_pins": pins, "selected": selected, **counts}
    put("selection.json", encoded(selection))
    selection_sha = sha((root / "selection.json").read_bytes())
    ledger = {"selection_sha256": selection_sha, "attempts": []}
    def ranged(name, data, start, fid):
        size = source_by_id[fid]["size"]
        i = len(ledger["attempts"])
        end = start + len(data) - 1
        put("ranges/" + name, data)
        receipt = {"archive_file_id": fid, "archive_name": source_by_id[fid]["name"], "range_start": start,
            "range_end": end, "bytes": len(data), "sha256": sha(data), "final_request_index": i,
            "whole_archive_md5_verified": False}
        put("ranges/" + name + ".receipt.json", encoded(receipt))
        ledger["attempts"].append({"request_index": i, "status": "complete", "http_status": 206,
            "range_start": start, "range_end": end, "pinned_archive_size": size,
            "response_sha256": sha(data), "body_bytes_read": len(data),
            "response_headers": {"content-range": f"bytes {start}-{end}/{size}"}})
    def packed(name, data, member, fid):
        start = member["offset"]
        header = struct.unpack_from("<4s5H3I2H", data, start)
        size = 30 + header[9] + header[10] + member["compressed_size"]
        ranged(name, data[start:start + size], start, fid)
    ranged("34268828-central-directory.bin", central, image_raw.index(central), 34268828)
    put("directories/34268828.json", encoded({"archive": source_by_id[34268828], "members": list(imembers.values()),
        "directory_sha256": sha(central), "member_count": len(imembers), "whole_archive_md5_verified": False}))
    put("annotations/meta.json", annotations["supervisely/meta.json"])
    packed("annotations-meta.member.bin", annotation_raw, amembers["supervisely/meta.json"], 34268819)
    records = []
    for chosen in selected:
        stem = chosen["filestem"]
        annotation_payload = annotations[f"supervisely/wrist/ann/{stem}.json"]
        annotation = json.loads(annotation_payload)
        image_payload = images[stem + ".png"]
        _, receipt = render_png16(image_payload)
        imember = imembers[stem + ".png"]
        amember = amembers[f"supervisely/wrist/ann/{stem}.json"]
        packed("image-" + stem + ".member.bin", image_raw, imember, 34268828)
        packed("annotation-" + stem + ".member.bin", annotation_raw, amember, 34268819)
        put("images/" + stem + ".png", image_payload)
        put("annotations/" + stem + ".json", annotation_payload)
        records.append({k: chosen[k] for k in ("selection_index", "filestem", "patient_id", "study_number", "source_csv_row")} |
            {"source_yolo_reference": chosen, "purpose": "evaluation_only", "acquisition_status": "failed" if failed and stem == first else "complete",
             "image_path": "images/" + stem + ".png", "annotation_path": "annotations/" + stem + ".json",
             "image_member": {"archive_file_id": 34268828, **imember}, "annotation_member": {"archive_file_id": 34268819, **amember},
             "image": receipt["original"], "annotation": {"sha256": sha(annotation_payload), "bytes": len(annotation_payload),
                "original_json_size": annotation["size"], "bonelesion_objects": annotation["objects"], "all_object_count": len(annotation["objects"])}})
    put("records.jsonl", b"".join(encoded(r) for r in records))
    put("download-ledger.json", encoded(ledger))
    put("acquisition-report.json", encoded({"selection_sha256": selection_sha, "whole_archive_md5_verified": False,
        "selected_patients": 12, "selected_images": 12, "acquired_images": 11 if failed else 12,
        "failed_selected_images": [0] if failed else []}))
    return root


def prepare(tmp_path, **kwargs):
    raw = make_raw(tmp_path, **kwargs)
    output = tmp_path / "prepared"
    report = graz.prepare_graz_benchmark(raw, output, synthetic_fixture=True)
    return raw, output, report


def test_original_reference_pairs_fixed_patient_split_and_portable_rederivation(tmp_path):
    raw, output, report = prepare(tmp_path)
    assert report["cases"] == 24 and report["selected_patients"] == 12
    assert report["eligible_patients_by_split"] == {"calibration": 4, "holdout": 8}
    assert report["clinical_specificity"] is None and report["only_source_positive"] is True
    cases, refs = read_json(output / "cases.json"), read_json(output / "references.json")
    assert {c["candidate_answer"] for c in cases} == {graz.POSITIVE, graz.NEGATIVE}
    assert len({r["patient_group"] for r in refs}) == 12
    for ref in refs:
        pair = [c for c in cases if c["reference_id"] == ref["id"]]
        assert len(pair) == 2 and {c["expected_accept"] for c in pair} == {True, False}
        assert ref["bonelesion_objects"] and ref["original_annotation"]
        assert ref["original_image"]["native_pixel_digest_version"] == "png-u16be-gray-v1"
    manifest = read_json(output / "identity_manifest.json")
    assert manifest["raw_images_version"] == "raw-image-identities-1"
    assert all(set(r) == {"sha256"} for r in manifest["raw_images"])
    assert len(manifest["images"]) == 12
    renamed = tmp_path / "moved"
    output.rename(renamed)
    assert graz.verify_graz_preparation(renamed) == report
    assert (raw / "images" / refs[0]["image_name"]).read_bytes() == (renamed / refs[0]["original_image_path"]).read_bytes()


@pytest.mark.parametrize("duplicate", ["native", "display"])
def test_both_native_and_display_duplicates_quarantine_all_patients(tmp_path, duplicate):
    _, output, report = prepare(tmp_path, duplicate=duplicate)
    assert report["cases"] == 20
    assert len(report["excluded_images"]) == 2
    assert all("duplicate_identity_across_selected_patients" in v for v in report["excluded_images"].values())
    assert len(read_json(output / "identity_manifest.json")["images"]) == 12


@pytest.mark.parametrize("kind", ["raw", "display_bytes", "display_pixels"])
def test_production_overlap_is_quarantined_without_replacing_patient(tmp_path, kind):
    raw = make_raw(tmp_path)
    row = json.loads((raw / "records.jsonl").read_text().splitlines()[0])
    _, receipt = render_png16((raw / row["image_path"]).read_bytes())
    identity = {"sha256": row["image"]["sha256"] if kind == "raw" else receipt["display"]["sha256"] if kind == "display_bytes" else "a" * 64}
    if kind == "display_pixels":
        identity["pixel_sha256"] = receipt["display"]["pixel_sha256"]
    audit = tmp_path / "production.json"
    write_json(audit, {"images": [identity], "provenance": {"fixture": True}})
    report = graz.prepare_graz_benchmark(raw, tmp_path / "prepared", production_identities=audit, synthetic_fixture=True)
    assert report["cases"] == 22 and report["selected_patients"] == 12
    assert report["eligible_patients_by_split"] == {"calibration": 3, "holdout": 8}


def test_absent_polygon_never_becomes_clinical_negative(tmp_path):
    _, _, report = prepare(tmp_path, missing_polygon=True)
    assert report["cases"] == 22
    assert list(report["excluded_images"].values()) == [["no_original_bonelesion_polygon"]]
    assert report["clinical_negative_patients"] == 0


def test_acquisition_failure_retains_fixed_reference_and_missing_reason(tmp_path):
    _, output, report = prepare(tmp_path, failed=True)
    assert report["reference_rows"] == 12 and report["cases"] == 22
    assert read_json(output / "references.json")[0]["excluded_reasons"] == ["original_acquisition_incomplete"]


def test_invalid_polygon_refuses_publication(tmp_path):
    raw = make_raw(tmp_path, bad_polygon=True)
    with pytest.raises(ValueError, match="polygon outside"):
        graz.prepare_graz_benchmark(raw, tmp_path / "out", synthetic_fixture=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("target", ["csv", "selection", "image", "annotation", "receipt", "records", "metadata", "status", "counts"])
def test_corrupt_original_sources_fail_closed(tmp_path, target):
    raw = make_raw(tmp_path)
    first = json.loads((raw / "records.jsonl").read_text().splitlines()[0])
    if target == "csv":
        path = raw / "metadata/graz-dataset.csv"; path.write_bytes(path.read_bytes() + b"tamper")
    elif target == "image":
        path = raw / first["image_path"]; path.write_bytes(path.read_bytes() + b"tamper")
    elif target == "annotation":
        path = raw / first["annotation_path"]; data = read_json(path); data["objects"] = []; write_json(path, data)
    elif target == "selection":
        path = raw / "selection.json"; data = read_json(path); data["selected"].reverse(); write_json(path, data)
    elif target == "receipt":
        path = raw / ("ranges/image-" + first["filestem"] + ".member.bin.receipt.json")
        data = read_json(path); data["sha256"] = "a" * 64; write_json(path, data)
    elif target == "records":
        path = raw / "records.jsonl"; lines = path.read_text().splitlines(); path.write_text("\n".join(lines[:-1]) + "\n")
    elif target == "status":
        path = raw / "records.jsonl"; rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["acquisition_status"] = "unknown"
        path.write_bytes(b"".join(encoded(r) for r in rows))
    elif target == "counts":
        path = raw / "acquisition-report.json"; data = read_json(path); data["acquired_images"] = 11; write_json(path, data)
    else:
        path = raw / "metadata/graz-v2-metadata.json"; data = read_json(path); data["files"][0]["computed_md5"] = "0" * 32; write_json(path, data)
    with pytest.raises(ValueError):
        graz.prepare_graz_benchmark(raw, tmp_path / "out", synthetic_fixture=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("target", ["candidate", "reference", "display", "task", "split"])
def test_rehashed_prepared_changes_cannot_replace_original_references(tmp_path, target):
    _, output, _ = prepare(tmp_path)
    report = read_json(output / "preparation.json")
    if target in ("candidate", "split"):
        cases = read_json(output / "cases.json")
        cases[0]["candidate_answer" if target == "candidate" else "split"] = "fabricated"
        write_json(output / "cases.json", cases); report["case_digest"] = digest(cases)
    elif target == "reference":
        refs = read_json(output / "references.json"); refs[0]["bonelesion_objects"] = []
        write_json(output / "references.json", refs); report["reference_digest"] = digest(refs)
    elif target == "display":
        path = next((output / "images").glob("*.png")); path.write_bytes(b"fabricated")
    else:
        report["task"]["language"] = "English"
    write_json(output / "preparation.json", report)
    with pytest.raises(ValueError, match="rederivation|display differs"):
        graz.verify_graz_preparation(output)


class Runner:
    def __init__(self, fail_after=None):
        self.calls, self.fail_after = [], fail_after

    @property
    def stats(self):
        return {"model_calls": len(self.calls), "backend": "fixture", "judge_model": "fixture", "total_tokens": 0}

    def structured(self, role, system, user, schema, images=None):
        from finetune_data_lab.ai import ModelError
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise ModelError("Synthetic missing response")
        value = json.loads(user)
        assert value["task"] == graz.TASK and value["task"]["language"] == "Chinese"
        assert not any(key in user for key in ("expected_accept", "polygon", "reference_answer", "patient_id", "source_csv_row", "bonelesion_objects"))
        self.calls.append((system, value, images))
        if system == INDEPENDENT_PROMPT:
            assert "answer" not in value and images
            return IndependentAnswer(answerable=True, answer=graz.POSITIVE, reason="Synthetic fixture only")
        if system == COMPARE_PROMPT:
            assert schema is TextComparison and not images
            return TextComparison(agreement=value["answer"] == graz.POSITIVE, task_relevant=True, question_quality=5,
                                  reason="Synthetic text agreement only")
        assert images and schema is Judgment
        accepted = value["answer"] == graz.POSITIVE
        return Judgment(evidence_supported=accepted, visually_answerable=True, answer_consistent=accepted,
                        task_relevant=True, question_quality=5, reason="Synthetic fixture only")


def test_dispatch_uses_exact_legacy_role_hides_reference_counts_patients_and_resumes(tmp_path):
    from finetune_data_lab.pipeline import VISUAL_JUDGE
    _, output, _ = prepare(tmp_path)
    runner = Runner()
    report = evaluate_benchmark(output, tmp_path / "run", Settings(), runner=runner, max_cases=8, split="calibration")
    assert report["status"] == "complete" and report["validation_mode"] == "fixture"
    assert report["selected_patients"] == report["paired_complete_patients"] == 4
    assert report["measured_decisions"] == 16 and report["clinical_specificity"] is None
    assert report["only_source_positive"] and not report["production_schema4_validated"]
    assert {system for system, _, _ in runner.calls} == {VISUAL_JUDGE, INDEPENDENT_PROMPT, COMPARE_PROMPT}
    assert all(v["positives"] == v["negatives"] == 4 and v["false_acceptances"] == v["false_rejections"] == 0
               for v in report["metrics"].values())
    before = len(runner.calls)
    evaluate_benchmark(output, tmp_path / "run", Settings(), runner=runner, max_cases=8, split="calibration")
    assert len(runner.calls) == before


def test_model_failure_is_missing_not_correct_rejection(tmp_path):
    _, output, _ = prepare(tmp_path)
    runner = Runner(fail_after=1)
    report = evaluate_benchmark(output, tmp_path / "run", Settings(), runner=runner, max_cases=8, split="calibration")
    assert report["status"] == "partial" and report["paired_complete_patients"] == 0
    assert report["metrics"]["answer_then_compare"]["samples"] == 0
    assert report["metrics"]["answer_then_compare"]["false_acceptance_rate"] is None
    assert report["patients_by_method"]["answer_then_compare"]["missing_candidates"] == 8


def test_real_mode_requires_identity_audit_and_pinned_originals(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(ValueError, match="requires production-identities"):
        graz.prepare_graz_benchmark(raw, tmp_path / "out")
    audit = tmp_path / "audit.json"
    write_json(audit, {"images": [{"sha256": "a" * 64}], "provenance": {"fixture": True}})
    with pytest.raises(ValueError, match="Pinned original"):
        graz.prepare_graz_benchmark(raw, tmp_path / "out", production_identities=audit)


def test_safe_paths_no_overwrite_and_external_staging(tmp_path):
    raw, output, _ = prepare(tmp_path)
    with pytest.raises(FileExistsError):
        graz.prepare_graz_benchmark(raw, output, synthetic_fixture=True)
    with pytest.raises(ValueError, match="outside immutable"):
        graz.prepare_graz_benchmark(raw, raw / "output", synthetic_fixture=True)
    with pytest.raises(ValueError, match="outside immutable"):
        graz.prepare_graz_benchmark(raw, tmp_path / "next", work_dir=raw / "stage", synthetic_fixture=True)
    report = graz.prepare_graz_benchmark(raw, tmp_path / "next", work_dir=tmp_path / "stage", synthetic_fixture=True)
    assert report["cases"] == 24


def test_cli_prepare_and_verify_dispatch(tmp_path, monkeypatch, capsys):
    from finetune_data_lab.cli import main
    calls = []
    monkeypatch.setattr(graz, "prepare_graz_benchmark", lambda raw, output, **kwargs: calls.append((raw, output, kwargs)) or {"status": "prepared"})
    assert main(["benchmark", "prepare-graz", "--raw-dir", str(tmp_path), "--output", str(tmp_path / "out"),
                 "--production-identities", str(tmp_path / "audit.json")]) == 0
    assert calls[0][2]["production_identities"] == tmp_path / "audit.json"
    monkeypatch.setattr(graz, "verify_graz_preparation", lambda path: {"status": "prepared"})
    assert main(["benchmark", "verify-graz", str(tmp_path / "out")]) == 0
