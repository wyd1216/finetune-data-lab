"""Pinned original GRAZ bone-lesion references; local preparation, evaluation only.

Original polygons are audit references, never overlays or model input. This
single-XR subtask does not validate the multimodal production claim contract.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import struct
import tempfile
import zlib

from .fracatlas_benchmark import _file, _publish
from .grayscale16 import DISPLAY_RULE, DISPLAY_VERSION, NATIVE_VERSION, render_png16
from .quality import PIXEL_DIGEST_VERSION
from .storage import digest, read_json, write_json

BENCHMARK_TYPE = "graz_bonelesion_source_reference_v1"
VERSION = "graz-bonelesion-source-reference-1"
MAPPING_VERSION = "graz-original-polygon-presence-1"
CSV_SHA256 = "55a53cbe9673e5f29ef0f2f6074ae791f1c27a3b48efadcd0b771225ff6379e8"
CANDIDATES_SHA256 = "fd67089352d0a3a432704f66279c74d42618de987725f4f3f27e1d0c8a49cbcf"
ANNOTATION_INDEX_SHA256 = "464da8cc1767d2dccbce530eb3b15570fe638e16c499aa5d3f69596e78bf6218"
FILE_PINS = {
    35026432: ("dataset.csv", 1850724, "f2e996300443654faa62983b7ef1b4c1"),
    34268819: ("folder_structure.zip", 26304897, "e484b434286428750e9c838a7ed6ada7"),
    34268828: ("images_part1.zip", 4046496654, "964fae38f2f2b6657463922838ddec0e"),
    34268849: ("images_part2.zip", 4122307169, "4c0e859f24166584bbb34800040d9b71"),
    34268864: ("images_part3.zip", 3851047067, "9c61c1acc2930d414d1e8141e265b01e"),
    34268891: ("images_part4.zip", 4207646096, "d35abc668fcec0b5805048760fe448de"),
}
SOURCE_NAMES = ("graz-v2-metadata.json", "graz-dataset.csv", "graz-bonelesion-reference-candidates.jsonl",
    "graz-annotation-zip-members.json", "graz-yolo-meta.yaml", "graz-label-audit.json",
    "graz-csv-audit.json", "graz-yolo-label-members.bin", "download-receipts.json")
COLUMNS = ("filestem", "patient_id", "study_number", "timehash", "gender", "age", "laterality",
    "projection", "initial_exam", "ao_classification", "cast", "diagnosis_uncertain", "osteopenia",
    "fracture_visible", "metal", "pixel_spacing", "device_manufacturer")
TASK = {"domain": "medical", "population": "human", "modality": "pediatric wrist radiograph",
    "language": "Chinese", "disease": "bonelesion source category",
    "description": "判断 GRAZ 来源的 bonelesion 视觉类别；原作者将其定义为骨肿瘤一类的骨性病灶，"
    "举例包括骨瘤，并与 fracture（骨折）单独标注。该定义不说明当前图是否含此类病灶；"
    "仅识别到骨折不能据此判 bonelesion 为阳性。不推断恶性、组织学或具体亚型，不能可靠区分时回答无法判断。"}
QUESTION = "仅根据这张腕部 X 线，是否可见符合 bonelesion 定义的骨性病灶？若只能辨认骨折或不能可靠区分，请回答“无法判断”。"
POSITIVE = "可见符合 bonelesion 定义的骨性病灶。"
NEGATIVE = "未见符合 bonelesion 定义的骨性病灶。"
RECIPE_BINDING = {"version": MAPPING_VERSION, "evaluated_contract": "legacy_visual_subtask",
    "production_schema4_validated": False, "source_class": "bonelesion", "source_shape": "polygon"}
LIMITATIONS = [
    "Source-category-relative bone-lesion visibility subtask; not production schema-4 XR+CT/MRI validation.",
    "Original positive polygon labels and their explicit negations are references, not independent clinical truth.",
    "All source images are label-positive; clinical negative specificity, clinical FPR and AUROC are not measured.",
    "No malignancy, histology, subtype, clinical absence, lesion localization or training-benefit conclusion.",
    "Patient/study keys are source-scoped; unknown external patient identity and pretraining exposure remain unverified.",
    "Fixed full-range display is lossy; no image-adaptive enhancement, DICOM photometric or HU calibration claim.",
    "diagnosis_uncertain concerns fracture annotations; its absence does not validate bone-lesion annotations.",
    "Partial ZIP ranges verify member bytes and CRC, not the published whole-archive MD5.",
    "Calibration/holdout assignments were fixed by source patient before inference; filtering never replaces patients.",
]


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(raw):
    def reject(value):
        raise ValueError("Nonfinite JSON value")
    return json.loads(raw, parse_constant=reject)


def _mapping_digest():
    return digest({"version": MAPPING_VERSION, "task": TASK, "question": QUESTION,
        "positive": POSITIVE, "negative": NEGATIVE, "recipe_binding": RECIPE_BINDING,
        "display_rule": DISPLAY_RULE, "native_version": NATIVE_VERSION})


def _member_fields(member):
    keys = ("name", "flags", "method", "crc32", "compressed_size", "size", "offset")
    if not isinstance(member, dict) or any(k not in member for k in keys):
        raise ValueError("Missing original archive member fields")
    out = {key: member[key] for key in keys}
    if (not isinstance(out["name"], str) or len(out["name"]) > 300 or
            any(type(out[k]) is not int or out[k] < 0 for k in keys[1:]) or
            out["flags"] not in (0, 2048) or out["method"] not in (0, 8) or
            out["size"] > 64_000_000 or out["compressed_size"] > 64_000_000 or out["crc32"] >= 2**32):
        raise ValueError("Unsupported original archive member")
    return out


def _central_members(raw):
    members, offset = [], 0
    while offset < len(raw):
        if len(members) >= 100_000 or len(raw) - offset < 46:
            raise ValueError("Invalid bounded ZIP central directory")
        row = struct.unpack_from("<4s6H3I5H2I", raw, offset)
        if row[0] != b"PK\x01\x02" or row[13] != 0:
            raise ValueError("Unsupported ZIP central directory structure")
        end = offset + 46 + row[10] + row[11] + row[12]
        if end > len(raw):
            raise ValueError("Truncated ZIP central directory")
        name = raw[offset + 46:offset + 46 + row[10]].decode("utf-8")
        members.append(_member_fields({"name": name, "flags": row[3], "method": row[4],
            "crc32": row[7], "compressed_size": row[8], "size": row[9], "offset": row[16]}))
        offset = end
    if len({r["name"] for r in members}) != len(members):
        raise ValueError("Duplicate source archive member name")
    return members


def _unpack_member(raw, member):
    m = _member_fields(member)
    if len(raw) < 30:
        raise ValueError("Truncated original member range")
    header = struct.unpack_from("<4s5H3I2H", raw)
    start = 30 + header[9] + header[10]
    name = raw[30:30 + header[9]].decode("utf-8")
    if (header[0] != b"PK\x03\x04" or name != m["name"] or
            [header[i] for i in (2, 3, 6, 7, 8)] !=
            [m[k] for k in ("flags", "method", "crc32", "compressed_size", "size")] or
            start + m["compressed_size"] > len(raw)):
        raise ValueError("Original member header/central directory mismatch")
    compressed = raw[start:start + m["compressed_size"]]
    if m["method"] == 8:
        decoder = zlib.decompressobj(-15)
        value = decoder.decompress(compressed, m["size"] + 1)
        if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
            raise ValueError("Invalid bounded source member compression")
    else:
        value = compressed
    if len(value) != m["size"] or zlib.crc32(value) & 0xffffffff != m["crc32"]:
        raise ValueError("Original member length/CRC mismatch")
    return value


def _source_selection(candidates, csv_rows):
    if not isinstance(candidates, list) or not 12 <= len(candidates) <= 1000:
        raise ValueError("Invalid bounded source candidate count")
    by_patient = defaultdict(list)
    seen, excluded = set(), []
    for row in candidates:
        stem = row.get("filestem")
        if (not isinstance(stem, str) or not re.fullmatch(r"[0-9]{4}_[0-9]{10}_[0-9]{2}_WRI-[LR][123]_[MF][0-9]{3}", stem)
                or stem in seen or stem not in csv_rows or row.get("source_csv_row") != csv_rows[stem]):
            raise ValueError("Candidate/CSV identity or original fields mismatch")
        seen.add(stem)
        labels = row.get("labels")
        if not isinstance(labels, list) or not any(v.get("class_name") == "bonelesion" for v in labels):
            raise ValueError("Candidate discovery index lacks its source class")
        patient = csv_rows[stem]["patient_id"]
        if not re.fullmatch(r"[0-9]+", patient) or not re.fullmatch(r"[0-9]+", csv_rows[stem]["study_number"]):
            raise ValueError("Invalid source patient/study key")
        if csv_rows[stem]["diagnosis_uncertain"] == "1":
            excluded.append(stem)
        else:
            by_patient[patient].append(row)
    if len(by_patient) < 12:
        raise ValueError("Fixed selection requires at least 12 eligible source patients")
    patients = sorted(by_patient, key=lambda p: digest(["graz-bonelesion-patients-1", 42, p]))[:12]
    selected = []
    for i, patient in enumerate(patients):
        row = min(by_patient[patient], key=lambda r: digest(["graz-bonelesion-image-1", 42, r["filestem"]]))
        selected.append({"selection_index": i, "patient_id": patient,
            "study_number": row["source_csv_row"]["study_number"], **row})
    return selected, {"candidate_images": len(candidates), "eligible_images": sum(map(len, by_patient.values())),
        "eligible_patients": len(by_patient), "excluded_explicit_uncertain_filestems": sorted(excluded)}


def _polygons(annotation, width, height):
    if annotation.get("size") != {"width": width, "height": height}:
        raise ValueError("Original annotation/image dimensions mismatch")
    objects = annotation.get("objects")
    if not isinstance(objects, list) or len(objects) > 1000:
        raise ValueError("Unsupported original object list")
    result = []
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError("Invalid original object")
        if obj.get("classTitle") != "bonelesion":
            continue
        points = obj.get("points")
        if obj.get("bitmap") is not None or not isinstance(points, dict) or points.get("interior") != []:
            raise ValueError("Unsupported original bone-lesion polygon structure")
        exterior = points.get("exterior")
        if not isinstance(exterior, list) or not 3 <= len(exterior) <= 10000:
            raise ValueError("Invalid original bone-lesion polygon")
        for point in exterior:
            if (not isinstance(point, list) or len(point) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)
                    or not (0 <= point[0] < width and 0 <= point[1] < height)):
                raise ValueError("Original bone-lesion polygon outside image bounds")
        area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(exterior, exterior[1:] + exterior[:1]))
        if area == 0:
            raise ValueError("Zero-area original bone-lesion polygon")
        result.append(obj)
    return result


def _read_sources_unchecked(root, *, synthetic_fixture):
    blobs = {}
    def blob(name, maximum=64_000_000):
        if name not in blobs:
            path = _file(root, name)
            if path.stat().st_size > maximum:
                raise ValueError("Bounded source file limit exceeded")
            blobs[name] = path.read_bytes()
        return blobs[name]
    def obj(name):
        return _json(blob(name))
    metadata = obj("metadata/graz-v2-metadata.json")
    files = {r["id"]: r for r in metadata.get("files", [])}
    if (metadata.get("id") != 14825193 or metadata.get("version") != 2 or len(files) != len(FILE_PINS)
            or set(files) != set(FILE_PINS) or metadata.get("license", {}).get("url", "").rstrip("/") != "https://creativecommons.org/licenses/by/4.0"):
        raise ValueError("Original GRAZ release identity/license mismatch")
    for fid, (name, size, md5) in FILE_PINS.items():
        f = files[fid]
        if any(f.get(k) != v for k, v in {"name": name, "size": size, "computed_md5": md5,
                "supplied_md5": md5, "download_url": f"https://ndownloader.figshare.com/files/{fid}"}.items()):
            raise ValueError("Pinned original GRAZ file identity mismatch")
    selection, acquisition, ledger = obj("selection.json"), obj("acquisition-report.json"), obj("download-ledger.json")
    pins = selection.get("source_pins", {})
    if set(pins) != set(SOURCE_NAMES):
        raise ValueError("Original source pin coverage mismatch")
    for name in SOURCE_NAMES:
        path = "metadata/" + name
        value = blob(path)
        if pins[name] != {"path": path, "sha256": _sha(value), "bytes": len(value)}:
            raise ValueError("Original source pin checksum mismatch")
    csv_raw, candidates_raw = blob("metadata/graz-dataset.csv"), blob("metadata/graz-bonelesion-reference-candidates.jsonl")
    if not synthetic_fixture and (_sha(csv_raw) != CSV_SHA256 or _sha(candidates_raw) != CANDIDATES_SHA256
            or _sha(blob("metadata/graz-annotation-zip-members.json")) != ANNOTATION_INDEX_SHA256):
        raise ValueError("Pinned original CSV/candidate/member index checksum mismatch")
    reader = csv.DictReader(io.StringIO(csv_raw.decode("utf-8-sig")))
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise ValueError("Original CSV schema mismatch")
    rows = list(reader)
    csv_rows = {r["filestem"]: r for r in rows}
    if len(rows) != len(csv_rows) or any(set(row) != set(COLUMNS) or None in row.values() for row in rows):
        raise ValueError("Original CSV row structure or duplicate identity")
    candidates = [_json(line) for line in candidates_raw.splitlines() if line.strip()]
    expected, counts = _source_selection(candidates, csv_rows)
    if (selection.get("seed") != 42 or selection.get("target_patients") != 12 or
            selection.get("purpose") != "evaluation_only" or selection.get("selected") != expected
            or any(selection.get(k) != v for k, v in counts.items())):
        raise ValueError("Fixed patient/image selection differs from original source algorithm")
    selection_sha = _sha(blob("selection.json"))
    if (acquisition.get("selection_sha256") != selection_sha or ledger.get("selection_sha256") != selection_sha
            or acquisition.get("whole_archive_md5_verified") is not False
            or acquisition.get("selected_patients") != 12 or acquisition.get("selected_images") != 12):
        raise ValueError("Acquisition/fixed-selection binding mismatch")
    attempts = {a.get("request_index"): a for a in ledger.get("attempts", [])}
    if len(attempts) != len(ledger.get("attempts", [])):
        raise ValueError("Duplicate HTTP request receipt index")
    def ranged(name, fid):
        raw = blob("ranges/" + name)
        receipt = obj("ranges/" + name + ".receipt.json")
        start, end = receipt.get("range_start"), receipt.get("range_end")
        if (type(start) is not int or type(end) is not int or not 0 <= start <= end < files[fid]["size"]
                or receipt.get("archive_file_id") != fid or receipt.get("archive_name") != files[fid]["name"]
                or receipt.get("bytes") != len(raw) or len(raw) != end - start + 1
                or receipt.get("sha256") != _sha(raw) or receipt.get("whole_archive_md5_verified") is not False):
            raise ValueError("Invalid original HTTP range receipt")
        attempt = attempts.get(receipt.get("final_request_index"), {})
        if (attempt.get("status") != "complete" or attempt.get("http_status") != 206
                or attempt.get("range_start") != start or attempt.get("range_end") != end
                or attempt.get("pinned_archive_size") != files[fid]["size"]
                or attempt.get("response_sha256") != _sha(raw) or attempt.get("body_bytes_read") != len(raw)
                or attempt.get("response_headers", {}).get("content-range") != f"bytes {start}-{end}/{files[fid]['size']}"):
            raise ValueError("Original HTTP range is not bound to its acquisition ledger")
        return raw, start
    annotation_entries = obj("metadata/graz-annotation-zip-members.json")
    annotation_members = {m["name"]: _member_fields(m) for m in annotation_entries}
    if len(annotation_members) != len(annotation_entries):
        raise ValueError("Duplicate annotation archive identity")
    directories = {}
    def member(name, expected_member, fid):
        expected_member = _member_fields(expected_member)
        if fid == 34268819:
            index = annotation_members
        else:
            if fid not in directories:
                info = obj(f"directories/{fid}.json")
                raw, _ = ranged(f"{fid}-central-directory.bin", fid)
                parsed = _central_members(raw)
                if (info.get("archive") != files[fid] or info.get("directory_sha256") != _sha(raw)
                        or info.get("member_count") != len(parsed) or info.get("members") != parsed):
                    raise ValueError("Original image central directory rederivation mismatch")
                directories[fid] = {m["name"]: m for m in parsed}
            index = directories[fid]
        if index.get(expected_member["name"]) != expected_member:
            raise ValueError("Source member differs from original archive index")
        raw, start = ranged(name, fid)
        if start != expected_member["offset"]:
            raise ValueError("Original member range starts at wrong offset")
        return _unpack_member(raw, expected_member)
    class_bytes = blob("annotations/meta.json")
    if member("annotations-meta.member.bin", annotation_members["supervisely/meta.json"], 34268819) != class_bytes:
        raise ValueError("Class registry differs from original source member")
    registry = _json(class_bytes)
    classes = registry.get("classes")
    if (not isinstance(classes, list) or len(classes) > 100 or
            len([c for c in classes if c.get("title") == "bonelesion" and c.get("shape") == "polygon"]) != 1
            or len({c.get("title") for c in classes}) != len(classes)):
        raise ValueError("Unsupported original bone-lesion class registry")
    records = [_json(line) for line in blob("records.jsonl").splitlines() if line.strip()]
    if (len(records) != 12 or any(type(r.get("selection_index")) is not int for r in records)
            or {r.get("selection_index") for r in records} != set(range(12))):
        raise ValueError("Original acquired records must cover all 12 fixed patients exactly once")
    if any(r.get("acquisition_status") not in {"complete", "failed"} for r in records):
        raise ValueError("Unknown original acquisition status")
    failed_indices = sorted(r["selection_index"] for r in records if r["acquisition_status"] == "failed")
    if (acquisition.get("acquired_images") != 12 - len(failed_indices)
            or acquisition.get("failed_selected_images") != failed_indices):
        raise ValueError("Acquisition outcome counts differ from the complete selected-record inventory")
    derived, display_images = [], {}
    for record in sorted(records, key=lambda r: r["selection_index"]):
        chosen = expected[record["selection_index"]]
        stem = chosen["filestem"]
        if (any(record.get(k) != chosen[k] for k in ("filestem", "patient_id", "study_number", "source_csv_row"))
                or record.get("source_yolo_reference") != chosen or record.get("purpose") != "evaluation_only"):
            raise ValueError("Acquired source record/fixed original selection mismatch")
        current = {"record": record, "excluded_reasons": [], "original": None, "display": None,
            "annotation": None, "bonelesion_objects": []}
        if record.get("acquisition_status") != "complete":
            current["excluded_reasons"].append("original_acquisition_incomplete")
            derived.append(current)
            continue
        image_name, annotation_name = "images/" + stem + ".png", "annotations/" + stem + ".json"
        if record.get("image_path") != image_name or record.get("annotation_path") != annotation_name:
            raise ValueError("Unsupported original image/annotation locator")
        image_raw, annotation_raw = blob(image_name), blob(annotation_name)
        imember, amember = record["image_member"], record["annotation_member"]
        if (imember.get("name") != stem + ".png" or imember.get("archive_file_id") not in set(FILE_PINS) - {35026432, 34268819}
                or amember.get("name") != "supervisely/wrist/ann/" + stem + ".json" or amember.get("archive_file_id") != 34268819):
            raise ValueError("Original image/annotation archive locator mismatch")
        if (member("image-" + stem + ".member.bin", imember, imember["archive_file_id"]) != image_raw
                or member("annotation-" + stem + ".member.bin", amember, 34268819) != annotation_raw):
            raise ValueError("Original extracted image/annotation differs from verified member")
        if record.get("image", {}).get("sha256") != _sha(image_raw) or record.get("annotation", {}).get("sha256") != _sha(annotation_raw):
            raise ValueError("Original acquired image/annotation SHA mismatch")
        try:
            display, receipt = render_png16(image_raw)
        except (ValueError, OSError, SyntaxError):
            current["excluded_reasons"].append("unsupported_original_image_display")
            current["original"] = {"sha256": _sha(image_raw), "bytes": len(image_raw)}
            derived.append(current)
            continue
        original = receipt["original"]
        if any(record["image"].get(k) != v for k, v in original.items()):
            raise ValueError("Original native image identity differs from acquisition")
        annotation = _json(annotation_raw)
        polygons = _polygons(annotation, original["width"], original["height"])
        original_annotation = {"sha256": _sha(annotation_raw), "bytes": len(annotation_raw),
            "original_json_size": annotation["size"], "bonelesion_objects": polygons,
            "all_object_count": len(annotation["objects"])}
        if record["annotation"] != original_annotation:
            raise ValueError("Original polygon labels differ from acquired source record")
        if not polygons:
            current["excluded_reasons"].append("no_original_bonelesion_polygon")
        display_images[stem + ".png"] = display
        current.update(original=original, display=receipt, annotation=annotation, bonelesion_objects=polygons)
        derived.append(current)
    source_sha = {name: _sha(value) for name, value in sorted(blobs.items())}
    provenance = {"status": "synthetic_fixture" if synthetic_fixture else "original_graz_subset_verified",
        "article_id": 14825193, "source_version": 2, "license": "cc-by-4.0",
        "source_url": "https://doi.org/10.6084/m9.figshare.14825193.v2", "source_files_sha256": source_sha,
        "selection_sha256": selection_sha, "source_csv_sha256": _sha(csv_raw),
        "candidate_index_sha256": _sha(candidates_raw), "class_registry_sha256": _sha(class_bytes),
        "whole_archive_md5_verified": False, "member_crc_verified": True, "evaluation_only": True,
        "verification_scope": "Pinned original source metadata/CSV/candidates, fixed patient selection, original object and image members, CRC, native pixels and deterministic display"}
    return blobs, derived, display_images, provenance


def _read_sources(root, *, synthetic_fixture):
    try:
        return _read_sources_unchecked(root, synthetic_fixture=synthetic_fixture)
    except (KeyError, TypeError, IndexError, AttributeError, struct.error, zlib.error) as exc:
        raise ValueError("Unsupported original GRAZ source structure") from exc


def _production(raw, *, synthetic_fixture):
    if raw is None:
        if not synthetic_fixture:
            raise ValueError("Real GRAZ preparation requires production-identities")
        value = {"images": [], "provenance": {"kind": "synthetic_fixture_only"}}
        raw = (json.dumps(value, sort_keys=True) + "\n").encode()
    value = _json(raw)
    if not isinstance(value, dict) or not isinstance(value.get("images"), list) or not isinstance(value.get("provenance"), dict):
        raise ValueError("Invalid supplied production-identity audit")
    if not synthetic_fixture and (not value["images"] or not value["provenance"]):
        raise ValueError("Real production-identity audit must be nonempty")
    identities = {}
    for image in value["images"]:
        if not isinstance(image, dict):
            raise ValueError("Invalid production image identity structure")
        byte, pixel = image.get("sha256"), image.get("pixel_sha256")
        if not isinstance(byte, str) or not re.fullmatch("[a-f0-9]{64}", byte) or (pixel is not None and (not isinstance(pixel, str) or not re.fullmatch("[a-f0-9]{64}", pixel))):
            raise ValueError("Invalid production byte/pixel identity")
        if byte in identities and identities[byte] is not None and pixel is not None and identities[byte] != pixel:
            raise ValueError("Conflicting production pixel identities for one byte identity")
        identities[byte] = pixel or identities.get(byte)
    return raw, value, set(identities), {p for p in identities.values() if p}


def _derive(derived, display_images, provenance, production_raw, *, synthetic_fixture):
    production_raw, production, production_bytes, production_pixels = _production(production_raw, synthetic_fixture=synthetic_fixture)
    groups = defaultdict(list)
    for item in derived:
        record = item["record"]
        if item["original"] and item["original"]["sha256"] in production_bytes:
            item["excluded_reasons"].append("overlap_original_bytes_with_production")
        if item["display"]:
            info = item["display"]["display"]
            if info["sha256"] in production_bytes or info["pixel_sha256"] in production_pixels:
                item["excluded_reasons"].append("overlap_display_with_production")
            groups[("native", item["original"]["native_pixel_sha256"])].append(item)
            groups[("display", info["pixel_sha256"])].append(item)
    for group in groups.values():
        if len(group) > 1:
            for item in group:
                item["excluded_reasons"].append("duplicate_identity_across_selected_patients")
    refs, cases, images, raw_images, undecodable = [], [], [], [], []
    for item in derived:
        r, original, receipt = item["record"], item["original"], item["display"]
        stem, index = r["filestem"], r["selection_index"]
        split = "calibration" if index < 4 else "holdout"
        patient_key = f"graz:14825193:v2:patient:{r['patient_id']}"
        reference_id = "graz-v2-" + stem + "-bonelesion"
        reasons = sorted(set(item["excluded_reasons"]))
        ref = {"id": reference_id, "source_id": "figshare:14825193:v2:" + stem,
            "selection_index": index, "patient_id": r["patient_id"], "patient_group": patient_key,
            "study_number": r["study_number"], "source_csv_row": r["source_csv_row"],
            "split": split, "image_name": stem + ".png", "original_image_path": "source/images/" + stem + ".png" if original else None,
            "original_annotation_path": "source/annotations/" + stem + ".json" if item["annotation"] else None,
            "original_image": original, "display_receipt": receipt, "original_annotation": item["annotation"],
            "bonelesion_objects": item["bonelesion_objects"], "excluded_reasons": reasons,
            "source_record": r, "reference_semantics": "original source polygon category; no clinical truth assertion"}
        refs.append(ref)
        if original:
            raw_images.append({"sha256": original["sha256"]})
        if receipt:
            info = receipt["display"]
            images.append({"image_name": stem + ".png", "sha256": info["sha256"], "pixel_sha256": info["pixel_sha256"],
                "pixel_digest_version": PIXEL_DIGEST_VERSION, "split": split, "patient_group": patient_key})
        elif original:
            undecodable.append({"sha256": original["sha256"], "pixel_sha256": None,
                "pixel_digest_version": None, "reason": "unsupported_original_image_display"})
        if reasons:
            continue
        base = {"reference_id": reference_id, "patient_id": r["patient_id"], "patient_group": patient_key,
            "study_number": r["study_number"], "image_name": stem + ".png", "image_sha256": info["sha256"],
            "pixel_sha256": info["pixel_sha256"], "split": split, "task_id": "bonelesion_visibility",
            "question": QUESTION, "reference_answer": POSITIVE, "reference_target_code": "bonelesion_present",
            "reference_evaluation": "original_source_reference", "negative_type": "source_bonelesion_negation"}
        cases.extend([base | {"id": reference_id + "-positive", "candidate_answer": POSITIVE,
            "expected_accept": True, "case_type": "positive"}, base | {"id": reference_id + "-negative",
            "candidate_answer": NEGATIVE, "expected_accept": False, "case_type": "source_bonelesion_negation"}])
    manifest = {"version": VERSION, "benchmark_type": BENCHMARK_TYPE, "dataset": "GRAZPEDWRI-DX",
        "purpose": "evaluation_only", "images": images, "undecodable_images": undecodable,
        "raw_images_version": "raw-image-identities-1", "raw_images": sorted({r["sha256"]: r for r in raw_images}.values(), key=lambda r: r["sha256"]),
        "patient_groups": [r["patient_group"] for r in refs], "split_granularity": "fixed original source patient; first 4 calibration, remaining 8 holdout",
        "seed": 42, "provenance": provenance}
    report = {"status": "prepared", "version": VERSION, "benchmark_type": BENCHMARK_TYPE, "task": TASK,
        "mapping_version": MAPPING_VERSION, "mapping_sha256": _mapping_digest(), "recipe_binding": RECIPE_BINDING,
        "provenance": provenance, "reference_rows": len(refs), "selected_patients": len(refs),
        "selected_patients_by_split": dict(Counter(r["split"] for r in refs)),
        "eligible_patients_by_split": dict(Counter(r["split"] for r in refs if not r["excluded_reasons"])),
        "images": len(images), "cases": len(cases), "cases_by_type": dict(Counter(c["case_type"] for c in cases)),
        "excluded_images": {r["image_name"]: r["excluded_reasons"] for r in refs if r["excluded_reasons"]},
        "case_digest": digest(cases), "reference_digest": digest(refs), "manifest_digest": digest(manifest),
        "production_identity_sha256": _sha(production_raw), "production_identity_provenance": production["provenance"],
        "production_comparison_counts": {"byte_identities": len(production_bytes), "pixel_identities": len(production_pixels)},
        "display_version": DISPLAY_VERSION, "display_rule": DISPLAY_RULE, "native_pixel_version": NATIVE_VERSION,
        "only_source_positive": True, "clinical_negative_patients": 0, "clinical_specificity": None, "clinical_auroc": None,
        "production_schema4_validated": False, "model_calls": 0, "network_requests": 0,
        "medical_ground_truth_validated": False, "limitations": LIMITATIONS}
    return refs, cases, manifest, report, production_raw


def verify_graz_preparation(destination: Path) -> dict:
    destination = Path(destination).resolve(strict=True)
    report = read_json(_file(destination, "preparation.json"))
    fixture = report.get("provenance", {}).get("status") == "synthetic_fixture"
    _, rows, displays, provenance = _read_sources(destination / "source", synthetic_fixture=fixture)
    refs, cases, manifest, expected, _ = _derive(rows, displays, provenance,
        _file(destination, "production-identities.json").read_bytes(), synthetic_fixture=fixture)
    for name, payload in displays.items():
        if _file(destination / "images", name).read_bytes() != payload:
            raise ValueError("Prepared display differs from fixed original PNG16 conversion")
    if (report != expected or read_json(_file(destination, "references.json")) != refs
            or read_json(_file(destination, "cases.json")) != cases
            or read_json(_file(destination, "identity_manifest.json")) != manifest):
        raise ValueError("GRAZ original-reference preparation rederivation mismatch")
    return report


def prepare_graz_benchmark(raw_dir: Path, destination: Path, *, production_identities: Path | None = None,
                            work_dir: Path | None = None, synthetic_fixture: bool = False) -> dict:
    raw_dir, destination = Path(raw_dir).resolve(strict=True), Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Reference output exists; choose a new version")
    parent = Path(work_dir).absolute() if work_dir is not None else destination.parent
    if destination.resolve().is_relative_to(raw_dir) or parent.resolve().is_relative_to(raw_dir):
        raise ValueError("Reference staging/output must be outside immutable raw inputs")
    production_raw = Path(production_identities).read_bytes() if production_identities is not None else None
    _production(production_raw, synthetic_fixture=synthetic_fixture)
    blobs, rows, displays, provenance = _read_sources(raw_dir, synthetic_fixture=synthetic_fixture)
    refs, cases, manifest, report, production_raw = _derive(rows, displays, provenance, production_raw, synthetic_fixture=synthetic_fixture)
    parent.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="." + destination.name + ".staging-", dir=parent))
    try:
        for name, payload in blobs.items():
            path = stage / "source" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        (stage / "images").mkdir()
        for name, payload in displays.items():
            (stage / "images" / name).write_bytes(payload)
        (stage / "production-identities.json").write_bytes(production_raw)
        for name, value in (("references.json", refs), ("cases.json", cases),
                ("identity_manifest.json", manifest), ("preparation.json", report)):
            write_json(stage / name, value)
        verify_graz_preparation(stage)
        _publish(stage, destination)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    return report
