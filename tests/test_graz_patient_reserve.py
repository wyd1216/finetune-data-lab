"""Synthetic metadata-only reservations; never medical reference validation."""
import csv
import hashlib
import io
import json

import pytest

import test_graz_benchmark as fixtures
from finetune_data_lab import graz_patient_reserve as reserve
from finetune_data_lab.cli import main


def load(path):
    return json.loads(path.read_bytes())


def put(path, value):
    path.write_bytes(reserve._encoded(value))


def refresh_source_selection(root):
    selection = load(root / "selection.json")
    selection["source_pins"] = {name: {"path": "metadata/" + name,
        "sha256": hashlib.sha256((root / "metadata" / name).read_bytes()).hexdigest(),
        "bytes": (root / "metadata" / name).stat().st_size}
        for name in reserve.graz.SOURCE_NAMES}
    put(root / "selection.json", selection)
    ledger = load(root / "download-ledger.json")
    ledger["selection_sha256"] = hashlib.sha256((root / "selection.json").read_bytes()).hexdigest()
    put(root / "download-ledger.json", ledger)


@pytest.fixture
def raw(tmp_path):
    return fixtures.make_raw(tmp_path)


def freeze(root, tmp_path):
    output = tmp_path / "reserved"
    report = reserve.freeze_graz_reservation(root, output, synthetic_fixture=True)
    return output, report


def test_freeze_reserves_new_patient_all_csv_images_and_keeps_legacy_selection(raw, tmp_path):
    selection = load(raw / "selection.json")
    old_patients = {row["patient_id"] for row in selection["selected"]}
    candidates = [json.loads(line) for line in (raw / "metadata/graz-bonelesion-reference-candidates.jsonl").read_text().splitlines()]
    new = next(row for row in candidates if row["source_csv_row"]["patient_id"] not in old_patients
               and row["source_csv_row"]["diagnosis_uncertain"] != "1")
    csv_path = raw / "metadata/graz-dataset.csv"
    reader = csv.DictReader(io.StringIO(csv_path.read_text()))
    rows = list(reader)
    second = dict(new["source_csv_row"], filestem=new["filestem"].replace("_01_WRI", "_02_WRI"), study_number="2")
    rows.append(second)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=reserve.graz.COLUMNS)
    writer.writeheader(); writer.writerows(rows)
    csv_path.write_text(stream.getvalue())
    refresh_source_selection(raw)
    before = (raw / "selection.json").read_bytes()
    output, report = freeze(raw, tmp_path)
    assert report["candidate_scope"] == {"images": 1, "source_patients": 1, "source_patient_study_keys": 1}
    assert report["all_new_patient_csv_scope"] == {"images": 2, "source_patients": 1, "source_patient_study_keys": 2}
    assert report["legacy_patient_csv_scope"]["source_patients"] == 12
    assert (raw / "selection.json").read_bytes() == before
    assert (output / "source/selection.json").read_bytes() == before
    selected = load(output / "selection.json")["selected"]
    assert selected[0]["partition"] == "evaluation_reserve"
    assert selected[0]["image_member"]["archive_file_id"] == 34268828
    assert selected[0]["annotation_member"]["archive_file_id"] == 34268819
    assert selected[0]["reference_state"] is None
    assert load(output / "patients.json")[0]["all_csv_filestems"] == sorted([new["filestem"], second["filestem"]])
    assert report["negative_references"] == report["network_requests"] == report["images_decoded"] == report["model_calls"] == 0
    assert not report["reference_ready"] and not report["full_pipeline_blind_test_claim"]


def test_portable_verification_is_read_only_and_needs_no_original_directory(raw, tmp_path):
    output, report = freeze(raw, tmp_path)
    snapshots = {path.relative_to(output): (path.read_bytes(), path.stat().st_mtime_ns)
                 for path in output.rglob("*") if path.is_file()}
    raw.rename(tmp_path / "original-moved")
    assert reserve.verify_graz_reservation(output, synthetic_fixture=True) == report
    assert snapshots == {path.relative_to(output): (path.read_bytes(), path.stat().st_mtime_ns)
                         for path in output.rglob("*") if path.is_file()}


@pytest.mark.parametrize("target", ["selection.json", "patients.json", "patient-images.jsonl", "summary.json"])
def test_manifest_resealing_cannot_bless_changed_derived_reservations(raw, tmp_path, target):
    output, _ = freeze(raw, tmp_path)
    path = output / target
    path.write_bytes(b"{}\n")
    manifest = load(output / "manifest.json")
    manifest["artifacts"][target] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    put(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="source recomputation"):
        reserve.verify_graz_reservation(output, synthetic_fixture=True)


@pytest.mark.parametrize("change", ["old_selection", "csv_patient", "directory", "range_bytes", "receipt", "ledger", "missing_member", "duplicate_annotation"])
def test_original_evidence_errors_fail_before_reservation(raw, change):
    if change == "old_selection":
        value = load(raw / "selection.json"); value["selected"].reverse(); put(raw / "selection.json", value)
    elif change == "csv_patient":
        path = raw / "metadata/graz-dataset.csv"
        path.write_text(path.read_text().replace("0001_0000000001", "9999_0000000001"))
        refresh_source_selection(raw)
    elif change == "directory":
        path = raw / "directories/34268828.json"
        value = load(path); value["members"][0]["offset"] += 1; put(path, value)
    elif change == "range_bytes":
        path = raw / "ranges/34268828-central-directory.bin"; path.write_bytes(path.read_bytes() + b"x")
    elif change == "receipt":
        path = raw / "ranges/34268828-central-directory.bin.receipt.json"
        value = load(path); value["range_start"] += 1; put(path, value)
    elif change == "ledger":
        path = raw / "download-ledger.json"
        value = load(path); value["attempts"][0]["response_headers"]["content-range"] = "bytes 0-1/2"; put(path, value)
    elif change == "missing_member":
        (raw / "directories/34268828.json").unlink()
    else:
        path = raw / "metadata/graz-annotation-zip-members.json"
        value = load(path); value.append(value[0]); put(path, value); refresh_source_selection(raw)
    with pytest.raises((ValueError, FileNotFoundError)):
        reserve.derive_graz_patient_reserve(raw, synthetic_fixture=True)


def test_synthetic_mode_cannot_be_claimed_as_pinned_real_source(raw, tmp_path):
    output, _ = freeze(raw, tmp_path)
    with pytest.raises(ValueError, match="mode"):
        reserve.verify_graz_reservation(output)
    with pytest.raises(ValueError, match="Pinned original"):
        reserve.derive_graz_patient_reserve(raw)


def test_extra_files_and_symlink_inputs_fail_closed(raw, tmp_path):
    output, _ = freeze(raw, tmp_path)
    (output / "extra.json").write_text("{}")
    with pytest.raises(ValueError, match="inventory"):
        reserve.verify_graz_reservation(output, synthetic_fixture=True)
    path = raw / "metadata/graz-yolo-meta.yaml"
    external = tmp_path / "untrusted.yaml"; path.rename(external); path.symlink_to(external)
    with pytest.raises(ValueError, match="symlinks"):
        reserve.derive_graz_patient_reserve(raw, synthetic_fixture=True)


def test_output_cannot_replace_or_write_inside_original_source(raw, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        reserve.freeze_graz_reservation(raw, raw / "new", synthetic_fixture=True)
    output, _ = freeze(raw, tmp_path)
    with pytest.raises(ValueError, match="new directory"):
        reserve.freeze_graz_reservation(raw, output, synthetic_fixture=True)


def test_development_probe_exposure_is_retained_for_source_patient(raw, monkeypatch):
    legacy = {row["patient_id"] for row in load(raw / "selection.json")["selected"]}
    candidates = [json.loads(line) for line in (raw / "metadata/graz-bonelesion-reference-candidates.jsonl").read_text().splitlines()]
    patient = next(row["source_csv_row"]["patient_id"] for row in candidates
                   if row["source_csv_row"]["patient_id"] not in legacy and row["source_csv_row"]["diagnosis_uncertain"] != "1")
    monkeypatch.setattr(reserve, "DEVELOPMENT_PROBE_PATIENTS", {patient})
    values = reserve.derive_graz_patient_reserve(raw, synthetic_fixture=True)
    assert json.loads(values["selection.json"])["selected"][0]["prior_annotation_probe"]
    summary = json.loads(values["summary.json"])
    assert summary["previous_annotation_probe_patients"] == [patient]
    assert summary["full_pipeline_blind_test_claim"] is False


def test_cli_freeze_and_verify_dispatch_only_metadata_apis(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(reserve, "freeze_graz_patient_reserve", lambda *args: calls.append(("freeze", args)) or {"status": "metadata_reserved"})
    monkeypatch.setattr(reserve, "verify_graz_patient_reserve", lambda *args: calls.append(("verify", args)) or {"status": "metadata_reserved"})
    assert main(["benchmark", "reserve-graz", "--source-root", str(tmp_path / "source"), "--output", str(tmp_path / "out")]) == 0
    assert main(["benchmark", "verify-graz-reserve", str(tmp_path / "out")]) == 0
    assert calls == [("freeze", (tmp_path / "source", tmp_path / "out")), ("verify", (tmp_path / "out",))]
