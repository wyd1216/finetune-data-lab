"""Synthetic metadata audits only; no real image/model/network validation."""
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path

from PIL import Image
import pytest

import test_graz_benchmark as fixtures
from finetune_data_lab import graz_benchmark as graz
from finetune_data_lab.storage import digest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_graz_patient_scope.py"
SPEC = importlib.util.spec_from_file_location("audit_graz_patient_scope", SCRIPT)
scope = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scope)


def load(path):
    return json.loads(path.read_text())


def put(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def inputs(tmp_path, request):
    raw = fixtures.make_raw(tmp_path)
    selection = load(raw / "selection.json")
    selection["version"] = scope.SELECTION_VERSION
    # Two uncollected CSV images belong to one already reserved patient. They
    # must be excluded even though neither is one of the twelve acquired files.
    text = (raw / "metadata/graz-dataset.csv").read_text()
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    chosen = selection["selected"][0]["source_csv_row"]
    additions = [dict(chosen, filestem=chosen["filestem"].replace("_01_WRI-R1_", "_02_WRI-R1_"), study_number="2"),
        dict(chosen, filestem=chosen["filestem"].replace("_WRI-R1_", "_WRI-R2_"))]
    rows.extend(additions)
    if getattr(request, "param", None):
        # Two full-CSV images have a literal O gender code in the fixed real
        # release. They are outside the positive-only discovery/selection index.
        for number, projection in [(1230151360, "1"), (1230151390, "2")]:
            row = dict(chosen, filestem=f"0412_{number}_01_WRI-R{projection}_O016", patient_id="412",
                study_number="1", timehash=str(number), gender="O", age="16.7", projection=projection)
            if request.param == "gender_conflict":
                row["gender"] = "F"
            rows.append(row)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=graz.COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    value = stream.getvalue().encode()
    (raw / "metadata/graz-dataset.csv").write_bytes(value)
    selection["source_pins"]["graz-dataset.csv"] = {"path": "metadata/graz-dataset.csv", "sha256": sha(value), "bytes": len(value)}
    put(raw / "selection.json", selection)
    for name in ("acquisition-report.json", "download-ledger.json"):
        value = load(raw / name)
        value["selection_sha256"] = sha((raw / "selection.json").read_bytes())
        put(raw / name, value)
    parent = tmp_path / "frozen-parent"
    graz.prepare_graz_benchmark(raw, parent, synthetic_fixture=True)
    return raw, parent


def create(inputs, output):
    raw, parent = inputs
    return scope.audit_graz_patient_scope(raw, parent, output, synthetic_fixture=True)


def snapshot(root):
    return {p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def rehash_output(output):
    manifest = load(output / "manifest.json")
    manifest["artifacts"] = {name: {"sha256": sha((output / name).read_bytes()), "bytes": (output / name).stat().st_size}
        for name in scope.ARTIFACT_NAMES}
    put(output / "manifest.json", manifest)


def rehash_parent(parent):
    preparation = load(parent / "preparation.json")
    for name, key in [("references.json", "reference_digest"), ("cases.json", "case_digest"), ("identity_manifest.json", "manifest_digest")]:
        preparation[key] = digest(load(parent / name))
    put(parent / "preparation.json", preparation)


def test_whole_frozen_patient_scope_excludes_uncollected_images_and_preserves_split(inputs, tmp_path):
    output = tmp_path / "audit"
    report = create(inputs, output)
    assert report["csv"] == {"images": 16, "source_patients": 14, "source_patient_study_keys": 15, "columns": list(graz.COLUMNS)}
    reservation = report["frozen_reservation"]
    assert reservation["source_patients"] == reservation["selected_images"] == 12
    assert reservation["images"] == 14 and reservation["source_patient_study_keys"] == 13
    assert reservation["patients_by_split"] == {"calibration": 4, "holdout": 8}
    assert reservation["csv_images_by_split"] == {"calibration": 6, "holdout": 8}
    assert reservation["all_patient_images_excluded"] and reservation["original_selection_and_splits_unchanged"]
    reserved = [json.loads(line) for line in (output / "reserved-patient-images.jsonl").read_text().splitlines()]
    assert sum(not r["is_original_selected_image"] for r in reserved) == 2
    candidates = [json.loads(line) for line in (output / "candidates.jsonl").read_text().splitlines()]
    assert len(candidates) == 1
    assert not ({r["source_patient_id"] for r in reserved} & {r["source_patient_id"] for r in candidates})
    assert report["bonelesion_outside_reserved_patients"]["images"] == 2
    assert report["new_positive_metadata_candidates"] == {"images": 1, "source_patients": 1, "source_patient_study_keys": 1}
    assert candidates[0]["production_eligible"] is False
    assert candidates[0]["original_polygon_reverified"] is False and candidates[0]["assigned_split"] is None


def test_unknown_negative_and_paper_study_discrepancy_are_reported_not_invented(inputs, tmp_path):
    report = create(inputs, tmp_path / "audit")
    negative = report["negative_supervision"]
    assert negative["explicit_normal_column"] is negative["explicit_no_bonelesion_column"] is None
    assert negative["fracture_visible_csv_counts"] == {"": 16}
    assert negative["clinical_negative_labels_derived"] == 0
    assert not negative["blank_fracture_is_clinical_negative"] and not negative["unindexed_bonelesion_is_clinical_negative"]
    comparison = report["paper_study_comparison"]
    assert comparison["paper_reported_studies"] == 10643
    assert comparison["csv_patient_study_keys"] == 15 and not comparison["reconciled"]
    assert not comparison["applies_to_original_release"]
    assert not report["readiness"]["clinical_ground_truth_verified"]


@pytest.mark.parametrize("inputs", ["literal_other_gender"], indirect=True)
def test_full_csv_retains_literal_other_gender_rows_outside_positive_selection(inputs, tmp_path):
    output = tmp_path / "audit"
    report = create(inputs, output)
    assert report["csv"]["images"] == 18 and report["csv"]["source_patients"] == 15
    assert report["csv"]["source_patient_study_keys"] == 16
    assert report["frozen_reservation"]["images"] == 14
    assert report["new_positive_metadata_candidates"]["images"] == 1
    assert scope.verify_graz_patient_scope(output, synthetic_fixture=True) == report


@pytest.mark.parametrize("inputs", ["gender_conflict"], indirect=True)
def test_literal_other_gender_cannot_hide_filename_csv_disagreement(inputs, tmp_path):
    with pytest.raises(ValueError, match="filename/gender identity"):
        create(inputs, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_readonly_verify_has_no_network_model_or_image_decoding_and_no_file_changes(inputs, tmp_path, monkeypatch):
    raw, parent = inputs
    before_raw, before_parent = snapshot(raw), snapshot(parent)
    def forbidden(*args, **kwargs):
        pytest.fail("Metadata-only audit attempted image/source pipeline work")
    monkeypatch.setattr(Image, "open", forbidden)
    monkeypatch.setattr(graz, "_read_sources", forbidden)
    monkeypatch.setattr(graz, "verify_graz_preparation", forbidden)
    import socket
    monkeypatch.setattr(socket, "socket", forbidden)
    output = tmp_path / "audit"
    expected = create(inputs, output)
    before_output = snapshot(output)
    assert scope.verify_graz_patient_scope(output, synthetic_fixture=True) == expected
    assert snapshot(output) == before_output
    assert snapshot(raw) == before_raw and snapshot(parent) == before_parent
    assert expected["model_calls"] == expected["network_requests"] == expected["images_decoded"] == expected["images_downloaded"] == 0


def test_existing_output_is_never_reused(inputs, tmp_path):
    output = tmp_path / "audit"
    create(inputs, output)
    before = snapshot(output)
    with pytest.raises(FileExistsError):
        create(inputs, output)
    assert snapshot(output) == before


@pytest.mark.parametrize("root_index", [0, 1])
def test_output_inside_immutable_inputs_is_refused_before_writes(inputs, root_index):
    output = inputs[root_index] / "illegal-audit"
    with pytest.raises(ValueError, match="immutable"):
        create(inputs, output)
    assert not output.exists()


def test_synthetic_mode_must_be_explicit_and_cannot_claim_fixed_original_validation(inputs, tmp_path):
    with pytest.raises(ValueError, match="checksum"):
        scope.audit_graz_patient_scope(*inputs, tmp_path / "not-real")
    output = tmp_path / "fixture"
    create(inputs, output)
    with pytest.raises(ValueError, match="explicit validation mode"):
        scope.verify_graz_patient_scope(output)


@pytest.mark.parametrize("mutation", ["csv", "v2", "selection_version", "selection_seed", "source_parent_bytes", "provenance"])
def test_input_version_selection_and_provenance_bindings_are_checked(inputs, tmp_path, mutation):
    raw, parent = inputs
    if mutation == "csv":
        for root in (raw, parent / "source"):
            path = root / "metadata/graz-dataset.csv"
            path.write_bytes(path.read_bytes().replace(b",F,10,", b",M,10,", 1))
    elif mutation == "v2":
        for root in (raw, parent / "source"):
            path = root / "metadata/graz-v2-metadata.json"
            value = load(path); value["version"] = 3; put(path, value)
    elif mutation.startswith("selection_"):
        for root in (raw, parent / "source"):
            path = root / "selection.json"; value = load(path)
            value["version" if mutation == "selection_version" else "seed"] = "changed"
            put(path, value)
    elif mutation == "source_parent_bytes":
        path = raw / "metadata/graz-label-audit.json"; path.write_bytes(b"{ }\n")
    else:
        path = parent / "preparation.json"; value = load(path)
        value["provenance"]["source_csv_sha256"] = "0" * 64; put(path, value)
    with pytest.raises(ValueError):
        create(inputs, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_coherently_rehashed_parent_cannot_change_frozen_patient_split(inputs, tmp_path):
    raw, parent = inputs
    path = parent / "references.json"; refs = load(path)
    refs[0]["split"] = "holdout"; put(path, refs)
    rehash_parent(parent)
    with pytest.raises(ValueError, match="4/8 reservation"):
        create(inputs, tmp_path / "rejected")


@pytest.mark.parametrize("artifact", ["summary.json", "candidates.jsonl", "reserved-patients.json"])
def test_rehashed_derived_artifacts_cannot_override_source_recomputation(inputs, tmp_path, artifact):
    output = tmp_path / "audit"; create(inputs, output)
    path = output / artifact
    if artifact == "summary.json":
        value = load(path); value["new_positive_metadata_candidates"]["images"] = 1000; put(path, value)
    elif artifact == "reserved-patients.json":
        value = load(path); value[0]["all_csv_filestems"] = []; put(path, value)
    else:
        path.write_bytes(b"")
    rehash_output(output)
    with pytest.raises(ValueError, match="recomputed hashes"):
        scope.verify_graz_patient_scope(output, synthetic_fixture=True)


def test_contract_change_or_extra_artifact_blocks_verification(inputs, tmp_path):
    output = tmp_path / "audit"; create(inputs, output)
    path = output / "manifest.json"; manifest = load(path)
    manifest["contract"]["selection_version"] = "changed"; put(path, manifest)
    with pytest.raises(ValueError, match="contract"):
        scope.verify_graz_patient_scope(output, synthetic_fixture=True)
    manifest["contract"] = scope.patient_scope_contract(); put(path, manifest)
    (output / "unexpected.txt").write_text("unexpected")
    with pytest.raises(ValueError, match="inventory"):
        scope.verify_graz_patient_scope(output, synthetic_fixture=True)
