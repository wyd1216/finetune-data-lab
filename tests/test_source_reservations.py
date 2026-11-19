"""Identity isolation checks on synthetic metadata; no clinical assertions."""
import copy
import json

import pytest

from finetune_data_lab.source_reservations import candidate_patient_reservations, write_candidate_reservations


def rows(n):
    return [{"source_patient_id": f"EAY131-{i}", "patient_key": f"tcia:EAY131:v1:EAY131-{i}",
             "series_status": "observed", "study_uids": [f"1.2.{i}"],
             "series": [{"PatientID": f"EAY131-{i}", "StudyInstanceUID": f"1.2.{i}",
                         "SeriesInstanceUID": f"1.3.{i}.{j}"} for j in range(3)]} for i in range(1, n + 1)]


def test_patient_reservations_are_order_independent_and_keep_all_derivatives_together():
    source = rows(27)
    result = candidate_patient_reservations(source)
    assert result == candidate_patient_reservations(list(reversed(source)))
    assert [sum(r["partition"] == name for r in result) for name in ("development", "validation", "test")] == [21, 3, 3]
    assert all(len(r["series_uids"]) == 3 and r["all_patient_derivatives_inherit_partition"] for r in result)


@pytest.mark.parametrize("bad", ["case_id", "duplicate", "patient_link", "shared_study", "shared_series", "summary"])
def test_metadata_identity_conflicts_do_not_create_test_patients(bad):
    source = rows(2)
    if bad == "case_id": source[0]["patient_key"] = "PMC123_1"
    elif bad == "duplicate": source[1] = copy.deepcopy(source[0])
    elif bad == "patient_link": source[0]["series"][0]["PatientID"] = "EAY131-2"
    elif bad == "shared_study": source[1]["series"][0]["StudyInstanceUID"] = source[0]["study_uids"][0]
    elif bad == "shared_series": source[1]["series"][0]["SeriesInstanceUID"] = source[0]["series"][0]["SeriesInstanceUID"]
    else: source[0]["study_uids"] = []
    with pytest.raises(ValueError): candidate_patient_reservations(source)


def test_missing_or_incomplete_source_is_not_a_validated_medical_test(tmp_path):
    result = write_candidate_reservations(tmp_path)
    assert result["status"] == "partial" and result["patient_counts"] == {}
    directory = tmp_path / "eay131"
    directory.mkdir()
    source = rows(2)
    source[1].update(series_status="failed", series=[], study_uids=[])
    (directory / "patients.jsonl").write_text("\n".join(json.dumps(r) for r in source) + "\n")
    result = write_candidate_reservations(tmp_path)
    assert result["status"] == "partial" and result["clinical_test_set_ready"] is False
    saved = json.loads((tmp_path / result["path"]).read_text())
    assert saved["global_patient_independence_established"] is False
    assert saved["unknown_patient_sources"]["btxrd"] == "train_only_auxiliary_source_group"
