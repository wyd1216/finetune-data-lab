"""Synthetic DICOM reference graphs; no medical data or source truth."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

pydicom = pytest.importorskip("pydicom", reason="optional ct extra required")
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from finetune_data_lab.seg_references import (
    CT_STORAGE, SEG_STORAGE, SegReferenceError, audit_seg_references,
)


def seq(**values):
    item = Dataset()
    for field, value in values.items():
        setattr(item, field, value)
    return Sequence([item])


def save(path, ds):
    pydicom.dcmwrite(path, ds, enforce_file_format=True)


def fixture(tmp_path):
    patient = "PURELY-SYNTHETIC"
    study, ct_series, seg_series, seg_sop, frame = [generate_uid() for _ in range(5)]
    sops = [generate_uid() for _ in range(3)]
    path = tmp_path/"source-seg.dcm"
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SEG_STORAGE
    meta.MediaStorageSOPInstanceUID = seg_sop
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0"*128)
    ds.SOPClassUID, ds.SOPInstanceUID = SEG_STORAGE, seg_sop
    ds.PatientID, ds.StudyInstanceUID, ds.SeriesInstanceUID = patient, study, seg_series
    ds.Modality, ds.FrameOfReferenceUID = "SEG", frame
    ds.SegmentationType, ds.NumberOfFrames = "BINARY", 2
    ds.Rows, ds.Columns, ds.SamplesPerPixel = 3, 4, 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 1, 1, 0, 0
    ds.SegmentSequence = seq(SegmentNumber=1, SegmentLabel="synthetic source region",
                            SegmentAlgorithmType="AUTOMATIC", SegmentAlgorithmName="synthetic algorithm")
    ds.ReferencedSeriesSequence = seq(SeriesInstanceUID=ct_series, ReferencedInstanceSequence=Sequence([
        seq(ReferencedSOPClassUID=CT_STORAGE, ReferencedSOPInstanceUID=sop)[0] for sop in sops[:2]]))
    ds.PerFrameFunctionalGroupsSequence = Sequence([
        seq(DerivationImageSequence=seq(SourceImageSequence=seq(
            ReferencedSOPClassUID=CT_STORAGE, ReferencedSOPInstanceUID=sop)))[0] for sop in sops[:2]])
    # Intentionally not a valid pixel payload. A header-reference success must
    # never be confused with pixel/geometry validation or attempt pixel decode.
    ds.PixelData = b"NOT-VALID-PIXELS!"
    save(path, ds)
    metadata = [
        {"PatientID": patient, "StudyInstanceUID": study, "SeriesInstanceUID": seg_series,
         "Modality": "SEG", "ImageCount": 1, "NBIAExtra": "kept in input hash"},
        {"PatientID": patient, "StudyInstanceUID": study, "SeriesInstanceUID": ct_series,
         "Modality": "CT", "ImageCount": 3},
    ]
    inventory = {ct_series: [{"SOPInstanceUID": sop} for sop in sops]}
    return path, ds, metadata, inventory, sops


def codes(report):
    return {item["code"] for item in report["issues"]}


def assert_quarantined(report, expected):
    assert report["status"] == "quarantined"
    assert report["production_eligible"] is False
    assert report["geometry_validated"] is False
    assert report["medical_truth_validated"] is False
    assert report["training_readiness_validated"] is False
    assert expected in codes(report)


def test_header_only_reference_success_is_not_pixel_geometry_or_training_acceptance(tmp_path, monkeypatch):
    path, ds, metadata, inventory, sops = fixture(tmp_path)
    real_read = pydicom.dcmread
    calls = []

    def read(*args, **kwargs):
        assert kwargs["stop_before_pixels"] is True
        result = real_read(*args, **kwargs)
        assert "PixelData" not in result
        calls.append(True)
        return result

    def forbidden(_):
        pytest.fail("pixel_array must never be accessed")

    monkeypatch.setattr(pydicom, "dcmread", read)
    monkeypatch.setattr(Dataset, "pixel_array", property(forbidden))
    before = (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_mode)
    original_metadata, original_inventory = copy.deepcopy(metadata), copy.deepcopy(inventory)
    report = audit_seg_references(path, metadata, inventory)
    assert calls == [True]
    assert report["status"] == "references_validated" and report["issues"] == []
    assert report["source"]["sha256"] == hashlib.sha256(before[0]).hexdigest()
    assert report["source"]["PatientID"] == "PURELY-SYNTHETIC"
    assert report["source"]["literal_segments"][0]["SegmentLabel"] == "synthetic source region"
    assert report["original_referenced_ct_series_uid"] == metadata[1]["SeriesInstanceUID"]
    assert report["global_ct_sop_uids"] == report["per_frame_ct_sop_uids"] == sorted(sops[:2])
    assert report["recursive_ct_sop_uids"] == sorted(sops[:2])
    assert report["recursive_sop_occurrences"] == {uid: 2 for uid in sorted(sops[:2])}
    assert report["sop_inventory"]["source_sop_membership_validated"] is True
    assert report["sop_inventory"]["series"][0]["unique_sop_count"] == 3
    for key in ("production_eligible", "geometry_validated", "medical_truth_validated", "training_readiness_validated",
                "pixel_data_loaded", "pixel_decode_performed", "original_series_uid_substituted_using_sop_overlap"):
        assert report[key] is False
    assert before == (path.read_bytes(), path.stat().st_mtime_ns, path.stat().st_mode)
    assert metadata == original_metadata and inventory == original_inventory
    json.dumps(report, allow_nan=False)


def test_without_optional_inventory_only_header_membership_is_claimed(tmp_path):
    path, _, metadata, _, _ = fixture(tmp_path)
    report = audit_seg_references(path, metadata)
    assert report["status"] == "references_validated"
    assert report["sop_inventory"]["provided"] is False
    assert report["sop_inventory"]["source_sop_membership_validated"] is False


def test_original_uid_missing_cannot_be_replaced_by_same_patient_ct_with_identical_sops(tmp_path):
    path, ds, metadata, inventory, _ = fixture(tmp_path)
    original_ct = metadata[1]["SeriesInstanceUID"]
    wrong_ct = generate_uid()
    metadata[1]["SeriesInstanceUID"] = wrong_ct
    inventory[wrong_ct] = inventory.pop(original_ct)
    report = audit_seg_references(path, metadata, inventory)
    assert_quarantined(report, "referenced_ct_series_missing_from_metadata")
    assert report["original_referenced_ct_series_uid"] == original_ct
    assert report["referenced_ct_metadata"] is None
    assert "original_referenced_series_inventory_missing" in codes(report)
    assert report["original_series_uid_substituted_using_sop_overlap"] is False


@pytest.mark.parametrize("field,value", [("PatientID", "OTHER-SYNTHETIC-PATIENT"),
                                          ("StudyInstanceUID", "1.2.3.998877")])
def test_exact_ct_uid_still_requires_same_patient_and_study(tmp_path, field, value):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    metadata[1][field] = value
    assert_quarantined(audit_seg_references(path, metadata, inventory), "referenced_ct_identity_mismatch")


@pytest.mark.parametrize("field,value", [("PatientID", "OTHER-PATIENT"), ("StudyInstanceUID", "1.2.3.887766"), ("Modality", "CT")])
def test_seg_own_metadata_identity_must_match_literal_source(tmp_path, field, value):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    metadata[0][field] = value
    assert_quarantined(audit_seg_references(path, metadata, inventory), "seg_metadata_identity_mismatch")


def test_source_seg_series_missing_from_metadata(tmp_path):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    assert_quarantined(audit_seg_references(path, metadata[1:], inventory), "seg_series_missing_from_metadata")


def test_duplicate_metadata_uid_is_structurally_ambiguous_even_if_rows_identical(tmp_path):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    with pytest.raises(SegReferenceError, match="Duplicate metadata"):
        audit_seg_references(path, metadata+[copy.deepcopy(metadata[1])], inventory)


def test_referenced_metadata_series_must_be_ct(tmp_path):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    metadata[1]["Modality"] = "MR"
    assert_quarantined(audit_seg_references(path, metadata, inventory), "referenced_series_is_not_ct")


def test_global_and_per_frame_sops_cannot_disagree(tmp_path):
    path, ds, metadata, inventory, sops = fixture(tmp_path)
    ds.PerFrameFunctionalGroupsSequence[1].DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID = sops[2]
    save(path, ds)
    assert_quarantined(audit_seg_references(path, metadata, inventory), "global_per_frame_source_sop_mismatch")


@pytest.mark.parametrize("kind,expected", [
    ("no_global_series", "referenced_ct_series_not_unique"),
    ("empty_global", "empty_global_source_references"),
    ("no_perframe", "source_functional_group_count_mismatch"),
    ("empty_source", "empty_per_frame_source_references"),
    ("missing_derivation", "empty_per_frame_source_references"),
])
def test_empty_references_are_not_vacuously_valid(tmp_path, kind, expected):
    path, ds, metadata, inventory, _ = fixture(tmp_path)
    if kind == "no_global_series":
        del ds.ReferencedSeriesSequence
    elif kind == "empty_global":
        ds.ReferencedSeriesSequence[0].ReferencedInstanceSequence = Sequence([])
    elif kind == "no_perframe":
        del ds.PerFrameFunctionalGroupsSequence
    elif kind == "empty_source":
        ds.PerFrameFunctionalGroupsSequence[0].DerivationImageSequence[0].SourceImageSequence = Sequence([])
    else:
        del ds.PerFrameFunctionalGroupsSequence[0].DerivationImageSequence
    save(path, ds)
    assert_quarantined(audit_seg_references(path, metadata, inventory), expected)


def test_two_global_ct_series_not_accepted_by_union_of_sops(tmp_path):
    path, ds, metadata, inventory, _ = fixture(tmp_path)
    ds.ReferencedSeriesSequence.append(copy.deepcopy(ds.ReferencedSeriesSequence[0]))
    save(path, ds)
    assert_quarantined(audit_seg_references(path, metadata, inventory), "referenced_ct_series_not_unique")


def test_duplicate_global_sop_cannot_hide_in_set_equality(tmp_path):
    path, ds, metadata, inventory, _ = fixture(tmp_path)
    ds.ReferencedSeriesSequence[0].ReferencedInstanceSequence.append(
        copy.deepcopy(ds.ReferencedSeriesSequence[0].ReferencedInstanceSequence[0]))
    save(path, ds)
    assert_quarantined(audit_seg_references(path, metadata, inventory), "duplicate_global_source_sop")


def test_non_ct_sop_class_is_rejected_even_when_uid_sets_match(tmp_path):
    path, ds, metadata, inventory, _ = fixture(tmp_path)
    ds.ReferencedSeriesSequence[0].ReferencedInstanceSequence[0].ReferencedSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    save(path, ds)
    assert_quarantined(audit_seg_references(path, metadata, inventory), "source_reference_is_not_supported_ct")


def test_recursive_extra_reference_cannot_be_ignored(tmp_path):
    path, ds, metadata, inventory, sops = fixture(tmp_path)
    ds.SourceImageSequence = seq(ReferencedSOPClassUID=CT_STORAGE, ReferencedSOPInstanceUID=sops[2])
    save(path, ds)
    assert_quarantined(audit_seg_references(path, metadata, inventory), "recursive_source_sop_mismatch")


def test_nested_series_mapping_cannot_silently_redirect_original_series(tmp_path):
    path, ds, metadata, inventory, _ = fixture(tmp_path)
    other = generate_uid()
    ds.StudiesContainingOtherReferencedInstancesSequence = seq(StudyInstanceUID=ds.StudyInstanceUID,
        ReferencedSeriesSequence=seq(SeriesInstanceUID=other))
    save(path, ds)
    assert_quarantined(audit_seg_references(path, metadata, inventory), "nested_referenced_series_mismatch")


def test_nested_cross_study_reference_is_rejected(tmp_path):
    path, ds, metadata, inventory, _ = fixture(tmp_path)
    ds.StudiesContainingOtherReferencedInstancesSequence = seq(StudyInstanceUID=generate_uid())
    save(path, ds)
    assert_quarantined(audit_seg_references(path, metadata, inventory), "nested_referenced_study_mismatch")


def test_unknown_source_sop_is_checked_against_exact_bound_inventory(tmp_path):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    series = metadata[1]["SeriesInstanceUID"]
    inventory[series][0] = {"SOPInstanceUID": generate_uid()}
    report = audit_seg_references(path, metadata, inventory)
    assert_quarantined(report, "unknown_source_sop_in_bound_inventory")
    assert report["sop_inventory"]["source_sop_membership_validated"] is False


@pytest.mark.parametrize("kind", ["missing_tail", "duplicate", "empty", "extra"])
def test_inventory_must_be_complete_unique_series_count_not_just_cover_source_subset(tmp_path, kind):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    series = metadata[1]["SeriesInstanceUID"]
    if kind == "missing_tail":
        inventory[series].pop()
    elif kind == "duplicate":
        inventory[series][-1] = copy.deepcopy(inventory[series][0])
    elif kind == "empty":
        inventory[series] = []
    else:
        inventory[series].append({"SOPInstanceUID": generate_uid()})
    assert_quarantined(audit_seg_references(path, metadata, inventory), "inventory_complete_count_mismatch")


def test_inventory_rows_with_explicit_wrong_series_binding_are_rejected(tmp_path):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    series = metadata[1]["SeriesInstanceUID"]
    inventory[series][0]["SeriesInstanceUID"] = generate_uid()
    assert_quarantined(audit_seg_references(path, metadata, inventory), "inventory_row_series_mismatch")


@pytest.mark.parametrize("field,value", [("PatientID", "OTHER"), ("StudyInstanceUID", "1.2.3.444"),
                                          ("SOPClassUID", "1.2.840.10008.5.1.4.1.1.4")])
def test_optional_inventory_row_identity_cannot_contradict_series_metadata(tmp_path, field, value):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    series = metadata[1]["SeriesInstanceUID"]
    inventory[series][0][field] = value
    expected = "inventory_row_is_not_supported_ct" if field == "SOPClassUID" else "inventory_row_identity_mismatch"
    assert_quarantined(audit_seg_references(path, metadata, inventory), expected)


def test_one_sop_cannot_belong_to_two_provided_ct_series(tmp_path):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    other = copy.deepcopy(metadata[1])
    other["SeriesInstanceUID"] = generate_uid()
    metadata.append(other)
    inventory[other["SeriesInstanceUID"]] = copy.deepcopy(inventory[metadata[1]["SeriesInstanceUID"]])
    assert_quarantined(audit_seg_references(path, metadata, inventory), "inventory_sop_series_ownership_conflict")


def test_a_seg_sop_cannot_be_masqueraded_as_its_own_ct_source(tmp_path):
    path, ds, metadata, inventory, _ = fixture(tmp_path)
    own = str(ds.SOPInstanceUID)
    ds.ReferencedSeriesSequence[0].ReferencedInstanceSequence[0].ReferencedSOPInstanceUID = own
    ds.PerFrameFunctionalGroupsSequence[0].DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID = own
    inventory[metadata[1]["SeriesInstanceUID"]][0] = {"SOPInstanceUID": own}
    save(path, ds)
    assert_quarantined(audit_seg_references(path, metadata, inventory), "seg_cannot_be_its_own_ct_source")


def test_nbia_string_count_and_bare_uid_inventory_are_supported(tmp_path):
    path, _, metadata, inventory, sops = fixture(tmp_path)
    metadata[1]["ImageCount"] = "3"
    inventory[metadata[1]["SeriesInstanceUID"]] = sops
    assert audit_seg_references(path, metadata, inventory)["status"] == "references_validated"


@pytest.mark.parametrize("metadata", [None, {}, [], [{}], [{"SeriesInstanceUID": "not-a-UID"}]])
def test_invalid_metadata_structure_raises(tmp_path, metadata):
    path, _, _, _, _ = fixture(tmp_path)
    with pytest.raises(SegReferenceError):
        audit_seg_references(path, metadata)


@pytest.mark.parametrize("value", [True, 0, -1, 3.0, "3.0", "03", "", "-2"])
def test_nonpositive_or_ambiguous_metadata_counts_are_rejected(tmp_path, value):
    path, _, metadata, _, _ = fixture(tmp_path)
    metadata[1]["ImageCount"] = value
    with pytest.raises(SegReferenceError, match="ImageCount"):
        audit_seg_references(path, metadata)


@pytest.mark.parametrize("inventory", [[], ["1.2.3"], {"not-a-UID": []}, {"1.2.3": {}}, {"1.2.3": [None]},
                                         {"1.2.3": [{}]}, {"1.2.3": [{"SOPInstanceUID": "bad"}]}])
def test_inventory_needs_explicit_series_binding_and_valid_original_sop_objects(tmp_path, inventory):
    path, _, metadata, _, _ = fixture(tmp_path)
    with pytest.raises(SegReferenceError):
        audit_seg_references(path, metadata, inventory)


def test_corrupt_local_file_raises_without_writing(tmp_path):
    path = tmp_path/"not-a-dicom.bin"
    path.write_bytes(b"clearly synthetic invalid format")
    _, _, metadata, _, _ = fixture(tmp_path)
    with pytest.raises(SegReferenceError, match="Cannot parse SEG header"):
        audit_seg_references(path, metadata)
    assert path.read_bytes() == b"clearly synthetic invalid format"


def test_symlink_file_and_parent_are_rejected(tmp_path):
    path, _, metadata, _, _ = fixture(tmp_path)
    alias = tmp_path/"alias.dcm"
    alias.symlink_to(path)
    with pytest.raises(SegReferenceError, match="nonsymlink"):
        audit_seg_references(alias, metadata)
    alias_dir = tmp_path/"alias-directory"
    alias_dir.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(SegReferenceError, match="nonsymlink"):
        audit_seg_references(alias_dir/path.name, metadata)


def test_missing_file_and_directory_are_rejected(tmp_path):
    _, _, metadata, _, _ = fixture(tmp_path)
    for path in (tmp_path/"missing.dcm", tmp_path):
        with pytest.raises(SegReferenceError, match="regular"):
            audit_seg_references(path, metadata)


def test_source_mutation_during_audit_aborts_instead_of_claiming_unchanged(tmp_path, monkeypatch):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    real_read = pydicom.dcmread

    def changed(*args, **kwargs):
        result = real_read(*args, **kwargs)
        with path.open("ab") as stream:
            stream.write(b"\0\0")
        return result

    monkeypatch.setattr(pydicom, "dcmread", changed)
    with pytest.raises(SegReferenceError, match="SEG changed"):
        audit_seg_references(path, metadata, inventory)


@pytest.mark.parametrize("changed_input", ["metadata", "inventory"])
def test_input_mutation_cannot_bind_old_decisions_to_new_input_hash(tmp_path, monkeypatch, changed_input):
    path, _, metadata, inventory, _ = fixture(tmp_path)
    real_read = pydicom.dcmread

    def changed(*args, **kwargs):
        result = real_read(*args, **kwargs)
        if changed_input == "metadata":
            metadata[1]["ImageCount"] = 4
        else:
            inventory[metadata[1]["SeriesInstanceUID"]][-1]["SOPInstanceUID"] = generate_uid()
        return result

    monkeypatch.setattr(pydicom, "dcmread", changed)
    with pytest.raises(SegReferenceError, match="Reference inputs changed"):
        audit_seg_references(path, metadata, inventory)
