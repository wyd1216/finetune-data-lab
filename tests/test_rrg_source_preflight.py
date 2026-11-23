import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zlib import crc32

import pytest

from finetune_data_lab.rrg import file_sha
from finetune_data_lab.rrg_idc import inspect_collection, inspect_sources
from finetune_data_lab.storage import read_json, write_json


@pytest.fixture
def petwb(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_petwb_bone_rrg
    return build_petwb_bone_rrg


def pair_fixture():
    pairs, ends = {}, {}
    decisions = {"a": "accepted", "b": "prior_comparison", "c": "empty_report"}
    for i, key in enumerate(decisions):
        pairs[key] = []
        for j, name in enumerate(("ct.nii.gz", "pet.nii.gz", "ct.json", "pet.json")):
            entry = SimpleNamespace(filename=f"{key}/{name}", header_offset=(4*i+j)*10, compress_size=8,
                                    file_size=12, CRC=i*4+j)
            pairs[key].append((name, entry))
            ends[entry.filename] = entry.header_offset + 10
    pairs["b"][0][1].CRC = pairs["a"][0][1].CRC
    pairs["c"][0][1].CRC = pairs["a"][0][1].CRC
    pairs["c"][0][1].file_size += 1
    files = {k: {"checksum": "test", "size": 10, "record": 1} for k in ("rawdata.zip", "meta_data.csv", "report_zh.xlsx")}
    return decisions, pairs, ends, files


@pytest.mark.parametrize(("witness", "accepted", "pending"), [(None, 0, 1), ("same", 0, 0), ("different", 1, 0)])
def test_crc_candidate_requires_full_hash_or_quarantine(petwb, tmp_path, witness, accepted, pending):
    decisions, pairs, ends, files = pair_fixture()
    plan = petwb.acquisition_plan(decisions, pairs, ends, files)
    assert plan["scheduled_studies"] == ["a", "b"] and plan["identity_only_studies"] == ["b"]
    assert plan["skipped_before_download"] == ["c"] and plan["scheduled_range_bytes"] == 80
    assert plan["frozen_split"] == {"a": "train"}
    make_files = lambda ct, pet: {"files": {n: {"sha256": value, "bytes": 12}
                                            for n, value in (("ct.nii.gz", ct), ("pet.nii.gz", pet))}}
    receipts = {"a": make_files("first", "pet-a")}
    if witness:
        receipts["b"] = make_files("first" if witness == "same" else "other", "pet-b")
    result = petwb.deliver(tmp_path, decisions, receipts, {}, {}, files, {"a": ("finding", "impression")}, plan=plan)
    assert result["accepted_bone_metastasis_exams"] == accepted and result["unresolved_identity_studies"] == pending
    petwb.freeze_plan(tmp_path, plan)
    petwb.freeze_plan(tmp_path, plan)
    with pytest.raises(ValueError, match="plan changed"):
        petwb.freeze_plan(tmp_path, plan | {"scheduled_studies": ["a"]})


def test_offline_metadata_cannot_fall_back_to_network(petwb, tmp_path, monkeypatch):
    monkeypatch.setattr(petwb.httpx, "stream", lambda *a, **k: pytest.fail("unexpected network access"))
    with pytest.raises(ValueError, match="missing from cache"):
        petwb.source_inputs(tmp_path, tmp_path)


def test_cached_volume_still_matches_publisher_crc(petwb, tmp_path):
    target = tmp_path / "study"
    target.mkdir()
    path = target / "ct.nii.gz"
    path.write_bytes(b"bad!")
    entry = SimpleNamespace(filename="official-member", file_size=4, CRC=crc32(b"good"))
    info = {"source_member": entry.filename, "bytes": 4, "sha256": file_sha(path), "zip_crc32": f"{entry.CRC:08x}"}
    with pytest.raises(ValueError, match="CRC32"):
        petwb.verify_members(target, {"study_id": "study", "files": {path.name: info}}, [(path.name, entry)])


def test_yield_counts_newly_delivered_studies_and_distinguishes_a_cache_only_replay(petwb, tmp_path, monkeypatch):
    stage = tmp_path / "dataset"
    stage.mkdir()
    (stage / "train.jsonl").write_text('{"study_id":"new"}\n{"study_id":"cached"}\n')
    for name in ("validation", "test"):
        (stage / f"{name}.jsonl").write_text("")
    monkeypatch.setattr(petwb.time, "monotonic", lambda: 4600.0)
    manifest = {"release": "example", "acquisition_plan_sha256": "test"}
    petwb.record_yield(tmp_path, stage, manifest, {"new", "failed-witness"}, 1000.0, 1001.0)
    petwb.record_yield(tmp_path, stage, manifest, set(), 1000.0, 1001.0)
    first, cached = [json.loads(s) for s in (tmp_path / "yield.jsonl").read_text().splitlines()]
    assert first["newly_queued_source_exams"] == 2 and first["reused_eligible_exams"] == 1
    assert first["newly_materialized_eligible_exams_per_build_hour"] == 1
    assert cached["reused_eligible_exams"] == 2 and cached["newly_materialized_eligible_exams"] == 0
    assert cached["newly_materialized_eligible_exams_per_build_hour"] is None


def test_ct_preflight_uses_authenticated_pins_and_full_build_checks_payload(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_bone_rrg_ct_training import held_ct_identities
    root = tmp_path / "holdout"
    root.mkdir()
    relative = "volumes/example.nii.gz"
    expected = hashlib.sha256(b"orig").hexdigest()
    row = {"source_id": "CancerVerse:s", "patient_id": "CancerVerse:p", "exam_id": "s", "images": [relative]}
    (root / "test.jsonl").write_text(json.dumps(row) + "\n")
    (root / "validation.jsonl").write_text("")
    files = {f.name: file_sha(f) for f in root.glob("*.jsonl")}
    write_json(root / "manifest.json", {"artifacts": files | {relative: expected}})
    write_json(root.with_suffix(".validation.json"), {"status": "passed", "manifest_sha256": file_sha(root/"manifest.json")})
    assert held_ct_identities(root, metadata_only=True) == ({"p"}, {expected}, {"s"})
    (root / "volumes").mkdir()
    (root / relative).write_bytes(b"oops")
    with pytest.raises(ValueError, match="differs from its pin"):
        held_ct_identities(root, metadata_only=False)
    (root / "test.jsonl").write_text("")
    with pytest.raises(ValueError, match="partition differs"):
        held_ct_identities(root, metadata_only=True)


def series(uid, modality, study="s", patient="p"):
    return dict(SeriesInstanceUID=uid, StudyInstanceUID=study, PatientID=patient, Modality=modality,
                collection_id="example", series_size_MB=1., source_DOI="source", license_short_name="license")


def test_idc_requires_exact_ct_or_mr_reference_label_and_patient_study():
    entries = [series("mr", "MR"), series("ct", "CT"), series("slide", "SM"), series("sr", "SR"),
               series("good", "RTSTRUCT"), series("also", "RTSTRUCT"), series("wrong", "SEG"),
               series("label", "SEG"), series("separate", "RTSTRUCT", study="other", patient="other"),
               series("unknown1", "MR", study="ambiguous", patient="a"), series("unknown2", "RTSTRUCT", study="ambiguous", patient="b")]
    links = {"RTSTRUCT": {k: dict(referenced_SeriesInstanceUID="mr", ROINames=["GTV_Mass"]) for k in ("good", "also", "separate")},
             "SEG": {k: dict(segmented_SeriesInstanceUID=v, SegmentationType="BINARY", SegmentedPropertyType_CodeMeanings=[label])
                     for k,v,label in (("wrong", "slide", "Neoplasm"), ("label", "ct", "Neoplasm-like"))}}
    report = inspect_collection(entries, links, {"gtv_mass", "neoplasm"})
    mr, ct = (report["modalities"][k] for k in ("MR", "CT"))
    assert mr["matched_studies_in_supplied_indexes"] == mr["matched_patients_in_supplied_indexes"] == 1
    assert mr["matched_series_pairs"] == 2 and mr["matched_image_and_annotation_bytes_estimate"] == 3_000_000
    assert ct["same_study_objects"]["RTSTRUCT"] == 1 and ct["matched_series_pairs"] == 0
    assert report["paired_original_report_count"] is None and report["rows_with_unresolved_study_or_patient"] == 2
    assert report["annotation_reasons"] == {"patient_or_study_reference_mismatch": 1, "reference_outside_ct_mr": 1,
                                           "no_exact_target_label": 1}
    assert inspect_collection(entries, {}, {"x"})["modalities"]["MR"]["matched_series_pairs"] is None


def test_idc_cli_reads_matching_versions_and_writes_candidate_references(tmp_path, capsys):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from finetune_data_lab.cli import main
    idx, rt, output = [tmp_path / s for s in ("series.parquet", "rt.parquet", "output.json")]
    def write(path, rows, version):
        pq.write_table(pa.Table.from_pylist(rows).replace_schema_metadata({b"idc_index_data_version": version}), path)
    write(idx, [series("i", "MR"), series("r", "RTSTRUCT")], b"v1")
    references = [dict(SeriesInstanceUID="r", referenced_SeriesInstanceUID="i", ROINames=["GTV_Mass"])]
    write(rt, references, b"v1")
    assert main(["rrg", "inspect-idc", "--index", str(idx), "--rtstruct-index", str(rt), "--collection-contains", "AMPL",
                 "--target-label", "GTV_Mass", "--output", str(output)]) == 0
    assert "candidate_pairs" not in capsys.readouterr().out
    assert read_json(output)["collections"]["example"]["candidate_pairs"][0]["image_series_uid"] == "i"
    assert read_json(output)["metadata_shortlist"] == [{"candidate_patients": 1, "candidate_studies": 1,
            "candidate_patients_per_estimated_GB": 500.0, "collection": "example", "modality": "MR", "estimated_bytes": 2_000_000}]
    with pytest.raises(ValueError, match="No IDC collection"):
        inspect_sources(idx, [], ["GTV_Mass"], collection_contains=["absent"])
    write(rt, references, b"v2")
    with pytest.raises(ValueError, match="same identifiable release"):
        inspect_sources(idx, ["example"], ["GTV_Mass"], rtstruct_index=rt)
