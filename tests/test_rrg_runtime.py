import sys
from pathlib import Path

import pytest

from finetune_data_lab.rrg import export_visual_report, file_sha, jsonl, register_release, verify_report_release
from finetune_data_lab.rrg_history import audit, index, patient_key, permitted
from finetune_data_lab.rrg_run import TransferLedger, TransferLimit, checkpoint
from finetune_data_lab.storage import append_event, read_json, write_json


@pytest.mark.parametrize("custom", [False, True])
def test_spine_mets_index_paths_keep_frozen_defaults(tmp_path, monkeypatch, custom):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import acquire_spine_mets_rrg_holdout as spine

    run = tmp_path / "run"
    args = ["acquire", "--run", str(run)]
    index, seg = spine.DEFAULT_INDEX, spine.DEFAULT_SEG_INDEX
    if custom:
        index, seg = tmp_path / "series.parquet", tmp_path / "seg.parquet"
        args.extend(["--index", str(index), "--seg-index", str(seg)])
    calls = []

    def freeze(*paths):
        calls.append(paths)
        return {"cohort": [], "excluded_before_download": []}

    monkeypatch.setattr(spine, "freeze", freeze)
    monkeypatch.setattr(sys, "argv", args)
    spine.main()
    assert calls == [(run, index, seg, spine.PROBE / "source-metadata/spine-clinical.xlsx",
                      spine.PROBE / "contract.json")]


@pytest.mark.parametrize("flag", ["--index", "--seg-links"])
def test_myeloma_partial_index_override_cannot_reuse_old_selection(tmp_path, monkeypatch, capsys, flag):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import acquire_myeloma_rrg_holdout as myeloma

    write_json(tmp_path / "selection.json", {"cohort": []})
    monkeypatch.setattr(sys, "argv", ["acquire", "--run", str(tmp_path), flag, "changed.parquet"])
    with pytest.raises(SystemExit) as exc:
        myeloma.main()
    assert exc.value.code == 2
    assert "--index and --seg-links" in capsys.readouterr().err
    assert read_json(tmp_path / "selection.json") == {"cohort": []}


def test_transfer_ledger_carries_interrupted_charge_across_restart(tmp_path):
    def open_ledger():
        return TransferLedger(tmp_path, "pinned-source", max_requests=3, max_bytes=10)

    ledger = open_ledger()
    with ledger.transfer("one", 5) as count:
        count(3)
    append_event(ledger.events, {"event": "reserve", "number": 1, "bytes": 5, "object": "interrupted"})
    reopened = open_ledger()
    assert reopened.stats == {"requests": 2, "body_bytes_read": 3, "charged_bytes": 8, "interrupted_reservations": 1}
    with pytest.raises(TransferLimit):
        with reopened.transfer("too big after resume", 3):
            pass
    with reopened.transfer("two bytes", 2) as count:
        count(2)
    assert open_ledger().stats["charged_bytes"] == 10


def test_exam_audit_rejects_modified_petwb_report_before_reading_images(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_bone_rrg_exams as exams

    root = tmp_path / "petwb-bone-rrg-v2"
    monkeypatch.setattr(exams, "DATA", tmp_path)
    monkeypatch.setattr(exams, "COHORTS", {root.name: "CT+PET"})
    frozen = {"synthetic": "train"}
    write_json(root / "audit.json", {"frozen_split": frozen})
    split_file = root / "train.jsonl"
    split_file.write_text(jsonl([{"findings": "original"}]))
    write_json(root / "manifest.json", {"split_manifest_sha256": exams.digest(frozen),
                                       "index_sha256": {split_file.name: file_sha(split_file)}})
    item = {"path": root.name, "manifest_sha256": file_sha(root / "manifest.json"),
            "splits": {"train": 1, "validation": 0, "test": 0}}
    write_json(tmp_path / "catalog.json", {"assets": [item]})
    write_json(root.with_suffix(".validation.json"), item)
    split_file.write_text(jsonl([{"findings": "changed"}]))
    with pytest.raises(ValueError, match="Changed exam metadata"):
        exams.collect()


def test_stage_replay_verifies_input_and_real_file(tmp_path):
    out = tmp_path / "paired.nii.gz"
    out.write_bytes(b"pin")
    receipt = tmp_path / "receipt.json"
    binding = {"parent": "known", "phases": ["native", "arterial"]}
    assert checkpoint(tmp_path, receipt, binding) is None
    saved = checkpoint(tmp_path, receipt, binding, [out.name])
    assert checkpoint(tmp_path, receipt, binding) == saved
    with pytest.raises(ValueError, match="inputs changed"):
        checkpoint(tmp_path, receipt, binding | {"phases": ["arterial", "native"]})
    out.write_bytes(b"changed")
    with pytest.raises(ValueError, match="file changed"):
        checkpoint(tmp_path, receipt, binding)


def test_history_distinguishes_reservation_dispatch_and_training_partition(tmp_path):
    data, runs = tmp_path / "data", tmp_path / "runs"
    benchmarks = data / "benchmarks"
    write_json(data / "catalog.json", {"assets": []})
    write_json(benchmarks / "graz-bone-reference-v1/identity_manifest.json",
               {"patient_groups": ["graz:14825193:v2:patient:0005"]})
    write_json(benchmarks / "graz-patient-positive-reserve-v1.identities.json",
               {"patient_groups": ["graz:14825193:v2:patient:6"]})
    ref = benchmarks / "graz-localization-reference-v1/references.jsonl"
    ref.parent.mkdir()
    ref.write_text(jsonl([{"patient_group": "graz:14825193:v2:patient:5", "id": "x"}]))
    folder = runs / "graz-localization-calibration-v1"
    write_json(folder / "report.json", {"selected_reference_ids": ["x"], "status": "complete",
                                       "model_usage": {"model_calls": 1}})
    (folder / "predictions.jsonl").write_text(jsonl([{"id": "x", "request_sha256": "request"}]))
    (folder / "inference_events.jsonl").write_text(jsonl([{"event": "started", "id": 18},
                                                         {"event": "finished", "id": 18, "model_calls": 1}]))
    package = benchmarks / "graz-wrist-rrg-holdout-test"
    package.mkdir()
    (package / "test.jsonl").write_text(jsonl([{"patient_id": "GRAZPEDWRI-DX:05", "exam_id": "wrist", "split": "test"}]))
    history = index(data, runs)
    assert not permitted(patient_key("05", "GRAZPEDWRI-DX"), "test", history)
    assert permitted(patient_key("5", "another-source"), "test", history)
    assert history["usage"]["GRAZPEDWRI-DX:6"][0]["role"] == "reserved"
    check = audit(package, data, runs)
    assert check["conflicts_by_split"] == {"test": 1}
    assert check["history_roles_by_split"] == {"test": {"reserved": 1, "calibration": 1, "model_dispatch": 1}}


def test_report_adapter_keeps_metadata_out_of_prompt_and_detects_cross_split(tmp_path):
    data = tmp_path / "package"
    data.mkdir()
    image = data / "image.png"
    image.write_bytes(b"portable-bytes")
    raw = {"patient_id": "hidden-source", "exam_id": "exam-one", "images": ["image.png"], "instruction": "Report",
           "report": "visible report", "findings": "finding", "impression": "impression", "split": "validation"}
    item = export_visual_report(raw, "trl")
    assert set(item) == {"images", "prompt", "completion"} and "hidden-source" not in jsonl([item])
    (data / "validation.jsonl").write_text(jsonl([raw]))
    (data / "test.jsonl").write_text(jsonl([raw | {"exam_id": "exam-two", "split": "test"}]))
    manifest = data / "manifest.json"
    write_json(manifest, {"files": {p.name: file_sha(p) for p in data.iterdir()}})
    write_json(data.with_suffix(".validation.json"),
               {"manifest_sha256": file_sha(manifest), "splits": {"validation": 1, "test": 1}})
    with pytest.raises(ValueError, match="crosses RRG partitions"):
        verify_report_release(data)


def test_duplicate_reasons_separate_text_only_from_actual_volume_collision(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_bone_rrg_ct_training import duplicate_reasons

    result = duplicate_reasons({("report", "template"): ["a", "b"], ("ct", "bytes"): ["b", "c"],
                                ("patient", "same-independent-check"): ["d"]})
    assert result == {"a": ["report"], "b": ["ct", "report"], "c": ["ct"]}


def test_release_catalog_reuses_noncommercial_registration_on_resume(tmp_path):
    package = tmp_path / "releases" / "ct-research"
    manifest = package / "manifest.json"
    catalog = tmp_path / "catalog.json"
    write_json(catalog, {"assets": []})
    write_json(manifest, {"files": {}})
    write_json(package.with_suffix(".validation.json"), {"manifest_sha256": file_sha(manifest),
               "status": "partial", "source_patients": 2, "splits": {"train": 2}})
    options = {"asset_id": "ct_research", "purpose": "research", "license_name": "CC-BY-NC-ND-4.0"}
    record = register_release(tmp_path, package, **options)
    assert record["access_policy"] == "local_noncommercial_immutable_published_version"
    assert record["source_patient_groups"] == 2
    assert register_release(tmp_path, package, **options) == record
    assert read_json(catalog)["assets"] == [record]
