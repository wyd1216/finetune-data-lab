import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def cancerverse(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("build_public_cancerverse_bone")


def source_volume(module, patient, report, index=1, phase="portal_venous"):
    return {
        module.PATIENT: patient,
        module.IMAGE: f"CV_{index:08}",
        "phase": phase,
        "report": report,
    }


@pytest.mark.parametrize("report", [
    "Clinical information:\nHemangioma LWK 3.\nFindings: No acute change.",
    "Findings: Hepatic hemangioma and degenerative change at LWK 3.",
    "Findings: Lesion in LWK 3 (metastasis?, hemangioma?).",
    "Findings: Possible hemangioma LWK 3.",
    "Findings: Hemangioma LWK 3 appears unchanged.",
    "Findings: No intraosseous lipoma in the right femoral neck.",
])
def test_addon_rejects_ineligible_report_evidence(cancerverse, report):
    assert cancerverse.primary_addon_evidence(report) is None


def test_addon_keeps_paired_phases_and_excludes_existing_patients(cancerverse):
    report = "Indication: Abdominal symptoms. Findings: Hemangioma in the body of LWK1."
    groups = {
        "a": [source_volume(cancerverse, "new", report, 2, "arterial_late"),
              source_volume(cancerverse, "new", report, 1)],
        "b": [source_volume(cancerverse, "existing", report, 3)],
        "c": [source_volume(cancerverse, "bad", report, 4),
              source_volume(cancerverse, "bad", "Hemangioma T10.", 5)],
    }
    rows, audit = cancerverse.select_primary_addon(groups, set(), {"existing"})
    assert [r["study_id"] for r in rows] == ["a"]
    assert rows[0]["report"] == report
    assert rows[0]["source_quote"] == "Findings: Hemangioma in the body of LWK1."
    assert [v["phase"] for v in rows[0]["source_volumes"]] == ["portal_venous", "arterial_late"]
    assert audit["existing_exam_or_patient"] == audit["inconsistent_report_or_patient"] == 1


def test_date_only_report_aliases_are_isolated_from_all_splits(cancerverse, tmp_path):
    report = "Intraosseous lipomas in the right femoral neck. Prior unrelated surgery in {date}."
    groups = {
        "a": [source_volume(cancerverse, "patient-a", report.format(date="11/2022"))],
        "b": [source_volume(cancerverse, "patient-b", report.format(date="11/2023"), 2)],
    }
    rows, audit = cancerverse.select_primary_addon(groups, set(), set())
    assert audit["report_identity_conflict_candidates"] == 2
    assert {r["isolation_reason"] for r in rows} == {cancerverse.REPORT_IDENTITY_CONFLICT}
    assert rows[0]["report"] != rows[1]["report"]
    receipts = {
        r["study_id"]: {"volumes": {"ct": {"source_sha256": r["study_id"]}}}
        for r in rows
    }
    counts, hashes, duplicates = cancerverse.write_subsets(tmp_path, rows, receipts)
    assert counts == {"primary_benign_intraosseous_lipoma": {"candidate": 2}}
    assert not duplicates
    candidate_file, = hashes
    with (tmp_path / candidate_file).open() as stream:
        assert [json.loads(line)["report"] for line in stream] == [r["report"] for r in rows]


def test_addon_completes_interrupted_publication_receipts(cancerverse, tmp_path):
    run = tmp_path / "run"
    publish = tmp_path / "published"
    manifest = {"version": cancerverse.PRIMARY_ADDON_VERSION}
    cancerverse.write_json(publish / "manifest.json", manifest)
    validation = {"status": "passed", "manifest_sha256": cancerverse.sha(publish / "manifest.json")}
    cancerverse.write_json(run / "validation.json", validation)

    assert cancerverse.finish_primary_addon(run, publish) == manifest
    assert cancerverse.read_json(run / "result.json") == manifest
    receipt = publish.with_suffix(".validation.json")
    assert cancerverse.read_json(receipt) == validation
    assert cancerverse.finish_primary_addon(run, publish) == manifest

    cancerverse.write_json(receipt, {"status": "unexpected"})
    with pytest.raises(ValueError, match="Publication receipt has changed"):
        cancerverse.finish_primary_addon(run, publish)
    assert cancerverse.read_json(receipt) == {"status": "unexpected"}
