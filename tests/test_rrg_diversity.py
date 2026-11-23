from copy import deepcopy
import hashlib
from pathlib import Path
import zlib

import numpy as np
from PIL import Image
import pytest

from finetune_data_lab.storage import write_json


@pytest.fixture
def builders(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_bone_rrg_ct_training as ct
    import build_graz_wrist_rrg_holdout as xr

    return ct, xr


def test_ct_phase_order_is_bound_to_original_inventory(builders):
    ct, _ = builders
    row = {"images": ["ex/a.nii.gz", "ex/b.nii.gz"], "source_volumes": [
        {"id": "a", "phase": "native"}, {"id": "b", "phase": "portal"}]}
    pin = {"volumes": {"a": {"phase": "native"}, "b": {"phase": "portal"}}}
    assert ct.phase_order(row, pin) == ["a", "b"]
    with pytest.raises(ValueError, match="phase order"):
        ct.phase_order(row | {"images": row["images"][::-1]}, pin)
    pin["volumes"]["b"]["phase"] = "arterial"
    with pytest.raises(ValueError, match="phase order"):
        ct.phase_order(row, pin)


@pytest.mark.parametrize("text,cohort", [
    ("PSMA PET uptake corresponds to osseous metastases in the left iliac bone.", "bone_metastasis"),
    ("History: no osseous metastases.", "explicit_no_bone_metastasis"),
    ("No bone metastases. Osseous metastases within the pelvis.", "explicit_no_bone_metastasis"),
    ("Osseous metastases at the iliac crest. No evidence of osseous metastases.", "bone_metastasis"),
])
def test_ct_rejects_external_context_and_conflicting_bone_evidence(builders, text, cohort):
    ct, _ = builders
    with pytest.raises(ValueError):
        ct.evidence({"report": text, "report_sha256": ct.text_pin(text), "comparison_present": False, "cohort": cohort})


def test_xray_checks_official_geometry_and_reference_binding(builders, tmp_path):
    _, xr = builders
    out = tmp_path / "display"
    out.mkdir()
    path = tmp_path / "example.png"
    Image.fromarray(np.arange(64, dtype=np.uint16).reshape(8, 8) * 900).save(path)
    original = path.read_bytes()
    pin = {"sha256": hashlib.sha256(original).hexdigest(), "bytes": len(original), "crc32": zlib.crc32(original),
           "member": "images/example.png", "file_id": xr.ARCHIVES[0][0]}
    write_json(path.with_suffix(".json"), pin)
    case = {"patient": "87", "exam": "01", "split": "validation", "stratum": "bonelesion",
            "images": [{"filestem": "example", "shape": [8, 8], "age": "11", "objects": [
                {"classTitle": "bonelesion", "points": {"exterior": [[1.0, 1.0], [4.5, 2.0], [2.0, 4.0]], "interior": []}}]}]}
    report, label = xr.render_case(case, tmp_path, out, set())
    assert report["instruction"] == xr.PROMPT and "Focal bone lesion" in report["findings"]
    assert label["tumor_diagnosis"] is None and label["absence_of_tumor"] is None
    assert label["original_images"][0]["objects"][0]["geometry_type"] == "polygon"
    assert xr.render_case(case, tmp_path, out, set(), pinned={"example": pin}) == (report, label)
    with pytest.raises(ValueError, match="member identity"):
        xr.render_case(case, tmp_path, out, set(), pinned={"example": pin | {"member": "wrong-patient.png"}})
    damaged = deepcopy(case)
    damaged["images"][0]["objects"][0]["points"]["exterior"][0] = [9.0, 1.0]
    with pytest.raises(ValueError, match="out-of-bounds"):
        xr.render_case(damaged, tmp_path, out, set())
