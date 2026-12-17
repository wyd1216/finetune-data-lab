from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def ablation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_btxrd_xr_ablation

    return build_btxrd_xr_ablation


def test_all_prompts_balanced_within_source_status(ablation):
    rows = [{"target_present": i < 256} for i in range(512)]
    prompts = ablation.allocate(rows)
    assert prompts == ablation.allocate(rows)
    assert len(set(ablation.PROMPTS)) == len(ablation.PROMPTS) == 8
    for part in (prompts[:256], prompts[256:]):
        assert Counter(part) == dict.fromkeys(range(8), 32)
    with pytest.raises(ValueError):
        ablation.allocate(rows[1:])


def test_scope_and_geometry_are_explicit(ablation):
    target = ablation.target
    lesion = {"cell": ["upper", "image-right"], "normalized_bbox": [710, 40, 980, 300]}
    report = target({"target_present": True, "regions": [lesion]})
    assert "upper row and image-right column" in report
    assert "[" not in report
    normal = {"target_present": False, "source_class": "normal", "regions": []}
    assert "No target bone tumor" in target(normal)
    assert "normal" not in target(normal).lower()
    for row in (dict(normal, source_class="unknown"), dict(normal, target_present=True),
                dict(normal, target_present=True, regions=[lesion, lesion])):
        with pytest.raises(ValueError):
            target(row)


def test_ablation_verification_rejects_drift_in_non_adapter_views(ablation, tmp_path):
    from validate_btxrd_xr_ablation import verify_views

    rebuilt, actual = tmp_path / "rebuilt", tmp_path / "views"
    actual.mkdir()
    report = actual / "compact.jsonl"
    report.write_text("original")
    manifest = {"parent_sha256": ablation.PARENT_SHA, "files": {report.name: ablation.file_sha(report)}}
    for folder in (rebuilt, actual):
        ablation.write_json(folder / "manifest.json", manifest)
    assert verify_views(actual, rebuilt) == manifest
    report.write_text("changed")
    with pytest.raises(ValueError, match="view changed"):
        verify_views(actual, rebuilt)
