"""Synthetic counterexamples for annotation-derived findings. No network or inference."""
import json

import pytest

from finetune_data_lab import annotation_findings as pilot
from finetune_data_lab import chestxdet
from finetune_data_lab import findings_facts as language
from finetune_data_lab.annotation_geometry import derive_positive_facts
from finetune_data_lab.storage import digest


def example():
    return {"file_name": "synthetic.png", "syms": ["Effusion"], "boxes": [[10, 5, 30, 80]],
            "polygons": [[[10, 5], [10, 5], [30, 5], [30, 80], [10, 80], [10, 5]]]}


def test_contour_and_box_have_distinct_recomputable_semantics():
    row = example()
    before = digest(row)
    base, box, mask = [chestxdet.derive(row, 100, 100, c) for c in language.CONDITIONS]
    assert digest(row) == before
    assert [f["kind"] for f in base["facts"]] == ["present"]
    assert box["facts"][0]["thirds"] == ["middle"]
    assert mask["facts"][1]["kind"] == "extent"
    assert mask["facts"][1]["thirds"] == ["upper", "middle", "lower"]
    assert mask["measurements"][0]["raster_area_px"] == 21 * 76
    assert mask["measurements"][0]["normalized_vertices"] == 4
    assert mask["measurements"][0]["instance"] == 0
    for view in (base, box, mask):
        assert language.assess(language.template(view["facts"]), view["facts"])["accepted"]


def test_missing_annotation_is_not_negative_or_normal():
    for name in language.CONDITIONS:
        with pytest.raises(ValueError, match="no_source_assertion"):
            chestxdet.derive({"syms": [], "boxes": [], "polygons": []}, 100, 100, name)


@pytest.mark.parametrize("points,reason", [
    ([[10, 5], [10, 5], [10, 5]], "zero_area"),
    ([[10, 5], [20, 10], [30, 15]], "zero_area"),
    ([[10, 5], [40, 5], [40, 80]], "bounds_disagree"),
    ([[10, -1], [30, 5], [30, 80]], "invalid_contour_coordinates"),
])
def test_invalid_mask_only_quarantines_its_condition(points, reason):
    row = example()
    row["polygons"][0] = points
    assert chestxdet.derive(row, 100, 100, "box")["facts"]
    with pytest.raises(ValueError, match=reason):
        chestxdet.derive(row, 100, 100, "contour")


def test_multi_instance_and_invalid_box():
    row = example()
    row["syms"] += ["Mass", "Effusion"]
    row["boxes"] += [[5, 87, 9, 94], row["boxes"][0]]
    facts = chestxdet.derive(row, 100, 100, "box")["facts"]
    assert [(f["source_instances"], f["thirds"]) for f in facts] == [([1], ["lower"]), ([0, 2], ["middle"])]
    row["boxes"][1] = [-1, 0, 1, 5]
    assert chestxdet.derive(row, 100, 100, "label")["facts"]
    with pytest.raises(ValueError, match="invalid_source_box"):
        chestxdet.derive(row, 100, 100, "box")


@pytest.mark.parametrize("text", [
    "No pleural effusion.", "Right pleural effusion is present.", "Moderate pleural effusion is present.",
    "Pleural effusion is present, measuring 2 cm.", "Pleural effusion and pneumothorax are present.",
    "Pleural effusion is present. All remaining structures are normal.",
])
def test_a_valid_fact_reference_cannot_license_added_content(text):
    facts = chestxdet.derive(example(), 100, 100, "label")["facts"]
    qc = language.assess({"sentences": [{"text": text, "fact_ids": ["f1"]}]}, facts)
    assert not qc["accepted"] and qc["unsupported_sentences"] == 1 and qc["missing_fact_ids"] == ["f1"]


def test_wrong_location_omission_and_duplicate_sentences():
    facts = chestxdet.derive(example(), 100, 100, "box")["facts"]
    response = language.template(facts)
    response["sentences"][0]["text"] = "Pleural effusion is centered in the upper third of the image."
    assert language.assess(response, facts)["position_flags"] == 1
    assert not language.assess({"sentences": []}, facts)["accepted"]
    repeated = {"sentences": language.template(facts)["sentences"] * 2}
    assert language.assess(repeated, facts)["duplicate_facts"] == 1


def test_frozen_strata_and_model_subset_are_order_invariant():
    rows = [{"file_name": f"sample-{group}-{i}.png", "syms": ["Mass", "Effusion"][:group]}
            for group in range(3) for i in range(55)]
    first, subset = chestxdet.select(rows)
    assert (first, subset) == chestxdet.select(list(reversed(rows)))
    assert [sum(len(r["syms"]) == k for r in first) for k in range(3)] == [10, 45, 45]
    assert [sum(r["file_name"] in subset and len(r["syms"]) == k for r in first) for k in range(3)] == [0, 10, 10]


def test_paired_denominator_and_single_primary_row():
    views = {}
    for level in language.CONDITIONS:
        evidence = chestxdet.derive(example(), 100, 100, level)
        response = language.template(evidence["facts"])
        views[level] = {**evidence, "template": response, "status": "accepted"}
    records = [{"image": "synthetic.png", "image_identity": {"sha256": "test"},
                "comparison_selected": True, "views": views}]
    outcomes = [{"image": "synthetic.png", "condition": level, "status": "budget_missing"}
                for level in language.CONDITIONS]
    with pytest.raises(ValueError, match="denominator"):
        pilot.outputs(records, outcomes[:1], chestxdet.INSTRUCTION)
    payloads, summary = pilot.outputs(records, outcomes, chestxdet.INSTRUCTION)
    assert summary["main_rows"] == 1
    assert json.loads(payloads["accepted.jsonl"])["condition"] == "contour"
    assert len(payloads["trl/train.jsonl"].splitlines()) == 1
    assert "Mass is present" not in json.loads(payloads["trl/train.jsonl"])["prompt"][0]["content"][-1]["text"]


def test_cli_publishes_and_reverifies_portable_source(tmp_path, monkeypatch, capsys):
    """Exercise normal CLI, a locally pinned source, interrupted reuse, and rehashed tampering."""
    import io
    from zipfile import ZipFile
    from PIL import Image
    from finetune_data_lab.cli import main

    cache = tmp_path / "source"
    (cache / "images").mkdir(parents=True)
    source_row = example()
    image = cache / "images/synthetic.png"
    Image.new("RGB", (100, 100), "white").save(image)
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("train/synthetic.png", image.read_bytes())
    with ZipFile(data) as archive:
        start = archive.start_dir
    items = {chestxdet.TRAIN: json.dumps([source_row]).encode(), chestxdet.TEST: b"[]",
             "train.directory": data.getvalue()[start:], "LICENSE": b"Synthetic fixture"}
    for name, raw in items.items():
        (cache / name).write_bytes(raw)
    monkeypatch.setattr(chestxdet, "DIRECTORY_START", start)
    monkeypatch.setattr(chestxdet, "PINS", {k: chestxdet.sha(v) for k, v in items.items()})
    monkeypatch.setattr(chestxdet, "select", lambda rows: (rows, []))
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network or model call")
    monkeypatch.setattr(chestxdet, "fetch", forbidden)
    monkeypatch.setattr(pilot, "CodexRunner", forbidden)
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text('{"purpose":"evaluation_only","images":[]}')
    run = tmp_path / "run"
    args = ["build-annotation-findings", "--source-cache", str(cache), "--run-dir", str(run),
            "--benchmark-manifest", str(benchmark)]
    assert main(args) == 0
    package = run / "dataset"
    assert main(["verify", str(package)]) == 0
    monkeypatch.setattr(chestxdet, "acquire", forbidden)
    assert main(args + ["--resume"]) == 0
    accepted = package / "accepted.jsonl"
    row = json.loads(accepted.read_text())
    row["findings"] = "Unremarkable radiograph."
    accepted.write_text(json.dumps(row) + "\n")
    manifest = package / "manifest.json"
    value = json.loads(manifest.read_text())
    value["artifacts"][accepted.name] = chestxdet.sha(accepted.read_bytes())
    manifest.write_text(json.dumps(value))
    assert main(["verify", str(package)]) == 1
    assert "Derived evidence" in capsys.readouterr().err


def test_rehashed_request_with_other_facts_is_rejected():
    facts = chestxdet.derive(example(), 100, 100, "label")
    receipt = {"backend": "codex", "cli_version": "fixture", "status": "accepted", "usage": {
        "backend": "codex", "model_calls": 1, "total_tokens": 18, "attempts": [{
            "request": "wrong", "attempt": 0, "role": "generator", "accounted": True,
            "usage_known": True, "usage": [{"input_tokens": 14, "output_tokens": 4}], "status": "complete"}]}}
    with pytest.raises(ValueError, match="not bound"):
        pilot._verify_attempt(receipt, facts)


def test_source_independent_positive_facts_and_partial_geometry():
    # A second vocabulary exercises the interface using synthetic geometry.
    args = {"concepts": ["bone lesion"], "width": 100, "height": 100}
    row = example()
    for condition, geometry in (
        ("label", {}),
        ("box", {"boxes": row["boxes"]}),
        ("contour", {"boxes": row["boxes"], "polygons": row["polygons"]}),
    ):
        view = derive_positive_facts(condition=condition, **args, **geometry)
        assert {f["concept"] for f in view["facts"]} == {"bone lesion"}
        assert language.assess(language.template(view["facts"]), view["facts"])["accepted"]
    with pytest.raises(ValueError, match="box_instance_count_mismatch"):
        derive_positive_facts(condition="box", **args)
    with pytest.raises(ValueError, match="contour_instance_count_mismatch"):
        derive_positive_facts(condition="contour", boxes=row["boxes"], **args)

def test_process_start_failure_keeps_the_comparison_slot_and_zero_usage():
    view = chestxdet.derive(example(), 100, 100, "label")
    request = digest({"version": "fixture", "role": "generator", "system": language.SYSTEM,
                      "user": pilot._request(view), "schema": language.FindingsResponse.model_json_schema(),
                      "images": [], "model": None, "adapter": 1})
    receipt = {"backend": "codex", "cli_version": "fixture", "status": "error", "usage": {
        "backend": "codex", "model_calls": 1, "total_tokens": 0, "attempts": [{
            "request": request, "attempt": 0, "role": "generator", "status": "startup_failed"}]}}
    pilot._verify_attempt(receipt, view)
    receipt["usage"]["total_tokens"] = 1
    with pytest.raises(ValueError, match="startup failure"):
        pilot._verify_attempt(receipt, view)
