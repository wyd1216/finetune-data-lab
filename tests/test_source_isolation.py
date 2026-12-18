"""A rejected item can still connect a training candidate to reserved evidence."""
from pathlib import Path

import pytest
from PIL import Image

from finetune_data_lab.demo import FixtureRunner, collect_fixture
from finetune_data_lab.models import ImageRef, Settings
from finetune_data_lab.pipeline import build
from finetune_data_lab.quality import inspect_image
from finetune_data_lab.sources import _store_image
from finetune_data_lab.storage import read_json, write_json


def record(parent, name, gray, split=None):
    item = collect_fixture(None, None, parent / name)[0][0]
    path = Path(item.images[0].path)
    with Image.open(path) as image:
        image.putpixel((0, 0), (gray, gray, gray))
        image.save(path)
    item.id = item.group_id = item.source_id = name
    item.split = split
    item.images = [ImageRef(path=str(path), sha256=inspect_image(path)["sha256"])]
    return item


def produce(tmp_path, inputs, benchmark=None):
    cfg = Settings(backend="openai")
    if benchmark is not None:
        cfg.benchmark_manifest = str(tmp_path / "benchmark.json")
        write_json(Path(cfg.benchmark_manifest), benchmark)
    root = tmp_path / "run"
    result = build("Synthetic source isolation", cfg, root, validation_mode="fixture", runner=FixtureRunner(),
                   collector=lambda *_: (inputs, []), overrides={"target_count": len(inputs)})
    return result, read_json(root / "records.json"), read_json(root / "normalization_issues.json")


@pytest.mark.parametrize("cause", ["empty", "duplicate", "missing", "mismatch", "benchmark"])
def test_rejected_evidence_cannot_break_a_cross_partition_bridge(tmp_path, cause):
    a = record(tmp_path, "a", 12, "train")
    c = record(tmp_path, "c", 23, "test" if cause != "benchmark" else "train")
    b = record(tmp_path, "bridge", 14)
    b.images = [a.images[0], c.images[0]]
    other = record(tmp_path, "independent", 90, "train")
    benchmark = None
    if cause in {"empty", "benchmark"}:
        b.evidence = "  "
    elif cause == "duplicate":
        b.images.append(a.images[0])
    elif cause == "missing":
        b.images.append(ImageRef(path=str(tmp_path / "absent.png"), sha256="d" * 64))
    else:
        b.images[1] = b.images[1].model_copy(update={"sha256": "d" * 64})
    if cause == "benchmark":
        benchmark = {"images": [inspect_image(c.images[0].path)]}
    result, delivered, issues = produce(tmp_path, [a, b, c, other], benchmark)
    assert [item["id"] for item in delivered] == ["independent"]
    assert result["status"] == "partial" and result["accepted_count"] == 1
    assert result["model_usage"]["fixture_calls"] == 4  # plan plus one generator and two judges
    assert any(set(i.get("evidence_ids", [])) == {"a", "bridge", "c"} for i in issues)


def test_rejected_link_propagates_the_official_split_but_cannot_be_exported(tmp_path):
    a, b = record(tmp_path, "a", 12), record(tmp_path, "b", 13, "test")
    b.patient_id = a.patient_id = "p"
    b.evidence = " "
    _, delivered, _ = produce(tmp_path, [b, a])
    assert [(r["id"], r["split"]) for r in delivered] == [("a", "test")]
    assert read_json(tmp_path / "run/dataset/sources.jsonl")["id"] == "a"


@pytest.mark.parametrize("reservation", ["raw_images", "undecodable_images"])
def test_reserved_original_webp_quarantines_png_and_patient_group(tmp_path, reservation):
    a, b = record(tmp_path, "converted", 10, "train"), record(tmp_path, "peer", 99, "train")
    a.patient_id = b.patient_id = "p"
    original = tmp_path / "image.webp"
    Image.new("RGB", (10, 10), "blue").save(original, lossless=True)
    provenance = []
    a.images = [_store_image(original.read_bytes(), tmp_path / "fixture", provenance)]
    a.metadata["image_provenance"] = provenance
    pin = provenance[0]["original_sha256"]
    assert pin != a.images[0].sha256
    manifest = {"purpose": "evaluation_only", "images": [{"sha256": "f" * 64, "pixel_sha256": "d" * 64}],
                reservation: [{"sha256": pin}]}
    if reservation == "raw_images":
        manifest["raw_images_version"] = "raw-image-identities-1"
    result, rows, issues = produce(tmp_path, [a, b], manifest)
    assert not rows and result["model_usage"]["fixture_calls"] == 1
    assert issues[0]["matched_original_sha256"] == [pin]


def test_unverified_link_is_quarantined_even_when_no_valid_pixels_remain(tmp_path):
    a, b = record(tmp_path, "a", 12, "train"), record(tmp_path, "b", 13)
    b.patient_id = a.patient_id = "p"
    b.images[0].path = str(tmp_path / "missing")
    _, delivered, issues = produce(tmp_path, [b, a])
    assert not delivered
    assert any(i["reason"] == "unverifiable_image_link" for i in issues)


@pytest.mark.parametrize("bad", [None, {"images": []}, {"images": [{"sha256": "0" * 64, "pixel_sha256": "1" * 64}],
                                        "purpose": "evaluation_only", "undecodable_images": [{"sha256": "bad"}]}])
def test_configured_manifest_is_checked_before_any_runner_calls(tmp_path, bad):
    manifest = tmp_path / "reserved.json"
    write_json(manifest, bad)
    runner = FixtureRunner()
    with pytest.raises(ValueError):
        build("Synthetic test", Settings(benchmark_manifest=str(manifest)), tmp_path / "run",
              runner=runner, validation_mode="fixture", collector=collect_fixture)
    assert not runner.calls


@pytest.mark.parametrize("change", ["split", "member", "missing", "count"])
def test_portable_group_census_accounts_for_rejected_bridges_without_exporting_them(tmp_path, change):
    import json

    from test_quality_export import _rehash

    from finetune_data_lab.export import verify_export

    a = record(tmp_path, "a", 40, "train")
    b = record(tmp_path, "b", 50)
    c = record(tmp_path, "c", 60, "train")
    b.images = [a.images[0], c.images[0]]
    b.evidence = " "
    result, records, _ = produce(tmp_path, [a, b, c])
    assert result["accepted_count"] == 2
    assert len({r["metadata"]["split_group"] for r in records}) == 1
    root = tmp_path / "run/dataset"
    portable = [json.loads(line) for line in (root / "sources.jsonl").read_text().splitlines()]
    assert {r["id"] for r in portable} == {"a", "c"}
    assert len({r["metadata"]["split_group"] for r in portable}) == 2
    report = read_json(root / "report.json")
    metrics = report["metadata"]["pipeline_metrics"]
    assert metrics["independent_source_groups"] == metrics["accepted_source_groups"] == 1
    groups = metrics["source_groups_with_rejected_members"]
    assert groups == [{"evidence_ids": ["a", "b", "c"], "split": "train",
                       "split_group": records[0]["metadata"]["split_group"]}]
    if change == "split":
        groups[0]["split"] = "test"
    elif change == "member":
        groups[0]["evidence_ids"][1] = "bogus"
    elif change == "count":
        metrics["independent_source_groups"] = 2
    else:
        groups.clear()
    write_json(root / "report.json", report)
    write_json(root / "manifest.json", read_json(root / "manifest.json") | {"metadata": report["metadata"]})
    _rehash(root, "report.json")
    with pytest.raises(ValueError, match="[Cc]ollection group"):
        verify_export(root)


def test_portable_group_cannot_be_replaced_by_an_unverified_identity(tmp_path):
    import json

    from test_quality_export import _rehash

    from finetune_data_lab.export import verify_export

    produce(tmp_path, [record(tmp_path, "a", 70, "train")])
    root = tmp_path / "run/dataset"
    table = root / "sources.jsonl"
    row = read_json(table)
    row["metadata"]["split_group"] = "d" * 64
    table.write_text(json.dumps(row) + "\n")
    _rehash(root, table.name)
    with pytest.raises(ValueError, match="Portable source group"):
        verify_export(root)
