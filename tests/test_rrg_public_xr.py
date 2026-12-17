"""Synthetic contracts for the validation-only public XR expansion."""

import hashlib
from pathlib import Path

import httpx
import pytest
from PIL import Image

from finetune_data_lab import digital_hand_atlas as atlas
from finetune_data_lab.export import verify_export
from finetune_data_lab.rrg import file_sha, jsonl
from finetune_data_lab.rrg_history import excluded_images, index, permitted
from finetune_data_lab.rrg_run import TransferLedger, TransferLimit
from finetune_data_lab.storage import write_json


@pytest.fixture
def public(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import build_public_bone_xr_validation

    return build_public_bone_xr_validation


def test_atlas_budget_survives_restart_and_rejects_wrong_revision(tmp_path):
    def ledger():
        return TransferLedger(tmp_path, "test", max_requests=2, max_bytes=10)

    def respond(request):
        assert request.headers["range"] == "bytes=2-4"
        revision = atlas.REVISION if ledger().stats["requests"] == 1 else "changed"
        return httpx.Response(206, headers={"content-range": f"bytes 2-4/{atlas.SIZE}",
                                            "last-modified": revision}, stream=httpx.ByteStream(b"abc"))

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        source = atlas.ArchiveRanges(client, ledger())
        source.seek(2)
        assert source.read(3) == b"abc" and source.tell() == 5
        source = atlas.ArchiveRanges(client, ledger())
        source.seek(2)
        with pytest.raises(ValueError, match="revision"):
            source.read(3)
        assert ledger().stats["body_bytes_read"] == 3
        with pytest.raises(TransferLimit):
            atlas.ArchiveRanges(client, ledger()).read(1)


def test_atlas_receipt_binds_source_and_patient_to_local_image(public, tmp_path):
    with pytest.raises(ValueError, match="Missing Atlas"):
        public.load_atlas(tmp_path)
    image = tmp_path / "atlas/dha-123.png"
    image.parent.mkdir()
    Image.new("L", (16, 16)).save(image)
    row = {"image": image.name, "source_key": "123", "member": "test/123.jpg", "patient_group": "DHA:" + "a" * 64,
           "jpeg_sha256": "b" * 64, "image_sha256": file_sha(image)}
    receipt = {"source": atlas.PAGE, "archive_bytes": atlas.SIZE, "archive_last_modified": atlas.REVISION,
               "records": [row]}
    write_json(tmp_path / "atlas.json", receipt)
    assert public.load_atlas(tmp_path)[0]["path"] == image
    for change in ({"archive_last_modified": "wrong"}, {"records": [row, row]},
                   {"records": [row | {"image": "../" + image.name}]}):
        write_json(tmp_path / "atlas.json", receipt | change)
        with pytest.raises(ValueError):
            public.load_atlas(tmp_path)


def test_public_development_remains_excluded_from_training(public, tmp_path):
    package = tmp_path / "benchmarks" / public.VERSION
    package.mkdir(parents=True)
    image = package / "test.png"
    Image.new("L", (4, 4)).save(image)
    original = hashlib.sha256(b"source JPEG").hexdigest()
    pixel = hashlib.sha256(b"pixels").hexdigest()
    row = {"sample_id": "s", "patient_id": "DHA:example", "images": [image.name], "split": "validation",
           "findings": "synthetic findings", "impression": "synthetic impression"}
    (package / "validation.jsonl").write_text(jsonl([row]))
    (package / "labels.jsonl").write_text(jsonl([{"sample_id": "s", "original_images": [
        {"pixel_sha256": pixel, "source_receipt": {"sha256": original}}]}]))
    summary = {"scope": "evaluation_only", "splits": {"train": 0, "validation": 1, "test": 0}}
    write_json(package / "summary.json", summary)
    write_json(package / "manifest.json", {"version": public.VERSION,
                                           "files": {p.name: file_sha(p) for p in package.iterdir()}})
    receipt = package.with_suffix(".validation.json")
    metadata = summary | {"manifest_sha256": file_sha(package / "manifest.json")}
    write_json(receipt, metadata)
    write_json(tmp_path / "catalog.json", {"assets": [metadata | {"path": f"benchmarks/{public.VERSION}"}]})
    assert verify_export(package)["splits"] == summary["splits"]
    history = index(tmp_path, tmp_path / "runs")
    assert not permitted(row["patient_id"], "train", history)
    assert excluded_images(history, "train") == {file_sha(image), original, pixel}
    write_json(receipt, metadata | {"splits": {"validation": 1}})
    with pytest.raises(ValueError, match="validation-only"):
        verify_export(package)
