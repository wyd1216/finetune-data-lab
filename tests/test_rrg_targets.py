import hashlib
import uuid

import httpx
import pytest

from finetune_data_lab.rrg_hme import (
    acquisition_objects,
    coco_boxes,
    official_assignments,
    report_text,
)
from finetune_data_lab.rrg_medgemma import axial_indices
from finetune_data_lab.rrg_run import TransferLedger, TransferLimit, fetch_pinned_ranges
from finetune_data_lab.storage import read_events, read_json, write_json


def test_axial_sampling_preserves_extent_and_order_without_repeated_views():
    assert axial_indices(65, 4) == [0, 21, 42, 64]
    assert axial_indices(3, 4) == [0, 1, 2]
    with pytest.raises(ValueError, match="at least two"):
        axial_indices(16, 1)


def test_hme_source_train_acquires_only_nonconflicting_source_train_images():
    plan = {key: {} for key in ("metadata.csv", "positive.png", "control.png", "conflict.png", "frozen.png")}
    assigned = {
        name: {"source_path": name, "split": split, "source_patient_partition_conflict": conflict}
        for name, split, conflict in (("positive.png", "train", False), ("control.png", "train", False),
                                      ("conflict.png", "train", True), ("frozen.png", "test", False))
    }
    assert set(acquisition_objects(plan, assigned, source_train=True)) == {"metadata.csv", "positive.png", "control.png"}
    assert set(acquisition_objects(plan, assigned)) == {"metadata.csv", "frozen.png"}


def test_hme_partition_conflict_marks_the_entire_author_patient(tmp_path):
    source = tmp_path / "metadata.csv"
    source.write_text("file_name,class,Patient_id,bone_location\n"
                      "normal44.png,normal,n28,knee\nnormal45.png,normal,n28,knee\n"
                      "norma53.png,normal,n29,arm\n")
    plan = {"normal/images/valid/normal44.png": {"sha256": "a"}, "normal/images/test/normal45.png": {"sha256": "b"},
            "normal/images/test/normal53.png": {"sha256": "c"}}
    assigned = official_assignments(plan, source)
    assert assigned["normal44.png"]["source_patient_partition_conflict"]
    assert assigned["normal45.png"]["source_patient_partition_conflict"]
    assert not assigned["normal53.png"]["source_patient_partition_conflict"]
    assert assigned["normal53.png"]["file_name"] == "norma53.png"


def test_hme_rejects_out_of_view_boxes_and_limits_negative_impression():
    fixture = {"images": [{"id": 1, "file_name": "hme1.png", "width": 100, "height": 100}],
               "categories": [{"id": 1, "name": "Exostosis"}],
               "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [75, 82, 20, 19]}]}
    with pytest.raises(ValueError, match="outside"):
        coco_boxes(fixture)
    _, impression = report_text("knee", [])
    assert impression == "No exostosis identified on this view."


def test_hme_acquire_resumes_verified_ranges_and_skips_all_conflicting_patient_views(tmp_path, monkeypatch):
    from finetune_data_lab import rrg_hme as hme

    csv = (b"file_name,class,Patient_id,bone_location\nnormal1.png,normal,p1,knee\n"
           b"normal2.png,normal,p2,knee\nnormal3.png,normal,p2,arm\n")
    source = {"metadata.csv": csv, "normal/images/valid/normal1.png": b"abcdefghijklmn",
              "normal/images/valid/normal2.png": b"second", "normal/images/test/normal3.png": b"third"}
    plan = {name: {"id": str(uuid.UUID(int=i + 1)), "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
            for i, (name, body) in enumerate(source.items())}
    write_json(tmp_path / "hme-metadata.json", {"files": [
        {"filename": name.split("/")[-1], "id": pin["id"], "content_details": {"size": pin["bytes"], "sha256_hash": pin["sha256"]}}
        for name, pin in plan.items()]})
    calls = []
    image = "normal/images/valid/normal1.png"
    fail = True

    def serve(request):
        file_id = request.url.path.split("/")[-2]
        if file_id == plan["metadata.csv"]["id"]:
            return httpx.Response(200, stream=httpx.ByteStream(csv))
        assert file_id == plan[image]["id"]
        interval = request.headers.get("Range")
        calls.append(interval)
        if fail and interval in (None, "bytes=4-7"):
            raise httpx.ReadTimeout("interrupted", request=request)
        left, right = map(int, interval.removeprefix("bytes=").split("-"))
        return httpx.Response(206, headers={"Content-Range": f"bytes {left}-{right}/14"},
                              stream=httpx.ByteStream(source[image][left:right + 1]))

    client = httpx.Client
    monkeypatch.setattr(hme.httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(serve), **kw))
    monkeypatch.setattr(hme, "RANGE_BYTES", 4)
    with pytest.raises(ValueError, match="acquisition incomplete"):
        hme.acquire(tmp_path, plan)
    assert calls == [None, "bytes=0-3", "bytes=4-7", "bytes=4-7"]
    assert not (tmp_path / "source" / image).exists()
    calls.clear()
    fail = False
    hme.acquire(tmp_path, plan)
    assert calls == ["bytes=4-7", "bytes=8-11", "bytes=12-13"]
    assert (tmp_path / "source" / image).read_bytes() == source[image]
    receipt = read_json(tmp_path / "acquisition.json")
    assert receipt["requests"] == 8 and not receipt["failed_objects"]
    assert set(receipt["patient_conflict_downloads_avoided"]) == set(list(source)[2:])
    calls.clear()
    hme.acquire(tmp_path, plan)
    assert not calls and read_json(tmp_path / "acquisition.json")["requests"] == 8
    timings = read_events(tmp_path / "transfer/invocations.jsonl")
    assert [r["status"] for r in timings] == ["partial", "complete", "complete"]
    assert [r["attempts"] for r in timings] == [5, 3, 0]
    assert timings[-1]["body_bytes"] == 0
    assert all(r["metadata_seconds"] >= 0 and r["object_phase_seconds"] >= 0 for r in timings)


@pytest.mark.parametrize(("status", "interval", "body", "reason"), [
    (200, "bytes 0-3/4", b"abcd", "exact"),
    (206, "bytes 1-4/5", b"abcd", "exact"),
    (206, "bytes 0-3/4", b"ab", "incomplete"),
    (206, "bytes 0-3/4", b"abcde", "exceeds"),
    (206, "bytes 0-3/4", b"oops", "SHA-256"),
])
def test_invalid_ranges_never_promote_partial_images(tmp_path, status, interval, body, reason):
    pin = {"bytes": 4, "sha256": hashlib.sha256(b"abcd").hexdigest()}
    ledger = TransferLedger(tmp_path / "ledger", pin, max_requests=1, max_bytes=4)
    def response(request):
        return httpx.Response(status, headers={"Content-Range": interval}, stream=httpx.ByteStream(body))
    with httpx.Client(transport=httpx.MockTransport(response)) as client:
        kwargs = dict(url="https://test.invalid/image", key="image", target=tmp_path / "image",
                      pin=pin, cache=tmp_path / "parts", chunk_bytes=4)
        with pytest.raises(ValueError, match=reason):
            fetch_pinned_ranges(client, ledger, **kwargs)
        assert not kwargs["target"].exists()
        with pytest.raises(TransferLimit):
            fetch_pinned_ranges(client, ledger, **kwargs)
        assert ledger.stats["requests"] == 1


def test_range_resume_refetches_a_damaged_cache_block(tmp_path):
    payload = b"abcdefghij"
    pin = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    ledger = TransferLedger(tmp_path / "ledger", pin, max_requests=6, max_bytes=24)
    calls = []
    def serve(request):
        interval = request.headers["Range"].removeprefix("bytes=")
        calls.append(interval)
        if calls == ["0-3", "4-7", "8-9"]:
            raise httpx.ReadTimeout("paused")
        start, end = map(int, interval.split("-"))
        return httpx.Response(206, headers={"Content-Range": f"bytes {interval}/10"},
                              stream=httpx.ByteStream(payload[start:end + 1]))
    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        kwargs = dict(url="https://test.invalid/image", key="image", target=tmp_path / "image",
                      pin=pin, cache=tmp_path / "parts", chunk_bytes=4)
        with pytest.raises(httpx.ReadTimeout):
            fetch_pinned_ranges(client, ledger, **kwargs)
        (kwargs["cache"] / "0-3").write_bytes(b"oops")
        fetch_pinned_ranges(client, ledger, **kwargs)
        assert calls[3:] == ["0-3", "8-9"]
        assert kwargs["target"].read_bytes() == payload
