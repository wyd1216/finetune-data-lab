"""Synthetic ZIP/HTTP controls only; no medical images or network calls."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import httpx
import pytest

from finetune_data_lab import graz_range as gr
from finetune_data_lab.storage import digest

FID = 34268819
BINDING = "a" * 64


@pytest.fixture
def source(monkeypatch):
    stream = io.BytesIO()
    payload = b"clearly synthetic member payload" * 7
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("synthetic/record.json", payload)
    raw = stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        item = archive.infolist()[0]
        member = {"name": item.filename, "flags": item.flag_bits, "method": item.compress_type,
            "crc32": item.CRC, "compressed_size": item.compress_size, "size": item.file_size,
            "offset": item.header_offset}
    monkeypatch.setitem(gr.FILE_PINS, FID, ("synthetic.zip", len(raw), hashlib.md5(raw).hexdigest()))
    return raw, payload, member


def response(request, raw, **changes):
    start, end = map(int, request.headers["range"].removeprefix("bytes=").split("-"))
    body = raw[start:end + 1]
    headers = {"Content-Range": f"bytes {start}-{end}/{len(raw)}", "Content-Length": str(len(body))}
    headers.update(changes.pop("headers", {}))
    return httpx.Response(changes.pop("status", 206), headers=headers,
        stream=httpx.ByteStream(changes.pop("body", body)), **changes)


def inventory(root):
    return {str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_size,
                                      p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def test_original_member_http_receipt_and_read_only_completed_resume(source, tmp_path):
    raw, payload, member = source
    calls = []
    def handler(request):
        calls.append(request)
        assert str(request.url).startswith(f"https://ndownloader.figshare.com/files/{FID}?reference_range=0-")
        assert request.url.params["attempt"] == "0"
        assert request.headers["accept-encoding"] == "identity"
        return response(request, raw)
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(handler)) as client:
        assert client.get(FID, member, "sample") == payload
        assert client.stats["attempts"] == 1
        assert client.stats["charged_bytes"] == len(raw)
    before = inventory(tmp_path)
    with gr.RangeClient(tmp_path, BINDING, read_only=True) as resumed:
        assert resumed.get(FID, member, "sample") == payload
        assert resumed.stats["attempts"] == 1
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(lambda r: pytest.fail("network on cache"))) as resumed:
        assert resumed.get(FID, member, "sample") == payload
    assert len(calls) == 1 and inventory(tmp_path) == before


def test_read_only_missing_ledger_or_cache_never_creates_files(source, tmp_path):
    with pytest.raises(ValueError, match="ledger is missing"):
        gr.RangeClient(tmp_path / "absent", BINDING, read_only=True)
    assert not (tmp_path / "absent").exists()
    raw, _, member = source
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(lambda r: response(r, raw))) as client:
        client.get(FID, member, "good")
    before = inventory(tmp_path)
    with gr.RangeClient(tmp_path, BINDING, read_only=True) as client:
        with pytest.raises(ValueError, match="cache is missing"):
            client.get(FID, member, "missing")
    assert inventory(tmp_path) == before


@pytest.mark.parametrize("change", ["range", "encoding", "length", "status", "short", "long"])
def test_strict_response_rejects_twice_with_persisted_charges(source, tmp_path, change):
    raw, _, member = source
    calls = []
    def handler(request):
        calls.append(request)
        kwargs = {"range": {"headers": {"Content-Range": "bytes 1-2/3"}},
            "encoding": {"headers": {"Content-Encoding": "gzip"}},
            "length": {"headers": {"Content-Length": "1"}},
            "status": {"status": 200}, "short": {"body": raw[:-1]}, "long": {"body": raw + b"x"}}[change]
        return response(request, raw, **kwargs)
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError):
            client.get(FID, member, "bad")
        assert len(calls) == 2
        assert client.stats["charged_bytes"] == sum(a["reserved_upper_bound"] for a in client.ledger["attempts"])
    with gr.RangeClient(tmp_path, BINDING, read_only=True) as client:
        assert client.stats["attempts"] == 2
        assert all(a["status"] == "failed" for a in client.ledger["attempts"])
    assert not (tmp_path / "ranges/bad.receipt.json").exists()


@pytest.mark.parametrize("destination", ["http://ndownloader.figshare.com/file", "https://evil.test/data",
    "https://figshare.com.evil.test/data", "https://figshare.com/data", "https://amazonaws.com/data",
    "https://name:password@s3.amazonaws.com/data", "https://s3.amazonaws.com:444/data"])
def test_redirect_allowlist_rejects_without_dispatch_to_destination(source, tmp_path, destination):
    _, _, member = source
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(302, headers={"Location": destination}, stream=httpx.ByteStream(b""))
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError):
            client.get(FID, member, "bad")
    assert len(calls) == 2
    assert all(value.startswith(f"https://ndownloader.figshare.com/files/{FID}?reference_range=") for value in calls)
    assert calls[0] != calls[1]


def test_allowed_redirect_counted_without_persisting_signed_query(source, tmp_path):
    raw, payload, member = source
    calls = []
    def handler(request):
        calls.append(str(request.url))
        if len(calls) == 1:
            return httpx.Response(302, headers={"Location": "https://bucket.s3.amazonaws.com/original?signature=synthetic"},
                                  stream=httpx.ByteStream(b""))
        return response(request, raw)
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(handler)) as client:
        assert client.get(FID, member, "sample") == payload
        assert client.stats["attempts"] == 2
        assert client.stats["charged_bytes"] == len(raw)
    assert "signature=synthetic" not in (tmp_path / "download-ledger.json").read_text()
    with gr.RangeClient(tmp_path, BINDING, read_only=True) as client:
        assert client.get(FID, member, "sample") == payload


def test_redirect_limit_is_five_per_logical_attempt(source, tmp_path):
    _, _, member = source
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://ndownloader.figshare.com/repeat"},
                              stream=httpx.ByteStream(b""))
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="two attempts"):
            client.get(FID, member, "cycle")
        assert len(calls) == 12
        assert client.stats["charged_bytes"] == 0


@pytest.mark.parametrize("budget", ["requests", "bytes"])
def test_budget_exhaustion_stops_before_another_dispatch(source, tmp_path, budget):
    raw, _, member = source
    calls = []
    def handler(request):
        calls.append(request)
        raise httpx.ReadError("synthetic transport failure")
    kwargs = {"max_requests": 1} if budget == "requests" else {"max_bytes": 1}
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(handler), **kwargs) as client:
        with pytest.raises(gr.BudgetStop):
            client.get(FID, member, "limit")
    assert len(calls) == (1 if budget == "requests" else 0)


def test_unknown_interruption_keeps_reservation_and_consumes_attempt(source, tmp_path):
    raw, payload, member = source
    def interrupt(request):
        raise KeyboardInterrupt("synthetic unknown dispatch")
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(interrupt)) as client:
        with pytest.raises(KeyboardInterrupt):
            client.get(FID, member, "sample")
    reserved = json.loads((tmp_path / "download-ledger.json").read_text())["attempts"][0]
    assert reserved["status"] == "reserved"
    assert reserved["charged_bytes"] == reserved["reserved_upper_bound"] > 0
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(lambda r: response(r, raw))) as client:
        assert client.get(FID, member, "sample") == payload
        assert [row["trial"] for row in client.ledger["attempts"]] == [0, 1]
        assert client.stats["charged_bytes"] == reserved["reserved_upper_bound"] + len(raw)
        assert client.stats["unknown_reserved_attempts"] == 1


@pytest.mark.parametrize("change", ["receipt", "raw", "ledger", "refund", "binding"])
def test_cached_evidence_tampering_never_network_repairs(source, tmp_path, change):
    raw, _, member = source
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(lambda r: response(r, raw))) as client:
        client.get(FID, member, "sample")
    if change == "receipt":
        p = tmp_path / "ranges/sample.receipt.json";value=json.loads(p.read_text());value["member"]["offset"] += 1;p.write_text(json.dumps(value))
    elif change == "raw":
        p=tmp_path / "ranges/sample.bin";p.write_bytes(p.read_bytes()[:-1] + b"x")
    elif change in {"ledger", "refund"}:
        p=tmp_path / "download-ledger.json";value=json.loads(p.read_text());value["attempts"][0]["charged_bytes"] = 0;p.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        with gr.RangeClient(tmp_path, "b" * 64 if change == "binding" else BINDING,
                            transport=httpx.MockTransport(lambda r: pytest.fail("network repair"))) as client:
            client.get(FID, member, "sample")


def test_crc_corruption_rejected_even_with_valid_http_range(source, tmp_path):
    raw, _, member = source
    broken = bytearray(raw);broken[30 + len(member["name"].encode())] ^= 1
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(lambda r: response(r, bytes(broken)))) as client:
        with pytest.raises(ValueError):
            client.get(FID, member, "crc")
    assert not (tmp_path / "ranges/crc.receipt.json").exists()


def test_completed_response_without_cache_never_repurchased(source, tmp_path):
    raw, _, member = source
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(lambda r: response(r, raw))) as client:
        client.get(FID, member, "sample")
    (tmp_path / "ranges/sample.bin").unlink();(tmp_path / "ranges/sample.receipt.json").unlink()
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(lambda r: pytest.fail("repurchase"))) as client:
        with pytest.raises(ValueError, match="refusing to repurchase"):
            client.get(FID, member, "sample")


@pytest.mark.parametrize("name", ["../escape", "/absolute", "x/y", "..", "x\\y"])
def test_unsafe_names_rejected_before_dispatch(source, tmp_path, name):
    _, _, member = source
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(lambda r: pytest.fail("dispatch"))) as client:
        with pytest.raises(ValueError, match="Unsafe"):
            client.get(FID, member, name)


def test_retry_cache_buster_is_bound_to_monotonic_persisted_attempt(source, tmp_path):
    raw, payload, member = source
    seen = []
    def handler(request):
        seen.append(str(request.url))
        if len(seen) == 1:
            raise httpx.ConnectError("synthetic retry")
        assert request.url.params["attempt"] == "1"
        return response(request, raw)
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(handler)) as client:
        assert client.get(FID, member, "sample") == payload
    assert seen[0] != seen[1]
    with gr.RangeClient(tmp_path, BINDING, read_only=True) as resumed:
        assert resumed.get(FID, member, "sample") == payload


def test_later_member_nonzero_offset_uses_original_directory_position(monkeypatch, tmp_path):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("earlier.bin", b"earlier synthetic value")
        archive.writestr("target.bin", b"target synthetic value")
    raw = stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        item = archive.infolist()[1]
        member = {"name": item.filename, "flags": item.flag_bits, "method": item.compress_type,
            "crc32": item.CRC, "compressed_size": item.compress_size, "size": item.file_size,
            "offset": item.header_offset}
    monkeypatch.setitem(gr.FILE_PINS, FID, ("synthetic.zip", len(raw), hashlib.md5(raw).hexdigest()))
    def handler(request):
        assert request.headers["range"].startswith(f"bytes={member['offset']}-")
        return response(request, raw)
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(handler)) as client:
        assert client.get(FID, member, "later") == b"target synthetic value"


def test_read_only_rejects_refunded_unknown_reservation(source, tmp_path):
    _, _, member = source
    def interrupt(request):
        raise KeyboardInterrupt()
    with gr.RangeClient(tmp_path, BINDING, transport=httpx.MockTransport(interrupt)) as client:
        with pytest.raises(KeyboardInterrupt):
            client.get(FID, member, "unknown")
    path=tmp_path / "download-ledger.json"
    value=json.loads(path.read_text());value["attempts"][0]["charged_bytes"]=0;path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="refunded"):
        gr.RangeClient(tmp_path, BINDING, read_only=True)
