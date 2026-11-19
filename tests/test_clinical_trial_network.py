"""Synthetic HTTP boundary/resume tests; no live network or model calls."""
import copy
import hashlib
import json

import httpx
import pytest

from finetune_data_lab.clinical_trial_network import TrialFetcher, validate_pmc_url
from finetune_data_lab.network import DownloadLimit, FetchError
from finetune_data_lab.storage import digest, write_json


BASE = "https://pmc-oa-opendata.s3.amazonaws.com"
URL = BASE + "/PMC123.1/article.xml"
IMAGE = BASE + "/PMC123.1/image1.jpg"


def fetcher(root, handler, **kwargs):
    return TrialFetcher(root, transport=httpx.MockTransport(handler), **kwargs)


def no_call(*args, **kwargs):
    raise AssertionError("Verified cache access must not use DNS or HTTP")


def test_completed_resume_and_offline_cache_do_not_touch_dns_http_or_budget(tmp_path):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, content=b"original immutable XML")
    root = tmp_path / "http"
    with fetcher(root, handler, max_bytes=100, max_attempts=2) as client:
        assert client.get(URL) == b"original immutable XML"
        stats = client.stats
    journal, ledger = (root / "journal.jsonl").read_bytes(), (root / "ledger.json").read_bytes()
    for offline in (False, True):
        with fetcher(root, no_call, resolver=no_call, max_bytes=100, max_attempts=2, offline=offline) as client:
            assert client.get(URL) == b"original immutable XML"
            assert client.stats == stats
        assert (root / "journal.jsonl").read_bytes() == journal
        assert (root / "ledger.json").read_bytes() == ledger
    assert calls == [URL]


@pytest.mark.parametrize("url", [
    "http://pmc-oa-opendata.s3.amazonaws.com/PMC123.1/article.xml",
    BASE + ":443/PMC123.1/article.xml", BASE + "/PMC123.1/../secret",
    BASE + "/PMC123.1/%2e%2e/secret", BASE + "/PMC123.1/a%5cb",
    BASE + "/PMC123.1/article.xml#fragment", BASE + "/metadata/PMC123.1.json?token=secret",
    BASE + "/PMC123.1/a.xml?md5=xyz", BASE + "/PMC123.1/a.xml?md5=" + "1" * 32 + "&md5=" + "2" * 32,
    "https://evil.example/PMC123.1/article.xml", "https://user:pass@pmc-oa-opendata.s3.amazonaws.com/PMC123.1/a",
    BASE + "/?list-type=2&prefix=PMC123.&delimiter=%2F&max-keys=200",
    BASE + "/?list-type=2&prefix=PMC123.&delimiter=%2F&max-keys=20&extra=x",
])
def test_only_bounded_pmc_cloud_routes_can_start_transport(tmp_path, url):
    with fetcher(tmp_path / "http", no_call, resolver=no_call) as client:
        with pytest.raises(FetchError): client.get(url)
        assert client.stats["http_attempts"] == 0


def test_redirect_bytes_and_each_request_are_charged(tmp_path):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        if request.url.path.endswith("article.xml"):
            return httpx.Response(302, headers={"Location": IMAGE}, content=b"redirect metadata")
        return httpx.Response(200, content=b"image bytes")
    with fetcher(tmp_path / "http", handler, max_attempts=2, max_bytes=100) as client:
        assert client.get(URL) == b"image bytes"
        assert client.stats["http_attempts"] == 2
        assert client.stats["received_bytes"] == len(b"redirect metadataimage bytes")
        assert client.state["attempts"][0]["status"] == "redirect"
    with fetcher(tmp_path / "http", no_call, resolver=no_call, max_attempts=2, max_bytes=100) as client:
        assert client.get(URL) == b"image bytes"
    assert calls == [URL, IMAGE]


def test_redirect_host_is_revalidated_before_second_dispatch(tmp_path):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(302, headers={"Location": "https://evil.example/steal"}, content=b"first")
    with fetcher(tmp_path / "http", handler) as client:
        with pytest.raises(FetchError): client.get(URL)
        assert len(calls) == client.stats["http_attempts"] == 1
        assert client.stats["received_bytes"] == 5


def test_retry_bodies_and_requests_share_one_global_budget(tmp_path):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(503, content=b"busy") if len(calls) == 1 else httpx.Response(200, content=b"ready")
    with fetcher(tmp_path / "http", handler, max_attempts=2, max_bytes=10, retries=1) as client:
        assert client.get(URL) == b"ready"
        assert client.stats["http_attempts"] == 2 and client.stats["accounted_bytes"] == 9
    assert calls == [URL, URL]


def test_retry_cannot_reset_exhausted_attempt_allowance(tmp_path):
    calls = []
    def handler(request):
        calls.append(str(request.url)); return httpx.Response(503, content=b"busy")
    with fetcher(tmp_path / "http", handler, max_attempts=1, max_bytes=100, retries=1) as client:
        with pytest.raises(DownloadLimit): client.get(URL)
        assert client.stats["http_attempts"] == 1 and client.stats["accounted_bytes"] == 4
    with fetcher(tmp_path / "http", no_call, max_attempts=1, max_bytes=100, retries=1) as client:
        with pytest.raises(DownloadLimit): client.get(URL)
        assert client.stats["http_attempts"] == 1
    assert calls == [URL]


def test_nontransient_failure_does_not_buy_retry(tmp_path):
    calls = []
    def handler(request):
        calls.append(str(request.url)); return httpx.Response(404, content=b"missing")
    with fetcher(tmp_path / "http", handler, retries=1) as client:
        with pytest.raises(FetchError, match="404"): client.get(URL)
        assert client.stats["http_attempts"] == 1 and client.stats["accounted_bytes"] == 7
    assert calls == [URL]


class Chunks(httpx.SyncByteStream):
    def __init__(self, *, fail=False, interrupt=False, overrun=False):
        self.fail, self.interrupt, self.overrun = fail, interrupt, overrun
    def __iter__(self):
        yield b"first"
        if self.interrupt: raise KeyboardInterrupt("synthetic stopped source read")
        if self.fail: raise httpx.ReadError("synthetic transfer failure")
        yield b"second" if not self.overrun else b"0123456789"


def test_partial_failed_transfer_is_charged_again_before_retry(tmp_path):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, stream=Chunks(fail=True)) if len(calls) == 1 else httpx.Response(200, content=b"ready")
    with fetcher(tmp_path / "http", handler, retries=1, max_bytes=12) as client:
        assert client.get(URL) == b"ready"
        assert client.stats["http_attempts"] == 2 and client.stats["accounted_bytes"] == 10
        assert client.state["attempts"][0]["status"] == "failed"


def test_interrupted_transfer_reserves_unknown_remainder_once_on_resume(tmp_path):
    root = tmp_path / "http"
    with fetcher(root, lambda _: httpx.Response(200, stream=Chunks(interrupt=True)),
                 max_bytes=20, max_attempts=2, retries=0) as client:
        with pytest.raises(KeyboardInterrupt): client.get(URL, max_bytes=15)
        assert client.stats["received_bytes"] == 5
    with fetcher(root, no_call, max_bytes=20, max_attempts=2, retries=0, offline=True) as client:
        assert client.stats["accounted_bytes"] == 15
        assert client.stats["unknown_transfer_charge"] == 10
    with fetcher(root, lambda _: httpx.Response(200, content=b"12345"),
                 max_bytes=20, max_attempts=2, retries=0) as client:
        assert client.stats["accounted_bytes"] == 15
        assert client.get(IMAGE) == b"12345"
        assert client.stats["accounted_bytes"] == 20
    with fetcher(root, no_call, max_bytes=20, max_attempts=2, retries=0) as client:
        assert client.stats["unknown_transfer_charge"] == 10
        assert client.stats["http_attempts"] == 2 and client.stats["accounted_bytes"] == 20


def test_stream_overrun_remains_charged_and_terminal_on_resume(tmp_path):
    root = tmp_path / "http"
    with fetcher(root, lambda _: httpx.Response(200, stream=Chunks(overrun=True)),
                 max_bytes=10, max_attempts=2, retries=1) as client:
        with pytest.raises(DownloadLimit): client.get(URL)
        assert client.stats["accounted_bytes"] == 15
        assert client.stats["http_attempts"] == 1
    with fetcher(root, no_call, max_bytes=10, max_attempts=2, retries=1) as client:
        assert client.stats["accounted_bytes"] == 15
        with pytest.raises(DownloadLimit): client.get(IMAGE)
        assert client.stats["http_attempts"] == 1


def test_unread_oversize_content_length_rejects_without_retry(tmp_path):
    calls = []
    def handler(request):
        calls.append(str(request.url)); return httpx.Response(200, headers={"Content-Length": "99"}, content=b"ignored")
    with fetcher(tmp_path / "http", handler, max_bytes=10, retries=1) as client:
        with pytest.raises(DownloadLimit): client.get(URL)
        assert client.stats["http_attempts"] == 1 and client.stats["received_bytes"] == 0
    assert calls == [URL]


def test_committed_journal_wins_rolled_back_ledger_without_refund(tmp_path):
    root = tmp_path / "http"
    with fetcher(root, lambda _: httpx.Response(200, content=b"bound"), max_bytes=20) as client:
        initial = copy.deepcopy(client.state)
        client.get(URL)
    write_json(root / "ledger.json", initial)
    with fetcher(root, no_call, resolver=no_call, max_bytes=20) as client:
        assert client.stats["accounted_bytes"] == 5
        assert client.get(URL) == b"bound"


@pytest.mark.parametrize("part", ["journal", "ledger", "raw", "missing_ledger", "orphan"])
def test_resume_integrity_failures_cannot_silently_reuse_or_refund(tmp_path, part):
    root = tmp_path / "http"
    with fetcher(root, lambda _: httpx.Response(200, content=b"bound")) as client:
        client.get(URL)
    path = root / (hashlib.sha256(URL.encode()).hexdigest() + ".bin")
    if part == "journal":
        rows = (root / "journal.jsonl").read_text().splitlines()
        event = json.loads(rows[-1]); event["state"]["attempts"][0]["received"] = 0
        rows[-1] = json.dumps(event); (root / "journal.jsonl").write_text("\n".join(rows) + "\n")
    if part == "ledger": write_json(root / "ledger.json", {"unknown": "not a committed snapshot"})
    if part == "raw": path.write_bytes(b"forged")
    if part == "missing_ledger": (root / "ledger.json").unlink()
    if part == "orphan":
        other = root / (hashlib.sha256(IMAGE.encode()).hexdigest() + ".bin"); other.write_bytes(b"unbound")
    with pytest.raises(FetchError):
        with fetcher(root, no_call, resolver=no_call) as client:
            client.get(IMAGE if part == "orphan" else URL)


def test_completed_partial_file_can_recover_from_crash_after_committing_cache(tmp_path):
    root = tmp_path / "http"
    with fetcher(root, lambda _: httpx.Response(200, content=b"bound")) as client:
        client.get(URL)
    path = root / (hashlib.sha256(URL.encode()).hexdigest() + ".bin")
    path.replace(path.with_suffix(".part"))
    with fetcher(root, no_call, resolver=no_call) as client:
        assert client.get(URL) == b"bound"
    assert path.read_bytes() == b"bound" and not path.with_suffix(".part").exists()


def test_rehashed_append_cannot_rewrite_a_terminal_request(tmp_path):
    root = tmp_path / "http"
    with fetcher(root, lambda _: httpx.Response(200, content=b"bound")) as client:
        client.get(URL)
    journal = root / "journal.jsonl"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    state = copy.deepcopy(events[-1]["state"])
    # This does not alter cache/byte bindings, so only transition validation can
    # catch the forged retrospective status change to a completed response.
    state["attempts"][0]["http_status"] = 201
    event = {"sequence": len(events), "previous": events[-1]["sha256"], "state": state}
    event["sha256"] = digest(event)
    with journal.open("a") as stream: stream.write(json.dumps(event) + "\n")
    write_json(root / "ledger.json", state)
    with pytest.raises(FetchError, match="refund or rewrite"):
        fetcher(root, no_call)


@pytest.mark.parametrize("limits", [
    {"max_bytes": 150_000_001}, {"max_bytes": True}, {"max_bytes": 0},
    {"max_attempts": 121}, {"max_attempts": True}, {"retries": 2},
])
def test_phase_caps_cannot_be_exceeded_by_configuration(tmp_path, limits):
    with pytest.raises(ValueError): fetcher(tmp_path / "http", no_call, **limits)


def test_resume_cannot_change_limit_or_retry_configuration(tmp_path):
    root = tmp_path / "http"
    with fetcher(root, no_call, max_bytes=100, max_attempts=3, retries=0): pass
    with pytest.raises(FetchError, match="cannot change"):
        fetcher(root, no_call, max_bytes=101, max_attempts=3, retries=0)


@pytest.mark.parametrize("part", ["root", "journal", "ledger", "raw", "partial"])
def test_budget_and_cache_symlinks_are_rejected_without_external_writes(tmp_path, part):
    root = tmp_path / "http"
    outside = tmp_path / "outside"
    outside.write_bytes(b"must remain unchanged")
    if part == "root":
        actual = tmp_path / "actual"; actual.mkdir(); root.symlink_to(actual)
        with pytest.raises(FetchError, match="symlink"): fetcher(root, no_call)
    else:
        with fetcher(root, lambda _: httpx.Response(200, content=b"bound")) as client:
            client.get(URL)
        names = {"journal": "journal.jsonl", "ledger": "ledger.json",
                 "raw": hashlib.sha256(URL.encode()).hexdigest() + ".bin",
                 "partial": hashlib.sha256(URL.encode()).hexdigest() + ".part"}
        target = root / names[part]; target.unlink(missing_ok=True); target.symlink_to(outside)
        with pytest.raises(FetchError, match="symlink"):
            with fetcher(root, no_call, resolver=no_call) as client: client.get(URL)
    assert outside.read_bytes() == b"must remain unchanged"


def test_offline_miss_cannot_start_dns_or_http(tmp_path):
    root = tmp_path / "http"
    with fetcher(root, no_call): pass
    journal = (root / "journal.jsonl").read_bytes()
    with fetcher(root, no_call, resolver=no_call, offline=True) as client:
        with pytest.raises(FetchError, match="Offline trial cache miss"): client.get(URL)
        assert client.stats["http_attempts"] == client.stats["accounted_bytes"] == 0
    assert (root / "journal.jsonl").read_bytes() == journal


def test_nonpublic_dns_is_blocked_before_starting_request(tmp_path):
    with fetcher(tmp_path / "http", no_call, resolver=lambda _: ["127.0.0.1"]) as client:
        with pytest.raises(FetchError, match="public internet"): client.get(URL)
        assert client.stats["http_attempts"] == client.stats["accounted_bytes"] == 0


@pytest.mark.parametrize("failure", [OSError("synthetic DNS failure"), ValueError("synthetic resolver malformed IP")])
def test_dns_errors_remain_bounded_source_failures(tmp_path, failure):
    def fail(_): raise failure
    with fetcher(tmp_path / "http", no_call, resolver=fail) as client:
        with pytest.raises(FetchError, match="DNS resolution failed"): client.get(URL)
        assert client.stats["http_attempts"] == client.stats["accounted_bytes"] == 0
