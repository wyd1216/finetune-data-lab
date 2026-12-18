import hashlib
import json

import httpx
import pytest

from finetune_data_lab.network import DownloadLimit, FetchError, Fetcher

URL = 'https://ndownloader.figshare.com/files/50653575'


def client(tmp_path, handler, limit=1000, retries=0):
    return Fetcher(tmp_path / 'cache', limit, retries=retries,
                   transport=httpx.MockTransport(handler), resolver=lambda host: ['8.8.8.8'],
                   min_interval=0, sleep=lambda seconds: None)


def test_streamed_archive_reuse_and_corruption_detection(tmp_path):
    payload = b'original archive'
    requests = []
    def handler(request):
        requests.append(str(request.url))
        return httpx.Response(200, content=payload)
    dest = tmp_path / 'original.zip'
    with client(tmp_path, handler) as fetcher:
        kwargs = {'max_bytes': 100, 'expected_size': len(payload),
                  'expected_md5': hashlib.md5(payload).hexdigest()}
        assert fetcher.download(URL, dest, **kwargs) == dest
        assert fetcher.download(URL, dest, **kwargs) == dest
        assert len(requests) == 1 and fetcher.downloaded == len(payload)
        dest.write_bytes(b'changed archive!')
        with pytest.raises(FetchError, match='mismatch'):
            fetcher.download(URL, dest, **kwargs)
    assert not dest.with_name(dest.name + '.part').exists()


def test_archive_known_size_refused_before_request(tmp_path):
    with client(tmp_path, lambda request: pytest.fail('must not download'), limit=10) as fetcher:
        with pytest.raises(DownloadLimit):
            fetcher.download(URL, tmp_path / 'a.zip', max_bytes=100, expected_size=11)
    assert not (tmp_path / 'a.zip').exists()


def test_archive_digest_mismatch_keeps_budget_and_no_publication(tmp_path):
    with client(tmp_path, lambda request: httpx.Response(200, content=b'abc')) as fetcher:
        with pytest.raises(FetchError, match='MD5 mismatch'):
            fetcher.download(URL, tmp_path / 'a.zip', max_bytes=20, expected_md5='0' * 32)
        assert fetcher.downloaded == 3
    assert not (tmp_path / 'a.zip').exists()
    assert not (tmp_path / 'a.zip.part').exists()
    assert not (tmp_path / 'a.zip.download.json').exists()


def test_archive_bad_redirect_and_symlink_refused(tmp_path):
    def handler(request):
        return httpx.Response(302, headers={'location': 'https://example.org/a.zip'})
    with client(tmp_path, handler) as fetcher:
        with pytest.raises(FetchError, match='outside supported'):
            fetcher.download(URL, tmp_path / 'a.zip', max_bytes=100)
        (tmp_path / 'a.zip.part').symlink_to(tmp_path / 'other')
        with pytest.raises(FetchError, match='symlinks'):
            fetcher.download(URL, tmp_path / 'a.zip', max_bytes=100)


def test_archive_truncated_transfer_charges_retry_bytes(tmp_path):
    attempts = []
    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            yield b'x' * 65536
            raise httpx.ReadError('interrupted')
    def handler(request):
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(200, stream=Broken())
        return httpx.Response(200, content=b'abc')
    with client(tmp_path, handler, limit=100000, retries=1) as fetcher:
        fetcher.download(URL, tmp_path / 'a.zip', max_bytes=100000)
        assert fetcher.downloaded == 65539
        assert (tmp_path / 'a.zip').read_bytes() == b'abc'
        assert json.loads((tmp_path / 'cache/download_ledger.json').read_text())['downloaded_bytes'] == 65539


@pytest.mark.parametrize('method', ['get', 'download'])
def test_short_interrupted_stream_is_charged(tmp_path, method):
    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            yield b'x' * 17
            raise httpx.ReadError('short interruption')
    with client(tmp_path, lambda req: httpx.Response(200, stream=Broken())) as fetcher:
        with pytest.raises(FetchError, match='request failed'):
            if method == 'download':
                fetcher.download(URL, tmp_path / 'a.zip', max_bytes=100)
            else:
                fetcher.get(URL, max_bytes=100)
        assert fetcher.downloaded == 17
        assert json.loads((tmp_path / 'cache/download_ledger.json').read_text())['downloaded_bytes'] == 17


def test_archive_s3_redirect_is_pinned_to_original_file(tmp_path):
    with client(tmp_path, lambda request: httpx.Response(302, headers={
            'location': 'https://s3-eu-west-1.amazonaws.com/other-bucket/data'})) as fetcher:
        with pytest.raises(FetchError, match='outside the pinned'):
            fetcher.download(URL, tmp_path / 'a.zip', max_bytes=100)


@pytest.mark.parametrize('length', ['invalid', '-1'])
def test_invalid_content_length_is_source_error(tmp_path, length):
    with client(tmp_path, lambda req: httpx.Response(200, headers={'content-length': length}, content=b'a')) as fetcher:
        with pytest.raises(FetchError, match='Content-Length'):
            fetcher.download(URL, tmp_path / 'a.zip', max_bytes=100)


@pytest.mark.parametrize("method", ["get", "download"])
@pytest.mark.parametrize("declared", [None, 60])
def test_transfer_is_reserved_before_read_then_settled_once(tmp_path, method, declared):
    ledger = tmp_path / "cache/download_ledger.json"
    observed = []

    class Partial(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(20):
                observed.append(json.loads(ledger.read_text())["downloaded_bytes"] if ledger.exists() else 0)
                yield b"xx"
            raise httpx.ReadError("interrupted")

    headers = {"Content-Length": str(declared)} if declared else {}
    with client(tmp_path, lambda _: httpx.Response(200, stream=Partial(), headers=headers), limit=80) as fetcher:
        with pytest.raises(FetchError, match="request failed"):
            if method == "get":
                fetcher.get(URL, max_bytes=70)
            else:
                fetcher.download(URL, tmp_path / "archive.zip", max_bytes=70)
        assert observed == [declared or 70] * 20
        assert fetcher.downloaded == json.loads(ledger.read_text())["downloaded_bytes"] == 40
    assert not list((tmp_path / "cache").glob("*.bin"))


@pytest.mark.parametrize("length", [0, 2, 4])
def test_get_mismatched_length_is_charged_but_never_cached(tmp_path, length):
    with client(tmp_path, lambda _: httpx.Response(
            200, stream=httpx.ByteStream(b"abc"), headers={"Content-Length": str(length)})) as fetcher:
        with pytest.raises(FetchError, match="Content-Length"):
            fetcher.get(URL)
        assert fetcher.downloaded == 3
    assert not list((tmp_path / "cache").glob("*.bin"))


@pytest.mark.parametrize("code", [206, 304])
def test_incomplete_responses_are_not_accepted_as_full_objects(tmp_path, code):
    with (client(tmp_path, lambda _: httpx.Response(code, content=b"part")) as fetcher,
          pytest.raises(FetchError, match="HTTP")):
        fetcher.get(URL)
    assert not list((tmp_path / "cache").glob("*.bin"))


def test_exhausted_partial_get_does_not_launch_retry(tmp_path):
    calls = []

    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            yield b"end"
            raise httpx.ReadError("interrupted")

    def reply(request):
        calls.append(request.url)
        return httpx.Response(200, stream=Broken())

    with client(tmp_path, reply, limit=3, retries=1) as fetcher:
        with pytest.raises(DownloadLimit):
            fetcher.get(URL)
        assert len(calls) == 1 and fetcher.downloaded == 3


@pytest.mark.parametrize("bad", [True, 1.5, "1", -1, None])
def test_invalid_ledger_cannot_be_coerced_or_rounded_down(tmp_path, bad):
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache/download_ledger.json").write_text(json.dumps({"downloaded_bytes": bad}))
    with pytest.raises(FetchError, match="ledger"):
        client(tmp_path, lambda _: pytest.fail("invalid ledger"))
