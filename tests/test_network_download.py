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
