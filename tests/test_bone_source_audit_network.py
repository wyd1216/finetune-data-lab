"""Synthetic HTTP responses only; no external network or medical references."""
import hashlib
import json

import httpx
import pytest

from finetune_data_lab.bone_audit_network import (
    EAY_PAGE, EAY_ANNOTATION_PAGE, EAY_CLINICAL, MULTICARE_RECORD,
    MetadataFetcher, MetadataError, MetadataBudget, MetadataFetchError, validate_url,
)
from finetune_data_lab.storage import read_json, write_json


def fetcher(tmp_path, handler, **kwargs):
    return MetadataFetcher(tmp_path / 'http', max_bytes=kwargs.pop('max_bytes', 10000),
        max_attempts=kwargs.pop('max_attempts', 10), transport=httpx.MockTransport(handler), **kwargs)


@pytest.mark.parametrize('url', [
    'http://www.cancerimagingarchive.net/collection/eay131/',
    'https://user:secret@zenodo.org/api/records/20416562',
    'https://zenodo.org/records/20416562/files/images.zip?download=1',
    'https://zenodo.org/records/999/files/cases.parquet',
    'https://zenodo.org/records/20416562/files/cases.parquet?other=1',
    'https://nbia.cancerimagingarchive.net/nbia-api/services/v4/getImage?SeriesInstanceUID=1.2',
    'https://nbia.cancerimagingarchive.net/nbia-api/services/v4/getSeries?Collection=EAY131&PatientID=EAY131-1&format=json&format=xml',
    'https://nbia.cancerimagingarchive.net/nbia-api/services/v4/getSeries?Collection=other&PatientID=EAY131-1&format=json',
    'https://example.org/a.csv', EAY_PAGE + '#fragment',
])
def test_fixed_metadata_only_allowlist(url):
    with pytest.raises(MetadataError):
        validate_url(url)


def test_redirect_failure_retry_and_cache_are_counted(tmp_path):
    calls = []
    def handler(request):
        calls.append(str(request.url))
        if len(calls) == 1:
            return httpx.Response(503, content=b'busy')
        if str(request.url) == EAY_PAGE:
            return httpx.Response(302, content=b'moved', headers={'Location': EAY_ANNOTATION_PAGE})
        return httpx.Response(200, content=b'synthetic metadata')
    f = fetcher(tmp_path, handler)
    path = f.download(EAY_PAGE, max_bytes=100)
    assert path.read_bytes() == b'synthetic metadata'
    assert f.stats['http_attempts'] == 3
    assert f.stats['received_bytes'] == 27
    assert [a['status'] for a in f.state['attempts']] == ['failed', 'redirect', 'complete']
    f.close()
    def forbidden(*_):
        raise AssertionError('cache hit cannot call DNS or HTTP')
    resumed = MetadataFetcher(tmp_path / 'http', max_bytes=10000, max_attempts=10,
        transport=httpx.MockTransport(forbidden), resolver=forbidden)
    assert resumed.download(EAY_PAGE, max_bytes=100) == path
    assert resumed.stats['http_attempts'] == 3
    assert resumed.stats['received_bytes'] == 27
    resumed.close()


def test_disallowed_redirect_consumes_attempt_but_no_second_request(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(302, content=b'no', headers={'location': 'https://evil.invalid/a'}))
    with pytest.raises(MetadataError, match='allowlist'):
        f.download(EAY_PAGE, max_bytes=100)
    assert f.stats['http_attempts'] == 1 and f.stats['received_bytes'] == 2
    f.close()


def test_budget_persistent_and_not_reset_by_ledger_rollback(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, content=b'12345'), max_bytes=15, max_attempts=2)
    old_ledger = read_json(f.ledger_path)
    f.download(EAY_PAGE, max_bytes=10)
    f.download(EAY_ANNOTATION_PAGE, max_bytes=10)
    f.close()
    write_json(tmp_path / 'http/ledger.json', old_ledger)
    g = fetcher(tmp_path, lambda _: pytest.fail('attempt budget must block'), max_bytes=15, max_attempts=2)
    assert g.stats['http_attempts'] == 2 and g.stats['received_bytes'] == 10
    with pytest.raises(MetadataBudget):
        g.download(EAY_CLINICAL, max_bytes=5)
    g.close()


def test_byte_budget_checked_before_request(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, content=b'12345'), max_bytes=10)
    f.download(EAY_PAGE, max_bytes=8)
    with pytest.raises(MetadataBudget):
        f.download(EAY_ANNOTATION_PAGE, max_bytes=6)
    assert f.stats['http_attempts'] == 1
    f.close()


class Interrupted(httpx.SyncByteStream):
    def __iter__(self):
        yield b'abc'
        raise KeyboardInterrupt()


def test_interrupted_request_charged_conservatively_on_resume(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, headers={'Content-Length': '10'}, stream=Interrupted()), max_bytes=20)
    with pytest.raises(KeyboardInterrupt):
        f.download(EAY_PAGE, max_bytes=10)
    assert f.state['attempts'][0]['status'] == 'started'
    f.close()
    g = fetcher(tmp_path, lambda _: httpx.Response(200, content=b'ok'), max_bytes=20)
    assert g.stats['accounted_bytes'] == 10
    assert g.stats['unknown_transfer_charge'] > 0
    g.download(EAY_PAGE, max_bytes=10)
    assert g.stats['accounted_bytes'] == 12 and g.stats['http_attempts'] == 2
    g.close()


class Broken(httpx.SyncByteStream):
    def __iter__(self):
        yield b'x' * 262144
        raise httpx.ReadError('synthetic disconnect')


def test_partial_failure_bytes_are_not_lost(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, headers={'Content-Length': '300000'}, stream=Broken()),
        max_bytes=500000, retries=0)
    with pytest.raises(MetadataFetchError):
        f.download(EAY_PAGE, max_bytes=300000)
    assert f.stats['received_bytes'] == 262144 and f.stats['http_attempts'] == 1
    f.close()


@pytest.mark.parametrize('mutation', ['cache', 'ledger_missing', 'journal_missing', 'journal_content', 'config'])
def test_resume_integrity_and_configuration_cannot_reset(tmp_path, mutation):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, content=b'abc'))
    path = f.download(EAY_PAGE, max_bytes=10); f.close()
    if mutation == 'cache': path.write_bytes(b'xyz')
    elif mutation == 'ledger_missing': (tmp_path / 'http/ledger.json').unlink()
    elif mutation == 'journal_missing': (tmp_path / 'http/journal.jsonl').unlink()
    elif mutation == 'journal_content':
        p = tmp_path / 'http/journal.jsonl'; p.write_text(p.read_text().replace('"received_bytes": 3', '"received_bytes": 0'))
    with pytest.raises(MetadataError):
        g = fetcher(tmp_path, lambda _: pytest.fail('integrity rejection before HTTP'), max_bytes=9999 if mutation == 'config' else 10000)
        try:
            g.download(EAY_PAGE, max_bytes=10)
        finally:
            g.close()


@pytest.mark.parametrize('expected', [{'expected_size': 4}, {'expected_md5': '0' * 32}, {'expected_sha256': '0' * 64}])
def test_response_pins_fail_closed(tmp_path, expected):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, content=b'abc'))
    with pytest.raises(MetadataError, match='checksum'):
        f.download(EAY_PAGE, max_bytes=10, **expected)
    assert f.stats['received_bytes'] == 3 and f.stats['cache_entries'] == 0
    f.close()


@pytest.mark.parametrize('kind', ['large_length', 'encoding', 'private_dns'])
def test_unsupported_response_rejected_before_stream(tmp_path, kind):
    headers = {'Content-Length': '999'} if kind == 'large_length' else {'Content-Encoding': 'gzip', 'Content-Length': '10'} if kind == 'encoding' else {}
    response = lambda _: httpx.Response(200, headers=headers, stream=Interrupted())
    f = fetcher(tmp_path, response, resolver=(lambda _: ['127.0.0.1']) if kind == 'private_dns' else None)
    with pytest.raises(MetadataError):
        f.download(EAY_PAGE, max_bytes=10)
    assert f.stats['received_bytes'] == 0
    assert f.stats['http_attempts'] == (0 if kind == 'private_dns' else 1)
    f.close()


def test_budget_files_and_cache_symlinks_rejected(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, content=b'abc'))
    path = f.download(EAY_PAGE, max_bytes=10); f.close()
    path.unlink(); path.symlink_to(tmp_path / 'outside')
    g = fetcher(tmp_path, lambda _: pytest.fail('symlink rejected'))
    with pytest.raises(MetadataError, match='symlink'):
        g.download(EAY_PAGE, max_bytes=10)
    g.close()


class Chunks(httpx.SyncByteStream):
    def __init__(self, chunks): self.chunks = chunks
    def __iter__(self): yield from self.chunks


def test_missing_content_length_stream_still_bounded_and_accounted(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, stream=Chunks([b'abc', b'def'])))
    assert f.download(EAY_PAGE, max_bytes=10).read_bytes() == b'abcdef'
    assert f.stats['received_bytes'] == 6 and f.stats['http_attempts'] == 1
    f.close()


def test_chunked_stream_over_ceiling_stops_and_does_not_cache(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, stream=Chunks([b'abc', b'def', b'not_consumed'])))
    with pytest.raises(MetadataBudget):
        f.download(EAY_PAGE, max_bytes=5)
    assert f.stats['received_bytes'] == 6 and f.stats['cache_entries'] == 0
    f.close()


def test_read_only_verification_cannot_write_or_request(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, content=b'abc'))
    path = f.download(EAY_PAGE, max_bytes=10); f.close()
    before = {p: p.read_bytes() for p in (tmp_path / 'http').iterdir()}
    g = fetcher(tmp_path, lambda _: pytest.fail('read-only HTTP forbidden'), read_only=True)
    assert g.download(EAY_PAGE, max_bytes=10) == path
    with pytest.raises(MetadataError, match='read-only'):
        g.download(EAY_ANNOTATION_PAGE, max_bytes=10)
    g.close()
    assert before == {p: p.read_bytes() for p in before}


def test_self_rehashed_journal_cannot_append_refunded_budget(tmp_path):
    from finetune_data_lab.storage import digest
    f = fetcher(tmp_path, lambda _: httpx.Response(200, content=b'abc'))
    initial = read_json(f.ledger_path)
    f.download(EAY_PAGE, max_bytes=10); f.close()
    journal = tmp_path / 'http/journal.jsonl'
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    event = {'sequence': len(events), 'previous': events[-1]['sha256'], 'state': initial}
    event['sha256'] = digest(event)
    with journal.open('a') as stream: stream.write(json.dumps(event) + '\n')
    write_json(tmp_path / 'http/ledger.json', initial)
    with pytest.raises(MetadataError, match='cannot remove'):
        fetcher(tmp_path, lambda _: pytest.fail('refunded budget must fail'))


def test_commit_before_rename_can_recover_without_network(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, content=b'abc'))
    path = f.download(EAY_PAGE, max_bytes=10); f.close()
    path.replace(path.with_suffix('.part'))
    g = fetcher(tmp_path, lambda _: pytest.fail('committed cache must recover offline'))
    assert g.download(EAY_PAGE, max_bytes=10).read_bytes() == b'abc'
    assert g.stats['http_attempts'] == 1
    g.close()


def test_protocol_invalid_overrun_remains_accounted_and_resumable(tmp_path):
    f = fetcher(tmp_path, lambda _: httpx.Response(200, headers={'Content-Length': '10'}, content=b'x' * 11), max_bytes=20)
    with pytest.raises(MetadataBudget, match='exceeded reserved'):
        f.download(EAY_PAGE, max_bytes=10)
    assert f.stats['received_bytes'] == 11 and f.state['attempts'][0]['status'] == 'failed'
    f.close()
    g = fetcher(tmp_path, lambda _: pytest.fail('remaining budget is insufficient'), max_bytes=20)
    assert g.stats['received_bytes'] == 11
    with pytest.raises(MetadataBudget):
        g.download(EAY_PAGE, max_bytes=10)
    g.close()
