import hashlib
import io

import numpy as np
from PIL import Image
import pytest

from finetune_data_lab.benchmark_identity import merge_identity_manifests
from finetune_data_lab.benchmark_raw_images import benchmark_raw_images
from finetune_data_lab.models import EvidenceRecord, ImageRef
from finetune_data_lab.quality import exclude_benchmark_groups
from finetune_data_lab.storage import write_json, read_json


def manifest(*hashes):
    return {'version': 'synthetic-1', 'purpose': 'evaluation_only', 'images': [],
            'raw_images_version': 'raw-image-identities-1', 'raw_images': [{'sha256': h} for h in hashes]}


def record(tmp_path, name, value, *, group=None, compress=6):
    path = tmp_path / f'{name}.png'
    Image.fromarray(np.full((5, 5), value, dtype=np.uint16)).save(path, compress_level=compress)
    return EvidenceRecord(id=name, source='synthetic', source_id=name, url='https://example.invalid',
        license='cc0-1.0', evidence='Synthetic only', group_id=group or name,
        images=[ImageRef(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())])


def test_byte_only_reference_excludes_group_without_fake_pixel_identity(tmp_path):
    a = record(tmp_path, 'a', 1000, group='known-group')
    b = record(tmp_path, 'b', 1500, group='known-group')
    keep = record(tmp_path, 'keep', 2000)
    # All three would clip to identical white RGB; raw-aware grouping must not
    # exclude the unrelated 2000-valued image for that artificial collision.
    kept, issues = exclude_benchmark_groups([a, b, keep], manifest(a.images[0].sha256))
    assert [r.id for r in kept] == ['keep']
    assert issues[0]['evidence_ids'] == ['a', 'b']
    assert issues[0]['matched_raw_image_sha256'] == [a.images[0].sha256]
    assert issues[0]['matched_pixel_sha256'] == []


def test_lossless_reencoded_member_is_connected_by_native_pixels(tmp_path):
    a = record(tmp_path, 'a', 1000, compress=0)
    b = record(tmp_path, 'b', 1000, compress=9)
    assert a.images[0].sha256 != b.images[0].sha256
    assert exclude_benchmark_groups([a, b], manifest(a.images[0].sha256))[0] == []


@pytest.mark.parametrize('change', [
    {'raw_images_version': 'unknown'}, {'raw_images_version': None}, {'raw_images': None},
    {'raw_images': [{'sha256': 'a'*64, 'pixel_sha256': None}]}, {'raw_images': [{'sha256': 'bad'}]},
    {'raw_images': [{'sha256': 'A'*64}]}, {'purpose': 'training'},
])
def test_malformed_raw_extension_fails_closed(change):
    value = manifest('a'*64) | change
    with pytest.raises(ValueError):
        exclude_benchmark_groups([], value)


@pytest.mark.parametrize('missing', ['raw_images', 'raw_images_version'])
def test_partial_contract_fails_closed(missing):
    value = manifest('a'*64)
    del value[missing]
    with pytest.raises(ValueError):
        benchmark_raw_images(value)


def test_merge_preserves_raw_parent_origins_and_document_extension(tmp_path):
    first, second, output = [tmp_path / name for name in ['one.json', 'two.json', 'merged.json']]
    a = manifest('a'*64)
    a.update(source_documents_version='source-documents-1', source_documents=[{'source':'pmc','source_id':'PMC123'}])
    write_json(first, a)
    write_json(second, manifest('a'*64, 'b'*64))
    report = merge_identity_manifests([second, first], output)
    assert report['version'] == 'benchmark-identity-union-3'
    assert len(report['raw_images']) == 2 and len(report['raw_image_origins'][0]['origins']) == 2
    assert report['source_documents'] == a['source_documents']
    assert report['images'] == []
    assert merge_identity_manifests([first, second], output) == report
    assert read_json(output) == report


def test_raw_overlap_is_not_counted_as_unconsumed_undecodable_identity(tmp_path):
    original = record(tmp_path, 'native', 1000)
    original_sha = original.images[0].sha256
    first, second, output = [tmp_path / name for name in ['legacy.json', 'raw.json', 'union.json']]
    # A historical decoder failure is an audit assertion, not a pixel identity.
    # The second manifest explicitly covers its original bytes without changing it.
    write_json(first, {'version': 'synthetic-legacy-1', 'purpose': 'evaluation_only',
        'images': [{'sha256': 'a' * 64, 'pixel_sha256': 'b' * 64}],
        'undecodable_images': [
            {'sha256': original_sha, 'pixel_sha256': None},
            {'sha256': 'c' * 64, 'pixel_sha256': None},
            {'sha256': 'a' * 64, 'pixel_sha256': None},
        ]})
    write_json(second, manifest(original_sha))
    report = merge_identity_manifests([first, second], output)
    assert report['counts']['undecodable_byte_identities'] == 3
    assert report['counts']['byte_only_identities_not_consumed_by_current_exclusion'] == 1
    by_sha = {row['sha256']: row for row in report['undecodable_images']}
    assert by_sha[original_sha]['byte_already_covered_by_decodable_parent'] is False
    assert by_sha['c' * 64]['byte_already_covered_by_decodable_parent'] is False
    assert by_sha['a' * 64]['byte_already_covered_by_decodable_parent'] is True
    assert all(row['pixel_sha256'] is None for row in by_sha.values())
    kept, issues = exclude_benchmark_groups([original], report)
    assert kept == []
    assert issues[0]['matched_raw_image_sha256'] == [original_sha]
    assert 'raw_images' in report['limitations'][1]
    assert 'every re-encoding' in report['limitations'][2]
