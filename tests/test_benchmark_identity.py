"""Synthetic identities only; merging does not validate upstream medical truth."""
import hashlib
import json

import pytest

from finetune_data_lab.benchmark_identity import merge_identity_manifests
from finetune_data_lab.storage import digest, read_json, write_json


def parent(path, images, *, invalid=None, **overrides):
    value = {'version': 'synthetic-reference-1', 'dataset': 'synthetic fixture', 'purpose': 'evaluation_only',
             'images': images, **overrides}
    if invalid is not None:
        value['undecodable_images'] = invalid
    write_json(path, value)
    return path


def image(byte='a', pixel='b'):
    return {'sha256': byte * 64, 'pixel_sha256': pixel * 64}


def test_deterministic_union_preserves_parents_and_reencoded_pixels(tmp_path):
    first = parent(tmp_path / 'one.json', [image(), image()])
    second = parent(tmp_path / 'two.json', [image('c', 'b'), image()])
    output = tmp_path / 'union.json'
    report = merge_identity_manifests([second, first, first], output)
    assert report['counts']['parent_manifests'] == 2
    assert report['counts']['unique_byte_pixel_identities'] == 2
    assert report['counts']['unique_pixel_identities'] == 1
    assert len(report['images'][0]['origins']) == 2
    assert len(report['images'][1]['origins']) == 1
    assert report['model_calls'] == report['network_requests'] == 0
    assert report['reference_truth_validated'] is False
    assert report['image_assets_redecoded'] is False
    for entry in report['parents']:
        path = output.parent / entry['path']
        assert entry['file_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert entry['semantic_sha256'] == digest(read_json(path))
        assert entry['version'] == 'synthetic-reference-1' and entry['purpose'] == 'evaluation_only'
    before = (output.read_bytes(), output.stat().st_mtime_ns, output.stat().st_ino)
    assert merge_identity_manifests([first, second], output) == report
    assert (output.read_bytes(), output.stat().st_mtime_ns, output.stat().st_ino) == before


def test_same_bytes_conflicting_pixels_fail_without_publication(tmp_path):
    first = parent(tmp_path / 'one.json', [image()])
    second = parent(tmp_path / 'two.json', [image('a', 'c')])
    with pytest.raises(ValueError, match='conflicting normalized pixel'):
        merge_identity_manifests([first, second], tmp_path / 'out.json')
    assert not (tmp_path / 'out.json').exists()


@pytest.mark.parametrize('images', [[], [{'sha256': 'a' * 64}], [{'sha256': 'A' * 64, 'pixel_sha256': 'b' * 64}],
                                  [{'sha256': 'a' * 63, 'pixel_sha256': 'b' * 64}], ['invalid']])
def test_strict_production_identity_schema_reused(tmp_path, images):
    path = parent(tmp_path / 'invalid.json', images)
    with pytest.raises(ValueError):
        merge_identity_manifests([path], tmp_path / 'out.json')


@pytest.mark.parametrize('values', [{'version': ''}, {'version': None}, {'purpose': 'training'}])
def test_unknown_purpose_or_missing_version_rejected(tmp_path, values):
    path = parent(tmp_path / 'invalid.json', [image()], **values)
    with pytest.raises(ValueError, match='version and evaluation_only'):
        merge_identity_manifests([path], tmp_path / 'out.json')


def test_undecodable_bytes_are_explicit_not_given_fake_pixel_ids(tmp_path):
    path = parent(tmp_path / 'parent.json', [image()], invalid=[
        {'sha256': 'c' * 64, 'pixel_sha256': None}, {'sha256': 'a' * 64, 'pixel_sha256': None}])
    report = merge_identity_manifests([path], tmp_path / 'union.json')
    assert len(report['images']) == 1
    assert report['counts']['undecodable_byte_identities'] == 2
    assert report['counts']['byte_only_identities_not_consumed_by_current_exclusion'] == 1
    assert all(row['pixel_sha256'] is None for row in report['undecodable_images'])
    assert report['undecodable_images'][0]['byte_already_covered_by_decodable_parent']
    assert not report['undecodable_images'][1]['byte_already_covered_by_decodable_parent']


@pytest.mark.parametrize('invalid', [[{'sha256': 'a' * 64, 'pixel_sha256': 'b' * 64}], [{'sha256': 'bad'}], 'invalid'])
def test_invalid_undecodable_identity_is_rejected(tmp_path, invalid):
    path = parent(tmp_path / 'parent.json', [image()], invalid=invalid)
    with pytest.raises(ValueError):
        merge_identity_manifests([path], tmp_path / 'union.json')


def test_existing_different_content_and_symlink_outputs_not_overwritten(tmp_path):
    path = parent(tmp_path / 'parent.json', [image()])
    output = tmp_path / 'output.json'
    output.write_text('existing user artifact')
    with pytest.raises(FileExistsError):
        merge_identity_manifests([path], output)
    assert output.read_text() == 'existing user artifact'
    alias = tmp_path / 'alias.json'
    alias.symlink_to(output)
    with pytest.raises(FileExistsError, match='symlink'):
        merge_identity_manifests([path], alias)


def test_relative_parent_paths_resolve_from_final_output_directory(tmp_path):
    path = parent(tmp_path / 'original.json', [image()])
    output = tmp_path / 'unions' / 'version-1.json'
    report = merge_identity_manifests([path], output)
    assert (output.parent / report['parents'][0]['path']).resolve() == path
    assert not list(output.parent.glob('.*.staging-*'))


def test_duplicate_json_keys_and_empty_input_rejected(tmp_path):
    path = tmp_path / 'ambiguous.json'
    path.write_text('{"version":"one","version":"two"}')
    with pytest.raises(ValueError, match='Duplicate JSON key'):
        merge_identity_manifests([path], tmp_path / 'out.json')
    with pytest.raises(ValueError, match='At least one'):
        merge_identity_manifests([], tmp_path / 'out.json')


def test_reformatted_parent_records_both_byte_and_semantic_identity(tmp_path):
    first = parent(tmp_path / 'first.json', [image()])
    second = tmp_path / 'second.json'
    second.write_text(json.dumps(read_json(first), separators=(',', ':')))
    report = merge_identity_manifests([first, second], tmp_path / 'union.json')
    a, b = report['parents']
    assert a['file_sha256'] != b['file_sha256']
    assert a['semantic_sha256'] == b['semantic_sha256']
    assert len(report['images']) == 1 and len(report['images'][0]['origins']) == 2
