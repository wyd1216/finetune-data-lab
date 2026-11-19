"""Read-only loading tests use synthetic source archives, never medical truth."""
import hashlib
import json
from pathlib import Path

import pytest

import test_btxrd_corpus as prepared
import test_btxrd_curation as curated
from finetune_data_lab import btxrd, curated_source
from finetune_data_lab.export import _validate_source_annotations


def material(tmp_path, monkeypatch):
    source = curated.material(tmp_path, monkeypatch)
    index = tmp_path / 'curated' / 'quality-v1'
    curated.curation.curate_corpus(source, index)
    return source, index


def refresh_index(index):
    path = index / 'manifest.json'
    manifest = json.loads(path.read_text())
    for item in manifest['files']:
        data = (index / item['path']).read_bytes()
        item.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest['files_sha256'] = curated_source._canonical_sha(manifest['files'])
    path.write_text(json.dumps(manifest))


def test_loads_only_eligible_with_original_provenance_no_split_or_writes(tmp_path, monkeypatch):
    source, index = material(tmp_path, monkeypatch)
    before = {path: path.read_bytes() for root in (source, index) for path in root.rglob('*') if path.is_file()}
    records, report = curated_source.load_btxrd_quality_index(index)
    assert len(records) == 2
    assert report['original_records'] == 6
    assert report['quality_status_counts'] == {'eligible': 2, 'quarantined': 3, 'duplicate': 1}
    assert report['loaded_eligible_records'] == 2
    assert report['model_calls'] == report['network_requests'] == 0
    assert report['medical_ground_truth_validated'] is False
    originals = {row['source_id']: row for row in curated.read_rows(source / 'source_annotations.jsonl')}
    for record in records:
        original = originals[record.source_id]
        assert record.split is None and record.patient_id is None and record.group_id == btxrd.GROUP_ID
        assert record.metadata['original_labels'] == original['original_labels']
        assert record.metadata['original_labels_sha256'] == curated_source._canonical_sha(original['original_labels'], ensure_ascii=False)
        assert record.metadata['source_quality']['status'] == 'eligible'
        assert record.metadata['source_quality_index_manifest_sha256'] == report['source_quality_index_manifest_sha256']
        assert record.metadata['source_quality_decisions_sha256'] == hashlib.sha256((index / 'records.jsonl').read_bytes()).hexdigest()
        assert record.metadata['source_quality_report_sha256'] == hashlib.sha256((index / 'report.json').read_bytes()).hexdigest()
        assert record.metadata['table_row'] == original['table_row']
        assert record.metadata['archive_member'] == original['image']['archive_member']
        assert Path(record.images[0].path) == source / original['image']['path']
        assert not {'archive_path', 'table_path'} & record.metadata.keys()
        _validate_source_annotations(record, image_info=[curated_source.inspect_image(record.images[0].path)])
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize('filename', ['records.jsonl', 'eligible.jsonl', 'quarantine.jsonl', 'duplicates.jsonl', 'duplicate_groups.jsonl', 'report.json'])
def test_changed_index_file_checksum_rejected(tmp_path, monkeypatch, filename):
    _, index = material(tmp_path, monkeypatch)
    path = index / filename
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='checksum mismatch'):
        curated_source.load_btxrd_quality_index(index)


@pytest.mark.parametrize('mutation', ['duplicate', 'drop', 'quarantine_to_eligible', 'change_original', 'change_gate', 'changed_report'])
def test_rehashed_index_cannot_change_membership_or_original_values(tmp_path, monkeypatch, mutation):
    _, index = material(tmp_path, monkeypatch)
    eligible = curated.read_rows(index / 'eligible.jsonl')
    rows = curated.read_rows(index / 'records.jsonl')
    if mutation == 'duplicate':
        curated.write_rows(index / 'eligible.jsonl', eligible + [eligible[0]])
    elif mutation == 'drop':
        curated.write_rows(index / 'eligible.jsonl', eligible[1:])
    elif mutation == 'quarantine_to_eligible':
        quarantined = curated.read_rows(index / 'quarantine.jsonl')
        curated.write_rows(index / 'eligible.jsonl', eligible + [quarantined[0]])
    elif mutation == 'change_original':
        rows[0]['original_labels']['age'] = '91'
        curated.write_rows(index / 'records.jsonl', rows)
    elif mutation == 'change_gate':
        rows[0]['source_quality']['duplicate_source_ids'] = []
        curated.write_rows(index / 'records.jsonl', rows)
    elif mutation == 'changed_report':
        path = index / 'report.json'
        report = json.loads(path.read_text())
        report['total_rows'] = 600
        path.write_text(json.dumps(report))
    refresh_index(index)
    with pytest.raises(ValueError):
        curated_source.load_btxrd_quality_index(index)


@pytest.mark.parametrize('filename', ['source_annotations.jsonl', 'dataset.xlsx', 'images/IMG000001.jpeg'])
def test_changed_original_input_is_rejected(tmp_path, monkeypatch, filename):
    source, index = material(tmp_path, monkeypatch)
    path = source / filename
    path.write_bytes(path.read_bytes() + b'tampered')
    with pytest.raises(ValueError, match='checksum|hash mismatch'):
        curated_source.load_btxrd_quality_index(index)


def test_parent_manifest_binding_cannot_be_rewritten_silently(tmp_path, monkeypatch):
    source, index = material(tmp_path, monkeypatch)
    path = source / 'source_manifest.json'
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='Parent source manifest'):
        curated_source.load_btxrd_quality_index(index)


@pytest.mark.parametrize('field,value', [('quality_gate_version', 'obsolete-0'), ('pixel_digest_version', 'unrecognized')])
def test_unsupported_policy_version_rejected(tmp_path, monkeypatch, field, value):
    _, index = material(tmp_path, monkeypatch)
    path = index / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['producer'][field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='Unsupported'):
        curated_source.load_btxrd_quality_index(index)


@pytest.mark.parametrize('source_filename', ['quarantine.jsonl', 'duplicates.jsonl'])
def test_benchmark_match_outside_eligible_excludes_entire_source_group(tmp_path, monkeypatch, source_filename):
    _, index = material(tmp_path, monkeypatch)
    outside = curated.read_rows(index / source_filename)[0]
    integrity = outside['image']['integrity']
    benchmark = {'images': [{field: integrity[field] for field in ('sha256', 'pixel_sha256')}]}
    records, report = curated_source.load_btxrd_quality_index(index, benchmark_manifest=benchmark)
    assert records == [] and report['loaded_eligible_records'] == 0
    assert report['benchmark_exclusions'] and report['original_records'] == 6
    assert report['quality_status_counts']['eligible'] == 2


def test_benchmark_without_identity_match_keeps_eligible_and_invalid_schema_rejected(tmp_path, monkeypatch):
    _, index = material(tmp_path, monkeypatch)
    records, report = curated_source.load_btxrd_quality_index(index, benchmark_manifest={
        'images': [{'sha256': 'f' * 64, 'pixel_sha256': 'e' * 64}]})
    assert len(records) == 2 and not report['benchmark_exclusions']
    with pytest.raises(ValueError, match='benchmark'):
        curated_source.load_btxrd_quality_index(index, benchmark_manifest={'images': []})


def test_unsupported_format_original_byte_match_also_excludes_source(tmp_path, monkeypatch):
    archive, *_ = prepared.material(tmp_path, monkeypatch, corrupt_image=True)
    source, index = tmp_path / 'prepared-original', tmp_path / 'quality-index'
    prepared.corpus.prepare_corpus(archive, source)
    curated.curation.curate_corpus(source, index)
    invalid = curated.read_rows(index / 'quarantine.jsonl')[0]
    records, report = curated_source.load_btxrd_quality_index(index, benchmark_manifest={'images': [{
        'sha256': invalid['image']['integrity']['sha256'], 'pixel_sha256': 'f' * 64}]})
    assert records == [] and report['benchmark_exclusions']


def test_selected_tumor_preserves_region_hash_without_local_path(tmp_path, monkeypatch):
    archive, *_ = prepared.material(tmp_path, monkeypatch)
    source, index = tmp_path / 'source', tmp_path / 'quality'
    prepared.corpus.prepare_corpus(archive, source)
    curated.curation.curate_corpus(source, index)
    records, _ = curated_source.load_btxrd_quality_index(index)
    tumors = [record for record in records if record.metadata['annotation_class'] != 'normal']
    assert len(tumors) == 2
    for record in tumors:
        annotation = record.metadata['region_annotation']
        assert 'path' not in annotation
        assert len(annotation['sha256']) == 64 and annotation['archive_member'].endswith('.json')
    region = source / 'annotations/IMG000001.json'
    region.write_bytes(region.read_bytes() + b' ')
    with pytest.raises(ValueError, match='checksum'):
        curated_source.load_btxrd_quality_index(index)


def test_source_row_pixel_identity_reverified_not_trusted_from_receipt(tmp_path, monkeypatch):
    source, index = material(tmp_path, monkeypatch)
    inspect = curated_source.inspect_image
    def altered_pixels(path, expected_sha256=None):
        result = inspect(path, expected_sha256)
        result['pixel_sha256'] = '0' * 64
        return result
    monkeypatch.setattr(curated_source, 'inspect_image', altered_pixels)
    with pytest.raises(ValueError, match='actual pixel identity'):
        curated_source.load_btxrd_quality_index(index)


def test_extra_index_files_and_symlink_original_images_refused(tmp_path, monkeypatch):
    source, index = material(tmp_path, monkeypatch)
    extra = index / 'untracked.json'
    extra.write_text('{}')
    with pytest.raises(ValueError, match='files do not match'):
        curated_source.load_btxrd_quality_index(index)
    extra.unlink()
    image = source / 'images/IMG000001.jpeg'
    replacement = tmp_path / 'copy.jpeg'
    replacement.write_bytes(image.read_bytes())
    image.unlink()
    image.symlink_to(replacement)
    with pytest.raises(ValueError, match='Symlink'):
        curated_source.load_btxrd_quality_index(index)


def test_all_original_labels_checked_even_when_source_is_quarantined(tmp_path, monkeypatch):
    source, index = material(tmp_path, monkeypatch)
    source_rows = curated.read_rows(source / 'source_annotations.jsonl')
    source_rows[4]['original_labels']['age'] = '87'
    curated.write_rows(source / 'source_annotations.jsonl', source_rows)
    curated.refresh_manifest(source)
    manifest_path = index / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['source_corpus']['manifest_sha256'] = curated.curation._sha(source / 'source_manifest.json')
    manifest['source_corpus']['source_annotations_sha256'] = curated.curation._sha(source / 'source_annotations.jsonl')
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='XLSX provenance mismatch'):
        curated_source.load_btxrd_quality_index(index)
