"""Synthetic source fixtures only: structural quality is not medical truth."""
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest

import test_btxrd as fixtures
import test_btxrd_corpus as prepared
from finetune_data_lab import btxrd, quality

spec = importlib.util.spec_from_file_location('curate_btxrd_corpus', Path(__file__).parents[1] / 'scripts/curate_btxrd_corpus.py')
curation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(curation)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_rows(path, records):
    path.write_text(''.join(json.dumps(record, sort_keys=True) + '\n' for record in records))


def refresh_manifest(corpus):
    """Rebuild synthetic self-checksums to test cross-file verification too."""
    path = corpus / 'source_manifest.json'
    manifest = json.loads(path.read_text())
    for item in manifest['files']:
        data = (corpus / item['path']).read_bytes()
        item.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest['files_sha256'] = curation._json_digest(manifest['files'])
    path.write_text(json.dumps(manifest))


def material(tmp_path, monkeypatch):
    rows = [fixtures.row(1, 'normal'), fixtures.row(2, 'normal'), fixtures.row(3, 'benign'),
            fixtures.row(4, 'normal'), fixtures.row(5, 'malignant'), fixtures.row(6, 'normal')]
    rows[4]['upper limb'] = '1'  # femur=1, lower limb=0: definite field inconsistency
    colors = [20, 20, 75, 75, 130, 190]
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(btxrd.TABLE_MEMBER, fixtures.workbook(rows))
        for index, labels in enumerate(rows):
            archive.writestr('BTXRD/images/' + labels['image_id'], fixtures.image((colors[index], 60, 100)))
            if labels['tumor'] == '1':
                archive.writestr('BTXRD/Annotations/' + Path(labels['image_id']).stem + '.json', json.dumps({
                    'imagePath': labels['image_id'], 'imageWidth': 12, 'imageHeight': 10, 'shapes': []}))
    raw = stream.getvalue()
    archive = tmp_path / 'original.zip'
    archive.write_bytes(raw)
    monkeypatch.setattr(btxrd, '_PIN', btxrd._ReleasePin(len(raw), hashlib.md5(raw).hexdigest()))
    monkeypatch.setattr(prepared.corpus, 'EXPECTED_ROWS', len(rows))
    corpus = tmp_path / 'prepared' / 'original-v1'
    prepared.corpus.prepare_corpus(archive, corpus)
    return corpus


def test_curation_preserves_originals_and_publishes_reference_index(tmp_path, monkeypatch):
    source = material(tmp_path, monkeypatch)
    original = {path.relative_to(source): path.read_bytes() for path in source.rglob('*') if path.is_file()}
    output = tmp_path / 'curated' / 'quality-v1'
    events = []
    report = curation.curate_corpus(source, output, progress=events.append)
    assert report['status'] == 'completed'
    assert report['total_rows'] == report['original_rows_verified_against_xlsx'] == 6
    assert report['status_counts'] == {'eligible': 2, 'quarantined': 3, 'duplicate': 1}
    assert report['duplicate_group_count'] == 2
    assert report['model_calls'] == report['network_requests'] == report['images_copied'] == report['sft_samples_created'] == 0
    assert report['medical_ground_truth_validated'] is False
    assert report['training_split_created'] is False
    assert {path.relative_to(source): path.read_bytes() for path in source.rglob('*') if path.is_file()} == original
    original_rows = {row['source_id']: row for row in read_rows(source / 'source_annotations.jsonl')}
    records = read_rows(output / 'records.jsonl')
    assert len(records) == 6
    for record in records:
        old = original_rows[record['source_id']]
        assert {key: record[key] for key in old} == old
        assert record['source_verification']['table_labels_verified']
        assert record['patient_id'] is None and record['split'] is None
        assert record['source_group'] == btxrd.GROUP_ID
        assert (output / report['source_corpus']['path'] / record['image']['path']).resolve().is_file()
    assert len(read_rows(output / 'eligible.jsonl')) == 2
    assert len(read_rows(output / 'quarantine.jsonl')) == 3
    assert len(read_rows(output / 'duplicates.jsonl')) == 1
    assert len(read_rows(output / 'duplicate_groups.jsonl')) == 2
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['producer']['pixel_digest_version'] == quality.PIXEL_DIGEST_VERSION
    assert manifest['producer']['image_inspection_module_sha256'] == curation._sha(Path(quality.__file__))
    assert manifest['source_corpus']['manifest_sha256'] == curation._sha(source / 'source_manifest.json')
    assert manifest['files_sha256'] == curation._json_digest(manifest['files'])
    assert {item['path'] for item in manifest['files']} == {path.name for path in output.iterdir()} - {'manifest.json'}
    for item in manifest['files']:
        assert curation._sha(output / item['path']) == item['sha256']
        assert (output / item['path']).stat().st_size == item['bytes']
    assert events[-1]['processed'] == 6
    assert all(path.suffix in ('.json', '.jsonl') for path in output.iterdir())


@pytest.mark.parametrize('filename', ['source_annotations.jsonl', 'dataset.xlsx', 'images/IMG000001.jpeg', 'annotations/IMG000003.json'])
def test_changed_input_bytes_fail_closed_without_publication(tmp_path, monkeypatch, filename):
    source = material(tmp_path, monkeypatch)
    path = source / filename
    path.write_bytes(path.read_bytes() + b'changed')
    output = tmp_path / 'unpublished'
    with pytest.raises(ValueError, match='checksum mismatch'):
        curation.curate_corpus(source, output)
    assert not output.exists() and not list(tmp_path.glob('.unpublished.staging-*'))


@pytest.mark.parametrize('target', ['labels', 'table', 'class', 'pixel_hash', 'table_row', 'image_path'])
def test_cross_file_checks_reject_rehashed_fabricated_metadata(tmp_path, monkeypatch, target):
    source = material(tmp_path, monkeypatch)
    path = source / 'source_annotations.jsonl'
    records = read_rows(path)
    if target == 'labels':
        records[0]['original_labels']['age'] = '99'
    elif target == 'table':
        rows = [record['original_labels'] for record in records]
        rows[0]['age'] = '99'
        (source / 'dataset.xlsx').write_bytes(fixtures.workbook(rows))
    elif target == 'class':
        records[0]['source_class'] = 'malignant'
    elif target == 'pixel_hash':
        records[0]['image']['integrity']['pixel_sha256'] = '0' * 64
    elif target == 'table_row':
        records[0]['table_row'] = 999
    elif target == 'image_path':
        records[0]['image']['path'] = '../outside.jpeg'
    if target != 'table':
        write_rows(path, records)
    refresh_manifest(source)
    output = tmp_path / 'unpublished'
    with pytest.raises(ValueError, match='disagree|mismatch'):
        curation.curate_corpus(source, output)
    assert not output.exists()


def test_known_undecodable_original_image_is_quarantined_not_lost(tmp_path, monkeypatch):
    archive, *_ = prepared.material(tmp_path, monkeypatch, corrupt_image=True)
    source = tmp_path / 'source'
    prepared.corpus.prepare_corpus(archive, source)
    output = tmp_path / 'quality'
    report = curation.curate_corpus(source, output)
    assert report['total_rows'] == 3 and report['status_counts']['quarantined'] == 1
    isolated = read_rows(output / 'quarantine.jsonl')
    assert isolated[0]['image_id'] == 'IMG000001.jpeg'
    assert isolated[0]['source_verification']['image_integrity'] is None
    assert isolated[0]['source_verification']['issues']


@pytest.mark.parametrize('filename', ['dataset.xlsx', 'source_annotations.jsonl', 'images/IMG000001.jpeg', 'annotations/IMG000003.json'])
def test_missing_manifest_input_fails_closed(tmp_path, monkeypatch, filename):
    source = material(tmp_path, monkeypatch)
    (source / filename).unlink()
    with pytest.raises(FileNotFoundError):
        curation.curate_corpus(source, tmp_path / 'unpublished')
    assert not (tmp_path / 'unpublished').exists()


def test_output_refusal_existing_inside_source_and_symlink(tmp_path, monkeypatch):
    source = material(tmp_path, monkeypatch)
    existing = tmp_path / 'existing'
    existing.mkdir()
    with pytest.raises(FileExistsError):
        curation.curate_corpus(source, existing)
    assert not list(existing.iterdir())
    with pytest.raises(ValueError, match='outside'):
        curation.curate_corpus(source, source / 'new-version')
    alias = tmp_path / 'source-alias'
    alias.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match='outside'):
        curation.curate_corpus(source, alias / 'new-version')
    dangling = tmp_path / 'dangling'
    dangling.symlink_to(tmp_path / 'absent')
    with pytest.raises(FileExistsError):
        curation.curate_corpus(source, dangling)


def test_publish_race_no_replace(tmp_path):
    stage, output = tmp_path / 'stage', tmp_path / 'output'
    stage.mkdir()
    (stage / 'records').write_text('new')
    output.mkdir()
    inode = output.stat().st_ino
    with pytest.raises(FileExistsError):
        curation._publish(stage, output)
    assert output.stat().st_ino == inode and not list(output.iterdir())
    assert (stage / 'records').read_text() == 'new'


def test_source_mutation_during_processing_does_not_publish(tmp_path, monkeypatch):
    source = material(tmp_path, monkeypatch)
    output = tmp_path / 'unpublished'
    def mutate(_):
        (source / 'dataset.xlsx').write_bytes(b'changed during indexing')
    with pytest.raises(ValueError, match='changed during'):
        curation.curate_corpus(source, output, progress=mutate)
    assert not output.exists() and not list(tmp_path.glob('.unpublished.staging-*'))


def test_unlisted_and_symlink_inputs_are_refused(tmp_path, monkeypatch):
    source = material(tmp_path, monkeypatch)
    stray = source / 'extra.json'
    stray.write_text('{}')
    with pytest.raises(ValueError, match='exactly match'):
        curation.curate_corpus(source, tmp_path / 'out')
    stray.unlink()
    image = source / 'images/IMG000001.jpeg'
    outside = tmp_path / 'copy.jpeg'
    outside.write_bytes(image.read_bytes())
    image.unlink()
    image.symlink_to(outside)
    with pytest.raises(ValueError, match='Symlink'):
        curation.curate_corpus(source, tmp_path / 'out')


def test_explicit_isolated_workdir_keeps_final_source_references(tmp_path, monkeypatch):
    source = material(tmp_path, monkeypatch)
    output = tmp_path / 'shared' / 'curated' / 'quality-v1'
    work_dir = tmp_path / 'runs' / 'curation'
    stages = []
    publish = curation._publish
    def record_stage(stage, destination):
        stages.append(stage)
        assert stage.parent == work_dir
        assert destination == output
        publish(stage, destination)
    monkeypatch.setattr(curation, '_publish', record_stage)
    report = curation.curate_corpus(source, output, work_dir=work_dir)
    assert stages and not stages[0].exists() and not list(work_dir.iterdir())
    assert (output / report['source_corpus']['path']).resolve() == source
    for record in read_rows(output / 'records.jsonl'):
        assert (output / report['source_corpus']['path'] / record['image']['path']).resolve().is_file()


@pytest.mark.parametrize('use_symlink', [False, True])
def test_workdir_inside_immutable_source_refused(tmp_path, monkeypatch, use_symlink):
    source = material(tmp_path, monkeypatch)
    base = source
    if use_symlink:
        base = tmp_path / 'source-alias'
        base.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match='work directory must be outside'):
        curation.curate_corpus(source, tmp_path / 'output', work_dir=base / 'staging')
    assert not (source / 'staging').exists() and not (tmp_path / 'output').exists()
