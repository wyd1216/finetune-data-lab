"""Original-schema synthetic material only; no clinical-truth acceptance claim."""
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest

import test_btxrd as fixtures
from finetune_data_lab import btxrd

spec = importlib.util.spec_from_file_location('prepare_btxrd_corpus', Path(__file__).parents[1] / 'scripts/prepare_btxrd_corpus.py')
corpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corpus)


def material(tmp_path, monkeypatch, *, missing_image=False, wrong_dimensions=False,
             corrupt_image=False, bad_label=False, unsafe_member=False, missing_region=False):
    rows = [fixtures.row(1, 'malignant'), fixtures.row(2, 'benign'), fixtures.row(3, 'normal')]
    if bad_label:
        rows[0]['benign'] = '1'
    raw_table = fixtures.workbook(rows)
    raw_images, raw_regions = {}, {}
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(btxrd.TABLE_MEMBER, raw_table)
        for i, row in enumerate(rows):
            if not missing_image or i:
                payload = b'corrupt original jpeg' if corrupt_image and i == 0 else fixtures.image((20 + i * 25, 60, 100))
                raw_images[row['image_id']] = payload
                archive.writestr('BTXRD/images/' + row['image_id'], payload)
            if i < 2 and (not missing_region or i):
                name = Path(row['image_id']).stem + '.json'
                payload = json.dumps({'imagePath': row['image_id'], 'imageWidth': 13 if wrong_dimensions and i == 0 else 12,
                                      'imageHeight': 10, 'shapes': [{'label': 'original only', 'points': [[1, 2], [3, 4]]}]}).encode()
                raw_regions[name] = payload
                archive.writestr('BTXRD/Annotations/' + name, payload)
        archive.writestr('BTXRD/~$dataset(total).xlsx', b'original editor lock file')
        if unsafe_member:
            archive.writestr('../escape', b'bad')
    raw_archive = output.getvalue()
    monkeypatch.setattr(btxrd, '_PIN', btxrd._ReleasePin(len(raw_archive), hashlib.md5(raw_archive).hexdigest()))
    monkeypatch.setattr(corpus, 'EXPECTED_ROWS', len(rows))
    path = tmp_path / 'BTXRD.zip'
    path.write_bytes(raw_archive)
    return path, rows, raw_table, raw_images, raw_regions


def test_full_original_corpus_files_pixels_labels_and_manifest(tmp_path, monkeypatch):
    archive, rows, table, images, regions = material(tmp_path, monkeypatch)
    output = tmp_path / 'corpus'
    progress = []
    summary = corpus.prepare_corpus(archive, output, progress=progress.append)
    assert summary['status'] == 'source_corpus_validated'
    assert summary['original_rows'] == summary['structurally_valid_rows'] == 3
    assert summary['class_counts'] == {'malignant': 1, 'benign': 1, 'normal': 1}
    assert summary['images'] == summary['decoded_valid_images'] == 3
    assert summary['region_annotations'] == summary['paired_valid_region_annotations'] == 2
    assert summary['model_calls'] == summary['network_requests'] == summary['quarantine_events'] == 0
    assert summary['medical_ground_truth_validated'] is False
    assert summary['training_split_created'] is False
    assert summary['source_annotation_audit']['subtype_by_source_class']['osteosarcoma'] == {'malignant': 1}
    assert (output / 'dataset.xlsx').read_bytes() == table
    for name, data in images.items():
        assert (output / 'images' / name).read_bytes() == data
    for name, data in regions.items():
        assert (output / 'annotations' / name).read_bytes() == data
    normalized = [json.loads(line) for line in (output / 'source_annotations.jsonl').read_text().splitlines()]
    assert [record['original_labels'] for record in normalized] == rows
    assert [record['table_row'] for record in normalized] == [2, 3, 4]
    assert all(record['patient_id'] is None and record['split'] is None for record in normalized)
    assert len({record['source_group'] for record in normalized}) == 1
    assert all(len(record['image']['integrity']['pixel_sha256']) == 64 for record in normalized)
    assert (output / 'quarantine.jsonl').read_text() == ''
    manifest = json.loads((output / 'source_manifest.json').read_text())
    listed = {item['path'] for item in manifest['files']}
    actual = {path.relative_to(output).as_posix() for path in output.rglob('*') if path.is_file()}
    assert listed == actual - {'source_manifest.json'}
    for item in manifest['files']:
        data = (output / item['path']).read_bytes()
        assert len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256']
    assert manifest['source_archive']['sha256'] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert progress[-1] == {'phase': 'images', 'processed': 3, 'total': 3}
    assert summary['ignored_archive_members'] == ['BTXRD/~$dataset(total).xlsx']


@pytest.mark.parametrize('options', [{'missing_image': True}, {'wrong_dimensions': True},
                                     {'corrupt_image': True}, {'bad_label': True}, {'missing_region': True}])
def test_quarantine_preserves_all_available_original_bytes_and_rows(tmp_path, monkeypatch, options):
    archive, original_rows, table, images, regions = material(tmp_path, monkeypatch, **options)
    output = tmp_path / 'quarantined'
    summary = corpus.prepare_corpus(archive, output)
    assert summary['status'] == 'source_corpus_with_quarantine'
    assert summary['original_rows'] == 3
    assert summary['quarantine_events'] > 0 and summary['quarantined_rows'] == 1
    assert summary['structurally_valid_rows'] == 2
    rows = [json.loads(line) for line in (output / 'source_annotations.jsonl').read_text().splitlines()]
    assert [record['original_labels'] for record in rows] == original_rows
    assert rows[0]['validation_status'] == 'quarantined' and rows[0]['validation_errors']
    for name, data in images.items():
        assert (output / 'images' / name).read_bytes() == data
    for name, data in regions.items():
        assert (output / 'annotations' / name).read_bytes() == data
    assert (output / 'dataset.xlsx').read_bytes() == table


def test_existing_output_never_overwritten_including_empty_dir(tmp_path, monkeypatch):
    archive, *_ = material(tmp_path, monkeypatch)
    output = tmp_path / 'existing'
    output.mkdir()
    with pytest.raises(FileExistsError):
        corpus.prepare_corpus(archive, output)
    assert output.is_dir() and not list(output.iterdir())
    (output / 'important').write_text('existing data')
    with pytest.raises(FileExistsError):
        corpus.prepare_corpus(archive, output)
    assert (output / 'important').read_text() == 'existing data'


def test_publish_race_never_replaces_an_existing_empty_directory(tmp_path):
    stage = tmp_path / 'stage'
    output = tmp_path / 'output'
    stage.mkdir()
    (stage / 'new').write_text('new')
    output.mkdir()
    previous = output.stat().st_ino
    with pytest.raises(FileExistsError):
        corpus._publish(stage, output)
    assert output.stat().st_ino == previous and not list(output.iterdir())
    assert (stage / 'new').read_text() == 'new'


def test_tampered_archive_rejected_before_output(tmp_path, monkeypatch):
    archive, *_ = material(tmp_path, monkeypatch)
    archive.write_bytes(archive.read_bytes() + b'changed')
    output = tmp_path / 'not_published'
    with pytest.raises(ValueError, match='size/MD5'):
        corpus.prepare_corpus(archive, output)
    assert not output.exists()


def test_wrong_expected_original_row_count_rejected_atomically(tmp_path, monkeypatch):
    archive, *_ = material(tmp_path, monkeypatch)
    monkeypatch.setattr(corpus, 'EXPECTED_ROWS', 3746)
    output = tmp_path / 'not_published'
    with pytest.raises(ValueError, match='Expected 3746'):
        corpus.prepare_corpus(archive, output)
    assert not output.exists() and not list(tmp_path.glob('.not_published.staging-*'))


def test_unsafe_zip_rejected_atomically_without_extraction(tmp_path, monkeypatch):
    archive, *_ = material(tmp_path, monkeypatch, unsafe_member=True)
    output = tmp_path / 'not_published'
    with pytest.raises(Exception, match='Unsafe'):
        corpus.prepare_corpus(archive, output)
    assert not output.exists() and not (tmp_path.parent / 'escape').exists()
    assert not list(tmp_path.glob('.not_published.staging-*'))


def test_failed_preparation_does_not_publish_partial_directory(tmp_path, monkeypatch):
    archive, *_ = material(tmp_path, monkeypatch)
    output = tmp_path / 'not_published'
    def fail(_):
        raise RuntimeError('synthetic interruption')
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        corpus.prepare_corpus(archive, output, progress=fail)
    assert not output.exists() and not list(tmp_path.glob('.not_published.staging-*'))
