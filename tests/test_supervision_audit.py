"""Synthetic source-relative supervision checks; no medical truth is claimed."""
import hashlib
import io
import json
from pathlib import Path
import socket
import zipfile

import pytest

import test_btxrd as fixtures
import test_btxrd_corpus as prepared
import test_btxrd_curation as curated
import test_curated_source as source_fixtures
import test_localization_pipeline as localization_fixtures
from finetune_data_lab import btxrd, curated_source, supervision_audit as audit


def rows(path):
    return curated.read_rows(path)


def snapshot(*roots):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for root in roots
            for p in root.rglob('*') if p.is_file()}


def rehash_output(output):
    path = output / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['artifacts'] = {name: hashlib.sha256((output / name).read_bytes()).hexdigest()
                             for name in manifest['artifacts']}
    path.write_text(json.dumps(manifest))


def test_complete_source_inventory_excludes_whole_alias_and_conflict_groups(tmp_path, monkeypatch):
    source, index = source_fixtures.material(tmp_path, monkeypatch)
    before = snapshot(source, index)
    output = tmp_path / 'audit'
    result = audit.audit_supervision(index, output)
    assert result['valid'] is True
    assert result['original_source_records'] == 6
    assert result['explicit_source_normal'] == 4
    assert result['normal_quality_status_counts'] == {'eligible': 2, 'duplicate': 1, 'quarantined': 1}
    assert result['normal_eligible_duplicate_representatives'] == 1
    assert result['absence_candidates'] == result['absence_unique_pixel_candidates'] == 1
    all_rows = {r['image_id']: r for r in rows(output / 'decisions.jsonl')}
    assert len(all_rows) == 6
    assert rows(output / 'absence_candidates.jsonl') == [all_rows['IMG000006.jpeg']]
    assert all_rows['IMG000001.jpeg']['reasons'] == ['not_singleton_source_pixel_group']
    assert 'source_quality_duplicate' in all_rows['IMG000002.jpeg']['reasons']
    assert all_rows['IMG000004.jpeg']['source_presence'] == 'absent'
    assert all_rows['IMG000004.jpeg']['candidate_eligible'] is False
    assert result['source_presence_counts'] == {'absent': 4, 'present': 2}
    assert result['all_region_json_verified'] == 2
    for row in all_rows.values():
        assert row['patient_id'] is row['exam_id'] is row['source_split'] is None
        assert row['source_group'] == btxrd.GROUP_ID
        assert row['training_sample_created'] is row['bbox_derived'] is row['abstention_ground_truth_available'] is False
        assert row['table_row'] >= 2
        assert len(row['original_presence_flags']) == 3 + len(btxrd.DIAGNOSES)
    assert result['patient_count'] is result['exam_count'] is None
    assert result['source_splits_created'] is False and result['abstention_ground_truth'] == 0
    assert len(result['gaps']) == 3 and 'not every bone abnormality' in result['label_scope']
    assert snapshot(source, index) == before
    assert {p.name for p in output.iterdir()} == audit.OUTPUT_FILES | {'manifest.json'}


def special_material(tmp_path, monkeypatch, *, missing_tumor_region=False, normal_region=False, bad_format=None):
    labels = [fixtures.row(1, 'benign'), fixtures.row(2, 'normal')]
    for row in labels:
        row['lower limb'] = '1'
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(btxrd.TABLE_MEMBER, fixtures.workbook(labels))
        for i, row in enumerate(labels):
            payload = fixtures.image((20 + 70*i, 40, 80))
            if i == 0 and bad_format:
                if bad_format == 'undecodable':
                    payload = b'synthetic undecodable bytes'
                else:
                    from PIL import Image
                    image_stream = io.BytesIO()
                    Image.new('RGB', (12, 10), (20, 40, 80)).save(image_stream, format=bad_format)
                    payload = image_stream.getvalue()
            archive.writestr('BTXRD/images/' + row['image_id'], payload)
            if ((i == 0 and not missing_tumor_region) or (i == 1 and normal_region)):
                archive.writestr('BTXRD/Annotations/' + Path(row['image_id']).stem + '.json', json.dumps({
                    'imagePath': row['image_id'], 'imageWidth': 12, 'imageHeight': 10, 'shapes': []}))
    raw = stream.getvalue()
    archive = tmp_path / 'source.zip'
    archive.write_bytes(raw)
    monkeypatch.setattr(btxrd, '_PIN', btxrd._ReleasePin(len(raw), hashlib.md5(raw).hexdigest()))
    monkeypatch.setattr(prepared.corpus, 'EXPECTED_ROWS', len(labels))
    source, index = tmp_path / 'source', tmp_path / 'index'
    prepared.corpus.prepare_corpus(archive, source)
    curated.curation.curate_corpus(source, index)
    return source, index


def test_missing_positive_region_and_annotation_failure_never_become_negative(tmp_path, monkeypatch):
    _, index = special_material(tmp_path, monkeypatch, missing_tumor_region=True)
    result = audit.audit_supervision(index, tmp_path / 'audit')
    tumor = rows(tmp_path / 'audit/decisions.jsonl')[0]
    assert tumor['source_presence'] == 'present' and tumor['candidate_eligible'] is False
    assert tumor['quality_status'] == 'quarantined' and tumor['region_annotation_present'] is False
    assert tumor['region_metadata_pairing_issues'] == ['Original tumor row is missing its region annotation']
    assert result['absence_candidates'] == 1 and result['abstention_ground_truth'] == 0


def test_normal_region_contradiction_is_not_silently_accepted(tmp_path, monkeypatch):
    _, index = special_material(tmp_path, monkeypatch, normal_region=True)
    result = audit.audit_supervision(index, tmp_path / 'audit')
    normal = rows(tmp_path / 'audit/decisions.jsonl')[1]
    assert normal['source_presence'] == 'absent' and normal['quality_status'] == 'eligible'
    assert normal['candidate_eligible'] is False
    assert normal['reasons'] == ['region_annotation_present_not_compatible_with_absence_candidate']
    assert result['absence_candidates'] == 0 and result['normal_with_region_annotation'] == 1


@pytest.mark.parametrize('bad_format', ['BMP', 'PNG', 'undecodable'])
def test_prior_nonjpeg_and_failed_decode_receipts_keep_original_quarantine(tmp_path, monkeypatch, bad_format):
    _, index = special_material(tmp_path, monkeypatch, bad_format=bad_format)
    result = audit.audit_supervision(index, tmp_path / 'audit')
    tumor = rows(tmp_path / 'audit/decisions.jsonl')[0]
    assert tumor['source_presence'] == 'present' and tumor['quality_status'] == 'quarantined'
    assert result['all_region_json_verified'] == 1 and result['absence_candidates'] == 1
    assert bool(tumor['region_metadata_pairing_issues']) == (bad_format in {'BMP', 'undecodable'})


def test_metadata_only_and_completed_resume_do_not_read_decode_images_or_rewrite(tmp_path, monkeypatch):
    source, index = localization_fixtures.material(tmp_path, monkeypatch)
    from PIL import Image
    from finetune_data_lab import quality, pipeline
    def forbidden(*args, **kwargs):
        pytest.fail('metadata audit attempted image content, network, or model access')
    monkeypatch.setattr(Image, 'open', forbidden)
    monkeypatch.setattr(quality, 'inspect_image', forbidden)
    monkeypatch.setattr(curated_source, 'inspect_image', forbidden)
    monkeypatch.setattr(socket, 'getaddrinfo', forbidden)
    monkeypatch.setattr(pipeline, 'make_runner', forbidden)
    original_read_bytes = Path.read_bytes
    def no_image_read(path):
        if path.suffix.lower() in {'.jpeg', '.jpg', '.png', '.bmp'}:
            forbidden()
        return original_read_bytes(path)
    monkeypatch.setattr(Path, 'read_bytes', no_image_read)
    output = tmp_path / 'audit'
    first = audit.audit_supervision(index, output)
    before = snapshot(index, output)
    assert audit.audit_supervision(index, output, resume=True) == first
    assert audit.verify_supervision_audit(output) == first
    assert snapshot(index, output) == before
    assert first['images_decoded'] == first['image_bytes_reread'] == first['new_sft_samples'] == 0
    assert first['network_requests'] == first['model_calls'] == first['images_copied'] == 0


@pytest.mark.parametrize('filename', sorted(audit.INDEX_FILES))
def test_all_quality_metadata_file_checksums_are_required(tmp_path, monkeypatch, filename):
    _, index = source_fixtures.material(tmp_path, monkeypatch)
    path = index / filename
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='checksum'):
        audit.audit_supervision(index, tmp_path / 'audit')
    assert not (tmp_path / 'audit').exists()


@pytest.mark.parametrize('mutation', ['partition', 'gate', 'groups', 'report'])
def test_rehashed_quality_metadata_cannot_override_full_cohort_gate(tmp_path, monkeypatch, mutation):
    _, index = source_fixtures.material(tmp_path, monkeypatch)
    if mutation == 'partition':
        curated.write_rows(index / 'eligible.jsonl', [])
    elif mutation == 'gate':
        records = rows(index / 'records.jsonl')
        records[0]['source_quality']['duplicate_source_ids'] = []
        curated.write_rows(index / 'records.jsonl', records)
    elif mutation == 'groups':
        curated.write_rows(index / 'duplicate_groups.jsonl', [])
    else:
        report = json.loads((index / 'report.json').read_text())
        report['total_rows'] = 60
        (index / 'report.json').write_text(json.dumps(report))
    source_fixtures.refresh_index(index)
    with pytest.raises(ValueError, match='gate|group|partition'):
        audit.audit_supervision(index, tmp_path / 'audit')


def test_rehashed_original_labels_still_must_match_xlsx(tmp_path, monkeypatch):
    source, index = source_fixtures.material(tmp_path, monkeypatch)
    originals = rows(source / 'source_annotations.jsonl')
    originals[4]['original_labels']['age'] = '91'  # even an already quarantined row
    curated.write_rows(source / 'source_annotations.jsonl', originals)
    curated.refresh_manifest(source)
    manifest = json.loads((index / 'manifest.json').read_text())
    manifest['source_corpus']['manifest_sha256'] = curated.curation._sha(source / 'source_manifest.json')
    manifest['source_corpus']['source_annotations_sha256'] = curated.curation._sha(source / 'source_annotations.jsonl')
    (index / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='XLSX provenance mismatch'):
        audit.audit_supervision(index, tmp_path / 'audit')


@pytest.mark.parametrize('target', ['summary', 'decision', 'candidates', 'purpose'])
def test_rehashing_published_audit_cannot_invent_absence_or_medical_scope(tmp_path, monkeypatch, target):
    _, index = source_fixtures.material(tmp_path, monkeypatch)
    output = tmp_path / 'audit'
    audit.audit_supervision(index, output)
    if target == 'summary':
        path = output / 'summary.json'
        value = json.loads(path.read_text())
        value['absence_candidates'] = 3000
        path.write_text(json.dumps(value))
    elif target == 'decision':
        values = rows(output / 'decisions.jsonl')
        values[2]['source_presence'] = 'absent'
        values[2]['candidate_eligible'] = True
        curated.write_rows(output / 'decisions.jsonl', values)
    elif target == 'candidates':
        values = rows(output / 'decisions.jsonl')
        curated.write_rows(output / 'absence_candidates.jsonl', values[:1])  # excluded alias representative
    else:
        path = output / 'manifest.json'
        value = json.loads(path.read_text())
        value['purpose'] = 'clinically_verified_negatives'
        path.write_text(json.dumps(value))
    rehash_output(output)
    with pytest.raises(ValueError, match='rederivation|contract'):
        audit.verify_supervision_audit(output)


@pytest.mark.parametrize('target', ['source_annotations.jsonl', 'dataset.xlsx', 'annotations/IMG000003.json'])
def test_resume_reverifies_all_original_metadata_without_writes(tmp_path, monkeypatch, target):
    source, index = source_fixtures.material(tmp_path, monkeypatch)
    output = tmp_path / 'audit'
    audit.audit_supervision(index, output)
    before = snapshot(output)
    path = source / target
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='checksum'):
        audit.audit_supervision(index, output, resume=True)
    assert snapshot(output) == before


def test_no_overwrite_source_nesting_symlink_and_extra_inventory(tmp_path, monkeypatch):
    source, index = localization_fixtures.material(tmp_path, monkeypatch)
    for output in (source / 'audit', index / 'audit'):
        with pytest.raises(ValueError, match='outside'):
            audit.audit_supervision(index, output)
        assert not output.exists()
    link = tmp_path / 'linked'
    link.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match='symlinks'):
        audit.audit_supervision(index, link / 'audit')
    output = tmp_path / 'audit'
    audit.audit_supervision(index, output)
    before = snapshot(output)
    with pytest.raises(FileExistsError):
        audit.audit_supervision(index, output)
    with pytest.raises(FileExistsError):
        audit.audit_supervision(index, tmp_path)
    assert snapshot(output) == before
    (output / 'unexpected.json').write_text('{}')
    with pytest.raises(ValueError, match='inventory'):
        audit.verify_supervision_audit(output)


def test_unlisted_region_and_symlink_image_cannot_bypass_metadata_audit(tmp_path, monkeypatch):
    source, index = localization_fixtures.material(tmp_path, monkeypatch)
    extra = source / 'annotations/unlisted.json'
    extra.write_text('{}')
    with pytest.raises(ValueError, match='All original region'):
        audit.audit_supervision(index, tmp_path / 'audit')
    extra.unlink()
    image = source / 'images/IMG000001.jpeg'
    replacement = tmp_path / 'copy.jpeg'
    replacement.write_bytes(image.read_bytes())
    image.unlink()
    image.symlink_to(replacement)
    with pytest.raises(ValueError, match='Symlink'):
        audit.audit_supervision(index, tmp_path / 'audit')
