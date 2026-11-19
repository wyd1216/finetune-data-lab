"""Synthetic coordinate fixtures; geometric acceptance is not medical truth."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pytest

import test_btxrd as fixtures
import test_btxrd_corpus as prepared
import test_btxrd_curation as curated
from finetune_data_lab import btxrd, localization
from finetune_data_lab.export import verify_export


def material(tmp_path, monkeypatch, *, ambiguous=False, duplicate=False, quarantined_annotation=False, bad_image=None):
    rows = [fixtures.row(1, 'benign'), fixtures.row(2, 'malignant'), fixtures.row(3, 'normal')]
    for row in rows:
        row['lower limb'] = '1'
    if quarantined_annotation:
        rows[0]['lower limb'] = '0'  # explicit femur/region conflict; do not admit
        rows[0]['upper limb'] = '1'
    if duplicate:
        rows.append(dict(rows[0], image_id='IMG000004.jpeg'))
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(btxrd.TABLE_MEMBER, fixtures.workbook(rows))
        for i, row in enumerate(rows):
            payload = fixtures.image((20+(0 if duplicate and i == 3 else i)*35, 50, 80))
            if i == 0 and bad_image:
                if bad_image == 'PNG':
                    from PIL import Image
                    buffer = io.BytesIO()
                    Image.new('RGB', (12,10), (20,50,80)).save(buffer, format='PNG')
                    payload = buffer.getvalue()
                else:
                    payload = b'clearly synthetic undecodable image'
            archive.writestr('BTXRD/images/' + row['image_id'], payload)
            if row['tumor'] == '1':
                label = next(field for field in btxrd.DIAGNOSES if row[field] == '1')
                shapes = [{'label':label, 'shape_type':'rectangle', 'group_id':None, 'flags':{},
                           'points':[[1,1],[9,8]]},
                          {'label':label, 'shape_type':'polygon', 'group_id':None, 'flags':{},
                           'points':[[2,2],[8,2],[4,7]]}]
                if ambiguous and i == 0:
                    shapes += [dict(shapes[0])]
                annotation = {'imagePath':row['image_id'], 'imageWidth':12, 'imageHeight':10,
                              'imageData':None, 'shapes':shapes}
                archive.writestr('BTXRD/Annotations/' + Path(row['image_id']).stem + '.json', json.dumps(annotation))
    raw = stream.getvalue()
    path = tmp_path / 'source.zip'
    path.write_bytes(raw)
    monkeypatch.setattr(btxrd, '_PIN', btxrd._ReleasePin(len(raw), hashlib.md5(raw).hexdigest()))
    monkeypatch.setattr(prepared.corpus, 'EXPECTED_ROWS', len(rows))
    source = tmp_path / 'source' / 'original-v1'
    prepared.corpus.prepare_corpus(path, source)
    index = tmp_path / 'curated' / 'quality-v1'
    curated.curation.curate_corpus(source, index)
    return source, index


def rehash(package):
    path = package / 'manifest.json'
    value = json.loads(path.read_text())
    for name in value['artifacts']:
        value['artifacts'][name] = hashlib.sha256((package/name).read_bytes()).hexdigest()
    path.write_text(json.dumps(value))


def test_full_build_rederives_original_geometry_and_keeps_diagnosis_off_training_inputs(tmp_path, monkeypatch):
    source, index = material(tmp_path, monkeypatch)
    old = {path:path.read_bytes() for parent in (source,index) for path in parent.rglob('*') if path.is_file()}
    # No networking or inference is involved in this deterministic source recipe.
    import socket
    import finetune_data_lab.pipeline as pipeline
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *a,**k:pytest.fail('unexpected DNS'))
    monkeypatch.setattr(pipeline, 'make_runner', lambda *a,**k:pytest.fail('unexpected model runner'))
    result = localization.build_localization_dataset(index, tmp_path/'run', target=2)
    package = tmp_path/'run/dataset'
    assert result['status'] == 'complete' and result['accepted_count'] == 2
    assert verify_export(package)['schema_version'] == 6
    assert result['model_calls'] == result['network_requests'] == 0
    accepted = [json.loads(line) for line in (package/'accepted.jsonl').read_text().splitlines()]
    for sample in accepted:
        assert sample['qa']['question'] == localization.QUESTION
        assert json.loads(sample['qa']['answer']) == [83,100,750,800]
        assert 'judgment' not in sample
        assert sample['supervision']['kind'] == 'source_localization'
        assert 'osteosarcoma' not in sample['qa']['question'] + sample['qa']['answer']
    assert (package/'trl/validation.jsonl').read_bytes() == b''
    assert (package/'trl/test.jsonl').read_bytes() == b''
    assert all(path.read_bytes() == raw for path,raw in old.items())
    assert len((package/'localization_quality.jsonl').read_text().splitlines()) == 3


def test_completed_resume_reuses_samples_without_rewriting_or_new_inference(tmp_path, monkeypatch):
    _, index = material(tmp_path, monkeypatch)
    root = tmp_path/'run'
    first = localization.build_localization_dataset(index, root, target=2)
    before = {p:(p.read_bytes(),p.stat().st_mtime_ns) for p in root.rglob('*') if p.is_file() and p.name != '.run.lock'}
    assert localization.build_localization_dataset(index, root, target=2, resume=True) == first
    assert before == {p:(p.read_bytes(),p.stat().st_mtime_ns) for p in before}
    with pytest.raises(ValueError, match='Resume requires'):
        localization.build_localization_dataset(index, root, target=1, resume=True)


def test_ambiguous_multiple_shapes_are_quarantined_and_result_reports_shortfall(tmp_path, monkeypatch):
    _, index = material(tmp_path, monkeypatch, ambiguous=True)
    result = localization.build_localization_dataset(index, tmp_path/'run', target=10)
    assert result['status'] == 'partial' and result['accepted_count'] == 1
    report = json.loads((tmp_path/'run/dataset/report.json').read_text())['metadata']
    assert report['shortfall'] == 9
    assert report['source_coverage']['localization_eligible'] == 1
    assert report['source_coverage']['rejection_reasons']


def test_duplicate_pixel_aliases_are_all_audited_but_group_is_excluded_from_pilot(tmp_path, monkeypatch):
    _, index = material(tmp_path, monkeypatch, duplicate=True)
    result = localization.build_localization_dataset(index, tmp_path/'run', target=10)
    assert result['accepted_count'] == 1
    decisions = {r['image_id']:r for r in (json.loads(line) for line in
        (tmp_path/'run/localization_quality.jsonl').read_text().splitlines())}
    assert decisions['IMG000001.jpeg']['reasons'] == ['duplicate_geometry_group_excluded_pilot']
    assert decisions['IMG000001.jpeg']['geometry_audit']['all_source_shapes_checked']
    assert decisions['IMG000004.jpeg']['geometry_audit']['all_source_shapes_checked']
    assert not decisions['IMG000001.jpeg']['selected'] and not decisions['IMG000004.jpeg']['selected']


def test_completed_resume_detects_old_aliased_annotation_byte_change(tmp_path, monkeypatch):
    source, index = material(tmp_path, monkeypatch, duplicate=True)
    localization.build_localization_dataset(index, tmp_path/'run', target=1)
    (source/'annotations/IMG000004.json').write_bytes(b'changed original alias')
    with pytest.raises(ValueError, match='Original region bytes changed'):
        localization.build_localization_dataset(index, tmp_path/'run', target=1, resume=True)


def test_quarantined_original_annotation_is_also_audited_without_becoming_eligible(tmp_path, monkeypatch):
    _, index = material(tmp_path, monkeypatch, quarantined_annotation=True)
    result = localization.build_localization_dataset(index, tmp_path/'run', target=10)
    assert result['accepted_count'] == 1
    decisions = {r['image_id']:r for r in (json.loads(line) for line in
        (tmp_path/'run/localization_quality.jsonl').read_text().splitlines())}
    assert decisions['IMG000001.jpeg']['quality_status'] == 'quarantined'
    assert decisions['IMG000001.jpeg']['geometry_audit']['all_source_shapes_checked']
    assert not decisions['IMG000001.jpeg']['selected']


@pytest.mark.parametrize('bad_image', ['PNG','undecodable'])
def test_unusable_original_image_preserves_per_shape_audit_and_never_admits(tmp_path, monkeypatch, bad_image):
    _, index = material(tmp_path, monkeypatch, bad_image=bad_image)
    result = localization.build_localization_dataset(index, tmp_path/'run', target=10)
    assert result['accepted_count'] == 1
    decision = next(json.loads(line) for line in (tmp_path/'run/localization_quality.jsonl').read_text().splitlines()
                    if json.loads(line)['image_id'] == 'IMG000001.jpeg')
    audit = decision['geometry_audit']
    assert audit['all_source_shapes_checked'] and audit['shape_count'] == 2
    assert audit['image_binding_error']
    assert not audit['source_geometry_valid'] and not decision['selected']


@pytest.mark.parametrize('location', ['sample','audit','sample_float'])
def test_json_type_changes_cannot_hide_behind_python_false_equals_zero(tmp_path, monkeypatch, location):
    _, index = material(tmp_path, monkeypatch)
    localization.build_localization_dataset(index, tmp_path/'run', target=1)
    package = tmp_path/'run/dataset'
    path = package/('audit.jsonl' if location == 'audit' else 'accepted.jsonl')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    receipt = rows[0]['supervision']['geometry_receipt']
    assert receipt['shape_indices']['rectangle'] == 0
    if location == 'sample_float':
        receipt['normalized_bbox'][0] = float(receipt['normalized_bbox'][0])
    else:
        receipt['shape_indices']['rectangle'] = False
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    rehash(package)
    with pytest.raises(ValueError, match='receipt differs|audit differs'):
        verify_export(package)


def test_clearing_duplicate_receipt_cannot_override_immutable_original_pixel_group(tmp_path, monkeypatch):
    source, index = material(tmp_path, monkeypatch, duplicate=True)
    localization.build_localization_dataset(index, tmp_path/'run', target=1)
    from finetune_data_lab.curated_source import load_btxrd_quality_index
    from finetune_data_lab.localization_export import export_localization
    rows = [json.loads(line) for line in (index/'records.jsonl').read_text().splitlines()]
    checked = localization._audit_source_regions(rows, source)
    records, _ = load_btxrd_quality_index(index)
    record = next(r for r in records if r.metadata['source_quality']['duplicate_source_ids'])
    record.split = 'train'
    record.metadata['source_quality']['duplicate_source_ids'] = []  # forged eligibility receipt
    check = checked[record.source_id]
    record.metadata['image_integrity'] = [check['info']]
    record.metadata['localization_annotation'] = {'path':f"annotations/{check['sha256']}.json",
        'sha256':check['sha256'], 'original_image_id':record.metadata['original_labels']['image_id'],
        'literal_source_labels':localization.literal_labels(record),'image_identity':check['identity']}
    sample = localization.make_sample(record, check['receipt'], check['sha256'])
    metadata = json.loads((tmp_path/'run/dataset/report.json').read_text())['metadata']
    with pytest.raises(ValueError, match='every original duplicate-image group'):
        export_localization([sample], [record], tmp_path/'forged', metadata,
            {check['sha256']:check['raw']}, source=source, quality_decisions=rows)


@pytest.mark.parametrize('mutation', ['answer','receipt','annotation','source_label','image_identity'])
def test_rehashing_cannot_bypass_original_geometry_pairing(tmp_path, monkeypatch, mutation):
    _, index = material(tmp_path, monkeypatch)
    root = tmp_path/'run'
    localization.build_localization_dataset(index, root, target=1)
    package = root/'dataset'
    samples = [json.loads(line) for line in (package/'accepted.jsonl').read_text().splitlines()]
    sources = [json.loads(line) for line in (package/'sources.jsonl').read_text().splitlines()]
    if mutation == 'answer':
        samples[0]['qa']['answer'] = '[0,0,1000,1000]'
    elif mutation == 'receipt':
        samples[0]['supervision']['geometry_receipt']['normalized_bbox'] = [0,0,1000,1000]
    elif mutation == 'annotation':
        path = package/sources[0]['metadata']['localization_annotation']['path']
        value = json.loads(path.read_text())
        value['shapes'][0]['points'][0] = [0,0]
        path.write_text(json.dumps(value))
    elif mutation == 'source_label':
        sources[0]['metadata']['original_labels']['age'] = '99'
    else:
        sources[0]['metadata']['localization_annotation']['image_identity']['image_path'] = 'different.jpeg'
    (package/'accepted.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in samples))
    (package/'sources.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in sources))
    rehash(package)
    with pytest.raises(ValueError):
        verify_export(package)


def test_benchmark_identity_blocks_whole_original_dataset_group(tmp_path, monkeypatch):
    source, index = material(tmp_path, monkeypatch)
    from finetune_data_lab.quality import inspect_image
    identity = inspect_image(source/'images/IMG000003.jpeg')  # normal image, not selected for localization
    benchmark = tmp_path/'benchmark.json'
    benchmark.write_text(json.dumps({'images':[identity]}))
    result = localization.build_localization_dataset(index, tmp_path/'run', target=1, benchmark_manifest=benchmark)
    assert result['accepted_count'] == 0 and result['status'] == 'partial'


def test_nonoverlapping_benchmark_resolves_portable_images_from_package_not_cwd(tmp_path, monkeypatch):
    _, index = material(tmp_path, monkeypatch)
    from finetune_data_lab.quality import inspect_image
    external = tmp_path/'independent_reference.jpeg'
    external.write_bytes(fixtures.image((220,150,200)))
    benchmark = tmp_path/'benchmark.json'
    benchmark.write_text(json.dumps({'images':[inspect_image(external)]}))
    # A nonempty accepted split and configured exclusion exercise the portable
    # path branch that an empty benchmark-blocked package cannot cover.
    result = localization.build_localization_dataset(index, tmp_path/'run', target=2, benchmark_manifest=benchmark)
    assert result['status'] == 'complete' and result['accepted_count'] == 2
    assert verify_export(tmp_path/'run/dataset')['geometry_rederived']


@pytest.mark.parametrize('placement', ['source','source_child','index','ancestor'])
def test_build_does_not_write_into_frozen_source_or_quality_index(tmp_path, monkeypatch, placement):
    source, index = material(tmp_path, monkeypatch)
    root = {'source':source,'source_child':source/'run','index':index,'ancestor':tmp_path}[placement]
    with pytest.raises(ValueError, match='immutable source corpus'):
        localization.build_localization_dataset(index, root, target=1)
    assert not (root/'.run.lock').exists()
