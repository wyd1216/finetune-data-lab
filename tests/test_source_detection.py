"""Source-reference protocol tests use synthetic evidence only."""
import copy
import importlib.util
import json
from pathlib import Path
import builtins

import pytest

from finetune_data_lab import source_detection as detection


def record(positive=False):
    flags = {field: '0' for field in detection.PRESENCE_FIELDS}
    if positive:
        flags.update(tumor='1', benign='1', osteochondroma='1')
    meta = {key: 'd'*64 for key in ('table_sha256', 'source_corpus_manifest_sha256',
        'source_annotations_sha256', 'source_quality_index_manifest_sha256',
        'source_quality_report_sha256', 'source_quality_decisions_sha256')}
    meta.update(original_labels=flags, table_row=2, annotation_class='benign' if positive else 'normal',
        region_annotation={'sha256': 'a'*64} if positive else {},
        source_quality={'status': 'eligible', 'duplicate_source_ids': [],
                        'pixel_group': {'pixel_sha256': 'b'*64}})
    return {'id': 'btxrd-fixture', 'source': 'btxrd', 'source_id': 'source-fixture',
        'group_id': detection.GROUP_ID, 'patient_id': None, 'split': 'train',
        'images': [{'path': '/synthetic/original.jpeg', 'sha256': 'c'*64}], 'metadata': meta}


def parent(value):
    receipt = {'normalized_bbox': [1, 2, 300, 400], 'original_size': [120, 80]}
    return {'id': 'parent-fixture', 'evidence_id': value['id'], 'split': 'train', 'images': copy.deepcopy(value['images']),
        'qa': {'question': 'original localization question', 'answer': '[1,2,300,400]'},
        'supervision': {'kind': 'source_localization', 'geometry_receipt': receipt,
            'geometry_receipt_sha256': detection._digest(receipt), 'annotation_sha256': 'a'*64}}


def test_same_question_two_states_deterministic_path_independent_and_no_diagnosis_input():
    positive, negative = record(True), record()
    first = detection.make_detection_sample(positive, 'present', parent_sample=parent(positive), positive_manifest_sha256='e'*64)
    second = detection.make_detection_sample(negative, 'absent')
    assert first['qa']['question'] == second['qa']['question'] == detection.QUESTION
    assert json.loads(first['qa']['answer']) == {'state': 'localized', 'bbox': [1, 2, 300, 400]}
    assert second['qa']['answer'] == '{"state":"no_target"}'
    assert first['supervision']['reference_state'] == 'present' and second['supervision']['reference_state'] == 'absent'
    assert first['supervision']['parent_sample_id'] == 'parent-fixture'
    assert first['supervision']['positive_manifest_sha256'] == 'e'*64
    assert not {'geometry_receipt', 'annotation_sha256', 'parent_sample_id'} & second['supervision'].keys()
    assert 'osteochondroma' not in first['qa']['question'] + first['qa']['answer']
    negative['images'][0]['path'] = '/portable/images/IMG1.jpeg'
    assert detection.make_detection_sample(negative, 'absent')['id'] == second['id']


@pytest.mark.parametrize('answer', ['null', '[]', '{}', '{"state":"unknown"}', '{"state":"no_target","bbox":null}',
    '{"state":"localized","bbox":null}', '{"state":"localized","bbox":[]}',
    '{"state":"localized","bbox":[true,0,5,6]}', '{"state":"localized","bbox":[0,0,0,1]}',
    '{"state":"localized","bbox":[0,0,1001,2]}', '{"state":"localized","bbox":[0.0,0,5,6]}',
    '{"state":"localized","bbox":[0,0,NaN,6]}', '{"state":"no_target","state":"no_target"}',
    '{"state":"abstain"}', ' {"state":"no_target"}'])
def test_strict_training_parser_rejects_ambiguous_null_coercions_and_noncanonical(answer):
    with pytest.raises(ValueError):
        detection.parse_detection_answer(answer)


def test_inference_allows_formatting_but_preserves_semantic_validation():
    assert detection.parse_detection_answer(' {"bbox": [0, 1, 999, 1000], "state": "localized"}\n',
        require_canonical=False) == {'state': 'localized', 'bbox': [0, 1, 999, 1000]}
    assert detection.parse_detection_answer('{"state":"abstain"}', allow_abstain=True) == {'state': 'abstain'}
    for answer in ('{"state":"no_target","bbox":[]}', '{"state":"localized","bbox":[0,0,false,1]}'):
        with pytest.raises(ValueError):
            detection.parse_detection_answer(answer, allow_abstain=True, require_canonical=False)


@pytest.mark.parametrize('mutation', ['tumor', 'missing_flags', 'region', 'quarantine', 'alias', 'patient', 'split'])
def test_uncertain_conflicting_and_unsupported_normals_never_create_negative(mutation):
    value = record()
    if mutation == 'tumor':
        value['metadata']['original_labels']['tumor'] = '1'
    elif mutation == 'missing_flags':
        del value['metadata']['original_labels']['osteosarcoma']
    elif mutation == 'region':
        value['metadata']['region_annotation'] = {'sha256': 'a'*64}
    elif mutation == 'quarantine':
        value['metadata']['source_quality']['status'] = 'quarantined'
    elif mutation == 'alias':
        value['metadata']['source_quality']['duplicate_source_ids'] = ['another-source']
    elif mutation == 'patient':
        value['patient_id'] = 'invented'
    else:
        value['split'] = 'test'
    with pytest.raises(ValueError):
        detection.make_detection_sample(value, 'absent')


@pytest.mark.parametrize('state', ['unknown', 'unresolved', 'abstain', 'no_target', 'localized', None])
def test_nonreference_states_cannot_be_coerced_to_training_label(state):
    with pytest.raises(ValueError):
        detection.make_detection_sample(record(), state)


@pytest.mark.parametrize('mutation', ['parent_image', 'parent_answer', 'receipt', 'manifest'])
def test_positive_requires_unchanged_parent_reference(mutation):
    value = record(True)
    original = parent(value)
    manifest = 'e'*64
    if mutation == 'parent_image':
        original['images'][0]['sha256'] = 'f'*64
    elif mutation == 'parent_answer':
        original['qa']['answer'] = '[0,0,1000,1000]'
    elif mutation == 'receipt':
        original['supervision']['geometry_receipt']['normalized_bbox'] = [0, 0, 1000, 1000]
    else:
        manifest = None
    with pytest.raises(ValueError):
        detection.make_detection_sample(value, 'present', parent_sample=original, positive_manifest_sha256=manifest)


def test_contract_can_be_loaded_without_project_models_or_third_party_packages(monkeypatch):
    path = Path(detection.__file__)
    original = builtins.__import__
    def restricted(name, *args, **kwargs):
        if name.startswith(('finetune_data_lab', 'pydantic', 'PIL')) or name == 'models':
            pytest.fail('source detection contract imported project models or third-party package')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', restricted)
    spec = importlib.util.spec_from_file_location('isolated_source_detection', path)
    isolated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(isolated)
    assert isolated.contract() == detection.contract()
    assert isolated.parse_detection_answer('{"state":"no_target"}') == {'state': 'no_target'}


def test_normal_selector_uses_complete_pixel_groups_even_if_alias_receipt_is_cleared():
    def raw(source_id, pixel):
        return {'source_id': source_id, 'source_class': 'normal', 'region_annotation': None,
            'original_labels': {field: '0' for field in detection.PRESENCE_FIELDS},
            'image': {'valid': True, 'integrity': {'format': 'JPEG', 'pixel_sha256': pixel}},
            'source_quality': {'status': 'eligible', 'duplicate_source_ids': []}}
    representative = raw('normal-alias-representative', 'b'*64)
    alias = raw('normal-alias', 'b'*64)
    alias['source_quality']['status'] = 'duplicate'
    singleton = raw('normal-singleton', 'c'*64)
    contradictory = raw('normal-with-region', 'd'*64)
    contradictory['region_annotation'] = {'sha256': 'e'*64}
    cohort = [representative, alias, singleton, contradictory]
    assert detection.select_negative_source_ids(cohort, 100, 42) == ['normal-singleton']
    assert detection.select_negative_source_ids(list(reversed(cohort)), 100, 42) == ['normal-singleton']
