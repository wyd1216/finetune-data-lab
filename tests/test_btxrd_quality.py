"""Synthetic source records exercise conservative pre-synthesis decisions."""
from copy import deepcopy
import hashlib
import json

import pytest

from finetune_data_lab.btxrd import COLUMNS
from finetune_data_lab.btxrd_quality import QUALITY_GATE_VERSION, evaluate_rows
from finetune_data_lab.quality import PIXEL_DIGEST_VERSION


def record(identifier='IMG000001.jpeg', pixel='a' * 64, **labels):
    original = dict.fromkeys(COLUMNS, '0')
    original.update(image_id=identifier, center='1', age='25', gender='F', frontal='1')
    original.update(labels)
    category = 'malignant' if original['malignant'] == '1' else 'benign' if original['benign'] == '1' else 'normal'
    return {
        'source_id': f'synthetic:{identifier}', 'image_id': identifier,
        'table_path': 'dataset.xlsx', 'table_sheet': 'sheet1', 'table_row': int(identifier[3:9]) + 1,
        'table_archive_member': 'BTXRD/dataset.xlsx', 'original_labels': original,
        'source_class': category, 'patient_id': None, 'source_group': 'synthetic:entire-dataset',
        'image': {'valid': True, 'archive_member': 'BTXRD/images/' + identifier,
                  'integrity': {'sha256': hashlib.sha256(identifier.encode()).hexdigest(),
                                'pixel_sha256': pixel, 'pixel_digest_version': PIXEL_DIGEST_VERSION}},
        'validation_status': 'source_structure_valid', 'validation_errors': [],
    }


def statuses(result):
    return {row['image_id']: row['source_quality']['status'] for row in result['decisions']}


def reasons(row):
    return {reason['code'] for reason in row['source_quality']['reasons']}


def test_consistent_duplicates_choose_lexicographic_representative_independent_of_order():
    first, second = record(), record('IMG000002.jpeg')
    second['original_labels'].update(center='3', age='60', gender='M')
    result = evaluate_rows([second, first])
    assert result == evaluate_rows([first, second])
    assert statuses(result) == {'IMG000001.jpeg': 'eligible', 'IMG000002.jpeg': 'duplicate'}
    assert result['report']['status_counts'] == {'eligible': 1, 'quarantined': 0, 'duplicate': 1}
    assert result['report']['duplicate_group_count'] == 1
    for row in result['decisions']:
        quality = row['source_quality']
        assert quality['gate_version'] == QUALITY_GATE_VERSION
        assert quality['representative_source_id'] == first['source_id']
        assert quality['reasons'] == []
        assert quality['duplicate_source_ids'] == [item['source_id'] for item in (first, second)
                                                   if item['source_id'] != row['source_id']]


def test_pixel_identical_conflicting_class_quarantines_every_member():
    first = record(tumor='1', benign='1')
    second = record('IMG000002.jpeg')
    result = evaluate_rows([second, first])
    assert set(statuses(result).values()) == {'quarantined'}
    assert result['report']['status_counts'] == {'eligible': 0, 'quarantined': 2, 'duplicate': 0}
    assert result['report']['duplicate_groups_with_conflicts'] == 1
    group = result['duplicate_groups'][0]
    assert set(group['conflicting_fields']) == {'tumor', 'benign'}
    assert group['representative_source_id'] is None
    assert group['members'][0]['table_row'] == 2
    assert group['members'][0]['original_labels'] == first['original_labels']
    for row in result['decisions']:
        assert 'pixel_class_conflict' in reasons(row)
        assert row['source_quality']['representative_source_id'] is None
        assert row['source_quality']['reasons'][0]['source_ids'] == [first['source_id'], second['source_id']]


@pytest.mark.parametrize('field', ['humerus', 'lower limb', 'lateral', 'osteochondroma'])
def test_other_supervision_field_conflict_excludes_all_duplicates(field):
    first = record(tumor='1', benign='1')
    second = record('IMG000002.jpeg', tumor='1', benign='1', **{field: '1'})
    result = evaluate_rows([first, second])
    assert set(statuses(result).values()) == {'quarantined'}
    assert field in result['duplicate_groups'][0]['conflicting_fields']
    assert all('pixel_annotation_conflict' in reasons(row) for row in result['decisions'])


def test_source_anatomy_issue_excludes_group_before_deduplication():
    first = record(humerus='1', **{'lower limb': '1'})
    second = record('IMG000002.jpeg', humerus='1', **{'lower limb': '1'})
    result = evaluate_rows([first, second])
    assert result['duplicate_groups'][0]['conflicting_fields'] == {}
    assert set(statuses(result).values()) == {'quarantined'}
    assert result['report']['reason_counts']['anatomy_region_conflict'] == 2
    assert all('anatomy_region_conflict' in reasons(row) for row in result['decisions'])


def test_pelvis_limb_ambiguity_is_distinct_conservative_reason():
    result = evaluate_rows([record(femur='1', pelvis='1')])
    row = result['decisions'][0]
    assert row['source_quality']['status'] == 'quarantined'
    assert reasons(row) == {'pelvis_limb_semantics_ambiguous'}
    assert result['report']['scope_counts'] == {'pelvis_limb_boundary': 1}
    assert 'acquisition-field' in row['source_quality']['reasons'][0]['details']['interpretation']


def test_structural_issue_on_one_member_propagates_without_losing_origin():
    first, second = record(), record('IMG000002.jpeg')
    second.update(validation_status='quarantined', validation_errors=['Region annotation dimensions mismatch'])
    result = evaluate_rows([first, second])
    assert set(statuses(result).values()) == {'quarantined'}
    for row in result['decisions']:
        issue = row['source_quality']['reasons'][0]
        assert issue['code'] == 'source_structure_invalid'
        assert issue['source_ids'] == [second['source_id']]
        assert issue['details']['validation_errors'] == ['Region annotation dimensions mismatch']


@pytest.mark.parametrize('bad_hash', [None, '', 'g' * 64, 'a' * 63, 'a' * 65, 123])
def test_invalid_or_missing_pixel_hash_cannot_be_deduplicated(bad_hash):
    first, second = record(pixel=bad_hash), record('IMG000002.jpeg', pixel=bad_hash)
    result = evaluate_rows([first, second])
    assert result['report']['status_counts'] == {'eligible': 0, 'quarantined': 2, 'duplicate': 0}
    assert result['duplicate_groups'] == []
    for row in result['decisions']:
        assert reasons(row) == {'pixel_digest_invalid'}
        assert row['source_quality']['pixel_group'] is None
        assert row['source_quality']['duplicate_source_ids'] == []


def test_unknown_pixel_algorithm_quarantines_without_grouping():
    value = record()
    value['image']['integrity']['pixel_digest_version'] = 'unverified-version'
    result = evaluate_rows([value, record('IMG000002.jpeg')])
    assert result['report']['status_counts'] == {'eligible': 1, 'quarantined': 1, 'duplicate': 0}
    assert result['duplicate_groups'] == []


def test_uppercase_valid_hash_is_canonicalized_for_grouping():
    result = evaluate_rows([record(pixel='A' * 64), record('IMG000002.jpeg')])
    assert result['report']['status_counts']['duplicate'] == 1
    assert result['duplicate_groups'][0]['pixel_group']['pixel_sha256'] == 'a' * 64


def test_distinct_pixels_same_labels_do_not_merge_or_infer_patients():
    result = evaluate_rows([record(), record('IMG000002.jpeg', pixel='b' * 64)])
    assert set(statuses(result).values()) == {'eligible'}
    assert result['duplicate_groups'] == []
    assert result['report']['patient_identity_inferred'] is False
    assert all(row['patient_id'] is None and row['source_group'] == 'synthetic:entire-dataset'
               for row in result['decisions'])


def test_conserves_rows_original_labels_and_input_bytes_with_disjoint_outcomes():
    records = [record(), record('IMG000002.jpeg'),
               record('IMG000003.jpeg', pixel='c' * 64, femur='1', pelvis='1')]
    before = json.dumps(records, sort_keys=True)
    result = evaluate_rows(records)
    assert json.dumps(records, sort_keys=True) == before
    assert len(result['decisions']) == len(records) == sum(result['report']['status_counts'].values())
    assert result['report']['class_counts_by_status'] == {
        'eligible': {'normal': 1}, 'quarantined': {'normal': 1}, 'duplicate': {'normal': 1}}
    originals = {row['source_id']: row for row in records}
    for row in result['decisions']:
        original = {key: value for key, value in row.items() if key != 'source_quality'}
        assert original == originals[row['source_id']]
    result['decisions'][0]['original_labels']['benign'] = '1'
    assert json.dumps(records, sort_keys=True) == before  # deep copy, not shared references


@pytest.mark.parametrize('changes,code', [
    ({'tumor': '1', 'benign': '1', 'osteosarcoma': '1'}, 'benign_malignant_subtype_conflict'),
    ({'tumor': '1', 'malignant': '1', 'other bt': '1'}, 'malignant_benign_subtype_conflict'),
    ({'tumor': '0', 'benign': '1'}, 'annotation_class_invalid'),
    ({'frontal': '0'}, 'annotation_class_invalid'),
    ({'tumor': 'maybe'}, 'annotation_schema_invalid'),
])
def test_invalid_source_annotation_rules_are_fail_closed(changes, code):
    result = evaluate_rows([record(**changes)])
    row = result['decisions'][0]
    assert row['source_quality']['status'] == 'quarantined'
    assert code in reasons(row)


def test_duplicate_source_identifiers_are_quarantined_not_silently_coalesced():
    value = record()
    result = evaluate_rows([value, deepcopy(value)])
    assert len(result['decisions']) == 2
    assert result['report']['status_counts'] == {'eligible': 0, 'quarantined': 2, 'duplicate': 0}
    assert all('source_identity_invalid' in reasons(row) for row in result['decisions'])


def test_malformed_annotation_object_is_quarantined_with_its_pixel_group():
    first, second = record(), record('IMG000002.jpeg')
    second['original_labels'] = ['not', 'an', 'annotation', 'mapping']
    result = evaluate_rows([first, second])
    assert result['report']['status_counts'] == {'eligible': 0, 'quarantined': 2, 'duplicate': 0}
    assert all('annotation_schema_invalid' in reasons(row) for row in result['decisions'])


def test_image_identity_mismatch_is_quarantined_with_pixel_group():
    first, second = record(), record('IMG000002.jpeg')
    second['original_labels']['image_id'] = 'IMG000003.jpeg'
    result = evaluate_rows([first, second])
    assert result['report']['status_counts'] == {'eligible': 0, 'quarantined': 2, 'duplicate': 0}
    assert all('image_identity_conflict' in reasons(row) for row in result['decisions'])


def test_empty_cohort_has_complete_zero_report():
    result = evaluate_rows([])
    assert result['decisions'] == result['duplicate_groups'] == []
    assert result['report']['status_counts'] == {'eligible': 0, 'quarantined': 0, 'duplicate': 0}
    assert result['report']['total_rows'] == 0
