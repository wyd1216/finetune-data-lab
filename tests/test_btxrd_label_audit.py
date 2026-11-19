import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('audit_btxrd_labels', Path(__file__).parents[1] / 'scripts/audit_btxrd_labels.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def record(**overrides):
    labels = dict.fromkeys(('humerus', 'femur', 'hip bone', 'hip-joint', 'upper limb', 'lower limb', 'pelvis',
                            'tumor', 'benign', 'malignant', 'osteosarcoma', 'other mt'), '0')
    labels.update(overrides)
    return {'source_id': 'synthetic:one', 'image_id': 'IMG000001.jpeg', 'source_class': 'malignant',
            'original_labels': labels, 'table_path': 'dataset.xlsx', 'table_sheet': 'sheet1',
            'table_row': 2, 'table_archive_member': 'BTXRD/dataset.xlsx',
            'image': {'archive_member': 'BTXRD/images/IMG000001.jpeg', 'integrity': {'sha256': 'a' * 64}}}


def test_anatomy_requires_missing_expected_and_present_conflicting_region():
    assert audit.audit_row(record(humerus='1')) == []
    assert audit.audit_row(record(humerus='1', **{'upper limb': '1'})) == []
    assert audit.audit_row(record(humerus='1', **{'upper limb': '1', 'lower limb': '1'})) == []
    issues = audit.audit_row(record(humerus='1', **{'upper limb': '0', 'lower limb': '1'}))
    assert len(issues) == 1
    assert issues[0]['active_anatomy'] == ['humerus']
    assert issues[0]['scope'] == 'upper_lower_limb'
    assert issues[0]['original_rule_fields'] == {'humerus': '1', 'upper limb': '0', 'lower limb': '1', 'pelvis': '0'}


def test_hip_joint_skipped_and_boundary_semantics_explicit():
    assert audit.audit_row(record(**{'hip-joint': '1', 'upper limb': '1'})) == []
    issue = audit.audit_row(record(femur='1', pelvis='1'))[0]
    assert issue['scope'] == 'pelvis_limb_boundary'
    assert 'acquisition-field' in issue['interpretation']
    assert audit.audit_row(record(femur='1', **{'hip bone': '1', 'lower limb': '1', 'pelvis': '1'})) == []


def test_subtype_uses_original_class_values_without_relabeling():
    value = record(tumor='1', benign='1', osteosarcoma='1')
    value['source_class'] = 'malignant'  # Derived metadata cannot override native fields.
    before = json.dumps(value, sort_keys=True)
    issue = audit.audit_row(value)[0]
    assert issue['rule_id'] == 'benign_malignant_subtype'
    assert json.dumps(value, sort_keys=True) == before
    assert audit.audit_row(record(tumor='1', malignant='1', osteosarcoma='1')) == []
    assert audit.audit_row(record(tumor='1', malignant='1', **{'other mt': '1'})) == []


def corpus(tmp_path):
    path = tmp_path / 'corpus'
    path.mkdir()
    rows = [record(humerus='1', **{'lower limb': '1'})]
    (path / 'source_annotations.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    (path / 'dataset.xlsx').write_bytes(b'synthetic immutable workbook bytes')
    files = [{'path': name, 'bytes': (path / name).stat().st_size,
              'sha256': hashlib.sha256((path / name).read_bytes()).hexdigest()}
             for name in ('source_annotations.jsonl', 'dataset.xlsx')]
    (path / 'source_manifest.json').write_text(json.dumps({'files': files, 'source_archive': {'sha256': 'b' * 64}}))
    return path


def test_report_preserves_provenance_and_never_mutates_or_overwrites(tmp_path):
    source = corpus(tmp_path)
    before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in source.iterdir()}
    output = tmp_path / 'audit'
    report = audit.audit_corpus(source, output)
    assert report['flagged_rows'] == 1
    assert report['flagged_rows_by_rule'] == {'anatomy_region': 1, 'benign_malignant_subtype': 0}
    assert report['expert_truth_validated'] is False and report['original_values_modified'] is False
    issue = json.loads((output / 'issues.jsonl').read_text())
    assert issue['evidence_locator']['table_row'] == 2
    assert issue['evidence_locator']['image_sha256'] == 'a' * 64
    assert issue['original_labels']['humerus'] == '1'
    assert before == {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in source.iterdir()}
    with pytest.raises(FileExistsError):
        audit.audit_corpus(source, output)


def test_changed_corpus_fails_checksum_before_audit_publication(tmp_path):
    source = corpus(tmp_path)
    (source / 'source_annotations.jsonl').write_text('tampered')
    output = tmp_path / 'audit'
    with pytest.raises(ValueError, match='published file checksum'):
        audit.audit_corpus(source, output)
    assert not output.exists()


def test_audit_cannot_write_inside_the_immutable_corpus(tmp_path):
    source = corpus(tmp_path)
    with pytest.raises(ValueError, match='outside the immutable'):
        audit.audit_corpus(source, source / 'new-audit')
    assert not (source / 'new-audit').exists()
