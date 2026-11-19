"""Mixed source detection uses existing labels, with no model or networking."""
import json
import socket

import pytest

import test_btxrd_curation as curated
import test_localization_pipeline as localization_fixtures
import test_supervision_audit as audit_fixtures
from finetune_data_lab import detection_pipeline, localization, supervision_audit


def material(tmp_path, monkeypatch):
    source, index = localization_fixtures.material(tmp_path, monkeypatch)
    parent_run = tmp_path / 'positive-parent'
    localization.build_localization_dataset(index, parent_run, target=2)
    audit = tmp_path / 'absence-audit'
    supervision_audit.audit_supervision(index, audit)
    return source, index, parent_run / 'dataset', audit


def test_builds_mixed_training_only_fixed_question_original_sources_and_recovers_without_writes(tmp_path, monkeypatch):
    source, index, positive, audit = material(tmp_path, monkeypatch)
    import finetune_data_lab.pipeline as pipeline
    def forbidden(*a, **k):
        pytest.fail('deterministic recipe attempted network or inference')
    monkeypatch.setattr(socket, 'getaddrinfo', forbidden)
    monkeypatch.setattr(pipeline, 'make_runner', forbidden)
    original = audit_fixtures.snapshot(source, index, positive, audit)
    run = tmp_path / 'mixed-run'
    result = detection_pipeline.build_detection_dataset(positive, index, run, absence_audit=audit,
                                                       positive_target=1, negative_target=1)
    assert result['status'] == 'complete' and result['accepted_count'] == 2
    assert result['positive_count'] == result['negative_count'] == 1
    assert result['model_calls'] == result['network_requests'] == 0
    samples = curated.read_rows(run / 'dataset/accepted.jsonl')
    assert {s['split'] for s in samples} == {'train'}
    assert len({s['qa']['question'] for s in samples}) == 1
    assert {s['supervision']['reference_state'] for s in samples} == {'present', 'absent'}
    assert {json.loads(s['qa']['answer'])['state'] for s in samples} == {'localized', 'no_target'}
    assert (run / 'dataset/trl/validation.jsonl').read_bytes() == b''
    assert (run / 'dataset/trl/test.jsonl').read_bytes() == b''
    assert len(list((run / 'dataset').rglob('*.jpeg'))) == 3  # complete two-image parent plus one normal
    # This synthetic request selects one of two parent positives. Production
    # selects the entire ten-image parent, so it stores exactly twenty JPEGs.
    assert audit_fixtures.snapshot(source, index, positive, audit) == original
    before = audit_fixtures.snapshot(run)
    again = detection_pipeline.build_detection_dataset(positive, index, run, absence_audit=audit,
        positive_target=1, negative_target=1, resume=True)
    assert again == result
    assert audit_fixtures.snapshot(run) == before
    with pytest.raises(ValueError, match='identical'):
        detection_pipeline.build_detection_dataset(positive, index, run, absence_audit=audit,
            positive_target=2, negative_target=1, resume=True)


def test_shortfall_does_not_relabel_or_duplicate_to_reach_requested_size(tmp_path, monkeypatch):
    _, index, positive, audit = material(tmp_path, monkeypatch)
    run = tmp_path / 'partial'
    result = detection_pipeline.build_detection_dataset(positive, index, run, absence_audit=audit,
                                                       positive_target=3, negative_target=3)
    assert result['status'] == 'partial' and result['accepted_count'] == 3
    assert result['positive_count'] == 2 and result['negative_count'] == 1
    metadata = json.loads((run / 'dataset/report.json').read_text())['metadata']
    assert metadata['shortfall'] == 3 and metadata['positive_shortfall'] == 1 and metadata['negative_shortfall'] == 2
    assert metadata['patient_count'] is metadata['exam_count'] is None
    assert metadata['abstention_training_references'] == 0


@pytest.mark.parametrize('row_number', [0, 2])
def test_full_source_benchmark_conflict_blocks_old_positives_and_unselected_normals(tmp_path, monkeypatch, row_number):
    _, index, positive, audit = material(tmp_path, monkeypatch)
    row = curated.read_rows(index / 'records.jsonl')[row_number]
    info = row['image']['integrity']
    benchmark = tmp_path / 'benchmark.json'
    benchmark.write_text(json.dumps({'images': [{key: info[key] for key in ('sha256', 'pixel_sha256')}]}))
    run = tmp_path / 'blocked'
    with pytest.raises(ValueError, match='entire BTXRD source group'):
        detection_pipeline.build_detection_dataset(positive, index, run, absence_audit=audit,
            positive_target=1, negative_target=0, benchmark_manifest=benchmark)
    assert not (run / 'dataset').exists()


def test_normal_region_or_missing_positive_annotation_never_invents_training_reference(tmp_path, monkeypatch):
    source, index = audit_fixtures.special_material(tmp_path, monkeypatch, normal_region=True)
    parent_run = tmp_path / 'parent'
    localization.build_localization_dataset(index, parent_run, target=1)
    audit = tmp_path / 'audit'
    supervision_audit.audit_supervision(index, audit)
    result = detection_pipeline.build_detection_dataset(parent_run / 'dataset', index, tmp_path / 'run',
        absence_audit=audit, positive_target=1, negative_target=1)
    # This synthetic parent has no supported rectangle/polygon, so neither
    # missing geometry nor a normal carrying a region becomes another label.
    assert result['accepted_count'] == 0 and result['status'] == 'partial'


def test_changed_audit_or_result_receipt_is_not_repaired_silently(tmp_path, monkeypatch):
    _, index, positive, audit = material(tmp_path, monkeypatch)
    run = tmp_path / 'run'
    detection_pipeline.build_detection_dataset(positive, index, run, absence_audit=audit,
                                              positive_target=1, negative_target=1)
    result_path = run / 'result.json'
    saved = result_path.read_bytes()
    modified = json.loads(saved)
    modified['accepted_count'] = 200
    result_path.write_text(json.dumps(modified))
    before = audit_fixtures.snapshot(run)
    with pytest.raises(ValueError, match='result receipt differs'):
        detection_pipeline.build_detection_dataset(positive, index, run, absence_audit=audit,
            positive_target=1, negative_target=1, resume=True)
    assert audit_fixtures.snapshot(run) == before
    result_path.write_bytes(saved)
    decisions = audit / 'absence_candidates.jsonl'
    decisions.write_bytes(decisions.read_bytes() + b' ')
    with pytest.raises(ValueError, match='checksum'):
        detection_pipeline.build_detection_dataset(positive, index, run, absence_audit=audit,
            positive_target=1, negative_target=1, resume=True)


@pytest.mark.parametrize('mutation', ['deleted', 'changed'])
def test_completed_resume_rejects_missing_or_changed_source_receipt_without_rewriting(tmp_path, monkeypatch, mutation):
    _, index, positive, audit = material(tmp_path, monkeypatch)
    run = tmp_path / 'run'
    detection_pipeline.build_detection_dataset(positive, index, run, absence_audit=audit,
                                              positive_target=1, negative_target=1)
    path = run / 'source_verification.json'
    if mutation == 'deleted':
        path.unlink()
    else:
        value = json.loads(path.read_text())
        value['original_records'] = 999
        path.write_text(json.dumps(value))
    before = audit_fixtures.snapshot(run)
    with pytest.raises(ValueError, match='source verification receipt differs'):
        detection_pipeline.build_detection_dataset(positive, index, run, absence_audit=audit,
            positive_target=1, negative_target=1, resume=True)
    assert audit_fixtures.snapshot(run) == before


def test_output_overlap_symlink_and_invalid_budget_are_rejected_before_mutation(tmp_path, monkeypatch):
    source, index, positive, audit = material(tmp_path, monkeypatch)
    before = audit_fixtures.snapshot(source, index, positive, audit)
    for target in (source / 'run', index / 'run', positive / 'run', audit / 'run', tmp_path):
        with pytest.raises(ValueError, match='separate'):
            detection_pipeline.build_detection_dataset(positive, index, target, absence_audit=audit)
    link = tmp_path / 'link'
    link.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError, match='symlinks'):
        detection_pipeline.build_detection_dataset(positive, index, link / 'run', absence_audit=audit)
    for positive_target, negative_target in ((True, 1), (-1, 1), (0, 0), (100001, 1)):
        with pytest.raises(ValueError, match='bounded'):
            detection_pipeline.build_detection_dataset(positive, index, tmp_path / 'invalid', absence_audit=audit,
                positive_target=positive_target, negative_target=negative_target)
    assert audit_fixtures.snapshot(source, index, positive, audit) == before
