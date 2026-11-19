"""Explicit parser-version continuation inherits one phase's spent budget."""
import json
from pathlib import Path

import httpx
import pytest

from finetune_data_lab import bone_source_audit as audit
from finetune_data_lab.bone_audit_network import MetadataError, file_hashes
from finetune_data_lab.storage import RunLock, read_json, write_json, digest
from test_bone_source_audit import eay_material


def snapshot(root):
    return {p.relative_to(root).as_posix(): file_hashes(p) for p in root.rglob('*')
            if p.is_file() and p.name != '.run.lock'}


def test_continuation_reuses_all_bytes_and_preserves_parent(tmp_path, monkeypatch):
    transport, calls = eay_material(monkeypatch)
    config = audit.BoneSourceAuditConfig(sources=['eay131'])
    parent, child = tmp_path / 'parent', tmp_path / 'child'
    first = audit.audit_bone_sources(config, parent, transport=transport)
    before = snapshot(parent)
    result = audit.audit_bone_sources(config, child, continue_from=parent,
        transport=httpx.MockTransport(lambda _: pytest.fail('all source requests already cached')))
    assert result['status'] == 'complete'
    for field in ('http_attempts', 'received_bytes', 'unknown_transfer_charge', 'accounted_bytes'):
        assert result['budget'][field] == first['budget'][field]
    continuation = read_json(child / 'continuation.json')
    assert continuation['inherited_budget']['http_attempts'] == 6
    assert read_json(child / 'invocation.json')['fingerprint'] != read_json(parent / 'invocation.json')['fingerprint']
    assert snapshot(parent) == before
    for p in (parent / 'http').glob('*.bin'):
        assert p.stat().st_ino != (child / 'http' / p.name).stat().st_ino
    resumed = audit.audit_bone_sources(config, child, resume=True, continue_from=parent,
        transport=httpx.MockTransport(lambda _: pytest.fail('resume must remain offline')))
    assert resumed['budget']['http_attempts'] == 6 and snapshot(parent) == before


def test_continuation_budget_is_not_reset_after_parent_exhaustion(tmp_path, monkeypatch):
    transport, calls = eay_material(monkeypatch)
    config = audit.BoneSourceAuditConfig(sources=['eay131'], max_http_attempts=3)
    parent, child = tmp_path / 'parent', tmp_path / 'child'
    first = audit.audit_bone_sources(config, parent, transport=transport)
    assert first['status'] == 'partial'
    result = audit.audit_bone_sources(config, child, continue_from=parent,
        transport=httpx.MockTransport(lambda _: pytest.fail('inherited budget exhausted')))
    assert result['status'] == 'partial' and result['budget']['http_attempts'] == 3
    assert result['budget']['received_bytes'] == first['budget']['received_bytes']


@pytest.mark.parametrize('mutation', ['config', 'invocation', 'cache', 'journal'])
def test_continuation_rejects_invalid_parent_before_http(tmp_path, monkeypatch, mutation):
    transport, _ = eay_material(monkeypatch)
    config = audit.BoneSourceAuditConfig(sources=['eay131'])
    parent, child = tmp_path / 'parent', tmp_path / 'child'
    audit.audit_bone_sources(config, parent, transport=transport)
    if mutation == 'config': config = config.model_copy(update={'max_http_attempts': 79})
    elif mutation == 'invocation':
        path = parent / 'invocation.json'; data = read_json(path); data['fingerprint'] = '0' * 64; write_json(path, data)
    elif mutation == 'cache': next((parent / 'http').glob('*.bin')).write_bytes(b'changed')
    else: (parent / 'http/journal.jsonl').write_text('')
    with pytest.raises((MetadataError, ValueError)):
        audit.audit_bone_sources(config, child, continue_from=parent,
            transport=httpx.MockTransport(lambda _: pytest.fail('invalid parent cannot authorize HTTP')))


def test_parent_lock_covers_continuation(tmp_path, monkeypatch):
    transport, _ = eay_material(monkeypatch)
    config = audit.BoneSourceAuditConfig(sources=['eay131'])
    parent = tmp_path / 'parent'
    audit.audit_bone_sources(config, parent, transport=transport)
    with RunLock(parent):
        with pytest.raises(ValueError, match='already in use'):
            audit.audit_bone_sources(config, tmp_path / 'child', continue_from=parent,
                transport=httpx.MockTransport(lambda _: pytest.fail('parent locked')))


@pytest.mark.parametrize('mutation', ['prefix', 'parent', 'missing_option'])
def test_child_resume_binds_parent_prefix_and_identity(tmp_path, monkeypatch, mutation):
    transport, _ = eay_material(monkeypatch)
    config = audit.BoneSourceAuditConfig(sources=['eay131'])
    parent, child = tmp_path / 'parent', tmp_path / 'child'
    audit.audit_bone_sources(config, parent, transport=transport)
    audit.audit_bone_sources(config, child, continue_from=parent, transport=transport)
    if mutation == 'prefix':
        path = child / 'http/journal.jsonl'; path.write_text('\n' + path.read_text())
    elif mutation == 'parent':
        path = parent / 'invocation.json'; path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(MetadataError):
        audit.audit_bone_sources(config, child, resume=True, continue_from=None if mutation == 'missing_option' else parent,
            transport=httpx.MockTransport(lambda _: pytest.fail('invalid lineage must fail before HTTP')))


def test_legacy_v1_incomplete_parent_can_continue_without_rewriting_invocation(tmp_path, monkeypatch):
    transport, _ = eay_material(monkeypatch)
    config = audit.BoneSourceAuditConfig(sources=['eay131'], max_http_attempts=3)
    parent, child = tmp_path / 'parent', tmp_path / 'child'
    audit.audit_bone_sources(config, parent, transport=transport)
    invocation = read_json(parent / 'invocation.json')
    invocation.pop('fingerprint'); invocation['audit_version'] = 'bone-source-feasibility-1'
    invocation['implementation_sha256'] = {key: 'a' * 64 for key in invocation['implementation_sha256']}
    invocation['fingerprint'] = digest(invocation); write_json(parent / 'invocation.json', invocation)
    # A pre-finalization schema error has no report/manifest, as in the real v1.
    (parent / 'report.json').unlink(); (parent / 'manifest.json').unlink()
    before = snapshot(parent)
    result = audit.audit_bone_sources(config, child, continue_from=parent,
        transport=httpx.MockTransport(lambda _: pytest.fail('legacy request budget remains exhausted')))
    assert result['budget']['http_attempts'] == 3 and snapshot(parent) == before
    assert read_json(child / 'continuation.json')['parent_implementation_sha256'] == invocation['implementation_sha256']


def test_partial_copy_artifacts_are_not_fresh_budget(tmp_path, monkeypatch):
    transport, _ = eay_material(monkeypatch)
    config = audit.BoneSourceAuditConfig(sources=['eay131'])
    parent, child = tmp_path / 'parent', tmp_path / 'child'
    audit.audit_bone_sources(config, parent, transport=transport)
    (child / '.http-inherit-staging').mkdir(parents=True)
    with pytest.raises(MetadataError, match='empty output'):
        audit.audit_bone_sources(config, child, continue_from=parent,
            transport=httpx.MockTransport(lambda _: pytest.fail('orphan copy cannot reset budget')))


def test_nested_parquet_conflicting_article_identity_rejected(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = tmp_path / 'metadata.parquet'
    pq.write_table(pa.Table.from_pylist([{'article_id': 'PMC101', 'article_metadata':
        {'pmcid': 'PMC202', 'title': 'synthetic', 'license': 'CC BY'}}]), path)
    with pytest.raises(MetadataError, match='nested metadata identity'):
        list(audit._multicare_rows(path, 'metadata'))
