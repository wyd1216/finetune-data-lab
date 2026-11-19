"""Offline, non-destructive consistency audit of original BTXRD labels.

Flags are deterministic relationships between source fields, not expert medical
truth or permission to correct the original labels. A pelvis/limb boundary may
reflect acquisition-field semantics; those cases are explicitly distinguished.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from finetune_data_lab.storage import write_json

AUDIT_VERSION = 'btxrd-source-label-consistency-1'
from finetune_data_lab.btxrd_quality import REGIONS, RULES, audit_row


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _publish(stage: Path, output: Path) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    operation = getattr(library, 'renameat2', None)
    if operation is None:
        raise RuntimeError('Atomic no-replace publication requires Linux renameat2')
    operation.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    operation.restype = ctypes.c_int
    if operation(-100, os.fsencode(stage), -100, os.fsencode(output), 1):
        code = ctypes.get_errno()
        if code in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError('Audit output already exists; select a new version')
        raise OSError(code, os.strerror(code), str(output))


def _read_verified(corpus: Path, name: str, manifest: dict) -> bytes:
    matches = [item for item in manifest['files'] if item['path'] == name]
    if len(matches) != 1:
        raise ValueError(f'Corpus manifest requires exactly one {name} entry')
    data = (corpus / name).read_bytes()
    if len(data) != matches[0]['bytes'] or _digest(data) != matches[0]['sha256']:
        raise ValueError(f'Corpus {name} fails its published file checksum')
    return data


def audit_corpus(corpus: Path, output: Path) -> dict:
    corpus, output = Path(corpus).resolve(strict=True), Path(output).absolute()
    if output.resolve().is_relative_to(corpus):
        raise ValueError('Audit output must be outside the immutable source corpus')
    if output.exists() or output.is_symlink():
        raise FileExistsError('Audit output exists; select a new directory')
    manifest_bytes = (corpus / 'source_manifest.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    annotation_bytes = _read_verified(corpus, 'source_annotations.jsonl', manifest)
    table_bytes = _read_verified(corpus, 'dataset.xlsx', manifest)
    records = [json.loads(line) for line in annotation_bytes.splitlines() if line.strip()]
    issues = []
    for record in records:
        for issue in audit_row(record):
            issues.append({
                'audit_version': AUDIT_VERSION, **issue, 'source_id': record['source_id'],
                'image_id': record['image_id'], 'source_class': record.get('source_class'),
                'original_labels': record['original_labels'],
                'evidence_locator': {
                    'corpus': str(corpus), 'source_annotations_file': 'source_annotations.jsonl',
                    'source_annotations_sha256': _digest(annotation_bytes),
                    'table_path': record['table_path'], 'table_sha256': _digest(table_bytes),
                    'table_sheet': record['table_sheet'], 'table_row': record['table_row'],
                    'table_archive_member': record['table_archive_member'],
                    'archive_sha256': manifest['source_archive']['sha256'],
                    'image_archive_member': (record.get('image') or {}).get('archive_member'),
                    'image_sha256': (record.get('image') or {}).get('integrity', {}).get('sha256')},
                'automatic_action': 'recommend exclusion from label-conditioned synthesis until source-field semantics are resolved',
                'original_values_modified': False})
    flagged_ids = sorted({issue['image_id'] for issue in issues})
    flagged_sources = sorted({issue['source_id'] for issue in issues})
    rule_rows = {rule: len({issue['image_id'] for issue in issues if issue['rule_id'] == rule}) for rule in RULES}
    report = {
        'audit_version': AUDIT_VERSION, 'status': 'completed', 'rules': RULES,
        'corpus': str(corpus), 'source_manifest_sha256': _digest(manifest_bytes),
        'source_annotations_sha256': _digest(annotation_bytes), 'table_sha256': _digest(table_bytes),
        'original_rows_checked': len(records), 'issue_events': len(issues), 'flagged_rows': len(flagged_ids),
        'flagged_image_ids': flagged_ids, 'flagged_source_ids': flagged_sources,
        'flagged_rows_by_rule': rule_rows, 'events_by_rule': dict(Counter(issue['rule_id'] for issue in issues)),
        'events_by_scope': dict(Counter(issue['scope'] for issue in issues)),
        'anatomy_events_by_expected_region': dict(Counter(issue['expected_region'] for issue in issues
                                                         if issue['rule_id'] == 'anatomy_region')),
        'flagged_class_counts': dict(Counter(record.get('source_class') for record in records if record['image_id'] in set(flagged_ids))),
        'recommendation': 'Exclude flagged source records from subsequent label-conditioned synthesis; keep original assets unchanged',
        'live_run_changed': False, 'original_values_modified': False, 'model_calls': 0, 'network_requests': 0,
        'expert_truth_validated': False, 'limitations': [
            'These deterministic checks flag source-field relationships and do not establish which label matches an image.',
            'Pelvis/lower-limb combinations can reflect imaging-field semantics; report their counts separately.',
            'Hip-joint is intentionally omitted from the anatomical mapping.',
            'Multiple body-region flags are allowed when the expected flags are present.',
            'Rows with no flags have not passed a medical accuracy assessment.',
            'The current model run and frozen source/prepared corpora are unchanged.']}
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + output.name + '.staging-', dir=output.parent))
    try:
        with (stage / 'issues.jsonl').open('w', encoding='utf-8') as stream:
            for issue in issues:
                stream.write(json.dumps(issue, ensure_ascii=False, sort_keys=True) + '\n')
        report['issues_sha256'] = _digest((stage / 'issues.jsonl').read_bytes())
        write_json(stage / 'audit.json', report)
        _publish(stage, output)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    report = audit_corpus(arguments.corpus, arguments.output)
    print(json.dumps({key: report[key] for key in (
        'audit_version', 'original_rows_checked', 'flagged_rows', 'flagged_rows_by_rule',
        'events_by_scope', 'anatomy_events_by_expected_region', 'flagged_class_counts')}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
