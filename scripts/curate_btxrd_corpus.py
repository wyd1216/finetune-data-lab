"""Publish a verified, non-destructive BTXRD quality index without inference.

Record image/table/region paths remain relative to the immutable source corpus.
Resolve them as output / manifest.source_corpus.path / record.<original path>.
The index contains references and decisions, not copied images or SFT samples.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Callable

from PIL import Image

from finetune_data_lab import btxrd, btxrd_quality, quality
from finetune_data_lab.network import FetchError
from finetune_data_lab.quality import inspect_image
from finetune_data_lab.storage import write_json

INDEX_VERSION = 'btxrd-quality-index-1'


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _json_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _safe_file(corpus: Path, name: str) -> Path:
    if (not isinstance(name, str) or not name or '\\' in name or ':' in name or
            '\x00' in name or PurePosixPath(name).is_absolute() or
            any(part in ('', '.', '..') for part in name.split('/'))):
        raise ValueError('Unsafe source corpus path')
    path = corpus / name
    if any(parent.is_symlink() for parent in (path, *path.parents) if parent != corpus.parent):
        raise ValueError(f'Symlink in immutable source corpus path: {name}')
    if not path.resolve(strict=True).is_relative_to(corpus) or not path.is_file():
        raise ValueError(f'Expected regular source corpus file: {name}')
    return path


def _fingerprint(path: Path) -> tuple:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _verified_inputs(corpus: Path) -> tuple[dict, dict[str, dict], dict[str, tuple], str]:
    manifest_path = _safe_file(corpus, 'source_manifest.json')
    manifest_sha = _sha(manifest_path)
    manifest = json.loads(manifest_path.read_bytes())
    files = manifest.get('files')
    if not isinstance(files, list) or not files or manifest.get('files_sha256') != _json_digest(files):
        raise ValueError('Invalid source manifest file-list checksum')
    entries, fingerprints = {}, {'source_manifest.json': _fingerprint(manifest_path)}
    for item in files:
        if not isinstance(item, dict) or not isinstance(item.get('path'), str):
            raise ValueError('Invalid source manifest file entry')
        name = item['path']
        if name in entries or name == 'source_manifest.json':
            raise ValueError('Duplicate/self-referential source manifest file entry')
        if (type(item.get('bytes')) is not int or item['bytes'] < 0 or
                not isinstance(item.get('sha256'), str) or not re.fullmatch('[a-f0-9]{64}', item['sha256'])):
            raise ValueError(f'Invalid source manifest digest: {name}')
        path = _safe_file(corpus, name)
        before = _fingerprint(path)
        if path.stat().st_size != item['bytes'] or _sha(path) != item['sha256']:
            raise ValueError(f'Source corpus checksum mismatch: {name}')
        if _fingerprint(path) != before:
            raise ValueError(f'Source file changed during verification: {name}')
        entries[name], fingerprints[name] = item, before
    actual = {path.relative_to(corpus).as_posix() for path in corpus.rglob('*') if path.is_file() or path.is_symlink()}
    if actual != set(entries) | {'source_manifest.json'}:
        raise ValueError('Source corpus files do not exactly match the manifest')
    for name in ('dataset.xlsx', 'source_annotations.jsonl'):
        if name not in entries:
            raise ValueError(f'Source manifest is missing required input: {name}')
    return manifest, entries, fingerprints, manifest_sha


def _verify_record(record: dict, labels: dict, corpus: Path, entries: dict) -> tuple[dict, dict]:
    identifier = labels['image_id']
    expected_id = f'figshare:27865398:v1:{identifier}'
    if record.get('original_labels') != labels:
        raise ValueError(f'Original labels disagree with XLSX row: {identifier}')
    if (record.get('image_id') != identifier or record.get('source_id') != expected_id or
            record.get('table_path') != 'dataset.xlsx' or record.get('table_sheet') != 'sheet1' or
            record.get('table_archive_member') != btxrd.TABLE_MEMBER or
            record.get('source_group') != btxrd.GROUP_ID or record.get('patient_id') is not None or
            record.get('split') is not None):
        raise ValueError(f'Invalid source identity/provenance: {identifier}')
    try:
        category = btxrd._class_name(labels)
    except FetchError:
        category = None
    if record.get('source_class') != category:
        raise ValueError(f'Source class disagrees with original XLSX: {identifier}')
    if 'source_quality' in record or 'source_verification' in record:
        raise ValueError('Expected original prepared records, not an already derived index')
    checked = copy.deepcopy(record)
    issues, integrity = [], None
    image = record.get('image')
    if image is None:
        issues.append('Original source row has no paired image')
    else:
        name = f'images/{identifier}'
        if image.get('path') != name or image.get('archive_member') != f'BTXRD/images/{identifier}':
            raise ValueError(f'Image provenance/path mismatch: {identifier}')
        if name not in entries:
            raise ValueError(f'Image absent from source manifest: {identifier}')
        prior = image.get('integrity', {})
        if prior.get('sha256') != entries[name]['sha256'] or prior.get('bytes') != entries[name]['bytes']:
            raise ValueError(f'Image integrity metadata mismatch: {identifier}')
        try:
            integrity = inspect_image(_safe_file(corpus, name), entries[name]['sha256'])
            if integrity['format'] != 'JPEG':
                raise ValueError('Original BTXRD image is not JPEG')
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            issues.append('Image decode/format check failed: ' + str(exc))
            checked['image']['valid'] = False
        else:
            if any(prior.get(key) != value for key, value in integrity.items()):
                raise ValueError(f'Recomputed image identity disagrees with source metadata: {identifier}')
            checked['image']['integrity'] = integrity
    region = record.get('region_annotation')
    if region is not None:
        name = f'annotations/{Path(identifier).stem}.json'
        if region.get('path') != name or region.get('archive_member') != f'BTXRD/Annotations/{Path(identifier).stem}.json':
            raise ValueError(f'Region annotation provenance/path mismatch: {identifier}')
        if name not in entries or region.get('sha256') != entries[name]['sha256']:
            raise ValueError(f'Region annotation integrity mismatch: {identifier}')
        try:
            annotation = json.loads(_safe_file(corpus, name).read_bytes())
            if (integrity is None or annotation.get('imagePath') != identifier or
                    annotation.get('imageWidth') != integrity['width'] or
                    annotation.get('imageHeight') != integrity['height'] or not isinstance(annotation.get('shapes'), list)):
                issues.append('Region annotation imagePath/dimensions/structure mismatch')
        except (ValueError, TypeError, AttributeError):
            issues.append('Region annotation JSON is invalid')
    elif labels.get('tumor') == '1':
        issues.append('Original tumor row is missing its region annotation')
    if issues:
        checked['validation_status'] = 'quarantined'
        checked['validation_errors'] = [*record.get('validation_errors', []), *issues]
    return checked, {'table_labels_verified': True, 'image_integrity': integrity, 'issues': issues,
                     'region_geometry_medically_validated': False}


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
            raise FileExistsError('Quality index output exists; choose a new version')
        raise OSError(code, os.strerror(code), str(output))


def _jsonl(path: Path, records: list[dict]) -> None:
    with path.open('w', encoding='utf-8') as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')


def curate_corpus(corpus: Path, output: Path, *, work_dir: Path | None = None,
                  progress: Callable[[dict], None] | None = None) -> dict:
    corpus, output = Path(corpus).resolve(strict=True), Path(output).absolute()
    if not corpus.is_dir():
        raise ValueError('Source corpus must be a local directory')
    if output.resolve().is_relative_to(corpus):
        raise ValueError('Quality index output must be outside the immutable source corpus')
    if output.exists() or output.is_symlink():
        raise FileExistsError('Quality index output exists; choose a new version')
    stage_parent = Path(work_dir).absolute() if work_dir is not None else output.parent
    if stage_parent.resolve().is_relative_to(corpus):
        raise ValueError('Quality index work directory must be outside the immutable source corpus')
    manifest, entries, fingerprints, manifest_sha = _verified_inputs(corpus)
    rows = btxrd._table_rows((corpus / 'dataset.xlsx').read_bytes())
    records = [json.loads(line) for line in (corpus / 'source_annotations.jsonl').read_bytes().splitlines() if line.strip()]
    if len(rows) != len(records) or len({record.get('table_row') for record in records}) != len(rows):
        raise ValueError('Source records do not cover every original XLSX row exactly once')
    by_row = {record.get('table_row'): record for record in records}
    if set(by_row) != {number for number, _ in rows}:
        raise ValueError('Source record table-row locators disagree with XLSX')
    verified, verifications, originals = [], {}, {}
    for index, (number, labels) in enumerate(rows, 1):
        record = by_row[number]
        if record.get('source_id') in originals:
            raise ValueError('Duplicate source record identity')
        checked, verification = _verify_record(record, labels, corpus, entries)
        verified.append(checked)
        verifications[record['source_id']], originals[record['source_id']] = verification, record
        if progress is not None and (index % 250 == 0 or index == len(rows)):
            progress({'phase': 'verified_images_and_labels', 'processed': index, 'total': len(rows)})
    result = btxrd_quality.evaluate_rows(verified)
    decisions = [{**copy.deepcopy(originals[record['source_id']]), 'source_quality': record['source_quality'],
                  'source_verification': verifications[record['source_id']]} for record in result['decisions']]
    source_reference = {'path': os.path.relpath(corpus, output.resolve()),
                        'manifest': 'source_manifest.json', 'manifest_sha256': manifest_sha,
                        'source_annotations_sha256': entries['source_annotations.jsonl']['sha256'],
                        'table_sha256': entries['dataset.xlsx']['sha256'],
                        'archive_sha256': manifest['source_archive']['sha256']}
    report = {**result['report'], 'index_version': INDEX_VERSION, 'source_corpus': source_reference,
              'status': 'completed', 'model_calls': 0, 'network_requests': 0, 'images_copied': 0,
              'sft_samples_created': 0, 'training_split_created': False, 'medical_ground_truth_validated': False,
              'input_files_verified': len(entries), 'original_rows_verified_against_xlsx': len(rows),
              'path_resolution': 'Original record paths are relative to source_corpus.path, which is relative to this index directory.',
              'limitations': ['Eligible means deterministic source checks passed, not medically validated labels or accepted SFT.',
                              'Same-pixel grouping does not establish patient identity; original conservative source group is unchanged.',
                              'Pelvis/limb boundary flags indicate source-field ambiguity; no original label is corrected.',
                              'Original files remain immutable; this index must stay associated with its source corpus.']}
    output.parent.mkdir(parents=True, exist_ok=True)
    stage_parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + output.name + '.staging-', dir=stage_parent))
    try:
        _jsonl(stage / 'records.jsonl', decisions)
        for status, filename in (('eligible', 'eligible.jsonl'), ('quarantined', 'quarantine.jsonl'), ('duplicate', 'duplicates.jsonl')):
            _jsonl(stage / filename, [record for record in decisions if record['source_quality']['status'] == status])
        _jsonl(stage / 'duplicate_groups.jsonl', result['duplicate_groups'])
        write_json(stage / 'report.json', report)
        files = [{'path': path.name, 'bytes': path.stat().st_size, 'sha256': _sha(path)} for path in sorted(stage.iterdir())]
        write_json(stage / 'manifest.json', {
            'index_version': INDEX_VERSION, 'source_corpus': source_reference,
            'producer': {'script': 'scripts/curate_btxrd_corpus.py', 'script_sha256': _sha(Path(__file__)),
                         'quality_gate_version': btxrd_quality.QUALITY_GATE_VERSION,
                         'quality_module_sha256': _sha(Path(btxrd_quality.__file__)),
                         'pixel_digest_version': quality.PIXEL_DIGEST_VERSION,
                         'image_inspection_module_sha256': _sha(Path(quality.__file__))},
            'files': files, 'files_sha256': _json_digest(files),
            'manifest_scope': 'Every index file except this self-referential manifest.json; original assets are referenced, not copied.',
            'record_path_base': 'source_corpus.path (resolved relative to this index directory)',
            'original_values_modified': False, 'medical_ground_truth_validated': False})
        for name, previous in fingerprints.items():
            if _fingerprint(_safe_file(corpus, name)) != previous:
                raise ValueError(f'Immutable source changed during quality indexing: {name}')
        if _sha(corpus / 'source_manifest.json') != manifest_sha:
            raise ValueError('Source manifest changed during quality indexing')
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
    parser.add_argument('--work-dir', type=Path, help='Isolated staging directory on the output filesystem; defaults to output parent')
    args = parser.parse_args()
    report = curate_corpus(args.corpus, args.output, work_dir=args.work_dir,
                           progress=lambda event: print(json.dumps(event), flush=True))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
