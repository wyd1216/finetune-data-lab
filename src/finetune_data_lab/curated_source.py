"""Read-only loading of a frozen, full-source BTXRD quality index.

This adapter verifies engineering provenance and deterministic gate decisions.
It does not certify medical labels, create patient identities or assign splits.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

from . import btxrd, btxrd_quality
from .models import EvidenceRecord, ImageRef
from .network import FetchError
from .quality import PIXEL_DIGEST_VERSION, exclude_benchmark_groups, inspect_image
from .source_isolation import reserved_bytes

LOADER_VERSION = 'btxrd-quality-index-loader-1'
_INDEX_VERSION = 'btxrd-quality-index-1'
_INDEX_FILES = {'records.jsonl', 'eligible.jsonl', 'quarantine.jsonl', 'duplicates.jsonl',
                'duplicate_groups.jsonl', 'report.json'}
_SHA = re.compile(r'[a-f0-9]{64}')


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_sha(value: object, *, ensure_ascii: bool = True) -> str:
    return _sha(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=ensure_ascii).encode())


def _safe_file(root: Path, name: str) -> Path:
    if (not isinstance(name, str) or not name or '\\' in name or ':' in name or '\x00' in name or
            PurePosixPath(name).is_absolute() or any(part in ('', '.', '..') for part in name.split('/'))):
        raise ValueError('Unsafe frozen asset path')
    path = root / name
    cursor = path
    while cursor != root:
        if cursor.is_symlink():
            raise ValueError(f'Symlink in frozen asset: {name}')
        cursor = cursor.parent
    if not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
        raise ValueError(f'Expected regular frozen asset: {name}')
    return path


def _stat(path: Path) -> tuple:
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _read(path: Path, observed: dict[Path, tuple]) -> bytes:
    before = _stat(path)
    data = path.read_bytes()
    if before != _stat(path):
        raise ValueError(f'Frozen asset changed during loading: {path.name}')
    observed[path] = before
    return data


def _entries(manifest: dict, *, expected: set[str] | None = None) -> dict[str, dict]:
    files = manifest.get('files')
    if not isinstance(files, list) or not files or manifest.get('files_sha256') != _canonical_sha(files):
        raise ValueError('Invalid manifest file-list digest')
    entries = {}
    for item in files:
        if (not isinstance(item, dict) or not isinstance(item.get('path'), str) or item['path'] in entries or
                type(item.get('bytes')) is not int or item['bytes'] < 0 or
                not isinstance(item.get('sha256'), str) or not _SHA.fullmatch(item['sha256'])):
            raise ValueError('Invalid/duplicate manifest file entry')
        entries[item['path']] = item
    if expected is not None and set(entries) != expected:
        raise ValueError('Quality index manifest has missing or unexpected files')
    return entries


def _verified(root: Path, name: str, entries: dict[str, dict], observed: dict[Path, tuple]) -> bytes:
    if name not in entries:
        raise ValueError(f'Missing manifest file entry: {name}')
    data = _read(_safe_file(root, name), observed)
    if len(data) != entries[name]['bytes'] or _sha(data) != entries[name]['sha256']:
        raise ValueError(f'Frozen asset checksum mismatch: {name}')
    return data


def _rows(data: bytes) -> list[dict]:
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError('Expected object records in frozen JSONL')
    return rows


def _keyed(rows: list[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        key = row.get('source_id')
        if not isinstance(key, str) or key in result:
            raise ValueError('Missing/duplicate frozen source identity')
        result[key] = row
    return result


def _validate_source_row(row: dict, labels: dict, number: int, source_files: dict) -> None:
    image_id = labels['image_id']
    if (row.get('original_labels') != labels or row.get('image_id') != image_id or
            row.get('source_id') != f'figshare:27865398:v1:{image_id}' or row.get('table_row') != number or
            row.get('table_path') != 'dataset.xlsx' or row.get('table_sheet') != 'sheet1' or
            row.get('table_archive_member') != btxrd.TABLE_MEMBER or row.get('source_group') != btxrd.GROUP_ID or
            row.get('patient_id') is not None or row.get('split') is not None or
            row.get('source_url') != btxrd.PUBLIC_URL or row.get('license') != 'cc-by-4.0'):
        raise ValueError(f'Original source/XLSX provenance mismatch: {image_id}')
    try:
        category = btxrd._class_name(labels)
    except FetchError:
        category = None
    if row.get('source_class') != category:
        raise ValueError(f'Source class disagrees with XLSX: {image_id}')
    image = row.get('image')
    if image is not None:
        if not isinstance(image, dict) or not isinstance(image.get('integrity'), dict):
            raise ValueError(f'Original image locator/digest mismatch: {image_id}')
        name = f'images/{image_id}'
        integrity = image['integrity']
        entry = source_files.get(name, {})
        if (image.get('path') != name or image.get('archive_member') != 'BTXRD/images/' + image_id or
                not entry or integrity.get('sha256') != entry.get('sha256') or integrity.get('bytes') != entry.get('bytes')):
            raise ValueError(f'Original image locator/digest mismatch: {image_id}')
    region = row.get('region_annotation')
    if region is not None:
        name = f'annotations/{Path(image_id).stem}.json'
        if (region.get('path') != name or region.get('archive_member') != f'BTXRD/Annotations/{Path(image_id).stem}.json' or
                name not in source_files or region.get('sha256') != source_files[name]['sha256']):
            raise ValueError(f'Original region locator/digest mismatch: {image_id}')


def _record(row: dict, source: Path, source_manifest: dict, source_ref: dict,
            index_manifest_sha: str, index_files: dict) -> EvidenceRecord:
    labels, source_id = row['original_labels'], row['source_id']
    image = row['image']
    region = row.get('region_annotation')
    region_meta = ({'archive_member': region['archive_member'], 'sha256': region['sha256'],
                    'use': 'preserved original; geometry not used as label-derived supervision'} if region else {})
    return EvidenceRecord(
        id='btxrd-' + _sha(source_id.encode())[:24], source='btxrd', source_id=source_id,
        url=btxrd.PUBLIC_URL, license='cc-by-4.0', evidence=btxrd._evidence(labels),
        images=[ImageRef(path=str(_safe_file(source, image['path'])), sha256=image['integrity']['sha256'])],
        group_id=btxrd.GROUP_ID, patient_id=None, split=None,
        metadata={
            'dataset': 'BTXRD', 'dataset_revision': 'figshare:27865398:v1',
            'source_policy_version': btxrd.BTXRD_POLICY_VERSION,
            'source_quality': copy.deepcopy(row['source_quality']),
            'source_quality_report_sha256': index_files['report.json']['sha256'],
            'source_quality_decisions_sha256': index_files['records.jsonl']['sha256'],
            'source_quality_index_manifest_sha256': index_manifest_sha,
            'source_corpus_manifest_sha256': source_ref['manifest_sha256'],
            'source_annotations_sha256': source_ref['source_annotations_sha256'],
            'curated_source_loader_version': LOADER_VERSION,
            'global_document_keys': ['doi:10.6084/m9.figshare.27865398', 'doi:10.6084/m9.figshare.27865398.v1',
                                     'doi:10.1038/s41597-024-04311-y', 'pmcid:PMC11739492'],
            'original_annotation': 'original structured dataset labels',
            'original_labels': copy.deepcopy(labels), 'original_labels_sha256': _canonical_sha(labels, ensure_ascii=False),
            'annotation_class': row['source_class'], 'source_label_semantics': 'reference labels; not visually confirmed findings',
            'patient_identity_available': False, 'original_split': None,
            'isolation_granularity': 'dataset (patient identity unavailable)',
            'source_isolation_granularity': 'dataset (patient identity unavailable)',
            'grouping_reason': 'multiple views may share patients; no reliable patient ID',
            'archive_sha256': source_ref['archive_sha256'], 'archive_md5': source_manifest['source_archive']['md5'],
            'archive_member': image['archive_member'], 'download_url': btxrd.DOWNLOAD_URL,
            'table_archive_member': btxrd.TABLE_MEMBER, 'table_sha256': source_ref['table_sha256'],
            'table_sheet': 'sheet1', 'table_row': row['table_row'], 'region_annotation': region_meta,
            'selection_policy': 'verified full-source quality index; eligible representatives only; no split assigned'})


def load_btxrd_quality_index(index: Path, *, benchmark_manifest: dict | None = None
                            ) -> tuple[list[EvidenceRecord], dict]:
    """Verify a complete index and return eligible references without copying data.

    Benchmark exclusion precedes eligible selection and operates on the entire
    conservative source group, including duplicate aliases and quarantined rows.
    """
    index = Path(index).resolve(strict=True)
    if not index.is_dir():
        raise ValueError('Quality index must be a directory')
    observed: dict[Path, tuple] = {}
    manifest_bytes = _read(_safe_file(index, 'manifest.json'), observed)
    manifest = json.loads(manifest_bytes)
    index_sha = _sha(manifest_bytes)
    if (manifest.get('index_version') != _INDEX_VERSION or
            manifest.get('producer', {}).get('quality_gate_version') != btxrd_quality.QUALITY_GATE_VERSION or
            manifest.get('producer', {}).get('pixel_digest_version') != PIXEL_DIGEST_VERSION):
        raise ValueError('Unsupported quality index/gate/pixel version')
    files = _entries(manifest, expected=_INDEX_FILES)
    actual = {path.relative_to(index).as_posix() for path in index.rglob('*') if path.is_file() or path.is_symlink()}
    if actual != _INDEX_FILES | {'manifest.json'}:
        raise ValueError('Quality index files do not match its frozen manifest')
    data = {name: _verified(index, name, files, observed) for name in sorted(files)}
    source_ref = manifest.get('source_corpus')
    if not isinstance(source_ref, dict):
        raise ValueError('Missing source corpus binding')
    locator = source_ref.get('path')
    if (not isinstance(locator, str) or not locator or Path(locator).is_absolute() or '\\' in locator or
            '\x00' in locator or source_ref.get('manifest') != 'source_manifest.json'):
        raise ValueError('Invalid relative source corpus locator')
    source = (index / locator).resolve(strict=True)
    if not source.is_dir() or source == index:
        raise ValueError('Invalid source corpus directory')
    source_manifest_bytes = _read(_safe_file(source, 'source_manifest.json'), observed)
    if _sha(source_manifest_bytes) != source_ref.get('manifest_sha256'):
        raise ValueError('Parent source manifest checksum mismatch')
    source_manifest = json.loads(source_manifest_bytes)
    source_files = _entries(source_manifest)
    source_data = _verified(source, 'source_annotations.jsonl', source_files, observed)
    table_data = _verified(source, 'dataset.xlsx', source_files, observed)
    if (source_ref.get('source_annotations_sha256') != _sha(source_data) or source_ref.get('table_sha256') != _sha(table_data) or
            source_ref.get('archive_sha256') != source_manifest.get('source_archive', {}).get('sha256')):
        raise ValueError('Original annotation/table/archive binding mismatch')
    originals = _keyed(_rows(source_data))
    table = btxrd._table_rows(table_data)
    if len(table) != len(originals):
        raise ValueError('Original records do not cover the entire XLSX')
    expected_ids = set()
    for number, labels in table:
        source_id = f'figshare:27865398:v1:{labels["image_id"]}'
        if source_id not in originals or source_id in expected_ids:
            raise ValueError('Original XLSX/source identity coverage mismatch')
        expected_ids.add(source_id)
        _validate_source_row(originals[source_id], labels, number, source_files)
    decisions = _keyed(_rows(data['records.jsonl']))
    if set(decisions) != set(originals):
        raise ValueError('Quality index must retain every original source record')
    checked = []
    for source_id, row in decisions.items():
        original = originals[source_id]
        if (set(row) != set(original) | {'source_quality', 'source_verification'} or
                {key: row[key] for key in original} != original):
            raise ValueError('Quality index altered original source values')
        verification = row['source_verification']
        if (not isinstance(verification, dict) or verification.get('table_labels_verified') is not True or
                not isinstance(verification.get('issues'), list) or
                any(not isinstance(issue, str) for issue in verification['issues'])):
            raise ValueError('Invalid source verification receipt')
        candidate = copy.deepcopy(original)
        if verification['issues']:
            candidate['validation_status'] = 'quarantined'
            candidate['validation_errors'] = [*original.get('validation_errors', []), *verification['issues']]
            if any(issue.startswith('Image decode/format check failed:') for issue in verification['issues']) and candidate.get('image'):
                candidate['image']['valid'] = False
        if row['source_quality'].get('gate_version') != btxrd_quality.QUALITY_GATE_VERSION:
            raise ValueError('Quality row gate version mismatch')
        checked.append(candidate)
    recomputed = btxrd_quality.evaluate_rows(checked)
    for row in recomputed['decisions']:
        if row['source_quality'] != decisions[row['source_id']]['source_quality']:
            raise ValueError('Published quality decision disagrees with full-source gate')
    if _rows(data['duplicate_groups.jsonl']) != recomputed['duplicate_groups']:
        raise ValueError('Published duplicate groups disagree with source cohort')
    report = json.loads(data['report.json'])
    if report.get('source_corpus') != source_ref:
        raise ValueError('Quality report parent-source binding mismatch')
    for key, value in recomputed['report'].items():
        if key != 'limitations' and report.get(key) != value:
            raise ValueError(f'Quality report disagrees with source cohort: {key}')
    for status, filename in (('eligible', 'eligible.jsonl'), ('quarantined', 'quarantine.jsonl'), ('duplicate', 'duplicates.jsonl')):
        subset = _keyed(_rows(data[filename]))
        expected = {key: row for key, row in decisions.items() if row['source_quality']['status'] == status}
        if subset != expected:
            raise ValueError(f'Quality partition membership/content mismatch: {filename}')
    excluded = []
    blocked = False
    if benchmark_manifest is not None:
        # Validates images, raw_images, and undecodable_images even if all source rows were quarantined.
        protected = {h.strip().lower() for h in reserved_bytes(benchmark_manifest) if isinstance(h, str) and h.strip()}
        # The complete cohort participates before eligible filtering. Unsupported-format
        # or undecodable originals still conservatively exclude the entire BTXRD group.
        cohort = [_record(row, source, source_manifest, source_ref, index_sha, files) for row in decisions.values()
                  if isinstance(row.get('image'), dict) and row['image'].get('valid') is True]
        retained, excluded = exclude_benchmark_groups(cohort, benchmark_manifest)
        blocked = bool(cohort) and not retained
        benchmark_pixels = {item['pixel_sha256'].strip().lower() for item in benchmark_manifest['images']
                            if isinstance(item.get('pixel_sha256'), str) and item['pixel_sha256'].strip()}
        row_bytes, row_pixels = set(), set()
        for row in decisions.values():
            image = row.get('image')
            integrity = image.get('integrity') if isinstance(image, dict) else None
            if isinstance(integrity, dict):
                if isinstance(integrity.get('sha256'), str) and integrity['sha256'].strip():
                    row_bytes.add(integrity['sha256'].strip().lower())
                if isinstance(integrity.get('pixel_sha256'), str) and integrity['pixel_sha256'].strip():
                    row_pixels.add(integrity['pixel_sha256'].strip().lower())
        matched_bytes = sorted(row_bytes & protected)
        matched_pixels = sorted(row_pixels & benchmark_pixels)
        if matched_bytes or matched_pixels:
            blocked = True
            excluded.append({'stage': 'benchmark_exclusion', 'reason': 'full_original_source_group_identity_match',
                             'source_group': btxrd.GROUP_ID, 'source_record_count': len(decisions),
                             'matched_image_sha256': matched_bytes, 'matched_pixel_sha256': matched_pixels})
    selected = [] if blocked else [row for row in decisions.values() if row['source_quality']['status'] == 'eligible']
    result = []
    for row in sorted(selected, key=lambda value: value['source_id']):
        image = row['image']
        path = _safe_file(source, image['path'])
        before = _stat(path)
        info = inspect_image(path, image['integrity']['sha256'])
        if info != image['integrity'] or row['source_verification'].get('image_integrity') != info:
            raise ValueError('Selected image actual pixel identity differs from frozen source/index')
        if before != _stat(path):
            raise ValueError('Selected image changed during loading')
        observed[path] = before
        region = row.get('region_annotation')
        if region is not None:
            region_data = _verified(source, region['path'], source_files, observed)
            obj = json.loads(region_data)
            if (obj.get('imagePath') != row['image_id'] or obj.get('imageWidth') != info['width'] or
                    obj.get('imageHeight') != info['height'] or not isinstance(obj.get('shapes'), list)):
                raise ValueError('Selected source region/image pairing mismatch')
        elif row['original_labels'].get('tumor') == '1':
            raise ValueError('Eligible original tumor has no region annotation')
        result.append(_record(row, source, source_manifest, source_ref, index_sha, files))
    for path, fingerprint in observed.items():
        if _stat(path) != fingerprint:
            raise ValueError('Frozen source/index changed during loading')
    return result, {
        'loader_version': LOADER_VERSION, 'status': 'verified_source_references',
        'quality_gate_version': btxrd_quality.QUALITY_GATE_VERSION,
        'source_quality_index_manifest_sha256': index_sha, 'source_manifest_sha256': source_ref['manifest_sha256'],
        'source_annotations_sha256': source_ref['source_annotations_sha256'], 'table_sha256': source_ref['table_sha256'],
        'source_quality_report_sha256': files['report.json']['sha256'],
        'source_quality_decisions_sha256': files['records.jsonl']['sha256'],
        'original_records': len(originals), 'quality_status_counts': report['status_counts'],
        'loaded_eligible_records': len(result), 'benchmark_exclusions': excluded,
        'benchmark_scope': 'complete original BTXRD source group before eligible selection',
        'patient_identity_available': False, 'training_split_created': False,
        'model_calls': 0, 'network_requests': 0, 'medical_ground_truth_validated': False,
        'original_values_modified': False}
