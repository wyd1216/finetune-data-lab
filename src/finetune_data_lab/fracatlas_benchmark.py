"""External FracAtlas source-reference benchmark, never diagnostic ground truth.

Preparation is local-only. Original CSV, acquisition receipts and selected image
bytes stay inside the prepared package so evaluation can rederive every case.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import ctypes
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import zlib

from .quality import inspect_image
from .storage import digest, read_json, write_json

BENCHMARK_TYPE = 'fracatlas_source_reference_v1'
VERSION = 'fracatlas-source-reference-1'
MAPPING_VERSION = 'fracatlas-hand-leg-projection-1'
CSV_SHA256 = 'cd2c5f7b625b3989b3d57ab37862f809466b669a96c9b620b4f02a24aa95bd6c'
FILE_ID, FILE_SIZE = 65518038, 338436460
FILE_MD5 = 'fe9da2c7c285915ebee69dfdab8fd396'
SOURCE_FILES = ('fracatlas-v7-dataset.csv', 'fracatlas-figshare-v7.json', 'fracatlas-selection.json',
                'fracatlas-reference-records.jsonl', 'fracatlas-acquisition.json', 'fracatlas-metadata-audit.json')
COLUMNS = ('image_id', 'hand', 'leg', 'hip', 'shoulder', 'mixed', 'hardware', 'multiscan',
           'fractured', 'fracture_count', 'frontal', 'lateral', 'oblique')
REGIONS = ('hand', 'leg', 'hip', 'shoulder')
VIEWS = ('frontal', 'lateral', 'oblique')
# Literal snapshots; future production recipe changes require a new benchmark.
RECIPE_BINDING = {'version': 'btxrd-source-recipes-1', 'sha256': {
    'body_region': 'ea038989fbb2154190b9d2320ec27b68b315130f7c687a7afd4ca2e82269f818',
    'projection': 'baa2c06abe6e1e3d497aa49158dfb44d9c4e71ef8b86c5270e4fdd8313c880d8'}}
TASK = {'domain': 'medical', 'population': 'human', 'modality': 'musculoskeletal radiograph',
        'language': 'Chinese', 'description': '根据骨骼X线影像回答主要成像区域或投照方向问题。'}
MAPPING = {
    'body_region': {
        'question': '这张X线影像的主要成像区域属于哪一类：上肢、下肢还是骨盆？只输出一个类别名称。',
        'targets': {'hand': ['upper_limb', '上肢'], 'leg': ['lower_limb', '下肢']},
        'negative': {'hand': '下肢', 'leg': '上肢'}},
    'projection': {
        'question': '这张X线影像的投照方向属于哪一类：正位、侧位还是斜位？只输出一个类别名称。',
        'targets': {'frontal': ['frontal', '正位'], 'lateral': ['lateral', '侧位'], 'oblique': ['oblique', '斜位']},
        'negative': {'frontal': '侧位', 'lateral': '斜位', 'oblique': '正位'}}}


def _mapping_digest() -> str:
    return digest({'version': MAPPING_VERSION, 'mapping': MAPPING, 'recipe_binding': RECIPE_BINDING, 'task': TASK})


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _file(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute() or '\\' in name or any(p in ('', '.', '..') for p in name.split('/')):
        raise ValueError('Unsafe external reference asset path')
    path = root / name
    current = path
    while current != root:
        if current.is_symlink():
            raise ValueError('Reference asset symlinks are unsupported')
        current = current.parent
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError(f'Missing external reference asset: {name}')
    return path


def _read_sources(root: Path, *, synthetic_fixture: bool) -> tuple[dict, list[dict], dict]:
    blobs = {name: _file(root, name).read_bytes() for name in SOURCE_FILES}
    hashes = {name: _sha(raw) for name, raw in blobs.items()}
    if not synthetic_fixture and hashes[SOURCE_FILES[0]] != CSV_SHA256:
        raise ValueError('Original FracAtlas v7 CSV checksum mismatch')
    csv_reader = csv.DictReader(io.StringIO(blobs[SOURCE_FILES[0]].decode('utf-8-sig')))
    if tuple(csv_reader.fieldnames or ()) != COLUMNS:
        raise ValueError('Original FracAtlas CSV schema mismatch')
    rows = list(csv_reader)
    if len({row['image_id'] for row in rows}) != len(rows):
        raise ValueError('Duplicate original CSV image identity')
    original = {row['image_id']: (number, row) for number, row in enumerate(rows, 2)}
    meta = json.loads(blobs['fracatlas-figshare-v7.json'])
    plan = json.loads(blobs['fracatlas-selection.json'])
    acquisition = json.loads(blobs['fracatlas-acquisition.json'])
    audit = json.loads(blobs['fracatlas-metadata-audit.json'])
    recorded_hashes = acquisition.get('artifact_sha256', {})
    if any(recorded_hashes.get(name) != hashes[name] for name in SOURCE_FILES if name != 'fracatlas-acquisition.json'):
        raise ValueError('Acquisition artifact checksum mismatch')
    source_file = next((entry for entry in meta.get('files', []) if entry.get('id') == FILE_ID), None)
    if (meta.get('id') != 22363012 or meta.get('version') != 7 or not source_file or
            source_file.get('size') != FILE_SIZE or source_file.get('computed_md5') != FILE_MD5 or
            source_file.get('download_url') != f'https://ndownloader.figshare.com/files/{FILE_ID}' or
            meta.get('license', {}).get('url', '').rstrip('/') != 'https://creativecommons.org/licenses/by/4.0'):
        raise ValueError('Original FracAtlas release identity/license mismatch')
    if (plan.get('source_article_id') != 22363012 or plan.get('source_version') != 7 or
            plan.get('source_file') != source_file or plan.get('evaluation_only') is not True or
            plan.get('csv_sha256') != hashes[SOURCE_FILES[0]] or
            acquisition.get('selection_sha256') != hashes['fracatlas-selection.json'] or
            acquisition.get('source_csv_sha256') != hashes[SOURCE_FILES[0]] or
            acquisition.get('source_version') != 7 or acquisition.get('source_file_id') != FILE_ID or
            acquisition.get('member_crc_verified') is not True or acquisition.get('original_archive_md5_verified') is not False or
            audit.get('csv_sha256') != hashes[SOURCE_FILES[0]]):
        raise ValueError('Original subset acquisition binding mismatch')
    # A partial ZIP download cannot verify the full published archive MD5.
    receipts = acquisition.get('http_receipts')
    if not isinstance(receipts, list) or not receipts:
        raise ValueError('Missing original ZIP range acquisition receipts')
    for receipt in receipts:
        match = re.fullmatch(r'bytes=(\d+)-(\d+)', receipt.get('range', ''))
        if (receipt.get('url') != source_file['download_url'] or not match or
                int(match[2]) >= FILE_SIZE or int(match[2]) < int(match[1]) or
                receipt.get('bytes') != int(match[2]) - int(match[1]) + 1 or
                not re.fullmatch('[a-f0-9]{64}', receipt.get('sha256', ''))):
            raise ValueError('Invalid original ZIP range receipt')
    records = [json.loads(line) for line in blobs['fracatlas-reference-records.jsonl'].splitlines() if line.strip()]
    planned = {item['image_id']: item for item in plan.get('selected', [])}
    if not records or len(records) > 24 or len(planned) != len(plan.get('selected', [])) or len(records) != len(planned):
        raise ValueError('Original fixed subset coverage/count mismatch')
    if len({item['image_id'] for item in records}) != len(records) or {item['image_id'] for item in records} != set(planned):
        raise ValueError('Original fixed subset image identity mismatch')
    archive_members = defaultdict(list)
    for item in audit.get('image_members', []):
        archive_members[Path(item['member']).name].append(item)
    for record in records:
        name = record.get('image_id')
        if not isinstance(name, str) or not re.fullmatch(r'IMG[0-9]{7}\.jpg', name):
            raise ValueError('Unsafe FracAtlas image name')
        if name not in original:
            raise ValueError('Selected image absent from original CSV')
        number, labels = original[name]
        selected = planned[name]
        if (record.get('original_labels') != labels or selected.get('original_labels') != labels or
                record.get('csv_row_number') != number or selected.get('csv_row_number') != number or
                record.get('source_id') != f'figshare:22363012:v7:{name}' or
                record.get('patient_id') is not None or record.get('evaluation_only') is not True or
                record.get('source_group') != 'fracatlas:figshare:22363012:v7:dataset' or
                record.get('image_path') != f'fracatlas-images/{name}' or record.get('archive') != selected.get('archive') or
                len(archive_members[name]) != 1 or record.get('archive') != archive_members[name][0]):
            raise ValueError('Selected reference differs from original CSV/archive locators')
    provenance = {
        'status': 'synthetic_fixture' if synthetic_fixture else 'original_figshare_subset_verified',
        'source_dataset': 'FracAtlas', 'article_id': 22363012, 'source_version': 7, 'source_file_id': FILE_ID,
        'source_url': 'https://doi.org/10.6084/m9.figshare.22363012.v7', 'license': 'cc-by-4.0',
        'source_files_sha256': hashes, 'original_csv_sha256': hashes[SOURCE_FILES[0]],
        'published_archive_md5': FILE_MD5, 'original_archive_md5_verified': False,
        'verification_scope': 'Pinned original CSV, original metadata and range receipts, selected member CRC and actual image SHA/pixels; not full ZIP verification',
        'evaluation_only': True, 'patient_identity_available': False,
        'raw_acquisition_sha256': hashes['fracatlas-acquisition.json']}
    return blobs, records, provenance


def _derive(records: list[dict], image_dir: Path, *, seed: int, provenance: dict) -> tuple[list, list, dict, dict]:
    images, issues, targets = {}, {}, {}
    for row in sorted(records, key=lambda item: item['image_id']):
        name, labels = row['image_id'], row['original_labels']
        path = _file(image_dir, name)
        raw = path.read_bytes()
        expected_sha = (row.get('integrity') or {}).get('sha256') or row.get('raw_sha256')
        if (not expected_sha or _sha(raw) != expected_sha or len(raw) != row['archive']['size'] or
                f'{zlib.crc32(raw) & 0xffffffff:08x}' != row['archive']['crc32']):
            raise ValueError('Selected original image integrity/member CRC mismatch')
        failures = []
        try:
            info = inspect_image(path, expected_sha)
        except (OSError, ValueError) as exc:
            if row.get('integrity'):
                raise ValueError('Previously decoded source image is now invalid') from exc
            failures.append('original_image_decode_failed')
            images[name] = {'image_name': name, 'sha256': expected_sha, 'pixel_sha256': None,
                            'pixel_digest_version': None, 'split': None}
        else:
            if info != row.get('integrity'):
                raise ValueError('Selected original normalized pixel identity mismatch')
            split = 'calibration' if int(digest([VERSION, seed, info['pixel_sha256']])[:16], 16) / 2**64 < .2 else 'holdout'
            images[name] = {'image_name': name, 'sha256': info['sha256'], 'pixel_sha256': info['pixel_sha256'],
                            'pixel_digest_version': info['pixel_digest_version'], 'split': split}
        if any(labels.get(field) not in ('0', '1') for field in COLUMNS if field not in ('image_id', 'fracture_count')):
            failures.append('nonbinary_source_fields')
        if labels['mixed'] != '0' or labels['multiscan'] != '0':
            failures.append('mixed_or_multiscan')
        regions = [field for field in REGIONS if labels[field] == '1']
        views = [field for field in VIEWS if labels[field] == '1']
        if len(regions) != 1 or regions[0] not in ('hand', 'leg'):
            failures.append('ambiguous_or_unsupported_region')
        if len(views) != 1:
            failures.append('ambiguous_projection')
        if row.get('btxrd_identity_matches'):
            failures.append('recorded_overlap_with_btxrd')
        issues[name] = failures
        targets[name] = {'body_region': regions[0] if len(regions) == 1 else None,
                         'projection': views[0] if len(views) == 1 else None}
    by_pixel = defaultdict(list)
    for name, image in images.items():
        if image['pixel_sha256'] is not None:
            by_pixel[image['pixel_sha256']].append(name)
    for names in by_pixel.values():
        if len(names) > 1:
            conflict = len({digest(targets[name]) for name in names}) > 1 or any(issues[name] for name in names)
            for name in names:
                if conflict:
                    issues[name].append('same_pixel_reference_conflict')
                elif name != min(names):
                    issues[name].append('same_pixel_duplicate_alias')
    references, cases = [], []
    for row in sorted(records, key=lambda item: item['image_id']):
        name, image = row['image_id'], images[row['image_id']]
        for task_id in ('body_region', 'projection'):
            ref_id = f'fracatlas-v7-{name}-{task_id}'
            reference = {'id': ref_id, 'source_id': row['source_id'], 'image_name': name,
                         'csv_row_number': row['csv_row_number'], 'original': row['original_labels'],
                         'split': image['split'], 'task_id': task_id, 'excluded_reasons': issues[name],
                         'reference_semantics': 'Original source label mapping; not independently medically validated'}
            references.append(reference)
            if issues[name]:
                continue
            label = targets[name][task_id]
            code, answer = MAPPING[task_id]['targets'][label]
            negative = MAPPING[task_id]['negative'][label]
            base = {'reference_id': ref_id, 'image_name': name, 'image_sha256': image['sha256'],
                    'pixel_sha256': image['pixel_sha256'], 'split': image['split'], 'task_id': task_id,
                    'question': MAPPING[task_id]['question'], 'reference_answer': answer, 'reference_target_code': code,
                    'reference_evaluation': 'original_source_reference', 'negative_type': task_id + '_conflict'}
            cases.extend([base | {'id': ref_id + '-positive', 'candidate_answer': answer, 'expected_accept': True, 'case_type': 'positive'},
                          base | {'id': ref_id + '-negative', 'candidate_answer': negative, 'expected_accept': False, 'case_type': task_id + '_conflict'}])
    manifest = {'version': VERSION, 'benchmark_type': BENCHMARK_TYPE, 'dataset': 'FracAtlas',
                'purpose': 'evaluation_only', 'seed': seed, 'calibration_fraction': .2,
                'images': [image for image in images.values() if image['pixel_sha256'] is not None],
                'undecodable_images': [image for image in images.values() if image['pixel_sha256'] is None],
                'provenance': provenance,
                'split_granularity': 'image and normalized pixel group; patient identity unavailable'}
    report = {'status': 'prepared', 'version': VERSION, 'benchmark_type': BENCHMARK_TYPE,
              'provenance': provenance, 'task': TASK, 'mapping_version': MAPPING_VERSION,
              'mapping_sha256': _mapping_digest(), 'recipe_binding': RECIPE_BINDING,
              'reference_rows': len(references), 'images': len(images), 'cases': len(cases),
              'cases_by_type': dict(Counter(case['case_type'] for case in cases)),
              'cases_by_task': dict(Counter(case['task_id'] for case in cases)),
              'images_by_split': dict(Counter(image['split'] or 'not_assigned' for image in images.values())),
              'excluded_images': {name: reasons for name, reasons in issues.items() if reasons},
              'case_digest': digest(cases), 'reference_digest': digest(references), 'manifest_digest': digest(manifest),
              'model_calls': 0, 'network_requests': 0, 'medical_ground_truth_validated': False,
              'limitations': [
                  'External fracture-domain radiographs measure only coarse body region and projection; no bone-tumor diagnosis validation.',
                  'Targets and definite alternatives derive from original one-hot source labels; source labels may still be imperfect.',
                  'Hand maps to upper limb and leg to lower limb; hip/shoulder, mixed and multiscan images are excluded.',
                  'Frontal remains frontal and does not imply AP versus PA.',
                  'False rejection/acceptance is relative to source-reference labels, not independent clinical truth.',
                  'Calibration/holdout isolate image pixels; missing patient IDs prevent a patient-level independence claim.',
                  'Only the downloaded fixed subset is audited for duplicate pixels; the full archive was not downloaded or MD5-verified.']}
    return references, cases, manifest, report


def verify_fracatlas_preparation(destination: Path) -> dict:
    destination = Path(destination).resolve(strict=True)
    report = read_json(_file(destination, 'preparation.json'))
    fixture = report.get('provenance', {}).get('status') == 'synthetic_fixture'
    _, records, provenance = _read_sources(destination / 'source', synthetic_fixture=fixture)
    manifest = read_json(_file(destination, 'identity_manifest.json'))
    if type(manifest.get('seed')) is not int:
        raise ValueError('Invalid prepared reference split seed')
    references, cases, expected_manifest, expected = _derive(records, destination / 'images', seed=manifest['seed'], provenance=provenance)
    if (report != expected or manifest != expected_manifest or
            read_json(_file(destination, 'references.json')) != references or read_json(_file(destination, 'cases.json')) != cases):
        raise ValueError('Prepared external reference integrity/rederivation mismatch')
    return report


def _publish(stage: Path, output: Path) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    operation = getattr(library, 'renameat2', None)
    if operation is None:
        raise RuntimeError('Atomic no-replace reference publication requires Linux renameat2')
    operation.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    operation.restype = ctypes.c_int
    if operation(-100, os.fsencode(stage), -100, os.fsencode(output), 1):
        code = ctypes.get_errno()
        if code in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError('Reference output exists; choose a new version')
        raise OSError(code, os.strerror(code), str(output))


def prepare_fracatlas_benchmark(raw_dir: Path, destination: Path, *, seed: int = 42,
                                work_dir: Path | None = None, synthetic_fixture: bool = False) -> dict:
    raw_dir, destination = Path(raw_dir).resolve(strict=True), Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Reference output exists; choose a new version')
    if destination.resolve().is_relative_to(raw_dir):
        raise ValueError('Reference output must be separate from raw source inputs')
    stage_parent = Path(work_dir).absolute() if work_dir is not None else destination.parent
    if stage_parent.resolve().is_relative_to(raw_dir):
        raise ValueError('Reference staging must be outside immutable raw inputs')
    blobs, records, provenance = _read_sources(raw_dir, synthetic_fixture=synthetic_fixture)
    references, cases, manifest, report = _derive(records, raw_dir / 'fracatlas-images', seed=seed, provenance=provenance)
    stage_parent.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + destination.name + '.staging-', dir=stage_parent))
    try:
        (stage / 'source').mkdir()
        (stage / 'images').mkdir()
        for name, data in blobs.items():
            (stage / 'source' / name).write_bytes(data)
        for row in records:
            shutil.copyfile(_file(raw_dir / 'fracatlas-images', row['image_id']), stage / 'images' / row['image_id'])
        for name, value in (('references.json', references), ('cases.json', cases),
                            ('identity_manifest.json', manifest), ('preparation.json', report)):
            write_json(stage / name, value)
        verify_fracatlas_preparation(stage)
        _publish(stage, destination)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    return report
