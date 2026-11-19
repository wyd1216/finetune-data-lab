"""Prepare a reusable, byte-preserving BTXRD source corpus from its local ZIP.

This is source-data engineering, not SFT generation or medical validation. It
requires the pinned official archive; no network, inference or training occurs.
The output is a new, atomically published directory. Invalid labels/pairings are
retained with explicit quarantine records rather than silently accepted/dropped.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Callable

from finetune_data_lab import btxrd
from finetune_data_lab.network import FetchError
from finetune_data_lab.quality import inspect_image
from finetune_data_lab.storage import write_json

CORPUS_VERSION = "btxrd-source-corpus-1"
EXPECTED_ROWS = 3746


def _sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def _publish(stage: Path, output: Path) -> None:
    """Atomic no-replace rename on Linux; never replace even an empty directory."""
    library = ctypes.CDLL(None, use_errno=True)
    operation = getattr(library, 'renameat2', None)
    if operation is None:
        raise RuntimeError('Atomic no-replace directory publication requires Linux renameat2')
    operation.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    operation.restype = ctypes.c_int
    if operation(-100, os.fsencode(stage), -100, os.fsencode(output), 1) != 0:
        code = ctypes.get_errno()
        if code in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError('Output already exists; original assets will not be overwritten')
        raise OSError(code, os.strerror(code), str(output))


def _issues_for_labels(row: dict[str, str]) -> tuple[str | None, list[str]]:
    try:
        category = btxrd._class_name(row)
    except FetchError as exc:
        return None, [str(exc)]
    # Literal source classes only. Do not relabel diagnoses or infer new truth.
    if category == 'benign' and row['other mt'] == '1':
        return category, ['Original benign label conflicts with malignant subtype label']
    if category == 'malignant' and row['other bt'] == '1':
        return category, ['Original malignant label conflicts with benign subtype label']
    return category, []


def prepare_corpus(archive_path: Path, output: Path, *,
                   progress: Callable[[dict], None] | None = None) -> dict:
    archive_path = Path(archive_path).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError('Output already exists; choose a new corpus version/directory')
    if not archive_path.is_file():
        raise ValueError('Archive must be a regular local file')
    original_stat = archive_path.stat()
    size, md5, sha = btxrd._hash_file(archive_path)
    if size != btxrd._PIN.size or md5 != btxrd._PIN.md5:
        raise ValueError('Local archive does not match pinned original BTXRD size/MD5')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + output.name + '.staging-', dir=output.parent))
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = btxrd._safe_members(archive)
            if btxrd.TABLE_MEMBER not in members:
                raise ValueError('Original BTXRD annotation workbook is absent')
            table = archive.read(members[btxrd.TABLE_MEMBER])
            rows = btxrd._table_rows(table)
            if len(rows) != EXPECTED_ROWS:
                raise ValueError(f'Expected {EXPECTED_ROWS} original annotation rows, observed {len(rows)}')
            (stage / 'dataset.xlsx').write_bytes(table)
            ids = Counter(row['image_id'] for _, row in rows)
            images = {}
            annotations = {}
            quarantine = []
            extracted_members = {btxrd.TABLE_MEMBER}
            image_members = [name for name in members if re.fullmatch(r'BTXRD/images/IMG[0-9]{6}\.(?:jpeg|jpg)', name)]
            annotation_members = [name for name in members if re.fullmatch(r'BTXRD/Annotations/IMG[0-9]{6}\.json', name)]
            (stage / 'images').mkdir()
            (stage / 'annotations').mkdir()
            for index, member in enumerate(sorted(image_members), 1):
                filename = Path(member).name
                target = stage / 'images' / filename
                target.write_bytes(archive.read(members[member]))
                extracted_members.add(member)
                error = None
                try:
                    info = inspect_image(target)
                    if info['format'] != 'JPEG':
                        raise ValueError('Original image member is not JPEG')
                except (ValueError, OSError) as exc:
                    info = {'sha256': _sha(target), 'bytes': target.stat().st_size}
                    error = str(exc)
                    quarantine.append({'stage': 'image_integrity', 'image_id': filename,
                                       'archive_member': member, 'reason': error})
                images[filename] = {'path': target.relative_to(stage).as_posix(), 'archive_member': member,
                                    'integrity': info, 'valid': error is None}
                if filename not in ids:
                    quarantine.append({'stage': 'pairing', 'image_id': filename,
                                       'reason': 'Original image has no annotation table row'})
                if progress is not None and (index % 250 == 0 or index == len(image_members)):
                    progress({'phase': 'images', 'processed': index, 'total': len(image_members)})
            stems = {}
            for name in images:
                stems.setdefault(Path(name).stem, []).append(name)
            for member in sorted(annotation_members):
                filename = Path(member).name
                target = stage / 'annotations' / filename
                raw = archive.read(members[member])
                target.write_bytes(raw)
                extracted_members.add(member)
                paired = stems.get(Path(filename).stem, [])
                errors = []
                if len(paired) != 1:
                    errors.append('Original region annotation has no unique matching image')
                else:
                    try:
                        annotation = json.loads(raw)
                        image = images[paired[0]]
                        info = image['integrity']
                        if (annotation.get('imagePath') != paired[0] or not image['valid'] or
                                annotation.get('imageWidth') != info.get('width') or
                                annotation.get('imageHeight') != info.get('height')):
                            errors.append('Original region annotation imagePath/dimensions do not match JPEG')
                        if not isinstance(annotation.get('shapes'), list):
                            errors.append('Original region annotation shapes structure is not a list')
                    except (ValueError, AttributeError, TypeError) as exc:
                        errors.append('Original region annotation JSON is invalid: ' + str(exc))
                annotations[Path(filename).stem] = {
                    'path': target.relative_to(stage).as_posix(), 'archive_member': member,
                    'sha256': hashlib.sha256(raw).hexdigest(), 'pairing_valid': not errors,
                    'geometry_status': 'preserved original coordinates; not medically validated'}
                quarantine.extend({'stage': 'region_annotation_pairing', 'annotation': filename, 'reason': error}
                                  for error in errors)
            classes, valid_classes = Counter(), Counter()
            subtype_cross_counts = {label: Counter() for label in btxrd.DIAGNOSES}
            multi_subtype_rows = []
            normal_rows = []
            for number, labels in rows:
                identifier = labels['image_id']
                category, errors = _issues_for_labels(labels)
                if category:
                    classes[category] += 1
                    active_subtypes = [label for label in btxrd.DIAGNOSES if labels[label] == '1']
                    for label in active_subtypes:
                        subtype_cross_counts[label][category] += 1
                    if len(active_subtypes) > 1:
                        multi_subtype_rows.append({'image_id': identifier, 'table_row': number,
                                                   'source_class': category, 'subtypes': active_subtypes})
                if ids[identifier] > 1:
                    errors.append('Duplicate original image_id; patient identity cannot be inferred')
                if identifier not in images:
                    errors.append('Original table row has no exactly paired image member')
                elif not images[identifier]['valid']:
                    errors.append('Original JPEG failed integrity/decode validation')
                region = annotations.get(Path(identifier).stem)
                if region and not region['pairing_valid']:
                    errors.append('Original region annotation failed image pairing validation')
                # Original tumor rows are expected to carry a region annotation;
                # absence is a pairing defect, not a reason to invent a region.
                if labels.get('tumor') == '1' and region is None:
                    errors.append('Original tumor row is missing its region annotation')
                quarantine.extend({'stage': 'row_validation', 'table_row': number,
                                   'image_id': identifier, 'reason': error} for error in errors)
                if not errors:
                    valid_classes[category] += 1
                normal_rows.append({
                    'source_id': f'figshare:27865398:v1:{identifier}', 'image_id': identifier,
                    'source_url': btxrd.PUBLIC_URL, 'license': 'cc-by-4.0',
                    'table_path': 'dataset.xlsx', 'table_archive_member': btxrd.TABLE_MEMBER,
                    'table_sheet': 'sheet1', 'table_row': number,
                    'original_labels': labels, 'source_class': category,
                    'label_semantics': 'dataset reference annotation; not an independently verified visual diagnosis',
                    'image': images.get(identifier), 'region_annotation': region,
                    'validation_status': 'quarantined' if errors else 'source_structure_valid',
                    'validation_errors': errors, 'patient_id': None, 'split': None,
                    'source_group': btxrd.GROUP_ID, 'isolation_granularity': 'dataset (patient identity unavailable)',
                    'supervision_status': 'original source labels only; no AI labels or generated clinical report'})
            with (stage / 'source_annotations.jsonl').open('w', encoding='utf-8') as stream:
                for item in normal_rows:
                    stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + '\n')
            with (stage / 'quarantine.jsonl').open('w', encoding='utf-8') as stream:
                for item in quarantine:
                    stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + '\n')
            after_stat = archive_path.stat()
            if (original_stat.st_size, original_stat.st_mtime_ns, original_stat.st_ino) != (
                    after_stat.st_size, after_stat.st_mtime_ns, after_stat.st_ino):
                raise ValueError('Original archive changed during corpus preparation')
            summary = {
                'corpus_version': CORPUS_VERSION, 'source_dataset': 'BTXRD', 'source_version': 'Figshare 27865398 v1',
                'status': 'source_corpus_validated' if not quarantine else 'source_corpus_with_quarantine',
                'original_rows': len(rows), 'expected_original_rows': EXPECTED_ROWS,
                'images': len(images), 'decoded_valid_images': sum(value['valid'] for value in images.values()),
                'region_annotations': len(annotations),
                'paired_valid_region_annotations': sum(value['pairing_valid'] for value in annotations.values()),
                'class_counts': dict(classes), 'structurally_valid_class_counts': dict(valid_classes),
                'source_annotation_audit': {
                    'subtype_by_source_class': {key: dict(value) for key, value in subtype_cross_counts.items()},
                    'multiple_subtype_rows': multi_subtype_rows,
                    'interpretation': 'Original cross-tabulation; no subtype was medically reclassified'},
                'structurally_valid_rows': sum(value['validation_status'] == 'source_structure_valid' for value in normal_rows),
                'quarantined_rows': sum(value['validation_status'] == 'quarantined' for value in normal_rows),
                'quarantine_events': len(quarantine), 'table_sha256': hashlib.sha256(table).hexdigest(),
                'source_group': btxrd.GROUP_ID, 'patient_identity_available': False, 'official_split_available': False,
                'training_split_created': False, 'model_calls': 0, 'network_requests': 0,
                'medical_ground_truth_validated': False, 'geometry_medically_validated': False,
                'limitations': [
                    'Original dataset class labels are preserved; engineering checks do not establish medical truth.',
                    'Histological subtype and malignancy labels are not proof of visual identifiability in one JPEG.',
                    'No reliable patient ID or official split is present; all data share one conservative dataset group.',
                    'Center, age and gender remain original source metadata; they do not identify a patient.',
                    'Region coordinates are preserved; only file and imagePath/dimension pairing are checked.',
                    'This is an original source corpus, not an accepted SFT dataset or evidence of training benefit.'],
                'ignored_archive_members': sorted(name for name in members
                                                 if name not in extracted_members and not members[name].is_dir())}
            write_json(stage / 'summary.json', summary)
            files = [{'path': path.relative_to(stage).as_posix(), 'bytes': path.stat().st_size, 'sha256': _sha(path)}
                     for path in sorted(stage.rglob('*')) if path.is_file()]
            manifest = {
                'corpus_version': CORPUS_VERSION, 'source_url': btxrd.PUBLIC_URL, 'license': 'cc-by-4.0',
                'source_archive': {'path': str(archive_path), 'bytes': size, 'md5': md5, 'sha256': sha,
                                   'download_url': btxrd.DOWNLOAD_URL,
                                   'checksum_reference': 'size/MD5 pinned to original Figshare v1; SHA256 computed locally'},
                'producer': {'script': 'scripts/prepare_btxrd_corpus.py', 'script_sha256': _sha(Path(__file__)),
                             'source_adapter_policy': btxrd.BTXRD_POLICY_VERSION,
                             'source_adapter_sha256': _sha(Path(btxrd.__file__))},
                'summary': summary, 'files': files,
                'manifest_scope': 'Every output file except this self-referential source_manifest.json',
                'files_sha256': hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}
            write_json(stage / 'source_manifest.json', manifest)
        _publish(stage, output)
        return summary
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True, help='Already downloaded original BTXRD.zip')
    parser.add_argument('--output', type=Path, required=True, help='New corpus output directory; never overwritten')
    args = parser.parse_args()
    import sys
    summary = prepare_corpus(args.archive, args.output,
                             progress=lambda event: print(json.dumps(event), file=sys.stderr, flush=True))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
