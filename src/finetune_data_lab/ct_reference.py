"""Bounded, evaluation-only BSTT_CT MHD/RAW/NRRD spatial reference import.

Only the observed numeric formats are supported. No pickle, downloaded code,
clinical negative labels, patient inference or implicit HU calibration is used.
"""
from __future__ import annotations

import csv
import ctypes
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile
import zlib

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION

from .quality import inspect_image
from .storage import digest, read_json, write_json

VERSION = 'bstt-ct-spatial-reference-2'
CONVERSION_VERSION = 'source-intensity-linear-window-1'
MAX_VOXELS = 32_000_000
MAX_RAW_BYTES = 64_000_000
MAX_HEADER_BYTES = 65_536
WINDOW = {'level': -600.0, 'width': 1500.0, 'units': 'original source intensity units; HU calibration unverified',
          'formula': 'floor(255 * clip((value - (level - width/2)) / width, 0, 1) + 0.5)',
          'spatial_processing': 'native source-z plane; no crop, resize, reorientation, resampling or mask overlay'}
_NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')
_UID = re.compile(r'[0-9]+(?:\.[0-9]+){1,}')
_SHA = re.compile(r'[a-f0-9]{64}')
_CSV_FIELDS = ('seriesuid', 'coordX', 'coordY', 'coordZ', 'diameter_mm')
_PIN = {'Annotation.csv': (80280, '721a886da1e05ddcc5d46c8c4ca121d1'),
        'Annotation.zip': (253732, '52699002350f7ae00453aeeaf9508193'),
        'Image.zip': (6848782253, '9a9b9b2f3ef55e97c07c4cc53a33a9ff')}


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _read(root: Path, name: str, maximum: int) -> bytes:
    if not isinstance(name, str) or not name or Path(name).name != name or '\\' in name or '\x00' in name:
        raise ValueError('Unsafe local CT source filename')
    path = root / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError(f'Missing, nonregular or oversized CT source: {name}')
    with path.open('rb') as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError('CT source exceeds its byte limit')
    return data


def _numbers(text: str, count: int, *, integers: bool = False, bound: float = 1_000_000) -> list:
    tokens = text.split()
    if len(tokens) != count or any(not _NUMBER.fullmatch(value) for value in tokens):
        raise ValueError('Unsupported numeric CT header value')
    result = []
    for token in tokens:
        value = float(token)
        if not math.isfinite(value) or abs(value) > bound or (integers and not re.fullmatch(r'[+-]?\d+', token)):
            raise ValueError('Nonfinite, oversized or nonintegral CT value')
        result.append(int(token) if integers else value)
    return result


def _dimensions(value: str) -> tuple[int, int, int]:
    dims = tuple(_numbers(value, 3, integers=True, bound=1024))
    if any(size < 1 for size in dims) or math.prod(dims) > MAX_VOXELS:
        raise ValueError('CT geometry exceeds voxel limits')
    return dims


def _mhd(raw: bytes, uid: str) -> dict:
    if len(raw) > MAX_HEADER_BYTES:
        raise ValueError('Oversized MHD header')
    fields = {}
    for line in raw.decode('ascii').splitlines():
        if not line.strip():
            continue
        if '=' not in line:
            raise ValueError('Unsupported MHD header line')
        key, value = (item.strip() for item in line.split('=', 1))
        if key in fields:
            raise ValueError('Duplicate MHD header field')
        fields[key] = value
    required = {'ObjectType', 'NDims', 'BinaryData', 'BinaryDataByteOrderMSB', 'CompressedData',
                'TransformMatrix', 'Offset', 'CenterOfRotation', 'AnatomicalOrientation', 'ElementSpacing',
                'DimSize', 'ElementType', 'ElementDataFile'}
    if set(fields) != required:
        raise ValueError('Unknown or missing MHD structure')
    fixed = {'ObjectType': 'Image', 'NDims': '3', 'BinaryData': 'True', 'BinaryDataByteOrderMSB': 'False',
             'CompressedData': 'False', 'AnatomicalOrientation': 'RAI', 'ElementType': 'MET_SHORT',
             'ElementDataFile': uid + '.raw'}
    if any(fields[key] != value for key, value in fixed.items()):
        raise ValueError('Unsupported MHD type, byte order, encoding or file reference')
    if _numbers(fields['CenterOfRotation'], 3) != [0, 0, 0]:
        raise ValueError('Nonzero MHD center of rotation unsupported')
    dims = _dimensions(fields['DimSize'])
    spacing = np.array(_numbers(fields['ElementSpacing'], 3, bound=100), dtype=np.float64)
    origin = np.array(_numbers(fields['Offset'], 3), dtype=np.float64)
    # MetaIO serializes direction axes consecutively (column-major), as read by
    # ITK MetaImageIO::ReadImageInformation. A default row-major reshape would
    # transpose non-symmetric rotations while leaving identity fixtures intact.
    direction = np.array(_numbers(fields['TransformMatrix'], 9, bound=1), dtype=np.float64).reshape(3, 3, order='F')
    if np.any(spacing <= 0) or not np.allclose(direction.T @ direction, np.eye(3), atol=1e-6, rtol=0):
        raise ValueError('Invalid spacing or nonorthonormal MHD direction matrix')
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = direction @ np.diag(spacing)
    affine[:3, 3] = origin
    return {'dimensions_xyz': list(dims), 'spacing_xyz_mm': spacing.tolist(), 'origin_xyz_mm': origin.tolist(),
            'direction': direction.tolist(), 'voxel_to_world_lps_mm': affine.tolist(),
            'world_lps_mm_to_voxel': np.linalg.inv(affine).tolist(),
            'physical_space': 'NRRD-declared LPS; MHD full numeric transform must match',
            'array_order': 'z,y,x; x contiguous', 'raw_dtype': '<i2',
            'transform_matrix_serialization': 'MetaIO column-major direction axes',
            'source_anatomical_orientation_metadata': fields['AnatomicalOrientation']}


def _vector(text: str) -> list[float]:
    if not re.fullmatch(r'\([^()]+\)', text):
        raise ValueError('Invalid NRRD numeric vector')
    return _numbers(text[1:-1].replace(',', ' '), 3)


def _nrrd(raw: bytes, geometry: dict) -> np.ndarray:
    boundary = raw.find(b'\n\n')
    if not 0 < boundary <= MAX_HEADER_BYTES:
        raise ValueError('Missing or oversized NRRD header')
    lines = raw[:boundary].decode('ascii').splitlines()
    if not lines or lines[0] != 'NRRD0004':
        raise ValueError('Only observed NRRD0004 structure is supported')
    fields = {}
    for line in lines[1:]:
        if not line or line.startswith('#'):
            continue
        if ':' not in line or len(line) > 16384:
            raise ValueError('Unsupported NRRD field')
        key, value = line.split(':', 1)
        if key in fields:
            raise ValueError('Duplicate NRRD field')
        fields[key] = value[1:] if value.startswith('=') else value.strip()
    standard = {'type', 'dimension', 'space', 'sizes', 'space directions', 'kinds', 'encoding', 'space origin'}
    metadata = {'Segment0_Color', 'Segment0_ColorAutoGenerated', 'Segment0_Extent', 'Segment0_ID',
                'Segment0_LabelValue', 'Segment0_Layer', 'Segment0_Name', 'Segment0_NameAutoGenerated', 'Segment0_Tags',
                'Segmentation_ContainedRepresentationNames', 'Segmentation_ConversionParameters',
                'Segmentation_MasterRepresentation', 'Segmentation_ReferenceImageExtentOffset'}
    if set(fields) != standard | metadata:
        raise ValueError('Unknown/missing NRRD structure or multiple segment layers')
    fixed = {'type': 'unsigned char', 'dimension': '3', 'space': 'left-posterior-superior',
             'kinds': 'domain domain domain', 'encoding': 'gzip', 'Segment0_LabelValue': '1', 'Segment0_Layer': '0',
             'Segmentation_MasterRepresentation': 'Binary labelmap', 'Segmentation_ReferenceImageExtentOffset': '0 0 0'}
    if any(fields[key] != value for key, value in fixed.items()):
        raise ValueError('Unsupported NRRD type, coordinate system, encoding or labels')
    dims = _dimensions(fields['sizes'])
    if list(dims) != geometry['dimensions_xyz']:
        raise ValueError('MHD/NRRD dimensions mismatch')
    vectors = re.findall(r'\([^()]+\)', fields['space directions'])
    if len(vectors) != 3 or ' '.join(vectors) != fields['space directions']:
        raise ValueError('Unsupported NRRD direction vectors')
    steps = np.array([_vector(value) for value in vectors], dtype=np.float64).T
    affine = np.array(geometry['voxel_to_world_lps_mm'])
    if (not np.allclose(steps, affine[:3, :3], atol=1e-6, rtol=0) or
            not np.allclose(_vector(fields['space origin']), affine[:3, 3], atol=1e-6, rtol=0)):
        raise ValueError('MHD/NRRD full physical affine mismatch')
    count = math.prod(dims)
    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        payload = decompressor.decompress(raw[boundary + 2:], count + 1)
    except zlib.error as exc:
        raise ValueError('Invalid original NRRD gzip stream') from exc
    if len(payload) != count or not decompressor.eof or decompressor.unused_data or decompressor.unconsumed_tail:
        raise ValueError('NRRD gzip length, trailing stream or decompression limit mismatch')
    mask = np.frombuffer(payload, dtype=np.uint8).reshape(dims[::-1])
    if np.any(mask > 1) or not np.any(mask):
        raise ValueError('Only a nonempty binary 0/1 reference mask is supported')
    extent = _numbers(fields['Segment0_Extent'], 6, integers=True, bound=1024)
    # Axis projections keep memory bounded even for a dense, untrusted mask;
    # np.nonzero(mask) could allocate three int64 arrays per positive voxel.
    actual_extent = []
    for axis in (2, 1, 0):
        occupied = np.flatnonzero(np.any(mask, axis=tuple(other for other in range(3) if other != axis)))
        actual_extent.extend((int(occupied[0]), int(occupied[-1])))
    if extent != actual_extent:
        raise ValueError('NRRD segment extent disagrees with actual mask')
    return mask


def _sources(root: Path, *, synthetic_fixture: bool) -> tuple[dict[str, bytes], dict]:
    meta_raw = _read(root, 'zenodo-record.json', 2_000_000)
    acquisition_raw = _read(root, 'acquisition.json', 2_000_000)
    metadata, acquisition = json.loads(meta_raw), json.loads(acquisition_raw)
    uid = acquisition.get('series_uid')
    if not isinstance(uid, str) or len(uid) > 200 or not _UID.fullmatch(uid):
        raise ValueError('Invalid original CT series UID')
    if (metadata.get('id') != 18862454 or metadata.get('metadata', {}).get('license', {}).get('id') != 'cc-by-4.0' or
            acquisition.get('record_id') != 18862454 or acquisition.get('member_crc_verified') is not True or
            acquisition.get('original_archive_md5_verified') is not False or
            acquisition.get('purpose') != 'evaluation_only_reference_discovery'):
        raise ValueError('Unsupported CT source record/license/acquisition identity')
    blobs = {'zenodo-record.json': meta_raw, 'acquisition.json': acquisition_raw,
             'Annotation.csv': _read(root, 'Annotation.csv', 2_000_000),
             'Annotation.zip': _read(root, 'Annotation.zip', 10_000_000),
             uid + '.mhd': _read(root, uid + '.mhd', MAX_HEADER_BYTES),
             uid + '.raw': _read(root, uid + '.raw', MAX_RAW_BYTES),
             uid + '.seg.nrrd': _read(root, uid + '.seg.nrrd', 10_000_000)}
    files = {item['key']: item for item in metadata.get('files', [])}
    for name, (size, md5) in _PIN.items():
        item = files.get(name, {})
        if not synthetic_fixture and (item.get('size') != size or item.get('checksum') != 'md5:' + md5):
            raise ValueError('Pinned original CT release file metadata mismatch')
        if name != 'Image.zip' and (item.get('size') != len(blobs[name]) or item.get('checksum') != 'md5:' + hashlib.md5(blobs[name]).hexdigest()):
            raise ValueError('Original CT annotation file size/MD5 mismatch')
    members = acquisition.get('members', [])
    if not isinstance(members, list) or len(members) != 2:
        raise ValueError('Expected exactly the acquired original MHD/RAW member receipts')
    for suffix in ('.mhd', '.raw'):
        name = uid + suffix
        matches = [item for item in members if item.get('local_path') == name and item.get('member') == 'Image/' + name]
        if len(matches) != 1:
            raise ValueError('CT original source member locator mismatch')
        member, raw = matches[0], blobs[name]
        if (member.get('uncompressed_size') != len(raw) or member.get('sha256') != _sha(raw) or
                member.get('zip_crc32') != f'{zlib.crc32(raw) & 0xffffffff:08x}'):
            raise ValueError('CT source member SHA/CRC mismatch')
    receipts = acquisition.get('http_receipts', [])
    for name, url in [('zenodo-record.json', 'https://zenodo.org/api/records/18862454'),
                      ('Annotation.csv', files['Annotation.csv'].get('links', {}).get('self')),
                      ('Annotation.zip', files['Annotation.zip'].get('links', {}).get('self'))]:
        matching = [item for item in receipts if item.get('url') == url and item.get('status') == 200 and item.get('range') is None]
        if len(matching) != 1 or matching[0].get('bytes') != len(blobs[name]) or matching[0].get('sha256') != _sha(blobs[name]):
            raise ValueError('CT source HTTP receipt binding mismatch')
    image_url = 'https://zenodo.org/api/records/18862454/files/Image.zip/content'
    ranged = [item for item in receipts if item.get('url') == image_url]
    if not ranged:
        raise ValueError('Missing original CT partial ZIP range provenance')
    for item in ranged:
        match = re.fullmatch(r'bytes=(\d+)-(\d+)', item.get('range', ''))
        if (not match or item.get('status') != 206 or int(match[2]) >= files['Image.zip']['size'] or int(match[2]) < int(match[1]) or
                item.get('bytes') != int(match[2]) - int(match[1]) + 1 or
                item.get('content_range') != f'bytes {match[1]}-{match[2]}/{files["Image.zip"]["size"]}' or
                not _SHA.fullmatch(item.get('sha256', ''))):
            raise ValueError('Invalid CT ZIP range receipt')
    with zipfile.ZipFile(io.BytesIO(blobs['Annotation.zip'])) as archive:
        entries = archive.infolist()
        if len(entries) > 200 or len({item.filename for item in entries}) != len(entries):
            raise ValueError('Oversized or ambiguous annotation ZIP')
        name = 'Annotation/' + uid + '.seg.nrrd'
        matches = [item for item in entries if item.filename == name]
        if len(matches) != 1 or matches[0].file_size > 10_000_000 or matches[0].flag_bits & 1:
            raise ValueError('Unsupported original NRRD archive member')
        member = matches[0]
        nrrd = archive.read(member)
        if nrrd != blobs[uid + '.seg.nrrd']:
            raise ValueError('Local NRRD differs from original annotation ZIP member')
        nrrd_receipt = {'member': name, 'sha256': _sha(nrrd), 'zip_crc32': f'{member.CRC:08x}', 'uncompressed_size': len(nrrd)}
    provenance = {'status': 'synthetic_fixture' if synthetic_fixture else 'original_zenodo_subset_verified',
                  'record_id': 18862454, 'source_url': 'https://zenodo.org/records/18862454', 'license': 'cc-by-4.0',
                  'series_uid': uid, 'patient_id': None, 'source_group': 'bstt_ct:zenodo:18862454:dataset',
                  'source_sha256': {name: _sha(raw) for name, raw in blobs.items()},
                  'original_image_archive_md5_verified': False, 'annotation_files_md5_verified': True,
                  'image_member_receipts': members, 'nrrd_member_receipt': nrrd_receipt}
    return blobs, provenance


def _derive(blobs: dict[str, bytes], provenance: dict, max_slices: int) -> tuple[np.ndarray, np.ndarray, list, list, dict]:
    if type(max_slices) is not int or not 1 <= max_slices <= 32:
        raise ValueError('max_slices must be between 1 and 32')
    uid = provenance['series_uid']
    geometry = _mhd(blobs[uid + '.mhd'], uid)
    dims = geometry['dimensions_xyz']
    if len(blobs[uid + '.raw']) != math.prod(dims) * 2:
        raise ValueError('RAW length does not match MHD dimensions and int16 type')
    volume = np.frombuffer(blobs[uid + '.raw'], dtype='<i2').reshape(tuple(dims[::-1]))
    mask = _nrrd(blobs[uid + '.seg.nrrd'], geometry)
    reader = csv.DictReader(io.StringIO(blobs['Annotation.csv'].decode('utf-8-sig')))
    if tuple(reader.fieldnames or ()) != _CSV_FIELDS:
        raise ValueError('Unsupported original CT CSV schema')
    inverse = np.array(geometry['world_lps_mm_to_voxel'])
    references = []
    for number, row in enumerate(reader, 2):
        if number > 50_000 or set(row) != set(_CSV_FIELDS) or not _UID.fullmatch(row['seriesuid']):
            raise ValueError('Unsupported or oversized CT annotation CSV')
        values = _numbers(' '.join(row[field] for field in ('coordX', 'coordY', 'coordZ', 'diameter_mm')), 4)
        if values[3] <= 0:
            raise ValueError('Original reference diameter must be positive')
        if row['seriesuid'] != uid:
            continue
        voxel = (inverse @ np.array([*values[:3], 1]))[:3]
        if np.any(voxel < 0) or np.any(voxel > np.array(dims) - 1):
            raise ValueError('CSV world reference lies outside the CT volume')
        rounded = np.rint(voxel).astype(np.int64)
        if mask[tuple(rounded[::-1])] != 1:
            raise ValueError('CSV reference center is unsupported by the original paired mask')
        references.append({'id': f'bstt-ct-{uid}-csv-{number}', 'csv_row_number': number, 'original': row,
                           'world_lps_xyz_mm': values[:3], 'voxel_xyz_continuous': voxel.tolist(),
                           'voxel_xyz_nearest': rounded.tolist(), 'nearest_voxel_rule': 'round-to-nearest, ties-to-even',
                           'source_z_index': int(rounded[2]), 'source_mask_at_nearest_voxel': 1,
                           'original_diameter_mm': values[3], 'diameter_independently_validated': False})
    if not references:
        raise ValueError('No original CSV references for the acquired CT series')
    candidates = sorted({row['source_z_index'] for row in references})
    count = min(max_slices, len(candidates))
    chosen = ([candidates[len(candidates) // 2]] if count == 1 else
              [candidates[index * (len(candidates) - 1) // (count - 1)] for index in range(count)])
    affine = np.array(geometry['voxel_to_world_lps_mm'])
    slices = []
    for index in chosen:
        origin = (affine @ np.array([0, 0, index, 1]))[:3]
        corners = [(affine @ np.array([x, y, index, 1]))[:3].tolist()
                   for x, y in ((0, 0), (dims[0] - 1, 0), (0, dims[1] - 1), (dims[0] - 1, dims[1] - 1))]
        slices.append({'source_z_index': index, 'image': f'images/slice-{index:04d}.png',
                       'reference_mask': f'reference_masks/slice-{index:04d}.png',
                       'png_column_to_voxel_axis': 'x', 'png_row_to_voxel_axis': 'y',
                       'pixel_0_0_world_lps_mm': origin.tolist(), 'column_step_lps_mm': affine[:3, 0].tolist(),
                       'row_step_lps_mm': affine[:3, 1].tolist(), 'corners_lps_mm': corners,
                       'reference_ids': [row['id'] for row in references if row['source_z_index'] == index]})
    report = {'status': 'spatial_pairing_verified', 'version': VERSION, 'conversion_version': CONVERSION_VERSION,
              'purpose': 'evaluation_only', 'provenance': provenance, 'geometry': geometry,
              'source_intensity_window': WINDOW, 'requested_max_slices': max_slices, 'selected_slices': len(slices),
              'selection_policy': 'uniform deterministic indices among sorted CSV-center source-z planes; no performance selection',
              'reference_centers': len(references), 'mask_positive_voxels': int(np.count_nonzero(mask)),
              'references_sha256': digest(references), 'slice_mapping_sha256': digest(slices),
              'raw_mask_sidecar': 'source/' + uid + '.seg.nrrd', 'model_calls': 0, 'network_requests': 0,
              'patient_identity_available': False, 'clinical_negative_labels_created': False,
              'hu_calibration_verified': False, 'medical_ground_truth_validated': False,
              'limitations': ['One source series is not one verified patient or an independent clinical cohort.',
                             'Complete MHD/NRRD numeric affine and CSV-to-mask pairing are engineering checks, not medical truth.',
                             'Mask absence is not clinical absence of nodules; no negative diagnostic labels are created.',
                             'Original diameter values are retained without independently validating 3D physical diameter.',
                             'Windowing applies fixed source-intensity values; absolute HU calibration has not been established.',
                             'Reference masks and coordinates are evaluation sidecars and must not be passed as hidden-answer image inputs.',
                             'Full Image.zip was not downloaded or MD5-verified; selected members and annotation files are bound to receipts.']}
    return volume, mask, references, slices, report


def _pixels(slice_array: np.ndarray) -> np.ndarray:
    lower = WINDOW['level'] - WINDOW['width'] / 2
    scaled = np.clip((slice_array.astype(np.float64) - lower) / WINDOW['width'], 0, 1)
    return np.floor(scaled * 255 + .5).astype(np.uint8)


def _file_manifest(root: Path) -> list[dict]:
    return [{'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size, 'sha256': _sha(path.read_bytes())}
            for path in sorted(root.rglob('*')) if path.is_file() and path.name != 'manifest.json']


def verify_ct_reference(output: Path) -> dict:
    output = Path(output).resolve(strict=True)
    manifest = json.loads(_read(output, 'manifest.json', 2_000_000))
    if manifest.get('version') != VERSION or manifest.get('conversion_version') != CONVERSION_VERSION or manifest.get('purpose') != 'evaluation_only':
        raise ValueError('Unsupported CT preparation version/purpose')
    entries = manifest.get('files')
    if not isinstance(entries, list) or manifest.get('files_sha256') != digest(entries):
        raise ValueError('CT preparation file-list digest mismatch')
    seen = set()
    for entry in entries:
        name = entry.get('path')
        if not isinstance(name, str) or Path(name).is_absolute() or '\\' in name or any(part in ('', '.', '..') for part in name.split('/')) or name in seen:
            raise ValueError('Unsafe or duplicate prepared CT file path')
        seen.add(name)
        path = output / name
        if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(output)) or not path.is_file():
            raise ValueError('Invalid prepared CT file')
        if path.stat().st_size != entry.get('bytes') or _sha(path.read_bytes()) != entry.get('sha256'):
            raise ValueError('Prepared CT file checksum mismatch')
    actual = {path.relative_to(output).as_posix() for path in output.rglob('*') if path.is_file() or path.is_symlink()}
    if actual != seen | {'manifest.json'}:
        raise ValueError('Prepared CT file set mismatch')
    report = read_json(output / 'preparation.json')
    blobs, provenance = _sources(output / 'source', synthetic_fixture=report.get('provenance', {}).get('status') == 'synthetic_fixture')
    volume, mask, references, slices, expected = _derive(blobs, provenance, report.get('requested_max_slices'))
    if report != expected or read_json(output / 'references.json') != references or read_json(output / 'slice_mapping.json') != slices:
        raise ValueError('Prepared CT references/geometry/conversion rederivation mismatch')
    if (manifest.get('model_input_paths') != [item['image'] for item in slices] or
            manifest.get('reference_only_paths') != ['references.json', 'slice_mapping.json', report['raw_mask_sidecar'],
                                                       *[item['reference_mask'] for item in slices]]):
        raise ValueError('CT model-input/reference-sidecar separation mismatch')
    identities = []
    for item in slices:
        for key, pixels in (('image', _pixels(volume[item['source_z_index']])),
                            ('reference_mask', mask[item['source_z_index']])):
            with Image.open(output / item[key]) as image:
                if image.format != 'PNG' or image.mode != 'L' or not np.array_equal(np.asarray(image), pixels):
                    raise ValueError('Prepared CT image/mask pixels differ from original numeric source')
        info = inspect_image(output / item['image'])
        identities.append({'image_name': Path(item['image']).name, 'sha256': info['sha256'],
                           'pixel_sha256': info['pixel_sha256'], 'source_z_index': item['source_z_index']})
    expected_identity = {'version': VERSION, 'dataset': 'BSTT_CT derived source planes', 'purpose': 'evaluation_only',
                         'images': identities, 'source_group': provenance['source_group'],
                         'patient_identity_available': False, 'provenance': provenance}
    if read_json(output / 'identity_manifest.json') != expected_identity:
        raise ValueError('CT derived image exclusion identity mismatch')
    return report


def _publish(stage: Path, output: Path) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    operation = getattr(library, 'renameat2', None)
    if operation is None:
        raise RuntimeError('Atomic no-replace CT publication requires Linux renameat2')
    operation.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    operation.restype = ctypes.c_int
    if operation(-100, os.fsencode(stage), -100, os.fsencode(output), 1):
        code = ctypes.get_errno()
        if code in (errno.EEXIST, errno.ENOTEMPTY):
            raise FileExistsError('CT reference output exists; choose a new version')
        raise OSError(code, os.strerror(code), str(output))


def prepare_ct_reference(raw_dir: Path, output: Path, *, max_slices: int = 12,
                         work_dir: Path | None = None, synthetic_fixture: bool = False) -> dict:
    raw_dir, output = Path(raw_dir).resolve(strict=True), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError('CT reference output exists; choose a new version')
    stage_parent = Path(work_dir).absolute() if work_dir is not None else output.parent
    if output.resolve().is_relative_to(raw_dir) or stage_parent.resolve().is_relative_to(raw_dir):
        raise ValueError('CT output/staging must be outside immutable raw inputs')
    blobs, provenance = _sources(raw_dir, synthetic_fixture=synthetic_fixture)
    volume, mask, references, slices, report = _derive(blobs, provenance, max_slices)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage_parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.' + output.name + '.staging-', dir=stage_parent))
    try:
        for directory in ('source', 'images', 'reference_masks'):
            (stage / directory).mkdir()
        for name, raw in blobs.items():
            (stage / 'source' / name).write_bytes(raw)
        identities = []
        for item in slices:
            Image.fromarray(_pixels(volume[item['source_z_index']])).save(stage / item['image'], format='PNG', compress_level=9)
            Image.fromarray(mask[item['source_z_index']]).save(stage / item['reference_mask'], format='PNG', compress_level=9)
            info = inspect_image(stage / item['image'])
            identities.append({'image_name': Path(item['image']).name, 'sha256': info['sha256'],
                               'pixel_sha256': info['pixel_sha256'], 'source_z_index': item['source_z_index']})
        write_json(stage / 'references.json', references)
        write_json(stage / 'slice_mapping.json', slices)
        write_json(stage / 'preparation.json', report)
        write_json(stage / 'identity_manifest.json', {'version': VERSION, 'dataset': 'BSTT_CT derived source planes',
            'purpose': 'evaluation_only', 'images': identities, 'source_group': provenance['source_group'],
            'patient_identity_available': False, 'provenance': provenance})
        files = _file_manifest(stage)
        write_json(stage / 'manifest.json', {'version': VERSION, 'conversion_version': CONVERSION_VERSION,
            'purpose': 'evaluation_only', 'files': files, 'files_sha256': digest(files),
            'producer': {'module_sha256': _sha(Path(__file__).read_bytes()), 'numpy_version': np.__version__, 'pillow_version': PILLOW_VERSION},
            'model_input_paths': [item['image'] for item in slices],
            'reference_only_paths': ['references.json', 'slice_mapping.json', report['raw_mask_sidecar'], *[item['reference_mask'] for item in slices]]})
        verify_ct_reference(stage)
        _publish(stage, output)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    return report
