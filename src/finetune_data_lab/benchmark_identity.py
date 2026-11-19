"""Merge frozen evaluation identity manifests without models or image copies.

Only declared byte/pixel identities are combined; this operation does not verify
the upstream reference labels or decode their image assets. Undecodable source
images remain explicit byte-only audit entries unless their bytes also appear in
``images`` or versioned ``raw_images``; no unavailable pixels are invented.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from .benchmark_documents import SOURCE_DOCUMENTS_VERSION, benchmark_source_documents
from .benchmark_raw_images import RAW_IMAGES_VERSION, benchmark_raw_images
from .quality import exclude_benchmark_groups
from .storage import digest

VERSION = 'benchmark-identity-union-1'
DOCUMENT_UNION_VERSION = 'benchmark-identity-union-2'
RAW_UNION_VERSION = 'benchmark-identity-union-3'
_SHA = re.compile(r'[a-f0-9]{64}')


def _stat(path: Path) -> tuple:
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key in benchmark identity manifest')
        result[key] = value
    return result


def _publish(output: Path, data: bytes) -> None:
    """Atomic no-replace file publication; identical immutable reuse is allowed."""
    if output.is_symlink():
        raise FileExistsError('Benchmark identity output is a symlink')
    if output.exists():
        if output.is_file() and output.read_bytes() == data:
            return
        raise FileExistsError('Benchmark identity output exists with different content; choose a new version')
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(prefix='.' + output.name + '.staging-', dir=output.parent)
    temporary = Path(filename)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # link() atomically refuses existing files, directories and symlinks.
            os.link(temporary, output)
        except FileExistsError:
            if output.is_symlink() or not output.is_file() or output.read_bytes() != data:
                raise FileExistsError('Benchmark identity publication raced with different output')
    finally:
        temporary.unlink(missing_ok=True)


def merge_identity_manifests(paths: list[Path], output: Path) -> dict:
    """Publish a deterministic union with source byte and semantic digests.

    Different encoded files sharing pixels remain distinct byte identities.
    A byte identity mapped to different pixel digests is an error, never a vote.
    Parent paths are relative to the merged manifest's containing directory.
    """
    if not paths:
        raise ValueError('At least one benchmark identity manifest is required')
    output = Path(output).absolute()
    sources = sorted({Path(path).resolve(strict=True) for path in paths}, key=str)
    parents, observed = [], {}
    identities: dict[tuple[str, str], dict] = {}
    byte_pixels: dict[str, str] = {}
    undecodable: dict[str, dict] = {}
    documents: dict[str, dict] = {}
    has_document_extension = False
    raw_identities = {}
    has_raw_extension = False
    for path in sources:
        if not path.is_file():
            raise ValueError('Benchmark identity input must be a regular file')
        before = _stat(path)
        raw = path.read_bytes()
        if _stat(path) != before:
            raise ValueError('Benchmark identity input changed during loading')
        observed[path] = before
        manifest = json.loads(raw, object_pairs_hook=_object)
        if (not isinstance(manifest, dict) or manifest.get('purpose') != 'evaluation_only' or
                not isinstance(manifest.get('version'), str) or not manifest['version'].strip()):
            raise ValueError('Benchmark parent requires an explicit version and evaluation_only purpose')
        # Reuse the same strict lower-case SHA/pixel validation as production.
        exclude_benchmark_groups([], manifest)
        source_documents = benchmark_source_documents(manifest)
        raw_rows = benchmark_raw_images(manifest)
        raw_extended = 'raw_images' in manifest
        has_raw_extension |= raw_extended
        extended = "source_documents" in manifest
        has_document_extension |= extended
        invalid = manifest.get('undecodable_images', [])
        if not isinstance(invalid, list):
            raise ValueError('undecodable_images must be a list')
        parent_path = os.path.relpath(path, output.parent.resolve())
        file_sha = hashlib.sha256(raw).hexdigest()
        parent = {'path': parent_path, 'file_sha256': file_sha, 'semantic_sha256': digest(manifest),
                  'version': manifest['version'], 'purpose': manifest['purpose'],
                  'dataset': manifest.get('dataset'), 'benchmark_type': manifest.get('benchmark_type'),
                  'declared_image_rows': len(manifest['images']),
                  'declared_undecodable_rows': len(invalid)}
        if extended:
            parent.update({'source_documents_version': SOURCE_DOCUMENTS_VERSION,
                           'declared_source_documents': len(manifest['source_documents'])})
        if raw_extended:
            parent.update({'raw_images_version': RAW_IMAGES_VERSION, 'declared_raw_images': len(manifest['raw_images'])})
        parents.append(parent)
        origin = {'parent_path': parent_path, 'parent_file_sha256': file_sha}
        for row in raw_rows:
            item = raw_identities.setdefault(row['sha256'], row | {'origins': []})
            if origin not in item['origins']:
                item['origins'].append(origin.copy())
        for document in source_documents:
            item = documents.setdefault(document['source_id'], document | {'origins': []})
            if origin not in item['origins']:
                item['origins'].append(origin.copy())
        for image in manifest['images']:
            byte_sha, pixel_sha = image['sha256'], image['pixel_sha256']
            if byte_sha in byte_pixels and byte_pixels[byte_sha] != pixel_sha:
                raise ValueError('Same image byte identity has conflicting normalized pixel identities')
            byte_pixels[byte_sha] = pixel_sha
            key = (byte_sha, pixel_sha)
            item = identities.setdefault(key, {'sha256': byte_sha, 'pixel_sha256': pixel_sha, 'origins': []})
            if origin not in item['origins']:
                item['origins'].append(origin.copy())
        for image in invalid:
            if (not isinstance(image, dict) or not isinstance(image.get('sha256'), str) or
                    not _SHA.fullmatch(image['sha256']) or image.get('pixel_sha256') is not None):
                raise ValueError('Invalid undecodable byte identity or invented pixel identity')
            item = undecodable.setdefault(image['sha256'], {
                'sha256': image['sha256'], 'pixel_sha256': None, 'origins': []})
            if origin not in item['origins']:
                item['origins'].append(origin.copy())
    sort_origin = lambda item: (item['parent_path'], item['parent_file_sha256'])
    images = [identities[key] for key in sorted(identities)]
    invalid_images = [undecodable[key] for key in sorted(undecodable)]
    for item in images + invalid_images + list(documents.values()) + list(raw_identities.values()):
        item['origins'].sort(key=sort_origin)
    for item in invalid_images:
        item['byte_already_covered_by_decodable_parent'] = item['sha256'] in byte_pixels
    parents.sort(key=lambda item: (item['path'], item['file_sha256']))
    report = {
        'version': VERSION, 'dataset': 'combined evaluation-only benchmark identities', 'purpose': 'evaluation_only',
        'parents': parents, 'parents_semantic_sha256': digest(parents), 'images': images,
        'undecodable_images': invalid_images,
        'counts': {'parent_manifests': len(parents), 'unique_byte_pixel_identities': len(images),
                   'unique_pixel_identities': len({item['pixel_sha256'] for item in images}),
                   'undecodable_byte_identities': len(invalid_images),
                   'byte_only_identities_not_consumed_by_current_exclusion': sum(
                       not item['byte_already_covered_by_decodable_parent']
                       and item['sha256'] not in raw_identities for item in invalid_images)},
        'model_calls': 0, 'network_requests': 0, 'image_assets_redecoded': False,
        'reference_truth_validated': False,
        'limitations': [
            'This union verifies manifest structure and identity consistency, not source image bytes or reference-label truth.',
            'Current exclusion consumes images (byte and pixel identities); standalone undecodable_images are audit-only.',
            'No pixel identity is fabricated for undecodable originals; their isolated byte identities require separate handling.',
            'Different byte encodings with identical declared pixels are retained; pixel identity does not establish patient identity.',
             'Parent paths are relative to this manifest directory; recorded digests preserve the exact input versions.']}
    if has_document_extension:
        report.update({
            'version': DOCUMENT_UNION_VERSION,
            'source_documents_version': SOURCE_DOCUMENTS_VERSION,
            'source_documents': [{'source': 'pmc', 'source_id': key} for key in sorted(documents)],
            'source_document_origins': [documents[key] for key in sorted(documents)],
        })
        report['counts']['unique_source_documents'] = len(documents)
        report['limitations'].append(
            'Explicit canonical source documents exclude their connected source groups even when a figure image is unlisted; they do not identify patients or validate medical truth.')
    if has_raw_extension:
        report.update({'version': RAW_UNION_VERSION, 'raw_images_version': RAW_IMAGES_VERSION,
                       'raw_images': [{'sha256': key} for key in sorted(raw_identities)],
                       'raw_image_origins': [raw_identities[key] for key in sorted(raw_identities)]})
        report['counts']['raw_byte_identities'] = len(raw_identities)
        report['limitations'][1] = (
            'Current exclusion consumes images (byte and pixel identities) and explicit raw_images (byte identities); undecodable_images entries are audit-only unless also declared in either field.')
        report['limitations'][2] = (
            'No pixel identity is fabricated for undecodable originals; byte identities covered by images or raw_images are consumed without asserting native-pixel coverage of every re-encoding.')
        report['limitations'].append(
            'Explicit raw_images exclude exact original bytes and connected groups without fabricating RGB pixel digests; re-encoded originals require matching display identities or another explicit identity rule.')
    for path, fingerprint in observed.items():
        if _stat(path) != fingerprint:
            raise ValueError('Benchmark identity input changed before publication')
    payload = (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode()
    _publish(output, payload)
    return report
