"""Deterministic, non-destructive source gates before BTXRD synthesis.

The caller must verify actual source bytes and image digests first. These rules
find source inconsistencies, not medical truth. Pixel identity never establishes
patient identity; ambiguous or contradictory groups are retained in quarantine.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
import re

from .quality import PIXEL_DIGEST_VERSION

QUALITY_GATE_VERSION = "btxrd-pre-synthesis-quality-1"
REGIONS = {
    'upper limb': ('hand', 'ulna', 'radius', 'humerus', 'wrist-joint', 'elbow-joint', 'shoulder-joint'),
    'lower limb': ('foot', 'tibia', 'fibula', 'femur', 'ankle-joint', 'knee-joint'),
    'pelvis': ('hip bone',),
}
# The source's hip-joint label is deliberately omitted: the field can overlap
# an acquisition covering the pelvis or proximal lower limb.
RULES = {
    'anatomy_region': {
        'version': '1', 'mapping': {key: list(value) for key, value in REGIONS.items()},
        'condition': 'At least one mapped anatomy label=1, expected region=0, and another region=1',
        'multiple_regions': 'Additional regions are allowed when all expected region flags are present',
        'excluded_anatomy_labels': ['hip-joint'],
        'interpretation': 'Source-field inconsistency; pelvis/limb boundary may reflect acquisition-field semantics'},
    'benign_malignant_subtype': {
        'version': '1', 'condition': 'Original tumor=1, benign=1, malignant=0 and osteosarcoma=1 or other mt=1',
        'interpretation': 'Conflict between explicit original class and source malignant-subtype fields; no relabeling'},
}


def audit_row(record: dict) -> list[dict]:
    labels = record['original_labels']
    issues = []
    for region, anatomy in REGIONS.items():
        active = [name for name in anatomy if labels.get(name) == '1']
        conflicting = [name for name in REGIONS if name != region and labels.get(name) == '1']
        if active and labels.get(region) == '0' and conflicting:
            # A different imaging-field interpretation could explain a pelvis /
            # proximal-femur combination. Preserve the flag but never count it
            # as an expert-established image/label error.
            boundary = region == 'pelvis' or 'pelvis' in conflicting
            issues.append({
                'rule_id': 'anatomy_region', 'rule_version': RULES['anatomy_region']['version'],
                'expected_region': region, 'active_anatomy': active, 'marked_conflicting_regions': conflicting,
                'scope': 'pelvis_limb_boundary' if boundary else 'upper_lower_limb',
                'original_rule_fields': {name: labels.get(name) for name in (*active, *REGIONS)},
                'reason': 'Mapped anatomy is marked present while its expected body-region flag is absent and another is present',
                'interpretation': ('Flagged source fields; acquisition-field semantics may explain this pelvis/limb boundary'
                                   if boundary else 'Flagged source fields; no claim that either original value is medically correct')})
    subtypes = [name for name in ('osteosarcoma', 'other mt') if labels.get(name) == '1']
    if (labels.get('tumor') == '1' and labels.get('benign') == '1' and labels.get('malignant') == '0' and subtypes):
        issues.append({
            'rule_id': 'benign_malignant_subtype', 'rule_version': RULES['benign_malignant_subtype']['version'],
            'active_subtypes': subtypes, 'scope': 'source_class_subtype',
            'original_rule_fields': {name: labels.get(name) for name in ('tumor', 'benign', 'malignant', *subtypes)},
            'reason': 'Original benign class conflicts with an explicitly malignant source subtype label',
            'interpretation': 'Original annotations disagree; retain both, do not choose or correct either label'})
    return issues


def _hash(value: object) -> str | None:
    return value.lower() if isinstance(value, str) and re.fullmatch(r'[a-fA-F0-9]{64}', value) else None


def _mapping(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _sort_key(record: dict) -> tuple[str, str, str, str]:
    # Final serialization tie-breaker also makes malformed duplicate locators
    # deterministic without discarding any input row.
    return (str(record.get('source_id', '')), str(record.get('image_id', '')),
            str(record.get('table_row', '')), json.dumps(record, sort_keys=True, ensure_ascii=False))


def _reason(code: str, scope: str, source_ids: list[str], details: dict) -> dict:
    return {'code': code, 'scope': scope, 'source_ids': sorted(source_ids), 'details': details}


def _row_reasons(record: dict, repeated_source_ids: set[str]) -> tuple[list[dict], dict | None]:
    # Import locally: the source connector uses this module's gate too.
    from .btxrd import COLUMNS, _class_name
    from .network import FetchError

    source_id = record.get('source_id')
    identifiers = [str(source_id)]
    reasons = []
    if not isinstance(source_id, str) or not source_id or source_id in repeated_source_ids:
        reasons.append(_reason('source_identity_invalid', 'source_identity', identifiers,
                               {'source_id': source_id, 'repeated': str(source_id) in repeated_source_ids}))
    image = record.get('image') if isinstance(record.get('image'), dict) else {}
    integrity = image.get('integrity') if isinstance(image.get('integrity'), dict) else {}
    errors = record.get('validation_errors')
    if (record.get('validation_status') != 'source_structure_valid' or
            errors != [] or image.get('valid') is not True):
        reasons.append(_reason('source_structure_invalid', 'source_structure', identifiers,
                               {'validation_status': record.get('validation_status'),
                                'validation_errors': deepcopy(errors), 'image_valid': image.get('valid')}))
    if _hash(integrity.get('sha256')) is None:
        reasons.append(_reason('image_digest_invalid', 'source_structure', identifiers,
                               {'sha256': integrity.get('sha256')}))
    pixel_hash = _hash(integrity.get('pixel_sha256'))
    version = integrity.get('pixel_digest_version')
    pixel_group = None
    if pixel_hash is None or version != PIXEL_DIGEST_VERSION:
        reasons.append(_reason('pixel_digest_invalid', 'pixel_integrity', identifiers,
                               {'pixel_sha256': integrity.get('pixel_sha256'),
                                'pixel_digest_version': version, 'expected_version': PIXEL_DIGEST_VERSION}))
    else:
        pixel_group = {'pixel_digest_version': version, 'pixel_sha256': pixel_hash}
    labels = record.get('original_labels')
    invalid_fields = [field for field in COLUMNS[4:]
                      if not isinstance(labels, dict) or labels.get(field) not in ('0', '1')]
    if invalid_fields:
        reasons.append(_reason('annotation_schema_invalid', 'source_annotation', identifiers,
                               {'nonbinary_or_missing_fields': invalid_fields}))
    if isinstance(labels, dict):
        if record.get('image_id') != labels.get('image_id'):
            reasons.append(_reason('image_identity_conflict', 'source_identity', identifiers,
                                   {'image_id': record.get('image_id'), 'original_image_id': labels.get('image_id')}))
        if not invalid_fields:
            try:
                category = _class_name(labels)
            except (FetchError, KeyError, TypeError) as exc:
                reasons.append(_reason('annotation_class_invalid', 'source_class', identifiers,
                                       {'error': str(exc)}))
            else:
                if record.get('source_class') != category:
                    reasons.append(_reason('source_class_metadata_conflict', 'source_class', identifiers,
                                           {'source_class': record.get('source_class'),
                                            'class_from_original_fields': category}))
        for issue in audit_row(record):
            if issue['scope'] == 'pelvis_limb_boundary':
                code = 'pelvis_limb_semantics_ambiguous'
            elif issue['rule_id'] == 'anatomy_region':
                code = 'anatomy_region_conflict'
            else:
                code = 'benign_malignant_subtype_conflict'
            reasons.append(_reason(code, issue['scope'], identifiers, issue))
        # The preparation step already rejects this relationship; repeat its
        # check here so connector and prepared-corpus paths have the same gate.
        if labels.get('malignant') == '1' and labels.get('other bt') == '1':
            reasons.append(_reason('malignant_benign_subtype_conflict', 'source_class_subtype', identifiers,
                                   {'original_rule_fields': {field: labels.get(field)
                                                            for field in ('tumor', 'benign', 'malignant', 'other bt')},
                                    'interpretation': 'Original fields disagree; no relabeling'}))
    return reasons, pixel_group


def evaluate_rows(records: list[dict]) -> dict:
    """Return conservative, deterministic decisions over a verified source cohort.

    All original row fields are deep-copied and retained. An invalid pixel digest
    never joins a duplicate group. Every valid-pixel group is checked *before*
    representative selection; any member defect excludes the whole group.
    """
    from .btxrd import COLUMNS

    ordered = sorted(deepcopy(records), key=_sort_key)
    source_id_counts = Counter(str(row.get('source_id')) for row in ordered)
    repeated = {key for key, count in source_id_counts.items() if count > 1}
    groups: dict[str, list[int]] = defaultdict(list)
    own_reasons, identities = [], []
    for index, row in enumerate(ordered):
        reasons, identity = _row_reasons(row, repeated)
        own_reasons.append(reasons)
        identities.append(identity)
        # An invalid/missing digest has no shared key, including with another
        # invalid row. It cannot be deduplicated away or hide other defects.
        key = identity['pixel_sha256'] if identity else f'invalid:{index}'
        groups[key].append(index)
    duplicate_groups = []
    for indices in groups.values():
        rows = [ordered[index] for index in indices]
        source_ids = [str(row.get('source_id')) for row in rows]
        group_reasons = [reason for index in indices for reason in own_reasons[index]]
        conflicts = {}
        if len(indices) > 1:
            for field in COLUMNS[4:]:
                values = [{'source_id': str(row.get('source_id')),
                           'value': _mapping(row.get('original_labels')).get(field)} for row in rows]
                if len({json.dumps(value['value'], sort_keys=True) for value in values}) > 1:
                    conflicts[field] = values
            for code, scope, fields in (
                    ('pixel_class_conflict', 'pixel_group_class',
                     [field for field in conflicts if field in ('tumor', 'benign', 'malignant')]),
                    ('pixel_annotation_conflict', 'pixel_group_annotation',
                     [field for field in conflicts if field not in ('tumor', 'benign', 'malignant')])):
                if fields:
                    group_reasons.append(_reason(code, scope, source_ids,
                                                 {'conflicting_fields': {field: conflicts[field] for field in fields},
                                                  'interpretation': 'Identical pixels have inconsistent source annotations; no label selected'}))
        group_reasons.sort(key=lambda reason: json.dumps(reason, sort_keys=True, ensure_ascii=False))
        representative = None if group_reasons else source_ids[0]
        for index in indices:
            row = ordered[index]
            status = ('quarantined' if group_reasons else
                      'eligible' if index == indices[0] else 'duplicate')
            row['source_quality'] = {
                'gate_version': QUALITY_GATE_VERSION, 'status': status,
                'reasons': deepcopy(group_reasons), 'representative_source_id': representative,
                'duplicate_source_ids': [str(ordered[other].get('source_id')) for other in indices if other != index],
                'pixel_group': deepcopy(identities[index]),
            }
        if len(indices) > 1:
            duplicate_groups.append({
                'pixel_group': deepcopy(identities[indices[0]]), 'source_ids': source_ids,
                'members': [{
                    'source_id': row.get('source_id'), 'image_id': row.get('image_id'),
                    'table_row': row.get('table_row'), 'table_path': row.get('table_path'),
                    'table_sheet': row.get('table_sheet'), 'table_archive_member': row.get('table_archive_member'),
                    'source_class': row.get('source_class'), 'original_labels': deepcopy(row.get('original_labels')),
                    'image_archive_member': _mapping(row.get('image')).get('archive_member'),
                    'image_sha256': _mapping(_mapping(row.get('image')).get('integrity')).get('sha256'),
                } for row in rows],
                'conflicting_fields': conflicts, 'status': 'quarantined' if group_reasons else 'deduplicated',
                'representative_source_id': representative, 'reasons': deepcopy(group_reasons),
            })
    duplicate_groups.sort(key=lambda group: group['pixel_group']['pixel_sha256'])
    status_counts = {status: sum(row['source_quality']['status'] == status for row in ordered)
                     for status in ('eligible', 'quarantined', 'duplicate')}
    reason_counts = Counter(code for row in ordered for code in
                            {reason['code'] for reason in row['source_quality']['reasons']})
    scope_counts = Counter(scope for row in ordered for scope in
                           {reason['scope'] for reason in row['source_quality']['reasons']})
    report = {
        'gate_version': QUALITY_GATE_VERSION, 'total_rows': len(ordered), 'status_counts': status_counts,
        'reason_counts': dict(sorted(reason_counts.items())), 'scope_counts': dict(sorted(scope_counts.items())),
        'counts_semantics': 'Status counts are disjoint; reason/scope counts count affected rows and can overlap',
        'class_counts_by_status': {
            status: dict(sorted(Counter(str(row.get('source_class')) for row in ordered
                                        if row['source_quality']['status'] == status).items()))
            for status in status_counts},
        'duplicate_group_count': len(duplicate_groups),
        'duplicate_groups_with_conflicts': sum(bool(group['conflicting_fields']) for group in duplicate_groups),
        'unique_pixel_groups': len({identity['pixel_sha256'] for identity in identities if identity}),
        'invalid_pixel_digest_rows': sum(identity is None for identity in identities),
        'original_values_modified': False, 'expert_truth_validated': False,
        'patient_identity_inferred': False, 'rules': deepcopy(RULES), 'model_calls': 0, 'network_requests': 0,
        'limitations': [
            'Eligible means these source-consistency checks passed, not that labels are medically correct.',
            'Pelvis/limb field ambiguity is conservatively quarantined without declaring either label wrong.',
            'Pixel identity does not establish patient identity; keep the original conservative source grouping.',
            'The caller must verify original source bytes and recompute image digests before applying this gate.',
        ],
    }
    return {'report': report, 'decisions': ordered, 'duplicate_groups': duplicate_groups}
