"""Metadata feasibility tests use tiny synthetic, nonmedical source records."""
import csv
import hashlib
import io
import json
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from finetune_data_lab import bone_source_audit as audit
from finetune_data_lab.bone_audit_network import (
    EAY_PAGE, EAY_ANNOTATION_PAGE, EAY_CLINICAL, EAY_ANNOTATIONS,
    MULTICARE_RECORD, MetadataError,
)
from finetune_data_lab.storage import read_json


def csv_bytes(rows):
    out = io.StringIO(); writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    return out.getvalue().encode()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def eay_material(monkeypatch, *, bad_patient=False, duplicate_uid=False, license_text='CC BY 4.0'):
    clinical = csv_bytes([{'Patient ID': 'EAY131-1', 'histology': 'Osteosarcoma'},
                          {'Patient ID': 'EAY131-2', 'histology': 'Chondrosarcoma'},
                          {'Patient ID': 'EAY131-3', 'histology': 'unrelated synthetic category'}])
    monkeypatch.setattr(audit, 'EAY_CLINICAL_SHA256', hashlib.sha256(clinical).hexdigest())
    ann = csv_bytes([dict(PatientID='EAY131-1', SeriesInstanceUID='1.2.3.99', ReferencedSeriesInstanceUID=uid,
        TrackingUID='1.2.7', ClinicalTrialTimePointID='1', AnnotationType='Seed Point') for uid in ['1.2.3.1', '1.2.3.2', '1.2.3.404']])
    def page(url):
        return f'<p>Notice: missing slices in some examinations.</p><table><tr><td><a href="{url}">metadata</a></td><td>{license_text}</td></tr></table>'.encode()
    mapping = {EAY_PAGE: page(EAY_CLINICAL), EAY_ANNOTATION_PAGE: page(EAY_ANNOTATIONS),
        EAY_CLINICAL: clinical, EAY_ANNOTATIONS: ann}
    calls = []
    def handler(request):
        url = str(request.url); calls.append(url)
        if url in mapping: return httpx.Response(200, content=mapping[url])
        assert request.url.path.endswith('/getSeries')
        patient = request.url.params['PatientID']
        number = patient.rsplit('-', 1)[1]
        response = [dict(PatientID='EAY131-999' if bad_patient else patient, Collection='EAY131',
            StudyInstanceUID='1.2.3' if duplicate_uid else '1.2.' + number,
            SeriesInstanceUID=f'1.2.{number}.{i}', Modality=modality, BodyPartExamined='CHEST',
            ImageCount=10, LicenseURI='https://creativecommons.org/licenses/by/4.0/') for i, modality in [(1, 'CT'), (2, 'MR')]]
        # Patient 1 metadata agrees with two explicitly referenced source UIDs.
        if number == '1':
            for i, s in enumerate(response, 1): s['SeriesInstanceUID'] = f'1.2.3.{i}'
        return httpx.Response(200, json=response)
    return httpx.MockTransport(handler), calls


def test_eay_metadata_candidate_relationships_do_not_become_clinical_truth(tmp_path, monkeypatch):
    transport, calls = eay_material(monkeypatch)
    config = audit.BoneSourceAuditConfig(sources=['eay131'])
    report = audit.audit_bone_sources(config, tmp_path / 'run', transport=transport)
    assert report['status'] == 'complete' and report['model_calls'] == report['image_downloads'] == 0
    source = report['sources'][0]
    assert (source['patients'], source['cases'], source['examinations'], source['images']) == (2, None, 2, 40)
    assert source['missing_slices_notice_present']
    assert source['licenses']['clinical']['value'] == 'CC BY 4.0'
    assert source['reference_join_counts'] == {'patient_and_referenced_series_uid': 2, 'unresolved_reference': 1}
    patients = rows(tmp_path / 'run/eay131/patients.jsonl')
    assert patients[0]['patient_key'] == 'tcia:EAY131:v1:EAY131-1'
    assert len(patients[0]['tracking_timepoint_candidates']) == 1
    assert patients[0]['tracking_timepoint_candidates'][0]['modalities'] == ['CT', 'MR']
    assert all(not r[k] for r in patients for k in ('same_lesion_verified', 'same_encounter_verified', 'primary_bone_site_verified', 'generation_ready'))
    assert all('getImage' not in c and '.zip' not in c for c in calls)
    receipts = source['source_receipts']
    assert len({r['url'] for r in receipts}) == 6
    before = report['budget']['received_bytes']
    resumed = audit.audit_bone_sources(config, tmp_path / 'run', resume=True,
        transport=httpx.MockTransport(lambda _: pytest.fail('resume must use fixed cache')))
    assert resumed['budget']['received_bytes'] == before and resumed['budget']['http_attempts'] == 6


@pytest.mark.parametrize('kind', ['bad_patient', 'duplicate_uid'])
def test_eay_patient_or_global_uid_mismatch_fails_closed(tmp_path, monkeypatch, kind):
    transport, _ = eay_material(monkeypatch, **{kind: True})
    with pytest.raises(MetadataError, match='identity|different patient'):
        audit.audit_bone_sources(audit.BoneSourceAuditConfig(sources=['eay131']), tmp_path / 'run', transport=transport)


def test_eay_unknown_license_stays_blocked(tmp_path, monkeypatch):
    transport, _ = eay_material(monkeypatch, license_text='CC BY-NC-SA 4.0')
    result = audit.audit_bone_sources(audit.BoneSourceAuditConfig(sources=['eay131']), tmp_path / 'run', transport=transport)
    assert result['sources'][0]['licenses']['clinical']['value'] is None
    assert result['sources'][0]['metadata_license_status'] == 'blocked_unknown_license'
    assert not result['generation_ready']


def test_attempt_budget_partial_and_resume_cannot_reset(tmp_path, monkeypatch):
    transport, calls = eay_material(monkeypatch)
    config = audit.BoneSourceAuditConfig(sources=['eay131'], max_http_attempts=4)
    report = audit.audit_bone_sources(config, tmp_path / 'run', transport=transport)
    assert report['status'] == 'partial' and report['budget']['http_attempts'] == 4
    resumed = audit.audit_bone_sources(config, tmp_path / 'run', resume=True, transport=transport)
    assert resumed['status'] == 'partial' and len(calls) == 4
    with pytest.raises(MetadataError, match='original configuration'):
        audit.audit_bone_sources(config.model_copy(update={'max_http_attempts': 8}), tmp_path / 'run', resume=True, transport=transport)


def test_one_patient_request_failure_makes_study_image_counts_unknown(tmp_path, monkeypatch):
    transport, calls = eay_material(monkeypatch)
    original = transport.handler
    def handler(request):
        if request.url.params.get('PatientID') == 'EAY131-2': return httpx.Response(404, content=b'missing')
        return original(request)
    result = audit.audit_bone_sources(audit.BoneSourceAuditConfig(sources=['eay131']), tmp_path / 'run',
        transport=httpx.MockTransport(handler))
    source = result['sources'][0]
    assert result['status'] == 'partial' and source['patients'] == 2
    assert source['examinations'] is source['images'] is None
    assert len(source['issues']) == 1
    assert rows(tmp_path / 'run/eay131/patients.jsonl')[1]['series_status'] == 'request_failed'


def parquet_bytes(rows):
    out = pa.BufferOutputStream(); pq.write_table(pa.Table.from_pylist(rows), out)
    return out.getvalue().to_pybytes()


def multicare_material(monkeypatch, *, mismatch=False):
    content = {
        'data_dictionary.csv': csv_bytes([dict(file='cases.parquet', field='case_id', explanation='Publication-local source ordinal')]),
        'metadata.parquet': parquet_bytes([dict(article_id='PMC101', article_metadata=dict(pmcid='PMC101', title='Synthetic bone tumor example', license='CC BY 4.0')),
                                          dict(article_id='PMC102', article_metadata=dict(pmcid='PMC102', title='Unrelated synthetic report', license=None))]),
        'cases.parquet': parquet_bytes([dict(article_id='PMC101', cases=[dict(case_id='PMC101_1', case_text='Synthetic osteosarcoma index mention, no medical truth.')]),
                                       dict(article_id='PMC102', cases=[dict(case_id='PMC102_1', case_text='Unrelated synthetic description.')])]),
        'case_images.parquet': parquet_bytes([dict(article_id='PMC101', case_images=[dict(case_id='PMC101_1', case_image_list=[
            dict(image_id='PMC101_fig1', caption='Synthetic figure', text_references=['fig1']),
            dict(image_id='PMC101_fig2', caption='Synthetic figure', text_references=['fig2'])])])]),
        'captions_and_labels.csv': csv_bytes([
            dict(file_id='PMC101_fig1_a', patient_id='PMC101_1', main_image='wrong' if mismatch else 'PMC101_fig1', license='CC BY 4.0', image_subtype='x_ray'),
            dict(file_id='PMC101_fig2', patient_id='PMC101_1', main_image='PMC101_fig2', license='CC BY-NC-SA 4.0', image_subtype='mri'),
            dict(file_id='PMC102_fig1', patient_id='PMC102_1', main_image='PMC102_fig1', license='', image_subtype='ct')]),
    }
    pins = {k: hashlib.md5(v).hexdigest() for k, v in content.items()}
    monkeypatch.setattr(audit, 'MULTICARE_MD5', pins)
    record = dict(id=20416562, metadata=dict(license=None, description='The dataset is CC BY-NC-SA 4.0; article terms differ.'),
        files=[dict(key=k, size=len(v), checksum='md5:' + pins[k]) for k, v in content.items()])
    calls = []
    def handler(request):
        calls.append(str(request.url))
        if str(request.url) == MULTICARE_RECORD: return httpx.Response(200, json=record)
        return httpx.Response(200, content=content[request.url.path.rsplit('/', 1)[-1]])
    return httpx.MockTransport(handler), calls, record


def test_multicare_preserves_reference_semantics_and_unknown_patients(tmp_path, monkeypatch):
    transport, calls, _ = multicare_material(monkeypatch)
    report = audit.audit_bone_sources(audit.BoneSourceAuditConfig(sources=['multicare']), tmp_path / 'run', transport=transport)
    source = report['sources'][0]
    assert source['patients'] is source['examinations'] is None
    assert (source['cases'], source['images'], source['candidate_cases']) == (2, 3, 1)
    assert (source['candidate_cases_with_images'], source['candidate_images'], source['candidate_original_main_images']) == (1, 2, 2)
    assert source['candidate_cases_with_published_multiple_modality_labels'] == 1
    assert source['licenses']['record_license_raw'] is None
    assert source['licenses']['whole_dataset_nc_sa_statement_present']
    assert not source['generation_ready'] and not source['medical_ground_truth_validated']
    case = rows(tmp_path / 'run/multicare/cases.jsonl')[0]
    assert case['global_patient_identity'] is None and case['case_key'] == 'multicare:20416562:PMC101_1'
    assert len(case['images']) == 2
    assert case['images'][0]['original_caption_row']['file_id'] == 'PMC101_fig1_a'
    assert len(calls) == 6 and all('.zip' not in c for c in calls)


def test_multicare_missing_pair_is_not_invented(tmp_path, monkeypatch):
    transport, _, _ = multicare_material(monkeypatch, mismatch=True)
    report = audit.audit_bone_sources(audit.BoneSourceAuditConfig(sources=['multicare']), tmp_path / 'run', transport=transport)
    source = report['sources'][0]
    assert source['candidate_cases_with_published_multiple_modality_labels'] == 0
    assert len(source['issues']) == 1 and source['issues'][0]['reason'] == 'unresolved_case_image_join'
    assert len(rows(tmp_path / 'run/multicare/cases.jsonl')[0]['images']) == 1


def test_multicare_release_file_pin_not_remote_self_asserted(tmp_path, monkeypatch):
    transport, calls, record = multicare_material(monkeypatch)
    record['files'][0]['checksum'] = 'md5:' + '0' * 32
    with pytest.raises(MetadataError, match='fixed file identity'):
        audit.audit_bone_sources(audit.BoneSourceAuditConfig(sources=['multicare']), tmp_path / 'run', transport=transport)
    assert calls == [MULTICARE_RECORD]


def test_local_btxrd_audit_is_read_only_metadata_and_resume_binds_manifest(tmp_path, monkeypatch):
    import test_curated_source as curated
    source, index = curated.material(tmp_path, monkeypatch)
    before = {p: p.read_bytes() for root in (source, index) for p in root.rglob('*') if p.is_file()}
    # Index checks must not decode images or use the full image loader.
    monkeypatch.setattr(curated.curated_source, 'inspect_image', lambda *_: pytest.fail('no image decoding'))
    config = audit.BoneSourceAuditConfig(sources=['btxrd'], btxrd_index=index)
    report = audit.audit_bone_sources(config, tmp_path / 'run', transport=httpx.MockTransport(lambda _: pytest.fail('no network')))
    row = report['sources'][0]
    assert row['images'] == 6 and row['eligible_images'] == 2 and row['patients'] is None
    assert report['budget']['http_attempts'] == report['budget']['received_bytes'] == 0
    assert all(p.read_bytes() == value for p, value in before.items())
    manifest = index / 'manifest.json'; manifest.write_bytes(manifest.read_bytes() + b' ')
    with pytest.raises(MetadataError, match='original configuration'):
        audit.audit_bone_sources(config, tmp_path / 'run', resume=True, transport=httpx.MockTransport(lambda _: pytest.fail('no network')))


def test_fresh_existing_artifacts_and_missing_budget_are_rejected(tmp_path, monkeypatch):
    transport, _ = eay_material(monkeypatch)
    config = audit.BoneSourceAuditConfig(sources=['eay131'])
    root = tmp_path / 'run'; root.mkdir(); (root / 'old.json').write_text('{}')
    with pytest.raises(MetadataError, match='empty'):
        audit.audit_bone_sources(config, root, transport=transport)
    (root / 'old.json').unlink()
    audit.audit_bone_sources(config, root, transport=transport)
    (root / 'http/journal.jsonl').unlink()
    with pytest.raises(MetadataError, match='missing HTTP budget'):
        audit.audit_bone_sources(config, root, resume=True, transport=transport)


def test_development_inventory_change_rejects_resume(tmp_path, monkeypatch):
    transport, _ = eay_material(monkeypatch)
    release = tmp_path / 'releases/package'; release.mkdir(parents=True)
    source = release / 'sources.jsonl'
    source.write_text(json.dumps({'source': 'pmc', 'metadata': {'pmcid': 'PMC123'}}) + '\n')
    manifest = release / 'manifest.json'
    manifest.write_text(json.dumps({'artifacts': {'sources.jsonl': hashlib.sha256(source.read_bytes()).hexdigest()}}))
    config = audit.BoneSourceAuditConfig(sources=['eay131'], development_release_root=release.parent)
    report = audit.audit_bone_sources(config, tmp_path / 'run', transport=transport)
    assert report['candidate_reservations']['development_document_exclusion_count'] == 1
    assert not report['candidate_reservations']['clinical_test_set_ready']
    assert read_json(tmp_path / 'run/manifest.json')['artifacts']['candidate-reservations.json']['sha256'] == report['candidate_reservations']['sha256']
    source.write_text(json.dumps({'source': 'pmc', 'metadata': {'pmcid': 'PMC456'}}) + '\n')
    manifest.write_text(json.dumps({'artifacts': {'sources.jsonl': hashlib.sha256(source.read_bytes()).hexdigest()}}))
    with pytest.raises(MetadataError, match='original configuration'):
        audit.audit_bone_sources(config, tmp_path / 'run', resume=True, transport=httpx.MockTransport(lambda _: pytest.fail('before HTTP')))
