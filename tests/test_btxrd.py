"""Synthetic original-schema fixtures; no real records/model judgments in Git."""
import copy
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

import pytest
from PIL import Image

from finetune_data_lab import btxrd
from finetune_data_lab.models import Settings, TaskSpec
from finetune_data_lab.network import DownloadLimit, FetchError
from finetune_data_lab.quality import group_and_split


def image(color):
    stream = io.BytesIO()
    Image.new('RGB', (12, 10), color).save(stream, format='JPEG')
    return stream.getvalue()


def row(index, category='malignant'):
    result = dict.fromkeys(btxrd.COLUMNS, '0')
    result.update(image_id=f'IMG{index:06}.jpeg', center='1', age='12', gender='F', frontal='1', femur='1')
    if category != 'normal':
        result.update(tumor='1', **{category: '1'})
        result['osteosarcoma' if category == 'malignant' else 'osteochondroma'] = '1'
    return result


def letters(index):
    result = ''
    while index:
        index, rem = divmod(index - 1, 26)
        result = chr(65 + rem) + result
    return result


def workbook(rows, *, formula=False, wrong_header=False, entity=False):
    values = [list(btxrd.COLUMNS)] + [[r[key] for key in btxrd.COLUMNS] for r in rows]
    if wrong_header:
        values[0][0] = 'patient_id'
    xml = '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
    for number, cells in enumerate(values, 1):
        xml += f'<row r="{number}">'
        for col, value in enumerate(cells, 1):
            xml += f'<c r="{letters(col)}{number}" t="inlineStr">'
            if formula and number == 2 and col == 2:
                xml += '<f>HYPERLINK("https://invalid.example")</f>'
            xml += f'<is><t>{escape(value)}</t></is></c>'
        xml += '</row>'
    xml += '</sheetData></worksheet>'
    if entity:
        xml = '<!DOCTYPE worksheet [<!ENTITY p "test">]>' + xml
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('xl/worksheets/sheet1.xml', xml)
    return out.getvalue()


def fixture(monkeypatch, rows=None, *, missing=False, wrong_pair=False, extra=None,
            image_overrides=None, **table_options):
    rows = rows or [row(1, 'malignant'), row(2, 'benign'), row(3, 'normal')]
    table = workbook(rows, **table_options)
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(btxrd.TABLE_MEMBER, table)
        seen = set()
        for index, original in enumerate(rows):
            if original['image_id'] in seen:
                continue
            seen.add(original['image_id'])
            if not missing or index:
                z.writestr('BTXRD/images/' + original['image_id'],
                           (image_overrides or {}).get(original['image_id'],
                               image(((20 + index * 30) % 256, 40 + index // 8, 60))))
            if index == 0 or original['tumor'] == '1':
                z.writestr('BTXRD/Annotations/' + Path(original['image_id']).stem + '.json', json.dumps({
                    'imagePath': 'IMG999999.jpeg' if wrong_pair and index == 0 else original['image_id'],
                    'imageWidth': 12, 'imageHeight': 10, 'shapes': []}))
        if extra:
            z.writestr(*extra)
    archive = out.getvalue()
    pin = btxrd._ReleasePin(len(archive), hashlib.md5(archive).hexdigest())
    monkeypatch.setattr(btxrd, '_PIN', pin)
    metadata = {'id': 27865398, 'version': 1, 'license': {'url': 'https://creativecommons.org/licenses/by/4.0/'},
                'files': [{'id': 50653575, 'name': 'BTXRD.zip', 'size': pin.size,
                           'computed_md5': pin.md5, 'download_url': btxrd.DOWNLOAD_URL, 'is_link_only': False}]}
    return archive, metadata, table


class Client:
    def __init__(self, archive, metadata):
        self.archive, self.metadata = archive, metadata
        self.downloads = []

    def json(self, url, *, max_bytes):
        assert url == btxrd.METADATA_URL
        assert max_bytes <= 1_000_000
        return copy.deepcopy(self.metadata)

    def download(self, url, destination, *, max_bytes, expected_size, expected_md5):
        assert url == btxrd.DOWNLOAD_URL
        assert max_bytes == expected_size == btxrd._PIN.size
        assert expected_md5 == btxrd._PIN.md5
        self.downloads.append(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.archive)
        return destination


def collect(tmp_path, client, settings=None):
    issues = []
    task = TaskSpec(description='Bone tumor visual assessment', modality='musculoskeletal radiograph',
                    disease='bone tumors', queries=['bone tumor radiograph'])
    records = btxrd.btxrd_records(task, settings or Settings(), tmp_path, client, issues, 1)
    return records, issues


def test_original_labels_exact_provenance_and_no_invented_diagnosis(tmp_path, monkeypatch):
    archive, metadata, table = fixture(monkeypatch)
    records, issues = collect(tmp_path, Client(archive, metadata))
    assert not issues
    assert len(records) == 3
    assert [r.metadata['annotation_class'] for r in records] == ['malignant', 'benign', 'normal']
    assert len({r.group_id for r in records}) == 1
    assert all(r.patient_id is None and r.split is None for r in records)
    record = records[0]
    assert record.metadata['original_labels'] == row(1)
    assert record.metadata['table_row'] == 2
    assert record.metadata['table_sheet'] == 'sheet1'
    assert record.metadata['archive_member'] == 'BTXRD/images/IMG000001.jpeg'
    assert record.metadata['archive_sha256'] == hashlib.sha256(archive).hexdigest()
    assert record.metadata['table_sha256'] == hashlib.sha256(table).hexdigest()
    assert Path(record.metadata['table_path']).read_bytes() == table
    assert Path(record.metadata['archive_path']).read_bytes() == archive
    assert 'not a radiology report' in record.evidence
    assert 'not establish' in record.evidence
    assert 'cortical destruction' not in record.evidence
    assert 'age' not in json.loads(record.evidence.splitlines()[-1])
    region = record.metadata['region_annotation']
    assert hashlib.sha256(Path(region['path']).read_bytes()).hexdigest() == region['sha256']
    assert all(r.metadata['source_isolation_granularity'].startswith('dataset') for r in records)


def test_record_budget_is_balanced_deterministic_and_no_cross_split(tmp_path, monkeypatch):
    originals = [row(i + 1, ['malignant', 'benign', 'normal'][i % 3]) for i in range(15)]
    archive, metadata, _ = fixture(monkeypatch, originals)
    settings = Settings()
    settings.sources.max_records = 6
    first, issues = collect(tmp_path / 'one', Client(archive, metadata), settings)
    second, _ = collect(tmp_path / 'two', Client(archive, metadata), settings)
    assert not issues
    assert [r.source_id for r in first] == [r.source_id for r in second]
    assert Counter(r.metadata['annotation_class'] for r in first) == {'malignant': 2, 'benign': 2, 'normal': 2}
    for seed in (0, 1, 42):
        split = group_and_split(first, seed=seed)
        assert len({r.split for r in split}) == 1
        assert len({r.metadata['split_group'] for r in split}) == 1
    assert all(r.patient_id is None for r in first)


@pytest.mark.parametrize('change', ['license', 'id', 'version', 'size', 'md5', 'url', 'file_id'])
def test_license_identity_and_integrity_metadata_rejected_before_download(tmp_path, monkeypatch, change):
    archive, metadata, _ = fixture(monkeypatch)
    if change == 'license':
        metadata['license']['url'] = 'https://creativecommons.org/licenses/by-nc/4.0/'
    elif change in ('id', 'version'):
        metadata[change] += 1
    else:
        key = {'md5': 'computed_md5', 'url': 'download_url', 'file_id': 'id'}.get(change, change)
        metadata['files'][0][key] = 'invalid'
    client = Client(archive, metadata)
    records, issues = collect(tmp_path, client)
    assert not records and not client.downloads
    assert issues[0]['reason'] == 'source_failed'


def test_config_license_denial_and_zero_candidates_no_archive_download(tmp_path, monkeypatch):
    archive, metadata, _ = fixture(monkeypatch)
    client = Client(archive, metadata)
    settings = Settings()
    settings.sources.allowed_licenses = ['cc0-1.0']
    records, issues = collect(tmp_path, client, settings)
    assert not records and not client.downloads
    assert 'license_not_allowed' in issues[0]['detail']
    assert btxrd.btxrd_records(TaskSpec(description='x', queries=['x']), settings, tmp_path, client, [], 0) == []


def test_tampered_archive_rejected_independently_of_fetcher(tmp_path, monkeypatch):
    archive, metadata, _ = fixture(monkeypatch)
    damaged = bytearray(archive)
    damaged[10] ^= 1
    records, issues = collect(tmp_path, Client(bytes(damaged), metadata))
    assert not records
    assert 'size/MD5 mismatch' in issues[0]['detail']


@pytest.mark.parametrize('bad', ['../escape.jpeg', '/absolute.jpeg', 'BTXRD/../escape.jpeg', 'BTXRD/./x', 'BTXRD//x'])
def test_unsafe_archive_members_fail_without_extraction(tmp_path, monkeypatch, bad):
    archive, metadata, _ = fixture(monkeypatch, extra=(bad, b'invalid'))
    records, issues = collect(tmp_path, Client(archive, metadata))
    assert not records
    assert 'Unsafe' in issues[0]['detail']
    assert not (tmp_path.parent / 'escape.jpeg').exists()


def test_zip_symlinks_and_decompression_bombs_rejected():
    for symbolic in (True, False):
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as z:
            if symbolic:
                item = zipfile.ZipInfo('BTXRD/link')
                item.create_system = 3
                item.external_attr = (0o120777 << 16)
                z.writestr(item, '/etc/passwd')
            else:
                z.writestr('bomb', b'0' * 100000)
        with zipfile.ZipFile(io.BytesIO(output.getvalue())) as z, pytest.raises(FetchError):
            btxrd._safe_members(z)


@pytest.mark.parametrize('options', [{'formula': True}, {'wrong_header': True}, {'entity': True}])
def test_untrusted_spreadsheet_not_executed(tmp_path, monkeypatch, options):
    archive, metadata, _ = fixture(monkeypatch, **options)
    records, issues = collect(tmp_path, Client(archive, metadata))
    assert not records and issues[0]['reason'] == 'source_failed'


@pytest.mark.parametrize('options', [{'missing': True}, {'wrong_pair': True}])
def test_pairing_errors_quarantined(tmp_path, monkeypatch, options):
    archive, metadata, _ = fixture(monkeypatch, **options)
    records, issues = collect(tmp_path, Client(archive, metadata))
    assert len(records) == 2
    assert all(r.metadata['original_labels']['image_id'] != 'IMG000001.jpeg' for r in records)
    assert any(i['reason'] == 'source_quality_quarantined' for i in issues)


def test_conflicting_labels_and_duplicate_rows_are_all_quarantined(tmp_path, monkeypatch):
    originals = [row(1), row(1, 'benign'), row(2), row(3, 'normal')]
    originals[2]['benign'] = '1'
    archive, metadata, _ = fixture(monkeypatch, originals)
    records, issues = collect(tmp_path, Client(archive, metadata))
    assert len(records) == 1 and records[0].metadata['annotation_class'] == 'normal'
    assert len([i for i in issues if i['reason'] == 'source_quality_quarantined']) == 3


def test_duplicate_class_conflict_outside_sampling_quota_is_excluded(tmp_path, monkeypatch):
    originals = [row(1, 'benign'), row(2, 'normal'), row(3, 'malignant')]
    same = image('purple')
    archive, metadata, _ = fixture(monkeypatch, originals, image_overrides={
        'IMG000001.jpeg': same, 'IMG000002.jpeg': same + b'synthetic-container-trailer'})
    settings = Settings()
    settings.sources.max_records = 1
    records, issues = collect(tmp_path, Client(archive, metadata), settings)
    assert [record.metadata['original_labels']['image_id'] for record in records] == ['IMG000003.jpeg']
    assert len(issues) == 2
    report = json.loads((tmp_path / 'btxrd-v1/selection_report.json').read_text())
    assert report['original_rows'] == 3
    assert report['preselection_quality']['status_counts'] == {'eligible': 1, 'quarantined': 2, 'duplicate': 0}
    assert report['preselection_quality']['reason_counts']['pixel_class_conflict'] == 2
    groups = json.loads((tmp_path / 'btxrd-v1/quality/duplicate_groups.json').read_text())
    assert len({member['image_sha256'] for member in groups[0]['members']}) == 2
    receipt = records[0].metadata
    assert receipt['source_quality']['status'] == 'eligible'
    for part in ('report', 'decisions'):
        assert receipt[f'source_quality_{part}_sha256'] == hashlib.sha256(
            (tmp_path / f'btxrd-v1/quality/{part}.json').read_bytes()).hexdigest()


def test_identical_labels_deduplicate_before_generation_and_preserve_aliases(tmp_path, monkeypatch):
    originals = [row(1, 'normal'), row(2, 'normal')]
    originals[1].update(center='3', age='55', gender='M')
    same = image('blue')
    archive, metadata, _ = fixture(monkeypatch, originals, image_overrides={row['image_id']: same for row in originals})
    records, issues = collect(tmp_path, Client(archive, metadata))
    assert len(records) == 1 and records[0].metadata['original_labels'] == originals[0]
    assert records[0].metadata['source_quality']['duplicate_source_ids'] == ['figshare:27865398:v1:IMG000002.jpeg']
    assert records[0].group_id == btxrd.GROUP_ID and records[0].patient_id is None
    assert [issue['reason'] for issue in issues] == ['source_quality_duplicate']
    decisions = json.loads((tmp_path / 'btxrd-v1/quality/decisions.json').read_text())
    assert [item['original_labels'] for item in decisions] == originals


def test_anatomy_and_pelvic_ambiguity_are_quarantined_separately(tmp_path, monkeypatch):
    originals = [row(1), row(2), row(3)]
    originals[0]['upper limb'] = '1'  # Femur with only upper-limb flag.
    originals[1]['pelvis'] = '1'     # Femur/pelvis field ambiguity.
    archive, metadata, _ = fixture(monkeypatch, originals)
    records, issues = collect(tmp_path, Client(archive, metadata))
    assert [record.metadata['original_labels']['image_id'] for record in records] == ['IMG000003.jpeg']
    report = json.loads((tmp_path / 'btxrd-v1/quality/report.json').read_text())
    assert report['reason_counts']['anatomy_region_conflict'] == 1
    assert report['reason_counts']['pelvis_limb_semantics_ambiguous'] == 1
    assert len(issues) == 2


def test_invalid_class_duplicate_cannot_leave_clean_looking_partner(tmp_path, monkeypatch):
    originals = [row(1), row(2)]
    originals[1]['benign'] = '1'
    same = image('yellow')
    archive, metadata, _ = fixture(monkeypatch, originals, image_overrides={row['image_id']: same for row in originals})
    records, issues = collect(tmp_path, Client(archive, metadata))
    assert records == [] and len(issues) == 2


def test_all_quarantined_source_has_no_generation_or_judge_calls(tmp_path, monkeypatch):
    from finetune_data_lab import pipeline
    from test_pipeline import StubRunner, config
    originals = [row(1), row(2, 'normal')]
    same = image('red')
    archive, metadata, _ = fixture(monkeypatch, originals, image_overrides={row['image_id']: same for row in originals})
    client = Client(archive, metadata)
    runner = StubRunner()
    def collector(task, settings, directory):
        issues = []
        records = btxrd.btxrd_records(task, settings, directory, client, issues, 1)
        return records, issues
    result = pipeline.build('Synthetic source quality fixture; not medical validation.', config(),
                            tmp_path / 'run', runner=runner, collector=collector, validation_mode='fixture')
    assert [call['role'] for call in runner.requests] == ['planner']
    assert result['status'] == 'partial' and result['accepted_count'] == 0
    report = json.loads((tmp_path / 'run/dataset/report.json').read_text())
    assert report['metadata']['pipeline_metrics']['source_quality_reports']['btxrd']['original_rows'] == 2


def test_download_limit_propagates_for_pipeline_accounting(tmp_path, monkeypatch):
    archive, metadata, _ = fixture(monkeypatch)
    client = Client(archive, metadata)
    client.download = lambda *args, **kwargs: (_ for _ in ()).throw(DownloadLimit('bounded'))
    with pytest.raises(DownloadLimit, match='bounded'):
        collect(tmp_path, client)


def test_original_table_not_overwritten_on_resume(tmp_path, monkeypatch):
    archive, metadata, _ = fixture(monkeypatch)
    client = Client(archive, metadata)
    records, issues = collect(tmp_path, client)
    assert len(records) == 3 and not issues
    table = tmp_path / 'btxrd-v1/dataset.xlsx'
    table.write_bytes(b'tampered')
    records, issues = collect(tmp_path, client)
    assert not records
    assert 'Immutable BTXRD source changed' in issues[0]['detail']
    assert table.read_bytes() == b'tampered'
