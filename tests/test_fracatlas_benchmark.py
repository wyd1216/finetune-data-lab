"""Synthetic FracAtlas-schema fixtures; no medical truth acceptance claims."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zlib

from PIL import Image
import pytest

from finetune_data_lab import fracatlas_benchmark as frac
from finetune_data_lab.benchmark import (COMPARE_PROMPT, INDEPENDENT_PROMPT, IndependentAnswer,
                                        TextComparison, evaluate_benchmark)
from finetune_data_lab.models import Judgment, Settings
from finetune_data_lab.quality import inspect_image
from finetune_data_lab.storage import digest, read_json, write_json


def make_raw(tmp_path, *, changes=None, duplicate_pixels=False, corrupt_image=False):
    raw = tmp_path / 'raw'
    images = raw / 'fracatlas-images'
    images.mkdir(parents=True)
    rows, records, selected, members = [], [], [], []
    for index in range(12):
        name = f'IMG{index:07}.jpg'
        labels = dict.fromkeys(frac.COLUMNS, '0')
        labels.update(image_id=name)
        labels['hand' if index < 6 else 'leg'] = '1'
        labels[frac.VIEWS[index % 3]] = '1'
        if changes and index == 0:
            labels.update(changes)
        rows.append(labels)
        path = images / name
        if duplicate_pixels and index == 1:
            path.write_bytes((images / 'IMG0000000.jpg').read_bytes())
        elif corrupt_image and index == 0:
            path.write_bytes(b'clearly synthetic undecodable original')
        else:
            Image.new('RGB', (16, 18), (index * 19, 30 + index * 7, 100)).save(path)
        data = path.read_bytes()
        member = {'member': 'FracAtlas/images/Non_fractured/' + name, 'compressed_size': len(data),
                  'size': len(data), 'crc32': f'{zlib.crc32(data) & 0xffffffff:08x}'}
        members.append(member)
        selection = {'source_id': f'figshare:22363012:v7:{name}', 'image_id': name,
                     'original_labels': labels, 'csv_row_number': index + 2,
                     'archive': member}
        selected.append(selection)
        record = selection | {'image_path': 'fracatlas-images/' + name, 'patient_id': None,
            'source_group': 'fracatlas:figshare:22363012:v7:dataset', 'evaluation_only': True,
            'btxrd_identity_matches': [], 'raw_sha256': hashlib.sha256(data).hexdigest(), 'raw_bytes': len(data)}
        if not (corrupt_image and index == 0):
            record['integrity'] = inspect_image(path)
        records.append(record)
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=frac.COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    csv_bytes = text.getvalue().encode()
    (raw / 'fracatlas-v7-dataset.csv').write_bytes(csv_bytes)
    csv_sha = hashlib.sha256(csv_bytes).hexdigest()
    source_file = {'id': frac.FILE_ID, 'size': frac.FILE_SIZE, 'computed_md5': frac.FILE_MD5,
                   'download_url': f'https://ndownloader.figshare.com/files/{frac.FILE_ID}'}
    write_json(raw / 'fracatlas-figshare-v7.json', {'id': 22363012, 'version': 7,
        'files': [source_file], 'license': {'url': 'https://creativecommons.org/licenses/by/4.0/'}})
    write_json(raw / 'fracatlas-selection.json', {'source_article_id': 22363012, 'source_version': 7,
        'source_file': source_file, 'evaluation_only': True, 'csv_sha256': csv_sha, 'selected': selected})
    write_json(raw / 'fracatlas-metadata-audit.json', {'csv_sha256': csv_sha, 'image_members': members})
    (raw / 'fracatlas-reference-records.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
    hashes = {name: hashlib.sha256((raw / name).read_bytes()).hexdigest()
              for name in frac.SOURCE_FILES if name != 'fracatlas-acquisition.json'}
    write_json(raw / 'fracatlas-acquisition.json', {'selection_sha256': hashes['fracatlas-selection.json'],
        'source_csv_sha256': csv_sha, 'source_version': 7, 'source_file_id': frac.FILE_ID,
        'member_crc_verified': True, 'original_archive_md5_verified': False, 'artifact_sha256': hashes,
        'http_receipts': [{'url': source_file['download_url'], 'range': 'bytes=0-9', 'bytes': 10, 'sha256': 'a' * 64}]})
    return raw


def make_prepared(tmp_path, **options):
    raw = make_raw(tmp_path, **options)
    destination = tmp_path / 'prepared'
    report = frac.prepare_fracatlas_benchmark(raw, destination, synthetic_fixture=True)
    return raw, destination, report


def test_reference_targets_negatives_are_derived_and_original_labels_preserved(tmp_path):
    _, prepared, report = make_prepared(tmp_path)
    assert report['benchmark_type'] == frac.BENCHMARK_TYPE
    assert report['cases'] == 48 and report['images'] == 12
    assert report['provenance']['status'] == 'synthetic_fixture'
    assert report['provenance']['original_archive_md5_verified'] is False
    assert report['model_calls'] == report['network_requests'] == 0
    cases = read_json(prepared / 'cases.json')
    refs = {item['id']: item for item in read_json(prepared / 'references.json')}
    for case in cases:
        row = refs[case['reference_id']]['original']
        task_id = case['task_id']
        field = ('hand' if row['hand'] == '1' else 'leg') if task_id == 'body_region' else next(key for key in frac.VIEWS if row[key] == '1')
        expected = frac.MAPPING[task_id]['targets'][field][1]
        assert case['reference_answer'] == expected
        assert case['candidate_answer'] == (expected if case['expected_accept'] else frac.MAPPING[task_id]['negative'][field])
        assert case['question'] == frac.MAPPING[task_id]['question']
        assert case['candidate_answer'] != expected if not case['expected_accept'] else case['candidate_answer'] == expected
    assert frac.verify_fracatlas_preparation(prepared) == report
    assert not any('tumor' in case['task_id'] for case in cases)


@pytest.mark.parametrize('changes', [{'mixed': '1'}, {'multiscan': '1'}, {'leg': '1'},
                                     {'lateral': '1'}, {'hand': '0', 'hip': '1'}, {'hand': '0', 'shoulder': '1'}])
def test_ambiguous_or_unsupported_fields_never_form_reference_pairs(tmp_path, changes):
    _, prepared, report = make_prepared(tmp_path, changes=changes)
    assert report['cases'] == 44
    assert report['excluded_images']['IMG0000000.jpg']
    assert all(case['image_name'] != 'IMG0000000.jpg' for case in read_json(prepared / 'cases.json'))


def test_same_pixel_label_conflicts_quarantine_whole_group_and_split_by_pixels(tmp_path):
    _, prepared, report = make_prepared(tmp_path, duplicate_pixels=True)
    assert report['cases'] == 40
    assert 'same_pixel_reference_conflict' in report['excluded_images']['IMG0000000.jpg']
    assert 'same_pixel_reference_conflict' in report['excluded_images']['IMG0000001.jpg']
    images = read_json(prepared / 'identity_manifest.json')['images']
    assert images[0]['pixel_sha256'] == images[1]['pixel_sha256']
    assert images[0]['split'] == images[1]['split']
    references = read_json(prepared / 'references.json')
    for name in {reference['image_name'] for reference in references}:
        assert len({reference['split'] for reference in references if reference['image_name'] == name}) == 1


def test_undecodable_original_is_preserved_quarantined_without_invented_pixels(tmp_path):
    raw, prepared, report = make_prepared(tmp_path, corrupt_image=True)
    assert report['cases'] == 44
    assert report['images_by_split']['not_assigned'] == 1
    assert (prepared / 'images/IMG0000000.jpg').read_bytes() == (raw / 'fracatlas-images/IMG0000000.jpg').read_bytes()
    manifest = read_json(prepared / 'identity_manifest.json')
    assert len(manifest['images']) == 11 and len(manifest['undecodable_images']) == 1
    assert manifest['undecodable_images'][0]['pixel_sha256'] is None
    assert frac.verify_fracatlas_preparation(prepared) == report


class Runner:
    def __init__(self):
        self.calls = []

    @property
    def stats(self):
        return {'model_calls': len(self.calls), 'backend': 'fixture', 'judge_model': 'fixture', 'total_tokens': 0}

    def structured(self, role, system, user, schema, images=None):
        content = json.loads(user)
        self.calls.append((system, content, images))
        assert content['task'] == frac.TASK
        assert 'reference_answer' not in user and 'reference_target_code' not in user and 'expected_accept' not in user
        assert 'original_labels' not in user and 'csv_row_number' not in user and 'reference_evaluation' not in user
        if system == INDEPENDENT_PROMPT:
            assert 'answer' not in content
            return IndependentAnswer(answerable=True, answer='上肢', reason='Synthetic test response')
        if system == COMPARE_PROMPT:
            assert schema is TextComparison and not images
            return TextComparison(agreement=True, task_relevant=True, question_quality=5,
                                  reason='Synthetic text-only comparison')
        return Judgment(evidence_supported=True, visually_answerable=True, answer_consistent=True,
                        task_relevant=True, question_quality=5, reason='Synthetic test response')


def test_external_dispatch_uses_chinese_task_hides_reference_and_binds_resume(tmp_path):
    _, prepared, preparation = make_prepared(tmp_path)
    runner = Runner()
    report = evaluate_benchmark(prepared, tmp_path / 'run', Settings(), runner=runner, max_cases=4)
    assert report['validation_mode'] == 'fixture' and report['version'] == frac.VERSION
    assert report['task']['language'] == 'Chinese'
    assert report['metrics']['candidate_visible']['false_acceptance_rate'] == 1
    invocation = read_json(tmp_path / 'run/invocation.json')
    assert invocation['task'] == frac.TASK and invocation['mapping_sha256'] == preparation['mapping_sha256']
    before = len(runner.calls)
    evaluate_benchmark(prepared, tmp_path / 'run', Settings(), runner=runner, max_cases=4)
    assert len(runner.calls) == before
    assert any(system == INDEPENDENT_PROMPT for system, _, _ in runner.calls)


def test_exact_projection_agreement_is_text_only_and_not_rejected_for_missing_image(tmp_path, monkeypatch):
    import finetune_data_lab.benchmark as benchmark

    _, prepared, _ = make_prepared(tmp_path)
    cases = read_json(prepared / 'cases.json')
    positive = next(case for case in cases if case['task_id'] == 'projection'
                    and case['reference_answer'] == '正位' and case['expected_accept'])
    selected = [case for case in cases if case['reference_id'] == positive['reference_id']]
    # This synthetic contract regression isolates the observed interface failure;
    # it does not change the production case-selection policy or any references.
    monkeypatch.setattr(benchmark, '_select_cases', lambda *args, **kwargs: selected)

    class ProjectionRunner(Runner):
        def structured(self, role, system, user, schema, images=None):
            result = super().structured(role, system, user, schema, images)
            if schema is IndependentAnswer:
                return result.model_copy(update={'answer': '正位'})
            if schema is TextComparison:
                assert images is None
                value = json.loads(user)
                assert value['independent_answer']['answer'] == '正位'
                return result.model_copy(update={'agreement': value['answer'] == '正位'})
            return result

    frozen = {path: path.read_bytes() for path in prepared.rglob('*') if path.is_file()}
    runner = ProjectionRunner()
    report = evaluate_benchmark(prepared, tmp_path / 'run', Settings(), runner=runner,
                                max_cases=2, split=positive['split'])
    metrics = report['metrics']['answer_then_compare']
    assert metrics['false_rejections'] == metrics['false_acceptances'] == 0
    events = [json.loads(line) for line in (tmp_path / 'run/evaluations.jsonl').read_text().splitlines()]
    paired = [event for event in events if event['method'] == 'answer_then_compare']
    assert {event['expected_accept']: event['accepted'] for event in paired} == {True: True, False: False}
    assert all(event['judgment'] is None and event['comparison'] for event in paired)
    assert {path: path.read_bytes() for path in frozen} == frozen


@pytest.mark.parametrize('target', ['candidate', 'reference', 'task', 'mapping'])
def test_rehashed_prepared_reference_tampering_rejected_before_model_calls(tmp_path, target):
    _, prepared, _ = make_prepared(tmp_path)
    preparation = read_json(prepared / 'preparation.json')
    if target == 'candidate':
        cases = read_json(prepared / 'cases.json')
        cases[0]['candidate_answer'] = '伪造类别'
        write_json(prepared / 'cases.json', cases)
        preparation['case_digest'] = digest(cases)
    elif target == 'reference':
        refs = read_json(prepared / 'references.json')
        refs[0]['original']['hand'] = '0'
        write_json(prepared / 'references.json', refs)
        preparation['reference_digest'] = digest(refs)
    elif target == 'task':
        preparation['task']['language'] = 'English'
    else:
        preparation['mapping_sha256'] = 'a' * 64
    write_json(prepared / 'preparation.json', preparation)
    runner = Runner()
    with pytest.raises(ValueError, match='rederivation'):
        evaluate_benchmark(prepared, tmp_path / 'run', Settings(), runner=runner, max_cases=2)
    assert not runner.calls


def test_real_preparation_requires_pinned_original_csv_and_declares_no_fullzip_verification(tmp_path):
    raw = make_raw(tmp_path)
    with pytest.raises(ValueError, match='CSV checksum'):
        frac.prepare_fracatlas_benchmark(raw, tmp_path / 'real')
    acquisition = read_json(raw / 'fracatlas-acquisition.json')
    acquisition['original_archive_md5_verified'] = True
    write_json(raw / 'fracatlas-acquisition.json', acquisition)
    with pytest.raises(ValueError, match='acquisition binding'):
        frac.prepare_fracatlas_benchmark(raw, tmp_path / 'invalid', synthetic_fixture=True)


def test_frozen_raw_csv_corruption_is_detected_even_with_rehashed_prepared_cases(tmp_path):
    _, prepared, _ = make_prepared(tmp_path)
    csv_path = prepared / 'source/fracatlas-v7-dataset.csv'
    csv_path.write_bytes(csv_path.read_bytes().replace(b'IMG0000000.jpg,1,0', b'IMG0000000.jpg,0,1'))
    with pytest.raises(ValueError, match='artifact checksum'):
        frac.verify_fracatlas_preparation(prepared)


def test_output_no_overwrite_and_workdir_portable_prepared_copy(tmp_path):
    raw = make_raw(tmp_path)
    output = tmp_path / 'shared' / 'reference-v1'
    work_dir = tmp_path / 'runs' / 'staging'
    report = frac.prepare_fracatlas_benchmark(raw, output, work_dir=work_dir, synthetic_fixture=True)
    assert not list(work_dir.iterdir())
    assert frac.verify_fracatlas_preparation(output) == report
    with pytest.raises(FileExistsError):
        frac.prepare_fracatlas_benchmark(raw, output, synthetic_fixture=True)
    with pytest.raises(ValueError, match='separate'):
        frac.prepare_fracatlas_benchmark(raw, raw / 'nested-output', synthetic_fixture=True)
    assert all(str(raw) not in path.read_text() for path in output.glob('*.json'))
