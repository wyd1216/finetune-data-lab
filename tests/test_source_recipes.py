"""Deterministic reference supervision; synthetic figures are not medical data."""
import json

import pytest

from finetune_data_lab import source_recipes as recipes
from finetune_data_lab.curated_source import load_btxrd_quality_index
from finetune_data_lab.export import verify_export
from finetune_data_lab.storage import digest
from test_curated_source import material


def records(tmp_path, monkeypatch):
    _, index = material(tmp_path, monkeypatch)
    result, _ = load_btxrd_quality_index(index)
    for record in result:
        record.split = 'train'
    return result, index


def test_mapping_preserves_literal_source_fields_and_never_creates_judgments(tmp_path, monkeypatch):
    source, _ = records(tmp_path, monkeypatch)
    record = source[0]
    before = record.model_dump(mode='json')
    # Synthetic source fixture has no anatomy labels; broad region is explicit.
    record.metadata['original_labels']['lower limb'] = '1'
    record.metadata['original_labels_sha256'] = digest(record.metadata['original_labels'])
    for recipe in recipes.RECIPES:
        sample = recipes.make_source_sample(record, recipe)
        assert 'judgment' not in sample.model_dump()
        assert sample.supervision.selected_source_fields == {field: record.metadata['original_labels'][field]
                                                            for field in recipes.RECIPES[recipe]['fields']}
        recipes.validate_source_sample(sample, record)
        assert sample.qa.question == recipes.RECIPES[recipe]['question']
    assert before['images'] == record.model_dump(mode='json')['images']


def test_ambiguous_projection_is_skipped_not_arbitrarily_resolved(tmp_path, monkeypatch):
    sources, _ = records(tmp_path, monkeypatch)
    record = sources[0]
    record.metadata['original_labels'].update(frontal='1', lateral='1')
    record.metadata['original_labels_sha256'] = digest(record.metadata['original_labels'])
    with pytest.raises(ValueError, match='exactly one'):
        recipes.make_source_sample(record, 'projection')
    samples, report = recipes.select_source_samples([record], 3, 42, ['projection'])
    assert samples == [] and len(report['skipped_recipe_records']) == 1


def test_zero_detailed_anatomy_does_not_become_negative_anatomy_supervision(tmp_path, monkeypatch):
    sources, _ = records(tmp_path, monkeypatch)
    record = next(r for r in sources if r.metadata['annotation_class'] == 'normal')
    from finetune_data_lab.btxrd import ANATOMY
    for field in ANATOMY:
        record.metadata['original_labels'][field] = '0'
    record.metadata['original_labels']['upper limb'] = '1'
    record.metadata['original_labels_sha256'] = digest(record.metadata['original_labels'])
    sample = recipes.make_source_sample(record, 'body_region')
    assert sample.qa.answer == '上肢'
    assert set(sample.supervision.selected_source_fields) == {'upper limb', 'lower limb', 'pelvis'}
    assert recipes.make_source_sample(record, 'tumor_class').qa.answer == '无肿瘤对照'
    with pytest.raises(ValueError, match='Unsupported'):
        recipes.make_source_sample(record, 'lesion_location')


def test_selection_is_deterministic_and_one_task_per_unique_image(tmp_path, monkeypatch):
    sources, _ = records(tmp_path, monkeypatch)
    first, report = recipes.select_source_samples(sources, 100, 42, ['projection', 'tumor_class'])
    second, _ = recipes.select_source_samples(list(reversed(sources)), 100, 42, ['projection', 'tumor_class'])
    assert first == second
    assert len(first) == len(sources) == len({sample.evidence_id for sample in first})
    assert report['selected_samples'] == report['unique_source_images'] == len(sources)
    assert report['available_recipe_targets'] == 2 * len(sources)
    duplicate = sources[0].model_copy(deep=True, update={'id':'duplicate-alias'})
    with pytest.raises(ValueError, match='unique normalized'):
        recipes.select_source_samples([*sources,duplicate], 10, 42, ['projection'])


def test_end_to_end_partial_is_loadable_and_resume_needs_no_source_loading(tmp_path, monkeypatch):
    _, index = records(tmp_path, monkeypatch)
    run = tmp_path / 'run'
    result = recipes.build_source_dataset(index, run, target=100, recipes=['projection','tumor_class'])
    assert result['status'] == 'partial' and result['accepted_count'] == 2
    assert result['model_calls'] == 0
    assert verify_export(run/'dataset')['schema_version'] == 3
    import finetune_data_lab.curated_source as loader
    monkeypatch.setattr(loader, 'load_btxrd_quality_index', lambda *a, **k: pytest.fail('completed resume loaded sources'))
    assert recipes.build_source_dataset(index, run, target=100, recipes=['projection','tumor_class'],resume=True) == result
    with pytest.raises(ValueError, match='Resume requires'):
        recipes.build_source_dataset(index,run,target=99,recipes=['projection','tumor_class'],resume=True)


def test_benchmark_exclusion_remains_active_and_empty_result_is_partial(tmp_path, monkeypatch):
    source, index = records(tmp_path, monkeypatch)
    from finetune_data_lab.quality import inspect_image
    benchmark = tmp_path/'benchmark.json'
    benchmark.write_text(json.dumps({'images':[inspect_image(source[0].images[0].path)]}))
    result = recipes.build_source_dataset(index,tmp_path/'run',target=1,benchmark_manifest=benchmark)
    assert result['status']=='partial' and result['accepted_count']==0
    report=json.loads((tmp_path/'run/dataset/report.json').read_text())['metadata']
    assert report['benchmark_exclusion']['configured']
    assert report['benchmark_exclusion']['excluded_groups']


def test_recipe_version_changes_block_old_cache(tmp_path, monkeypatch):
    _, index = records(tmp_path,monkeypatch)
    recipes.build_source_dataset(index,tmp_path/'run',target=1,recipes=['projection'])
    monkeypatch.setattr(recipes,'RECIPE_VERSION','next-recipe-version')
    with pytest.raises(ValueError,match='Resume requires'):
        recipes.build_source_dataset(index,tmp_path/'run',target=1,recipes=['projection'],resume=True)


@pytest.mark.parametrize('location', ['source', 'child', 'parent', 'symlink_child'])
def test_run_directory_cannot_modify_immutable_source_corpus(tmp_path, monkeypatch, location):
    source, index = material(tmp_path, monkeypatch)
    if location == 'source':
        run = source
    elif location == 'child':
        run = source / 'nested-run'
    elif location == 'parent':
        run = source.parent
    else:
        alias = tmp_path / 'source-alias'
        alias.symlink_to(source, target_is_directory=True)
        run = alias / 'nested-run'
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns)
              for root in (source.parent, index) for path in root.rglob('*') if path.is_file()}
    with pytest.raises(ValueError, match='immutable source corpus'):
        recipes.build_source_dataset(index, run, target=1, recipes=['projection'])
    after = {path: (path.read_bytes(), path.stat().st_mtime_ns)
             for root in (source.parent, index) for path in root.rglob('*') if path.is_file()}
    assert before == after
    assert not (run / '.run.lock').exists()


@pytest.mark.parametrize('locator', [None, '', '/absolute/source', '../bad\\source'])
def test_invalid_source_locator_fails_before_creating_run_files(tmp_path, monkeypatch, locator):
    _, index = material(tmp_path, monkeypatch)
    path = index / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['source_corpus']['path'] = locator
    path.write_text(json.dumps(manifest))
    run = tmp_path / 'unpublished-run'
    with pytest.raises(ValueError, match='source corpus locator'):
        recipes.build_source_dataset(index, run, target=1, recipes=['projection'])
    assert not run.exists()
