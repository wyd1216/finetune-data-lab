"""Independent CPU framework acceptance for source-seeded ULS candidates.

Only clean image and the common point-conditioned question enter the loader.
Source masks and native indices remain verification sidecars; no weights/train.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .uls_voi_framework import _pins, _write, _rows, _contained, _python_executable, _output_path
from .uls_voi_batch_framework import (_sha, _digest, _input_path,
    _candidate_rows as _base_rows, _view as _base_view, _capture_checker as _base_capture)

VERSION = "uls-source-seeded-framework-preprocessing-1"
PACKAGE_PURPOSE = "source_supervised_preprocessing_candidates"
SPLIT = "train_candidate_only"
POINT_TEXT = "[502,502]"
CONTROLS = ("prompt_supervision_error_rejected", "truncation_rejected",
    "multi_image_order_error_rejected", "spatial_flip_rejected", "wrong_point_rejected", "off_target_point_rejected")
FLAGS = ("all_selected_rows_covered", "prompt_mask_verified", "answer_boundary_verified",
    "image_mask_verified", "padding_mask_verified", "no_truncation")
IMPLEMENTATIONS = ("__init__.py", "uls_voi_seeded_framework.py", "uls_voi_seeded.py",
    "uls_voi_batch_framework.py", "uls_voi_batch.py", "uls_voi_framework.py", "uls_voi_trial.py",
    "framework_validation.py", "localization_framework.py", "quality.py", "models.py",
    "benchmark_raw_images.py", "benchmark_documents.py", "grayscale16.py", "uls_voi_quality.py",
    "storage.py", "ai.py", "inference.py", "codex_backend.py", "detection_evaluation.py",
    "localization_evaluation.py", "localization_metrics.py")


def _input_pins(acq, candidates, split, benchmark, parent, package):
    return {"source_files": _pins(acq), "parent_package_files": _pins(parent),
        "seeded_package_files": _pins(package), "candidates_sha256": _sha(candidates),
        "official_split_sha256": _sha(split), "benchmark_sha256": _sha(benchmark)}


def _point_geometry(seed, mask_path, width, height, source_k):
    """Verify pixel-center nearest-point quantization, distinct from box edges."""
    from PIL import Image
    fields = {"native_voxel_index", "pixel_index_xy", "pixel_center_xy", "normalized_xy",
        "normalized_roundtrip_pixel_xy", "source_mask_foreground_verified", "selection"}
    if (not isinstance(seed, dict) or set(seed) != fields or (width, height) != (256, 256)
            or type(source_k) is not int or source_k != 64
            or seed["native_voxel_index"] != [128, 128, 64] or seed["pixel_index_xy"] != [128, 128]
            or any(type(v) is not int for v in seed["native_voxel_index"])
            or any(type(v) is not int for v in seed["pixel_index_xy"])
            or seed["pixel_center_xy"] != [128.5, 128.5]
            or seed["source_mask_foreground_verified"] is not True
            or seed["selection"] != "project_deterministic_VOI_center_not_original_exact_click_field"):
        raise ValueError("Seed must retain the fixed source VOI-center index and pixel-center semantics")
    sizes = [width, height]; indices = seed["pixel_index_xy"]
    normalized = [((2*i + 1)*1000 + size) // (2*size) for i, size in zip(indices, sizes, strict=True)]
    supplied = seed["normalized_xy"]
    if (not isinstance(supplied, list) or any(type(v) is not int for v in supplied)
            or supplied != normalized or supplied != [502, 502]):
        raise ValueError("Seed nearest-point normalization differs; do not use bbox outward rounding")
    inverse_index = [v*size//1000 for v, size in zip(normalized, sizes, strict=True)]
    if seed["normalized_roundtrip_pixel_xy"] != inverse_index or inverse_index != indices:
        raise ValueError("Seed normalized point does not return to the original native pixel")
    with Image.open(mask_path) as mask:
        mask.load()
        if mask.size != (width, height) or mask.mode != "L" or mask.getpixel(tuple(indices)) not in (1, 255):
            raise ValueError("Seed is outside the retained source target mask")
    centers = [i + 0.5 for i in indices]
    scaled = [v*896/size for v, size in zip(centers, sizes, strict=True)]
    quantized = [v*896/1000 for v in normalized]
    errors = [abs(a-b) for a, b in zip(scaled, quantized, strict=True)]
    if any(error > 896/2000 + 1e-12 for error in errors):
        raise ValueError("Seed resize exceeds its nearest-point quantization bound")
    return {"native_voxel_index": seed["native_voxel_index"], "pixel_index_xy": indices,
        "pixel_center_xy": centers, "normalized_xy": normalized,
        "normalized_roundtrip_pixel_xy": inverse_index, "source_mask_foreground_verified": True,
        "normalization": "nearest pixel-center, ties upward; inverse index=floor(q*size/1000)",
        "box_normalization_is_separate_outward_edges": True,
        "source_point_in_processed_space": scaled, "normalized_point_in_processed_space": quantized,
        "processed_point_error_pixels": errors, "processed_nearest_point_error_bound_pixels": [896/2000]*2,
        "whole_image_normalized_point_invariant": True, "point_burned_into_image": False,
        "physical_units_required": False, "original_exact_source_click_claimed": False}


def _candidate_rows(package, question):
    if question.count(POINT_TEXT) != 1:
        raise ValueError("Seed must appear exactly once in the fixed common question")
    cases, adapters = _base_rows(package, question)
    samples = _rows(package / "accepted.jsonl")
    for case, sample in zip(cases, samples, strict=True):
        ref = sample["reference"]
        if ref.get("seed_space") != "full_image_normalized_0_1000":
            raise ValueError("Seed coordinate space must be full-image normalized x/y")
        dimensions = case["geometry"]["original_size"]
        point = _point_geometry(ref.get("seed"), _contained(package, ref["reference_mask"]),
            dimensions["width"], dimensions["height"], ref.get("source_k_index"))
        case["geometry"]["seed_geometry"] = point
        case["seed_reference"] = ref["seed"]
        case["source_mask_path"] = _contained(package, ref["reference_mask"])
    return cases, adapters


def _view(package, scratch, *, question):
    seeded_cases, _ = _candidate_rows(package, question)
    cases = _base_view(package, scratch, question=question)
    for case, seeded in zip(cases, seeded_cases, strict=True):
        if case["sample_id"] != seeded["sample_id"]:
            raise ValueError("Seeded loader view reordered targets")
        case.update(geometry=seeded["geometry"], seed_reference=seeded["seed_reference"],
                    source_mask_path=seeded["source_mask_path"])
    return cases


def _capture_checker(checker, cases, token_rows):
    captured = _base_capture(checker, cases, token_rows)
    def capture(package, processor, limit, **kwargs):
        start = kwargs.get("offset", 0)
        batch, expected, images = captured(package, processor, limit, **kwargs)
        for local, (prompt, _) in enumerate(expected):
            decoded = processor.tokenizer.decode(prompt, skip_special_tokens=True,
                clean_up_tokenization_spaces=False).replace(" ", "")
            if decoded.count(POINT_TEXT) != 1:
                raise ValueError("Actual processor prompt lost or changed the source seed point")
            token_rows[start+local].update(seed_prompt_verified=True, seed_normalized_xy=[502, 502])
        return batch, expected, images
    return capture

def _implementation_hashes():
    return {name: _sha(Path(__file__).with_name(name)) for name in IMPLEMENTATIONS}

def validate_implementation_pins(expected, observed):
    if not isinstance(expected, dict) or not isinstance(observed, dict) or set(expected) != set(IMPLEMENTATIONS) or (set(observed) != set(IMPLEMENTATIONS)) or any((not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None for value in (*expected.values(), *observed.values()))) or (expected != observed):
        raise ValueError('Batch framework implementation bytes changed')

def _receipt_paths(receipt):
    names = ('acquisition_directory', 'candidates_path', 'official_split_path', 'benchmark_manifest_path', 'parent_package_directory', 'package_directory', 'processor_directory')
    if any((not isinstance(receipt.get(name), str) for name in names)):
        raise ValueError('Worker receipt has missing source paths')
    return tuple((_input_path(receipt[name], name.endswith('directory')) for name in names))

def _worker_inputs(paths, receipt):
    from .framework_validation import _processor_hashes
    validate_implementation_pins(receipt['code_files'], _implementation_hashes())
    acq, candidates, split, benchmark, parent_package, package, processor = paths
    if _input_pins(acq, candidates, split, benchmark, parent_package, package) != receipt['input_pins'] or _processor_hashes(processor) != receipt['processor_files']:
        raise ValueError('Worker candidate/source/metadata/benchmark/processor inputs changed')
    external = receipt.get('development_reference_files')
    if not isinstance(external, dict) or not external or any((_sha(_input_path(path, False)) != expected for path, expected in external.items())):
        raise ValueError('Worker fixed development reference inputs changed')

def _validate_worker_result(result, framework, receipt, receipt_sha):
    original = result.get('original', {})
    count, size = (receipt['accepted'], receipt['batch_size'])
    ids = receipt['ordered_sample_ids']
    if result.get('version') != VERSION or result.get('status') != 'passed' or result.get('purpose') != PACKAGE_PURPOSE or (result.get('intended_split') != 'train') or (result.get('training_eligible') is not False) or (result.get('framework') != framework) or (result.get('code_files') != receipt['code_files']) or (result.get('processor_files') != receipt['processor_files']) or (result.get('worker_inputs_sha256') != receipt_sha) or (result.get('formal_training_rows_created') != 0) or (result.get('training_started') is not False) or (result.get('model_weights_loaded') is not False) or (result.get('original_split') != SPLIT) or (result.get('temporary_loader_split_name') != 'train') or (result.get('source_use_eligibility_determined') is not False) or (result.get('metric_measurement_validated') is not False) or (result.get('medical_accuracy') != 'not_established') or (result.get('multi_image_order_verified') is not True) or any((result.get('negative_controls', {}).get(key) is not True for key in CONTROLS)) or (type(original.get('samples')) is not int) or (original.get('samples') != count) or (type(original.get('images')) is not int) or (original.get('images') != count) or (original.get('batch_size') != size) or any((original.get(flag) is not True for flag in FLAGS)):
        raise ValueError('Framework did not pass complete train-candidate preprocessing')
    batches = original.get('batches')
    expected_ranges = [(start, min(start + size, count)) for start in range(0, count, size)]
    if not isinstance(batches, list) or len(batches) != len(expected_ranges) or original.get('batch_count') != len(batches):
        raise ValueError('Framework batch coverage or tail is missing')
    observed_ids, observed_rows, shapes = ([], [], [])
    for batch, (start, stop), adapter_sha in zip(batches, expected_ranges, receipt['adapter_batch_sha256'][framework], strict=True):
        rows = batch.get('localization_geometry', {}).get('rows', [])
        shape = [stop - start, 3, 896, 896]
        if batch.get('start') != start or batch.get('stop') != stop or batch.get('samples') != stop - start or (batch.get('images') != stop - start) or (batch.get('pixel_values_shape') != shape) or (batch.get('adapter_rows_sha256') != adapter_sha) or (batch.get('localization_geometry', {}).get('status') != 'passed') or (batch.get('localization_geometry', {}).get('samples') != stop - start) or ([r.get('sample_id') for r in rows] != ids[start:stop]) or any((batch.get(flag) is not True for flag in FLAGS if flag != 'all_selected_rows_covered')):
            raise ValueError('Framework batch range/order/pixels/adapter digest differs')
        for row in rows:
            expected_case = receipt['case_geometry'][row['sample_id']]
            point = row.get('seed_geometry', {})
            if (point.get('normalized_xy') != [502, 502] or point.get('native_voxel_index') != [128, 128, 64]
                    or point.get('normalized_roundtrip_pixel_xy') != [128, 128]
                    or point.get('source_mask_foreground_verified') is not True
                    or point.get('whole_image_normalized_point_invariant') is not True
                    or point.get('point_burned_into_image') is not False):
                raise ValueError('Framework seed geometry is missing or inconsistent')
            if row.get('independent_full_resize_pixels_verified') is not True or row.get('quantization_verified') is not True or row.get('outward_coverage') is not True or any((row.get(key) != value for key, value in expected_case.items())) or (type(row.get('maximum_absolute_pixel_error')) not in (int, float)) or (not math.isfinite(row['maximum_absolute_pixel_error'])) or (not 0 <= row['maximum_absolute_pixel_error'] <= 1e-06):
                raise ValueError('Framework pixel geometry was not verified')
        profile = batch['localization_geometry'].get('profile', {})
        if profile.get('full_image_resize_only') is not True or any((profile.get(flag) is not False for flag in ('crop', 'padding', 'pan_and_scan', 'rotation'))) or profile != original.get('localization_geometry', {}).get('profile'):
            raise ValueError('Framework changed whole-image geometry profile')
        observed_ids.extend((r['sample_id'] for r in rows))
        observed_rows.extend(rows)
        shapes.append(shape)
    geometry = original.get('localization_geometry', {})
    token_rows = result.get('per_example_tokens', [])
    if any(row.get('seed_prompt_verified') is not True or row.get('seed_normalized_xy') != [502, 502] for row in token_rows):
        raise ValueError('Actual framework prompt seed was not verified')
    if observed_ids != ids or geometry.get('rows') != observed_rows or geometry.get('status') != 'passed' or (original.get('pixel_values_shapes') != shapes) or (geometry.get('samples') != count) or (len(token_rows) != count) or ([r.get('index') for r in token_rows] != list(range(count))) or ([r.get('sample_id') for r in token_rows] != ids) or any((type(r.get('actual_supervised_tokens')) is not int or r['actual_supervised_tokens'] < 1 or type(r.get('expected_answer_tokens')) is not int or (r.get('expected_answer_tokens') != r['actual_supervised_tokens']) or (r.get('answer_supervision_verified') is not True) or (type(r.get('prompt_tokens')) is not int) or (r['prompt_tokens'] < 1) or any((not isinstance(r.get(field), str) or re.fullmatch('[0-9a-f]{64}', r[field]) is None for field in ('answer_token_ids_sha256', 'prompt_token_ids_sha256'))) for r in token_rows)) or (sum((r['actual_supervised_tokens'] for r in token_rows)) != original.get('supervised_tokens')) or (sum((b.get('supervised_tokens', -1) for b in batches)) != original.get('supervised_tokens')):
        raise ValueError('Framework ordered rows or per-example answer token totals differ')
    for batch, (start, stop) in zip(batches, expected_ranges, strict=True):
        if sum((r['actual_supervised_tokens'] for r in token_rows[start:stop])) != batch.get('supervised_tokens'):
            raise ValueError('Framework per-example tokens do not match their batch')

def _worker(framework, receipt_path, scratch, batch_size):
    from .framework_validation import _load_processor, _versions, _trl_check, _factory_check, _batched_real_export, _synthetic_package, _check_batch, _check_order
    from .localization_framework import configure_localization_profile, validate_localization_batch
    receipt = json.loads(receipt_path.read_text())
    receipt_sha = _sha(receipt_path)
    if receipt.get('version') != VERSION or receipt.get('purpose') != PACKAGE_PURPOSE or receipt.get('intended_split') != 'train' or (receipt.get('training_eligible') is not False) or (receipt.get('batch_size') != batch_size) or (framework not in ('trl', 'llamafactory')):
        raise ValueError('Worker candidate receipt purpose/version/limits differ')
    paths = _receipt_paths(receipt)
    acq, candidates, split, benchmark, parent_package, package, processor_path = paths
    if scratch.is_symlink() or not scratch.is_dir() or scratch == receipt_path.parent or (not scratch.resolve().is_relative_to(receipt_path.parent.resolve())) or any((p.is_symlink() for p in (scratch, *scratch.parents))):
        raise ValueError('Worker scratch must be an isolated output child')
    _worker_inputs(paths, receipt)
    cases = _view(package, scratch / 'loader-view', question=receipt['common_question'])
    if [c['sample_id'] for c in cases] != receipt['ordered_sample_ids'] or len(cases) != receipt['accepted']:
        raise ValueError('Worker candidate order/coverage changed')
    processor = _load_processor(processor_path)
    profile = configure_localization_profile(processor, cases)
    checker = _trl_check if framework == 'trl' else lambda p, proc, limit, **kw: _factory_check(p, proc, limit, scratch / 'lf', **kw)
    token_rows = []
    original = _batched_real_export(_capture_checker(checker, cases, token_rows), scratch / 'loader-view', processor, len(cases), batch_size, localization_cases=cases, localization_profile=profile, framework=framework)
    fixture = _synthetic_package(scratch / 'clearly-synthetic-control')
    batch, expected, images = checker(fixture, processor, 3)
    synthetic = _check_batch(batch, expected, processor, images)
    _check_order(batch)
    controls = {}
    bad = copy.deepcopy(batch)
    bad['labels'][0, 0] = bad['input_ids'][0, 0]
    try:
        _check_batch(bad, expected, processor, images)
    except ValueError:
        controls['prompt_supervision_error_rejected'] = True
    else:
        raise ValueError('Prompt supervision negative control was accepted')
    bad = copy.deepcopy(batch)
    for key in ('input_ids', 'labels', 'attention_mask'):
        bad[key] = bad[key][:, :3]
    try:
        _check_batch(bad, expected, processor, images)
    except ValueError:
        controls['truncation_rejected'] = True
    else:
        raise ValueError('Truncation negative control was accepted')
    bad = copy.deepcopy(batch)
    bad['pixel_values'][0] = bad['pixel_values'][1].clone()
    try:
        _check_order(bad)
    except ValueError:
        controls['multi_image_order_error_rejected'] = True
    else:
        raise ValueError('Multi-image order negative control was accepted')
    real, _, _ = checker(scratch / 'loader-view', processor, min(batch_size, len(cases)))
    real['pixel_values'] = real['pixel_values'].flip(-1)
    try:
        validate_localization_batch(real, processor, cases[:min(batch_size, len(cases))], profile)
    except ValueError:
        controls['spatial_flip_rejected'] = True
    else:
        raise ValueError('Spatial flip negative control was accepted')
    first = cases[0]
    bad_point = copy.deepcopy(first['seed_reference']); bad_point['normalized_xy'] = [501, 502]
    try:
        _point_geometry(bad_point, first['source_mask_path'], 256, 256, 64)
    except ValueError:
        controls['wrong_point_rejected'] = True
    else:
        raise ValueError('Wrong-point negative control was accepted')
    from PIL import Image
    off_target_mask = scratch / 'clearly-synthetic-off-target-mask.png'
    off_target = Image.new('L', (256, 256)); off_target.putpixel((1, 1), 1); off_target.save(off_target_mask)
    try:
        _point_geometry(first['seed_reference'], off_target_mask, 256, 256, 64)
    except ValueError:
        controls['off_target_point_rejected'] = True
    else:
        raise ValueError('Off-target-point negative control was accepted')
    _worker_inputs(paths, receipt)
    if _sha(receipt_path) != receipt_sha:
        raise ValueError('Worker receipt bytes changed')
    result = {'version': VERSION, 'status': 'passed', 'framework': framework, 'versions': _versions(), 'purpose': PACKAGE_PURPOSE, 'intended_split': 'train', 'training_eligible': False, 'original_split': SPLIT, 'temporary_loader_split_name': 'train', 'formal_training_rows_created': 0, 'training_started': False, 'model_weights_loaded': False, 'original': original, 'per_example_tokens': token_rows, 'clearly_synthetic_control': synthetic, 'multi_image_order_verified': True, 'negative_controls': controls, 'processor_files': receipt['processor_files'], 'code_files': receipt['code_files'], 'worker_inputs_sha256': receipt_sha, 'medical_accuracy': 'not_established', 'metric_measurement_validated': False, 'source_use_eligibility_determined': False}
    _validate_worker_result(result, framework, receipt, receipt_sha)
    return result

def validate_seeded_frameworks(acqroot, candidates, official_split, benchmark_manifest, parent_package, package, processor, output, trl_python, lf_python, *, batch_size=4, timeout=900):
    if type(batch_size) is not int or batch_size < 1 or type(timeout) not in (int, float) or (timeout < 1) or (not math.isfinite(timeout)):
        raise ValueError('Invalid batch framework limits')
    from .uls_voi_seeded import verify_seeded, QUESTION
    from .uls_voi_batch import DEVELOPMENT_ROOT, DEVELOPMENT_PINS
    from .framework_validation import _processor_hashes
    paths = tuple((_input_path(p, directory) for p, directory in zip((acqroot, candidates, official_split, benchmark_manifest, parent_package, package, processor), (True, False, False, False, True, True, True), strict=True)))
    acq, candidates, split, benchmark, parent_package, package, processor = paths
    development_root = _input_path(DEVELOPMENT_ROOT, True)
    development_files = {str(_contained(development_root, name)): expected for name, expected in DEVELOPMENT_PINS.items()}
    if any((_sha(Path(name)) != expected for name, expected in development_files.items())):
        raise ValueError('Fixed development reference bytes changed')
    output = _output_path(output, (*paths, development_root))
    executables = {'trl': _python_executable(trl_python), 'llamafactory': _python_executable(lf_python)}
    code = _implementation_hashes()
    before = _input_pins(acq, candidates, split, benchmark, parent_package, package)
    verification = verify_seeded(acq, candidates, split, benchmark, parent_package, package)
    validate_implementation_pins(code, _implementation_hashes())
    cases, adapters = _candidate_rows(package, QUESTION)
    if verification.get('status') != 'passed' or type(verification.get('accepted')) is not int or verification.get('accepted') != len(cases):
        raise ValueError('Parent batch verification did not pass complete accepted candidates')
    if _input_pins(acq, candidates, split, benchmark, parent_package, package) != before:
        raise ValueError('Parent verification inputs changed')
    processor_files = _processor_hashes(processor)
    receipt = {'version': VERSION, 'purpose': PACKAGE_PURPOSE, 'intended_split': 'train', 'training_eligible': False, 'batch_size': batch_size, 'common_question': QUESTION, 'accepted': len(cases), 'ordered_sample_ids': [c['sample_id'] for c in cases], 'input_pins': before, 'case_geometry': {c['sample_id']: {**c['geometry'], 'image_sha256': c['image_sha256'], 'annotation_sha256': c['annotation_sha256']} for c in cases}, 'processor_files': processor_files, 'code_files': code, 'development_reference_files': development_files, 'acquisition_directory': str(acq), 'candidates_path': str(candidates), 'official_split_path': str(split), 'benchmark_manifest_path': str(benchmark), 'parent_package_directory': str(parent_package), 'package_directory': str(package), 'processor_directory': str(processor), 'package_manifest_sha256': _sha(package / 'manifest.json'), 'parent_verification_sha256': _digest(verification), 'adapter_batch_sha256': {name: [_digest(rows[start:start + batch_size]) for start in range(0, len(rows), batch_size)] for name, rows in adapters.items()}, 'executables': executables}
    output.mkdir(exist_ok=False)
    receipt_path = output / 'worker-inputs.json'
    _write(receipt_path, receipt)
    receipt_sha = _sha(receipt_path)
    results = {}
    for framework, python in executables.items():
        _worker_inputs(paths, receipt)
        if _sha(receipt_path) != receipt_sha:
            raise ValueError('Parent batch receipt bytes changed')
        environment = os.environ.copy()
        environment.update(PYTHONPATH=str(Path(__file__).resolve().parents[1]), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', CUDA_VISIBLE_DEVICES='')
        with tempfile.TemporaryDirectory(prefix='.uls-candidate-' + framework + '-', dir=output) as temporary:
            command = [python, '-m', 'finetune_data_lab.uls_voi_seeded_framework', '--worker', framework, '--receipt', str(receipt_path), '--scratch', temporary, '--output', str(output / (framework + '.json')), '--batch-size', str(batch_size)]
            with (output / (framework + '.log')).open('w') as log:
                process = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            if process.returncode:
                raise RuntimeError(f"{framework} candidate preprocessing failed; inspect {output / (framework + '.log')}")
        results[framework] = json.loads((output / (framework + '.json')).read_text())
        _worker_inputs(paths, receipt)
        _validate_worker_result(results[framework], framework, receipt, receipt_sha)
    final_verification = verify_seeded(acq, candidates, split, benchmark, parent_package, package)
    _worker_inputs(paths, receipt)
    if _sha(receipt_path) != receipt_sha or final_verification != verification:
        raise ValueError('Batch validation mutated source or receipt inputs')
    report = {'version': VERSION, 'status': 'passed', 'purpose': PACKAGE_PURPOSE, 'intended_split': 'train', 'training_eligible': False, 'accepted': len(cases), 'framework_verified_candidate_rows': len(cases), 'scope': 'actual CPU preprocessing of all source-seeded conditional localization candidates; no blind detection or medical validation', 'frameworks': results, 'original_split': SPLIT, 'formal_training_rows_created': 0, 'training_started': False, 'model_weights_loaded': False, 'input_files_unchanged': True, 'package_manifest_sha256': receipt['package_manifest_sha256'], 'worker_inputs_sha256': receipt_sha, 'metric_measurement_validated': False, 'medical_accuracy': 'not_established', 'source_use_eligibility_determined': False}
    _write(output / 'report.json', report)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=('trl', 'llamafactory'), required=True)
    for name in ('receipt', 'scratch', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if args.output.name != args.worker + '.json' or args.output.parent != args.receipt.parent or args.output.exists() or any((p.is_symlink() for p in (args.output, *args.output.parents))):
        raise ValueError('Worker report must be a new receipt-neighbour file')
    result = _worker(args.worker, args.receipt, args.scratch, args.batch_size)
    _write(args.output, result)
    print(json.dumps({'status': result['status'], 'training_started': False}))

if __name__ == "__main__":
    main()
