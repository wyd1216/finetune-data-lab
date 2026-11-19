"""Independent, offline actual framework acceptance of full-range ULS displays.

The seeded geometry/view/token helpers are reused without changing their globals.
This module owns its version, eight-input lineage, worker and receipt validation;
old seeded/display packages are immutable references, never alternate model input.
"""
from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager, ExitStack
import json
from importlib.abc import MetaPathFinder
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
from unittest.mock import patch

from .uls_voi_framework import _pins, _write, _rows, _contained, _python_executable, _output_path
from .uls_voi_batch_framework import _sha, _digest, _input_path
from .uls_voi_seeded_framework import (_point_geometry, _candidate_rows, _view, _capture_checker,
    IMPLEMENTATIONS as SEEDED_IMPLEMENTATIONS, FLAGS, CONTROLS, PACKAGE_PURPOSE, SPLIT)

VERSION = "uls-voi-fullrange-tail-framework-preprocessing-1"
IMPLEMENTATIONS = tuple(dict.fromkeys((*SEEDED_IMPLEMENTATIONS,
    "uls_voi_tail_display.py", "uls_voi_tail_framework.py")))
RUNTIME_PREFIXES = ("torch", "transformers", "trl", "llamafactory", "datasets", "PIL", "tokenizers")
PATH_FIELDS = ("acquisition_directory", "candidates_path", "official_split_path",
    "benchmark_manifest_path", "parent_package_directory", "seeded_package_directory",
    "package_directory", "processor_directory")
OUTPUT_FILES = {"worker-inputs.json", "trl.json", "trl.log", "llamafactory.json",
    "llamafactory.log", "report.json"}


def _implementation_hashes():
    return {name: _sha(Path(__file__).with_name(name)) for name in IMPLEMENTATIONS}


def validate_implementation_pins(expected, observed):
    if (not isinstance(expected, dict) or not isinstance(observed, dict)
            or set(expected) != set(IMPLEMENTATIONS) or set(observed) != set(IMPLEMENTATIONS)
            or any(not isinstance(v, str) or re.fullmatch(r"[0-9a-f]{64}", v) is None
                   for v in (*expected.values(), *observed.values())) or expected != observed):
        raise ValueError("Tail framework implementation bytes changed")


def _input_pins(acq, candidates, split, benchmark, parent, seeded, package):
    return {"source_files": _pins(acq), "parent_package_files": _pins(parent),
        "seeded_package_files": _pins(seeded), "tail_package_files": _pins(package),
        "candidates_sha256": _sha(candidates), "official_split_sha256": _sha(split),
        "benchmark_sha256": _sha(benchmark)}


def _receipt_paths(receipt):
    if any(not isinstance(receipt.get(name), str) for name in PATH_FIELDS):
        raise ValueError("Tail worker receipt has missing source paths")
    return tuple(_input_path(receipt[n], n.endswith("directory")) for n in PATH_FIELDS)


def _worker_inputs(paths, receipt):
    from .framework_validation import _processor_hashes
    validate_implementation_pins(receipt["code_files"], _implementation_hashes())
    if (_input_pins(*paths[:7]) != receipt["input_pins"]
            or _processor_hashes(paths[7]) != receipt["processor_files"]):
        raise ValueError("Tail source/parent/seeded/package/metadata/processor inputs changed")
    external = receipt.get("development_reference_files")
    if (not isinstance(external, dict) or not external
            or any(_sha(_input_path(p, False)) != sha for p, sha in external.items())):
        raise ValueError("Tail fixed development reference inputs changed")
    for name, executable in receipt["executables"].items():
        if _sha(Path(_python_executable(executable))) != receipt["executables_sha256"][name]:
            raise ValueError("Tail worker interpreter bytes changed")


def _runtime_pins():
    # Pin loaded Python implementations as well as distribution versions. Native
    # library/ABI provenance is only reported through versions, not fully audited.
    paths = set()
    for name, module in tuple(sys.modules.items()):
        if name.split(".", 1)[0] not in RUNTIME_PREFIXES:
            continue
        filename = getattr(module, "__file__", None)
        if filename and Path(filename).suffix == ".py" and Path(filename).is_file():
            paths.add(str(Path(filename).resolve()))
    return {p: _sha(Path(p)) for p in sorted(paths)}


def _validate_runtime_pins(result, framework):
    pins = result.get("runtime_python_files")
    if (not isinstance(pins, dict) or not pins
            or any(not isinstance(p, str) or not Path(p).is_absolute()
                   or not isinstance(sha, str) or re.fullmatch(r"[0-9a-f]{64}", sha) is None
                   or _sha(_input_path(p, False)) != sha for p, sha in pins.items())):
        raise ValueError("Tail runtime Python implementation bytes changed or missing")
    required = "trl/" if framework == "trl" else "llamafactory/"
    if not any(required in p.replace(os.sep, "/") for p in pins):
        raise ValueError("Tail actual framework Python provenance is missing")
    versions = result.get("versions")
    required_versions = ("python", "torch", "transformers", "datasets", "Pillow", "tokenizers", framework)
    if not isinstance(versions, dict) or any(not isinstance(versions.get(n), str) or not versions[n] for n in required_versions):
        raise ValueError("Tail actual framework versions are missing")
    if result.get("offline_guard") != {"network_blocked": True, "model_backends_blocked": True,
            "child_subprocesses_blocked": True, "attempts": []}:
        raise ValueError("Tail offline worker guard did not pass")


@contextmanager
def _offline_guard():
    # Worker-only in-process guard: the parent alone launches the two pinned
    # local interpreters. A caught network/model/subprocess attempt still fails.
    attempts = []
    def block(kind):
        def rejected(*args, **kwargs):
            attempts.append(kind)
            raise RuntimeError("Tail preprocessing forbids " + kind)
        return rejected
    # Avoid importing orchestration/pydantic into the independent framework
    # environments just to block it. Modules not loaded cannot be imported;
    # already-loaded runner constructors are patched explicitly.
    backend_names = {"finetune_data_lab.codex_backend", "finetune_data_lab.inference", "finetune_data_lab.ai"}
    class BackendBlocker(MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname in backend_names:
                return block("model-backend-import")()
            return None
    finder = BackendBlocker()
    with ExitStack() as stack:
        sys.meta_path.insert(0, finder)
        stack.callback(sys.meta_path.remove, finder)
        for name, cls in (("finetune_data_lab.codex_backend", "CodexRunner"),
                ("finetune_data_lab.inference", "InstrumentedRunner")):
            loaded = sys.modules.get(name)
            if loaded is not None and hasattr(loaded, cls):
                stack.enter_context(patch.object(getattr(loaded, cls), "__init__", block("model-backend-construction")))
        for owner, attr, kind in ((socket.socket, "connect", "network-connect"),
                (socket.socket, "connect_ex", "network-connect-ex"),
                (socket, "create_connection", "network-create-connection"),
                (subprocess, "run", "child-subprocess-run"),
                (subprocess, "Popen", "child-subprocess-popen")):
            stack.enter_context(patch.object(owner, attr, block(kind)))
        yield attempts
        if attempts:
            raise ValueError("Tail offline worker attempted a forbidden operation")


def _validate_worker_result(result, framework, receipt, receipt_sha):
    _validate_runtime_pins(result, framework)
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

def _worker_body(framework, receipt_path, scratch, batch_size):
    from .framework_validation import _load_processor, _versions, _trl_check, _factory_check, _batched_real_export, _synthetic_package, _check_batch, _check_order
    from .localization_framework import configure_localization_profile, validate_localization_batch
    receipt = json.loads(receipt_path.read_text())
    receipt_sha = _sha(receipt_path)
    if receipt.get('version') != VERSION or receipt.get('purpose') != PACKAGE_PURPOSE or receipt.get('intended_split') != 'train' or (receipt.get('training_eligible') is not False) or (receipt.get('batch_size') != batch_size) or (framework not in ('trl', 'llamafactory')):
        raise ValueError('Worker candidate receipt purpose/version/limits differ')
    paths = _receipt_paths(receipt)
    acq, candidates, split, benchmark, parent_package, seeded_package, package, processor_path = paths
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
    result = {'version': VERSION, 'status': 'passed', 'framework': framework, 'versions': _versions(), 'purpose': PACKAGE_PURPOSE, 'intended_split': 'train', 'training_eligible': False, 'original_split': SPLIT, 'temporary_loader_split_name': 'train', 'formal_training_rows_created': 0, 'training_started': False, 'model_weights_loaded': False, 'original': original, 'per_example_tokens': token_rows, 'clearly_synthetic_control': synthetic, 'multi_image_order_verified': True, 'negative_controls': controls, 'processor_files': receipt['processor_files'], 'code_files': receipt['code_files'], 'worker_inputs_sha256': receipt_sha, 'medical_accuracy': 'not_established', 'metric_measurement_validated': False, 'source_use_eligibility_determined': False, 'runtime_python_files': _runtime_pins(), 'offline_guard': {'network_blocked': True, 'model_backends_blocked': True, 'child_subprocesses_blocked': True, 'attempts': []}}
    _validate_worker_result(result, framework, receipt, receipt_sha)
    return result


def _worker(framework, receipt_path, scratch, batch_size):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
    with _offline_guard():
        return _worker_body(framework, receipt_path, scratch, batch_size)


def _paths(values):
    return tuple(_input_path(p, directory) for p, directory in zip(values,
        (True, False, False, False, True, True, True, True), strict=True))


def _report(receipt, results, receipt_sha, log_pins):
    return {"version": VERSION, "status": "passed", "purpose": PACKAGE_PURPOSE,
        "intended_split": "train", "training_eligible": False, "accepted": receipt["accepted"],
        "framework_verified_candidate_rows": receipt["accepted"],
        "scope": "actual offline CPU preprocessing of full-range one-image point-conditioned candidates; no visual or medical validation",
        "frameworks": results, "original_split": SPLIT, "formal_training_rows_created": 0,
        "training_started": False, "model_weights_loaded": False, "input_files_unchanged": True,
        "package_manifest_sha256": receipt["package_manifest_sha256"],
        "seeded_manifest_sha256": receipt["seeded_manifest_sha256"],
        "worker_inputs_sha256": receipt_sha, "worker_log_sha256": log_pins, "metric_measurement_validated": False,
        "medical_accuracy": "not_established", "source_use_eligibility_determined": False,
        "new_model_calls": 0, "network_requests": 0,
        "old_control_image_in_model_input": False, "source_masks_in_model_input": False,
        "runtime_native_library_bytes_fully_audited": False}


def _receipt_geometry(package, question, batch_size):
    cases, adapters = _candidate_rows(package, question)
    return cases, {"ordered_sample_ids": [c["sample_id"] for c in cases],
        "case_geometry": {c["sample_id"]: {**c["geometry"], "image_sha256": c["image_sha256"],
            "annotation_sha256": c["annotation_sha256"]} for c in cases},
        "adapter_batch_sha256": {name: [_digest(rows[start:start + batch_size])
            for start in range(0, len(rows), batch_size)] for name, rows in adapters.items()}}


def _check_receipt(receipt, paths, verification):
    from .uls_voi_tail_display import QUESTION
    from .uls_voi_batch import DEVELOPMENT_ROOT, DEVELOPMENT_PINS
    development = _input_path(DEVELOPMENT_ROOT, True)
    expected_dev = {str(_contained(development, n)): sha for n, sha in DEVELOPMENT_PINS.items()}
    if receipt.get("development_reference_files") != expected_dev:
        raise ValueError("Tail framework external development reference pin set differs")
    if (receipt.get("version") != VERSION or receipt.get("purpose") != PACKAGE_PURPOSE
            or receipt.get("intended_split") != "train" or receipt.get("training_eligible") is not False
            or type(receipt.get("batch_size")) is not int or receipt["batch_size"] < 1
            or receipt.get("common_question") != QUESTION or _receipt_paths(receipt) != paths
            or receipt.get("parent_verification_sha256") != _digest(verification)
            or receipt.get("package_manifest_sha256") != _sha(paths[6] / "manifest.json")
            or receipt.get("seeded_manifest_sha256") != _sha(paths[5] / "manifest.json")
            or set(receipt.get("executables", {})) != {"trl", "llamafactory"}
            or set(receipt.get("executables_sha256", {})) != {"trl", "llamafactory"}):
        raise ValueError("Tail framework receipt identity differs")
    _worker_inputs(paths, receipt)
    cases, expected = _receipt_geometry(paths[6], QUESTION, receipt["batch_size"])
    if (verification.get("status") != "passed" or verification.get("accepted") != len(cases)
            or type(receipt.get("accepted")) is not int or receipt["accepted"] != len(cases)
            or any(receipt.get(key) != value for key, value in expected.items())):
        raise ValueError("Tail framework receipt candidate geometry/order/coverage differs")


def verify_tail_frameworks(acq, candidates, split, benchmark, parent_package, seeded_package,
        package, processor, output, *, batch_size=None, trl_python=None, lf_python=None):
    """Offline reverify a complete receipt; never start or retry a worker.

    Existing partial/corrupt output is rejected rather than being silently filled.
    """
    from .uls_voi_tail_display import verify_tail_display
    paths = _paths((acq, candidates, split, benchmark, parent_package, seeded_package, package, processor))
    output = _input_path(output, True)
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in paths):
        raise ValueError("Tail framework receipt overlaps its inputs")
    if {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} != OUTPUT_FILES:
        raise ValueError("Tail framework receipt is incomplete or has unexpected files")
    _pins(output)  # Reject any file/directory aliases, including unused children.
    receipt_path = output / "worker-inputs.json"
    receipt = json.loads(receipt_path.read_text())
    receipt_sha = _sha(receipt_path)
    verification = verify_tail_display(*paths[:7])
    _check_receipt(receipt, paths, verification)
    if batch_size is not None and receipt["batch_size"] != batch_size:
        raise ValueError("Tail framework resumed batch size differs")
    for framework, python in (("trl", trl_python), ("llamafactory", lf_python)):
        if python is not None and receipt["executables"][framework] != _python_executable(python):
            raise ValueError("Tail framework resumed interpreter differs")
    results = {}
    for framework in ("trl", "llamafactory"):
        results[framework] = json.loads((output / (framework + ".json")).read_text())
        _validate_worker_result(results[framework], framework, receipt, receipt_sha)
    expected = _report(receipt, results, receipt_sha, {name: _sha(output / (name + ".log")) for name in results})
    if json.loads((output / "report.json").read_text()) != expected:
        raise ValueError("Tail framework final report differs from actual worker receipts")
    _worker_inputs(paths, receipt)
    if _sha(receipt_path) != receipt_sha:
        raise ValueError("Tail framework receipt changed during verification")
    return expected


def validate_tail_frameworks(acq, candidates, split, benchmark, parent_package, seeded_package,
        package, processor, output, trl_python, lf_python, *, batch_size=4, timeout=900):
    if (type(batch_size) is not int or batch_size < 1 or type(timeout) not in (int, float)
            or timeout < 1 or not math.isfinite(timeout)):
        raise ValueError("Invalid tail framework limits")
    from .uls_voi_tail_display import verify_tail_display, QUESTION
    from .uls_voi_batch import DEVELOPMENT_ROOT, DEVELOPMENT_PINS
    from .framework_validation import _processor_hashes
    paths = _paths((acq, candidates, split, benchmark, parent_package, seeded_package, package, processor))
    acq, candidates, split, benchmark, parent_package, seeded_package, package, processor = paths
    executables = {"trl": _python_executable(trl_python), "llamafactory": _python_executable(lf_python)}
    if Path(output).exists():
        return verify_tail_frameworks(*paths, output, batch_size=batch_size,
            trl_python=trl_python, lf_python=lf_python)
    development_root = _input_path(DEVELOPMENT_ROOT, True)
    development_files = {str(_contained(development_root, name)): expected for name, expected in DEVELOPMENT_PINS.items()}
    if any(_sha(Path(name)) != sha for name, sha in development_files.items()):
        raise ValueError("Tail fixed development reference bytes changed")
    output = _output_path(output, (*paths, development_root))
    code = _implementation_hashes()
    before = _input_pins(*paths[:7])
    verification = verify_tail_display(*paths[:7])
    validate_implementation_pins(code, _implementation_hashes())
    cases, geometry = _receipt_geometry(package, QUESTION, batch_size)
    if (verification.get("status") != "passed" or type(verification.get("accepted")) is not int
            or verification["accepted"] != len(cases) or _input_pins(*paths[:7]) != before):
        raise ValueError("Tail parent verification did not pass complete immutable candidates")
    receipt = {"version": VERSION, "purpose": PACKAGE_PURPOSE, "intended_split": "train",
        "training_eligible": False, "batch_size": batch_size, "common_question": QUESTION,
        "accepted": len(cases), **geometry, "input_pins": before,
        "processor_files": _processor_hashes(processor), "code_files": code,
        "development_reference_files": development_files,
        **{name: str(path) for name, path in zip(PATH_FIELDS, paths, strict=True)},
        "package_manifest_sha256": _sha(package / "manifest.json"),
        "seeded_manifest_sha256": _sha(seeded_package / "manifest.json"),
        "parent_verification_sha256": _digest(verification), "executables": executables,
        "executables_sha256": {name: _sha(Path(exe)) for name, exe in executables.items()}}
    output.mkdir(exist_ok=False)
    receipt_path = output / "worker-inputs.json"
    _write(receipt_path, receipt)
    receipt_sha = _sha(receipt_path)
    results = {}
    for framework, python in executables.items():
        _worker_inputs(paths, receipt)
        if _sha(receipt_path) != receipt_sha:
            raise ValueError("Tail worker receipt bytes changed")
        environment = os.environ.copy()
        environment.update(PYTHONPATH=str(Path(__file__).resolve().parents[1]), HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="")
        with tempfile.TemporaryDirectory(prefix=".uls-tail-" + framework + "-", dir=output) as temporary:
            command = [python, "-m", "finetune_data_lab.uls_voi_tail_framework", "--worker", framework,
                "--receipt", str(receipt_path), "--scratch", temporary,
                "--output", str(output / (framework + ".json")), "--batch-size", str(batch_size)]
            with (output / (framework + ".log")).open("w") as log:
                process = subprocess.run(command, env=environment, stdout=log,
                    stderr=subprocess.STDOUT, timeout=timeout)
            if process.returncode:
                raise RuntimeError(f"{framework} tail preprocessing failed; inspect {output / (framework + '.log')}")
        results[framework] = json.loads((output / (framework + ".json")).read_text())
        _worker_inputs(paths, receipt)
        _validate_worker_result(results[framework], framework, receipt, receipt_sha)
    final = verify_tail_display(*paths[:7])
    _worker_inputs(paths, receipt)
    if _sha(receipt_path) != receipt_sha or final != verification:
        raise ValueError("Tail validation changed source or receipt inputs")
    report = _report(receipt, results, receipt_sha, {name: _sha(output / (name + ".log")) for name in results})
    _write(output / "report.json", report)
    return verify_tail_frameworks(*paths, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=("trl", "llamafactory"), required=True)
    for name in ("receipt", "scratch", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if (args.output.name != args.worker + ".json" or args.output.parent != args.receipt.parent
            or args.output.exists() or any(p.is_symlink() for p in (args.output, *args.output.parents))):
        raise ValueError("Tail worker report must be a new receipt-neighbour file")
    result = _worker(args.worker, args.receipt, args.scratch, args.batch_size)
    _write(args.output, result)
    print(json.dumps({"status": result["status"], "training_started": False}))


if __name__ == "__main__":
    main()
