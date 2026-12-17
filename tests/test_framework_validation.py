"""Lightweight gate tests; real-framework acceptance is a separate command."""
import json
import hashlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

from finetune_data_lab import framework_validation as fv


def test_processor_hashes_pin_template_and_sentencepiece_without_reading_weights(tmp_path):
    resources = ("config.json", "chat_template.json", "chat_template.jinja", "tokenizer.model", "spiece.model")
    for name in resources:
        (tmp_path / name).write_bytes(b"synthetic preprocessing resource")
    (tmp_path / "model.safetensors").write_bytes(b"not a real model")
    hashes = fv._processor_hashes(tmp_path)
    assert set(hashes) == set(resources)
    assert set(hashes.values()) == {hashlib.sha256(b"synthetic preprocessing resource").hexdigest()}


def rows():
    return {
        "ids": [[1, 99, 2, 3, 9, 0], [1, 99, 5, 6, 7, 9]],
        "labels": [[-100, -100, -100, 3, 9, -100], [-100, -100, -100, 6, 7, 9]],
        "attention": [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]],
        "expected": [([1, 99, 2], [3, 9]), ([1, 99, 5], [6, 7, 9])],
        "image_token_ids": {99}, "eos_token_ids": {9},
    }


def test_full_prompt_answer_image_and_padding_mask():
    report = fv.validate_token_rows(**rows())
    assert report["supervised_tokens"] == 5
    assert report["padding_tokens"] == 1
    assert report["image_tokens"] == 2


@pytest.mark.parametrize("case,reason", [
    ("prompt_loss", "boundary"), ("answer_masked", "boundary"),
    ("padding_loss", "padding"), ("truncated", "truncation"),
    ("missing_image", "image tokens"), ("no_eos", "end-of-turn"),
    ("invalid_shape", "shapes"), ("empty_batch", "count"),
])
def test_invalid_real_batch_shapes_and_labels_fail_closed(case, reason):
    data = rows()
    if case == "prompt_loss":
        data["labels"][0][0] = 1
    elif case == "answer_masked":
        data["labels"][0][3] = -100
    elif case == "padding_loss":
        data["labels"][0][-1] = 0
    elif case == "truncated":
        for key in ("ids", "labels", "attention"):
            data[key][0] = data[key][0][:4]
    elif case == "missing_image":
        data["image_token_ids"] = {1000}
    elif case == "no_eos":
        data["eos_token_ids"] = {1000}
    elif case == "invalid_shape":
        data["labels"][0].pop()
    else:
        data["ids"] = []
    with pytest.raises(ValueError, match=reason):
        fv.validate_token_rows(**data)


@pytest.mark.parametrize("schema", [None, "btxrd-xr-rrg-v2", "btxrd-xr-rrg-v3"])
def test_worker_failure_cannot_reuse_stale_success(tmp_path, monkeypatch, schema):
    package, processor, output = [tmp_path / name for name in ("package", "processor", "output")]
    for path in (package, processor, output):
        path.mkdir()
    (package / "manifest.json").write_text(json.dumps({"schema_version": schema, "counts": {"train": 4}}))
    for framework in ("trl", "llamafactory"):
        (output / f"{framework}.json").write_text(json.dumps({"status": "passed"}))
    monkeypatch.setattr("finetune_data_lab.export.verify_export", lambda _: None)

    def fail(command, **kwargs):
        assert command[1:3] == ["-m", "finetune_data_lab.framework_validation"]
        assert kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        return SimpleNamespace(stdout="", stderr="dependency unavailable", returncode=1)

    monkeypatch.setattr(subprocess, "run", fail)
    result = fv.validate_frameworks(package, processor, output)
    assert result["status"] == "partial"
    assert all(report["status"] == "failed" for report in result["frameworks"].values())
    for framework in ("trl", "llamafactory"):
        assert json.loads((output / f"{framework}.json").read_text())["status"] == "failed"
    assert result["training_started"] is False


def test_framework_worker_timeout_is_reported(tmp_path, monkeypatch):
    package, processor = tmp_path / "package", tmp_path / "processor"
    package.mkdir()
    processor.mkdir()
    (package / "manifest.json").write_text('{}')
    monkeypatch.setattr("finetune_data_lab.export.verify_export", lambda _: None)

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    result = fv.validate_frameworks(package, processor, tmp_path / "output", timeout=1)
    assert result["status"] == "partial"
    assert "timed out" in result["frameworks"]["trl"]["reason"]


def test_never_write_validation_into_immutable_package(tmp_path):
    with pytest.raises(ValueError, match="immutable"):
        fv.validate_frameworks(tmp_path, tmp_path, tmp_path / "reports")


def test_synthetic_fixture_has_reversed_pair_and_clear_labels(tmp_path):
    fixture = fv._synthetic_package(tmp_path / "synthetic-only")
    records = [json.loads(line) for line in (fixture / "llamafactory/train.jsonl").read_text().splitlines()]
    assert records[0]["images"] == list(reversed(records[1]["images"]))
    assert "colors" in records[0]["conversations"][0]["value"]
    assert len(records[2]["images"]) == 1


def _batch_report(start, stop):
    return {"start": start, "stop": stop, "samples": stop - start, "images": stop - start,
        "supervised_tokens": 3 * (stop - start), "padding_tokens": 1, "image_tokens": stop - start,
        "pixel_values_shape": [stop - start, 3, 896, 896], "prompt_mask_verified": True,
        "answer_boundary_verified": True, "image_mask_verified": True,
        "padding_mask_verified": True, "no_truncation": True}


def test_batched_real_export_uses_every_original_row_once_with_short_final_batch(tmp_path, monkeypatch):
    adapter = tmp_path / "trl" / "train.jsonl"
    adapter.parent.mkdir()
    adapter.write_text("".join(json.dumps({"images": [str(index)]}) + "\n" for index in range(5)))
    calls = []
    def checker(package, processor, limit, *, offset):
        assert package == tmp_path
        calls.append((offset, limit))
        return {"start": offset, "stop": offset + limit}, [], limit
    monkeypatch.setattr(fv, "_check_batch", lambda batch, *args: _batch_report(batch["start"], batch["stop"]))
    result = fv._batched_real_export(checker, tmp_path, None, 1000, 2, framework="trl")
    assert calls == [(0, 2), (2, 2), (4, 1)]
    assert result["samples"] == result["images"] == 5
    assert result["supervised_tokens"] == 15
    assert result["batch_count"] == 3 and result["all_selected_rows_covered"]
    assert result["pixel_values_shapes"] == [[2, 3, 896, 896], [2, 3, 896, 896], [1, 3, 896, 896]]
    assert len({row["adapter_rows_sha256"] for row in result["batches"]}) == 3
    assert "pixel_values_shape" not in result


def test_scaled_rrg_prepares_only_the_selected_shard_once(tmp_path, monkeypatch):
    adapter = tmp_path / "trl/train.jsonl"
    adapter.parent.mkdir()
    (tmp_path / "dataset_info.json").write_text("{}")
    rows = [{"images": [f"{i}.png"], "prompt": str(i)} for i in range(9)]
    adapter.write_text("".join(json.dumps(row) + "\n" for row in rows))
    loaded, ranges = [], []

    def prepare(framework, view, processor, count, scratch):
        actual = [json.loads(line) for line in (view / framework / "train.jsonl").read_text().splitlines()]
        loaded.append(actual)
        assert count == len(actual) == 5
        def collate(limit, offset):
            ranges.append((offset, limit))
            return (offset, offset + limit), [], limit
        return collate

    monkeypatch.setattr(fv, "_prepare_batches", prepare)
    monkeypatch.setattr(fv, "_check_batch", lambda batch, *args: _batch_report(*batch))
    report = fv._batched_real_export(None, tmp_path, None, 5, 2, framework="trl",
                                    adapter_scratch=tmp_path / "scratch", start_index=3)
    assert loaded == [[row | {"images": [str(tmp_path / row["images"][0])]} for row in rows[3:8]]]
    assert ranges == [(0, 2), (2, 2), (4, 1)]
    assert report["samples"] == 5 and report["all_selected_rows_covered"]


def test_batched_real_export_honors_selection_limit_and_propagates_late_failure(tmp_path, monkeypatch):
    path = tmp_path / "trl" / "train.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps({"images": [str(index)]}) + "\n" for index in range(7)))
    calls = []
    def checker(package, processor, limit, *, offset):
        calls.append((offset, limit))
        if offset == 2:
            raise ValueError("second real loader failed")
        return {"start": offset, "stop": offset + limit}, [], limit
    monkeypatch.setattr(fv, "_check_batch", lambda batch, *args: _batch_report(batch["start"], batch["stop"]))
    with pytest.raises(ValueError, match="second real loader failed"):
        fv._batched_real_export(checker, tmp_path, None, 3, 2, framework="trl")
    assert calls == [(0, 2), (2, 1)]


@pytest.mark.parametrize("change", ["gap", "overlap", "missing_tail", "failed_mask", "wrong_count", "too_large"])
def test_batch_aggregate_rejects_incomplete_or_failed_coverage(change):
    reports = [_batch_report(0, 2), _batch_report(2, 3)]
    if change == "gap":
        reports[1].update(start=3, stop=4)
    elif change == "overlap":
        reports[1].update(start=1, stop=2)
    elif change == "missing_tail":
        reports.pop()
    elif change == "failed_mask":
        reports[1]["image_mask_verified"] = False
    elif change == "wrong_count":
        reports[1]["samples"] = 2
    else:
        reports = [_batch_report(0, 3)]
    with pytest.raises(ValueError, match="ranges|cover"):
        fv._merge_real_batches(reports, 3, 2)


def _detection_report(ids, profile):
    return {"status": "passed", "samples": len(ids), "profile": profile,
        "rows": [{"sample_id": identity} for identity in ids],
        "state_counts": {"localized": len(ids), "no_target": 0}, "abstain_supervision": 0,
        "all_image_pixel_checks": len(ids), "positive_source_geometry_checks": len(ids)}


def test_detection_batch_merge_preserves_fixed_profile_and_all_sample_checks():
    reports = [_batch_report(0, 2), _batch_report(2, 3)]
    reports[0]["source_detection"] = _detection_report(["a", "b"], {"max_pixels": 1000})
    reports[1]["source_detection"] = _detection_report(["c"], {"max_pixels": 1000})
    result = fv._merge_real_batches(reports, 3, 2, [{"sample_id": value} for value in "abc"])
    assert result["source_detection"]["all_image_pixel_checks"] == 3
    assert result["source_detection"]["state_counts"] == {"localized": 3, "no_target": 0}
    assert [row["sample_id"] for row in result["source_detection"]["rows"]] == list("abc")


@pytest.mark.parametrize("change", ["profile", "duplicate_id", "reordered", "missing", "failed"])
def test_detection_batch_merge_rejects_geometry_or_identity_gaps(change):
    reports = [_batch_report(0, 2), _batch_report(2, 3)]
    reports[0]["source_detection"] = _detection_report(["a", "b"], {"max_pixels": 1000})
    reports[1]["source_detection"] = _detection_report(["c"], {"max_pixels": 1000})
    if change == "profile":
        reports[1]["source_detection"]["profile"] = {"max_pixels": 999}
    elif change == "duplicate_id":
        reports[1]["source_detection"]["rows"][0]["sample_id"] = "b"
    elif change == "reordered":
        reports[0]["source_detection"]["rows"].reverse()
    elif change == "missing":
        del reports[1]["source_detection"]
    else:
        reports[1]["source_detection"]["status"] = "failed"
    with pytest.raises(ValueError, match="profile|rows|incomplete"):
        fv._merge_real_batches(reports, 3, 2, [{"sample_id": value} for value in "abc"])


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_batch_size_rejects_invalid_values(tmp_path, batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        fv.validate_frameworks(tmp_path, tmp_path, tmp_path / "out", batch_size=batch_size)


def test_batch_size_forwarded_to_workers_without_hiding_failed_exit(tmp_path, monkeypatch):
    package, processor = tmp_path / "package", tmp_path / "processor"
    package.mkdir(); processor.mkdir()
    (package / "manifest.json").write_text('{}')
    monkeypatch.setattr("finetune_data_lab.export.verify_export", lambda _: None)
    commands = []
    def fail(command, **kwargs):
        commands.append(command)
        report = command[command.index("--output") + 1]
        fv._write(__import__("pathlib").Path(report), {"status": "passed"})
        return SimpleNamespace(stdout="", stderr="late batch failure", returncode=2)
    monkeypatch.setattr(subprocess, "run", fail)
    result = fv.validate_frameworks(package, processor, tmp_path / "out", batch_size=16)
    assert all(command[-2:] == ["--batch-size", "16"] for command in commands)
    assert result["status"] == "partial"
    assert all(row["worker_exit_code"] == 2 and row["status"] == "failed"
               for row in result["frameworks"].values())


def test_trl_checker_offset_collates_only_requested_original_rows(tmp_path, monkeypatch):
    class Tokens(list):
        def tolist(self):
            return list(self)
    class Dataset(list):
        def map(self, function, **kwargs):
            return Dataset([{**row, **function(row)} for row in self])
        def cast_column(self, *args):
            return self
    data = Dataset([{"id": index, "images": [str(index)], "prompt": [str(index)], "completion": ["answer"]}
                    for index in range(5)])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Image=lambda: None,
        Sequence=lambda _: None, load_dataset=lambda *args, **kwargs: data))
    seen = []
    class Collator:
        def __init__(self, **kwargs):
            pass
        def __call__(self, rows):
            seen.extend(row["id"] for row in rows)
            return {"real_rows": rows}
    monkeypatch.setitem(sys.modules, "trl.trainer.sft_trainer",
        SimpleNamespace(DataCollatorForVisionLanguageModeling=Collator))
    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            return "".join(messages)
        def __call__(self, **kwargs):
            return {"input_ids": [Tokens([1])]}
    _, expected, images = fv._trl_check(tmp_path, Processor(), 2, offset=2)
    assert seen == [2, 3] and len(expected) == images == 2


def test_factory_checker_offset_keeps_raw_and_real_loader_rows_aligned(tmp_path, monkeypatch):
    adapter = tmp_path / "llamafactory" / "train.jsonl"
    adapter.parent.mkdir()
    adapter.write_text("".join(json.dumps({"images": [str(index)], "conversations": [
        {"from": "human", "value": str(index)}, {"from": "gpt", "value": "answer"}]}) + "\n"
        for index in range(5)))
    arguments = []
    seen = []
    class Arguments(SimpleNamespace):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            arguments.append(self)
    template = SimpleNamespace(efficient_eos=False,
        mm_plugin=SimpleNamespace(process_messages=lambda messages, *args: messages),
        encode_multiturn=lambda tokenizer, messages: [([int(messages[0]["content"])], [99])])
    def load(template, model_args, data_args, *args):
        return {"train_dataset": [{"id": index} for index in range(data_args.max_samples)]}
    class Collator:
        def __init__(self, **kwargs):
            pass
        def __call__(self, rows):
            seen.extend(row["id"] for row in rows)
            return {"real_rows": rows}
    monkeypatch.setitem(sys.modules, "llamafactory.data", SimpleNamespace(get_dataset=load,
        get_template_and_fix_tokenizer=lambda *args: template, SFTDataCollatorWith4DAttentionMask=Collator))
    monkeypatch.setitem(sys.modules, "llamafactory.hparams",
        SimpleNamespace(ModelArguments=Arguments, DataArguments=Arguments))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(Seq2SeqTrainingArguments=Arguments))
    _, expected, images = fv._factory_check(tmp_path, SimpleNamespace(tokenizer=None), 2, tmp_path, offset=2)
    assert seen == [2, 3]
    assert expected == [([2], [99]), ([3], [99])] and images == 2
    assert arguments[0].max_samples == 4
    arguments.clear()
    seen.clear()
    collate = fv._prepare_batches("llamafactory", tmp_path, SimpleNamespace(tokenizer=None), 5, tmp_path)
    assert collate(2, offset=2)[1] == [([2], [99]), ([3], [99])]
    assert collate(1, offset=4)[1] == [([4], [99])]
    assert seen == [2, 3, 4]
    assert [arg.max_samples for arg in arguments if hasattr(arg, "max_samples")] == [5]
