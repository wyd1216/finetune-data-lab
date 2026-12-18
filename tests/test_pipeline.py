"""Offline integration acceptance; all model responses are explicitly synthetic."""
import json
from pathlib import Path

import pytest

from finetune_data_lab import pipeline
from finetune_data_lab.ai import BudgetExceeded
from finetune_data_lab.demo import FixtureRunner, collect_fixture
from finetune_data_lab.export import load_trl_dataset, verify_export
from finetune_data_lab.models import Generation, Judgment, QA, Settings
from finetune_data_lab.scheduling import SCHEDULING_VERSION, round_robin_source_groups
from finetune_data_lab.storage import read_events, read_json, write_json


DESCRIPTION = "Synthetic image pipeline integration fixture, not medical validation."


class StubRunner(FixtureRunner):
    """Record synthetic calls and simulate deterministic rejection/failure modes."""

    def __init__(self, *, two_pairs=False, reject_visual=False, crash_generation=False,
                 stop_second_pair=False):
        super().__init__()
        self.requests = []
        self.two_pairs = two_pairs
        self.reject_visual = reject_visual
        self.crash_generation = crash_generation
        self.stop_second_pair = stop_second_pair

    def structured(self, role, system, user, schema, images=None):
        self.requests.append({"role": role, "system": system, "user": user,
                              "schema": schema, "images": list(images or [])})
        if schema is Generation and self.crash_generation:
            raise RuntimeError("Simulated interruption before generation")
        if schema is Judgment and self.stop_second_pair and not images:
            if json.loads(user)["qa"]["question"].startswith("How many"):
                raise BudgetExceeded("Synthetic accounting limit before second QA")
        result = super().structured(role, system, user, schema, images=images)
        if schema is Generation and self.two_pairs:
            result.pairs.append(QA(question="How many blue squares are visible?", answer="One square.",
                                   evidence_quote="The synthetic fixture contains one blue square.",
                                   labels=["synthetic-fixture", "count"]))
        if schema is Judgment and images and self.reject_visual:
            return result.model_copy(update={"visually_answerable": False,
                                              "reason": "Synthetic visual rejection fixture."})
        return result


def config():
    # No optional engines, external endpoints, pretrained datasets or API keys.
    return Settings(backend="openai", cleaner="builtin", pairs_per_record=2)


def forbidden_collector(*args, **kwargs):
    pytest.fail("A checkpointed run must not recollect its sources")


def build_fixture(root: Path, runner=None, **kwargs):
    return pipeline.build(DESCRIPTION, config(), root, runner=runner or StubRunner(),
                          collector=collect_fixture, validation_mode="fixture", **kwargs)


def test_task_to_delivery_calls_collector_and_loads_both_training_formats(tmp_path):
    root = tmp_path / "run"
    runner = StubRunner()
    collected = []

    def collector(task, settings, directory):
        collected.append((task, directory))
        return collect_fixture(task, settings, directory)

    result = pipeline.build(DESCRIPTION, config(), root, runner=runner, collector=collector,
                            validation_mode="fixture")
    assert len(collected) == 1
    assert collected[0][0].description == DESCRIPTION
    assert collected[0][1] == root / "sources"
    assert result["status"] == "complete" and result["accepted_count"] == 1
    assert result["validation_mode"] == "fixture"
    assert result["model_usage"]["model_calls"] == 0
    assert verify_export(root / "dataset")["valid"]
    trl = load_trl_dataset(root / "dataset", "train")
    assert len(trl) == 1 and trl[0]["images"][0].size == (128, 128)
    assert trl[0]["completion"][0]["role"] == "assistant"
    assert "evidence_quote" not in json.dumps(trl[0]["prompt"])
    info = read_json(root / "dataset" / "dataset_info.json")["medical_vqa_train"]
    factory = json.loads((root / "dataset" / info["file_name"]).read_text().splitlines()[0])
    assert factory["conversations"][0]["value"].startswith("<image>")
    assert factory["conversations"][1] == {"from": "gpt", "value": "The square is blue."}
    assert (root / "dataset" / factory["images"][0]).is_file()


def test_visual_judge_never_receives_source_evidence_or_quotes(tmp_path):
    runner = StubRunner()
    build_fixture(tmp_path / "run", runner)
    generation = next(call for call in runner.requests if call["schema"] is Generation)
    judges = [call for call in runner.requests if call["schema"] is Judgment]
    assert generation["images"]
    assert len(judges) == 2
    evidence, visual = judges
    assert not evidence["images"] and visual["images"]
    assert "evidence" in json.loads(evidence["user"])
    visual_payload = json.loads(visual["user"])
    assert set(visual_payload) == {"task", "question", "answer"}
    assert "evidence_quote" not in visual["user"]
    assert "The synthetic fixture contains one blue square." not in visual["user"]


def test_completed_resume_verifies_without_any_new_runner_or_source_calls(tmp_path, monkeypatch):
    root = tmp_path / "run"
    first = build_fixture(root)
    monkeypatch.setattr(pipeline, "make_runner", lambda *args: pytest.fail("Completed resume initialized a runner"))
    resumed = pipeline.build(DESCRIPTION, config(), root, resume=True,
                             collector=forbidden_collector, validation_mode="fixture")
    assert resumed == first


def test_collected_record_tampering_fails_before_reusing_a_checkpoint(tmp_path):
    root = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        build_fixture(root, StubRunner(crash_generation=True))
    collected = read_json(root / "collected.json")
    collected["records"][0]["evidence"] += " Tampered evidence."
    write_json(root / "collected.json", collected)
    resumed = StubRunner()
    with pytest.raises(ValueError, match="checkpoint digest mismatch"):
        pipeline.build(DESCRIPTION, config(), root, resume=True, runner=resumed,
                       collector=forbidden_collector, validation_mode="fixture")
    assert resumed.requests == []
    assert not (root / "dataset").exists()


def test_published_image_tampering_blocks_resume_without_model_calls(tmp_path):
    root = tmp_path / "run"
    build_fixture(root)
    image = next((root / "dataset" / "images").iterdir())
    image.write_bytes(image.read_bytes() + b"tampered")
    resumed = StubRunner()
    with pytest.raises(ValueError):
        pipeline.build(DESCRIPTION, config(), root, resume=True, runner=resumed,
                       collector=forbidden_collector, validation_mode="fixture")
    assert resumed.requests == []


def test_empty_automatic_source_discovery_delivers_explicit_partial_result(tmp_path):
    root = tmp_path / "run"
    runner = StubRunner()
    calls = []

    def empty_collector(task, settings, directory):
        calls.append(task.queries)
        return [], [{"stage": "collect", "source": "fixture", "reason": "no_matching_sources"}]

    result = pipeline.build(DESCRIPTION, config(), root, runner=runner, collector=empty_collector,
                            validation_mode="fixture")
    assert calls == [["synthetic fixture"]]
    assert result["status"] == "partial" and result["accepted_count"] == 0
    assert len(runner.requests) == 1  # Planning only.
    report = read_json(root / "dataset" / "report.json")
    assert report["metadata"]["shortfall"] == 1
    assert report["metadata"]["source_issue_count"] == 1
    assert result["stop_reason"] == "collected_source_pool_exhausted"
    assert verify_export(root / "dataset")["valid"]


def test_budget_limit_during_second_qa_keeps_first_accepted_sample(tmp_path):
    root = tmp_path / "run"
    runner = StubRunner(two_pairs=True, stop_second_pair=True)
    result = build_fixture(root, runner, overrides={"target_count": 2})
    assert result["status"] == "partial" and result["accepted_count"] == 1
    assert result["stop_reason"] == "model_limit_reached"
    accepted = (root / "dataset" / "accepted.jsonl").read_text().splitlines()
    assert len(accepted) == 1 and json.loads(accepted[0])["qa"]["answer"] == "The square is blue."
    progress = read_json(next((root / "record_progress").glob("*.json")))
    assert progress["next_pair"] == 1 and len(progress["accepted"]) == 1
    assert any(event["stage"] == "record_partial" for event in read_events(root / "decisions.jsonl"))
    assert verify_export(root / "dataset")["valid"]


def test_crash_after_atomic_publication_recovers_result_without_model_calls(tmp_path, monkeypatch):
    root = tmp_path / "run"
    original_write = pipeline.write_json

    def fail_result_once(path, value):
        if path == root / "result.json":
            raise RuntimeError("Synthetic interruption after atomic publication")
        original_write(path, value)

    monkeypatch.setattr(pipeline, "write_json", fail_result_once)
    with pytest.raises(RuntimeError, match="after atomic publication"):
        build_fixture(root)
    assert (root / "dataset").is_dir() and not (root / "result.json").exists()
    monkeypatch.setattr(pipeline, "write_json", original_write)
    monkeypatch.setattr(pipeline, "make_runner", lambda *args: pytest.fail("Recovery initialized a runner"))
    recovered = pipeline.build(DESCRIPTION, config(), root, resume=True,
                               collector=forbidden_collector, validation_mode="fixture")
    assert recovered["status"] == "complete" and recovered["accepted_count"] == 1
    assert recovered["validation_mode"] == "fixture"
    assert read_json(root / "result.json") == recovered


def test_visual_rejection_cannot_be_offset_by_passed_evidence_judgment(tmp_path):
    root = tmp_path / "run"
    result = build_fixture(root, StubRunner(reject_visual=True))
    assert result["status"] == "partial" and result["accepted_count"] == 0
    report = read_json(root / "dataset" / "report.json")["metadata"]
    assert report["rejection_counts"] == {"quality_gate_failed": 1}
    assert report["shortfall"] == 1


@pytest.mark.parametrize("field", ["accepted_count", "status", "verification", "model_usage"])
def test_completed_result_must_match_its_verified_package(tmp_path, monkeypatch, field):
    root = tmp_path / "run"
    build_fixture(root)
    result = read_json(root / "result.json")
    result[field] = 999 if field == "accepted_count" else "partial" if field == "status" else {}
    write_json(root / "result.json", result)
    monkeypatch.setattr(pipeline, "make_runner", lambda *_: pytest.fail("No inference during corrupt resume"))
    with pytest.raises(ValueError, match="Completed result differs"):
        pipeline.build(DESCRIPTION, config(), root, resume=True,
                       collector=forbidden_collector, validation_mode="fixture")


def test_completed_resume_rejects_a_different_valid_package(tmp_path, monkeypatch):
    import shutil
    root, other = tmp_path / "run", tmp_path / "other"
    build_fixture(root)
    build_fixture(other, StubRunner(two_pairs=True), overrides={"target_count": 2})
    shutil.rmtree(root / "dataset")
    shutil.copytree(other / "dataset", root / "dataset")
    monkeypatch.setattr(pipeline, "make_runner", lambda *_: pytest.fail("No inference during corrupt resume"))
    with pytest.raises(ValueError, match="different run"):
        pipeline.build(DESCRIPTION, config(), root, resume=True,
                       collector=forbidden_collector, validation_mode="fixture")


def test_effective_cli_constraints_reach_both_judges_without_source_leakage(tmp_path):
    runner = StubRunner()
    build_fixture(tmp_path / "run", runner, overrides={"disease": "pleural effusion",
                  "modality": "chest radiograph", "language": "中文", "population": "animal"})
    judges = [call for call in runner.requests if call["schema"] is Judgment]
    assert [call["role"] for call in judges] == ["evidence_judge", "visual_judge"]
    for call in judges:
        task = json.loads(call["user"])["task"]
        assert task == {"description": DESCRIPTION, "domain": "medical",
                        "disease": "pleural effusion", "modality": "chest radiograph", "language": "中文",
                        "population": "animal"}
    assert "evidence" not in json.loads(judges[1]["user"])


def test_new_delivery_has_auditable_sample_and_separate_acceptance_claims(tmp_path):
    root = tmp_path / "run"
    build_fixture(root)
    audit = read_events(root / "dataset" / "audit.jsonl")
    accepted = read_events(root / "dataset" / "accepted.jsonl")
    assert len(audit) == 1 and audit[0]["sample_id"] == accepted[0]["id"]
    assert audit[0]["evidence_judgment"]["evidence_supported"]
    assert audit[0]["visual_judgment"]["visually_answerable"]
    metadata = read_json(root / "dataset" / "report.json")["metadata"]
    assert metadata["acceptance"]["framework_preprocessing"] == "not_run"
    assert not metadata["evaluation_isolation"]["different_configured_model_ids"]
    assert metadata["pipeline_metrics"]["accepted_source_groups"] == 1
    assert metadata["pipeline_metrics"]["pair_acceptance_rate"] == 1
    assert set(metadata["model_provenance"]) == {"planner", "generator", "evidence_judge", "visual_judge"}
    assert all(item["backend"] == "fixture" for item in metadata["model_provenance"].values())


def test_benchmark_images_are_excluded_before_generation_and_manifest_is_fingerprinted(tmp_path):
    from finetune_data_lab.quality import inspect_image
    references, _ = collect_fixture(None, None, tmp_path / "reference")
    identity = inspect_image(references[0].images[0].path)
    manifest = tmp_path / "benchmark.json"
    write_json(manifest, {"images": [{"sha256": identity["sha256"], "pixel_sha256": identity["pixel_sha256"]}]})
    settings = config().model_copy(update={"benchmark_manifest": str(manifest)})
    runner = StubRunner()
    root = tmp_path / "run"
    result = pipeline.build(DESCRIPTION, settings, root, runner=runner,
                           collector=collect_fixture, validation_mode="fixture")
    assert result["status"] == "partial" and result["accepted_count"] == 0
    assert len(runner.requests) == 1
    report = read_json(root / "dataset" / "report.json")["metadata"]
    assert report["benchmark_exclusion"]["excluded_groups"] == 1
    data = read_json(manifest)
    data["images"][0]["sha256"] = "a" * 64
    write_json(manifest, data)
    with pytest.raises(ValueError, match="Resume requires"):
        pipeline.build(DESCRIPTION, settings, root, runner=runner, resume=True,
                       collector=collect_fixture, validation_mode="fixture")


def test_prompt_version_change_cannot_resume_old_rules(tmp_path, monkeypatch):
    root = tmp_path / "run"
    build_fixture(root)
    monkeypatch.setattr(pipeline, "PROMPT_VERSION", "next-rule-version")
    with pytest.raises(ValueError, match="Resume requires"):
        build_fixture(root, resume=True)


def test_active_resume_rejects_changed_model_adapter_provenance_before_calls(tmp_path, monkeypatch):
    root = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        build_fixture(root, StubRunner(crash_generation=True))
    original = pipeline.public_model_provenance
    def changed(settings, runner):
        value = original(settings, runner)
        value["generator"]["adapter_version"] = "changed-after-interruption"
        return value
    monkeypatch.setattr(pipeline, "public_model_provenance", changed)
    runner = StubRunner()
    with pytest.raises(ValueError, match="model and adapter provenance"):
        build_fixture(root, runner, resume=True)
    assert runner.requests == []


def test_source_group_schedule_is_deterministic_and_does_not_change_records(tmp_path):
    fixture = collect_fixture(None, None, tmp_path / "fixture")[0][0]
    rows = [
        ("b0", "btxrd", "large", "train"), ("b1", "btxrd", "large", "train"),
        ("b2", "btxrd", "large", "train"), ("p0", "pmc", "group-a", "validation"),
        ("p1", "pmc", "group-a", "validation"), ("q0", "pmc", "group-b", "test"),
        ("q1", "pmc", "group-b", "test"),
    ]
    records = [fixture.model_copy(update={"id": identity, "source": source, "split": split,
        "metadata": {"split_group": group}}) for identity, source, group, split in rows]
    before = [record.model_dump() for record in records]
    ordered = round_robin_source_groups(records)
    expected = ["b0", "p0", "b1", "q0", "b2", "p1", "q1"]
    assert [record.id for record in ordered] == expected
    assert [record.id for record in round_robin_source_groups(list(reversed(records)))] == expected
    assert [record.model_dump() for record in records] == before
    assert {id(record) for record in ordered} == {id(record) for record in records}
    assert round_robin_source_groups([]) == []


@pytest.mark.parametrize("bounded_by", ["target", "budget"])
def test_bounded_pipeline_processes_both_sources_before_large_group_second_record(tmp_path, bounded_by):
    from PIL import Image
    from finetune_data_lab.models import ImageRef
    from finetune_data_lab.quality import inspect_image

    def collector(task, settings, directory):
        records = []
        for index, (source, group) in enumerate([
            ("btxrd", "large-group"), ("btxrd", "large-group"),
            ("btxrd", "large-group"), ("pmc", "article-group"),
        ]):
            record = collect_fixture(task, settings, directory / str(index))[0][0]
            path = Path(record.images[0].path)
            with Image.open(path) as image:
                image.putpixel((0, 0), (index, 0, 0))
                image.save(path)
            record = record.model_copy(update={"id": f"{source}-{index}", "source": source,
                "source_id": f"synthetic-{source}-{index}", "group_id": group,
                "images": [ImageRef(path=str(path), sha256=inspect_image(path)["sha256"])]})
            records.append(record)
        return records, []

    class LimitedRunner(StubRunner):
        def __init__(self):
            super().__init__()
            self.generated_ids = []

        def structured(self, role, system, user, schema, images=None):
            if schema is Generation:
                if bounded_by == "budget" and len(self.generated_ids) == 2:
                    raise BudgetExceeded("Synthetic two-record budget")
                self.generated_ids.append(json.loads(user)["evidence_id"])
                if bounded_by == "budget":
                    return Generation(relevant=False)
            return super().structured(role, system, user, schema, images)

    root = tmp_path / "run"
    runner = LimitedRunner()
    result = pipeline.build(DESCRIPTION, config(), root, runner=runner, collector=collector,
        overrides={"target_count": 2}, validation_mode="fixture")
    assert runner.generated_ids == ["btxrd-0", "pmc-3"]
    assert result["stop_reason"] == ("target_reached" if bounded_by == "target" else "model_limit_reached")
    assert result["accepted_count"] == (2 if bounded_by == "target" else 0)
    scheduled = read_json(root / "records.json")
    assert [record["id"] for record in scheduled] == ["btxrd-0", "pmc-3", "btxrd-1", "btxrd-2"]
    assert all(record["split"] == "train" for record in scheduled)
    report = read_json(root / "dataset/report.json")["metadata"]["pipeline_metrics"]
    assert report["scheduling_version"] == SCHEDULING_VERSION
    assert set(report["processed_by_source"]) == {"pmc", "btxrd"}
    assert report["processed_source_groups"] == 2
    assert read_json(root / "invocation.json")["scheduling_version"] == SCHEDULING_VERSION


def test_changed_schedule_version_cannot_resume_with_a_different_processing_order(tmp_path, monkeypatch):
    root = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        build_fixture(root, StubRunner(crash_generation=True))
    monkeypatch.setattr(pipeline, "SCHEDULING_VERSION", "source-group-round-robin-next")
    runner = StubRunner()
    with pytest.raises(ValueError, match="Resume requires"):
        build_fixture(root, runner, resume=True)
    assert runner.requests == []


def test_changed_source_quality_version_cannot_resume_before_any_model_call(tmp_path, monkeypatch):
    root = tmp_path / 'run'
    with pytest.raises(RuntimeError, match='Simulated interruption'):
        build_fixture(root, StubRunner(crash_generation=True))
    monkeypatch.setattr(pipeline, 'QUALITY_GATE_VERSION', 'source-quality-next')
    runner = StubRunner()
    with pytest.raises(ValueError, match='Resume requires'):
        build_fixture(root, runner, resume=True)
    assert runner.requests == []


def test_publication_verifies_once_and_resume_still_detects_byte_changes(tmp_path, monkeypatch):
    from finetune_data_lab import export, quality

    inspections, verifications = [], []
    original = quality.inspect_image_bytes
    verify = export.verify_export

    def inspect(*args, **kwargs):
        inspections.append(True)
        return original(*args, **kwargs)

    def verify_once(path):
        verifications.append(path)
        return verify(path)

    monkeypatch.setattr(quality, "inspect_image_bytes", inspect)
    monkeypatch.setattr(export, "verify_export", verify_once)
    monkeypatch.setattr(pipeline, "verify_export", verify_once)
    root = tmp_path / "run"
    first = build_fixture(root)
    assert len(verifications) == 1 and verifications[0].name.startswith(".dataset.staging-")
    assert first["verification"]["images_loaded"] == 1
    before = len(inspections)
    original_events = (root / "pipeline_events.jsonl").read_bytes()
    assert build_fixture(root, resume=True) == first
    assert (root / "pipeline_events.jsonl").read_bytes() == original_events
    assert verifications[1] == root / "dataset" and len(inspections) == before + 1
    events = read_events(root / "pipeline_events.jsonl")
    assert [event["stage"] for event in events] == [
        "collection", "normalization_grouping", "record_processing", "delivery"]
    assert all(event["elapsed_seconds"] >= 0 for event in events)
    next((root / "dataset/images").iterdir()).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        build_fixture(root, resume=True)


@pytest.mark.parametrize("field,value", [
    ("evidence_supported", False), ("task_relevant", False), ("answer_consistent", False),
    ("question_quality", 3), ("question_quality", 4), ("visually_answerable", False),
])
def test_evidence_first_preserves_verdict_and_skips_only_conclusive_failures(tmp_path, field, value):
    class Reviewer(StubRunner):
        def structured(self, role, *args, **kwargs):
            result = super().structured(role, *args, **kwargs)
            if role == "evidence_judge":
                return result.model_copy(update={field: value})
            return result

    default, gated = Reviewer(), Reviewer()
    baseline = build_fixture(tmp_path / "default", default)
    root = tmp_path / "gated"
    result = build_fixture(root, gated, evidence_first=True)
    assert baseline["verification"] == result["verification"]
    assert (tmp_path / "default/dataset/accepted.jsonl").read_bytes() == (root / "dataset/accepted.jsonl").read_bytes()
    assert len([r for r in default.requests if r["role"] == "visual_judge"]) == 1
    skipped = field != "visually_answerable" and value != 4
    assert len([r for r in gated.requests if r["role"] == "visual_judge"]) == int(not skipped)
    metrics = read_json(root / "dataset/report.json")["metadata"]["pipeline_metrics"]
    assert metrics["visual_reviews_skipped"] == int(skipped)
    assert metrics["judge_policy"] == "evidence-first-1"
    if skipped:
        decision = read_events(root / "decisions.jsonl")[0]["rejected"][0]
        assert "visual_judgment" not in decision and decision["visual_review"] == "not_requested"
        assert metrics["quality_gate_failure_counts"] == {field: 1}
    else:
        assert result["accepted_count"] == 1
    assert build_fixture(root, resume=True, evidence_first=True) == result
    with pytest.raises(ValueError, match="Resume"):
        build_fixture(root, resume=True)


def test_evidence_first_still_requires_visual_approval(tmp_path):
    result = build_fixture(tmp_path / "run", StubRunner(reject_visual=True), evidence_first=True)
    assert result["accepted_count"] == 0
    metrics = read_json(tmp_path / "run/dataset/report.json")["metadata"]["pipeline_metrics"]
    assert metrics["visual_reviews_skipped"] == 0
    assert metrics["quality_gate_failure_counts"] == {"visually_answerable": 1}


def test_only_completed_old_source_policy_can_be_reverified(tmp_path, monkeypatch):
    done, interrupted = tmp_path / "done", tmp_path / "interrupted"
    with monkeypatch.context() as old:
        old.setattr(pipeline, "SOURCE_POLICY_VERSION", "public-sources-10")
        result = build_fixture(done)
        with pytest.raises(RuntimeError, match="Simulated interruption"):
            build_fixture(interrupted, StubRunner(crash_generation=True))
    invocation = done / "invocation.json"
    before = invocation.read_bytes()
    assert build_fixture(done, resume=True) == result
    assert invocation.read_bytes() == before
    runner = StubRunner()
    with pytest.raises(ValueError, match="Resume"):
        build_fixture(interrupted, runner, resume=True)
    with pytest.raises(ValueError, match="Resume"):
        build_fixture(done, runner, resume=True, overrides={"target_count": 2})
    write_json(invocation, read_json(invocation) | {"description": "unbound input"})
    with pytest.raises(ValueError, match="Resume"):
        build_fixture(done, runner, resume=True)
    assert runner.requests == []


def test_collected_official_split_mismatch_blocks_generation(tmp_path):
    def collector(*args):
        records, issues = collect_fixture(*args)
        records[0].source = "huggingface"
        records[0].metadata["original_split"] = "holdout"
        return records, issues

    runner = StubRunner()
    with pytest.raises(ValueError, match="official split"):
        pipeline.build(DESCRIPTION, config(), tmp_path, collector=collector, runner=runner, validation_mode="fixture")
    assert [r["role"] for r in runner.requests] == ["planner"]


def test_demo_card_identifies_synthetic_data_and_fixed_responses(tmp_path):
    build_fixture(tmp_path)
    card = (tmp_path / "dataset/README.md").read_text()
    assert "Synthetic QA" in card and "fixed responses" in card
    assert "Real source images" not in card and "AI generated" not in card
