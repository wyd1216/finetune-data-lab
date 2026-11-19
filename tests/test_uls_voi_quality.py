"""Synthetic audit materials and recorded-backend proofs; no model invocation."""
import copy
import json
from pathlib import Path
import tempfile

from PIL import Image
import pytest

from finetune_data_lab import uls_voi_quality as q
from finetune_data_lab.ai import BudgetExceeded, ModelError
from finetune_data_lab.models import Settings
from finetune_data_lab.storage import digest, read_json, write_json

VALID = {"bbox": [100, 200, 600, 700], "target_visible": True,
         "display_adequate": True, "reason": "Clearly synthetic visible region."}


class RecordedRunner(q.DetectionCodexRunner):
    """Same durable key/attempt/cache contract, without CLI or network calls."""
    queue = []
    requests = []

    def __init__(self, settings, root):
        self.settings, self.root, self.version = settings, Path(root), "synthetic-no-live-calls"
        self.cache = self.root / "agent_cache"; self.cache.mkdir(exist_ok=True)
        self.ledger_path = self.root / "codex_usage.json"
        self.ledger = read_json(self.ledger_path) if self.ledger_path.exists() else {
            "backend": "codex", "model_calls": 0, "total_tokens": 0,
            "cache_hits": 0, "cost_usd": None, "attempts": []}
        write_json(self.ledger_path, self.ledger)

    def structured(self, role, system, user, schema, images=None):
        self.requests.append({"role": role, "system": system, "user": user, "images": images})
        key = digest({"version": self.version, "role": role, "system": system, "user": user,
            "schema": schema.model_json_schema(), "images": [i.sha256 for i in images],
            "model": self.settings.codex_judge_model, "adapter": 1})
        payload = self.queue.pop(0) if self.queue else copy.deepcopy(VALID)
        if payload == "before-budget": raise BudgetExceeded("Synthetic pre-dispatch limit")
        self.ledger["model_calls"] += 1; self.ledger["total_tokens"] += 10
        entry = {"request": key, "role": role, "attempt": 0, "status": "complete",
            "accounted": True, "usage_known": True, "usage": [{"input_tokens": 5, "output_tokens": 5}]}
        self.ledger["attempts"].append(entry)
        with tempfile.TemporaryDirectory(prefix="agent-", dir=self.root) as temporary:
            directory = Path(temporary); image = directory / "image-0.png"
            image.write_bytes(Path(images[0].path).read_bytes())
            self._command(directory, directory / "schema.json", directory / "response.json", role, [image])
        if isinstance(payload, BaseException):
            entry["status"] = "interrupted" if isinstance(payload, KeyboardInterrupt) else "failed"
            write_json(self.ledger_path, self.ledger); raise payload
        result = schema.model_validate(copy.deepcopy(payload), strict=True)
        write_json(self.cache / (key + ".json"), payload); write_json(self.ledger_path, self.ledger)
        return result


@pytest.fixture
def fixed(tmp_path, monkeypatch):
    source, package, dev = [tmp_path / n for n in ("source", "package", "development")]
    for p in (source, package, dev): p.mkdir()
    write_json(source / "manifest.json", {"synthetic": "source"})
    write_json(package / "manifest.json", {"synthetic": "candidate"})
    (dev / "reference").write_bytes(b"synthetic development exclusion")
    metadata = [source / n for n in ("candidates.json", "split.json", "benchmark.json")]
    for path in metadata: write_json(path, {"synthetic": True})
    (package / "images").mkdir()
    rows = []
    for i in range(3):
        path = package / "images" / f"sample-{i:03d}.png"
        Image.new("L", (10, 10), 20 + i).save(path)
        rows.append({"id": f"sample-{i:03d}", "images": [path.relative_to(package).as_posix()],
            "image_sha256": q.batch._hash(path), "reference": {"normalized_bbox": VALID["bbox"], "pixel_bbox": [1, 2, 6, 7]}})
    (package / "accepted.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(q, "SOURCE_MANIFEST", q.batch._hash(source / "manifest.json"))
    monkeypatch.setattr(q, "PACKAGE_MANIFEST", q.batch._hash(package / "manifest.json"))
    monkeypatch.setattr(q, "COUNT", 3)
    monkeypatch.setattr(q.batch, "DEVELOPMENT_ROOT", dev)
    monkeypatch.setattr(q.batch, "DEVELOPMENT_PINS", {"reference": q.batch._hash(dev / "reference")})
    monkeypatch.setattr(q.batch, "verify_batch", lambda *a: {"accepted": 3, "status": "passed"})
    RecordedRunner.queue = []; RecordedRunner.requests = []
    return (source, *metadata, package)


def settings(**kwargs):
    return Settings(**({"backend": "codex", "max_model_calls": 3, "max_total_tokens": 300000,
        "retries": 0, "codex_timeout_seconds": 180} | kwargs))


def run(fixed, tmp_path, **kwargs):
    output = tmp_path / "audit"
    result = q.run_quality(*fixed, output, settings(**kwargs), runner_factory=RecordedRunner)
    return output, result


def resign(output):
    completion = read_json(output / "completion.json")
    completion["artifacts"] = q._inventory(output); write_json(output / "completion.json", completion)


def test_complete_fixed_rank_blind_inputs_and_readonly_resume(fixed, tmp_path):
    output, result = run(fixed, tmp_path)
    assert result["metrics"]["reference_count"] == 3
    assert result["metrics"]["mean_iou_all_references"] == 1
    assert result["qualified_training_rows"] == 0 and result["training_eligible"] is False
    assert result["specificity"] is None and result["clinical_truth_established"] is False
    assert result["baselines"]["oracle_reference_replay"]["metrics"]["mean_iou_all_references"] == 1
    assert result["baselines"]["malformed_format"]["metrics"]["invalid_count"] == 3
    for request in RecordedRunner.requests:
        assert json.loads(request["user"]) == {"question": q.QUESTION}
        assert "reference" not in request["user"] and "sample-" not in request["user"]
        assert len(request["images"]) == 1
        assert Path(request["images"][0].path).stem == request["images"][0].sha256
        assert Path(request["images"][0].path).parent == output / "inputs"
    assert q.verify_quality(*fixed, output, settings())["new_model_calls"] == 0
    count = len(RecordedRunner.requests)
    again = q.run_quality(*fixed, output, settings(), resume=True, runner_factory=RecordedRunner)
    assert again == result and len(RecordedRunner.requests) == count


def test_original_flags_not_rewritten_into_medical_or_training_eligibility(fixed, tmp_path):
    RecordedRunner.queue = [VALID | {"display_adequate": False, "target_visible": None}, VALID | {"target_visible": False}, VALID]
    _, report = run(fixed, tmp_path)
    assert report["rows"][0]["response"]["display_adequate"] is False
    assert report["metrics"]["mean_iou_all_references"] == 1
    assert report["model_quality_flags"]["target_visible"] == {"unknown": 1, "false": 1, "true": 1}
    assert report["model_flag_inconsistency_count"] == 1
    assert not report["training_eligible"] and not report["independent_visual_truth_established"]


def test_abstain_geometry_invalid_and_error_stay_in_denominator(fixed, tmp_path):
    RecordedRunner.queue = [VALID | {"bbox": None}, VALID | {"bbox": [-1, 0, 100, 100]}, ModelError("synthetic failure")]
    _, report = run(fixed, tmp_path)
    m = report["metrics"]
    assert [m[n + "_count"] for n in ("abstain", "invalid", "error")] == [1, 1, 1]
    assert m["reference_count"] == 3 and m["mean_iou_all_references"] == 0
    assert report["status"] == "partial" and report["model_usage"]["model_calls"] == 3


def test_budget_preserves_missing_without_replacement(fixed, tmp_path):
    output, report = run(fixed, tmp_path, max_model_calls=1)
    assert report["metrics"]["valid_count"] == 1 and report["metrics"]["missing_count"] == 2
    assert report["metrics"]["mean_iou_all_references"] == pytest.approx(1 / 3)
    assert q.verify_quality(*fixed, output, settings(max_model_calls=1))["status"] == "passed"


def test_single_call_may_cross_reported_token_limit_no_next_call(fixed, tmp_path):
    _, report = run(fixed, tmp_path, max_total_tokens=5)
    assert report["model_usage"]["total_tokens"] == 10
    assert report["metrics"]["missing_count"] == 2


def test_unconsumed_backend_budget_event_is_missing_not_error(fixed, tmp_path):
    RecordedRunner.queue = ["before-budget", VALID, VALID]
    output, report = run(fixed, tmp_path)
    assert report["metrics"]["missing_count"] == 3
    assert report["metrics"]["error_count"] == 0
    q.verify_quality(*fixed, output, settings())


def test_interrupt_unknown_is_never_repurchased(fixed, tmp_path):
    output = tmp_path / "audit"; RecordedRunner.queue = [KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        q.run_quality(*fixed, output, settings(), runner_factory=RecordedRunner)
    report = q.run_quality(*fixed, output, settings(), resume=True, runner_factory=RecordedRunner)
    assert report["unknown_dispatches_not_repurchased"] == 1
    assert report["model_usage"]["model_calls"] == 3 and len(RecordedRunner.requests) == 3
    assert report["metrics"]["error_count"] == 1


def test_crash_after_backend_return_recovers_original_cache_without_call(fixed, tmp_path, monkeypatch):
    output = tmp_path / "audit"; original = q._receipt
    monkeypatch.setattr(q, "_receipt", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        q.run_quality(*fixed, output, settings(), runner_factory=RecordedRunner)
    monkeypatch.setattr(q, "_receipt", original)
    report = q.run_quality(*fixed, output, settings(), resume=True, runner_factory=RecordedRunner)
    assert report["metrics"]["valid_count"] == 3 and len(RecordedRunner.requests) == 3


def test_dispatch_before_event_crash_preserves_unknown_without_reusing_event_id(fixed, tmp_path, monkeypatch):
    output = tmp_path / "audit"; original = q.InstrumentedRunner.structured
    monkeypatch.setattr(q.InstrumentedRunner, "structured", lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        q.run_quality(*fixed, output, settings(), runner_factory=RecordedRunner)
    monkeypatch.setattr(q.InstrumentedRunner, "structured", original)
    report = q.run_quality(*fixed, output, settings(), resume=True, runner_factory=RecordedRunner)
    assert report["unknown_dispatches_not_repurchased"] == 1
    assert report["model_usage"]["model_calls"] == 2 and len(RecordedRunner.requests) == 2
    q.verify_quality(*fixed, output, settings())


def test_configured_command_proof_cannot_be_resigned_to_enable_context_or_tools(fixed, tmp_path, monkeypatch):
    monkeypatch.setattr(q, "DetectionCodexRunner", RecordedRunner)
    output = tmp_path / "audit"
    q.run_quality(*fixed, output, settings())
    path = output / "command_evidence.jsonl"
    path.write_text(path.read_text().replace("project_doc_max_bytes=0", "project_doc_max_bytes=999999"))
    resign(output)
    with pytest.raises(ValueError, match="isolation policy"):
        q.verify_quality(*fixed, output, settings())


def test_original_completed_response_cannot_be_replaced_with_error_and_resigned(fixed, tmp_path):
    output, _ = run(fixed, tmp_path)
    refid = "sample-000"; state = read_json(output / "state.json")
    state["slots"][refid]["prediction"] = {"id": refid, "status": "error", "error_reason": "interrupted_unknown_consumption"}
    write_json(output / "state.json", state)
    (output / "responses" / (digest(refid) + ".json")).unlink()
    resign(output)
    with pytest.raises(ValueError, match="cannot erase"):
        q.verify_quality(*fixed, output, settings())


def test_fixture_injection_is_explicit_and_cannot_replace_live_cache_proof(fixed, tmp_path):
    class FixtureRunner:
        def __init__(self, settings, root): self.calls = 0
        @property
        def stats(self): return {"backend": "fixture", "model_calls": self.calls, "total_tokens": self.calls * 10}
        def structured(self, role, system, user, schema, images=None):
            self.calls += 1; return schema.model_validate(VALID, strict=True)
        def close(self): pass
    output = tmp_path / "audit"
    report = q.run_quality(*fixed, output, settings(), runner_factory=FixtureRunner)
    assert report["validation_mode"] == "fixture"
    q.verify_quality(*fixed, output, settings())


def test_crash_after_known_failure_preserves_failure_kind_and_no_repurchase(fixed, tmp_path):
    RecordedRunner.queue = [ModelError("synthetic failure"), VALID, VALID]
    output, _ = run(fixed, tmp_path)
    state = read_json(output / "state.json")
    state["slots"]["sample-000"].pop("prediction")
    state["slots"]["sample-000"]["state"] = "dispatched"
    write_json(output / "state.json", state)
    for name in ("completion.json", "report.json", "results.jsonl"): (output / name).unlink()
    before = len(RecordedRunner.requests)
    report = q.run_quality(*fixed, output, settings(), resume=True, runner_factory=RecordedRunner)
    assert len(RecordedRunner.requests) == before
    assert report["metrics"]["error_count"] == 1 and report["unknown_dispatches_not_repurchased"] == 0
    assert report["rows"][0]["prediction"]["error_reason"] == "model_error"


def test_forged_invocation_budget_cannot_survive_rehash(fixed, tmp_path):
    output, _ = run(fixed, tmp_path)
    request = read_json(output / "invocation.json"); request["budget"]["max_calls"] = 9
    request["fingerprint"] = digest({k: v for k, v in request.items() if k != "fingerprint"})
    write_json(output / "invocation.json", request); resign(output)
    with pytest.raises(ValueError, match="identity differs"):
        q.verify_quality(*fixed, output, settings())


@pytest.mark.parametrize("payload", [VALID | {"bbox": [True, 0, 1, 1]}, VALID | {"target_visible": 1},
                                     VALID | {"display_adequate": "false"}, VALID | {"extra": "leak"}])
def test_strict_response_schema_does_not_coerce_or_accept_extra_fields(payload):
    with pytest.raises(ValueError): q.QualityResponse.model_validate(payload, strict=True)


@pytest.mark.parametrize("kind", ["cache", "attempt", "events", "usage", "report", "results"])
def test_resigned_derived_outputs_cannot_override_backend_evidence(fixed, tmp_path, kind):
    output, _ = run(fixed, tmp_path)
    if kind == "cache":
        p = next((output / "agent_cache").glob("*.json")); write_json(p, VALID | {"bbox": [0, 0, 1, 1]})
    elif kind == "attempt":
        p = output / "codex_usage.json"; d = read_json(p); d["attempts"][0]["request"] = "f" * 64; write_json(p, d)
    elif kind == "events":
        p = output / "inference_events.jsonl"; lines = [json.loads(l) for l in p.read_text().splitlines()]; lines[0]["request_sha256"] = "0" * 64
        p.write_text("".join(json.dumps(l) + "\n" for l in lines))
    elif kind == "usage":
        p = output / "state.json"; d = read_json(p); d["model_usage"]["total_tokens"] = 0; write_json(p, d)
    elif kind == "report":
        p = output / "report.json"; d = read_json(p); d["training_eligible"] = True; write_json(p, d)
    else: (output / "results.jsonl").write_text("[]\n")
    resign(output)
    with pytest.raises(ValueError): q.verify_quality(*fixed, output, settings())


@pytest.mark.parametrize("which", [0, 1, 2, 3, 4])
def test_source_metadata_or_package_mutation_blocks_resume(fixed, tmp_path, which):
    output, _ = run(fixed, tmp_path)
    path = fixed[which]
    p = path / "unplanned-file" if path.is_dir() else path
    p.write_text("changed")
    with pytest.raises((ValueError, KeyError)):
        q.run_quality(*fixed, output, settings(), resume=True, runner_factory=RecordedRunner)


def test_code_prompt_and_settings_fingerprints_prevent_resume(fixed, tmp_path, monkeypatch):
    output, _ = run(fixed, tmp_path)
    monkeypatch.setattr(q, "SYSTEM", q.SYSTEM + " altered")
    with pytest.raises(ValueError): q.run_quality(*fixed, output, settings(), resume=True, runner_factory=RecordedRunner)


@pytest.mark.parametrize("overrides", [{"retries": 1}, {"max_model_calls": 10}, {"max_total_tokens": 300001},
                                       {"codex_timeout_seconds": 301}, {"backend": "openai"}])
def test_budget_or_backend_policy_cannot_expand(fixed, tmp_path, overrides):
    with pytest.raises(ValueError): q.run_quality(*fixed, tmp_path / "audit", settings(**overrides), runner_factory=RecordedRunner)
    assert not RecordedRunner.requests


def test_missing_changed_pinned_manifest_is_not_silent_new_version(fixed, tmp_path):
    write_json(fixed[0] / "manifest.json", {"different": "source"})
    with pytest.raises(ValueError, match="manifest changed"): run(fixed, tmp_path)


def test_output_input_overlap_and_symlink_rejected(fixed, tmp_path):
    with pytest.raises(ValueError, match="isolated"):
        q.run_quality(*fixed, fixed[0] / "audit", settings(), runner_factory=RecordedRunner)
    alias = tmp_path / "alias"; alias.symlink_to(fixed[0], target_is_directory=True)
    with pytest.raises(ValueError, match="aliases"):
        q.run_quality(alias, *fixed[1:], tmp_path / "audit", settings(), runner_factory=RecordedRunner)


def test_codex_command_uses_zero_project_documents_and_disabled_tools(tmp_path):
    runner = object.__new__(q.DetectionCodexRunner)
    runner.root, runner.settings = tmp_path, settings()
    image = tmp_path / "image.png"; image.write_bytes(b"synthetic-command-only")
    command = runner._command(tmp_path, tmp_path / "schema.json", tmp_path / "response.json", "visual_judge", [image])
    assert "--strict-config" in command and "project_doc_max_bytes=0" in command
    for feature in ("shell_tool", "apps", "plugins", "browser_use", "multi_agent"):
        assert command[command.index(feature) - 1] == "--disable"
    assert "--ignore-user-config" in command and "--ephemeral" in command
