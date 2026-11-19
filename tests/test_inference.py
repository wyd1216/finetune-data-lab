import json

import pytest
from pydantic import BaseModel

from finetune_data_lab.inference import InstrumentedRunner, endpoint_role, public_model_provenance
from finetune_data_lab.models import ModelEndpoint, Settings
from finetune_data_lab.storage import append_event


class Answer(BaseModel):
    answer: str


class MeteredFixture:
    def __init__(self):
        self.calls = 0
        self.fail = False

    @property
    def stats(self):
        return {"backend": "fixture", "model_calls": self.calls,
                "total_tokens": self.calls * 10, "input_tokens": self.calls * 8,
                "output_tokens": self.calls * 2, "cost_usd": None}

    def structured(self, *args, **kwargs):
        self.calls += 1
        if self.fail:
            raise RuntimeError("a provider might put credentials in this message")
        return Answer(answer="fixture")

    def close(self):
        pass


def test_stage_telemetry_persists_failed_usage_and_excludes_prompt_content(tmp_path):
    fixture = MeteredFixture()
    runner = InstrumentedRunner(fixture, tmp_path)
    runner.structured("generator", "PRIVATE_SYSTEM", "PRIVATE_SOURCE", Answer)
    fixture.fail = True
    with pytest.raises(RuntimeError):
        runner.structured("visual_judge", "PRIVATE_SYSTEM", "PRIVATE_SOURCE", Answer)
    resumed = InstrumentedRunner(fixture, tmp_path)
    stages = resumed.stats["inference_stages"]
    assert stages["generator"]["completed_requests"] == 1
    assert stages["visual_judge"]["failed_requests"] == 1
    assert stages["visual_judge"]["total_tokens"] == 10
    assert stages["visual_judge"]["model_calls"] == 1
    recorded = runner.path.read_text()
    assert "PRIVATE_" not in recorded and "credentials" not in recorded


def test_unfinished_telemetry_is_explicit_instead_of_claiming_zero_usage(tmp_path):
    append_event(tmp_path / "inference_events.jsonl", {"event": "started", "id": 0, "role": "planner"})
    stats = InstrumentedRunner(MeteredFixture(), tmp_path).stats["inference_stages"]["planner"]
    assert stats["unfinished_requests"] == 1 and stats["completed_requests"] == 0


def test_role_contract_retains_legacy_aliases_and_model_provenance_hides_endpoints():
    assert endpoint_role("planner") == endpoint_role("generator") == "generator"
    assert endpoint_role("evidence_judge") == endpoint_role("visual_judge") == endpoint_role("judge") == "judge"
    with pytest.raises(ValueError):
        endpoint_role("unknown")
    endpoint = ModelEndpoint(base_url="https://secret-internal.invalid/v1", model="fixture-model",
                             api_key_env="SECRET_KEY_NAME", input_usd_per_million=1, output_usd_per_million=1)
    settings = Settings(backend="openai", generator=endpoint, judge=endpoint)
    class ApiFixture:
        stats = {"model_calls": 0}
    result = public_model_provenance(settings, ApiFixture())
    assert result["visual_judge"]["model"] == "fixture-model"
    assert "secret" not in json.dumps(result).lower()
