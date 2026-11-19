"""Synthetic transport checks for case-specific retrieval, without clinical data."""
import json

import httpx
import pytest

from finetune_data_lab.models import Settings, SourcesConfig, TaskSpec
from finetune_data_lab.sources import collect_sources
from test_sources import fetcher


@pytest.mark.parametrize("mode", ["figure", "single_case"])
def test_case_search_uses_supported_section_field_and_logs_actual_request(tmp_path, mode):
    queries = []

    def handler(request):
        assert request.url.path.endswith("esearch.fcgi")
        assert request.url.params["db"] == "pmc"
        assert request.url.params["sort"] == "relevance"
        queries.append(request.url.params["term"])
        return httpx.Response(200, json={"esearchresult": {"idlist": []}})

    settings = Settings(sources=SourcesConfig(enabled=["pmc"], max_candidates=2,
                        pmc_pairing_mode=mode))
    task = TaskSpec(description="Synthetic case retrieval", queries=["bone lesion"])
    with fetcher(tmp_path, handler) as client:
        records, _ = collect_sources(task, settings, tmp_path / "sources", fetcher=client)
    assert not records and len(queries) == 1
    term = queries[0]
    assert term.startswith("(bone lesion)") and "open_access[filter]" in term
    assert "cc_by_license[filter]" in term
    assert "[Publication Type]" not in term
    assert ('"case report"[sect]' in term) == (mode == "single_case")
    log = json.loads((tmp_path / "sources/discovery_searches.jsonl").read_text())
    assert log["query"] == "bone lesion" and log["effective_query"] == term
