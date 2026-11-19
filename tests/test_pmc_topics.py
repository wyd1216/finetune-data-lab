"""Search topics remain literal and share the existing hard candidate budget."""
import json

import httpx
import pytest
from pydantic import ValidationError

from finetune_data_lab.models import Settings, SourcesConfig, TaskSpec
from finetune_data_lab.network import Fetcher
from finetune_data_lab.sources import _pmc_queries, collect_sources


def config():
    return Settings(sources=SourcesConfig(enabled=["pmc"], pmc_search_strategy="topic_title",
        pmc_pairing_mode="single_case", max_candidates=8))


def test_topics_are_opt_in_and_old_tasks_keep_fulltext_queries():
    task = TaskSpec(description="Bone lesions", queries=["bone lesion imaging"],
                    search_topics=["osteosarcoma", "Osteosarcoma", " giant cell tumor "])
    assert _pmc_queries(task, config()) == [
        ("osteosarcoma", '"osteosarcoma"[ti]', "topic_title"),
        ("giant cell tumor", '"giant cell tumor"[ti]', "topic_title"),
        ("bone lesion imaging", "bone lesion imaging", "task_query")]
    fallback = [("bone lesion imaging", "bone lesion imaging", "task_query")]
    assert _pmc_queries(task, Settings()) == fallback
    old_task = TaskSpec(description="Bone lesions", queries=["bone lesion imaging"])
    assert _pmc_queries(old_task, config()) == fallback
    assert "search_topics" not in old_task.model_dump(exclude_unset=True)


@pytest.mark.parametrize("unsafe", ['tumor" OR all[filter]', "tumor[ti]", "tumor\nother",
                                    "tumor\\\"other"])
def test_topic_cannot_inject_pmc_query_syntax(unsafe):
    with pytest.raises(ValidationError):
        TaskSpec(description="Test", queries=["lesion"], search_topics=[unsafe])
    task = TaskSpec(description="Test", queries=["lesion"]).model_copy(update={"search_topics": [unsafe]})
    with pytest.raises(ValueError, match="literal phrase"):
        _pmc_queries(task, config())


def test_title_branches_and_fallback_share_candidate_budget(tmp_path):
    searched, opened = [], []
    task = TaskSpec(description="Bone lesion", queries=["bone lesion imaging"],
                    search_topics=["osteosarcoma", "chondroblastoma"])

    def handler(request):
        if request.url.path.endswith("esearch.fcgi"):
            searched.append(request.url.params["term"])
            # Server supplies too many hits; local quota is still authoritative.
            offset = len(searched) * 100
            return httpx.Response(200, json={"esearchresult": {
                "idlist": [str(offset + i) for i in range(20)]}})
        if request.url.path == "/":
            opened.append(request.url.params["prefix"])
            return httpx.Response(200, content=b"<ListBucketResult/>")
        pytest.fail("Unexpected download")

    with Fetcher(tmp_path / "cache", 1000000, retries=0, min_interval=0,
                 transport=httpx.MockTransport(handler), resolver=lambda host: ["8.8.8.8"]) as client:
        records, issues = collect_sources(task, config(), tmp_path / "run", fetcher=client)
    assert not records and len(issues) == 8
    assert len(opened) == 8
    assert searched[0].startswith('("osteosarcoma"[ti])')
    assert searched[1].startswith('("chondroblastoma"[ti])')
    assert searched[2].startswith("(bone lesion imaging)")
    assert all('"case report"[sect]' in term and "open_access[filter]" in term for term in searched)
    log = [json.loads(line) for line in (tmp_path / "run/discovery_searches.jsonl").read_text().splitlines()]
    assert [row["candidate_allowance"] for row in log] == [2, 3, 3]
    assert [row["query_strategy"] for row in log] == ["topic_title", "topic_title", "task_query"]

