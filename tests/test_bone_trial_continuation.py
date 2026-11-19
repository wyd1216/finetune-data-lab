"""Synthetic continuation selection; no source network or model inference."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest

from finetune_data_lab import bone_trial as engine
from finetune_data_lab import bone_trial_continuation as continuation
from finetune_data_lab import bone_trial_sources as sources
from finetune_data_lab.storage import digest, read_json, write_json
from test_bone_trial_sources import candidate, material


def parent_fixture(root, selection, considered, *, preflights=()):
    """The real completed-parent verifier is integration-tested separately."""
    root.mkdir()
    write_json(root / "candidate-manifest.json", selection)
    state = {"documents": [{"pmcid": pmcid, "preflight_status": "failed"}
        for pmcid in considered]}
    state["documents"][-1]["reasons"] = [{"reason": "source_budget_exhausted"}]
    receipt = {"source_documents_considered": len(considered), "http_budget": {
        "http_attempts": 7, "received_bytes": 1000, "accounted_bytes": 1000,
        "unknown_transfer_charge": 0, "cache_entries": 3,
        "max_http_attempts": 120, "max_download_bytes": 150000000},
        "preflight_files_sha256": {}}
    for preflight in preflights:
        path = root / "production/sources/preflights" / (preflight["pmcid"] + ".json")
        write_json(path, preflight)
        receipt["preflight_files_sha256"][path.name] = sources._hashes(path)["sha256"]
    write_json(root / "production/sources/collection-state.json", state)
    write_json(root / "production/sources/collection-receipt.json", receipt)
    write_json(root / "result.json", {"status": "partial"})
    usage = {"model_calls": 4, "reported_tokens": 12345}
    write_json(root / "production/usage.json", usage)
    return {"parent_root": str(root.resolve()), "selection": selection, "state": state,
        "receipt": receipt, "result": {"status": "partial"}, "production_usage": usage,
        "bindings": {p.relative_to(root).as_posix(): sources._hashes(p)["sha256"]
            for p in root.rglob("*") if p.is_file()}}


def verifier(monkeypatch, parents):
    def verify(path):
        obj = parents[str(Path(path).resolve())]
        for name, sha in obj["bindings"].items():
            if sources._hashes(Path(path) / name)["sha256"] != sha:
                raise ValueError("Parent binding differs")
        result = copy.deepcopy(obj)
        result["selection"] = sources.verify_trial_candidates(Path(path) / "candidate-manifest.json")
        return result
    monkeypatch.setattr(engine, "verify_completed_trial_parent", verify, raising=False)


def setup_parent(tmp_path, monkeypatch, *, rows=None):
    audit, benchmark = material(tmp_path, monkeypatch, rows=rows,
        development=["PMC100"], benchmark_docs=["PMC101"])
    base = sources.freeze_trial_candidates(audit, tmp_path / "base.json",
        benchmark_manifest=benchmark, max_documents=6)
    parent = parent_fixture(tmp_path / "parent", base, base["selected_train_pmcids"][:2])
    parents = {parent["parent_root"]: parent}
    verifier(monkeypatch, parents)
    return audit, benchmark, base, parent, parents


def freeze(audit, benchmark, output, parent, **kwargs):
    return sources.freeze_trial_candidates(audit, output, benchmark_manifest=benchmark,
        continue_from=Path(parent["parent_root"]), **kwargs)


def test_continuation_preserves_all_assignments_skips_failed_and_budget_blocked(tmp_path, monkeypatch):
    audit, benchmark, base, parent, _ = setup_parent(tmp_path, monkeypatch)
    before = copy.deepcopy(parent["bindings"])
    output = tmp_path / "new.json"
    new = freeze(audit, benchmark, output, parent, max_documents=6)
    assert new["version"] == sources.CONTINUATION_VERSION
    assert new["assignments"] == base["assignments"]
    assert new["ranking_policy"] == base["ranking_policy"]
    assert new["partition_ratios"] == base["partition_ratios"]
    assert new["selected_train_pmcids"][:4] == base["selected_train_pmcids"][2:]
    assert not set(base["selected_train_pmcids"][:2]) & set(new["selected_train_pmcids"])
    assert all(row["partition"] == "train" for row in new["assignments"]
        if row["pmcid"] in new["selected_train_pmcids"])
    assert new["counts"]["previously_considered_documents"] == 2
    assert new["continuation"]["prior_trials"][0]["http_budget"] == parent["receipt"]["http_budget"]
    assert new["continuation"]["prior_trials"][0]["production_usage"] == parent["production_usage"]
    assert new["model_calls"] == new["network_requests"] == new["images_downloaded"] == 0
    raw = output.read_bytes()
    assert sources.verify_trial_candidates(output) == new
    assert output.read_bytes() == raw
    assert all(sources._hashes(Path(parent["parent_root"]) / name)["sha256"] == sha
        for name, sha in before.items())


def test_original_doi_excludes_connected_index_group_and_future_original_alias(tmp_path, monkeypatch):
    rows = [candidate(f"PMC{i}", doi=f"10.1000/source{i}") for i in range(100, 145)]
    audit, benchmark, base, parent, parents = setup_parent(tmp_path, monkeypatch, rows=rows)
    considered = base["selected_train_pmcids"][:2]
    alias = base["selected_train_pmcids"][3]
    assignments = {row["pmcid"]: row for row in base["assignments"]}
    doi = next(key[4:] for key in assignments[alias]["document_keys"] if key.startswith("doi:"))
    # Add a previously observed original DOI that was absent from that source's index.
    path = Path(parent["parent_root"]) / "production/sources/preflights" / (considered[0] + ".json")
    write_json(path, {"pmcid": considered[0], "metadata": {"doi": doi}})
    parent["receipt"]["preflight_files_sha256"][path.name] = sources._hashes(path)["sha256"]
    write_json(Path(parent["parent_root"]) / "production/sources/collection-receipt.json", parent["receipt"])
    parent["bindings"] = {p.relative_to(Path(parent["parent_root"])).as_posix(): sources._hashes(p)["sha256"]
        for p in Path(parent["parent_root"]).rglob("*") if p.is_file()}
    new = freeze(audit, benchmark, tmp_path / "new.json", parent)
    assert alias in new["previous_trial_document_exclusions"]
    assert alias not in new["selected_train_pmcids"]
    fresh = new["selected_train_pmcids"][0]
    issue = sources.original_document_partition_issue({"pmcid": fresh, "metadata": {"doi": doi}}, new)
    assert issue["reason"] == "original_document_connects_previous_trial"


def test_second_generation_excludes_entire_prior_chain_without_repartition(tmp_path, monkeypatch):
    audit, benchmark, base, parent, parents = setup_parent(tmp_path, monkeypatch)
    first = freeze(audit, benchmark, tmp_path / "first.json", parent, max_documents=6)
    second_parent = parent_fixture(tmp_path / "parent2", first, first["selected_train_pmcids"][:3])
    parents[second_parent["parent_root"]] = second_parent
    new = freeze(audit, benchmark, tmp_path / "second.json", second_parent, max_documents=6)
    assert new["continuation"]["chain_depth"] == 2
    assert len(new["continuation"]["prior_trials"]) == 2
    assert new["counts"]["previously_considered_documents"] == 5
    assert new["assignments"] == base["assignments"]
    assert not set(new["selected_train_pmcids"]) & set(new["previous_trial_document_exclusions"])
    assert sources.verify_trial_candidates(tmp_path / "second.json") == new
    grandparent_output = Path(parent["parent_root"]) / "nested/new.json"
    with pytest.raises(ValueError, match="every immutable parent"):
        freeze(audit, benchmark, grandparent_output, second_parent)
    assert not grandparent_output.parent.exists()


@pytest.mark.parametrize("kind", ["parent_state", "parent_usage", "selection_assignments", "selection_exclusions"])
def test_tampered_parent_or_rehashed_continuation_cannot_be_accepted(tmp_path, monkeypatch, kind):
    audit, benchmark, base, parent, _ = setup_parent(tmp_path, monkeypatch)
    output = tmp_path / "new.json"
    freeze(audit, benchmark, output, parent)
    if kind.startswith("parent_"):
        name = "production/sources/collection-state.json" if kind == "parent_state" else "production/usage.json"
        path = Path(parent["parent_root"]) / name
        write_json(path, {"rewritten": True})
    else:
        obj = read_json(output)
        if kind == "selection_assignments": obj["assignments"][0]["partition"] = "train"
        else: obj["previous_trial_document_exclusions"] = []
        obj["selection_sha256"] = digest({key: value for key, value in obj.items() if key != "selection_sha256"})
        write_json(output, obj)
    with pytest.raises(ValueError): sources.verify_trial_candidates(output)


def test_seed_changes_and_parent_output_writes_are_rejected(tmp_path, monkeypatch):
    audit, benchmark, base, parent, _ = setup_parent(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="inherit"):
        freeze(audit, benchmark, tmp_path / "changed-seed.json", parent, seed=43)
    with pytest.raises(ValueError, match="immutable parent"):
        freeze(audit, benchmark, Path(parent["parent_root"]) / "new.json", parent)


def test_cycle_is_detected_before_reentering_parent_verifier(tmp_path, monkeypatch):
    audit, benchmark, base, parent, _ = setup_parent(tmp_path, monkeypatch)
    def recursive_verify(path):
        return freeze(audit, benchmark, tmp_path / "nested.json", parent)
    monkeypatch.setattr(engine, "verify_completed_trial_parent", recursive_verify)
    with pytest.raises(ValueError, match="cycle"):
        freeze(audit, benchmark, tmp_path / "new.json", parent)


def test_depth_limit_fails_closed_and_context_is_restored(tmp_path, monkeypatch):
    audit, benchmark, base, parent, _ = setup_parent(tmp_path, monkeypatch)
    token = continuation._PARENTS.set(tuple(f"/synthetic-parent-{n}" for n in range(continuation.MAX_CONTINUATION_DEPTH)))
    try:
        with pytest.raises(ValueError, match="depth"):
            freeze(audit, benchmark, tmp_path / "new.json", parent)
    finally:
        continuation._PARENTS.reset(token)
    assert freeze(audit, benchmark, tmp_path / "new.json", parent)["continuation"]["chain_depth"] == 1
