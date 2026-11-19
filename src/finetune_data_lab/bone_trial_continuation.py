"""A new bounded source window without changing frozen document partitions.

Continuation is a new acquisition run, not a refund or resumption of a parent's
budget. All previously considered documents, including failed requests, remain
excluded. The discovery index and original-source checks retain distinct roles.
"""
from __future__ import annotations

from collections import defaultdict
from contextvars import ContextVar
import copy
from pathlib import Path
import re

from .storage import digest, read_json

MAX_CONTINUATION_DEPTH = 8
_PARENTS: ContextVar[tuple[str, ...]] = ContextVar("bone_trial_continuation_parents", default=())


def _considered_keys(parent: dict, assignments: dict) -> tuple[list[str], set[str]]:
    """Recover keys from all considered requests and their original receipts."""
    from .bone_trial_sources import _bound_path, _hashes
    from .sources import canonical_document_keys

    state, receipt = parent["state"], parent["receipt"]
    documents = state.get("documents")
    if not isinstance(documents, list):
        raise ValueError("Parent acquisition lacks considered documents")
    considered = [row.get("pmcid") for row in documents]
    if (any(not isinstance(key, str) or not re.fullmatch(r"PMC[1-9][0-9]*", key)
            or key not in assignments for key in considered)
            or len(considered) != len(set(considered))
            or len(considered) != receipt.get("source_documents_considered")):
        raise ValueError("Parent considered document identities differ")
    keys = set()
    for pmcid in considered:
        keys.update(assignments[pmcid]["document_keys"])
        keys.update(canonical_document_keys(pmcid))
    parent_root = Path(parent["parent_root"])
    # The completed-parent verifier checks these receipts and original cached
    # responses. Recheck the exact file digest before reading original DOI keys.
    for name, sha in receipt.get("preflight_files_sha256", {}).items():
        path = _bound_path(parent_root, "production/sources/preflights/" + name)
        if _hashes(path)["sha256"] != sha:
            raise ValueError("Parent original preflight changed during selection")
        preflight = read_json(path)
        if preflight.get("pmcid") not in considered:
            raise ValueError("Parent preflight is outside considered documents")
        keys.update(canonical_document_keys(preflight.get("pmcid"),
            preflight.get("metadata", {}).get("doi"),
            *[row.get("text") for row in preflight.get("original_attribution", {}).get("dois", [])]))
    return considered, keys


def _exclude_connected(assignments: list[dict], keys: set[str], considered: set[str]) -> tuple[set[str], set[str]]:
    """Close original DOI connections over unchanged index document groups."""
    excluded = set(considered)
    groups = set()
    changed = True
    while changed:
        changed = False
        for row in assignments:
            if (row["pmcid"] in excluded or row["group_key"] in groups
                    or keys.intersection(row["document_keys"])):
                before = (len(excluded), len(groups), len(keys))
                excluded.add(row["pmcid"]); groups.add(row["group_key"])
                keys.update(row["document_keys"])
                changed |= before != (len(excluded), len(groups), len(keys))
    return excluded, keys


def freeze_continuation_candidates(audit_root: Path, output_path: Path, *, benchmark_manifest: Path,
                                   max_documents: int, seed: int, parent_trial_run: Path) -> dict:
    from .bone_trial import verify_completed_trial_parent
    from .bone_trial_sources import (CONTINUATION_VERSION, _source_index, _hashes, _publish, _RADIOLOGY)

    parent_path = Path(parent_trial_run)
    if parent_path.is_symlink():
        raise ValueError("Parent trial must not be a symlink")
    parent_root = parent_path.resolve(strict=True)
    stack = _PARENTS.get()
    if str(parent_root) in stack:
        raise ValueError("Trial continuation parent cycle detected")
    if len(stack) >= MAX_CONTINUATION_DEPTH:
        raise ValueError("Trial continuation chain exceeds depth limit")
    if Path(output_path).resolve().is_relative_to(parent_root):
        raise ValueError("Continuation output must be outside its immutable parent trial")
    token = _PARENTS.set((*stack, str(parent_root)))
    try:
        # This validates the parent's finished production, immutable acquisition,
        # complete budget journal, model usage and preceding selection chain.
        parent = verify_completed_trial_parent(parent_root)
        previous = parent["selection"]
        if parent.get("parent_root") != str(parent_root):
            raise ValueError("Completed parent identity differs")
        rows, _, binding = _source_index(audit_root)
        benchmark_path = Path(benchmark_manifest).resolve(strict=True)
        if (previous.get("source_binding") != binding
                or previous.get("benchmark_manifest") != str(benchmark_path)
                or previous.get("benchmark_manifest_sha256") != _hashes(benchmark_path)["sha256"]
                or previous.get("seed") != seed):
            raise ValueError("Continuation must inherit parent source, benchmark and seed")
        history = copy.deepcopy(previous.get("continuation", {}).get("prior_trials", []))
        if (not isinstance(history, list) or len(history) >= MAX_CONTINUATION_DEPTH
                or previous.get("continuation", {}).get("chain_depth", 0) != len(history)
                or any(row.get("parent_root") == str(parent_root) for row in history)):
            raise ValueError("Trial continuation ancestry or depth differs")
        if any(Path(output_path).resolve().is_relative_to(Path(row["parent_root"]).resolve(strict=True))
                for row in history):
            raise ValueError("Continuation output must be outside every immutable parent trial")
        by_id = {row["pmcid"]: row for row in previous["assignments"]}
        considered, original_keys = _considered_keys(parent, by_id)
        all_considered = set(considered)
        for ancestor in history:
            all_considered.update(ancestor["considered_pmcids"])
        keys = set(previous.get("previous_trial_global_document_keys", [])) | original_keys
        excluded, keys = _exclude_connected(previous["assignments"], keys, all_considered)
        by_document = defaultdict(list)
        for row in rows:
            by_document[row["document_id"]].append(row)
        eligible = [row for row in previous["assignments"] if row["partition"] == "train"
            and row["pmcid"] not in excluded and any(
                image["original_caption_row"].get("image_subtype") in _RADIOLOGY
                for case in by_document[row["pmcid"]] for image in case["images"])]
        eligible.sort(key=lambda row: (tuple(-int(v) for v in row["index_hint_priority"]),
            digest({"seed": seed, "selection": row["pmcid"]})))
        history.append({"parent_root": str(parent_root), "bindings": copy.deepcopy(parent["bindings"]),
            "selection_sha256": previous["selection_sha256"],
            "considered_pmcids": considered, "http_budget": copy.deepcopy(parent["receipt"]["http_budget"]),
            "production_usage": copy.deepcopy(parent["production_usage"]),
            "result_status": parent["result"]["status"]})
        payload = copy.deepcopy(previous)
        payload.pop("selection_sha256", None)
        payload.update(version=CONTINUATION_VERSION, max_documents=max_documents,
            selected_train_pmcids=[row["pmcid"] for row in eligible[:max_documents]],
            previous_trial_document_exclusions=sorted(excluded),
            previous_trial_global_document_keys=sorted(keys),
            continuation={"parent_trial_run": str(parent_root), "chain_depth": len(history),
                "prior_trials": history,
                "budget_policy": "New bounded run; prior acquisition and model use remain spent and separately disclosed."})
        payload["counts"].update(selected_train_documents=len(payload["selected_train_pmcids"]),
            previously_considered_documents=len(all_considered),
            excluded_connected_documents=len(excluded),
            remaining_train_documents_with_radiology=len(eligible))
        payload["selection_sha256"] = digest(payload)
        _publish(Path(output_path), payload)
        return payload
    finally:
        _PARENTS.reset(token)
