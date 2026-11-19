"""A bounded clinical trial from a frozen discovery index to original evidence.

Index hints select documents only. Original rights, case/figure links, phase,
source-cohort evidence, claim checks and both model judgments remain mandatory.
Reserved documents never enter production collection or generation.
"""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import re

from .bone_trial_sources import (freeze_trial_candidates, verify_trial_candidates,
    preflight_pmc_document, original_document_partition_issue)
from .clinical_trial_network import TrialFetcher
from .models import EvidenceRecord
from .network import DownloadLimit, FetchError
from .sources import _pmc_licensed_figures
from .storage import RunLock, digest, read_json, write_json

LEGACY_VERSION = "bone-clinical-observation-trial-1"
VERSION = "bone-clinical-observation-trial-2"
LEGACY_PORTABLE_COLLECTION_VERSION = "clinical-pmc-collection-1"
PORTABLE_COLLECTION_VERSION = "clinical-pmc-collection-2"
LEGACY_IMPLEMENTATION_FILES = ("bone_trial.py","bone_trial_sources.py","clinical_trial_network.py",
    "sources.py","case_evidence.py","case_phase.py","case_cohort.py","cohort_pipeline.py",
    "models.py","claim_quality.py","claim_pipeline.py","pipeline.py","export.py")
IMPLEMENTATION_FILES = (*LEGACY_IMPLEMENTATION_FILES, "entity_cohort.py", "entity_cohort_pipeline.py",
                        "bone_trial_continuation.py")
# Frozen implementation of the original completed v1 trial. It is accepted only
# when replaying that historical execution version; fresh requests use live v2
# component digests and can never acquire this identity by omitting an option.
LEGACY_IMPLEMENTATION_SHA256 = {
    "bone_trial.py": "466f66787c5f0474ecc58deb6dd0007fb465156f22e5772f35e714b32da14297",
    "bone_trial_sources.py": "b73bb57a02ddaac67ab66162a0113ffc28769f166feacc4f227b77aa86215579",
    "clinical_trial_network.py": "a1e99554ffb4897da0995fc310952404c20f5ba5c5a38a30e3777e42db6e0f99",
    "sources.py": "3407d9cc557de4a35ca11a56f6d1bdabc6569bca3052f8e2cd3f880962cefd90",
    "case_evidence.py": "0d70f5c8378ab32983ff187c992c9c2762ec56a278f2e3929663dc99d59d55c1",
    "case_phase.py": "ac614ba7afc644347d480fa246d5cfd44d3afdcab83a0411fb560da9ac2e6010",
    "case_cohort.py": "d9a282dbbfc5714237c00530fa87efaf474ee081900d8eac44ae2a3ea31b1617",
    "cohort_pipeline.py": "90c28b13172808e5b779072ddd20106b5704afcaaaec20e540d130c268e53435",
    "models.py": "7f034026b5eb9ac7d228bbaffca835461bdb13d3cff281e62d4bdb8eaeb73adc",
    "claim_quality.py": "367598e775643c93e62c2dda7e78a4344d588467fde32ab8767a3a108cc3d6e9",
    "claim_pipeline.py": "07080c5883ef97bb2769d11f57550ff2bd696fe246f6195d3aa71d7db7e5d490",
    "pipeline.py": "12ec707ec3c18f943dd83f6629f0b42813b51b3597d7a98872fe6ce652d21645",
    "export.py": "4c7f230889de3bd2cefac2bac6b6d8dfaffc8cc6fde388fc24959aa29fa78599",
}


def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _implementation():
    base=Path(__file__).parent
    return {name:_sha(base/name) for name in IMPLEMENTATION_FILES}


def _validate_implementation(version, implementation):
    names = LEGACY_IMPLEMENTATION_FILES if version == LEGACY_VERSION else IMPLEMENTATION_FILES
    if (version not in {LEGACY_VERSION, VERSION} or not isinstance(implementation, dict)
            or set(implementation) != set(names)
            or any(not isinstance(v, str) or not re.fullmatch(r"[a-f0-9]{64}", v) for v in implementation.values())
            or version == LEGACY_VERSION and implementation != LEGACY_IMPLEMENTATION_SHA256):
        raise ValueError("Trial execution implementation identity differs")


def _collection_request(task,settings,selection,*,version=VERSION,implementation=None):
    implementation = _implementation() if implementation is None else implementation
    _validate_implementation(version, implementation)
    return {"version":version,"task":task.model_dump(mode="json"),"settings":settings.model_dump(mode="json"),
        "selection_sha256":selection["selection_sha256"],"implementation_sha256":implementation,
        "http_limit":120,"max_download_bytes":settings.sources.max_download_bytes}


def _checkpoint(path,state):
    state["checkpoint_sha256"]=digest({k:v for k,v in state.items() if k!="checkpoint_sha256"})
    write_json(path,state)


def _validate_progress(state,request,selection):
    if (state.get("checkpoint_sha256")!=digest({k:v for k,v in state.items() if k!="checkpoint_sha256"})
            or state.get("request_sha256")!=digest(request)):
        raise ValueError("Trial acquisition checkpoint checksum differs")
    cursor=state.get("next_document")
    selected=selection["selected_train_pmcids"]
    if (type(cursor) is not int or not 0<=cursor<=len(selected) or len(state["documents"])!=cursor
            or [row["pmcid"] for row in state["documents"]]!=selected[:cursor]
            or any(row["partition"]!="train" for row in state["documents"])):
        raise ValueError("Trial acquisition cursor is not the completed selected prefix")
    counts=Counter(r["metadata"]["pmcid"] for r in state["records"])
    expected={row["pmcid"]:row["collected_records"] for row in state["documents"] if row.get("collected_records")}
    if dict(counts)!=expected or len({r["id"] for r in state["records"]})!=len(state["records"]):
        raise ValueError("Trial acquisition records disagree with their document outcomes")


def _source_files(records, root):
    files={}
    root=Path(root).resolve()
    for record in records:
        paths=[Path(image.path) for image in record.images]
        paths.extend(Path(p["original_path"]) for p in record.metadata.get("image_provenance",[]))
        paths.append(root/"documents"/(record.metadata["case_linkage"]["xml_sha256"]+".xml"))
        for path in paths:
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
                raise ValueError("Trial source asset is missing or outside its acquisition")
            files[path.relative_to(root).as_posix()]=_sha(path)
        for image in record.images:
            if files[Path(image.path).relative_to(root).as_posix()]!=image.sha256:
                raise ValueError("Trial image differs from its original checksum")
        for item in record.metadata.get("image_provenance",[]):
            if files[Path(item["original_path"]).relative_to(root).as_posix()]!=item["original_sha256"]:
                raise ValueError("Trial original image differs from its source checksum")
        xml=root/"documents"/(record.metadata["case_linkage"]["xml_sha256"]+".xml")
        if files[xml.relative_to(root).as_posix()]!=record.metadata["case_linkage"]["xml_sha256"]:
            raise ValueError("Trial JATS differs from its original checksum")
    return dict(sorted(files.items()))


def _replay_original_records(records,task,settings,root,selection,fetcher):
    if not fetcher.offline: raise ValueError("Original trial replay requires a read-only HTTP cache")
    for record in records:
        pmcid=record.metadata["pmcid"]
        saved=read_json(root/"preflights"/(pmcid+".json"))
        original=preflight_pmc_document(pmcid,fetcher,allowed_licenses=settings.sources.allowed_licenses,output_root=root)
        if original!=saved or original["status"]!="preflight_passed" or original_document_partition_issue(original,selection):
            raise ValueError("Trial record no longer matches its original preflight and partition")
        rows=_pmc_licensed_figures(pmcid,original["prefix"],original["metadata"],task,settings,root,fetcher,[])
        for row in rows: row.split="train"
        if [row.model_dump(mode="json") for row in rows]!=[record.model_dump(mode="json")]:
            raise ValueError("Trial record differs from independently replayed original XML and HTTP images")


def verify_trial_collection(task,settings,root,selection,records=None,issues=None):
    root=Path(root)
    receipt=read_json(root/"collection-receipt.json")
    if receipt.get("receipt_sha256")!=digest({k:v for k,v in receipt.items() if k!="receipt_sha256"}):
        raise ValueError("Trial source collection receipt checksum differs")
    version = receipt.get("version")
    if (receipt["request"]!=_collection_request(task,settings,selection,version=version,
            implementation=receipt["request"].get("implementation_sha256"))
            or receipt["request"].get("version") != version):
        raise ValueError("Trial source collection inputs changed")
    state=read_json(root/"collection-state.json")
    _validate_progress(state,receipt["request"],selection)
    if digest(state)!=receipt["state_sha256"]:
        raise ValueError("Trial source collection state differs")
    stop=state.get("stop_reason")
    if (read_json(root/"collection-invocation.json") != receipt["request"]
            or stop != receipt.get("stop_reason")
            or receipt.get("source_documents_considered") != len(state["documents"])
            or receipt.get("collected_records") != len(state["records"])
            or stop == "selected_document_pool_exhausted" and state["next_document"] != len(selection["selected_train_pmcids"])
            or stop == "source_record_limit_reached" and len(state["records"]) != settings.sources.max_records
            or stop == "source_http_or_download_limit_reached" and (
                not state["documents"] or state["documents"][-1].get("reasons") != [{"reason":"source_budget_exhausted"}])
            or stop not in {"selected_document_pool_exhausted","source_record_limit_reached","source_http_or_download_limit_reached"}):
        raise ValueError("Trial acquisition lacks a coherent terminal state")
    actual=[EvidenceRecord.model_validate(r,strict=True) for r in state["records"]]
    if records is not None and [r.model_dump(mode="json") for r in records]!=state["records"]:
        raise ValueError("Pipeline records differ from original trial collection")
    if issues is not None and issues!=state["issues"]:
        raise ValueError("Pipeline source issues differ from trial collection")
    if _source_files(actual,root)!=receipt["source_files_sha256"]:
        raise ValueError("Trial original source files changed")
    for name,sha in receipt["preflight_files_sha256"].items():
        if (not re.fullmatch(r"PMC[1-9][0-9]*\.json",name)
                or _sha(root/"preflights"/name)!=sha):
            raise ValueError("Trial original preflight receipt changed")
    with TrialFetcher(root/"http",max_bytes=settings.sources.max_download_bytes,retries=min(settings.retries,1),offline=True) as fetcher:
        if fetcher.stats!=receipt["http_budget"]:
            raise ValueError("Trial HTTP budget changed after collection")
        for entry in fetcher.state["cache"].values():
            fetcher.get(entry["url"],max_bytes=max(1,entry["bytes"]))
        # Rejected originals can carry identities used by later-batch exclusion
        # just as accepted originals do. Replay every completed preflight from
        # its original response cache, not only the ultimately collected cases.
        for name in receipt["preflight_files_sha256"]:
            saved=read_json(root/"preflights"/name)
            if "original_xml_path" in saved:
                xml=root/"documents"/(saved["original_xml_sha256"]+".xml")
                if (xml.is_symlink() or xml.parent.is_symlink() or not xml.is_file()
                        or saved["original_xml_path"] != str(xml.resolve())
                        or _sha(xml) != saved["original_xml_sha256"]):
                    raise ValueError("Trial preflight original XML is missing or differs")
            # Avoid the writer branch even for rejected sources: verification
            # must never reconstruct a deleted original inside its parent.
            replay=preflight_pmc_document(name.removesuffix(".json"),fetcher,
                allowed_licenses=settings.sources.allowed_licenses)
            if replay!={key:value for key,value in saved.items() if key!="original_xml_path"}:
                raise ValueError("Trial preflight differs from its original cached evidence")
        _replay_original_records(actual,task,settings,root,selection,fetcher)
    allowed=set(selection["selected_train_pmcids"])
    if any(r.metadata.get("pmcid") not in allowed or r.split!="train" or r.patient_id is not None for r in actual):
        raise ValueError("Trial collection escaped frozen document partition or invented a patient")
    return receipt


def portable_trial_receipt(receipt,records):
    """Public, path-free acquisition identity; raw configuration stays in the run."""
    from .collection_state import source_identity
    source=receipt["request"]["settings"]["sources"]
    version = (LEGACY_PORTABLE_COLLECTION_VERSION if receipt.get("version") == LEGACY_VERSION
               else PORTABLE_COLLECTION_VERSION)
    result={"version":version,"raw_receipt_sha256":receipt["receipt_sha256"],
        "request_sha256":digest(receipt["request"]),"state_sha256":receipt["state_sha256"],
        "selection_sha256":receipt["request"]["selection_sha256"],
        "implementation_sha256":receipt["request"]["implementation_sha256"],
        "stop_reason":receipt["stop_reason"],"source_documents_considered":receipt["source_documents_considered"],
        "collected_records":receipt["collected_records"],"http_budget":receipt["http_budget"],
        "download_budget_overrun_bytes":max(0,receipt["http_budget"]["accounted_bytes"]-source["max_download_bytes"]),
        "limits":{key:source[key] for key in ("max_candidates","max_records","max_download_bytes")},
        "raw_source_identities":[source_identity(r) for r in records],
        "partition":"train","patient_identity":"unknown_not_inferred",
        "medical_ground_truth_validated":False,"holdout_documents_acquired":0}
    result["receipt_sha256"]=digest(result)
    return result


def validate_portable_trial_receipt(receipt,records,metadata):
    from .collection_state import source_identity, _verify_source_identity
    if (receipt.get("version") not in {LEGACY_PORTABLE_COLLECTION_VERSION, PORTABLE_COLLECTION_VERSION}
            or receipt.get("receipt_sha256")!=digest({k:v for k,v in receipt.items() if k!="receipt_sha256"})
            or metadata.get("qa_contract")!="image-claims-2"):
        raise ValueError("Clinical trial portable acquisition contract differs")
    expected_fields={"version","raw_receipt_sha256","request_sha256","state_sha256","selection_sha256",
        "implementation_sha256","stop_reason","source_documents_considered","collected_records","http_budget",
        "limits","raw_source_identities","partition","patient_identity","medical_ground_truth_validated","download_budget_overrun_bytes",
        "holdout_documents_acquired","receipt_sha256"}
    implementation=receipt.get("implementation_sha256")
    if (set(receipt)!=expected_fields or not isinstance(implementation,dict)
            or set(implementation)!=set(LEGACY_IMPLEMENTATION_FILES if receipt["version"] == LEGACY_PORTABLE_COLLECTION_VERSION
                                        else IMPLEMENTATION_FILES)
            or any(not isinstance(v,str) or not re.fullmatch(r"[a-f0-9]{64}",v) for v in implementation.values())):
        raise ValueError("Clinical trial portable implementation identity differs")
    if implementation!=metadata.get("input_provenance",{}).get("trial_implementation_sha256"):
        raise ValueError("Trial acquisition and production implementation identities differ")
    for key in ("receipt_sha256","raw_receipt_sha256","request_sha256","state_sha256","selection_sha256"):
        if not isinstance(receipt.get(key),str) or not re.fullmatch(r"[a-f0-9]{64}",receipt[key]):
            raise ValueError("Invalid portable trial acquisition digest")
    if (receipt["selection_sha256"]!=metadata.get("input_provenance",{}).get("selection_sha256")
            or receipt["partition"]!="train" or receipt["patient_identity"]!="unknown_not_inferred"
            or receipt["medical_ground_truth_validated"] is not False or receipt["holdout_documents_acquired"]!=0
            or receipt["stop_reason"] not in {"selected_document_pool_exhausted","source_record_limit_reached",
                                                "source_http_or_download_limit_reached"}):
        raise ValueError("Invalid clinical trial acquisition scope")
    limits=receipt["limits"]; budget=receipt["http_budget"]
    budget_fields={"http_attempts","received_bytes","unknown_transfer_charge","accounted_bytes",
                   "cache_entries","max_http_attempts","max_download_bytes"}
    if set(budget)!=budget_fields:
        raise ValueError("Unexpected portable trial HTTP budget fields")
    if (set(limits)!={"max_candidates","max_records","max_download_bytes"}
            or any(type(v) is not int or v<=0 for v in limits.values())
            or limits["max_candidates"]>60 or limits["max_records"]>20 or limits["max_download_bytes"]>150_000_000
            or any(type(budget.get(k)) is not int or budget[k]<0 for k in
                   ("http_attempts","received_bytes","unknown_transfer_charge","accounted_bytes","cache_entries"))
            or budget["max_http_attempts"]!=120 or budget["http_attempts"]>120
            or budget["max_download_bytes"]!=limits["max_download_bytes"]
            or budget["accounted_bytes"]!=budget["received_bytes"]+budget["unknown_transfer_charge"]
            or budget["cache_entries"]>budget["http_attempts"]):
        raise ValueError("Clinical trial acquisition budget differs")
    overrun=max(0,budget["accounted_bytes"]-limits["max_download_bytes"])
    if (type(receipt["download_budget_overrun_bytes"]) is not int or receipt["download_budget_overrun_bytes"]!=overrun
            or overrun and receipt["stop_reason"]!="source_http_or_download_limit_reached"):
        raise ValueError("Trial transport overrun must be preserved and explicitly budget-stopped")
    count=receipt["collected_records"]; considered=receipt["source_documents_considered"]
    identities=receipt["raw_source_identities"]
    if (type(count) is not int or not 0<=count<=limits["max_records"]
            or type(considered) is not int or not count<=considered<=limits["max_candidates"]
            or len(identities)!=count or metadata.get("pipeline_metrics",{}).get("raw_records")!=count):
        raise ValueError("Clinical trial acquisition counts differ")
    for row in identities: _verify_source_identity(row)
    roster={row["record_id"]:row for row in identities}
    if (len(roster)!=count or len({row["source_id"] for row in identities})!=count
            or any(roster.get(r.id)!=source_identity(r) or r.split!="train" or r.patient_id is not None for r in records)):
        raise ValueError("Delivered source differs from clinical trial acquisition")


class TrialCollector:
    def __init__(self,selection_path,*,transport=None):
        self.selection_path=Path(selection_path)
        self.transport=transport

    def verify_receipt(self,task,settings,root,records,issues):
        selection=verify_trial_candidates(self.selection_path,benchmark_manifest=Path(settings.benchmark_manifest))
        receipt=verify_trial_collection(task,settings,root,selection,records,issues)
        return portable_trial_receipt(receipt,records)

    def __call__(self,task,settings,root):
        selection=verify_trial_candidates(self.selection_path,benchmark_manifest=Path(settings.benchmark_manifest))
        root=Path(root).resolve()
        request=_collection_request(task,settings,selection)
        with RunLock(root):
            invocation=root/"collection-invocation.json"
            if invocation.exists():
                if read_json(invocation)!=request: raise ValueError("Trial acquisition cannot change inputs on resume")
            else:
                if any(p.name!=".run.lock" for p in root.iterdir()):
                    raise ValueError("Fresh trial acquisition must be empty")
                write_json(invocation,request)
            if (root/"collection-receipt.json").exists():
                verify_trial_collection(task,settings,root,selection)
                state=read_json(root/"collection-state.json")
                return [EvidenceRecord.model_validate(r,strict=True) for r in state["records"]],state["issues"]
            path=root/"collection-state.json"
            if path.exists():
                state=read_json(path)
                _validate_progress(state,request,selection)
            else:
                state={"request_sha256":digest(request),"next_document":0,
                    "records":[],"issues":[],"documents":[],"stop_reason":"selected_document_pool_exhausted"}
                _checkpoint(path,state)
            records=[EvidenceRecord.model_validate(r,strict=True) for r in state["records"]]
            _source_files(records,root)
            with TrialFetcher(root/"http",max_bytes=settings.sources.max_download_bytes,
                              retries=min(settings.retries,1),transport=self.transport) as fetcher:
                if records:
                    with TrialFetcher(root/"http",max_bytes=settings.sources.max_download_bytes,
                                      retries=min(settings.retries,1),offline=True) as verifier:
                        _replay_original_records(records,task,settings,root,selection,verifier)
                for index,pmcid in enumerate(selection["selected_train_pmcids"]):
                    if index<state["next_document"]: continue
                    if len(records)>=settings.sources.max_records:
                        state["stop_reason"]="source_record_limit_reached"; break
                    outcome={"pmcid":pmcid,"partition":"train","clinical_supervision_validated":False}
                    try:
                        preflight=preflight_pmc_document(pmcid,fetcher,allowed_licenses=settings.sources.allowed_licenses,output_root=root)
                        write_json(root/"preflights"/(pmcid+".json"),preflight)
                        outcome["preflight_status"]=preflight["status"]
                        if preflight["status"]!="preflight_passed":
                            outcome["reasons"]=preflight["reasons"]
                        else:
                            partition_issue=original_document_partition_issue(preflight,selection)
                            if partition_issue:
                                outcome["reasons"]=[partition_issue]
                            else:
                                found=_pmc_licensed_figures(pmcid,preflight["prefix"],preflight["metadata"],task,settings,
                                                           root,fetcher,state["issues"])
                                if len(found)>1: raise ValueError("Supported single-case document produced multiple case groups")
                                for record in found:
                                    if record.metadata["case_linkage"]["xml_sha256"]!=preflight["original_xml_sha256"]:
                                        raise ValueError("Trial source changed between preflight and original collection")
                                    if record.patient_id is not None: raise ValueError("Unverified trial patient identity")
                                    record.split="train"
                                    records.append(record)
                                outcome["collected_records"]=len(found)
                    except DownloadLimit:
                        state["stop_reason"]="source_http_or_download_limit_reached"
                        outcome["reasons"]=[{"reason":"source_budget_exhausted"}]
                        state["documents"].append(outcome)
                        state["next_document"]=index+1
                        break
                    except (FetchError,ValueError,KeyError,TypeError) as exc:
                        outcome["reasons"]=[{"reason":"original_source_rejected","detail":str(exc)}]
                    state["documents"].append(outcome)
                    state["records"]=[r.model_dump(mode="json") for r in records]
                    state["next_document"]=index+1
                    _checkpoint(path,state)
                state["records"]=[r.model_dump(mode="json") for r in records]
                _checkpoint(path,state)
                receipt={"version":VERSION,"request":request,"state_sha256":digest(state),
                    "stop_reason":state["stop_reason"],"source_documents_considered":len(state["documents"]),
                    "collected_records":len(records),"source_files_sha256":_source_files(records,root),
                    "preflight_files_sha256":{p.name:_sha(p) for p in sorted((root/"preflights").glob('*.json'))},
                    "http_budget":fetcher.stats,"partition":"train","patient_identity":"unknown_not_inferred",
                    "medical_ground_truth_validated":False,"holdout_documents_acquired":0,
                    "preflight_status_counts":dict(Counter(d.get("preflight_status","failed") for d in state["documents"]))}
                receipt["receipt_sha256"]=digest(receipt)
                write_json(root/"collection-receipt.json",receipt)
                return records,state["issues"]


def _verify_parent_codex_usage(production, settings, published):
    """Recompute billable totals without constructing a runner or editing caches."""
    if published.get("backend") == "fixture":
        if (production / "codex_usage.json").exists():
            raise ValueError("Fixture trial cannot conceal a Codex usage ledger")
        return
    if published.get("backend") != "codex":
        raise ValueError("Unsupported completed clinical-trial inference backend")
    ledger = read_json(production / "codex_usage.json")
    attempts = ledger.get("attempts")
    if (ledger.get("backend") != "codex" or not isinstance(attempts, list)
            or type(ledger.get("model_calls")) is not int or ledger["model_calls"] != len(attempts)
            or ledger["model_calls"] > settings.max_model_calls):
        raise ValueError("Parent trial model-call ledger differs")
    total, inputs, outputs = 0, 0, 0
    for attempt in attempts:
        if (not isinstance(attempt, dict) or attempt.get("accounted") is not True
                or attempt.get("status") not in {"complete", "failed", "timeout", "interrupted", "interrupted_unknown_usage"}
                or attempt.get("role") not in {"planner", "cohort_extractor", "generator", "evidence_judge", "visual_judge", "judge"}
                or type(attempt.get("attempt")) is not int or not 0 <= attempt["attempt"] <= settings.retries
                or not isinstance(attempt.get("request"), str) or not re.fullmatch(r"[a-f0-9]{64}", attempt["request"])):
            raise ValueError("Parent trial has an unfinished or invalid model invocation")
        if attempt.get("usage_known") is True:
            usage = attempt.get("usage")
            if not isinstance(usage, list) or not usage:
                raise ValueError("Parent trial reported usage is missing")
            for row in usage:
                if (not isinstance(row, dict) or any(type(row.get(key)) is not int or row[key] < 0
                                                    for key in ("input_tokens", "output_tokens"))):
                    raise ValueError("Parent trial reported tokens are invalid")
                inputs += row["input_tokens"]; outputs += row["output_tokens"]
                total += row["input_tokens"] + row["output_tokens"]
        elif (attempt.get("usage_known") is False
                and attempt.get("conservative_token_charge") == settings.codex_unknown_usage_tokens):
            total += settings.codex_unknown_usage_tokens
        else:
            raise ValueError("Parent trial unknown usage charge differs")
        if attempt["status"] == "complete":
            path = production / "agent_cache" / (attempt["request"] + ".json")
            if path.is_symlink() or not path.is_file() or not isinstance(read_json(path), dict):
                raise ValueError("Parent trial completed model cache is missing")
    if (type(ledger.get("total_tokens")) is not int or total != ledger["total_tokens"]
            or type(ledger.get("cache_hits")) is not int or ledger["cache_hits"] < 0
            or any(published.get(key) != ledger.get(key) for key in ("backend", "model_calls", "total_tokens", "cache_hits", "cost_usd"))
            or published.get("input_tokens") != inputs or published.get("output_tokens") != outputs):
        raise ValueError("Parent trial model usage differs from its delivery")


def verify_completed_trial_parent(parent_run):
    """Read-only verification of a terminal source trial and its complete inputs.

    The parent is a previous bounded batch, not a budget source for this batch.
    All consumed source/model usage is returned separately for cumulative
    reporting. No constructor for an inference runner or writable HTTP cache is
    used. File hashes establish reproducibility, not publisher signatures.
    """
    import fcntl
    import json
    from .export import verify_export
    from .models import Settings, TaskSpec

    supplied = Path(parent_run)
    if supplied.is_symlink():
        raise ValueError("Completed parent trial must not be a symlink")
    parent = supplied.resolve(strict=True)
    lock = parent / ".run.lock"
    if not parent.is_dir() or lock.is_symlink() or not lock.is_file():
        raise ValueError("Completed parent trial requires its existing run lock")
    with lock.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Parent trial is in use by another process") from None
        try:
            before = {}
            for path in sorted(parent.rglob("*")):
                if path.is_symlink():
                    raise ValueError("Completed parent trial contains a symlink")
                if path.is_file() and path.name != ".run.lock":
                    before[path.relative_to(parent).as_posix()] = _sha(path)
            selection = verify_trial_candidates(parent / "candidate-manifest.json")
            invocation = read_json(parent / "trial-invocation.json")
            if (invocation.get("fingerprint") != digest({k:v for k,v in invocation.items() if k != "fingerprint"})
                    or invocation.get("selection_sha256") != selection["selection_sha256"]):
                raise ValueError("Parent trial invocation or frozen selection differs")
            _validate_implementation(invocation.get("version"), invocation.get("implementation_sha256"))
            settings = Settings.model_validate_json(json.dumps(invocation["settings"]), strict=True)
            if settings.model_dump(mode="json") != invocation["settings"]:
                raise ValueError("Parent trial settings do not round-trip under their recorded contract")
            production = parent / "production"
            task = TaskSpec.model_validate(read_json(production / "task.json"), strict=True)
            effective = task.model_dump(mode="json")
            pipeline_invocation = read_json(production / "invocation.json")
            if (pipeline_invocation.get("fingerprint") != digest({k:v for k,v in pipeline_invocation.items() if k != "fingerprint"})
                    or pipeline_invocation.get("settings") != invocation["settings"]
                    or pipeline_invocation.get("description") != invocation.get("description")
                    or task.description != invocation.get("description") or task.domain.lower() != "medical"
                    or task.target_count != 10 or task.population != "human" or task.language != "Chinese"
                    or any(getattr(task, key, None) != value for key,value in pipeline_invocation.get("overrides", {}).items())
                    or "fixed_task" in pipeline_invocation and pipeline_invocation["fixed_task"] != effective):
                raise ValueError("Parent effective task or production invocation differs")
            provenance = pipeline_invocation.get("input_provenance", {})
            if (provenance.get("selection_sha256") != selection["selection_sha256"]
                    or provenance.get("trial_implementation_sha256") != invocation["implementation_sha256"]
                    or provenance.get("heldout_documents_not_used_for_production") is not True):
                raise ValueError("Parent production and source-selection bindings differ")
            checkpoint = read_json(production / "collected.json")
            if (set(checkpoint) != {"records", "sha256"}
                    or checkpoint["sha256"] != digest(checkpoint["records"])):
                raise ValueError("Parent original collected-record checkpoint differs")
            records = [EvidenceRecord.model_validate(row, strict=True) for row in checkpoint["records"]]
            issues = read_json(production / "source_issues.json")
            receipt = verify_trial_collection(task,settings,production / "sources",selection,records,issues)
            if (receipt["request"]["implementation_sha256"] != invocation["implementation_sha256"]
                    or receipt["version"] != invocation["version"]):
                raise ValueError("Parent acquisition and trial execution versions differ")
            verification = verify_export(production / "dataset")
            metadata = read_json(production / "dataset/report.json")["metadata"]
            published = metadata.get("model_usage", {})
            if (metadata.get("config_fingerprint") != pipeline_invocation["fingerprint"]
                    or metadata.get("task") != effective or metadata.get("input_provenance") != provenance
                    or metadata.get("collection_receipt") != portable_trial_receipt(receipt,records)):
                raise ValueError("Parent delivery disagrees with original acquisition and effective task")
            _verify_parent_codex_usage(production,settings,published)
            events_path = production / "inference_events.jsonl"
            events_raw = events_path.read_bytes()
            if events_raw and not events_raw.endswith(b"\n"):
                raise ValueError("Parent inference journal has an unfinished tail")
            events = [json.loads(line) for line in events_raw.splitlines() if line]
            if any(not isinstance(event, dict) for event in events):
                raise ValueError("Parent inference journal is invalid")
            product = read_json(production / "result.json")
            if (product.get("status") not in {"partial", "complete"} or product.get("status") != verification["status"]
                    or product.get("verification") != verification or product.get("model_usage") != published
                    or product.get("accepted_count") != metadata.get("accepted_count")
                    or product.get("target_count") != 10 or product.get("stop_reason") != metadata.get("stop_reason")
                    or product.get("dataset") != str(production / "dataset")):
                raise ValueError("Parent production is not a coherent completed delivery")
            result = read_json(parent / "result.json")
            overrun = max(0,receipt["http_budget"]["accounted_bytes"] - settings.sources.max_download_bytes)
            if (result.get("trial_result_sha256") != digest({k:v for k,v in result.items() if k != "trial_result_sha256"})
                    or result.get("version") != invocation["version"] or result.get("production_result") != product
                    or result.get("source_receipt") != receipt or result.get("selection_sha256") != selection["selection_sha256"]
                    or result.get("status") != ("partial" if overrun else product["status"])
                    or result.get("download_budget_overrun_bytes") != overrun
                    or result.get("training_started") is not False or result.get("clinical_test_set_ready") is not False):
                raise ValueError("Parent trial result disagrees with its completed production")
            after = {p.relative_to(parent).as_posix():_sha(p) for p in sorted(parent.rglob("*"))
                     if p.is_file() and p.name != ".run.lock"}
            if after != before:
                raise ValueError("Completed parent trial changed during read-only verification")
            return {"selection":selection,"receipt":receipt,
                    "state":read_json(production / "sources/collection-state.json"),
                    "bindings":before,"production_usage":published,"parent_root":str(parent),
                    "task":effective,"settings":invocation["settings"],"invocation":invocation,"result":result}
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run_bone_trial(audit_root,description,settings,root,*,resume=False,runner=None,transport=None,continue_from=None):
    if (settings.qa_contract!="image-claims-2" or settings.cohort_policy=="off"
            or settings.max_model_calls>60 or settings.max_total_tokens>1_500_000
            or settings.retries>1 or settings.sources.max_candidates>60 or settings.sources.max_records>20
            or settings.sources.max_download_bytes>150_000_000 or not settings.benchmark_manifest
            or runner is None and settings.backend!="codex"):
        raise ValueError("Clinical trial requires the explicit new recipe, cohort/benchmark gates and bounded budgets")
    root=Path(root).resolve(); audit_root=Path(audit_root).resolve(strict=True)
    if root==audit_root or root.is_relative_to(audit_root) or audit_root.is_relative_to(root):
        raise ValueError("Trial must be separate from immutable source audit")
    if root.exists() and any(root.iterdir()) and not (root/"trial-invocation.json").exists():
        raise ValueError("Fresh clinical trial output must be empty")
    verified_parent = None
    if continue_from is not None:
        parent_root=Path(continue_from).resolve(strict=True)
        if root==parent_root or root.is_relative_to(parent_root) or parent_root.is_relative_to(root):
            raise ValueError("Continued trial must be isolated from its immutable parent")
        verified_parent=verify_completed_trial_parent(parent_root)
        ancestors=[Path(row["parent_root"]) for row in verified_parent["selection"].get("continuation",{}).get("prior_trials",[])]
        if any(root==path or root.is_relative_to(path) or path.is_relative_to(root) for path in ancestors):
            raise ValueError("Continued trial must be isolated from all immutable ancestors")
        if description != verified_parent["task"]["description"]:
            raise ValueError("Continued trial must retain the complete parent task description")
    with RunLock(root):
        selection=freeze_trial_candidates(audit_root,root/"candidate-manifest.json",benchmark_manifest=Path(settings.benchmark_manifest),
            max_documents=settings.sources.max_candidates,seed=settings.seed,continue_from=continue_from)
        request={"version":VERSION,"description":description,"settings":settings.model_dump(mode="json"),
            "selection_sha256":selection["selection_sha256"],"implementation_sha256":_implementation()}
        request["fingerprint"]=digest(request)
        invocation=root/"trial-invocation.json"
        if invocation.exists():
            if not resume or read_json(invocation)!=request: raise ValueError("Clinical trial resume requires identical inputs")
        else: write_json(invocation,request)
        production=root/"production"
        # Validate acquisition before the pipeline's completed-result fast path.
        if (production/"sources/collection-receipt.json").exists():
            from .models import TaskSpec
            task=TaskSpec.model_validate(read_json(production/"task.json"))
            verify_trial_collection(task,settings,production/"sources",selection)
        from .pipeline import build
        fixed_task = None
        if continue_from is not None:
            from .models import TaskSpec
            fixed_task = TaskSpec.model_validate(verified_parent["task"], strict=True)
        provenance={"mode":"indexed_original_pmc_trial","selection_sha256":selection["selection_sha256"],
            "audit_manifest_sha256":selection["source_binding"]["audit_manifest_sha256"],
            "trial_implementation_sha256":request["implementation_sha256"],
            "index_role":"discovery_hints_only_not_medical_truth_or_image_permission",
            "heldout_documents_not_used_for_production":True}
        if continue_from is not None:
            provenance.update(continuation=selection["continuation"],
                previous_trial_document_exclusions=selection["previous_trial_document_exclusions"],
                task_planning="complete_parent_taskspec_reused_without_model_call",
                previous_accepted_samples_reused=False, previous_model_responses_reused=False,
                budget_scope="new_bounded_batch_with_prior_usage_disclosed_separately")
        result=build(description,settings,production,resume=resume,runner=runner,
            overrides={"target_count":10,"language":"Chinese","population":"human",
                       "modality":"radiograph, CT, MRI"},
            validation_mode="fixture" if runner is not None and runner.stats.get("backend")=="fixture" else "live",
            collector=TrialCollector(root/"candidate-manifest.json",transport=transport),
            input_provenance=provenance,fixed_task=fixed_task)
        source_receipt=read_json(production/"sources/collection-receipt.json")
        overrun=max(0,source_receipt["http_budget"]["accounted_bytes"]-settings.sources.max_download_bytes)
        summary={"version":VERSION,"status":"partial" if overrun else result["status"],"production_result":result,
            "source_receipt":source_receipt,"download_budget_overrun_bytes":overrun,
            "selection_sha256":selection["selection_sha256"],"clinical_test_set_ready":False,
            "independent_medical_validation":"not_established","training_started":False}
        if continue_from is not None:
            prior=selection["continuation"]["prior_trials"]
            summary["continuation_usage"]={
                "scope":"This new bounded batch plus its prior source-trial chain; excludes unrelated refinement/development runs",
                "prior_trial_count":len(prior),
                "prior_http_attempts":sum(p["http_budget"]["http_attempts"] for p in prior),
                "prior_accounted_download_bytes":sum(p["http_budget"]["accounted_bytes"] for p in prior),
                "prior_model_calls":sum(p["production_usage"].get("model_calls",0) for p in prior),
                "prior_reported_tokens":sum(p["production_usage"].get("total_tokens",0) for p in prior),
                "new_http_attempts":source_receipt["http_budget"]["http_attempts"],
                "new_accounted_download_bytes":source_receipt["http_budget"]["accounted_bytes"],
                "new_model_calls":result["model_usage"].get("model_calls",0),
                "new_reported_tokens":result["model_usage"].get("total_tokens",0),
                "previous_budget_refunded":False,"previous_accepted_samples_reused":False}
        summary["trial_result_sha256"]=digest(summary)
        path=root/"result.json"
        if path.exists() and read_json(path)!=summary: raise ValueError("Completed trial summary changed")
        if not path.exists(): write_json(path,summary)
        return summary
