"""Source-relative claim regression, never a clinical or visual truth benchmark.

References are literal original caption sentences. A small, closed transformation
negates their one explicit display verb. Preparation and verification recompute
every candidate from original XML; models cannot supply the reference labels.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import time

from .ai import BudgetExceeded, ModelError
from .case_evidence import verify_case_linkage
from .case_phase import build_phase_receipt, eligible_image_indices, verify_phase_receipt
from .claim_pipeline import (CLAIM_PROMPT_VERSION, EVIDENCE_JUDGE, VISUAL_JUDGE,
                             claim_judge_inputs)
from .claim_quality import (ClaimJudgment, ClaimQA, ProposedQA, resolve_proposal,
                            validate_claim_judgment, validate_claim_qa)
from .inference import public_model_provenance
from .export import _image_provenance
from .models import EvidenceRecord, Settings, TaskSpec
from .quality import inspect_image
from .storage import RunLock, append_event, digest, read_events, read_json, write_json

VERSION = "caption-claim-regression-1"
EVALUATION_VERSION = "production-claim-judges-1"
PHASE_POLICY = "exclude_explicit_non_diagnostic"
# Only finite display verbs. No arbitrary laterality edits or absent-label negatives.
NEGATIONS = {"shows": "does not show", "show": "do not show",
             "demonstrates": "does not demonstrate", "demonstrate": "do not demonstrate",
             "showed": "did not show", "demonstrated": "did not demonstrate"}
VERB = re.compile(r"\b(?:" + "|".join(NEGATIONS) + r")\b", re.I)
# Conservative language scope, not a diagnostic terminology classifier. Any
# admitted sentence remains source-relative only, even if this list misses a term.
UNSUPPORTED = re.compile(r"\b(?:no|not|without|may|might|could|suggest\w*|suspect\w*|"
    r"can|cannot|will|would|should|shall|must|do|does|did|to|if|unless|whether|"
    r"that|which|who|whose|when|where|although|because|while|likely|unlikely|"
    r"expected|indeterminate|uncertain\w*|potential\w*|"
    r"possib\w*|probab\w*|consistent|diagnos\w*|biopsy|histolog\w*|patholog\w*|"
    r"osteosarcoma|chondrosarcoma|carcinoma|metasta\w*|tumou?r|malignan\w*|benign)\b", re.I)
LIMITATIONS = [
    "Source-relative caption entailment only; original captions can be wrong",
    "No independent visual or clinical truth; their accuracy denominators are zero",
    "One finite-verb negation family; no laterality, diagnostic-subtype or arbitrary image-swap labels",
    "English literal-caption controls do not validate Chinese free-form production answers",
    "Composite caption sentences are not evidence of sub-fact or atomic-claim accuracy",
    "Development regression, not a blind holdout or downstream training-benefit measurement",
    "Image selection preserves source indices; unknown phase remains unknown",
]


def _rules():
    return {"version": VERSION, "negations": NEGATIONS, "verb": VERB.pattern,
            "unsupported": UNSUPPORTED.pattern, "phase_policy": PHASE_POLICY,
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def caption_statement(caption: str):
    """Select the first eligible original sentence; never invent missing wording."""
    for sentence in re.split(r"(?<=[.!?])\s+", caption):
        verbs = list(VERB.finditer(sentence))
        if len(verbs) != 1 or UNSUPPORTED.search(sentence):
            continue
        verb = verbs[0]
        # An explicit subject and object are required. Negated/conditional and
        # multiple-verb constructions are outside this bounded grammar.
        if not sentence[:verb.start()].strip() or not sentence[verb.end():].strip(" ."):
            continue
        negative = sentence[:verb.start()] + NEGATIONS[verb.group().lower()] + sentence[verb.end():]
        return sentence, negative
    return None


def derive_cases(records: list[EvidenceRecord]):
    cases, skipped = [], []
    for record in sorted(records, key=lambda item: item.id):
        verify_case_linkage(record)
        receipt = record.metadata["case_phase"]
        verify_phase_receipt(record, receipt)
        eligible = set(eligible_image_indices(record, receipt, policy=PHASE_POLICY))
        linkage = record.metadata["case_linkage"]
        choices = []
        for figure in linkage["figures"]:
            indices = [b["image_index"] for b in linkage["image_bindings"]
                       if b["figure_id"] == figure["figure_id"]]
            # A figure with multiple files requires a separate reference rule.
            statement = caption_statement(figure["caption"])
            if len(indices) != 1 or not set(indices).issubset(eligible) or statement is None:
                continue
            choices.append((figure, indices[0], statement))
        xr = next((x for x in choices if x[0]["modality"] == "XR"), None)
        cross = next((x for x in choices if x[0]["modality"] in {"CT", "MRI"}), None)
        if xr is None or cross is None:
            skipped.append({"evidence_id": record.id, "reason": "no_supported_xr_and_cross_modal_sentence_pair"})
            continue
        selected = sorted([xr, cross], key=lambda x: x[1])
        modality_text = " and ".join(x[0]["modality"] for x in selected)
        proposal = ProposedQA.model_validate({
            "question": f"Describe the visible observations on the {modality_text} images separately.",
            "labels": ["source_caption_regression"],
            "claims": [{"id": f"c{i + 1}", "text": statement[0], "image_indices": [index],
                "evidence": [{"figure_id": figure["figure_id"], "quote": statement[0]}]}
                for i, (figure, index, statement) in enumerate(selected)]})
        base = resolve_proposal(record, proposal)
        for target, (_, _, statement) in enumerate(selected):
            reference_id = digest([VERSION, record.id, base.claims[target].model_dump()])[:24]
            for supported in (True, False):
                qa = base.model_copy(deep=True)
                if not supported:
                    qa.claims[target].text = statement[1]
                    qa.answer = "\n".join(c.text for c in qa.claims)
                issue = validate_claim_qa(record, qa)
                if issue:
                    raise ValueError(issue)
                cases.append({"id": digest([reference_id, supported])[:24],
                    "reference_id": reference_id, "evidence_id": record.id,
                    "target_claim_id": qa.claims[target].id, "qa": qa.model_dump(mode="json"),
                    "expected_source_supported": supported, "reference_quote": statement[0],
                    "transformation": "original_sentence" if supported else "finite_verb_negation",
                    "visual_truth": None, "clinical_truth": None})
    return cases, skipped


def _contained(root: Path, name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("Unsafe benchmark file path")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("Benchmark path escapes preparation")
    return result


def _put(source: Path, destination: Path, sha: str):
    if hashlib.sha256(source.read_bytes()).hexdigest() != sha:
        raise ValueError("Source checksum mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != sha:
            raise ValueError("Existing preparation file changed")
    else:
        shutil.copyfile(source, destination)


def _reference_originals(record):
    originals = _image_provenance(record)
    if not originals or any(item["conversion"] != "none" for item in originals):
        raise ValueError("Caption reference requires ordered unchanged PNG/JPEG originals")
    return originals


def prepare_claim_benchmark(records: list[EvidenceRecord], xml_paths: dict[str, Path],
                            output: Path, task: TaskSpec, *, provenance: dict) -> dict:
    """Offline preparation. XML paths are keyed by evidence ID; all files copied.

    The caller records original acquisition receipts in provenance. This verifier
    checks supplied bytes and exact XML spans, not publisher authenticity or a
    complete historical training-overlap audit.
    """
    if not records or len({r.id for r in records}) != len(records):
        raise ValueError("Require nonempty distinct reference records")
    if task.language.casefold() not in {"english", "en"}:
        raise ValueError("Literal English caption regression requires English task language")
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new empty preparation directory")
    output.mkdir(parents=True, exist_ok=True)
    portable, identities, documents = [], {}, []
    for original in sorted(records, key=lambda r: r.id):
        record = original.model_copy(deep=True)
        linkage = record.metadata["case_linkage"]
        raw_path = Path(xml_paths[record.id])
        verify_case_linkage(record, raw_path.read_bytes())
        _reference_originals(record)
        record.metadata["case_phase"] = build_phase_receipt(record)
        xml_name = f"source/{linkage['xml_sha256']}.xml"
        _put(raw_path, output / xml_name, linkage["xml_sha256"])
        for item in record.images:
            info = inspect_image(Path(item.path), item.sha256)
            name = f"images/{item.sha256}{Path(item.path).suffix.lower()}"
            _put(Path(item.path), output / name, item.sha256)
            item.path = name
            identities[item.sha256] = {"image_name": name, "sha256": item.sha256,
                                       "pixel_sha256": info["pixel_sha256"]}
        # Keep originals portable, including original image files if converted.
        for item in record.metadata.get("image_provenance", []):
            path = Path(item["original_path"])
            name = f"source/{item['original_sha256']}{path.suffix.lower()}"
            _put(path, output / name, item["original_sha256"])
            item["original_path"] = name
        record.split = None  # Evaluation-only, no production training assignment.
        portable.append({"record": record.model_dump(mode="json"), "xml_path": xml_name})
        documents.append({"source": "pmc", "source_id": linkage["pmcid"]})
    rows = [EvidenceRecord.model_validate(item["record"], strict=True) for item in portable]
    cases, skipped = derive_cases(rows)
    if not cases:
        raise ValueError("No caption sentence pairs meet the fixed reference grammar")
    manifest = {"version": VERSION, "purpose": "evaluation_only",
        "images": sorted(identities.values(), key=lambda x: x["sha256"]),
        "source_documents_version": "source-documents-1",
        "source_documents": sorted({r["source_id"]: r for r in documents}.values(), key=lambda r: r["source_id"])}
    report = {"version": VERSION, "status": "prepared", "scope": "development_source_relative_regression",
        "rules": _rules(), "task": task.model_dump(mode="json"), "provenance": provenance,
        "records_digest": digest(portable), "cases_digest": digest(cases),
        "manifest_digest": digest(manifest), "source_documents": len(manifest["source_documents"]),
        "candidate_cases": len(cases), "reference_claims": len(cases) // 2,
        "skipped": skipped, "limitations": LIMITATIONS}
    for name, value in (("records.json", portable), ("cases.json", cases),
                         ("identity_manifest.json", manifest), ("preparation.json", report)):
        write_json(output / name, value)
    verify_claim_benchmark(output)
    return report


def verify_claim_benchmark(root: Path) -> dict:
    root = Path(root).resolve()
    report = read_json(root / "preparation.json")
    portable = read_json(root / "records.json")
    cases = read_json(root / "cases.json")
    manifest = read_json(root / "identity_manifest.json")
    if (report["version"] != VERSION or report["rules"] != _rules()
            or digest(portable) != report["records_digest"] or digest(cases) != report["cases_digest"]
            or digest(manifest) != report["manifest_digest"]):
        raise ValueError("Claim reference preparation integrity/version mismatch")
    records, identities, documents = [], {}, {}
    for item in portable:
        record = EvidenceRecord.model_validate(item["record"], strict=True)
        if record.split is not None:
            raise ValueError("Reference record has production split")
        verify_case_linkage(record, _contained(root, item["xml_path"]).read_bytes())
        _reference_originals(record)
        for image in record.images:
            info = inspect_image(_contained(root, image.path), image.sha256)
            identities[image.sha256] = {"image_name": image.path, "sha256": image.sha256,
                                      "pixel_sha256": info["pixel_sha256"]}
        for original in record.metadata.get("image_provenance", []):
            if hashlib.sha256(_contained(root, original["original_path"]).read_bytes()).hexdigest() != original["original_sha256"]:
                raise ValueError("Reference original image checksum mismatch")
        pmcid = record.metadata["case_linkage"]["pmcid"]
        documents[pmcid] = {"source": "pmc", "source_id": pmcid}
        records.append(record)
    expected_manifest = {"version": VERSION, "purpose": "evaluation_only",
        "images": sorted(identities.values(), key=lambda x: x["sha256"]),
        "source_documents_version": "source-documents-1",
        "source_documents": sorted(documents.values(), key=lambda r: r["source_id"])}
    regenerated, skipped = derive_cases(records)
    if (manifest != expected_manifest or cases != regenerated or report["skipped"] != skipped
            or report["candidate_cases"] != len(cases) or report["reference_claims"] != len(cases) // 2
            or report["source_documents"] != len(documents) or report["limitations"] != LIMITATIONS
            or report["scope"] != "development_source_relative_regression" or report["status"] != "prepared"):
        raise ValueError("Reference cases/labels do not reproduce from original evidence")
    task = TaskSpec.model_validate(report["task"], strict=True)
    if task.language.casefold() not in {"english", "en"}:
        raise ValueError("Reference task language mismatch")
    return report


def _metrics(cases, events):
    by_id = {case["id"]: case for case in cases}
    measured = [e for e in events if e["role"] == "evidence_judge"]
    positives = [e for e in measured if by_id[e["case_id"]]["expected_source_supported"]]
    negatives = [e for e in measured if not by_id[e["case_id"]]["expected_source_supported"]]
    fr = sum(not e["target_supported"] for e in positives)
    fa = sum(e["target_supported"] for e in negatives)
    return {"target_candidates": len(cases), "measured_candidates": len(measured),
        "missing_candidates": len(cases) - len(measured),
        "positives": len(positives), "negatives": len(negatives),
        "false_rejections": fr, "false_acceptances": fa,
        "false_rejection_rate": fr / len(positives) if positives else None,
        "false_acceptance_rate": fa / len(negatives) if negatives else None,
        "score_field": "target ClaimVerdict.evidence_supported only; not full QA acceptance"}


def evaluate_claim_benchmark(prepared: Path, run_dir: Path, settings: Settings, *,
                             max_cases: int = 4, runner=None) -> dict:
    from .pipeline import make_runner

    if max_cases < 2 or max_cases % 2:
        raise ValueError("max_cases must be a positive even count >= 2")
    prepared, run_dir = Path(prepared).resolve(), Path(run_dir).resolve()
    if run_dir == prepared or run_dir.is_relative_to(prepared) or prepared.is_relative_to(run_dir):
        raise ValueError("Preparation and evaluation directories must be separate")
    preparation = verify_claim_benchmark(prepared)
    cases = read_json(prepared / "cases.json")[:max_cases]
    records = {row["record"]["id"]: EvidenceRecord.model_validate(row["record"], strict=True)
               for row in read_json(prepared / "records.json")}
    for record in records.values():
        for image in record.images:
            image.path = str(_contained(prepared, image.path))
    task = TaskSpec.model_validate(preparation["task"], strict=True)
    contract = {"version": EVALUATION_VERSION, "prompt_version": CLAIM_PROMPT_VERSION,
        "prompts_sha256": digest([EVIDENCE_JUDGE, VISUAL_JUDGE]),
        "schema_sha256": digest(ClaimJudgment.model_json_schema()), "rules": _rules(),
        "payload_implementation_sha256": hashlib.sha256(Path(__file__).with_name("claim_pipeline.py").read_bytes()).hexdigest()}
    request = {"preparation_sha256": digest(preparation), "contract": contract,
               "settings": settings.model_dump(mode="json"), "max_cases": max_cases,
               "selected_case_ids": [c["id"] for c in cases]}
    with RunLock(run_dir):
        invocation = run_dir / "invocation.json"
        if invocation.exists() and read_json(invocation) != request:
            raise ValueError("Claim benchmark resume requires identical inputs and contract")
        events = read_events(run_dir / "evaluations.jsonl")
        if events and not invocation.exists():
            raise ValueError("Orphan benchmark events")
        allowed = {(c["id"], role) for c in cases for role in ("evidence_judge", "visual_judge")}
        done = set()
        for event in events:
            key = (event["case_id"], event["role"])
            if key not in allowed or key in done or event["contract_sha256"] != digest(contract):
                raise ValueError("Invalid benchmark event history")
            case = next(c for c in cases if c["id"] == event["case_id"])
            qa = ClaimQA.model_validate(case["qa"], strict=True)
            judgment = ClaimJudgment.model_validate(event["judgment"], strict=True)
            verdict = next((c for c in judgment.claims if c.claim_id == case["target_claim_id"]), None)
            if validate_claim_judgment(qa, judgment) or verdict is None or event["target_supported"] is not verdict.evidence_supported:
                raise ValueError("Invalid benchmark judgment history")
            done.add(key)
        write_json(invocation, request)
        owned = runner is None
        runner = runner or make_runner(settings, run_dir)
        identity = {"model_provenance": public_model_provenance(settings, runner),
                    "validation_mode": "live" if owned else "fixture"}
        identity_path = run_dir / "model_provenance.json"
        stop_reason = None
        started = time.monotonic()
        try:
            if identity_path.exists():
                if read_json(identity_path) != identity:
                    raise ValueError("Benchmark model/runner identity changed")
            elif events or runner.stats.get("model_calls", 0):
                raise ValueError("Benchmark model provenance missing")
            else:
                write_json(identity_path, identity)
            for case in cases:
                record, qa = records[case["evidence_id"]], ClaimQA.model_validate(case["qa"], strict=True)
                text_input, visual_input = claim_judge_inputs(record, qa, task)
                for role, prompt, payload, images in (
                    ("evidence_judge", EVIDENCE_JUDGE, text_input, None),
                    ("visual_judge", VISUAL_JUDGE, visual_input, [record.images[i] for i in qa.image_indices])):
                    if (case["id"], role) in done:
                        continue
                    before, call_start = dict(runner.stats), time.monotonic()
                    judgment = runner.structured(role, prompt, json.dumps(payload, ensure_ascii=False),
                                                 ClaimJudgment, images=images)
                    if validate_claim_judgment(qa, judgment):
                        raise ModelError("Incomplete claim judgment coverage")
                    target = next(c for c in judgment.claims if c.claim_id == case["target_claim_id"])
                    event = {"case_id": case["id"], "role": role, "contract_sha256": digest(contract),
                        "judgment": judgment.model_dump(mode="json"), "target_supported": target.evidence_supported,
                        "elapsed_seconds": time.monotonic() - call_start,
                        "usage_before": before, "usage_after": dict(runner.stats)}
                    append_event(run_dir / "evaluations.jsonl", event)
                    events.append(event)
                    done.add((case["id"], role))
        except (BudgetExceeded, ModelError) as exc:
            stop_reason = type(exc).__name__
        finally:
            if owned:
                runner.close()
        report = {"status": "complete" if len(cases) == max_cases and len(done) == len(allowed) else "partial",
            **identity, "version": VERSION, "contract": contract, "target_cases": max_cases,
            "selected_cases": len(cases), "source_groups": len({records[c["evidence_id"]].group_id for c in cases}),
            "source_relative_metrics": _metrics(cases, events),
            "independent_visual_accuracy": {"status": "not_measured", "reference_denominator": 0},
            "clinical_accuracy": {"status": "not_measured", "reference_denominator": 0},
            "visual_decisions_recorded": sum(e["role"] == "visual_judge" for e in events),
            "stop_reason": stop_reason, "model_usage": dict(runner.stats),
            "elapsed_seconds_this_invocation": time.monotonic() - started, "limitations": LIMITATIONS + [
                "Missing model decisions are unmeasured, never counted as correct rejection",
                "Visual judge sees candidate answers; answer-blind comparison is not measured here",
                "Repeated positive QA can reuse cache; target-claim counts are not independent patients"]}
        write_json(run_dir / "report.json", report)
        return report
