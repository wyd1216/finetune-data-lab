"""Initial-only v5 source interpretation with durable, replayable execution.

No legacy binding-repair response or admission decision is inherited. Recorded
responses remain AI interpretations; replay does not certify medical truth.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .ai import BudgetExceeded, ModelError
from .storage import digest, read_json, write_json

EXECUTION_VERSION = "source-cohort-execution-3"
SEMANTICS = "entity-attributes-1"
COMPONENT_FILES = ("case_cohort.py", "entity_cohort.py", "cohort_pipeline.py", "entity_cohort_pipeline.py")
EXECUTION_FIELDS = {"request", "state", "receipt", "error", "attempts", "execution_sha256"}
ATTEMPT_STATES = {"pending", "dispatched", "budget_consumed", "complete", "model_error", "interrupted"}


def entity_contract(policy, version):
    from . import case_cohort

    if policy != case_cohort.COHORT_POLICY_NAME:
        raise ValueError("Unknown cohort policy")
    base = Path(__file__).parent
    components = {name: hashlib.sha256((base / name).read_bytes()).hexdigest() for name in COMPONENT_FILES}
    return {"policy": policy, "version": version, "semantics": SEMANTICS,
            "execution_version": EXECUTION_VERSION,
            "schema_sha256": digest(case_cohort.cohort_schema(version).model_json_schema()),
            "prompt_sha256": digest(case_cohort.cohort_prompt(version)),
            "rules_sha256": case_cohort.COHORT_RULES_SHA256_BY_VERSION[version],
            "implementation_sha256": components["case_cohort.py"],
            "execution_sha256": components["cohort_pipeline.py"],
            "component_sha256": components, "repair_policy": "off", "max_repair_rounds": 0,
            "interruption_policy": "no_repurchase_after_unknown_or_consumed_dispatch"}


def validate_component_identities(contract):
    """Bind all recorded components while allowing frozen historical identities.

    As with v1-v4, these identities are provenance, not publisher signatures.
    Schema/prompt/rules and response-derived decisions are checked independently.
    """
    components = contract.get("component_sha256")
    if (not isinstance(components, dict) or set(components) != set(COMPONENT_FILES)
            or any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
                   for value in components.values())
            or contract.get("implementation_sha256") != components["case_cohort.py"]
            or contract.get("execution_sha256") != components["cohort_pipeline.py"]):
        raise ValueError("Invalid entity cohort component identities")


def entity_request(record, raw, contract, model):
    from .case_cohort import cohort_extraction_input

    try:
        public = cohort_extraction_input(record, raw, policy=contract["policy"], version=contract["version"])
    except ValueError as exc:
        if str(exc) != "cohort_text_limit_exceeded":
            raise
        public = None
    identity = public if public is not None else {
        "input_error": "cohort_text_limit_exceeded", "record_id": record.id,
        "case_linkage": record.metadata["case_linkage"]}
    return public, {"version": EXECUTION_VERSION, "contract": contract,
        "input_sha256": digest(identity), "source_xml_sha256": hashlib.sha256(raw).hexdigest(),
        "case_linkage_sha256": record.metadata["case_linkage"]["linkage_sha256"],
        "model_provenance": model}


def entity_call(public, contract):
    from .case_cohort import cohort_prompt, cohort_schema

    schema = cohort_schema(contract["version"])
    system = cohort_prompt(contract["version"])
    user = json.dumps(public, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    checksum = digest({"role": "cohort_extractor", "system": system, "user": user,
                       "schema": schema.model_json_schema(), "images": []})
    return system, user, schema, checksum


def materialize_entity(record, raw, public, request, attempts):
    """Recompute the current gate exclusively from exact source and raw response."""
    from .case_cohort import build_cohort_receipt

    if not isinstance(attempts, dict) or set(attempts) - {"initial"}:
        raise ValueError("entity_cohort_unauthorized_attempt")
    result = {"request": request, "state": "pending", "receipt": None, "error": None, "attempts": attempts}

    def finish(state, *, receipt=None, error=None):
        result.update(state=state, receipt=receipt, error=error)
        result["execution_sha256"] = digest(result)
        return result

    if public is None:
        if attempts:
            raise ValueError("entity_cohort_input_limit_has_attempt")
        return finish("failed", error="input_limit")
    attempt = attempts.get("initial")
    if attempt is None:
        return finish("pending")
    _, _, schema, request_sha = entity_call(public, request["contract"])
    if (not isinstance(attempt, dict) or set(attempt) != {"request_sha256", "state", "response"}
            or attempt.get("request_sha256") != request_sha or attempt.get("state") not in ATTEMPT_STATES):
        raise ValueError("entity_cohort_attempt_invalid")
    if attempt["state"] != "complete":
        if attempt["response"] is not None:
            raise ValueError("entity_cohort_incomplete_attempt_has_response")
        if attempt["state"] in {"pending", "dispatched", "budget_consumed"}:
            return finish("pending")
        return finish("failed", error="model_interrupted" if attempt["state"] == "interrupted" else "model_error")
    try:
        semantic = schema.model_validate(attempt["response"], strict=True)
        receipt = build_cohort_receipt(record, raw, policy=request["contract"]["policy"],
            extraction=semantic, model_provenance=request["model_provenance"], version=request["contract"]["version"])
    except ValueError as exc:
        # Preserve a stable validator category without serializing Pydantic's
        # full input dump or arbitrary source/model text into an error string.
        match = re.match(r"^((?:cohort|entity)_[a-z0-9_]{1,140})(?:$|[\s:])", str(exc))
        return finish("failed", error=match.group(1) if match else "invalid_extraction")
    return finish("evaluated", receipt=receipt)


def verify_entity_execution(record, raw, execution, *, contract=None, model_provenance=None):
    from .cohort_pipeline import validate_cohort_contract

    if (not isinstance(execution, dict) or set(execution) != EXECUTION_FIELDS
            or not isinstance(execution.get("request"), dict)):
        raise ValueError("entity_cohort_execution_structure_invalid")
    declared = execution["request"]
    contract = declared.get("contract") if contract is None else contract
    model = declared.get("model_provenance") if model_provenance is None else model_provenance
    validate_cohort_contract(contract)
    if contract["execution_version"] != EXECUTION_VERSION or contract.get("semantics") != SEMANTICS:
        raise ValueError("entity_cohort_execution_contract_mismatch")
    public, request = entity_request(record, raw, contract, model)
    if declared != request:
        raise ValueError("entity_cohort_execution_source_or_model_mismatch")
    expected = materialize_entity(record, raw, public, request, execution["attempts"])
    if digest(execution) != digest(expected):
        raise ValueError("entity_cohort_execution_recomputation_mismatch")


def assess_entity(record, settings, runner, root, raw, public, request):
    from .case_cohort import cohort_decision
    from .cohort_pipeline import _apply

    checkpoint = Path(root) / "cohort_progress" / f"{digest(record.id)}.json"
    if checkpoint.exists():
        saved = read_json(checkpoint)
        _apply(record, saved, request, raw, settings.cohort_policy)
        attempts = saved["attempts"]
    else:
        attempts = {}
        saved = materialize_entity(record, raw, public, request, attempts)

    def save():
        nonlocal saved
        saved = materialize_entity(record, raw, public, request, attempts)
        write_json(checkpoint, saved)
        _apply(record, saved, request, raw, settings.cohort_policy)

    # A hard kill can leave only the durable pre-dispatch marker. Its unknown
    # response cannot authorize a fresh purchase on resume.
    initial = attempts.get("initial")
    if initial is not None and initial["state"] == "dispatched":
        initial["state"] = "interrupted"
        save()
    if initial is not None and initial["state"] == "budget_consumed":
        raise BudgetExceeded("Entity cohort invocation consumed budget; repeat dispatch is forbidden")
    if saved["state"] == "pending":
        system, user, schema, checksum = entity_call(public, request["contract"])
        attempts["initial"] = {"request_sha256": checksum, "state": "dispatched", "response": None}
        save()
        before_calls = runner.stats.get("model_calls")
        try:
            response = runner.structured("cohort_extractor", system, user, schema)
            raw_response = response.model_dump(mode="json")
        except BudgetExceeded:
            after_calls = runner.stats.get("model_calls")
            unused = type(before_calls) is int and type(after_calls) is int and before_calls == after_calls
            attempts["initial"]["state"] = "pending" if unused else "budget_consumed"
            save()
            raise
        except ModelError:
            attempts["initial"]["state"] = "model_error"
        except BaseException:
            attempts["initial"]["state"] = "interrupted"
            save()
            raise
        else:
            attempts["initial"].update(state="complete", response=raw_response)
        save()
    save()
    return cohort_decision(saved["receipt"], settings.cohort_policy) if saved["state"] == "evaluated" else "failed"
