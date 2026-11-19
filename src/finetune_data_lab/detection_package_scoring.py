"""Score structured detection answers against a verified schema-7 package."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def score_detection_package(package: Path, predictions: Path, output: Path) -> dict:
    from .detection_metrics import parse_json, score_predictions
    from .export import verify_export
    from .source_detection import contract, parse_detection_answer

    package = Path(package).resolve(strict=True)
    predictions = Path(predictions).resolve(strict=True)
    output = Path(output)
    if output.is_symlink():
        raise ValueError("Detection score output must not be a symlink")
    output = output.resolve()
    if output == predictions or output.is_relative_to(package):
        raise ValueError("Write detection scores outside the frozen package and prediction input")
    if output.exists():
        raise FileExistsError("Detection score report exists; choose a new path")
    verification = verify_export(package)
    if verification.get("schema_version") != 7:
        raise ValueError("Structured detection package scoring requires schema 7")
    references = []
    for line in (package / "accepted.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        sample = parse_json(line)
        target = parse_detection_answer(sample["qa"]["answer"])
        row = {"id": sample["id"], "target_scope": contract()["label_scope"],
               "reference_state": sample["supervision"]["reference_state"],
               "reference_evidence": sample["supervision"],
               "provenance": {"evidence_id": sample["evidence_id"], "split": sample["split"]}}
        if target["state"] == "localized":
            row["reference_bbox"] = target["bbox"]
        references.append(row)
    if predictions.stat().st_size > 64_000_000:
        raise ValueError("Detection predictions exceed the bounded local file size")
    raw = predictions.read_bytes()
    if len(raw) > 64_000_000:
        raise ValueError("Detection predictions exceed the bounded local file size")
    converted, protocol_errors = [], []
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = parse_json(line.decode("utf-8"))
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError("Detection prediction requires a nonempty id")
        identity = row["id"]
        if (row.get("state") == "error" and set(row) <= {"id", "state", "error_reason"}
                and isinstance(row.get("error_reason", "execution error"), str)):
            converted.append({"id": identity, "state": "error",
                              "error_reason": row.get("error_reason", "execution error")})
            continue
        if set(row) == {"id", "answer"} and isinstance(row["answer"], str) and not row["answer"].strip():
            converted.append({"id": identity, "state": "localized", "answer": ""})
            continue
        try:
            if set(row) != {"id", "answer"}:
                raise ValueError("Prediction requires exactly id and structured answer, or an explicit execution error")
            parsed = parse_detection_answer(row["answer"], allow_abstain=True, require_canonical=False)
        except ValueError as error:
            # Do not feed a rejected legacy array back into the box scorer:
            # otherwise an invalid schema-7 answer could become a valid box.
            converted.append({"id": identity, "state": "invalid_protocol"})
            protocol_errors.append({"id": identity, "reason": str(error)})
            continue
        value = {"id": identity, "state": parsed["state"]}
        if parsed["state"] == "localized":
            value["answer"] = json.dumps(parsed["bbox"], separators=(",", ":"))
        converted.append(value)
    report = {
        "schema_version": 1, "purpose": "verified_source_detection_package_scoring",
        "reference_package_manifest_sha256": hashlib.sha256((package / "manifest.json").read_bytes()).hexdigest(),
        "prediction_file_sha256": hashlib.sha256(raw).hexdigest(),
        "source_provenance_rederived": True, "reference_truth_medically_verified": False,
        "metrics": score_predictions(references, converted), "protocol_errors": protocol_errors,
        "model_calls": 0, "network_requests": 0,
        "independent_medical_validation": "not_established", "training_utility": "not_evaluated",
        "interpretation": "Agreement with original source-defined targets; abstention is not absence; reference replay is not model performance",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return report
