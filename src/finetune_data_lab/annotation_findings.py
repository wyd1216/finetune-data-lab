"""Bounded, paired ChestX-Det pilot for annotation-derived English findings."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from . import chestxdet as source
from . import findings_facts as language
from .ai import BudgetExceeded, ModelError
from .case_diagnosis import make_adapters
from .codex_backend import CodexRunner
from .localization_export import _registration
from .models import Settings
from .quality import inspect_image
from .storage import RunLock, digest, read_json, write_json

VERSION = "annotation-findings-chestxdet-1"
BENCHMARK = Path("../datasets/benchmarks/identity-union-v8.json")
TOKEN_LIMIT = 2_000_000
WORKERS = 3


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _jsonl(rows):
    return "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)


def _identities(manifest):
    if manifest.get("purpose") != "evaluation_only":
        raise ValueError("Expected an evaluation-only identity manifest")
    hashes = {r["sha256"] for k in ("images", "raw_images", "undecodable_images") for r in manifest.get(k, [])}
    return hashes, {r["pixel_sha256"] for r in manifest["images"]}


def candidates(metadata, images, benchmark):
    for filename, pin in source.PINS.items():
        source.checked_bytes(metadata / filename, pin)
    selected, subset = source.select(read_json(metadata / source.TRAIN))
    heldout = {row["file_name"] for row in read_json(metadata / source.TEST)}
    entries = source.directory(metadata)
    blocked_bytes, blocked_pixels = _identities(benchmark)
    infos = {}
    for row in selected:
        name = row["file_name"]
        path = images / name
        source.verify_member(path.read_bytes(), entries[f"train/{name}"][0])
        info = inspect_image(path)
        with Image.open(path) as image:
            if info["format"] != "PNG" or image.getexif().get(274, 1) != 1:
                raise ValueError("Source PNG orientation cannot be bound to annotation coordinates")
        infos[name] = info
    multiplicity = Counter(info["pixel_sha256"] for info in infos.values())
    records = []
    for row in selected:
        name = row["file_name"]
        info = infos[name]
        reason = None
        if name in heldout or info["sha256"] in blocked_bytes or info["pixel_sha256"] in blocked_pixels:
            reason = "heldout_or_benchmark_identity"
        elif multiplicity[info["pixel_sha256"]] != 1:
            reason = "duplicate_selected_pixels"
        views = {}
        for condition in language.CONDITIONS:
            if reason:
                views[condition] = {"status": "isolated", "reason": reason}
                continue
            try:
                evidence = source.derive(row, info["width"], info["height"], condition)
            except ValueError as exc:
                views[condition] = {"status": "isolated", "reason": str(exc)}
                continue
            response = language.template(evidence["facts"])
            qc = language.assess(response, evidence["facts"])
            if not qc["accepted"]:
                raise ValueError("Template fails its own source-relative check")
            views[condition] = {**evidence, "status": "accepted", "template": response, "qc": qc}
        records.append({"image": name, "image_identity": info, "source_record_sha256": digest(row),
                        "annotations": len(row["syms"]), "comparison_selected": name in subset, "views": views})
    return records


def _tasks(records):
    for record in records:
        if record["comparison_selected"]:
            for condition, view in record["views"].items():
                yield record["image"], condition, view


def _request(view):
    return json.dumps(language.model_input(view["facts"]), sort_keys=True, separators=(",", ":"))


def _observation(root, job, *, sqlite_ledger=None, max_model_calls: int = 1):
    name, condition, view = job
    task = {"image": name, "condition": condition}
    if view["status"] != "accepted":
        return {**task, "status": "ineligible", "reason": view["reason"]}
    folder = root / "model" / name / condition
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "observation.json"
    request = _request(view)
    fingerprint = digest([VERSION, language.SYSTEM, request, language.FindingsResponse.model_json_schema()])
    if result_path.exists():
        saved = read_json(result_path)
        if saved["input_sha256"] != fingerprint or (saved["image"], saved["condition"]) != (name, condition):
            raise ValueError("Saved observation belongs to a different model input")
        return saved
    settings = Settings(backend="codex", retries=0, max_model_calls=max_model_calls, max_total_tokens=TOKEN_LIMIT)
    runner = CodexRunner(settings, folder, sqlite_ledger=sqlite_ledger)
    result = {**task, "input_sha256": fingerprint, "backend": "codex", "cli_version": runner.version,
              "model": settings.codex_generator_model or "Codex default (unresolved)"}
    try:
        response = runner.structured("generator", language.SYSTEM, request, language.FindingsResponse)
        result["response"] = response.model_dump()
        result["qc"] = language.assess(result["response"], view["facts"])
        result["status"] = "accepted" if result["qc"]["accepted"] else "quarantined"
    except (BudgetExceeded, ModelError) as exc:
        result.update(status="error", reason=str(exc))
    finally:
        runner.close()
    if sqlite_ledger is not None:
        ledger_snapshot = dict(runner.ledger)
        ledger_snapshot.pop("global_ledger_summary", None)
        result["usage"] = ledger_snapshot
        result["global_ledger_summary"] = sqlite_ledger.summary()
    else:
        result["usage"] = read_json(folder / "codex_usage.json")
    write_json(result_path, result)
    return result


def compare(root, records, *, sqlite_ledger=None):
    jobs = list(_tasks(records))
    shared_call_cap = max(1, len(jobs)) if sqlite_ledger is not None else 1
    results = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for start in range(0, len(jobs), WORKERS):
            if sqlite_ledger is not None:
                consumed = sqlite_ledger.summary()["total_tokens"]
            else:
                consumed = sum(read_json(p)["total_tokens"] for p in (root / "model").glob("*/*/codex_usage.json"))
            batch = jobs[start:start + WORKERS]
            ready = []
            for job in batch:
                name, condition, view = job
                if sqlite_ledger is not None:
                    slot_dir = (root / "model" / name / condition).resolve()
                    used = any(
                        r["request_id"].startswith(f"codex:{slot_dir}:")
                        for r in sqlite_ledger.list_reservations()
                    )
                else:
                    used = (root / "model" / name / condition / "codex_usage.json").exists()
                if consumed < TOKEN_LIMIT or used or view["status"] != "accepted":
                    ready.append(job)
                else:
                    results.append({"image": name, "condition": condition, "status": "budget_missing"})
            results.extend(pool.map(
                lambda job: _observation(root, job, sqlite_ledger=sqlite_ledger, max_model_calls=shared_call_cap),
                ready,
            ))
    order = {(n, c): i for i, (n, c, _) in enumerate(jobs)}
    return sorted(results, key=lambda r: order[r["image"], r["condition"]])


def _verify_attempt(item, view):
    usage = item["usage"]
    attempts = usage.get("attempts", [])
    if item.get("backend") != "codex" or usage.get("backend") != "codex" or len(attempts) != 1:
        raise ValueError("Model backend or attempt count mismatch")
    attempt = attempts[0]
    schema = language.FindingsResponse.model_json_schema()
    key = digest({"version": item["cli_version"], "role": "generator", "system": language.SYSTEM,
                  "user": _request(view), "schema": schema, "images": [], "model": None, "adapter": 1})
    if (attempt["request"] != key or attempt["attempt"] != 0 or attempt["role"] != "generator"
            or usage["model_calls"] != 1 or usage["total_tokens"] < 0):
        raise ValueError("Attempt is not bound to this condition and exact fact-only prompt")
    if attempt["status"] == "startup_failed":
        # The backend reserved the attempt but never started the process.
        if item["status"] != "error" or usage["total_tokens"] != 0 or attempt.get("usage"):
            raise ValueError("Invalid startup failure receipt")
        return
    if not attempt.get("accounted"):
        raise ValueError("Model attempt has no token accounting")
    charged = (sum(entry["input_tokens"] + entry["output_tokens"] for entry in attempt["usage"])
               if attempt["usage_known"] else attempt["conservative_token_charge"])
    if charged != usage["total_tokens"]:
        raise ValueError("Codex token accounting differs")
    if item["status"] != "error" and attempt["status"] != "complete":
        raise ValueError("Returned response has no completed attempt")


def _verify_run_logs(root, observations):
    slots = {root / "model" / item["image"] / item["condition"] / "codex_usage.json"
             for item in observations if "usage" in item}
    if set((root / "model").glob("*/*/codex_usage.json")) != slots:
        raise ValueError("Unaccounted or missing model slot ledger")
    for item in observations:
        if "usage" not in item:
            continue
        folder = root / "model" / item["image"] / item["condition"]
        if item != read_json(folder / "observation.json") or item["usage"] != read_json(folder / "codex_usage.json"):
            raise ValueError("Comparison differs from the original run receipt")
        if "response" in item:
            key = item["usage"]["attempts"][0]["request"]
            if item["response"] != read_json(folder / "agent_cache" / (key + ".json")):
                raise ValueError("Response differs from original Codex cache")


def outputs(records, observations, instruction):
    expected = {(n, c): v for n, c, v in _tasks(records)}
    if len(observations) != len(expected) or {(r["image"], r["condition"]) for r in observations} != expected.keys():
        raise ValueError("Incomplete paired comparison denominator")
    main, trl, factory = [], [], []
    views = defaultdict(Counter)
    reasons = defaultdict(Counter)
    llm_counts = defaultdict(Counter)
    costs = Counter()
    contour_gain = Counter()
    for record in records:
        eligible = []
        for condition in language.CONDITIONS:
            v = record["views"][condition]
            views[condition][v["status"]] += 1
            if v["status"] == "accepted":
                eligible.append((condition, v))
                if condition == "contour":
                    key = "adds_extent" if any(f["kind"] == "extent" for f in v["facts"]) else "geometry_only"
                    contour_gain[key] += 1
            else:
                reasons[condition][v["reason"]] += 1
        if not eligible:
            continue
        condition, v = eligible[-1]
        report = " ".join(s["text"] for s in v["template"]["sentences"])
        image = f"images/{record['image']}"
        main.append({"image": image, "instruction": instruction, "findings": report,
                     "condition": condition, "source_split": "train", "report_source": "synthetic_annotation_template",
                     "quality_status": "source_relative_passed", "image_sha256": record["image_identity"]["sha256"]})
        a, b = make_adapters([image], instruction, report)
        trl.append(a)
        factory.append(b)
    for item in observations:
        condition, status = item["condition"], item["status"]
        view = expected[item["image"], condition]
        counts = llm_counts[condition]
        counts[status] += 1
        usage = item.get("usage", {})
        costs["model_calls"] += usage.get("model_calls", 0)
        costs["reported_or_accounted_tokens"] += usage.get("total_tokens", 0)
        if status in {"accepted", "quarantined", "error"}:
            _verify_attempt(item, view)
            fingerprint = digest([VERSION, language.SYSTEM, _request(view), language.FindingsResponse.model_json_schema()])
            if item["input_sha256"] != fingerprint or usage.get("model_calls") != 1 or len(usage["attempts"]) != 1:
                raise ValueError("Model request/attempt receipt mismatch")
        elif status == "ineligible":
            if view["status"] == "accepted" or view["reason"] != item["reason"]:
                raise ValueError("Invalid ineligible comparison")
        elif status != "budget_missing" or view["status"] != "accepted":
            raise ValueError("Invalid LLM outcome")
        if status in {"accepted", "quarantined"}:
            qc = language.assess(item["response"], view["facts"])
            if item["qc"] != qc or qc["accepted"] != (status == "accepted"):
                raise ValueError("LLM response differs from its factual audit")
            for k in ("required_facts", "covered_facts", "unsupported_sentences", "negation_flags",
                      "position_flags", "unit_flags", "duplicate_facts", "repeated_sentences"):
                counts[k] += qc[k]
            counts["missing_facts"] += len(qc["missing_fact_ids"])
            counts["text_differs_from_template"] += [normalize_text(s) for s in item["response"]["sentences"]] != [
                normalize_text(s) for s in view["template"]["sentences"]]
    passed = sum(c["accepted"] for c in llm_counts.values())
    summary = {"candidate_images": len(records), "llm_selected_images": len({r["image"] for r in observations}),
               "template_conditions": dict(views), "isolation_reasons": dict(reasons),
               "contour_compared_with_box": contour_gain, "llm_conditions": dict(llm_counts), **costs,
               "accounted_tokens_per_accepted_llm_text": costs["reported_or_accounted_tokens"]/passed if passed else None,
               "main_rows": len(main), "scope": "ChestX-Det train images, scoped English findings",
               "independent_patient_count": None, "clinical_validation": "not_run", "training_started": False}
    files = {"accepted.jsonl": _jsonl(main), "evidence.jsonl": _jsonl(records),
             "comparisons.jsonl": _jsonl(observations), "dataset_info.json": json.dumps(_registration(), indent=2)}
    for framework, entries in (("trl", trl), ("llamafactory", factory)):
        for split in ("train", "validation", "test"):
            files[f"{framework}/{split}.jsonl"] = _jsonl(entries if split == "train" else [])
    return files, summary


def normalize_text(sentence):
    return language.normalize(sentence["text"])


def verify(package):
    package = package.resolve()
    manifest = read_json(package / "manifest.json")
    if manifest.get("contract") != VERSION or manifest.get("schema_version") != "annotation-findings-1":
        raise ValueError("Unsupported findings contract")
    files = {p.relative_to(package).as_posix(): p for p in package.rglob("*") if p.is_file()}
    if any(p.is_symlink() for p in package.rglob("*")):
        raise ValueError("Unexpected symlink in portable package")
    if set(files) != set(manifest["artifacts"]) | {"manifest.json"}:
        raise ValueError("Findings inventory mismatch")
    for name, sha in manifest["artifacts"].items():
        if _sha(files[name]) != sha:
            raise ValueError("Changed findings artifact: " + name)
    if (manifest.get("source_revision") != source.REVISION or manifest.get("source_url") != source.BASE
            or manifest.get("archive_url") != source.ARCHIVE or manifest.get("seed") != 42
            or manifest.get("prompt_sha256") != digest(language.SYSTEM)
            or manifest.get("benchmark_sha256") != _sha(files["source/benchmark.json"])):
        raise ValueError("Source, benchmark, seed or prompt binding mismatch")
    records = candidates(package / "source", package / "images", read_json(package / "source/benchmark.json"))
    obs = [json.loads(s) for s in files["comparisons.jsonl"].read_text().splitlines()]
    payloads, summary = outputs(records, obs, source.INSTRUCTION)
    expected_files = set(payloads) | {"summary.json", "source/benchmark.json", "manifest.json"}
    expected_files.update("source/" + name for name in source.PINS)
    expected_files.update("images/" + r["image"] for r in records)
    if set(files) != expected_files or any(files[k].read_text() != v for k, v in payloads.items()):
        raise ValueError("Derived evidence, targets or adapters differ from source")
    if summary != read_json(package / "summary.json") or manifest["counts"] != {"train": summary["main_rows"], "validation": 0, "test": 0}:
        raise ValueError("Summary counts mismatch")
    return {"status": "passed", "samples": summary["main_rows"], "candidates": len(records), "model_calls": 0}


def _selection(records):
    return {"facts_digest": digest(records), "images": [r["image"] for r in records],
            "llm_subset": [r["image"] for r in records if r["comparison_selected"]]}


def build(root, source_root, benchmark, *, resume=False):
    root, source_root, benchmark = map(lambda p: Path(p).resolve(), (root, source_root, benchmark))
    with RunLock(root):
        binding = {"contract": VERSION, "source_revision": source.REVISION, "seed": 42,
                   "benchmark_sha256": _sha(benchmark), "prompt_sha256": digest(language.SYSTEM)}
        checkpoint = root / "binding.json"
        if checkpoint.exists():
            if not resume or read_json(checkpoint) != binding:
                raise ValueError("Existing run requires matching settings and --resume")
        else:
            if any(p.name != ".run.lock" for p in root.iterdir()):
                raise ValueError("New run directory must be empty")
            write_json(checkpoint, binding)
        package = root / "dataset"
        if package.exists():
            verify(package)
            evidence = [json.loads(line) for line in (package / "evidence.jsonl").read_text().splitlines()]
            if read_json(root / "selection.json") != _selection(evidence):
                raise ValueError("Completed package differs from the frozen candidate selection")
            _verify_run_logs(root, [json.loads(line) for line in (package / "comparisons.jsonl").read_text().splitlines()])
            return read_json(package / "summary.json")
        source.acquire(source_root)
        records = candidates(source_root, source_root / "images", read_json(benchmark))
        frozen = _selection(records)
        selection = root / "selection.json"
        if selection.exists() and read_json(selection) != frozen:
            raise ValueError("Frozen selection or derived facts changed")
        write_json(selection, frozen)
        observations = compare(root, records)
        _verify_run_logs(root, observations)
        payloads, summary = outputs(records, observations, source.INSTRUCTION)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "dataset"
            (stage / "images").mkdir(parents=True)
            (stage / "source").mkdir()
            for name in source.PINS:
                shutil.copyfile(source_root / name, stage / "source" / name)
            shutil.copyfile(benchmark, stage / "source/benchmark.json")
            for r in records:
                shutil.copyfile(source_root / "images" / r["image"], stage / "images" / r["image"])
            for name, content in payloads.items():
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            write_json(stage / "summary.json", summary)
            hashes = {p.relative_to(stage).as_posix(): _sha(p) for p in stage.rglob("*") if p.is_file()}
            write_json(stage / "manifest.json", {**binding, "schema_version": "annotation-findings-1",
                "source_url": source.BASE, "archive_url": source.ARCHIVE, "image_origin": "NIH ChestX-ray14",
                "annotation_author": "Deepwise-AILab ChestX-Det", "counts": {
                "train": summary["main_rows"], "validation": 0, "test": 0}, "artifacts": hashes})
            verify(stage)
            stage.rename(package)
        return summary

