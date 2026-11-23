"""Build source-bound English findings from original BTXRD radiographs."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

from PIL import Image, ImageDraw

from . import btxrd, findings_facts as language
from .ai import BudgetExceeded, ModelError
from .annotation_findings import _identities, _jsonl, _sha
from .annotation_geometry import THIRDS
from .case_diagnosis import make_adapters
from .codex_backend import CodexRunner
from .curated_source import _entries, _safe_file
from .localization import image_identity
from .localization_export import _registration
from .localization_geometry import GeometryRejection, derive_localization
from .models import Settings
from .quality import benchmark_source_documents, exclude_benchmark_groups, inspect_image
from .storage import RunLock, digest, read_json, write_json


VERSION = "btxrd-annotation-findings-1"
QUOTAS = {"osteosarcoma": 40, "other_malignant": 20, "benign": 40}
SEED = 42
CALL_LIMIT = 15
TOKEN_LIMIT = 600_000
INSTRUCTION = "Write concise English findings for the bone lesion on this radiograph. Use image-relative locations."
SYSTEM = language.SYSTEM + "\nThe center is the annotated box center. Describe extent only for the contour or outlined region."
SOURCE_FILES = ("quality_manifest.json", "records.jsonl", "localization_manifest.json",
                "localization_quality.jsonl", "benchmark.json")


def source_selection(files, *, quotas=QUOTAS):
    quality, localization, benchmark = (read_json(files[name]) for name in
        ("quality_manifest.json", "localization_manifest.json", "benchmark.json"))
    index_entry = _entries(quality)["records.jsonl"]
    parent = localization["metadata"]["execution_request"]
    if (quality["index_version"] != "btxrd-quality-index-1" or localization["schema_version"] != 6
            or _sha(files["quality_manifest.json"]) != parent["quality_index_manifest_sha256"]
            or quality["source_corpus"]["manifest_sha256"] != parent["source_manifest_sha256"]
            or _sha(files["records.jsonl"]) != index_entry["sha256"]
            or _sha(files["localization_quality.jsonl"]) != localization["artifacts"]["localization_quality.jsonl"]):
        raise ValueError("BTXRD quality and localization parent checksums differ")
    blocked_bytes, blocked_pixels = _identities(benchmark)
    exclude_benchmark_groups([], benchmark)
    if any(d["source_id"] == "PMC11739492" for d in benchmark_source_documents(benchmark)):
        raise ValueError("BTXRD publication is reserved for evaluation")
    localized = {r["source_id"] for r in lines(files["localization_quality.jsonl"])
                 if r["localization_status"] == "eligible"}
    pools = {key: [] for key in QUOTAS}
    identities = set()
    for row in lines(files["records.jsonl"]):
        info = (row.get("image") or {}).get("integrity", {})
        if info.get("sha256") in blocked_bytes or info.get("pixel_sha256") in blocked_pixels:
            raise ValueError("Evaluation identity overlaps the conservative BTXRD source group")
        if row["source_id"] not in localized or row["source_quality"]["status"] != "eligible":
            continue
        if (row["source_group"] != btxrd.GROUP_ID or row["patient_id"] is not None
                or row["split"] is not None or row["license"] != "cc-by-4.0"
                or row["source_class"] not in {"benign", "malignant"}
                or not row.get("region_annotation") or info["pixel_sha256"] in identities):
            raise ValueError("Unexpected BTXRD selection identity, class, duplicate, or license")
        identities.add(info["pixel_sha256"])
        cohort = row["source_class"]
        if cohort == "malignant":
            cohort = "osteosarcoma" if row["original_labels"]["osteosarcoma"] == "1" else "other_malignant"
        pools[cohort].append(row)
    selected = []
    for cohort, quota in quotas.items():
        ranked = sorted(pools[cohort], key=lambda r: hashlib.sha256(f"{SEED}:{r['source_id']}".encode()).hexdigest())
        selected.extend((cohort, row) for row in ranked[:quota])
    return selected, {cohort: len(pool) for cohort, pool in pools.items()}


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def derive_facts(receipt):
    width, height = receipt["image_width"], receipt["image_height"]
    box = receipt["pixel_bbox"]
    center = min(2, int((box[1] + box[3]) * 3 / (2 * height)))
    points = [(min(width - 1, math.floor(x)), min(height - 1, math.floor(y)))
              for x, y in receipt["polygon_points"]]
    edges = (0, math.ceil(height / 3), math.ceil(2 * height / 3), height)
    with Image.new("L", (width, height)) as mask:
        ImageDraw.Draw(mask).polygon(points, fill=1)
        counts = [mask.crop((0, a, width, b)).histogram()[1] for a, b in zip(edges, edges[1:])]
    area = sum(counts)
    thirds = [zone for zone, count in zip(THIRDS, counts) if count and 10 * count >= area]
    facts = [{"id": "f1", "concept": "bone lesion", "kind": "center", "assertion": "present",
              "thirds": [THIRDS[center]], "source_instances": [0]}]
    if len(thirds) >= 2:
        facts.append(dict(facts[0], id="f2", kind="extent", thirds=thirds))
    return facts, {"box_center_third": THIRDS[center], "contour_pixels_by_third": counts,
                   "contour_raster_area_px": area, "raster_rule": "floor_vertices_original_grid_boundary_to_last_pixel"}


def audit_sample(row, cohort, image, annotation):
    info = inspect_image(image, row["image"]["integrity"]["sha256"])
    if info != row["image"]["integrity"] or _sha(annotation) != row["region_annotation"]["sha256"]:
        raise ValueError("Original BTXRD image or annotation differs from frozen source")
    identity = {"source_id": row["source_id"], "image": row["image"]["path"],
                "annotation": row["region_annotation"]["path"], "image_identity": info,
                "annotation_sha256": row["region_annotation"]["sha256"], "table_row": row["table_row"],
                "cohort": cohort, "source_group": row["source_group"], "source_url": row["source_url"],
                "license": row["license"]}
    labels = [name for name in btxrd.DIAGNOSES if row["original_labels"].get(name) == "1"]
    try:
        geometry = derive_localization(read_json(annotation), info["width"], info["height"], labels,
            image_identity=image_identity(image, info, row["image_id"]), annotation_sha256=identity["annotation_sha256"])
    except GeometryRejection as exc:
        return identity | {"status": "quarantined", "reason": exc.code}
    facts, measurements = derive_facts(geometry)
    template = language.template(facts)
    template["sentences"][0]["text"] = f"A bone lesion is centered in the {facts[0]['thirds'][0]} third of the image."
    if not language.assess(template, facts)["accepted"]:
        raise ValueError("BTXRD template failed source-relative checks")
    request = _json_request(facts)
    return identity | {"status": "eligible", "geometry": geometry, "measurements": measurements,
                       "facts": facts, "template": template, "fact_group": digest(request)}


def _json_request(facts):
    return json.dumps(language.model_input(facts), sort_keys=True, separators=(",", ":"))


def fact_groups(records):
    return {r["fact_group"]: r["facts"] for r in records if r["status"] == "eligible"}


def request_key(facts, cli_version):
    return digest({"version": cli_version, "role": "generator", "system": SYSTEM, "user": _json_request(facts),
                   "schema": language.FindingsResponse.model_json_schema(), "images": [], "model": None, "adapter": 1})


def generate(root, groups):
    if not groups:
        return
    settings = Settings(backend="codex", retries=0, max_model_calls=CALL_LIMIT, max_total_tokens=TOKEN_LIMIT)
    runner = CodexRunner(settings, root)
    binding = root / "backend.json"
    backend = {"cli_version": runner.version}
    if binding.exists() and read_json(binding) != backend:
        raise ValueError("Existing BTXRD run used a different Codex version")
    if not binding.exists():
        write_json(binding, backend)
    journal = root / "errors.json"
    errors = read_json(journal) if journal.exists() else {}
    for group, facts in sorted(groups.items()):
        key = request_key(facts, runner.version)
        if any(a["request"] == key for a in runner.ledger["attempts"]):
            continue
        try:
            runner.structured("generator", SYSTEM, _json_request(facts), language.FindingsResponse)
        except BudgetExceeded:
            break
        except ModelError as exc:
            errors[key] = str(exc)
            write_json(journal, errors)
        print(f"BTXRD fact group {group[:10]} processed ({runner.ledger['model_calls']}/{len(groups)})", flush=True)
    runner.close()


def observations(root, groups):
    if not groups:
        return [], 0
    backend = read_json(root / "backend.json")
    ledger = read_json(root / "codex_usage.json")
    journal = root / "errors.json"
    errors = read_json(journal) if journal.exists() else {}
    allowed = {request_key(f, backend["cli_version"]): g for g, f in sorted(groups.items())}
    attempts = {entry["request"]: entry for entry in ledger["attempts"]}
    if (ledger["backend"] != "codex" or len(attempts) != len(ledger["attempts"])
            or len(attempts) != ledger["model_calls"] or len(attempts) > CALL_LIMIT
            or list(attempts) != list(allowed)[:len(attempts)] or not errors.keys() <= attempts.keys()):
        raise ValueError("Attempt ledger includes excessive or unbound requests")
    result = []
    total = 0
    caches = set((root / "agent_cache").glob("*.json"))
    for key, group in allowed.items():
        facts = groups[group]
        item = {"fact_group": group, "request_sha256": key, "request": language.model_input(facts),
                "cli_version": backend["cli_version"]}
        attempt = attempts.get(key)
        if attempt is None:
            if len(attempts) < CALL_LIMIT and ledger["total_tokens"] < TOKEN_LIMIT:
                raise ValueError("Missing model outcome without a budget stop")
            result.append(item | {"status": "budget_missing"})
            continue
        if (attempt["role"] != "generator" or attempt["attempt"] != 0 or attempt["status"] == "started"
                or total >= TOKEN_LIMIT):
            raise ValueError("Unexpected Codex attempt status, role, or retry")
        if attempt["status"] == "startup_failed":
            tokens = 0
        elif attempt.get("accounted") and attempt["usage_known"]:
            tokens = sum(x["input_tokens"] + x["output_tokens"] for x in attempt["usage"])
        elif attempt.get("accounted"):
            tokens = attempt["conservative_token_charge"]
        else:
            raise ValueError("Unaccounted Codex attempt")
        total += tokens
        cache = root / "agent_cache" / f"{key}.json"
        item.update(attempt=attempt, accounted_tokens=tokens)
        if cache in caches:
            if attempt["status"] != "complete":
                raise ValueError("Cached response lacks completed attempt")
            caches.remove(cache)
            response = read_json(cache)
            qc = language.assess(response, facts)
            item.update(response=response, qc=qc, status="accepted" if qc["accepted"] else "quarantined")
        else:
            item.update(status="error", reason=errors.get(key, attempt["status"] + " without a cached response"))
        result.append(item)
    if caches or total != ledger["total_tokens"]:
        raise ValueError("Unbound Codex cache or mismatched token accounting")
    return sorted(result, key=lambda r: r["fact_group"]), total


def outputs(records, model, tokens, pools):
    by_group = {r["fact_group"]: r for r in model}
    accepted, trl, factory = [], [], []
    fallback = Counter()
    eligible_counts = Counter()
    for r in records:
        if r["status"] != "eligible":
            continue
        eligible_counts[r["cohort"]] += 1
        observation = by_group[r["fact_group"]]
        use_model = observation["status"] == "accepted"
        response = observation["response"] if use_model else r["template"]
        if not use_model:
            fallback[observation["status"]] += 1
        answer = " ".join(sentence["text"].strip() for sentence in response["sentences"])
        accepted.append({"source_id": r["source_id"], "image": r["image"], "findings": answer,
            "instruction": INSTRUCTION, "split": "train", "fact_group": r["fact_group"],
            "report_source": "synthetic_annotation_llm" if use_model else "synthetic_annotation_template",
            "image_sha256": r["image_identity"]["sha256"]})
        a, b = make_adapters([r["image"]], INSTRUCTION, answer)
        trl.append(a)
        factory.append(b)
    summary = {"status": "complete" if len(accepted) == sum(QUOTAS.values()) else "partial",
        "target_images": sum(QUOTAS.values()), "frozen_images": len(records), "eligible_pool": pools,
        "main_rows": len(accepted), "main_rows_by_source_cohort": dict(eligible_counts),
        "geometric_extent_rows": sum(len(r.get("facts", [])) > 1 for r in records),
        "candidate_rejections": dict(Counter(r["reason"] for r in records if r["status"] == "quarantined")),
        "unique_fact_groups": len(model), "model_outcomes": dict(Counter(r["status"] for r in model)),
        "model_calls": sum("attempt" in r for r in model), "accounted_tokens": tokens,
        "llm_rows": len(accepted) - fallback.total(), "template_fallbacks": dict(fallback),
        "distinct_target_texts": len({r["findings"] for r in accepted}),
        "patient_count": None, "exam_count": None, "clinical_validation": "not_run", "training_started": False}
    payloads = {"accepted.jsonl": _jsonl(accepted), "evidence.jsonl": _jsonl(records),
                "comparisons.jsonl": _jsonl(model), "dataset_info.json": json.dumps(_registration(), indent=2)}
    for framework, rows in (("trl", trl), ("llamafactory", factory)):
        for split in ("train", "validation", "test"):
            payloads[f"{framework}/{split}.jsonl"] = _jsonl(rows if split == "train" else [])
    return payloads, summary


def run_binding(files):
    return {"schema_version": VERSION, "sources": {name: _sha(p) for name, p in files.items()},
            "seed": SEED, "quotas": QUOTAS, "max_model_calls": CALL_LIMIT, "max_accounted_tokens": TOKEN_LIMIT,
            "prompt_sha256": digest(SYSTEM), "license": "cc-by-4.0", "source_revision": "figshare:27865398:v1"}


def materialize_records(selected, root):
    return [audit_sample(row, cohort, _safe_file(root, row["image"]["path"]),
                         _safe_file(root, row["region_annotation"]["path"])) for cohort, row in selected]


def frozen_selection(records, groups):
    return {"images": [r["source_id"] for r in records], "evidence_sha256": digest(records),
            "fact_groups": sorted(groups)}


def verify(package):
    package = Path(package).resolve()
    manifest = read_json(package / "manifest.json")
    files = {p.relative_to(package).as_posix(): p for p in package.rglob("*") if p.is_file()}
    if any(p.is_symlink() for p in package.rglob("*")) or set(files) != set(manifest["artifacts"]) | {"manifest.json"}:
        raise ValueError("BTXRD findings package inventory mismatch")
    for name, sha in manifest["artifacts"].items():
        if _sha(files[name]) != sha:
            raise ValueError(f"BTXRD findings artifact changed: {name}")
    sources = {n: files[f"source/{n}"] for n in SOURCE_FILES}
    if manifest["binding"] != run_binding(sources) or manifest["schema_version"] != VERSION:
        raise ValueError("BTXRD findings binding mismatch")
    selected, pools = source_selection(sources)
    records = materialize_records(selected, package)
    model, tokens = observations(package / "model", fact_groups(records))
    payloads, summary = outputs(records, model, tokens, pools)
    needed = (set(payloads) | {"manifest.json", "summary.json", "DATA_CARD.md"}
              | {f"source/{n}" for n in SOURCE_FILES}
              | {r[field] for r in records for field in ("image", "annotation")})
    model_files = {p.relative_to(package).as_posix() for p in (package / "model").glob("agent_cache/*.json")}
    if model:
        model_files.update({"model/backend.json", "model/codex_usage.json"})
        if "model/errors.json" in files:
            model_files.add("model/errors.json")
    if (set(files) != needed | model_files
            or any(files[name].read_text(encoding="utf-8") != value for name, value in payloads.items())
            or read_json(files["summary.json"]) != summary
            or files["DATA_CARD.md"].read_text(encoding="utf-8") != data_card(summary)
            or manifest["counts"] != {"train": summary["main_rows"], "validation": 0, "test": 0}):
        raise ValueError("BTXRD findings evidence, labels, or training export mismatch")
    return {"status": "passed", "samples": summary["main_rows"], "model_calls": 0}


def build(index, localization, benchmark, run, *, resume=False):
    index, localization, benchmark, run = (Path(p).resolve() for p in (index, localization, benchmark, run))
    sources = dict(zip(SOURCE_FILES, (index / "manifest.json", index / "records.jsonl", localization / "manifest.json",
                                    localization / "localization_quality.jsonl", benchmark), strict=True))
    corpus = (index / read_json(sources["quality_manifest.json"])["source_corpus"]["path"]).resolve(strict=True)
    if any(run.is_relative_to(p) or p.is_relative_to(run) for p in (index, corpus, localization, benchmark.parent)):
        raise ValueError("BTXRD findings run must stay outside source asset paths")
    with RunLock(run):
        binding = run_binding(sources)
        checkpoint = run / "binding.json"
        if checkpoint.exists():
            if not resume or read_json(checkpoint) != binding:
                raise ValueError("Resume requires the unchanged source, rules, and benchmark")
        else:
            if any(p.name != ".run.lock" for p in run.iterdir()):
                raise ValueError("New BTXRD findings run directory must be empty")
            write_json(checkpoint, binding)
        package = run / "dataset"
        if package.exists():
            verify(package)
            records = lines(package / "evidence.jsonl")
            groups = fact_groups(records)
            model, _ = observations(run / "model", groups)
            if (read_json(package / "manifest.json")["binding"] != binding
                    or read_json(run / "selection.json") != frozen_selection(records, groups)
                    or model != lines(package / "comparisons.jsonl")):
                raise ValueError("Completed findings package belongs to a different run")
            return read_json(package / "summary.json")
        selected, pools = source_selection(sources)
        records = materialize_records(selected, corpus)
        groups = fact_groups(records)
        frozen = frozen_selection(records, groups)
        selection = run / "selection.json"
        if selection.exists():
            if read_json(selection) != frozen:
                raise ValueError("Frozen BTXRD samples or facts changed")
        else:
            write_json(selection, frozen)
        print(f"Frozen {len(records)} BTXRD images and {len(groups)} distinct prompts", flush=True)
        generate(run / "model", groups)
        model, tokens = observations(run / "model", groups)
        payloads, summary = outputs(records, model, tokens, pools)
        with tempfile.TemporaryDirectory(dir=run) as scratch:
            stage = Path(scratch) / "dataset"
            (stage / "source").mkdir(parents=True, mode=0o700)
            for name, path in sources.items():
                shutil.copyfile(path, stage / "source" / name)
            for record in records:
                for field in ("image", "annotation"):
                    path = record[field]
                    (stage / path).parent.mkdir(exist_ok=True)
                    shutil.copyfile(_safe_file(corpus, path), stage / path)
            if groups:
                model_root = run / "model"
                dest = stage / "model"
                shutil.copytree(model_root / "agent_cache", dest / "agent_cache")
                for name in ("backend.json", "codex_usage.json", "errors.json"):
                    if (model_root / name).exists():
                        shutil.copyfile(model_root / name, dest / name)
            for name, content in payloads.items():
                path = stage / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(content, encoding="utf-8")
            write_json(stage / "summary.json", summary)
            (stage / "DATA_CARD.md").write_text(data_card(summary), encoding="utf-8")
            write_json(stage / "manifest.json", {"schema_version": VERSION, "binding": binding,
                "counts": {"train": summary["main_rows"], "validation": 0, "test": 0},
                "artifacts": {p.relative_to(stage).as_posix(): _sha(p) for p in stage.rglob("*") if p.is_file()}})
            verify(stage)
            stage.rename(package)
        return summary


def data_card(summary):
    return ("# BTXRD 原发骨肿瘤 X 光合成所见\n\n"
            f"交付 {summary['main_rows']} 张原图和对应的英文所见，其中 {summary['llm_rows']} 条采用通过逐句核验的 "
            f"Codex 文本。文字来自 {summary['unique_fact_groups']} 种事实组合，事实相同的图像复用同一结果。\n\n"
            "训练输入为原始整图和固定指令。标注框的中心确定图像内位置，轮廓的像素覆盖支持标注区域跨区描述。"
            "来源疾病标签用于抽样和追溯。患者、检查和独立病灶数量未知。全来源样本用于训练，"
            "医学准确性与训练收益仍待独立验证。\n\n"
            "来源为 BTXRD Figshare v1，许可为 CC BY 4.0。"
            "[源数据和作者署名](https://doi.org/10.6084/m9.figshare.27865398.v1) · "
            "[数据论文](https://doi.org/10.1038/s41597-024-04311-y)\n")
