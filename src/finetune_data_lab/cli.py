"""Command-line interface. All remote operations are bounded by configuration."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

import yaml

from .models import Settings, TaskSpec
from .storage import write_json


def load_settings(path: str | None) -> Settings:
    return Settings.model_validate(yaml.safe_load(Path(path).read_text()) or {}) if path else Settings()


def new_run(prefix="run"):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / f"{prefix}-{stamp}-{uuid.uuid4().hex[:6]}"


def doctor(settings):
    import importlib.util
    report = {"backend": settings.backend, "cleaner": settings.cleaner,
              "data_designer_installed": importlib.util.find_spec("data_designer") is not None,
              "data_juicer_installed": importlib.util.find_spec("data_juicer") is not None,
              "api_backend_selected": settings.backend != "codex", "model_calls_performed": 0}
    if settings.backend == "codex":
        executable = shutil.which(settings.codex_command)
        report["codex_available"] = bool(executable)
        if executable:
            result = subprocess.run([executable, "login", "status"], capture_output=True,
                                    text=True, timeout=20, check=False)
            report["codex_logged_in"] = result.returncode == 0
        report["ready"] = report.get("codex_logged_in", False)
        report["limits"] = {"invocations": settings.max_model_calls,
                            "timeout_seconds": settings.codex_timeout_seconds,
                            "reported_token_limit": settings.max_total_tokens,
                            "hard_dollar_cap": "unavailable for Codex subscription usage"}
    else:
        report["budget_configured"] = settings.max_cost_usd is not None
        report["generator_configured"] = bool(settings.generator)
        report["judge_configured"] = bool(settings.judge)
        report["keys_present"] = bool(settings.generator and settings.judge and
            os.environ.get(settings.generator.api_key_env) and os.environ.get(settings.judge.api_key_env))
        report["ready"] = all(report[k] for k in (
            "budget_configured", "generator_configured", "judge_configured", "keys_present"))
        if settings.backend == "data_designer":
            report["ready"] = report["ready"] and report["data_designer_installed"]
    if settings.cleaner == "data_juicer":
        report["ready"] = report["ready"] and report["data_juicer_installed"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="AI-driven dataset engineering for multimodal medical models")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Plan, discover, collect, generate, evaluate and export")
    task_input = run.add_mutually_exclusive_group(required=True)
    task_input.add_argument("--task")
    task_input.add_argument("--task-file", type=Path)
    run.add_argument("--config")
    run.add_argument("--run-dir", type=Path)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--evidence-first", action="store_true",
                     help="Skip visual review for conclusive evidence rejections (incompatible with revision)")
    run.add_argument("--target", type=int)
    run.add_argument("--language")
    run.add_argument("--modality")
    run.add_argument("--disease")
    run.add_argument("--population", choices=("human", "animal", "unspecified"))
    run.add_argument("--benchmark-manifest", type=Path,
                     help="Exclude these benchmark image identities and connected source groups")
    check = sub.add_parser("doctor", help="Check configured backends without making model calls")
    check.add_argument("--config")
    verify = sub.add_parser("verify", help="Validate hashes, splits, images, and framework files")
    verify.add_argument("dataset", type=Path)
    overlap = sub.add_parser("audit-overlap", help="Compare verified QA or RRG splits using aggregate counts")
    overlap.add_argument("dataset", type=Path)
    overlap.add_argument("--compare", type=Path, help="Also compare a second verified package")
    overlap.add_argument("--pixels", action="store_true", help="Recompute exact PNG/JPEG pixel identities")
    overlap.add_argument("--workers", type=int, help="Pixel decoding processes (automatic up to 4, use 1 for serial)")
    prof = sub.add_parser("profile", help="Profile a verified QA or RRG package using zero-leak aggregate statistics")
    prof.add_argument("package", type=Path)
    prof.add_argument("--cutoff-len", type=int, default=2048)
    prof.add_argument("--tokens-per-image", type=int, default=256)
    prof.add_argument("--near-dup-threshold", type=float, default=0.85)
    prof_hygiene = prof.add_mutually_exclusive_group()
    prof_hygiene.add_argument("--include-image-hygiene", dest="include_image_hygiene", action="store_true",
                              help="Audit 2D PNG/JPEG metadata and quality flags (default: enabled)")
    prof_hygiene.add_argument("--no-image-hygiene", dest="include_image_hygiene", action="store_false",
                              help="Skip 2D PNG/JPEG metadata and quality audits")
    prof.set_defaults(include_image_hygiene=True)
    rrg = sub.add_parser("rrg", help="Audit report-generation datasets and test preprocessing")
    rrg_sub = rrg.add_subparsers(dest="rrg_command", required=True)
    rrg_verify = rrg_sub.add_parser("verify", help="Verify RRG release contents and split integrity")
    rrg_verify.add_argument("dataset", type=Path)
    rrg_history = rrg_sub.add_parser("audit-history", help="Check source patient history against local release and dispatch records")
    rrg_history.add_argument("dataset", type=Path)
    rrg_history.add_argument("--data-root", type=Path, default=Path("../datasets"))
    rrg_history.add_argument("--runs", type=Path, default=Path("runs"))
    rrg_history.add_argument("--output", type=Path)
    idc = rrg_sub.add_parser("inspect-idc", help="Screen local IDC CT/MR source indexes before downloading images")
    idc.add_argument("--index", type=Path, required=True)
    idc.add_argument("--seg-index", type=Path)
    idc.add_argument("--rtstruct-index", type=Path)
    idc.add_argument("--collection", action="append", default=[], help="Exact IDC collection ID (repeatable)")
    idc.add_argument("--collection-contains", action="append", default=[], help="Discover collection IDs by substring")
    idc.add_argument("--target-label", action="append", required=True, help="Exact source label or ROI name (repeatable)")
    idc.add_argument("--output", type=Path, help="Save full report including candidate series references")
    rrg_ct = rrg_sub.add_parser("preflight-ct", help="Exercise real native volume batching and text masks without weights")
    rrg_ct.add_argument("dataset", type=Path)
    rrg_ct.add_argument("--tokenizer", type=Path, required=True)
    rrg_ct.add_argument("--limit", type=int, default=4)
    rrg_ct.add_argument("--output", type=Path)
    rrg_medgemma_ct = rrg_sub.add_parser("preflight-medgemma-ct", help="Check ordered CT views with local MedGemma weights")
    rrg_medgemma_ct.add_argument("dataset", type=Path)
    rrg_medgemma_ct.add_argument("--model", type=Path, required=True)
    rrg_medgemma_ct.add_argument("--slices-per-phase", type=int, default=4)
    rrg_medgemma_ct.add_argument("--max-tokens", type=int, default=8192)
    rrg_medgemma_ct.add_argument("--device", default="cuda")
    rrg_medgemma_ct.add_argument("--output", type=Path, required=True)
    rrg_hme = rrg_sub.add_parser("build-hme-xr", help="Stage or publish the patient-grouped Mendeley HME v5 RRG holdout")
    rrg_hme.add_argument("--run", type=Path, required=True)
    rrg_hme.add_argument("--data-root", type=Path, default=Path("../datasets"))
    rrg_hme.add_argument("--runs", type=Path, default=Path("runs"))
    hme_action = rrg_hme.add_mutually_exclusive_group()
    hme_action.add_argument("--download", action="store_true", help="Fetch missing pinned public source objects")
    hme_action.add_argument("--publish-frameworks", type=Path, help="Publish with full TRL and LLaMA-Factory receipts")
    refine = sub.add_parser("refine-cases", help="Rebuild claim-level QA from a verified, fixed case package; no source downloads")
    refine.add_argument("dataset", type=Path)
    refine.add_argument("--config", default="configs/bone-case-claims.yaml")
    refine.add_argument("--run-dir", required=True, type=Path)
    refine.add_argument("--target", type=int)
    refine.add_argument("--resume", action="store_true")
    collected_refine = sub.add_parser("refine-collected", help="Rebuild QA from a verified completed collection checkpoint; no source downloads or inherited QA")
    collected_refine.add_argument("parent_run", type=Path)
    collected_refine.add_argument("--config", required=True)
    collected_refine.add_argument("--run-dir", required=True, type=Path)
    collected_refine.add_argument("--target", type=int)
    collected_refine.add_argument("--resume", action="store_true")
    source_audit = sub.add_parser("audit-bone-sources", help="Audit versioned source metadata and supervision; never download images or run models")
    source_audit.add_argument("--config", default="configs/bone-source-audit.yaml")
    source_audit.add_argument("--output", type=Path, required=True)
    source_audit.add_argument("--resume", action="store_true")
    source_audit.add_argument("--continue-from", type=Path,
                              help="Explicit versioned continuation; inherits verified HTTP cache and all consumed budget")
    supervision_audit = sub.add_parser("audit-bone-supervision", help="Audit explicit BTXRD supervision and missing identity metadata; no images or model calls")
    supervision_audit.add_argument("--index", type=Path, required=True)
    supervision_audit.add_argument("--output", type=Path, required=True)
    supervision_audit.add_argument("--resume", action="store_true")
    supervision_verify = sub.add_parser("verify-supervision-audit", help="Read-only rederivation of a metadata-only supervision audit")
    supervision_verify.add_argument("audit", type=Path)
    bone_trial = sub.add_parser("run-bone-trial", help="Frozen index to original PMC evidence and ten-row clinical observation trial")
    bone_trial.add_argument("audit_root", type=Path)
    bone_trial.add_argument("--task-file", type=Path, default=Path("configs/bone-clinical-trial-task.txt"))
    bone_trial.add_argument("--config", default="configs/bone-clinical-safe.yaml")
    bone_trial.add_argument("--run-dir", type=Path, required=True)
    bone_trial.add_argument("--resume", action="store_true")
    bone_trial.add_argument("--continue-from", type=Path,
                          help="New bounded batch from a completed trial; preserve frozen holdouts and skip all previously considered documents")
    diagnosis = sub.add_parser("run-bone-diagnosis", help="Original-source referenced case diagnosis pilot; no training")
    diagnosis.add_argument("--config", default="configs/bone-diagnosis.yaml")
    diagnosis.add_argument("--task-file", type=Path, default=Path("configs/bone-diagnosis-task.txt"))
    diagnosis.add_argument("--run-dir", type=Path, required=True)
    diagnosis.add_argument("--target-cases", type=int)
    diagnosis.add_argument("--resume", action="store_true")
    diagnosis.add_argument("--processor", type=Path, help="Run both real preprocessing paths after building")
    diagnosis.add_argument("--trl-python", type=Path, default=Path("../hf-finetune-lab/.venv/bin/python"))
    diagnosis.add_argument("--llamafactory-python", type=Path, default=Path("../llm-finetune-lab/.venv/bin/python"))
    diagnosis.add_argument("--preprocessing-output", type=Path)
    diagnosis = sub.add_parser("expand-bone-diagnosis", help="Original-source referenced case diagnosis pilot; no training")
    diagnosis.add_argument("--config", default="configs/bone-diagnosis-expansion.yaml")
    diagnosis.add_argument("--task-file", type=Path, default=Path("configs/bone-diagnosis-task.txt"))
    diagnosis.add_argument("--run-dir", type=Path, required=True)
    diagnosis.add_argument("--target-cases", type=int)
    diagnosis.add_argument("--resume", action="store_true")
    diagnosis.add_argument("--processor", type=Path, help="Run both real preprocessing paths after building")
    diagnosis.add_argument("--trl-python", type=Path, default=Path("../hf-finetune-lab/.venv/bin/python"))
    diagnosis.add_argument("--llamafactory-python", type=Path, default=Path("../llm-finetune-lab/.venv/bin/python"))
    diagnosis.add_argument("--preprocessing-output", type=Path)
    binding_study = sub.add_parser("study-cohort-bindings", help="Study source-evidence binding correction on fixed development sources; no QA synthesis")
    binding_study.add_argument("parent_run", type=Path)
    binding_study.add_argument("--config", default="configs/bone-cohort-binding-study.yaml")
    binding_study.add_argument("--run-dir", type=Path, required=True)
    binding_study.add_argument("--source-id", action="append", help="Explicit development PMCID; at most five, otherwise the fixed five-source study")
    binding_study.add_argument("--resume", action="store_true")
    ct_prepare = sub.add_parser("prepare-ct-reference", help="Verify pinned raw CT geometry and derive evaluation-only image planes")
    ct_prepare.add_argument("--raw-dir", type=Path, required=True)
    ct_prepare.add_argument("--output", type=Path, required=True)
    ct_prepare.add_argument("--max-slices", type=int, default=12)
    ct_verify = sub.add_parser("verify-ct-reference", help="Recompute source CT geometry, annotations and derived display pixels")
    ct_verify.add_argument("prepared", type=Path)
    seg_refs = sub.add_parser("audit-seg-references", help="Check original DICOM SEG source identities against local metadata; no downloads, pixels or models")
    seg_refs.add_argument("seg", type=Path)
    seg_refs.add_argument("--series-metadata", type=Path, required=True,
                          help="Original NBIA series JSON list")
    seg_refs.add_argument("--sop-inventory", type=Path,
                          help="Optional JSON mapping CT SeriesInstanceUID to original NBIA SOP list")
    seg_refs.add_argument("--output", type=Path, required=True,
                          help="New report file; existing files are never overwritten")
    uls_trial = sub.add_parser("build-uls-voi-trial", help="Derive one development-only source-mask CT localization example; no downloads or models")
    uls_trial.add_argument("--source", type=Path, required=True)
    uls_trial.add_argument("--output", type=Path, required=True)
    uls_verify = sub.add_parser("verify-uls-voi-trial", help="Rederive the ULS development example from immutable original NIfTI")
    uls_verify.add_argument("trial", type=Path)
    uls_verify.add_argument("--source", type=Path, required=True)
    uls_frameworks = sub.add_parser("verify-uls-voi-frameworks", help="Run real CPU preprocessing for the development-only ULS example; no model weights or training")
    uls_frameworks.add_argument("trial", type=Path)
    uls_frameworks.add_argument("--source", type=Path, required=True)
    uls_frameworks.add_argument("--processor", type=Path, required=True)
    uls_frameworks.add_argument("--output", type=Path, required=True)
    uls_frameworks.add_argument("--trl-python", type=Path, required=True)
    uls_frameworks.add_argument("--llamafactory-python", type=Path, required=True)
    uls_frameworks.add_argument("--batch-size", type=int, default=2)
    uls_frameworks.add_argument("--timeout", type=int, default=600)
    uls_batch = sub.add_parser("build-uls-voi-batch", help="Build source-supervised CT preprocessing candidates from a bounded, frozen acquisition")
    uls_batch.add_argument("--output", type=Path, required=True)
    uls_batch_verify = sub.add_parser("verify-uls-voi-batch", help="Rederive all CT candidates, quarantine decisions and source exclusions")
    uls_batch_verify.add_argument("package", type=Path)
    uls_batch_frameworks = sub.add_parser("verify-uls-voi-batch-frameworks", help="Validate every CT candidate through real CPU preprocessing; no model weights or training")
    uls_batch_frameworks.add_argument("package", type=Path)
    for batch_parser in (uls_batch, uls_batch_verify, uls_batch_frameworks):
        batch_parser.add_argument("--acquisition", type=Path, required=True)
        batch_parser.add_argument("--candidates", type=Path, required=True)
        batch_parser.add_argument("--official-split", type=Path, required=True)
        batch_parser.add_argument("--benchmark-manifest", type=Path, required=True)
    uls_batch_frameworks.add_argument("--processor", type=Path, required=True)
    uls_batch_frameworks.add_argument("--output", type=Path, required=True)
    uls_batch_frameworks.add_argument("--trl-python", type=Path, required=True)
    uls_batch_frameworks.add_argument("--llamafactory-python", type=Path, required=True)
    uls_batch_frameworks.add_argument("--batch-size", type=int, default=3)
    uls_batch_frameworks.add_argument("--timeout", type=int, default=900)
    uls_quality = sub.add_parser("evaluate-uls-voi-quality", help="Screen frozen CT candidate displays with answer-blind inference; reference-relative audit, no training")
    uls_quality_verify = sub.add_parser("verify-uls-voi-quality", help="Verify saved CT display-quality responses, model usage and reference-relative scoring without new inference")
    for quality_parser in (uls_quality, uls_quality_verify):
        quality_parser.add_argument("package", type=Path)
        quality_parser.add_argument("--acquisition", type=Path, required=True)
        quality_parser.add_argument("--candidates", type=Path, required=True)
        quality_parser.add_argument("--official-split", type=Path, required=True)
        quality_parser.add_argument("--benchmark-manifest", type=Path, required=True)
        quality_parser.add_argument("--run-dir", type=Path, required=True)
        quality_parser.add_argument("--config", required=True)
    uls_quality.add_argument("--resume", action="store_true")
    uls_boundary = sub.add_parser("evaluate-uls-voi-boundary", help="Compare a fixed tight-boundary instruction with the saved nine-image quality baseline; no source-label changes")
    uls_boundary_verify = sub.add_parser("verify-uls-voi-boundary", help="Verify the saved boundary-instruction comparison without new inference")
    for boundary_parser in (uls_boundary, uls_boundary_verify):
        boundary_parser.add_argument("package", type=Path)
        boundary_parser.add_argument("--acquisition", type=Path, required=True)
        boundary_parser.add_argument("--candidates", type=Path, required=True)
        boundary_parser.add_argument("--official-split", type=Path, required=True)
        boundary_parser.add_argument("--benchmark-manifest", type=Path, required=True)
        boundary_parser.add_argument("--run-dir", type=Path, required=True)
        boundary_parser.add_argument("--config", required=True)
        boundary_parser.add_argument("--baseline-run", type=Path, required=True)
        boundary_parser.add_argument("--baseline-config", required=True)
    uls_boundary.add_argument("--resume", action="store_true")
    uls_seeded = sub.add_parser("build-uls-voi-seeded", help="Build conditional target-seed CT localization previews from immutable source masks; no models")
    uls_seeded.add_argument("--output", type=Path, required=True)
    uls_seeded_verify = sub.add_parser("verify-uls-voi-seeded", help="Rederive all seeded CT preview pixels, target points and reference answers")
    uls_seeded_verify.add_argument("package", type=Path)
    uls_seeded_frameworks = sub.add_parser("verify-uls-voi-seeded-frameworks", help="Validate the new conditional target-seed candidates through real CPU preprocessing")
    uls_seeded_frameworks.add_argument("package", type=Path)
    for seeded_parser in (uls_seeded, uls_seeded_verify, uls_seeded_frameworks):
        seeded_parser.add_argument("--acquisition", type=Path, required=True)
        seeded_parser.add_argument("--candidates", type=Path, required=True)
        seeded_parser.add_argument("--official-split", type=Path, required=True)
        seeded_parser.add_argument("--benchmark-manifest", type=Path, required=True)
        seeded_parser.add_argument("--parent-package", type=Path, required=True)
    uls_seeded_frameworks.add_argument("--processor", type=Path, required=True)
    uls_seeded_frameworks.add_argument("--output", type=Path, required=True)
    uls_seeded_frameworks.add_argument("--trl-python", type=Path, required=True)
    uls_seeded_frameworks.add_argument("--llamafactory-python", type=Path, required=True)
    uls_seeded_frameworks.add_argument("--batch-size", type=int, default=4)
    uls_seeded_frameworks.add_argument("--timeout", type=int, default=900)
    seeded_quality = sub.add_parser("evaluate-uls-voi-seeded-quality", help="Screen fixed point-conditioned CT candidates with answer-blind visual inference")
    seeded_quality_verify = sub.add_parser("verify-uls-voi-seeded-quality", help="Verify saved point-conditioned quality evidence without new inference")
    for seeded_quality_parser in (seeded_quality, seeded_quality_verify):
        seeded_quality_parser.add_argument("package", type=Path)
        seeded_quality_parser.add_argument("--acquisition", type=Path, required=True)
        seeded_quality_parser.add_argument("--candidates", type=Path, required=True)
        seeded_quality_parser.add_argument("--official-split", type=Path, required=True)
        seeded_quality_parser.add_argument("--benchmark-manifest", type=Path, required=True)
        seeded_quality_parser.add_argument("--parent-package", type=Path, required=True)
        seeded_quality_parser.add_argument("--run-dir", type=Path, required=True)
        seeded_quality_parser.add_argument("--config", required=True)
    seeded_quality.add_argument("--resume", action="store_true")
    display_audit = sub.add_parser("audit-uls-voi-display", help="Audit fixed CT display clipping, quantization and neighboring-plane context offline; no new images or inference")
    display_verify = sub.add_parser("verify-uls-voi-display", help="Rederive the fixed offline CT display/context audit from immutable source files")
    for display_parser in (display_audit, display_verify):
        display_parser.add_argument("package", type=Path)
        display_parser.add_argument("--acquisition", type=Path, required=True)
        display_parser.add_argument("--candidates", type=Path, required=True)
        display_parser.add_argument("--official-split", type=Path, required=True)
        display_parser.add_argument("--benchmark-manifest", type=Path, required=True)
        display_parser.add_argument("--parent-package", type=Path, required=True)
        display_parser.add_argument("--output", type=Path, required=True)
    tail_build = sub.add_parser("build-uls-voi-tail-display", help="Build a separate full-VOI min/max display with the original single-image task; no inference")
    tail_build.add_argument("--output", type=Path, required=True)
    tail_verify = sub.add_parser("verify-uls-voi-tail-display", help="Rederive the new display and its immutable source/old-view control lineage")
    tail_verify.add_argument("package", type=Path)
    tail_frameworks = sub.add_parser("verify-uls-voi-tail-frameworks", help="Run real offline CPU preprocessing of the new single-image display candidates")
    tail_frameworks.add_argument("package", type=Path)
    for tail_parser in (tail_build, tail_verify, tail_frameworks):
        tail_parser.add_argument("--acquisition", type=Path, required=True)
        tail_parser.add_argument("--candidates", type=Path, required=True)
        tail_parser.add_argument("--official-split", type=Path, required=True)
        tail_parser.add_argument("--benchmark-manifest", type=Path, required=True)
        tail_parser.add_argument("--parent-package", type=Path, required=True)
        tail_parser.add_argument("--seeded-package", type=Path, required=True)
    tail_frameworks.add_argument("--processor", type=Path, required=True)
    tail_frameworks.add_argument("--output", type=Path, required=True)
    tail_frameworks.add_argument("--trl-python", type=Path, required=True)
    tail_frameworks.add_argument("--llamafactory-python", type=Path, required=True)
    tail_frameworks.add_argument("--batch-size", type=int, default=4)
    tail_frameworks.add_argument("--timeout", type=int, default=900)
    tail_frameworks.add_argument("--verify-saved", action="store_true", help="Verify the saved preprocessing evidence without starting workers")
    labels = sub.add_parser("build-labels", help="Build source-reference SFT from a verified BTXRD quality index; no model calls")
    labels.add_argument("--index", type=Path, required=True)
    labels.add_argument("--run-dir", type=Path, required=True)
    labels.add_argument("--target", type=int, default=100)
    labels.add_argument("--seed", type=int, default=42)
    labels.add_argument("--recipe", action="append", choices=("body_region", "projection", "tumor_class"))
    labels.add_argument("--benchmark-manifest", type=Path,
                        default=Path("../datasets/benchmarks/identity-union-v4.json"),
                        help="Default: combined VQA-RAD, FracAtlas and BSTT CT identities; prepare/merge first")
    labels.add_argument("--resume", action="store_true")
    localization = sub.add_parser("build-localization", help="Derive source-reference localization from original BTXRD rectangle/polygon pairs; no model calls")
    localization.add_argument("--index", type=Path, required=True)
    localization.add_argument("--run-dir", type=Path, required=True)
    localization.add_argument("--target", type=int, default=10)
    localization.add_argument("--seed", type=int, default=42)
    localization.add_argument("--benchmark-manifest", type=Path, default=Path("../datasets/benchmarks/identity-union-v4.json"))
    localization.add_argument("--resume", action="store_true")
    detection = sub.add_parser("build-detection", help="Build source-defined presence and conditional localization from existing original references; no model calls")
    detection.add_argument("--positive-package", type=Path, required=True)
    detection.add_argument("--index", type=Path, required=True)
    detection.add_argument("--absence-audit", type=Path, required=True)
    detection.add_argument("--run-dir", type=Path, required=True)
    detection.add_argument("--positive-target", type=int, default=10)
    detection.add_argument("--negative-target", type=int, default=10)
    detection.add_argument("--seed", type=int, default=42)
    detection.add_argument("--benchmark-manifest", type=Path, default=Path("../datasets/benchmarks/identity-union-v4.json"))
    detection.add_argument("--resume", action="store_true")
    localization_score = sub.add_parser("score-localization", help="Score strict box predictions against a source-reference localization package; no model calls")
    localization_score.add_argument("dataset", type=Path)
    localization_score.add_argument("--predictions", type=Path, required=True)
    localization_score.add_argument("--output", type=Path, required=True)
    detection_score = sub.add_parser("score-detection", help="Score explicit present/absent/unresolved references without equating abstention with a negative answer")
    detection_score.add_argument("--references", type=Path, required=True)
    detection_score.add_argument("--predictions", type=Path, required=True)
    detection_score.add_argument("--output", type=Path, required=True)
    detection_package_score = sub.add_parser("score-detection-package", help="Score structured localized/no_target/abstain answers against a verified schema-7 training package")
    detection_package_score.add_argument("dataset", type=Path)
    detection_package_score.add_argument("--predictions", type=Path, required=True)
    detection_package_score.add_argument("--output", type=Path, required=True)
    framework = sub.add_parser("verify-frameworks", help="Run real processor/collator checks, without training")
    framework.add_argument("dataset", type=Path)
    framework.add_argument("--processor", required=True, type=Path)
    framework.add_argument("--output", required=True, type=Path)
    framework.add_argument("--trl-python", type=Path)
    framework.add_argument("--llamafactory-python", type=Path)
    framework.add_argument("--max-samples", type=int, default=4)
    framework.add_argument("--batch-size", type=int, help="Optional maximum rows collated per real-framework batch")
    framework.add_argument("--timeout", type=int, default=600)
    benchmark = sub.add_parser("benchmark", help="Prepare or evaluate source-reference baselines")
    benchmark_sub = benchmark.add_subparsers(dest="benchmark_command", required=True)
    prepare = benchmark_sub.add_parser("prepare", help="Fetch original OSF references and verified chest images")
    prepare.add_argument("--output", type=Path, default=Path("../datasets/benchmarks/vqarad"),
                         help="Shared benchmark directory (default: ../datasets/benchmarks/vqarad; relative to cwd)")
    prepare.add_argument("--seed", type=int, default=42)
    fracatlas = benchmark_sub.add_parser("prepare-fracatlas", help="Prepare a verified original FracAtlas subset; local inputs only")
    fracatlas.add_argument("--raw-dir", type=Path, required=True)
    fracatlas.add_argument("--output", type=Path, required=True)
    fracatlas.add_argument("--seed", type=int, default=42)
    graz = benchmark_sub.add_parser("prepare-graz", help="Prepare pinned original GRAZ bone-lesion references; local inputs only")
    graz.add_argument("--raw-dir", type=Path, required=True)
    graz.add_argument("--output", type=Path, required=True)
    graz.add_argument("--production-identities", type=Path, required=True,
                      help="Frozen production image identity audit; overlapping references are excluded")
    graz.add_argument("--work-dir", type=Path)
    graz_verify = benchmark_sub.add_parser("verify-graz", help="Rederive GRAZ source references, patient selection and fixed PNG16 display")
    graz_verify.add_argument("prepared", type=Path)
    graz_reserve = benchmark_sub.add_parser("reserve-graz", help="Freeze all new source-positive candidate patients before evaluation acquisition; metadata only")
    graz_reserve.add_argument("--source-root", type=Path, required=True)
    graz_reserve.add_argument("--output", type=Path, required=True)
    graz_reserve_verify = benchmark_sub.add_parser("verify-graz-reserve", help="Rederive portable GRAZ patient reservations from pinned original metadata")
    graz_reserve_verify.add_argument("reserved", type=Path)
    graz_acquire = benchmark_sub.add_parser("acquire-graz-reserve", help="Acquire the fixed evaluation-only patient reserve with bounded public ZIP ranges; no model calls")
    graz_acquire.add_argument("reserved", type=Path)
    graz_acquire.add_argument("--production-identities", type=Path, required=True)
    graz_acquire.add_argument("--output", type=Path, required=True)
    graz_acquire.add_argument("--resume", action="store_true")
    graz_positive_verify = benchmark_sub.add_parser("verify-graz-positive-reserve", help="Rederive acquired source-positive references, patient scope and PNG16 displays without network")
    graz_positive_verify.add_argument("prepared", type=Path)
    localization_prepare = benchmark_sub.add_parser("prepare-localization", help="Derive an evaluation-only single-polygon localization reference from verified GRAZ assets")
    localization_prepare.add_argument("--parent", type=Path, required=True)
    localization_prepare.add_argument("--output", type=Path, required=True)
    localization_verify = benchmark_sub.add_parser("verify-localization", help="Rederive localization references, geometry and frozen source-patient grouping")
    localization_verify.add_argument("prepared", type=Path)
    localization_evaluate = benchmark_sub.add_parser("evaluate-localization", help="Measure source-relative localization with bounded, image-only inference")
    localization_evaluate.add_argument("prepared", type=Path)
    localization_evaluate.add_argument("--config", required=True)
    localization_evaluate.add_argument("--run-dir", type=Path, required=True)
    localization_evaluate.add_argument("--split", choices=("calibration", "holdout"), default="calibration")
    localization_evaluate.add_argument("--resume", action="store_true")
    detection_evaluate = benchmark_sub.add_parser("evaluate-detection", help="Evaluate structured target presence and conditional localization on frozen source-positive GRAZ patients")
    detection_evaluate.add_argument("prepared", type=Path)
    detection_evaluate.add_argument("--config", required=True)
    detection_evaluate.add_argument("--run-dir", type=Path, required=True)
    detection_evaluate.add_argument("--split", choices=("calibration", "holdout"), default="calibration")
    detection_evaluate.add_argument("--resume", action="store_true")
    identities = benchmark_sub.add_parser("merge-identities", help="Combine evaluation-only image identity manifests for production exclusion")
    identities.add_argument("manifests", type=Path, nargs="+")
    identities.add_argument("--output", type=Path, required=True)
    evaluate = benchmark_sub.add_parser("evaluate", help="Compare visual judges against existing reference truth")
    evaluate.add_argument("prepared", type=Path)
    evaluate.add_argument("--config", required=True)
    evaluate.add_argument("--run-dir", type=Path, required=True)
    evaluate.add_argument("--max-cases", type=int, default=12)
    evaluate.add_argument("--split", choices=("calibration", "holdout"), default="holdout")
    claim_prepare = benchmark_sub.add_parser("prepare-claims", help="Prepare source-relative claim regression from original local XML and images")
    claim_prepare.add_argument("--inputs", type=Path, required=True, help="JSON list of {record, xml_path}; relative paths resolve from this file")
    claim_prepare.add_argument("--task", type=Path, required=True)
    claim_prepare.add_argument("--output", type=Path, required=True)
    claim_verify = benchmark_sub.add_parser("verify-claims", help="Rebuild claim reference labels from original captions")
    claim_verify.add_argument("prepared", type=Path)
    claim_evaluate = benchmark_sub.add_parser("evaluate-claims", help="Measure current per-claim judges; source-relative scores only")
    claim_evaluate.add_argument("prepared", type=Path)
    claim_evaluate.add_argument("--config", required=True)
    claim_evaluate.add_argument("--run-dir", type=Path, required=True)
    claim_evaluate.add_argument("--max-cases", type=int, default=4)
    findings = sub.add_parser("build-annotation-findings", help="Build source-bound English findings from ChestX-Det")
    findings.add_argument("--run-dir", type=Path, required=True)
    findings.add_argument("--source-cache", type=Path, default=Path("runs/chestxdet-source-v1"))
    findings.add_argument("--benchmark-manifest", type=Path, default=Path("../datasets/benchmarks/identity-union-v8.json"))
    findings.add_argument("--resume", action="store_true")
    btxrd_findings = sub.add_parser("build-btxrd-findings", help="Build annotation-guided findings from local BTXRD")
    btxrd_findings.add_argument("--run-dir", type=Path, required=True)
    btxrd_findings.add_argument("--index", type=Path, default=Path("../datasets/bone_tumor/curated/btxrd-quality-v1"))
    btxrd_findings.add_argument("--localization", type=Path,
                                default=Path("../datasets/bone_tumor/releases/bone-localization-v1"))
    btxrd_findings.add_argument("--benchmark-manifest", type=Path,
                                default=Path("../datasets/benchmarks/identity-union-v8.json"))
    btxrd_findings.add_argument("--resume", action="store_true")
    btxrd_report = sub.add_parser("build-btxrd-report", help="Add source-bound Impression and reusable labels to BTXRD findings")
    btxrd_report.add_argument("--parent", type=Path, default=Path("../datasets/bone_tumor/releases/btxrd-findings-v1"))
    btxrd_report.add_argument("--run-dir", type=Path, required=True)
    btxrd_report.add_argument("--resume", action="store_true")
    btxrd_scale = sub.add_parser("build-btxrd-report-1000", help="Build 1,000 BTXRD Findings and Impression pairs with labels")
    btxrd_scale.add_argument("--run-dir", type=Path, required=True)
    btxrd_scale.add_argument("--parent", type=Path, default=Path("../datasets/bone_tumor/releases/btxrd-report-v2"))
    btxrd_scale.add_argument("--index", type=Path, default=Path("../datasets/bone_tumor/curated/btxrd-quality-v1"))
    btxrd_scale.add_argument("--localization", type=Path, default=Path("../datasets/bone_tumor/releases/bone-localization-v1"))
    btxrd_scale.add_argument("--benchmark-manifest", type=Path, default=Path("../datasets/benchmarks/identity-union-v8.json"))
    btxrd_scale.add_argument("--resume", action="store_true")
    btxrd_expansion = sub.add_parser("build-btxrd-report-3000", help="Expand BTXRD reports with positive and source-control images")
    btxrd_expansion.add_argument("--run-dir", type=Path, required=True)
    btxrd_expansion.add_argument("--parent", type=Path, default=Path("../datasets/bone_tumor/releases/btxrd-report-scale1000-v1"))
    btxrd_expansion.add_argument("--corpus", type=Path, default=Path("../datasets/bone_tumor/prepared/btxrd-v1"))
    demo = sub.add_parser("demo", help="Offline synthetic fixture exercise; no actual AI calls")
    demo.add_argument("--run-dir", type=Path)
    discover = sub.add_parser("discover", help="Run only real public source discovery/collection")
    discover.add_argument("--query", required=True, action="append")
    discover.add_argument("--config")
    discover.add_argument("--run-dir", type=Path)
    discover.add_argument("--modality", default="chest radiograph")
    discover.add_argument("--population", choices=("human", "animal", "unspecified"), default="human")
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "doctor":
            result = doctor(load_settings(arguments.config))
            code = 0 if result["ready"] else 1
        elif arguments.command == "build-annotation-findings":
            from .annotation_findings import build as build_findings
            result = build_findings(arguments.run_dir, arguments.source_cache, arguments.benchmark_manifest,
                                    resume=arguments.resume)
            code = 2 if any(c.get("budget_missing") or c.get("error") for c in result["llm_conditions"].values()) else 0
        elif arguments.command == "build-btxrd-findings":
            from .btxrd_findings import build as build_btxrd_findings
            result = build_btxrd_findings(arguments.index, arguments.localization, arguments.benchmark_manifest,
                                          arguments.run_dir, resume=arguments.resume)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "build-btxrd-report":
            from .btxrd_report import build as build_btxrd_report
            result = build_btxrd_report(arguments.parent, arguments.run_dir, resume=arguments.resume)
            code = 0
        elif arguments.command == "build-btxrd-report-1000":
            from .btxrd_report_scale import build as build_btxrd_scale
            result = build_btxrd_scale(arguments.index, arguments.localization, arguments.benchmark_manifest,
                                       arguments.parent, arguments.run_dir, resume=arguments.resume)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "build-btxrd-report-3000":
            from .btxrd_report_expansion import build as build_expansion
            result = build_expansion(arguments.parent, arguments.corpus, arguments.run_dir)
            code = 0
        elif arguments.command == "verify":
            from .export import verify_export
            result = verify_export(arguments.dataset)
            code = 0
        elif arguments.command == "audit-overlap":
            from .package_audit import audit_overlap
            if arguments.workers is not None and (not arguments.pixels or arguments.workers < 1):
                raise ValueError("Use --workers with --pixels and a positive integer")
            try:
                result = audit_overlap(arguments.dataset, arguments.compare, pixels=arguments.pixels,
                                       workers=arguments.workers)
            except (ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
                # Detailed validation errors can contain source text, names or paths.
                raise ValueError("Overlap audit failed. Run verify locally on each supported QA or RRG package. "
                                 "Use --pixels only for PNG/JPEG images.") from exc
            code = 2 if result["cross_split_pairs_with_overlap"] else 0
        elif arguments.command == "profile":
            import struct
            import zlib
            from PIL import Image
            from .profiling import profile_package
            try:
                result = profile_package(
                    arguments.package,
                    cutoff_len=arguments.cutoff_len,
                    tokens_per_image=arguments.tokens_per_image,
                    near_dup_threshold=arguments.near_dup_threshold,
                    include_image_hygiene=arguments.include_image_hygiene,
                )
            except (
                ValueError, RuntimeError, OSError, KeyError, TypeError, IndexError,
                AttributeError, SyntaxError, struct.error, zlib.error,
                Image.DecompressionBombError,
            ):
                # Detailed validation errors can contain source text, names, or paths.
                raise ValueError("Package profiling failed: check the package path, integrity, and profiling options.") from None
            code = 0
        elif arguments.command == "rrg":
            if arguments.rrg_command == "verify":
                from .rrg import verify_report_release
                result = verify_report_release(arguments.dataset)
            elif arguments.rrg_command == "audit-history":
                from .rrg_history import audit
                result = audit(arguments.dataset, arguments.data_root, arguments.runs, arguments.output)
            elif arguments.rrg_command == "inspect-idc":
                from .rrg_idc import inspect_sources
                result = inspect_sources(arguments.index, arguments.collection, arguments.target_label,
                                         seg_index=arguments.seg_index, rtstruct_index=arguments.rtstruct_index,
                                         collection_contains=arguments.collection_contains)
                if arguments.output:
                    inputs = (arguments.index, arguments.seg_index, arguments.rtstruct_index)
                    if any(p and p.resolve() == arguments.output.resolve() for p in inputs):
                        raise ValueError("Write the IDC report outside its input files")
                    write_json(arguments.output, result)
                result = result | {"collections": {c: {k: v for k, v in info.items() if k != "candidate_pairs"}
                                                   for c, info in result["collections"].items()}}
            elif arguments.rrg_command == "preflight-medgemma-ct":
                from .rrg_medgemma import preflight
                try:
                    result = preflight(arguments.dataset, arguments.model, slices_per_phase=arguments.slices_per_phase,
                                       max_tokens=arguments.max_tokens, device=arguments.device)
                except ImportError as exc:
                    raise ValueError("MedGemma CT preflight needs local Transformers, PyTorch and nibabel") from exc
                write_json(arguments.output, result)
            elif arguments.rrg_command == "build-hme-xr":
                from .rrg_hme import acquire, build, publish, read_source
                from .storage import RunLock

                run = arguments.run
                with RunLock(run):
                    if arguments.publish_frameworks:
                        result = publish(run, arguments.data_root, arguments.publish_frameworks, runs_root=arguments.runs)
                    else:
                        plan = read_source(run, download=arguments.download)
                        if arguments.download:
                            acquire(run, plan)
                        result = build(run, arguments.data_root, plan, runs_root=arguments.runs)
            else:
                from .rrg_volume import preflight
                try:
                    from transformers import AutoTokenizer
                    tokenizer = AutoTokenizer.from_pretrained(str(arguments.tokenizer), local_files_only=True)
                    result = preflight(arguments.dataset, tokenizer, limit=arguments.limit)
                except ImportError as exc:
                    raise ValueError("CT preflight needs an offline environment with Transformers, PyTorch and nibabel") from exc
                if arguments.output:
                    write_json(arguments.output, result)
            code = 0
        elif arguments.command == "refine-cases":
            from .refinement import refine_case_package
            result = refine_case_package(arguments.dataset, load_settings(arguments.config), arguments.run_dir,
                                         target=arguments.target, resume=arguments.resume)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "refine-collected":
            from .refinement import refine_collected_run
            result = refine_collected_run(arguments.parent_run, load_settings(arguments.config), arguments.run_dir,
                                          target=arguments.target, resume=arguments.resume)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "audit-bone-sources":
            from .bone_source_audit import BoneSourceAuditConfig, audit_bone_sources
            config = BoneSourceAuditConfig.model_validate(yaml.safe_load(Path(arguments.config).read_text()) or {})
            result = audit_bone_sources(config, arguments.output, resume=arguments.resume,
                                        continue_from=arguments.continue_from)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "study-cohort-bindings":
            from .cohort_binding_study import study_cohort_bindings
            result = study_cohort_bindings(arguments.parent_run, load_settings(arguments.config), arguments.run_dir,
                                           source_ids=arguments.source_id, resume=arguments.resume)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "audit-bone-supervision":
            from .supervision_audit import audit_supervision
            result = audit_supervision(arguments.index, arguments.output, resume=arguments.resume)
            code = 0
        elif arguments.command == "verify-supervision-audit":
            from .supervision_audit import verify_supervision_audit
            result = verify_supervision_audit(arguments.audit)
            code = 0
        elif arguments.command == "run-bone-trial":
            from .bone_trial import run_bone_trial
            continuation = {"continue_from": arguments.continue_from} if arguments.continue_from is not None else {}
            result = run_bone_trial(arguments.audit_root, arguments.task_file.read_text(),
                                    load_settings(arguments.config), arguments.run_dir, resume=arguments.resume,
                                    **continuation)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "run-bone-diagnosis":
            from .bone_diagnosis import load_config, run_bone_diagnosis
            config = load_config(arguments.config)
            if arguments.target_cases is not None:
                config = type(config).model_validate({**config.model_dump(), "target_cases": arguments.target_cases})
            result = run_bone_diagnosis(config, arguments.task_file.read_text(), arguments.run_dir,
                                        resume=arguments.resume)
            if arguments.processor is not None and result["accepted_cases"]:
                from .diagnosis_framework import verify_diagnosis_frameworks
                preprocessing = verify_diagnosis_frameworks(arguments.run_dir / "dataset", arguments.processor,
                    arguments.preprocessing_output or arguments.run_dir / "framework-preprocessing",
                    arguments.trl_python, arguments.llamafactory_python)
                result = {"build": result, "preprocessing": preprocessing,
                          "status": "complete" if result["status"] == "complete" and preprocessing["status"] == "passed" else "partial"}
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "expand-bone-diagnosis":
            from .bone_diagnosis_expansion import load_config, expand_bone_diagnosis
            config = load_config(arguments.config)
            if arguments.target_cases is not None:
                config = type(config).model_validate({**config.model_dump(), "target_cases": arguments.target_cases})
            result = expand_bone_diagnosis(config, arguments.task_file.read_text(), arguments.run_dir,
                                        resume=arguments.resume)
            if arguments.processor is not None and result["accepted_cases"]:
                from .diagnosis_framework import verify_diagnosis_frameworks
                preprocessing = verify_diagnosis_frameworks(arguments.run_dir / "dataset", arguments.processor,
                    arguments.preprocessing_output or arguments.run_dir / "framework-preprocessing",
                    arguments.trl_python, arguments.llamafactory_python)
                result = {"build": result, "preprocessing": preprocessing,
                          "status": "complete" if result["status"] == "complete" and preprocessing["status"] == "passed" else "partial"}
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "prepare-ct-reference":
            from .ct_reference import prepare_ct_reference
            result = prepare_ct_reference(arguments.raw_dir, arguments.output, max_slices=arguments.max_slices)
            code = 0
        elif arguments.command == "verify-ct-reference":
            from .ct_reference import verify_ct_reference
            result = verify_ct_reference(arguments.prepared)
            code = 0
        elif arguments.command == "audit-seg-references":
            from .seg_references import audit_seg_references
            # A report must not replace evidence, an old audit, or a symlink target.
            output = arguments.output.absolute()
            if output.exists() or output.is_symlink() or any(p.is_symlink() for p in output.parents):
                raise ValueError("SEG report requires a new file with nonsymlink parents")
            result = audit_seg_references(arguments.seg,
                json.loads(arguments.series_metadata.read_text(encoding="utf-8")),
                json.loads(arguments.sop_inventory.read_text(encoding="utf-8"))
                    if arguments.sop_inventory else None)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
                stream.write("\n")
            code = 0 if result["status"] == "references_validated" else 2
        elif arguments.command == "build-uls-voi-trial":
            from .uls_voi_trial import build_trial
            result = build_trial(arguments.source, arguments.output)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "verify-uls-voi-trial":
            from .uls_voi_trial import verify_trial
            result = verify_trial(arguments.source, arguments.trial)
            code = 0
        elif arguments.command == "verify-uls-voi-frameworks":
            from .uls_voi_framework import validate_trial_frameworks
            result = validate_trial_frameworks(arguments.source, arguments.trial, arguments.processor,
                arguments.output, arguments.trl_python, arguments.llamafactory_python,
                batch_size=arguments.batch_size, timeout=arguments.timeout)
            code = 0
        elif arguments.command == "build-uls-voi-batch":
            from .uls_voi_batch import build_batch
            result = build_batch(arguments.acquisition, arguments.candidates, arguments.official_split,
                arguments.benchmark_manifest, arguments.output)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "verify-uls-voi-batch":
            from .uls_voi_batch import verify_batch
            result = verify_batch(arguments.acquisition, arguments.candidates, arguments.official_split,
                arguments.benchmark_manifest, arguments.package)
            code = 0
        elif arguments.command == "verify-uls-voi-batch-frameworks":
            from .uls_voi_batch_framework import validate_batch_frameworks
            result = validate_batch_frameworks(arguments.acquisition, arguments.candidates, arguments.official_split,
                arguments.benchmark_manifest, arguments.package, arguments.processor, arguments.output,
                arguments.trl_python, arguments.llamafactory_python,
                batch_size=arguments.batch_size, timeout=arguments.timeout)
            code = 0
        elif arguments.command in {"evaluate-uls-voi-quality", "verify-uls-voi-quality"}:
            from .uls_voi_quality import run_quality, verify_quality
            inputs = (arguments.acquisition, arguments.candidates, arguments.official_split,
                      arguments.benchmark_manifest, arguments.package, arguments.run_dir,
                      load_settings(arguments.config))
            if arguments.command == "evaluate-uls-voi-quality":
                result = run_quality(*inputs, resume=arguments.resume)
                code = 0 if result["status"] == "complete" else 2
            else:
                result = verify_quality(*inputs)
                code = 0
        elif arguments.command in {"evaluate-uls-voi-boundary", "verify-uls-voi-boundary"}:
            from .uls_voi_boundary import run_tight_quality, verify_tight_quality
            inputs = (arguments.acquisition, arguments.candidates, arguments.official_split,
                      arguments.benchmark_manifest, arguments.package, arguments.run_dir,
                      load_settings(arguments.config))
            comparison_inputs = {"baseline_run": arguments.baseline_run,
                                 "baseline_settings": load_settings(arguments.baseline_config)}
            if arguments.command == "evaluate-uls-voi-boundary":
                result = run_tight_quality(*inputs, **comparison_inputs, resume=arguments.resume)
                code = 0 if result["status"] == "complete" else 2
            else:
                result = verify_tight_quality(*inputs, **comparison_inputs)
                code = 0
        elif arguments.command == "build-uls-voi-seeded":
            from .uls_voi_seeded import build_seeded
            result = build_seeded(arguments.acquisition, arguments.candidates, arguments.official_split,
                arguments.benchmark_manifest, arguments.parent_package, arguments.output)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "verify-uls-voi-seeded":
            from .uls_voi_seeded import verify_seeded
            result = verify_seeded(arguments.acquisition, arguments.candidates, arguments.official_split,
                arguments.benchmark_manifest, arguments.parent_package, arguments.package)
            code = 0
        elif arguments.command == "verify-uls-voi-seeded-frameworks":
            from .uls_voi_seeded_framework import validate_seeded_frameworks
            result = validate_seeded_frameworks(arguments.acquisition, arguments.candidates, arguments.official_split,
                arguments.benchmark_manifest, arguments.parent_package, arguments.package, arguments.processor,
                arguments.output, arguments.trl_python, arguments.llamafactory_python,
                batch_size=arguments.batch_size, timeout=arguments.timeout)
            code = 0
        elif arguments.command in {"evaluate-uls-voi-seeded-quality", "verify-uls-voi-seeded-quality"}:
            from .uls_voi_seeded_quality import run_seeded_quality, verify_seeded_quality
            inputs = (arguments.acquisition, arguments.candidates, arguments.official_split,
                arguments.benchmark_manifest, arguments.parent_package, arguments.package,
                arguments.run_dir, load_settings(arguments.config))
            if arguments.command == "evaluate-uls-voi-seeded-quality":
                result = run_seeded_quality(*inputs, resume=arguments.resume)
                code = 0 if result["status"] == "complete" else 2
            else:
                result = verify_seeded_quality(*inputs)
                code = 0
        elif arguments.command in {"audit-uls-voi-display", "verify-uls-voi-display"}:
            from .uls_voi_display_audit import audit_display, verify_display
            inputs = (arguments.acquisition, arguments.candidates, arguments.official_split,
                arguments.benchmark_manifest, arguments.parent_package, arguments.package,
                arguments.output)
            result = audit_display(*inputs) if arguments.command == "audit-uls-voi-display" else verify_display(*inputs)
            code = 0
        elif arguments.command in {"build-uls-voi-tail-display", "verify-uls-voi-tail-display"}:
            from .uls_voi_tail_display import build_tail_display, verify_tail_display
            inputs = (arguments.acquisition, arguments.candidates, arguments.official_split,
                arguments.benchmark_manifest, arguments.parent_package, arguments.seeded_package)
            if arguments.command == "build-uls-voi-tail-display":
                result = build_tail_display(*inputs, arguments.output)
                code = 0 if result["status"] == "complete" else 2
            else:
                result = verify_tail_display(*inputs, arguments.package)
                code = 0
        elif arguments.command == "verify-uls-voi-tail-frameworks":
            from .uls_voi_tail_framework import validate_tail_frameworks, verify_tail_frameworks
            inputs = (arguments.acquisition, arguments.candidates, arguments.official_split,
                arguments.benchmark_manifest, arguments.parent_package, arguments.seeded_package,
                arguments.package, arguments.processor, arguments.output)
            if arguments.verify_saved:
                result = verify_tail_frameworks(*inputs, batch_size=arguments.batch_size,
                    trl_python=arguments.trl_python, lf_python=arguments.llamafactory_python)
            else:
                result = validate_tail_frameworks(*inputs, arguments.trl_python, arguments.llamafactory_python,
                    batch_size=arguments.batch_size, timeout=arguments.timeout)
            code = 0
        elif arguments.command == "build-labels":
            from .source_recipes import build_source_dataset
            result = build_source_dataset(arguments.index, arguments.run_dir,
                target=arguments.target, seed=arguments.seed, recipes=arguments.recipe,
                benchmark_manifest=arguments.benchmark_manifest, resume=arguments.resume)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "build-localization":
            from .localization import build_localization_dataset
            result = build_localization_dataset(arguments.index, arguments.run_dir,
                target=arguments.target, seed=arguments.seed,
                benchmark_manifest=arguments.benchmark_manifest, resume=arguments.resume)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "build-detection":
            from .detection_pipeline import build_detection_dataset
            result = build_detection_dataset(arguments.positive_package, arguments.index, arguments.run_dir,
                absence_audit=arguments.absence_audit, positive_target=arguments.positive_target,
                negative_target=arguments.negative_target, seed=arguments.seed,
                benchmark_manifest=arguments.benchmark_manifest, resume=arguments.resume)
            code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "score-localization":
            from .localization_scoring import score_localization_package
            result = score_localization_package(arguments.dataset, arguments.predictions, arguments.output)
            code = 0
        elif arguments.command == "score-detection":
            from .detection_scoring import score_detection_files
            result = score_detection_files(arguments.references, arguments.predictions, arguments.output)
            code = 0
        elif arguments.command == "score-detection-package":
            from .detection_package_scoring import score_detection_package
            result = score_detection_package(arguments.dataset, arguments.predictions, arguments.output)
            code = 0
        elif arguments.command == "verify-frameworks":
            from .framework_validation import validate_frameworks
            result = validate_frameworks(arguments.dataset, arguments.processor, arguments.output,
                arguments.trl_python, arguments.llamafactory_python, arguments.max_samples, arguments.timeout,
                arguments.batch_size)
            code = 0 if result["status"] == "passed" else 2
        elif arguments.command == "benchmark":
            from .benchmark import prepare_vqarad, evaluate_benchmark
            if arguments.benchmark_command == "acquire-graz-reserve":
                from .graz_positive_reserve import acquire_positive_reserve
                result = acquire_positive_reserve(arguments.reserved, arguments.production_identities,
                    arguments.output, resume=arguments.resume)
                code = 0
            elif arguments.benchmark_command == "verify-graz-positive-reserve":
                from .graz_positive_reserve import verify_positive_reserve
                result = verify_positive_reserve(arguments.prepared)
                code = 0
            elif arguments.benchmark_command == "prepare-localization":
                from .localization_benchmark import prepare_localization_benchmark
                result = prepare_localization_benchmark(arguments.parent, arguments.output)
                code = 0
            elif arguments.benchmark_command == "verify-localization":
                from .localization_benchmark import verify_localization_benchmark
                result = verify_localization_benchmark(arguments.prepared)
                code = 0
            elif arguments.benchmark_command == "evaluate-localization":
                from .localization_evaluation import evaluate_localization
                result = evaluate_localization(arguments.prepared, arguments.run_dir,
                    load_settings(arguments.config), split=arguments.split, resume=arguments.resume)
                code = 0 if result["status"] == "complete" else 2
            elif arguments.benchmark_command == "evaluate-detection":
                from .detection_evaluation import evaluate_detection
                result = evaluate_detection(arguments.prepared, arguments.run_dir,
                    load_settings(arguments.config), split=arguments.split, resume=arguments.resume)
                code = 0 if result["status"] == "complete" else 2
            elif arguments.benchmark_command == "prepare-claims":
                from .claims_benchmark import prepare_claim_benchmark
                from .models import EvidenceRecord
                from .storage import read_json, digest
                inputs = read_json(arguments.inputs)
                base = arguments.inputs.resolve().parent
                records, xml_paths = [], {}
                for row in inputs:
                    record = EvidenceRecord.model_validate(row["record"], strict=True)
                    for image in record.images:
                        image.path = str((base / image.path).resolve())
                    for item in record.metadata.get("image_provenance", []):
                        item["original_path"] = str((base / item["original_path"]).resolve())
                    records.append(record)
                    xml_paths[record.id] = (base / row["xml_path"]).resolve()
                result = prepare_claim_benchmark(records, xml_paths, arguments.output,
                    TaskSpec.model_validate(read_json(arguments.task), strict=True),
                    provenance={"kind": "supplied_original_xml_and_images", "inputs_sha256": digest(inputs)})
                code = 0
            elif arguments.benchmark_command == "verify-claims":
                from .claims_benchmark import verify_claim_benchmark
                result = verify_claim_benchmark(arguments.prepared)
                code = 0
            elif arguments.benchmark_command == "evaluate-claims":
                from .claims_benchmark import evaluate_claim_benchmark
                result = evaluate_claim_benchmark(arguments.prepared, arguments.run_dir,
                    load_settings(arguments.config), max_cases=arguments.max_cases)
                code = 0 if result["status"] == "complete" else 2
            elif arguments.benchmark_command == "prepare":
                result = prepare_vqarad(arguments.output, seed=arguments.seed)
                code = 0 if result["status"] == "prepared" else 2
            elif arguments.benchmark_command == "prepare-fracatlas":
                from .fracatlas_benchmark import prepare_fracatlas_benchmark
                result = prepare_fracatlas_benchmark(arguments.raw_dir, arguments.output, seed=arguments.seed)
                code = 0 if result["status"] == "prepared" else 2
            elif arguments.benchmark_command == "prepare-graz":
                from .graz_benchmark import prepare_graz_benchmark
                result = prepare_graz_benchmark(arguments.raw_dir, arguments.output,
                    production_identities=arguments.production_identities, work_dir=arguments.work_dir)
                code = 0 if result["status"] == "prepared" else 2
            elif arguments.benchmark_command == "verify-graz":
                from .graz_benchmark import verify_graz_preparation
                result = verify_graz_preparation(arguments.prepared)
                code = 0
            elif arguments.benchmark_command == "reserve-graz":
                from .graz_patient_reserve import freeze_graz_patient_reserve
                result = freeze_graz_patient_reserve(arguments.source_root, arguments.output)
                code = 0
            elif arguments.benchmark_command == "verify-graz-reserve":
                from .graz_patient_reserve import verify_graz_patient_reserve
                result = verify_graz_patient_reserve(arguments.reserved)
                code = 0
            elif arguments.benchmark_command == "merge-identities":
                from .benchmark_identity import merge_identity_manifests
                result = merge_identity_manifests(arguments.manifests, arguments.output)
                code = 0
            else:
                result = evaluate_benchmark(arguments.prepared, arguments.run_dir,
                    load_settings(arguments.config), max_cases=arguments.max_cases, split=arguments.split)
                code = 0 if result["status"] == "complete" else 2
        elif arguments.command == "demo":
            from .demo import FixtureRunner, collect_fixture
            from .pipeline import build
            result = build("Exercise synthetic fixture pipeline", Settings(cleaner="builtin"),
                           arguments.run_dir or new_run("fixture"), runner=FixtureRunner(),
                           collector=collect_fixture, validation_mode="fixture")
            code = 0
        elif arguments.command == "discover":
            from .sources import collect_sources
            from .storage import RunLock
            settings = load_settings(arguments.config)
            root = (arguments.run_dir or new_run("discovery")).resolve()
            with RunLock(root):
                if (root / "discovery.json").exists():
                    raise ValueError("Discovery result already exists; select a new run directory")
                task = TaskSpec(description="; ".join(arguments.query), queries=arguments.query,
                                modality=arguments.modality, population=arguments.population)
                records, issues = collect_sources(task, settings, root / "sources")
                result = {"stage": "source_discovery_only", "records": [r.model_dump(mode="json") for r in records],
                          "issues": issues, "record_count": len(records), "run_dir": str(root)}
                write_json(root / "discovery.json", result)
            result = {k: v for k, v in result.items() if k != "records"}
            code = 0 if records else 2
        else:
            from .pipeline import build
            if arguments.resume and arguments.run_dir is None:
                raise ValueError("--resume requires the original --run-dir")
            task = arguments.task_file.read_text(encoding="utf-8") if arguments.task_file else arguments.task
            settings = load_settings(arguments.config)
            if arguments.benchmark_manifest:
                settings.benchmark_manifest = str(arguments.benchmark_manifest.resolve())
            result = build(task, settings, arguments.run_dir or new_run(),
                           overrides={"target_count": arguments.target, "language": arguments.language,
                                      "modality": arguments.modality, "disease": arguments.disease,
                                      "population": arguments.population},
                           resume=arguments.resume, evidence_first=arguments.evidence_first)
            code = 0 if result["status"] == "complete" else 2
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return code
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
