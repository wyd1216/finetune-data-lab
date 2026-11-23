"""Add exact anatomical-site metastasis reports to the frozen PETWB release."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import shutil
import tempfile
from time import monotonic
from zipfile import BadZipFile

import httpx

import build_petwb_bone_rrg as base


VERSION = "petwb-bone-rrg-v2"
SITE = re.compile(
    r"(?:股骨|肱骨|胫骨|腓骨|前臂骨|肩胛骨|锁骨|胸骨|耻骨|坐骨|髋臼|髂骨|骶骨|"
    r"骶椎|椎体|椎弓|棘突|横突|椎板|椎弓根|肋骨|前肋|后肋|侧肋|顶骨|额骨|枕骨|颅骨|骨盆)"
    r"(?:上段|下段|近端|远端|上端|下端|大转子|小转子|颈|头|结节|翼|左侧份|右侧份|左侧|右侧|"
    r"附件|骨髓腔|\s|[（(][CTLSctls\d‐–－-]{1,10}[）)])*"
    r"(?:多发|多处|广泛)?转移(?:瘤|灶)?"
)
EXCLUDED = re.compile(
    base.UNCERTAIN.pattern + r"|除外|不支持|未发现|没有|(?:^|[，,、])\s*无|曾诊断|曾有|淋巴结|软组织转移"
)


def select(reports, parent_decisions):
    decisions = {}
    for study, (findings, impression) in reports.items():
        if study in parent_decisions or base.BONE.search(impression):
            continue
        matches = [part for part in re.split(r"[。；;\r\n]", impression) if SITE.search(part)]
        if not matches:
            continue
        if not findings.strip():
            decisions[study] = "empty_report"
        elif all(EXCLUDED.search(part.strip()) for part in matches):
            decisions[study] = "indeterminate_bone_site_mention"
        elif base.PRIOR.search(findings) or base.PRIOR.search(impression):
            decisions[study] = "prior_comparison"
        else:
            decisions[study] = "accepted"
    return decisions


def existing_studies(parent, stage, pairs, expected):
    by_id = {}
    for key in sorted(expected):
        src = parent / "studies" / key
        target = stage / "studies" / key
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=stage.parent) as scratch:
                temp = Path(scratch) / src.name
                shutil.copytree(src, temp)
                temp.rename(target)
        receipt = base.read_json(target / "receipt.json")
        base.require(receipt == base.read_json(src / "receipt.json"), "Inherited receipt changed")
        by_id[src.name] = base.verify_members(target, receipt, pairs[src.name])
    base.require(set(by_id) == set(expected), "Inherited studies incomplete")
    return by_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--publish", type=Path)
    parser.add_argument("--plan-only", action="store_true", help="Plan inherited and additional exams using metadata only")
    args = parser.parse_args()
    if args.plan_only and args.publish:
        parser.error("--plan-only and --publish cannot be combined")
    with base.RunLock(args.run):
        started = monotonic()
        work = args.run
        stage = work / "dataset"
        if args.publish:
            base.require(not args.publish.exists(), "Publication path already exists")
        parent_path = args.parent / "manifest.json"
        manifest = base.read_json(parent_path)
        parent_sha = base.sha(parent_path)
        parent_validation = base.read_json(args.parent.with_suffix(".validation.json"))
        base.require(manifest["release"] == base.NAME and parent_validation["status"] == "passed" and
                     parent_validation["manifest_sha256"] == parent_sha, "Unexpected parent release or validation")
        parent_audit = base.read_json(args.parent / "audit.json")
        base.require(base.digest(parent_audit["frozen_split"]) == manifest["split_manifest_sha256"],
                     "Inherited split hash mismatch")
        parent = {"release": base.NAME, "manifest_sha256": parent_sha, "split": parent_audit["frozen_split"]}
        base.require(not parent_audit["downloads_failed"], "Parent has incomplete downloadable studies")

        source, files, reports, pairs, ends, index = base.source_inputs(work, args.source_cache)
        base.require(all(manifest["source_files"][name]["checksum"] == files[name]["checksum"]
                         for name in manifest["source_files"]), "Continuation source versions changed")
        base.require(set(reports) == set(pairs) and len(reports) == manifest["paired_source_rows"],
                     "Unmatched source reports and ZIP entries")

        inherited = parent_audit["text_decisions"]
        base.require(inherited == base.original_decisions(reports), "Parent text decisions differ from pinned reports")
        decisions = select(reports, inherited)
        accepted = [study for study, decision in decisions.items() if decision == "accepted"]
        all_decisions = {**inherited, **decisions}
        base.require(base.frozen_split(inherited) == parent["split"], "Parent text decisions and frozen split disagree")
        plan = base.acquisition_plan(all_decisions, pairs, ends, files, parent=parent)
        parent_studies = base.staging_studies(args.parent, inherited)
        base.require(set(parent["split"]) <= parent_studies, "Parent lacks a frozen eligible study")
        reuse = set(plan["scheduled_studies"]) & parent_studies
        additions = set(plan["scheduled_studies"]) - reuse
        plan.update(reuse_from_parent=sorted(reuse), new_source_downloads=sorted(additions),
                    additional_range_bytes=sum(high - low for low, high in
                                               (base.study_range(pairs[k], ends) for k in additions)))
        base.freeze_plan(work, plan)
        base.write_json(work / "selection.json", {"parent_manifest_sha256": parent_sha, "decisions": decisions})
        print(f"New anatomical-site selection: {len(accepted)} eligible of {len(decisions)} matched", flush=True)
        if args.plan_only:
            return
        (work / "ranges").mkdir(exist_ok=True)
        (stage / "studies").mkdir(parents=True, exist_ok=True)
        local = base.staging_studies(stage, all_decisions)
        planned = monotonic()
        failures = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            jobs = {pool.submit(base.fetch_study, key, pairs[key], ends, index, stage): key
                    for key in sorted((additions | local) - reuse)}
            receipts = existing_studies(args.parent, stage, pairs, reuse)
            for job in as_completed(jobs):
                key = jobs[job]
                try:
                    receipts[key] = job.result()
                    print(f"Verified new original CT/PET pair: {key}", flush=True)
                except (OSError, EOFError, ValueError, BadZipFile, httpx.HTTPError) as exc:
                    failures[key] = f"{type(exc).__name__}: {exc}"
                    print(f"Pair failed {key}: {failures[key]}", flush=True)
        result = base.deliver(stage, all_decisions, receipts, failures, source, files, reports,
                             version=VERSION, parent=parent, plan=plan)
        for split in ("validation", "test"):
            base.require(result["index_sha256"][f"{split}.jsonl"] == manifest["index_sha256"][f"{split}.jsonl"],
                         "Continuation changed a holdout file")
        base.record_yield(work, stage, result, additions - local, started, planned)
        if args.publish:
            base.require(result["net_new_accepted_exams"] > 0, "No eligible new study to publish")
            stage.rename(args.publish)
        base.write_json(work / "result.json", result)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
