"""Verify and export frozen bone-tumor and bone-metastasis volumetric holdouts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

from build_petwb_bone_rrg import require, sha, volume_header
from build_public_cancerverse_bone import (
    CLAUSE, COMPARISON, DIRECT, EVIDENCE_SITE, INDICATION, UNCERTAIN, VERTEBRAL, VERTEBRAL_UNCERTAIN, REV, split_for,
)
from finetune_data_lab.storage import RunLock, digest, read_json, write_json


VERSION = "bone-rrg-3d-holdout-1"
EXPANDED_VERSION = "bone-rrg-3d-holdout-2"
CT_METASTASIS = "cancerverse-bone-nc-v1"
CT_ASSETS = ("cancerverse-vertebral-hemangioma-nc-v1", "cancerverse-primary-bone-addon-nc-v1")
PETCT_ASSET = "petwb-bone-rrg-v2"
ASSETS = CT_ASSETS + (PETCT_ASSET,)
METASTASIS_PREFIX = "bone_metastasis-"
CT_PREFIX = "primary_benign_vertebral_hemangioma-"
PARTITIONS = ("train", "validation", "test")
SITES = re.compile(r"\b(?:(thoracic|lumbar) vertebra\s*|([TL](?:WK)?)\s*)(\d{1,2})\b", re.I)
ORGAN_CONFLICT = re.compile(r"\b(?:hepatic|liver)\b", re.I)
FUNCTIONAL_IMAGING = re.compile(r"\b(?:PSMA|FDG|SUV|tracer|PET)\b|uptake", re.I)
# These boundaries isolate an asserted current finding from a comparison or another organ.
CURRENT_METASTASIS_SPANS = tuple(re.compile(pattern, re.I) for pattern in (
    r"^Increased sclerosis of (osseous metastases of the axial and appendicular skeleton) since \d",
    r"^Persistent (diffuse osteolytic sclerotic metastases in the osseous structures) with multiple constant",
    r"\band (a single bone metastasis with soft tissue component in the \d+th rib lateral (?:left|right)) of an unknown primary\b",
))


def read_lines(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def safe(root, path):
    relative = Path(path)
    require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe source member path")
    result = root / relative
    require(result.resolve(strict=True).is_relative_to(root.resolve()) and result.is_file(), "Missing contained source member")
    return result


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def load_source(dataset, name):
    root = dataset / "source" / name
    manifest = read_json(root / "manifest.json")
    is_ct = name != PETCT_ASSET
    if is_ct:
        require(manifest["version"] == name and manifest["revision"] == REV and manifest["license"] == "CC-BY-NC-ND-4.0",
                "Invalid CancerVerse source version")
        pinned_files = manifest["jsonl_sha256"]
        get_partition = lambda file: file.removesuffix(".jsonl").rsplit("-", 1)[-1]
    else:
        require(manifest["release"] == name, "Invalid PETWB source version")
        pinned_files = manifest["index_sha256"]
        frozen = read_json(root / "audit.json")["frozen_split"]
        require(digest(frozen) == manifest["split_manifest_sha256"], "Changed PETWB source partition")
        get_partition = lambda file: file.removesuffix(".jsonl")
    result = []
    for name, checksum in sorted(pinned_files.items()):
        path = safe(root, name)
        require(sha(path) == checksum, "Frozen source JSONL checksum does not match")
        for row in read_lines(path):
            partition = get_partition(name)
            patient = row["source_patient_group" if is_ct else "patient_group"]
            if partition in PARTITIONS:
                previous = split_for(patient) if is_ct else frozen[row["study_id"]]
                require(previous == partition, "Source patient/exam split mismatch")
            result.append((name, partition, patient, row))
    return result


def ct_evidence(row):
    require(row["source_diagnosis"] == "vertebral_hemangioma" and row["comparison_present"] is False,
            "CT is outside frozen current-exam hemangioma cohort")
    raw = row["report"]
    require(hashlib.sha256(raw.encode()).hexdigest() == row["report_sha256"], "Changed CT clinical text")
    quotes = [row["source_quote"]] if row.get("source_quote") else [part.strip() for part in CLAUSE.split(raw)
        if VERTEBRAL.search(part) and not any(rule.search(part) for rule in (INDICATION, UNCERTAIN, VERTEBRAL_UNCERTAIN))]
    if len(quotes) != 1:
        return None, "ambiguous_source_binding"
    quote = quotes[0]
    require(quote in raw, "CT quotation is not part of the published report")
    if ORGAN_CONFLICT.search(quote):
        return None, "organ_and_vertebral_scope_conflict"
    levels = []
    for match in SITES.finditer(quote):
        zone, abbreviation, number = match.groups()
        letter = (zone or abbreviation)[0].upper()
        if not 1 <= int(number) <= (12 if letter == "T" else 5):
            return None, "invalid_or_ambiguous_vertebral_level"
        levels.append(letter + number)
    plural = bool(re.search(r"(?i)\bh[ae]+mangiomas\b", quote))
    impression = "Vertebral hemangiomas" if plural else "Vertebral hemangioma"
    if levels:
        impression += " at " + ", ".join(dict.fromkeys(levels))
    qualifiers = [name for name in ("atypical", "ossified") if re.search(rf"\b{name}\b", quote, re.I)]
    if qualifiers:
        impression += " (" + ", ".join(qualifiers) + ")"
    return (quote, impression + ".", levels, qualifiers), None


def metastasis_evidence(row):
    require(row["cohort"] == "bone_metastasis" and row["comparison_present"] is False,
            "CT is outside the original bone metastasis acquisition cohort")
    report = row["report"]
    require(hashlib.sha256(report.encode()).hexdigest() == row["report_sha256"], "Changed CT clinical text")
    excerpts = []
    for part in CLAUSE.split(report):
        clause = part.strip(" \t-·•")
        if not clause or INDICATION.search(clause) or FUNCTIONAL_IMAGING.search(clause):
            continue
        match = next((match for rule in CURRENT_METASTASIS_SPANS if (match := rule.search(clause))), None)
        # Treat the bounded source phrase as the target; comparison, treatment response and
        # unrelated lesions are outside the quoted span.
        excerpt = match.group(1) if match else clause
        if (not DIRECT.search(excerpt) or not EVIDENCE_SITE.search(excerpt) or UNCERTAIN.search(excerpt)
                or COMPARISON.search(excerpt) or re.search(r"\b(?:since|persistent|constant|previously|preexisting)\b", excerpt, re.I)):
            continue
        excerpts.append(excerpt)
    if len(excerpts) != 1:
        reason = "functional_imaging_evidence_excluded" if not excerpts and FUNCTIONAL_IMAGING.search(report) else "no_unique_current_ct_bone_evidence"
        return None, reason
    excerpt, = excerpts
    require(excerpt in report, "CT target is not a contiguous span of the published report")
    findings = excerpt[0].upper() + excerpt[1:].rstrip(".") + "."
    impression = "Osseous metastases." if re.search(r"\bmetastases\b", excerpt, re.I) else "Osseous metastasis."
    return (findings, impression, excerpt), None


def bind_files(root, asset, row, source_root, used_volumes):
    is_ct = asset != PETCT_ASSET
    paths = row["images"]
    require(len(paths) > 0 and len({Path(p).parent for p in paths}) == 1, "Missing or inconsistent exam image inventory")
    original_receipt = str(Path(paths[0]).parent / "receipt.json")
    base = Path("volumes") / asset / row["study_id"]
    require(re.fullmatch(r"[A-Za-z0-9_-]+", row["study_id"]), "Unsafe study ID")
    root_receipt = root / base / "receipt.json"
    if source_root is not None:
        root_receipt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(safe(source_root, original_receipt), root_receipt)
    receipt = read_json(root_receipt)
    require(receipt["study_id"] == row["study_id"], "Receipt matched to wrong exam")
    if is_ct:
        require(receipt["report_sha256"] == row["report_sha256"] and
                set(receipt["volumes"]) == {item["id"] for item in row["source_volumes"]} ==
                {Path(p).name.removesuffix(".nii.gz") for p in paths}, "CT exam phases or report receipt mismatch")
    else:
        require([Path(p).name for p in paths] == ["ct.nii.gz", "pet.nii.gz"] and row["modalities"] == ["CT", "PET"],
                "PET/CT volume order or extent missing")
    volumes = []
    for item in paths:
        name = Path(item).name
        relative = base / name
        path = root / relative
        pin = receipt["volumes"][name.removesuffix(".nii.gz")] if is_ct else receipt["files"][name]
        checksum = pin["source_sha256" if is_ct else "sha256"]
        if source_root is not None:
            shutil.copyfile(safe(source_root, item), path)
        require(path.stat().st_size == pin["bytes"] and sha(path) == checksum and checksum not in used_volumes,
                "Shared, corrupt or unpinned volume")
        used_volumes.add(checksum)
        geometry = volume_header(path)
        volumes.append({"path": relative.as_posix(), "modality": "CT" if is_ct or name == "ct.nii.gz" else "PET",
                        "phase": pin.get("phase"), "sha256": checksum, "geometry": geometry})
    return volumes, (base / "receipt.json").as_posix()


def assemble(root, source_roots=None, *, version=VERSION):
    rows, labels, clinical, ignored = [], [], [], []
    partitions = defaultdict(set)
    seen_volumes = set()
    for asset in release_assets(version):
        for file, partition, patient, row in load_source(root, asset):
            family = "PETWB-REP" if asset == PETCT_ASSET else "CancerVerse"
            if partition in PARTITIONS:
                partitions[(family, patient)].add(partition)
            if partition not in ("validation", "test"):
                continue
            if asset in CT_ASSETS and not file.startswith(CT_PREFIX):
                continue
            if asset == CT_METASTASIS and not file.startswith(METASTASIS_PREFIX):
                continue
            if asset in CT_ASSETS:
                evidence, reason = ct_evidence(row)
                if evidence is None:
                    ignored.append({"asset": asset, "split": partition, "study_id": row["study_id"], "reason": reason})
                    continue
                findings, impression, levels, qualifiers = evidence
                scope, reference, language = "primary_vertebral_hemangioma", "published_report_excerpt_and_derived_summary", "en"
                category, license_name = "vertebral hemangioma", "CC-BY-NC-ND-4.0"
                original = {"published_report": row["report"], "findings_evidence": findings}
            elif asset == CT_METASTASIS:
                evidence, reason = metastasis_evidence(row)
                if evidence is None:
                    ignored.append({"asset": asset, "split": partition, "study_id": row["study_id"], "reason": reason})
                    continue
                findings, impression, quote = evidence
                levels, qualifiers = [], []
                scope, reference, language = "bone_metastasis", "published_report_excerpt_and_derived_summary", "en"
                category, license_name = "bone metastasis", "CC-BY-NC-ND-4.0"
                original = {"published_report": row["report"], "findings_evidence": quote}
            else:
                findings, impression = row["findings"], row["impression"]
                require(findings.strip() and impression.strip() and row["reference"] == "deidentified_original_clinical_report",
                        "Missing native PET/CT report sections")
                levels, qualifiers = [], []
                scope, reference, language = "bone_metastasis", "deidentified_original_clinical_report", "zh"
                category, license_name = "bone metastasis", "CC-BY-4.0"
                original = {"original_findings": findings, "original_impression": impression}
            volumes, receipt = bind_files(root, asset, row, source_roots[asset] if source_roots else None, seen_volumes)
            base = {"source_id": f"{family}:{row['study_id']}", "patient_id": f"{family}:{patient}", "exam_id": row["study_id"],
                    "split": partition, "task_scope": scope, "input_scope": "all_published_3d_volumes"}
            headings = ("Findings", "Impression") if language == "en" else ("影像所见", "诊断印象")
            rows.append(base | {"images": [v["path"] for v in volumes], "modalities": [v["modality"] for v in volumes],
                "findings": findings, "impression": impression, "report": f"{headings[0]}: {findings}\n{headings[1]}: {impression}",
                "report_language": language, "report_source": reference})
            labels.append(base | {"source_reference": {"category": category, "reference_type": reference,
                "vertebral_levels": levels, "report_qualifiers": qualifiers}, "lesion_annotation": {
                "bbox_xyxy_px": None, "mask": None, "patient_laterality": None, "physical_size_mm": None},
                "acquisition": {"volumes": volumes, "receipt": receipt}, "source": {"asset": asset, "family": family, "license": license_name}})
            clinical.append(base | original)
    require(all(len(parts) == 1 for parts in partitions.values()), "Source patient appears in multiple partitions")
    require(len(rows) == len({row["patient_id"] for row in rows}) == len({row["source_id"] for row in rows}),
            "Repeated patient or study in holdout")
    counts = {p: sum(row["split"] == p for row in rows) for p in PARTITIONS}
    summary = {"purpose": "evaluation_only", "splits": counts, "source_patient_groups": len(rows),
               "scope_counts": {p: dict(Counter(r["task_scope"] for r in rows if r["split"] == p)) for p in ("validation", "test")},
               "volume_files": len(seen_volumes), "excluded": dict(Counter(r["reason"] for r in ignored)),
               "framework_preprocessing_verified": False, "training_started": False}
    payloads = {"accepted.jsonl": jsonl(rows), "labels.jsonl": jsonl(labels), "clinical_evidence.jsonl": jsonl(clinical),
                "quarantine.jsonl": jsonl(ignored)}
    payloads.update({f"{p}.jsonl": jsonl(row for row in rows if row["split"] == p) for p in PARTITIONS})
    return payloads, summary


def release_assets(version):
    require(version in (VERSION, EXPANDED_VERSION), "Invalid holdout release version")
    return ASSETS if version == VERSION else (*ASSETS, CT_METASTASIS)


def verify(root):
    manifest = read_json(root / "manifest.json")
    files = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
    version = manifest["contract"]
    release_assets(version)
    require(manifest["scope"] == "local_noncommercial_evaluation" and
            not any(p.is_symlink() for p in root.rglob("*")) and set(files) == set(manifest["artifacts"]) | {"manifest.json"},
            "Holdout package contract or inventory mismatch")
    require(all(sha(files[name]) == checksum for name, checksum in manifest["artifacts"].items()), "Holdout artifact digest mismatch")
    payloads, summary = assemble(root, version=version)
    require(all(files[name].read_text(encoding="utf-8") == value for name, value in payloads.items()) and
            summary == read_json(files["summary.json"]) and manifest["counts"] == summary["splits"], "Holdout source replay differs")
    return summary


def build(run, datasets, *, version=VERSION):
    package = run / "dataset"
    if package.exists():
        require(read_json(package / "manifest.json")["contract"] == version, "Run already contains a different holdout version")
        return verify(package)
    data = datasets / "bone_tumor"
    sources = {name: data / ("releases" if name == PETCT_ASSET else "candidates") / name
               for name in release_assets(version)}
    with tempfile.TemporaryDirectory(dir=run) as scratch:
        stage = Path(scratch) / "dataset"
        for name, src in sources.items():
            manifest = read_json(src / "manifest.json")
            receipt = read_json(src.with_suffix(".validation.json"))
            require(receipt["status"] == "passed" and receipt["manifest_sha256"] == sha(src / "manifest.json"), "Source receipt mismatch")
            dest = stage / "source" / name
            dest.mkdir(parents=True, mode=0o700)
            files = manifest["index_sha256"] if name == PETCT_ASSET else manifest["jsonl_sha256"]
            extras = ["manifest.json", "audit.json"] if name == PETCT_ASSET else ["manifest.json"]
            for filename in (*files, *extras):
                shutil.copyfile(safe(src, filename), dest / filename)
        payloads, summary = assemble(stage, sources, version=version)
        require(all(summary["splits"][p] for p in ("validation", "test")), "No usable case for an evaluation split")
        for name, value in payloads.items():
            (stage / name).write_text(value, encoding="utf-8")
        addon = ""
        if version == EXPANDED_VERSION:
            parent = datasets / "benchmarks" / "bone-rrg-3d-holdout-v1"
            verify(parent)
            for filename in ("accepted.jsonl", "labels.jsonl", "clinical_evidence.jsonl", "validation.jsonl", "test.jsonl"):
                require(payloads[filename].startswith((parent / filename).read_text(encoding="utf-8")),
                        "Expanded holdout changed a frozen parent record")
            addon = ("扩展版保留原验证集和测试集，新增 CancerVerse CT 骨转移检查。新增报告的 Findings 按同次 CT 原报告的"
                     "可定位片段整理，Impression 归纳来源结论。剔除依赖功能影像的表述，以及缺少单独现检依据的病例。"
                     "报告原文与逐条证据片段分开保存。骨转移与原发骨病灶分开统计。\n\n")
        (stage / "DATA_CARD.md").write_text(
            "# 骨肿瘤与骨转移 RRG 三维评估数据\n\n" + addon +
            "验证和测试沿用发布源的冻结患者划分。CancerVerse 提供同次原报告的椎体血管瘤证据摘录、"
            "可追溯印象和完整发布 CT。PETWB-REP 提供骨转移检查的完整 PET/CT 情景、中文临床原所见及原印象。"
            "两类参考均保留原始临床文本，输入保持三维 NIfTI。\n\n"
            "此合集限本地非商业评估。逐条保留实际许可。具备三维输入能力的模型可读取 `validation.jsonl` 和 `test.jsonl`。"
            "已通过配对、报告一致性、患者划分和原体文件完整性检查。三维框架预处理和独立医学复核待验收。\n\n"
            "[CancerVerse 官方发布](https://huggingface.co/datasets/BodyMaps/CancerVerse) · "
            "[PETWB-REP 影像](https://zenodo.org/records/18670487) · [PETWB-REP 原报告](https://zenodo.org/records/19649618)\n", encoding="utf-8")
        write_json(stage / "summary.json", summary)
        (stage).chmod(0o700)
        write_json(stage / "manifest.json", {"contract": version, "scope": "local_noncommercial_evaluation", "counts": summary["splits"],
            "artifacts": {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob("*") if p.is_file()}})
        stage.rename(package)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--datasets", type=Path, default=Path("../datasets"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--extend-metastasis", action="store_true", help="Build a v2 evaluation package in a fresh run")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.run), ensure_ascii=False, indent=2))
    else:
        with RunLock(args.run):
            version = EXPANDED_VERSION if args.extend_metastasis else VERSION
            print(json.dumps(build(args.run, args.datasets, version=version), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
