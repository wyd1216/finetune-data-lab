"""Source-referenced case diagnosis, separate from visible-finding VQA.

The final diagnosis is a prediction target, never a claim that pathology is
visible in the input. Source assertions, AI extraction and review stay separate.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Literal

from pydantic import Field

from .models import StrictModel, EvidenceRecord
from .storage import digest, read_json, write_json
from .case_evidence import verify_case_linkage
from .case_phase import build_phase_receipt, eligible_image_indices
from .figure_gate import build_figure_gate_receipt, eligible_figure_image_indices
from .quality import inspect_image

VERSION = "case-diagnosis-1"
PROMPT_VERSION = "case-diagnosis-source-extract-review-1"
SPLITS = ("train", "validation", "test")
QUESTION = "根据所提供的影像，请给出该骨病灶最可能的诊断。"
CONTEXT_QUESTION = "根据所提供的影像和诊断前临床信息，请给出该骨病灶最可能的诊断。"


class Quote(StrictModel):
    locator: str
    quote: str = Field(min_length=1)


class ContextFact(StrictModel):
    kind: Literal["age", "sex", "symptom", "duration", "presenting_location"]
    text_zh: str = Field(min_length=1, max_length=240)
    evidence: Quote
    timing: Literal["explicit_pre_diagnosis", "presentation", "unknown"]


class FigureChoice(StrictModel):
    image_index: int = Field(ge=0)
    same_lesion_evidence: Quote


class DiagnosisExtraction(StrictModel):
    eligible: bool
    reason: str
    source_diagnosis: str
    diagnosis_zh: str
    reference_type: Literal["pathology_confirmed", "clinical_final", "unresolved"]
    diagnosis_evidence: list[Quote]
    confirmation_evidence: list[Quote]
    bone_relation_evidence: list[Quote]
    selected_images: list[FigureChoice]
    context: list[ContextFact]
    source_conflict: bool


class DiagnosisReview(StrictModel):
    final_diagnosis_supported: bool
    reference_type_supported: bool
    translation_faithful: bool
    same_case_and_lesion: bool
    human_bone_tumor: bool
    images_are_diagnostic_radiology: bool
    no_known_posttreatment_images: bool
    no_answer_leakage_in_images: bool
    context_supported_and_prediagnostic: bool
    no_answer_leakage_in_context: bool
    no_unresolved_source_conflict: bool
    reasons: list[str]


EXTRACT_SYSTEM = """Contract case-diagnosis-1; prompt source-extract-review-1.
Extract only assertions from the supplied ORIGINAL single-case report. Its title
and dataset index labels are not evidence. This task predicts the source-reported
final bone-lesion diagnosis; it does NOT require that diagnosis to be explicitly
visible in the radiograph, nor that you can diagnose it independently.
Require a human bone-centered tumor or tumor-like lesion with an explicit final
diagnosis and an explicit association to the selected diagnostic XR/CT/MRI.
Prefer pathology_confirmed only when the source explicitly binds histology to
the final diagnosis of THIS lesion. Clinical_final requires an explicit final
integrated clinical diagnosis, not an imaging suspicion, differential, biopsy
plan, background literature statement or another lesion. Preserve negation and
qualifiers. Conflicts, uncertain specimen/lesion links or unresolved diagnosis
mean eligible=false. Do not infer grade, origin, malignancy or subtype.
source_diagnosis must be an exact disease name appearing in a diagnosis_evidence
quote. diagnosis_zh is its faithful short Chinese name, with no reasoning chain.
Every quote must be an EXACT, contiguous substring at its supplied locator.
Supply diagnosis_evidence, confirmation_evidence and bone_relation_evidence,
and choose ONLY allowed image indices with exact body/caption evidence linking
each WHOLE figure to this case/lesion. A panel-specific statement does not bind
unrelated panels. Exclude operative, biopsy-procedure, postoperative, follow-up,
pathology, gross-specimen and mixed-case figures. Unknown phase remains unknown.
Context is optional: only age, sex, presenting symptoms, symptom duration or
presenting anatomical location from explicitly prediagnostic/presentation facts.
No diagnosis, biopsy/pathology result, treatment, outcome, paper title/identifier,
or later finding in context. If timing or privacy is unclear omit the fact.
Do not include personal names, dates, hospitals or identifiers.
On rejection use empty fields/lists as appropriate and explain missing evidence.
"""

REVIEW_SYSTEM = """Contract case-diagnosis-1; independent extraction/association
review, not independent medical truth. Review the supplied original narrative,
captions, candidate extraction and attached images. Decide each boolean strictly;
any uncertainty in an essential check is false. The candidate diagnosis must be
the SOURCE's final diagnosis of the imaged human bone lesion. A different lesion,
background discussion, differential or negated result cannot support it.
Pathology confirmation must actually be reported for that lesion; clinical_final
requires explicit final integrated diagnosis. Check Chinese translation adds no
unsupported specificity. All images must be diagnostic radiology of the SAME
case and lesion, not mixed pathology panels, postop follow-up or procedures.
Check images themselves for burned-in final diagnosis or explicit answer text.
Arrows/panel letters alone are not an answer leak. Clinical context must be
source-supported presenting/pre-diagnostic information without diagnosis,
pathology, treatment, outcome or identifiers. Empty context passes its checks.
Do NOT reject merely because you cannot independently recognize the disease:
the source diagnosis is a supervised prediction target, not a guarantee of
unique imaging diagnostic specificity. Do not create a new diagnosis. State
concrete reasons for every false item. Return only the required JSON.
"""


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def write_rows(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in values))


def passages(record: EvidenceRecord) -> dict[str, str]:
    linkage = record.metadata.get("diagnosis_linkage", record.metadata.get("case_linkage"))
    result = {p["locator"]: p["text"] for p in linkage["reference_only_paragraphs"]}
    for fig in linkage["figures"]:
        result[fig["figure_locator"]] = fig["caption"]
    return result


def source_payload(record: EvidenceRecord, xml: bytes) -> dict:
    if "diagnosis_linkage" in record.metadata:
        from .diagnosis_sources import source_payload as diagnosis_payload
        return diagnosis_payload(record, xml)
    verify_case_linkage(record, xml)
    phase = build_phase_receipt(record)
    figure = build_figure_gate_receipt(record, article_xml=xml)
    allowed = sorted(set(eligible_image_indices(record, phase)) &
                     set(eligible_figure_image_indices(record, figure)))
    linkage = record.metadata.get("diagnosis_linkage", record.metadata.get("case_linkage"))
    return {"contract": VERSION, "passages": passages(record),
            "figures": [{"image_index": b["image_index"], "figure_id": b["figure_id"],
                         "modality": b["modality"]} for b in linkage["image_bindings"]],
            "allowed_image_indices": allowed, "phase_receipt": phase, "figure_receipt": figure}


def bind_quote(quote: Quote, texts: dict[str, str]) -> dict:
    text = texts.get(quote.locator)
    if text is None or text.count(quote.quote) != 1:
        raise ValueError("citation_not_unique_at_locator")
    start = text.index(quote.quote)
    return {**quote.model_dump(), "start": start, "end": start + len(quote.quote),
            "passage_sha256": hashlib.sha256(text.encode()).hexdigest()}


def extraction_skeleton(value: DiagnosisExtraction) -> dict:
    def strip(item):
        if isinstance(item, dict):
            if set(item) == {"locator", "quote"}:
                return {"locator": item["locator"]}
            return {k: strip(v) for k, v in item.items()}
        if isinstance(item, list):
            return [strip(v) for v in item]
        return item
    return strip(value.model_dump())


def validate_extraction(record: EvidenceRecord, raw: bytes, value: DiagnosisExtraction,
                        review: DiagnosisReview | None = None) -> dict:
    payload = source_payload(record, raw)
    if not value.eligible or value.source_conflict or value.reference_type == "unresolved":
        raise ValueError("source_diagnosis_unresolved_or_conflicting")
    if not value.source_diagnosis.strip() or not value.diagnosis_zh.strip():
        raise ValueError("missing_source_diagnosis")
    if any(c in value.diagnosis_zh for c in ("<", ">", "\n", "\r")) or len(value.diagnosis_zh) > 100:
        raise ValueError("invalid_diagnosis_answer")
    texts = payload["passages"]
    bound = {}
    for field in ("diagnosis_evidence", "confirmation_evidence", "bone_relation_evidence"):
        references = getattr(value, field)
        if not references:
            raise ValueError("missing_" + field)
        bound[field] = [bind_quote(q, texts) for q in references]
    if not any(value.source_diagnosis.casefold() in q.quote.casefold() for q in value.diagnosis_evidence):
        raise ValueError("source_diagnosis_not_in_bound_quote")
    # These are conservative syntactic controls; the source review handles
    # relationships and negation beyond these bounded constructions.
    for q in value.diagnosis_evidence:
        name = re.escape(value.source_diagnosis)
        if re.search(r"\b(?:no evidence of|negative for|ruled out|excluding)\s+(?:an?\s+)?" + name, q.quote, re.I):
            raise ValueError("negated_source_diagnosis")
    if value.reference_type == "pathology_confirmed" and not any(
            re.search(r"histolog|histopath|patholog|biopsy|microscop", q.quote, re.I)
            for q in value.confirmation_evidence):
        raise ValueError("pathology_reference_missing")
    indices = [x.image_index for x in value.selected_images]
    if not indices or indices != sorted(set(indices)) or not set(indices) <= set(payload["allowed_image_indices"]):
        raise ValueError("invalid_or_ineligible_image_selection")
    linkage = record.metadata.get("diagnosis_linkage", record.metadata.get("case_linkage"))
    by_index = {b["image_index"]: b for b in linkage["image_bindings"]}
    figure_ids = {f["figure_id"]: f for f in linkage["figures"]}
    bound["image_associations"] = []
    for item in value.selected_images:
        citation = bind_quote(item.same_lesion_evidence, texts)
        fig_id = by_index[item.image_index]["figure_id"]
        body = [p for p in linkage["reference_only_paragraphs"]
                if p["locator"] == item.same_lesion_evidence.locator and fig_id in p["xrefs"]]
        if not body and item.same_lesion_evidence.locator != figure_ids[fig_id]["figure_locator"]:
            raise ValueError("image_citation_not_bound_to_figure")
        bound["image_associations"].append({"image_index": item.image_index, "citation": citation})
    bound["context"] = []
    for item in value.context:
        if item.timing not in {"presentation", "explicit_pre_diagnosis"}:
            raise ValueError("context_timing_unknown")
        citation = bind_quote(item.evidence, texts)
        if item.evidence.locator not in {p["locator"] for p in linkage["reference_only_paragraphs"]}:
            raise ValueError("context_not_in_case_narrative")
        if (any(t.casefold() in item.text_zh.casefold() for t in
                (value.source_diagnosis, value.diagnosis_zh))
                or re.search(r"诊断|确诊|病理|活检|术后|化疗|放疗|随访|PMC\d|https?://|<image>", item.text_zh, re.I)):
            raise ValueError("diagnosis_leaked_into_context")
        bound["context"].append({**item.model_dump(), "citation": citation})
    if review is not None:
        failures = [k for k, v in review.model_dump().items() if isinstance(v, bool) and not v]
        if failures:
            raise ValueError("review_rejected:" + ",".join(failures))
    bound["image_indices"] = indices
    bound["phase_receipt"] = payload["phase_receipt"]
    bound["figure_receipt"] = payload["figure_receipt"]
    return bound


def make_adapters(images: list[str], question: str, answer: str) -> tuple[dict, dict]:
    return ({"prompt": [{"role": "user", "content": [
        *[{"type": "image"} for _ in images], {"type": "text", "text": question}]}],
        "completion": [{"role": "assistant", "content": [{"type": "text", "text": answer}]}],
        "images": images},
        {"conversations": [{"from": "human", "value": "<image>" * len(images) + question},
                            {"from": "gpt", "value": answer}], "images": images})


def examples(case: dict) -> list[dict]:
    extraction = DiagnosisExtraction.model_validate(case["extraction"], strict=True)
    images = [case["record"]["images"][i]["path"] for i in case["bindings"]["image_indices"]]
    base = {"case_id": case["case_id"], "group_id": case["group_id"], "split": case["split"],
            "images": images, "answer": extraction.diagnosis_zh}
    result = [base | {"id": case["case_id"] + ":image", "input_view": "image_only", "question": QUESTION}]
    if extraction.context:
        context = "；".join(f.text_zh for f in extraction.context)
        result.append(base | {"id": case["case_id"] + ":context", "input_view": "image_plus_context",
                              "question": CONTEXT_QUESTION + "\n临床信息：" + context})
    return result


def export_diagnosis(cases: list[dict], output: Path, metadata: dict) -> dict:
    if output.exists():
        verify_diagnosis_export(output)
        existing = read_json(output / "manifest.json")
        if existing["metadata"] != metadata or [c["case_id"] for c in rows(output / "cases.jsonl")] != [c["case_id"] for c in cases]:
            raise ValueError("Existing diagnosis output differs")
        return existing
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".diagnosis-uncommitted-", dir=output.parent))
    portable, accepted = [], []
    for case in cases:
        item = copy.deepcopy(case)
        record = EvidenceRecord.model_validate(item["record"], strict=True)
        raw_path = Path(item.pop("xml_path"))
        raw = raw_path.read_bytes()
        xml_rel = "evidence/" + hashlib.sha256(raw).hexdigest() + ".xml"
        (staging / "evidence").mkdir(exist_ok=True)
        (staging / xml_rel).write_bytes(raw)
        item["xml_file"] = xml_rel
        # Keep the full source record for exact case-linkage revalidation; only
        # selected radiology images are present in the training adapters.
        for image in item["record"]["images"]:
            original = Path(image["path"])
            info = inspect_image(original, image["sha256"])
            rel = "images/" + image["sha256"] + (".png" if info["format"] == "PNG" else ".jpg")
            (staging / "images").mkdir(exist_ok=True)
            shutil.copyfile(original, staging / rel)
            image["path"] = rel
        # Machine-local provenance paths are not needed in the portable record.
        for p in item["record"]["metadata"].get("image_provenance", []):
            p.pop("original_path", None)
        portable.append(item)
        accepted.extend(examples(item))
    write_rows(staging / "cases.jsonl", portable)
    write_rows(staging / "accepted.jsonl", accepted)
    info = {}
    for split in SPLITS:
        selected = [e for e in accepted if e["split"] == split]
        adapted = [make_adapters(e["images"], e["question"], e["answer"]) for e in selected]
        write_rows(staging / "trl" / f"{split}.jsonl", [x[0] for x in adapted])
        write_rows(staging / "llamafactory" / f"{split}.jsonl", [x[1] for x in adapted])
        info["medical_vqa_" + split] = {"file_name": f"llamafactory/{split}.jsonl", "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
            "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}
    write_json(staging / "dataset_info.json", info)
    write_json(staging / "quality-report.json", metadata)
    write_json(staging / "prompt-contract.json", {"version": PROMPT_VERSION,
        "extraction": EXTRACT_SYSTEM, "review": REVIEW_SYSTEM,
        "extraction_schema": DiagnosisExtraction.model_json_schema(), "review_schema": DiagnosisReview.model_json_schema()})
    (staging / "DATA_CARD.md").write_text(
        "# 骨病灶病例诊断研究试产\n\n来源终诊是预测参考，未独立证明医学真值或影像诊断唯一性。"
        "原文病例有发表偏差，图片为论文选图，未知跨论文患者重叠。\n\n"
        "影像与影像加诊断前背景是同病例的输入视图，不是不同患者。"
        "AI用于结构化抽取、翻译和关联复核；同一Codex后端的分次检查不是独立医学验证。"
        "病理确诊与临床终诊分层保存。没有启动训练或证明训练收益。\n\n"
        "cases.jsonl与evidence为审计侧，训练仅加载trl或llamafactory适配器。"
        "原图、论文版权与署名见逐例record.license及record.metadata.attribution。\n")
    if metadata.get("data_scope") == "noncommercial-research":
        license_rows = [{"case_id": c["case_id"], "source_url": c["record"]["url"],
            "source_license": c["record"]["license"],
            "contribution_license": c["record"]["license"],
            "attribution": c["record"]["metadata"].get("attribution", {}),
            "changes": "Source images retained with per-image conversion provenance; source text whitespace normalized; AI-extracted/translated diagnosis and templated QA added."}
            for c in portable]
        write_rows(staging / "licenses.jsonl", license_rows)
        with (staging / "DATA_CARD.md").open("a") as stream:
            stream.write("\n本包为独立的非商业研究数据层，包含限制非商业使用的来源。"
                "各来源保留原有许可；AI派生贡献按对应来源许可提供，SA材料保持相同许可。"
                "逐例许可、原署名与处理说明见licenses.jsonl；不将所有来源统一改标为CC BY。"
                "本包与既有CC BY/CC0包重叠，不可相加计数。\n")
    artifacts = {p.relative_to(staging).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
                 for p in sorted(staging.rglob("*")) if p.is_file()}
    manifest = {"schema_version": 8, "contract": VERSION, "artifacts": artifacts,
                "case_count": len(cases), "sample_count": len(accepted), "metadata": metadata}
    manifest["manifest_sha256"] = digest(manifest)
    write_json(staging / "manifest.json", manifest)
    verify_diagnosis_export(staging)
    staging.rename(output)
    return manifest


def verify_diagnosis_export(output: Path) -> dict:
    output = Path(output).resolve()
    manifest = read_json(output / "manifest.json")
    if (manifest.get("schema_version") != 8 or manifest.get("contract") != VERSION
            or manifest.get("manifest_sha256") != digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})):
        raise ValueError("Diagnosis manifest identity differs")
    actual = {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()}
    if actual != set(manifest["artifacts"]) | {"manifest.json"}:
        raise ValueError("Diagnosis file set differs")
    for name, expected in manifest["artifacts"].items():
        p = output / name
        if (p.is_symlink() or not p.resolve().is_relative_to(output)
                or {"sha256": sha(p), "bytes": p.stat().st_size} != expected):
            raise ValueError("Diagnosis file checksum differs: " + name)
    cases = rows(output / "cases.jsonl")
    research = manifest["metadata"].get("data_scope") == "noncommercial-research"
    if any("-nc" in c["record"]["license"] for c in cases) and not research:
        raise ValueError("NC source outside research scope")
    if research:
        actual_licenses = rows(output / "licenses.jsonl")
        if len(actual_licenses) != len(cases):
            raise ValueError("Missing per-case research licenses")
        for c, info in zip(cases, actual_licenses, strict=True):
            if (info["case_id"] != c["case_id"] or info["source_license"] != c["record"]["license"]
                    or info["contribution_license"] != c["record"]["license"]
                    or info["source_url"] != c["record"]["url"]
                    or info["attribution"] != c["record"]["metadata"].get("attribution", {}) or not info["changes"]):
                raise ValueError("Research license/attribution differs")
    seen_groups, pixels, seen_ids, accepted = {}, {}, set(), []
    for case in cases:
        if case["case_id"] in seen_ids or case["group_id"] in seen_groups or case["split"] not in SPLITS:
            raise ValueError("Duplicate case/group or invalid split")
        seen_ids.add(case["case_id"]); seen_groups[case["group_id"]] = case["split"]
        record = EvidenceRecord.model_validate(case["record"], strict=True)
        if record.split != case["split"] or record.patient_id is not None:
            raise ValueError("Diagnosis split or patient identity differs")
        for image in record.images:
            if (image.path not in manifest["artifacts"] or Path(image.path).is_absolute()
                    or ".." in Path(image.path).parts):
                raise ValueError("Diagnosis image path outside bound artifacts")
            image.path = str(output / image.path)
            info = inspect_image(image.path, image.sha256)
            owner = pixels.setdefault(info["pixel_sha256"], case["case_id"])
            if owner != case["case_id"]:
                raise ValueError("Duplicate image across source case groups")
        if case["xml_file"] not in manifest["artifacts"] or ".." in Path(case["xml_file"]).parts:
            raise ValueError("Diagnosis XML path outside bound artifacts")
        result = validate_extraction(record, (output / case["xml_file"]).read_bytes(),
            DiagnosisExtraction.model_validate(case["extraction"], strict=True),
            DiagnosisReview.model_validate(case["review"], strict=True))
        if result != case["bindings"]:
            raise ValueError("Diagnosis evidence binding differs")
        accepted.extend(examples(case))
    if (accepted != rows(output / "accepted.jsonl") or len(cases) != manifest["case_count"]
            or len(accepted) != manifest["sample_count"]):
        raise ValueError("Diagnosis sample count/content differs")
    for split in SPLITS:
        adapted = [make_adapters(e["images"], e["question"], e["answer"])
                   for e in accepted if e["split"] == split]
        for position, framework in enumerate(("trl", "llamafactory")):
            if rows(output / framework / f"{split}.jsonl") != [x[position] for x in adapted]:
                raise ValueError("Diagnosis adapter changed image order, input or answer")
    return {"status": "passed", "contract": VERSION, "cases": len(cases), "samples": len(accepted),
            "reliable_patients": None, "clinical_truth_validated": False, "training_started": False}
