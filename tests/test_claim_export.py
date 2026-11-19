"""Synthetic per-claim export checks, never clinical or live-model acceptance."""
import hashlib
import json
import shutil

import pytest
from PIL import Image

from finetune_data_lab.case_evidence import assemble_single_case
from finetune_data_lab.case_phase import build_phase_receipt
from finetune_data_lab.claim_quality import (
    AcceptedClaimSample, ClaimJudgment, ProposedQA, combine_claim_judgments, resolve_proposal,
)
from finetune_data_lab.export import export_dataset, verify_export
from finetune_data_lab.models import EvidenceRecord, ImageRef, TaskSpec
from finetune_data_lab.quality import group_and_split


def claim_fixture(tmp_path, *, postoperative_xr=False, pre_treatment=False):
    """Reusable offline XR/CT/MRI fixture; the QA deliberately selects indices 0, 2."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    captions = ["X-ray shows a round lucent lesion.", "CT shows cortical erosion.",
                "T1WI MRI shows a low-signal lesion."]
    if postoperative_xr:
        captions[0] = "Postoperative X-ray shows a round lucent lesion."
    if pre_treatment:
        captions[0] = "Preoperative X-ray shows a round lucent lesion."
        captions[2] = "Preoperative MRI shows a low-signal lesion."
    figures, records = [], []
    for index, (caption, color) in enumerate(zip(captions, ("red", "green", "blue"), strict=True)):
        figure_id = f"F{index + 1}"
        path = tmp_path / f"synthetic-{figure_id}.png"
        Image.new("RGB", (16, 12), color).save(path)
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        source_id = f"PMC123.1:{figure_id}"
        figures.append(f'<fig id="{figure_id}"><caption><p>{caption}</p></caption>'
                       f'<graphic href="image{index + 1}"/></fig>')
        records.append(EvidenceRecord(
            id="pmc-" + hashlib.sha256(source_id.encode()).hexdigest()[:24],
            source="pmc", source_id=source_id, url="https://pmc.ncbi.nlm.nih.gov/articles/PMC123/",
            license="cc-by-4.0", evidence=caption, group_id="pmc:PMC123",
            images=[ImageRef(path=str(path), sha256=checksum)], metadata={
                "pmcid": "PMC123", "version": "PMC123.1", "figure_id": figure_id,
                "xml_url": "https://example.invalid/synthetic.xml?credential=private",
                "global_document_keys": ["pmcid:PMC123"],
                "image_urls": [f"https://example.invalid/image{index + 1}.png?token=private"],
                "image_provenance": [{"original_path": str(path), "original_sha256": checksum,
                                      "original_format": "PNG", "delivered_sha256": checksum,
                                      "conversion": "none"}],
            }))
    raw = ('<article article-type="case-report"><front><article-meta>'
           '<article-id pub-id-type="pmcid">PMC123</article-id>'
           '<title-group><article-title>Synthetic single case</article-title></title-group>'
           '</article-meta></front><body><sec id="case"><title>Case presentation</title>'
           '<p>A 30-year-old man presented with knee pain.</p><p>The figures show the source observations '
           '<xref ref-type="fig" rid="F1">1</xref>, <xref ref-type="fig" rid="F2">2</xref> and '
           '<xref ref-type="fig" rid="F3">3</xref>.</p>'
           '<p>Biopsy reported a source diagnosis; this is reference-only evidence.</p>'
           + ''.join(figures) + '</sec></body></article>').encode()
    rows, issues = assemble_single_case(raw, records, xml_url="https://example.invalid/synthetic.xml")
    assert not issues and len(rows) == 1
    record = group_and_split(rows, ratios=(1., 0., 0.))[0]
    record.metadata["case_phase"] = build_phase_receipt(record)
    proposal = ProposedQA.model_validate({
        "question": "Describe the visible lesion on the X-ray and MRI.", "labels": ["synthetic_only"],
        "claims": [
            {"id": "xr", "text": "The X-ray shows a round lucent lesion.", "image_indices": [0],
             "evidence": [{"figure_id": "F1", "quote": "X-ray shows a round lucent lesion."}]},
            {"id": "mri", "text": "The MRI shows a low-signal lesion.", "image_indices": [2],
             "evidence": [{"figure_id": "F3", "quote": captions[2]}]},
        ],
    })
    qa = resolve_proposal(record, proposal)
    judgment = {"evidence_supported": True, "visually_answerable": True, "answer_consistent": True,
                "task_relevant": True, "question_quality": 5, "reason": "Synthetic fixture only.",
                "claims": [{"claim_id": claim.id, "evidence_supported": True, "visually_answerable": True,
                            "answer_consistent": True, "reason": "Synthetic fixture only."} for claim in qa.claims]}
    visual = ClaimJudgment.model_validate(judgment)
    evidence = visual.model_copy(deep=True)
    evidence.visually_answerable = False
    for claim in evidence.claims:
        claim.visually_answerable = False
    sample = AcceptedClaimSample(id="synthetic-claim-sample", evidence_id=record.id, split="train",
        images=[record.images[index] for index in qa.image_indices], qa=qa,
        judgment=combine_claim_judgments(evidence, visual))
    metadata = {
        "status": "complete", "target_count": 1, "qa_contract": "image-claims-1",
        "claim_quality_version": "image-claims-1", "phase_policy": "exclude_explicit_non_diagnostic",
        "pmc_pairing_mode": "single_case", "pmc_required_modalities": ["XR"],
        "task": TaskSpec(description="Synthetic multimodal fixture only", queries=["synthetic"],
                         modality="XR MRI", language="en", target_count=1).model_dump(mode="json"),
        "prompt_version": "synthetic-image-claims-1", "model_provenance": {
            role: {"backend": "synthetic", "model": "fixture-only", "model_resolution": "explicit",
                   "adapter_version": "synthetic-image-claims-1"}
            for role in ("planner", "generator", "evidence_judge", "visual_judge")},
    }
    audit = [{"sample_id": sample.id, "evidence_judgment": evidence.model_dump(mode="json"),
              "visual_judgment": visual.model_dump(mode="json")}]
    return sample, record, metadata, audit


def publish_claim(tmp_path):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    package = tmp_path / "package"
    export_dataset([sample], [record], package, metadata, audit_records=audit)
    return package


def read_row(package, name):
    return json.loads((package / name).read_text())


def write_row(package, name, row):
    (package / name).write_text(json.dumps(row) + "\n")


def rehash(package):
    manifest = read_row(package, "manifest.json")
    manifest["artifacts"] = {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
                             for name in manifest["artifacts"]}
    write_row(package, "manifest.json", manifest)


def test_claim_export_selects_original_indices_and_keeps_complete_audit_portable(tmp_path):
    package = publish_claim(tmp_path)
    check = verify_export(package)
    assert check["schema_version"] == 4 and check["audit_verified"] and check["images_loaded"] == 2
    source, sample, audit = [read_row(package, name) for name in ("sources.jsonl", "accepted.jsonl", "audit.jsonl")]
    assert len(source["images"]) == 3 and sample["qa"]["image_indices"] == [0, 2]
    assert sample["images"] == [source["images"][index] for index in (0, 2)]
    assert audit["image_indices"] == [0, 2]
    assert audit["image_pixel_sha256"] == [source["metadata"]["image_integrity"][i]["pixel_sha256"] for i in (0, 2)]
    assert audit["case_phase_sha256"] == source["metadata"]["case_phase"]["receipt_sha256"]
    assert len(audit["source_record_sha256"]) == 64
    assert audit["evidence_judgment"]["visually_answerable"] is False
    assert audit["combined_judgment"]["visually_answerable"] is True
    report = read_row(package, "report.json")
    assert report["bundled_images"] == 3 and report["training_unique_images"] == 2
    assert report["training_image_references"] == 2
    for name in ("trl/train.jsonl", "llamafactory/train.jsonl"):
        text = (package / name).read_text()
        assert "Biopsy" not in text and "evidence" not in text and "caption" not in text
        assert source["images"][1]["path"] not in text
    card = (package / "README.md").read_text()
    assert "unknown phase" in card and "shared encounter" in card and "not clinical truth" in card
    moved = tmp_path / "relocated"
    shutil.copytree(package, moved)
    shutil.rmtree(tmp_path / "input")
    assert verify_export(moved)["valid"]


@pytest.mark.parametrize("mutation", ["quote", "offset", "figure", "answer", "indices", "images", "missing_claim"])
def test_invalid_claim_structure_cannot_publish(tmp_path, mutation):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    if mutation == "quote":
        sample.qa.claims[0].evidence[0].quote += " invented"
    elif mutation == "offset":
        sample.qa.claims[0].evidence[0].start += 1
    elif mutation == "figure":
        sample.qa.claims[0].evidence[0].figure_id = "F2"
    elif mutation == "answer":
        sample.qa.answer += "\nUnreviewed diagnosis."
    elif mutation == "indices":
        sample.qa.image_indices = [2, 0]
    elif mutation == "images":
        sample.images = [record.images[0], record.images[1]]
    else:
        sample.qa.claims.pop()
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        export_dataset([sample], [record], output, metadata, audit_records=audit)
    assert not output.exists()


@pytest.mark.parametrize("role,flag", [("visual_judgment", "evidence_supported"),
    ("visual_judgment", "visually_answerable"), ("visual_judgment", "answer_consistent"),
    ("evidence_judgment", "evidence_supported"), ("evidence_judgment", "answer_consistent")])
def test_one_failed_claim_cannot_be_hidden_by_positive_aggregate(tmp_path, role, flag):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    audit[0][role]["claims"][1][flag] = False
    with pytest.raises(ValueError, match="combined judgment"):
        export_dataset([sample], [record], tmp_path / "invalid", metadata, audit_records=audit)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reorder"])
def test_judgment_must_cover_every_claim_once_in_order(tmp_path, mutation):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    claims = audit[0]["visual_judgment"]["claims"]
    if mutation == "missing":
        claims.pop()
    elif mutation == "duplicate":
        claims[1] = claims[0]
    else:
        claims.reverse()
    with pytest.raises(ValueError):
        export_dataset([sample], [record], tmp_path / "invalid", metadata, audit_records=audit)


@pytest.mark.parametrize("field", ["task", "prompt_version", "model_provenance", "claim_quality_version", "phase_policy"])
def test_claim_export_requires_complete_version_and_model_task_provenance(tmp_path, field):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    del metadata[field]
    with pytest.raises(ValueError):
        export_dataset([sample], [record], tmp_path / "invalid", metadata, audit_records=audit)


def test_claim_export_requires_phase_receipt_and_rejects_explicit_postoperative_image(tmp_path):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    del record.metadata["case_phase"]
    with pytest.raises(ValueError, match="phase receipt"):
        export_dataset([sample], [record], tmp_path / "missing", metadata, audit_records=audit)
    sample, record, metadata, audit = claim_fixture(tmp_path / "postop", postoperative_xr=True)
    with pytest.raises(ValueError, match="phase-ineligible"):
        export_dataset([sample], [record], tmp_path / "postoperative", metadata, audit_records=audit)


def test_strict_phase_policy_rejects_unknown_and_discloses_source_only_timing(tmp_path):
    sample, record, metadata, audit = claim_fixture(tmp_path / "unknown")
    metadata["phase_policy"] = "strict_pre_treatment"
    with pytest.raises(ValueError, match="phase-ineligible"):
        export_dataset([sample], [record], tmp_path / "rejected", metadata, audit_records=audit)
    sample, record, metadata, audit = claim_fixture(tmp_path / "explicit", pre_treatment=True)
    metadata["phase_policy"] = "strict_pre_treatment"
    output = tmp_path / "accepted"
    export_dataset([sample], [record], output, metadata, audit_records=audit)
    assert verify_export(output)["valid"]
    card = (output / "README.md").read_text()
    assert "Unknown phases are excluded" in card and "only from explicit source wording" in card


def test_zero_accepted_claims_are_partial_with_complete_source_audit(tmp_path):
    _, record, metadata, _ = claim_fixture(tmp_path / "input")
    output = tmp_path / "partial"
    manifest = export_dataset([], [record], output, metadata, audit_records=[])
    assert manifest["status"] == "partial" and manifest["metadata"]["shortfall"] == 1
    assert verify_export(output)["images_loaded"] == 0
    assert read_row(output, "report.json")["training_unique_images"] == 0
    assert (output / "audit.jsonl").read_bytes() == b""


@pytest.mark.parametrize("audit_shape", ["absent", "empty", "duplicate"])
def test_claim_audit_ids_must_match_accepted_samples_exactly(tmp_path, audit_shape):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    audit = None if audit_shape == "absent" else [] if audit_shape == "empty" else audit * 2
    with pytest.raises(ValueError, match="audit"):
        export_dataset([sample], [record], tmp_path / "invalid", metadata, audit_records=audit)


@pytest.mark.parametrize("mutation", ["negative_claim", "selected_pixels", "source_hash", "phase_hash", "model_identity",
                                      "source_text", "phase_receipt", "task", "schema_downgrade", "image_counts"])
def test_rehashed_package_cannot_bypass_claim_semantics_or_audit(tmp_path, mutation):
    package = publish_claim(tmp_path)
    if mutation in {"negative_claim", "selected_pixels", "source_hash", "phase_hash", "model_identity"}:
        row = read_row(package, "audit.jsonl")
        if mutation == "negative_claim":
            row["visual_judgment"]["claims"][0]["answer_consistent"] = False
        elif mutation == "selected_pixels":
            row["image_pixel_sha256"].reverse()
        elif mutation == "source_hash":
            row["source_record_sha256"] = "0" * 64
        elif mutation == "phase_hash":
            row["case_phase_sha256"] = "0" * 64
        else:
            row["models"]["generator"]["model"] = "unbound-model"
        write_row(package, "audit.jsonl", row)
    elif mutation in {"source_text", "phase_receipt"}:
        row = read_row(package, "sources.jsonl")
        if mutation == "source_text":
            row["metadata"]["title"] = "Altered source attribution"
        else:
            row["metadata"]["case_phase"]["same_encounter"] = "established"
        write_row(package, "sources.jsonl", row)
    elif mutation == "task":
        row = read_row(package, "task.json")
        row["language"] = "zh"
        write_row(package, "task.json", row)
    elif mutation == "schema_downgrade":
        row = read_row(package, "manifest.json")
        row["schema_version"] = 2
        write_row(package, "manifest.json", row)
    else:
        row = read_row(package, "report.json")
        row["training_unique_images"] = 3
        write_row(package, "report.json", row)
    rehash(package)
    with pytest.raises(ValueError):
        verify_export(package)


def test_claim_export_strips_credentials_and_does_not_overwrite(tmp_path):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    metadata["api_key"] = "synthetic-secret"
    metadata["model_provenance"]["generator"]["api_key"] = "synthetic-secret"
    record.metadata["credentials"] = {"token": "synthetic-secret"}
    output = tmp_path / "package"
    export_dataset([sample], [record], output, metadata, audit_records=audit)
    for name in ("sources.jsonl", "audit.jsonl", "manifest.json", "report.json"):
        assert "synthetic-secret" not in (output / name).read_text()
    with pytest.raises(FileExistsError):
        export_dataset([sample], [record], output, metadata, audit_records=audit)
