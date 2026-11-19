"""Synthetic-only source and export integration; no clinical/model validation."""
import hashlib
import json
from pathlib import Path

import httpx
import pytest

from finetune_data_lab.export import export_dataset, verify_export
from finetune_data_lab.models import AcceptedSample, Judgment, QA, Settings, SourcesConfig, TaskSpec
from finetune_data_lab.network import DownloadLimit
from finetune_data_lab.quality import group_and_split
from finetune_data_lab.sources import collect_sources
from test_sources import fetcher, png


def material(tmp_path, *, pairing="single_case", article_type="case-report", fail_second=False,
             required_modalities=(), first_caption=None):
    images = {"a.jpg": png("white"), "b.jpg": png("black")}
    base = "https://pmc-oa-opendata.s3.amazonaws.com/PMC123.1/"
    xml = f'''<article article-type="{article_type}" xmlns:xlink="http://www.w3.org/1999/xlink">
    <front><article-meta><article-id pub-id-type="pmc">123</article-id>
    <title-group><article-title>Synthetic bone lesion case report</article-title></title-group>
    <permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/"/></permissions>
    </article-meta></front><body><sec id="case"><title>Case presentation</title>
    <p>A 30-year-old man presented with knee pain.</p>
    <p>Radiographs showed a round lesion (<xref ref-type="fig" rid="F1">Figure 1</xref>).</p>
    <p>Computed tomography showed the same lesion (<xref ref-type="fig" rid="F2">Figure 2</xref>).</p>
    <p>Biopsy confirmed a benign lesion.</p>
    <fig id="F1"><caption><p>Radiograph shows a round lesion.</p></caption><graphic xlink:href="a"/></fig>
    <fig id="F2"><caption><p>Computed tomography shows a round lesion.</p></caption><graphic xlink:href="b"/></fig>
    </sec></body></article>'''.encode()
    if first_caption is not None:
        xml = xml.replace(b"Radiograph shows a round lesion.", first_caption.encode())
    fetched = []

    def handler(request):
        path = request.url.path
        if path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["123"]}})
        if path == "/":
            return httpx.Response(200, content=b'<ListBucketResult><CommonPrefixes><Prefix>PMC123.1/</Prefix></CommonPrefixes></ListBucketResult>')
        if path == "/metadata/PMC123.1.json":
            return httpx.Response(200, json={"pmcid": "PMC123", "license_code": "CC BY",
                "title": "Synthetic bone lesion case report", "xml_url": base + "article.xml",
                "media_urls": [base + name for name in images]})
        if path.endswith("article.xml"):
            return httpx.Response(200, content=xml)
        name = Path(path).name
        if name in images:
            fetched.append(name)
            if fail_second and name == "b.jpg":
                raise DownloadLimit("Synthetic interrupted collection")
            return httpx.Response(200, content=images[name])
        return httpx.Response(404)

    settings = Settings(sources=SourcesConfig(enabled=["pmc"], max_candidates=1,
                        max_records=1, pmc_pairing_mode=pairing,
                        pmc_required_modalities=list(required_modalities)))
    task = TaskSpec(description="Synthetic bone image QA", queries=["bone lesion"], modality="radiograph CT")
    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(task, settings, tmp_path / "collection", fetcher=client)
    return records, issues, fetched, xml


def test_case_record_limit_is_not_a_figure_limit_and_original_document_retained(tmp_path):
    records, issues, fetched, xml = material(tmp_path)
    assert len(records) == 1 and len(records[0].images) == 2
    assert records[0].patient_id is None
    assert records[0].metadata["case_linkage"]["training_input_policy"] == "images_and_question_only"
    assert fetched == ["a.jpg", "b.jpg"]
    saved = tmp_path / "collection/documents" / (hashlib.sha256(xml).hexdigest() + ".xml")
    assert saved.read_bytes() == xml


def test_default_figure_mode_preserves_its_record_limit(tmp_path):
    records, _, fetched, _ = material(tmp_path, pairing="figure")
    assert len(records) == 1 and len(records[0].images) == 1
    assert "case_linkage" not in records[0].metadata and fetched == ["a.jpg"]


def test_review_is_rejected_before_image_download(tmp_path):
    records, issues, fetched, _ = material(tmp_path, article_type="review-article")
    assert records == [] and fetched == []
    assert any(issue["reason"] == "not_single_case_article" for issue in issues)


def test_mixed_clinical_photo_is_rejected_before_image_download(tmp_path):
    records, issues, fetched, _ = material(tmp_path,
        first_caption="(A) Clinical photograph of the limb. (B) Radiograph shows a round lesion.")
    assert not records and fetched == ["b.jpg"]
    assert any(issue["reason"] == "case_figure_modality_ambiguous" for issue in issues)


def test_required_case_modality_is_enforced_by_collector(tmp_path):
    records, issues, _, _ = material(tmp_path, required_modalities=["MRI"])
    assert not records
    assert any(issue["reason"] == "case_required_modality_missing" and issue["detail"] == "MRI" for issue in issues)
    passed, _, _, _ = material(tmp_path / "passing", required_modalities=["XR"])
    assert len(passed) == 1


def test_interrupted_case_never_returns_partial_unlinked_figures(tmp_path):
    records, issues, _, _ = material(tmp_path, fail_second=True)
    assert records == []
    assert any(issue["reason"] == "download_budget_exhausted" for issue in issues)


def audited_case(tmp_path):
    records, _, _, _ = material(tmp_path)
    records = group_and_split(records, ratios=(1., 0., 0.))
    record = records[0]
    sample = AcceptedSample(id="synthetic-case-qa", evidence_id=record.id, split="train", images=record.images,
        qa=QA(question="What shape is visible?", answer="Round.", evidence_quote="Radiograph shows a round lesion.", labels=["synthetic"]),
        judgment=Judgment(evidence_supported=True, visually_answerable=True, answer_consistent=True,
                          task_relevant=True, question_quality=5, reason="Synthetic test only"))
    metadata = {"status": "complete", "target_count": 1,
                "task": TaskSpec(description="Synthetic fixture only", queries=["synthetic"],
                                 target_count=1).model_dump(mode="json"),
                "prompt_version": "synthetic-case-test-1", "model_provenance": {
                    role: {"backend": "synthetic", "model": "fixture-only", "model_resolution": "explicit",
                           "adapter_version": "synthetic-case-test-1"}
                    for role in ("planner", "generator", "evidence_judge", "visual_judge")}}
    evidence = sample.judgment.model_dump(mode="json") | {"visually_answerable": False}
    audit = [{"sample_id": sample.id, "evidence_judgment": evidence,
              "visual_judgment": sample.judgment.model_dump(mode="json")}]
    return sample, record, metadata, audit


def publish_case(tmp_path):
    sample, record, metadata, audit = audited_case(tmp_path)
    package = tmp_path / "package"
    export_dataset([sample], [record], package, metadata, audit_records=audit)
    return package


def rehash(package):
    path = package / "manifest.json"
    manifest = json.loads(path.read_text())
    for name in manifest["artifacts"]:
        manifest["artifacts"][name] = hashlib.sha256((package / name).read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))


def test_case_provenance_survives_portable_export_and_missing_linkage_is_rejected(tmp_path):
    sample, record, metadata, audit = audited_case(tmp_path)
    package = tmp_path / "package"
    manifest = export_dataset([sample], [record], package, metadata, audit_records=audit)
    assert verify_export(package)["valid"]
    assert manifest["metadata"]["pmc_pairing_mode"] == "single_case"
    assert manifest["schema_version"] == 2
    portable = json.loads((package / "sources.jsonl").read_text())
    assert portable["metadata"]["case_linkage"] == record.metadata["case_linkage"]
    receipt = json.loads((package / "audit.jsonl").read_text())
    assert receipt["case_linkage_sha256"] == record.metadata["case_linkage"]["linkage_sha256"]
    broken = record.model_copy(deep=True)
    del broken.metadata["case_linkage"]
    with pytest.raises(ValueError, match="case|linkage"):
        export_dataset([sample], [broken], tmp_path / "broken", metadata, audit_records=audit)


def test_new_case_export_requires_audit_and_consistent_declared_mode(tmp_path):
    sample, record, metadata, audit = audited_case(tmp_path)
    with pytest.raises(ValueError, match="per-sample AI audit"):
        export_dataset([sample], [record], tmp_path / "no-audit", metadata)
    with pytest.raises(ValueError, match="figure package"):
        export_dataset([sample], [record], tmp_path / "wrong-mode",
                       metadata | {"pmc_pairing_mode": "figure"}, audit_records=audit)


def test_required_case_modality_is_enforced_at_export_and_verification(tmp_path):
    sample, record, metadata, audit = audited_case(tmp_path)
    with pytest.raises(ValueError, match="required task modality"):
        export_dataset([sample], [record], tmp_path / "missing",
                       metadata | {"pmc_required_modalities": ["MRI"]}, audit_records=audit)
    package = tmp_path / "valid"
    export_dataset([sample], [record], package, metadata | {"pmc_required_modalities": ["XR"]}, audit_records=audit)
    assert verify_export(package)["valid"]
    manifest = json.loads((package / "manifest.json").read_text())
    manifest["metadata"]["pmc_required_modalities"] = ["MRI"]
    (package / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="required task modality"):
        verify_export(package)


def test_declared_single_case_cannot_downgrade_by_removing_both_case_identifiers(tmp_path):
    sample, record, metadata, audit = audited_case(tmp_path)
    del record.metadata["case_linkage"]
    record.source_id = "PMC123.1:F1"
    record.id = "pmc-" + hashlib.sha256(record.source_id.encode()).hexdigest()[:24]
    sample.evidence_id = record.id
    with pytest.raises(ValueError, match="without case linkage"):
        export_dataset([sample], [record], tmp_path / "downgraded",
                       metadata | {"pmc_pairing_mode": "single_case"}, audit_records=audit)


def test_published_case_cannot_downgrade_even_after_updating_ids_and_file_hashes(tmp_path):
    package = publish_case(tmp_path)
    source = json.loads((package / "sources.jsonl").read_text())
    del source["metadata"]["case_linkage"]
    source["source_id"] = "PMC123.1:F1"
    source["id"] = "pmc-" + hashlib.sha256(source["source_id"].encode()).hexdigest()[:24]
    (package / "sources.jsonl").write_text(json.dumps(source) + "\n")
    for name in ("accepted.jsonl", "audit.jsonl"):
        row = json.loads((package / name).read_text())
        row["evidence_id"] = source["id"]
        (package / name).write_text(json.dumps(row) + "\n")
    rehash(package)
    with pytest.raises(ValueError, match="without case linkage"):
        verify_export(package)


def test_changed_reference_only_text_cannot_reuse_original_case_audit(tmp_path):
    package = publish_case(tmp_path)
    source = json.loads((package / "sources.jsonl").read_text())
    linkage = source["metadata"]["case_linkage"]
    linkage["reference_only_paragraphs"][0]["text"] = "A 31-year-old man presented with knee pain."
    canonical = {key: value for key, value in linkage.items() if key != "linkage_sha256"}
    linkage["linkage_sha256"] = hashlib.sha256(json.dumps(canonical, sort_keys=True,
        ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    (package / "sources.jsonl").write_text(json.dumps(source) + "\n")
    rehash(package)
    with pytest.raises(ValueError, match="audit provenance"):
        verify_export(package)


@pytest.mark.parametrize("change", ["missing", "wrong"])
def test_case_audit_linkage_digest_is_required_and_recomputed(tmp_path, change):
    package = publish_case(tmp_path)
    audit = json.loads((package / "audit.jsonl").read_text())
    if change == "missing":
        del audit["case_linkage_sha256"]
    else:
        audit["case_linkage_sha256"] = "0" * 64
    (package / "audit.jsonl").write_text(json.dumps(audit) + "\n")
    rehash(package)
    with pytest.raises(ValueError, match="audit provenance"):
        verify_export(package)


def test_case_image_order_remains_bound_to_original_figures(tmp_path):
    package = publish_case(tmp_path)
    source = json.loads((package / "sources.jsonl").read_text())
    source["images"].reverse()
    (package / "sources.jsonl").write_text(json.dumps(source) + "\n")
    rehash(package)
    with pytest.raises(ValueError, match="case image order or binding"):
        verify_export(package)


def test_legacy_case_package_without_new_mode_or_audit_field_remains_readable(tmp_path):
    package = publish_case(tmp_path)
    for name in ("manifest.json", "report.json"):
        document = json.loads((package / name).read_text())
        del document["metadata"]["pmc_pairing_mode"]
        (package / name).write_text(json.dumps(document))
    audit = json.loads((package / "audit.jsonl").read_text())
    del audit["case_linkage_sha256"]
    (package / "audit.jsonl").write_text(json.dumps(audit) + "\n")
    rehash(package)
    assert verify_export(package)["valid"]


def test_new_case_audit_rejects_missing_manifest_mode(tmp_path):
    package = publish_case(tmp_path)
    for name in ("manifest.json", "report.json"):
        document = json.loads((package / name).read_text())
        del document["metadata"]["pmc_pairing_mode"]
        (package / name).write_text(json.dumps(document))
    rehash(package)
    with pytest.raises(ValueError, match="explicit PMC pairing mode"):
        verify_export(package)


def test_mixed_sources_are_explicit_and_keep_case_audit_binding(tmp_path):
    sample, case, metadata, audit = audited_case(tmp_path / "case")
    figures, _, _, _ = material(tmp_path / "figure", pairing="figure")
    figures = group_and_split(figures, ratios=(1., 0., 0.))
    package = tmp_path / "mixed"
    result = export_dataset([sample], [case, *figures], package, metadata, audit_records=audit)
    assert result["metadata"]["pmc_pairing_mode"] == "mixed"
    assert json.loads((package / "audit.jsonl").read_text())["case_linkage_sha256"]
    assert verify_export(package)["valid"]
