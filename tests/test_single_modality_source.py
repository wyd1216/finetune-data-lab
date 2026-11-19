"""Original-JATS collection gates with synthetic HTTP/image material only."""
from pathlib import Path

import httpx
import pytest

from finetune_data_lab.models import Settings, SourcesConfig, TaskSpec
from finetune_data_lab.sources import _pmc_licensed_figures
from test_sources import fetcher, png


def material(tmp_path, *, contract="image-claims-2", human="A 30-year-old man",
             article_type="case-report", extra="", references="F1", caption=None,
             required_modalities=(), source_pmcid="PMC123"):
    caption = caption or "Radiograph shows a round lucent lesion."
    base = "https://pmc-oa-opendata.s3.amazonaws.com/PMC123.1/"
    xml = f'''<article article-type="{article_type}" xmlns:xlink="http://www.w3.org/1999/xlink">
    <front><article-meta><article-id pub-id-type="pmc">123</article-id>
    <title-group><article-title>Synthetic bone lesion case report</article-title></title-group>
    <permissions><license xlink:href="https://creativecommons.org/licenses/by/4.0/"/></permissions>
    </article-meta></front><body><sec id="case"><title>Case presentation</title>
    <p>{human} presented with knee pain.</p>
    <p>Radiographs showed a lesion (<xref ref-type="fig" rid="{references}">Figure 1</xref>).</p>
    <p>Biopsy confirmed a benign lesion.</p>
    <fig id="F1"><caption><p>{caption}</p></caption><graphic xlink:href="a"/></fig>{extra}
    </sec></body></article>'''.encode()
    images = {"a.jpg": png("white"), "b.jpg": png("black")}
    media_calls = []

    def handler(request):
        name = Path(request.url.path).name
        if name == "article.xml":
            return httpx.Response(200, content=xml)
        if name in images:
            media_calls.append(name)
            return httpx.Response(200, content=images[name])
        return httpx.Response(404)

    settings = Settings(qa_contract=contract, sources=SourcesConfig(
        enabled=["pmc"], max_records=1, pmc_pairing_mode="single_case",
        pmc_required_modalities=list(required_modalities or (["XR"] if contract == "image-claims-1" else []))))
    task = TaskSpec(description="Synthetic bone image QA", queries=["bone lesion"],
                    modality="radiograph CT MRI", population="human")
    metadata = {"xml_url": base + "article.xml", "license_code": "CC BY",
                "media_urls": [base + name for name in images], "title": "Synthetic bone lesion case report"}
    issues = []
    with fetcher(tmp_path, handler) as client:
        records = _pmc_licensed_figures(source_pmcid, "PMC123.1/", metadata, task, settings,
                                       tmp_path / "collection", client, issues)
    return records, issues, media_calls, xml


def test_opt_in_single_modality_source_keeps_reference_only_original_xml(tmp_path):
    records, issues, calls, xml = material(tmp_path)
    assert not issues and calls == ["a.jpg"] and len(records) == 1
    record = records[0]
    assert record.metadata["case_linkage"]["version"] == "pmc-single-case-4"
    assert record.metadata["case_linkage"]["modalities"] == ["XR"]
    assert record.patient_id is None and record.group_id == "pmc:PMC123"
    assert "Biopsy confirmed" not in record.evidence
    assert [path.read_bytes() for path in (tmp_path / "collection/documents").glob("*.xml")] == [xml]


def test_existing_contract_does_not_acquire_single_modality_admission(tmp_path):
    records, issues, calls, _ = material(tmp_path, contract="image-claims-1")
    assert not records and calls == ["a.jpg"]
    assert any(issue["reason"] == "insufficient_or_duplicate_case_images" for issue in issues)


@pytest.mark.parametrize("kwargs,reason", [
    ({"human": "A 5-year-old dog"}, "nonhuman_case_context"),
    ({"human": "The patient"}, "human_case_context_unconfirmed"),
    ({"article_type": "review-article"}, "not_single_case_article"),
    ({"references": "missing"}, "invalid_case_figure_reference"),
    ({"source_pmcid": "PMC456"}, "invalid_case_linkage"),
])
def test_unsupported_original_case_is_rejected_before_media_download(tmp_path, kwargs, reason):
    records, issues, calls, _ = material(tmp_path, **kwargs)
    assert not records and not calls
    assert any(issue["reason"] == reason for issue in issues)


def test_unreferenced_radiology_in_same_article_is_not_downloaded(tmp_path):
    extra = '<fig id="F2"><caption><p>CT shows another finding.</p></caption><graphic href="b"/></fig>'
    records, issues, calls, _ = material(tmp_path, extra=extra)
    assert len(records) == 1 and calls == ["a.jpg"]
    assert any(issue["reason"] == "case_figure_not_referenced" for issue in issues)
    assert records[0].metadata["case_linkage"]["modalities"] == ["XR"]


def test_one_supported_figure_does_not_hide_explicit_required_modality(tmp_path):
    records, issues, _, _ = material(tmp_path, required_modalities=["MRI"])
    assert not records
    assert any(issue["reason"] == "case_required_modality_missing" and issue["detail"] == "MRI" for issue in issues)


@pytest.mark.parametrize("caption", [
    "Clinical photograph (A) and radiograph (B) show a lesion.",
    "Radiograph (A) and histopathology (B) show a lesion.",
    "PET/CT shows uptake.",
    "MRI and CT show a lesion.",
])
def test_whole_figure_safety_gate_remains_before_image_download(tmp_path, caption):
    records, issues, calls, _ = material(tmp_path, caption=caption)
    assert not records and not calls
    assert any(issue["reason"] == "case_figure_modality_ambiguous" for issue in issues)
