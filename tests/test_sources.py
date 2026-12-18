import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from finetune_data_lab.models import Settings, SourcesConfig, TaskSpec
from finetune_data_lab.network import DownloadLimit, FetchError, Fetcher
from finetune_data_lab.sources import (SOURCE_POLICY_VERSION, _hf_queries, _pmc_caption_is_flowchart,
                                      _pmc_caption_matches_modality, _pmc_population_mismatch, _store_image,
                                      canonical_document_keys, collect_sources, normalize_license)


def png(color="black"):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


def fetcher(tmp_path, handler, limit=1_000_000):
    return Fetcher(tmp_path / "cache", limit, retries=0,
                   transport=httpx.MockTransport(handler),
                   resolver=lambda host: ["8.8.8.8"], min_interval=0)


def task():
    return TaskSpec(description="Construct chest radiograph questions", queries=["chest xray"])


def settings(source="huggingface", **kwargs):
    return Settings(sources=SourcesConfig(enabled=[source], max_candidates=5, max_records=10,
                                         hf_max_rows_per_dataset=10, **kwargs))


def test_hf_discovery_pairing_licenses_and_missing_image(tmp_path):
    image = png()
    requests = []

    def handler(request):
        requests.append(request.url.path)
        path = request.url.path
        if path == "/api/datasets":
            return httpx.Response(200, json=[{"id": "medical/good"}, {"id": "medical/gated"},
                                             {"id": "medical/unknown"}])
        if path == "/api/datasets/medical/good":
            return httpx.Response(200, json={"gated": False, "sha": "rev1", "cardData": {"license": "cc-by-4.0"}})
        if path == "/api/datasets/medical/gated":
            return httpx.Response(200, json={"gated": "auto", "cardData": {"license": "cc-by-4.0"}})
        if path == "/api/datasets/medical/unknown":
            return httpx.Response(200, json={"gated": False, "cardData": {}})
        if path == "/splits":
            return httpx.Response(200, json={"splits": [{"config": "default", "split": "train"}]})
        if path == "/rows":
            return httpx.Response(200, json={"num_rows_total": 4, "rows": [
                {"row_idx": 0, "row": {"image": {"src": "https://datasets-server.huggingface.co/image.png"},
                                       "findings": "No focal opacity.", "impression": "No acute abnormality.",
                                       "patient_id": "patient-a", "pmcid": "PMC123", "doi": "https://doi.org/10.1234/Article.A"}},
                {"row_idx": 1, "row": {"caption": "Missing image"}},
                {"row_idx": 2, "row": {"image": {"src": "https://datasets-server.huggingface.co/missing.png"},
                                       "caption": "Chest radiograph"}},
                {"row_idx": 3, "row": {"image": {"src": "https://datasets-server.huggingface.co/image.png"},
                                       "caption": "Truncated caption"}, "truncated_cells": ["caption"]},
            ]})
        if path == "/image.png":
            return httpx.Response(200, content=image)
        return httpx.Response(404)

    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(task(), settings(), tmp_path / "run", fetcher=client)
    assert len(records) == 1
    record = records[0]
    assert record.evidence == "findings: No focal opacity.\nimpression: No acute abnormality."
    assert "radiograph" not in record.evidence.casefold()  # HF reports need not repeat modality.
    assert record.source_id == "medical/good/default/train/0"
    assert record.patient_id == record.group_id
    assert "patient-a" not in record.group_id
    assert record.metadata["global_document_keys"] == ["doi:10.1234/article.a", "pmcid:PMC123"]
    assert record.split == "train"
    assert record.images[0].sha256 == hashlib.sha256(image).hexdigest()
    assert Path(record.images[0].path).read_bytes() == image
    reasons = [issue["reason"] for issue in issues]
    assert reasons.count("unsupported_or_invalid_row") == 3
    assert "gated_or_private" in reasons and "license_not_allowed" in reasons
    assert requests.count("/image.png") == 1


def test_hf_pagination_preserves_image_order_and_record_limit(tmp_path):
    first, second = png("white"), png("black")
    offsets = []

    def handler(request):
        path = request.url.path
        if path == "/api/datasets":
            return httpx.Response(200, json=[{"id": "medical/multiview"}])
        if path.startswith("/api/datasets/"):
            return httpx.Response(200, json={"cardData": {"license": "cc0-1.0"}})
        if path == "/splits":
            return httpx.Response(200, json={"splits": [{"config": "default", "split": "test"}]})
        if path == "/rows":
            offsets.append(int(request.url.params["offset"]))
            return httpx.Response(200, json={"num_rows_total": 1000, "rows": [
                {"row_idx": index, "row": {"images": [{"src": "https://huggingface.co/a.png"},
                                                        {"src": "https://huggingface.co/b.png"}],
                                           "caption": "Paired frontal and lateral chest radiographs."}}
                for index in range(100)]})
        return httpx.Response(200, content=first if path == "/a.png" else second)

    config = settings()
    config.sources.max_records = 2
    config.sources.hf_max_rows_per_dataset = 105
    with fetcher(tmp_path, handler) as client:
        records, _ = collect_sources(task(), config, tmp_path / "run", fetcher=client)
    assert len(records) == 2
    assert offsets == [0]
    assert [item.sha256 for item in records[0].images] == [hashlib.sha256(first).hexdigest(), hashlib.sha256(second).hexdigest()]


@pytest.mark.parametrize("license_form", ["href", "ali_text"])
def test_pmc_2026_cloud_metadata_jats_pairing_and_unsafe_references(tmp_path, license_form):
    image = png()
    base = "https://pmc-oa-opendata.s3.amazonaws.com/PMC123.2/"
    digest = hashlib.md5(image).hexdigest()
    xml = b'''<?xml version="1.0"?>
    <article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta><permissions>
      <license xlink:href="https://creativecommons.org/licenses/by/4.0/"><license-p>CC BY</license-p></license>
    </permissions></article-meta></front><body>
      <fig id="F1"><caption><p>Chest radiograph shows a focal opacity.</p></caption><graphic xlink:href="g1"/></fig>
      <fig id="F2"><caption><p>Chest radiograph with missing figure</p></caption><graphic xlink:href="absent"/></fig>
      <fig id="F3"><caption><p>Chest radiograph with unsafe figure</p></caption><graphic xlink:href="../../outside"/></fig>
      <fig id="F4"><caption><p>Chest radiograph reproduced with permission.</p></caption><graphic xlink:href="g1"/></fig>
      <fig id="F5"><caption><p>Chest radiograph with separate image rights.</p></caption>
        <permissions><license xlink:href="https://creativecommons.org/licenses/by-nc/4.0/"/></permissions>
        <graphic xlink:href="g1"/></fig>
    </body></article>'''
    if license_form == "ali_text":
        xml = xml.replace(
            b'<license xlink:href="https://creativecommons.org/licenses/by/4.0/">',
            b'<license><ali:license_ref xmlns:ali="http://www.niso.org/schemas/ali/1.0/">'
            b'https://creativecommons.org/licenses/by/4.0/</ali:license_ref>')

    def handler(request):
        path = request.url.path
        if path.endswith("esearch.fcgi"):
            assert "open_access[filter]" in request.url.params["term"]
            return httpx.Response(200, json={"esearchresult": {"idlist": ["123"]}})
        if path == "/":
            assert request.url.params["prefix"] == "PMC123."
            return httpx.Response(200, content=b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                                                 b'<CommonPrefixes><Prefix>PMC123.2/</Prefix></CommonPrefixes></ListBucketResult>')
        if path == "/metadata/PMC123.2.json":
            return httpx.Response(200, json={"pmcid": "PMC123", "license_code": "CC BY", "title": "Case study",
                                             "doi": "10.1234/Article.A",
                                             "xml_url": base + "PMC123.2.xml", "media_urls": [base + "g1.png?md5=" + digest]})
        if path.endswith(".xml"):
            return httpx.Response(200, content=xml)
        if path.endswith(".png"):
            return httpx.Response(200, content=image)
        return httpx.Response(404)

    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(task(), settings("pmc"), tmp_path / "run", fetcher=client)
    assert len(records) == 1
    assert records[0].source_id == "PMC123.2:F1"
    assert records[0].group_id == "pmc:PMC123"
    assert records[0].license == "cc-by-4.0"
    assert records[0].metadata["global_document_keys"] == ["doi:10.1234/article.a", "pmcid:PMC123"]
    attribution = records[0].metadata["attribution"]
    assert attribution["source_xml_sha256"] == hashlib.sha256(xml).hexdigest()
    assert attribution["licenses"][0]["paragraphs"][0]["text"] == "CC BY"
    assert records[0].evidence == "Chest radiograph shows a focal opacity."
    assert [item["reason"] for item in issues].count("unsupported_or_invalid_figure") == 2
    assert [item["reason"] for item in issues].count("third_party_figure_rights") == 2
    assert not (tmp_path / "outside").exists()


def test_pmc_license_and_retraction_checked_before_media_download(tmp_path):
    requests = []

    def handler(request):
        requests.append(request.url.path)
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["1", "2"]}})
        if request.url.path == "/":
            identifier = request.url.params["prefix"].rstrip(".")
            return httpx.Response(200, content=f"<ListBucketResult><CommonPrefixes><Prefix>{identifier}.1/</Prefix></CommonPrefixes></ListBucketResult>".encode())
        if request.url.path == "/metadata/PMC1.1.json":
            return httpx.Response(200, json={"license_code": "CC BY-NC", "xml_url": "never"})
        if request.url.path == "/metadata/PMC2.1.json":
            return httpx.Response(200, json={"license_code": "CC BY", "is_retracted": "yes", "xml_url": "never"})
        pytest.fail(f"Unexpected media request: {request.url}")

    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(task(), settings("pmc"), tmp_path / "run", fetcher=client)
    assert records == []
    assert {item["reason"] for item in issues} == {"license_not_allowed", "retracted"}


def test_pmc_modality_shortlist_does_not_spend_record_limit_on_pathology(tmp_path):
    image = png()
    requested = []
    base = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9.1/"
    article = b'''<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>
      <fig id="pathology"><caption><p>Phenotype: deformities of the chest. Histology: skin tissue, H&amp;E, x100.</p></caption><graphic xlink:href="histology"/></fig>
      <fig id="ct"><caption><p>Chest CT shows a focal opacity.</p></caption><graphic xlink:href="ct"/></fig>
      <fig id="cxr"><caption><p>Portable chest radiograph shows left lung opacity.</p></caption><graphic xlink:href="radiograph"/></fig>
    </body></article>'''

    def handler(request):
        requested.append(request.url.path)
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["9"]}})
        if request.url.path == "/":
            return httpx.Response(200, content=b"<ListBucketResult><CommonPrefixes><Prefix>PMC9.1/</Prefix></CommonPrefixes></ListBucketResult>")
        if request.url.path.endswith(".json"):
            return httpx.Response(200, json={"license_code": "CC BY 4.0", "xml_url": base + "PMC9.1.xml",
                                             "media_urls": [base + name + ".png" for name in ("histology", "ct", "radiograph")]})
        if request.url.path.endswith(".xml"):
            return httpx.Response(200, content=article)
        if request.url.path.endswith("/radiograph.png"):
            return httpx.Response(200, content=image)
        pytest.fail("An unrelated figure was downloaded before modality screening")

    cfg = settings("pmc")
    cfg.sources.max_records = 1
    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(task(), cfg, tmp_path / "run", fetcher=client)
    assert len(records) == 1 and records[0].source_id == "PMC9.1:cxr"
    assert [issue["reason"] for issue in issues] == ["modality_filtered", "modality_filtered"]
    assert "/PMC9.1/radiograph.png" in requested


@pytest.mark.parametrize("modality,caption,expected", [
    ("bone radiographs, CT and MRI", "Plain radiograph shows an expansile lesion.", True),
    ("bone radiographs, CT and MRI", "Axial CT shows cortical destruction.", True),
    ("bone radiographs, CT and MRI", "Sagittal magnetic resonance images show a mass.", True),
    ("bone radiographs, CT and MRI", "Histology: H&E section with osteoid.", False),
    ("bone radiographs, CT and MRI", "Survival probability by treatment group.", False),
    ("bone radiographs, CT and MRI", "Clinical photograph of a swollen knee.", False),
    ("bone radiographs", "CT shows a lesion in the distal femur.", False),
    ("computed tomography", "Axial CT shows an expansile lesion.", True),
    ("CT", "Computed tomography shows cortical destruction.", True),
    ("CT", "Histology shows ACTA2-positive tissue.", False),
    ("MRI", "Coronal T2-weighted images show hyperintensity.", True),
    ("MRI", "MR images demonstrate an associated soft tissue mass.", True),
    ("MRI", "STIR images show edema around the lesion.", True),
    ("bone radiographs, CT and MRI", "T1WI coronal images show the lesion margin.", True),
    ("bone radiographs, CT and MRI", "Axial T1W images before and after contrast show enhancement.", True),
    ("MRI", "T2WI images show a fluid-filled component.", True),
    ("MRI", "T2W images demonstrate a bright region.", True),
    ("MRI", "Illustration of STIRRING apparatus.", False),
    ("CT", "STIR images show edema around the lesion.", False),
    ("MRI", "Chest radiograph demonstrates a lesion.", False),
    ("骨肿瘤X线、CT和MRI", "CT显示皮质破坏。", True),
    ("骨肿瘤X线、CT和MRI", "磁共振图像显示软组织肿块。", True),
    ("chest radiograph", "Radiograph shows a femoral lesion.", False),
    ("chest radiograph", "Chest radiograph shows a lung opacity.", True),
    ("chest radiographs and CT", "Axial CT shows a lesion.", True),
    ("ultrasound", "A supported source of a future modality.", True),
])
def test_requested_modality_caption_shortlist(modality, caption, expected):
    subject = task().model_copy(update={"modality": modality})
    assert _pmc_caption_matches_modality(caption, subject) is expected


@pytest.mark.parametrize("population,title,caption,rejected", [
    ("human", "Experimental bone tumors", "Micro-CT images of trabecular bone in control mice.", True),
    ("human", "A mouse model of bone tumor progression", "Radiographic images show a lesion.", True),
    ("human", "Human clinical imaging", "MRI shows a lesion in a patient.", False),
    ("human", "Bone tumor MRI", "T2-weighted images show cortical destruction.", False),
    ("human", "CT of skeletal tumors", "CAT scan shows an expansile lesion.", False),
    ("human", "Imaging of a skeletal lesion in a cat", "CT shows a bone lesion.", True),
    ("human", "Imaging of a skeletal lesion in a dog", "CT shows a bone lesion.", True),
    ("human", "A skeletal lesion in an 8-year-old neutered male cat", "MRI shows a lesion.", True),
    ("human", "Case imaging", "Radiographs of the dog show a bone lesion.", True),
    ("human", "Imaging in dogs", "MRI shows a lesion.", True),
    ("human", "A canine patient with a skeletal lesion", "CT shows a bone lesion.", True),
    ("human", "Feline osteosarcoma", "CT shows a bone lesion.", True),
    ("human", "Veterinary skeletal imaging", "MRI shows a lesion.", True),
    ("human", "Dental CT in a human patient", "The canine tooth root is intact.", False),
    ("human", "Impacted canine in an adolescent", "CT shows the human canine teeth.", False),
    ("human", "Treatment of impacted canine cases", "Dental CT shows the tooth root.", False),
    ("human", "Lesion identified in a CAT scan", "CT demonstrates a bone lesion.", False),
    ("human", "Lesion identified in a CAT-scan", "CT demonstrates a bone lesion.", False),
    ("human", "Human infection in a cat-scratch disease patient", "CT shows a lesion.", False),
    ("human", "Fracture in a dog-bite injury", "Radiograph shows a fracture.", False),
    ("human", "A bone lesion in a dog owner", "CT shows a lesion.", False),
    ("human", "骨肿瘤影像", "小鼠CT图像显示骨皮质破坏。", True),
    ("animal", "A mouse model", "Micro-CT images of control mice.", False),
    ("unspecified", "A mouse model", "Micro-CT images of control mice.", False),
    ("animal", "Imaging of a bone lesion in a cat", "CT shows a lesion.", False),
    ("unspecified", "Imaging of a bone lesion in a dog", "CT shows a lesion.", False),
])
def test_population_screen_only_excludes_explicit_nonhuman_context_for_human_task(
        population, title, caption, rejected):
    subject = task().model_copy(update={"population": population})
    assert _pmc_population_mismatch(caption, title, subject) is rejected


@pytest.mark.parametrize("caption,rejected", [
    ("Flow diagram of inclusion and exclusion of patients undergoing CT-guided bone biopsy.", True),
    ("Flow diagram of CT-guided bone biopsy outcomes.", True),
    ("Flowchart of patients with MRI findings.", True),
    ("Figure 2. Patient flow chart for the CT cohort.", True),
    ("Bone lesions with pre-biopsy MRI categorized by their solid and cystic components.", False),
    ("(A) Flow diagram of recruitment. (B) CT images show a lytic lesion.", False),
    ("Flow diagram and MRI images of the lesion.", False),
    ("Flow diagram in panel A. (B) CT images demonstrate cortical destruction.", False),
    ("MRI images show a lesion; the study flow diagram is presented separately.", False),
])
def test_flowchart_screen_does_not_mistake_ct_keywords_or_composites_for_radiology(caption, rejected):
    assert _pmc_caption_is_flowchart(caption) is rejected


def test_pmc_human_population_and_whole_flowcharts_are_rejected_before_media(tmp_path):
    base = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9.1/"
    downloaded = []
    article = b'''<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>
      <fig id="mouse"><caption><p>Micro-CT images of trabecular bones of control mice.</p></caption><graphic xlink:href="mouse"/></fig>
      <fig id="flow"><caption><p>Flow diagram of patients receiving CT-guided bone biopsies.</p></caption><graphic xlink:href="flow"/></fig>
      <fig id="human"><caption><p>MRI demonstrates a distal femoral lesion with cortical destruction.</p></caption><graphic xlink:href="human"/></fig>
    </body></article>'''

    def handler(request):
        path = request.url.path
        if path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["9"]}})
        if path == "/":
            return httpx.Response(200, content=b"<ListBucketResult><CommonPrefixes><Prefix>PMC9.1/</Prefix></CommonPrefixes></ListBucketResult>")
        if path.endswith(".json"):
            return httpx.Response(200, json={"license_code": "CC BY 4.0", "title": "Bone lesion imaging",
                "xml_url": base + "article.xml", "media_urls": [base + name + ".png" for name in ("mouse", "flow", "human")]})
        if path.endswith(".xml"):
            return httpx.Response(200, content=article)
        assert path.endswith("/human.png"), "Animals/flowcharts must be rejected before image downloads"
        downloaded.append(path)
        return httpx.Response(200, content=png())

    subject = TaskSpec(description="Human bone tumor image QA", modality="CT and MRI", queries=["bone tumors"], population="human")
    cfg = settings("pmc")
    cfg.sources.max_records = 1
    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(subject, cfg, tmp_path / "run", fetcher=client)
    assert [record.source_id for record in records] == ["PMC9.1:human"]
    assert downloaded == ["/PMC9.1/human.png"]
    assert [(issue["source_id"], issue["reason"]) for issue in issues] == [
        ("PMC9.1:mouse", "population_filtered"), ("PMC9.1:flow", "figure_type_filtered")]


@pytest.mark.parametrize("animal_title_location", ["metadata", "jats"])
@pytest.mark.parametrize("animal_title", [
    "A mouse model of bone tumor progression",
    "Imaging of a skeletal lesion in a cat",
    "Imaging of a skeletal lesion in a dog",
    "A canine patient with a skeletal lesion",
    "Feline osteosarcoma imaging",
])
def test_pmc_animal_title_excludes_generic_radiology_caption_before_download(
        tmp_path, animal_title_location, animal_title):
    base = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9.1/"

    def handler(request):
        path = request.url.path
        if path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["9"]}})
        if path == "/":
            return httpx.Response(200, content=b"<ListBucketResult><CommonPrefixes><Prefix>PMC9.1/</Prefix></CommonPrefixes></ListBucketResult>")
        if path.endswith(".json"):
            title = animal_title if animal_title_location == "metadata" else "Bone tumors"
            return httpx.Response(200, json={"license_code": "CC BY 4.0", "title": title,
                "xml_url": base + "article.xml", "media_urls": [base + "ct.png"]})
        if path.endswith(".xml"):
            title = animal_title if animal_title_location == "jats" else "Bone tumors"
            xml = f'''<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta><title-group>
              <article-title>{title}</article-title></title-group></article-meta></front><body>
              <fig id="F1"><caption><p>CT images demonstrate cortical destruction.</p></caption><graphic xlink:href="ct"/></fig>
            </body></article>'''
            return httpx.Response(200, content=xml.encode())
        pytest.fail("Animal figure must not be downloaded for a human task")

    subject = TaskSpec(description="Human bone tumor QA", modality="CT", queries=["bone tumors"], population="human")
    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(subject, settings("pmc"), tmp_path / "run", fetcher=client)
    assert records == []
    assert [issue["reason"] for issue in issues] == ["population_filtered", "no_supported_figures"]


def test_pmc_mixed_modalities_filter_before_download_and_keep_paired_graphics(tmp_path):
    base = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9.1/"
    downloaded = []
    article = b'''<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>
      <fig id="histology"><caption><p>Histology of the tumor, H&amp;E.</p></caption><graphic xlink:href="hist"/></fig>
      <fig id="plot"><caption><p>Patient survival curves.</p></caption><graphic xlink:href="plot"/></fig>
      <fig id="ct"><caption><p>Axial CT shows cortical destruction.</p></caption><graphic xlink:href="ct"/></fig>
      <fig id="mixed"><caption><p>Radiograph and MRI show a lesion.</p></caption><graphic xlink:href="xray"/><graphic xlink:href="mri"/></fig>
    </body></article>'''
    images = {"ct": png("red"), "xray": png("green"), "mri": png("blue")}

    def handler(request):
        path = request.url.path
        if path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["9"]}})
        if path == "/":
            return httpx.Response(200, content=b"<ListBucketResult><CommonPrefixes><Prefix>PMC9.1/</Prefix></CommonPrefixes></ListBucketResult>")
        if path.endswith(".json"):
            return httpx.Response(200, json={"license_code": "CC BY 4.0", "xml_url": base + "article.xml",
                "media_urls": [base + name + ".png" for name in ("hist", "plot", "ct", "xray", "mri")]})
        if path.endswith(".xml"):
            return httpx.Response(200, content=article)
        name = Path(path).stem
        assert name in images, "Histology/plot must be excluded before download"
        downloaded.append(name)
        return httpx.Response(200, content=images[name])

    subject = task().model_copy(update={"modality": "bone radiographs, CT and MRI", "queries": ["bone tumors"]})
    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(subject, settings("pmc"), tmp_path / "run", fetcher=client)
    assert [record.source_id for record in records] == ["PMC9.1:ct", "PMC9.1:mixed"]
    assert downloaded == ["ct", "xray", "mri"]
    assert [image.sha256 for image in records[1].images] == [
        hashlib.sha256(images[name]).hexdigest() for name in ("xray", "mri")]
    assert {record.group_id for record in records} == {"pmc:PMC9"}
    assert [item["reason"] for item in issues] == ["modality_filtered", "modality_filtered"]


def test_pmc_remaining_record_allowance_stops_download_inside_later_article(tmp_path):
    downloaded = []

    def handler(request):
        path = request.url.path
        if path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["1", "2"]}})
        if path == "/":
            prefix = request.url.params["prefix"] + "1/"
            return httpx.Response(200, content=f"<ListBucketResult><CommonPrefixes><Prefix>{prefix}</Prefix></CommonPrefixes></ListBucketResult>".encode())
        if path.endswith(".json"):
            version = Path(path).stem
            base = f"https://pmc-oa-opendata.s3.amazonaws.com/{version}/"
            return httpx.Response(200, json={"license_code": "CC BY 4.0", "xml_url": base + "article.xml",
                "media_urls": [base + f"F{index}.png" for index in range(1, 4)]})
        if path.endswith(".xml"):
            count = 1 if "PMC1.1" in path else 3
            figures = "".join(f'<fig id="F{index}"><caption><p>CT shows cortical destruction.</p></caption>'
                f'<graphic xlink:href="F{index}"/></fig>' for index in range(1, count + 1))
            return httpx.Response(200, content=(f'<article xmlns:xlink="http://www.w3.org/1999/xlink"><body>{figures}</body></article>').encode())
        downloaded.append(path)
        assert path != "/PMC2.1/F3.png", "Do not download a figure outside the remaining record allowance"
        return httpx.Response(200, content=png())

    cfg = settings("pmc")
    cfg.sources.max_records = 3
    subject = task().model_copy(update={"modality": "bone CT", "queries": ["bone tumors"]})
    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(subject, cfg, tmp_path / "run", fetcher=client)
    assert [record.source_id for record in records] == ["PMC1.1:F1", "PMC2.1:F1", "PMC2.1:F2"]
    assert len(downloaded) == 3 and issues == []


@pytest.mark.parametrize("latest_license,retracted,expected_version", [
    ("CC BY 4.0", "no", "PMC9.2"),
    ("CC BY-NC", "no", "PMC9.1"),
    ("CC BY 4.0", "yes", None),
])
def test_pmc_uses_latest_eligible_version_and_never_falls_back_after_retraction(
        tmp_path, latest_license, retracted, expected_version):
    requested = []

    def handler(request):
        path = request.url.path
        requested.append(path)
        if path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": ["9"]}})
        if path == "/":
            return httpx.Response(200, content=b"<ListBucketResult><CommonPrefixes><Prefix>PMC9.1/</Prefix></CommonPrefixes>"
                                                 b"<CommonPrefixes><Prefix>PMC9.2/</Prefix></CommonPrefixes></ListBucketResult>")
        if path.endswith(".json"):
            latest = path.endswith("PMC9.2.json")
            version = "PMC9.2" if latest else "PMC9.1"
            base = "https://pmc-oa-opendata.s3.amazonaws.com/" + version + "/"
            return httpx.Response(200, json={"license_code": latest_license if latest else "CC BY 4.0",
                                             "is_retracted": retracted if latest else "no",
                                             "xml_url": base + version + ".xml", "media_urls": [base + "cxr.png"]})
        if path.endswith(".xml"):
            return httpx.Response(200, content=b'<article xmlns:xlink="http://www.w3.org/1999/xlink"><body><fig id="F1">'
                                                 b'<caption><p>Chest radiograph shows a focal opacity.</p></caption>'
                                                 b'<graphic xlink:href="cxr"/></fig></body></article>')
        return httpx.Response(200, content=png())

    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(task(), settings("pmc"), tmp_path / "run", fetcher=client)
    if expected_version == "PMC9.1":
        assert requested.index("/metadata/PMC9.2.json") < requested.index("/metadata/PMC9.1.json")
    if expected_version:
        assert len(records) == 1 and records[0].metadata["version"] == expected_version
    else:
        assert records == [] and [item["reason"] for item in issues] == ["retracted"]
        assert "/metadata/PMC9.1.json" not in requested
    if expected_version == "PMC9.2":
        assert "/metadata/PMC9.1.json" not in requested


def test_webp_normalization_keeps_original_bytes_hash_and_pixels(tmp_path):
    buffer = io.BytesIO()
    Image.new("RGB", (12, 10), "white").save(buffer, format="WEBP", lossless=True)
    original = buffer.getvalue()
    provenance = []
    reference = _store_image(original, tmp_path, provenance)
    assert Path(reference.path).suffix == ".png"
    assert hashlib.sha256(Path(reference.path).read_bytes()).hexdigest() == reference.sha256
    assert provenance[0]["original_sha256"] == hashlib.sha256(original).hexdigest()
    assert provenance[0]["original_format"] == "WEBP"
    assert provenance[0]["conversion"] == "webp_to_png"
    assert Path(provenance[0]["original_path"]).read_bytes() == original
    with Image.open(io.BytesIO(original)) as source, Image.open(reference.path) as delivered:
        assert source.tobytes() == delivered.tobytes()


def test_download_exhaustion_keeps_previously_collected_records(tmp_path):
    image = png()

    def handler(request):
        path = request.url.path
        if path == "/api/datasets":
            return httpx.Response(200, json=[{"id": "medical/source"}])
        if path.startswith("/api/datasets/"):
            return httpx.Response(200, json={"cardData": {"license": "cc-by-4.0"}})
        if path == "/splits":
            return httpx.Response(200, json={"splits": [{"config": "default", "split": "train"}]})
        if path == "/rows":
            return httpx.Response(200, json={"rows": [
                {"row_idx": 0, "row": {"image": {"src": "https://huggingface.co/a.png"}, "caption": "Image one"}},
                {"row_idx": 1, "row": {"image": {"src": "https://huggingface.co/b.png"}, "caption": "Image two"}}]})
        if path == "/a.png":
            return httpx.Response(200, content=image)
        return httpx.Response(200, headers={"content-length": "10000000"}, stream=httpx.ByteStream(b""))

    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(task(), settings(), tmp_path / "run", fetcher=client)
    assert len(records) == 1
    assert issues[-1]["reason"] == "download_budget_exhausted"


def test_network_cache_survives_restart_and_does_not_charge_twice(tmp_path):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, content=b"cached bytes")

    url = "https://huggingface.co/a"
    with fetcher(tmp_path, handler) as client:
        assert client.get(url) == b"cached bytes"
        assert client.downloaded == len(b"cached bytes")
    with fetcher(tmp_path, handler) as client:
        assert client.get(url) == b"cached bytes"
        assert client.downloaded == len(b"cached bytes")
    assert len(calls) == 1


def test_network_download_budget_and_partial_read_ledger(tmp_path):
    class Chunks(httpx.SyncByteStream):
        def __iter__(self):
            yield b"a" * 10
            yield b"b" * 10

    with fetcher(tmp_path, lambda request: httpx.Response(200, stream=Chunks()), limit=15) as client:
        with pytest.raises(DownloadLimit):
            client.get("https://huggingface.co/large")
        assert client.downloaded == 20
    assert json.loads((tmp_path / "cache" / "download_ledger.json").read_text())["downloaded_bytes"] == 20
    with fetcher(tmp_path, lambda request: pytest.fail("Budget must survive restart"), limit=15) as client:
        with pytest.raises(DownloadLimit):
            client.get("https://huggingface.co/different")


@pytest.mark.parametrize("url", ["http://huggingface.co/a", "https://127.0.0.1/a", "https://localhost/a",
                                 "https://huggingface.co:444/a", "https://user:pass@huggingface.co/a",
                                 "https://huggingface.co.evil.example/a"])
def test_network_blocks_unsafe_urls(tmp_path, url):
    with fetcher(tmp_path, lambda request: pytest.fail("Unsafe URL reached transport")) as client:
        with pytest.raises(FetchError):
            client.get(url)


def test_network_blocks_private_dns_and_redirect(tmp_path):
    with fetcher(tmp_path, lambda request: httpx.Response(302, headers={"location": "https://127.0.0.1/private"})) as client:
        with pytest.raises(FetchError, match="outside"):
            client.get("https://huggingface.co/a")
    with fetcher(tmp_path, lambda request: pytest.fail("Private DNS reached transport")) as client:
        client.resolver = lambda host: ["10.1.2.3"]
        with pytest.raises(FetchError, match="non-public"):
            client.get("https://huggingface.co/a")


@pytest.mark.parametrize("raw, expected", [("CC BY 4.0", "cc-by-4.0"), ("CC BY-NC", "cc-by-nc"),
                                         ("https://creativecommons.org/licenses/by/3.0/", "cc-by-3.0"),
                                         ("https://creativecommons.org/publicdomain/zero/1.0/", "cc0-1.0")])
def test_license_normalization(raw, expected):
    assert normalize_license(raw) == expected


def test_global_document_keys_normalize_only_recognized_article_identifiers():
    assert canonical_document_keys("pmc000123", "PMC123", "doi: 10.1234/Article.A",
                                   "https://dx.doi.org/10.1234/ARTICLE.A") == [
        "doi:10.1234/article.a", "pmcid:PMC123"]
    assert canonical_document_keys("patient-a", "study-123", "article-123", "PMC0", "PMC12-extra",
                                   "not a DOI", "10.12/short-prefix", "https://example.org/10.1234/fake",
                                   "https://[invalid", None, 123) == []


def test_pmc_relevance_and_query_allowances_prevent_first_query_starvation(tmp_path):
    searched, opened = [], []
    subject = task().model_copy(update={"queries": ["specific findings", "anatomy", "chest radiography"]})
    cfg = settings("pmc")
    cfg.sources.max_candidates = 8

    def handler(request):
        if request.url.path.endswith("esearch.fcgi"):
            term = request.url.params["term"]
            assert request.url.params["sort"] == "relevance"
            assert int(request.url.params["retmax"]) <= 8
            searched.append(term)
            offset = len(searched) * 100
            # Deliberately violate retmax: the collector must enforce its own
            # per-query and global candidate ceilings, not trust the service.
            return httpx.Response(200, json={"esearchresult": {"idlist": [str(offset+i) for i in range(20)]}})
        if request.url.path == "/":
            opened.append(request.url.params["prefix"])
            return httpx.Response(200, content=b"<ListBucketResult/>")
        pytest.fail("Unexpected request past empty version listing")

    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(subject, cfg, tmp_path / "run", fetcher=client)
    assert not records
    assert len(searched) == 3
    assert [sum(prefix.startswith(f"PMC{index}") for prefix in opened) for index in (1, 2, 3)] == [2, 3, 3]
    assert len(opened) == 8
    assert len(issues) == 8 and all(item["reason"] == "no_cloud_version" for item in issues)
    log = [json.loads(line) for line in (tmp_path / "run/discovery_searches.jsonl").read_text().splitlines()]
    assert [row["candidate_allowance"] for row in log] == [2, 3, 3]
    assert all(row["source_policy_version"] == SOURCE_POLICY_VERSION for row in log)


def test_hf_concise_modality_fallback_finds_pairs_without_manual_dataset_ids(tmp_path):
    searched = []
    subject = task().model_copy(update={"modality": "Chest radiography",
        "queries": ["Chest radiograph findings", "Chest radiograph anatomy", "Chest radiography"]})
    cfg = settings()
    cfg.sources.max_records = 1

    def handler(request):
        path = request.url.path
        if path == "/api/datasets":
            query = request.url.params["search"]
            searched.append(query)
            return httpx.Response(200, json=[{"id": "synthetic/paired-chest"}] if query == "chest" else [])
        if path.startswith("/api/datasets/"):
            return httpx.Response(200, json={"cardData": {"license": "cc-by-4.0"}})
        if path == "/splits":
            return httpx.Response(200, json={"splits": [{"config": "default", "split": "train"}]})
        if path == "/rows":
            return httpx.Response(200, json={"rows": [{"row_idx": 0, "row": {
                "image": {"src": "https://huggingface.co/fixture.png"}, "report": "Synthetic source finding."}}]})
        if path == "/fixture.png":
            return httpx.Response(200, content=png())
        pytest.fail("Unexpected request")

    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(subject, cfg, tmp_path / "run", fetcher=client)
    assert len(records) == 1 and issues == []
    assert searched == ["Chest radiograph findings", "chest"]
    assert records[0].metadata["query"] == "chest"
    assert all("/" not in query for query in _hf_queries(subject))
    assert _hf_queries(subject.model_copy(update={"modality": "brain MRI"}))[1] == "brain MRI"


def test_hf_bone_multimodal_queries_keep_subject_and_expand_only_requested_modalities():
    subject = TaskSpec(description="Bone tumor image questions", modality="bone radiographs, CT and MRI",
        disease="bone tumors", queries=["bone tumor imaging", "osteosarcoma radiograph"])
    queries = _hf_queries(subject)
    assert queries[0] == "bone tumor imaging"
    assert all(value in queries for value in ("xray", "radiograph", "CT", "MRI", "osteosarcoma radiograph"))
    assert len(queries) == len({value.casefold() for value in queries})
    assert not any("/" in value for value in queries)
    mri_only = _hf_queries(subject.model_copy(update={"modality": "MRI", "queries": ["bone tumor MRI"]}))
    assert mri_only == ["bone tumor MRI", "MRI"]
    assert _hf_queries(task()) == ["chest xray", "chest", "cxr", "xray"]


def test_hf_query_allowances_skip_duplicate_candidates_and_keep_global_cap(tmp_path):
    queried, inspected = [], []
    subject = task().model_copy(update={"queries": ["specific radiography findings", "fallback query"]})
    cfg = settings()
    cfg.sources.max_candidates = 5

    def handler(request):
        path = request.url.path
        if path == "/api/datasets":
            queried.append(request.url.params["search"])
            assert int(request.url.params["limit"]) <= 5
            # The overlap must not consume the next query's allowance.
            candidates = ["source/shared", *[f"source/query{len(queried)}-{index}" for index in range(10)]]
            return httpx.Response(200, json=[{"id": identifier} for identifier in candidates])
        if path.startswith("/api/datasets/"):
            inspected.append(path.removeprefix("/api/datasets/"))
            return httpx.Response(200, json={"gated": True, "cardData": {"license": "cc-by-4.0"}})
        pytest.fail("Gated sources must not be downloaded")

    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(subject, cfg, tmp_path / "run", fetcher=client)
    assert not records
    assert queried == _hf_queries(subject)
    assert len(inspected) == len(set(inspected)) == 5
    assert inspected.count("source/shared") == 1
    assert len(issues) == 5 and {item["reason"] for item in issues} == {"gated_or_private"}


def test_combined_sources_never_exceed_candidate_or_record_allowances(tmp_path):
    visited = []
    cfg = settings()
    cfg.sources.enabled = ["pmc", "huggingface"]
    cfg.sources.max_candidates = 5

    def handler(request):
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": [str(index) for index in range(1, 20)]}})
        if request.url.path == "/":
            visited.append(("pmc", request.url.params["prefix"]))
            return httpx.Response(200, content=b"<ListBucketResult/>")
        if request.url.path == "/api/datasets":
            return httpx.Response(200, json=[{"id": f"source/{index}"} for index in range(20)])
        if request.url.path.startswith("/api/datasets/"):
            visited.append(("hf", request.url.path))
            return httpx.Response(200, json={"gated": True})
        pytest.fail("Unexpected media download")

    with fetcher(tmp_path, handler) as client:
        records, _ = collect_sources(task(), cfg, tmp_path / "run", fetcher=client)
    assert not records
    assert [source for source, _ in visited].count("pmc") == 3
    assert [source for source, _ in visited].count("hf") == 2
    assert len(visited) == cfg.sources.max_candidates


@pytest.mark.parametrize("order,expected", [
    (["btxrd", "pmc", "huggingface"], [("btxrd", 1), ("pmc", 2), ("huggingface", 2)]),
    (["pmc", "huggingface", "btxrd"], [("pmc", 2), ("huggingface", 2), ("btxrd", 1)]),
    (["pmc", "btxrd"], [("pmc", 4), ("btxrd", 1)]),
    (["btxrd"], [("btxrd", 1)]),
])
def test_fixed_source_reserves_one_candidate_in_any_connector_order(tmp_path, monkeypatch, order, expected):
    from finetune_data_lab import sources
    visited = []

    def collector(name):
        def collect(task, settings, root, fetcher, issues, candidate_limit):
            visited.append((name, candidate_limit))
            return []
        return collect

    monkeypatch.setattr(sources, "_pmc_records", collector("pmc"))
    monkeypatch.setattr(sources, "_hf_records", collector("huggingface"))
    monkeypatch.setitem(sys.modules, "finetune_data_lab.btxrd", SimpleNamespace(btxrd_records=collector("btxrd")))
    cfg = settings()
    cfg.sources.enabled = order
    with fetcher(tmp_path, lambda request: pytest.fail("No live network calls")) as client:
        records, issues = collect_sources(task(), cfg, tmp_path / "run", fetcher=client)
    assert records == [] and issues == []
    assert visited == expected
    assert sum(allowance for _, allowance in visited) <= cfg.sources.max_candidates


@pytest.mark.parametrize("quotas,global_limit,expected", [
    ({"pmc": 2, "btxrd": 3}, 10, [("pmc", 2), ("btxrd", 3)]),
    ({"pmc": 2, "btxrd": 3}, 4, [("pmc", 2), ("btxrd", 2)]),
    ({}, 4, [("pmc", 4)]),
])
def test_explicit_source_record_quotas_share_global_cap_without_changing_default(
        tmp_path, monkeypatch, quotas, global_limit, expected):
    from finetune_data_lab import sources
    visited = []

    def collector(name):
        def collect(task, settings, root, fetcher, issues, candidate_limit):
            visited.append((name, settings.sources.max_records))
            # This seam only exercises orchestration; record validation belongs
            # to the real connector and normalization tests.
            return [object() for _ in range(settings.sources.max_records)]
        return collect

    monkeypatch.setattr(sources, "_pmc_records", collector("pmc"))
    monkeypatch.setitem(sys.modules, "finetune_data_lab.btxrd", SimpleNamespace(btxrd_records=collector("btxrd")))
    cfg = settings()
    cfg.sources.enabled = ["pmc", "btxrd"]
    cfg.sources.max_records = global_limit
    cfg.sources.max_records_per_source = quotas
    with fetcher(tmp_path, lambda request: pytest.fail("No live network calls")) as client:
        records, issues = collect_sources(task(), cfg, tmp_path / "run", fetcher=client)
    assert visited == expected and issues == []
    assert len(records) == sum(limit for _, limit in expected) <= global_limit


def test_hf_unrecognized_splits_never_reach_rows_or_random_partitioning(tmp_path):
    requested = []
    names = ["holdout", "calibration", "train_extra", "dev", "", None, "TEST", " valid ", "Train"]

    def handler(request):
        path = request.url.path
        if path == "/api/datasets":
            return httpx.Response(200, json=[{"id": "medical/mixed"}])
        if path.startswith("/api/datasets/"):
            return httpx.Response(200, json={"cardData": {"license": "cc0-1.0"}})
        if path == "/splits":
            return httpx.Response(200, json={"splits": [{"config": "default", "split": name} for name in names]})
        if path == "/rows":
            requested.append(request.url.params["split"])
            return httpx.Response(200, json={"num_rows_total": 1, "rows": [
                {"row_idx": 0, "row": {"image": "https://huggingface.co/a.png", "caption": "Image"}}]})
        return httpx.Response(200, content=png())

    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(task(), settings(), tmp_path / "run", fetcher=client)
    assert requested == names[-3:]
    assert [(row.metadata["original_split"], row.split) for row in records] == [
        ("TEST", "test"), (" valid ", "validation"), ("Train", "train")]
    assert [item["reason"] for item in issues].count("unsupported_official_split") == 6


def test_hf_patient_key_ignores_surrounding_space_and_rejects_boolean_ids():
    from finetune_data_lab.sources import _group

    def identity(patient, source="first"):
        return _group(source, {"patient_id": patient}, "row")

    assert identity(" p1 ") == identity("p1") != identity("p1", "second")
    assert identity(0) == identity("0")
    assert identity("p1") != identity("P1")  # Local keys need not be case insensitive.
    with pytest.raises(FetchError, match="identity"):
        identity(True)


def test_hf_missing_or_invalid_row_id_fails_before_image_download(tmp_path):
    def handler(request):
        path = request.url.path
        if path == "/api/datasets":
            return httpx.Response(200, json=[{"id": "medical/mixed"}])
        if path.startswith("/api/datasets/"):
            return httpx.Response(200, json={"cardData": {"license": "cc0-1.0"}})
        if path == "/splits":
            return httpx.Response(200, json={"splits": [{"config": "default", "split": "train"}]})
        if path == "/rows":
            row = {"image": "https://huggingface.co/a.png", "caption": "Image"}
            return httpx.Response(200, json={"num_rows_total": 4, "rows": [
                {"row": row}, {"row_idx": True, "row": row}, {"row_idx": -1, "row": row},
                {"row_idx": 3, "row": {**row, "patient_id": False}}]})
        pytest.fail("Invalid identity led to an image request")

    with fetcher(tmp_path, handler) as client:
        records, issues = collect_sources(task(), settings(), tmp_path / "run", fetcher=client)
    assert not records
    assert [item["reason"] for item in issues].count("unsupported_or_invalid_row") == 4
