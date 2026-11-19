"""Synthetic discovery index/JATS fixtures; no medical truth or real network."""
import copy
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from finetune_data_lab import bone_trial_sources as trial
from finetune_data_lab.network import DownloadLimit, FetchError
from finetune_data_lab.storage import digest, read_json, write_json


def candidate(pmcid, *, case=1, license="CC BY", subtype="x_ray", title="Bone tumor case", doi=None):
    key = f"{pmcid}_{case:02d}"
    main = key + "_image.jpg"
    return {"document_id": pmcid, "source_case_id": key, "case_key": "multicare:20416562:" + key,
        "generation_ready": False, "global_patient_identity": None,
        "original_case": {"article_id": pmcid, "case_id": key, "case_text": "Synthetic osteosarcoma mention."},
        "article_metadata": {"article_id": pmcid, "title": title, "license": license,
            "original_article_metadata": {"pmcid": pmcid, "case_amount": 1, "doi": doi}},
        "images": [{"medical_reference_validated": False, "original_caption_row": {
            "patient_id": key, "main_image": main, "image_subtype": subtype, "license": license},
            "original_case_image": {"article_id": pmcid, "case_id": key, "image_id": main}}]}


def material(tmp_path, monkeypatch, *, rows=None, development=None, benchmark_docs=None):
    root = tmp_path / "baseline"; root.mkdir()
    rows = rows or [candidate(f"PMC{i}") for i in range(100, 130)]
    path = root / "multicare/cases.jsonl"; path.parent.mkdir()
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    receipts, expected_md5 = [], {}
    for name in trial.MULTICARE_MD5:
        raw = ("synthetic raw " + name).encode()
        target = root / "http" / (hashlib.sha256(name.encode()).hexdigest() + ".bin")
        target.parent.mkdir(exist_ok=True); target.write_bytes(raw)
        expected_md5[name] = hashlib.md5(raw).hexdigest()
        receipts.append({"url": f"https://zenodo.org/records/20416562/files/{name}?download=1",
            "path": target.relative_to(root).as_posix(), **trial._hashes(target)})
    monkeypatch.setattr(trial, "MULTICARE_MD5", expected_md5)
    invocation = {"audit_version": trial.AUDIT_VERSION, "config": {"sources": ["multicare"]}}
    invocation["fingerprint"] = digest(invocation)
    write_json(root / "invocation.json", invocation)
    reservations = {"development_document_exclusions": ["pmcid:" + key for key in development or []], "input_file_sha256": {}}
    reservations["reservation_sha256"] = digest(reservations)
    write_json(root / "candidate-reservations.json", reservations)
    report = {"status": "complete", "config_fingerprint": invocation["fingerprint"], "sources": [{
        "source": "multicare", "execution_status": "complete", "source_receipts": receipts,
        "candidate_cases": len(rows), "candidate_documents": len({r["document_id"] for r in rows})}]}
    write_json(root / "report.json", report)
    rehash_audit(root)
    benchmark = tmp_path / "benchmark.json"
    write_json(benchmark, {"purpose": "evaluation_only", "version": "synthetic-1", "images": [{
        "sha256": "1" * 64, "pixel_sha256": "2" * 64}], "source_documents_version": "source-documents-1",
        "source_documents": [{"source": "pmc", "source_id": key} for key in benchmark_docs or []]})
    return root, benchmark


def rehash_audit(root):
    invocation = read_json(root / "invocation.json")
    manifest = {"audit_version": trial.AUDIT_VERSION, "status": "complete",
        "config_fingerprint": invocation["fingerprint"], "artifacts": {
            path.relative_to(root).as_posix(): trial._hashes(path) for path in root.rglob("*")
            if path.is_file() and path.name != "manifest.json"}}
    manifest["manifest_sha256"] = digest(manifest)
    write_json(root / "manifest.json", manifest)


def freeze(root, benchmark, output, **kwargs):
    return trial.freeze_trial_candidates(root, output, benchmark_manifest=benchmark, **kwargs)


def test_freeze_precedes_filtering_and_preserves_document_groups(tmp_path, monkeypatch):
    rows = [candidate(f"PMC{i}") for i in range(100, 130)]
    rows.extend([candidate("PMC100", case=2), candidate("PMC200", doi="10.1000/copy"),
                 candidate("PMC201", doi="https://doi.org/10.1000/COPY")])
    root, benchmark = material(tmp_path, monkeypatch, rows=rows, development=["PMC101"], benchmark_docs=["PMC102"])
    output = tmp_path / "frozen.json"
    result = freeze(root, benchmark, output, max_documents=10)
    assignments = {r["pmcid"]: r for r in result["assignments"]}
    assert assignments["PMC100"]["source_case_ids"] == ["PMC100_01", "PMC100_02"]
    assert assignments["PMC200"]["group_key"] == assignments["PMC201"]["group_key"]
    assert assignments["PMC200"]["partition"] == assignments["PMC201"]["partition"]
    assert assignments["PMC101"]["exclusion_reasons"] == ["previous_development_document"]
    assert assignments["PMC102"]["exclusion_reasons"] == ["evaluation_only_document"]
    assert len(result["selected_train_pmcids"]) == 10
    assert all(assignments[key]["partition"] == "train" for key in result["selected_train_pmcids"])
    assert result["counts"]["reliable_patients"] is None and not result["clinical_test_set_ready"]
    assert result["image_identity_exclusion_required_after_download"]
    before = output.read_bytes()
    assert freeze(root, benchmark, output, max_documents=10) == result
    assert output.read_bytes() == before
    assert trial.verify_trial_candidates(output, audit_root=root, benchmark_manifest=benchmark) == result
    assert output.read_bytes() == before
    with pytest.raises(ValueError, match="already frozen"):
        freeze(root, benchmark, output, max_documents=9)


def test_development_and_benchmark_exclude_connected_doi_group(tmp_path, monkeypatch):
    rows = [candidate(f"PMC{i}") for i in range(100, 130)]
    rows[0]["article_metadata"]["original_article_metadata"]["doi"] = "10.1000/same"
    rows[1]["article_metadata"]["original_article_metadata"]["doi"] = "10.1000/same"
    root, bm = material(tmp_path, monkeypatch, rows=rows, development=["PMC100"])
    result = freeze(root, bm, tmp_path / "selection.json")
    assert all(r["partition"] == "excluded" for r in result["assignments"] if r["pmcid"] in {"PMC100", "PMC101"})
    assert "PMC101" not in result["selected_train_pmcids"]


@pytest.mark.parametrize("kind", ["artifact", "manifest", "raw_receipt", "case_relation", "image_relation", "patient_truth", "prefix_identity", "duplicate"])
def test_bound_source_or_case_identity_tamper_fails_closed(tmp_path, monkeypatch, kind):
    root, bm = material(tmp_path, monkeypatch)
    path = root / "multicare/cases.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if kind == "artifact": path.write_text(path.read_text() + " ")
    elif kind == "manifest":
        obj = read_json(root / "manifest.json"); obj["status"] = "partial"; write_json(root / "manifest.json", obj)
    elif kind == "raw_receipt":
        obj = read_json(root / "report.json"); obj["sources"][0]["source_receipts"][0]["md5"] = "0" * 32
        write_json(root / "report.json", obj); rehash_audit(root)
    else:
        if kind == "case_relation": rows[0]["original_case"]["article_id"] = "PMC999"
        if kind == "image_relation": rows[0]["images"][0]["original_case_image"]["case_id"] = "PMC100_02"
        if kind == "patient_truth": rows[0]["global_patient_identity"] = rows[0]["source_case_id"]
        if kind == "prefix_identity": rows[0]["source_case_id"] = "PMC100999_01"
        if kind == "duplicate": rows.append(rows[0])
        path.write_text("".join(json.dumps(row) + "\n" for row in rows)); rehash_audit(root)
    with pytest.raises(ValueError): freeze(root, bm, tmp_path / "selection.json")


def test_source_artifact_symlink_rejected(tmp_path, monkeypatch):
    root, bm = material(tmp_path, monkeypatch)
    path = root / "multicare/cases.jsonl"
    original = path.read_bytes(); path.unlink()
    other = tmp_path / "outside.jsonl"; other.write_bytes(original)
    path.symlink_to(other)
    with pytest.raises(ValueError, match="symlink"): freeze(root, bm, tmp_path / "selection.json")


def test_source_audit_cannot_be_used_as_writable_selection_directory(tmp_path, monkeypatch):
    root, bm = material(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="outside the immutable"):
        freeze(root, bm, root / "new-selection.json")
    assert not (root / "new-selection.json").exists()


def test_index_license_and_labels_rank_only_without_promoting_truth(tmp_path, monkeypatch):
    rows = [candidate(f"PMC{i}", license="CC BY-NC", title="No bone tumor identified") for i in range(100, 130)]
    root, bm = material(tmp_path, monkeypatch, rows=rows)
    result = freeze(root, bm, tmp_path / "selection.json")
    assert result["selected_train_pmcids"]
    assert all(not row["generation_ready"] and row["global_patient_id"] is None for row in result["assignments"])
    assert not result["medical_reference_validated"]
    assert trial._hint_priority([candidate("PMC900", title="Prechondrosarcoma unrelated")])[4] is False
    assert trial._hint_priority([candidate("PMC900", title="Chondrosarcoma")])[4] is True


def test_lexical_title_context_ranks_discovery_without_assigning_truth():
    local = trial._hint_priority([candidate("PMC900", title="Ewing sarcoma of the femur")])
    extra = trial._hint_priority([candidate("PMC901", title="Extra skeletal Ewing sarcoma in soft tissue")])
    post = trial._hint_priority([candidate("PMC902", title="Post-Radiotherapy complications in Ewing sarcoma")])
    organ = trial._hint_priority([candidate("PMC903", title="Ewing sarcoma of the pancreas")])
    assert local > extra and local > post and local > organ
    assert local[3] and not organ[3]
    # A title hint may still describe a mimic/differential or an extraosseous
    # tumor at a named bone: all medical/source gates remain required.
    uncertain = trial._hint_priority([candidate("PMC904", title="No bone tumor: soft tissue mimic at the femur")])
    assert uncertain[3] and not uncertain[1]


@pytest.mark.parametrize("limit", [0, 61, True, 2.1])
def test_document_cap_is_enforced(tmp_path, limit):
    with pytest.raises(ValueError, match="1–60"):
        freeze(tmp_path, tmp_path / "bm", tmp_path / "selection.json", max_documents=limit)


def article(*, license_url="https://creativecommons.org/licenses/by/4.0/", article_type="case-report",
            pmcid="PMC123", caption="X-ray shows a lucent lesion.", extra="", narrative="A 21-year-old woman was evaluated."):
    return (f'<article article-type="{article_type}"><front><article-meta>'
        f'<article-id pub-id-type="pmcid">{pmcid}</article-id><title-group><article-title>Bone lesion</article-title></title-group>'
        f'<permissions><license><license-p>{license_url}</license-p></license></permissions>'
        f'</article-meta></front><body><sec><title>Case presentation</title><p>{narrative}</p>'
        '<p>Imaging is shown in <xref ref-type="fig" rid="F1">Figure 1</xref>.</p>'
        f'<fig id="F1"><caption><p>{caption}</p></caption><graphic href="image1"/>{extra}</fig>'
        '</sec></body></article>').encode()


class OriginalFetcher:
    def __init__(self, raw=None, *, prefixes=("PMC123.1/",), metadata=None, truncated=False):
        self.raw, self.calls = raw or article(), []
        self.prefixes, self.truncated = prefixes, truncated
        prefix = sorted(prefixes)[-1] if prefixes else "PMC123.1/"
        self.metadata = metadata or {"pmcid": "PMC123", "license_code": "CC BY", "title": "Synthetic case",
            "xml_url": f"{trial.PMC_BUCKET}/{prefix}article.xml", "media_urls": [f"{trial.PMC_BUCKET}/{prefix}image1.jpg"]}
    def get(self, url, *, max_bytes):
        self.calls.append(url)
        if parse_qs(urlsplit(url).query).get("list-type") == ["2"]:
            return ("<ListBucketResult><IsTruncated>" + str(self.truncated).lower() + "</IsTruncated>" +
                "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in self.prefixes) + "</ListBucketResult>").encode()
        assert url.endswith("article.xml"), "Preflight attempted an image request"
        return self.raw
    def json(self, url, *, max_bytes):
        self.calls.append(url)
        assert "/metadata/" in url
        return self.metadata


def preflight(fetcher, **kwargs):
    return trial.preflight_pmc_document("PMC123", fetcher, allowed_licenses=["cc-by-4.0", "cc-by-3.0", "cc0-1.0"], **kwargs)


def test_original_jats_permission_and_reference_preflight_fetches_zero_images(tmp_path):
    fetcher = OriginalFetcher()
    result = preflight(fetcher, output_root=tmp_path)
    assert result["status"] == "preflight_passed"
    assert len(fetcher.calls) == 3 and result["image_downloads"] == result["model_calls"] == 0
    assert result["source_modalities"] == ["XR"]
    assert result["figures"][0]["figure_id"] == "F1"
    assert result["versioned_licenses"] == ["cc-by-4.0"]
    assert Path(result["original_xml_path"]).read_bytes() == fetcher.raw
    assert not result["medical_reference_validated"] and not result["clinical_test_set_ready"]


@pytest.mark.parametrize("raw,reason", [
    (article(license_url="https://creativecommons.org/licenses/by-nc/4.0/"), "original_license_not_allowed"),
    (article(license_url="CC BY"), "original_license_not_allowed"),
    (article(article_type="research-article"), "unsupported_case_article_type"),
    (article(narrative="A 21-year-old woman was evaluated with two patients."), "ambiguous_multiple_cases"),
    (article(narrative="Our patient was evaluated."), "human_case_context_unconfirmed"),
    (article(narrative="A 21-year-old woman was evaluated in a veterinary case."), "nonhuman_case_context"),
    (article(caption="X-ray from a veterinary dog patient shows a lesion."), "no_supported_referenced_radiology_figures"),
    (article(caption="X-ray and histopathology show findings."), "no_supported_referenced_radiology_figures"),
    (article(extra='<permissions><copyright-statement>Third party</copyright-statement></permissions>'), "no_supported_referenced_radiology_figures"),
])
def test_preflight_rejects_original_rights_and_case_or_figure_failures(raw, reason):
    fetcher = OriginalFetcher(raw)
    result = preflight(fetcher)
    assert result["status"] == "rejected" and result["reasons"][0]["reason"] == reason
    assert len(fetcher.calls) == 3


def test_latest_retracted_version_does_not_fall_back_to_older_original():
    fetcher = OriginalFetcher(prefixes=("PMC123.1/", "PMC123.2/"))
    fetcher.metadata["is_retracted"] = "yes"
    result = preflight(fetcher)
    assert result["reasons"][0]["reason"] == "retracted_latest_version"
    assert result["prefix"] == "PMC123.2/" and len(fetcher.calls) == 2


@pytest.mark.parametrize("prefixes,truncated,reason", [
    (("PMC1234.1/",), False, "no_cloud_version"),
    (("PMC123.1/../",), False, "no_cloud_version"),
    (("PMC123.1/",), True, "truncated_article_versions"),
])
def test_cloud_prefix_lookalikes_or_incomplete_latest_list_rejected(prefixes, truncated, reason):
    fetcher = OriginalFetcher(prefixes=prefixes, truncated=truncated)
    result = preflight(fetcher)
    assert result["reasons"][0]["reason"] == reason and len(fetcher.calls) == 1


@pytest.mark.parametrize("kind", ["cloud", "xml", "xml_prefix", "media_prefix", "unsafe_graphic"])
def test_original_identity_or_prefix_escape_fails_closed(kind):
    fetcher = OriginalFetcher()
    if kind == "cloud": fetcher.metadata["pmcid"] = "PMC1234"
    if kind == "xml": fetcher.raw = article(pmcid="PMC999")
    if kind == "xml_prefix": fetcher.metadata["xml_url"] = trial.PMC_BUCKET + "/PMC123.2/article.xml"
    if kind == "media_prefix": fetcher.metadata["media_urls"] = [trial.PMC_BUCKET + "/PMC123.2/image1.jpg"]
    if kind == "unsafe_graphic": fetcher.raw = article().replace(b'href="image1"', b'href="../image1"')
    if kind == "unsafe_graphic":
        result = preflight(fetcher)
        assert result["reasons"][0]["reason"] == "unsafe_figure_graphic_reference"
    else:
        with pytest.raises(FetchError): preflight(fetcher)


def test_phase_budget_propagates_and_unsupported_id_cannot_initiate_http():
    class Exhausted(OriginalFetcher):
        def get(self, *args, **kwargs): raise DownloadLimit("phase exhausted")
    with pytest.raises(DownloadLimit): preflight(Exhausted())
    fetcher = OriginalFetcher()
    with pytest.raises(ValueError): trial.preflight_pmc_document("PMC123.evil", fetcher, allowed_licenses=["cc-by-4.0"])
    assert not fetcher.calls


def test_new_original_doi_cannot_join_validation_test_or_used_development():
    selection = {"selected_train_pmcids": ["PMC100"], "assignments": [
        {"pmcid": "PMC100", "partition": "train", "document_keys": ["pmcid:PMC100"]},
        {"pmcid": "PMC200", "partition": "test", "document_keys": ["pmcid:PMC200", "doi:10.1000/held"]}],
        "previous_development_global_document_keys": ["pmcid:PMC300", "doi:10.1000/used"]}
    source = {"pmcid": "PMC100", "metadata": {"doi": "10.1000/held"}}
    assert trial.original_document_partition_issue(source, selection)["reason"] == "original_document_connects_reserved_or_excluded_group"
    source["metadata"]["doi"] = "10.1000/used"
    assert trial.original_document_partition_issue(source, selection)["reason"] == "original_document_connects_previous_development"
    source["metadata"]["doi"] = "10.1000/new"
    source["original_attribution"] = {"dois": [{"text": "10.1000/held", "locator": "/synthetic"}]}
    assert trial.original_document_partition_issue(source, selection)["reason"] == "original_document_connects_reserved_or_excluded_group"
    del source["original_attribution"]
    assert trial.original_document_partition_issue(source, selection) is None
    source["pmcid"] = "PMC200"
    assert trial.original_document_partition_issue(source, selection)["reason"] == "original_document_not_frozen_train_candidate"
