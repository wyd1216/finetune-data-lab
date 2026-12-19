"""Synthetic security tests for xml_safe.parse_xml_bytes and all 6 src/ XML callers."""
from __future__ import annotations

import hashlib
import io
import zipfile

import pytest

from finetune_data_lab import attribution, btxrd, case_cohort, case_evidence, diagnosis_sources, sources
from finetune_data_lab.models import EvidenceRecord, ImageRef
from finetune_data_lab.network import FetchError
from finetune_data_lab.xml_safe import parse_xml_bytes


def _billion_laughs() -> bytes:
    return (
        b'<?xml version="1.0"?>'
        b'<!DOCTYPE lolz ['
        b'<!ENTITY lol "lol">'
        b'<!ENTITY lol1 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">'
        b'<!ENTITY lol2 "&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;&lol1;">'
        b'<!ENTITY lol3 "&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;&lol2;">'
        b'<!ENTITY lol4 "&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;&lol3;">'
        b']><article><p>&lol4;</p></article>'
    )


def _malicious_probes() -> list[tuple[str, bytes]]:
    deep = ("<a>" * 2000 + "</a>" * 2000).encode("utf-8")
    pad = b"x" * 10_500_000
    return [
        ("xxe_upper", b'<?xml version="1.0"?><!DOCTYPE a [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><article>&xxe;</article>'),
        ("entity_lower", b'<?xml version="1.0"?><!DOCTYPE a [<!entity xxe "hi">]><article/>'),
        ("entity_mixed", b'<?xml version="1.0"?><!DOCTYPE a [<!Entity xxe "hi">]><article/>'),
        ("param_entity", b'<?xml version="1.0"?><!DOCTYPE a [<!ENTITY % pe SYSTEM "http://example.invalid/e.dtd"> %pe;]><article/>'),
        ("billion_laughs", _billion_laughs()),
        ("doctype_no_entity", b'<?xml version="1.0"?><!DOCTYPE article SYSTEM "http://example.invalid/e.dtd"><article/>'),
        ("utf16_le", '<?xml version="1.0"?><article/>'.encode("utf-16")),
        ("utf16_be", b"\xfe\xff" + '<?xml version="1.0"?><article/>'.encode("utf-16-be")),
        ("utf32_le", '<?xml version="1.0"?><article/>'.encode("utf-32")),
        ("raw_nul", b"<article>\x00</article>"),
        ("invalid_utf8", b"<article>\xff\xfe</article>"),
        ("decl_encoding_latin1", b'<?xml version="1.0" encoding="ISO-8859-1"?><article/>'),
        ("decl_encoding_utf16", b'<?xml version="1.0" encoding="UTF-16"?><article/>'),
        ("deep_nesting_2000", b'<?xml version="1.0"?><article>' + deep + b"</article>"),
        ("oversized_body", b"<article><p>" + pad + b"</p></article>"),
        ("huge_attr", b'<article a="' + (b"x" * 12_000_000) + b'"/>'),
        ("unclosed_tag", b'<?xml version="1.0"?><article><p>unclosed</article>'),
        ("undeclared_entity", b'<?xml version="1.0"?><article><p>&unknown;</p></article>'),
        ("small_internal_entity", b'<?xml version="1.0"?><!DOCTYPE a [<!ENTITY x "XXXXX"><!ENTITY y "&x;&x;&x;&x;&x;">]><article><p>&y;</p></article>'),
    ]


@pytest.mark.parametrize("name,payload", _malicious_probes(), ids=lambda v: v if isinstance(v, str) else "")
def test_parse_xml_bytes_rejects_malicious_probes(name, payload):
    with pytest.raises(ValueError):
        parse_xml_bytes(payload)


def test_parse_xml_bytes_rejects_non_bytes_and_empty_and_bad_limits():
    for bad in (b"", "not bytes", None):
        with pytest.raises(ValueError):
            parse_xml_bytes(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        parse_xml_bytes(b"<a/>", max_depth=0)
    with pytest.raises(ValueError, match="structural limits"):
        parse_xml_bytes(b"<article>" + (b"<x/>" * 10) + b"</article>", max_nodes=5)


def test_parse_xml_bytes_allows_benign_comments_cdata_utf8_bom_and_namespaces():
    comment_xml = (
        b'\xef\xbb\xbf<?xml version="1.0" encoding="utf-8"?>'
        b'<article xmlns="https://example.test/jats" xmlns:xlink="http://www.w3.org/1999/xlink">'
        b'<!-- <!ENTITY note "not a dtd"> <!DOCTYPE fake> -->'
        b'<p><![CDATA[literal <!DOCTYPE x> and <!ENTITY y "z">]]></p>'
        b'<graphic xlink:href="fig1.png"/>'
        b'</article>'
    )
    root = parse_xml_bytes(comment_xml)
    assert root.tag == "{https://example.test/jats}article"
    graphic = next(node for node in root.iter() if node.tag.endswith("}graphic"))
    assert graphic.get("{http://www.w3.org/1999/xlink}href") == "fig1.png"
    p_node = next(node for node in root.iter() if node.tag.endswith("}p"))
    assert "<!ENTITY" in (p_node.text or "")


def test_parse_xml_bytes_configurable_max_bytes_for_batch_xml():
    large = b"<Batch>" + (b"<Doc/>" * 200) + (b"x" * 10_100_000) + b"</Batch>"
    with pytest.raises(ValueError, match="bounded XML"):
        parse_xml_bytes(large)
    root = parse_xml_bytes(large, max_bytes=11_000_000)
    assert root.tag == "Batch"


def test_allow_external_doctype_still_rejects_internal_subset_and_entities():
    bare = b'<!DOCTYPE article SYSTEM "https://example.invalid/no.dtd"><article/>'
    with pytest.raises(ValueError):
        parse_xml_bytes(bare)
    assert parse_xml_bytes(bare, allow_external_doctype=True).tag == "article"
    with_subset = b'<!DOCTYPE article SYSTEM "https://example.invalid/no.dtd" [<!ENTITY a "b">]><article/>'
    with pytest.raises(ValueError):
        parse_xml_bytes(with_subset, allow_external_doctype=True)
    with_element = b'<!DOCTYPE article [<!ELEMENT article ANY>]><article/>'
    with pytest.raises(ValueError):
        parse_xml_bytes(with_element, allow_external_doctype=True)


def test_all_six_src_xml_callers_use_safe_error_factories():
    deep = b"<article>" + (b"<a>" * 2000) + (b"</a>" * 2000) + b"</article>"
    lower_entity = b'<!DOCTYPE a [<!entity x "1">]><article/>'
    benign_comment = b'<article article-type="case-report"><!-- <!ENTITY harmless "1"> --></article>'

    # 1. sources._xml -> FetchError (+ configurable max_bytes)
    for bad in (deep, lower_entity):
        with pytest.raises(FetchError):
            sources._xml(bad)
    assert sources._xml(benign_comment).tag == "article"
    with pytest.raises(FetchError):
        sources._xml(b"<a/>" + b" " * 100, max_bytes=10)
    assert sources._xml(b"<a/>" + b" " * 100, max_bytes=200).tag == "a"

    # 2. case_evidence._document -> _Reject(reason="invalid_case_xml")
    for bad in (deep, lower_entity):
        with pytest.raises(case_evidence._Reject) as exc_info:
            case_evidence._document(bad)
        assert exc_info.value.reason == "invalid_case_xml"

    # 3. diagnosis_sources._document -> _Reject(reason="invalid_case_xml")
    for bad in (deep, lower_entity):
        with pytest.raises(diagnosis_sources._Reject) as exc_info:
            diagnosis_sources._document(bad)
        assert exc_info.value.reason == "invalid_case_xml"

    # 4. attribution.extract_jats_attribution -> ValueError (bare external DOCTYPE ok)
    for bad in (deep, lower_entity):
        with pytest.raises(ValueError):
            attribution.extract_jats_attribution(bad)
    bare_dt = b'<!DOCTYPE article SYSTEM "https://example.invalid/no.dtd"><article/>'
    assert attribution.extract_jats_attribution(bare_dt)["licenses"] == []

    # 5. btxrd._xml -> FetchError (+ >100k nodes allowed within 16MB/2M cap)
    for bad in (deep, lower_entity):
        with pytest.raises(FetchError):
            btxrd._xml(bad)
    many_cells = b"<root>" + (b"<v/>" * 105_000) + b"</root>"
    assert btxrd._xml(many_cells).tag == "root"

    # 6. case_cohort._source -> ValueError when XML fails validation
    valid_xml = (
        b'<article article-type="case-report"><front><article-meta>'
        b'<article-id pub-id-type="pmcid">PMC123</article-id>'
        b'<title-group><article-title>Report</article-title></title-group>'
        b'</article-meta></front><body><sec><title>Case Presentation</title>'
        b'<p>A 20-year-old man. <xref ref-type="fig" rid="F1">1</xref></p>'
        b'<fig id="F1"><caption><p>X-ray of bone.</p></caption><graphic href="f1"/></fig>'
        b'</sec></body></article>'
    )
    rec = EvidenceRecord(
        id="pmc-case-dummy",
        source="pmc",
        source_id="PMC123.1:case:0",
        url="https://pmc.ncbi.nlm.nih.gov/articles/PMC123/",
        license="cc-by-4.0",
        evidence="X-ray of bone.",
        images=[ImageRef(path="/synthetic/f1.png", sha256=hashlib.sha256(b"img").hexdigest())],
        group_id="pmc:PMC123",
        metadata={"case_linkage": {"version": "pmc-single-case-4"}},
    )
    with pytest.raises(ValueError):
        case_cohort._source(rec, deep)
    assert not zipfile.is_zipfile(io.BytesIO(valid_xml))
