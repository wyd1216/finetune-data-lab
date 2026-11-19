"""Bounded, literal JATS front-matter attribution; no license interpretation.

Store the returned object as public ``metadata["attribution"]``, separate from
training prompts. Text is XML-decoded Unicode with mixed-content order and
whitespace retained, not a byte-for-byte XML serialization. Locators use local
element names and one-based sibling indices; ``jats_namespace`` disambiguates
the source vocabulary. Source XML bytes remain the immutable authority.

Missing fields stay empty. Exceeding a limit raises ValueError rather than
silently truncating attribution or copyright terms. No external DTD, URL, or
source instruction is fetched or executed; entity declarations are rejected.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import xml.etree.ElementTree as ET


ATTRIBUTION_VERSION = "jats-attribution-1"
MAX_XML_BYTES = 10_000_000
MAX_XML_NODES = 100_000
MAX_XML_DEPTH = 128
MAX_TEXT_CHARS = 16_384
MAX_AUTHORS = 256
MAX_LICENSES = 16
MAX_LIST_ITEMS = 64
MAX_OUTPUT_CHARS = 131_072
_XLINK = "http://www.w3.org/1999/xlink"
_ALI = "http://www.niso.org/schemas/ali/1.0/"


def _name(tag: str) -> tuple[str, str]:
    if tag.startswith("{"):
        namespace, local = tag[1:].split("}", 1)
        return namespace, local
    return "", tag


def _bounded(value: str | None) -> str | None:
    if value is not None and len(value) > MAX_TEXT_CHARS:
        raise ValueError("Attribution text exceeds the field length limit")
    return value


def _items(items: list, maximum: int = MAX_LIST_ITEMS) -> list:
    if len(items) > maximum:
        raise ValueError("Attribution list exceeds the item limit")
    return items


def _checked_output(result: dict) -> dict:
    if len(json.dumps(result, ensure_ascii=False)) > MAX_OUTPUT_CHARS:
        raise ValueError("Attribution output exceeds the total length limit")
    return result


def extract_jats_attribution(article_xml: bytes) -> dict:
    """Extract credit/rights from one article/front/article-meta only.

    ``authors`` retains explicit authors and contributors with an unspecified
    role; their ``contrib_type`` is respectively ``"author"`` or None. Other
    explicit contributor types (e.g. editor) are not represented as authors.
    Names retain source component order and spelling without constructing a
    Westernized display name. Multiple name alternatives stay with one author.

    A missing front/article-meta is valid and yields empty fields. Ambiguous
    multiple front/article-meta/title structures are rejected. The result is
    attribution evidence, not a license allowlist decision or proof of rights.
    """
    if (not isinstance(article_xml, bytes) or not article_xml
            or len(article_xml) > MAX_XML_BYTES or b"\x00" in article_xml
            or b"<!ENTITY" in article_xml.upper()):
        raise ValueError("Expected bounded XML bytes without entity declarations or NULs")
    try:
        root = ET.fromstring(article_xml)
    except ET.ParseError as exc:
        raise ValueError("Invalid attribution XML") from exc
    namespace, local = _name(root.tag)
    if local != "article":
        raise ValueError("Attribution XML must have an article root")
    _bounded(namespace)

    paths: dict[ET.Element, str] = {}
    pending = [(root, "/article[1]", 1)]
    while pending:
        node, locator, depth = pending.pop()
        if depth > MAX_XML_DEPTH or len(paths) >= MAX_XML_NODES:
            raise ValueError("Attribution XML exceeds structural limits")
        paths[node] = locator
        counts: Counter[str] = Counter()
        for child in node:
            child_local = _name(child.tag)[1]
            counts[child_local] += 1
            pending.append((child, f"{locator}/{child_local}[{counts[child_local]}]", depth + 1))

    def is_jats(node: ET.Element, tag: str) -> bool:
        return _name(node.tag) == (namespace, tag)

    def children(node: ET.Element, tag: str) -> list[ET.Element]:
        return [child for child in node if is_jats(child, tag)]

    def single(nodes: list[ET.Element], label: str) -> ET.Element | None:
        if len(nodes) > 1:
            raise ValueError(f"Ambiguous attribution {label}")
        return nodes[0] if nodes else None

    def span(node: ET.Element) -> dict:
        return {"text": _bounded("".join(node.itertext())), "locator": paths[node]}

    def attributes(node: ET.Element) -> dict:
        _items(list(node.attrib))
        return {str(_bounded(key)): _bounded(value) for key, value in node.attrib.items()}

    front = single(children(root, "front"), "front")
    meta = single(children(front, "article-meta"), "article-meta") if front is not None else None
    result = {"version": ATTRIBUTION_VERSION,
              "source_xml_sha256": hashlib.sha256(article_xml).hexdigest(),
              "jats_namespace": namespace, "article_meta_locator": paths.get(meta),
              "title": None, "authors": [], "copyright_statements": [],
              "copyright_years": [], "copyright_holders": [], "licenses": [], "dois": []}
    if meta is None:
        return _checked_output(result)

    titles = [title for group in children(meta, "title-group") for title in children(group, "article-title")]
    title = single(titles, "article title")
    if title is not None:
        result["title"] = span(title)

    # Only contributor groups directly under article-meta (or nested contributor
    # groups) count. Affiliations, acknowledgements, references, and sub-articles
    # cannot supply authors for this article.
    contributions = []

    def visit_contributors(group: ET.Element) -> None:
        for child in group:
            if is_jats(child, "contrib-group"):
                visit_contributors(child)
            elif is_jats(child, "contrib") and child.get("contrib-type") in {None, "author"}:
                contributions.append(child)
                _items(contributions, MAX_AUTHORS)

    for group in children(meta, "contrib-group"):
        visit_contributors(group)
    for contrib in contributions:
        name_nodes = []
        for child in contrib:
            if is_jats(child, "name-alternatives"):
                name_nodes.extend(list(child))
            else:
                name_nodes.append(child)
        names = []
        for node in name_nodes:
            node_ns, node_name = _name(node.tag)
            if node_ns != namespace or node_name not in {"name", "string-name", "collab"}:
                continue
            parts = [span(part) | {"kind": _name(part.tag)[1]}
                     for part in node if _name(part.tag)[0] == namespace
                     and _name(part.tag)[1] in {"given-names", "surname", "prefix", "suffix"}]
            names.append(span(node) | {"kind": "group" if node_name == "collab" else "person",
                                       "source_element": node_name, "name_style": _bounded(node.get("name-style")),
                                       "parts": _items(parts)})
        result["authors"].append({"locator": paths[contrib], "contrib_type": contrib.get("contrib-type"),
                                  "names": _items(names)})

    # Permissions must be direct article-meta children. A body figure, quoted
    # license, or nested sub-article cannot change this article's attribution.
    for permissions in children(meta, "permissions"):
        for source_tag, target_key in (("copyright-statement", "copyright_statements"),
                                       ("copyright-year", "copyright_years"),
                                       ("copyright-holder", "copyright_holders")):
            result[target_key].extend(span(node) for node in children(permissions, source_tag))
            _items(result[target_key])
        for license_node in children(permissions, "license"):
            paragraphs, hrefs, references = [], [], []
            for node in license_node.iter():
                node_ns, node_name = _name(node.tag)
                if node_ns == namespace and node_name == "license-p":
                    paragraphs.append(span(node))
                if node is license_node or (node_ns == namespace and node_name in {"ext-link", "uri"}):
                    for attribute in ("href", f"{{{_XLINK}}}href"):
                        if attribute in node.attrib:
                            hrefs.append({"href": _bounded(node.attrib[attribute]),
                                          "attribute": attribute, "locator": paths[node]})
                if node_name == "license_ref" and node_ns in {namespace, _ALI}:
                    references.append(span(node) | {"attributes": attributes(node)})
            result["licenses"].append({"locator": paths[license_node],
                                       "license_type": _bounded(license_node.get("license-type")),
                                       "paragraphs": _items(paragraphs), "hrefs": _items(hrefs),
                                       "references": _items(references)})
            _items(result["licenses"], MAX_LICENSES)
    result["dois"] = _items([span(node) for node in children(meta, "article-id")
                             if node.get("pub-id-type") == "doi"])
    return _checked_output(result)
