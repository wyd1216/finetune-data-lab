"""Single-pass JATS DOM AST traversal for exact <xref> spans and panel scope."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable

from .xml_safe import (
    DEFAULT_MAX_XML_BYTES,
    DEFAULT_MAX_XML_DEPTH,
    DEFAULT_MAX_XML_NODES,
    parse_xml_bytes,
)

JATS_DOM_VERSION = "jats-dom-1"
PANEL_SLICE_CHARS = 24
_FLOATS = {"fig", "table-wrap", "boxed-text", "supplementary-material"}
_CASE_TITLES = {"case report", "case presentation", "presentation of case"}

# Panel suffix immediately following </xref> in normalized paragraph text, e.g.:
# "(A)", "(a, b)", " [b]", " (a)", "A–C", "A-C". Leading-space bare lowercase
# articles such as " a lesion" are intentionally excluded.
_TAIL_PANEL_RE = re.compile(
    r"^(?:"
    r"\s*[\[(]\s*[a-zA-Z](?:\s*[,;–-]\s*[a-zA-Z])*\s*[\])]"
    r"|[a-zA-Z](?:\s*[–-]\s*[a-zA-Z])?\b(?![a-zA-Z])"
    r"|\s+[a-zA-Z]\s*[–-]\s*[a-zA-Z]\b(?![a-zA-Z])"
    r")"
)
_INNER_PANEL_RE = re.compile(
    r"\d+\s*(?:"
    r"[\[(]\s*[a-zA-Z](?:\s*[,;–-]\s*[a-zA-Z])*\s*[\])]"
    r"|[a-zA-Z](?:\s*[–-]\s*[a-zA-Z])?\b(?![a-zA-Z])"
    r")"
)


def _tag(node: ET.Element) -> str:
    return node.tag.rsplit("}", 1)[-1]


def _plain_text(node: ET.Element | None) -> str:
    return " ".join(" ".join(node.itertext()).split()) if node is not None else ""


def _child(node: ET.Element, tag: str) -> ET.Element | None:
    return next((child for child in node if _tag(child) == tag), None)


def iter_paths_and_parents(root: ET.Element) -> tuple[dict[ET.Element, str], dict[ET.Element, ET.Element]]:
    """Build element XPath-style locators and parent pointers iteratively."""
    paths: dict[ET.Element, str] = {}
    parents: dict[ET.Element, ET.Element] = {}
    stack: list[tuple[ET.Element, str]] = [(root, f"/{_tag(root)}[1]")]
    while stack:
        node, path = stack.pop()
        paths[node] = path
        counts: Counter[str] = Counter()
        children = list(node)
        indexed: list[tuple[ET.Element, str]] = []
        for child in children:
            name = _tag(child)
            counts[name] += 1
            parents[child] = node
            indexed.append((child, f"{path}/{name}[{counts[name]}]"))
        stack.extend(reversed(indexed))
    return paths, parents


def is_panel_limited(xref_text: str, paragraph_text: str, span: tuple[int, int] | list[int]) -> bool:
    """Detect whether an <xref> targets specific panel(s) via inner text or tail slice."""
    _, end = span
    post = paragraph_text[end : end + PANEL_SLICE_CHARS]
    return bool(_INNER_PANEL_RE.search(xref_text) or _TAIL_PANEL_RE.match(post))


def _norm_append(buf: list[str], cur_len: int, chunk: str) -> int:
    if not chunk:
        return cur_len
    collapsed = " ".join(chunk.split())
    if not collapsed:
        if buf and not buf[-1].endswith(" "):
            buf.append(" ")
            return cur_len + 1
        return cur_len
    if chunk[0].isspace() and buf and not buf[-1].endswith(" "):
        buf.append(" ")
        cur_len += 1
    buf.append(collapsed)
    cur_len += len(collapsed)
    if chunk[-1].isspace():
        buf.append(" ")
        cur_len += 1
    return cur_len


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    end = min(end, len(text))
    start = min(start, end)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def extract_paragraph_bindings(
    p_node: ET.Element,
    paths: dict[ET.Element, str],
) -> tuple[str, list[dict]]:
    """Return normalized paragraph text and exact <xref ref-type='fig'> spans.

    Floating children (``fig``, ``table-wrap``, ``boxed-text``,
    ``supplementary-material``) are excluded from narrative text while keeping
    their ``tail`` text intact. Formatting tags nested inside or immediately
    after ``<xref>`` (e.g. ``<bold>``, ``<italic>``, ``<sup>``) preserve exact
    character offsets against the returned normalized string.
    """
    buf: list[str] = []
    cur_len = 0
    raw_spans: list[dict] = []
    p_locator = paths[p_node]

    def visit(node: ET.Element) -> None:
        nonlocal cur_len
        is_xref = _tag(node) == "xref" and node.get("ref-type") == "fig"
        start = cur_len
        if node.text:
            cur_len = _norm_append(buf, cur_len, node.text)
        for child in node:
            if _tag(child) not in _FLOATS:
                visit(child)
            if child.tail:
                cur_len = _norm_append(buf, cur_len, child.tail)
        end = cur_len
        if is_xref:
            raw_rid = node.get("rid", "")
            rids = [item for item in raw_rid.split() if item]
            if rids:
                raw_spans.append({
                    "paragraph_locator": p_locator,
                    "xref_locator": paths[node],
                    "xref_rid": raw_rid,
                    "rids": rids,
                    "raw_span": (start, end),
                    "xref_text": _plain_text(node),
                })

    visit(p_node)
    text = "".join(buf).rstrip()
    xref_spans: list[dict] = []
    for item in raw_spans:
        a, b = _trim_span(text, item["raw_span"][0], item["raw_span"][1])
        panel = is_panel_limited(item["xref_text"], text, (a, b))
        xref_spans.append({
            "paragraph_locator": item["paragraph_locator"],
            "xref_locator": item["xref_locator"],
            "xref_rid": item["xref_rid"],
            "rids": item["rids"],
            "span": [a, b],
            "xref_text": item["xref_text"],
            "scope_coverage": "panel_limited" if panel else "whole_figure_reference",
        })
    return text, xref_spans


def extract_section_paragraphs(
    section: ET.Element,
    paths: dict[ET.Element, str],
    parents: dict[ET.Element, ET.Element],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Extract narrative paragraphs, per-target references, and exact xref_spans."""
    paragraphs: list[dict] = []
    references: list[dict] = []
    xref_spans: list[dict] = []
    for node in section.iter():
        if _tag(node) != "p":
            continue
        ancestor = parents.get(node)
        excluded = False
        while ancestor is not None and ancestor is not section:
            if _tag(ancestor) in _FLOATS:
                excluded = True
                break
            ancestor = parents.get(ancestor)
        if excluded:
            continue
        text, p_spans = extract_paragraph_bindings(node, paths)
        if not text:
            continue
        xrefs: list[str] = []
        p_locator = paths[node]
        for span_entry in p_spans:
            xref_spans.append(span_entry)
            for identifier in span_entry["rids"]:
                if identifier not in xrefs:
                    xrefs.append(identifier)
                references.append({
                    "reference_index": len(references),
                    "paragraph_locator": p_locator,
                    "xref_locator": span_entry["xref_locator"],
                    "xref_rid": span_entry["xref_rid"],
                    "xref_text": span_entry["xref_text"],
                    "xref_span": list(span_entry["span"]),
                    "figure_id": identifier,
                })
        paragraphs.append({"locator": p_locator, "text": text, "xrefs": xrefs})
    return paragraphs, references, xref_spans


def extract_document_bindings(
    raw: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_XML_BYTES,
    max_nodes: int = DEFAULT_MAX_XML_NODES,
    max_depth: int = DEFAULT_MAX_XML_DEPTH,
    error_factory: Callable[[str], Exception] = ValueError,
) -> dict:
    """Parse one JATS article safely and return paragraphs, xref_spans, and flat bindings."""
    root = parse_xml_bytes(
        raw,
        max_bytes=max_bytes,
        max_nodes=max_nodes,
        max_depth=max_depth,
        error_factory=error_factory,
    )
    body = _child(root, "body")
    if body is None:
        return {"paragraphs": [], "references": [], "xref_spans": [], "bindings": []}
    paths, parents = iter_paths_and_parents(root)
    for node in body.iter():
        if _tag(node) == "sec" and _plain_text(_child(node, "title")).casefold() in _CASE_TITLES:
            paragraphs, references, xref_spans = extract_section_paragraphs(node, paths, parents)
            bindings = [
                {
                    "rid": rid,
                    "xref_locator": item["xref_locator"],
                    "span": list(item["span"]),
                    "xref_text": item["xref_text"],
                    "scope": item["scope_coverage"],
                    "scope_coverage": item["scope_coverage"],
                }
                for item in xref_spans
                for rid in item["rids"]
            ]
            return {
                "paragraphs": paragraphs,
                "references": references,
                "xref_spans": xref_spans,
                "bindings": bindings,
            }
    return {"paragraphs": [], "references": [], "xref_spans": [], "bindings": []}
