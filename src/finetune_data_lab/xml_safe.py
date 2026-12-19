"""Bounded, entity-free XML parsing using Python's stdlib Expat streaming parser."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable
from xml.parsers import expat

DEFAULT_MAX_XML_BYTES = 10_000_000
DEFAULT_MAX_XML_NODES = 100_000
DEFAULT_MAX_XML_DEPTH = 128

_UTF16_32_BOMS = (
    b"\x00\x00\xfe\xff",
    b"\xff\xfe\x00\x00",
    b"\xfe\xff",
    b"\xff\xfe",
)
_NS_SEP = "}"


def _clark(name: str) -> str:
    if _NS_SEP in name:
        return "{" + name
    return name


def parse_xml_bytes(
    data: bytes,
    *,
    max_bytes: int = DEFAULT_MAX_XML_BYTES,
    max_nodes: int = DEFAULT_MAX_XML_NODES,
    max_depth: int = DEFAULT_MAX_XML_DEPTH,
    allow_external_doctype: bool = False,
    error_factory: Callable[[str], Exception] = ValueError,
) -> ET.Element:
    """Parse UTF-8 XML bytes safely before entity expansion or deep allocation.

    Rejects oversized payloads, NUL bytes, UTF-16/32 BOMs, non-UTF-8 bytes,
    non-UTF-8 XML encoding declarations, entity/DTD declarations, external
    entity references, skipped entities, excessive nesting depth, and excessive
    element counts. Benign comments and CDATA sections are parsed normally.

    ``allow_external_doctype`` exists solely for callers that must ignore a
    bare external ``<!DOCTYPE ... SYSTEM/PUBLIC ...>`` declaration without
    fetching it; internal subsets and every entity/DTD declaration remain
    strictly rejected.
    """
    if max_bytes <= 0 or max_nodes <= 0 or max_depth <= 0:
        raise error_factory("XML structural limits must be positive integers")
    if not isinstance(data, bytes) or not data:
        raise error_factory("Expected bounded XML bytes")
    if len(data) > max_bytes:
        raise error_factory(f"Expected bounded XML bytes (exceeds {max_bytes} bytes)")
    if data.startswith(_UTF16_32_BOMS) or b"\x00" in data:
        raise error_factory("Expected bounded XML bytes without NULs or UTF-16/32 encoding")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise error_factory("XML payload is not valid UTF-8") from exc

    builder = ET.TreeBuilder()
    parser = expat.ParserCreate(encoding="UTF-8", namespace_separator=_NS_SEP)
    parser.buffer_text = True
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)

    depth = 0
    nodes = 0

    def reject(message: str):
        raise error_factory(message)

    def on_xml_decl(_version: str, encoding: str | None, _standalone: int) -> None:
        if encoding is not None and encoding.strip().casefold() not in {"utf-8", "utf8"}:
            reject(f"XML encoding declaration must be UTF-8, got {encoding!r}")

    def on_start_doctype(
        _doctype_name: str,
        _system_id: str | None,
        _public_id: str | None,
        has_internal_subset: int,
    ) -> None:
        if not allow_external_doctype or has_internal_subset:
            reject("XML DOCTYPE and DTD declarations are unsupported")

    def on_end_doctype() -> None:
        if not allow_external_doctype:
            reject("XML DOCTYPE and DTD declarations are unsupported")

    def on_start_element(name: str, attrs: dict[str, str]) -> None:
        nonlocal depth, nodes
        depth += 1
        nodes += 1
        if depth > max_depth or nodes > max_nodes:
            reject(
                f"XML exceeds structural limits (depth={depth}/{max_depth}, nodes={nodes}/{max_nodes})"
            )
        builder.start(_clark(name), {_clark(key): value for key, value in attrs.items()})

    def on_end_element(name: str) -> None:
        nonlocal depth
        depth -= 1
        builder.end(_clark(name))

    parser.XmlDeclHandler = on_xml_decl
    parser.StartDoctypeDeclHandler = on_start_doctype
    parser.EndDoctypeDeclHandler = on_end_doctype
    parser.EntityDeclHandler = lambda *_args: reject("XML entity declarations are unsupported")
    parser.UnparsedEntityDeclHandler = lambda *_args: reject("XML entity declarations are unsupported")
    parser.NotationDeclHandler = lambda *_args: reject("XML DTD notation declarations are unsupported")
    parser.ElementDeclHandler = lambda *_args: reject("XML DTD element declarations are unsupported")
    parser.AttlistDeclHandler = lambda *_args: reject("XML DTD attribute list declarations are unsupported")
    parser.ExternalEntityRefHandler = lambda *_args: reject("XML external entity references are unsupported")
    parser.SkippedEntityHandler = lambda *_args: reject("XML skipped entity references are unsupported")
    parser.StartElementHandler = on_start_element
    parser.EndElementHandler = on_end_element
    parser.CharacterDataHandler = builder.data

    try:
        parser.Parse(data, True)
        return builder.close()
    except (expat.ExpatError, ET.ParseError) as exc:
        raise error_factory("Invalid or malformed XML") from exc
