"""Evidence integrity, deterministic leakage-safe partitioning, and local QA gates."""
from __future__ import annotations

import hashlib
import io
import math
import re
import warnings
from pathlib import Path
from threading import RLock

from PIL import Image, ImageFile, ImageOps

from .benchmark_documents import benchmark_source_documents, record_pmc_documents
from .benchmark_raw_images import benchmark_raw_images
from .models import EvidenceRecord, QA

_IMAGE_DECODE_LOCK = RLock()
PIXEL_DIGEST_VERSION = "exif-rgb-v1"


def normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def inspect_image(path: str | Path, expected_sha256: str | None = None) -> dict:
    """Decode the actual bytes, rather than trusting an image's filename."""
    return inspect_image_bytes(Path(path).read_bytes(), expected_sha256)


def inspect_image_bytes(raw: bytes, expected_sha256: str | None = None) -> dict:
    """Use the same strict pixel identity for archive members and local files."""
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("image hash mismatch")
    # Data-Juicer imports enable truncated-image loading globally. Never inherit
    # that weaker policy for evidence validation, and restore the caller's state.
    with _IMAGE_DECODE_LOCK:
        previous = ImageFile.LOAD_TRUNCATED_IMAGES
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw)) as image:
                    if image.format not in {"PNG", "JPEG"}:
                        raise ValueError(f"unsupported image format: {image.format}")
                    max_pixels = Image.MAX_IMAGE_PIXELS
                    if max_pixels is not None and image.width * image.height > max_pixels:
                        raise Image.DecompressionBombError(
                            f"Image size ({image.width * image.height} pixels) exceeds limit of {max_pixels} pixels"
                        )
                    image.verify()
                # verify() checks structure; load() catches truncated pixel data too.
                with Image.open(io.BytesIO(raw)) as image:
                    max_pixels = Image.MAX_IMAGE_PIXELS
                    if max_pixels is not None and image.width * image.height > max_pixels:
                        raise Image.DecompressionBombError(
                            f"Image size ({image.width * image.height} pixels) exceeds limit of {max_pixels} pixels"
                        )
                    image.load()
                    # EXIF orientation is part of the displayed image. Canonical RGB
                    # removes lossless container/mode differences, but deliberately
                    # does not call visually similar or lossy recompressions equal.
                    pixels = ImageOps.exif_transpose(image).convert("RGB")
                    header = f"{PIXEL_DIGEST_VERSION}\0{pixels.width}\0{pixels.height}\0RGB\0".encode("ascii")
                    pixel_digest = hashlib.sha256(header + pixels.tobytes()).hexdigest()
                    return {"sha256": digest, "format": image.format, "width": image.width,
                            "height": image.height, "bytes": len(raw),
                            "pixel_sha256": pixel_digest, "pixel_digest_version": PIXEL_DIGEST_VERSION,
                            "oriented_width": pixels.width, "oriented_height": pixels.height}
        except Image.DecompressionBombWarning as exc:
            raise Image.DecompressionBombError(str(exc)) from exc
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = previous


def normalize_records(records: list[EvidenceRecord], cleaner: str) -> tuple[list[EvidenceRecord], list[dict]]:
    """Keep raw source text intact and store derived normalization separately.

    Duplicate images deliberately remain until grouping: dropping them earlier can
    erase a patient/group bridge and introduce leakage between partitions.
    """
    if cleaner not in {"builtin", "data_juicer"}:
        raise ValueError(f"unknown cleaner: {cleaner}")
    normalized_texts = [record.evidence for record in records]
    if cleaner == "data_juicer" and records:
        with _IMAGE_DECODE_LOCK:
            previous = ImageFile.LOAD_TRUNCATED_IMAGES
            try:
                from data_juicer.ops.mapper import WhitespaceNormalizationMapper
                mapper = WhitespaceNormalizationMapper(text_key="text")
                normalized_texts = mapper.process_batched({"text": normalized_texts})["text"]
            except ImportError as exc:
                raise RuntimeError("data_juicer cleaner requires the curation extra; install with uv sync --locked --extra curation") from exc
            finally:
                ImageFile.LOAD_TRUNCATED_IMAGES = previous
    clean, rejected = [], []
    seen_ids: set[str] = set()
    for record, text in zip(records, normalized_texts, strict=True):
        if record.id in seen_ids:
            raise ValueError(f"duplicate evidence id: {record.id}")
        seen_ids.add(record.id)
        try:
            if not normalize_whitespace(text):
                raise ValueError("empty normalized evidence")
            hashes = [image.sha256 for image in record.images]
            if len(set(hashes)) != len(hashes):
                raise ValueError("duplicate image reference within evidence")
            inspections = [inspect_image(image.path, image.sha256) for image in record.images]
            if len({item["pixel_sha256"] for item in inspections}) != len(inspections):
                raise ValueError("duplicate decoded pixels within evidence")
            copied = record.model_copy(deep=True)
            copied.metadata.update({"normalized_evidence": normalize_whitespace(text),
                                    "cleaner": cleaner, "image_integrity": inspections})
            clean.append(copied)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            rejected.append({"evidence_id": record.id, "stage": "normalize", "reason": str(exc)})
    return clean, rejected


def _connected_components(records: list[EvidenceRecord], image_root: Path | None = None, *, native_gray16: bool = False
                          ) -> tuple[list[list[EvidenceRecord]], dict[str, list[dict]]]:
    """Build transitive source identities from verified bytes and decoded pixels."""
    by_id = {record.id: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("duplicate evidence ids")
    parents = {key: key for key in by_id}

    def find(key: str) -> str:
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    def union(a: str, b: str) -> None:
        a, b = find(a), find(b)
        if a != b:
            parents[max(a, b)] = min(a, b)

    owners: dict[tuple, str] = {}
    inspections: dict[str, list[dict]] = {}

    def inspect(reference):
        path = Path(image_root) / reference.path if image_root is not None else Path(reference.path)
        if native_gray16:
            raw = path.read_bytes()
            if raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[24:26] == bytes([16, 0]):
                from .grayscale16 import native_png16
                _, info = native_png16(raw)
                if info["sha256"] != reference.sha256:
                    raise ValueError("image hash mismatch")
                return info | {"pixel_sha256": info["native_pixel_sha256"],
                               "pixel_digest_version": info["native_pixel_digest_version"]}
        return inspect_image(path, reference.sha256)

    for record in sorted(records, key=lambda r: r.id):
        keys = [("image", image.sha256) for image in record.images]
        inspections[record.id] = [inspect(image) for image in record.images]
        keys.extend(("pixels", info["pixel_sha256"]) for info in inspections[record.id])
        # Public document identifiers retain meaning across source connectors;
        # anonymous patient/study IDs below remain strictly source-scoped.
        public_keys = record.metadata.get("global_document_keys", [])
        if isinstance(public_keys, list):
            for public_key in public_keys:
                if isinstance(public_key, str) and (
                    re.fullmatch(r"pmcid:PMC[1-9]\d*", public_key) or
                    (public_key == public_key.lower() and re.fullmatch(r"doi:10\.\d{4,9}/\S+", public_key))
                ):
                    keys.append(("global_document", public_key))
        # Patient and study identifiers have meaning only inside their source.
        for kind, value in (("patient", record.patient_id), ("group", record.group_id),
                            ("document", record.source_id)):
            if value and value.strip():
                keys.append((kind, record.source, value))
        for key in keys:
            if key in owners:
                union(record.id, owners[key])
            else:
                owners[key] = record.id
    components: dict[str, list[EvidenceRecord]] = {}
    for record in records:
        components.setdefault(find(record.id), []).append(record)
    return [component for _, component in sorted(components.items())], inspections


def exclude_benchmark_groups(records: list[EvidenceRecord], manifest: dict
                             ) -> tuple[list[EvidenceRecord], list[dict]]:
    """Exclude connected source groups touched by evaluation-only identities.

    The manifest contains ``images`` with byte ``sha256`` and canonical
    ``pixel_sha256``. Exact pixel identity catches container re-encoding; it is
    neither a perceptual similarity metric nor a claim about patient identity.
    The optional versioned source_documents extension excludes other figures
    of a declared public document even when their image hashes are not listed.
    """
    documents = benchmark_source_documents(manifest)
    raw_images = benchmark_raw_images(manifest)
    raw_hashes = {item["sha256"] for item in raw_images}
    rows = manifest.get("images")
    if not isinstance(rows, list) or (not rows and not documents and not raw_images):
        raise ValueError("benchmark identity manifest must contain images")
    document_ids = {item["source_id"] for item in documents}
    record_documents = ({record.id: record_pmc_documents(record) for record in records}
                        if document_ids else {})
    identities = {"sha256": set(), "pixel_sha256": set()}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid benchmark image identity")
        for field in identities:
            value = row.get(field)
            if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
                raise ValueError(f"invalid benchmark {field}")
            identities[field].add(value)
    components, inspections = _connected_components(records, native_gray16="raw_images" in manifest)
    kept, issues = [], []
    for component in components:
        matched = {field: sorted({info[field] for record in component
                                 for info in inspections[record.id]} & hashes)
                   for field, hashes in identities.items()}
        matched_documents = sorted({value for record in component
                                    for value in record_documents.get(record.id, set())} & document_ids)
        matched_raw = sorted({info["sha256"] for record in component
                              for info in inspections[record.id]} & raw_hashes)
        if any(matched.values()) or matched_documents or matched_raw:
            evidence_ids = sorted(record.id for record in component)
            issue = {"stage": "benchmark_exclusion", "reason": "benchmark_connected_group",
                     "evidence_ids": evidence_ids,
                     "split_group": hashlib.sha256("\n".join(evidence_ids).encode()).hexdigest(),
                     "matched_image_sha256": matched["sha256"],
                     "matched_pixel_sha256": matched["pixel_sha256"]}
            if matched_documents:
                issue["matched_source_documents"] = [
                    {"source": "pmc", "source_id": value} for value in matched_documents]
                issue["source_documents_version"] = manifest["source_documents_version"]
            if matched_raw:
                issue["matched_raw_image_sha256"] = matched_raw
                issue["raw_images_version"] = manifest["raw_images_version"]
            issues.append(issue)
        else:
            kept.extend(component)
    return sorted(kept, key=lambda item: item.id), issues


def group_and_split(records: list[EvidenceRecord], seed: int = 42,
                    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
                    conflicts: list[dict] | None = None, *,
                    image_root: Path | None = None) -> list[EvidenceRecord]:
    """Partition components, or quarantine conflicting groups when requested.

    Export validation uses the default strict mode. Collection pipelines can pass
    an issue list to retain valid independent groups without silently resolving
    contradictory official splits inside a connected component.
    """
    if len(ratios) != 3 or any(not math.isfinite(x) or x < 0 for x in ratios) or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError("split ratios must be finite, nonnegative, and sum to one")
    components, inspections = _connected_components(records, image_root)
    output: list[EvidenceRecord] = []
    for component in components:
        evidence_ids = sorted(r.id for r in component)
        component_id = hashlib.sha256("\n".join(evidence_ids).encode()).hexdigest()
        official = {record.split for record in component if record.split is not None}
        if len(official) > 1:
            if conflicts is None:
                raise ValueError(f"conflicting official splits in connected group: {evidence_ids}")
            conflicts.append({"stage": "split", "reason": "conflicting_official_splits",
                              "evidence_ids": evidence_ids, "split_group": component_id,
                              "official_splits": sorted(official)})
            continue
        draw = int(hashlib.sha256(f"{seed}:{component_id}".encode()).hexdigest(), 16) / (1 << 256)
        split = next(iter(official)) if official else (
            "train" if draw < ratios[0] else "validation" if draw < ratios[0] + ratios[1] else "test")
        for record in component:
            copied = record.model_copy(deep=True)
            copied.split = split
            copied.metadata["split_group"] = component_id
            copied.metadata["image_integrity"] = inspections[record.id]
            copied.metadata.setdefault("source_isolation_granularity",
                                       record.metadata.get("isolation_granularity", "unspecified_source_group"))
            # A source group can be an entire dataset (e.g. unavailable patient
            # identities), not necessarily one document. Preserve its actual
            # source semantics independently of the connected-component method.
            copied.metadata["isolation_granularity"] = "patient" if record.patient_id else "source_group_and_image"
            output.append(copied)
    return sorted(output, key=lambda r: r.id)


_IMAGE_TOKEN = re.compile(r"<\s*(?:image|img)(?:\s*\d+)?\s*>|\[\s*(?:image|img)(?:\s*\d+)?\s*\]|<\|(?:image|vision)[^>]*\|>", re.IGNORECASE)


def validate_qa(record: EvidenceRecord, qa: QA) -> str | None:
    """Return a reason for rejection; semantic support is assessed by the judge."""
    question, answer = normalize_whitespace(qa.question), normalize_whitespace(qa.answer)
    quote, evidence = normalize_whitespace(qa.evidence_quote), normalize_whitespace(record.evidence)
    if not question or not answer or not quote:
        return "empty question, answer, or evidence quote"
    if quote not in evidence:
        return "evidence quote is not literally supported by the source"
    if _IMAGE_TOKEN.search(question) or _IMAGE_TOKEN.search(answer):
        return "generated text contains reserved image markers"
    # Do not put source reports, evidence annotations, or the exact target into a prompt.
    if question.casefold() == answer.casefold():
        return "answer leaked into question"
    if len(answer) >= 12 and answer.casefold() in question.casefold():
        return "answer leaked into question"
    if len(evidence) >= 24 and evidence.casefold() in question.casefold():
        return "source evidence leaked into question"
    if re.search(r"(?:^|\n)(?:answer|evidence|report|答案|证据|报告)\s*[:：]", qa.question, re.IGNORECASE):
        return "question embeds an answer or source annotation"
    return None
