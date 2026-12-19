"""Automatic discovery and collection of licensed, paired medical evidence.

HF uses only its public dataset viewer JSON API, never repository scripts. PMC
uses ESearch and the official anonymous Cloud Service introduced in 2026. The
retired OA package API and article-page scraping are deliberately not used.
"""
from __future__ import annotations

import hashlib
import io
import re
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, quote, unquote, urlencode, urlsplit

from PIL import Image

from .attribution import extract_jats_attribution
from .models import EvidenceRecord, ImageRef, Settings, TaskSpec
from .network import DownloadLimit, FetchError, Fetcher
from .storage import append_event

HF = "https://huggingface.co"
VIEWER = "https://datasets-server.huggingface.co"
ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PMC_BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"
TEXT_COLUMNS = ("report", "caption", "findings", "impression", "description")
IMAGE_COLUMNS = ("images", "image", "img", "radiograph")
SOURCE_POLICY_VERSION = "public-sources-11"

# ASCII letter boundaries also recognize tokens adjacent to Chinese text. These
# are caption shortlisting hints, not inferred modality or medical annotations.
_RADIOLOGY_MARKERS = {
    "radiograph": r"\b(?:radiograph(?:s|y|ic)?|x[\s-]?rays?|plain[\s-]?films?|cxr)\b|X[线光]|胸片",
    "ct": r"(?<![A-Za-z])CT(?![A-Za-z])|\b(?:computed|computerized|computerised)[\s-]+tomograph(?:y|ic)\b|计算机断层|计算机体层",
    "mri": r"(?<![A-Za-z])(?:MRI|MR|STIR|T[12]W(?:I)?)(?![A-Za-z])|\bmagnetic[\s-]+resonance\b|\bT[12][\s-]+weighted\b|磁共振|核磁",
}
_CHEST_MARKER = r"\b(?:chest|thoracic|thorax|cxr|lungs?|pulmonary)\b|胸(?:部|腔|片)?"
_ANIMAL_MARKER = (r"\b(?:mice|mouse|murine|rats?|rodents?|rabbits?|porcine|swine|pigs?|"
                  r"ovine|sheep|bovine|cattle|zebrafish|xenografts?|syngeneic)\b"
                  r"|\banimal[\s-]+(?:models?|experiments?|studies|study)\b"
                  r"|小鼠|大鼠|实验鼠|实验动物|动物模型|斑马鱼|异种移植")
# A bare CAT can mean a CT scan; a canine can be a human tooth. Require
# veterinary subject wording instead of treating those tokens as species proof.
_VETERINARY_MARKER = (
    r"\b(?:in|of|from)\s+(?:(?:a|an|the)\s+)?"
    r"(?:(?:adult|young|male|female|neutered|spayed|domestic|"
    r"\d+[ -](?:year|month)[ -]old)\s+){0,4}(?:cats?|dogs?)\b"
    r"(?![\s-]+(?:scans?|scanning|scanners?|bites?|scratch(?:es)?|owners?|handlers?))"
    r"|\b(?:canine|feline)\s+(?:patients?|osteosarcomas?|bone[\s-]+tumou?rs?)\b"
    r"|\bfeline\s+cases?\b"
    r"|\b(?:veterinary|veterinarian|felis[\s-]+catus|canis[\s-]+familiaris)\b"
)


def _requested_modalities(modality: str) -> list[str]:
    return [name for name, pattern in _RADIOLOGY_MARKERS.items()
            if re.search(pattern, modality, re.I)]


def _unique_queries(values: list[str]) -> list[str]:
    seen, queries = set(), []
    for value in values:
        value = " ".join(value.split())
        if value and value.casefold() not in seen:
            seen.add(value.casefold())
            queries.append(value)
    return queries


def _hf_queries(task: TaskSpec) -> list[str]:
    """Hub name search needs concise modality terms, not literature phrases.

    Add only lexical modality variants, never known dataset IDs or relaxed
    source rules. The generator/judges still enforce the full medical task.
    """
    modality = " ".join(task.modality.split())
    if (re.search(r"\b(?:chest|thoracic|cxr)\b|胸", modality, re.I) and
            re.search(r"\b(?:radiograph(?:y|s|ic)?|x[\s-]?rays?|cxr)\b|胸片|X[线光]", modality, re.I)):
        variants = ["chest", "cxr", "xray"]
    else:
        variants = [modality] if modality else []
    # Full descriptions such as "bone radiographs, CT and MRI" are usually not
    # Hub repository names. Keep their exact query, then try concise lexical
    # modality variants; do not supply hand-picked repositories or diagnoses.
    aliases = {"radiograph": ["xray", "radiograph"], "ct": ["CT"], "mri": ["MRI"]}
    for name in _requested_modalities(modality):
        # Preserve the established chest query ordering and candidate allocation.
        if name == "radiograph" and variants == ["chest", "cxr", "xray"]:
            continue
        variants.extend(aliases[name])
    return _unique_queries([task.queries[0], *variants, *task.queries[1:]])


def _query_allowance(candidate_limit: int, seen_count: int, remaining_queries: int) -> int:
    # Floor allocation reserves at least one candidate for every later query
    # when the connector budget is large enough. Empty/duplicate hits roll on.
    return max(1, (candidate_limit - seen_count) // remaining_queries)


def _pmc_queries(task: TaskSpec, settings: Settings) -> list[tuple[str, str, str]]:
    """Render literal task topics locally; never let the planner choose fields.

    Each title topic gets a candidate allocation before the original full-text
    fallbacks. Empty topics preserve the historical query path. This is a search
    hint, not a disease label or evidence of a supported single-patient case.
    """
    titles = []
    if settings.sources.pmc_search_strategy == "topic_title":
        for topic in task.search_topics:
            # Check even model_copy/constructed TaskSpecs, which bypass validation.
            if re.search(r'[\[\]"\r\n\\]', topic):
                raise ValueError("PMC title topic must be a literal phrase")
        for topic in _unique_queries(task.search_topics):
            titles.append((topic, f'"{topic}"[ti]', "topic_title"))
    return titles + [(query, query, "task_query") for query in _unique_queries(task.queries)]


def _search_log(root: Path, source: str, query: str, sort: str, allowance: int,
                requested: int, returned: int, *, effective_query: str | None = None,
                query_strategy: str | None = None) -> None:
    append_event(root / "discovery_searches.jsonl", {
        "source_policy_version": SOURCE_POLICY_VERSION, "source": source,
        "query": query, "sort": sort, "candidate_allowance": allowance,
        "requested_results": requested, "returned_results": returned,
        **({"effective_query": effective_query} if effective_query is not None else {}),
        **({"query_strategy": query_strategy} if query_strategy is not None else {})})


class _CollectionBudget(DownloadLimit):
    def __init__(self, message: str, records: list[EvidenceRecord]):
        super().__init__(message)
        self.records = records


def _object(value) -> dict:
    if not isinstance(value, dict):
        raise FetchError("Source response must be a JSON object")
    return value


def normalize_license(value: str) -> str:
    """Return a versioned SPDX-like CC identifier, or the unrecognized value."""
    value = str(value).strip().lower()
    match = re.search(r"creativecommons\.org/(?:licenses/([^/]+)/([\d.]+)|publicdomain/zero/([\d.]+))", value)
    if match:
        return f"cc-{match[1]}-{match[2]}" if match[1] else f"cc0-{match[3]}"
    normalized = re.sub(r"[\s_]+", "-", value).strip("-/")
    if normalized in ("cc0", "cc-zero"):
        return "cc0-1.0"
    return normalized


def canonical_document_keys(*identifiers) -> list[str]:
    """Recognize global article identifiers, never anonymous local row IDs.

    PMC accession numbers and DOI names can join copies of the same article
    across repositories even when the mirrored image bytes have been resized.
    Patient, study and other source-local identifiers are deliberately excluded.
    """
    keys: set[str] = set()
    for value in identifiers:
        if not isinstance(value, str):
            continue
        value = value.strip()
        if re.fullmatch(r"PMC[0-9]+", value, re.I):
            number = value[3:].lstrip("0")
            if number:
                keys.add(f"pmcid:PMC{number}")
            continue
        try:
            parsed = urlsplit(value)
        except ValueError:
            continue
        if parsed.scheme.lower() in ("http", "https") and parsed.hostname in ("doi.org", "dx.doi.org"):
            value = unquote(parsed.path).lstrip("/")
        else:
            value = re.sub(r"^doi\s*:\s*", "", value, flags=re.I)
        value = value.casefold()
        if re.fullmatch(r"10\.[0-9]{4,9}/[-._;()/:a-z0-9]+", value):
            keys.add("doi:" + value)
    return sorted(keys)


def _issue(issues: list[dict], source: str, source_id: str, reason: str, detail: str = "") -> None:
    issues.append({"stage": "collect", "source": source, "source_id": source_id,
                   "reason": reason, "detail": detail})


def _xml(data: bytes) -> ET.Element:
    if b"<!ENTITY" in data:
        raise FetchError("XML entity declarations are unsupported")
    try:
        return ET.fromstring(data)
    except ET.ParseError as exc:
        raise FetchError("Source returned invalid XML") from exc


def _text(element: ET.Element | None) -> str:
    return " ".join(" ".join(element.itertext()).split()) if element is not None else ""


def _matches_task(text: str, task: TaskSpec) -> bool:
    folded = text.casefold()
    return (all(term.casefold() in folded for term in task.include_terms) and
            not any(term.casefold() in folded for term in task.exclude_terms))


def _pmc_caption_matches_modality(caption: str, task: TaskSpec) -> bool:
    """Require a positive requested radiology marker before figure downloads.

    Mixed radiograph/CT/MRI tasks accept any requested modality. Captions need
    not repeat the disease or bone anatomy: article search supplies context and
    the image/evidence judges enforce relevance. Preserve the established chest
    radiograph anatomy rule. Unknown modalities retain the prior unrestricted
    behavior. HF reports intentionally skip this caption rule because they
    often omit the imaging modality. A matching marker is only a shortlist;
    composite figures, plots mentioning CT, and pairing still need AI checks.
    """
    requested = _requested_modalities(task.modality)
    if not requested:
        return True
    for name in requested:
        if not re.search(_RADIOLOGY_MARKERS[name], caption, re.I):
            continue
        if (name == "radiograph" and re.search(_CHEST_MARKER, task.modality, re.I)
                and not re.search(_CHEST_MARKER, caption, re.I)):
            continue
        return True
    return False


def _pmc_population_mismatch(caption: str, title: str, task: TaskSpec) -> bool:
    """Reject explicit nonhuman source context for a human-only task.

    Absence of an animal marker is not proof of human origin. The AI task gates
    still check population, and captions need not contain the word "human".
    Unknown/animal requests retain their source eligibility for later checks.
    """
    return task.population == "human" and any(
        re.search(pattern, f"{title}\n{caption}", re.I)
        for pattern in (_ANIMAL_MARKER, _VETERINARY_MARKER)
    )


def _pmc_caption_is_flowchart(caption: str) -> bool:
    """Recognize whole-figure flowcharts even when their subject mentions CT.

    A panel-led composite such as '(A) Flow diagram; (B) CT images' is left to
    visual evaluation, rather than discarded merely for mentioning a diagram.
    """
    caption = re.sub(r"^\s*(?:fig(?:ure)?\.?\s*\d+[a-z]?\s*[:.\-–—]?\s*)?", "", caption, flags=re.I)
    prefix = (r"^(?:(?:study|patient|participant|consort|strobe|selection|inclusion|diagnostic)[\s-]+){0,3}"
              r"flow[\s-]*(?:chart|diagram)\b")
    if not re.search(prefix, caption, re.I):
        return False
    # Do not classify an explicitly described imaging panel as a whole-figure
    # flowchart. This intentionally leaves ambiguous composites to the model.
    imaging_panel = (r"(?:\([a-z]\)|\band)\s*(?:representative\s+)?"
                     r"(?:CT|MRI|MR|radiographic|X[\s-]?ray)\s+images?\b")
    return not bool(re.search(imaging_panel, caption, re.I))


def _store_image(data: bytes, root: Path, provenance: list[dict] | None = None) -> ImageRef:
    original_data = data
    original_digest = hashlib.sha256(data).hexdigest()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in ("PNG", "JPEG", "WEBP"):
                    raise FetchError("Only PNG/JPEG and WebP-to-PNG normalization are supported")
                if image.width * image.height > 64_000_000:
                    raise FetchError("Image exceeds 64 megapixels")
                original_format = image.format
                extension = "jpg" if image.format == "JPEG" else "png"
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if getattr(image, "is_animated", False):
                    raise FetchError("Animated images are unsupported")
                if original_format == "WEBP":
                    converted = io.BytesIO()
                    image.save(converted, format="PNG")
                    data = converted.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise FetchError("Image is missing, corrupt or too large") from exc
    digest = hashlib.sha256(data).hexdigest()
    destination = root / "images" / f"{digest}.{extension}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(destination)
    original_path = destination
    if original_format == "WEBP":
        original_path = root / "source_images" / f"{original_digest}.webp"
        original_path.parent.mkdir(parents=True, exist_ok=True)
        if not original_path.exists():
            original_path.write_bytes(original_data)
    if provenance is not None:
        provenance.append({"original_sha256": original_digest, "original_format": original_format,
                           "original_path": str(original_path.resolve()), "delivered_sha256": digest,
                           "conversion": "webp_to_png" if original_format == "WEBP" else "none"})
    return ImageRef(path=str(destination.resolve()), sha256=digest)


def _image_urls(value) -> list[str]:
    values = value if isinstance(value, list) else [value]
    if not values or len(values) > 8:
        raise FetchError("An evidence record must have between one and eight images")
    urls = []
    for item in values:
        if isinstance(item, dict):
            item = item.get("src")
        if not isinstance(item, str) or not item.startswith("https://"):
            raise FetchError("Image column must contain viewer HTTPS image references")
        urls.append(item)
    return urls


def _hf_split(name) -> str | None:
    """Unknown official partitions have no implied training eligibility."""
    aliases = {"train": "train", "validation": "validation", "val": "validation",
               "valid": "validation", "test": "test"}
    return aliases.get(name.strip().casefold()) if isinstance(name, str) else None


def validate_hf_partition(record: EvidenceRecord) -> None:
    if record.source != "huggingface":
        return
    original = _hf_split(record.metadata.get("original_split"))
    if original is None or original != record.split:
        raise ValueError("Hugging Face record has an unknown or inconsistent official split")


def _group(dataset: str, row: dict, row_id: str) -> tuple[str, str | None, str]:
    for column, granularity in (("patient_id", "patient"), ("subject_id", "patient"),
                                ("study_id", "study"), ("pmcid", "document"),
                                ("article_id", "document"), ("document_id", "document")):
        value = row.get(column)
        if value is not None and type(value) not in (str, int):
            raise FetchError("Unsupported source identity type")
        if value is not None and str(value).strip():
            digest = hashlib.sha256(f"{dataset}:{granularity}:{str(value).strip()}".encode()).hexdigest()
            identifier = f"hf:{dataset}:{granularity}:{digest}"
            return identifier, identifier if granularity == "patient" else None, granularity
    return f"hf:{row_id}", None, "row/image (patient identity unavailable)"


def _hf_records(task: TaskSpec, settings: Settings, root: Path, fetcher: Fetcher,
                issues: list[dict], candidate_limit: int) -> list[EvidenceRecord]:
    records: list[EvidenceRecord] = []
    seen: set[str] = set()
    allowed = {normalize_license(item) for item in settings.sources.allowed_licenses}
    queries = _hf_queries(task)
    for query_index, query in enumerate(queries):
        if len(seen) >= candidate_limit or len(records) >= settings.sources.max_records:
            break
        allowance = _query_allowance(candidate_limit, len(seen), len(queries) - query_index)
        # Permit earlier identities to occur in a later result set without
        # consuming that later query's unique-candidate allowance.
        requested = min(candidate_limit, allowance + len(seen))
        try:
            candidates = fetcher.json(HF + "/api/datasets?" + urlencode({
                "search": query, "limit": requested, "full": "true",
                "sort": "downloads", "direction": "-1"}))
            if not isinstance(candidates, list):
                raise FetchError("HF search response is not a list")
            _search_log(root, "huggingface", query, "downloads", allowance, requested, len(candidates))
        except DownloadLimit as exc:
            raise _CollectionBudget(str(exc), records) from exc
        except FetchError as exc:
            _issue(issues, "huggingface", query, "search_failed", str(exc))
            continue
        considered = 0
        for candidate in candidates:
            if (considered >= allowance or len(seen) >= candidate_limit or
                    len(records) >= settings.sources.max_records):
                break
            dataset = candidate.get("id", "") if isinstance(candidate, dict) else ""
            if not re.fullmatch(r"[\w.-]+/[\w.-]+|[\w.-]+", dataset) or dataset in seen:
                continue
            seen.add(dataset)
            considered += 1
            try:
                detail = _object(fetcher.json(HF + "/api/datasets/" + quote(dataset, safe="/")))
                if detail.get("gated") or detail.get("private"):
                    _issue(issues, "huggingface", dataset, "gated_or_private")
                    continue
                card = _object(detail.get("cardData") or {})
                licenses = card.get("license", [])
                if isinstance(licenses, str):
                    licenses = [licenses]
                licenses = [normalize_license(item) for item in licenses if isinstance(item, str)]
                if not licenses or not all(item in allowed for item in licenses):
                    _issue(issues, "huggingface", dataset, "license_not_allowed", ",".join(licenses) or "unknown")
                    continue
                license_name = ",".join(licenses)
                splits = _object(fetcher.json(VIEWER + "/splits?" + urlencode({"dataset": dataset}))).get("splits", [])
                if not isinstance(splits, list) or not splits:
                    _issue(issues, "huggingface", dataset, "unsupported_structure", "Dataset viewer has no supported splits")
                    continue
                remaining = settings.sources.hf_max_rows_per_dataset
                seen_splits: set[tuple[str, str]] = set()
                seen_source_ids: set[str] = set()
                seen_record_ids: set[str] = set()
                for split_info in splits[:100]:
                    if remaining <= 0 or len(records) >= settings.sources.max_records:
                        break
                    if not isinstance(split_info, dict):
                        _issue(issues, "huggingface", dataset, "unsupported_structure", "Invalid split entry")
                        continue
                    config, split = split_info.get("config"), split_info.get("split")
                    canonical_split = _hf_split(split)
                    if canonical_split is None:
                        _issue(issues, "huggingface", dataset, "unsupported_official_split")
                        continue
                    if not isinstance(config, str):
                        _issue(issues, "huggingface", dataset, "unsupported_structure", "Invalid split config")
                        continue
                    split_key = (config, split)
                    if split_key in seen_splits:
                        _issue(issues, "huggingface", f"{dataset}/{config}/{split}", "duplicate_split",
                               "Dataset viewer returned a duplicate (config, split) entry")
                        continue
                    seen_splits.add(split_key)
                    offset = 0
                    while remaining > 0 and len(records) < settings.sources.max_records:
                        length = min(100, remaining)
                        payload = _object(fetcher.json(VIEWER + "/rows?" + urlencode({
                            "dataset": dataset, "config": config, "split": split,
                            "offset": offset, "length": length})))
                        rows = payload.get("rows", [])
                        if not isinstance(rows, list):
                            _issue(issues, "huggingface", f"{dataset}/{config}/{split}", "unsupported_structure",
                                   "Dataset viewer rows payload must be a list")
                            break
                        if not rows:
                            break
                        for item in rows[:length]:
                            if len(records) >= settings.sources.max_records:
                                break
                            row_index = item.get("row_idx") if isinstance(item, dict) else None
                            if type(row_index) is not int or row_index < 0:
                                _issue(issues, "huggingface", dataset, "unsupported_or_invalid_row",
                                       "Invalid viewer row identity")
                                continue
                            source_id = f"{dataset}/{config}/{split}/{row_index}"
                            record_id = "hf-" + hashlib.sha256(source_id.encode()).hexdigest()[:24]
                            if source_id in seen_source_ids or record_id in seen_record_ids:
                                _issue(issues, "huggingface", source_id, "duplicate_row_id",
                                       "Dataset viewer returned a duplicate row identity")
                                continue
                            seen_source_ids.add(source_id)
                            seen_record_ids.add(record_id)
                            try:
                                if not isinstance(item, dict):
                                    raise ValueError("Viewer item must be an object")
                                if item.get("truncated_cells"):
                                    raise FetchError("Viewer row is truncated")
                                row = item.get("row")
                                if not isinstance(row, dict):
                                    raise ValueError("Viewer row payload must be an object")
                                image_column = next((name for name in IMAGE_COLUMNS if row.get(name) is not None), None)
                                # Findings and impression both belong to the same row/image.
                                if isinstance(row.get("report"), str) and row["report"].strip():
                                    evidence = row["report"].strip()
                                elif any(isinstance(row.get(name), str) and row[name].strip()
                                         for name in ("findings", "impression")):
                                    evidence = "\n".join(f"{name}: {row[name].strip()}" for name in
                                                         ("findings", "impression") if isinstance(row.get(name), str) and row[name].strip())
                                else:
                                    evidence = next((row[name].strip() for name in TEXT_COLUMNS
                                                     if isinstance(row.get(name), str) and row[name].strip()), "")
                                if image_column is None or not evidence:
                                    raise FetchError("Supported image and paired report/caption columns are required")
                                if not _matches_task(evidence, task):
                                    _issue(issues, "huggingface", source_id, "task_terms_filtered")
                                    continue
                                group_id, patient_id, isolation = _group(dataset, row, source_id)
                                urls = _image_urls(row[image_column])
                                image_provenance: list[dict] = []
                                images = [_store_image(fetcher.get(url), root, image_provenance) for url in urls]
                                records.append(EvidenceRecord(
                                    id=record_id,
                                    source="huggingface", source_id=source_id,
                                    url=f"{HF}/datasets/{dataset}", license=license_name, evidence=evidence,
                                    images=images, group_id=group_id, patient_id=patient_id, split=canonical_split,
                                    metadata={"dataset": dataset, "dataset_revision": detail.get("sha"),
                                              "config": config, "original_split": split, "row_index": row_index,
                                              "image_column": image_column, "image_urls": urls,
                                              "image_provenance": image_provenance,
                                              "global_document_keys": canonical_document_keys(
                                                  row.get("pmcid"), row.get("article_id"), row.get("doi"), row.get("DOI")),
                                              "isolation_granularity": isolation,
                                              "query": query, "original_annotation": "paired source text"}))
                            except DownloadLimit:
                                raise
                            except (FetchError, KeyError, TypeError, ValueError) as exc:
                                _issue(issues, "huggingface", source_id, "unsupported_or_invalid_row", str(exc))
                        count = min(len(rows), length)
                        remaining -= count
                        offset += count
                        if "num_rows_total" in payload:
                            total = payload["num_rows_total"]
                            if type(total) is not int or total < 0:
                                _issue(issues, "huggingface", f"{dataset}/{config}/{split}",
                                       "unsupported_structure", "Invalid num_rows_total in viewer response")
                                break
                            if count < length or offset >= total:
                                break
                        elif count < length:
                            break
            except DownloadLimit as exc:
                raise _CollectionBudget(str(exc), records) from exc
            except (FetchError, KeyError, TypeError, ValueError, AttributeError) as exc:
                _issue(issues, "huggingface", dataset, "source_failed", str(exc))
    return records


def _pmc_url(value: str, prefix: str) -> str:
    if not isinstance(value, str):
        raise FetchError("PMC object URL is invalid")
    if value.startswith("s3://pmc-oa-opendata/"):
        value = PMC_BUCKET + "/" + value[len("s3://pmc-oa-opendata/"):]
    parts = urlsplit(value)
    path = unquote(parts.path)
    if (parts.scheme != "https" or parts.netloc != "pmc-oa-opendata.s3.amazonaws.com" or
            not path.startswith("/" + prefix) or "\\" in path or
            any(piece in ("..", ".") for piece in path.split("/"))):
        raise FetchError("PMC object is outside its article-version prefix")
    return value


def _pmc_get(fetcher: Fetcher, url: str, *, max_bytes: int = 20_000_000) -> bytes:
    data = fetcher.get(url, max_bytes=max_bytes)
    checksum = parse_qs(urlsplit(url).query).get("md5", [])
    if checksum and (len(checksum) != 1 or not re.fullmatch(r"[a-fA-F0-9]{32}", checksum[0]) or
                     hashlib.md5(data).hexdigest().lower() != checksum[0].lower()):
        raise FetchError("PMC object MD5 mismatch")
    return data


def _pmc_licensed_figures(pmcid: str, prefix: str, metadata: dict, task: TaskSpec, settings: Settings,
                          root: Path, fetcher: Fetcher, issues: list[dict]) -> list[EvidenceRecord]:
    allowed = {normalize_license(item) for item in settings.sources.allowed_licenses}
    xml_url = _pmc_url(metadata["xml_url"], prefix)
    article_xml = _pmc_get(fetcher, xml_url, max_bytes=10_000_000)
    article = _xml(article_xml)
    if article.get("article-type") in ("retraction", "correction", "expression-of-concern"):
        _issue(issues, "pmc", pmcid, "excluded_article_type")
        return []
    attribution = extract_jats_attribution(article_xml)
    # JATS often puts the versioned URL in ALI license_ref text, with only
    # category-level "CC BY" in the cloud metadata. Read article-front rights,
    # never let a quoted license in the body supply article-wide permission.
    licenses = []
    for item in attribution["licenses"]:
        values = ([row["href"] for row in item["hrefs"]]
                  + [row["text"] for row in item["paragraphs"] + item["references"]])
        for value in values:
            licenses.extend(re.findall(r"https?://creativecommons\.org/[^\s<>\"']+", value))
    versioned = {normalize_license(item) for item in licenses}
    metadata_license = normalize_license(metadata.get("license_code", ""))
    if metadata_license in allowed:
        versioned.add(metadata_license)
    if not versioned or not all(item in allowed for item in versioned):
        _issue(issues, "pmc", pmcid, "license_not_allowed", ",".join(sorted(versioned)) or metadata_license or "unknown")
        return []
    license_name = ",".join(sorted(versioned))
    if settings.sources.pmc_pairing_mode == "single_case" and article.get("article-type") != "case-report":
        _issue(issues, "pmc", pmcid, "not_single_case_article")
        return []
    case_linkage_version, case_document = None, None
    if settings.qa_contract == "image-claims-2" and settings.sources.pmc_pairing_mode == "single_case":
        from .case_evidence import SINGLE_MODALITY_CASE_LINKAGE_VERSION, inspect_single_case
        case_linkage_version = SINGLE_MODALITY_CASE_LINKAGE_VERSION
        try:
            document = inspect_single_case(article_xml, version=case_linkage_version)
            if document["pmcid"] != pmcid:
                raise ValueError("Original case PMCID disagrees with requested source")
            case_document = document
        except ValueError as exc:
            _issue(issues, "pmc", pmcid, getattr(exc, "reason", "invalid_case_linkage"), str(exc))
            return []
    article_title = " ".join(filter(None, [str(metadata.get("title") or ""),
        _text(article.find(".//{*}article-title"))]))
    media: dict[str, list[str]] = {}
    for value in metadata.get("media_urls", []):
        url = _pmc_url(value, prefix)
        filename = PurePosixPath(unquote(urlsplit(url).path)).name
        if PurePosixPath(filename).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            media.setdefault(PurePosixPath(filename).stem, []).append(url)
    records = []
    seen_figure_ids: set[str] = set()
    seen_source_ids: set[str] = set()
    figure_limit = 8 if settings.sources.pmc_pairing_mode == "single_case" else settings.sources.max_records
    for index, figure in enumerate(article.findall(".//{*}fig")):
        if len(records) >= figure_limit:
            break
        figure_id = figure.get("id", str(index))
        source_id = f"{prefix.rstrip('/')}:{figure_id}"
        if figure_id in seen_figure_ids or source_id in seen_source_ids:
            _issue(issues, "pmc", source_id, "duplicate_figure_id",
                   "PMC article XML contains a duplicate figure identifier")
            continue
        seen_figure_ids.add(figure_id)
        seen_source_ids.add(source_id)
        if case_document is not None and not any(
                figure_id in row["xrefs"] for row in case_document["paragraphs"]):
            _issue(issues, "pmc", source_id, "case_figure_not_referenced",
                   "The original human case narrative does not reference this figure")
            continue
        try:
            evidence = _text(figure.find("{*}caption"))
            if not evidence:
                raise FetchError("Figure caption is missing")
            if not _matches_task(evidence, task):
                _issue(issues, "pmc", source_id, "task_terms_filtered")
                continue
            if _pmc_population_mismatch(evidence, article_title, task):
                _issue(issues, "pmc", source_id, "population_filtered",
                       "Human task excludes explicit nonhuman animal context in article title or caption")
                continue
            if _pmc_caption_is_flowchart(evidence):
                _issue(issues, "pmc", source_id, "figure_type_filtered",
                       "Caption identifies a whole-figure flowchart rather than a radiology image")
                continue
            if not _pmc_caption_matches_modality(evidence, task):
                _issue(issues, "pmc", source_id, "modality_filtered",
                       "Figure caption does not identify a requested radiology modality")
                continue
            if settings.sources.pmc_pairing_mode == "single_case":
                from .case_evidence import figure_modality
                if figure_modality(evidence) is None:
                    _issue(issues, "pmc", source_id, "case_figure_modality_ambiguous",
                           "Whole figure must identify one supported in-vivo XR/CT/MRI modality")
                    continue
            if (figure.findall(".//{*}permissions") or figure.findall(".//{*}license")
                    or re.search(r"\b(reproduced|reprinted|adapted|permission|copyright)\b|©", _text(figure), re.I)):
                _issue(issues, "pmc", source_id, "third_party_figure_rights")
                continue
            urls = []
            for graphic in figure.findall(".//{*}graphic"):
                href = graphic.get("{http://www.w3.org/1999/xlink}href", graphic.get("href", ""))
                parts = urlsplit(href)
                if parts.scheme or parts.netloc or "\\" in href or ".." in PurePosixPath(unquote(parts.path)).parts:
                    raise FetchError("Figure graphic reference is not a safe relative filename")
                stem = PurePosixPath(unquote(parts.path)).stem
                matches = media.get(stem, [])
                if len(matches) != 1:
                    raise FetchError("Figure graphic has missing or ambiguous matching supported media")
                if matches[0] not in urls:
                    urls.append(matches[0])
            if not urls or len(urls) > 8:
                raise FetchError("Figure must have between one and eight supported graphic references")
            image_provenance: list[dict] = []
            images = [_store_image(_pmc_get(fetcher, url), root, image_provenance) for url in urls]
            records.append(EvidenceRecord(
                id="pmc-" + hashlib.sha256(source_id.encode()).hexdigest()[:24], source="pmc",
                source_id=source_id, url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                license=license_name, evidence=evidence, images=images, group_id=f"pmc:{pmcid}",
                metadata={"pmcid": pmcid, "version": prefix.rstrip("/"), "figure_id": figure_id,
                          "title": metadata.get("title", ""), "citation": metadata.get("citation", ""),
                          "doi": metadata.get("doi", ""), "xml_url": xml_url, "image_urls": urls,
                          "attribution": attribution,
                          "image_provenance": image_provenance,
                          "global_document_keys": canonical_document_keys(pmcid, metadata.get("doi")),
                          "isolation_granularity": "document (patient identity unavailable)",
                          "original_annotation": "published figure caption"}))
        except DownloadLimit as exc:
            # A partially collected list of figures is not an assembled case.
            partial = [] if settings.sources.pmc_pairing_mode == "single_case" else records
            raise _CollectionBudget(str(exc), partial) from exc
        except (FetchError, ValueError) as exc:
            _issue(issues, "pmc", source_id, "unsupported_or_invalid_figure", str(exc))
    if settings.sources.pmc_pairing_mode == "single_case":
        from .case_evidence import assemble_single_case
        records, case_issues = assemble_single_case(article_xml, records, xml_url=xml_url,
                                                   version=case_linkage_version)
        issues.extend(case_issues)
        required = set(settings.sources.pmc_required_modalities)
        eligible = []
        for record in records:
            missing = required - set(record.metadata["case_linkage"]["modalities"])
            if missing:
                _issue(issues, "pmc", record.source_id, "case_required_modality_missing", ",".join(sorted(missing)))
            else:
                eligible.append(record)
        records = eligible
        if records:
            documents = root / "documents"
            documents.mkdir(parents=True, exist_ok=True)
            original = documents / (hashlib.sha256(article_xml).hexdigest() + ".xml")
            if original.exists() and original.read_bytes() != article_xml:
                raise FetchError("Original case document checksum mismatch")
            if not original.exists():
                original.write_bytes(article_xml)
    if not records:
        _issue(issues, "pmc", pmcid, "no_supported_figures")
    return records


def _pmc_records(task: TaskSpec, settings: Settings, root: Path, fetcher: Fetcher,
                 issues: list[dict], candidate_limit: int) -> list[EvidenceRecord]:
    records: list[EvidenceRecord] = []
    seen: set[str] = set()
    allowed = {normalize_license(item) for item in settings.sources.allowed_licenses}
    license_filters = sorted({re.sub(r"-\d+(?:\.\d+)*$", "", item).replace("-", "_") + "_license[filter]"
                              for item in allowed if item.startswith("cc")})
    queries = _pmc_queries(task, settings)
    for query_index, (query, rendered_query, query_strategy) in enumerate(queries):
        if len(seen) >= candidate_limit or len(records) >= settings.sources.max_records:
            break
        allowance = _query_allowance(candidate_limit, len(seen), len(queries) - query_index)
        requested = min(candidate_limit, allowance + len(seen))
        term = f"({rendered_query}) AND open_access[filter] NOT pmc embargo[filter]"
        if settings.sources.pmc_pairing_mode == "single_case":
            # PMC supports Section Title, not PubMed's Publication Type field.
            # Retrieval only narrows candidates; JATS/patient/xref checks still
            # establish whether the retrieved article is a supported single case.
            term += (' AND ("case report"[sect] OR "case presentation"[sect]'
                     ' OR "presentation of case"[sect])')
        if license_filters:
            term += " AND (" + " OR ".join(license_filters) + ")"
        try:
            result = _object(fetcher.json(ESEARCH + "?" + urlencode({"db": "pmc", "term": term, "retmode": "json",
                                                            "retmax": requested, "sort": "relevance"})))
            identifiers = result.get("esearchresult", {}).get("idlist", [])
            if not isinstance(identifiers, list):
                raise FetchError("PMC search idlist must be a list")
            _search_log(root, "pmc", query, "relevance", allowance, requested, len(identifiers),
                        effective_query=term, query_strategy=query_strategy)
        except DownloadLimit as exc:
            raise _CollectionBudget(str(exc), records) from exc
        except (FetchError, TypeError, ValueError) as exc:
            _issue(issues, "pmc", query, "search_failed", str(exc))
            continue
        considered = 0
        for identifier in identifiers:
            if (considered >= allowance or len(seen) >= candidate_limit or
                    len(records) >= settings.sources.max_records):
                break
            identifier = str(identifier)
            if not identifier.isdigit() or identifier in seen:
                continue
            seen.add(identifier)
            considered += 1
            pmcid = "PMC" + identifier
            try:
                listing = _xml(fetcher.get(PMC_BUCKET + "/?" + urlencode({"list-type": "2", "prefix": pmcid + ".",
                                                                        "delimiter": "/", "max-keys": 20}),
                                           max_bytes=1_000_000))
                prefixes = [node.text for node in listing.findall(".//{*}CommonPrefixes/{*}Prefix")
                            if node.text and re.fullmatch(pmcid + r"\.\d+/", node.text)]
                if not prefixes:
                    _issue(issues, "pmc", pmcid, "no_cloud_version")
                    continue
                for prefix in sorted(prefixes, key=lambda item: int(item.split(".")[-1].strip("/")), reverse=True)[:5]:
                    metadata_url = PMC_BUCKET + "/metadata/" + prefix.rstrip("/") + ".json"
                    metadata = _object(fetcher.json(metadata_url, max_bytes=1_000_000))
                    if str(metadata.get("pmcid", pmcid)) != pmcid:
                        raise FetchError("PMC metadata identifier mismatch")
                    if str(metadata.get("is_retracted", "no")).lower() in ("yes", "true", "1"):
                        _issue(issues, "pmc", prefix, "retracted")
                        # A current retraction must not cause fallback to an older
                        # pre-retraction version of the same article.
                        break
                    license_code = normalize_license(metadata.get("license_code", ""))
                    # Category-only codes (e.g. CC BY) need a versioned JATS license.
                    families = {re.sub(r"-\d+(?:\.\d+)*$", "", item) for item in allowed}
                    if license_code not in allowed and license_code not in families:
                        _issue(issues, "pmc", prefix, "license_not_allowed", license_code or "unknown")
                        continue
                    article_settings = settings.model_copy(deep=True)
                    article_settings.sources.max_records -= len(records)
                    current = _pmc_licensed_figures(pmcid, prefix, metadata, task, article_settings,
                                                   root, fetcher, issues)
                    for record in current:
                        record.metadata["query"] = query
                        record.metadata["query_strategy"] = query_strategy
                        record.metadata["effective_query"] = term
                    records.extend(current[:settings.sources.max_records - len(records)])
                    # One usable version per article avoids duplicate editions.
                    if current:
                        break
            except DownloadLimit as exc:
                raise _CollectionBudget(str(exc), records + getattr(exc, "records", [])) from exc
            except (FetchError, KeyError, TypeError, ValueError, AttributeError) as exc:
                _issue(issues, "pmc", pmcid, "source_failed", str(exc))
    return records


def _pmc_paged_plan(task: TaskSpec, settings: Settings) -> list[dict]:
    allowed = {normalize_license(item) for item in settings.sources.allowed_licenses}
    license_filters = sorted({re.sub(r"-\d+(?:\.\d+)*$", "", item).replace("-", "_") + "_license[filter]"
                              for item in allowed if item.startswith("cc")})
    result = []
    for query, rendered, strategy in _pmc_queries(task, settings):
        term = f"({rendered}) AND open_access[filter] NOT pmc embargo[filter]"
        if settings.sources.pmc_pairing_mode == "single_case":
            term += (' AND ("case report"[sect] OR "case presentation"[sect]'
                     ' OR "presentation of case"[sect])')
        if license_filters:
            term += " AND (" + " OR ".join(license_filters) + ")"
        result.append({"query": query, "effective_query": term, "query_strategy": strategy})
    return result


def _pmc_paged_article(task, settings, root, fetcher, state, checkpoint):
    """Resume one already-reserved candidate; completed versions are not retried."""
    pending = state["pending"]
    pmcid, issues = pending["pmcid"], state["issues"]
    if pending["prefixes"] is None:
        listing = _xml(fetcher.get(PMC_BUCKET + "/?" + urlencode({"list-type": "2", "prefix": pmcid + ".",
                                                                "delimiter": "/", "max-keys": 20}),
                                   max_bytes=1_000_000))
        prefixes = [node.text for node in listing.findall(".//{*}CommonPrefixes/{*}Prefix")
                    if node.text and re.fullmatch(pmcid + r"\.\d+/", node.text)]
        pending["prefixes"] = sorted(prefixes, key=lambda value: int(value.split(".")[-1].strip("/")), reverse=True)[:5]
        checkpoint()
    if not pending["prefixes"]:
        _issue(issues, "pmc", pmcid, "no_cloud_version")
        return []
    allowed = {normalize_license(item) for item in settings.sources.allowed_licenses}
    families = {re.sub(r"-\d+(?:\.\d+)*$", "", item) for item in allowed}
    for prefix in pending["prefixes"]:
        previous = next((row for row in pending["versions"] if row["prefix"] == prefix), None)
        if previous and previous["status"] == "completed":
            if previous["reason"] == "retracted":
                break
            continue
        version = previous or {"prefix": prefix, "status": "pending", "reason": None}
        if previous is None:
            pending["versions"].append(version)
        checkpoint()
        metadata = _object(fetcher.json(PMC_BUCKET + "/metadata/" + prefix.rstrip("/") + ".json", max_bytes=1_000_000))
        if str(metadata.get("pmcid", pmcid)) != pmcid:
            raise FetchError("PMC metadata identifier mismatch")
        if str(metadata.get("is_retracted", "no")).lower() in ("yes", "true", "1"):
            _issue(issues, "pmc", prefix, "retracted")
            version.update(status="completed", reason="retracted")
            checkpoint()
            break
        license_code = normalize_license(metadata.get("license_code", ""))
        if license_code not in allowed and license_code not in families:
            _issue(issues, "pmc", prefix, "license_not_allowed", license_code or "unknown")
            version.update(status="completed", reason="license_not_allowed")
            checkpoint()
            continue
        article_settings = settings.model_copy(deep=True)
        article_settings.sources.max_records = state["request"]["limits"]["max_records"] - len(state["records"])
        current = _pmc_licensed_figures(pmcid, prefix, metadata, task, article_settings, root, fetcher, issues)
        # A usable version is committed together with its record in the caller.
        # Otherwise a crash between two checkpoints could lose a completed record.
        if current:
            version.update(status="completed", reason="records_collected")
            return current
        version.update(status="completed", reason="no_supported_records")
        checkpoint()
    return []


def _collect_pmc_paged(task: TaskSpec, settings: Settings, root: Path, *,
                      fetcher: Fetcher | None = None) -> tuple[list[EvidenceRecord], list[dict]]:
    """Collect bounded batches before a single later grouping/synthesis stage."""
    from .collection_state import (VERSION, STATE_FILE, completed_records, load_state, request_contract,
                                   save_state, write_receipt)
    from .storage import write_json
    if settings.sources.enabled != ["pmc"]:
        raise ValueError("Paged collection currently requires only the PMC connector")
    root = Path(root)
    plan = _pmc_paged_plan(task, settings)
    if not plan:
        raise ValueError("Paged PMC collection requires a query plan")
    request = request_contract(task, settings, plan, SOURCE_POLICY_VERSION)
    fresh = not (root / STATE_FILE).exists()
    state = load_state(root, request)
    owned = fetcher is None
    fetcher = fetcher or Fetcher(root / "cache" / "http", settings.sources.max_download_bytes, settings.retries)
    original_limit = fetcher.limit
    fetcher.limit = min(original_limit, request["limits"]["max_download_bytes"])
    ledger_path = str(fetcher.ledger_path.resolve())
    if state.get("download_ledger_path", ledger_path) != ledger_path:
        if owned:
            fetcher.close()
        else:
            fetcher.limit = original_limit
        raise ValueError("Paged collection resume requires the same download ledger")
    state["download_ledger_path"] = ledger_path
    limits = request["limits"]

    def checkpoint():
        save_state(root, state, fetcher.downloaded)

    class TrackedReads:
        # The frozen figure helper reports both unsupported structures and
        # failed downloads as unsupported_or_invalid_figure. Keep its semantics,
        # but preserve actual failed reads independently for this paged contract.
        def _read(self, method, url, kwargs):
            try:
                return getattr(fetcher, method)(url, **kwargs)
            except FetchError as exc:
                pending = state["pending"]
                state["retrieval_failures"].append({
                    "kind": "download_limit" if isinstance(exc, DownloadLimit) else "retrieval_error",
                    "pmcid": pending["pmcid"] if pending else None,
                    "request_sha256": hashlib.sha256(url.encode()).hexdigest(),
                    "error_type": type(exc).__name__})
                checkpoint()
                raise

        def get(self, url, **kwargs):
            return self._read("get", url, kwargs)

        def json(self, url, **kwargs):
            return self._read("json", url, kwargs)

    tracked_reads = TrackedReads()

    def finish(reason):
        if state["active_batch"] is not None:
            batch = state["active_batch"]
            batch.update(candidates_after=len(state["seen"]), records_after=len(state["records"]),
                         downloaded_bytes_after=fetcher.downloaded, stop_reason=reason)
            state["batches"].append(batch)
            state["active_batch"] = None
        state.update(status="stopped", stop_reason=reason)
        checkpoint()
        write_receipt(root, state)

    def commit_candidate(records, outcome):
        pending = state["pending"]
        query = state["queries"][pending["query_index"]]["plan"]
        room = limits["max_records"] - len(state["records"])
        if len(records) > room:
            raise ValueError("PMC candidate exceeded its remaining record allowance")
        for record in records:
            record.metadata.update(query=query["query"], query_strategy=query["query_strategy"],
                                   effective_query=query["effective_query"])
        state["records"].extend(record.model_dump(mode="json") for record in records)
        state["completed"].append(pending | {"status": outcome, "record_ids": [r.id for r in records]})
        state["pending"] = None
        checkpoint()

    try:
        if not fetcher.ledger_path.is_file():
            if not fresh:
                raise ValueError("Paged collection download ledger is missing")
            # Even DNS/connection failures that transferred zero bytes have an
            # explicit ledger. Restore verification never creates this file.
            write_json(fetcher.ledger_path, {"downloaded_bytes": fetcher.downloaded})
        checkpoint()  # Detect a missing/reset download ledger before doing any work.
        if state["status"] == "stopped":
            write_receipt(root, state)
            return completed_records(root, state), state["issues"]
        state.update(status="running", stop_reason=None)
        while True:
            # A reserved candidate is completed even if its reservation hit the
            # candidate cap. Resuming it never consumes a second candidate slot.
            if state["pending"] is not None:
                try:
                    current = _pmc_paged_article(task, settings, root, tracked_reads, state, checkpoint)
                except DownloadLimit as exc:
                    commit_candidate(getattr(exc, "records", []), "download_interrupted")
                    _issue(state["issues"], "pmc", "", "download_budget_exhausted", str(exc))
                    finish("download_limit_reached")
                    break
                except (FetchError, KeyError, TypeError, ValueError, AttributeError) as exc:
                    _issue(state["issues"], "pmc", state["pending"]["pmcid"], "source_failed", str(exc))
                    commit_candidate([], "source_failed")
                else:
                    commit_candidate(current, "completed")
                continue
            if len(state["records"]) >= limits["max_records"]:
                finish("record_limit_reached")
                break
            if len(state["seen"]) >= limits["max_candidates"]:
                finish("candidate_limit_reached")
                break
            active = [i for i, q in enumerate(state["queries"]) if not q["exhausted"] and not q["error"]]
            if not active:
                failed = any(row["reason"] in {"source_failed", "search_failed"} for row in state["issues"])
                failed |= any(row["kind"] == "retrieval_error" for row in state["retrieval_failures"])
                finish("collection_errors" if failed else "query_results_exhausted")
                break
            batch = state["active_batch"]
            if batch is None:
                if len(state["batches"]) >= limits["max_batches"]:
                    finish("batch_limit_reached")
                    break
                active.sort(key=lambda i: (i - state["next_query"]) % len(plan))
                budget = min(limits["batch_candidates"], limits["max_candidates"] - len(state["seen"]))
                slots, remaining = [], budget
                for position, index in enumerate(active):
                    if remaining == 0:
                        break
                    allowance = max(1, remaining // (len(active) - position))
                    slots.append({"index": index, "limit": allowance, "used": 0, "pages_fetched": 0, "done": False})
                    remaining -= allowance
                batch = {"index": len(state["batches"]), "candidates_before": len(state["seen"]),
                         "records_before": len(state["records"]), "downloaded_bytes_before": fetcher.downloaded,
                         "candidate_limit": budget, "remaining_record_limit": limits["max_records"] - len(state["records"]),
                         "remaining_download_limit": max(0, limits["max_download_bytes"] - fetcher.downloaded), "slots": slots}
                state["next_query"] = (slots[-1]["index"] + 1) % len(plan)
                state["active_batch"] = batch
                checkpoint()
            slot = next((s for s in batch["slots"] if not s["done"]), None)
            if slot is None:
                batch.update(candidates_after=len(state["seen"]), records_after=len(state["records"]),
                             downloaded_bytes_after=fetcher.downloaded)
                state["batches"].append(batch)
                state["active_batch"] = None
                checkpoint()
                continue
            query = state["queries"][slot["index"]]
            if slot["used"] >= slot["limit"] or query["exhausted"] or query["error"]:
                slot["done"] = True
                checkpoint()
                continue
            page = query["page"]
            if page is None or page["position"] == len(page["ids"]):
                query["page"] = None
                if query["total"] is not None and query["offset"] == query["total"]:
                    query["exhausted"] = True
                    slot["done"] = True
                    checkpoint()
                    continue
                # At most one new page per query slot. Duplicates can consume
                # offsets but cannot create an unbounded request loop in a batch.
                if slot["pages_fetched"] >= 1:
                    slot["done"] = True
                    checkpoint()
                    continue
                requested = min(1000, slot["limit"] + len(state["seen"]))
                url = ESEARCH + "?" + urlencode({"db": "pmc", "term": query["plan"]["effective_query"],
                    "retmode": "json", "retmax": requested, "sort": "relevance", "retstart": query["offset"]})
                try:
                    result = _object(_object(tracked_reads.json(url)).get("esearchresult"))
                    total, identifiers = result.get("count"), result.get("idlist")
                    if (not isinstance(total, (str, int)) or isinstance(total, bool)
                            or not re.fullmatch(r"[0-9]+", str(total)) or not isinstance(identifiers, list)
                            or len(identifiers) > requested
                            or any(not isinstance(i, str) or not re.fullmatch(r"[1-9][0-9]*", i) for i in identifiers)):
                        raise FetchError("PMC paged search requires a valid total and bounded canonical idlist")
                    total = int(total)
                    if query["total"] is not None and query["total"] != total:
                        raise FetchError("PMC query result total changed between pages")
                    if (len(identifiers) != len(set(identifiers))
                            or set(identifiers).intersection(query["observed_ids"])):
                        raise FetchError("PMC query result identities repeated within or between pages")
                    if (query["offset"] + len(identifiers) > total or
                            (not identifiers and query["offset"] < total)):
                        raise FetchError("PMC page does not account for its reported total")
                    query["total"] = total
                    query["observed_ids"].extend(identifiers)
                    query["page"] = {"start": query["offset"], "position": 0, "ids": identifiers,
                                     "url_sha256": hashlib.sha256(url.encode()).hexdigest()}
                    query["pages_fetched"] += 1
                    slot["pages_fetched"] += 1
                    if query["offset"] == total:
                        query["exhausted"] = True
                    checkpoint()
                    append_event(root / "discovery_searches.jsonl", {
                        "source_policy_version": SOURCE_POLICY_VERSION, "collection_version": VERSION,
                        "source": "pmc", **query["plan"], "sort": "relevance",
                        "candidate_allowance": slot["limit"], "requested_results": requested,
                        "returned_results": len(identifiers), "retstart": query["offset"],
                        "observed_total": total, "batch_index": batch["index"]})
                except DownloadLimit as exc:
                    _issue(state["issues"], "pmc", query["plan"]["query"], "download_budget_exhausted", str(exc))
                    finish("download_limit_reached")
                    break
                except (FetchError, TypeError, ValueError) as exc:
                    query["error"] = str(exc)
                    _issue(state["issues"], "pmc", query["plan"]["query"], "search_failed", str(exc))
                    slot["done"] = True
                    checkpoint()
                continue
            identifier = page["ids"][page["position"]]
            page["position"] += 1
            query["offset"] += 1
            if query["offset"] == query["total"]:
                query["exhausted"] = True
            pmcid = "PMC" + identifier
            if pmcid in state["seen"]:
                checkpoint()
                continue
            state["seen"].append(pmcid)
            slot["used"] += 1
            state["pending"] = {"pmcid": pmcid, "query_index": slot["index"], "prefixes": None, "versions": []}
            checkpoint()
        return completed_records(root, state), state["issues"]
    except BaseException:
        if state["status"] != "stopped":
            state.update(status="interrupted", stop_reason=None)
            checkpoint()
            write_receipt(root, state)
        raise
    finally:
        if owned:
            fetcher.close()
        else:
            fetcher.limit = original_limit


def verify_paged_collection(task: TaskSpec, settings: Settings, root: Path,
                            records: list[EvidenceRecord], issues: list[dict]) -> dict:
    """Read-only validation of a completed paged source checkpoint and receipt.

    No fetcher is constructed, state is never repaired, and a missing receipt is
    not regenerated. Call with original collection records, before preprocessing.
    """
    from .collection_state import (STATE_FILE, RECEIPT_FILE, build_receipt,
                                   load_state, request_contract, verify_receipt)
    from .storage import read_json
    if settings.sources.pmc_collection_mode != "paged" or settings.sources.enabled != ["pmc"]:
        raise ValueError("Paged verification requires only the paged PMC connector")
    root = Path(root)
    if not (root / STATE_FILE).is_file() or not (root / RECEIPT_FILE).is_file():
        raise ValueError("Paged collection requires its completed state and receipt")
    plan = _pmc_paged_plan(task, settings)
    request = request_contract(task, settings, plan, SOURCE_POLICY_VERSION)
    state = load_state(root, request)
    if state["status"] != "stopped" or state["pending"] is not None or state["active_batch"] is not None:
        raise ValueError("Paged collection checkpoint has not stopped")
    if (state["records"] != [record.model_dump(mode="json") for record in records]
            or state["issues"] != issues):
        raise ValueError("Paged collection records or issues disagree with source checkpoint")
    receipt = read_json(root / RECEIPT_FILE)
    verify_receipt(receipt)
    if receipt != build_receipt(state):
        raise ValueError("Paged collection receipt disagrees with source checkpoint")
    ledger_path = Path(state.get("download_ledger_path", ""))
    if (not ledger_path.is_absolute() or not ledger_path.resolve().is_relative_to(root.resolve())
            or not ledger_path.is_file()):
        raise ValueError("Paged collection requires its original download ledger")
    ledger = read_json(ledger_path)
    downloaded = ledger.get("downloaded_bytes") if isinstance(ledger, dict) else None
    if type(downloaded) is not int or downloaded < state["downloaded_bytes"]:
        raise ValueError("Paged collection download ledger moved backwards")
    return receipt


def collect_sources(task: TaskSpec, settings: Settings, root: Path, *,
                    fetcher: Fetcher | None = None) -> tuple[list[EvidenceRecord], list[dict]]:
    """Discover supported sources and collect paired evidence without human labels.

    The optional fetcher is a test seam. Candidate and byte limits are shared
    across sources; the candidate allowance is distributed between connectors.
    Failures remain explicit issues and do not weaken license or format rules.
    """
    if settings.sources.pmc_collection_mode == "paged":
        return _collect_pmc_paged(task, settings, root, fetcher=fetcher)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    owned = fetcher is None
    fetcher = fetcher or Fetcher(root / "cache" / "http", settings.sources.max_download_bytes, settings.retries)
    records: list[EvidenceRecord] = []
    issues: list[dict] = []
    enabled = list(dict.fromkeys(settings.sources.enabled))
    remaining_candidates = settings.sources.max_candidates
    try:
        for position, source in enumerate(enabled):
            if len(records) >= settings.sources.max_records or remaining_candidates <= 0:
                break
            remaining_sources = enabled[position:]
            fixed_sources = remaining_sources.count("btxrd")
            if source == "btxrd":
                allowance = 1
                from .btxrd import btxrd_records
                collector = btxrd_records
            else:
                # A known, version-pinned source consumes one candidate. Reserve
                # it while distributing the rest across discovery connectors.
                dynamic_sources = len(remaining_sources) - fixed_sources
                available = max(1, remaining_candidates - fixed_sources)
                allowance = min(remaining_candidates, (available + dynamic_sources - 1) // dynamic_sources)
                collector = _pmc_records if source == "pmc" else _hf_records
            remaining_candidates -= allowance
            # The record limit also applies globally, including across connectors.
            source_settings = settings.model_copy(deep=True)
            source_settings.sources.max_records -= len(records)
            source_quota = settings.sources.max_records_per_source.get(source)
            if source_quota is not None:
                source_settings.sources.max_records = min(source_settings.sources.max_records, source_quota)
            try:
                records.extend(collector(task, source_settings, root, fetcher, issues, allowance))
            except DownloadLimit as exc:
                records.extend(getattr(exc, "records", []))
                _issue(issues, source, "", "download_budget_exhausted", str(exc))
                break
    finally:
        if owned:
            fetcher.close()
    deduped: list[EvidenceRecord] = []
    seen_record_ids: set[str] = set()
    for record in records:
        if not hasattr(record, "id"):
            deduped.append(record)
            continue
        if record.id in seen_record_ids:
            _issue(issues, getattr(record, "source", "unknown"),
                   getattr(record, "source_id", str(record.id)),
                   "duplicate_record_id", f"Duplicate record id: {record.id}")
            continue
        seen_record_ids.add(record.id)
        deduped.append(record)
    return deduped, issues
