"""Build same-exam CT bone report targets for local noncommercial research."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import re
from pathlib import Path
import shutil

from build_bone_rrg_3d_holdout import (CT_ASSETS, CT_METASTASIS, CURRENT_METASTASIS_SPANS, FUNCTIONAL_IMAGING,
                                      bind_files, ct_evidence)
from build_public_cancerverse_bone import (ACCESSION, CLAUSE, COMPARISON, DIRECT, EVIDENCE_SITE, IMAGE, INDICATION,
        META_SHA, NON_FINDINGS_SECTION, PATIENT, PRIMARY_CURRENT, REV, UNCERTAIN, acquire_exam,
        date_normalized_report, indexed_exams, preflight, split_for)
from finetune_data_lab.fracatlas_benchmark import _publish
from finetune_data_lab.rrg import asset as safe, file_sha as sha, jsonl, register_release, require, rows as read_lines
from finetune_data_lab.rrg_history import eligible_role, excluded_images, index, permitted
from finetune_data_lab.rrg_run import TransferLedger, checkpoint
from finetune_data_lab.rrg_volume import VERSION as VOLUME_PREFLIGHT
from finetune_data_lab.storage import RunLock, digest, read_json, write_json


VERSION = "bone-rrg-ct-training-research-v1"
ASSETS = (*CT_ASSETS, CT_METASTASIS)
NEW = "cancerverse-explicit-no-bone-metastasis"
SOURCE = "https://huggingface.co/datasets/BodyMaps/CancerVerse"
LICENSE = "CC-BY-NC-ND-4.0"
NEG = re.compile(r"\b(?:no (?:evidence of |signs? of )?|without (?:evidence of )?)"
                 r"(?:osseous|skeletal|bone|bony) metastas(?:is|es)\b", re.I)
HEADINGS = re.compile(r"(?im)^\s*(?:\*\*|#{1,4}\s*)?(findings|impression|conclusion)(?:\*\*)?\s*:\s*")
DEPENDENCY = re.compile(r"\b(?:histopatholog\w*|biopsy|histolog\w*|patholog(?:y|ically) confirmed|not (?:available|included)|"
                        r"prior|previously|follow(?:ing)? up|followed up|preexisting|since|persistent|unchanged|increased|decreased)\b", re.I)
SITE = re.compile(r"\b(?:scapula|humeral head|femoral neck|rib|pelvis|iliac|acetabulum|sacrum|vertebr\w*|"
                  r"axial skeleton|appendicular skeleton|femur|sternum|clavicle)\b", re.I)
PROMPT = "Generate Findings and Impression for the bone findings supported by this CT examination."


def text_pin(report):
    return hashlib.sha256(report.encode()).hexdigest()


def deps(text):
    return bool(COMPARISON.search(text) or FUNCTIONAL_IMAGING.search(text) or DEPENDENCY.search(text))


def clauses(text):
    for part in CLAUSE.split(NON_FINDINGS_SECTION.sub("", text)):
        clause = part.strip(" \t-·•")
        if clause and not INDICATION.search(clause):
            yield clause


def isolated(report):
    found = list(HEADINGS.finditer(report))
    if [x[1].lower() for x in found] not in (["findings", "impression"], ["findings", "conclusion"]):
        return None
    findings = report[found[0].end():found[1].start()].strip()
    impression = report[found[1].end():].strip()
    if findings and impression and not deps(findings + "\n" + impression):
        return findings, impression
    return None


def evidence(row):
    report = row["report"]
    require(text_pin(report) == row["report_sha256"] and row["comparison_present"] is False, "Source report or comparison gate differs")
    cohort = row["cohort"]
    if cohort == "primary_benign_vertebral_hemangioma":
        extracted, reason = ct_evidence(row)
        require(extracted is not None, reason)
        quote, impression, levels, _ = extracted
        require(not deps(quote), "Hemangioma quote depends on unprovided evidence")
        return [quote], impression, "vertebral_hemangioma", ["spine", *levels]
    if cohort == "primary_bone_tumor":
        diagnosis, source_quote = PRIMARY_CURRENT[row["study_id"]]
        candidates = [q for q in clauses(report) if source_quote in q]
        require(len(candidates) == 1, "Cannot uniquely bind primary bone finding")
        quote = candidates[0]
        if diagnosis == "chondrosarcoma":
            # Preserve the observable mass phrase, with history retained only as provenance.
            phrase = re.search(r"\ba mass lesion with chondroid calcifications expanding the bone structure is observed in the left scapula\b", quote)
            require(phrase is not None, "Cannot isolate current scapular morphology")
            return [phrase.group()], "Chondroid mass of the left scapula.", "chondroid_mass", ["scapula"]
        if diagnosis == "enchondroma":
            phrase = "enchondroma of the right humeral head"
            require(quote.casefold() == "preexisting " + phrase and phrase in quote,
                    "Humeral head finding lacks a standalone anatomic source assertion")
            return [phrase], "Enchondroma of the right humeral head.", "enchondroma", ["humeral head"]
        raise ValueError("Unsupported primary evidence profile")
    if cohort == "explicit_no_bone_metastasis":
        quotes = [q for q in clauses(report) if NEG.search(q) and not deps(q)]
        require(len(quotes) == 1 and not any(DIRECT.search(q) and not UNCERTAIN.search(q) for q in clauses(report)),
                "Missing or conflicting explicit bone-metastasis negative")
        return quotes, "No osseous metastases reported on the current CT.", "source_no_osseous_metastases", []
    require(cohort == "bone_metastasis", "Unexpected candidate stratum")
    qs = []
    require(not any(NEG.search(q) for q in clauses(report)), "Bone-metastasis statements conflict")
    for clause in clauses(report):
        if FUNCTIONAL_IMAGING.search(clause):
            continue
        match = next((m for rule in CURRENT_METASTASIS_SPANS if (m := rule.search(clause))), None)
        quote = match.group(1) if match else clause
        if DIRECT.search(quote) and EVIDENCE_SITE.search(quote) and not (UNCERTAIN.search(quote) or deps(quote)):
            qs.append(quote)
    require(qs, "No standalone current CT bone-metastasis finding")
    sites = sorted({m.group().lower() for q in qs for m in SITE.finditer(q)})
    return list(dict.fromkeys(qs)), "Osseous metastases.", "osseous_metastasis", sites


def held_ct_identities(holdout, *, metadata_only):
    manifest = read_json(holdout / "manifest.json")
    validation = read_json(holdout.with_suffix(".validation.json"))
    require(validation["status"] == "passed" and validation["manifest_sha256"] == sha(holdout / "manifest.json"),
            "Unverified CT holdout manifest")
    files = manifest["artifacts"]
    excluded_patients, held_hashes, held_studies = set(), set(), set()
    for split in ("validation", "test"):
        index_name = split + ".jsonl"
        index_path = safe(holdout, index_name)
        require(sha(index_path) == files[index_name], "CT holdout partition differs from its pin")
        for row in read_lines(index_path):
            if row["source_id"].startswith("CancerVerse:"):
                excluded_patients.add(row["patient_id"].split(":", 1)[1])
                held_studies.add(row["exam_id"])
                for name in row["images"]:
                    path = Path(name)
                    checksum = files.get(name)
                    require(not path.is_absolute() and ".." not in path.parts and path.parts[:1] == ("volumes",)
                            and isinstance(checksum, str) and re.fullmatch("[0-9a-f]{64}", checksum),
                            "Missing or invalid CT holdout volume pin")
                    if not metadata_only:
                        require(sha(safe(holdout, name)) == checksum, "CT holdout volume differs from its pin")
                    held_hashes.add(checksum)
    return excluded_patients, held_hashes, held_studies


def source_pool(candidates, holdout, *, metadata_only=False):
    kept, parents = [], {}
    excluded_patients, held_hashes, held_studies = held_ct_identities(holdout, metadata_only=metadata_only)
    for asset in ASSETS:
        root = candidates / asset
        manifest = read_json(root / "manifest.json")
        receipt = read_json(root.with_suffix(".validation.json"))
        require(receipt["status"] == "passed" and receipt["manifest_sha256"] == sha(root / "manifest.json")
                and manifest["revision"] == REV and manifest["license"] == LICENSE, "Immutable source package changed")
        parents[asset] = receipt["manifest_sha256"]
        for name, checksum in manifest["jsonl_sha256"].items():
            path = safe(root, name)
            require(sha(path) == checksum, "Source report ledger differs from pin")
            for row in read_lines(path):
                patient = row["source_patient_group"]
                if name.endswith("-train.jsonl"):
                    require(split_for(patient) == "train", "Candidate moved from frozen partition")
                    kept.append((asset, root, row))
                else:
                    excluded_patients.add(patient)
                    held_studies.add(row["study_id"])
    require(len(kept) == 120, "Known CT source candidate census differs")
    return kept, excluded_patients, held_hashes, held_studies, parents


def negative_candidates(metadata, existing, held_patients, held_studies):
    require(sha(metadata) == META_SHA, "Frozen source index changed")
    groups = indexed_exams(metadata)
    known = held_patients | {r["source_patient_group"] for _, _, r in existing}
    identities = defaultdict(set)
    for entries in groups.values():
        for r in entries:
            identities[date_normalized_report(r["report"])].add(r[PATIENT])
    found = []
    for study, entries in groups.items():
        patients, reports = {r[PATIENT] for r in entries}, {r["report"] for r in entries}
        if len(patients) != 1 or len(reports) != 1 or study in held_studies:
            continue
        patient, report = entries[0][PATIENT], entries[0]["report"]
        if not patient or patient in known or split_for(patient) != "train" or not NEG.search(report) or deps(report):
            continue
        if len(identities[date_normalized_report(report)]) != 1:
            continue
        row = {"study_id": study, "source_patient_group": patient, "report": report, "report_sha256": text_pin(report),
               "comparison_present": False, "cohort": "explicit_no_bone_metastasis",
               "source_volumes": [{"id": r[IMAGE], "phase": r.get("phase") or r.get("Phase")} for r in sorted(entries, key=lambda r: r[IMAGE])]}
        try:
            evidence(row)
        except ValueError:
            continue
        found.append(row)
    found.sort(key=lambda row: digest([VERSION, row["study_id"]]))
    kept = []
    for row in found:
        if row["source_patient_group"] not in known:
            known.add(row["source_patient_group"])
            kept.append(row)
    return kept[:20], len(kept)


def download_negatives(run, proposed, held_hashes, *, direct_http=False):
    work = run / "negative-source"
    (work / "studies").mkdir(parents=True, exist_ok=True, mode=0o700)
    (work / "partial").mkdir(exist_ok=True, mode=0o700)
    if not proposed:
        return [], []
    failed = []
    checkpoint_path = run / "negative-selection.json"
    binding = digest(proposed)
    saved = read_json(checkpoint_path) if checkpoint_path.is_file() else None
    try:
        if saved is not None and "candidate_binding" in saved:
            require(saved["candidate_binding"] == binding, "Frozen control selection changed")
            pins = saved["objects"]
        else:
            pins = preflight({v["id"] for row in proposed for v in row["source_volumes"]})
    except Exception as exc:
        return [], [{"reason": "negative_source_index_unavailable", "detail": type(exc).__name__, "count": len(proposed)}]
    ready, consumed, hashes = [], 0, set(held_hashes)
    for row in proposed:
        objects = [pins[v["id"]] for v in row["source_volumes"]]
        used = {o["source_sha256"] for o in objects}
        size = sum(o["bytes"] for o in objects)
        if consumed + size > 3_900_000_000 or used & hashes or len(used) != len(objects):
            failed.append({"study_id": row["study_id"], "reason": "download_budget_or_exact_duplicate"})
            continue
        consumed += size
        hashes.update(used)
        ready.append(row)
    frozen = {"ordered_exams": [r["study_id"] for r in ready], "objects": pins, "max_selected_bytes": consumed}
    if saved is not None:
        require(saved == (frozen | ({"candidate_binding": binding} if "candidate_binding" in saved else {})),
                "Frozen control acquisition selection changed")
    frozen["candidate_binding"] = binding
    if saved != frozen:
        write_json(checkpoint_path, frozen)
    ledger = TransferLedger(run / "network", frozen, max_requests=80, max_bytes=3_900_000_000)
    print(f"Negative queue {len(ready)} patients; {consumed} source bytes", flush=True)
    def one(row):
        try:
            acquire_exam(work, work, row, pins, not direct_http, ledger=ledger)
        except Exception as exc:
            return None, {"study_id": row["study_id"], "reason": "negative_source_download_failed", "detail": type(exc).__name__}
        paths = [f"studies/{row['study_id']}/{v['id']}.nii.gz" for v in row["source_volumes"]]
        print(f"Negative paired {row['study_id']}", flush=True)
        return (NEW, work, row | {"images": paths}), None
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, ready))
    write_json(run / "acquisition.json", ledger.stats)
    return [r for r, _ in results if r], failed + [e for _, e in results if e]


def phase_order(row, receipt):
    original = row["source_volumes"]
    volume_ids = [Path(p).name.removesuffix(".nii.gz") for p in row["images"]]
    require(volume_ids == [v["id"] for v in original]
            and [receipt["volumes"][v]["phase"] for v in volume_ids] == [v["phase"] for v in original],
            "Source CT phase order or label differs")
    return volume_ids


def duplicate_reasons(groups):
    reasons = defaultdict(set)
    for (kind, _key), studies in groups.items():
        if len(studies) > 1:
            for study in studies:
                reasons[study].add(kind)
    return {study: sorted(kinds) for study, kinds in reasons.items()}


def cached_pair(stage, cache, source_root, asset, row):
    parent = safe(source_root, str(Path(row["images"][0]).parent / "receipt.json"))
    accession = row["study_id"]
    directory = cache / asset / accession
    stage_dir = stage / "volumes" / asset / accession
    binding = {"version": "ct-pairing-v1", "exam": accession, "receipt": sha(parent), "order": row["images"],
               "source_report": row["report_sha256"]}
    pin = directory / "checkpoint.json"
    if checkpoint(stage, pin, binding):
        record = read_json(directory / "pairing.json")
        original = read_json(parent)
        expected = []
        for key in phase_order(row, original):
            source = original["volumes"][key]
            expected.append({"path": (stage_dir / (key + ".nii.gz")).relative_to(stage).as_posix(),
                             "modality": "CT", "phase": source.get("phase"), "sha256": source["source_sha256"],
                             "geometry": source["geometry"]})
        receipt = (stage_dir / "receipt.json").relative_to(stage).as_posix()
        expected_files = {v["path"]: v["sha256"] for v in expected} | {receipt: binding["receipt"]}
        require(record == {"volumes": expected, "source_receipt": receipt} and read_json(pin)["files"] == expected_files,
                "CT pairing cache values differ from the source receipt")
        return record["volumes"], record["source_receipt"]
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    volumes, receipt = bind_files(stage, asset, row, source_root, set())
    write_json(directory / "pairing.json", {"volumes": volumes, "source_receipt": receipt})
    checkpoint(stage, pin, binding, [receipt, *(v["path"] for v in volumes)])
    return volumes, receipt


def screen(candidates, denied_patients, denied_studies, denied_hashes):
    eligible, rejected = [], []
    found = defaultdict(list)
    for asset, root, row in candidates:
        accession, patient = row["study_id"], row["source_patient_group"]
        try:
            require(patient not in denied_patients and accession not in denied_studies and split_for(patient) == "train", "Held-out patient or study")
            quotes, impression, kind, sites = evidence(row)
            require(all(q in row["report"] for q in quotes), "Target quote is not in the published report")
            receipt = read_json(safe(root, str(Path(row["images"][0]).parent / "receipt.json")))
            hashes = [receipt["volumes"][v]["source_sha256"] for v in phase_order(row, receipt)]
            require(not set(hashes) & denied_hashes and len(set(hashes)) == len(hashes), "Held-out or duplicate CT bytes")
            for key in (("patient", patient), ("study", accession), ("report", date_normalized_report(row["report"])),
                        *(("ct", checksum) for checksum in hashes)):
                found[key].append(accession)
            result = (asset, root, row, quotes, impression, kind, sites)
            eligible.append(result)
        except (ValueError, OSError, KeyError) as exc:
            rejected.append({"study_id": accession, "cohort": row["cohort"], "reason": str(exc)})
    duplicates = duplicate_reasons(found)
    accepted = []
    for entry in eligible:
        row = entry[2]
        if hits := duplicates.get(row["study_id"]):
            rejected.append({"study_id": row["study_id"], "cohort": row["cohort"], "identity_matches": hits,
                             "reason": "normalized_report_only_needs_identity_review" if hits == ["report"] else "source_identity_collision"})
        else:
            accepted.append(entry)
    return accepted, rejected


def materialize(stage, candidates, denied_patients, denied_studies, denied_hashes, *, cache=None):
    selected, rejects = screen(candidates, denied_patients, denied_studies, denied_hashes)
    reports, labels, clinical = [], [], []
    for asset, root, row, quotes, impression, kind, sites in selected:
        accession, patient = row["study_id"], row["source_patient_group"]
        try:
            volumes, receipt = (cached_pair(stage, cache, root, asset, row) if cache else bind_files(stage, asset, row, root, set()))
        except (ValueError, OSError, KeyError) as exc:
            if cache and (cache / asset / accession / "checkpoint.json").is_file():
                raise ValueError(f"Previously validated CT pairing no longer matches: {accession}") from exc
            rejects.append({"study_id": accession, "cohort": row["cohort"], "reason": str(exc)})
            quarantine_path = stage / "volumes" / asset / accession
            if quarantine_path.is_dir():
                shutil.rmtree(quarantine_path)
            continue
        report = row["report"]
        headings = isolated(report)
        # Full report sections are retained only for complete, single-exam, dependency-free reports.
        findings = " ".join(q[0].upper() + q[1:].rstrip(".") + "." for q in quotes)
        prompt = PROMPT
        if headings:
            findings, impression = headings
            prompt = "Generate the Findings and Impression of this CT examination."
        identity = {"source_id": "CancerVerse:" + accession, "patient_id": "CancerVerse:" + patient,
                    "exam_id": accession, "split": "train", "modalities": ["CT"] * len(volumes),
                    "task_scope": row["cohort"], "report_scope": "publisher_report_sections" if headings else "current_exam_bone_findings"}
        reports.append(identity | {"images": [v["path"] for v in volumes], "instruction": prompt,
                        "findings": findings, "impression": impression, "report": f"Findings: {findings}\nImpression: {impression}",
                        "report_source": "publisher_released_deidentified_report", "report_language": "en"})
        labels.append(identity | {"visible_finding": kind, "source_diagnosis": row.get("source_diagnosis"), "sites": sites,
                                  "source_asset": asset, "source_license": LICENSE, "source_receipt": receipt, "volumes": volumes,
                                  "lesion_mask": None, "patient_laterality": None})
        clinical.append(identity | {"publisher_report": report, "report_sha256": text_pin(report), "supported_quotes": quotes})
    require(reports, "No usable CT pairing")
    return reports, labels, clinical, rejects


def build(run, datasets, metadata, publish, *, direct_http=False, plan_only=False, preflight_receipt=None):
    holdout = datasets / "benchmarks/bone-rrg-3d-holdout-v2"
    known, denied_patients, denied_hashes, denied_studies, parents = source_pool(
        datasets / "bone_tumor/candidates", holdout, metadata_only=plan_only)
    history = index(datasets, Path(__file__).resolve().parents[1] / "runs", excluding=publish)
    denied_patients.update(key.split(":", 1)[1] for key in history["usage"]
                           if key.startswith("CancerVerse:") and not permitted(key, "train", history))
    denied_hashes.update(excluded_images(history, "train"))
    denied_studies.update(key.split(":", 1)[1] for key, usages in history["exam_uses"].items()
                          if key.startswith("CancerVerse:") and not eligible_role(usages, "train"))
    proposed, controls = negative_candidates(metadata, known, denied_patients, denied_studies)
    screened, exclusions = screen(known, denied_patients, denied_studies, denied_hashes)
    by_label = Counter(r[2].get("source_diagnosis") or r[5] for r in screened)
    ready = {"status": "planned", "existing_candidates": len(known), "existing_eligible": len(screened),
             "existing_eligible_by_source_label": dict(by_label),
             "identified_source_patients": len({r[2]["source_patient_group"] for r in screened}),
             "eligible_sites": dict(Counter(site for r in screened for site in r[6])),
             "candidate_reference_type": "publisher_released_deidentified_report",
             "controls_found": controls, "controls_frozen_for_download": len(proposed),
             "exclusion_counts": dict(Counter(r["reason"] for r in exclusions))}
    write_json(run / "source-preflight.json", ready)
    (run / "identity-review.jsonl").write_text(jsonl([r for r in exclusions if "identity_matches" in r]), encoding="utf-8")
    if plan_only:
        print(ready, flush=True)
        return
    limited = any(not (run / "negative-source/studies" / row["study_id"] / "receipt.json").is_file() for row in proposed)
    if limited or preflight_receipt:
        require(preflight_receipt is not None, "Provide the native CT preflight receipt before new CT downloads")
        checked = read_json(preflight_receipt)
        actual_ids = {row["study_id"] for _, _, row in known}
        require(checked["status"] == "passed" and checked["version"] == VOLUME_PREFLIGHT
                and checked["phase_mask_verified"] and checked["answer_boundary_verified"]
                and len(checked["exams"]) >= 2 and all(e["exam_id"] in actual_ids for e in checked["exams"]),
                "CT preprocessing receipt is incompatible with the current source")
    local_hashes = {sha(safe(root, path)) for _, root, row in known for path in row["images"]}
    new, failures = download_negatives(run, proposed, denied_hashes | local_hashes, direct_http=direct_http)
    stage = run / "release-stage"
    stage.mkdir(mode=0o700, exist_ok=True)
    # Bind independently from report formatting so a failed export reuses intact CT copies.
    source_binding = {"studies": [row["study_id"] for _, _, row in known] + [row["study_id"] for row in proposed],
                      "metadata": sha(metadata), "parents": parents, "held_patients": sorted(denied_patients)}
    frozen = run / "release-inputs.json"
    if frozen.exists():
        require(read_json(frozen) == source_binding, "CT release inputs changed after pairing")
    else:
        write_json(frozen, source_binding)
    reports, labels, originals, rejects = materialize(stage, known + new, denied_patients, denied_studies, denied_hashes,
                                                      cache=run / "pairing")
    for path in (stage / "volumes").glob("*/*"):
        if path.name not in {row["exam_id"] for row in reports}:
            shutil.rmtree(path)
    for name, data in (("train", reports), ("labels", labels), ("clinical_evidence", originals), ("quarantine", rejects + failures)):
        path = stage / f"{name}.jsonl"
        payload = jsonl(data)
        path.write_text(payload, encoding="utf-8")
        require(jsonl(read_lines(path)) == payload, "CT export replay changed")
    for row, label, source in zip(reports, labels, originals, strict=True):
        require(row["exam_id"] == label["exam_id"] == source["exam_id"] and row["images"] == [v["path"] for v in label["volumes"]]
                and all(sha(safe(stage, v["path"])) == v["sha256"] for v in label["volumes"])
                and text_pin(source["publisher_report"]) == source["report_sha256"]
                and all(q in source["publisher_report"] for q in source["supported_quotes"]), "CT pairing replay failed")
    summary = {"version": VERSION, "status": "partial" if rejects or failures or len(new) < 20 else "complete",
               "original_candidate_exams": len(known), "new_control_candidate_patients": controls,
               "source_patients": len({r["patient_id"] for r in reports}), "splits": {"train": len(reports), "validation": 0, "test": 0},
               "cohorts": dict(Counter(r["task_scope"] for r in reports)), "subtypes": dict(Counter(r["source_diagnosis"] or r["visible_finding"] for r in labels)),
               "sites": dict(Counter(site for r in labels for site in r["sites"])), "report_scopes": dict(Counter(r["report_scope"] for r in reports)),
               "volume_files": sum(len(r["images"]) for r in reports), "heldout_patient_overlap": 0,
               "native_volume_pairing_verified": True, "volumetric_framework_preprocessing_verified": False,
               "training_ready": False, "training_started": False, "independent_medical_validation": False,
               "identity_review_cases": sum(r["reason"] == "normalized_report_only_needs_identity_review" for r in rejects),
               "quarantine_reasons": dict(Counter(r["reason"] for r in rejects + failures))}
    (stage / "DATA_CARD.md").write_text(f"""# Bone RRG conventional CT research training data

This local noncommercial package contains {len(reports)} same-exam CancerVerse CT/report pairs. The publisher's released text is retained with its SHA256 and source accession. Findings and Impression either use the publisher's sections or are constrained to traceable current CT bone evidence. The publisher's source report is a de-identified release whose original institutional language has not been verified.

Counts by source cohort are `{summary['cohorts']}`. One row and one exam are retained per source patient. Patient IDs and source CT hashes were screened against the frozen CancerVerse holdout. The three-dimensional files and exact phase ordering were checked against their receipt. The current two-dimensional project processor has no verified native volumetric training path.

Use is limited to local noncommercial research. The package retains attribution to BodyMaps and source licensing CC BY-NC-ND 4.0.

[CancerVerse release]({SOURCE}) · [License](https://creativecommons.org/licenses/by-nc-nd/4.0/)
""", encoding="utf-8")
    write_json(stage / "summary.json", summary)
    write_json(stage / "manifest.json", {"version": VERSION, "source": SOURCE, "revision": REV, "license": LICENSE,
                "parents": parents, "frozen_holdout_sha256": sha(holdout / "manifest.json"), "summary": summary,
                "files": {f.relative_to(stage).as_posix(): sha(f) for f in sorted(stage.rglob("*")) if f.is_file()}})
    manifest = sha(stage / "manifest.json")
    _publish(stage, publish)
    write_json(publish.with_suffix(".validation.json"), summary | {"manifest_sha256": manifest})
    if publish.parent == datasets / "bone_tumor/releases":
        register_release(datasets, publish, asset_id=publish.name.replace("-", "_"),
                         purpose="conventional_ct_bone_findings_report_training_local_research", license_name=LICENSE)
    print(summary, flush=True)


def verify(publish, datasets, metadata, *, run_root=None):
    manifest = read_json(publish / "manifest.json")
    validation = read_json(publish.with_suffix(".validation.json"))
    require(manifest["version"] == VERSION and sha(publish / "manifest.json") == validation["manifest_sha256"],
            "Published CT manifest changed")
    files = {p.relative_to(publish).as_posix(): p for p in publish.rglob("*") if p.is_file() and p.name != "manifest.json"}
    require(files.keys() == manifest["files"].keys() and all(not p.is_symlink() and sha(p) == manifest["files"][k]
                                                            for k, p in files.items()), "CT release artifacts changed")
    holdout = datasets / "benchmarks/bone-rrg-3d-holdout-v2"
    known, deny, denied_hashes, held_studies, parents = source_pool(datasets / "bone_tumor/candidates", holdout)
    require(parents == manifest["parents"] and sha(holdout / "manifest.json") == manifest["frozen_holdout_sha256"],
            "Parent or holdout pin changed")
    runs = Path(__file__).resolve().parents[1] / "runs" if run_root is None else Path(run_root)
    history = index(datasets, runs, excluding=publish)
    deny.update(key.split(":", 1)[1] for key in history["usage"]
                if key.startswith("CancerVerse:") and not permitted(key, "train", history))
    denied_hashes.update(excluded_images(history, "train"))
    held_studies.update(key.split(":", 1)[1] for key, usages in history["exam_uses"].items()
                        if key.startswith("CancerVerse:") and not eligible_role(usages, "train"))
    controls, _ = negative_candidates(metadata, known, deny, held_studies)
    sources = {row["study_id"]: row for row in [r for _, _, r in known] + controls}
    reports = read_lines(publish / "train.jsonl")
    require(len(reports) == validation["splits"]["train"] == len({r["patient_id"] for r in reports}), "CT train cohort census differs")
    for row, label, clinical in zip(reports, read_lines(publish / "labels.jsonl"),
                                    read_lines(publish / "clinical_evidence.jsonl"), strict=True):
        exam = row["exam_id"]
        require(exam in sources, f"CT exam {exam} missing from replayed candidate pool (history index may have drifted)")
        source = sources[exam]
        require(label["exam_id"] == clinical["exam_id"] == exam and exam not in held_studies
                and source["source_patient_group"] not in deny and row["patient_id"] == "CancerVerse:" + source["source_patient_group"],
                "Report, original or held-out patient mismatch")
        quotes, impression, _, _ = evidence(source)
        expected = (" ".join(q[0].upper() + q[1:].rstrip(".") + "." for q in quotes), impression)
        sections = isolated(source["report"])
        require(clinical["publisher_report"] == source["report"] and clinical["report_sha256"] == source["report_sha256"]
                and clinical["supported_quotes"] == quotes and (row["findings"], row["impression"]) == (sections or expected),
                "Published Findings, Impression or source report did not replay")
        receipt = read_json(safe(publish, label["source_receipt"]))
        volumes = label.get("volumes")
        require(isinstance(volumes, list) and all(isinstance(v, dict) for v in volumes),
                "Wrong CT phase, exam or image binding")
        require(row["images"] == [v.get("path") for v in volumes]
                and [v.get("phase") for v in volumes] == [v["phase"] for v in source["source_volumes"]]
                and receipt["study_id"] == exam,
                "Wrong CT phase, exam or image binding")
        denied_lower = {h.strip().lower() for h in denied_hashes if isinstance(h, str) and h.strip()}
        publish_root = publish.resolve(strict=True)
        for v in volumes:
            require(isinstance(v.get("sha256"), str),
                    "Wrong CT phase, exam or image binding: missing image hash")
            vol_sha = v["sha256"].strip().lower()
            require(re.fullmatch(r"[0-9a-f]{64}", vol_sha) is not None,
                    "Wrong CT phase, exam or image binding: invalid image hash")
            require(vol_sha not in denied_lower,
                    "Wrong CT phase, exam or image binding: denied image hash")
            require(isinstance(v.get("path"), str) and v["path"].strip(),
                    "Wrong CT phase, exam or image binding: missing volume path")
            try:
                vol_file = safe(publish_root, v["path"])
            except FileNotFoundError as exc:
                raise ValueError("Wrong CT phase, exam or image binding: missing volume file") from exc
            vol_rel = vol_file.relative_to(publish_root).as_posix()
            pinned_sha = manifest["files"].get(vol_rel)
            require(isinstance(pinned_sha, str) and re.fullmatch(r"[0-9a-f]{64}", pinned_sha.strip().lower()) is not None,
                    "Wrong CT phase, exam or image binding: missing volume manifest pin")
            pinned_lower = pinned_sha.strip().lower()
            require(not vol_file.is_symlink() and pinned_lower == vol_sha,
                    "Wrong CT phase, exam or image binding: volume hash mismatch")
            require(pinned_lower not in denied_lower,
                    "Wrong CT phase, exam or image binding: denied image hash")
        phase_order(source | {"images": row["images"]}, receipt)
    return {"status": "passed", "ct_exams_replayed": len(reports), "heldout_overlap": 0,
            "manifest_sha256": validation["manifest_sha256"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--datasets", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--publish", type=Path, required=True)
    p.add_argument("--direct-http", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--plan-only", action="store_true", help="Screen source yield and identities without downloading image volumes")
    p.add_argument("--preflight-receipt", type=Path)
    a = p.parse_args()
    if a.verify:
        print(verify(a.publish.resolve(), a.datasets.resolve(), a.metadata.resolve()), flush=True)
        return
    require(a.plan_only or not a.publish.exists(), "Choose a new immutable training version")
    with RunLock(a.run):
        build(a.run.resolve(), a.datasets.resolve(), a.metadata.resolve(), a.publish.resolve(), direct_http=a.direct_http,
              plan_only=a.plan_only, preflight_receipt=a.preflight_receipt)


if __name__ == "__main__":
    main()
