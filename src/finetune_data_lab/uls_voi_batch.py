"""Fixed ULS source-supervised preprocessing candidates, never training approval."""
from __future__ import annotations

from collections import Counter, defaultdict
import base64
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import tempfile
import zipfile
import zlib

import numpy as np

from . import quality, uls_voi_trial as trial
from .models import EvidenceRecord, ImageRef

VERSION = "uls-fixed10-source-supervised-voi-candidates-1"
SPLIT = "train_candidate_only"
QUESTION = trial.QUESTION
INPUT_PINS = {
    "candidates": "737554b90cd33642dee3970c166f891ef794439eafb5e15947425eb4a67f7671",
    "official_split": "4d781d5c1f5fae991295b41f5d4cc2d3a27cbd781071fae97f17ee0a6d135c0a",
    "benchmark": "34be87bd3c586105f28603b1fc6ce6b7fabe944156d6128cff9520969136e9a6",
}
ACQUISITION_CONTRACT_SHA256 = "6ff5ae594a529ff621050b7b35dc9cd118223f82fbb8c65987ba68fa144b4f7c"
ACQUISITION_IMPL_SHA256 = "805a734fa9cbf31434a2e886fa23453ba4b291debba25003936ac6e46655f802"
ADAPTER_CONTRACT_SHA256 = "3bd5bd39774ddad61272bf2e4686249aaba19a06957fc4a66b35b7a11e48f941"
ADAPTER_IMPL_SHA256 = "c97a5e2a258064a5f127f1bf55718325db7a64900526125f5136c75f5b76cacc"
DEVELOPMENT_ROOT = Path(__file__).resolve().parents[3] / "datasets/benchmarks/uls-bone-voi-original-probe-v1"
DEVELOPMENT_PINS = {
    "manifest.json": "3d3e3592bb27aa480a113b60217f97a60e0ba970b4d825b07a0a518d103b7e3e",
    "ct-original.nii.gz": "b22451387e9c85dab114ba4364278b825136d4ae809561a185a57ba34eda7a56",
    "source-metadata/uls-license.txt": "9d42e8bf72619767ff7534116151204a976a4894a5082ed45db977e63360e215",
}
COUNT = 10
ACQUIRED = "original_pair_acquired_integrity_checked_geometry_pending"
_ID = re.compile(r"^(bone_\d{5})_lesion_\d+$")


class BatchError(ValueError):
    """A fixed input, provenance, stage or candidate artifact differs."""


def _require(ok, message):
    if not ok:
        raise BatchError(message)


def _hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(1 << 20): h.update(data)
    return h.hexdigest()


def _prefix(value):
    match = _ID.fullmatch(value) if isinstance(value, str) else None
    _require(match is not None, "Invalid source lesion identifier")
    return match[1]


def _dependencies():
    root = Path(__file__).parent
    return {n: _hash(root / n) for n in ("uls_voi_trial.py", "quality.py", "models.py",
        "benchmark_documents.py", "benchmark_raw_images.py", "grayscale16.py")}


def contract():
    return {"version": VERSION, "implementation_sha256": _hash(Path(__file__)),
        "dependency_sha256": _dependencies(), "parent_voxel_recipe": trial.contract(),
        "input_sha256": dict(INPUT_PINS), "acquisition_contract_sha256": ACQUISITION_CONTRACT_SHA256,
        "acquisition_implementation_sha256": ACQUISITION_IMPL_SHA256,
        "optional_label_overlay_contract_sha256": ADAPTER_CONTRACT_SHA256,
        "optional_label_overlay_implementation_sha256": ADAPTER_IMPL_SHA256,
        "development_source_sha256": dict(DEVELOPMENT_PINS), "fixed_source_prefix_count": COUNT,
        "purpose": "source_supervised_preprocessing_candidates", "split": SPLIT, "intended_split": "train",
        "prefix_policy": "full official test prefixes plus all bone_00002 suffixes excluded before derivation; one frozen candidate per prefix, no replacement",
        "alias_policy": "whole CT raw bytes and canonical finite scaled float64 native voxel values, normalized zero, shape included; any within-batch voxel duplicate group entirely rejected",
        "PNG_policy": "actual quality.exclude_benchmark_groups with pinned v8, distinct from prefix/native-volume gates",
        "portable_provenance": "recompute CT original gzip size/central CRC and label ZIP canonical Git blob SHA1/ZIP CRC to mask bytes; pinned network receipt metadata, no HTTP payload cache requirement",
        "source_label_status": "original source reference, not independently medically validated",
        "source_license": "CC BY-NC-SA4.0", "source_use_eligibility": "undetermined",
        "training_eligible": False, "production_eligible": False, "qualified_training_rows": 0,
        "clinical_truth_verified": False, "visual_answerability_independently_verified": False,
        "metric_geometry_verified": False, "clinical_HU_calibration_verified": False,
        "question": QUESTION, "model_calls": 0, "training_started": False}


def _voxel_hash(values):
    canonical = np.array(values, dtype="<f8", order="C", copy=True)
    canonical[canonical == 0] = 0.
    return trial._sha(b"scaled-native-voxels-f64-C-1\0" + trial._encoded(list(values.shape)) + canonical.tobytes(order="C"))


def _development():
    root = trial._root(DEVELOPMENT_ROOT)
    before = trial._snapshot(root)
    for name, digest in DEVELOPMENT_PINS.items():
        _require(_hash(trial._file(root, name)) == digest, "Development reference fingerprint differs: " + name)
    values, _ = trial._load_nifti(trial._file(root, "ct-original.nii.gz"))
    alias = _voxel_hash(values)
    license_raw = trial._file(root, "source-metadata/uls-license.txt").read_bytes()
    _require(trial._snapshot(root) == before, "Development reference changed")
    return root, before, alias, license_raw


def _inputs(acquisition_root, candidates_path, official_split_path, benchmark_manifest):
    root = trial._root(acquisition_root)
    paths = {key: trial._path(path) for key, path in zip(
        ("candidates", "official_split", "benchmark"), (candidates_path, official_split_path, benchmark_manifest), strict=True)}
    for key, path in paths.items():
        _require(path.is_file() and _hash(path) == INPUT_PINS[key], "Frozen input fingerprint differs: " + key)
    before = trial._snapshot(root)
    _require(_hash(trial._file(root, "contract.json")) == ACQUISITION_CONTRACT_SHA256
             and _hash(trial._file(root, "acquire.py")) == ACQUISITION_IMPL_SHA256, "Acquisition contract/implementation fingerprint differs")
    candidates = trial._json(paths["candidates"])["candidates"]
    _require(len(candidates) == COUNT and [x["rank"] for x in candidates] == list(range(1, COUNT+1)), "Fixed candidate count/order differs")
    _require(len({x["source_lesion_id"] for x in candidates}) == COUNT, "Duplicate frozen candidate identifiers")
    c = trial._json(root / "contract.json"); summary = trial._json(trial._file(root, "pairs.json"))
    _require(c.get("candidate_report_sha256") == INPUT_PINS["candidates"] and c.get("fixed_candidates") == candidates
             and c.get("source_license") == "CC BY-NC-SA4.0" and c.get("source_use_eligibility_determined") is False,
             "Acquisition frozen source plan differs")
    _require(summary.get("contract_sha256") == ACQUISITION_CONTRACT_SHA256
             and summary.get("implementation_sha256") == ACQUISITION_IMPL_SHA256
             and summary.get("purpose") == "development_only_original_source_pairs"
             and summary.get("status") in {"collection_complete", "partial_collection"}
             and summary.get("qualified_training_rows") == 0 and summary.get("models") == 0
             and summary.get("training_started") is False, "Acquisition is not a frozen terminal zero-training collection")
    pairs = summary.get("pairs")
    _require(isinstance(pairs, list) and len(pairs) == COUNT
             and [x["source_lesion_id"] for x in pairs] == [x["source_lesion_id"] for x in candidates]
             and all(x.get("status") in {ACQUIRED, "partial_or_unavailable"} for x in pairs), "Terminal acquisition pair coverage differs")
    ledger = trial._json(trial._file(root, "http-ledger.json"))
    _require(ledger.get("contract_sha256") == ACQUISITION_CONTRACT_SHA256
             and ledger.get("implementation_sha256") == ACQUISITION_IMPL_SHA256, "HTTP ledger binding differs")
    adapter_ledger = None
    if (root / "resolved-pairs.json").exists():
        overlay = trial._json(trial._file(root, "resolved-pairs.json"))
        adapter = trial._json(trial._file(root, "additional-label-adapter.json"))
        adapter_ledger = trial._json(trial._file(root, "label-continuation/http-ledger.json"))
        _require(_hash(root / "additional-label-adapter.json") == ADAPTER_CONTRACT_SHA256
                 and overlay.get("base_pairs_sha256") == _hash(root / "pairs.json")
                 and overlay.get("base_contract_sha256") == ACQUISITION_CONTRACT_SHA256
                 and overlay.get("adapter_contract_sha256") == ADAPTER_CONTRACT_SHA256
                 and overlay.get("adapter_implementation_sha256") == _hash(trial._file(root,"label-continuation/recover.py"))
                 and overlay.get("adapter_implementation_sha256") == ADAPTER_IMPL_SHA256
                 and overlay.get("adapter_ledger_sha256") == _hash(root/"label-continuation/http-ledger.json"), "Label overlay fingerprint/lineage differs")
        _require(adapter.get("base_pairs_sha256")==_hash(root/"pairs.json")
                 and adapter.get("base_HTTP_ledger_sha256")==_hash(root/"http-ledger.json"),"Overlay base source snapshot differs")
        resolved = overlay.get("pairs")
        _require(isinstance(resolved,list) and len(resolved)==COUNT and overlay.get("status")=="resolved_partial_collection"
                 and overlay.get("contract_sha256")==ACQUISITION_CONTRACT_SHA256
                 and overlay.get("implementation_sha256")==ACQUISITION_IMPL_SHA256
                 and overlay.get("qualified_training_rows")==0 and overlay.get("training_started") is False,
                 "Resolved pair coverage/purpose differs")
        for candidate, base, new in zip(candidates,pairs,resolved,strict=True):
            if base == new: continue
            sid = candidate["source_lesion_id"]
            prior = [r for r in ledger["attempts"] if r.get("candidate_id")==sid and r.get("stage")=="mask-original-Gitblob"]
            _require(base["status"]=="partial_or_unavailable" and prior
                     and all(r.get("status")=="known_error_no_retry" and r.get("http_status")==403
                             and r.get("unknown_reserved_body_bytes",0)==0 for r in prior), "Overlay cannot repurchase unknown or non403 source failure")
            for key in ("source_lesion_id","source_filename_prefix","official_split","ct_path","ct_sha256"):
                _require(base.get(key)==new.get(key), "Overlay changed frozen CT/source identity")
            if new.get("status")=="partial_or_unavailable":
                _require(all(new.get(k)==v for k,v in base.items())
                         and set(new)-set(base)<={"adapter_status","adapter_reason"},"Failed overlay changed original source outcome")
                continue
            _require(new.get("base_status")==base["status"] and new.get("resolution")=="official_raw_identical_Gitblob_after_known_API403"
                     and new.get("status")==ACQUIRED, "Overlay resolution policy differs")
        pairs = resolved
        _require(adapter_ledger.get("contract_sha256")==ADAPTER_CONTRACT_SHA256, "Adapter ledger contract differs")
        summary = summary | {"overlay_lineage":{"base_pairs_sha256":overlay["base_pairs_sha256"],"adapter_contract_sha256":ADAPTER_CONTRACT_SHA256},
                             "usage":overlay["usage"]}
    official = trial._json(paths["official_split"])
    _require(set(official) == {"train", "test"} and all(isinstance(official[s], list) and all(isinstance(x, str) for x in official[s])
             and len(official[s]) == len(set(official[s])) for s in official), "Invalid complete official split")
    _require(not set(official["train"]) & set(official["test"]), "Official split identities overlap")
    test_prefixes = {_prefix(x) for x in official["test"] if _ID.fullmatch(x)}
    benchmark = trial._json(paths["benchmark"])
    return root, paths, before, candidates, pairs, ledger, adapter_ledger, official, test_prefixes, benchmark, summary


def _attempt(root, ledger, index, source_id, stage):
    matches = [r for r in ledger["attempts"] if r.get("index") == index]
    _require(len(matches) == 1, "Missing/duplicate acquisition attempt")
    r = matches[0]
    _require(r.get("candidate_id") == source_id and r.get("stage") == stage and r.get("status") == "completed",
             "Acquisition attempt source/stage/status differs")
    _require(all(isinstance(r.get(k),str) and re.fullmatch(r"[a-f0-9]{64}",r[k]) for k in ("body_sha256","trace_sha256"))
             and type(r.get("observed_body_bytes")) is int and r["observed_body_bytes"]>=0,"Invalid pinned HTTP receipt metadata")
    return r


def _range(r, candidate, start, end):
    total = candidate["source_outer_part"]["bytes"]
    headers = r["response_headers"]
    _require(r.get("http_status") == 206 and r.get("url") == candidate["source_outer_part"]["url"]
             and r.get("start") == start and r.get("end") == end
             and headers.get("content-range") == f"bytes {start}-{end}/{total}"
             and headers.get("content-encoding", "identity") == "identity" and r["observed_body_bytes"] == end-start+1,
             "Exact source Range response differs")
    _require("content-length" not in headers or int(headers["content-length"]) == end-start+1, "Source response length differs")


def _pair(root, candidate, pair, ledger, adapter_ledger, decision):
    source_id, rank = candidate["source_lesion_id"], candidate["rank"]
    base = f"pairs/{rank:02d}-{source_id}"
    recovered = pair.get("resolution") == "official_raw_identical_Gitblob_after_known_API403"
    for field, name in (("ct_path", "ct-original.nii.gz"),) + (() if recovered else (("mask_path", "mask-original.nii.gz"), ("receipt_path", "receipt.json"))):
        _require(pair.get(field) == base + "/" + name, "Pair file path does not bind frozen rank/identity")
    receipt_path = trial._file(root, pair["receipt_path"]); receipt = trial._json(receipt_path)
    _require(receipt.get("source_lesion_id") == source_id and receipt.get("source_filename_prefix") == candidate["source_filename_prefix"]
             and (receipt.get("source_contract_sha256") if recovered else receipt.get("contract_sha256")) == ACQUISITION_CONTRACT_SHA256
             and receipt.get("candidate_report_sha256") == INPUT_PINS["candidates"]
             and receipt.get("official_split") == "train" and receipt.get("status") == ACQUIRED
             and receipt.get("source_patient_id") is None and receipt.get("source_exam_id") is None
             and receipt.get("new_training_rows") == 0, "Pair receipt provenance differs")
    ct_path, mask_path = trial._file(root, pair["ct_path"]), trial._file(root, pair["mask_path"])
    _require(ct_path.stat().st_size==candidate["ct_central_metadata"]["uncompressed_bytes"]<=trial.MAX_BYTES
             and mask_path.stat().st_size<=trial.MAX_BYTES,"Original compressed file bound/size differs")
    ct_raw, mask_raw = ct_path.read_bytes(), mask_path.read_bytes()
    for kind, raw in (("ct", ct_raw), ("mask", mask_raw)):
        _require(trial._sha(raw) == pair[kind+"_sha256"] == receipt[kind]["sha256"]
                 and len(raw) == receipt[kind]["bytes"] and receipt[kind]["path"] == pair[kind+"_path"], "Original " + kind + " bytes/receipt differ")
    cc, cr = candidate["ct_central_metadata"], receipt["ct"]
    _require(cr["source_central"] == cc and cr["source_outer_part"] == candidate["source_outer_part"]
             and cr["source_crc32"] == cc["crc32"] and cr["local_fixed_header_and_filename_verified"] is True
             and len(ct_raw) == cc["uncompressed_bytes"] and f"{zlib.crc32(ct_raw)&0xffffffff:08x}" == cc["crc32"], "CT central CRC/source provenance differs")
    hr = _attempt(root, ledger, cr["header_attempt"], source_id, "CT-local-fixed-and-name")
    header_length=30+len(cc["member_name"].encode())
    _require(cc["flags"]==0 and cc["compression"]==8 and type(cr["local_extra_length"]) is int
             and 0<=cr["local_extra_length"]<=65535,"Unsupported central/local ZIP metadata")
    _range(hr, candidate, cc["local_header_outer_offset"], cc["local_header_outer_offset"]+header_length-1)
    start = cc["local_header_outer_offset"] + header_length + cr["local_extra_length"]; end = start+cc["compressed_bytes"]-1
    pr = _attempt(root, ledger, cr["payload_attempt"], source_id, "CT-exact-payload")
    _range(pr, candidate, start, end)
    _require(cr["payload_start"] == start and cr["payload_end"] == end and pr["body_sha256"] == cr["compressed_response_sha256"], "CT payload receipt differs")
    mr = receipt["mask"]
    _require(mr["source_git_blob"] == candidate["label_git_blob"] and mr["canonical_Gitblob_identity_verified"] is True, "Mask source Git blob differs")
    expected_blob = candidate["label_git_blob"]
    zip_path=mr.get("original_ZIP_path",base+"/label-original.zip")
    zip_file=trial._file(root,zip_path)
    _require(zip_file.stat().st_size==expected_blob["declared_bytes"]<=25_000_000,"Source label ZIP bound/size differs")
    blob=zip_file.read_bytes()
    if recovered:
        _require(adapter_ledger is not None and receipt.get("adapter_contract_sha256")==ADAPTER_CONTRACT_SHA256
                 and receipt.get("contract_sha256")==ADAPTER_CONTRACT_SHA256
                 and receipt.get("base_pairs_sha256")==_hash(root/"pairs.json"), "Recovered mask receipt lineage differs")
        ar = _attempt(root, adapter_ledger, mr["raw_attempt"], source_id, "mask-original-raw-identical-Gitblob")
        url="https://raw.githubusercontent.com/DIAGNijmegen/ULS23/main/"+expected_blob["repository_path"]
        _require(ar["http_status"]==200 and ar["url"]==mr["raw_url"]==url,"Official raw source differs")
    else:
        ar = _attempt(root, ledger, mr["Gitblob_attempt"], source_id, "mask-original-Gitblob")
        _require(ar["http_status"] == 200 and ar["url"] == expected_blob["api_url"], "Label API source differs")
    _require(len(blob)==expected_blob["declared_bytes"] and hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest() == expected_blob["sha1"], "Canonical source Git blob integrity differs")
    _require(trial._sha(blob) == mr["original_ZIP_sha256"], "Original label ZIP differs")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        members = z.infolist(); _require(0 < len(members) <= 4 and len({x.filename for x in members}) == len(members), "Label ZIP member coverage differs")
        files = []
        for x in members:
            p = PurePosixPath(x.filename)
            _require(not p.is_absolute() and ".." not in p.parts and "\\" not in x.filename and not x.flag_bits & 1
                     and (x.external_attr >> 16) & 0o170000 != 0o120000, "Unsafe original label ZIP member")
            if not x.is_dir():
                _require(p.name == source_id+".nii.gz" and x.file_size <= 25_000_000, "Original mask filename/size differs")
                files.append((x, z.read(x)))
        _require(len(files) == 1 and files[0][1] == mask_raw and files[0][0].filename == mr["ZIP_inner_member"]
                 and f"{files[0][0].CRC:08x}" == mr["ZIP_inner_crc32"], "ZIP does not reproduce exact source mask")
    ct, ch = trial._load_nifti(ct_path)
    decision["native_voxel_sha256"] = _voxel_hash(ct)
    mask, mh = trial._load_nifti(mask_path)
    _require(ct.shape == mask.shape and all(ch[k] == mh[k] for k in ("qform_code", "sform_code", "spatial_units_code"))
             and np.allclose(ch["affine_RAS_native"], mh["affine_RAS_native"], atol=trial.NATIVE_TOLERANCE, rtol=0), "CT/mask native grid differs")
    _require(np.isin(mask, [0., 1.]).all() and bool(mask.any()), "Empty or nonbinary source mask cannot supply reference")
    mask = mask.astype(np.uint8); areas = mask.sum(axis=(0, 1), dtype=np.int64); k = int(np.argmax(areas))
    plane, target = ct[:, :, k].T, mask[:, :, k].T; height, width = target.shape
    xs = np.flatnonzero(target.any(axis=0)); ys = np.flatnonzero(target.any(axis=1))
    box = [int(xs[0]), int(ys[0]), int(xs[-1])+1, int(ys[-1])+1]
    normalized = [(v*1000//s if i < 2 else (v*1000+s-1)//s) for i, (v, s) in enumerate(zip(box, [width,height,width,height], strict=True))]
    png = trial._png(np.floor(np.clip((plane+500.)/2000., 0, 1)*255.+.5).astype(np.uint8)); mpng = trial._png(target)
    foreground = plane[target.astype(bool)]
    reference = {"source_lesion_id": source_id, "source_filename_prefix": candidate["source_filename_prefix"],
        "source_ct_sha256": pair["ct_sha256"], "source_mask_sha256": pair["mask_sha256"], "source_receipt_sha256": _hash(receipt_path),
        "native_voxel_sha256": decision["native_voxel_sha256"], "source_k_index": k, "segmented_pixels": int(areas[k]),
        "pixel_bbox": box, "normalized_bbox": normalized, "mask_sha256": trial._sha(mpng), "mask_pixels_sha256": trial._sha(target.tobytes()),
        "geometry": {"shape_ijk": list(ct.shape), "affine_RAS_native": ch["affine_RAS_native"], "xyzt_units_raw": ch["xyzt_units_raw"],
            "spacing_native": ch["spacing_native"], "spacing_mm": None, "native_voxel_pairing_verified": True, "metric_geometry_verified": False},
        "display_receipt": {"source_numeric_interval": [-500,1500], "width": width, "height": height,
            "selected_numeric_range": [float(plane.min()),float(plane.max())], "whole_fraction_below_interval": float(np.mean(plane < -500)),
            "whole_fraction_above_interval": float(np.mean(plane > 1500)), "target_fraction_inside_interval": float(np.mean((foreground>=-500)&(foreground<=1500))),
            "crop": False, "flip": False, "rotation": False, "mask_overlay": False, "clinical_HU_calibration_verified": False},
        "all_components_retained": True, "reliable_patient_id": None, "clinical_exam_id": None,
        "original_source_reference": True, "independent_medical_label_accuracy_verified": False,
        "visual_answerability_independently_verified": False, "source_use_eligibility": "undetermined"}
    return png, mpng, reference


def _derive(acquisition_root, candidates_path, official_split_path, benchmark_manifest):
    root, paths, before, candidates, pairs, ledger, adapter_ledger, official, test_prefixes, benchmark, summary = _inputs(
        acquisition_root, candidates_path, official_split_path, benchmark_manifest)
    development, dev_before, dev_voxel, license_raw = _development()
    decisions, prepared = [], {}; duplicate_prefixes = {p for p,n in Counter(x["source_filename_prefix"] for x in candidates).items() if n > 1}
    for candidate, pair in zip(candidates, pairs, strict=True):
        sid = candidate["source_lesion_id"]; prefix = candidate["source_filename_prefix"]
        d = {"id": f"sample-{candidate['rank']:03d}", "candidate_rank": candidate["rank"], "source_lesion_id": sid,
             "source_filename_prefix": prefix, "status": "quarantined", "reasons": [], "training_eligible": False,
             "production_eligible": False, "intended_split": "train", "split": SPLIT}
        decisions.append(d)
        try:
            _require(_prefix(sid) == prefix and pair["source_filename_prefix"] == prefix, "Source prefix declaration differs")
            if prefix == "bone_00002": d["reasons"].append("development_prefix_all_suffixes")
            if prefix in test_prefixes: d["reasons"].append("official_test_prefix")
            if sid not in set(official["train"]) or candidate.get("official_split") != "train" or pair.get("official_split") != "train": d["reasons"].append("not_official_training_lesion")
            if prefix in duplicate_prefixes: d["reasons"].append("duplicate_frozen_prefix")
            if pair["status"] != ACQUIRED: d["reasons"].append("source_pair_unavailable:"+str(pair.get("reason")))
        except (ValueError, KeyError, TypeError, OSError, zlib.error, zipfile.BadZipFile, struct.error) as exc:
            d["reasons"].append("source_pair_validation:"+str(exc))
        if d["reasons"]:
            # Any quarantined candidate with a downloaded CT participates in
            # conservative duplicate-volume rejection of the whole batch.
            # Tampered, wrong-size, wrong-SHA, wrong-CRC, or unreadable CT bytes
            # must fail closed instead of silently skipping native_voxel_sha256.
            if pair.get("ct_path"):
                try:
                    raw_path=trial._file(root,pair["ct_path"]);cc=candidate["ct_central_metadata"]
                    _require(raw_path.stat().st_size==cc["uncompressed_bytes"]<=trial.MAX_BYTES,"Partial CT bound/size differs")
                    raw=raw_path.read_bytes()
                    _require(trial._sha(raw)==pair["ct_sha256"] and len(raw)==cc["uncompressed_bytes"]
                             and f"{zlib.crc32(raw)&0xffffffff:08x}"==cc["crc32"],"Partial source CT bytes differ")
                    partial_ct,_=trial._load_nifti(raw_path);d["native_voxel_sha256"]=_voxel_hash(partial_ct)
                except (BatchError, ValueError):
                    raise
                except (KeyError, TypeError, OSError, zlib.error, zipfile.BadZipFile, struct.error) as exc:
                    raise BatchError("Partial source CT integrity validation failed: " + str(exc)) from exc
            continue
        try:
            item = _pair(root, candidate, pair, ledger, adapter_ledger, d)
            if pair["ct_sha256"] == DEVELOPMENT_PINS["ct-original.nii.gz"] or d["native_voxel_sha256"] == dev_voxel:
                d["reasons"].append("development_CT_byte_or_native_voxel_alias")
            else: prepared[d["id"]] = item
        except (ValueError, KeyError, TypeError, OSError, zlib.error, zipfile.BadZipFile, struct.error) as exc:
            d["reasons"].append("source_pair_validation:"+str(exc))
    voxel_groups = defaultdict(list)
    for d in decisions:
        if "native_voxel_sha256" in d: voxel_groups[d["native_voxel_sha256"]].append(d)
    for group in voxel_groups.values():
        if len(group) > 1:
            for d in group: d["reasons"].append("batch_native_voxel_duplicate_group")
    issues = []
    with tempfile.TemporaryDirectory(prefix="uls-benchmark-exclusion-") as name:
        scratch = Path(name); records = []
        for d in decisions:
            if d["reasons"]: continue
            image = scratch/(d["id"]+".png"); image.write_bytes(prepared[d["id"]][0])
            records.append(EvidenceRecord(id=d["id"], source="ULS23-v1.0.1-bone", source_id=d["source_lesion_id"],
                url="https://zenodo.org/records/10035161", license="CC BY-NC-SA4.0", evidence="Original source lesion mask; not independent medical truth",
                images=[ImageRef(path=str(image),sha256=trial._sha(image.read_bytes()))],group_id=d["source_filename_prefix"]))
        kept, issues = quality.exclude_benchmark_groups(records, benchmark)
        kept_ids = {x.id for x in kept}
        for d in decisions:
            if not d["reasons"] and d["id"] not in kept_ids: d["reasons"].append("benchmark_PNG_connected_group")
    artifacts, accepted = {}, []
    for d in decisions:
        d["status"] = "quarantined" if d["reasons"] else "engineering_candidate"
        if d["reasons"]: continue
        png, mpng, reference = prepared[d["id"]]; image = "images/"+d["id"]+".png"; mask = "reference_masks/"+d["id"]+".png"
        reference["reference_mask"] = mask; artifacts[image] = png; artifacts[mask] = mpng
        accepted.append({"id":d["id"],"split":SPLIT,"intended_split":"train","training_eligible":False,"production_eligible":False,
            "images":[image],"image_sha256":trial._sha(png),"qa":{"question":QUESTION,"answer":json.dumps(reference["normalized_bbox"],separators=(",",":"))},
            "reference":reference,"supervision":"original_source_mask_deterministic_mapping","engineering_checks_passed":True,
            "source_use_eligibility":"undetermined","medical_truth_verified":False,"visual_answerability_independently_verified":False})
    trl = [{"prompt":[{"role":"user","content":[{"type":"image"},{"type":"text","text":QUESTION}]}],
            "completion":[{"role":"assistant","content":[{"type":"text","text":r["qa"]["answer"]}]}],"images":r["images"]} for r in accepted]
    factory = [{"conversations":[{"from":"human","value":"<image>"+QUESTION},{"from":"gpt","value":r["qa"]["answer"]}],"images":r["images"]} for r in accepted]
    report = {"version":VERSION,"purpose":"source_supervised_preprocessing_candidates","status":"complete" if len(accepted)==COUNT else "partial",
        "accepted":len(accepted),"rejected":COUNT-len(accepted),"requested_prefixes":COUNT,"decisions":COUNT,
        "source_prefix_count":len({x["source_filename_prefix"] for x in candidates}),"reliable_patient_count":None,"clinical_exam_count":None,
        "rejection_reasons":dict(sorted(Counter(reason for d in decisions for reason in d["reasons"]).items())),
        "prefix_gate":"full official split test-prefix plus bone_00002 all-suffix exclusion", "benchmark_PNG_gate_executed":True,
        "benchmark_PNG_exclusion_issues":issues,"source_input_sha256":dict(INPUT_PINS),"acquisition_inventory":trial._inventory(before),
        "source_usage_separate":summary["usage"],"source_license":"CC BY-NC-SA4.0","license_original_sha256":trial._sha(license_raw),
        "source_use_eligibility":"undetermined","clinical_truth_verified":False,"visual_answerability_independently_verified":False,
        "metric_geometry_verified":False,"clinical_HU_calibration_verified":False,"prelocalized_source_VOI":True,"blind_scan_detection_verified":False,
        "training_eligible":False,"production_eligible":False,"qualified_training_rows":0,"model_calls":0,"training_started":False,
        "no_candidate_or_layer_replacements":True,"source_prefix_exclusion_not_patient_independence":True}
    for name, rows in (("accepted.jsonl",accepted),("decisions.jsonl",decisions),("rejected.jsonl",[d for d in decisions if d["reasons"]]),
                       ("trl/candidates.jsonl",trl),("llamafactory/candidates.jsonl",factory)):
        artifacts[name] = trial._lines(rows)
    artifacts.update({"contract.json":trial._encoded(contract()),"batch.json":trial._encoded(report),"source-license.txt":license_raw})
    _require(trial._snapshot(root) == before and trial._snapshot(development) == dev_before, "Source evidence changed during derivation")
    for key,path in paths.items(): _require(_hash(path) == INPUT_PINS[key], "Frozen input changed during derivation")
    return report, artifacts


def _paths(acquisition_root, candidates_path, official_split_path, benchmark_manifest, output):
    inputs = [trial._root(acquisition_root),trial._root(DEVELOPMENT_ROOT)] + [trial._path(p) for p in (candidates_path,official_split_path,benchmark_manifest)]
    output = trial._path(output)
    _require(all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in inputs), "Output overlaps immutable input")
    _require(not output.is_relative_to(Path(__file__).resolve().parents[3]/"datasets/benchmarks"), "Training-intended candidates cannot be published under benchmarks")
    return output


def build_batch(acquisition_root, candidates_path, official_split_path, benchmark_manifest, output):
    output = _paths(acquisition_root,candidates_path,official_split_path,benchmark_manifest,output)
    _require(not output.exists(), "Output must be a new nonsymlink directory")
    report, artifacts = _derive(acquisition_root,candidates_path,official_split_path,benchmark_manifest)
    output.parent.mkdir(parents=True,exist_ok=True); trial._path(output)
    stage = Path(tempfile.mkdtemp(prefix=".uls-voi-batch-",dir=output.parent))
    try:
        for name,raw in artifacts.items():
            p=stage/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(raw)
        files={n:{"bytes":len(b),"sha256":trial._sha(b)} for n,b in sorted(artifacts.items())}
        manifest={"version":VERSION,"purpose":"source_supervised_preprocessing_candidates","split":SPLIT,"intended_split":"train","contract":contract(),"files":files,
                  "fullset_sha256":trial._sha(trial._encoded(files)),"qualified_training_rows":0,"training_eligible":False,"production_eligible":False}
        (stage/"manifest.json").write_bytes(trial._encoded(manifest)); trial._path(output); trial._publish(stage,output)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return report


def verify_batch(acquisition_root, candidates_path, official_split_path, benchmark_manifest, package):
    package=_paths(acquisition_root,candidates_path,official_split_path,benchmark_manifest,package); package=trial._root(package)
    before=trial._snapshot(package); raw=trial._file(package,"manifest.json").read_bytes(); manifest=trial._json(package/"manifest.json")
    _require(set(manifest)=={"version","purpose","split","intended_split","contract","files","fullset_sha256","qualified_training_rows","training_eligible","production_eligible"}
             and raw==trial._encoded(manifest) and manifest["version"]==VERSION
             and manifest["purpose"]=="source_supervised_preprocessing_candidates" and manifest["split"]==SPLIT and manifest["intended_split"]=="train" and manifest["contract"]==contract()
             and manifest["qualified_training_rows"]==0 and manifest["training_eligible"] is False and manifest["production_eligible"] is False,
             "Batch manifest contract/purpose differs")
    files=manifest["files"]
    _require(isinstance(files,dict) and "manifest.json" not in files and manifest["fullset_sha256"]==trial._sha(trial._encoded(files))
             and trial._inventory(before)==files|{"manifest.json":{"bytes":len(raw),"sha256":trial._sha(raw)}}, "Batch inventory differs")
    report,expected=_derive(acquisition_root,candidates_path,official_split_path,benchmark_manifest)
    _require(set(expected)==set(files),"Batch artifact coverage differs")
    for name,data in expected.items(): _require(trial._file(package,name).read_bytes()==data,"Source-relative batch replay differs: "+name)
    _require(trial._snapshot(package)==before,"Candidate package changed during verification")
    return {"version":VERSION,"status":"passed","accepted":report["accepted"],"rejected":report["rejected"],
        "requested_prefixes":COUNT,"batch_status":report["status"],"package_manifest_sha256":trial._sha(raw),
        "source_unchanged":True,"package_unchanged":True,"training_eligible":False,"production_eligible":False,
        "qualified_training_rows":0,"source_use_eligibility":"undetermined","clinical_truth_verified":False,
        "visual_answerability_independently_verified":False,"model_calls":0,"training_started":False}
