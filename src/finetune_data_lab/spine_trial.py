"""Fixed development-only CT whole-vertebra localization engineering trial.

A source-relative anatomy reference is neither a tumour label nor independent
medical truth. Rejected target planes are never replaced to fill the quota.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import tempfile

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION

from . import spine_reference

VERSION = "spine-whole-vertebra-ct-localization-trial-1"
PATIENTS = ("12196", "14089")
TARGET_LABELS = ("L1 vertebra", "L2 vertebra", "L3 vertebra", "L4 vertebra", "L5 vertebra")
SPLIT = "development_evaluation_only"
QUESTION = ("请定位这张 CT 横断面图中可见的椎骨区域。仅输出四整数数组 "
            "[xmin,ymin,xmax,ymax]，坐标以完整图像左上角为原点，x 向右、y 向下，"
            "按图像宽高归一化至 0–1000；最小边向下取整，最大边向上取整。")


class TrialError(ValueError):
    """A pinned source, policy, selection or derived artifact differs."""


def _require(condition, message):
    if not condition:
        raise TrialError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def _lines(rows):
    return b"".join((json.dumps(row, ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"), allow_nan=False)+"\n").encode() for row in rows)


def _json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "Duplicate JSON key")
            result[key] = value
        return result
    try:
        return json.loads(path.read_bytes(), object_pairs_hook=pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(TrialError("Nonfinite JSON")))
    except (ValueError, UnicodeError) as exc:
        raise TrialError("Invalid JSON artifact: "+path.name) from exc


def _root(path):
    path = Path(path).absolute()
    _require(not any(p.is_symlink() for p in (path, *path.parents)), "Asset path contains a symlink")
    _require(path.is_dir(), "Missing asset directory")
    return path


def _file(root, relative):
    _require(isinstance(relative, str) and relative and "\\" not in relative,
             "Invalid artifact path")
    name = PurePosixPath(relative)
    _require(not name.is_absolute() and name.as_posix() == relative
             and all(p not in (".", "..") for p in name.parts), "Unsafe artifact path")
    target = root / relative
    _require(not any(p.is_symlink() for p in (target, *target.parents)), "Symlink in artifact path")
    _require(target.is_file(), "Missing artifact: "+relative)
    return target


def _inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        _require(not path.is_symlink(), "Symlink inside immutable asset")
        if path.is_dir():
            continue
        _require(path.is_file(), "Unsupported asset file")
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(1024*1024):
                digest.update(block)
        after = path.stat()
        _require((before.st_size, before.st_mtime_ns)==(after.st_size, after.st_mtime_ns),
                 "Asset changed while reading")
        result[path.relative_to(root).as_posix()] = {"bytes": after.st_size, "sha256": digest.hexdigest()}
    return result


def contract():
    return {"version": VERSION, "purpose": "evaluation_only", "split": SPLIT,
        "implementation_sha256": _sha(Path(__file__).read_bytes()),
        "reference_contract": spine_reference.contract(),
        "selected_source_patients": list(PATIENTS), "predeclared_targets_per_patient": list(TARGET_LABELS),
        "selection": "For each exact source label: greatest segmented_pixels, then lowest physical CT slice index, then original SEG frame index; no replacement",
        "ambiguity": "Reject selected plane if any other original segment has a nonempty mask on the same CT slice; absence of other source annotations is not proven visual uniqueness",
        "target": "source-defined whole-vertebra cross-section, not vertebral body, tumour or lesion",
        "question": QUESTION,
        "geometry": "binary-mask nonzero outer pixel edges [min_col,min_row,max_col+1,max_row+1]; minima floor and maxima ceil on 0..1000 grid",
        "display": {"source_intensity_interval": [-500, 1500], "rounding": "floor(clip((value+500)/2000,0,1)*255+0.5)",
            "mode": "L", "format": "PNG", "original_dimensions": True,
            "crop": False, "flip": False, "rotation": False, "overlay": False,
            "rescale": "stored pixels * original RescaleSlope + original RescaleIntercept",
            "clinical_hu_calibration_verified": False},
        "input_policy": "Only clean display PNG and common question; source identities, anatomy labels, masks, boxes and clinical records are reference sidecars",
        "training_eligible": False, "new_training_rows": 0, "no_patient_split": True,
        "visual_answerability_independently_verified": False, "clinical_truth_verified": False,
        "model_calls": 0, "training_started": False,
        "numpy_version": np.__version__, "pillow_version": PILLOW_VERSION}


def _png(pixels):
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", compress_level=9)
    return buffer.getvalue()


def _box(mask):
    ys, xs = np.nonzero(mask)
    _require(len(xs)>0, "Empty target mask cannot define a localization box")
    height, width = mask.shape
    pixel = [int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1]
    normalized = [(math.floor if i<2 else math.ceil)(value*1000/size)
                  for i,(value,size) in enumerate(zip(pixel,[width,height,width,height],strict=True))]
    return pixel, normalized


def _render_ct(source, patient, metadata, row):
    from . import spine_geometry
    import pydicom

    relative = row["path"]
    _require(relative.startswith("ct/") and len(PurePosixPath(relative).parts)==2,
             "Unsupported source CT path")
    source_path = f"originals/{patient}/CT/{relative[3:]}"
    path = _file(source, source_path)
    raw = path.read_bytes()
    expected = {**metadata["source_identity"], "ct_instance_count": metadata["ct"]["instance_count"]}
    actual, _ = spine_geometry._ct_slice(path, relative, expected, {})
    _require(actual=={key:value for key,value in row.items() if key!="slice_index"},
             "Selected CT identity/pixels differ from verified reference")
    ds = pydicom.dcmread(io.BytesIO(raw))
    values = ds.pixel_array.astype(np.float64)*row["rescale_slope"]+row["rescale_intercept"]
    pixels = np.floor(np.clip((values+500.0)/2000.0,0,1)*255.0+0.5).astype(np.uint8)
    _require(path.read_bytes()==raw, "Source CT changed during display conversion")
    return _png(pixels), {"source_path": source_path, "source_sha256": _sha(raw),
        "source_bytes": len(raw), "stored_pixels_sha256": row["stored_pixels_sha256"],
        "rescaled_pixels_sha256": row["rescaled_pixels_sha256"],
        "slope": row["rescale_slope"], "intercept": row["rescale_intercept"],
        "original_width": row["columns"], "original_height": row["rows"],
        "clinical_hu_calibration_verified": False}


def _derive(source, reference):
    source, reference = _root(source), _root(reference)
    verified = spine_reference.verify_reference(source, reference)
    _require(verified.get("status")=="passed", "Parent reference not verified")
    source_before, reference_before = _inventory(source), _inventory(reference)
    source_manifest = _sha(_file(source,"manifest.json").read_bytes())
    reference_manifest = _sha(_file(reference,"manifest.json").read_bytes())
    root_report = _json(_file(reference,"reference.json"))
    _require(sorted(row["patient_id"] for row in root_report["patients"])==list(PATIENTS),
             "Trial requires the exact two frozen source patients")
    artifacts, accepted, rejected, decisions = {}, [], [], []
    for patient in PATIENTS:
        metadata = _json(_file(reference,f"patients/{patient}/reference.json"))
        _require(metadata.get("patient_id")==patient and metadata.get("purpose")=="evaluation_only"
                 and metadata.get("production_eligible") is False, "Reference patient purpose/identity differs")
        masks = spine_reference.load_patient_masks(reference, patient)
        frames, ct, segments = metadata["frames"], metadata["ct"], metadata["segments"]
        _require(isinstance(masks,np.ndarray) and masks.dtype==np.dtype("uint8")
                 and masks.shape==(len(frames),ct["rows"],ct["columns"])
                 and bool(np.isin(masks,[0,1]).all()), "Reference mask shape/dtype differs")
        _require([r["frame_index"] for r in frames]==list(range(len(frames))), "Reference frame order differs")
        _require([r["slice_index"] for r in ct["slices"]]==list(range(len(ct["slices"]))), "Reference CT slice order differs")
        numbers = {s["segment_number"] for s in segments}
        _require(len(numbers)==len(segments), "Duplicate source segment number")
        for frame,mask in zip(frames,masks,strict=True):
            index=frame["source_ct_slice_index"]
            _require(frame["segment_number"] in numbers and type(index) is int and 0<=index<len(ct["slices"])
                     and ct["slices"][index]["sop_uid"]==frame["source_ct_sop_uid"]
                     and int(np.count_nonzero(mask))==frame["segmented_pixels"],
                     "Reference mask/CT/frame binding differs")
        group=f"TCIA:Spine-Mets-CT-SEG:v1:patient:{patient}"
        for label in TARGET_LABELS:
            ordinal=len(decisions)
            sample_id=f"spine-ct-anatomy-1-{ordinal:02d}"
            decision={"id":sample_id,"selection_index":ordinal,"split":SPLIT,"patient_group":group,
                      "source_patient_id":patient,"source_segment_label":label,"training_eligible":False}
            matches=[s for s in segments if s["label"]==label]
            reason=None
            if not matches:
                reason="missing_source_segment_label"
            elif len(matches)!=1:
                reason="ambiguous_source_segment_label"
            else:
                number=matches[0]["segment_number"]
                candidates=[r for r in frames if r["segment_number"]==number]
                if not candidates:
                    reason="missing_source_segment_frames"
                elif not any(r["segmented_pixels"]>0 for r in candidates):
                    reason="empty_source_segment"
                else:
                    selected=min(candidates,key=lambda r:(-r["segmented_pixels"],r["source_ct_slice_index"],r["frame_index"]))
                    others=[r for r in frames if r["source_ct_slice_index"]==selected["source_ct_slice_index"]
                            and r["segment_number"]!=number and r["segmented_pixels"]>0]
                    decision.update(segment_number=number,frame_index=selected["frame_index"],
                        source_ct_slice_index=selected["source_ct_slice_index"],
                        source_ct_sop_uid=selected["source_ct_sop_uid"],segmented_pixels=selected["segmented_pixels"],
                        other_nonempty_segment_numbers=sorted({r["segment_number"] for r in others}))
                    if others:
                        reason="ambiguous_multi_segment_plane"
            if reason:
                decision.update(status="rejected",reason=reason)
                rejected.append(dict(decision)); decisions.append(decision)
                continue
            mask=masks[selected["frame_index"]]
            pixel_box,normalized=_box(mask)
            image=f"images/{sample_id}.png"; mask_path=f"reference_masks/{sample_id}.png"
            png,display=_render_ct(source,patient,metadata,ct["slices"][selected["source_ct_slice_index"]])
            artifacts[image]=png; artifacts[mask_path]=_png(mask)
            decision.update(status="accepted",reason=None)
            decisions.append(decision)
            reference_only={**decision,"pixel_bbox":pixel_box,"normalized_bbox":normalized,
                "reference_mask":mask_path,"mask_sha256":_sha(artifacts[mask_path]),
                "mapped_ct_binary_pixels_sha256":selected["mapped_ct_binary_pixels_sha256"],
                "ct_source_path":display["source_path"],"ct_source_sha256":display["source_sha256"],
                "display_receipt":display,"source_anatomical_record":metadata["anatomical_source_record"],
                "source_clinical_record":metadata["clinical_source_record"],
                "source_patient_reservation":metadata["patient_reservation"],
                "independently_verified_visual_target_uniqueness":False,
                "source_whole_vertebra_mask_is_tumor_mask":False}
            accepted.append({"id":sample_id,"split":SPLIT,"patient_group":group,"training_eligible":False,
                "images":[image],"image_sha256":_sha(png),"question":QUESTION,
                "answer":json.dumps(normalized,separators=(",",":")),
                "model_input":{"images":[image],"question":QUESTION},"reference_only":reference_only})
    eval_rows=[{key:r[key] for key in ("id","split","images","question","answer","training_eligible")} for r in accepted]
    trl=[{"prompt":[{"role":"user","content":[{"type":"image"},{"type":"text","text":QUESTION}]}],
          "completion":[{"role":"assistant","content":[{"type":"text","text":r["answer"]}]}],"images":r["images"]} for r in accepted]
    factory=[{"conversations":[{"from":"human","value":"<image>"+QUESTION},
                                {"from":"gpt","value":r["answer"]}],"images":r["images"]} for r in accepted]
    for name,rows in (("decisions.jsonl",decisions),("accepted.jsonl",accepted),("rejected.jsonl",rejected),
                      ("eval.jsonl",eval_rows),("trl/eval.jsonl",trl),("llamafactory/eval.jsonl",factory)):
        artifacts[name]=_lines(rows)
    report={"version":VERSION,"purpose":"evaluation_only","status":"complete" if len(accepted)==10 else "partial",
        "split":SPLIT,"contract":contract(),"requested_targets":10,"accepted":len(accepted),"rejected":len(rejected),
        "rejection_reasons":dict(sorted(Counter(r["reason"] for r in rejected).items())),
        "source_patients":list(PATIENTS),"patient_groups":sorted({r["patient_group"] for r in decisions}),
        "source_manifest_sha256":source_manifest,"reference_manifest_sha256":reference_manifest,
        "selection_order":"fixed patient order then L1..L5; no target/plane/patient replacements",
        "accepted_sample_ids":[r["id"] for r in accepted],"decision_set_sha256":_sha(artifacts["decisions.jsonl"]),
        "model_input_paths":[r["images"][0] for r in accepted],
        "reference_only_paths":[r["reference_only"]["reference_mask"] for r in accepted],
        "training_eligible":False,"new_training_rows":0,"clinical_or_negative_labels_created":0,
        "clinical_truth_verified":False,"visual_answerability_independently_verified":False,
        "original_SEG_quarantine_preserved":True,"source_indices_repaired":False,
        "clinical_hu_calibration_verified":False,"model_calls":0,"network_requests":0,"training_started":False,
        "limitations":["Selected planes have one nonempty source-annotated segment; visual completeness/uniqueness is not independently established.",
                       "Maximum-mask-area selection uses reference labels; it is not blind scan-level detection.",
                       "Two already exposed development patients, not an independent clinical or final test cohort.",
                       "Whole-vertebra masks do not supervise tumour boundaries, vertebral-body-only localization, disease diagnosis or negative findings.",
                       "Image question omits source level, identity and diagnosis; source records remain audit-only.",
                       "Fixed source numeric interval is not proof of clinical HU calibration.",
                       "No training rows or medical-model performance/benefit claims are created."]}
    artifacts["trial.json"]=_encoded(report)
    _require(_inventory(source)==source_before and _inventory(reference)==reference_before,
             "Source/reference changed during trial derivation")
    return report,artifacts


def build_trial(source: Path, reference: Path, output: Path) -> dict:
    """Create a new evaluation-only trial; leave immutable parents untouched."""
    source,reference,output=Path(source).absolute(),Path(reference).absolute(),Path(output).absolute()
    _require(not output.exists() and not any(p.is_symlink() for p in (output,*output.parents)),
             "Trial output must be a new nonsymlink directory")
    _require(all(not output.is_relative_to(parent) and not parent.is_relative_to(output)
                 for parent in (source,reference)), "Trial output overlaps immutable source/reference")
    report,artifacts=_derive(source,reference)
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=".spine-trial-",dir=output.parent))
    try:
        for name,raw in artifacts.items():
            path=stage/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(raw)
        files={name:{"bytes":len(raw),"sha256":_sha(raw)} for name,raw in sorted(artifacts.items())}
        manifest={"version":VERSION,"purpose":"evaluation_only","contract":contract(),"files":files,
                  "fullset_sha256":_sha(_encoded(files)),"new_training_rows":0,"training_eligible":False}
        (stage/"manifest.json").write_bytes(_encoded(manifest))
        from .fracatlas_benchmark import _publish
        _publish(stage,output)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    return report


def verify_trial(source: Path, reference: Path, trial: Path) -> dict:
    """Read-only exact rederivation; changed/extra artifacts or policy fail closed."""
    trial=_root(trial)
    manifest_raw=_file(trial,"manifest.json").read_bytes()
    manifest=_json(trial/"manifest.json")
    _require(set(manifest)=={"version","purpose","contract","files","fullset_sha256","new_training_rows","training_eligible"}
             and manifest_raw==_encoded(manifest), "Trial manifest fields/encoding differ")
    _require(manifest.get("version")==VERSION and manifest.get("purpose")=="evaluation_only"
             and manifest.get("contract")==contract() and manifest.get("training_eligible") is False
             and manifest.get("new_training_rows")==0, "Trial contract/purpose differs")
    before=_inventory(trial)
    files=manifest.get("files")
    _require(isinstance(files,dict) and files and "manifest.json" not in files
             and manifest.get("fullset_sha256")==_sha(_encoded(files)), "Invalid trial file-list digest")
    _require(set(before)==set(files)|{"manifest.json"}
             and all(before.get(name)==pin for name,pin in files.items()), "Trial file inventory/bytes differ")
    report,expected=_derive(source,reference)
    _require(set(expected)==set(files), "Trial artifact coverage differs")
    for name,raw in expected.items():
        _require(_file(trial,name).read_bytes()==raw, "Trial source-relative replay differs: "+name)
    _require(_inventory(trial)==before and (trial/"manifest.json").read_bytes()==manifest_raw,
             "Trial changed during verification")
    return {"version":VERSION,"status":"passed","purpose":"evaluation_only","split":SPLIT,
        "accepted":report["accepted"],"rejected":report["rejected"],"requested_targets":10,
        "trial_status":report["status"],"source_manifest_sha256":report["source_manifest_sha256"],
        "reference_manifest_sha256":report["reference_manifest_sha256"],
        "trial_manifest_sha256":_sha(manifest_raw),"source_unchanged":True,"reference_unchanged":True,
        "trial_unchanged":True,"new_training_rows":0,"training_eligible":False,
        "clinical_truth_verified":False,"visual_answerability_independently_verified":False,
        "model_calls":0,"training_started":False}
