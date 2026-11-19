"""Synthetic trial controls; parent source authentication is tested upstream.

The real CT decode/render path is used here. Only the expensive already-tested
parent-reference verifier and mask loader are stubbed with explicit tiny data.
"""
import hashlib
import json
import shutil

import numpy as np
from PIL import Image
import pytest

pydicom=pytest.importorskip("pydicom", reason="optional ct extra required")
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from finetune_data_lab import spine_geometry, spine_reference, spine_trial as trial


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False),encoding="utf-8")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def make(tmp_path,monkeypatch):
    source=tmp_path/"source"; reference=tmp_path/"reference"
    source.mkdir();reference.mkdir()
    write(source/"manifest.json",{"synthetic":True,"not_medical_data":True})
    write(reference/"manifest.json",{"synthetic":True,"not_medical_data":True})
    write(reference/"reference.json",{"patients":[{"patient_id":p} for p in trial.PATIENTS]})
    metadata={};masks={}
    for patient in trial.PATIENTS:
        identity={"patient_id":patient,"study_uid":generate_uid(),"ct_series_uid":generate_uid(),
                  "seg_series_uid":generate_uid(),"ct_instance_count":6}
        frame=generate_uid();ctrows=[]
        for index in range(6):
            path=source/f"originals/{patient}/CT/{index}.dcm";path.parent.mkdir(parents=True,exist_ok=True)
            sop=generate_uid();meta=FileMetaDataset()
            meta.MediaStorageSOPClassUID=spine_geometry.CT_STORAGE;meta.MediaStorageSOPInstanceUID=sop
            meta.TransferSyntaxUID=ExplicitVRLittleEndian;meta.ImplementationClassUID=generate_uid()
            ds=FileDataset(str(path),{},file_meta=meta,preamble=b"\0"*128)
            ds.SOPClassUID=spine_geometry.CT_STORAGE;ds.SOPInstanceUID=sop;ds.PatientID=patient
            ds.StudyInstanceUID=identity["study_uid"];ds.SeriesInstanceUID=identity["ct_series_uid"]
            ds.FrameOfReferenceUID=frame;ds.Modality="CT";ds.Rows=5;ds.Columns=7
            ds.SamplesPerPixel=1;ds.PhotometricInterpretation="MONOCHROME2"
            ds.BitsAllocated=16;ds.BitsStored=16;ds.HighBit=15;ds.PixelRepresentation=1
            ds.ImageOrientationPatient=[1,0,0,0,1,0];ds.ImagePositionPatient=[0,0,index*2]
            ds.PixelSpacing=[1,1];ds.SliceThickness=2;ds.SpacingBetweenSlices=2
            ds.RescaleSlope=2;ds.RescaleIntercept=-500
            pixels=np.arange(35,dtype=np.int16).reshape(5,7)*40+index
            ds.PixelData=pixels.astype("<i2").tobytes()
            pydicom.dcmwrite(path,ds,enforce_file_format=True)
            row,_=spine_geometry._ct_slice(path,f"ct/{index}.dcm",identity,{})
            row["slice_index"]=index;ctrows.append(row)
        frames=[];patient_masks=[]
        for number,label in enumerate(trial.TARGET_LABELS,1):
            mask=np.zeros((5,7),dtype=np.uint8);mask[1:4,2:6]=1
            frames.append({"frame_index":number-1,"segment_number":number,"source_ct_slice_index":number-1,
                "source_ct_sop_uid":ctrows[number-1]["sop_uid"],"segmented_pixels":int(mask.sum()),
                "mapped_ct_binary_pixels_sha256":hashlib.sha256(mask.tobytes()).hexdigest()})
            patient_masks.append(mask)
        item={"patient_id":patient,"purpose":"evaluation_only","production_eligible":False,
            "source_identity":identity,"ct":{"rows":5,"columns":7,"instance_count":6,"slices":ctrows},
            "segments":[{"segment_number":i,"label":label} for i,label in enumerate(trial.TARGET_LABELS,1)],
            "frames":frames,"anatomical_source_record":{"original_label":"whole vertebra"},
            "clinical_source_record":{"original_diagnosis":"SYNTHETIC_SECRET_DIAGNOSIS"},
            "patient_reservation":{"allowed_for_production_training":False}}
        metadata[patient]=item;masks[patient]=np.stack(patient_masks)
        write(reference/f"patients/{patient}/reference.json",item)
    monkeypatch.setattr(spine_reference,"verify_reference",lambda *_:{"status":"passed"})
    monkeypatch.setattr(spine_reference,"load_patient_masks",lambda _,patient:masks[patient].copy())
    return source,reference,metadata,masks


def save_metadata(reference,metadata):
    for patient,item in metadata.items():write(reference/f"patients/{patient}/reference.json",item)


def add_frame(metadata,masks,patient,segment,index,mask):
    item=metadata[patient]
    item["frames"].append({"frame_index":len(item["frames"]),"segment_number":segment,
        "source_ct_slice_index":index,"source_ct_sop_uid":item["ct"]["slices"][index]["sop_uid"],
        "segmented_pixels":int(mask.sum()),"mapped_ct_binary_pixels_sha256":hashlib.sha256(mask.tobytes()).hexdigest()})
    masks[patient]=np.concatenate([masks[patient],mask[np.newaxis]],axis=0)


def repin(path):
    manifest=json.loads((path/"manifest.json").read_bytes())
    files=trial._inventory(path);files.pop("manifest.json")
    manifest["files"]=files;manifest["fullset_sha256"]=trial._sha(trial._encoded(files))
    (path/"manifest.json").write_bytes(trial._encoded(manifest))


def test_real_ct_display_geometry_exports_and_readonly_replay(tmp_path,monkeypatch):
    source,reference,metadata,masks=make(tmp_path,monkeypatch)
    before={p:(p.read_bytes(),p.stat().st_mtime_ns) for root in (source,reference) for p in root.rglob("*") if p.is_file()}
    output=tmp_path/"trial";report=trial.build_trial(source,reference,output)
    assert report["accepted"]==10 and report["rejected"]==0 and report["status"]=="complete"
    assert report["new_training_rows"]==0 and report["clinical_truth_verified"] is False
    assert trial.verify_trial(source,reference,output)["status"]=="passed"
    assert before=={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in before}
    accepted=rows(output/"accepted.jsonl")
    assert len({r["patient_group"] for r in accepted})==2
    for row in accepted:
        sidecar=row["reference_only"]
        assert row["split"]==trial.SPLIT and row["training_eligible"] is False
        assert sidecar["pixel_bbox"]==[2,1,6,4]
        assert json.loads(row["answer"])==[285,200,858,800]
        assert row["model_input"]=={"images":row["images"],"question":trial.QUESTION}
        assert sidecar["reference_mask"] not in row["images"]
        with Image.open(output/row["images"][0]) as image:
            assert image.format=="PNG" and image.mode=="L" and image.size==(7,5)
            ds=pydicom.dcmread(source/sidecar["ct_source_path"])
            expected=np.floor(np.clip(ds.pixel_array.astype(float)*2/2000,0,1)*255+.5).astype(np.uint8)
            assert np.array_equal(np.asarray(image),expected)
    for name in ("eval.jsonl","trl/eval.jsonl","llamafactory/eval.jsonl"):
        text=(output/name).read_text()
        assert "SYNTHETIC_SECRET_DIAGNOSIS" not in text and "reference_masks" not in text
        assert "source_patient_id" not in text and '"L1"' not in text
    assert not list(output.rglob("train.jsonl"))
    assert not list(output.rglob("dataset_info.json"))


def test_fixed_10_targets_yield_partial_without_replacing_ambiguous_planes(tmp_path,monkeypatch):
    source,reference,metadata,masks=make(tmp_path,monkeypatch)
    for patient,count in zip(trial.PATIENTS,[3,2]):
        metadata[patient]["segments"].append({"segment_number":100,"label":"other source vertebra"})
        for index in range(count):add_frame(metadata,masks,patient,100,index,np.ones((5,7),dtype=np.uint8))
    save_metadata(reference,metadata)
    output=tmp_path/"trial";report=trial.build_trial(source,reference,output)
    assert report["status"]=="partial" and report["accepted"]==report["rejected"]==5
    assert report["rejection_reasons"]=={"ambiguous_multi_segment_plane":5}
    decisions=rows(output/"decisions.jsonl")
    assert len(decisions)==10 and [r["selection_index"] for r in decisions]==list(range(10))
    assert [r["source_segment_label"] for r in decisions]==list(trial.TARGET_LABELS)*2
    assert all(r["source_ct_slice_index"]==r["selection_index"]%5 for r in decisions)
    assert trial.verify_trial(source,reference,output)["accepted"]==5


def test_largest_area_then_physical_slice_not_frame_or_filename_order(tmp_path,monkeypatch):
    source,reference,metadata,masks=make(tmp_path,monkeypatch);patient=trial.PATIENTS[0]
    # New L1 plane has larger area, so slice 5 wins over its original slice 0.
    add_frame(metadata,masks,patient,1,5,np.ones((5,7),dtype=np.uint8));save_metadata(reference,metadata)
    output=tmp_path/"trial";trial.build_trial(source,reference,output)
    first=rows(output/"decisions.jsonl")[0]
    assert first["source_ct_slice_index"]==5 and first["frame_index"]==5


def test_area_tie_uses_smallest_physical_slice(tmp_path,monkeypatch):
    source,reference,metadata,masks=make(tmp_path,monkeypatch);patient=trial.PATIENTS[0]
    add_frame(metadata,masks,patient,1,5,masks[patient][0].copy());save_metadata(reference,metadata)
    output=tmp_path/"trial";trial.build_trial(source,reference,output)
    assert rows(output/"decisions.jsonl")[0]["source_ct_slice_index"]==0


@pytest.mark.parametrize("change,reason",[("missing_label","missing_source_segment_label"),
    ("duplicate_label","ambiguous_source_segment_label"),("empty","empty_source_segment"),
    ("missing_frames","missing_source_segment_frames")])
def test_missing_or_unsupported_targets_rejected_not_synthesized(tmp_path,monkeypatch,change,reason):
    source,reference,metadata,masks=make(tmp_path,monkeypatch);patient=trial.PATIENTS[0]
    if change=="missing_label":metadata[patient]["segments"][0]["label"]="T99"
    elif change=="duplicate_label":metadata[patient]["segments"].append({"segment_number":99,"label":trial.TARGET_LABELS[0]})
    elif change=="empty":
        masks[patient][0]=0;metadata[patient]["frames"][0]["segmented_pixels"]=0
    else:
        metadata[patient]["frames"]=metadata[patient]["frames"][1:]
        for i,row in enumerate(metadata[patient]["frames"]):row["frame_index"]=i
        masks[patient]=masks[patient][1:]
    save_metadata(reference,metadata)
    output=tmp_path/"trial";report=trial.build_trial(source,reference,output)
    assert report["accepted"]==9 and report["rejection_reasons"]=={reason:1}
    assert rows(output/"rejected.jsonl")[0]["source_segment_label"]==trial.TARGET_LABELS[0]


@pytest.mark.parametrize("name",["images/spine-ct-anatomy-1-00.png","reference_masks/spine-ct-anatomy-1-00.png",
    "accepted.jsonl","rejected.jsonl","decisions.jsonl","eval.jsonl","trl/eval.jsonl","llamafactory/eval.jsonl","trial.json"])
def test_even_self_consistent_manifest_cannot_hide_changed_artifacts(tmp_path,monkeypatch,name):
    source,reference,*_=make(tmp_path,monkeypatch);output=tmp_path/"trial"
    trial.build_trial(source,reference,output)
    (output/name).write_bytes((output/name).read_bytes()+b" ")
    repin(output)
    with pytest.raises(trial.TrialError,match="replay differs"):
        trial.verify_trial(source,reference,output)


def test_nooverwrite_overlap_extra_symlink_and_changed_policy(tmp_path,monkeypatch):
    source,reference,*_=make(tmp_path,monkeypatch);output=tmp_path/"trial"
    trial.build_trial(source,reference,output)
    with pytest.raises(trial.TrialError,match="new nonsymlink"):
        trial.build_trial(source,reference,output)
    with pytest.raises(trial.TrialError,match="overlaps"):
        trial.build_trial(source,reference,source/"new")
    extra=output/"extra.json";extra.write_text("{}")
    with pytest.raises(trial.TrialError,match="inventory"):
        trial.verify_trial(source,reference,output)
    extra.unlink();extra.symlink_to(output/"trial.json")
    with pytest.raises(trial.TrialError,match="Symlink"):
        trial.verify_trial(source,reference,output)
    extra.unlink();monkeypatch.setattr(trial,"QUESTION","changed task")
    with pytest.raises(trial.TrialError,match="contract"):
        trial.verify_trial(source,reference,output)


def test_same_bytes_relocated_parents_and_trial_verify(tmp_path,monkeypatch):
    source,reference,*_=make(tmp_path,monkeypatch);output=tmp_path/"trial"
    trial.build_trial(source,reference,output)
    moved=tmp_path/"moved";moved.mkdir()
    for path in (source,reference,output):shutil.move(str(path),str(moved/path.name))
    assert trial.verify_trial(moved/"source",moved/"reference",moved/"trial")["status"]=="passed"


def test_full_image_mask_boundary_uses_pixel_edges_and_outward_quantization():
    mask=np.ones((7,11),dtype=np.uint8)
    assert trial._box(mask)==([0,0,11,7],[0,0,1000,1000])
    mask[:]=0;mask[6,10]=1
    assert trial._box(mask)==([10,6,11,7],[909,857,1000,1000])
    with pytest.raises(trial.TrialError,match="Empty"):
        trial._box(np.zeros((7,11),dtype=np.uint8))


@pytest.mark.parametrize("change",["extra_field","policy","version","purpose","training_eligible","new_training_rows","file_digest","encoding"])
def test_manifest_tampering_fails_closed(tmp_path,monkeypatch,change):
    source,reference,*_=make(tmp_path,monkeypatch);output=tmp_path/"trial"
    trial.build_trial(source,reference,output)
    path=output/"manifest.json";manifest=json.loads(path.read_bytes())
    if change=="extra_field":manifest["new_unreviewed_semantics"]=True
    elif change=="policy":manifest["contract"]["question"]="Different question"
    elif change=="version":manifest["version"]="old"
    elif change=="purpose":manifest["purpose"]="training"
    elif change=="training_eligible":manifest["training_eligible"]=True
    elif change=="new_training_rows":manifest["new_training_rows"]=10
    elif change=="file_digest":manifest["fullset_sha256"]="0"*64
    path.write_bytes(trial._encoded(manifest)+(b" " if change=="encoding" else b""))
    with pytest.raises(trial.TrialError,match="manifest|contract|file-list"):
        trial.verify_trial(source,reference,output)


@pytest.mark.parametrize("change",["pixels","slope","sop"])
def test_selected_source_ct_changes_cannot_hide_behind_parent_api(tmp_path,monkeypatch,change):
    source,reference,*_=make(tmp_path,monkeypatch)
    path=source/f"originals/{trial.PATIENTS[0]}/CT/0.dcm";ds=pydicom.dcmread(path)
    if change=="pixels":ds.PixelData=np.zeros((5,7),dtype="<i2").tobytes()
    elif change=="slope":ds.RescaleSlope=3
    else:ds.SOPInstanceUID=generate_uid();ds.file_meta.MediaStorageSOPInstanceUID=ds.SOPInstanceUID
    pydicom.dcmwrite(path,ds,enforce_file_format=True)
    with pytest.raises(trial.TrialError,match="Selected CT"):
        trial.build_trial(source,reference,tmp_path/"trial")
