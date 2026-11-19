"""Synthetic fixed-ten source receipts; no real source bytes or medical truth."""
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import shutil
import zipfile
import zlib

import numpy as np
from PIL import Image
import pytest

from finetune_data_lab import quality, uls_voi_batch as batch, uls_voi_trial as trial


def nifti(array, *, shift=0., units=0, mtime=0):
    a=np.asarray(array,dtype=np.float32); b=bytearray(352)
    def p(fmt,offset,*v): struct.pack_into("<"+fmt,b,offset,*v)
    p("i",0,348);p("8h",40,4,*a.shape,1,1,1,1);p("2h",70,16,32)
    p("8f",76,1,1,1,1,1,1,1,1);p("3f",108,352,1,0);b[123]=units;p("2h",252,1,1)
    p("3f",268,shift,0,0);p("12f",280,1,0,0,shift,0,1,0,0,0,0,1,0);b[344:348]=b"n+1\0"
    return gzip.compress(bytes(b)+a.astype("<f4").tobytes(order="F"),mtime=mtime)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(trial._encoded(value))


def rows(path):return [json.loads(x) for x in path.read_text().splitlines() if x]


def make(tmp_path,monkeypatch,*,ids=None,partial=(),arrays=None,masks=None,shifts=None,alias_development=False):
    root=tmp_path/"acquisition";root.mkdir(); (root/"acquire.py").write_text("# Synthetic non-executed downloader receipt fixture\n")
    candidates=[];pending=[];attempts=[]
    ids=ids or [f"bone_{i+100:05d}_lesion_01" for i in range(10)]
    base=np.arange(5*7*3,dtype=np.float32).reshape(5,7,3)*10
    dev_array=np.full((5,7,3),777.,dtype=np.float32)
    def attempt(sid,stage,raw,url,*,start=None,total=None,status="completed",http_status=None):
        index=len(attempts)+1;body=f"http/{index}.body";trace=f"http/{index}.trace";(root/"http").mkdir(exist_ok=True)
        (root/body).write_bytes(raw);(root/trace).write_text("SYNTHETIC TRACE ONLY")
        headers={"content-length":str(len(raw))}
        if start is not None:headers["content-range"]=f"bytes {start}-{start+len(raw)-1}/{total}"
        r={"index":index,"candidate_id":sid,"stage":stage,"status":status,"body_artifact":body,"body_sha256":trial._sha(raw),
            "trace_artifact":trace,"trace_sha256":batch._hash(root/trace),"observed_body_bytes":len(raw),"response_headers":headers,
            "http_status":http_status or (206 if start is not None else 200),"url":url,"start":start,
            "end":None if start is None else start+len(raw)-1,"unknown_reserved_body_bytes":0}
        attempts.append(r);return index
    for i,sid in enumerate(ids):
        prefix=sid.split("_lesion_")[0];ct=(arrays or {}).get(i,dev_array if alias_development and i==0 else base+i*87)
        mask=(masks or {}).get(i,np.pad(np.ones((2,3,1),dtype=np.float32),((1,2),(2,2),(1,1))))
        cr=nifti(ct,mtime=i+1);mr=nifti(mask,shift=(shifts or {}).get(i,0))
        compressor=zlib.compressobj(wbits=-15);compressed=compressor.compress(cr)+compressor.flush()
        crc=f"{zlib.crc32(cr)&0xffffffff:08x}";name=f"images/{sid}.nii.gz";offset=100000+i*10000;total=10000000
        central={"member_name":name,"compressed_bytes":len(compressed),"uncompressed_bytes":len(cr),"crc32":crc,
            "flags":0,"compression":8,"local_header_outer_offset":offset}
        outer={"url":"https://zenodo.org/synthetic-fixed-source","bytes":total}
        zbuf=io.BytesIO()
        with zipfile.ZipFile(zbuf,"w",compression=zipfile.ZIP_STORED) as z:z.writestr(sid+".nii.gz",mr)
        blob=zbuf.getvalue();gitsha=hashlib.sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest()
        git={"sha1":gitsha,"declared_bytes":len(blob),"api_url":"https://api.github.com/synthetic/"+gitsha,
             "repository_path":"annotations/synthetic/"+sid+".nii.gz.zip"}
        c={"rank":i+1,"source_lesion_id":sid,"source_filename_prefix":prefix,"official_split":"train",
           "ct_central_metadata":central,"source_outer_part":outer,"label_git_blob":git};candidates.append(c)
        local=struct.pack("<4s5H3L2H",b"PK\x03\x04",20,0,8,0,0,int(crc,16),len(compressed),len(cr),len(name.encode()),0)+name.encode()
        hi=attempt(sid,"CT-local-fixed-and-name",local,outer["url"],start=offset,total=total)
        start=offset+len(local);pi=attempt(sid,"CT-exact-payload",compressed,outer["url"],start=start,total=total)
        api={"encoding":"base64","sha":gitsha,"size":len(blob),"content":base64.b64encode(blob).decode()}
        ai=attempt(sid,"mask-original-Gitblob",trial._encoded(api),git["api_url"])
        folder=f"pairs/{i+1:02d}-{sid}";(root/folder).mkdir(parents=True)
        cp=folder+"/ct-original.nii.gz";mp=folder+"/mask-original.nii.gz";rp=folder+"/receipt.json"
        (root/cp).write_bytes(cr);(root/mp).write_bytes(mr);(root/folder/"label-original.zip").write_bytes(blob)
        receipt={"source_lesion_id":sid,"source_filename_prefix":prefix,"official_split":"train","status":batch.ACQUIRED,
            "source_patient_id":None,"source_exam_id":None,"new_training_rows":0,
            "ct":{"path":cp,"sha256":trial._sha(cr),"bytes":len(cr),"source_central":central,"source_outer_part":outer,"source_crc32":crc,
                  "local_fixed_header_and_filename_verified":True,"local_extra_length":0,"header_attempt":hi,"payload_attempt":pi,
                  "payload_start":start,"payload_end":start+len(compressed)-1,"compressed_response_sha256":trial._sha(compressed)},
            "mask":{"path":mp,"sha256":trial._sha(mr),"bytes":len(mr),"source_git_blob":git,"canonical_Gitblob_identity_verified":True,
                    "Gitblob_attempt":ai,"original_ZIP_sha256":trial._sha(blob),"ZIP_inner_member":sid+".nii.gz",
                    "ZIP_inner_crc32":f"{zlib.crc32(mr)&0xffffffff:08x}"}}
        pair={"source_lesion_id":sid,"source_filename_prefix":prefix,"official_split":"train","status":batch.ACQUIRED,"reason":None,
              "ct_path":cp,"ct_sha256":trial._sha(cr),"mask_path":mp,"mask_sha256":trial._sha(mr),"receipt_path":rp}
        if i in partial:
            pair.update(status="partial_or_unavailable",reason="synthetic_known_missing_mask",mask_path=None,mask_sha256=None,receipt_path=None)
        pending.append((pair,receipt,rp))
    cp=tmp_path/"candidates.json";op=tmp_path/"official.json";bp=tmp_path/"benchmark.json"
    write(cp,{"candidates":candidates});write(op,{"train":ids,"test":["bone_90000_lesion_01"]})
    write(bp,{"purpose":"evaluation_only","images":[{"sha256":"0"*64,"pixel_sha256":"1"*64}]})
    input_pins={"candidates":batch._hash(cp),"official_split":batch._hash(op),"benchmark":batch._hash(bp)}
    monkeypatch.setattr(batch,"INPUT_PINS",input_pins)
    ac={"candidate_report_sha256":input_pins["candidates"],"fixed_candidates":candidates,"source_license":"CC BY-NC-SA4.0","source_use_eligibility_determined":False}
    write(root/"contract.json",ac);ach=batch._hash(root/"contract.json");aim=batch._hash(root/"acquire.py")
    monkeypatch.setattr(batch,"ACQUISITION_CONTRACT_SHA256",ach);monkeypatch.setattr(batch,"ACQUISITION_IMPL_SHA256",aim)
    pairs=[]
    for pair,receipt,rp in pending:
        receipt.update(contract_sha256=ach,candidate_report_sha256=input_pins["candidates"]);write(root/rp,receipt);pairs.append(pair)
    summary={"contract_sha256":ach,"implementation_sha256":aim,"purpose":"development_only_original_source_pairs",
             "status":"partial_collection" if partial else "collection_complete","pairs":pairs,"qualified_training_rows":0,"models":0,
             "training_started":False,"usage":{"observed_body_bytes":1234,"calls":30}}
    write(root/"pairs.json",summary);write(root/"http-ledger.json",{"contract_sha256":ach,"implementation_sha256":aim,"attempts":attempts})
    dev=tmp_path/"development";dev.mkdir();(dev/"source-metadata").mkdir();(dev/"manifest.json").write_text("SYNTHETIC DEVELOPMENT REFERENCE")
    (dev/"ct-original.nii.gz").write_bytes(nifti(dev_array));(dev/"source-metadata/uls-license.txt").write_text("SYNTHETIC LICENSE ORIGINAL TEXT")
    monkeypatch.setattr(batch,"DEVELOPMENT_ROOT",dev);monkeypatch.setattr(batch,"DEVELOPMENT_PINS",{n:batch._hash(dev/n) for n in ["manifest.json","ct-original.nii.gz","source-metadata/uls-license.txt"]})
    return root,cp,op,bp


def test_complete_unitless_candidates_and_exact_readonly_replay(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch);before=trial._snapshot(args[0]);out=tmp_path/"package"
    report=batch.build_batch(*args,out)
    assert report["accepted"]==10 and report["qualified_training_rows"]==0
    assert batch.verify_batch(*args,out)["status"]=="passed"
    assert trial._snapshot(args[0])==before
    accepted=rows(out/"accepted.jsonl");assert len(accepted)==10
    assert accepted[0]["id"]=="sample-001" and accepted[-1]["id"]=="sample-010"
    for a in accepted:
        assert a["split"]=="train_candidate_only" and a["intended_split"]=="train"
        assert a["training_eligible"] is a["production_eligible"] is False
        assert a["reference"]["geometry"]["xyzt_units_raw"]==0
        assert a["reference"]["geometry"]["spacing_mm"] is None
        assert a["qa"]["question"]==trial.QUESTION
    for n in ["trl/candidates.jsonl","llamafactory/candidates.jsonl"]:
        text=(out/n).read_text();assert "bone_001" not in text and "reference_masks" not in text and "license" not in text
    assert not list(out.rglob("train.jsonl"))
    assert (out/"source-license.txt").read_text()=="SYNTHETIC LICENSE ORIGINAL TEXT"


def test_unavailable_cases_stay_partial_without_replacements(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch,partial=(2,8));out=tmp_path/"package";r=batch.build_batch(*args,out)
    assert (r["accepted"],r["rejected"],r["status"])==(8,2,"partial")
    assert len(rows(out/"decisions.jsonl"))==10
    assert [x["id"] for x in rows(out/"rejected.jsonl")]==["sample-003","sample-009"]
    assert batch.verify_batch(*args,out)["accepted"]==8


@pytest.mark.parametrize("which",["development","official_test"])
def test_all_suffixes_and_test_prefix_false_train_are_excluded(tmp_path,monkeypatch,which):
    ids=[f"bone_{100+i:05d}_lesion_01" for i in range(10)]
    ids[0]="bone_00002_lesion_99" if which=="development" else "bone_90000_lesion_99"
    args=make(tmp_path,monkeypatch,ids=ids);out=tmp_path/"package";r=batch.build_batch(*args,out)
    assert r["accepted"]==9
    d=rows(out/"decisions.jsonl")[0]
    assert ("development_prefix_all_suffixes" if which=="development" else "official_test_prefix") in d["reasons"]


def test_reencoded_gzip_development_voxel_alias_is_rejected(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch,alias_development=True);out=tmp_path/"package"
    first=json.loads((args[0]/"pairs.json").read_text())["pairs"][0]
    assert first["ct_sha256"]!=batch.DEVELOPMENT_PINS["ct-original.nii.gz"]
    assert batch.build_batch(*args,out)["accepted"]==9
    assert "development_CT_byte_or_native_voxel_alias" in rows(out/"decisions.jsonl")[0]["reasons"]


def test_all_members_of_duplicate_voxel_group_are_rejected(tmp_path,monkeypatch):
    same=np.full((5,7,3),321.,dtype=np.float32)
    args=make(tmp_path,monkeypatch,arrays={0:same,3:same});out=tmp_path/"package"
    assert batch.build_batch(*args,out)["accepted"]==8
    d=rows(out/"decisions.jsonl")
    assert all("batch_native_voxel_duplicate_group" in d[i]["reasons"] for i in (0,3))


@pytest.mark.parametrize("bad",["mask","grid"])
def test_individual_bad_reference_is_quarantined_without_relaxing_others(tmp_path,monkeypatch,bad):
    masks={0:np.full((5,7,3),.5,dtype=np.float32)} if bad=="mask" else None
    args=make(tmp_path,monkeypatch,masks=masks,shifts={0:1.} if bad=="grid" else None);out=tmp_path/"package"
    assert batch.build_batch(*args,out)["accepted"]==9
    assert rows(out/"decisions.jsonl")[0]["status"]=="quarantined"


def test_actual_png_benchmark_group_exclusion_is_executed(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch);out=tmp_path/"first";batch.build_batch(*args,out)
    image=out/rows(out/"accepted.jsonl")[0]["images"][0];info=quality.inspect_image(image)
    write(args[3],{"purpose":"evaluation_only","images":[{"sha256":info["sha256"],"pixel_sha256":info["pixel_sha256"]}]})
    monkeypatch.setattr(batch,"INPUT_PINS",batch.INPUT_PINS|{"benchmark":batch._hash(args[3])})
    calls=[];real=quality.exclude_benchmark_groups
    def spy(records,manifest):calls.append(len(records));return real(records,manifest)
    monkeypatch.setattr(quality,"exclude_benchmark_groups",spy)
    target=tmp_path/"second";r=batch.build_batch(*args,target)
    assert calls==[10] and r["accepted"]==9
    assert "benchmark_PNG_connected_group" in rows(target/"decisions.jsonl")[0]["reasons"]


@pytest.mark.parametrize("input_index",[1,2,3])
def test_frozen_input_fingerprint_change_fails(tmp_path,monkeypatch,input_index):
    args=make(tmp_path,monkeypatch);args[input_index].write_bytes(args[input_index].read_bytes()+b" ")
    with pytest.raises(batch.BatchError,match="fingerprint"):batch.build_batch(*args,tmp_path/"out")


def repin(out):
    manifest=json.loads((out/"manifest.json").read_text());files=trial._inventory(trial._snapshot(out));files.pop("manifest.json")
    manifest.update(files=files,fullset_sha256=trial._sha(trial._encoded(files)));write(out/"manifest.json",manifest)


@pytest.mark.parametrize("name",["accepted.jsonl","trl/candidates.jsonl","llamafactory/candidates.jsonl","images/sample-001.png","reference_masks/sample-001.png","source-license.txt"])
def test_package_tampering_or_adapter_leakage_fails_after_repinning(tmp_path,monkeypatch,name):
    args=make(tmp_path,monkeypatch);out=tmp_path/"package";batch.build_batch(*args,out);p=out/name
    if name.endswith("png"):
        with Image.open(p) as im:a=np.array(im)
        a[0,0]=(int(a[0,0])+1)%256;p.write_bytes(trial._png(a))
    else:p.write_bytes(p.read_bytes()+b"\nREFERENCE_MASK_OR_SOURCE_DIAGNOSIS_LEAK")
    repin(out)
    with pytest.raises(batch.BatchError,match="replay"):batch.verify_batch(*args,out)


def test_acquisition_additional_file_changes_frozen_package_identity(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch);out=tmp_path/"package";batch.build_batch(*args,out)
    (args[0]/"new-source-checkpoint.txt").write_text("changed source snapshot")
    with pytest.raises(batch.BatchError,match="replay"):batch.verify_batch(*args,out)


@pytest.mark.parametrize("mode",["existing","inside_acquisition","ancestor","alias","inside_development"])
def test_no_input_overlap_alias_or_overwrite(tmp_path,monkeypatch,mode):
    args=make(tmp_path,monkeypatch);out=tmp_path/"package"
    if mode=="existing":out.mkdir()
    elif mode=="inside_acquisition":out=args[0]/"package"
    elif mode=="ancestor":out=tmp_path
    elif mode=="alias":out.symlink_to(args[0],target_is_directory=True)
    else:out=batch.DEVELOPMENT_ROOT/"package"
    with pytest.raises(ValueError):batch.build_batch(*args,out)


def test_nonterminal_checkpoint_never_creates_candidates(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch);p=args[0]/"pairs.json";a=json.loads(p.read_text());a["status"]="frozen_not_started";write(p,a)
    with pytest.raises(batch.BatchError,match="terminal"):batch.build_batch(*args,tmp_path/"package")


def test_contract_pins_unchanged_old_recipe_and_no_public_fixture_bypass(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch)
    assert batch.contract()["dependency_sha256"]["uls_voi_trial.py"]==batch._hash(Path(trial.__file__))
    with pytest.raises(TypeError):batch.build_batch(*args,tmp_path/"out",synthetic_fixture=True)


def overlay(args,monkeypatch,*,unknown=False):
    root=args[0];summary=json.loads((root/"pairs.json").read_text());ledger=json.loads((root/"http-ledger.json").read_text())
    base=summary["pairs"][0];assert base["status"]=="partial_or_unavailable"
    label=ledger["attempts"][2];label.update(status="interrupted_unknown" if unknown else "known_error_no_retry",http_status=None if unknown else 403,
                                          unknown_reserved_body_bytes=100 if unknown else 0)
    write(root/"http-ledger.json",ledger)
    ac={"base_pairs_sha256":batch._hash(root/"pairs.json"),"base_HTTP_ledger_sha256":batch._hash(root/"http-ledger.json")}
    write(root/"additional-label-adapter.json",ac);adapter_sha=batch._hash(root/"additional-label-adapter.json")
    worker=root/"label-continuation/recover.py";worker.parent.mkdir();worker.write_text("# SYNTHETIC NON-EXECUTED OVERLAY")
    monkeypatch.setattr(batch,"ADAPTER_CONTRACT_SHA256",adapter_sha);monkeypatch.setattr(batch,"ADAPTER_IMPL_SHA256",batch._hash(worker))
    old_dir=root/Path(base["ct_path"]).parent;new_dir=root/"label-continuation/newpairs/synthetic";new_dir.mkdir(parents=True)
    for n in ("mask-original.nii.gz","label-original.zip"):shutil.copyfile(old_dir/n,new_dir/n)
    blob=(new_dir/"label-original.zip").read_bytes();receipt=json.loads((old_dir/"receipt.json").read_text());candidate=json.loads(args[1].read_text())["candidates"][0]
    raw_url="https://raw.githubusercontent.com/DIAGNijmegen/ULS23/main/"+candidate["label_git_blob"]["repository_path"]
    new=base|{"status":batch.ACQUIRED,"base_status":base["status"],"resolution":"official_raw_identical_Gitblob_after_known_API403",
        "mask_path":str((new_dir/"mask-original.nii.gz").relative_to(root)),"mask_sha256":batch._hash(new_dir/"mask-original.nii.gz"),
        "receipt_path":str((new_dir/"receipt.json").relative_to(root)),"reason":None}
    receipt.update(source_contract_sha256=batch.ACQUISITION_CONTRACT_SHA256,contract_sha256=adapter_sha,adapter_contract_sha256=adapter_sha,
                   base_pairs_sha256=ac["base_pairs_sha256"])
    receipt["mask"].update(path=new["mask_path"],raw_attempt=1,raw_url=raw_url,original_ZIP_path=str((new_dir/"label-original.zip").relative_to(root)))
    write(new_dir/"receipt.json",receipt)
    raw_attempt={"index":1,"candidate_id":candidate["source_lesion_id"],"stage":"mask-original-raw-identical-Gitblob","status":"completed",
        "body_sha256":trial._sha(blob),"trace_sha256":"a"*64,"observed_body_bytes":len(blob),"http_status":200,"url":raw_url}
    write(root/"label-continuation/http-ledger.json",{"contract_sha256":adapter_sha,"attempts":[raw_attempt]})
    resolved={"base_pairs_sha256":ac["base_pairs_sha256"],"base_contract_sha256":batch.ACQUISITION_CONTRACT_SHA256,
        "adapter_contract_sha256":adapter_sha,"adapter_implementation_sha256":batch._hash(worker),
        "adapter_ledger_sha256":batch._hash(root/"label-continuation/http-ledger.json"),"pairs":[new]+summary["pairs"][1:],
        "status":"resolved_partial_collection","contract_sha256":batch.ACQUISITION_CONTRACT_SHA256,"implementation_sha256":batch.ACQUISITION_IMPL_SHA256,
        "qualified_training_rows":0,"training_started":False,"usage":{"calls":31,"observed_body_bytes":9999}}
    write(root/"resolved-pairs.json",resolved)


def test_explicit_known403_overlay_recovers_same_git_blob_without_mutating_parent(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch,partial=(0,));parent=(args[0]/"pairs.json").read_bytes();overlay(args,monkeypatch)
    out=tmp_path/"package";assert batch.build_batch(*args,out)["accepted"]==10
    assert batch.verify_batch(*args,out)["accepted"]==10
    assert (args[0]/"pairs.json").read_bytes()==parent


def test_unknown_overlay_cannot_become_a_success(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch,partial=(0,));overlay(args,monkeypatch,unknown=True)
    with pytest.raises(batch.BatchError,match="unknown"):batch.build_batch(*args,tmp_path/"package")


def test_overlay_frozen_CT_paths_cannot_change(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch,partial=(0,));overlay(args,monkeypatch);p=args[0]/"resolved-pairs.json";a=json.loads(p.read_text())
    a["pairs"][0]["ct_path"]=a["pairs"][1]["ct_path"];write(p,a)
    with pytest.raises(batch.BatchError,match="CT/source"):batch.build_batch(*args,tmp_path/"package")


def test_portable_originals_do_not_require_http_payload_cache(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch);shutil.rmtree(args[0]/"http");out=tmp_path/"package"
    assert batch.build_batch(*args,out)["accepted"]==10
    assert batch.verify_batch(*args,out)["status"]=="passed"


def test_duplicate_CT_with_unavailable_mask_rejects_whole_voxel_group(tmp_path,monkeypatch):
    same=np.full((5,7,3),321.,dtype=np.float32)
    args=make(tmp_path,monkeypatch,arrays={0:same,3:same},partial=(3,));out=tmp_path/"package"
    assert batch.build_batch(*args,out)["accepted"]==8
    assert all("batch_native_voxel_duplicate_group" in rows(out/"decisions.jsonl")[i]["reasons"] for i in (0,3))


def test_failed_known403_overlay_keeps_original_partial_and_all_decisions(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch,partial=(0,));overlay(args,monkeypatch)
    base=json.loads((args[0]/"pairs.json").read_text());p=args[0]/"resolved-pairs.json";value=json.loads(p.read_text())
    value["pairs"][0]=base["pairs"][0]|{"adapter_status":"known_error_no_retry","adapter_reason":"synthetic raw 404"};write(p,value)
    out=tmp_path/"package";assert batch.build_batch(*args,out)["accepted"]==9
    assert len(rows(out/"decisions.jsonl"))==10


def test_frozen_candidate_metadata_cannot_grow_an_eleventh_replacement(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch);p=args[1];value=json.loads(p.read_text());value["candidates"].append(value["candidates"][-1]|{"rank":11})
    write(p,value);monkeypatch.setattr(batch,"INPUT_PINS",batch.INPUT_PINS|{"candidates":batch._hash(p)})
    with pytest.raises(batch.BatchError,match="count/order"):batch.build_batch(*args,tmp_path/"package")


def test_nonempty_wrong_mask_zip_cannot_be_used_as_source_label(tmp_path,monkeypatch):
    args=make(tmp_path,monkeypatch);a=json.loads((args[0]/"pairs.json").read_text())["pairs"][0]
    p=(args[0]/a["mask_path"]).parent/"label-original.zip";p.write_bytes(p.read_bytes()+b"wrong source ZIP")
    out=tmp_path/"package";assert batch.build_batch(*args,out)["accepted"]==9
    assert rows(out/"decisions.jsonl")[0]["status"]=="quarantined"
