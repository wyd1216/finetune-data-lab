"""Model-free, evaluation-only CT adapter acceptance in real framework environments.

The public orchestrator verifies the source/reference/trial. Lightweight workers
only materialize verified eval adapters in temporary loader views; no model or
trainer is created and no formal train split is written to the published trial.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

VERSION = "spine-evaluation-framework-preprocessing-1"


def _python_executable(value):
    # Resolving the final symlink loses pyvenv.cfg discovery and silently runs
    # the system interpreter. Preserve the explicitly selected venv executable.
    path=Path(os.path.abspath(value))
    if not path.is_file() or not os.access(path,os.X_OK):
        raise ValueError("Framework interpreter must be an executable file")
    return str(path)
IMPLEMENTATIONS = ("spine_trial_framework.py", "framework_validation.py", "localization_framework.py")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _implementation_hashes():
    return {name:_sha(Path(__file__).with_name(name)) for name in IMPLEMENTATIONS}


def validate_implementation_pins(expected, observed):
    """Pure comparison of every implementation executed by a framework worker."""
    import re
    if (not isinstance(expected,dict) or not isinstance(observed,dict)
            or set(expected)!=set(IMPLEMENTATIONS) or set(observed)!=set(IMPLEMENTATIONS)
            or any(not isinstance(v,str) or not re.fullmatch(r"[0-9a-f]{64}",v)
                   for v in (*expected.values(),*observed.values())) or expected!=observed):
        raise ValueError("Framework implementation bytes changed")


def _worker_inputs(trial,processor_path,receipt):
    from .framework_validation import _processor_hashes
    validate_implementation_pins(receipt["code_files"],_implementation_hashes())
    if (_pins(trial)!=receipt["trial_files"] or _processor_hashes(processor_path)!=receipt["processor_files"]):
        raise ValueError("Worker inputs changed after parent validation")


def _output_path(output,inputs):
    """Reject aliases before any directory, receipt or log can be created."""
    output=Path(output).absolute()
    if any(path.is_symlink() for path in (output,*output.parents)):
        raise ValueError("Framework output path contains a symlink")
    output=output.resolve(strict=False)
    if output.exists():
        raise ValueError("Framework output must be a new directory")
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in inputs):
        raise ValueError("Framework output overlaps evidence or processor")
    return output


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+"\n")


def _contained(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("Unsafe trial input path")
    path = root/relative
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Trial input must be a contained regular file")
    return path


def _view(trial, scratch, *, question):
    """Verify adapter correspondence, then make a temporary loader-only train view."""
    from PIL import Image
    trial, scratch = Path(trial), Path(scratch)
    samples = _rows(trial/"accepted.jsonl")
    trl, factory = _rows(trial/"trl/eval.jsonl"), _rows(trial/"llamafactory/eval.jsonl")
    if not samples or not len(samples)==len(trl)==len(factory):
        raise ValueError("Eval adapters must cover every accepted example")
    scratch.mkdir(exist_ok=False)
    cases=[]
    for sample, trow, frow in zip(samples,trl,factory,strict=True):
        paths=sample["images"]
        if (sample.get("split")!="development_evaluation_only" or sample.get("training_eligible") is not False
                or not isinstance(paths,list) or len(paths)!=1 or not isinstance(paths[0],str)
                or not paths[0].startswith("images/") or sample.get("question")!=question):
            raise ValueError("Only clean one-image evaluation examples are supported")
        expected_t={"prompt":[{"role":"user","content":[{"type":"image"},{"type":"text","text":sample["question"]}]}],
                    "completion":[{"role":"assistant","content":[{"type":"text","text":sample["answer"]}]}],"images":paths}
        expected_f={"conversations":[{"from":"human","value":"<image>"+sample["question"]},
                                     {"from":"gpt","value":sample["answer"]}],"images":paths}
        if trow!=expected_t or frow!=expected_f:
            raise ValueError("Eval adapter order, image, question or answer differs")
        source=_contained(trial,paths[0])
        target=scratch/paths[0];target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(source.read_bytes())
        with Image.open(source) as image:
            image.load()
            if image.format!="PNG" or image.getexif().get(274) not in (None,1):
                raise ValueError("CT eval input must be an unrotated PNG")
            width,height=image.size
        reference=sample["reference_only"]
        box=reference["pixel_bbox"]
        if (not isinstance(box,list) or len(box)!=4 or any(type(v) is not int for v in box)
                or not 0<=box[0]<box[2]<=width or not 0<=box[1]<box[3]<=height):
            raise ValueError("Invalid original CT mask edge box")
        dims=[width,height,width,height]
        normalized=[v*1000//d if i<2 else (v*1000+d-1)//d for i,(v,d) in enumerate(zip(box,dims,strict=True))]
        answer=json.loads(sample["answer"])
        if (not isinstance(answer,list) or len(answer)!=4 or any(type(v) is not int for v in answer)
                or answer!=normalized or reference["normalized_bbox"]!=normalized):
            raise ValueError("CT eval answer changed outward edge quantization")
        geometry={"original_size":{"width":width,"height":height},"processed_size":{"width":896,"height":896},
            "pixel_bbox":box,"normalized_bbox":normalized,"coordinate_convention":"original pixel outer edges; nonzero mask max+1",
            "source_bbox_in_processed_space":[v*896/d for v,d in zip(box,dims,strict=True)],
            "normalized_bbox_in_processed_space":[v*896/1000 for v in normalized],
            "outward_coverage":True,"quantization_verified":True,"resized_coordinate_consistency_verified":True}
        cases.append({"sample_id":sample["id"],"image_path":target,"image_sha256":_sha(source),
            "annotation_sha256":reference["mask_sha256"],"geometry":geometry})
    for name, rows in (("trl",trl),("llamafactory",factory)):
        (scratch/name).mkdir()
        (scratch/name/"train.jsonl").write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows))
    _write(scratch/"dataset_info.json",{"medical_vqa_train":{"file_name":"llamafactory/train.jsonl","formatting":"sharegpt",
        "columns":{"messages":"conversations","images":"images"},
        "tags":{"role_tag":"from","content_tag":"value","user_tag":"human","assistant_tag":"gpt"}}})
    return cases


def _pins(trial):
    return {p.relative_to(trial).as_posix():_sha(p) for p in sorted(trial.rglob("*")) if p.is_file()}


def _worker(framework,trial,processor_path,receipt_path,scratch,batch_size):
    from .framework_validation import (_load_processor,_versions,_processor_hashes,_trl_check,_factory_check,
        _batched_real_export,_synthetic_package,_check_batch,_check_order)
    from .localization_framework import configure_localization_profile,validate_localization_batch
    receipt=json.loads(receipt_path.read_text())
    receipt_sha256=_sha(receipt_path)
    if (receipt.get("version")!=VERSION or receipt.get("purpose")!="evaluation_only"
            or receipt.get("batch_size")!=batch_size):
        raise ValueError("Worker receipt purpose/version/batch differs")
    _worker_inputs(trial,processor_path,receipt)
    cases=_view(trial,scratch/"loader-view",question=receipt["common_question"])
    processor=_load_processor(processor_path)
    profile=configure_localization_profile(processor,cases)
    if framework=="trl":
        checker=lambda package,proc,limit,**kwargs:_trl_check(package,proc,limit,**kwargs)
    elif framework=="llamafactory":
        checker=lambda package,proc,limit,**kwargs:_factory_check(package,proc,limit,scratch/"lf",**kwargs)
    else:
        raise ValueError("Unknown framework")
    original=_batched_real_export(checker,scratch/"loader-view",processor,len(cases),batch_size,
        localization_cases=cases,localization_profile=profile,framework=framework)
    fixture=_synthetic_package(scratch/"clearly-synthetic-control")
    batch,expected,images=checker(fixture,processor,3)
    synthetic=_check_batch(batch,expected,processor,images);_check_order(batch)
    controls={}
    bad=copy.deepcopy(batch);bad["labels"][0,0]=bad["input_ids"][0,0]
    try:
        _check_batch(bad,expected,processor,images)
    except ValueError:
        controls["prompt_supervision_error_rejected"]=True
    else:
        raise ValueError("Prompt supervision negative control was accepted")
    bad=copy.deepcopy(batch)
    for key in ("input_ids","labels","attention_mask"):
        bad[key]=bad[key][:,:3]
    try:
        _check_batch(bad,expected,processor,images)
    except ValueError:
        controls["truncation_rejected"]=True
    else:
        raise ValueError("Truncation negative control was accepted")
    real,_,_=checker(scratch/"loader-view",processor,min(batch_size,len(cases)))
    real["pixel_values"]=real["pixel_values"].flip(-1)
    try:
        validate_localization_batch(real,processor,cases[:min(batch_size,len(cases))],profile)
    except ValueError:
        controls["spatial_flip_rejected"]=True
    else:
        raise ValueError("Spatial flip negative control was accepted")
    _worker_inputs(trial,processor_path,receipt)
    if _sha(receipt_path)!=receipt_sha256:
        raise ValueError("Worker receipt bytes changed")
    return {"version":VERSION,"status":"passed","framework":framework,"versions":_versions(),
        "original_split":"development_evaluation_only","temporary_loader_split_name":"train",
        "formal_training_rows_created":0,"training_started":False,"model_weights_loaded":False,
        "original":original,"clearly_synthetic_control":synthetic,"multi_image_order_verified":True,
        "negative_controls":controls,"processor_files":receipt["processor_files"],
        "code_files":receipt["code_files"],"worker_inputs_sha256":receipt_sha256,
        "annotation_sha256_meaning":"derived CT-aligned source mask PNG SHA, not a tumor contour or clinical truth",
        "medical_accuracy":"not_established","visual_answerability":"not_independently_verified"}


def validate_trial_frameworks(source,reference,trial,processor,output,trl_python,llamafactory_python,*,batch_size=2,timeout=600):
    from .spine_trial import verify_trial, QUESTION
    from .framework_validation import _processor_hashes
    if type(batch_size) is not int or batch_size<1 or timeout<1:
        raise ValueError("Invalid framework limits")
    source,reference,trial,processor=map(lambda p:Path(p).resolve(strict=True),(source,reference,trial,processor))
    output=_output_path(output,(source,reference,trial,processor))
    code_files=_implementation_hashes()
    parent_verification=verify_trial(source,reference,trial)
    validate_implementation_pins(code_files,_implementation_hashes())
    output.mkdir(exist_ok=False)
    before=_pins(trial)
    receipt={"version":VERSION,"trial_files":before,"processor_files":_processor_hashes(processor),
        "code_files":code_files,"purpose":"evaluation_only","batch_size":batch_size,"common_question":QUESTION,
        "source_manifest_sha256":_sha(source/"manifest.json"),
        "reference_manifest_sha256":_sha(reference/"manifest.json"),
        "trial_manifest_sha256":_sha(trial/"manifest.json"),
        "parent_verification_sha256":hashlib.sha256(json.dumps(parent_verification,sort_keys=True,
            ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest(),
        "parent_verification_status":parent_verification.get("status")}
    if receipt["parent_verification_status"]!="passed":
        raise ValueError("Parent trial verification did not pass")
    receipt_path=output/"worker-inputs.json";_write(receipt_path,receipt)
    receipt_sha256=_sha(receipt_path)
    results={}
    for name,python in (("trl",trl_python),("llamafactory",llamafactory_python)):
        _worker_inputs(trial,processor,receipt)
        if _sha(receipt_path)!=receipt_sha256:
            raise ValueError("Parent receipt bytes changed")
        env=os.environ.copy()
        env.update(PYTHONPATH=str(Path(__file__).resolve().parents[1]),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",CUDA_VISIBLE_DEVICES="")
        with tempfile.TemporaryDirectory(prefix=".spine-eval-"+name+"-",dir=output) as temp:
            command=[_python_executable(python),"-m","finetune_data_lab.spine_trial_framework","--worker",name,
                "--trial",str(trial),"--processor",str(processor),"--receipt",str(receipt_path),"--scratch",temp,
                "--output",str(output/(name+".json")),"--batch-size",str(batch_size)]
            with (output/(name+".log")).open("w") as log:
                process=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
            if process.returncode:
                raise RuntimeError(f"{name} preprocessing failed; inspect {output/(name+'.log')}")
        results[name]=json.loads((output/(name+".json")).read_text())
        _worker_inputs(trial,processor,receipt)
        if (results[name]["status"]!="passed" or results[name].get("framework")!=name
                or results[name].get("code_files")!=receipt["code_files"]
                or results[name].get("worker_inputs_sha256")!=receipt_sha256):
            raise ValueError("Framework did not pass")
    verify_trial(source,reference,trial)
    _worker_inputs(trial,processor,receipt)
    if (_sha(receipt_path)!=receipt_sha256 or _sha(source/"manifest.json")!=receipt["source_manifest_sha256"]
            or _sha(reference/"manifest.json")!=receipt["reference_manifest_sha256"]):
        raise ValueError("Parent validation receipt or source/reference manifest changed")
    if before!=_pins(trial) or _processor_hashes(processor)!=receipt["processor_files"]:
        raise ValueError("Framework validation mutated its inputs")
    result={"version":VERSION,"status":"passed","scope":"actual CPU preprocessing of evaluation-only anatomy engineering examples",
        "frameworks":results,"original_split":"development_evaluation_only","formal_training_rows_created":0,
        "training_started":False,"model_weights_loaded":False,"input_files_unchanged":True,
        "trial_manifest_sha256":_sha(trial/"manifest.json"),"worker_inputs_sha256":_sha(receipt_path),
        "medical_accuracy":"not_established","visual_answerability":"not_independently_verified"}
    _write(output/"report.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=("trl","llamafactory"))
    for name in ("source","reference","trial","processor","output","receipt","scratch","trl-python","llamafactory-python"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--batch-size",type=int,default=2)
    args=parser.parse_args()
    if args.worker:
        result=_worker(args.worker,args.trial,args.processor,args.receipt,args.scratch,args.batch_size)
        _write(args.output,result)
    else:
        result=validate_trial_frameworks(args.source,args.reference,args.trial,args.processor,args.output,args.trl_python,
            args.llamafactory_python,batch_size=args.batch_size)
    print(json.dumps({"status":result["status"],"training_started":False}))


if __name__=="__main__":
    main()
