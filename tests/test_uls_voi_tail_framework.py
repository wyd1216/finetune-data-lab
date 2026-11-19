"""Synthetic contracts for the independent full-range framework acceptance.

No downloaded source, real processor/model, network or real worker runs here.
"""
import copy
import importlib
import json
from pathlib import Path
import socket
import sys
from types import ModuleType, SimpleNamespace

import pytest

from finetune_data_lab import uls_voi_tail_framework as module
from test_uls_voi_seeded_framework import fixture, seed, valid_result as seeded_result, QUESTION, lines


def valid_result(tmp_path, framework="trl"):
    result, receipt = seeded_result(tmp_path)
    result.update(version=module.VERSION, framework=framework)
    result["code_files"] = receipt["code_files"] = {n: "a"*64 for n in module.IMPLEMENTATIONS}
    receipt["adapter_batch_sha256"][framework] = copy.deepcopy(receipt["adapter_batch_sha256"]["trl"])
    path = tmp_path / framework / "clearly-synthetic-runtime.py"
    path.parent.mkdir(exist_ok=True); path.write_text("# synthetic runtime provenance, no implementation acceptance\n")
    result["runtime_python_files"] = {str(path): module._sha(path)}
    result["versions"] = {n: "synthetic" for n in ("python", "torch", "transformers", "datasets", "Pillow", "tokenizers", framework)}
    result["offline_guard"] = {"network_blocked": True, "model_backends_blocked": True,
        "child_subprocesses_blocked": True, "attempts": []}
    return result, receipt


@pytest.mark.parametrize("framework", ["trl", "llamafactory"])
def test_new_version_checks_all_nine_exact_order_tail_and_point_tokens(tmp_path, framework):
    result, receipt = valid_result(tmp_path, framework)
    module._validate_worker_result(result, framework, receipt, "a"*64)
    assert [r["samples"] for r in result["original"]["batches"]] == [4,4,1]


@pytest.mark.parametrize("mutation", ["old_version", "tail", "point", "point_tokens", "prompt", "tokens", "order", "pixels", "profile", "runtime", "runtime_change", "versions", "guard", "mask"])
def test_no_old_contract_or_partial_framework_proof_is_accepted(tmp_path, mutation):
    result, receipt = valid_result(tmp_path)
    if mutation == "old_version": result["version"] = "uls-source-seeded-framework-preprocessing-1"
    elif mutation == "tail": result["original"]["batches"].pop()
    elif mutation == "point": result["original"]["batches"][0]["localization_geometry"]["rows"][0]["seed_geometry"] = {}
    elif mutation == "point_tokens": result["per_example_tokens"][0]["seed_prompt_verified"] = False
    elif mutation == "prompt": result["original"]["prompt_mask_verified"] = False
    elif mutation == "tokens": result["per_example_tokens"][0]["actual_supervised_tokens"] += 1
    elif mutation == "order": result["original"]["batches"][0]["localization_geometry"]["rows"].reverse()
    elif mutation == "pixels": result["original"]["batches"][0]["localization_geometry"]["rows"][0]["maximum_absolute_pixel_error"] = .1
    elif mutation == "profile": result["original"]["localization_geometry"]["profile"]["crop"] = True
    elif mutation == "runtime": result["runtime_python_files"] = {}
    elif mutation == "runtime_change": Path(next(iter(result["runtime_python_files"]))).write_text("changed")
    elif mutation == "versions": result["versions"].pop("transformers")
    elif mutation == "guard": result["offline_guard"]["attempts"].append("network")
    elif mutation == "mask": result["negative_controls"].pop("off_target_point_rejected")
    with pytest.raises(ValueError): module._validate_worker_result(result, "trl", receipt, "a"*64)


def input_fixture(tmp_path, monkeypatch):
    from finetune_data_lab import framework_validation
    paths=[]
    for name, directory in (("acq",True),("candidates",False),("split",False),("v8",False),
            ("parent",True),("seeded",True),("tail",True),("processor",True)):
        path=tmp_path/name
        if directory:
            path.mkdir(); (path/"data").write_text(name)
        else: path.write_text(name)
        paths.append(path)
    code={name:"a"*64 for name in module.IMPLEMENTATIONS}
    monkeypatch.setattr(module,"_implementation_hashes",lambda:code)
    monkeypatch.setattr(framework_validation,"_processor_hashes",module._pins)
    dev=tmp_path/"development-original";dev.write_text("fixed")
    exe=tmp_path/"venv/bin/python";exe.parent.mkdir(parents=True);exe.symlink_to(sys.executable)
    receipt={"code_files":copy.deepcopy(code),"input_pins":module._input_pins(*paths[:7]),
        "processor_files":module._pins(paths[7]),"development_reference_files":{str(dev):module._sha(dev)},
        "executables":{"trl":str(exe),"llamafactory":str(exe)},
        "executables_sha256":{"trl":module._sha(exe),"llamafactory":module._sha(exe)}}
    return paths, receipt, dev


@pytest.mark.parametrize("which",range(8))
def test_eight_input_lineage_source_both_parents_new_package_and_processor(tmp_path, monkeypatch, which):
    paths,receipt,_=input_fixture(tmp_path,monkeypatch)
    module._worker_inputs(tuple(paths),receipt)
    p=paths[which]/"data" if paths[which].is_dir() else paths[which]
    p.write_text("changed")
    with pytest.raises(ValueError,match="inputs changed"):module._worker_inputs(tuple(paths),receipt)


def test_external_original_and_implementation_are_pinned(tmp_path,monkeypatch):
    paths,receipt,dev=input_fixture(tmp_path,monkeypatch)
    dev.write_text("changed")
    with pytest.raises(ValueError,match="development"):module._worker_inputs(tuple(paths),receipt)
    dev.write_text("fixed");receipt["code_files"]["uls_voi_tail_framework.py"]="b"*64
    with pytest.raises(ValueError,match="implementation"):module._worker_inputs(tuple(paths),receipt)


@pytest.mark.parametrize("operation", ["connect","connect_ex","create_connection","subprocess_run","subprocess_popen","backend_import","backend_construct"])
def test_offline_guard_rejects_even_caught_forbidden_attempts(monkeypatch,operation):
    loaded=ModuleType("finetune_data_lab.codex_backend")
    class Runner:
        def __init__(self):pass
    loaded.CodexRunner=Runner
    if operation == "backend_import":monkeypatch.delitem(sys.modules,"finetune_data_lab.codex_backend",raising=False)
    else:monkeypatch.setitem(sys.modules,"finetune_data_lab.codex_backend",loaded)
    with pytest.raises(ValueError,match="forbidden"):
        with module._offline_guard():
            with pytest.raises(RuntimeError,match="forbids"):
                if operation == "connect":
                    with socket.socket() as sock:sock.connect(("127.0.0.1",1))
                elif operation == "connect_ex":
                    with socket.socket() as sock:sock.connect_ex(("127.0.0.1",1))
                elif operation == "create_connection":socket.create_connection(("127.0.0.1",1))
                elif operation == "subprocess_run":module.subprocess.run([sys.executable,"-c","pass"])
                elif operation == "subprocess_popen":module.subprocess.Popen([sys.executable,"-c","pass"])
                elif operation == "backend_import":importlib.import_module("finetune_data_lab.codex_backend")
                else:Runner()
    assert Runner.__init__.__name__ == "__init__"


def test_loader_keeps_control_and_display_statistics_out_of_both_prompts(tmp_path):
    package=fixture(tmp_path)
    (package/"control-images").mkdir();(package/"control-images/old.png").write_bytes(b"SIDECAR ONLY")
    (package/"display-receipt.json").write_text('{"PRIVATE":"mask-range-statistics"}')
    before=module._pins(package)
    cases=module._view(package,tmp_path/"view",question=QUESTION)
    assert len(cases)==9 and module._pins(package)==before
    assert not (tmp_path/"view/control-images").exists()
    for framework in ("trl","llamafactory"):
        rows=module._rows(tmp_path/"view"/framework/"train.jsonl")
        assert all(len(row["images"])==1 for row in rows)
        raw=json.dumps(rows)
        assert all(s not in raw for s in ("PRIVATE","control-images","display-receipt","source_k","reference_mask"))


@pytest.mark.parametrize("size,timeout",[(0,1),(True,1),(1,0),(1,float("nan")),(1,float("inf"))])
def test_invalid_limits_do_not_dispatch(size,timeout):
    with pytest.raises(ValueError,match="limits"):
        module.validate_tail_frameworks(*([None]*11),batch_size=size,timeout=timeout)


def setup_dispatch(tmp_path,monkeypatch):
    from finetune_data_lab import uls_voi_batch, framework_validation
    # Tail module is under parallel implementation; the synthetic contract here
    # supplies only its public interface, never imports or runs a real source.
    source=ModuleType("finetune_data_lab.uls_voi_tail_display")
    source.QUESTION=QUESTION
    verifications=[]
    source.verify_tail_display=lambda *args:verifications.append(args) or {"status":"passed","accepted":9}
    monkeypatch.setitem(sys.modules,"finetune_data_lab.uls_voi_tail_display",source)
    package=fixture(tmp_path)
    paths=[]
    for name,directory in (("acq",True),("candidates",False),("split",False),("v8",False),
            ("parent",True),("seeded",True)):
        p=tmp_path/name
        if directory:p.mkdir();(p/"data").write_text(name)
        else:p.write_text("{}")
        paths.append(p)
    (paths[5]/"manifest.json").write_text('{"synthetic":true}')
    processor=tmp_path/"processor";processor.mkdir();(processor/"data").write_text("processor")
    paths.extend((package,processor))
    dev=tmp_path/"dev";dev.mkdir();(dev/"data").write_text("fixed")
    monkeypatch.setattr(uls_voi_batch,"DEVELOPMENT_ROOT",dev)
    monkeypatch.setattr(uls_voi_batch,"DEVELOPMENT_PINS",{"data":module._sha(dev/"data")})
    monkeypatch.setattr(framework_validation,"_processor_hashes",module._pins)
    code={n:"a"*64 for n in module.IMPLEMENTATIONS}
    monkeypatch.setattr(module,"_implementation_hashes",lambda:code)
    exe=tmp_path/"venv/bin/python";exe.parent.mkdir(parents=True);exe.symlink_to(sys.executable)
    commands=[]
    def reply(command,**kwargs):
        commands.append(command)
        assert kwargs["env"]["TRANSFORMERS_OFFLINE"]=="1" and kwargs["env"]["HF_HUB_OFFLINE"]=="1"
        assert "finetune_data_lab.uls_voi_tail_framework" in command
        receipt_path=Path(command[command.index("--receipt")+1]);receipt=json.loads(receipt_path.read_text())
        framework=command[command.index("--worker")+1]
        result,_=valid_result(tmp_path,framework)
        result.update(code_files=code,processor_files=receipt["processor_files"],worker_inputs_sha256=module._sha(receipt_path))
        for batch,sha in zip(result["original"]["batches"],receipt["adapter_batch_sha256"][framework],strict=True):
            batch["adapter_rows_sha256"]=sha
            for row in batch["localization_geometry"]["rows"]:row.update(receipt["case_geometry"][row["sample_id"]])
        result["original"]["localization_geometry"]["rows"]=[r for b in result["original"]["batches"] for r in b["localization_geometry"]["rows"]]
        module._write(Path(command[command.index("--output")+1]),result)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(module.subprocess,"run",reply)
    return tuple(paths),exe,commands,verifications,source


def test_parent_dispatches_exact_two_new_workers_then_saved_verify_and_resume_dispatch_zero(tmp_path,monkeypatch):
    paths,exe,commands,verifications,_=setup_dispatch(tmp_path,monkeypatch)
    output=tmp_path/"framework-output"
    report=module.validate_tail_frameworks(*paths,output,exe,exe)
    assert report["accepted"]==9 and report["formal_training_rows_created"]==0
    assert len(commands)==2 and all(c[0]==str(exe) for c in commands)
    assert all(args==paths[:7] for args in verifications)
    assert set(module._pins(output))==module.OUTPUT_FILES
    monkeypatch.setattr(module.subprocess,"run",lambda *a,**k:pytest.fail("saved verification may not dispatch"))
    assert module.verify_tail_frameworks(*paths,output)==report
    assert module.validate_tail_frameworks(*paths,output,exe,exe)==report


@pytest.mark.parametrize("mutation",["tail","source","seeded","processor","receipt","report","extra","missing","runtime","batch_size","interpreter"])
def test_corrupt_or_partial_saved_acceptance_never_replays_workers(tmp_path,monkeypatch,mutation):
    paths,exe,_,_,_=setup_dispatch(tmp_path,monkeypatch)
    output=tmp_path/"framework-output"
    module.validate_tail_frameworks(*paths,output,exe,exe)
    monkeypatch.setattr(module.subprocess,"run",lambda *a,**k:pytest.fail("corrupt output must not dispatch"))
    kwargs={}
    if mutation in ("source","seeded","processor"):
        (paths[{"source":0,"seeded":5,"processor":7}[mutation]]/"data").write_text("changed")
    elif mutation == "extra":(output/"unexpected.json").write_text("{}")
    elif mutation == "missing":(output/"llamafactory.json").unlink()
    elif mutation == "runtime":(tmp_path/"trl/clearly-synthetic-runtime.py").write_text("changed")
    elif mutation == "batch_size":kwargs["batch_size"]=3
    elif mutation == "interpreter":kwargs["trl_python"]=sys.executable
    else:
        path=output/{"tail":"trl.json","receipt":"worker-inputs.json","report":"report.json"}[mutation]
        value=json.loads(path.read_text())
        if mutation == "tail":value["original"]["batches"].pop()
        elif mutation == "receipt":value["accepted"]=8
        else:value["accepted"]=8
        module._write(path,value)
    with pytest.raises(ValueError):module.verify_tail_frameworks(*paths,output,**kwargs)


def test_failed_worker_is_preserved_and_not_resumed(tmp_path,monkeypatch):
    paths,exe,_,_,_=setup_dispatch(tmp_path,monkeypatch)
    monkeypatch.setattr(module.subprocess,"run",lambda *a,**k:SimpleNamespace(returncode=2))
    output=tmp_path/"framework-output"
    with pytest.raises(RuntimeError,match="failed"):module.validate_tail_frameworks(*paths,output,exe,exe)
    assert (output/"worker-inputs.json").is_file() and (output/"trl.log").is_file()
    monkeypatch.setattr(module.subprocess,"run",lambda *a,**k:pytest.fail("failed output cannot repurchase worker"))
    with pytest.raises(ValueError,match="incomplete"):module.validate_tail_frameworks(*paths,output,exe,exe)
