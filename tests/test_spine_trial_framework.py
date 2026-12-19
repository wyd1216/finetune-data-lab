"""Synthetic adapter checks only; real framework acceptance runs separately."""
import copy
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image
import pytest

from finetune_data_lab import spine_trial_framework as framework
from finetune_data_lab.spine_trial import QUESTION


def test_framework_python_keeps_virtual_environment_symlink(tmp_path):
    executable=tmp_path/'venv/bin/python'
    executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    assert framework._python_executable(executable)==str(executable)
    assert Path(framework._python_executable(executable)).is_symlink()


def test_framework_python_requires_an_executable(tmp_path):
    path=tmp_path/'not-a-python';path.write_text('clearly synthetic')
    with pytest.raises(ValueError,match='executable'):
        framework._python_executable(path)


def lines(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def snapshot(root):
    return {p.relative_to(root).as_posix():(p.read_bytes(),p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file()}


def fixture(tmp_path):
    trial=tmp_path/'formal-evaluation';trial.mkdir()
    accepted=[];trl=[];factory=[]
    for index,color in enumerate(((10,20,30),(90,100,110))):
        relative=f'images/clean-{index}.png';path=trial/relative;path.parent.mkdir(exist_ok=True)
        Image.new('RGB',(7,5),color).save(path)
        mask_rel=f'reference_masks/PRIVATE-{index}.png';mask_path=trial/mask_rel;mask_path.parent.mkdir(exist_ok=True)
        mask=Image.new('L',(7,5),0);mask.paste(255,(1,1,6,4));mask.save(mask_path)
        sample={'id':f'PRIVATE-PATIENT-{index}','split':'development_evaluation_only','training_eligible':False,
            'question':QUESTION,'answer':'[142, 200, 858, 800]','images':[relative],
            'image_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'reference_only':{'pixel_bbox':[1,1,6,4],'normalized_bbox':[142,200,858,800],
                'mask_sha256':hashlib.sha256(mask_path.read_bytes()).hexdigest(),'reference_mask':mask_rel,
                'source_patient_id':f'PRIVATE-PATIENT-{index}',
                'source_clinical_record':{'diagnosis':'PRIVATE-SOURCE-CLINICAL'},
                'source_CT_SOP_UID':'1.2.3.999.PRIVATE'}}
        accepted.append(sample)
        trl.append({'prompt':[{'role':'user','content':[{'type':'image'},{'type':'text','text':QUESTION}]}],
            'completion':[{'role':'assistant','content':[{'type':'text','text':sample['answer']}]}],
            'images':sample['images']})
        factory.append({'conversations':[{'from':'human','value':'<image>'+QUESTION},
            {'from':'gpt','value':sample['answer']}],'images':sample['images']})
    lines(trial/'accepted.jsonl',accepted);lines(trial/'trl/eval.jsonl',trl)
    lines(trial/'llamafactory/eval.jsonl',factory)
    return trial


def rewrite_answer(trial,new):
    accepted=rows(trial/'accepted.jsonl')
    trl=rows(trial/'trl/eval.jsonl');factory=rows(trial/'llamafactory/eval.jsonl')
    accepted[0]['answer']=json.dumps(new)
    trl[0]['completion'][0]['content'][0]['text']=accepted[0]['answer']
    factory[0]['conversations'][1]['value']=accepted[0]['answer']
    lines(trial/'accepted.jsonl',accepted);lines(trial/'trl/eval.jsonl',trl)
    lines(trial/'llamafactory/eval.jsonl',factory)


def test_eval_adapters_are_only_copied_into_temporary_loader_train_view(tmp_path):
    trial=fixture(tmp_path);before=snapshot(trial);scratch=tmp_path/'scratch'
    cases=framework._view(trial,scratch,question=QUESTION)
    assert len(cases)==2 and cases[0]['geometry']['normalized_bbox']==[142,200,858,800]
    assert cases[0]['geometry']['source_bbox_in_processed_space']==[128.0,179.2,768.0,716.8]
    expected_trl=[{**row,'images':[f'images/input-{i:04d}.png']} for i,row in enumerate(rows(trial/'trl/eval.jsonl'))]
    expected_lf=[{**row,'images':[f'images/input-{i:04d}.png']} for i,row in enumerate(rows(trial/'llamafactory/eval.jsonl'))]
    assert rows(scratch/'trl/train.jsonl')==expected_trl
    assert rows(scratch/'llamafactory/train.jsonl')==expected_lf
    assert not (trial/'trl/train.jsonl').exists() and snapshot(trial)==before
    for name in ('trl/train.jsonl','llamafactory/train.jsonl','dataset_info.json'):
        text=(scratch/name).read_text()
        for private in ('PRIVATE','reference_masks','source_clinical','source_patient','SOP_UID','mask_sha256'):
            assert private not in text


@pytest.mark.parametrize('change',['answer','order','image','extra_clinical_field'])
@pytest.mark.parametrize('adapter',['trl','llamafactory'])
def test_adapter_changes_or_sidecar_fields_cannot_enter_framework_inputs(tmp_path,change,adapter):
    trial=fixture(tmp_path);path=trial/adapter/'eval.jsonl';data=rows(path)
    if change=='answer':
        if adapter=='trl':data[0]['completion'][0]['content'][0]['text']='[0,0,1000,1000]'
        else:data[0]['conversations'][1]['value']='[0,0,1000,1000]'
    elif change=='order':data.reverse()
    elif change=='image':data[0]['images']=['images/clean-1.png']
    else:data[0]['source_clinical_record']={'diagnosis':'PRIVATE'}
    lines(path,data);before=snapshot(trial)
    with pytest.raises(ValueError,match='adapter'):
        framework._view(trial,tmp_path/'scratch',question=QUESTION)
    assert snapshot(trial)==before


@pytest.mark.parametrize('box',[[1,1,1,4],[-1,1,6,4],[1,1,8,4],[True,1,6,4],[1.0,1,6,4]])
def test_invalid_reference_box_fails_before_framework_execution(tmp_path,box):
    trial=fixture(tmp_path);data=rows(trial/'accepted.jsonl');data[0]['reference_only']['pixel_bbox']=box
    lines(trial/'accepted.jsonl',data)
    with pytest.raises(ValueError,match='mask edge box'):
        framework._view(trial,tmp_path/'scratch',question=QUESTION)


@pytest.mark.parametrize('answer',[[143,200,857,800],[142.0,200,858,800],[True,200,858,800],
                                    [142,200,858],{'xmin':142},[142,200,858,800,1]])
def test_inward_quantization_noninteger_bool_or_wrong_answer_shape_fails(tmp_path,answer):
    trial=fixture(tmp_path);rewrite_answer(trial,answer)
    with pytest.raises(ValueError,match='outward edge quantization'):
        framework._view(trial,tmp_path/'scratch',question=QUESTION)


@pytest.mark.parametrize('kind',['mask_image','clinical_question','training_split'])
def test_reference_mask_clinical_question_or_training_row_cannot_be_loader_input(tmp_path,kind):
    trial=fixture(tmp_path);data=rows(trial/'accepted.jsonl')
    if kind=='mask_image':data[0]['images']=['reference_masks/PRIVATE.png']
    elif kind=='clinical_question':data[0]['question']='PRIVATE-PATIENT-0 PRIVATE-SOURCE-CLINICAL'
    else:data[0]['training_eligible']=True
    lines(trial/'accepted.jsonl',data)
    with pytest.raises(ValueError,match='clean one-image evaluation'):
        framework._view(trial,tmp_path/'scratch',question=QUESTION)


@pytest.mark.parametrize('source_name',['source','reference','trial','processor'])
def test_symlink_output_alias_is_rejected_without_writing_any_source(tmp_path,source_name):
    roots=[]
    for name in ('source','reference','trial','processor'):
        root=tmp_path/name;root.mkdir();(root/'immutable.txt').write_text(name);roots.append(root)
    before={str(root):snapshot(root) for root in roots}
    alias=tmp_path/'alias';alias.symlink_to(tmp_path/source_name,target_is_directory=True)
    with pytest.raises(ValueError,match='symlink'):
        framework._output_path(alias/'new-report',roots)
    assert not (tmp_path/source_name/'new-report').exists()
    assert {str(root):snapshot(root) for root in roots}==before


def test_existing_or_overlapping_output_is_rejected(tmp_path):
    source=tmp_path/'source';source.mkdir();existing=tmp_path/'already';existing.mkdir()
    with pytest.raises(ValueError,match='new directory'):
        framework._output_path(existing,[source])
    with pytest.raises(ValueError,match='overlaps'):
        framework._output_path(source/'report',[source])
    with pytest.raises(ValueError,match='overlaps'):
        framework._output_path(source/'unused'/'..'/'report',[source])


@pytest.mark.parametrize('change',['worker','framework','pixels','missing','extra','invalid'])
def test_pure_code_pin_comparison_rejects_changed_or_incomplete_implementations(change):
    expected={name:'a'*64 for name in framework.IMPLEMENTATIONS};actual=copy.deepcopy(expected)
    framework.validate_implementation_pins(expected,actual)
    if change=='worker':actual['spine_trial_framework.py']='b'*64
    elif change=='framework':actual['framework_validation.py']='b'*64
    elif change=='pixels':actual['localization_framework.py']='b'*64
    elif change=='missing':actual.pop('localization_framework.py')
    elif change=='extra':actual['unexpected.py']='a'*64
    else:actual['spine_trial_framework.py']='not-a-sha'
    with pytest.raises(ValueError,match='implementation bytes changed'):
        framework.validate_implementation_pins(expected,actual)


def test_worker_rechecks_code_pins_before_any_trial_or_processor_access(tmp_path,monkeypatch):
    expected={name:'a'*64 for name in framework.IMPLEMENTATIONS}
    changed={**expected,'spine_trial_framework.py':'b'*64}
    monkeypatch.setattr(framework,'_implementation_hashes',lambda:changed)
    with pytest.raises(ValueError,match='implementation bytes changed'):
        framework._worker_inputs(tmp_path/'absent-trial',tmp_path/'absent-processor',{'code_files':expected})
