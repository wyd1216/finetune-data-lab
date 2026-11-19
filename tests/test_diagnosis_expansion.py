"""Synthetic format adaptation and continuation invariants; not medical validation."""
import copy
from collections import Counter
from pathlib import Path
import pytest
from finetune_data_lab import diagnosis_sources as source
from finetune_data_lab.bone_diagnosis_expansion import (ExpansionConfig, continuation_queue, _checkpoint)
from finetune_data_lab.storage import write_json
from test_case_evidence import xml, records, XML_URL
from test_case_diagnosis import material

@pytest.mark.parametrize('introduction', [
    'A 21-year-old male patient', 'A 21-year-old female patient',
    'A 21‐year‐old male', 'A 21 years old right-handed female',
    'An 18 year old white male', 'A 21-year-old patient',
])
def test_explicit_human_formats_preserve_original(introduction):
    raw = xml().replace(b'A 21-year-old woman', introduction.encode())
    doc = source.inspect_single_case(raw)
    assert introduction in doc['paragraphs'][0]['text']
    data, issues = source.assemble_single_case(raw, records(raw), xml_url=XML_URL)
    assert len(data) == 1, issues
    source.verify_linkage(data[0], raw)
    assert source.source_payload(data[0], raw)['allowed_image_indices']

@pytest.mark.parametrize('title', ['Patient and observation', 'Clinical presentation', 'Patient'])
def test_explicit_case_heading(title):
    raw = xml().replace(b'Case presentation', title.encode())
    assert source.inspect_single_case(raw)['section_title'] == title

@pytest.mark.parametrize('changed', [
    b'A 21-year-old female dog', b'A 21-year-old male rat',
    b'A 21-year-old woman and another patient',
    b'A 21-year-old woman and a 30-year-old male patient',
])
def test_animal_and_multiple_patients_rejected(changed):
    raw = xml().replace(b'A 21-year-old woman', changed)
    with pytest.raises(ValueError): source.inspect_single_case(raw)

@pytest.mark.parametrize('kind', ['review-article', 'research-article', 'other'])
def test_ambiguous_publication_scope_rejected(kind):
    raw = xml().replace(b'case-report', kind.encode())
    with pytest.raises(ValueError): source.inspect_single_case(raw)


def test_original_not_mutated_and_tampered_binding_fails():
    raw = xml().replace(b'A 21-year-old woman', b'A 21-year-old male patient')
    figures = records(raw); before = copy.deepcopy(figures)
    data, _ = source.assemble_single_case(raw, figures, xml_url=XML_URL)
    assert figures == before
    case = data[0]
    case.metadata['diagnosis_linkage']['reference_only_paragraphs'][0]['text'] += ' invented diagnosis'
    with pytest.raises(ValueError): source.verify_linkage(case, raw)


def test_new_source_matches_legacy_gates_on_old_valid_source():
    from finetune_data_lab.case_evidence import assemble_single_case, SINGLE_MODALITY_CASE_LINKAGE_VERSION
    from finetune_data_lab.case_diagnosis import source_payload
    raw = xml()
    old, _ = assemble_single_case(raw, records(raw), xml_url=XML_URL, version=SINGLE_MODALITY_CASE_LINKAGE_VERSION)
    new, _ = source.assemble_single_case(raw, records(raw), xml_url=XML_URL)
    a, b = source_payload(old[0], raw), source_payload(new[0], raw)
    for field in ('passages', 'figures', 'allowed_image_indices'):
        assert a[field] == b[field]


def test_queue_revisits_only_mechanical_without_model_or_prior_v2(tmp_path):
    parent = tmp_path/'parent'; parent.mkdir()
    outcomes = [
        {'pmcid':'PMC1','split':'train','status':'rejected','reason':'preflight:human_case_context_unconfirmed'},
        {'pmcid':'PMC2','split':'train','status':'rejected','reason':'source_extraction_rejected:uncertain'},
        {'pmcid':'PMC3','split':'train','status':'rejected','reason':'preflight:original_license_not_allowed'},
    ]
    _checkpoint(parent/'state.json', {'outcomes':outcomes})
    write_json(parent/'invocation.json', {})
    write_json(parent/'collected/PMC3.json', {'records':[{'previously_exposed':True}]})
    selection={'assignments':[{'pmcid':f'PMC{i}','partition':'test' if i==4 else 'train',
        'index_hint_priority':[True], 'exclusion_reasons':[]} for i in range(1,6)]}
    config=ExpansionConfig(continue_from=str(parent), parser_development_documents=['PMC4'])
    queue=continuation_queue(selection,config,[parent])
    assert [r['pmcid'] for r in queue] == ['PMC1','PMC5']
    write_json(parent/'invocation.json', {'execution_version':'case-diagnosis-continuation-1'})
    assert [r['pmcid'] for r in continuation_queue(selection,config,[parent])] == ['PMC5']


def test_continuation_keeps_parent_and_completed_resume_does_not_call(material, tmp_path, monkeypatch):
    from test_case_diagnosis import FakeRunner
    from finetune_data_lab import bone_diagnosis as old, bone_diagnosis_expansion as expansion
    from finetune_data_lab.case_diagnosis import sha, rows
    from finetune_data_lab.models import ImageRef
    from PIL import Image
    record, raw, response, review, original = material
    selection={'assignments':[{'pmcid':f'PMC{i}', 'partition':'train', 'exclusion_reasons':[],
        'document_keys':[f'pmcid:PMC{i}'],'group_key':f'group-{i}','index_hint_priority':[True]}
        for i in (123,124)]}
    selection_path=tmp_path/'selection.json'; write_json(selection_path,selection)
    benchmark=tmp_path/'benchmark.json';write_json(benchmark,{'images':[{'sha256':'0'*64,'pixel_sha256':'0'*64}]})
    monkeypatch.setattr(old,'verify_trial_candidates',lambda p:selection)
    monkeypatch.setattr(old,'freeze_queue',lambda *a:[selection['assignments'][0]])
    monkeypatch.setattr(old,'preflight_pmc_document',lambda *a,**k:{'status':'preflight_passed','pmcid':'PMC123',
        'prefix':'PMC123.1/','metadata':{},'original_xml_path':str(original),'original_xml_sha256':sha(original)})
    monkeypatch.setattr(old,'_pmc_licensed_figures',lambda *a:[record.model_copy(deep=True)])
    parent=tmp_path/'parent'
    runner=FakeRunner(response,review,tmp_path/'fake-parent')
    old.run_bone_diagnosis(old.DiagnosisConfig(candidate_manifest=str(selection_path),benchmark_manifest=str(benchmark),
        target_cases=1,max_documents=1),'synthetic',parent,runner_factory=lambda *a:runner)
    before={str(p):sha(p) for p in parent.rglob('*') if p.is_file()}
    new_raw=raw.replace(b'PMC123',b'PMC124')
    new_xml=tmp_path/'new.xml';new_xml.write_bytes(new_raw)
    fs=records(raw)
    for i,f in enumerate(fs):
        f.id='pmc-'+source._sha(f.source_id.replace('PMC123','PMC124').encode())[:24]
        f.source_id=f.source_id.replace('PMC123','PMC124');f.group_id='pmc:PMC124'
        f.metadata={k:(v.replace('PMC123','PMC124') if isinstance(v,str) else v) for k,v in f.metadata.items()}
        f.metadata['global_document_keys']=['pmcid:PMC124']
        f.metadata['image_urls']=[u.replace('PMC123','PMC124') for u in f.metadata['image_urls']]
        img=tmp_path/f'new-{i}.png';Image.new('RGB',(128,128),(10,40+i*100,180)).save(img)
        f.images=[ImageRef(path=str(img),sha256=sha(img))]
    new,issues=source.assemble_single_case(new_raw,fs,xml_url=XML_URL.replace('PMC123','PMC124'))
    assert len(new)==1,issues
    monkeypatch.setattr(expansion,'verify_trial_candidates',lambda p:selection)
    monkeypatch.setattr(expansion,'preflight_pmc_document',lambda *a,**k:{'status':'preflight_passed','pmcid':'PMC124',
        'prefix':'PMC124.1/','metadata':{},'original_xml_path':str(new_xml),'original_xml_sha256':sha(new_xml)})
    monkeypatch.setattr(expansion,'_collect',lambda *a:[new[0].model_copy(deep=True)])
    config=ExpansionConfig(continue_from=str(parent),candidate_manifest=str(selection_path),
        benchmark_manifest=str(benchmark),target_cases=2,max_documents=2)
    runner2=FakeRunner(response,review,tmp_path/'fake-new')
    dest=tmp_path/'continuation'
    report=expansion.expand_bone_diagnosis(config,'synthetic',dest,runner_factory=lambda *a:runner2)
    assert report['accepted_cases']==2 and report['inherited_cases']==1 and report['new_accepted_cases']==1
    assert report['status']=='complete' and runner2.calls==2
    assert rows(parent/'dataset/cases.jsonl')[0] in rows(dest/'dataset/cases.jsonl')
    assert before=={str(p):sha(p) for p in parent.rglob('*') if p.is_file()}
    def no_call(*a):raise AssertionError('must not construct runner')
    assert expansion.expand_bone_diagnosis(config,'synthetic',dest,resume=True,runner_factory=no_call)==report


def test_nc_requires_explicit_scope():
    with pytest.raises(ValueError, match='explicit separate research scope'):
        ExpansionConfig(continue_from='synthetic',allowed_licenses=['cc-by-nc-sa-4.0'])


def test_research_queue_retries_only_newly_permitted_license_and_prioritizes_holdouts(tmp_path):
    parent=tmp_path/'parent';parent.mkdir()
    outcomes=[{'pmcid':f'PMC{i}','split':'test','status':'rejected','reason':'preflight:cloud_license_not_allowed'} for i in (1,2)]
    _checkpoint(parent/'state.json',{'outcomes':outcomes})
    write_json(parent/'invocation.json',{'execution_version':'case-diagnosis-continuation-1','config':{'allowed_licenses':['cc-by-4.0']}})
    for i in (1,2):write_json(parent/f'preflights/PMC{i}.json',{'metadata':{'license_code':'CC BY-NC'}})
    write_json(parent/'collected/PMC2.json',{'records':[{'synthetic':True}]})
    selection={'assignments':[{'pmcid':f'PMC{i}','partition':'test' if i<3 else 'validation' if i<6 else 'train',
                              'index_hint_priority':[True],'exclusion_reasons':[]} for i in range(1,9)]}
    c=ExpansionConfig(continue_from=str(parent),data_scope='noncommercial-research',queue_policy='holdout-priority-1',
                      allowed_licenses=['cc-by-4.0','cc-by-nc-4.0'],max_documents=5)
    queue=continuation_queue(selection,c,[parent])
    assert queue[0]['pmcid']=='PMC1'
    assert 'PMC2' not in [r['pmcid'] for r in queue]
    assert Counter(r['partition'] for r in queue)['validation']>=2
    # An already retried rejection under the same license scope is not rebought.
    write_json(parent/'invocation.json',{'execution_version':'case-diagnosis-research-1','config':{'allowed_licenses':c.allowed_licenses}})
    assert 'PMC1' not in [r['pmcid'] for r in continuation_queue(selection,c,[parent])]


def test_research_package_has_bound_attribution_and_cannot_relicense(material,tmp_path):
    from test_case_diagnosis import case
    from finetune_data_lab.case_diagnosis import export_diagnosis,verify_diagnosis_export,rows,write_rows,sha
    from finetune_data_lab.storage import read_json,digest
    c=case(material);p=tmp_path/'research'
    export_diagnosis([c],p,{'data_scope':'noncommercial-research'})
    assert verify_diagnosis_export(p)['cases']==1
    assert '非商业研究' in (p/'DATA_CARD.md').read_text()
    license_rows=rows(p/'licenses.jsonl');license_rows[0]['contribution_license']='cc0-1.0'
    write_rows(p/'licenses.jsonl',license_rows)
    m=read_json(p/'manifest.json');m['artifacts']['licenses.jsonl']={'sha256':sha(p/'licenses.jsonl'),'bytes':(p/'licenses.jsonl').stat().st_size}
    m['manifest_sha256']=digest({k:v for k,v in m.items() if k!='manifest_sha256'});write_json(p/'manifest.json',m)
    with pytest.raises(ValueError,match='license/attribution'):verify_diagnosis_export(p)


def test_task_first_ranking_prioritizes_bone_hints_without_changing_splits():
    selection={'assignments':[
        {'pmcid':'PMC1','partition':'train','exclusion_reasons':[],
         'index_hint_priority':[True,True,True,False,False,True,2,2,2]},
        {'pmcid':'PMC2','partition':'train','exclusion_reasons':[],
         'index_hint_priority':[False,True,True,True,True,True,2,0,2]}]}
    c=ExpansionConfig(continue_from='synthetic',data_scope='noncommercial-research',ranking_policy='task-first-1')
    before=copy.deepcopy(selection)
    assert [r['pmcid'] for r in continuation_queue(selection,c,[])]==['PMC2','PMC1']
    assert selection==before
    c.ranking_policy='index-1'
    assert [r['pmcid'] for r in continuation_queue(selection,c,[])]==['PMC1','PMC2']


def test_split_diagnostic_sections_keep_original_locators_and_legacy_scope():
    raw = xml(title="Case Description", paragraph="The patient was examined.").replace(
        b'</sec><sec><title>Discussion</title>',
        b'</sec><sec><title>Timeline</title><p>The patient underwent imaging.</p></sec>'
        b'<sec><title>Diagnostic Assessment</title><p>The lesion is shown in Figure '
        b'<xref ref-type="fig" rid="F1">1</xref>.</p></sec>'
        b'<sec><title>Discussion</title>',
    )
    with pytest.raises(ValueError, match="Exactly one"):
        source.inspect_single_case(raw)
    document = source.inspect_single_case(raw, version=source.SECTION_VERSION)
    assert [s["title"] for s in document["case_sections"]] == [
        "Case Description", "Timeline", "Diagnostic Assessment",
    ]
    cases, issues = source.assemble_single_case(
        raw, records(raw), xml_url=XML_URL, version=source.SECTION_VERSION,
    )
    assert not issues
    payload = source.source_payload(cases[0], raw)
    assert len(cases[0].images) == 1
    assert payload["source_contract"] == source.SECTION_VERSION
    assert payload["passages"]["/article[1]/body[1]/sec[4]/p[1]"] == (
        "The lesion is shown in Figure 1 ."
    )
    assert all("Prior literature" not in text for text in payload["passages"].values())


@pytest.mark.parametrize("intervening", [
    b'<sec><title>Case Series</title><p>Other cases.</p></sec>',
    b'<sec><title>Diagnostic Assessment</title><p>A 43-year-old man presented.</p></sec>',
])
def test_split_sections_reject_multiple_subjects(intervening):
    raw = xml(title="Case Description").replace(
        b'</sec><sec><title>Discussion</title>',
        b'</sec>' + intervening + b'<sec><title>Discussion</title>',
    )
    with pytest.raises(ValueError, match="multiple or separately introduced"):
        source.inspect_single_case(raw, version=source.SECTION_VERSION)


def test_section_upgrade_requeues_only_unexposed_training_candidates(tmp_path):
    import hashlib
    from finetune_data_lab.storage import read_json

    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "preflights").mkdir()
    outcomes = []
    assignments = []
    for index, split in enumerate(("train", "train", "validation", "test"), 1):
        pmcid = f"PMC{index}"
        raw = xml(title="Case Description").replace(b"PMC123", pmcid.encode())
        path = parent / f"{pmcid}.xml"
        path.write_bytes(raw)
        write_json(parent / "preflights" / f"{pmcid}.json", {
            "original_xml_path": str(path),
            "original_xml_sha256": hashlib.sha256(raw).hexdigest(),
            "case_linkage_version": source.VERSION,
        })
        outcomes.append({"pmcid": pmcid, "split": split, "status": "rejected",
                         "reason": "preflight:ambiguous_case_sections"})
        assignments.append({"pmcid": pmcid, "partition": split,
                            "index_hint_priority": [True], "exclusion_reasons": []})
    _checkpoint(parent / "state.json", {"outcomes": outcomes})
    write_json(parent / "invocation.json", {"execution_version": "case-diagnosis-research-1"})
    write_json(parent / "collected" / "PMC2.json", {"records": [{"already_collected": True}]})
    config = ExpansionConfig(continue_from=str(parent), source_contract=source.SECTION_VERSION)
    selection = {"assignments": assignments}
    assert [r["pmcid"] for r in continuation_queue(selection, config, [parent])] == ["PMC1"]

    receipt_path = parent / "preflights" / "PMC1.json"
    receipt = read_json(receipt_path)
    receipt["case_linkage_version"] = source.SECTION_VERSION
    write_json(receipt_path, receipt)
    assert continuation_queue(selection, config, [parent]) == []


@pytest.mark.parametrize("caption,expected", [
    ("Postoperative X-ray of the knee shows a lucent lesion.", False),
    ("X-ray of the knee shows a lucent lesion.", True),
])
def test_predownload_screen_agrees_with_existing_phase_gate(caption, expected):
    import hashlib

    raw = xml(figures=1).replace(b"X-ray of the knee shows a lucent lesion.", caption.encode())
    document = source.inspect_single_case(raw, version=source.SECTION_VERSION)
    figure = document["figures"]["F1"]
    receipt = {
        "status": "preflight_passed",
        "original_xml_sha256": hashlib.sha256(raw).hexdigest(),
        "case_linkage_version": source.SECTION_VERSION,
        "figures": [figure | {"caption_modality_hint": "XR",
                              "media_urls": ["https://example.test/image1.png"]}],
        "omitted_figures": [],
    }
    prediction = source.predownload_screen(receipt, raw)
    data, issues = source.assemble_single_case(
        raw, records(raw), xml_url=XML_URL, version=source.SECTION_VERSION,
    )
    assert not issues
    assert prediction["eligible_to_collect"] is expected
    assert bool(source.source_payload(data[0], raw)["allowed_image_indices"]) is expected


def test_budget_retry_does_not_resubmit_previously_assembled_case(tmp_path):
    parent = tmp_path / "parent"
    parent.mkdir()
    outcomes = []
    assignments = []
    for index, split in enumerate(("train", "train", "test"), 1):
        pmcid = f"PMC{index}"
        outcomes.append({"pmcid": pmcid, "split": split, "status": "rejected",
                         "reason": "DownloadLimit:Trial HTTP/byte budget exhausted"})
        assignments.append({"pmcid": pmcid, "partition": split,
                            "index_hint_priority": [True], "exclusion_reasons": []})
    _checkpoint(parent / "state.json", {"outcomes": outcomes})
    write_json(parent / "invocation.json", {"execution_version": "case-diagnosis-research-3"})
    write_json(parent / "collected" / "PMC2.json", {"records": [{"already_collected": True}]})
    config = ExpansionConfig(continue_from=str(parent), screening_policy="original-figure-first-1")
    queue = continuation_queue({"assignments": assignments}, config, [parent])
    assert [r["pmcid"] for r in queue] == ["PMC1"]
