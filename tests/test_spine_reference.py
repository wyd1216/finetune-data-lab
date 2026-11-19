"""Tiny synthetic source assets; no clinical or downloaded data in Git."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import pytest

pytest.importorskip('pydicom', reason='optional ct extra required')
import pydicom
from pydicom.sequence import Sequence

from finetune_data_lab import spine_reference as reference
from finetune_data_lab.spine_geometry import diagnose_patient, GeometryAuditError
from test_spine_geometry import make, dimension_conflict_fixture, reindex_fixture_seg, save, pack_masks


def encoded(data):
    return (json.dumps(data,sort_keys=True,indent=2)+'\n').encode()


def repin(source,monkeypatch):
    files={p.relative_to(source).as_posix():{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
           for p in sorted(source.rglob('*')) if p.is_file() and p.name!='manifest.json'}
    (source/'manifest.json').write_bytes(encoded({'version':'spine-mets-original-probe-1',
        'purpose':'evaluation_only','status':'quarantined','source_patients':1,'files':files}))
    monkeypatch.setattr(reference,'SOURCE_MANIFEST_SHA256',hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest())


def synthetic_source(tmp_path,monkeypatch,*,conflict=True,flip=False,reverse=False):
    fixture=tmp_path/'fixture';fixture.mkdir()
    if conflict:
        ct,seg,expected=dimension_conflict_fixture(fixture,'both')
    else:
        ct,seg,expected,*_=make(fixture)
    if flip:
        reindex_fixture_seg(seg,[[1,0],[0,-1]])
    if reverse:
        ds=pydicom.dcmread(seg);masks=ds.pixel_array[::-1].copy()
        ds.PerFrameFunctionalGroupsSequence=Sequence(list(ds.PerFrameFunctionalGroupsSequence)[::-1])
        pack_masks(ds,masks);save(ds,seg)
    source=tmp_path/'source';patient=expected['patient_id']
    ctdir=source/f'originals/{patient}/CT';ctdir.parent.mkdir(parents=True)
    shutil.copytree(ct,ctdir);segdir=source/f'originals/{patient}/SEG';segdir.mkdir();shutil.copy2(seg,segdir/'source.dcm')
    report=diagnose_patient(ctdir,segdir/'source.dcm',expected)
    output=source/f'geometry/{patient}';output.mkdir(parents=True)
    (output/'audit.json').write_bytes(encoded(report))
    anatomy={'patient_id':patient,'original_dicom':f'originals/{patient}/SEG/source.dcm',
             'segments':[{'segment_number':r['segment_number'],'literal_segment_label':r['label'],
                          'source_category_codes':[{'CodeValue':'SYNTHETIC','CodingSchemeDesignator':'99TEST','CodeMeaning':'Synthetic anatomy'}]}
                         for r in report['segments']]}
    provenance={'patient_reservations':[{'patient_id':patient,'source_patient_key':'clearly-synthetic:'+patient,
        'allowed_for_production_training':False,'all_patient_studies_views_series_and_derivatives_inherit_group':True}],
        'clinical_source_records':[{'patient_id':patient,'literal_source_values':{'note':'SYNTHETIC reference only'}}],
        'anatomical_segmentation_source_records':[anatomy]}
    (source/'provenance.json').write_bytes(encoded(provenance));repin(source,monkeypatch)
    return source,patient,ctdir,segdir/'source.dcm',report


def files(root):
    return {p.relative_to(root).as_posix():(p.read_bytes(),p.stat().st_mtime_ns)
            for p in root.rglob('*') if p.is_file()}


def test_full_source_frame_preservation_and_global_ct_canonical_indices(tmp_path,monkeypatch):
    source,patient,ct,seg,diagnosis=synthetic_source(tmp_path,monkeypatch,reverse=True)
    raw_before=files(source);out=tmp_path/'reference'
    result=reference.build_reference(source,out)
    metadata=json.loads((out/f'patients/{patient}/reference.json').read_bytes())
    assert result['status']=='engineering_reference_only' and result['sft_rows_created']==0
    assert metadata['source_SEG_status']=='quarantined' and metadata['clinical_truth_verified'] is False
    assert metadata['source_indices_repaired'] is False and metadata['dicom_conformance_certified'] is False
    assert metadata['production_eligible'] is False and metadata['original_SEG_frame_count']==6
    assert [r['dimension_index_values'] for r in metadata['frames']]==[r['dimension_index_values'] for r in diagnosis['seg']['frames']]
    assert [r['source_ct_slice_index'] for r in metadata['frames']]==[2,1,0,2,1,0]
    assert [r['canonical_frame_index'] for r in metadata['frames']]==[5,3,1,4,2,0]
    assert [r['canonical_dimension_index_values'] for r in metadata['frames']]==[[2,3],[2,2],[2,1],[1,3],[1,2],[1,1]]
    assert metadata['clinical_source_record']['literal_source_values']['note']=='SYNTHETIC reference only'
    assert metadata['anatomical_source_record']['segments'][0]['source_category_codes'][0]['CodeValue']=='SYNTHETIC'
    assert metadata['semantics']['whole_vertebra_masks_are_tumor_masks'] is False
    assert metadata['semantics']['empty_masks_prove_absence'] is False
    before=files(out)
    verification=reference.verify_reference(source,out)
    assert verification['status']=='passed' and verification['clinical_truth_verified'] is False
    assert verification['patients'][0]['segmented_voxels']==6
    assert files(source)==raw_before and files(out)==before


@pytest.mark.parametrize('flip',[False,True])
def test_exact_voxels_padding_and_deterministic_output(tmp_path,monkeypatch,flip):
    source,patient,ct,seg,diagnosis=synthetic_source(tmp_path,monkeypatch,flip=flip)
    out=tmp_path/'derived';reference.build_reference(source,out)
    metadata=json.loads((out/f'patients/{patient}/reference.json').read_bytes())
    raw=(out/f'patients/{patient}/masks.npz').read_bytes()
    masks=reference._unpack(raw,metadata['mask_storage']['unpacked_shape'])
    assert np.array_equal(reference.load_patient_masks(out,patient),masks)
    expected=pydicom.dcmread(seg).pixel_array
    if flip:expected=expected[:,::-1,:]
    assert masks.dtype==np.uint8 and np.array_equal(masks,expected)
    with np.load(io.BytesIO(raw),allow_pickle=False) as arrays:
        assert arrays.files==['packed']
        packed=arrays['packed'];assert packed.shape==(6,2)
    assert not np.unpackbits(packed,axis=1,bitorder='little')[:,15:].any()
    second=tmp_path/'derived2';reference.build_reference(source,second)
    assert {n:b for n,(b,_) in files(out).items()}=={n:b for n,(b,_) in files(second).items()}


def test_boundaries_and_missing_pairs_preserve_unknown_semantics(tmp_path,monkeypatch):
    source,patient,ct,seg,diagnosis=synthetic_source(tmp_path,monkeypatch)
    ds=pydicom.dcmread(seg);raw=ds.pixel_array.copy()
    ds.PerFrameFunctionalGroupsSequence=Sequence([ds.PerFrameFunctionalGroupsSequence[i] for i in [0,4]])
    ds.NumberOfFrames=2;pack_masks(ds,raw[[0,4]]);save(ds,seg)
    report=diagnose_patient(ct,seg,diagnosis['expected'])
    (source/f'geometry/{patient}/audit.json').write_bytes(encoded(report));repin(source,monkeypatch)
    out=tmp_path/'derived';reference.build_reference(source,out)
    metadata=json.loads((out/f'patients/{patient}/reference.json').read_bytes())
    assert [r['reference_coverage']['unrepresented_ct_slice_count'] for r in metadata['segments']]==[2,2]
    assert metadata['segments'][0]['reference_coverage']['mask_touches_volume_boundary'] is True
    assert metadata['segments'][1]['reference_coverage']['mask_touches_volume_boundary'] is False
    assert metadata['frames'][0]['reference_boundary_flags']['ct_volume_first_slice'] is True
    assert metadata['frames'][1]['canonical_dimension_index_values']==[2,2]
    assert metadata['semantics']['unrepresented_CT_segment_pairs']=='not_annotated_no_absence_inference'
    assert metadata['semantics']['new_lesion_or_negative_labels']==0


@pytest.mark.parametrize('kind',['nan','float','masked','badshape'])
def test_invalid_packed_arrays_rejected_without_pickle(kind):
    array=np.zeros((2,2),dtype=np.uint8)
    if kind=='nan':array=np.array([[np.nan]])
    if kind=='float':array=array.astype(float)
    if kind=='masked':array=np.ma.array(array,mask=True)
    if kind=='badshape':array=array[0]
    with pytest.raises(reference.ReferenceError):reference._packed_bytes(array)


@pytest.mark.parametrize('kind',['padding','dtype','shape','object','extra','trailing','too_large','corrupt'])
def test_unsafe_or_noncanonical_packed_payloads_fail(kind):
    array=np.array([[1,0]],dtype=np.uint8)
    if kind=='padding':array[0,1]=128
    elif kind=='dtype':array=array.astype(np.float32)
    elif kind=='shape':array=np.array([[1]],dtype=np.uint8)
    elif kind=='object':array=np.array([['UNTRUSTED']],dtype=object)
    buffer=io.BytesIO();np.save(buffer,array,allow_pickle=True)
    payload=buffer.getvalue()+(b'extra' if kind=='trailing' else b'')
    if kind=='too_large':payload+=b'x'*2000
    zipped=io.BytesIO()
    with zipfile.ZipFile(zipped,'w') as z:
        z.writestr('packed.npy',payload)
        if kind=='extra':z.writestr('extra.npy',b'extra')
    raw=b'not a zip' if kind=='corrupt' else zipped.getvalue()
    with pytest.raises(reference.ReferenceError):reference._unpack(raw,[1,3,5])


@pytest.mark.parametrize('kind',['additional','source_bytes','manifest','symlink'])
def test_source_pin_and_exact_inventory_fail_closed(tmp_path,monkeypatch,kind):
    source,patient,ct,seg,_=synthetic_source(tmp_path,monkeypatch)
    if kind=='additional':(source/'extra').write_text('not in inventory')
    elif kind=='source_bytes':seg.write_bytes(seg.read_bytes()+b'changed')
    elif kind=='manifest':(source/'manifest.json').write_bytes((source/'manifest.json').read_bytes()+b' ')
    else:(source/'link').symlink_to(seg)
    out=tmp_path/'derived'
    with pytest.raises(reference.ReferenceError):reference.build_reference(source,out)
    assert not out.exists()


@pytest.mark.parametrize('kind',['identity','position','pixels','frozen_diagnosis','diagnosis_policy','clinical_labels'])
def test_repinning_cannot_hide_identity_geometry_and_frozen_evidence_changes(tmp_path,monkeypatch,kind):
    source,patient,ct,seg,_=synthetic_source(tmp_path,monkeypatch)
    report_path=source/f'geometry/{patient}/audit.json'
    if kind in {'frozen_diagnosis','diagnosis_policy'}:
        report=json.loads(report_path.read_text())
        if kind=='frozen_diagnosis':report['seg']['frames'][0]['segmented_pixels']=99
        else:report['input_manifest']['contract']['version']='different-policy'
        report_path.write_bytes(encoded(report))
    elif kind=='clinical_labels':
        path=source/'provenance.json';p=json.loads(path.read_text())
        p['anatomical_segmentation_source_records'][0]['segments'][0]['literal_segment_label']='not same anatomy'
        path.write_bytes(encoded(p))
    else:
        ds=pydicom.dcmread(seg)
        if kind=='identity':ds.PatientID='DIFFERENT'
        elif kind=='position':ds.PerFrameFunctionalGroupsSequence[0].PlanePositionSequence[0].ImagePositionPatient=[10,20,99]
        else:
            masks=ds.pixel_array.copy();masks[0]=0;pack_masks(ds,masks)
        save(ds,seg)
    repin(source,monkeypatch)
    with pytest.raises((reference.ReferenceError,GeometryAuditError)):reference.build_reference(source,tmp_path/'derived')


@pytest.mark.parametrize('kind',['mask','record','additional','manifest_contract','self_consistent_mask'])
def test_derived_tampering_even_rehashed_is_rejected(tmp_path,monkeypatch,kind):
    source,patient,*_=synthetic_source(tmp_path,monkeypatch)
    out=tmp_path/'derived';reference.build_reference(source,out)
    target=out/f'patients/{patient}/masks.npz'
    if kind=='additional':(out/'extra').write_text('not allowed')
    elif kind=='manifest_contract':
        path=out/'manifest.json';m=json.loads(path.read_text());m['contract']['version']='other';path.write_bytes(encoded(m))
    elif kind=='record':
        path=out/f'patients/{patient}/reference.json';m=json.loads(path.read_text())
        m['frames'][0]['canonical_dimension_index_values']=[1,99];path.write_bytes(encoded(m))
    else:
        target.write_bytes(reference._packed_bytes(np.zeros((6,2),dtype=np.uint8)))
        if kind=='self_consistent_mask':
            path=out/'manifest.json';m=json.loads(path.read_text())
            m['files'][target.relative_to(out).as_posix()]={'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
            path.write_bytes(encoded(m))
    with pytest.raises(reference.ReferenceError):reference.verify_reference(source,out)


def test_no_overwrite_no_source_overlap_and_implementation_pin(tmp_path,monkeypatch):
    source,patient,*_=synthetic_source(tmp_path,monkeypatch)
    out=tmp_path/'derived';reference.build_reference(source,out);before=files(out)
    for invalid in [out,source/'derived']:
        with pytest.raises(reference.ReferenceError):reference.build_reference(source,invalid)
    monkeypatch.setattr(reference,'VERSION','different-code-policy')
    with pytest.raises(reference.ReferenceError):reference.verify_reference(source,out)
    assert files(out)==before
