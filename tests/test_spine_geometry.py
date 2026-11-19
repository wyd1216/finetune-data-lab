"""Tiny synthetic DICOM grids only; not medical data or clinical validation."""
import copy
import hashlib
import json
import math

import numpy as np
import pytest

pydicom = pytest.importorskip("pydicom", reason="optional ct extra required")
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.sequence import Sequence
from pydicom.tag import Tag
from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian, generate_uid

from finetune_data_lab.spine_geometry import audit_patient, diagnose_patient, GeometryAuditError, CT_STORAGE, SEG_STORAGE


def one(**kwargs):
    item=Dataset()
    for key,value in kwargs.items(): setattr(item,key,value)
    return Sequence([item])


def floats(values):
    return [format(float(v),".10g") for v in values]


def save(ds,path):
    pydicom.dcmwrite(path,ds,enforce_file_format=True)


def base(path,sop_class,sop,series,study,frame,modality,syntax):
    meta=FileMetaDataset()
    meta.MediaStorageSOPClassUID=sop_class;meta.MediaStorageSOPInstanceUID=sop
    meta.TransferSyntaxUID=syntax;meta.ImplementationClassUID=generate_uid()
    ds=FileDataset(str(path),{},file_meta=meta,preamble=b"\0"*128)
    ds.SOPClassUID=sop_class;ds.SOPInstanceUID=sop
    ds.PatientID="CLEARLY-SYNTHETIC";ds.StudyInstanceUID=study;ds.SeriesInstanceUID=series
    ds.FrameOfReferenceUID=frame;ds.Modality=modality
    ds.Rows=3;ds.Columns=5;ds.SamplesPerPixel=1;ds.PhotometricInterpretation="MONOCHROME2"
    return ds


def make(tmp_path,oblique=False,syntax=ExplicitVRLittleEndian):
    ct=tmp_path/"original-ct";ct.mkdir()
    seg_dir=tmp_path/"original-seg";seg_dir.mkdir();seg_path=seg_dir/"seg.dcm"
    study,ct_series,seg_series,frame=[generate_uid() for _ in range(4)]
    if oblique:
        u=np.array([math.sqrt(.5),math.sqrt(.5),0]);v=np.array([0,0,1])
    else:
        u=np.array([1,0,0]);v=np.array([0,1,0])
    normal=np.cross(u,v);origin=np.array([10.,20.,30.]);iop=floats([*u,*v])
    sops=[];paths=[];positions=[]
    for index in range(3):
        # Deliberately reverse file-name order: geometry must use positions.
        path=ct/f"image-{2-index}.dcm";paths.append(path)
        sop=generate_uid();sops.append(sop);position=origin+normal*index*1.5;positions.append(floats(position))
        ds=base(path,CT_STORAGE,sop,ct_series,study,frame,"CT",syntax)
        ds.ImageOrientationPatient=iop;ds.ImagePositionPatient=positions[-1];ds.PixelSpacing=["2","0.5"]
        ds.SliceThickness="1.5";ds.SpacingBetweenSlices="1.5"
        ds.BitsAllocated=16;ds.BitsStored=16;ds.HighBit=15;ds.PixelRepresentation=1
        ds.RescaleSlope="2";ds.RescaleIntercept="-1000";ds.RescaleType="HU"
        ds.PixelData=(np.arange(15,dtype=np.int16).reshape(3,5)-100+index).astype("<i2").tobytes()
        save(ds,path)
    seg=base(seg_path,SEG_STORAGE,generate_uid(),seg_series,study,frame,"SEG",syntax)
    seg.SegmentationType="BINARY";seg.NumberOfFrames=6
    seg.BitsAllocated=1;seg.BitsStored=1;seg.HighBit=0;seg.PixelRepresentation=0
    seg.SegmentsOverlap="NO"
    seg.SegmentSequence=Sequence([])
    for number in [1,2]:
        item=Dataset();item.SegmentNumber=number;item.SegmentLabel=f"synthetic vertebra {number}"
        item.SegmentAlgorithmType="MANUAL";seg.SegmentSequence.append(item)
    seg.ReferencedSeriesSequence=one(SeriesInstanceUID=ct_series,
        ReferencedInstanceSequence=Sequence([one(ReferencedSOPClassUID=CT_STORAGE,ReferencedSOPInstanceUID=sop)[0] for sop in sops]))
    shared=Dataset();shared.PlaneOrientationSequence=one(ImageOrientationPatient=iop)
    shared.PixelMeasuresSequence=one(PixelSpacing=["2","0.5"],SliceThickness="1.5",SpacingBetweenSlices="1.5")
    seg.SharedFunctionalGroupsSequence=Sequence([shared])
    organization=generate_uid();seg.DimensionOrganizationSequence=one(DimensionOrganizationUID=organization)
    seg.DimensionIndexSequence=Sequence([])
    for pointer,group in [(0x0062000B,0x0062000A),(0x00200032,0x00209113)]:
        seg.DimensionIndexSequence.append(one(DimensionOrganizationUID=organization,
            DimensionIndexPointer=Tag(pointer),FunctionalGroupPointer=Tag(group))[0])
    functional=[];masks=[]
    for segment_number in [1,2]:
        for index,sop in enumerate(sops):
            fg=Dataset();fg.SegmentIdentificationSequence=one(ReferencedSegmentNumber=segment_number)
            fg.FrameContentSequence=one(DimensionIndexValues=[segment_number,index+1])
            fg.PlanePositionSequence=one(ImagePositionPatient=positions[index])
            fg.DerivationImageSequence=one(SourceImageSequence=one(ReferencedSOPClassUID=CT_STORAGE,
                ReferencedSOPInstanceUID=sop,SpatialLocationsPreserved="YES"))
            functional.append(fg)
            mask=np.zeros((3,5),dtype=np.uint8);mask[segment_number-1,index]=1;masks.append(mask)
    seg.PerFrameFunctionalGroupsSequence=Sequence(functional)
    packed=np.packbits(np.stack(masks).reshape(-1),bitorder="little").tobytes()
    seg.PixelData=packed+(b"\0" if len(packed)%2 else b"");save(seg,seg_path)
    expected={"patient_id":"CLEARLY-SYNTHETIC","study_uid":study,"ct_series_uid":ct_series,
        "seg_series_uid":seg_series,"ct_instance_count":3}
    return ct,seg_path,expected,paths,sops,normal


@pytest.mark.parametrize("oblique",[False,True])
@pytest.mark.parametrize("syntax",[ExplicitVRLittleEndian,ImplicitVRLittleEndian])
def test_real_decoding_and_patient_grid_binding(tmp_path,oblique,syntax):
    ct,seg,expected,paths,sops,normal=make(tmp_path,oblique,syntax)
    before={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in [*paths,seg]}
    report=audit_patient(ct,seg,expected,tmp_path/"audit")
    assert report["status"]=="passed" and report["ct"]["instance_count"]==3
    assert [row["sop_uid"] for row in report["ct"]["slices"]]==sops
    assert report["ct"]["slices"][0]["rescaled_range"]==[-1200.,-1172.]
    affine=np.array(report["ct"]["affine_column_row_slice_to_lps_mm"])
    u=np.array([math.sqrt(.5),math.sqrt(.5),0]) if oblique else np.array([1,0,0])
    v=np.array([0,0,1]) if oblique else np.array([0,1,0])
    assert np.allclose(affine@np.array([1,0,0,1]),[*(np.array([10,20,30])+.5*u),1])
    assert np.allclose(affine@np.array([0,1,0,1]),[*(np.array([10,20,30])+2*v),1])
    assert np.allclose(affine@np.array([0,0,2,1]),[* (np.array([10,20,30])+3*normal),1])
    assert report["seg"]["frame_count"]==6 and [r["segmented_voxels"] for r in report["segments"]]==[3,3]
    assert len(report["input_manifest"]["files"])==4
    manifest=json.loads((tmp_path/"audit/manifest.json").read_text())
    assert manifest["artifacts"]["audit.json"]["sha256"]==hashlib.sha256((tmp_path/"audit/audit.json").read_bytes()).hexdigest()
    assert before=={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in before}
    assert audit_patient(ct,seg,expected)==report
    with pytest.raises(GeometryAuditError,match="new nonsymlink"):
        audit_patient(ct,seg,expected,tmp_path/"audit")


def test_dimension_ordinals_need_bijections_not_raw_segment_or_slice_numbers(tmp_path):
    ct,path,expected,*_=make(tmp_path);ds=pydicom.dcmread(path)
    for segment,number in zip(ds.SegmentSequence,[42,99]):
        segment.SegmentNumber=number
    for fg in ds.PerFrameFunctionalGroupsSequence:
        ordinal,position=map(int,fg.FrameContentSequence[0].DimensionIndexValues)
        fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber={1:42,2:99}[ordinal]
        fg.FrameContentSequence[0].DimensionIndexValues=[ordinal,4-position]
    save(ds,path)
    report=audit_patient(ct,path,expected)
    assert [r["segment_number"] for r in report["segments"]]==[42,99]
    assert [r["segmented_voxels"] for r in report["segments"]]==[3,3]


@pytest.mark.parametrize("change",[
    "patient","study","seg_series","frame_of_reference","global_series","global_unknown_sop",
    "frame_unknown_sop","wrong_position","wrong_orientation","wrong_spacing","wrong_thickness",
    "dimensions","dimension_organization","dimension_pointer","unknown_segment","duplicate_frame",
    "two_source_images","spatial_locations_changed","extra_pixel_bytes","FRACTIONAL","LABELMAP",
])
def test_seg_counterexamples_fail_closed(tmp_path,change):
    ct,path,expected,*_=make(tmp_path);ds=pydicom.dcmread(path)
    fg=ds.PerFrameFunctionalGroupsSequence[1]
    if change=="patient": ds.PatientID="OTHER-SYNTHETIC"
    elif change=="study": ds.StudyInstanceUID=generate_uid()
    elif change=="seg_series": ds.SeriesInstanceUID=generate_uid()
    elif change=="frame_of_reference": ds.FrameOfReferenceUID=generate_uid()
    elif change=="global_series": ds.ReferencedSeriesSequence[0].SeriesInstanceUID=generate_uid()
    elif change=="global_unknown_sop": ds.ReferencedSeriesSequence[0].ReferencedInstanceSequence[0].ReferencedSOPInstanceUID=generate_uid()
    elif change=="frame_unknown_sop": fg.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID=generate_uid()
    elif change=="wrong_position": fg.PlanePositionSequence[0].ImagePositionPatient=[10,20,30]
    elif change=="wrong_orientation": ds.SharedFunctionalGroupsSequence[0].PlaneOrientationSequence[0].ImageOrientationPatient=[0,1,0,1,0,0]
    elif change=="wrong_spacing": ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing=[1,1]
    elif change=="wrong_thickness": ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].SliceThickness="3"
    elif change=="dimensions": fg.FrameContentSequence[0].DimensionIndexValues=[1,1]
    elif change=="dimension_organization": ds.DimensionIndexSequence[0].DimensionOrganizationUID=generate_uid()
    elif change=="dimension_pointer": ds.DimensionIndexSequence[0].FunctionalGroupPointer=Tag(0x00209113)
    elif change=="unknown_segment": fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber=99
    elif change=="duplicate_frame": ds.PerFrameFunctionalGroupsSequence[1]=copy.deepcopy(ds.PerFrameFunctionalGroupsSequence[0])
    elif change=="two_source_images": fg.DerivationImageSequence[0].SourceImageSequence.append(copy.deepcopy(fg.DerivationImageSequence[0].SourceImageSequence[0]))
    elif change=="spatial_locations_changed": fg.DerivationImageSequence[0].SourceImageSequence[0].SpatialLocationsPreserved="NO"
    elif change=="extra_pixel_bytes": ds.PixelData+=b"\0\0"
    else: ds.SegmentationType=change
    save(ds,path)
    with pytest.raises(GeometryAuditError): audit_patient(ct,path,expected)


@pytest.mark.parametrize("change",["missing","duplicate_sop","patient","photometric","spacing","orientation","inplane_drift","nonuniform","zero_slope","extra_pixel_bytes","compressed"])
def test_ct_counterexamples_do_not_become_paired_geometry(tmp_path,change):
    ct,seg,expected,paths,sops,_=make(tmp_path)
    path=paths[2];ds=pydicom.dcmread(path)
    if change=="missing": path.unlink()
    else:
        if change=="duplicate_sop": ds.SOPInstanceUID=sops[0];ds.file_meta.MediaStorageSOPInstanceUID=sops[0]
        elif change=="patient": ds.PatientID="OTHER-SYNTHETIC"
        elif change=="photometric": ds.PhotometricInterpretation="MONOCHROME1"
        elif change=="spacing": ds.PixelSpacing=[2,1]
        elif change=="orientation": ds.ImageOrientationPatient=[0,1,0,1,0,0]
        elif change=="inplane_drift": ds.ImagePositionPatient=[10.1,20,33]
        elif change=="nonuniform": ds.ImagePositionPatient=[10,20,33.2]
        elif change=="zero_slope": ds.RescaleSlope="0"
        elif change=="extra_pixel_bytes": ds.PixelData+=b"\0\0"
        elif change=="compressed":
            ds.file_meta.TransferSyntaxUID="1.2.840.10008.1.2.4.50"
            ds.PixelData=encapsulate([ds.PixelData])
        save(ds,path)
    with pytest.raises(GeometryAuditError): audit_patient(ct,seg,expected)


def test_empty_masks_remain_geometry_and_never_produce_absence(tmp_path):
    ct,path,expected,*_=make(tmp_path);seg=pydicom.dcmread(path)
    seg.PixelData=b"\0"*len(seg.PixelData);save(seg,path)
    report=audit_patient(ct,path,expected)
    assert report["seg"]["empty_frame_count"]==6
    assert [item["segmented_voxels"] for item in report["segments"]]==[0,0]
    assert report["semantics"]["normal_or_negative_labels_created"]==0
    assert report["semantics"]["empty_mask_or_unannotated_voxels_prove_absence"] is False
    assert report["semantics"]["whole_vertebra_mask_is_tumor_mask"] is False


def test_segment_frame_order_is_not_assumed_to_be_ct_order(tmp_path):
    ct,path,expected,*_=make(tmp_path);seg=pydicom.dcmread(path)
    masks=seg.pixel_array[::-1].copy()
    seg.PerFrameFunctionalGroupsSequence=Sequence(list(seg.PerFrameFunctionalGroupsSequence)[::-1])
    packed=np.packbits(masks.reshape(-1),bitorder="little").tobytes()
    seg.PixelData=packed+(b"\0" if len(packed)%2 else b"");save(seg,path)
    report=audit_patient(ct,path,expected)
    assert report["seg"]["frames"][0]["source_ct_slice_index"]==2
    assert [row["segmented_voxels"] for row in report["segments"]]==[3,3]


def test_output_cannot_be_written_into_raw_evidence(tmp_path):
    ct,seg,expected,*_=make(tmp_path)
    with pytest.raises(GeometryAuditError,match="overlaps"):
        audit_patient(ct,seg,expected,ct/"audit")
    with pytest.raises(GeometryAuditError,match="overlaps"):
        audit_patient(ct,seg,expected,seg.parent/"audit")


def test_missing_rescale_type_is_reported_without_claiming_verified_hu(tmp_path):
    ct,seg,expected,paths,*_=make(tmp_path)
    for path in paths:
        ds=pydicom.dcmread(path);del ds.RescaleType;save(ds,path)
    report=audit_patient(ct,seg,expected)
    assert report["ct"]["rescale_type_unspecified_slices"]==3
    assert report["ct"]["rescaled_values_are_clinically_calibrated_hu"] is False


def checksum_file(directory):
    paths=sorted(directory.glob("*.dcm"))
    text="Filename,MD5Hash\n"+"".join(p.name+","+hashlib.md5(p.read_bytes()).hexdigest()+"\n" for p in paths)
    path=directory/"md5hashes.csv";path.write_text(text)
    return path


def test_original_tcia_checksum_sidecars_are_validated_and_manifest_bound(tmp_path):
    ct,seg,expected,*_=make(tmp_path)
    checksum_file(ct);checksum_file(seg.parent)
    report=audit_patient(ct,seg,expected)
    assert report["checksum_sidecars"]=={"ct":{"present":True,"validated_files":3},"seg":{"present":True,"validated_files":1}}
    assert len(report["input_manifest"]["files"])==6
    assert "ct/md5hashes.csv" in report["input_manifest"]["files"]
    assert "seg/md5hashes.csv" in report["input_manifest"]["files"]


@pytest.mark.parametrize("change",["missing","extra","duplicate","bad_digest","unsafe","columns","seg_bad_digest","unrecognised_artifact"])
def test_sidecars_cannot_hide_partial_wrong_or_extra_evidence(tmp_path,change):
    ct,seg,expected,*_=make(tmp_path)
    path=checksum_file(ct);other=checksum_file(seg.parent)
    rows=path.read_text().splitlines()
    if change=="missing": rows.pop()
    elif change=="extra": rows.append("not-present.dcm,"+"0"*32)
    elif change=="duplicate": rows.append(rows[1])
    elif change=="bad_digest": rows[1]=rows[1].split(",")[0]+","+"0"*32
    elif change=="unsafe": rows[1]="../"+rows[1]
    elif change=="columns": rows[0]="File,MD5Hash"
    elif change=="seg_bad_digest": other.write_text(other.read_text().splitlines()[0]+"\nseg.dcm,"+"0"*32+"\n")
    elif change=="unrecognised_artifact": (ct/"untrusted.txt").write_text("synthetic extra evidence")
    path.write_text("\n".join(rows)+"\n")
    with pytest.raises(GeometryAuditError): audit_patient(ct,seg,expected)


def test_small_pixel_spacing_error_is_not_hidden_by_position_tolerance(tmp_path):
    ct,seg,expected,paths,*_=make(tmp_path)
    ds=pydicom.dcmread(paths[1]);ds.PixelSpacing=[2,"0.50001"];save(ds,paths[1])
    with pytest.raises(GeometryAuditError,match="pixel spacings"):
        audit_patient(ct,seg,expected)


def test_declared_nonoverlap_is_checked_from_actual_mask_pixels(tmp_path):
    ct,path,expected,*_=make(tmp_path);seg=pydicom.dcmread(path)
    masks=seg.pixel_array.copy();masks[3]=masks[0]
    packed=np.packbits(masks.reshape(-1),bitorder="little").tobytes()
    seg.PixelData=packed+(b"\0" if len(packed)%2 else b"");save(seg,path)
    with pytest.raises(GeometryAuditError,match="masks overlap"):
        audit_patient(ct,path,expected)


def pack_masks(ds,masks):
    packed=np.packbits(masks.reshape(-1),bitorder="little").tobytes()
    ds.PixelData=packed+(b"\0" if len(packed)%2 else b"")


def reindex_fixture_seg(path,matrix):
    """Construct a known exact original-grid reindex, without production helpers."""
    ds=pydicom.dcmread(path);original=ds.pixel_array.copy();matrix=np.array(matrix,dtype=int)
    shared=ds.SharedFunctionalGroupsSequence[0]
    iop=np.array(shared.PlaneOrientationSequence[0].ImageOrientationPatient,float)
    ct_axes=np.column_stack((iop[:3],iop[3:]));ct_spacing=np.array([.5,2.])
    ct_size=np.array([5,3]);seg_size=np.abs(matrix).T@ct_size
    offset=np.where(matrix.sum(axis=1)<0,ct_size-1,0)
    ds.Columns,ds.Rows=map(int,seg_size)
    seg_axes=ct_axes@matrix;seg_spacing=np.abs(matrix).T@ct_spacing
    shared.PlaneOrientationSequence[0].ImageOrientationPatient=floats(np.concatenate((seg_axes[:,0],seg_axes[:,1])))
    shared.PixelMeasuresSequence[0].PixelSpacing=floats(seg_spacing[::-1])
    raw=np.zeros((6,int(ds.Rows),int(ds.Columns)),dtype=np.uint8)
    for r in range(int(ds.Rows)):
        for c in range(int(ds.Columns)):
            x,y=matrix@np.array([c,r])+offset
            raw[:,r,c]=original[:,y,x]
    for fg in ds.PerFrameFunctionalGroupsSequence:
        origin=np.array(fg.PlanePositionSequence[0].ImagePositionPatient,float)
        fg.PlanePositionSequence[0].ImagePositionPatient=floats(origin+(ct_axes*ct_spacing)@offset)
        del fg.DerivationImageSequence[0].SourceImageSequence[0].SpatialLocationsPreserved
    pack_masks(ds,raw);save(ds,path)
    return original,raw,offset


@pytest.mark.parametrize("matrix",[
    [[1,0],[0,1]],[[1,0],[0,-1]],[[-1,0],[0,1]],[[-1,0],[0,-1]],
    [[0,1],[1,0]],[[0,-1],[1,0]],[[0,1],[-1,0]],[[0,-1],[-1,0]],
])
@pytest.mark.parametrize("oblique",[False,True])
def test_full_grid_signed_permutations_preserve_exact_pixels_and_corners(tmp_path,matrix,oblique):
    ct,path,expected,paths,*_=make(tmp_path,oblique=oblique)
    original,raw,offset=reindex_fixture_seg(path,matrix)
    report=audit_patient(ct,path,expected)
    for index,row in enumerate(report["seg"]["frames"]):
        mapping=row["grid_mapping"]
        assert mapping["seg_column_row_to_ct_column_row"]==matrix
        assert mapping["ct_column_row_offset"]==offset.tolist()
        assert mapping["interpolation"] is False and mapping["full_grid_bijection"] is True
        assert mapping["maximum_corner_lps_residual_mm"]<1e-7
        assert row["source_spatial_locations_preserved"] is None
        assert row["mapped_ct_binary_pixels_sha256"]==hashlib.sha256(b"seg-mapped-ct-binary-u8-1\0"+b"5\0"+b"3\0"+original[index].tobytes()).hexdigest()
        assert row["binary_pixels_sha256"]==hashlib.sha256(f"seg-binary-u8-1\0{raw.shape[2]}\0{raw.shape[1]}\0".encode()+raw[index].tobytes()).hexdigest()
        # Independently reconstruct the physical corner, with row/column spacing unequal.
        source=pydicom.dcmread(paths[index%3],stop_before_pixels=True)
        ciop=np.array(source.ImageOrientationPatient,float);caxes=np.column_stack((ciop[:3]*.5,ciop[3:]*2))
        siop=np.array(row["image_orientation_patient"]);sps=np.array(row["pixel_spacing_row_column_mm"])
        saxes=np.column_stack((siop[:3]*sps[1],siop[3:]*sps[0]))
        for corner in [[0,0],[raw.shape[2]-1,raw.shape[1]-1]]:
            xy=np.array(matrix)@corner+offset
            assert np.allclose(np.array(row["image_position_patient"])+saxes@corner,
                               np.array(source.ImagePositionPatient,float)+caxes@xy,rtol=0,atol=1e-7)
    if matrix[0][0]==0:
        assert (report["seg"]["rows"],report["seg"]["columns"])==(5,3)
        assert (report["ct"]["rows"],report["ct"]["columns"])==(3,5)


@pytest.mark.parametrize("change",["scale","rotation","shear","crop","half_pixel","plane","wrong_sop","small_spacing_half_pixel"])
def test_reindex_cannot_repair_nonbijective_or_wrong_reference_geometry(tmp_path,change):
    ct,path,expected,paths,sops,_=make(tmp_path)
    reindex_fixture_seg(path,[[1,0],[0,-1]])
    ds=pydicom.dcmread(path);shared=ds.SharedFunctionalGroupsSequence[0]
    if change=="scale": shared.PixelMeasuresSequence[0].PixelSpacing=[2,.51]
    elif change=="rotation": shared.PlaneOrientationSequence[0].ImageOrientationPatient=floats([math.sqrt(.5),math.sqrt(.5),0,math.sqrt(.5),-math.sqrt(.5),0])
    elif change=="shear": shared.PlaneOrientationSequence[0].ImageOrientationPatient=[1,0,0,.1,-1,0]
    elif change=="crop":
        masks=ds.pixel_array[:,:,:-1].copy();ds.Columns-=1;pack_masks(ds,masks)
    elif change in {"half_pixel","plane","small_spacing_half_pixel"}:
        delta=.25 if change=="half_pixel" else 1.5
        if change=="small_spacing_half_pixel":
            delta=.00025
            for p in paths:
                d=pydicom.dcmread(p);d.PixelSpacing=[2,.0005];save(d,p)
            shared.PixelMeasuresSequence[0].PixelSpacing=[2,.0005]
        for fg in ds.PerFrameFunctionalGroupsSequence:
            position=list(map(float,fg.PlanePositionSequence[0].ImagePositionPatient))
            position[2 if change=="plane" else 0]+=delta
            fg.PlanePositionSequence[0].ImagePositionPatient=floats(position)
    elif change=="wrong_sop":
        ds.PerFrameFunctionalGroupsSequence[0].DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID=sops[1]
    save(ds,path)
    with pytest.raises(GeometryAuditError): audit_patient(ct,path,expected)


def test_overlap_is_checked_after_each_frames_own_integer_reindex(tmp_path):
    ct,path,expected,*_=make(tmp_path);ds=pydicom.dcmread(path);masks=ds.pixel_array.copy()
    shared=ds.SharedFunctionalGroupsSequence[0];orientation=copy.deepcopy(shared.PlaneOrientationSequence)
    measure=copy.deepcopy(shared.PixelMeasuresSequence)
    del shared.PlaneOrientationSequence;del shared.PixelMeasuresSequence
    for index,fg in enumerate(ds.PerFrameFunctionalGroupsSequence):
        fg.PlaneOrientationSequence=copy.deepcopy(orientation);fg.PixelMeasuresSequence=copy.deepcopy(measure)
        if index>=3:
            masks[index]=masks[index-3][::-1]
            fg.PlaneOrientationSequence[0].ImageOrientationPatient=[1,0,0,0,-1,0]
            position=list(map(float,fg.PlanePositionSequence[0].ImagePositionPatient));position[1]+=4
            fg.PlanePositionSequence[0].ImagePositionPatient=floats(position)
            # A different raw IPP is a distinct nominal dimension value,
            # even though the complete flipped grid maps onto the same CT.
            fg.FrameContentSequence[0].DimensionIndexValues=[2,index+1]
    assert not np.logical_and(masks[0],masks[3]).any()
    pack_masks(ds,masks);save(ds,path)
    with pytest.raises(GeometryAuditError,match="masks overlap"):
        audit_patient(ct,path,expected)


def dimension_conflict_fixture(tmp_path,kind):
    ct,path,expected,*_=make(tmp_path);ds=pydicom.dcmread(path);masks=ds.pixel_array.copy()
    if kind=="forward":
        ds.PerFrameFunctionalGroupsSequence=Sequence([ds.PerFrameFunctionalGroupsSequence[i] for i in [0,4]])
        masks=masks[[0,4]];ds.NumberOfFrames=2
        ds.PerFrameFunctionalGroupsSequence[1].FrameContentSequence[0].DimensionIndexValues=[2,1]
    else:
        for fg in ds.PerFrameFunctionalGroupsSequence[3:]:
            number=int(fg.FrameContentSequence[0].DimensionIndexValues[1])
            fg.FrameContentSequence[0].DimensionIndexValues=[2,number+10 if kind=="reverse" else 4-number]
    pack_masks(ds,masks);save(ds,path)
    return ct,path,expected


@pytest.mark.parametrize("kind",["forward","reverse","both"])
def test_diagnosis_quarantines_full_dimension_evidence_without_repair(tmp_path,kind):
    ct,path,expected=dimension_conflict_fixture(tmp_path,kind)
    before={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in [*ct.glob("*.dcm"),path]}
    with pytest.raises(GeometryAuditError,match="dimension indices contradict"):
        audit_patient(ct,path,expected,tmp_path/"strict")
    assert not (tmp_path/"strict").exists()
    report=diagnose_patient(ct,path,expected,tmp_path/"diagnosis")
    assert report["status"]=="quarantined" and report["geometry_verified"] is True
    assert report["dimension_indices_consistent"] is False
    assert report["production_eligible"] is False and report["source_indices_repaired"] is False
    assert report["dicom_conformance_certified"] is False
    kinds={issue["kind"] for issue in report["dimension_index_issues"]}
    wanted={"same_index_different_nominal_value"} if kind=="forward" else {"same_nominal_value_different_indices"}
    if kind=="both":wanted={"same_index_different_nominal_value","same_nominal_value_different_indices"}
    assert kinds==wanted
    assert report["seg"]["frame_count"]==(2 if kind=="forward" else 6)
    raw=pydicom.dcmread(path,stop_before_pixels=True)
    assert [row["dimension_index_values"] for row in report["seg"]["frames"]]==[
        list(map(int,fg.FrameContentSequence[0].DimensionIndexValues)) for fg in raw.PerFrameFunctionalGroupsSequence]
    for issue in report["dimension_index_issues"]:
        assert issue["dimension_organization_uid"]==str(raw.DimensionOrganizationSequence[0].DimensionOrganizationUID)
        assert issue["dimension_index_pointer"]==0x00200032
        assert len(issue["observations"])>=2
        for observation in issue["observations"]:
            fg=raw.PerFrameFunctionalGroupsSequence[observation["frame_index"]]
            assert observation["nominal_value"]==list(map(float,fg.PlanePositionSequence[0].ImagePositionPatient))
    assert report["input_manifest"]["contract"]["version"]=="spine-ct-binary-seg-diagnosis-1"
    assert report["semantics"]["normal_or_negative_labels_created"]==0
    assert report["semantics"]["sft_rows_created"]==0
    assert before=={p:(p.read_bytes(),p.stat().st_mtime_ns) for p in before}
    assert diagnose_patient(ct,path,expected)==report


@pytest.mark.parametrize("fault",["position","reference","checksum","overlap"])
def test_dimension_diagnosis_never_bypasses_other_evidence_failures(tmp_path,fault):
    ct,path,expected=dimension_conflict_fixture(tmp_path,"both")
    ds=pydicom.dcmread(path)
    if fault=="position": ds.PerFrameFunctionalGroupsSequence[-1].PlanePositionSequence[0].ImagePositionPatient=[10,20,99]
    elif fault=="reference": ds.PerFrameFunctionalGroupsSequence[-1].DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID=generate_uid()
    elif fault=="overlap":
        masks=ds.pixel_array.copy();masks[3]=masks[0];pack_masks(ds,masks)
    save(ds,path)
    if fault=="checksum":
        sidecar=checksum_file(ct);lines=sidecar.read_text().splitlines();lines[1]=lines[1].split(",")[0]+","+"0"*32
        sidecar.write_text("\n".join(lines)+"\n")
    with pytest.raises(GeometryAuditError):diagnose_patient(ct,path,expected,tmp_path/"diagnosis")
    assert not (tmp_path/"diagnosis").exists()


def test_consistent_diagnosis_still_does_not_certify_production_or_medical_truth(tmp_path):
    ct,path,expected,*_=make(tmp_path)
    report=diagnose_patient(ct,path,expected)
    assert report["status"]=="passed" and report["dimension_indices_consistent"] is True
    assert report["dimension_index_issues"]==[] and report["production_eligible"] is False
    assert report["semantics"]["medical_truth_verified"] is False
