"""Check whole-exam inputs without opening test rows or mixing label sources."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_petwb_bone_rrg import volume_header
from PIL import Image

from finetune_data_lab.rrg import asset, file_sha, require, rows
from finetune_data_lab.storage import digest, read_json, write_json

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT.parent / "datasets"
COHORTS = {
    "bone-rrg-ct-training-research-v1": "CT",
    "petwb-bone-rrg-v2": "CT+PET",
    "bone-rrg-3d-holdout-v2": "mixed",
    "dolchid-rrg-cbct-holdout-v1": "CBCT_selected_slice",
    "myeloma-rrg-holdout-v2": "CT",
    "spine-mets-rrg-holdout-v1": "CT",
    "graz-wrist-rrg-holdout-v1": "XR_exam",
}


def check_image(item):
    path, pin = item
    require(file_sha(path) == pin, "Exam image identity changed")
    if path.name.endswith(".nii.gz"):
        return volume_header(path)["shape"]
    with Image.open(path) as image:
        image.verify()
        return image.size


def collect():
    catalog = {Path(a["path"]).name: a for a in read_json(DATA / "catalog.json")["assets"]
               if Path(a["path"]).name in COHORTS}
    stats, matched, assignments, work = {}, {}, {}, {}
    pet_origins = {}
    for name, modality in COHORTS.items():
        item = catalog[name]
        root = DATA / item["path"]
        receipt = read_json(root.with_suffix(".validation.json"))
        require(item["manifest_sha256"] == receipt["manifest_sha256"] == file_sha(root / "manifest.json")
                and item["splits"] == receipt["splits"], "Exam manifest pin or partition counts differ")
        manifest = read_json(root / "manifest.json")
        pet = name == "petwb-bone-rrg-v2"
        source = manifest["index_sha256"] if pet else manifest.get("files", manifest.get("artifacts"))
        if pet:
            frozen = read_json(root / "audit.json")["frozen_split"]
            require(digest(frozen) == manifest["split_manifest_sha256"], "PETWB grouping changed")
        exams, patients = set(), {}
        for split in ("train", "validation"):
            count = receipt["splits"][split]
            if not count:
                continue
            require(split != "train" or not root.is_relative_to(DATA / "benchmarks"), "Evaluation-only asset")
            filename = split + ".jsonl"
            path = asset(root, filename)
            pin = source[filename]
            require(file_sha(path) == (pin["sha256"] if isinstance(pin, dict) else pin), "Changed exam metadata")
            group = rows(path)
            require(len(group) == count, "Wrong partition count")
            inputs, sources = [], Counter()
            for record in group:
                exam = record.get("exam_id") or record["study_id"]
                patient = record.get("patient_id") or record["patient_group"]
                require(exam and patient and exam not in exams and patients.setdefault(patient, split) == split
                        and (frozen[exam] if pet else record["split"]) == split, "Patient or exam conflict")
                exams.add(exam)
                target = record.get("output", record)
                require(all(target[k].strip() for k in ("findings", "impression")), "Empty reference")
                images = record.get("images") or [record.get("image") or record["input"]["image"]]
                views = record.get("modalities")
                require(len(set(images)) == len(images) and (not views or len(views) == len(images)),
                        "View count or modality differs")
                sources[record.get("report_source") or ("original_clinical" if pet else "source_annotation")] += 1
                inputs.append(len(images))
                pins = []
                for image in images:
                    path = asset(root, image)
                    if pet:
                        evidence = read_json(path.parent / "receipt.json")
                        require(evidence["study_id"] == exam, "Wrong PETWB pairing")
                        pin = evidence["files"][path.name]["sha256"]
                    else:
                        pin = source[image]
                        pin = pin["sha256"] if isinstance(pin, dict) else pin
                    require(assignments.setdefault(pin, split) == split, "Repeated image across partitions")
                    work[path] = pin
                    pins.append(pin)
                if views == ["CT", "PET"] and split == "validation":
                    pet_origins.setdefault(exam, set()).add(name)
                    binding = (pins, target["findings"], target["impression"])
                    require(matched.setdefault(exam, binding) == binding, "PETWB comparison changed")
            stats[f"{name}/{split}"] = {"exam_count": count, "input_count": sum(inputs),
                "input_type": modality, "inputs_per_exam": dict(Counter(inputs)), "references": dict(sources),
                "patient_groups": sum(s == split for s in patients.values()), "manifest_sha256": item["manifest_sha256"]}
    require(len(matched) == 5 and all(names == {"petwb-bone-rrg-v2", "bone-rrg-3d-holdout-v2"}
                                      for names in pet_origins.values()), "Unexpected PETWB validation identity")
    with ThreadPoolExecutor(max_workers=4) as pool:
        dimensions = list(pool.map(check_image, work.items()))
    return {"cohorts": stats, "validated_files": len(work), "unique_image_digests": len(assignments),
            "volumes": sum(len(dims) == 3 for dims in dimensions), "test_rows_opened": 0,
            "repeated_petwb_validation_exams": len(matched), "model_preprocessing": False,
            "unique_validation_exams": sum(v["exam_count"] for k, v in stats.items()
                                           if k.endswith("/validation")) - len(matched),
            "clinical_validation": False}


if __name__ == "__main__":
    result = collect()
    write_json(PROJECT / "runs/btxrd-xr-rrg-v2/exams.json", result)
    print({k: v for k, v in result.items() if k != "cohorts"})
