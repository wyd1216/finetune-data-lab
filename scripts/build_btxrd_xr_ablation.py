"""Local, train-only XR ablations. A view inherits the immutable v2 media root."""

import argparse
import random
import tempfile
from collections import Counter
from pathlib import Path

from finetune_data_lab.rrg import (
    asset,
    export_visual_report,
    file_sha,
    jsonl,
    require,
    rows,
    verify_report_release,
)
from finetune_data_lab.storage import RunLock, read_json, write_json

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent / "datasets/bone_tumor/releases"
PARENT = ROOT / "btxrd-xr-rrg-v2"
SAMPLING = ROOT / "btxrd-rrg-priority-xr-v1"
OUT = PROJECT / "runs/btxrd-xr-ablation-v1"
PARENT_SHA = "78de91e444b0fd4fb0a53d71a54c75aadbdb4bf93024892a1098b1e427b76adb"
SAMPLING_SHA = "ca2eeaf021112205a735c65ff019e8bc4e8cdb8280f2d841a30270568cc0df3c"
ARMS = ("bridge", "compact", "varied")
PROMPTS = (
    "Write concise English Findings and Impression about the target of bone tumor on this radiograph. "
    "Use image-relative locations if a target is present.",
    "Report this X-ray in English using Findings and Impression. Assess the target bone lesion and locate it "
    "within the image if visible.",
    "Assess this radiograph for a focal bone lesion. Give Findings and Impression and describe the center "
    "of a visible target by image row and column.",
    "Give brief English Findings and Impression for this bone tumor assessment. Specify the location of any "
    "target lesion using image thirds.",
    "Describe the target bone lesion status in this X-ray. Include a grid position if present. "
    "Use the headings Findings and Impression.",
    "Is the target bone lesion visible? Write an English radiographic report with Findings and Impression. "
    "Give its image-relative row and column when present.",
    "Provide Findings and Impression for this radiograph. Address the presence of a focal bone tumor and "
    "its position within the image if visible.",
    "Read this radiograph for a focal bone lesion. In Findings and Impression, indicate whether the target "
    "is seen. Localize a visible target on the three-by-three image grid.",
)


def allocate(evidence):
    """Balance prompts within each class, independently of source row order."""
    result = [None] * len(evidence)
    rng = random.Random(42)
    for status in (False, True):
        indices = [i for i, e in enumerate(evidence) if e["target_present"] is status]
        require(len(indices) % len(PROMPTS) == 0, "Cannot balance instructions")
        rng.shuffle(indices)
        for j, i in enumerate(indices):
            result[i] = j % len(PROMPTS)
    return result


def target(e):
    """Only image-relative geometry and the scope of the original control are asserted."""
    require(len(e["regions"]) == int(e["target_present"]), "Single-region comparison only")
    if e["target_present"]:
        row, col = e["regions"][0]["cell"]
        finding = f"A focal bone lesion is visible in the {row} row and {col} column."
        impression = "Focal bone lesion present."
    else:
        require(e["source_class"] == "normal", "Missing geometry alone cannot establish absence")
        finding = "No target bone tumor is visible."
        impression = "No target bone tumor identified."
    return f"Findings: {finding}\nImpression: {impression}"


def build(folder):
    require(verify_report_release(PARENT)["manifest_sha256"] == PARENT_SHA, "Parent release changed")
    require(file_sha(SAMPLING / "manifest.json") == SAMPLING_SHA, "Sampling manifest changed")
    recipe = read_json(SAMPLING / "manifest.json")
    path = asset(SAMPLING, "random.jsonl")
    require(recipe["split"] == "train" and file_sha(path) == recipe["files"][path.name], "Sampling pin changed")
    sample = rows(path)
    parents = {r["source_id"]: (r, e) for r, e in zip(rows(PARENT / "accepted.jsonl"),
                                                       rows(PARENT / "evidence.jsonl"), strict=True)}
    aligned = [parents[r["id"]] for r in sample]
    require(len(sample) == len({r["image_sha256"] for r in sample}) == 512, "Training selection differs")
    for s, (r, e) in zip(sample, aligned, strict=True):
        require(r["split"] == s["split"] == "train" and s["id"] == e["source_id"] == r["source_id"]
                and s["image_sha256"] == r["image_sha256"] == e["image_identity"]["sha256"]
                and s["positive"] == e["target_present"] and s["instruction"] == PROMPTS[0]
                and (not s["positive"] or s["grid"] == e["regions"][0]["cell"]), "Original sample changed")
    assignment = allocate([e for _, e in aligned])
    for arm in ARMS:
        view = []
        for j, (r, e) in zip(assignment, aligned, strict=True):
            instruction = PROMPTS[j if arm == "varied" else 0]
            report = r["report"] if arm == "bridge" else target(e)
            view.append({"images": [r["image"]], "instruction": instruction, "report": report,
                         "source_id": r["source_id"], "image_sha256": r["image_sha256"], "split": "train"})
        (folder / f"{arm}.jsonl").write_text(jsonl(view))
        for framework in ("trl", "llamafactory"):
            (folder / f"{arm}.{framework}.jsonl").write_text(jsonl(export_visual_report(r, framework) for r in view))
    counts = Counter((j, e["target_present"]) for j, (_, e) in zip(assignment, aligned, strict=True))
    require(len(counts) == 16 and set(counts.values()) == {32}, "Prompt/class imbalance")
    write_json(folder / "manifest.json", {"version": OUT.name, "split": "train", "status": "experiment",
        "source_group": read_json(PARENT / "manifest.json")["source_group"], "license": "CC BY 4.0",
        "media_root": PARENT.name, "parent_sha256": PARENT_SHA, "selection_sha256": SAMPLING_SHA,
        "prompt_count": len(PROMPTS), "seed": 42, "images": 512, "positive": 256, "arms": list(ARMS),
        "builder_sha256": file_sha(Path(__file__)), "files": {p.name: file_sha(p) for p in sorted(folder.iterdir())}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with RunLock(OUT), tempfile.TemporaryDirectory(dir=OUT) as scratch:
        stage = Path(scratch) / "views"
        stage.mkdir()
        build(stage)
        dest = OUT / "views"
        if args.verify:
            def pins(p):
                return {f.name: file_sha(f) for f in p.iterdir()}
            require(pins(stage) == pins(dest), "View replay mismatch")
        else:
            require(not dest.exists(), "Use --verify for an existing view")
            stage.rename(dest)
        print(dest, file_sha(dest / "manifest.json"))


if __name__ == "__main__":
    main()
