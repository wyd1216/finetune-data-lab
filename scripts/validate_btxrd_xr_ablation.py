"""Check temporary media-bound views in an isolated framework worker. No training."""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from build_btxrd_xr_ablation import ARMS, OUT, PARENT, PARENT_SHA, build

from finetune_data_lab.framework_validation import run_worker
from finetune_data_lab.rrg import asset, file_sha, jsonl, require, rows
from finetune_data_lab.storage import read_json, write_json


def verify_views(views, rebuilt):
    manifest = read_json(views / "manifest.json")
    require(file_sha(rebuilt / "manifest.json") == file_sha(views / "manifest.json")
            and manifest["parent_sha256"] == PARENT_SHA
            and {p.name for p in views.iterdir()} == set(manifest["files"]) | {"manifest.json"},
            "Training view does not reproduce")
    for name, pin in manifest["files"].items():
        require(file_sha(asset(views, name)) == pin, f"Training view changed: {name}")
    return manifest


def validate(framework, processor, scratch):
    views = OUT / "views"
    rebuilt = scratch / "rebuilt"
    rebuilt.mkdir()
    build(rebuilt)
    manifest = verify_views(views, rebuilt)
    package = scratch / "view"
    (package / framework).mkdir(parents=True)
    write_json(package / "manifest.json", {"schema_version": "btxrd-xr-ablation-view-1"})
    shutil.copyfile(PARENT / "dataset_info.json", package / "dataset_info.json")
    evidence = {e["source_id"]: e for e in rows(PARENT / "evidence.jsonl")}
    selected = rows(rebuilt / "bridge.jsonl")
    (package / "evidence.jsonl").write_text(jsonl(evidence[r["source_id"]] for r in selected))
    for row in selected:
        name, = row["images"]
        source = asset(PARENT, name)
        destination = package / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        require(file_sha(destination) == row["image_sha256"], "Temporary image differs")
    for arm in ARMS:
        name = f"{arm}.{framework}.jsonl"
        shutil.copyfile(views / name, package / framework / "train.jsonl")
        require(file_sha(package / framework / "train.jsonl") == manifest["files"][name], "Adapter changed")
        work = scratch / arm
        work.mkdir()
        result = run_worker(framework, package, processor, len(selected), work, batch_size=7)
        export = result["real_export"]
        require(result["status"] == "passed" and export["samples"] == export["whole_image_pixel_checks"]
                == export["images"] == 512 and export["batches"][-1]["samples"] == 1, "Incomplete coverage")
        result.update(arm=arm, manifest_sha256=file_sha(views / "manifest.json"), adapter_sha256=file_sha(views / name))
        write_json(OUT / f"{arm}.{framework}.validation.json", result)
        print(framework, arm, export["samples"], export["supervised_tokens"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", choices=("trl", "llamafactory"))
    parser.add_argument("processor", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                          HF_HOME=tmp, XDG_CACHE_HOME=tmp)
        validate(args.framework, args.processor, Path(tmp))
