"""Deterministic XR v3 candidate and independent replay from the verified XR v2 evidence."""

import hashlib
import json
import random
import re
import shutil
import stat
from collections import Counter
from pathlib import Path

from .rrg import (
    asset,
    export_visual_report,
    file_sha,
    jsonl,
    require,
    rows,
    verify_report_release,
)
from .storage import read_json, write_json

PROJECT = Path(__file__).resolve().parents[2]
SHARED = PROJECT.parent / "datasets"
RELEASES = SHARED / "bone_tumor/releases"
PARENT = RELEASES / "btxrd-xr-rrg-v2"
SAMPLE = RELEASES / "btxrd-rrg-priority-xr-v1"
UNION = SHARED / "benchmarks/identity-union-v8.json"
NAME = "btxrd-xr-rrg-v3"
OUT = PROJECT / "runs" / NAME
PINS = {
    "parent": "78de91e444b0fd4fb0a53d71a54c75aadbdb4bf93024892a1098b1e427b76adb",
    "sampling": "ca2eeaf021112205a735c65ff019e8bc4e8cdb8280f2d841a30270568cc0df3c",
    "identity_v8": "34be87bd3c586105f28603b1fc6ce6b7fabe944156d6128cff9520969136e9a6",
    "reserved_ids": "0dbcb5843e78036b4b491d2ede4de8af9f82b0f1318e38ab86ccf4a7c8bad207",
}
SEED = 42
PROMPTS = (
    "Write English Findings and Impression. Assess the target bone lesion on this X-ray. If visible, give one center by image row and column.",
    "Give a concise report of this radiograph under Findings and Impression. Locate one visible target bone lesion using the image thirds.",
    "Does this X-ray show a focal bone lesion? State your assessment in Findings and Impression. If present, give a center row and column.",
    "Assess this image for the target bone tumor and localize it when seen. Use separate Findings and Impression headings.",
    "Use an upper, middle or lower row and an image-left, central or image-right column to place one visible bone lesion. Write Findings and Impression including lesion status.",
    "Name one grid location when a focal bone lesion is seen. Report target presence or absence on this X-ray in Findings and Impression.",
    "Describe the image-relative position of one target if present. Give brief English Findings and Impression on whether a bone lesion is visible.",
    "Use image thirds to localize one visible lesion. Assess the target bone tumor in a short radiographic report with Findings and Impression.",
    "State whether a focal bone lesion is present, absent or uncertain. Provide English Findings and Impression with one image-relative center when visible.",
    "Is there a visible target bone lesion? Give short English Findings and Impression and, if positive, place one center on a three-by-three grid.",
    "Read this radiograph. Include Findings and Impression on the target bone tumor and a grid location if a lesion is visible.",
    "In separate Findings and Impression sections, describe focal bone lesion status on this film. If applicable, give a single lesion center within the image.",
    "Report a row and column for a target lesion when it can be seen. Indicate whether a bone lesion is visible, absent or indeterminate in Findings and Impression.",
    "For this X-ray, give the status of the target bone lesion. Use English Findings and Impression and include one center using image thirds if present.",
    "Check for a focal bone lesion, including small foci. Use Findings and Impression, with one image row and column for a visible target.",
    "Which image third contains the center of a visible target, vertically and horizontally? Write Findings and Impression on the presence of a focal bone lesion.",
)


def reservations(evidence, sample):
    """Reconstruct the previous auxiliary calibration partition without reading any predictions."""
    rng = random.Random(SEED)
    rng.sample([i for i, r in enumerate(sample) if r["positive"]], 64)
    additions = rng.sample([r["source_id"] for r in evidence if len(r["regions"]) > 1], 64)
    used = set(additions) | {r["id"] for r in sample}
    rng = random.Random(SEED)
    held = set()
    for positive in (False, True):
        held.update(rng.sample([r["source_id"] for r in evidence
                                if r["source_id"] not in used and r["target_present"] is positive], 160))
    pin = hashlib.sha256(json.dumps(sorted(held), separators=(",", ":")).encode()).hexdigest()
    require(len(held) == 320 and pin == PINS["reserved_ids"], "Calibration reservation changed")
    return held


def stratum(e):
    regions = e["regions"]
    if not regions:
        return "control"
    areas = [r["box_area_fraction"] for r in regions]
    if len(areas) == 1:
        return "small" if areas[0] < .01 else "large"
    if max(areas) < .01:
        return "multi_small"
    return "multi_mixed" if min(areas) < .01 else "multi_large"


def focus(e):
    """One explicitly requested center in prose, every region retained for the detector."""
    require(e["target_present"] == bool(e["regions"]), "Conflicting status and geometry")
    if not e["regions"]:
        require(e["source_class"] == "normal", "Unsupported control")
        return None
    return min(range(len(e["regions"])), key=lambda j: (e["regions"][j]["box_area_fraction"], j))


def record(e, prompt_index):
    j = focus(e)
    if j is None:
        findings = "No target bone tumor is visible."
        impression = "No target bone tumor identified."
    else:
        row, col = e["regions"][j]["cell"]
        findings = f"A focal bone lesion is visible in the {row} row and {col} column."
        impression = "Focal bone lesion present."
    return {"source_id": e["source_id"], "image": e["image"], "images": [e["image"]],
            "image_sha256": e["image_identity"]["sha256"], "instruction": PROMPTS[prompt_index],
            "report": f"Findings: {findings}\nImpression: {impression}", "findings": findings,
            "impression": impression, "report_source": "synthetic_source_annotation", "split": "train"}


def choose(pool, sample):
    """Keep every control and 144 positive slots. Only the remaining 112 positives change."""
    rng = random.Random(SEED)
    same = [r["id"] for r in sample]
    original = set(same)
    require(len(original) == len(same) == 512 and original <= pool.keys(), "Unbound control cohort")
    slots = {key: [i for i, sid in enumerate(same) if stratum(pool[sid]) == key]
             for key in ("small", "large", "control")}
    require([len(v) for v in slots.values()] == [127, 129, 256], "Reference strata changed")
    keep = {k: rng.sample(slots[k], n) for k, n in (("small", 96), ("large", 48), ("control", 256))}
    replacements = sorted(set(range(512)) - {i for v in keep.values() for i in v})
    rng.shuffle(replacements)
    selected = same.copy()
    for k, n in (("small", 48), ("multi_small", 32), ("multi_mixed", 32)):
        candidates = [sid for sid in pool if sid not in original and stratum(pool[sid]) == k]
        # Prefer coverage beyond the central grid cell, with a reproducible tie-break.
        rng.shuffle(candidates)
        candidates.sort(key=lambda sid: tuple(pool[sid]["regions"][focus(pool[sid])]["cell"]) == ("middle", "central"))
        require(len(candidates) >= n, "Insufficient candidates")
        for sid in candidates[:n]:
            selected[replacements.pop()] = sid
    require(not replacements and len(set(selected)) == 512, "Repeated or missing replacement")
    allocation = {}
    for k in ("control", "small", "large", "multi_small", "multi_mixed"):
        indices = [i for i, sid in enumerate(selected) if stratum(pool[sid]) == k]
        rng.shuffle(indices)
        for n, i in enumerate(indices):
            allocation[selected[i]] = allocation[same[i]] = n % len(PROMPTS)
    for positive in (False, True):
        counts = Counter(allocation[sid] for sid in allocation if pool[sid]["target_present"] is positive)
        remaining = [sid for sid in pool if sid not in allocation and pool[sid]["target_present"] is positive]
        rng.shuffle(remaining)
        for sid in remaining:
            index = min(range(len(PROMPTS)), key=lambda i: (counts[i], i))
            allocation[sid] = index
            counts[index] += 1
        require(max(counts.values()) - min(counts.values()) <= 1, "Imbalanced full training prompts")
    for ids in (same, selected):
        counts = Counter((allocation[sid], pool[sid]["target_present"]) for sid in ids)
        require(len(counts) == 32 and set(counts.values()) == {16}, "Prompt leaks training class")
    return {"v3_same": same, "v3": selected}, allocation


def summary(group):
    pos = [r for r in group if r["regions"]]
    return {"images": len(group), "positive": len(pos), "controls": len(group) - len(pos),
            "regions": sum(len(r["regions"]) for r in pos),
            "small_regions": sum(b["box_area_fraction"] < .01 for r in pos for b in r["regions"]),
            "strata": dict(Counter(map(stratum, group))),
            "noncentral_focus": sum(tuple(r["regions"][focus(r)]["cell"]) != ("middle", "central") for r in pos)}


_SHA256 = re.compile(r"[0-9a-f]{64}")
_REQUIRED_FILES = frozenset({
    "accepted.jsonl",
    "evidence.jsonl",
    "dataset_info.json",
    "DATA_CARD.md",
    "views.json",
    "summary.json",
    "trl/train.jsonl",
    "trl/validation.jsonl",
    "trl/test.jsonl",
    "llamafactory/train.jsonl",
    "llamafactory/validation.jsonl",
    "llamafactory/test.jsonl",
})


def _paths(data_root=None):
    if data_root is None:
        return PARENT, SAMPLE, UNION
    shared = Path(data_root)
    releases = shared / "bone_tumor/releases"
    return (
        releases / "btxrd-xr-rrg-v2",
        releases / "btxrd-rrg-priority-xr-v1",
        shared / "benchmarks/identity-union-v8.json",
    )


def derive(*, data_root=None):
    parent_dir, sample_dir, union_path = _paths(data_root)
    require(verify_report_release(parent_dir)["manifest_sha256"] == PINS["parent"]
            and file_sha(sample_dir / "manifest.json") == PINS["sampling"]
            and file_sha(union_path) == PINS["identity_v8"], "Wrong source or identity manifest")
    parent = read_json(parent_dir / "manifest.json")
    require(parent["source_pins"]["identity_v8"] == PINS["identity_v8"], "Parent exclusion version changed")
    recipe = read_json(sample_dir / "manifest.json")
    path = asset(sample_dir, "random.jsonl")
    require(file_sha(path) == recipe["files"]["random.jsonl"] and recipe["split"] == "train", "Sampling pin changed")
    sample, evidence = rows(path), rows(parent_dir / "evidence.jsonl")
    held = reservations(evidence, sample)
    union = read_json(union_path)
    excluded = {r.get(k) for field in ("images", "raw_images", "undecodable_images")
                for r in union[field] for k in ("sha256", "pixel_sha256") if r.get(k)}
    pool = {}
    for e in evidence:
        info = e["image_identity"]
        require(e["status"] == "eligible" and e["source_group"] == parent["source_group"]
                and not {info["sha256"], info["pixel_sha256"]} & excluded, "Blocked or unrelated image")
        if e["source_id"] not in held:
            pool[e["source_id"]] = dict(e, focus_index=focus(e), stratum=stratum(e))
    require(len(pool) == len({e["image_identity"]["pixel_sha256"] for e in pool.values()}) == 2868,
            "Changed eligible image count")
    for r in sample:
        e = pool[r["id"]]
        require(r["split"] == "train" and r["image_sha256"] == e["image_identity"]["sha256"]
                and r["positive"] == e["target_present"], "Sample binding changed")
    views, prompts = choose(pool, sample)
    targets = {sid: record(e, prompts[sid]) for sid, e in pool.items()}
    summary_data = {"full": summary(list(pool.values())), "reserved": len(held),
                    **{k: summary([pool[i] for i in v]) for k, v in views.items()}}
    details = {"schema_version": NAME, "source_pins": PINS, "source_group": parent["source_group"],
               "source_manifest_sha256": parent["source_manifest_sha256"], "evaluation_pins": parent["evaluation_pins"],
               "status": "partial", "license": parent["license"], "seed": SEED, "patient_count": None,
               "counts": {"train": len(pool), "validation": 0, "test": 0}, "prompt_count": len(PROMPTS),
               "small_area_upper_exclusive": .01, "medical_validation": False, "builder_sha256": file_sha(Path(__file__))}
    return targets, pool, views, summary_data, details


CARD = """# BTXRD XR-RRG v3 · local candidate · partial

Derived from the [BTXRD authors' original release](https://doi.org/10.6084/m9.figshare.27865398.v1), CC BY 4.0.
The v2 parent shares these images. Never concatenate versions or training views.
There are 2,868 train-only radiographs after excluding 320 previously reserved images.
Patient and examination identities are unknown. The source remains in one partition.
The original eligibility, pairing and near-duplicate exclusions are inherited from the pinned v2 release.

One synthetic English report per radiograph. A control excludes the target tumor only.
When multiple annotations exist, the prose names the center of the smallest source rectangle.
All rectangles and contours remain in evidence.jsonl for auxiliary supervision.
An annotation need not represent a distinct clinical lesion. Small means rectangle area strictly below
1% of image area, without an implication about physical size. No patient-side laterality is inferred.
Use only train.jsonl from the chosen framework as model input. Evidence contains privileged labels.
views.json contains ordered 512-image selections for the matched and enriched experiments.
Neither selection is an independent dataset. There is no independent clinical validation.
"""


def payload(targets, pool, views, summary_data, *, data_root=None):
    parent_dir, _, _ = _paths(data_root)
    data = {"accepted.jsonl": jsonl(targets.values()), "evidence.jsonl": jsonl(pool.values()),
            "dataset_info.json": asset(parent_dir, "dataset_info.json").read_text(), "DATA_CARD.md": CARD}
    for name, value in (("views", views), ("summary", summary_data)):
        data[f"{name}.json"] = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    for fw in ("trl", "llamafactory"):
        data[f"{fw}/train.jsonl"] = jsonl(export_visual_report(r, fw) for r in targets.values())
        for split in ("validation", "test"):
            data[f"{fw}/{split}.jsonl"] = ""
    return {k: value.encode() for k, value in data.items()}


def _is_sha256(value):
    return isinstance(value, str) and bool(_SHA256.fullmatch(value))


def _verify_portable(root: Path):
    """Self-verify an isolated v3 package without reading external source trees."""
    require(not root.is_symlink() and root.is_dir(), "Unexpected v3 package path or symlink")
    root = root.resolve(strict=True)
    entries = list(root.rglob("*"))
    actual = set()
    for entry in entries:
        mode = entry.lstat().st_mode
        require(not stat.S_ISLNK(mode), "Unexpected symlink in v3 package")
        if stat.S_ISDIR(mode):
            continue
        require(stat.S_ISREG(mode), "Unexpected non-regular file in v3 package")
        actual.add(entry.relative_to(root).as_posix())
    manifest_path = root / "manifest.json"
    require(manifest_path.is_file() and not manifest_path.is_symlink(), "Missing v3 manifest or unexpected symlink")
    manifest = read_json(manifest_path)
    require(isinstance(manifest, dict), "Invalid v3 manifest")
    require(manifest.get("schema_version") == NAME, "Unexpected v3 schema version")
    required_keys = {
        "source_pins", "source_group", "source_manifest_sha256", "evaluation_pins",
        "status", "license", "seed", "counts", "prompt_count",
        "small_area_upper_exclusive", "medical_validation", "builder_sha256", "files",
    }
    require(required_keys <= manifest.keys(), "Incomplete v3 manifest fields")
    source_pins = manifest["source_pins"]
    require(isinstance(source_pins, dict) and set(source_pins) == set(PINS)
            and all(_is_sha256(v) for v in source_pins.values()), "Invalid v3 source_pins")
    require(_is_sha256(manifest["source_manifest_sha256"]), "Invalid v3 source_manifest_sha256")
    require(isinstance(manifest["source_group"], str) and bool(manifest["source_group"].strip()),
            "Invalid v3 source_group")
    require(isinstance(manifest["license"], str) and bool(manifest["license"].strip()),
            "Invalid v3 license")
    evaluation_pins = manifest["evaluation_pins"]
    require(isinstance(evaluation_pins, dict)
            and all(isinstance(k, str) and bool(k.strip()) and _is_sha256(v)
                    for k, v in evaluation_pins.items()),
            "Invalid v3 evaluation_pins")
    require(manifest["status"] in ("partial", "complete"), "Invalid v3 manifest status")
    require(type(manifest["seed"]) is int and manifest["prompt_count"] == len(PROMPTS)
            and manifest["small_area_upper_exclusive"] == .01
            and manifest["medical_validation"] is False, "Invalid v3 manifest contract")
    require(_is_sha256(manifest["builder_sha256"]), "Invalid v3 builder_sha256")
    files = manifest["files"]
    require(isinstance(files, dict) and files and "manifest.json" not in files, "Invalid v3 files pin map")
    for name, pin in files.items():
        require(isinstance(name, str) and bool(name) and "\x00" not in name and "\\" not in name
                and _is_sha256(pin), f"Invalid v3 file pin entry: {name}")
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts and path.as_posix() == name,
                f"Unsafe v3 file path: {name}")
    require(actual == set(files) | {"manifest.json"}, "Unexpected v3 package contents")
    require(_REQUIRED_FILES <= files.keys(), "Missing required v3 package files")
    for name, pin in files.items():
        path = asset(root, name)
        require(not path.is_symlink() and file_sha(path) == pin, f"XR v3 digest mismatch for {name}")
    counts = manifest["counts"]
    require(isinstance(counts, dict) and set(counts) == {"train", "validation", "test"}
            and all(type(v) is int and v >= 0 for v in counts.values())
            and counts["train"] > 0 and counts["validation"] == 0 and counts["test"] == 0,
            "Invalid v3 split counts")
    targets = rows(root / "accepted.jsonl")
    evidence = rows(root / "evidence.jsonl")
    require(len(targets) == len(evidence) == counts["train"], "v3 row count mismatch")
    pool_by_id = {}
    seen_images = set()
    seen_pixels = set()
    prompt_lookup = {text: idx for idx, text in enumerate(PROMPTS)}
    for target, ref in zip(targets, evidence, strict=True):
        require(isinstance(target, dict) and isinstance(ref, dict), "Invalid v3 record")
        sid = ref.get("source_id")
        require(isinstance(sid, str) and bool(sid) and sid not in pool_by_id
                and target.get("source_id") == sid, "Invalid or duplicate v3 source_id")
        require(ref.get("status") == "eligible" and ref.get("source_group") == manifest["source_group"],
                "Ineligible or mismatched v3 evidence row")
        prompt_index = prompt_lookup.get(target.get("instruction"))
        require(prompt_index is not None, "Unknown v3 instruction prompt")
        identity = ref.get("image_identity")
        require(isinstance(identity, dict) and _is_sha256(identity.get("sha256"))
                and _is_sha256(identity.get("pixel_sha256")), "Invalid v3 evidence image_identity")
        require(isinstance(ref.get("image"), str) and bool(ref["image"].strip()),
                "Invalid v3 evidence image path")
        expected_target = record(ref, prompt_index)
        require(target == expected_target, "v3 accepted row differs from evidence derivation")
        require(ref.get("focus_index") == focus(ref) and ref.get("stratum") == stratum(ref),
                "v3 evidence focus or stratum mismatch")
        image = target.get("image")
        require(isinstance(image, str) and image in files and image not in seen_images
                and files[image] == target.get("image_sha256") == identity["sha256"],
                "v3 image pin binding mismatch")
        seen_images.add(image)
        pixel = identity["pixel_sha256"]
        require(pixel not in seen_pixels, "Duplicate v3 pixel identity")
        seen_pixels.add(pixel)
        pool_by_id[sid] = ref
    require(set(files) == _REQUIRED_FILES | seen_images, "Unexpected unreferenced v3 image files")
    views = read_json(root / "views.json")
    stats = read_json(root / "summary.json")
    require(isinstance(views, dict) and set(views) == {"v3_same", "v3"}, "Invalid v3 views.json")
    for view_ids in views.values():
        require(isinstance(view_ids, list) and len(set(view_ids)) == len(view_ids)
                and all(isinstance(sid, str) and sid in pool_by_id for sid in view_ids),
                "Invalid v3 view membership")
    require(isinstance(stats, dict) and type(stats.get("reserved")) is int and stats["reserved"] >= 0,
            "Invalid v3 summary.json")
    expected_stats = {
        "full": summary(evidence),
        "reserved": stats["reserved"],
        **{name: summary([pool_by_id[sid] for sid in view_ids]) for name, view_ids in views.items()},
    }
    require(stats == expected_stats, "v3 summary.json disagrees with evidence/views")
    dataset_info = read_json(root / "dataset_info.json")
    expected_info = {
        f"medical_vqa_{split}": {
            "file_name": f"llamafactory/{split}.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
            "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"},
        }
        for split in ("train", "validation", "test")
    }
    require(dataset_info == expected_info, "Invalid v3 dataset_info.json")
    for fw in ("trl", "llamafactory"):
        require(rows(root / fw / "train.jsonl") == [export_visual_report(r, fw) for r in targets]
                and not any(rows(root / fw / f"{split}.jsonl") for split in ("validation", "test")),
                f"XR v3 {fw} adapter mismatch")
    return {
        "valid": True,
        "schema_version": NAME,
        "manifest_sha256": file_sha(manifest_path),
        "counts": counts,
        "status": manifest["status"],
        "summary": stats,
        "scope": "portable_package_integrity",
        "source_replay_verified": False,
        "builder_sha256_matched": manifest["builder_sha256"] == file_sha(Path(__file__)),
    }


def materialize(root, *, verify_only, data_root=None, portable=False):
    """Check expected bytes against upstream evidence, including every adapter and media path."""
    root = Path(root)
    if portable:
        if not verify_only:
            raise ValueError("portable mode is only supported for verification")
        return _verify_portable(root)
    parent_dir, _, _ = _paths(data_root)
    targets, pool, views, stats, details = derive(data_root=data_root)
    files = {}
    for key, blob in payload(targets, pool, views, stats, data_root=data_root).items():
        if not verify_only:
            (root / key).parent.mkdir(parents=True, exist_ok=True)
            (root / key).write_bytes(blob)
        files[key] = hashlib.sha256(blob).hexdigest()
    for r in targets.values():
        key = r["image"]
        if not verify_only:
            (root / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(asset(parent_dir, key), root / key)
        files[key] = r["image_sha256"]
    manifest = {**details, "files": files}
    if not verify_only:
        write_json(root / "manifest.json", manifest)
    require(not root.is_symlink() and root.is_dir(), "Unexpected v3 package path or symlink")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink()}
    require(actual == set(files) | {"manifest.json"} and not (root / "manifest.json").is_symlink()
            and read_json(root / "manifest.json") == manifest, "Unexpected v3 package contents")
    for name, pin in files.items():
        path = asset(root, name)
        require(not path.is_symlink() and file_sha(path) == pin, f"XR v3 replay differs for {name}")
    return {"manifest_sha256": file_sha(root / "manifest.json"), "counts": details["counts"], "summary": stats}


def verify(root, *, data_root=None, portable=False):
    return materialize(Path(root), verify_only=True, data_root=data_root, portable=portable)
