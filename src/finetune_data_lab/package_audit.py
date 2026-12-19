"""Read-only, aggregate diagnostics for verified QA and report packages."""
import multiprocessing
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import combinations, islice
from pathlib import Path

from .export import verify_export
from .quality import inspect_image_bytes, normalize_whitespace
from .rrg import SPLITS, XR_SCHEMAS, file_sha, release_files, release_version, report_patient_key, require, rows
from .rrg_history import record_images
from .storage import digest, read_json


@dataclass
class _Partition:
    images: set = field(default_factory=set)
    pixels: set = field(default_factory=set)
    patients: set = field(default_factory=set)
    targets: Counter = field(default_factory=Counter)
    prompts: dict = field(default_factory=lambda: defaultdict(Counter))
    references: int = 0
    identified: int = 0

    def add(self, patient, prompt, target):
        require(isinstance(target, str) and (prompt is None or isinstance(prompt, str)),
                "Invalid text fields in audited row")
        if patient:
            self.patients.add(patient)
            self.identified += 1
        key = digest(normalize_whitespace(target))
        self.targets[key] += 1
        if prompt:
            self.prompts[digest(normalize_whitespace(prompt))][key] += 1

    def report(self, pixels):
        repeated = [v for v in self.prompts.values() if v.total() > 1]
        return {"rows": self.targets.total(), "image_references": self.references,
                "distinct_image_bytes": len(self.images),
                "distinct_pixels": len(self.pixels) if pixels else None,
                "rows_with_patient_id": self.identified,
                "known_patient_groups": len(self.patients) or None,
                "distinct_targets": len(self.targets), "most_frequent_target_rows": max(self.targets.values()),
                "rows_with_prompt": sum(v.total() for v in self.prompts.values()),
                "distinct_prompts": len(self.prompts), "repeated_prompt_rows": sum(v.total() for v in repeated),
                "mode_rows_among_repeated_prompts": sum(max(v.values()) for v in repeated)}


def _pixel_key(path, pin):
    if path.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("Pixel audit requires PNG/JPEG images. Native CT volumes support byte comparison only.")
    raw = path.read_bytes()
    if raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[24:25] == b"\x10":
        from .grayscale16 import native_png16
        _, info = native_png16(raw)
        require(info["sha256"] == pin, "Native image changed after verification")
        return info["native_pixel_sha256"]
    return inspect_image_bytes(raw, pin)["pixel_sha256"]


def _pixel_keys(images, workers):
    if workers is None:
        # Process startup dominates small packages. Pillow decoding uses a
        # process-wide strictness lock, so threads would serialize the work.
        workers = min(4, os.cpu_count() or 1) if len(images) >= 64 else 1
    if workers == 1 or len(images) < 2:
        return {pin: _pixel_key(path, pin) for pin, path in images.items()}
    pending, result = iter(images), {}
    workers = min(workers, len(images))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        while batch := list(islice(pending, workers * 16)):
            keys = pool.map(_pixel_key, (images[pin] for pin in batch), batch, chunksize=4)
            result.update(zip(batch, keys, strict=True))
    return result


def _patient(scope, value):
    return (scope, value.strip()) if isinstance(value, str) and value.strip() else None


def _entries(root, manifest):
    schema = manifest.get("schema_version")
    if schema in (1, 2, 3, 4, 5):
        patients = {}
        for r in rows(root / "sources.jsonl"):
            scope = ("qa", r["source"])
            if r["source"] == "huggingface":
                scope += (r["metadata"].get("dataset"),)
            patients[r["id"]] = _patient(scope, r.get("patient_id"))
        for r in rows(root / "accepted.jsonl"):
            yield (r["split"], patients[r["evidence_id"]], [i["path"] for i in r["images"]],
                   r["qa"]["question"], r["qa"]["answer"])
    elif schema in XR_SCHEMAS:
        for r in rows(root / "accepted.jsonl"):
            yield r["split"], None, r["images"], r["instruction"], r["report"]
    else:
        # Different releases can include the same cohort, e.g. public XR and HME.
        version = release_version(manifest)
        pins = release_files(manifest)
        for split in SPLITS:
            name = f"{split}.jsonl"
            if name not in pins:
                continue
            for r in rows(root / name):
                output = r.get("output", r)
                key = report_patient_key(version, r)
                patient = (("rrg", key.split(":", 1)[0]), key)
                target = r.get("report") or (output["findings"] + "\n" + output["impression"])
                prompt = r.get("instruction") or (
                    r["input"].get("prompt") if isinstance(r.get("input"), dict) else None
                )
                yield split, patient, record_images(r), prompt, target


def _read_package(package, pixel_inputs):
    root = Path(package).resolve(strict=True)
    result = verify_export(root)
    manifest = read_json(root / "manifest.json")
    schema = manifest.get("schema_version")
    qa = schema in (1, 2, 3, 4, 5)
    if not qa and schema not in XR_SCHEMAS and result.get("scope") != "package_integrity":
        raise ValueError("Overlap audit supports QA schemas 1–5 and verified RRG releases")
    pins = manifest["artifacts"] if qa else release_files(manifest)
    identity = file_sha(root / "manifest.json")
    groups = defaultdict(_Partition)
    for split, patient, images, prompt, target in _entries(root, manifest):
        part = groups[split]
        part.add(patient, prompt, target)
        for name in images:
            pin = pins.get(name)
            if isinstance(pin, dict):
                pin = pin.get("sha256")
            require(isinstance(pin, str), "Unpinned image in audit")
            part.images.add(pin)
            part.references += 1
            if pixel_inputs is not None:
                pixel_inputs.setdefault(pin, root / name)
    counts = result.get("counts", result.get("splits"))
    require({s: group.targets.total() for s, group in groups.items()} ==
            {s: n for s, n in counts.items() if n}, "Audited rows differ from verification")
    return identity, groups


def audit_overlap(package, compare=None, *, pixels=False, workers=None):
    """Compare delivered media and declared identities. Return counts, never row data."""
    require(workers is None or (pixels and type(workers) is int and workers > 0),
            "Pixel workers require --pixels and a positive integer")
    images = {} if pixels else None
    inputs = [package] if compare is None else [package, compare]
    verified = [_read_package(path, images) for path in inputs]
    # Reuse one decode per verified byte digest within this invocation.
    cache = _pixel_keys(images, workers) if pixels else {}
    packages, partitions, comparisons = [], {}, []
    for index, (identity, parts) in enumerate(verified):
        if pixels:
            for part in parts.values():
                part.pixels = {cache[pin] for pin in part.images}
        packages.append({"manifest_sha256": identity,
                         "splits": {s: parts[s].report(pixels) for s in SPLITS if s in parts}})
        for split in SPLITS:
            if split in parts:
                partitions[index, split] = parts[split]
    flagged = 0
    for (i, a), (j, b) in combinations(partitions, 2):
        left, right = partitions[i, a], partitions[j, b]
        scopes = {k for k, _ in left.patients} & {k for k, _ in right.patients}
        common = {"image_bytes": len(left.images & right.images),
                  "pixels": len(left.pixels & right.pixels) if pixels else None,
                  "patient_groups": len(left.patients & right.patients) if scopes else None}
        if a != b and any(common.values()):
            flagged += 1
        comparisons.append({"left": [i, a], "right": [j, b], "shared": common})
    return {"version": "package-overlap-1", "packages": packages, "comparisons": comparisons,
            "cross_split_pairs_with_overlap": flagged, "pixels_checked": pixels,
            "scope": "delivered_images_and_declared_patients_within_comparable_source_namespaces",
            "limitations": ["No near-duplicate, external exposure or cross-source patient matching.",
                            "Repeated-prompt modes are in-sample counts, not model performance."]}
