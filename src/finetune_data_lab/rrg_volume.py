"""Native NIfTI volume-to-batch interface for CT report generation."""

from pathlib import Path

from .rrg import asset, file_sha, require, rows
from .storage import read_json


VERSION = "rrg-native-ct-batch-1"
DEFAULT_SHAPE = (64, 96, 96)
WINDOW = (-500.0, 1500.0)


def read_volume(path, shape=DEFAULT_SHAPE):
    import numpy as np
    import torch
    from torch.nn.functional import interpolate

    from .nifti_safe import load_nifti_safe

    shape = tuple(shape)
    require(len(shape) == 3 and all(type(n) is int and 1 < n <= 256 for n in shape), "Invalid CT batch shape")
    volume, _header, canonical_affine, info = load_nifti_safe(
        path,
        canonical=True,
        as_dtype=np.float32,
    )
    native_shape = info["native_shape"]
    native_affine = info["native_affine"]
    require(len(native_shape) in (3, 4) and (len(native_shape) == 3 or native_shape[3] == 1)
            and all(n > 1 for n in native_shape[:3]), "Invalid CT NIfTI dimensions")
    require(np.isfinite(native_affine).all() and np.linalg.matrix_rank(native_affine[:3, :3]) == 3,
            "Invalid CT spatial transform")
    if volume.ndim == 4:
        volume = volume[..., 0]
    if not volume.flags.writeable:
        volume = np.array(volume, dtype=np.float32, copy=True)
    require(np.isfinite(volume).all(), "Non-finite CT voxel values")
    lo, hi = WINDOW
    np.clip(volume, lo, hi, out=volume)
    volume -= lo
    volume /= hi - lo
    voxels = torch.from_numpy(np.ascontiguousarray(volume.transpose(2, 1, 0)))[None, None]
    result = interpolate(voxels, size=shape, mode="trilinear", align_corners=False)[0]
    # Affine columns remain X,Y,Z. The batched tensor is stored in Z,Y,X.
    scale = np.asarray(volume.shape) / np.asarray(shape[::-1])
    trans = np.diag([*scale, 1.0])
    trans[:3, 3] = (scale - 1.0) / 2.0
    return result, {"native_shape_xyz": list(native_shape[:3]), "canonical_shape_xyz": list(volume.shape),
                    "native_affine": native_affine.tolist(), "resampled_affine_xyz": (canonical_affine @ trans).tolist()}


class CTReportCollator:
    """Whole-volume tensors and completion-only text labels for a volumetric model."""

    def __init__(self, package, tokenizer, *, shape=DEFAULT_SHAPE, max_tokens=2048, max_phases=8):
        self.package, self.tokenizer, self.shape = Path(package), tokenizer, tuple(shape)
        self.max_tokens, self.max_phases = max_tokens, max_phases
        require(tokenizer.eos_token_id is not None and tokenizer.pad_token_id is not None,
                "CT text batching requires a compatible tokenizer with padding and EOS")

    def __call__(self, records):
        import torch

        require(records and 0 < self.max_phases <= 8 and self.max_tokens > 0, "Invalid CT batch settings")
        counts = [len(row["images"]) for row in records]
        require(all(0 < n <= self.max_phases for n in counts), "CT phase count exceeds model profile")
        tokens, prefix_lengths = [], []
        for row in records:
            require(row["modalities"] == ["CT"] * len(row["images"]) and row["instruction"].strip()
                    and row["report"].strip() and len(set(row["images"])) == len(row["images"]), "Invalid CT input")
            prefix = self.tokenizer("Instruction: " + row["instruction"] + "\nReport:\n", add_special_tokens=True)["input_ids"]
            answer = self.tokenizer(row["report"], add_special_tokens=False)["input_ids"]
            require(prefix and answer and len(prefix) + len(answer) + 1 <= self.max_tokens,
                    "CT report text would be truncated")
            tokens.append(prefix + answer + [self.tokenizer.eos_token_id])
            prefix_lengths.append(len(prefix))
        batch, phases, length = len(records), max(counts), max(map(len, tokens))
        pixels = torch.zeros((batch, phases, 1, *self.shape), dtype=torch.float32)
        phase_mask = torch.zeros((batch, phases), dtype=torch.bool)
        input_ids = torch.full((batch, length), self.tokenizer.pad_token_id, dtype=torch.long)
        text_mask = torch.zeros((batch, length), dtype=torch.bool)
        labels = torch.full((batch, length), -100, dtype=torch.long)
        inputs = []
        for i, (row, seq, prefix) in enumerate(zip(records, tokens, prefix_lengths, strict=True)):
            order = []
            for j, member in enumerate(row["images"]):
                path = asset(self.package, member)
                require(member.endswith(".nii.gz"), "Expected a compressed CT NIfTI input")
                image, geometry = read_volume(path, self.shape)
                pixels[i, j] = image
                phase_mask[i, j] = True
                order.append({"image": member, "sha256": file_sha(path), **geometry})
            input_ids[i, :len(seq)] = torch.tensor(seq)
            text_mask[i, :len(seq)] = True
            labels[i, prefix:len(seq)] = input_ids[i, prefix:len(seq)]
            inputs.append({"exam_id": row["exam_id"], "phase_order": order, "prompt_tokens": prefix,
                           "answer_tokens_including_eos": len(seq) - prefix})
        return {"pixel_values": pixels, "phase_mask": phase_mask, "input_ids": input_ids,
                "attention_mask": text_mask, "labels": labels, "evidence": inputs}


def preflight(package, tokenizer, *, limit=4, shape=DEFAULT_SHAPE):
    """Probe real single-/multiphase inputs, hashes, and loss boundaries without weights."""
    import torch

    require(2 <= limit <= 8, "Use two to eight CT exams for preprocessing preflight")
    package = Path(package)
    manifest = read_json(package / "manifest.json")
    rows_pin = manifest["files"]["train.jsonl"]
    require(file_sha(package / "train.jsonl") == rows_pin, "CT train index changed")
    records = rows(package / "train.jsonl")
    require(records, "Empty CT train index")
    ordered = sorted(records, key=lambda row: (len(row["images"]), row["exam_id"]))
    selected = list({r["exam_id"]: r for r in (ordered[0], ordered[-1], *ordered[1:limit - 1])}.values())
    for row in selected:
        for member in row["images"]:
            require(file_sha(asset(package, member)) == manifest["files"][member], "CT preflight source pin changed")
    args = CTReportCollator(package, tokenizer, shape=shape)
    batch = args(selected)
    for i, (record, evidence) in enumerate(zip(selected, batch["evidence"], strict=True)):
        require([r["image"] for r in evidence["phase_order"]] == record["images"], "CT phase order changed")
        n = evidence["prompt_tokens"]
        require(batch["phase_mask"][i].sum().item() == len(record["images"])
                and torch.all(batch["labels"][i, :n] == -100)
                and torch.all(batch["labels"][i, ~batch["attention_mask"][i]] == -100)
                and torch.equal(batch["labels"][i, n:][batch["labels"][i, n:] != -100],
                                batch["input_ids"][i, n:][batch["attention_mask"][i, n:]]),
                "CT modality mask or answer loss boundary changed")
    # Exercise an actual 3D tensor consumer without using pretrained model weights.
    encoder = torch.nn.Conv3d(1, 2, 3, stride=4, padding=1, bias=False)
    with torch.no_grad():
        encoded = encoder(batch["pixel_values"][batch["phase_mask"]][:1])
    require(encoded.ndim == 5 and torch.isfinite(encoded).all(), "Preprocessed CT is not a valid 3D tensor")
    return {"status": "passed", "version": VERSION, "exams": batch["evidence"],
            "input_shape_bp_cdhw": list(batch["pixel_values"].shape), "encoder_shape": list(encoded.shape),
            "window_numeric": list(WINDOW), "phase_mask_verified": True, "answer_boundary_verified": True,
            "model_compatibility_verified": False, "pretrained_weights_loaded": False, "training_started": False,
            "package_manifest_sha256": file_sha(package / "manifest.json")}
