"""CT-to-report batches for the local MedGemma 1.5 multi-image interface."""

import hashlib
import time
from pathlib import Path

from .framework_validation import _check_batch, _load_processor, _processor_hashes
from .rrg import asset, file_sha, require, rows
from .storage import read_json


VERSION = "rrg-medgemma-ordered-ct-1"
WINDOWS = ((-1024, 1024), (-135, 215), (0, 80))


def axial_indices(depth, count):
    require(type(depth) is int and type(count) is int and depth >= 2 and count >= 2,
            "CT axial selection requires at least two slices")
    n = min(depth, count)
    return [i * (depth - 1) // (n - 1) for i in range(n)]


def phase_images(path, count):
    import numpy as np
    from PIL import Image

    from .nifti_safe import load_nifti_safe

    data, _header, canonical_affine, info = load_nifti_safe(
        path,
        canonical=True,
        as_dtype=np.float32,
    )
    native_shape = info["native_shape"]
    native_affine = info["native_affine"]
    require(len(native_shape) == 3 and all(n > 1 for n in native_shape), "Expected a three-dimensional CT")
    require(np.isfinite(native_affine).all() and np.linalg.matrix_rank(native_affine[:3, :3]) == 3,
            "CT geometry is invalid")
    images, evidence = [], []
    for index in axial_indices(data.shape[2], count):
        # RAS X increases rightward; reverse X and Y for an axial radiological display.
        plane = data[:, :, index].T[::-1, ::-1]
        require(np.isfinite(plane).all(), "CT display plane contains non-finite values")
        channels = [np.rint((np.clip(plane, low, high) - low) * (255.0 / (high - low))).astype(np.uint8)
                    for low, high in WINDOWS]
        image = Image.fromarray(np.stack(channels, axis=-1))
        images.append(image)
        evidence.append({"canonical_z": index, "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest()})
    return images, {"canonical_shape_xyz": list(data.shape), "canonical_affine": canonical_affine.tolist(),
                    "views": evidence}


def prepare_exam(package, record, files, processor, *, slices_per_phase, max_tokens):
    """Pack each inspected source phase, in original order, into one SFT example."""

    import torch

    images, phases, content = [], [], []
    members = record["images"]
    require(2 <= slices_per_phase <= 85 and max_tokens > 0, "Invalid MedGemma CT profile")
    require(members and len(members) == len(set(members)) and len(members) * slices_per_phase <= 85
            and record["modalities"] == ["CT"] * len(members), "Invalid CT phase list or more than 85 views requested")
    for number, member in enumerate(members, 1):
        path = asset(package, member)
        checksum = file_sha(path)
        require(member.endswith(".nii.gz") and files.get(member) == checksum, "CT source file pin changed")
        views, info = phase_images(path, slices_per_phase)
        content.append({"type": "text", "text": f"CT phase {number}"})
        for view in views:
            images.append(view)
            content.extend([{"type": "image"}, {"type": "text", "text": f"SLICE {len(images)}"}])
        phases.append({"image": member, "sha256": checksum, **info})
    require(record["instruction"].strip() and record["report"].strip(), "CT instruction and report must be present")
    content.append({"type": "text", "text": record["instruction"]})
    messages = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = processor.apply_chat_template(messages + [{"role": "assistant", "content": record["report"]}], tokenize=False)
    require(full.startswith(prompt), "The MedGemma chat template did not preserve the completion boundary")
    # Use the model's own chat template and processor for image token expansion.
    features = processor(text=full, images=images, return_tensors="pt", truncation=False)
    answer_text = full[len(prompt):]
    answer = processor.tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    tokens = features["input_ids"][0].tolist()
    require(len(tokens) <= max_tokens and 0 < len(answer) < len(tokens) and tokens[-len(answer):] == answer,
            "MedGemma CT sequence exceeds the token limit or changes the report boundary")
    boundary = len(tokens) - len(answer)
    features["labels"] = features["input_ids"].clone()
    features["labels"][0, :boundary] = -100
    stats = _check_batch(features, [(tokens[:boundary], answer)], processor, len(images))
    image_id = processor.image_token_id
    require(tokens.count(image_id) == len(images) * processor.image_seq_length,
            "The processor changed the image placeholder count")
    offset = 0
    for phase in phases:
        count = len(phase["views"])
        for position in (offset, offset + count - 1):
            expected = processor.image_processor(images=[images[position]], return_tensors="pt")["pixel_values"][0]
            require(torch.allclose(features["pixel_values"][position], expected, atol=1e-5, rtol=0),
                    "MedGemma CT pixels do not preserve the phase endpoint order")
        offset += count
    return features, {"exam_id": record["exam_id"], "phase_order": phases, "input_tokens": len(tokens),
                      "phase_endpoint_order_verified": True, **stats}


def preflight(package, model_path, *, slices_per_phase=4, max_tokens=8192, device="cuda"):
    """Run a bounded inference-only loss forward through the actual local model."""
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText

    package, model_path = Path(package), Path(model_path)
    manifest = package / "manifest.json"
    files = read_json(manifest)["files"]
    row_path = package / "train.jsonl"
    require(file_sha(row_path) == files["train.jsonl"], "CT train index changed")
    ordered = sorted(rows(row_path), key=lambda row: (len(row["images"]), row["exam_id"]))
    require(ordered and all(row["split"] == "train" for row in ordered), "Use only the training partition in model preflight")
    require(len(ordered[-1]["images"]) * slices_per_phase <= 85, "MedGemma CT profile exceeds 85 views")
    selected = {row["exam_id"]: row for row in (ordered[0], ordered[-1])}.values()
    config = read_json(model_path / "config.json")
    require(config["model_type"] == "gemma3" and config.get("vision_config", {}).get("image_size") == 896,
            "Expected a local MedGemma 1.5 checkpoint")
    weight_index = model_path / "model.safetensors.index.json"
    weight_files = sorted(set(read_json(weight_index)["weight_map"].values()))
    require(weight_files and all(name.endswith(".safetensors") for name in weight_files), "Expected local safetensors shards")
    weight_pins = {name: file_sha(asset(model_path, name)) for name in weight_files}
    target = torch.device(device)
    if target.type == "cuda":
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "MedGemma CUDA probe requires BF16")
    dtype = torch.bfloat16 if target.type == "cuda" else torch.float32
    processor = _load_processor(model_path)
    model = AutoModelForImageTextToText.from_pretrained(str(model_path), local_files_only=True,
                                                         trust_remote_code=False, use_safetensors=True, dtype=dtype)
    model = model.eval().to(target)
    model.requires_grad_(False)
    exams = []
    for row in selected:
        batch, evidence = prepare_exam(package, row, files, processor, slices_per_phase=slices_per_phase,
                                       max_tokens=max_tokens)
        batch = {name: value.to(device=target, dtype=dtype) if torch.is_floating_point(value) else value.to(target)
                 for name, value in batch.items()}
        start = time.perf_counter()
        with torch.inference_mode():
            result = model(**batch, use_cache=False)
            require(result.loss is not None and bool(result.loss.isfinite()), "MedGemma CT forward produced non-finite loss")
        exams.append(evidence | {"loss_finite": True, "forward_seconds": round(time.perf_counter() - start, 3)})
        del result, batch
    return {"version": VERSION, "status": "passed", "model": model_path.name, "checkpoint_files": _processor_hashes(model_path),
            "weight_index_sha256": file_sha(weight_index), "weight_shard_sha256": weight_pins,
            "package_manifest_sha256": file_sha(manifest), "exams": exams, "windows": WINDOWS,
            "slices_per_phase": slices_per_phase, "max_tokens": max_tokens, "device": str(target),
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "model_forward_verified": True, "input_representation": "ordered_axial_2d_views", "native_3d_model_verified": False,
            "pretrained_weights_loaded": True, "training_started": False}
