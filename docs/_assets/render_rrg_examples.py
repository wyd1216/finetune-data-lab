"""Explicit private preview for authorized users. Never invoked by Quarto."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


DOCS = Path(__file__).resolve().parents[1]
DATASETS = DOCS.parents[1] / "datasets"
XR_RELEASE = DATASETS / "bone_tumor/releases/btxrd-report-scale3000-v1"
CT_RELEASE = DATASETS / "benchmarks/bone-rrg-3d-holdout-v1"
RUNS = DOCS.parent / "runs"
BTXRD = "[BTXRD 数据来源](https://doi.org/10.6084/m9.figshare.27865398.v1)"
CANCERVERSE = "[CancerVerse 数据来源](https://huggingface.co/datasets/BodyMaps/CancerVerse)"


def read_sample(path, source_id):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["source_id"] == source_id:
                return record
    raise ValueError(f"Sample {source_id} missing from {path}")


def verify_asset(release, path, expected_digest):
    asset = (release / path).resolve(strict=True)
    if not asset.is_relative_to(release.resolve()):
        raise ValueError(f"Example asset is outside its release: {asset}")
    with asset.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected_digest:
            raise ValueError(f"Example asset digest differs from release: {asset}")
    return asset


def preview_markdown(path, caption, width):
    return f'![{caption}](images/{path.name}){{width={width} fig-alt="{caption}"}}'


def sample_card(title, preview, note, report, labels):
    label_rows = "\n".join(f"| {key} | {value} |" for key, value in labels)
    return (
        f"### {title}\n\n{preview}\n\n{note}\n\n"
        f"**Findings（影像所见）**  \n{report['findings']}\n\n"
        f"**Impression（诊断印象）**  \n{report['impression']}\n\n"
        f"| 结构化标签 | 样本值 |\n|:---|:---|\n{label_rows}\n"
    )


def xr_card(filename, positive, assets):
    source_id = f"figshare:27865398:v1:{filename}"
    report = read_sample(XR_RELEASE / "accepted.jsonl", source_id)
    labels = read_sample(XR_RELEASE / "labels.jsonl", source_id)
    image, lesion, reference = (
        labels["image_level"], labels["lesion_annotation"], labels["source_reference"]
    )
    if lesion["present"] is not positive or report["report_source"] != "synthetic_annotation_report":
        raise ValueError(f"Unexpected supervision for {source_id}")
    name = "阳性样本" if positive else "对照样本"
    origin = verify_asset(XR_RELEASE, report["image"], report["image_sha256"])
    copied = assets / ("btxrd-positive.jpeg" if positive else "btxrd-control.jpeg")
    shutil.copyfile(origin, copied)
    projection = "侧位" if image["projections"] == ["lateral"] else ", ".join(image["projections"])
    fields = [
        ("模态与投照", f"{image['modality']}（{projection}）"),
        ("目标病灶标注", "有" if positive else "无"),
        ("病灶框（归一化 0–1000）", str(lesion["bbox_xyxy_0_1000"] or "未提供")),
        ("病灶轮廓", "有多边形标注" if lesion["polygon_xy_px"] else "未提供"),
    ]
    if positive:
        fields.insert(2, ("影像覆盖的解剖", "、".join(image["anatomy"])))
        fields.append(("来源病种与类别", f"{reference['annotated_lesion_category']} · {reference['behavior_category']}"))
        note = "报告由标注合成。骨肉瘤和恶性为来源诊断标签。病灶框按左、上、右、下的图像坐标排列。"
    else:
        fields.append(("来源类别", f"{reference['behavior_category']}（无目标骨肿瘤对照）"))
        note = "报告由标注合成。这里的否定仅覆盖目标骨肿瘤。"
    return sample_card(
        f"BTXRD {name}", preview_markdown(copied, f"{filename} · 下肢侧位 X 光原图", "48%"),
        f"{note} {BTXRD}", report, fields,
    )


def ct_card(assets):
    with (CT_RELEASE / "validation.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            report = json.loads(line)
            if report["modalities"] == ["CT"] and Path(report["images"][0]).name == "CV_00000862.nii.gz":
                break
        else:
            raise ValueError("CT example missing from the validation split")
    source_id = report["source_id"]
    label = read_sample(CT_RELEASE / "labels.jsonl", source_id)
    (volume,) = label["acquisition"]["volumes"]
    if report["images"] != [volume["path"]] or report["modalities"] != ["CT"]:
        raise ValueError(f"Volume differs from the report input: {source_id}")
    origin = verify_asset(CT_RELEASE, volume["path"], volume["sha256"])
    thumbnail = assets / "ct-sagittal.png"
    render_sagittal(origin, thumbnail)

    preview = (
        preview_markdown(thumbnail, "同次 CT 检查的矢状位预览", "50%")
        if thumbnail.is_file()
        else "此构建环境缺少三维影像预览依赖。"
    )
    reference, lesion = label["source_reference"], label["lesion_annotation"]
    fields = [
        ("模态与体数据", f"{volume['modality']}，{' × '.join(map(str, volume['geometry']['shape']))} 体素"),
        ("报告所述病灶", reference["category"]),
        ("报告所述椎体节段", "、".join(reference["vertebral_levels"])),
        ("病灶框与掩码", "均未提供" if lesion["bbox_xyxy_px"] is None and lesion["mask"] is None else "有定位标注"),
    ]
    return sample_card(
        "三维 CT 验证样本", preview,
        "这里展示一个代表性切面，报告与完整 CT 体数据配对。"
        f"Findings 摘自同次检查的来源报告，Impression 为据此整理的摘要。 {CANCERVERSE}",
        report, fields,
    )


def render_sagittal(source, output):
    try:
        import nibabel as nib
        import numpy as np
        from PIL import Image
    except ImportError:
        print("Skipping CT preview: set RRG_DOCS_NIFTI_PYTHON to a Python with nibabel, NumPy and Pillow.")
        return

    volume = nib.as_closest_canonical(nib.load(source))
    sagittal = np.asarray(volume.dataobj[volume.shape[0] // 2, :, :], dtype=np.float32)
    low, high = np.percentile(sagittal, [5, 99])
    if not low < high:
        raise ValueError(f"No intensity range in CT preview plane: {source}")
    gray = (np.clip((sagittal.T[::-1] - low) / (high - low), 0, 1) * 255).astype("uint8")
    dy, dz = volume.header.get_zooms()[1:3]
    width = round(600 * gray.shape[1] * dy / (gray.shape[0] * dz))
    preview = Image.fromarray(gray).resize((width, 600), Image.Resampling.BILINEAR)
    temporary = Path(output).with_suffix(".tmp")
    preview.save(temporary, format="PNG")
    temporary.replace(output)


def render_examples():
    # Never follow a previous output link or mix previews from different releases.
    if RUNS.is_symlink():
        raise ValueError("Private previews require a local runs directory")
    RUNS.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="private-rrg-preview-", dir=RUNS))
    assets = output / "images"
    assets.mkdir()
    cards = []
    if (XR_RELEASE / "accepted.jsonl").is_file():
        cards.extend([xr_card("IMG000074.jpeg", True, assets), xr_card("IMG003412.jpeg", False, assets)])
    if (CT_RELEASE / "validation.jsonl").is_file():
        cards.append(ct_card(assets))
    if not cards:
        cards.append("真实样本预览从本地数据发布包生成。此构建环境缺少对应的数据包。")
    preview = output / "preview.md"
    preview.write_text("\n".join(cards) + "\n", encoding="utf-8")
    print(f"Private preview, do not distribute: {preview}")


if __name__ == "__main__":
    if sys.argv[1:] != ["--local"]:
        sys.exit("Private preview for authorized users only. Pass --local to write a new preview under runs/.")
    python = os.environ.pop("RRG_DOCS_NIFTI_PYTHON", None)
    if python:
        sys.exit(subprocess.call([python, __file__, "--local"]))
    render_examples()
