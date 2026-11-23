"""Acquire a frozen DOLCHID CBCT holdout using only official public ZIP ranges."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import tempfile
import time
from zipfile import BadZipFile, ZipFile
import zlib

import httpx

from finetune_data_lab.storage import RunLock, digest, read_json, write_json


SOURCE_DOI = "https://doi.org/10.6084/m9.figshare.30156622.v1"
FILE_URL = "https://ndownloader.figshare.com/files/58072198"
ARCHIVE_SIZE = 42587889287
ARCHIVE_MD5 = "849e545296e1d0ffddc67035b114bfb4"
API = "https://api.figshare.com/v2/articles/30156622/versions/1"
VERSION = "dolchid-rrg-cbct-holdout-1"
QUOTAS = {"AME": 8, "DC": 1, "RC": 1, "KCOT": 2}
EXPECTED = {"AME": 72, "DC": 44, "RC": 54, "KCOT": 92}
LIMIT = 4_500_000_000
RANGE_PIECE_BYTES = 16 * 1024 * 1024
MEMBER = re.compile(r"DOLCHID/cbct_(?:image|label)/((AME|DC|RC|KCOT)_\d+)_CBCT_(Image|Label)\.nii\.gz", re.I)
CLASS_NAMES = {"AME": "ameloblastoma", "DC": "dentigerous cyst", "RC": "radicular cyst", "KCOT": "odontogenic keratocyst"}
QUESTION = "Write concise English Findings and Impression for the jaw lesion on this selected axial CBCT image. Use image-relative locations."


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class DownloadTimeLimit(Exception):
    pass


def remaining_time(deadline):
    if deadline is None:
        return 45
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise DownloadTimeLimit("DOLCHID transfer deadline reached")
    return min(15, remaining)


def get_range(start, length, target, *, deadline=None):
    stop = start + length - 1
    require(0 <= start <= stop < ARCHIVE_SIZE and length < 200_000_000, "Invalid source range")
    size = target.seek(0, io.SEEK_END)
    require(size <= length, "Saved ZIP range exceeds frozen length")
    urls = (FILE_URL, "https://api.figshare.com/v2/file/download/58072198")
    last = None
    if size == length:
        return
    for attempt in range(4):
        size_before_request = size
        cursor = start + size_before_request
        try:
            with httpx.stream("GET", urls[attempt % 2], params={"range_cache": time.time_ns()},
                              headers={"Range": f"bytes={cursor}-{stop}", "Accept-Encoding": "identity"},
                              follow_redirects=True, timeout=remaining_time(deadline)) as response:
                response.raise_for_status()
                require(response.status_code == 206 and response.headers.get("Content-Range") ==
                        f"bytes {cursor}-{stop}/{ARCHIVE_SIZE}" and
                        response.headers.get("Content-Encoding", "identity") == "identity", "Wrong or transformed ZIP range")
                declared = response.headers.get("Content-Length")
                require(declared is None or declared == str(length - size), "Wrong ZIP range length")
                for chunk in response.iter_raw():
                    remaining_time(deadline)
                    if size + len(chunk) > length:
                        target.seek(size_before_request)
                        target.truncate()
                        size = size_before_request
                        raise ValueError("Oversized ZIP range")
                    target.write(chunk)
                    size += len(chunk)
                require(size == length, "Truncated ZIP range")
            return
        except (httpx.HTTPError, ValueError) as exc:
            if size == length:
                target.seek(size_before_request)
                target.truncate()
                size = size_before_request
            last = exc
    raise RuntimeError(f"Could not obtain DOLCHID range {start}, {length}: {type(last).__name__}") from None


class ZipView(io.RawIOBase):
    def __init__(self, index, *, directory_fetch=False, window=None, start=0):
        self.index = index
        self.directory_fetch = directory_fetch
        self.window = window
        self.start = start
        self.offset = 0

    def seek(self, offset, whence=io.SEEK_SET):
        self.offset = (0, self.offset, ARCHIVE_SIZE)[whence] + offset
        if self.offset < 0:
            raise OSError("Negative ZIP seek")
        return self.offset

    def tell(self):
        return self.offset

    def read(self, length=-1):
        remaining = max(0, ARCHIVE_SIZE - self.offset)
        length = remaining if length < 0 else min(length, remaining)
        if not length:
            return b""
        key = self.offset, length
        if key in self.index:
            value = self.index[key]
        elif self.window is not None and self.offset >= self.start:
            self.window.seek(self.offset - self.start)
            value = self.window.read(length)
        else:
            require(self.directory_fetch and length <= 1_000_000, "Unexpected archive directory access")
            buffer = io.BytesIO()
            get_range(*key, buffer)
            value = self.index[key] = buffer.getvalue()
        self.offset += len(value)
        return value


def archive_inventory(run):
    cache = run / "archive-index"
    cache.mkdir(exist_ok=True)
    index = {}
    for path in cache.glob("*.bin"):
        start, length = map(int, path.stem.split("-"))
        value = path.read_bytes()
        require(len(value) == length <= 1_000_000, "Invalid saved directory range")
        index[start, length] = value
    with ZipFile(ZipView(index, directory_fetch=True)) as archive:
        entries = sorted(archive.infolist(), key=lambda info: info.header_offset)
        central_offset = archive.start_dir
    for (start, length), value in index.items():
        path = cache / f"{start}-{length}.bin"
        if not path.exists():
            path.write_bytes(value)
    groups = {}
    for entry, following in zip(entries, entries[1:] + [None], strict=True):
        match = MEMBER.fullmatch(entry.filename)
        if not match:
            continue
        case, category, kind = match.groups()
        case, category, kind = case.upper(), category.upper(), kind.lower()
        end = following.header_offset if following else central_offset
        require(end > entry.header_offset and not (entry.flag_bits & 1), "Invalid/encrypted DOLCHID member")
        members = groups.setdefault(case, {"case": case, "category": category, "members": {}})["members"]
        require(kind not in members, "Duplicate CBCT volume or mask")
        members[kind] = {"path": entry.filename, "offset": entry.header_offset, "range_bytes": end - entry.header_offset,
                         "size": entry.file_size, "crc32": entry.CRC}
    require(all(set(r["members"]) == {"image", "label"} for r in groups.values()) and
            Counter(r["category"] for r in groups.values()) == EXPECTED, "Unexpected official case inventory")
    return groups, index


def split(case):
    return "validation" if int(digest([VERSION, case])[:8], 16) % 2 == 0 else "test"


def selection(groups):
    out = []
    for partition in ("validation", "test"):
        for subtype, quota in QUOTAS.items():
            pool = [r for r in groups.values() if r["category"] == subtype and split(r["case"]) == partition]
            # Use published transfer size to keep this first cohort bounded.
            pool.sort(key=lambda r: (sum(v["range_bytes"] for v in r["members"].values()), r["case"]))
            require(len(pool) >= quota, "Insufficient cases in frozen stratum")
            out.extend(dict(row, split=partition) for row in pool[:quota])
    require(sum(v["range_bytes"] for r in out for v in r["members"].values()) <= LIMIT, "Selected bytes exceed holdout budget")
    return out


def fetch_member_range(member, destination, deadline, streams):
    length = member["range_bytes"]
    prefix = destination.stat().st_size if destination.exists() else 0
    require(prefix <= length, "Saved ZIP prefix exceeds member length")
    if prefix == length:
        return
    pieces = sorted(destination.parent.glob(f"{destination.stem}-*-*.part"))
    if not pieces and (streams == 1 or length - prefix <= RANGE_PIECE_BYTES):
        with destination.open("r+b" if destination.exists() else "w+b") as target:
            get_range(member["offset"], length, target, deadline=deadline)
        return

    def download_piece(piece):
        offset, count, path = piece
        with path.open("r+b" if path.exists() else "w+b") as target:
            get_range(member["offset"] + offset, count, target, deadline=deadline)

    plan = []
    for offset in range(prefix, length, RANGE_PIECE_BYTES):
        count = min(RANGE_PIECE_BYTES, length - offset)
        plan.append((offset, count, destination.parent / f"{destination.stem}-{offset}-{count}.part"))
    require(set(pieces).issubset(path for _, _, path in plan), "Unexpected saved ZIP piece boundaries")
    with ThreadPoolExecutor(max_workers=streams) as pool:
        list(pool.map(download_piece, plan))

    # Keep the prior prefix and every downloaded piece intact until the joined
    # interval is atomically installed. They remain reusable after interruption.
    joined = destination.with_suffix(".join.part")
    with joined.open("wb") as target:
        if prefix:
            with destination.open("rb") as original:
                shutil.copyfileobj(original, target, length=1 << 20)
        for _, count, path in plan:
            require(path.stat().st_size == count, "Saved ZIP piece length mismatch")
            with path.open("rb") as piece:
                shutil.copyfileobj(piece, target, length=1 << 20)
    require(joined.stat().st_size == length, "Joined ZIP range length mismatch")
    joined.replace(destination)
    for _, _, path in plan:
        path.unlink(missing_ok=True)


def count_downloaded_bytes(root, selected):
    complete_bytes = partial_bytes = 0
    for case in selected:
        case_root = root / case["case"]
        if (case_root / "receipt.json").is_file():
            complete_bytes += sum(m["range_bytes"] for m in case["members"].values())
            continue
        for kind, member in case["members"].items():
            base = case_root / f"{kind}.zip-range.part"
            try:
                prefix = base.stat().st_size
            except FileNotFoundError:
                prefix = 0
            if prefix >= member["range_bytes"]:
                partial_bytes += member["range_bytes"]
                continue
            all_pieces = 0
            for part in case_root.glob(f"{base.stem}-*-*.part"):
                try:
                    all_pieces += part.stat().st_size
                except FileNotFoundError:
                    continue
            partial_bytes += min(member["range_bytes"], prefix + all_pieces)
    return complete_bytes, partial_bytes


def obtain(case, index, root, deadline, range_streams):
    case_root = root / case["case"]
    case_root.mkdir(exist_ok=True)
    receipt = dict(case, files={})
    receipt_path = case_root / "receipt.json"
    if receipt_path.exists():
        old = read_json(receipt_path)
        require({k: old[k] for k in case} == case and set(old["files"]) == {"image", "label"},
                "Stored DOLCHID case differs from frozen selection")
        for kind, file in old["files"].items():
            require(sha(case_root / f"{kind}.nii.gz") == file["sha256"], "DOLCHID downloaded volume changed")
        return old
    for kind, member in case["members"].items():
        remaining_time(deadline)
        target = case_root / f"{kind}.nii.gz"
        pending = case_root / f"{kind}.zip-range.part"
        fetch_member_range(member, pending, deadline, range_streams)
        with pending.open("r+b") as window:
            # Leftover segments can only remain after an interrupted atomic join.
            for segment in case_root.glob(f"{pending.stem}-*-*.part"):
                segment.unlink(missing_ok=True)
            try:
                with ZipFile(ZipView(index, window=window, start=member["offset"])) as archive:
                    metadata = archive.getinfo(member["path"])
                    require((metadata.file_size, metadata.CRC) == (member["size"], member["crc32"]), "Member pin mismatch")
                    temporary = target.with_suffix(".part")
                    with archive.open(metadata) as original, temporary.open("wb") as saved:
                        shutil.copyfileobj(original, saved, length=1 << 20)
                    require(temporary.stat().st_size == member["size"], "CBCT ZIP member size mismatch")
                    temporary.replace(target)
            except (BadZipFile, ValueError, zlib.error):
                window.seek(0)
                window.truncate()
                raise
        receipt["files"][kind] = {"bytes": target.stat().st_size, "sha256": sha(target)}
    write_json(receipt_path, receipt)
    for kind in case["members"]:
        (case_root / f"{kind}.zip-range.part").unlink(missing_ok=True)
    return receipt


def acquire(run, seconds=None, workers=6, range_streams=1):
    root = run / "raw"
    root.mkdir(exist_ok=True)
    api_path = run / "source.json"
    if not api_path.exists():
        response = httpx.get(API, timeout=30)
        response.raise_for_status()
        write_json(api_path, response.json())
    data = read_json(api_path)
    item, = data["files"]
    require(item["id"] == 58072198 and item["size"] == ARCHIVE_SIZE and item["computed_md5"] == ARCHIVE_MD5 and
            data["license"]["url"] == "https://creativecommons.org/licenses/by/4.0/", "DOLCHID release pin changed")
    groups, index = archive_inventory(run)
    selected = selection(groups)
    frozen = run / "selection.json"
    if frozen.exists():
        require(read_json(frozen) == selected, "DOLCHID case selection changed")
    else:
        write_json(frozen, selected)
    print(f"Frozen {len(selected)} cases; {sum(v['range_bytes'] for r in selected for v in r['members'].values())} ZIP range bytes", flush=True)
    deadline = time.monotonic() + seconds if seconds is not None else None

    def worker(case):
        try:
            obtain(case, index, root, deadline, range_streams)
        except DownloadTimeLimit:
            return case["case"], "time_limit"
        except (RuntimeError, ValueError, BadZipFile, OSError, zlib.error) as error:
            return case["case"], f"{type(error).__name__}: {error}"
        print(f"Verified DOLCHID {case['split']} {case['case']}", flush=True)
        return case["case"], "complete"

    ordered = sorted(selected, key=lambda row: sum(member["range_bytes"] for member in row["members"].values()))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        states = dict(pool.map(worker, ordered))
    completed = [row for row in selected if states[row["case"]] == "complete"]
    result = {
        "status": "complete" if len(completed) == len(selected) else "partial",
        "frozen_cases": len(selected),
        "complete_cases": len(completed),
        "complete_by_split": dict(Counter(row["split"] for row in completed)),
        "download_seconds_limit": seconds,
        "workers": workers,
        "streams_per_volume": range_streams,
        "retained_range_bytes": count_downloaded_bytes(root, selected)[1],
        "case_status": states,
    }
    write_json(run / "download-status.json", result)
    return result


def render(volume, mask_path):
    import nibabel as nib
    import numpy as np
    from PIL import Image

    original = nib.load(volume)
    label = nib.load(mask_path)
    require(len(original.shape) == 3 and original.shape == label.shape and all(x > 1 for x in original.shape),
            "CBCT and mask dimensions differ")
    require(np.isfinite(original.affine).all() and np.isfinite(label.affine).all()
            and np.allclose(original.affine, label.affine, atol=1e-4, rtol=0)
            and abs(float(np.linalg.det(original.affine[:3, :3]))) > 1e-9, "CBCT and mask affine differ or are degenerate")
    require(np.isfinite(original.header.get_zooms()).all() and all(x > 0 for x in original.header.get_zooms()),
            "Invalid CBCT voxel spacing")
    canonical = nib.as_closest_canonical(original)
    aligned = nib.as_closest_canonical(label)
    require(nib.aff2axcodes(canonical.affine) == ("R", "A", "S") and
            canonical.shape == aligned.shape and np.allclose(canonical.affine, aligned.affine, atol=1e-4, rtol=0),
            "Canonical CBCT and mask fail alignment")
    raster = np.asanyarray(aligned.dataobj)
    require(bool(np.all((raster == 0) | (raster == 1))) and bool(raster.any()), "Expected a nonempty binary lesion mask")
    totals = np.count_nonzero(raster, axis=(0, 1))
    z = int(np.argmax(totals))
    # RAS x increases toward anatomical right, displayed here at image right.
    # RAS y increases anteriorly, displayed here at the top of the image.
    slice_ = np.asarray(canonical.dataobj[:, :, z], dtype=np.float32).T[::-1]
    mask = (raster[:, :, z] > 0).T[::-1]
    require(np.isfinite(slice_).all(), "Selected CBCT slice is nonfinite")
    lo, hi = (float(x) for x in np.percentile(slice_, [1, 99]))
    require(hi > lo, "Selected CBCT slice has no display contrast")
    pixels = np.rint(np.clip((slice_ - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    data = io.BytesIO()
    Image.fromarray(pixels).save(data, format="PNG")
    ys, xs = np.where(mask)
    ymin, ymax, xmin, xmax = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    h, w = mask.shape
    row = ("upper", "middle", "lower")[min(2, (ymin + ymax) * 3 // (2 * h))]
    col = ("image-left", "central", "image-right")[min(2, (xmin + xmax) * 3 // (2 * w))]
    cuts = (0, (h + 2)//3, (2*h + 2)//3, h)
    counts = [int(mask[a:b].sum()) for a, b in zip(cuts, cuts[1:])]
    n = int(totals[z])
    extent = [name for name, count in zip(("upper", "middle", "lower"), counts, strict=True) if count * 10 >= n]
    if len(extent) < 2:
        extent = []
    spacing = [float(v) for v in canonical.header.get_zooms()]
    units, _ = canonical.header.get_xyzt_units()
    voxel_count = int(totals.sum())
    info = {"original_shape_xyz": list(original.shape), "original_affine": original.affine.tolist(),
            "original_orientation": list(nib.aff2axcodes(original.affine)),
            "canonical_shape_xyz": list(canonical.shape), "canonical_affine": canonical.affine.tolist(),
            "canonical_voxel_spacing": spacing, "spatial_units": units, "selected_slice_index_z": z,
            "slice_selection": "greatest_source_mask_area_then_lowest_canonical_axial_index",
            "display": "RAS_axial_transpose_then_invert_display_rows",
            "intensity_window": {"method": "slice_1st_99th_percentiles", "limits": [lo, hi]},
            "image_width_px": w, "image_height_px": h, "bbox_xyxy_px": [xmin, ymin, xmax, ymax],
            "bbox_xyxy_0_1000": [xmin*1000//w, ymin*1000//h, (xmax*1000+w-1)//w, (ymax*1000+h-1)//h],
            "bbox_center_image_third": row, "bbox_center_horizontal_image_third": col,
            "contour_extent_image_thirds": extent, "mask_slice_pixels": n, "mask_volume_voxels": voxel_count,
            "mask_volume_mm3": voxel_count * abs(float(np.linalg.det(canonical.affine[:3, :3]))) if units == "mm" else None,
            "pixel_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
    return data.getvalue(), info


def record(case, directory):
    case_id = case["case"]
    receipt = read_json(directory / "receipt.json")
    require({k: receipt[k] for k in case} == case, "Acquired case differs from frozen directory selection")
    for kind, pin in receipt["files"].items():
        path = directory / f"{kind}.nii.gz"
        require(path.stat().st_size == pin["bytes"] and sha(path) == pin["sha256"], "CBCT source file digest mismatch")
    image, info = render(directory / "image.nii.gz", directory / "label.nii.gz")
    row, col = info["bbox_center_image_third"], info["bbox_center_horizontal_image_third"]
    text = f"Selected axial cone-beam CT image of the jaw. The marked lesion is centered in the {row} row and {col} column."
    if info["contour_extent_image_thirds"]:
        zones = " and ".join(info["contour_extent_image_thirds"]) if len(info["contour_extent_image_thirds"]) == 2 else "upper, middle, and lower"
        text += f" The annotated cross-section spans the {zones} thirds of the image."
    impression = f"Jaw lesion centered in the {row} row, {col} column of the selected axial CBCT image."
    modality = {"modality": "CBCT", "plane": "axial", "input_scope": "annotation_selected_slice"}
    base = {"source_id": f"figshare:30156622:v1:{case_id}", "patient_id": f"DOLCHID:{case_id}",
            "exam_id": f"DOLCHID:{case_id}:CBCT", "image": f"images/{case_id}.png", "split": case["split"]}
    answer = dict(base, instruction=QUESTION, findings=text, impression=impression,
                  report=f"Findings: {text}\nImpression: {impression}",
                  report_source="synthetic_annotation_report", image_sha256=hashlib.sha256(image).hexdigest())
    label = dict(base, image_level=modality, lesion_annotation=info | {"present": True, "lesion_anatomy": "jaw",
        "patient_laterality": None, "physical_size_mm": None, "histologic_grade": None, "invasion": None},
        source_reference={"category": CLASS_NAMES[case["category"]], "reference_type": "source_histopathology_linked_case",
            "impression": f"The source case category is {CLASS_NAMES[case['category']]}.",
            "is_ameloblastoma": case["category"] == "AME"},
        source={"revision": "figshare:30156622:v1", "source_url": SOURCE_DOI, "license": "cc-by-4.0",
                "receipt": f"raw/{case_id}/receipt.json", "source_image": f"raw/{case_id}/image.nii.gz",
                "source_mask": f"raw/{case_id}/label.nii.gz"})
    return answer, label, image


def lines(rows):
    return "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)


def render_holdout(root, selected, *, write_images):
    rows, labels, failures = [], [], {}
    image_hashes, volume_hashes = set(), set()
    for case in selected:
        case_id = case["case"]
        require(case["split"] == split(case_id) and case_id.split("_")[0] == case["category"], "Case belongs to a different split or subtype")
        try:
            row, label, image = record(case, root / "raw" / case_id)
        except (ValueError, OSError) as exc:
            failures[case_id] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            continue
        voxel = read_json(root / label["source"]["receipt"])["files"]["image"]["sha256"]
        pixel = label["lesion_annotation"]["pixel_sha256"]
        require(voxel not in volume_hashes and pixel not in image_hashes, "Repeated source volume or displayed pixels in holdout")
        volume_hashes.add(voxel)
        image_hashes.add(pixel)
        path = root / row["image"]
        if write_images:
            path.write_bytes(image)
        else:
            require(path.read_bytes() == image, "Saved CBCT display differs from the frozen input rule")
        rows.append(row)
        labels.append(label)
    payload = {"accepted.jsonl": lines(rows), "labels.jsonl": lines(labels)}
    counts = {split_name: sum(row["split"] == split_name for row in rows) for split_name in ("validation", "test")}
    category_counts = {split_name: dict(Counter(r["source_reference"]["category"] for r in labels if r["split"] == split_name))
                       for split_name in counts}
    for split_name in (*counts, "train"):
        split_rows = [r for r in rows if r["split"] == split_name]
        payload[f"{split_name}.jsonl"] = lines(split_rows)
        trl = [{"prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": QUESTION}]}],
                "completion": [{"role": "assistant", "content": [{"type": "text", "text": r["report"]}]}], "images": [r["image"]]}
               for r in split_rows]
        factory = [{"conversations": [{"from": "human", "value": "<image>" + QUESTION}, {"from": "gpt", "value": r["report"]}],
                    "images": [r["image"]]} for r in split_rows]
        payload[f"trl/{split_name}.jsonl"] = lines(trl)
        payload[f"llamafactory/{split_name}.jsonl"] = lines(factory)
    payload["dataset_info.json"] = json.dumps({f"medical_vqa_{part}": {"file_name": f"llamafactory/{part}.jsonl",
        "formatting": "sharegpt", "columns": {"messages": "conversations", "images": "images"},
        "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}}
        for part in (*counts, "train")}, indent=2)
    summary = {"status": "complete" if len(rows) == len(selected) else "partial", "purpose": "evaluation_only",
               "splits": {"train": 0, **counts}, "cases": len(rows), "patients": len({r["patient_id"] for r in rows}),
               "candidate_cases": len(selected), "source_patient_scope": "one preoperative CBCT for each published deidentified case",
               "categories_by_split": category_counts, "failures": failures,
               "input_scope": "annotation_selected_axial_CBCT_slice", "independent_native_report_evaluation": False,
               "selected_zip_range_bytes": sum(v["range_bytes"] for r in selected for v in r["members"].values())}
    return payload, summary


def verify(package):
    manifest = read_json(package / "manifest.json")
    require(manifest["contract"] == VERSION and manifest["purpose"] == "evaluation_only", "Unexpected DOLCHID package contract")
    files = {p.relative_to(package).as_posix(): p for p in package.rglob("*") if p.is_file()}
    require(not any(p.is_symlink() for p in package.rglob("*")) and
            set(files) == set(manifest["artifacts"]) | {"manifest.json"}, "Holdout artifact inventory differs")
    require(all(sha(files[k]) == v for k, v in manifest["artifacts"].items()), "Holdout artifact digest differs")
    selected = read_json(package / "selection.json")
    require(len({r["case"] for r in selected}) == len(selected) == 2 * sum(QUOTAS.values()), "Invalid frozen holdout membership")
    payload, summary = render_holdout(package, selected, write_images=False)
    require(all(files[name].read_text(encoding="utf-8") == value for name, value in payload.items())
            and summary == read_json(files["summary.json"]) and summary["splits"] == manifest["counts"],
            "Holdout evidence or export differs from source")
    return summary


def build(run):
    dataset = run / "dataset"
    if dataset.exists():
        return verify(dataset)
    selected = read_json(run / "selection.json")
    require(all((run / "raw" / r["case"] / "receipt.json").is_file() for r in selected), "Finish frozen download before assembling")
    with tempfile.TemporaryDirectory(dir=run) as temporary:
        stage = Path(temporary) / "dataset"
        (stage / "images").mkdir(parents=True, mode=0o700)
        shutil.copytree(run / "raw", stage / "raw", ignore=shutil.ignore_patterns("*.part"))
        for name in ("source.json", "selection.json"):
            shutil.copyfile(run / name, stage / name)
        payload, summary = render_holdout(stage, selected, write_images=True)
        for name, value in payload.items():
            path = stage / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(value, encoding="utf-8")
        (stage / "DATA_CARD.md").write_text(
            "# DOLCHID 颌骨 CBCT 所见评估集\n\n"
            "官方发布中的组织学类别通过病例号与 CBCT 对应。选片按来源掩码最大面积确定，参考报告由这张轴位图和其配对标注生成。"
            "每个病例只进入一个评估分区。训练分区为空。报告描述标注支持的图像内位置，来源组织学类别保留在结构化参考字段中。"
            "显示灰度使用单层百分位拉伸。各例保留完整 CBCT、掩码与原件校验记录。\n\n"
            "按官方归档成员大小组成有界首批，每个分区保留成釉细胞瘤和牙源性囊肿。评估覆盖颌骨定位型所见及报告格式。"
            "原始临床报告和泛病种的诊断表现需要其他参考。\n\n"
            f"[DOLCHID 作者署名与原始发布，CC BY 4.0]({SOURCE_DOI}) · "
            "[数据论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13187427/)\n", encoding="utf-8")
        write_json(stage / "summary.json", summary)
        write_json(stage / "manifest.json", {"contract": VERSION, "purpose": "evaluation_only", "counts": summary["splits"],
            "source_url": SOURCE_DOI, "artifacts": {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob("*") if p.is_file()}})
        stage.rename(dataset)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--build", action="store_true")
    modes.add_argument("--verify", action="store_true")
    parser.add_argument("--download-seconds", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--range-streams", type=int, default=1)
    args = parser.parse_args()
    if args.download_seconds is not None and args.download_seconds < 1:
        parser.error("Download seconds must be positive")
    if not 1 <= args.workers <= 24 or not 1 <= args.range_streams <= 4:
        parser.error("Workers and streams per volume must be between 1–24 and 1–4, respectively")
    if args.verify:
        print(json.dumps(verify(args.run), indent=2))
    else:
        with RunLock(args.run):
            if args.build:
                print(json.dumps(build(args.run), indent=2))
            else:
                result = acquire(args.run, args.download_seconds, args.workers, args.range_streams)
                print(json.dumps(result, indent=2))
                if result["status"] != "complete":
                    raise SystemExit(2)


if __name__ == "__main__":
    main()
