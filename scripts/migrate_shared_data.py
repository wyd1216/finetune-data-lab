"""Byte-preserving, same-filesystem shared-asset migration with legacy aliases.

No downloads or model calls. Receipts are stored outside frozen asset trees.
Each asset can recover an interruption between rename and alias creation.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def inventory(directory: Path) -> dict:
    entries = []
    for current, directories, files in os.walk(directory, followlinks=False):
        base = Path(current)
        for name in sorted(directories + files):
            path = base / name
            relative = path.relative_to(directory).as_posix()
            if path.is_symlink():
                entries.append({"path": relative, "kind": "symlink", "target": os.readlink(path)})
            elif path.is_file():
                stat = path.stat()
                checksum = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        checksum.update(block)
                after = path.stat()
                if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError(f"Asset changed while hashing: {relative}")
                entries.append({"path": relative, "kind": "file", "size": stat.st_size,
                                "sha256": checksum.hexdigest()})
            elif path.is_dir():
                entries.append({"path": relative, "kind": "directory"})
            else:
                raise ValueError(f"Unsupported asset entry: {relative}")
    entries.sort(key=lambda row: row["path"])
    payload = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {"entries": entries, "inventory_sha256": hashlib.sha256(payload).hexdigest(),
            "files": sum(row["kind"] == "file" for row in entries),
            "bytes": sum(row.get("size", 0) for row in entries),
            "symlinks": sum(row["kind"] == "symlink" for row in entries)}


def migrate_asset(workspace: Path, source_relative: str, destination_relative: str,
                  receipt_dir: Path, name: str) -> dict:
    workspace = workspace.resolve()
    source, target = workspace / source_relative, workspace / destination_relative
    for relative in (source_relative, destination_relative):
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Asset paths must be workspace-relative without traversal")
    if not source.parent.resolve().is_relative_to(workspace) or not target.parent.resolve().is_relative_to(workspace):
        raise ValueError("Asset parents escape workspace")
    before_path, result_path = receipt_dir / f"{name}.before.json", receipt_dir / f"{name}.result.json"
    if before_path.exists():
        baseline = json.loads(before_path.read_text())
        if (baseline["source"], baseline["target"]) != (source_relative, destination_relative):
            raise ValueError("Migration receipt belongs to different asset paths")
    else:
        if source.is_symlink() or not source.is_dir() or target.exists() or target.is_symlink():
            raise ValueError("Fresh migration requires a real source directory and absent target")
        if source.stat().st_dev != workspace.stat().st_dev:
            raise ValueError("Migration requires the same filesystem; no copy/delete fallback")
        baseline = {"source": source_relative, "target": destination_relative,
                    "root_inode": source.stat().st_ino, "root_device": source.stat().st_dev,
                    "inventory": inventory(source)}
        write_json(before_path, baseline)
    if source.is_symlink():
        if source.resolve() != target.resolve() or not target.is_dir():
            raise ValueError("Legacy alias does not point to this shared asset")
    elif source.exists():
        if target.exists() or target.is_symlink():
            raise ValueError("Destination already exists; refusing to overwrite")
        if inventory(source) != baseline["inventory"]:
            raise ValueError("Source differs from saved migration inventory")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.parent.stat().st_dev != source.stat().st_dev:
            raise ValueError("Destination is on another filesystem")
        source.rename(target)
    elif not target.is_dir() or target.is_symlink():
        raise ValueError("Cannot recover migration: both asset locations are missing")
    if (target.stat().st_ino, target.stat().st_dev) != (baseline["root_inode"], baseline["root_device"]):
        raise ValueError("Destination is not the renamed original directory")
    try:
        if not source.is_symlink():
            source.symlink_to(os.path.relpath(target, source.parent), target_is_directory=True)
        after = inventory(target)
        write_json(receipt_dir / f"{name}.after.json", after)
        if after != baseline["inventory"]:
            raise ValueError("Post-migration inventory differs from original")
    except BaseException:
        # Only undo this asset's rename. Never delete asset content or a foreign target.
        if source.is_symlink() and source.resolve() == target.resolve():
            source.unlink()
        if not source.exists() and not source.is_symlink() and target.is_dir():
            target.rename(source)
        raise
    result = {"status": "verified", "source": source_relative, "target": destination_relative,
              "legacy_alias": os.readlink(source), "files": after["files"], "bytes": after["bytes"],
              "inventory_sha256": after["inventory_sha256"], "same_directory_inode": True,
              "all_file_sha256_equal": True}
    write_json(result_path, result)
    return result


ASSETS = [
    ("iu_xray", "hf-finetune-lab/data/iu_xray", "datasets/iu_xray"),
    ("vqarad", "finetune-data-lab/runs/benchmarks/vqarad", "datasets/benchmarks/vqarad"),
    *[(name, f"finetune-data-lab/runs/{name}/dataset", f"datasets/medical_vqa/releases/{name}")
      for name in ("live-codex-smoke-v3", "quality-v3-target10-v2", "quality-v3-target100")],
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    workspace = args.workspace.resolve()
    receipts = workspace / "datasets/.migration/20261101"
    receipts.mkdir(parents=True, exist_ok=True)
    with (receipts / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = []
        for name, source, target in ASSETS:
            if args.verify_only:
                baseline = json.loads((receipts / f"{name}.before.json").read_text())
                after = inventory(workspace / target)
                alias = workspace / source
                if (after != baseline["inventory"] or not alias.is_symlink()
                        or alias.resolve() != (workspace / target).resolve()):
                    raise ValueError(f"Shared asset verification failed: {name}")
                results.append({"name": name, "status": "verified", "files": after["files"],
                                "bytes": after["bytes"], "inventory_sha256": after["inventory_sha256"]})
            else:
                results.append(migrate_asset(workspace, source, target, receipts, name))
        report = {"date": "2026-11-01", "status": "verified", "assets": results,
                  "method": "same-filesystem rename, relative legacy alias, full SHA256 before/after"}
        write_json(receipts / ("verification.json" if args.verify_only else "report.json"), report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
