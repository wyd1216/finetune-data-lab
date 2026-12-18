"""Inspect a local package without following links or hiding special files."""
import os
from pathlib import Path


def inventory(root: Path) -> dict[str, Path]:
    """Key paths by names found on disk, never by paths supplied by a manifest."""
    pending = [root]
    files = {}
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_symlink():
                    raise ValueError("Unexpected package symlink")
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    path = Path(entry.path)
                    files[path.relative_to(root).as_posix()] = path
                else:
                    raise ValueError("Unexpected special file in package")
    return files
