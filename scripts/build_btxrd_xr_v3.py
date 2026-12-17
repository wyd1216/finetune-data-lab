"""Build a local XR v3 candidate or independently replay all files."""

import argparse
import tempfile
from pathlib import Path

from finetune_data_lab.btxrd_v3 import OUT, materialize, verify
from finetune_data_lab.rrg import require
from finetune_data_lab.storage import RunLock, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    target = OUT / "package"
    args = parser.parse_args()
    with RunLock(OUT):
        if args.verify:
            result = verify(target)
        else:
            require(not target.exists(), "Existing candidate must be verified, never replaced")
            with tempfile.TemporaryDirectory(dir=OUT) as scratch:
                folder = Path(scratch) / "package"
                result = materialize(folder, verify_only=False)
                folder.rename(target)
        write_json(OUT / "verified.json", result)
        print(result)


if __name__ == "__main__":
    main()
