"""Time a deterministic, synthetic workload without sourcing data or calling models."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx
import numpy as np
from PIL import Image, ImageDraw

from finetune_data_lab.demo import FixtureRunner, collect_fixture
from finetune_data_lab.export import verify_export
from finetune_data_lab.models import ImageRef, Settings
from finetune_data_lab.network import Fetcher
from finetune_data_lab.pipeline import build
from finetune_data_lab.storage import digest, read_json


def fixtures(root, count, side):
    template = collect_fixture(None, None, root)[0][0]
    rng = np.random.default_rng(42)
    records = []
    for index in range(count):
        key = f"synthetic-{index:05d}"
        # Nonuniform backgrounds exercise real PNG compression and decoding.
        path = root / f"{key}.png"
        image = Image.fromarray(rng.integers(128, 256, (side, side), dtype=np.uint8)).convert("RGB")
        ImageDraw.Draw(image).rectangle((side // 4, side // 4, side * 3 // 4, side * 3 // 4), fill="blue")
        image.save(path, compress_level=1)
        ref = ImageRef(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        split = ("validation" if index % 10 == 8 else "test" if index % 10 == 9 else "train")
        records.append(template.model_copy(deep=True, update={
            "id": key, "source_id": key, "group_id": key, "split": split, "images": [ref]}))
    return records


class Blocks(httpx.SyncByteStream):
    def __iter__(self):
        block = b"x" * (16 * 1024)
        for _ in range(1024):
            yield block


def trial(root, records):
    settings = Settings(backend="openai", cleaner="builtin")
    start = perf_counter()
    result = build("Synthetic offline timing fixture", settings, root / "build",
                   collector=lambda *_: (records, []), runner=FixtureRunner(), validation_mode="fixture",
                   overrides={"target_count": len(records)})
    built = perf_counter()
    package = Path(result["dataset"])
    verified = verify_export(package)
    checked = perf_counter()
    if (result["accepted_count"] != len(records) or result["model_usage"]["model_calls"]
            or verified != result["verification"] or verified["images_loaded"] != len(records)):
        raise ValueError("Unexpected offline workload result")
    # Exclude the timing-dependent report and compare the explanatory card
    # separately so corrected fixture descriptions do not obscure data changes.
    manifest = read_json(package / "manifest.json")
    stable = {name: sha for name, sha in manifest["artifacts"].items() if name not in {"report.json", "README.md"}}
    size = 16 * 1024 * 1024
    transport = httpx.MockTransport(lambda _: httpx.Response(
        200, headers={"Content-Length": str(size)}, stream=Blocks()))
    with Fetcher(root / "cache", size, transport=transport, resolver=lambda _: ["8.8.8.8"]) as client:
        started = perf_counter()
        data = client.get("https://huggingface.co/synthetic", max_bytes=size)
        fetched = perf_counter()
        if (len(data) != size or client.downloaded != size
                or read_json(client.ledger_path)["downloaded_bytes"] != size):
            raise ValueError("Unexpected transfer size or charge")
    return ({"build": built - start, "verify": checked - built, "mock_get": fetched - started},
            {"artifacts_sha256": digest(stable), "card_sha256": manifest["artifacts"]["README.md"],
             "transfer_sha256": hashlib.sha256(data).hexdigest(),
             "verification": verified})


def benchmark(directory, count, side, repeat):
    records = fixtures(directory / "images", count, side)
    measurements = []
    expected = None
    for number in range(repeat + 1):
        with TemporaryDirectory(dir=directory) as name:
            timing, results = trial(Path(name), records)
        if number == 0:
            expected = results
        elif results != expected:
            raise ValueError("Workload output changed between trials")
        else:
            measurements.append(timing)
    return {"count": count, "side": side, "warmups": 1, "seconds": measurements,
            "median_seconds": {k: median(row[k] for row in measurements) for k in measurements[0]},
            **expected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--side", type=int, default=512)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.count < 1 or args.side < 8 or args.repeat < 1:
        parser.error("count and repeat must be positive, side must be at least 8")
    Path("runs").mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="benchmark-", dir="runs") as temp:
        print(json.dumps(benchmark(Path(temp), args.count, args.side, args.repeat), indent=2))
