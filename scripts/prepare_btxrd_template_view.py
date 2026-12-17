"""Build a deterministic 512-view, train-only recipe with capped template repetition."""

import math
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from finetune_data_lab import btxrd_v3
from finetune_data_lab.rrg import export_visual_report, file_sha, jsonl, require, rows
from finetune_data_lab.storage import RunLock, write_json

RUN = btxrd_v3.PROJECT / "runs" / btxrd_v3.PARENT.name
VIEW = "template-view-v2"


def balanced_controls(controls, count, rng):
    """Give each complete report total sampling weight sqrt(frequency), without replacement."""
    buckets = defaultdict(list)
    for r in controls:
        buckets[r["report"]].append(r)
    require(0 < count <= len(controls), "Invalid control quota")
    for values in buckets.values():
        rng.shuffle(values)
    frequencies = {name: len(values) for name, values in buckets.items()}
    quotas = Counter()
    for _ in range(count):
        selected = min((k for k in buckets if quotas[k] < frequencies[k]),
                       key=lambda k: ((1 + quotas[k]) / math.sqrt(frequencies[k]), k))
        quotas[selected] += 1
    return [r for name, values in buckets.items() for r in values[:quotas[name]]]


def select(targets, eligible):
    """Sample v2 reports only from the post-calibration training pool."""
    groups = defaultdict(list)
    for r in targets:
        if r["source_id"] in eligible:
            ref = eligible[r["source_id"]]
            groups[min(2, len(ref["regions"]))].append(r)
    rng = random.Random(42)
    controls = balanced_controls(groups[0], 256, rng)
    sample = controls + rng.sample(groups[1], 192) + rng.sample(groups[2], 64)
    rng.shuffle(sample)
    require(len({r["image_sha256"] for r in sample}) == 512, "Duplicate selected input")
    return sample, groups[0], controls


def frequencies(items):
    return sorted(Counter(r["report"] for r in items).values(), reverse=True)


def build(view):
    # Reuse the pinned v2 evidence, sampling manifest, v8 exclusions and reserved-ID check.
    _, eligible, _, summary, _ = btxrd_v3.derive()
    package = btxrd_v3.PARENT
    sample, available, controls = select(rows(package / "accepted.jsonl"), eligible)
    for framework in ("trl", "llamafactory"):
        export = [export_visual_report(t, framework) for t in sample]
        (view / f"{framework}.jsonl").write_text(jsonl(export))
    result = {"version": VIEW, "source_pins": btxrd_v3.PINS, "excluded_calibration": summary["reserved"],
              "parent_manifest_sha256": btxrd_v3.PINS["parent"], "seed": 42, "split": "train",
              "media_root": package.name, "images": len(sample), "single": 192, "multiple": 64,
              "control_frequencies_before": frequencies(available), "control_frequencies_after": frequencies(controls),
              "files": {f.name: file_sha(f) for f in view.glob("*.jsonl")}, "training_evaluated": False}
    write_json(view / "selection.json", result | {"source_ids": [r["source_id"] for r in sample]})
    return result


def main():
    with RunLock(RUN), tempfile.TemporaryDirectory(dir=RUN) as tmp:
        stage = Path(tmp) / VIEW
        stage.mkdir()
        result = build(stage)
        destination = RUN / VIEW
        if destination.exists():
            require({p.name: file_sha(p) for p in destination.iterdir()} ==
                    {p.name: file_sha(p) for p in stage.iterdir()}, "Existing template view differs")
        else:
            stage.rename(destination)
        print(destination, result)


if __name__ == "__main__":
    main()
