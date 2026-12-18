"""Check published counts offline, or compare one authorized local receipt, read-only."""

import argparse
import hashlib
import json
from pathlib import Path
import re


SNAPSHOT = Path(__file__).resolve().parents[1] / "validation/review-evidence.json"
V2 = "btxrd-xr-rrg-v2"
V3 = "btxrd-xr-rrg-v3"
DEV = "bone-xr-public-development-v1"


def read(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def select(record, *keys):
    return {key: record[key] for key in keys}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def package_counts(root):
    manifest, digest = read(root / "manifest.json")
    version = manifest.get("schema_version", manifest.get("version"))
    require(version in (V2, V3, DEV), "No snapshot for package")
    summary, summary_digest = read(root / "summary.json")
    require(manifest["files"]["summary.json"] == summary_digest, "Summary differs from manifest")
    result = {"manifest_sha256": digest, "summary_sha256": summary_digest}
    if version == DEV:
        result.update(select(summary, "status", "scope", "splits", "patients", "source_images"))
        result["sources"] = {
            key: select(summary["sources"][key], "positive", "negative", "patient_groups")
            for key in ("DHA", "HME")
        }
    else:
        result.update(select(manifest, "status", "seed", "source_manifest_sha256"))
        result["splits"] = manifest["counts"]
        if version == V2:
            result.update(select(summary, "candidates", "accepted", "excluded", "by_region_count", "medical_validation"))
        else:
            result.update(select(manifest, "medical_validation", "patient_count", "small_area_upper_exclusive"))
            result["parent_manifest_sha256"] = manifest["source_pins"]["parent"]
            result["reserved"] = summary["reserved"]
            result["full"] = select(summary["full"], "images", "positive", "controls", "regions", "small_regions")
    return version, result


def preprocessing(report_path, manifest_digest):
    report, digest = read(report_path)
    require(report["package_manifest_sha256"] == manifest_digest, "Report belongs to a different package")
    result = {"report_sha256": digest, **select(report, "status", "training_started", "training_benefit_validated")}
    for name in ("trl", "llamafactory"):
        worker = report["frameworks"][name]
        export = worker["real_export"]
        position = 0
        shards = []
        for part in export["shard_ranges"]:
            require(part["start"] == position < part["stop"], f"{name} shard gap or overlap")
            shards.append(part["stop"] - position)
            position = part["stop"]
        require(position == export["samples"], f"{name} incomplete shards")
        result[name] = {
            "versions": select(worker["versions"], name, "transformers", "torch"),
            "shard_samples": shards,
            **select(export, "samples", "images", "whole_image_pixel_checks", "batch_count",
                     "batch_size", "supervised_tokens", "no_truncation", "answer_boundary_verified"),
        }
    return result


def check_digests(row, *keys):
    for key in keys:
        require(isinstance(row[key], str) and re.fullmatch("[0-9a-f]{64}", row[key]), f"Invalid {key}")


def check_numbers(values, label):
    require(all(type(n) is int and n >= 0 for n in values), f"Invalid {label} count")


def check_preprocessing(receipt, count):
    require(receipt["status"] == "passed" and receipt["training_started"] is False
            and receipt["training_benefit_validated"] is False, "Preprocessing scope changed")
    check_digests(receipt, "report_sha256")
    for name in ("trl", "llamafactory"):
        row = receipt[name]
        size, shards = row["batch_size"], row["shard_samples"]
        check_numbers([size, row["batch_count"], row["supervised_tokens"], row["samples"], row["images"],
                       row["whole_image_pixel_checks"], *shards], name)
        require(row["samples"] == row["images"] == row["whole_image_pixel_checks"] == count
                and row["no_truncation"] is True and row["answer_boundary_verified"] is True
                and row["supervised_tokens"] > 0, f"{name} coverage")
        # Each worker emits its own final partial batch.
        require(size > 0 and sum(shards) == count and all(shards)
                and sum((n + size - 1) // size for n in shards) == row["batch_count"], f"{name} batches")


def check_counts(packages):
    require(set(packages) == {V2, V3, DEV}, "Unexpected package inventory")
    for item in packages.values():
        check_digests(item, "manifest_sha256", "summary_sha256")
        check_numbers(item["splits"].values(), "split")
    v2, v3, dev = (packages[name] for name in (V2, V3, DEV))
    check_numbers([v2["candidates"], v2["accepted"], *v2["excluded"].values(), *v2["by_region_count"].values()], "v2")
    require(v2["candidates"] == sum(v2["excluded"].values()) + v2["accepted"], "v2 exclusions")
    require(sum(v2["by_region_count"].values()) == v2["accepted"], "v2 region histogram")
    full = v3["full"]
    check_numbers([v3["reserved"], *full.values()], "v3")
    check_digests(v2, "source_manifest_sha256")
    require(v2["source_manifest_sha256"] == v3["source_manifest_sha256"], "Source mismatch")
    require(v3["parent_manifest_sha256"] == v2["manifest_sha256"], "v3 parent mismatch")
    require(v2["accepted"] - v3["reserved"] == full["images"] == full["positive"] + full["controls"],
            "v3 images")
    require(full["small_regions"] <= full["regions"] and full["positive"] <= full["regions"], "v3 regions")
    require(v3["patient_count"] is None and v3["small_area_upper_exclusive"] == 0.01, "v3 scope changed")
    for item, count in ((v2, v2["accepted"]), (v3, full["images"])):
        require(item["medical_validation"] is False, "Medical validation scope changed")
        require(item["splits"] == {"train": count, "validation": 0, "test": 0}, "XR train split")
        check_preprocessing(item["preprocessing"], count)
    require(set(dev["source_images"]) == set(dev["sources"]) == {"DHA", "HME"}, "Development sources")
    check_numbers([dev["patients"], *dev["source_images"].values()], "development")
    require(dev["scope"] == "evaluation_only" and dev["splits"] == {
        "train": 0, "validation": sum(dev["source_images"].values()), "test": 0}, "Development split")
    require(sum(s["patient_groups"] for s in dev["sources"].values()) == dev["patients"], "Source groups")
    for name, source in dev["sources"].items():
        check_numbers(source.values(), name)
        require(0 < source["patient_groups"] <= dev["source_images"][name], "Source patient groups")
        require(source["positive"] + source["negative"] == dev["source_images"][name], "Source images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, help="Directory with manifest.json and summary.json")
    parser.add_argument("--report", type=Path, help="Optional corresponding XR framework report.json")
    args = parser.parse_args()
    if args.report and not args.package:
        parser.error("--report requires --package")
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    require(snapshot["schema_version"] == 1, "Unsupported review snapshot")
    packages = snapshot["packages"]
    check_counts(packages)
    if args.package:
        version, actual = package_counts(args.package)
        expected = packages[version].copy()
        receipt = expected.pop("preprocessing", None)
        require(actual == expected, "Package summary mismatch")
        print(f"{version} manifest and summary match.")
        if args.report:
            if receipt is None:
                parser.error("No preprocessing report recorded for this version")
            require(preprocessing(args.report, expected["manifest_sha256"]) == receipt, "Report mismatch")
            print("Preprocessing report matches.")
    else:
        print("Aggregate consistency passed (no source data checked).")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError) as error:
        raise SystemExit(f"Evidence check failed: {error}") from error
