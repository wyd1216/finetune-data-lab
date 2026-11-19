"""Explicit original-byte exclusions without inventing normalized RGB pixels."""
import re

RAW_IMAGES_VERSION = "raw-image-identities-1"


def benchmark_raw_images(manifest: dict) -> list[dict]:
    present = "raw_images" in manifest
    versioned = "raw_images_version" in manifest
    if not present and not versioned:
        return []
    if (not present or not versioned or manifest["raw_images_version"] != RAW_IMAGES_VERSION
            or manifest.get("purpose") != "evaluation_only" or not isinstance(manifest["raw_images"], list)):
        raise ValueError("Invalid raw image identity version/purpose")
    checksums = set()
    for item in manifest["raw_images"]:
        if (not isinstance(item, dict) or set(item) != {"sha256"}
                or not isinstance(item["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", item["sha256"])):
            raise ValueError("Invalid raw image byte identity")
        checksums.add(item["sha256"])
    return [{"sha256": value} for value in sorted(checksums)]
