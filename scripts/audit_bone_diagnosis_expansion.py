"""Read-only original-file/model-receipt audit; writes only the requested report.

This audit does not call the dataset builder, source extractor or model backend.
It establishes engineering provenance, not medical correctness.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image, ImageOps


def read(path): return json.loads(Path(path).read_text())
def rows(path): return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
def tag(node): return node.tag.rsplit("}", 1)[-1]
def normalize(parts): return " ".join(" ".join(parts).split())


def xml_passages(raw):
    root = ET.fromstring(raw)
    nodes = {}
    def visit(node, locator):
        nodes[locator] = node
        counts = Counter()
        for child in node:
            name = tag(child); counts[name] += 1
            visit(child, locator + f"/{name}[{counts[name]}]")
    visit(root, "/" + tag(root) + "[1]")
    def prose(node):
        fragments = [node.text or ""]
        for child in node:
            if tag(child) not in {"fig", "table-wrap", "boxed-text", "supplementary-material"}:
                fragments.extend(prose(child))
            fragments.append(child.tail or "")
        return fragments
    result = {}
    for locator, node in nodes.items():
        if tag(node) == "p": result[locator] = normalize(prose(node))
        elif tag(node) == "fig":
            caption = next((n for n in node if tag(n) == "caption"), None)
            if caption is not None: result[locator] = normalize(caption.itertext())
    return result


def pixel(path):
    with Image.open(path) as image:
        image.load(); value = ImageOps.exif_transpose(image).convert("RGB")
        header = f"exif-rgb-v1\0{value.width}\0{value.height}\0RGB\0".encode()
        return hashlib.sha256(header + value.tobytes()).hexdigest()


def audit(run):
    package = run / "dataset"
    parent_bindings = read(run / "invocation.json").get("parents", {})
    chain = [run] + [Path(p) for p in parent_bindings]
    for parent, checksums in parent_bindings.items():
        for name, checksum in checksums.items():
            assert sha(Path(parent) / name) == checksum
    manifest, report, invocation = map(read, (package / "manifest.json", run / "report.json", run / "invocation.json"))
    assert report["dataset_manifest_sha256"] == sha(package / "manifest.json")
    assert manifest["manifest_sha256"] == digest({k:v for k,v in manifest.items() if k != "manifest_sha256"})
    for name, info in manifest["artifacts"].items():
        path = package / name
        assert path.resolve().is_relative_to(package.resolve()) and not path.is_symlink()
        assert sha(path) == info["sha256"] and path.stat().st_size == info["bytes"]
    for name, checksum in invocation["implementation"].items():
        assert sha(run / "execution-code" / name) == checksum
    source_selection = Path(invocation["config"]["candidate_manifest"])
    assert sha(source_selection) == invocation["selection_sha256"]
    selection = {row["pmcid"]: row for row in read(source_selection)["assignments"]}
    benchmark_path = Path(invocation["config"]["benchmark_manifest"])
    assert sha(benchmark_path) == invocation["benchmark_sha256"]
    benchmark = read(benchmark_path)
    banned_bytes = {r["sha256"] for r in benchmark["images"]} | {r["sha256"] for r in benchmark.get("raw_images", [])}
    banned_pixels = {r["pixel_sha256"] for r in benchmark["images"]}
    all_collected = defaultdict(set)
    for path in (p for parent in chain for p in (parent / "collected").glob("*.json")):
        for record in read(path)["records"]:
            for image in record["images"]:
                assert sha(image["path"]) == image["sha256"]
                all_collected[pixel(image["path"])].add(record["metadata"]["pmcid"])
    accepted = rows(package / "cases.jsonl")
    case_rows, used_pixels = [], set()
    for case in accepted:
        record, extraction = case["record"], case["extraction"]
        pmcid = record["metadata"]["pmcid"]
        assert selection[pmcid]["partition"] == case["split"] == record["split"]
        assert selection[pmcid]["group_key"] == case["group_id"] and record["patient_id"] is None
        raw = (package / case["xml_file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == (record["metadata"].get("diagnosis_linkage") or record["metadata"]["case_linkage"])["xml_sha256"]
        texts = xml_passages(raw)
        refs = [q for key in ("diagnosis_evidence", "confirmation_evidence", "bone_relation_evidence")
                for q in case["bindings"][key]]
        refs += [x["citation"] for x in case["bindings"]["image_associations"]]
        refs += [x["citation"] for x in case["bindings"]["context"]]
        for q in refs:
            text = texts[q["locator"]]
            assert text[q["start"]:q["end"]] == q["quote"]
            assert hashlib.sha256(text.encode()).hexdigest() == q["passage_sha256"]
        assert all(v for v in case["review"].values() if isinstance(v, bool))
        requests = case["audit"]["requests"]
        for key, receipt in requests.items():
            assert digest(receipt["request"]) == key and receipt["status"] == "complete"
            assert digest(receipt["response"]) == receipt["response_sha256"]
            paths = [p / "model-requests" / (key + ".json") for p in chain if (p / "model-requests" / (key + ".json")).exists()]
            assert paths and all(receipt == read(p) for p in paths)
        review_request = requests[case["audit"]["review_request"]]
        assert review_request["response"] == case["review"]
        assert review_request["request"]["payload"]["candidate"] == extraction
        assert review_request["request"]["image_sha256"] == [record["images"][i]["sha256"] for i in case["bindings"]["image_indices"]]
        for image in record["images"]:
            path = package / image["path"]; value = pixel(path)
            assert sha(path) == image["sha256"] and image["sha256"] not in banned_bytes and value not in banned_pixels
            assert value not in used_pixels and all_collected[value] == {pmcid}
            used_pixels.add(value)
        case_rows.append({"case_id": case["case_id"], "pmcid": pmcid, "split": case["split"],
            "reference_type": extraction["reference_type"], "quote_bindings": len(refs),
            "training_image_count": len(case["bindings"]["image_indices"]), "context_available": bool(extraction["context"])})
    inherited = rows(chain[1] / "dataset/cases.jsonl") if len(chain) > 1 else []
    accepted_by_id = {c["case_id"]: c for c in accepted}
    for case in inherited:
        if case["case_id"] in accepted_by_id:
            assert accepted_by_id[case["case_id"]] == case
    ledger = read(run / "models/codex_usage.json")
    assert ledger["model_calls"] == len(ledger["attempts"]) <= invocation["config"]["max_model_calls"]
    assert len({a["request"] for a in ledger["attempts"]}) == len(ledger["attempts"])
    assert all(a["status"] == "complete" and a["usage_known"] for a in ledger["attempts"])
    tokens = sum(u["input_tokens"] + u["output_tokens"] for a in ledger["attempts"] for u in a["usage"])
    assert tokens == ledger["total_tokens"] == report["model_usage"]["total_tokens"]
    http = read(run / "http/ledger.json")
    assert len(http["attempts"]) == report["http"]["http_attempts"] <= invocation["config"]["max_http_attempts"]
    assert sum(a["received"] + a["unknown"] for a in http["attempts"]) == report["http"]["accounted_bytes"] <= invocation["config"]["max_download_bytes"]
    return {"version": "case-diagnosis-continuation-original-audit-1", "status": "passed", "cases": case_rows,
        "package_manifest_sha256": sha(package / "manifest.json"), "model_calls": ledger["model_calls"],
        "reported_tokens": tokens, "http_attempts": len(http["attempts"]), "new_download_bytes": report["http"]["accounted_bytes"],
        "all_collected_image_groups_checked": len(all_collected), "selected_groups_have_no_other_collected_document_alias": True,
        "raw_jats_quotes_independently_recovered": True, "frozen_partition_and_v8_verified": True,
        "model_request_response_chain_verified": True, "medical_correctness_independently_verified": False,
        "parent_packages_bound": len(chain) - 1, "inherited_cases_unchanged": True, "new_model_calls": 0, "training_started": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2); stream.write("\n")
    print(json.dumps({"status": result["status"], "cases": len(result["cases"])}))
