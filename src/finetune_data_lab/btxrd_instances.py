"""Recover only unambiguous source rectangle/contour pairs, never clinical counts."""

from .localization_geometry import GeometryRejection, derive_localization

PROMPT = (
    "Write concise English Findings and Impression about the target bone tumor on this radiograph. "
    "For each marked target region report its image-relative center and [xmin,ymin,xmax,ymax] "
    "box on a 0-1000 scale. Do not infer diagnosis, patient side, or physical size."
)


def unique_matching(options):
    """Find a perfect matching and prove uniqueness by excluding each chosen edge."""
    def matching(excluded=None):
        owner = {}

        def assign(i, seen):
            for j in options[i]:
                if j in seen or (i, j) == excluded:
                    continue
                seen.add(j)
                if j not in owner or assign(owner[j], seen):
                    owner[j] = i
                    return True
            return False

        if all(assign(i, set()) for i in options):
            return {i: j for j, i in owner.items()}
        return None

    result = matching()
    if not result:
        raise GeometryRejection("no_complete_pairing")
    if any(matching(edge) for edge in result.items()):
        raise GeometryRejection("ambiguous_pairing")
    return result


def instances(annotation, width, height, labels, identity):
    shapes = annotation["shapes"]
    rects = [i for i, s in enumerate(shapes) if s["shape_type"] == "rectangle"]
    polygons = [i for i, s in enumerate(shapes) if s["shape_type"] == "polygon"]
    if not rects or len(rects) != len(polygons) or len(shapes) != 2 * len(rects):
        raise GeometryRejection("unmatched_shape_counts")
    edges = {i: [] for i in rects}
    pairs = {}
    for i in rects:
        for j in polygons:
            try:
                result = derive_localization(dict(annotation, shapes=[shapes[i], shapes[j]]),
                                             width, height, labels, image_identity=identity)
            except GeometryRejection as exc:
                if exc.code not in ("shape_literal_label_mismatch", "polygon_outside_source_rectangle"):
                    raise
                continue
            edges[i].append(j)
            pairs[i, j] = {key: result[key] for key in ("pixel_bbox", "normalized_bbox", "polygon_points")}
    selected = unique_matching(edges)
    regions = [dict(pairs[i, j], rectangle_index=i, polygon_index=j) for i, j in selected.items()]
    if len({tuple(r["normalized_bbox"]) for r in regions}) != len(regions):
        raise GeometryRejection("duplicate_box")
    for region in regions:
        x0, y0, x1, y1 = region["pixel_bbox"]
        region["cell"] = [("upper", "middle", "lower")[int(1.5 * (y0 + y1) / height)],
                          ("image-left", "central", "image-right")[int(1.5 * (x0 + x1) / width)]]
        region["box_area_fraction"] = (x1 - x0) * (y1 - y0) / (width * height)
    return sorted(regions, key=lambda r: r["pixel_bbox"])


def report(regions):
    if not regions:
        return "No target bone tumor is identified.", "No target bone tumor."
    descriptions = []
    for i, region in enumerate(regions, 1):
        v, h = region["cell"]
        coords = ",".join(map(str, region["normalized_bbox"]))
        descriptions.append(f"Bone lesion region {i} is centered in the {v} row and {h} column [{coords}].")
    return " ".join(descriptions), "Focal bone lesion present."


def verify(root):
    """Verify a portable training export. Full source replay is a separate operation."""
    from .rrg import asset, export_visual_report, file_sha, require, rows
    from .storage import read_json

    manifest = read_json(root / "manifest.json")
    inventory = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    require(inventory == set(manifest["files"]) | {"manifest.json"}, "XR v2 file inventory changed")
    for name, pin in manifest["files"].items():
        require(file_sha(asset(root, name)) == pin, f"XR v2 digest mismatch: {name}")
    targets = rows(root / "accepted.jsonl")
    evidence = rows(root / "evidence.jsonl")
    ids = {r["source_id"] for r in targets}
    require(len(ids) == len(targets) > 0 and manifest["counts"] == {
        "train": len(ids), "validation": 0, "test": 0}, "Invalid XR v2 split")
    audit = rows(root / "audit.jsonl")
    require(ids == {r["source_id"] for r in audit if r["decision"] == "accepted"}
            and len(audit) == len({r["source_id"] for r in audit})
            and not any(ids.intersection(p["ids"]) for p in rows(root / "near_pairs.jsonl")),
            "XR v2 audit or quarantine mismatch")
    for target, ref in zip(targets, evidence, strict=True):
        image = target["image"]
        findings, impression = report(ref["regions"])
        context = " of the " + " and ".join(ref["body_regions"]) if ref["body_regions"] else ""
        findings = f"{ref['view'].capitalize()} radiograph{context}. {findings}"
        require(target["source_id"] == ref["source_id"] and target["split"] == "train"
                and target["images"] == [ref["image"]] == [image] and target["instruction"] == PROMPT
                and target["image_sha256"] == manifest["files"][image] == ref["image_identity"]["sha256"]
                and target["findings"] == findings and target["impression"] == impression
                and target["report"] == f"Findings: {findings}\nImpression: {impression}"
                and ref["target_present"] == bool(ref["regions"]) == (ref["source_class"] != "normal"),
                "XR v2 image/annotation/report binding differs")
    for framework in ("trl", "llamafactory"):
        require(rows(root / framework / "train.jsonl") == [export_visual_report(t, framework) for t in targets]
                and not any(rows(root / framework / f"{part}.jsonl") for part in ("validation", "test")),
                "XR v2 adapter changed")
    return {"status": "passed", "counts": manifest["counts"], "manifest_sha256": file_sha(root / "manifest.json")}
