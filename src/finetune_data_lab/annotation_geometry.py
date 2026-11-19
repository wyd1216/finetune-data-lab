"""Image-plane evidence for positive findings from 2-D instance annotations."""
from collections import defaultdict
import math

from PIL import Image, ImageDraw

from .findings_facts import CONDITIONS

THIRDS = ("upper", "middle", "lower")


def _coordinates(point, width, height):
    return (isinstance(point, (list, tuple)) and len(point) == 2
            and all(type(n) is int for n in point)
            and 0 <= point[0] < width and 0 <= point[1] < height)


def _validate_box(box, width, height):
    if (not isinstance(box, list) or len(box) != 4 or not _coordinates(box[:2], width, height)
            or not _coordinates(box[2:], width, height) or box[0] >= box[2] or box[1] >= box[3]):
        raise ValueError("invalid_source_box")


def contour_measure(points, box, width, height):
    if not isinstance(points, list) or not all(_coordinates(p, width, height) for p in points):
        raise ValueError("invalid_contour_coordinates")
    ring = []
    for p in points:
        if not ring or tuple(p) != ring[-1]:
            ring.append(tuple(p))
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring.pop()
    if len(set(ring)) < 3:
        raise ValueError("zero_area_contour")
    area2 = sum(a[0]*b[1] - b[0]*a[1] for a, b in zip(ring, ring[1:] + ring[:1]))
    if not area2:
        raise ValueError("zero_area_contour")
    xs, ys = zip(*ring)
    bounds = [min(xs), min(ys), max(xs), max(ys)]
    if any(abs(x-y) > 1 for x, y in zip(box, bounds)):
        raise ValueError("box_contour_bounds_disagree")
    mask = Image.new("L", (width, height))
    ImageDraw.Draw(mask).polygon(ring, fill=1)
    edges = (0, math.ceil(height / 3), math.ceil(2 * height / 3), height)
    counts = [mask.crop((0, a, width, b)).histogram()[1] for a, b in zip(edges, edges[1:])]
    area = sum(counts)
    return {"bounds_xyxy": bounds, "raster_area_px": area, "pixels_by_image_third": counts,
            "normalized_vertices": len(ring),
            "substantial_thirds": [name for name, n in zip(THIRDS, counts) if 10*n >= area]}


def derive_positive_facts(concepts, *, width, height, condition, boxes=None, polygons=None):
    """Derive source-relative facts from positive instance names and original image pixels.

    A source adapter supplies canonical English names. Boxes are pixel xyxy and
    polygons are single rings paired with boxes and concepts by instance index.
    """
    if condition not in CONDITIONS:
        raise ValueError("unknown_condition")
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("invalid_image_dimensions")
    if not concepts:
        raise ValueError("no_source_assertion")
    if any(not isinstance(term, str) or not term.strip() for term in concepts):
        raise ValueError("invalid_concept_name")
    if condition != "label" and (boxes is None or len(concepts) != len(boxes)):
        raise ValueError("box_instance_count_mismatch")
    if condition == "contour" and (polygons is None or len(concepts) != len(polygons)):
        raise ValueError("contour_instance_count_mismatch")

    statements = defaultdict(list)
    measures = []
    for i, term in enumerate(concepts):
        if condition == "label":
            statements[(term, "present", ())].append(i)
            continue
        box = boxes[i]
        _validate_box(box, width, height)
        center_third = THIRDS[min(2, (box[1]+box[3])*3 // (2*height))]
        statements[(term, "center", (center_third,))].append(i)
        if condition == "contour":
            measure = contour_measure(polygons[i], box, width, height)
            measures.append({"instance": i, **measure})
            thirds = tuple(measure["substantial_thirds"])
            if len(thirds) > 1:
                statements[(term, "extent", thirds)].append(i)
    facts = [{"id": f"f{n}", "concept": term, "assertion": "present", "kind": kind,
              "thirds": list(thirds), "source_instances": instances}
             for n, ((term, kind, thirds), instances) in enumerate(sorted(statements.items()), 1)]
    return {"facts": facts, "measurements": measures}
