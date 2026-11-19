"""Source-relative findings and strict, sentence-level checks for generated English."""
from __future__ import annotations

import re

from .models import StrictModel

CONDITIONS = ("label", "box", "contour")
SYSTEM = """Compose concise English radiographic findings using only the supplied positive facts.
Return one sentence and its fact ID per fact, covering every fact exactly once. Reorder facts as useful.
Use natural, concise wording. Preserve the supplied English name of each category. Keep the category and
image-plane location or extent exactly supported. Do not infer anatomy, negative findings, severity,
physical measurements, diagnosis, or patient side. No headings. No tools."""


class FindingSentence(StrictModel):
    text: str
    fact_ids: list[str]


class FindingsResponse(StrictModel):
    sentences: list[FindingSentence]


def formulations(fact):
    term = fact["concept"]
    plural = term.endswith("nodules")
    verb = "are" if plural else "is"
    start = term.capitalize()
    if fact["kind"] == "present":
        return [f"{start} {verb} present.", f"{start} {verb} seen.", f"There is evidence of {term}."]
    if fact["kind"] == "center":
        location = f"the {fact['thirds'][0]} third of the image"
        return [f"{start} {verb} centered in {location}.",
                f"A region of {term} is centered in {location}."]
    thirds = fact["thirds"]
    joined = " and ".join(thirds) if len(thirds) == 2 else "upper, middle, and lower"
    location = f"the {joined} thirds of the image"
    return [f"The contour for {term} spans {location}.",
            f"The outlined region of {term} extends across {location}."]


def template(facts):
    return {"sentences": [{"text": formulations(f)[0], "fact_ids": [f["id"]]} for f in facts]}


def model_input(facts):
    return [{"id": f["id"], "concept": f["concept"], "assertion": f["assertion"],
             "property": f["kind"], "image_thirds": f["thirds"]} for f in facts]


def normalize(text):
    return " ".join(text.strip().casefold().split())


def _supports(text, fact):
    """Parse a limited positive English grammar; full matching leaves modifiers unlicensed."""
    if text in {normalize(s) for s in formulations(fact)}:
        return True
    phrase = re.escape(fact["concept"])
    entity = rf"(?:(?:a|an|the) )?{phrase}"
    seen = r"(?:(?:is|are) (?:present|noted|seen|visible|identified|observed|demonstrated))"
    if fact["kind"] == "present":
        forms = (entity, rf"{entity} {seen}", rf"there (?:is|are) {entity}",
                 rf"(?:there is evidence of|findings include) {entity}")
    elif fact["kind"] == "center":
        zone = fact["thirds"][0]
        where = rf"(?:the )?{zone} third of (?:the|this) (?:image|radiograph)"
        forms = (rf"{entity} (?:is|are) cent(?:er|re)ed (?:in|within) {where}",
                 rf"the (?:box|bounding box|region) (?:for|of) {entity} is cent(?:er|re)ed (?:in|within) {where}")
    else:
        thirds = fact["thirds"]
        zones = (" and ".join(thirds) if len(thirds) == 2 else "upper,? middle,? and lower")
        forms = (rf"(?:the )?(?:{phrase} contour|contour (?:for|of) {entity}) "
                 rf"(?:spans|extends (?:across|through)) (?:the )?{zones} thirds of the (?:image|radiograph)",)
    return any(re.fullmatch(form, text.removesuffix(".")) for form in forms)


def assess(response, facts):
    """Conservative audit. Unrecognized wording stays outside the accepted set."""
    allowed = {f["id"]: f for f in facts}
    seen, texts = set(), []
    counts = {"unsupported_sentences": 0, "mismatched_binding": 0, "negation_flags": 0,
              "position_flags": 0, "unit_flags": 0, "duplicate_facts": 0}
    for sentence in FindingsResponse.model_validate(response, strict=True).sentences:
        text = normalize(sentence.text)
        texts.append(text)
        ids = sentence.fact_ids
        if len(ids) != 1 or ids[0] not in allowed:
            counts["mismatched_binding"] += 1
        if len(ids) == 1 and ids[0] in allowed and _supports(text, allowed[ids[0]]):
            counts["duplicate_facts"] += ids[0] in seen
            seen.add(ids[0])
        else:
            counts["unsupported_sentences"] += 1
            counts["negation_flags"] += bool(re.search(r"\b(no|not|absent|without|negative)\b", text))
            counts["position_flags"] += bool(re.search(r"\b(left|right|upper|middle|lower|lobe|basal|apical)\b", text))
            counts["unit_flags"] += bool(re.search(r"\b(?:mm|cm|ml)\b|\d", text))
    missing = sorted(set(allowed) - seen)
    return {**counts, "missing_fact_ids": missing, "required_facts": len(allowed),
            "covered_facts": len(seen), "repeated_sentences": len(texts)-len(set(texts)),
            "accepted": bool(allowed) and not missing and not any(counts.values())}

