"""Opt-in source entity/property separation; never a medical truth assertion.

All source assertions survive in the receipt. A narrow, quoted ancillary link
may change only which assertions the entity gate evaluates, and that projection
is explicit. Unrecognized or mixed statements remain blocking.
"""
from __future__ import annotations

import re

VERSION = "source-bone-centered-cohort-5"
SEMANTICS = "entity-attributes-1"
PROMPT_VERSION = "source-bone-centered-entity-attributes-extractor-1"


PROMPT_SUFFIX = """
V5 ENTITY AND ANCILLARY PROPERTY CONTRACT:
Retain EVERY material assertion, including all negated, qualified, competing, earlier and other-target
assertions. Do not delete or recategorize a conflict to obtain admission. Distinguish a source's definite
disease ENTITY from a separate uncertain grade, primary origin, histologic subtype or biological behavior.
An ancillary property NEVER establishes an entity, supplies a missing specimen relation or upgrades origin.

SOURCE METHOD GOVERNS ROLE AND BASIS, independently of confidence wording. An imaging sentence saying
'confirming the diagnosis' is still an imaging_suspicion assertion with imaging_only basis; it may retain
asserted status as the source's imaging conclusion. It is NOT an author_final_diagnosis or an integrated
clinical/pathology conclusion merely because it says confirming. Preserve a separately reported target
pathology result and every real competing final assertion. Conversely, pathology phrased only as 'consistent
with' remains qualified; do not invent an asserted parent to gain a property exemption.

entity_groups explicitly name each literal disease entity and list its entity_assertion_ids. Use the same
literal entity name in those assertions; do not merge different diseases under a generic word such as tumor.
Keep competing diagnoses in separate groups, including negated and qualified final entities. Mere narrative
order does not resolve them. Existing source-explicit supersession rules still apply. Every current-target
or unknown-target final/pathology assertion must belong to an entity group OR an explicit ancillary link.

For an ancillary property retain its original assertion in assertions and lesion.assertion_ids. Its
diagnosis_mention_raw must contain ONLY the literal property value and optional property descriptor words
(for example 'WHO grade II', 'primary bone origin', or 'epithelioid histologic subtype'), NEVER a disease
entity or a mixed diagnosis/property conclusion. Keep its actual assertion_status, source evidence,
certainty wording, target_scope, basis and specimen_relation. Do not infer neoplastic status from a grade.
entity_attribute_links identifies that retained attribute_assertion_id, its entity_id and an independently
asserted, neoplastic, current-target entity_assertion_id. Both assertions need independently sufficient
case-body target and specimen evidence. Uncertain or negated entities cannot be rescued by a property.

Each link needs exact case-body relation_evidence explicitly containing BOTH the same entity's literal name
and the literal value_raw. It must overlap the attribute evidence at that same locator and keep its complete
qualification. A reference to another lesion or a mixed competing diagnosis is not a property relation.
Use whole relevant property sentences. Grade values are explicit grades/differentiation; primary_origin
values are literally primary/bone/osseous origin; biological_behavior values are literal benign/malignant/
locally aggressive classifications. A histologic_subtype link needs an explicit positive subtype/variant
relation to the named parent; a statement that one disease is NOT a subtype is a competing-entity issue.
Do not use an arbitrary medical diagnosis as a grade. Ambiguous mixed entity/attribute wording remains
unresolved rather than being exempted. Unsupported links stay in the audit and block admission.

Primary origin is not required by this observation cohort, but an origin property never supplies or changes
lesion.bone_relation: qualified/unknown bone relation still fails; independently quoted bone-centered location
is mandatory. Explicit soft-tissue origin, secondary bone metastasis, unknown specimens, final entity
conflicts, unbound panels and all critical unresolved_issues remain blocking. Do not move those into a
property or a scope note. Properties are reference-only and cannot become image answer labels.
"""

RULES = {"version": VERSION, "semantics": SEMANTICS,
    "assertions": "all original assertions and exact source spans retained",
    "parent": "independently complete asserted neoplastic current-target final entity",
    "attribute": "independently scoped pure property with exact parent/value relation",
    "projection": "only validated ancillary assertions excluded from entity gate; explicit full audit",
    "mixed_statements": "anchored grammatical property scope; entity-negating/qualifying or ambiguous statements block",
    "method_role": "imaging confidence words never establish an integrated final diagnosis",
    "entities": "distinct active entity groups conflict on the same lesion",
    "origin": "no property upgrades the independently required lesion bone relation",
    "images": "reuse unchanged v4 whole-figure and supported-subset gates",
    "clinical_truth_validated": False}

_FINAL = {"pathology_result", "author_final_diagnosis"}
_DESCRIPTORS = set("the a an who grade grading histologic histological subtype variant differentiation primary bone osseous origin biological behavior behaviour classification uncertain unknown indeterminate possible suspected favored favoured benign malignant locally aggressive".split())
_OUTSIDE = re.compile(r"\b(?:metasta\w*|extraosseous|extraskeletal)\b|\bsoft[ -]tissue\b[^.!?]{0,45}\borigin\b|\bsecondary\b[^.!?]{0,40}\bbone\b", re.I)
_OTHER = re.compile(r"\b(?:another|other|different|separate|second|third)\s+(?:target|lesion|tumou?r|neoplasm|specimen)\b", re.I)


def _normal(text):
    return " ".join(re.sub(r"[-–—]", " ", text).casefold().split())


def _literal(text, phrase):
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.I))


def _value_allowed(kind, value):
    value = _normal(value)
    if kind == "grade":
        return bool(re.fullmatch(r"(?:who )?grade(?: ?(?:i{1,3}|iv|[1-4]))?|(?:low|intermediate|high) grade|(?:well|moderately|poorly) differentiated", value))
    if kind == "primary_origin":
        return value in {"primary origin", "bone origin", "osseous origin", "primary bone origin", "primary osseous origin"}
    if kind == "biological_behavior":
        return value in {"benign", "malignant", "malignancy", "locally aggressive", "intermediate", "biological behavior", "biological behaviour"}
    return bool(re.fullmatch(r"[a-z][a-z -]{0,79}", value))


def _pure_mention(mention, value):
    if not _literal(mention, value):
        return False
    remaining = re.sub(re.escape(value), " ", mention, flags=re.I)
    return set(re.findall(r"[A-Za-z]+", remaining.casefold())) <= _DESCRIPTORS


def _pure_statement(text, entity, value, kind, status):
    if _OUTSIDE.search(text) or _OTHER.search(text):
        return False
    if re.search(r"\b(?:but|and|whereas|however|yet)\s+(?:it|the\s+(?:target|lesion|tumou?r|neoplasm))\s+(?:(?:was|were|is|are|remained|remains|may be|might be|could be)\s+(?:(?:explicitly|definitely|very|highly|strongly|clinically|yet)\s+)*(?:ruled out|excluded|not (?:yet\s+)?confirmed|suspected|suggestive|possible|uncertain|unconfirmed|undetermined|favou?red|probable|probably|likely|presumed|equivocal|indeterminate)|cannot be (?:excluded|ruled out))\b", text, re.I):
        return False
    # Pure entity negation is never a grade-negation exemption. Restrict the
    # context to the clause adjoining the literal parent, retaining uncertainty.
    if re.search(r"\b(?:not|no|without|ruled out|excluded)\s+(?:a |an |the |evidence of |diagnosis of )*" + re.escape(entity) + r"\b", text, re.I):
        return False
    _clause_mod = re.compile(
        r"\b(?:insufficient|not|no|ruled out|excluded|suspected|suggestive|possible|uncertain|"
        r"unconfirmed|undetermined|favou?red|probable|probably|likely|presumed|equivocal|"
        r"indeterminate|cannot be (?:excluded|ruled out)|may be|might be|could be)\b",
        re.I,
    )
    _trailing_mod = re.compile(
        r"^(?:(?:and|but|whereas|however|yet|although|which|it)\s+)*"
        r"\(?\s*"
        r"(?:(?:it|also|still|then|remains?|remained|is|are|was|were|be|being|may|might|could)\s+)*"
        r"(?:(?:not\s+)?(?:explicitly|definitely|very|highly|strongly|clinically)\s+)*"
        r"(?:not\s+(?:yet\s+)?(?:be\s+)?(?:confirmed|present|identified|diagnosed|supported|found|detected)\b|"
        r"(?:not\s+)?(?:ruled out|excluded|suspected|suggestive|possible|uncertain|unconfirmed|"
        r"undetermined|favou?red|probable|probably|likely|presumed|equivocal|indeterminate|"
        r"cannot be (?:excluded|ruled out)|may be|might be|could be)\b)",
        re.I,
    )
    entity_re, value_re = re.escape(entity), re.escape(value)
    property_positions = {m.start("entity") for m in re.finditer(value_re + r"\s+(?:(?:histologic(?:al)?\s+)?(?:subtype|variant|classification)\s+)?(?:of|in)\s+(?:(?:the|this)\s+)?(?P<entity>" + entity_re + ")", text, re.I)}
    property_first = bool(property_positions)
    for match in re.finditer(entity_re, text, re.I):
        if match.start() not in property_positions:
            before = re.split(r"[.!?;]", text[:match.start()])[-1]
            if _clause_mod.search(before):
                return False
        tail = re.sub(r"^\s*,\s*" + value_re + r"\s*,\s*", " ", text[match.end():], flags=re.I)
        clause = re.split(r"[,;.!?]|\b(?:and|but|whereas)\b", tail, maxsplit=1, flags=re.I)[0]
        # In 'the grade of ENTITY was uncertain' the grammatical subject is
        # the property. In 'ENTITY was suspected, and its grade ...' it is the
        # entity: a later grade clause cannot erase that qualification.
        if match.start() not in property_positions and re.search(r"\b(?:ruled out|excluded|not (?:confirmed|present|identified|diagnosed|supported|found|detected)|suspected|suggestive|possible|uncertain|unconfirmed|undetermined|favou?red|probable|probably|likely|presumed|equivocal|indeterminate|cannot be (?:excluded|ruled out)|may be|might be|could be)\b", clause, re.I):
            return False
    if kind in {"primary_origin", "histologic_subtype"} and status == "negated":
        return False
    if kind == "histologic_subtype" and not re.search(r"\b(?:subtype|variant|differentiation)\b", text, re.I):
        return False
    if re.search(r"\bnot\s+(?:(?:a|an)\s+)?(?:histologic(?:al)?\s+)?(?:subtype|variant)\s+of\b", text, re.I):
        return False
    # Recognize bounded grammatical property constructions, not an open-ended
    # dictionary of clinical words. Unrecognized full diagnostic conclusions
    # remain blocking even when they contain a grade token somewhere.
    if property_first:
        return True
    if not _literal(text, entity):
        return bool(re.search(r"(?:^|[,;.!?]|\b(?:and|but)\b)\s*(?:the\s+)?" + value_re + r"\b", text, re.I))
    # The property is explicitly possessed by the named entity, or follows its
    # independently affirmative clause as a new property-subject clause.
    its_matches = list(re.finditer(entity_re + r"(?P<between>[^.;!?]{0,120})\b(?:its|whose)\b[^.;!?]{0,35}" + value_re, text, re.I))
    if its_matches:
        for match in its_matches:
            before = re.split(r"[.!?;]", text[:match.start()])[-1]
            if _clause_mod.search(before) or _clause_mod.search(match.group("between")):
                return False
        return True
    if re.search(entity_re + r"(?:'s|’s)\s+[^.;!?]{0,35}" + value_re, text, re.I):
        return True
    if re.search(entity_re + r"[^,;.!?]{0,80}\b(?:confirmed|present|established|diagnosed)\b[^;.!?]{0,20}(?:,\s*(?:and\s+)?|\band\s+)" + value_re, text, re.I):
        return True
    # An explicit appositive is supported only without a preceding tentative or
    # negative diagnostic conclusion about that entity or a trailing modifier clause.
    appositive_matches = list(re.finditer(entity_re + r"\s*,\s*" + value_re + r"\s*(?:,|[.!?]|$)", text, re.I))
    if appositive_matches:
        for match in appositive_matches:
            before = re.split(r"[.!?;]", text[:match.start()])[-1]
            if _clause_mod.search(before):
                return False
            if match.group(0).rstrip().endswith(","):
                after = re.split(r"[;.!?]", text[match.end():], maxsplit=1)[0].strip()
                if after and _trailing_mod.search(after):
                    return False
        return True
    return False


def _scope_complete(a, literal):
    if (a.target_scope != "current_target" or not literal["evidence"] or not literal["lesion_scope_evidence"]
            or not literal["certainty_wording_evidence"] or a.neoplastic_status == "non_neoplastic"):
        return False
    if a.basis in {"biopsy", "resection_pathology"}:
        return a.specimen_relation == "target_lesion" and bool(literal["specimen_scope_evidence"])
    return a.basis == "integrated_author_diagnosis" and a.specimen_relation in {"target_lesion", "not_applicable"}


def _analyze(semantic, source, units, xml_sha):
    from . import case_cohort as base
    assertions = {a.id: a for a in semantic.assertions}
    literals = {a["id"]: a for a in source["assertions"]}
    groups, membership = {}, {}
    for group in semantic.entity_groups:
        if group.entity_id in groups or len(set(group.entity_assertion_ids)) != len(group.entity_assertion_ids):
            raise ValueError("cohort_entity_group_duplicate")
        for identifier in group.entity_assertion_ids:
            if identifier not in assertions or identifier in membership:
                raise ValueError("cohort_entity_group_assertion_invalid")
            if _normal(assertions[identifier].diagnosis_mention_raw) != _normal(group.entity_mention_raw):
                raise ValueError("cohort_entity_group_literal_mismatch")
            membership[identifier] = group.entity_id
        groups[group.entity_id] = group
    source["entity_groups"] = [g.model_dump(mode="json") for g in semantic.entity_groups]
    source["entity_attribute_links"] = []
    terms = {a["assertion_id"] for a in source["terminology_links"] if a["definition_evidence"]}
    incomplete = {a["assertion_id"] for a in source["terminology_links"] if not a["definition_evidence"]}
    terms -= incomplete
    seen, decisions, permitted = set(), [], set()
    for link in semantic.entity_attribute_links:
        identifier, parent = link.attribute_assertion_id, link.entity_assertion_id
        if identifier in seen:
            raise ValueError("cohort_duplicate_entity_attribute_link")
        seen.add(identifier)
        resolved = base._resolve(link.relation_evidence, units, xml_sha, {"case_body"})
        source["entity_attribute_links"].append({**link.model_dump(mode="json"), "relation_evidence": resolved})
        reasons = []
        group = groups.get(link.entity_id)
        if identifier not in assertions or parent not in assertions or group is None:
            reasons.append("unknown_entity_attribute_reference")
        elif identifier == parent or identifier in membership or parent not in group.entity_assertion_ids:
            reasons.append("attribute_is_entity_or_parent_not_group_member")
        else:
            a, p = assertions[identifier], assertions[parent]
            literal = literals[identifier]
            if p.neoplastic_status != "neoplastic" or not base._complete_final(p, literals[parent], terms, incomplete):
                reasons.append("attribute_parent_entity_not_independently_definite")
            if not _scope_complete(a, literal):
                reasons.append("attribute_target_or_specimen_unresolved")
            if not any(identifier in lesion.assertion_ids and parent in lesion.assertion_ids for lesion in semantic.lesions):
                reasons.append("attribute_parent_not_same_lesion")
            if any(identifier in {edge.earlier_assertion_id, edge.later_assertion_id} for edge in semantic.supersessions):
                reasons.append("attribute_cannot_replace_entity_assertion")
            if not _value_allowed(link.attribute_kind, link.value_raw) or not _pure_mention(a.diagnosis_mention_raw, link.value_raw):
                reasons.append("attribute_value_is_not_pure_property")
            if not literal["evidence"] or not all(_literal(s["quote"], link.value_raw) for s in literal["evidence"]):
                reasons.append("attribute_value_not_in_own_evidence")
            if (not resolved or not all(_literal(s["quote"], group.entity_mention_raw) and _literal(s["quote"], link.value_raw)
                    and any(s["locator"] == q["locator"] and s["start"] <= q["start"] and q["end"] <= s["end"]
                            for q in literal["evidence"]) for s in resolved)):
                reasons.append("attribute_relation_not_exact_parent_and_value")
            if not all(_pure_statement(s["quote"], group.entity_mention_raw, link.value_raw, link.attribute_kind, a.assertion_status)
                       for s in [*literal["evidence"], *resolved]):
                reasons.append("attribute_statement_mixed_or_unsupported")
        accepted = not reasons
        if accepted:
            permitted.add(identifier)
        decisions.append({"attribute_assertion_id": identifier, "entity_id": link.entity_id,
            "entity_assertion_id": parent, "attribute_kind": link.attribute_kind,
            "status": "ancillary_supported" if accepted else "blocking", "reason_codes": sorted(set(reasons))})
    ungrouped = [a.id for a in semantic.assertions if a.role in _FINAL and a.target_scope in {"current_target", "unknown"}
                 and a.id not in membership and a.id not in seen]
    return groups, membership, permitted, decisions, ungrouped


def build_receipt(record, xml_bytes, policy, extraction, model_provenance):
    from . import case_cohort as base
    public = base.cohort_extraction_input(record, xml_bytes, policy, version=VERSION)
    units = {u["locator"]: u for u in public["text_units"]}
    semantic = None if extraction is None else base.CohortExtractionV5.model_validate(
        extraction.model_dump(mode="json") if hasattr(extraction, "model_dump") else extraction, strict=True)
    if semantic is None:
        source = {"assertions": [], "lesions": [], "terminology_links": [], "supersessions": [],
                  "entity_groups": [], "entity_attribute_links": []}
        decision = base._derive(None, source, record.metadata["case_linkage"], public["figure_xref_scopes"], version=base.BINDING_CASE_COHORT_VERSION)
        decision.update(attribute_decisions=[], entity_group_decisions=[], gate_projection={"all_retained_assertion_ids": [],
            "entity_gate_assertion_ids": [], "ancillary_attribute_assertion_ids": []})
    else:
        payload = semantic.model_dump(mode="json")
        legacy = base.CohortExtractionV3.model_validate({k:v for k,v in payload.items() if k not in {"entity_groups", "entity_attribute_links"}}, strict=True)
        source = base._resolved(legacy, units, public["source_xml_sha256"], len(record.images), version=base.BINDING_CASE_COHORT_VERSION)
        groups, membership, ancillary, attributes, ungrouped = _analyze(semantic, source, units, public["source_xml_sha256"])
        projected = legacy.model_dump(mode="json")
        projected["assertions"] = [a for a in projected["assertions"] if a["id"] not in ancillary]
        for lesion in projected["lesions"]:
            lesion["assertion_ids"] = [a for a in lesion["assertion_ids"] if a not in ancillary]
        projected["terminology_links"] = [r for r in projected["terminology_links"] if r["assertion_id"] not in ancillary]
        projection = base.CohortExtractionV3.model_validate(projected, strict=True)
        projected_source = base._resolved(projection, units, public["source_xml_sha256"], len(record.images), version=base.BINDING_CASE_COHORT_VERSION)
        decision = base._derive(projection, projected_source, record.metadata["case_linkage"], public["figure_xref_scopes"], version=base.BINDING_CASE_COHORT_VERSION)
        # A source-explicit replacement can resolve competing final entities;
        # it never deletes either assertion from the original semantic audit.
        literals = {a["id"]:a for a in source["assertions"]}
        assertions = {a.id:a for a in legacy.assertions}
        terms = {r["assertion_id"] for r in source["terminology_links"] if r["definition_evidence"]}
        incomplete = {r["assertion_id"] for r in source["terminology_links"] if not r["definition_evidence"]}
        replaced = {r["earlier_assertion_id"] for r in source["supersessions"] if r["resolution_evidence"]
            and base._complete_final(assertions[r["later_assertion_id"]], literals[r["later_assertion_id"]], terms-incomplete, incomplete)}
        entity_decisions = []
        for lesion, row in zip(legacy.lesions, decision["lesion_decisions"], strict=True):
            active = sorted({membership[a] for a in lesion.assertion_ids if a in membership and a not in replaced
                and assertions[a].role in _FINAL and assertions[a].target_scope in {"current_target", "unknown"}})
            reasons = []
            if len(active)>1: reasons.append("competing_disease_entities")
            if ungrouped: reasons.append("ungrouped_target_entity_assertion")
            if any(a["status"] == "blocking" for a in attributes): reasons.append("unresolved_entity_attribute_link")
            if reasons:
                row["status"]="uncertain";row["eligible_image_indices"]=[];row["supporting_assertion_ids"]=[]
                row["reason_codes"]=sorted(set(row["reason_codes"]+reasons))
            entity_decisions.append({"lesion_id":lesion.id,"active_entity_ids":active,"reason_codes":reasons})
        # Reapply overlap propagation after additional v5 blockers.
        blocked={i for r in decision["lesion_decisions"] if r["status"]!="eligible" for i in r["candidate_image_indices"]}
        changed=True
        while changed:
            changed=False
            for row in decision["lesion_decisions"]:
                if row["status"]=="eligible" and blocked.intersection(row["eligible_image_indices"]):
                    blocked.update(row["eligible_image_indices"]);row.update(status="uncertain",eligible_image_indices=[],supporting_assertion_ids=[])
                    row["reason_codes"].append("overlapping_unresolved_target_image");changed=True
        rows=decision["lesion_decisions"];eligible=sorted({i for r in rows for i in r["eligible_image_indices"]})
        bindings={b["image_index"]:b for b in record.metadata["case_linkage"]["image_bindings"]}
        decision.update(status="eligible" if eligible else "excluded" if rows and all(r["status"]=="excluded" for r in rows) else "uncertain",
            reason_codes=sorted({r for row in rows for r in row["reason_codes"]} | ({"no_target_lesion"} if not rows else set())),
            eligible_image_indices=eligible,bound_figure_ids=sorted({bindings[i]["figure_id"] for i in eligible}),
            supporting_assertion_ids=sorted({a for row in rows for a in row["supporting_assertion_ids"]}),
            unresolved_requirements=sorted({r for row in rows if row["status"]=="uncertain" for r in row["reason_codes"]}),
            attribute_decisions=attributes,entity_group_decisions=entity_decisions,
            gate_projection={"all_retained_assertion_ids":[a.id for a in legacy.assertions],
                "entity_gate_assertion_ids":[a.id for a in projection.assertions],"ancillary_attribute_assertion_ids":sorted(ancillary)})
    receipt={"version":VERSION,"policy":policy,"policy_sha256":public["policy_sha256"],
        "prompt_version":public["prompt_version"],"prompt_sha256":public["prompt_sha256"],"schema_sha256":public["schema_sha256"],
        "record_id":record.id,"source_id":record.source_id,"source_xml_sha256":public["source_xml_sha256"],
        "case_linkage_sha256":record.metadata["case_linkage"]["linkage_sha256"],"case_section_locator":public["case_section_locator"],
        "input_sha256":base._digest(public),"model_provenance":base._provenance(model_provenance),
        "extraction_method":"structured_semantic_interpretation" if semantic is not None else "not_supplied",
        "entity_attribute_semantics":SEMANTICS,"semantic_extraction":semantic.model_dump(mode="json") if semantic is not None else None,
        "source_assertions":source,"decision":decision,"exact_source_spans_verified":True,
        "semantic_truth_validated":False,"extraction_completeness_validated":False,"clinical_truth_validated":False,
        "usable_for_image_answer_support":False,"same_encounter":"not_established"}
    receipt["receipt_sha256"]=base._digest(receipt)
    return receipt


def __getattr__(name):
    if name in {"EntityGroup", "EntityAttributeLink", "CohortExtractionV5"}:
        from . import case_cohort
        return getattr(case_cohort, name)
    if name == "PROMPT":
        from .case_cohort import ENTITY_COHORT_EXTRACTOR_PROMPT
        return ENTITY_COHORT_EXTRACTOR_PROMPT
    raise AttributeError(name)
