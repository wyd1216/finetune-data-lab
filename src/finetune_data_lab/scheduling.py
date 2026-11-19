"""Deterministic evidence ordering for source diversity under bounded inference."""
from collections import defaultdict, deque

from .models import EvidenceRecord


SCHEDULING_VERSION = "source-group-round-robin-v1"


def round_robin_source_groups(records: list[EvidenceRecord]) -> list[EvidenceRecord]:
    """Interleave sources and their already assigned isolation groups.

    One source contributes one record per outer round, and advances to its next
    group when visited again. A large single group therefore cannot push other
    sources or groups behind all its records. Source/group keys and per-group
    evidence IDs are sorted for repeatability independent of collection order.
    This only reorders existing records: identity, evidence and splits stay intact.
    """
    grouped: dict[str, dict[str, list[EvidenceRecord]]] = defaultdict(lambda: defaultdict(list))
    for record in sorted(records, key=lambda item: item.id):
        group = record.metadata.get("split_group") or record.group_id
        grouped[record.source][group].append(record)
    sources = deque(
        deque(deque(groups[key]) for key in sorted(groups))
        for _, groups in sorted(grouped.items())
    )
    ordered = []
    while sources:
        groups = sources.popleft()
        group = groups.popleft()
        ordered.append(group.popleft())
        if group:
            groups.append(group)
        if groups:
            sources.append(groups)
    return ordered
