"""Synthetic checks of v3 geometry, prompt balance and control scope."""

from collections import Counter

import pytest

from finetune_data_lab.btxrd_v3 import PROMPTS, choose, focus, record, stratum


def evidence(key, *areas):
    return {"source_id": key, "image": f"{key}.png", "target_present": bool(areas),
            "source_class": "benign" if areas else "normal", "image_identity": {"sha256": "synthetic"},
            "regions": [{"box_area_fraction": a, "cell": ["lower" if i else "upper", "image-left"]}
                        for i, a in enumerate(areas)]}


def test_only_smallest_center_enters_text():
    item = evidence("a", .02, .003)
    report = record(item, 2)["report"]
    assert "lower row and image-left column" in report and "upper" not in report
    assert "benign" not in report and "[" not in report
    assert focus(item) == 1 and len(item["regions"]) == 2
    assert stratum(item) == "multi_mixed"
    assert stratum(evidence("b", .01)) == "large"
    assert stratum(evidence("b", .009, .009)) == "multi_small"
    assert focus(evidence("c", .01, .01)) == 0


def test_unsupported_absence_rejected():
    normal = evidence("control")
    assert "No target bone tumor" in record(normal, 0)["report"]
    for update in ({"target_present": True}, {"source_class": "unknown"}):
        with pytest.raises(ValueError):
            record(normal | update, 0)


def test_paired_selection_is_balanced_and_reproducible():
    pool = {}
    for tag, n, sizes in (("p", 127, [.002]), ("q", 129, [.02]), ("c", 256, []),
                          ("a", 160, [.004]), ("b", 33, [.004, .005]), ("d", 40, [.004, .08])):
        for i in range(n):
            k = f"{tag}{i}"
            pool[k] = evidence(k, *sizes)
    sample = [{"id": k} for k in list(pool)[:512]]
    views, prompts = choose(pool, sample)
    assert (views, prompts) == choose(pool, sample)
    old, new = views["v3_same"], views["v3"]
    assert old[256:] == new[256:]
    assert sum(i != j for i, j in zip(old, new, strict=True)) == 112
    assert [prompts[i] for i in old] == [prompts[i] for i in new]
    assert len(set(PROMPTS)) == 16
    for group in (old, new):
        counts = Counter((prompts[i], pool[i]["target_present"]) for i in group)
        assert len(counts) == 32 and set(counts.values()) == {16}
    assert sum(stratum(pool[i]) in ("small", "multi_small") for i in new) == 176
