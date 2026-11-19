"""Pipeline and portable-package binding for synthetic paged collection."""
import copy

import pytest

from finetune_data_lab.demo import FixtureRunner
from finetune_data_lab.export import _validate_collection_receipt, export_dataset, verify_export
from finetune_data_lab.pipeline import build
from finetune_data_lab.quality import normalize_records, group_and_split
from finetune_data_lab.storage import digest, write_json
from test_collection_state import settings, collect, Service, receipt


@pytest.mark.parametrize("fake_receipt", [False, True])
def test_collected_checkpoint_cannot_bypass_missing_paged_state(tmp_path, fake_receipt):
    write_json(tmp_path / "collected.json", {"records": [], "sha256": digest([])})
    if fake_receipt:
        write_json(tmp_path / "sources/collection_receipt.json",
                   {"stop_reason": "unverified_stop_reason", "receipt_sha256": "fake"})
    with pytest.raises(ValueError, match="(?i)(paged|collection)"):
        build("Synthetic source resume", settings(), tmp_path,
              runner=FixtureRunner(), validation_mode="fixture")
    assert not (tmp_path / "dataset").exists()


def test_portable_receipt_allows_filtered_subset_but_binds_source_identity(tmp_path):
    rows, _ = collect(tmp_path / "sources", settings(), Service(["1", "2"]))
    metadata = {"collection_receipt": receipt(tmp_path / "sources"),
                "pipeline_metrics": {"raw_records": 2}, "target_count": 1}
    records, _ = normalize_records(rows[:1], "builtin")
    records = group_and_split(records, ratios=(1., 0., 0.))
    _validate_collection_receipt(records, metadata)
    export_dataset([], records, tmp_path / "package", metadata)
    assert verify_export(tmp_path / "package")["valid"]
    wrong = records[0].model_copy(deep=True)
    wrong.source_id = "different-source"
    with pytest.raises(ValueError, match="identity"):
        _validate_collection_receipt([wrong], metadata)
    bad = copy.deepcopy(metadata)
    bad["pipeline_metrics"]["raw_records"] = 3
    with pytest.raises(ValueError, match="count"):
        _validate_collection_receipt(records, bad)
    bad = copy.deepcopy(metadata)
    bad["collection_receipt"]["stop_reason"] = "fake"
    with pytest.raises(ValueError, match="checksum"):
        _validate_collection_receipt(records, bad)
