"""Version binding for portable phase checks; entirely synthetic inputs."""
import pytest

from finetune_data_lab.case_phase import (
    CASE_PHASE_VERSION, LEGACY_CASE_PHASE_VERSION, PHASE_RULES_SHA256_BY_VERSION,
    build_phase_receipt,
)
from finetune_data_lab.export import export_dataset, verify_export
from test_claim_export import claim_fixture


def phase_contract(version=CASE_PHASE_VERSION):
    return {"version": version, "rules_sha256": PHASE_RULES_SHA256_BY_VERSION[version]}


@pytest.mark.parametrize("version", [LEGACY_CASE_PHASE_VERSION, CASE_PHASE_VERSION])
def test_portable_phase_contract_matches_receipt_version(tmp_path, version):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    record.metadata["case_phase"] = build_phase_receipt(record, version=version)
    metadata["phase_contract"] = phase_contract(version)
    output = tmp_path / "package"
    export_dataset([sample], [record], output, metadata, audit_records=audit)
    assert verify_export(output)["valid"]


def test_historical_receipt_without_new_contract_remains_verifiable(tmp_path):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    record.metadata["case_phase"] = build_phase_receipt(record, version=LEGACY_CASE_PHASE_VERSION)
    export_dataset([sample], [record], tmp_path / "package", metadata, audit_records=audit)
    assert verify_export(tmp_path / "package")["valid"]


@pytest.mark.parametrize("bad", [None, [], {}, {"version": "unsupported", "rules_sha256": "0" * 64},
    {"version": CASE_PHASE_VERSION, "rules_sha256": "0" * 64},
    phase_contract() | {"extra": True}])
def test_invalid_phase_contract_is_rejected(tmp_path, bad):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    metadata["phase_contract"] = bad
    with pytest.raises(ValueError, match="phase contract"):
        export_dataset([sample], [record], tmp_path / "package", metadata, audit_records=audit)


def test_old_receipt_cannot_satisfy_declared_new_phase_contract(tmp_path):
    sample, record, metadata, audit = claim_fixture(tmp_path / "input")
    record.metadata["case_phase"] = build_phase_receipt(record, version=LEGACY_CASE_PHASE_VERSION)
    metadata["phase_contract"] = phase_contract()
    with pytest.raises(ValueError, match="declared phase contract"):
        export_dataset([sample], [record], tmp_path / "package", metadata, audit_records=audit)
