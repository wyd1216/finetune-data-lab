"""Migration uses only synthetic local fixtures, never downloaded data."""
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location("shared_migration", Path(__file__).parents[1] / "scripts/migrate_shared_data.py")
migration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migration)


def fixture(tmp_path):
    source = tmp_path / "project/data/example"
    source.mkdir(parents=True)
    (source / "image.bin").write_bytes(b"explicitly synthetic image bytes")
    (source / "manifest.json").write_text('{"synthetic":true}\n')
    (source / "empty").mkdir()
    return source, tmp_path / "receipts"


def test_rename_preserves_bytes_and_legacy_path_and_is_idempotent(tmp_path):
    source, receipts = fixture(tmp_path)
    inode = source.stat().st_ino
    original = migration.inventory(source)
    first = migration.migrate_asset(tmp_path, "project/data/example", "datasets/example", receipts, "fixture")
    target = tmp_path / "datasets/example"
    assert source.is_symlink() and source.resolve() == target
    assert target.stat().st_ino == inode and migration.inventory(target) == original
    assert (source / "manifest.json").read_bytes() == (target / "manifest.json").read_bytes()
    assert migration.migrate_asset(tmp_path, "project/data/example", "datasets/example", receipts, "fixture") == first


def test_interrupt_between_rename_and_symlink_recovers_from_saved_inventory(tmp_path):
    source, receipts = fixture(tmp_path)
    migration.migrate_asset(tmp_path, "project/data/example", "datasets/example", receipts, "fixture")
    source.unlink()
    result = migration.migrate_asset(tmp_path, "project/data/example", "datasets/example", receipts, "fixture")
    assert result["all_file_sha256_equal"] and source.is_symlink()


def test_existing_target_is_never_overwritten(tmp_path):
    source, receipts = fixture(tmp_path)
    target = tmp_path / "datasets/example"
    target.mkdir(parents=True)
    with pytest.raises(ValueError, match="absent target"):
        migration.migrate_asset(tmp_path, "project/data/example", "datasets/example", receipts, "fixture")
    assert source.is_dir() and not source.is_symlink()


def test_changed_asset_cannot_be_mistaken_for_verified_migration(tmp_path):
    source, receipts = fixture(tmp_path)
    migration.migrate_asset(tmp_path, "project/data/example", "datasets/example", receipts, "fixture")
    (source / "image.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="inventory differs"):
        migration.migrate_asset(tmp_path, "project/data/example", "datasets/example", receipts, "fixture")
    assert not source.is_symlink() and (source / "image.bin").read_bytes() == b"changed"
