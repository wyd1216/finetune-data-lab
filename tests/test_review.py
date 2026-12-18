"""Repository-only review examples, evidence checks and book safeguards."""

import hashlib
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from urllib.parse import unquote, urlsplit

import pytest
import yaml

from finetune_data_lab.cli import main


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def documented_output(chapter):
    text = (DOCS / chapter).read_text()
    return json.loads(re.search(r"```json\n(.*?)\n```", text, re.S).group(1))


def test_demo_matches_quickstart(tmp_path, capsys):
    run = tmp_path / "demo"
    assert main(["demo", "--run-dir", str(run)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["model_usage"]["model_calls"] == 0
    assert main(["verify", str(run / "dataset")]) == 0
    assert json.loads(capsys.readouterr().out) == documented_output("quickstart.qmd")
    trl = json.loads((run / "dataset/trl/train.jsonl").read_text())
    factory = json.loads((run / "dataset/llamafactory/train.jsonl").read_text())
    assert trl["images"] == factory["images"]
    question = trl["prompt"][0]["content"][1]["text"]
    answer = trl["completion"][0]["content"][0]["text"]
    assert factory["conversations"][0]["value"] == "<image>" + question
    assert factory["conversations"][1]["value"] == answer
    assert f"> {question}\n>\n> {answer}" in (DOCS / "quickstart.qmd").read_text()


def test_annotation_output_matches_book():
    examples = runpy.run_path(str(ROOT / "scripts/review_examples.py"))["examples"]
    assert examples() == documented_output("rrg-datasets.qmd")


def test_review_summary_matches_results():
    checks = runpy.run_path(str(ROOT / "scripts/check_review_evidence.py"))
    packages = json.loads(checks["SNAPSHOT"].read_text())["packages"]
    checks["check_counts"](packages)
    results = (DOCS / "results.qmd").read_text()
    for version, row in packages.items():
        counts = " | ".join(str(row["splits"][key]) for key in ("train", "validation", "test"))
        assert f"| `{version}` | {counts} | `{row['status']}`" in results
        if "preprocessing" in row:
            for name in ("trl", "llamafactory"):
                worker = row["preprocessing"][name]
                fields = ("samples", "batch_size", "batch_count", "supervised_tokens")
                values = " | ".join(str(worker[key]) for key in fields)
                assert f"| {version[-2:]} | {values} |" in results
    packages[checks["DEV"]]["splits"]["train"] = 1
    with pytest.raises(ValueError, match="Development split"):
        checks["check_counts"](packages)


@pytest.mark.parametrize(("field", "value"), [
    ("V2.manifest_sha256", ""),
    ("V2.medical_validation", None),
    ("V2.preprocessing.training_started", None),
    ("V2.preprocessing.trl.no_truncation", "false"),
    ("V3.parent_manifest_sha256", "0" * 64),
    ("V3.preprocessing.llamafactory.batch_count", 359),
    ("V3.preprocessing.trl.shard_samples", [2868]),
    ("V3.full.regions", 901),
    ("DEV.splits.train", False),
])
def test_inconsistent_review_evidence_is_rejected(field, value):
    checks = runpy.run_path(str(ROOT / "scripts/check_review_evidence.py"))
    packages = json.loads(checks["SNAPSHOT"].read_text())["packages"]
    version, *path, key = field.split(".")
    row = packages[checks[version]]
    for part in path:
        row = row[part]
    row[key] = value
    with pytest.raises(ValueError):
        checks["check_counts"](packages)


def test_counts_must_be_valid_even_when_totals_balance():
    checks = runpy.run_path(str(ROOT / "scripts/check_review_evidence.py"))
    packages = json.loads(checks["SNAPSHOT"].read_text())["packages"]
    dev = packages[checks["DEV"]]
    dev["source_images"]["unreported"] = 1
    dev["splits"]["validation"] += 1
    with pytest.raises(ValueError, match="Development sources"):
        checks["check_counts"](packages)
    packages = json.loads(checks["SNAPSHOT"].read_text())["packages"]
    packages[checks["V2"]]["excluded"].update(polygon_repeated_vertex=-1, unmatched_shape_counts=10)
    with pytest.raises(ValueError, match="Invalid v2 count"):
        checks["check_counts"](packages)


def test_local_evidence_requires_bound_summary_and_report(tmp_path):
    checks = runpy.run_path(str(ROOT / "scripts/check_review_evidence.py"))
    summary = tmp_path / "summary.json"
    summary.write_text('{"samples":1}')
    digest = hashlib.sha256(summary.read_bytes()).hexdigest()
    manifest = {"version": checks["DEV"], "files": {"summary.json": digest}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    summary.write_text('{"samples":2}')
    with pytest.raises(ValueError, match="Summary differs"):
        checks["package_counts"](tmp_path)
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"package_manifest_sha256": digest}))
    with pytest.raises(ValueError, match="different package"):
        checks["preprocessing"](report, "0" * 64)


def test_ci_uses_readme_commands():
    steps = yaml.safe_load((ROOT / ".github/workflows/tests.yml").read_text())["jobs"]["review"]["steps"]
    commands = next(s["run"] for s in steps if "finetune-data demo" in s.get("run", ""))
    for source in (ROOT / "README.md", DOCS / "quickstart.qmd"):
        assert f"```sh\n{commands}```" in source.read_text()


def test_private_preview_requires_explicit_opt_in(tmp_path, monkeypatch):
    project = tmp_path / "project"
    script = project / "docs/_assets/render_rrg_examples.py"
    script.parent.mkdir(parents=True)
    script.write_bytes((DOCS / "_assets" / script.name).read_bytes())
    monkeypatch.setenv("RRG_DOCS_NIFTI_PYTHON", sys.executable)
    for args in ([], ["--sagittal", "source", "output"]):
        result = subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)
        assert result.returncode != 0 and "--local" in result.stderr
    assert not (project / "runs").exists()
    for _ in range(2):
        subprocess.run([sys.executable, str(script), "--local"], check=True)
    previews = list((project / "runs").glob("private-rrg-preview-*/preview.md"))
    assert len(previews) == 2
    assert all(p.parent.stat().st_mode & 0o077 == 0 for p in previews)
    assert not (project / "docs/_rrg_examples.md").exists()
    assert not (script.parent / "rrg-samples").exists()


def test_git_document_links_do_not_depend_on_workspace():
    sources = [*ROOT.glob("*.md"), *ROOT.glob(".agents/skills/*/SKILL.md"),
               *DOCS.glob("*.qmd"), *DOCS.glob("archive/*/*.md")]
    for source in sources:
        for link in re.findall(r"\]\(([^)\n]+)\)", source.read_text()):
            url = urlsplit(link)
            if url.scheme or url.netloc or not url.path:
                continue
            dest = (source.parent / unquote(url.path)).resolve()
            assert dest.is_relative_to(ROOT) and not dest.is_relative_to(ROOT / "runs"), (source, link)
            assert dest.exists(), (source, link)


def test_book_rejects_missing_anchors_workspace_links_and_private_files(tmp_path):
    check = runpy.run_path(str(DOCS / "_assets/check_book.py"))["check_book"]
    book = tmp_path / "book"
    book.mkdir()
    (book / "references.html").write_text('<h1 id="archive">Archive</h1>')
    (book / "review.html").write_text('<a href="references.html#archive">ok</a>')
    index = book / "index.html"
    index.write_text('<a href="https://example.org/">external</a>')
    check(book)
    index.write_text('<a href="references.html#missing">broken</a>')
    with pytest.raises(ValueError, match="missing anchor"):
        check(book)
    (tmp_path / "outside.html").touch()
    index.write_text('<a href="../outside.html">private</a>')
    with pytest.raises(ValueError, match="invalid local link"):
        check(book)
    index.write_text('<a href="file://localhost/private.html">local file</a>')
    with pytest.raises(ValueError, match="invalid local link"):
        check(book)
    index.write_text("")
    alias = book / "alias.html"
    alias.symlink_to(tmp_path / "outside.html")
    with pytest.raises(ValueError, match="Symlink in book"):
        check(book)
    alias.unlink()
    (book / "_rrg_examples.md").touch()
    with pytest.raises(ValueError, match="Private preview"):
        check(book)
