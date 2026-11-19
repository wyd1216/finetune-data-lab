"""Clearly synthetic, offline integration exercise; not model validation."""
from pathlib import Path

from PIL import Image, ImageDraw

from .models import EvidenceRecord, Generation, ImageRef, Judgment, QA, TaskSpec
from .quality import inspect_image


class FixtureRunner:
    def __init__(self):
        self.calls = 0

    @property
    def stats(self):
        return {"backend": "fixture", "model_calls": 0, "fixture_calls": self.calls}

    def structured(self, role, system, user, schema, images=None):
        self.calls += 1
        if schema is TaskSpec:
            return TaskSpec(description="Synthetic offline fixture", modality="synthetic test image",
                            target_count=1, queries=["synthetic fixture"])
        if schema is Generation:
            return Generation(relevant=True, pairs=[QA(
                question="What color is the square in the synthetic image?",
                answer="The square is blue.",
                evidence_quote="The synthetic fixture contains one blue square.",
                labels=["synthetic-fixture", "color"])])
        if schema is Judgment:
            return Judgment(evidence_supported=True, visually_answerable=bool(images),
                            answer_consistent=True, task_relevant=True, question_quality=5,
                            reason="Fixed synthetic fixture response; no actual model was called.")
        raise ValueError("Unsupported fixture schema")

    def close(self):
        pass


def collect_fixture(task, settings, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "synthetic-blue-square.png"
    image = Image.new("RGB", (128, 128), "white")
    ImageDraw.Draw(image).rectangle((32, 32, 96, 96), fill="blue")
    image.save(path)
    info = inspect_image(path)
    return [EvidenceRecord(
        id="fixture-square", source="synthetic-fixture", source_id="synthetic-fixture",
        url="urn:synthetic-fixture", license="cc0-1.0",
        evidence="The synthetic fixture contains one blue square.",
        images=[ImageRef(path=str(path), sha256=info["sha256"])],
        group_id="synthetic-fixture", split="train",
        metadata={"synthetic": True, "not_medical_data": True})], []
