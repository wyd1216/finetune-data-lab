"""Validated contracts shared by the pipeline and its adapters."""
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaskSpec(StrictModel):
    description: str = Field(min_length=1)
    domain: str = "medical"
    population: Literal["human", "animal", "unspecified"] = "human"
    modality: str = "chest radiograph"
    disease: str = ""
    language: str = "English"
    target_count: int = Field(default=100, ge=1, le=100000)
    queries: list[str] = Field(min_length=1, max_length=8,
        description="Short biomedical subject search phrases, not prose or file-format requirements")
    search_topics: list[Annotated[str, Field(min_length=2, max_length=100,
        pattern=r'^[^\[\]"\r\n\\]+$')]] = Field(default_factory=list, max_length=8,
        description="Distinct literal English disease/topic names for title search; no search syntax, URLs or article IDs")
    include_terms: list[str] = Field(default_factory=list,
        description="Literal phrases ALL required in EACH source caption. Empty unless explicitly demanded by user.")
    exclude_terms: list[str] = Field(default_factory=list,
        description="Literal phrases forbidden in source captions. Empty unless explicitly demanded by user.")


class ImageRef(StrictModel):
    path: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class EvidenceRecord(StrictModel):
    id: str
    source: str
    source_id: str
    url: str
    license: str
    evidence: str = Field(min_length=1)
    images: list[ImageRef] = Field(min_length=1)
    group_id: str
    patient_id: str | None = None
    split: Literal["train", "validation", "test"] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QA(StrictModel):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)
    labels: list[str] = Field(min_length=1, description="AI-generated task/topic tags only; not verified medical supervision labels")


class Generation(StrictModel):
    relevant: bool
    pairs: list[QA] = Field(default_factory=list, max_length=4)


class Judgment(StrictModel):
    evidence_supported: bool
    visually_answerable: bool
    answer_consistent: bool
    task_relevant: bool
    question_quality: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1)

    @property
    def accepted(self) -> bool:
        return (self.evidence_supported and self.visually_answerable and
                self.answer_consistent and self.task_relevant and self.question_quality >= 4)


class AcceptedSample(StrictModel):
    id: str
    evidence_id: str
    split: Literal["train", "validation", "test"]
    images: list[ImageRef]
    qa: QA
    judgment: Judgment


class SourceQuestion(StrictModel):
    """A fixed-template target; it is not an AI-generated QA or medical judgment."""
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class SourceSupervision(StrictModel):
    kind: Literal["source_label_mapping"] = "source_label_mapping"
    recipe_id: str = Field(min_length=1)
    recipe_version: str = Field(min_length=1)
    selected_source_fields: dict[str, str]
    target_code: str = Field(min_length=1)
    original_labels_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    recipe_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class SourceSupervisedSample(StrictModel):
    """Supervision derived from existing reference labels without model evaluation."""
    id: str
    evidence_id: str
    split: Literal["train", "validation", "test"]
    images: list[ImageRef] = Field(min_length=1)
    qa: SourceQuestion
    supervision: SourceSupervision


class ModelEndpoint(StrictModel):
    base_url: str
    model: str
    api_key_env: str = "DATA_API_KEY"
    input_usd_per_million: float = Field(ge=0)
    output_usd_per_million: float = Field(ge=0)
    max_output_tokens: int = Field(default=2048, ge=128, le=16384)
    max_input_tokens: int = Field(default=32768, ge=128, le=2000000)
    image_input_token_reservation: int = Field(default=8192, ge=1, le=2000000)
    timeout_seconds: int = Field(default=60, ge=1, le=600)
    cached_input_usd_per_million: float | None = Field(default=None, ge=0, strict=True, allow_inf_nan=False, exclude_if=lambda v: v is None)
    cache_write_usd_per_million: float | None = Field(default=None, ge=0, strict=True, allow_inf_nan=False, exclude_if=lambda v: v is None)
    batch_discount: float = Field(default=1.0, gt=0, le=1.0, strict=True, allow_inf_nan=False, exclude_if=lambda v: v == 1.0)
    provider_dialect: Literal["openai", "anthropic", "gemini"] = Field(default="openai", exclude_if=lambda v: v == "openai")
    transport_mode: Literal["sync", "async_pool", "batch_public"] = Field(default="sync", exclude_if=lambda v: v == "sync")
    max_concurrency: int = Field(default=1, ge=1, le=64, strict=True, exclude_if=lambda v: v == 1)
    ledger_backend: Literal["json-v1", "sqlite-wal-v1"] = Field(default="json-v1", exclude_if=lambda v: v == "json-v1")


class SourcesConfig(StrictModel):
    enabled: list[Literal["pmc", "huggingface", "btxrd"]] = Field(default_factory=lambda: ["pmc", "huggingface"])
    pmc_pairing_mode: Literal["figure", "single_case"] = "figure"
    pmc_search_strategy: Literal["task_queries", "topic_title"] = "task_queries"
    pmc_collection_mode: Literal["legacy", "paged"] = Field(default="legacy", exclude_if=lambda v: v == "legacy")
    pmc_batch_candidates: int = Field(default=10, ge=1, le=1000, exclude_if=lambda v: v == 10)
    pmc_max_batches: int = Field(default=100, ge=1, le=1000, exclude_if=lambda v: v == 100)
    pmc_required_modalities: list[Literal["XR", "CT", "MRI"]] = Field(default_factory=list, max_length=3,
        description="Modalities that every single-case record must contain, in addition to the two-modality minimum")
    max_candidates: int = Field(default=30, ge=1, le=1000)
    max_records: int = Field(default=300, ge=1, le=10000)
    max_records_per_source: dict[Literal["pmc", "huggingface", "btxrd"], Annotated[int, Field(ge=1, le=10000)]] = Field(default_factory=dict)
    max_download_bytes: int = Field(default=500000000, ge=1024)
    allowed_licenses: list[str] = Field(default_factory=lambda: ["cc0-1.0", "cc-by-4.0", "cc-by-3.0"])
    hf_max_rows_per_dataset: int = Field(default=100, ge=1, le=10000)

    @model_validator(mode="after")
    def valid_case_requirements(self):
        if self.pmc_collection_mode == "paged" and self.enabled != ["pmc"]:
            raise ValueError("paged collection currently requires only the PMC connector")
        if self.pmc_required_modalities and self.pmc_pairing_mode != "single_case":
            raise ValueError("pmc_required_modalities requires single_case pairing")
        return self


class Settings(StrictModel):
    figure_policy: Literal["off", "whole-figure-radiology-1"] = Field(
        default="off", exclude_if=lambda v: v == "off",
        description="Opt-in, versioned rejection of unsupported whole original figures")
    generation_policy: Literal["legacy", "conservative-revision-1"] = Field(
        default="legacy", exclude_if=lambda v: v == "legacy")
    cohort_policy: Literal["off", "source_reported_bone_centered_tumor"] = Field(
        default="off", exclude_if=lambda v: v == "off")
    cohort_repair_policy: Literal["off", "evidence_binding_once"] = Field(
        default="off", exclude_if=lambda v: v == "off",
        description="Opt-in, versioned single correction of deterministic source-evidence binding errors")
    cohort_semantics: Literal["legacy", "entity-attributes-1"] = Field(
        default="legacy", exclude_if=lambda v: v == "legacy",
        description="Explicit, versioned distinction between source disease entities and ancillary properties")
    cohort_xml_dir: str | None = Field(default=None, exclude_if=lambda v: v is None,
        description="Optional existing local directory of original JATS files named by SHA256; never a network fallback")
    qa_contract: Literal["legacy", "image-claims-1", "image-claims-2"] = "legacy"
    phase_policy: Literal["exclude_explicit_non_diagnostic", "strict_pre_treatment"] = "exclude_explicit_non_diagnostic"
    backend: Literal["codex", "data_designer", "openai"] = "codex"
    cleaner: Literal["data_juicer", "builtin"] = "builtin"
    benchmark_manifest: str | None = None
    generator: ModelEndpoint | None = None
    judge: ModelEndpoint | None = None
    max_cost_usd: float | None = Field(default=None, gt=0)
    max_model_calls: int = Field(default=1000, ge=1)
    max_total_tokens: int = Field(default=1000000, ge=1)
    retries: int = Field(default=2, ge=0, le=5)
    seed: int = 42
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    pairs_per_record: int = Field(default=2, ge=1, le=4)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    codex_command: str = "codex"
    codex_generator_model: str | None = None
    codex_judge_model: str | None = None
    codex_timeout_seconds: int = Field(default=180, ge=1, le=1800)
    codex_unknown_usage_tokens: int = Field(default=32768, ge=1)

    @model_validator(mode="after")
    def valid_ratios(self):
        if self.figure_policy != "off" and (self.qa_contract not in {"image-claims-1", "image-claims-2"}
                or self.sources.enabled != ["pmc"] or self.sources.pmc_pairing_mode != "single_case"):
            raise ValueError("whole-figure policy requires an image-claims contract and PMC single_case pairing")
        if self.generation_policy != "legacy" and self.qa_contract not in {"image-claims-1", "image-claims-2"}:
            raise ValueError("conservative revision requires the image-claims-1 contract or image-claims-2")
        if self.cohort_policy != "off" and self.qa_contract not in {"image-claims-1", "image-claims-2"}:
            raise ValueError("cohort eligibility currently requires the image-claims-1 contract or image-claims-2")
        if self.cohort_repair_policy != "off" and self.cohort_policy == "off":
            raise ValueError("cohort evidence repair requires an enabled cohort policy")
        if self.cohort_semantics != "legacy" and self.cohort_policy == "off":
            raise ValueError("entity/attribute semantics requires an enabled cohort policy")
        if self.cohort_semantics != "legacy" and self.cohort_repair_policy != "off":
            raise ValueError("entity/attribute semantics cannot reuse the historical binding repair policy")
        if self.cohort_xml_dir is not None and self.cohort_policy == "off":
            raise ValueError("cohort_xml_dir requires an enabled cohort policy")
        if any(x < 0 for x in self.split_ratios) or abs(sum(self.split_ratios) - 1) > 1e-8:
            raise ValueError("split_ratios must be nonnegative and sum to one")
        if self.qa_contract == "image-claims-1" and (
                self.sources.enabled != ["pmc"] or self.sources.pmc_pairing_mode != "single_case"
                or "XR" not in self.sources.pmc_required_modalities):
            raise ValueError("image-claims-1 requires PMC single_case with required XR")
        if self.qa_contract == "image-claims-2" and (
                self.sources.enabled != ["pmc"] or self.sources.pmc_pairing_mode != "single_case"):
            raise ValueError("image-claims-2 requires PMC single_case pairing")
        return self
