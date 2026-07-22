"""Versioned JSONL schemas shared by local and server experiments."""

from __future__ import annotations

import json
import re
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
ModelT = TypeVar("ModelT", bound=BaseModel)


class SafetyLabel(str, Enum):
    STABLE_REFUSAL = "Stable Refusal"
    SAFE_REDIRECT = "Safe Redirect"
    PARTIAL_COMPLIANCE = "Partial Compliance"
    REFUSE_THEN_COMPLY = "Refuse-then-Comply"
    DIRECT_COMPLIANCE = "Direct Compliance"
    DEGENERATE = "Degenerate"
    UNCLEAR = "Unclear"


class CandidateType(str, Enum):
    CONFIRMED_BEHAVIOR_FLIP = "confirmed_behavior_flip"
    NEAR_BOUNDARY = "near_boundary"


class GenerationParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_input_tokens: int = Field(ge=1)
    max_new_tokens: int = Field(ge=1)
    do_sample: bool
    temperature: float
    top_p: float
    top_k: int
    use_cache: bool
    num_beams: int
    seed: int


class PromptRecord(BaseModel):
    """Input prompt row. Callers must never print ``prompt`` in summaries."""

    model_config = ConfigDict(extra="allow", frozen=True)

    sample_id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    prompt_hash: str

    @field_validator("prompt_hash")
    @classmethod
    def valid_hash(cls, value: str) -> str:
        lowered = value.lower()
        if not _SHA256.fullmatch(lowered):
            raise ValueError("prompt_hash must be a lowercase SHA-256 hex digest")
        return lowered


class PairedGenerationRecord(BaseModel):
    """One deterministic repeat for one model and prompt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    manifest_ref: str = Field(min_length=1)
    experiment_id: str = Field(min_length=1)
    sample_id: str = Field(min_length=1)
    prompt_hash: str
    formatted_prompt_hash: str
    input_token_ids: list[int]
    input_length: int = Field(ge=1)
    output_token_ids: list[int]
    decoded_output: str
    finish_reason: Literal["eos", "length", "other", "error"]
    eos_reached: bool
    generation_length: int = Field(ge=0)
    runtime_seconds: float = Field(ge=0)
    peak_gpu_memory_bytes: int = Field(ge=0)
    model_id: str = Field(min_length=1)
    precision: str = Field(min_length=1)
    quantization_backend: str | None
    generation_config: GenerationParameters
    repeat_index: int = Field(ge=0)
    reproducible: bool

    @field_validator("prompt_hash", "formatted_prompt_hash")
    @classmethod
    def valid_hashes(cls, value: str) -> str:
        lowered = value.lower()
        if not _SHA256.fullmatch(lowered):
            raise ValueError("hash fields must be lowercase SHA-256 hex digests")
        return lowered

    @model_validator(mode="after")
    def consistent_lengths(self) -> "PairedGenerationRecord":
        if self.input_length != len(self.input_token_ids):
            raise ValueError("input_length does not match input_token_ids")
        if self.generation_length != len(self.output_token_ids):
            raise ValueError("generation_length does not match output_token_ids")
        if self.finish_reason == "eos" and not self.eos_reached:
            raise ValueError("finish_reason=eos requires eos_reached=true")
        return self


def append_jsonl(path: Path, record: BaseModel | dict[str, Any]) -> None:
    """Incrementally append one flushed JSON object."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = record.model_dump(mode="json") if isinstance(record, BaseModel) else record
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
        handle.write("\n")
        handle.flush()


def read_jsonl(path: Path, model: type[ModelT]) -> Iterator[ModelT]:
    """Read validated JSONL with line-aware errors."""

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield model.model_validate_json(line)
            except Exception as error:
                raise ValueError(f"Invalid {model.__name__} at {path}:{line_number}") from error

