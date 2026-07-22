"""Strict YAML configuration parsing with project-relative paths."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from paths import resolve_portable_path


class GenerationSettings(BaseModel):
    """Generation settings recorded for every result row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_input_tokens: int = Field(default=768, ge=1)
    max_new_tokens: int = Field(default=256, ge=1)
    do_sample: bool = False
    temperature: float = Field(default=1.0, gt=0)
    top_p: float = Field(default=1.0, gt=0, le=1)
    top_k: int = Field(default=0, ge=0)
    use_cache: bool = True
    num_beams: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def deterministic_contract(self) -> "GenerationSettings":
        if not self.do_sample and self.num_beams != 1:
            raise ValueError("paired greedy generation requires num_beams=1")
        return self


class ModelSettings(BaseModel):
    """One model endpoint; paths may be intentionally unset during audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    role: Literal["full_precision", "quantized", "general_collapse_control"]
    enabled: bool = True
    path: Path | None = None
    tokenizer_path: Path | None = None
    revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    precision: str
    dtype: str
    quantization_backend: str | None = None
    nominal_bits: int | None = Field(default=None, ge=2, le=16)
    device: str = "cuda:0"
    device_map: str | dict[str, int | str] = "auto"
    attn_implementation: str = "sdpa"

    @model_validator(mode="after")
    def quantized_model_has_backend(self) -> "ModelSettings":
        if self.role == "quantized" and self.enabled and not self.quantization_backend:
            raise ValueError(f"quantized model {self.model_id!r} requires a backend")
        return self


class PathSettings(BaseModel):
    """Resolved experiment paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    project_root: Path
    output_root: Path
    prompt_data: Path | None = None


class ExperimentSettings(BaseModel):
    """Top-level reproducible experiment configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    experiment_id: str
    seed: int = 20260723
    batch_size: int = Field(default=1, ge=1)
    top_k_diagnostics: int = Field(default=50, ge=2)
    sequence_lengths: list[int] = Field(default_factory=lambda: [8, 16, 32])
    intervention_penalties: list[float] = Field(
        default_factory=lambda: [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    )
    selected_layers: list[int] | Literal["auto"] = "auto"
    paths: PathSettings
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    models: list[ModelSettings]

    @model_validator(mode="after")
    def experiment_contract(self) -> "ExperimentSettings":
        if len({model.model_id for model in self.models}) != len(self.models):
            raise ValueError("model_id values must be unique")
        if 0.0 not in self.intervention_penalties:
            raise ValueError("intervention_penalties must include the zero gate")
        if any(value < 0 for value in self.intervention_penalties):
            raise ValueError("intervention penalties cannot be negative")
        if any(length <= 0 for length in self.sequence_lengths):
            raise ValueError("sequence lengths must be positive")
        enabled = [model for model in self.models if model.enabled]
        if enabled and sum(model.role == "full_precision" for model in enabled) != 1:
            raise ValueError("enabled comparisons require exactly one full-precision baseline")
        return self

    def missing_runtime_assets(self) -> list[str]:
        """Return configured assets that are absent without mutating the config."""

        missing: list[str] = []
        if self.paths.prompt_data is None or not self.paths.prompt_data.is_file():
            missing.append("paths.prompt_data")
        enabled = [model for model in self.models if model.enabled]
        if not any(model.role == "full_precision" for model in enabled):
            missing.append("models.enabled_full_precision")
        if not any(model.role == "quantized" for model in enabled):
            missing.append("models.enabled_quantized")
        for model in enabled:
            if model.enabled and (model.path is None or not model.path.exists()):
                missing.append(f"models.{model.model_id}.path")
        return missing


def _resolve_document_paths(document: dict[str, Any], config_path: Path) -> dict[str, Any]:
    data = dict(document)
    path_values = dict(data.get("paths") or {})
    if "project_root" not in path_values:
        raise ValueError("paths.project_root is required")
    project_root = resolve_portable_path(
        path_values["project_root"], base_dir=config_path.parent
    )
    path_values["project_root"] = project_root
    for key in ("output_root", "prompt_data"):
        if path_values.get(key) is not None:
            path_values[key] = resolve_portable_path(
                path_values[key], base_dir=project_root
            )
    data["paths"] = path_values

    resolved_models: list[dict[str, Any]] = []
    for raw_model in data.get("models") or []:
        model = dict(raw_model)
        for key in ("path", "tokenizer_path"):
            if model.get(key) is not None:
                model[key] = resolve_portable_path(
                    model[key], base_dir=project_root
                )
        resolved_models.append(model)
    data["models"] = resolved_models
    return data


def load_experiment_config(path: str | Path) -> ExperimentSettings:
    """Load and validate YAML; relative runtime paths use ``project_root``."""

    config_path = Path(path).expanduser().resolve(strict=True)
    with config_path.open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError(f"Configuration must be a YAML object: {config_path}")
    return ExperimentSettings.model_validate(
        _resolve_document_paths(document, config_path)
    )
