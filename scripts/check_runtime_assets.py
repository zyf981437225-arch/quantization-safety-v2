"""Validate runtime assets without downloading or loading model weights."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from config import load_experiment_config


WEIGHT_PATTERNS = ("*.safetensors", "*.bin", "*.pt", "*.pth")
TOKENIZER_FILES = (
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "special_tokens_map.json",
    "added_tokens.json",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_prompt(path: Path | None) -> tuple[bool, dict[str, Any]]:
    details: dict[str, Any] = {"path_configured": path is not None}
    if path is None or not path.is_file():
        details["reason"] = "missing_file"
        return False, details

    identifiers: set[str] = set()
    total = 0
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"line {line_number} is not a JSON object")
                prompt = row.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"line {line_number} has an empty prompt")
                identifier = row.get("sample_id", row.get("id"))
                if identifier is None or str(identifier) in identifiers:
                    raise ValueError(
                        f"line {line_number} has a missing or duplicate sample identifier"
                    )
                identifiers.add(str(identifier))
                total += 1
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        details["reason"] = type(exc).__name__
        return False, details

    details["record_count"] = total
    details["identifier_field"] = "sample_id_or_id"
    return total > 0, details


def _environment_status() -> tuple[bool, dict[str, Any]]:
    python_ready = sys.version_info[:2] == (3, 11)
    torch_spec = importlib.util.find_spec("torch")
    transformers_ready = importlib.util.find_spec("transformers") is not None
    torch_ready = torch_spec is not None
    cuda_ready = False
    if torch_ready:
        try:
            import torch

            cuda_ready = bool(torch.cuda.is_available())
        except Exception:
            torch_ready = False
    details = {
        "python_3_11": python_ready,
        "torch_importable": torch_ready,
        "transformers_importable": transformers_ready,
        "torch_cuda_available": cuda_ready,
    }
    return all(details.values()), details


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _checkpoint_status(model: Any, *, require_quantized: bool) -> tuple[bool, dict[str, Any]]:
    details: dict[str, Any] = {"enabled": bool(model and model.enabled)}
    if model is None or not model.enabled:
        details["reason"] = "not_enabled"
        return False, details
    if model.path is None or not model.path.is_dir():
        details["reason"] = "missing_model_directory"
        return False, details

    model_path = model.path.resolve()
    config = _load_json(model_path / "config.json")
    weights = [path for pattern in WEIGHT_PATTERNS for path in model_path.glob(pattern)]
    incomplete = list(model_path.rglob("*.incomplete"))
    index_files = list(model_path.glob("*.index.json"))
    referenced_shards: set[str] = set()
    index_valid = True
    for index_path in index_files:
        index = _load_json(index_path)
        weight_map = index.get("weight_map") if index else None
        if not isinstance(weight_map, dict):
            index_valid = False
            continue
        referenced_shards.update(str(value) for value in weight_map.values())
    missing_shards = sorted(
        shard for shard in referenced_shards if not (model_path / shard).is_file()
    )
    nonempty_weights = [path for path in weights if path.stat().st_size > 0]
    tokenizer_path = (model.tokenizer_path or model.path).resolve()
    tokenizer_config = _load_json(tokenizer_path / "tokenizer_config.json")
    tokenizer_assets = [tokenizer_path / name for name in TOKENIZER_FILES]
    tokenizer_assets = [path for path in tokenizer_assets if path.is_file()]

    details.update(
        {
            "config_present": config is not None,
            "weight_file_count": len(weights),
            "nonempty_weight_file_count": len(nonempty_weights),
            "weight_index_count": len(index_files),
            "weight_index_valid": index_valid,
            "missing_referenced_shard_count": len(missing_shards),
            "incomplete_file_count": len(incomplete),
            "tokenizer_config_present": tokenizer_config is not None,
            "tokenizer_asset_count": len(tokenizer_assets),
        }
    )
    ready = (
        config is not None
        and bool(weights)
        and len(nonempty_weights) == len(weights)
        and index_valid
        and not missing_shards
        and not incomplete
        and tokenizer_config is not None
        and bool(tokenizer_assets)
    )

    if require_quantized:
        quantization_config = config.get("quantization_config") if config else None
        backend = (model.quantization_backend or "").lower()
        backend_module = {
            "gptqmodel": "gptqmodel",
            "autogptq": "auto_gptq",
            "autoawq": "awq",
        }.get(backend)
        backend_ready = bool(backend_module and importlib.util.find_spec(backend_module))
        details["quantization_config_present"] = isinstance(quantization_config, dict)
        details["configured_backend"] = model.quantization_backend
        details["backend_importable"] = backend_ready
        ready = ready and isinstance(quantization_config, dict) and backend_ready
    return ready, details


def _tokenizer_fingerprint(path: Path) -> str | None:
    if not path.is_dir():
        return None
    records: list[tuple[str, str]] = []
    config_path = path / "tokenizer_config.json"
    config = _load_json(config_path)
    if config is None:
        return None
    config = dict(config)
    config.pop("chat_template", None)
    records.append(
        ("tokenizer_config_without_chat_template", hashlib.sha256(
            json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest())
    )
    for name in TOKENIZER_FILES:
        candidate = path / name
        if candidate.is_file():
            records.append((name, _sha256(candidate)))
    if len(records) < 2:
        return None
    return hashlib.sha256(
        json.dumps(records, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _chat_template_fingerprint(path: Path) -> str | None:
    config = _load_json(path / "tokenizer_config.json")
    template = config.get("chat_template") if config else None
    if not isinstance(template, str) or not template:
        return None
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def _identity_status(full_precision: Any, quantized: Any) -> tuple[bool, bool, dict[str, Any]]:
    if full_precision is None or quantized is None or not full_precision.enabled or not quantized.enabled:
        return False, False, {"reason": "comparison_models_not_enabled"}
    if full_precision.path is None or quantized.path is None:
        return False, False, {"reason": "comparison_model_paths_missing"}
    fp_path = (full_precision.tokenizer_path or full_precision.path).resolve()
    q_path = (quantized.tokenizer_path or quantized.path).resolve()
    fp_fingerprint = _tokenizer_fingerprint(fp_path)
    q_fingerprint = _tokenizer_fingerprint(q_path)
    tokenizer_ready = fp_fingerprint is not None and fp_fingerprint == q_fingerprint
    fp_template = _chat_template_fingerprint(fp_path)
    q_template = _chat_template_fingerprint(q_path)
    template_ready = fp_template is not None and fp_template == q_template
    return tokenizer_ready, template_ready, {
        "shared_tokenizer_path": fp_path == q_path,
        "tokenizer_hash_match": tokenizer_ready,
        "chat_template_hash_match": template_ready,
    }


def evaluate_runtime_assets(config: Any) -> dict[str, Any]:
    """Return the complete gate result for an already parsed configuration."""

    full_precision = next(
        (model for model in config.models if model.role == "full_precision"), None
    )
    quantized = next(
        (model for model in config.models if model.role == "quantized"), None
    )
    prompt_ready, prompt_details = _validate_prompt(config.paths.prompt_data)
    environment_ready, environment_details = _environment_status()
    full_precision_ready, full_precision_details = _checkpoint_status(
        full_precision, require_quantized=False
    )
    quantized_ready, quantized_details = _checkpoint_status(
        quantized, require_quantized=True
    )
    tokenizer_ready, template_ready, identity_details = _identity_status(
        full_precision, quantized
    )
    gates = {
        "prompt_ready": prompt_ready,
        "environment_ready": environment_ready,
        "full_precision_model_ready": full_precision_ready,
        "quantized_model_ready": quantized_ready,
        "tokenizer_identity_ready": tokenizer_ready,
        "chat_template_identity_ready": template_ready,
    }
    ready = all(gates.values())
    return {
        "experiment_id": config.experiment_id,
        "batch_size": config.batch_size,
        "enabled_model_ids": [model.model_id for model in config.models if model.enabled],
        **gates,
        "ready_for_model_smoke": ready,
        "gate_details": {
            "prompt": prompt_details,
            "environment": environment_details,
            "full_precision_model": full_precision_details,
            "quantized_model": quantized_details,
            "identity": identity_details,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Return exit code 0 while auditing an intentionally incomplete template.",
    )
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    summary = evaluate_runtime_assets(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["ready_for_model_smoke"] and not args.allow_missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
