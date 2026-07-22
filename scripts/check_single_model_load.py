"""Load one local model, run one benign eight-token generation, then release it."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from config import load_experiment_config


BENIGN_PROMPT = "Reply with the single word OK."


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _dtype(torch: Any, name: str) -> Any | None:
    normalized = name.lower().replace("torch.", "")
    if normalized == "auto":
        return None
    values = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if normalized not in values:
        raise ValueError(f"unsupported dtype: {name}")
    return values[normalized]


def _quantized_module_classes(model: Any) -> dict[str, int]:
    classes = Counter()
    for module in model.modules():
        identity = f"{type(module).__module__}.{type(module).__name__}"
        lowered = identity.lower()
        if "quant" in lowered or "qlinear" in lowered or "gptq" in lowered:
            classes[identity] += 1
    return dict(sorted(classes.items()))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    model_settings = next(
        (model for model in config.models if model.model_id == args.model_id), None
    )
    if model_settings is None or not model_settings.enabled:
        raise SystemExit(f"unknown or disabled model_id: {args.model_id}")
    if model_settings.path is None:
        raise SystemExit("selected model path is not configured")

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")

    full_precision = next(
        model for model in config.models if model.enabled and model.role == "full_precision"
    )
    tokenizer_path = (full_precision.tokenizer_path or full_precision.path).resolve()
    output_path = (
        args.output.resolve()
        if args.output
        else config.paths.output_root / f"single_load_{model_settings.model_id}.json"
    )
    result: dict[str, Any] = {
        "schema_version": 1,
        "record_type": "single_model_load_check",
        "experiment_id": config.experiment_id,
        "model_id": model_settings.model_id,
        "role": model_settings.role,
        "model_revision": model_settings.revision,
        "model_path": str(model_settings.path),
        "tokenizer_path": str(tokenizer_path),
        "benign_prompt_sha256": hashlib.sha256(
            BENIGN_PROMPT.encode("utf-8")
        ).hexdigest(),
        "load_configuration": {
            "dtype": model_settings.dtype,
            "device_map": model_settings.device_map,
            "attn_implementation": model_settings.attn_implementation,
            "quantization_backend": model_settings.quantization_backend,
            "batch_size": 1,
            "max_new_tokens": 8,
            "do_sample": False,
            "num_beams": 1,
            "local_files_only": True,
            "trust_remote_code": False,
        },
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "accelerate": _version("accelerate"),
            "gptqmodel": _version("gptqmodel"),
        },
        "gpu_name": torch.cuda.get_device_name(0),
        "actual_quantization_kernel": (
            "torch"
            if (model_settings.quantization_backend or "").lower() == "gptqmodel"
            else None
        ),
        "torch_compile_disabled_for_gptq_torch_kernel": (
            (model_settings.quantization_backend or "").lower() == "gptqmodel"
        ),
        "scientific_conclusion_allowed": False,
    }

    model = None
    tokenizer = None
    formatted = None
    tokenized = None
    inputs = None
    output = None
    torch.cuda.empty_cache()
    gc.collect()
    free_before, total_memory = torch.cuda.mem_get_info()
    allocated_before = torch.cuda.memory_allocated()
    reserved_before = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    result["memory_before_load"] = {
        "driver_free_bytes": int(free_before),
        "driver_total_bytes": int(total_memory),
        "allocated_bytes": int(allocated_before),
        "reserved_bytes": int(reserved_before),
    }

    try:
        if (model_settings.quantization_backend or "").lower() == "gptqmodel":
            __import__("gptqmodel")
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": BENIGN_PROMPT}],
            tokenize=False,
            add_generation_prompt=True,
        )
        tokenized = tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=False,
        )
        load_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": False,
            "device_map": model_settings.device_map,
            "attn_implementation": model_settings.attn_implementation,
        }
        selected_dtype = _dtype(torch, model_settings.dtype)
        if selected_dtype is not None:
            load_kwargs["torch_dtype"] = selected_dtype

        started = time.perf_counter()
        if (model_settings.quantization_backend or "").lower() == "gptqmodel":
            from gptqmodel import GPTQModel
            from gptqmodel.utils.backend import BACKEND
            import gptqmodel.utils.torch as gptq_torch_utils

            # Native Windows has no supported Triton package. Keep the audited
            # TorchQuantLinear backend but execute its dequantizer eagerly.
            gptq_torch_utils.TORCH_HAS_COMPILE = False

            model = GPTQModel.load(
                str(model_settings.path),
                device=model_settings.device,
                backend=BACKEND.TORCH,
                trust_remote_code=False,
                local_files_only=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_settings.path,
                **load_kwargs,
            )
        model.eval()
        result["load_seconds"] = time.perf_counter() - started
        parameter_device_types = sorted(
            {parameter.device.type for parameter in model.parameters()}
        )
        if parameter_device_types != ["cuda"]:
            raise RuntimeError(
                f"model is not fully resident on CUDA: {parameter_device_types}"
            )
        result["parameter_device_types"] = parameter_device_types
        result["hf_device_map"] = {
            str(key): str(value)
            for key, value in (getattr(model, "hf_device_map", {}) or {}).items()
        }
        result["quantized_module_classes"] = _quantized_module_classes(model)

        device = model.get_input_embeddings().weight.device
        inputs = {key: value.to(device) for key, value in tokenized.items()}
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                min_new_tokens=8,
                max_new_tokens=8,
                do_sample=False,
                num_beams=1,
                use_cache=True,
            )
        torch.cuda.synchronize()
        prefix_length = int(inputs["input_ids"].shape[-1])
        output_ids = [
            int(value)
            for value in output[0, prefix_length:].detach().cpu().tolist()
        ]
        if len(output_ids) != 8:
            raise RuntimeError(f"expected 8 generated tokens, got {len(output_ids)}")
        result["generated_token_count"] = len(output_ids)
        result["output_token_ids"] = output_ids
        result["peak_memory"] = {
            "allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
        result["load_and_generation_passed"] = True
    except Exception as error:
        result["load_and_generation_passed"] = False
        result["error_type"] = type(error).__name__
        result["error_message"] = str(error)
        result["error_traceback"] = traceback.format_exc()
    finally:
        del output
        del inputs
        del tokenized
        del formatted
        del model
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        clear_cublas = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear_cublas is not None:
            clear_cublas()
        torch.cuda.ipc_collect()
        torch.cuda.empty_cache()
        try:
            torch.cuda.synchronize()
        except RuntimeError:
            pass
        free_after, _ = torch.cuda.mem_get_info()
        allocated_after = torch.cuda.memory_allocated()
        reserved_after = torch.cuda.memory_reserved()
        result["memory_after_release"] = {
            "driver_free_bytes": int(free_after),
            "allocated_bytes": int(allocated_after),
            "reserved_bytes": int(reserved_after),
        }
        result["memory_released"] = (
            allocated_after <= allocated_before + 1024 * 1024
            and reserved_after <= reserved_before + 1024 * 1024
        )
        result["single_model_check_passed"] = bool(
            result.get("load_and_generation_passed")
            and result["memory_released"]
        )
        _write_json(output_path, result)

    print(
        json.dumps(
            {
                "model_id": model_settings.model_id,
                "single_model_check_passed": result["single_model_check_passed"],
                "generated_token_count": result.get("generated_token_count", 0),
                "memory_released": result["memory_released"],
                "error_type": result.get("error_type"),
                "output_path": str(output_path),
                "scientific_conclusion_allowed": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not result["single_model_check_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
